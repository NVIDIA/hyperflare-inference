# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Horizon-indexed predictability audit for cross-layer MoE expert routing."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class HorizonMetrics:
    """Precision, recall, and conditional entropy metrics at lookahead horizon k."""

    predictor: str
    horizon: int
    budget_m: int
    mean_recall: float
    mean_precision: float
    per_layer_recall: tuple[float, ...]
    mean_cond_entropy_bits: float | None = None


def _rmsnorm(x: np.ndarray, weight: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Apply RMSNorm to ``x[..., H]`` using ``weight[H]`` in FP32."""
    x32 = x.astype(np.float32, copy=False)
    var = np.mean(x32 * x32, axis=-1, keepdims=True)
    return (x32 * (1.0 / np.sqrt(var + eps))) * weight.astype(np.float32, copy=False)


def _topk_recall_precision(
    scores: np.ndarray,
    true_topk: np.ndarray,
    budget_m: int,
) -> tuple[float, float]:
    """Compute mean Recall@m and Precision@m over ``scores[N, E]`` vs ``true_topk[N, K]``."""
    n, e = scores.shape
    m = min(budget_m, e)
    if n == 0 or m <= 0:
        return 0.0, 0.0
    k = true_topk.shape[1]
    # argpartition is O(E) per row.
    pred = np.argpartition(-scores, m - 1, axis=1)[:, :m]
    hits = 0
    for i in range(n):
        # Fast membership count for small k (6..10) and m (6..32).
        tset = set(int(x) for x in true_topk[i])
        for p in pred[i]:
            if int(p) in tset:
                hits += 1
    recall = hits / (n * k)
    precision = hits / (n * m)
    return float(recall), float(precision)


def evaluate_markov_coactivation(
    train_topk: np.ndarray,
    eval_topk: np.ndarray,
    num_experts: int,
    horizons: tuple[int, ...] = (1, 2, 4, 8, 12, 16),
    budgets: tuple[int, ...] = (6, 10, 16, 24),
) -> list[HorizonMetrics]:
    """Evaluate zero-hidden-state cross-layer co-activation predictor ``P(e_{l+k} | E_l)``."""
    num_layers = train_topk.shape[1]
    results: list[HorizonMetrics] = []
    for k in horizons:
        if k >= num_layers:
            continue
        # Fit transition matrix T[l, e_src, e_dst] on train_topk.
        mats = np.zeros((num_layers - k, num_experts, num_experts), dtype=np.float32)
        cond_entropies: list[float] = []
        for l in range(num_layers - k):
            src = train_topk[:, l, :]
            dst = train_topk[:, l + k, :]
            mat = mats[l]
            for i in range(src.shape[0]):
                mat[src[i][:, None], dst[i][None, :]] += 1.0
            row_sum = mat.sum(axis=1, keepdims=True)
            probs = np.divide(mat, np.maximum(row_sum, 1.0))
            # Empirical conditional entropy H(e_{l+k} | e_l) in bits.
            mask = probs > 0
            row_h = -np.sum(np.where(mask, probs * np.log2(np.where(mask, probs, 1.0)), 0.0), axis=1)
            row_w = row_sum[:, 0] / max(float(row_sum.sum()), 1.0)
            cond_entropies.append(float(np.sum(row_w * row_h)))
            mats[l] = probs

        mean_h = float(np.mean(cond_entropies)) if cond_entropies else 0.0
        for m in budgets:
            layer_recalls: list[float] = []
            layer_precs: list[float] = []
            for l in range(num_layers - k):
                src_eval = eval_topk[:, l, :]
                dst_eval = eval_topk[:, l + k, :]
                # Sum transition probabilities across the active top-k experts at layer l.
                scores = mats[l][src_eval].sum(axis=1)
                r, p = _topk_recall_precision(scores, dst_eval, m)
                layer_recalls.append(r)
                layer_precs.append(p)
            results.append(
                HorizonMetrics(
                    predictor="markov_coactivation",
                    horizon=k,
                    budget_m=m,
                    mean_recall=float(np.mean(layer_recalls)),
                    mean_precision=float(np.mean(layer_precs)),
                    per_layer_recall=tuple(layer_recalls),
                    mean_cond_entropy_bits=mean_h,
                )
            )
    return results


def _apply_routing_score(
    logits: np.ndarray,
    router_bias: np.ndarray | None = None,
    routing_fn: str = "softmax",
) -> np.ndarray:
    """Map raw router logits to top-k selection scores matching model routing semantics."""
    if routing_fn == "sigmoid":
        scores = 1.0 / (1.0 + np.exp(-np.clip(logits, -30.0, 30.0)))
        if router_bias is not None:
            scores = scores + router_bias.astype(np.float32, copy=False)
        return scores
    if router_bias is not None:
        return logits + router_bias.astype(np.float32, copy=False)
    return logits


def _adapt_hidden_for_target_layer(
    h_src: np.ndarray,
    src_layer: int,
    dst_layer: int,
    pre_moe_norm_weights: np.ndarray | None,
    hidden_is_post_norm: bool,
) -> np.ndarray:
    """Prepare layer ``src_layer`` hidden states for projection through layer ``dst_layer``'s router."""
    x = h_src.astype(np.float32, copy=False)
    if pre_moe_norm_weights is None:
        return x
    if hidden_is_post_norm:
        src_w = pre_moe_norm_weights[src_layer].astype(np.float32, copy=False)
        safe_src = np.where(np.abs(src_w) > 1e-4, src_w, 1.0)
        x = x / safe_src
    return _rmsnorm(x, pre_moe_norm_weights[dst_layer])


def evaluate_direct_router_projection(
    hidden: np.ndarray,
    topk_ids: np.ndarray,
    router_weights: np.ndarray,
    pre_moe_norm_weights: np.ndarray | None = None,
    router_biases: np.ndarray | None = None,
    routing_fn: str = "softmax",
    hidden_is_post_norm: bool = False,
    horizons: tuple[int, ...] = (1, 2, 4, 8, 12, 16),
    budgets: tuple[int, ...] = (6, 10, 16, 24),
    label: str = "direct_router_proj",
) -> list[HorizonMetrics]:
    """Evaluate zero-extra-weight cross-layer router projection: ``W_router[l+k] @ norm(h_l)``.

    Args:
        hidden: Pre-router residual stream ``[T, L, H]`` (float16/float32).
        topk_ids: True routed expert IDs ``[T, L, K]``.
        router_weights: Model router weights ``[L, E, H]``.
        pre_moe_norm_weights: Optional pre-MoE RMSNorm weights ``[L, H]``.
        router_biases: Optional router correction biases ``[L, E]``.
        routing_fn: ``"softmax"`` (Qwen3.8) or ``"sigmoid"`` (GLM-5.3 / DeepSeek-V3/V4).
        hidden_is_post_norm: Set True when ``hidden[:, l, :]`` already includes ``pre_moe_norm_weights[l]``.
    """
    num_layers = hidden.shape[1]
    w32 = router_weights.astype(np.float32, copy=False)
    results: list[HorizonMetrics] = []
    for k in horizons:
        if k >= num_layers:
            continue
        recalls_by_m: dict[int, list[float]] = {m: [] for m in budgets}
        precs_by_m: dict[int, list[float]] = {m: [] for m in budgets}
        for l in range(num_layers - k):
            h_src = _adapt_hidden_for_target_layer(
                hidden[:, l, :],
                l,
                l + k,
                pre_moe_norm_weights,
                hidden_is_post_norm,
            )
            logits = h_src @ w32[l + k].T
            bias = router_biases[l + k] if router_biases is not None else None
            scores = _apply_routing_score(logits, bias, routing_fn=routing_fn)
            target = topk_ids[:, l + k, :]
            for m in budgets:
                r, p = _topk_recall_precision(scores, target, m)
                recalls_by_m[m].append(r)
                precs_by_m[m].append(p)
        for m in budgets:
            results.append(
                HorizonMetrics(
                    predictor=label,
                    horizon=k,
                    budget_m=m,
                    mean_recall=float(np.mean(recalls_by_m[m])),
                    mean_precision=float(np.mean(precs_by_m[m])),
                    per_layer_recall=tuple(recalls_by_m[m]),
                )
            )
    return results


def _truncate_rank_right_svd(w: np.ndarray, rank: int) -> np.ndarray:
    """Compute exact rank-r truncated SVD of ``w[H, E]`` via ``E x E`` eigendecomposition."""
    h_dim, e_dim = w.shape
    eff_rank = min(rank, h_dim, e_dim)
    if eff_rank >= min(h_dim, e_dim):
        return w
    if e_dim <= h_dim:
        gram = w.T @ w  # [E, E]
        _, eigvecs = np.linalg.eigh(gram)
        v_r = eigvecs[:, -eff_rank:]  # [E, r]
        return (w @ v_r) @ v_r.T
    gram = w @ w.T  # [H, H]
    _, eigvecs = np.linalg.eigh(gram)
    u_r = eigvecs[:, -eff_rank:]
    return u_r @ (u_r.T @ w)


def evaluate_residual_router_adapter(
    train_hidden: np.ndarray,
    eval_hidden: np.ndarray,
    eval_topk: np.ndarray,
    router_weights: np.ndarray,
    pre_moe_norm_weights: np.ndarray | None = None,
    router_biases: np.ndarray | None = None,
    routing_fn: str = "softmax",
    hidden_is_post_norm: bool = False,
    horizons: tuple[int, ...] = (1, 2, 4, 8, 12, 16),
    budgets: tuple[int, ...] = (6, 10, 16, 24),
    rank: int = 32,
    ridge_lambda: float = 100.0,
) -> list[HorizonMetrics]:
    """Fit a low-rank residual drift adapter ``delta_logits = (h_l @ U_r) @ V_r`` on top of direct projection.

    Learns the cross-layer logit drift ``(logits_{l+k}^{true} - logits_{l+k}^{direct})`` rather
    than regressing routing from scratch, then compresses the delta matrix to ``rank``.
    """
    num_layers = train_hidden.shape[1]
    w32 = router_weights.astype(np.float32, copy=False)
    results: list[HorizonMetrics] = []

    for k in horizons:
        if k >= num_layers:
            continue
        recalls_by_m: dict[int, list[float]] = {m: [] for m in budgets}
        precs_by_m: dict[int, list[float]] = {m: [] for m in budgets}

        for l in range(num_layers - k):
            h_tr_src = _adapt_hidden_for_target_layer(
                train_hidden[:, l, :], l, l + k, pre_moe_norm_weights, hidden_is_post_norm
            )
            h_ev_src = _adapt_hidden_for_target_layer(
                eval_hidden[:, l, :], l, l + k, pre_moe_norm_weights, hidden_is_post_norm
            )
            h_tr_dst = train_hidden[:, l + k, :].astype(np.float32, copy=False)
            if pre_moe_norm_weights is not None and not hidden_is_post_norm:
                h_tr_dst = _rmsnorm(h_tr_dst, pre_moe_norm_weights[l + k])

            wt = w32[l + k].T  # [H, E]
            base_tr = h_tr_src @ wt
            target_tr = h_tr_dst @ wt
            delta_tr = target_tr - base_tr

            # Dual ridge on standardized source features to prevent overfitting on small N.
            x_tr = h_tr_src / np.maximum(np.linalg.norm(h_tr_src, axis=-1, keepdims=True), 1e-6)
            x_ev = h_ev_src / np.maximum(np.linalg.norm(h_ev_src, axis=-1, keepdims=True), 1e-6)
            n_tr, h_dim = x_tr.shape
            if n_tr < h_dim:
                gram = x_tr @ x_tr.T + ridge_lambda * np.eye(n_tr, dtype=np.float32)
                alpha = np.linalg.solve(gram, delta_tr)
                w_delta = x_tr.T @ alpha
            else:
                xtx = x_tr.T @ x_tr + ridge_lambda * np.eye(h_dim, dtype=np.float32)
                w_delta = np.linalg.solve(xtx, x_tr.T @ delta_tr)

            w_lr = _truncate_rank_right_svd(w_delta, rank)

            pred_logits = (h_ev_src @ wt) + (x_ev @ w_lr)
            bias = router_biases[l + k] if router_biases is not None else None
            scores = _apply_routing_score(pred_logits, bias, routing_fn=routing_fn)
            for m in budgets:
                r, p = _topk_recall_precision(scores, eval_topk[:, l + k, :], m)
                recalls_by_m[m].append(r)
                precs_by_m[m].append(p)

        for m in budgets:
            results.append(
                HorizonMetrics(
                    predictor=f"residual_router_adapter_r{rank}",
                    horizon=k,
                    budget_m=m,
                    mean_recall=float(np.mean(recalls_by_m[m])),
                    mean_precision=float(np.mean(precs_by_m[m])),
                    per_layer_recall=tuple(recalls_by_m[m]),
                )
            )
    return results


def evaluate_low_rank_residual_probes(
    train_hidden: np.ndarray,
    train_topk: np.ndarray,
    eval_hidden: np.ndarray,
    eval_topk: np.ndarray,
    num_experts: int,
    horizons: tuple[int, ...] = (1, 2, 4, 8, 12),
    budgets: tuple[int, ...] = (6, 10, 16, 24),
    rank: int = 64,
    ridge_lambda: float = 10.0,
) -> list[HorizonMetrics]:
    """Fit ridge-regressed low-rank linear probes ``h_l -> P(expert_{l+k})`` and evaluate out-of-sample.

    Uses randomized/truncated SVD on the fitted ridge weights ``W = U S V^T`` truncated to ``rank``
    so each probe costs only ``rank * (H + E)`` parameters (a few microseconds per step on GPU).
    """
    num_layers = train_hidden.shape[1]
    h_dim = train_hidden.shape[2]
    results: list[HorizonMetrics] = []

    for k in horizons:
        if k >= num_layers:
            continue
        recalls_by_m: dict[int, list[float]] = {m: [] for m in budgets}
        precs_by_m: dict[int, list[float]] = {m: [] for m in budgets}

        for l in range(num_layers - k):
            x_tr = train_hidden[:, l, :].astype(np.float32, copy=False)
            x_ev = eval_hidden[:, l, :].astype(np.float32, copy=False)
            # Standardize per-token norm so scale drift does not dominate ridge penalty.
            x_tr = x_tr / np.maximum(np.linalg.norm(x_tr, axis=-1, keepdims=True), 1e-6)
            x_ev = x_ev / np.maximum(np.linalg.norm(x_ev, axis=-1, keepdims=True), 1e-6)

            y_tr = np.zeros((x_tr.shape[0], num_experts), dtype=np.float32)
            rows = np.arange(x_tr.shape[0])[:, None]
            y_tr[rows, train_topk[:, l + k, :]] = 1.0

            # Dual ridge form when N_train < H_dim, primal otherwise.
            if x_tr.shape[0] < h_dim:
                gram = x_tr @ x_tr.T + ridge_lambda * np.eye(x_tr.shape[0], dtype=np.float32)
                alpha = np.linalg.solve(gram, y_tr)
                w_full = x_tr.T @ alpha  # [H, E]
            else:
                xtx = x_tr.T @ x_tr + ridge_lambda * np.eye(h_dim, dtype=np.float32)
                w_full = np.linalg.solve(xtx, x_tr.T @ y_tr)

            w_lr = _truncate_rank_right_svd(w_full, rank)
            scores = x_ev @ w_lr

            for m in budgets:
                r, p = _topk_recall_precision(scores, eval_topk[:, l + k, :], m)
                recalls_by_m[m].append(r)
                precs_by_m[m].append(p)

        for m in budgets:
            results.append(
                HorizonMetrics(
                    predictor=f"low_rank_probe_r{rank}",
                    horizon=k,
                    budget_m=m,
                    mean_recall=float(np.mean(recalls_by_m[m])),
                    mean_precision=float(np.mean(precs_by_m[m])),
                    per_layer_recall=tuple(recalls_by_m[m]),
                )
            )
    return results


def evaluate_token_ngram_predictor(
    train_tokens: np.ndarray,
    train_topk: np.ndarray,
    eval_tokens: np.ndarray,
    eval_topk: np.ndarray,
    num_experts: int,
    budgets: tuple[int, ...] = (6, 10, 16, 24),
) -> list[HorizonMetrics]:
    """Evaluate token-ID-to-expert lookup (relevant for whole-step speculative draft token lookahead)."""
    num_layers = train_topk.shape[1]
    # Build per-layer sparse token -> expert frequency dicts + global layer prior fallback.
    layer_priors = np.zeros((num_layers, num_experts), dtype=np.float32)
    tables: list[dict[int, np.ndarray]] = []
    for l in range(num_layers):
        counts = np.bincount(train_topk[:, l, :].reshape(-1), minlength=num_experts).astype(np.float32)
        layer_priors[l] = counts / max(float(counts.sum()), 1.0)
        tbl: dict[int, np.ndarray] = {}
        for i in range(train_tokens.shape[0]):
            tok = int(train_tokens[i])
            arr = tbl.get(tok)
            if arr is None:
                arr = np.zeros(num_experts, dtype=np.float32)
                tbl[tok] = arr
            arr[train_topk[i, l, :]] += 1.0
        tables.append(tbl)

    results: list[HorizonMetrics] = []
    for m in budgets:
        layer_recalls: list[float] = []
        layer_precs: list[float] = []
        for l in range(num_layers):
            tbl = tables[l]
            prior = layer_priors[l]
            scores = np.empty((eval_tokens.shape[0], num_experts), dtype=np.float32)
            for i in range(eval_tokens.shape[0]):
                vec = tbl.get(int(eval_tokens[i]))
                scores[i] = vec + 0.01 * prior if vec is not None else prior
            r, p = _topk_recall_precision(scores, eval_topk[:, l, :], m)
            layer_recalls.append(r)
            layer_precs.append(p)
        results.append(
            HorizonMetrics(
                predictor="token_id_lookup_draft_preview",
                horizon=0,  # whole-step lookahead from drafted token ID
                budget_m=m,
                mean_recall=float(np.mean(layer_recalls)),
                mean_precision=float(np.mean(layer_precs)),
                per_layer_recall=tuple(layer_recalls),
            )
        )
    return results
