# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Shared building blocks, calibration helpers, and evaluation metrics for ShadowRecurDepthAttn."""

from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from scripts.expert_offload_sim.capture_glm53_traces import (
    FIRST_MOE_LAYER,
    HIDDEN_SIZE,
    NUM_EXPERTS,
    NUM_MOE_LAYERS,
    TOP_K,
)

DEFAULT_SNAPSHOT = Path(
    "/data/cache/huggingface/hub/models--local-inference-lab--GLM-5.3-Flash-NVFP4/"
    "snapshots/175ae8ce3b5af842b0d0140dbeb43e9cfc557c49"
)
DEFAULT_EXTENTS = Path("/data/flare-offload-research/extents/glm53")
DEFAULT_DATA_DIR = Path("/data/flare-offload-research/traces/glm53_1m")
SURV_W = (1.0, 0.72, 0.52, 0.37, 0.27, 0.20, 0.15, 0.12)


class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps) * self.weight


class SwiGLUBlock(nn.Module):
    def __init__(self, d: int, dropout: float = 0.05, *, use_film: bool = False) -> None:
        super().__init__()
        self.norm = RMSNorm(d)
        self.g = nn.Linear(d, d, bias=True)
        self.u = nn.Linear(d, d, bias=True)
        self.down = nn.Linear(d, d, bias=False)
        nn.init.zeros_(self.down.weight)
        self.drop = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()
        self.use_film = use_film

    def forward(
        self,
        x: torch.Tensor,
        film_gamma: torch.Tensor | None = None,
        film_beta: torch.Tensor | None = None,
    ) -> torch.Tensor:
        xn = self.norm(x)
        if self.use_film and film_gamma is not None and film_beta is not None:
            xn = xn * (1.0 + film_gamma) + film_beta
        return x + self.down(self.drop(F.silu(self.g(xn)) * self.u(xn)))


def row_relative_margin(scores: torch.Tensor, k: int = TOP_K) -> torch.Tensor:
    """Shift each token's scores by the midpoint between rank k and rank k+1."""
    top_kp1 = torch.topk(scores, k + 1, dim=-1).values
    thresh = 0.5 * (top_kp1[:, k - 1 : k] + top_kp1[:, k : k + 1])
    return scores - thresh


def compute_margin_loss(
    pred_lg: torch.Tensor,
    tgt_lg: torch.Tensor,
    tgt_tk: torch.Tensor,
    tgt_bias: torch.Tensor,
    sc_std: torch.Tensor,
    cal_alpha: torch.Tensor,
    cal_beta: torch.Tensor,
    *,
    mode: str = "margin_bce_rank",
    miss_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    pred_sc = torch.sigmoid(pred_lg) + tgt_bias
    tgt_sc = torch.sigmoid(tgt_lg) + tgt_bias
    log_p = F.log_softmax(pred_sc / sc_std, dim=-1)
    tgt_p = F.softmax(tgt_sc / sc_std, dim=-1)
    loss_kl = F.kl_div(log_p, tgt_p, reduction="batchmean")
    loss_ce = -torch.gather(log_p, 1, tgt_tk).mean()
    loss_smse = F.mse_loss(pred_sc / sc_std, tgt_sc / sc_std)

    y = torch.zeros_like(pred_sc)
    y.scatter_(1, tgt_tk, 1.0)

    if mode == "abs_bce":
        cal_in = cal_alpha.clamp(min=1.0, max=20.0) * ((pred_sc - tgt_sc.mean()) / sc_std) + cal_beta
        loss_bce = F.binary_cross_entropy_with_logits(cal_in, y)
        return 0.8 * loss_smse + 1.0 * loss_kl + 0.35 * loss_ce + 1.5 * loss_bce

    margin = row_relative_margin(pred_sc, TOP_K)
    cal_in = cal_alpha.clamp(min=1.0, max=25.0) * (margin / sc_std) + cal_beta
    loss_mbce = F.binary_cross_entropy_with_logits(cal_in, y)

    if mode == "margin_bce":
        return 0.6 * loss_smse + 1.0 * loss_kl + 0.35 * loss_ce + 2.5 * loss_mbce

    bce_el = F.binary_cross_entropy_with_logits(cal_in, y, reduction="none")
    if miss_mask is not None:
        w_e = torch.where(miss_mask, torch.tensor(2.0, device=pred_sc.device), torch.tensor(1.0, device=pred_sc.device))
        loss_wbce = (bce_el * w_e.unsqueeze(0)).mean() / w_e.mean()
    else:
        loss_wbce = loss_mbce

    neg_sc = pred_sc.masked_fill(y > 0.5, -1e4)
    hard_neg = torch.topk(neg_sc, 16, dim=-1).values
    pos_sc = torch.gather(pred_sc, 1, tgt_tk)
    min_pos = pos_sc.min(dim=-1, keepdim=True).values
    loss_rank = F.softplus((hard_neg - min_pos) / sc_std + 0.25).mean()
    return 0.5 * loss_smse + 0.9 * loss_kl + 0.30 * loss_ce + 2.5 * loss_wbce + 0.25 * loss_rank


def _average_precision_binary(scores: np.ndarray, labels: np.ndarray) -> float:
    """Compute exact average precision (PR-AUC) over flattened binary labels."""
    order = np.argsort(-scores, kind="mergesort")
    y = labels[order]
    n_pos = int(y.sum())
    if n_pos == 0:
        return 0.0
    tp = np.cumsum(y, dtype=np.float64)
    prec = tp / np.arange(1, len(y) + 1, dtype=np.float64)
    return float((prec * y).sum() / n_pos)


def _precision_at_recall(scores: np.ndarray, labels: np.ndarray, target_recall: float) -> float:
    order = np.argsort(-scores, kind="mergesort")
    y = labels[order]
    n_pos = int(y.sum())
    if n_pos == 0:
        return 0.0
    tp = np.cumsum(y, dtype=np.float64)
    idx = int(np.searchsorted(tp, target_recall * n_pos, side="left"))
    idx = min(idx, len(y) - 1)
    return float(tp[idx] / float(idx + 1))


@torch.no_grad()
def _fit_calibration_platt(
    scores_val: torch.Tensor,
    topk_val: torch.Tensor,
) -> tuple[float, float]:
    """Fit bounded 2-parameter Platt calibration sigmoid(alpha * score + beta)."""
    device = scores_val.device
    y = torch.zeros_like(scores_val)
    y.scatter_(1, topk_val, 1.0)
    mu = float(scores_val.mean().item())
    sd = max(float(scores_val.std().item()), 1e-3)
    z = (scores_val - mu) / sd
    a_z = torch.tensor(2.0, device=device, requires_grad=True)
    b_z = torch.tensor(-4.0, device=device, requires_grad=True)
    with torch.enable_grad():
        opt = torch.optim.Adam([a_z, b_z], lr=0.15)
        for _ in range(120):
            opt.zero_grad()
            loss = F.binary_cross_entropy_with_logits(a_z.clamp(0.1, 10.0) * z + b_z, y)
            loss.backward()
            opt.step()
    a_val = float(a_z.detach().clamp(0.1, 10.0).item())
    b_val = float(b_z.detach().item())
    alpha = a_val / sd
    beta = b_val - alpha * mu
    return alpha, beta


@torch.no_grad()
def evaluate_horizon(
    scores_val: torch.Tensor,
    topk_val: torch.Tensor,
    scores_test: torch.Tensor,
    topk_test: torch.Tensor,
    seq_ids_test: np.ndarray,
    vram_resident_mask: np.ndarray,
    *,
    alpha_beta: tuple[float, float] | None = None,
) -> dict[str, Any]:
    """Compute top-16 recall, VRAM-miss PR-AUC/Precision@Recall, and W=4 FP-vs-coverage."""
    p16 = torch.topk(scores_test, 16, dim=-1).indices
    m16_rec = float((p16.unsqueeze(-1) == topk_test.unsqueeze(1)).any(dim=1).float().sum(-1).mean().item() / TOP_K)

    if alpha_beta is None:
        alpha, beta = _fit_calibration_platt(scores_val, topk_val)
    else:
        alpha, beta = alpha_beta

    raw_test = scores_test.float().cpu().numpy()
    probs_test = torch.sigmoid(alpha * scores_test.float() + beta).cpu().numpy()
    tk_np = topk_test.cpu().numpy()
    N, E = raw_test.shape
    y_bin = np.zeros((N, E), dtype=np.uint8)
    rows = np.arange(N)[:, None]
    y_bin[rows, tk_np] = 1

    miss_cols = ~vram_resident_mask
    miss_scores = raw_test[:, miss_cols].reshape(-1)
    miss_y = y_bin[:, miss_cols].reshape(-1)
    miss_pr_auc = _average_precision_binary(miss_scores, miss_y)
    miss_p_r50 = _precision_at_recall(miss_scores, miss_y, 0.50)
    miss_p_r65 = _precision_at_recall(miss_scores, miss_y, 0.65)
    miss_p_r75 = _precision_at_recall(miss_scores, miss_y, 0.75)

    w_sim = 4
    surv = np.array(SURV_W[:w_sim], dtype=np.float32)[:, None]
    u_scores_list = []
    u_labels_list = []
    for seq_id in np.unique(seq_ids_test):
        idxs = np.where(seq_ids_test == seq_id)[0]
        for start in range(0, len(idxs) - w_sim + 1, w_sim):
            sl = idxs[start : start + w_sim]
            p_win = probs_test[sl][:, miss_cols].astype(np.float64)
            p_union = 1.0 - np.prod(1.0 - surv * p_win, axis=0)
            y_union = (y_bin[sl][:, miss_cols].sum(axis=0) > 0).astype(np.uint8)
            u_scores_list.append(p_union)
            u_labels_list.append(y_union)
    u_sc = np.concatenate(u_scores_list)
    u_y = np.concatenate(u_labels_list)
    n_true_miss_w4 = float(u_y.sum())

    order = np.argsort(-u_sc, kind="mergesort")
    uy_sorted = u_y[order]
    tp_cum = np.cumsum(uy_sorted, dtype=np.float64)
    fp_cum = np.cumsum(1 - uy_sorted, dtype=np.float64)
    fp_ratio = fp_cum / max(n_true_miss_w4, 1.0)

    def _cov_at_fp(max_fp_ratio: float) -> tuple[float, float]:
        ok = np.where(fp_ratio <= max_fp_ratio)[0]
        if len(ok) == 0:
            return 0.0, 1.0
        k = int(ok[-1])
        return float(tp_cum[k] / max(n_true_miss_w4, 1.0)), float(u_sc[order[k]])

    cov_fp05, tau_fp05 = _cov_at_fp(0.05)
    cov_fp10, tau_fp10 = _cov_at_fp(0.10)
    cov_fp15, tau_fp15 = _cov_at_fp(0.15)
    w4_pr_auc = _average_precision_binary(u_sc, u_y)

    return {
        "m16_rec": round(m16_rec, 5),
        "miss_pr_auc": round(miss_pr_auc, 5),
        "miss_p_r50": round(miss_p_r50, 5),
        "miss_p_r65": round(miss_p_r65, 5),
        "miss_p_r75": round(miss_p_r75, 5),
        "w4_pr_auc": round(w4_pr_auc, 5),
        "w4_cov_at_5pct_fp": round(cov_fp05, 5),
        "w4_tau_at_5pct_fp": round(tau_fp05, 4),
        "w4_cov_at_10pct_fp": round(cov_fp10, 5),
        "w4_tau_at_10pct_fp": round(tau_fp10, 4),
        "w4_cov_at_15pct_fp": round(cov_fp15, 5),
        "calib_alpha": round(alpha, 4),
        "calib_beta": round(beta, 4),
    }


def _build_tp1_decoder(snapshot: Path, extents_dir: Path, prefill_cap: int, device: torch.device, log: Any):
    from hyperflare_recipes.components.parallel import TensorParallelShard
    from hyperflare_recipes.components.tiered_moe_offload import (
        TieredExpertExtentPacker,
        TieredMoeConfig,
    )
    from hyperflare_recipes.recipes.glm53.pool import ContinuationPool
    from hyperflare_recipes.recipes.glm53.stack import DecoderScratch, PreparedDecoder
    from hyperflare_recipes.recipes.glm53.state import DecoderMetadata
    from hyperflare_recipes.recipes.glm53.weights import ModelWeights
    from ignition.preparation.checkpoint import inspect_indexed_checkpoint
    from ignition.preparation.scratch import ScratchArena
    from ignition.preparation.tuning import RecordedPreparationSession

    ext_meta = json.loads((extents_dir / "extents_manifest.json").read_text())

    class _CapturingPacker(TieredExpertExtentPacker):
        def __init__(self, cfg: TieredMoeConfig) -> None:
            super().__init__(cfg)
            self.shared_prepared: Any = None

        def ingest_layer(self, layer_idx: int, prepared: Any, *, device: torch.device) -> Any:
            if layer_idx == 0:
                self.shared_prepared = prepared
            return super().ingest_layer(layer_idx, prepared, device=device)

    tiered_cfg = TieredMoeConfig(
        num_layers=NUM_MOE_LAYERS,
        num_experts=NUM_EXPERTS,
        hidden_size=HIDDEN_SIZE,
        intermediate_size=2048,
        top_k=TOP_K,
        extents_dir=extents_dir,
        predictor_mode="none",
        is_sigmoid_router=True,
    )
    packer = _CapturingPacker(tiered_cfg)
    shard = TensorParallelShard(0, 1)
    manifest = inspect_indexed_checkpoint(snapshot)
    weights = ModelWeights.load(
        manifest,
        device,
        shard=shard,
        progress=None,
        mtp=False,
        language_model_only=True,
        tiered_packer=packer,
    )
    assert packer.shared_prepared is not None
    shared_prepared = packer.shared_prepared
    new_layers = list(weights.layers)
    for moe_l in range(NUM_MOE_LAYERS):
        lw = new_layers[FIRST_MOE_LAYER + moe_l]
        new_layers[FIRST_MOE_LAYER + moe_l] = replace(
            lw, mlp=replace(lw.mlp, experts=shared_prepared)
        )
    weights = replace(weights, layers=tuple(new_layers))

    blocks = max(4, (prefill_cap + 255) // 256)
    pool = ContinuationPool.allocate(weights.tree.config.text_config.layer_types, 1, 2, blocks * 2, device)
    arena = ScratchArena(device)
    with RecordedPreparationSession(
        device=device,
        checkpoint=snapshot.name,
        workload_schema=f"glm53-tp1-c{prefill_cap}",
        numerical_policy="default",
        coordinator=None,
        autotune_effort="off",
    ) as session:
        session.register_scratch(arena)
        meta = DecoderMetadata.allocate(prefill_cap, 1, blocks, device)
        scratch = DecoderScratch.allocate(prefill_cap, blocks, "prefill", device, shard=shard, sample_rows=1)
        decoder = PreparedDecoder(
            weights,
            scratch,
            pool.decoder,
            meta,
            mode="prefill",
            runtime=None,
            vocabulary_runtime=None,
            coordinator=None,
            session=session,
            name="prefill_capture",
            workspace=arena,
            sample=False,
        )
        decoder.functional(session=session)
        session.tune()
        arena.release_preparation()
        session.freeze()
    log(f"prepared TP1 decoder (cap={prefill_cap}, vram={torch.cuda.memory_allocated(device)/(1024**3):.2f} GiB)")
    return weights, packer, shared_prepared._impl, decoder, meta, blocks, ext_meta
