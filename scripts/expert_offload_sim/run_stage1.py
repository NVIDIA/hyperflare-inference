# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Stage 1 driver: run offline oracle, horizon predictability audit, and 3-tier simulator on Stage 0 captures."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import numpy as np

from scripts.expert_offload_sim.oracle import (
    HardwareProfile,
    compute_three_tier_oracle,
    mattson_reuse_curve,
    solve_nonuniform_allocation,
    step_unique_stream,
)
from scripts.expert_offload_sim.predictors import (
    _adapt_hidden_for_target_layer,
    _apply_routing_score,
    evaluate_direct_router_projection,
    evaluate_low_rank_residual_probes,
    evaluate_markov_coactivation,
    evaluate_residual_router_adapter,
    evaluate_token_ngram_predictor,
)
from scripts.expert_offload_sim.sim import SimPolicy, simulate_three_tier


def build_predictor_plans(
    hidden: np.ndarray,
    router_weights: np.ndarray,
    pre_moe_norm: np.ndarray | None,
    router_biases: np.ndarray | None,
    horizon: int,
    budget_m: int,
    routing_fn: str = "softmax",
    hidden_is_post_norm: bool = False,
) -> list[list[list[int]]]:
    """Generate actual per-step per-layer expert prediction lists from direct router projection."""
    t_len, num_layers, _ = hidden.shape
    w32 = router_weights.astype(np.float32, copy=False)
    plans: list[list[list[int]]] = [[[] for _ in range(num_layers)] for _ in range(t_len)]
    if budget_m <= 0 or horizon <= 0:
        return plans
    for tl in range(horizon, num_layers):
        src_l = tl - horizon
        h_src = _adapt_hidden_for_target_layer(
            hidden[:, src_l, :], src_l, tl, pre_moe_norm, hidden_is_post_norm
        )
        logits = h_src @ w32[tl].T
        bias = router_biases[tl] if router_biases is not None else None
        scores = _apply_routing_score(logits, bias, routing_fn=routing_fn)
        m = min(budget_m, scores.shape[1])
        top_idx = np.argpartition(-scores, m - 1, axis=1)[:, :m]
        for t in range(t_len):
            row = top_idx[t]
            order = row[np.argsort(-scores[t, row])]
            plans[t][tl] = [int(x) for x in order]
    return plans


def analyze_trace_bundle(
    *,
    name: str,
    topk_ids: np.ndarray,
    token_ids: np.ndarray,
    steps: np.ndarray | None,
    num_experts: int,
    hw: HardwareProfile,
    vram_fractions: tuple[float, ...] = (0.10, 0.20, 0.35),
    ram_fractions: tuple[float, ...] = (0.25, 0.50),
    hidden: np.ndarray | None = None,
    hidden_topk_ids: np.ndarray | None = None,
    router_weights: np.ndarray | None = None,
    pre_moe_norm: np.ndarray | None = None,
    router_biases: np.ndarray | None = None,
    routing_fn: str = "softmax",
    hidden_is_post_norm: bool = False,
    run_predictors: bool = True,
) -> dict:
    """Run complete Stage 1 oracle, knapsack, predictor audit, and simulator sweep on one trace set."""
    num_tokens, num_layers, top_k = topk_ids.shape
    curves = np.zeros((num_layers, num_experts + 1), dtype=np.int64)
    for l in range(num_layers):
        stream = step_unique_stream(topk_ids[:, l, :], steps)
        curves[l] = mattson_reuse_curve(stream, num_experts)

    oracle_rows = []
    sim_rows = []
    for vf in vram_fractions:
        total_v_slots = max(num_layers, int(round(num_layers * num_experts * vf)))
        uni_v = np.full(num_layers, max(1, int(round(num_experts * vf))), dtype=np.int32)
        knap_v, knap_lru_m = solve_nonuniform_allocation(curves, total_v_slots, min_slots_per_layer=2)
        uni_lru_m = sum(int(curves[l, uni_v[l]]) for l in range(num_layers))
        knap_gain_pct = (1.0 - knap_lru_m / max(uni_lru_m, 1)) * 100.0

        for rf in ram_fractions:
            total_r_slots = max(num_layers, int(round(num_layers * num_experts * rf)))
            uni_r = np.full(num_layers, max(1, int(round(num_experts * rf))), dtype=np.int32)
            knap_r, _ = solve_nonuniform_allocation(curves, total_r_slots, min_slots_per_layer=2)

            ob_uni = compute_three_tier_oracle(topk_ids, num_experts, uni_v, uni_r, hw, steps=steps)
            ob_knap = compute_three_tier_oracle(topk_ids, num_experts, knap_v, knap_r, hw, steps=steps)
            oracle_rows.append(
                {
                    "vram_frac": vf,
                    "ram_frac": rf,
                    "knapsack_lru_miss_reduction_pct": round(knap_gain_pct, 2),
                    "uniform_oracle": asdict(ob_uni),
                    "knapsack_oracle": asdict(ob_knap),
                    "knapsack_vram_min_max": [int(knap_v.min()), int(knap_v.max())],
                    "knapsack_vram_per_layer": [int(x) for x in knap_v],
                }
            )

            # Compare inclusive vs exclusive reactive and bypass-vs-promote on uniform and knapsack splits.
            for label, v_alloc, r_alloc in [("uniform", uni_v, uni_r), ("knapsack", knap_v, knap_r)]:
                for pol in [
                    SimPolicy(name=f"{label}_inclusive_reactive", exclusive_ram=False, bypass_vram_on_cold=False),
                    SimPolicy(name=f"{label}_exclusive_reactive", exclusive_ram=True, bypass_vram_on_cold=False),
                    SimPolicy(name=f"{label}_exclusive_bypass", exclusive_ram=True, bypass_vram_on_cold=True, admission_threshold=2),
                ]:
                    res = simulate_three_tier(topk_ids, num_experts, v_alloc, r_alloc, hw, pol, steps=steps)
                    sim_rows.append({"vram_frac": vf, "ram_frac": rf, "slice": "full", **asdict(res)})

    # Horizon predictability audit.
    split = max(1, int(num_tokens * 0.65))
    pred_summary: dict[str, list[dict]] = {}
    budgets = tuple(sorted(set([top_k, min(num_experts, int(top_k * 1.5)), min(num_experts, top_k * 2)])))
    if run_predictors:
        pred_summary["markov"] = [
            asdict(m) for m in evaluate_markov_coactivation(topk_ids[:split], topk_ids[split:], num_experts, budgets=budgets)
        ]
        pred_summary["token_lookup"] = [
            asdict(m) for m in evaluate_token_ngram_predictor(token_ids[:split], topk_ids[:split], token_ids[split:], topk_ids[split:], num_experts, budgets=budgets)
        ]

    if hidden is not None and router_weights is not None:
        h_topk = hidden_topk_ids if hidden_topk_ids is not None else topk_ids
        h_n = min(hidden.shape[0], h_topk.shape[0])
        h_split = max(1, int(h_n * 0.5))
        if run_predictors:
            pred_summary["direct_router_proj_raw"] = [
                asdict(m)
                for m in evaluate_direct_router_projection(
                    hidden[h_split:h_n],
                    h_topk[h_split:h_n],
                    router_weights,
                    pre_moe_norm_weights=None,
                    router_biases=router_biases,
                    routing_fn=routing_fn,
                    hidden_is_post_norm=hidden_is_post_norm,
                    budgets=budgets,
                    label="direct_router_proj_raw",
                )
            ]
            if pre_moe_norm is not None:
                pred_summary["direct_router_proj_renorm"] = [
                    asdict(m)
                    for m in evaluate_direct_router_projection(
                        hidden[h_split:h_n],
                        h_topk[h_split:h_n],
                        router_weights,
                        pre_moe_norm_weights=pre_moe_norm,
                        router_biases=router_biases,
                        routing_fn=routing_fn,
                        hidden_is_post_norm=hidden_is_post_norm,
                        budgets=budgets,
                        label="direct_router_proj_renorm",
                    )
                ]
            pred_summary["residual_router_adapter_r32"] = [
                asdict(m)
                for m in evaluate_residual_router_adapter(
                    hidden[:h_split],
                    hidden[h_split:h_n],
                    h_topk[h_split:h_n],
                    router_weights,
                    pre_moe_norm_weights=None,
                    router_biases=router_biases,
                    routing_fn=routing_fn,
                    hidden_is_post_norm=hidden_is_post_norm,
                    budgets=budgets,
                    rank=32,
                )
            ]
            pred_summary["low_rank_probe_r64"] = [
                asdict(m)
                for m in evaluate_low_rank_residual_probes(
                    hidden[:h_split],
                    h_topk[:h_split],
                    hidden[h_split:h_n],
                    h_topk[h_split:h_n],
                    num_experts,
                    budgets=budgets,
                    rank=64,
                )
            ]

        # Pick best zero-weight norm mode (raw vs renorm) at k=2 for simulation.
        use_norm = None
        if pre_moe_norm is not None and "direct_router_proj_renorm" in pred_summary:
            raw_k2 = [x["mean_recall"] for x in pred_summary["direct_router_proj_raw"] if x["horizon"] == 2 and x["budget_m"] == budgets[-1]]
            ren_k2 = [x["mean_recall"] for x in pred_summary["direct_router_proj_renorm"] if x["horizon"] == 2 and x["budget_m"] == budgets[-1]]
            if ren_k2 and raw_k2 and ren_k2[0] > raw_k2[0]:
                use_norm = pre_moe_norm

        eval_h = hidden[h_split:h_n]
        eval_topk = h_topk[h_split:h_n]
        eval_steps = None if hidden_topk_ids is not None else (steps[h_split:h_n] if steps is not None else None)
        for vf in vram_fractions:
            knap_v, _ = solve_nonuniform_allocation(curves, max(num_layers, int(round(num_layers * num_experts * vf))), min_slots_per_layer=2)
            for rf in ram_fractions:
                knap_r, _ = solve_nonuniform_allocation(curves, max(num_layers, int(round(num_layers * num_experts * rf))), min_slots_per_layer=2)
                # Baseline reactive on the exact same eval_topk slice for apples-to-apples comparison.
                for bpol in [
                    SimPolicy(name="slice_inclusive_reactive", exclusive_ram=False, bypass_vram_on_cold=False),
                    SimPolicy(name="slice_exclusive_reactive", exclusive_ram=True, bypass_vram_on_cold=False),
                    SimPolicy(name="slice_exclusive_bypass", exclusive_ram=True, bypass_vram_on_cold=True, admission_threshold=2),
                ]:
                    bres = simulate_three_tier(eval_topk, num_experts, knap_v, knap_r, hw, bpol, steps=eval_steps)
                    sim_rows.append({"vram_frac": vf, "ram_frac": rf, "slice": "hidden_eval", **asdict(bres)})

                for k_dma, k_nvme, m_dma, m_nvme in [
                    (1, 4, top_k, top_k * 2),
                    (2, 6, top_k, top_k * 2),
                    (2, 8, int(top_k * 1.5), top_k * 2),
                    (4, 8, top_k, top_k * 2),
                ]:
                    dma_plans = build_predictor_plans(
                        eval_h, router_weights, use_norm, router_biases, k_dma, m_dma,
                        routing_fn=routing_fn, hidden_is_post_norm=hidden_is_post_norm,
                    )
                    nvme_plans = build_predictor_plans(
                        eval_h, router_weights, use_norm, router_biases, k_nvme, m_nvme,
                        routing_fn=routing_fn, hidden_is_post_norm=hidden_is_post_norm,
                    )
                    for tier_aware in (False, True):
                        pol = SimPolicy(
                            name=f"real_router_proj_k{k_dma}_{k_nvme}_m{m_dma}_{m_nvme}_ta{int(tier_aware)}",
                            exclusive_ram=True,
                            tier_aware_prefetch=tier_aware,
                            bypass_vram_on_cold=True,
                            admission_threshold=2,
                            dma_horizon_layers=k_dma,
                            nvme_horizon_layers=k_nvme,
                            dma_prefetch_m=m_dma,
                            nvme_warm_m=m_nvme,
                        )
                        res = simulate_three_tier(
                            eval_topk, num_experts, knap_v, knap_r, hw, pol,
                            steps=eval_steps, dma_predictions=dma_plans, nvme_predictions=nvme_plans,
                        )
                        sim_rows.append({"vram_frac": vf, "ram_frac": rf, "slice": "hidden_eval", **asdict(res)})

    return {
        "name": name,
        "num_tokens": num_tokens,
        "num_layers": num_layers,
        "num_experts": num_experts,
        "top_k": top_k,
        "hardware": asdict(hw),
        "oracle_bounds": oracle_rows,
        "simulations": sim_rows,
        "predictors": pred_summary,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Stage 1 offline oracle, predictability audit, and 3-tier simulator.")
    parser.add_argument("--config", type=Path, required=True, help="JSON config describing hardware profile and trace paths.")
    parser.add_argument("--output", type=Path, required=True, help="Output JSON report path.")
    args = parser.parse_args()

    cfg = json.loads(args.config.read_text())
    hw = HardwareProfile(**{
        **cfg["hardware"],
        "layer_compute_us": tuple(cfg["hardware"]["layer_compute_us"]),
    })
    trace_dir = Path(cfg["trace_dir"])
    topk = np.load(trace_dir / cfg["topk_file"])
    tokens = np.load(trace_dir / cfg["tokens_file"])
    steps = np.load(trace_dir / cfg["steps_file"]) if cfg.get("steps_file") else None
    hidden = np.load(trace_dir / cfg["hidden_file"]) if cfg.get("hidden_file") else None
    hidden_topk = np.load(trace_dir / cfg["hidden_topk_file"]) if cfg.get("hidden_topk_file") else None
    router_w = np.load(trace_dir / cfg["router_weights_file"]) if cfg.get("router_weights_file") else None
    norm_w = np.load(trace_dir / cfg["pre_moe_norm_file"]) if cfg.get("pre_moe_norm_file") else None
    biases = np.load(trace_dir / cfg["router_biases_file"]) if cfg.get("router_biases_file") else None

    report = analyze_trace_bundle(
        name=cfg["name"],
        topk_ids=topk,
        token_ids=tokens,
        steps=steps,
        num_experts=int(cfg["num_experts"]),
        hw=hw,
        vram_fractions=tuple(cfg.get("vram_fractions", (0.10, 0.20, 0.35))),
        ram_fractions=tuple(cfg.get("ram_fractions", (0.25, 0.50))),
        hidden=hidden,
        hidden_topk_ids=hidden_topk,
        router_weights=router_w,
        pre_moe_norm=norm_w,
        router_biases=biases,
        routing_fn=cfg.get("routing_fn", "softmax"),
        hidden_is_post_norm=bool(cfg.get("hidden_is_post_norm", False)),
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2))
    print(f"Wrote Stage 1 report to {args.output}")


if __name__ == "__main__":
    main()
