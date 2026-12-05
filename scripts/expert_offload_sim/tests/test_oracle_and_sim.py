# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the offline working-set oracle, horizon predictors, and 3-tier simulator."""

from __future__ import annotations

import numpy as np

from scripts.expert_offload_sim.oracle import (
    HardwareProfile,
    belady_min_misses,
    compute_three_tier_oracle,
    mattson_reuse_curve,
    solve_nonuniform_allocation,
)
from scripts.expert_offload_sim.predictors import (
    evaluate_direct_router_projection,
    evaluate_low_rank_residual_probes,
    evaluate_markov_coactivation,
    evaluate_token_ngram_predictor,
)
from scripts.expert_offload_sim.sim import SimPolicy, simulate_three_tier


def _naive_lru_misses(seq: np.ndarray, cap: int) -> int:
    if cap <= 0:
        return int(seq.shape[0])
    cache: list[int] = []
    misses = 0
    for x in seq:
        val = int(x)
        if val in cache:
            cache.remove(val)
            cache.append(val)
        else:
            misses += 1
            if len(cache) >= cap:
                cache.pop(0)
            cache.append(val)
    return misses


def test_mattson_matches_exact_lru_for_every_capacity():
    rng = np.random.default_rng(7)
    num_experts = 16
    seq = rng.choice(num_experts, size=300, p=np.linspace(1.0, 0.1, num_experts) / np.linspace(1.0, 0.1, num_experts).sum())
    curve = mattson_reuse_curve(seq, num_experts)
    assert curve.shape == (num_experts + 1,)
    for cap in range(num_experts + 1):
        assert int(curve[cap]) == _naive_lru_misses(seq, cap), f"mismatch at cap={cap}"


def test_belady_min_dominates_lru_and_handles_initial_resident():
    # Classic cyclic thrashing sequence of length 5 over capacity 3:
    # LRU misses every access after cold start; Belady MIN hits repeatedly.
    seq = np.array([0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3], dtype=np.int32)
    lru_m = int(mattson_reuse_curve(seq, 4)[3])
    belady_m = belady_min_misses(seq, 4, 3)
    assert belady_m < lru_m
    assert belady_m == 6  # 4 cold misses + 2 capacity replacements over 12 accesses

    warm_m = belady_min_misses(seq, 4, 3, initial_resident=np.array([0, 1, 2]))
    assert warm_m < belady_m


def test_nonuniform_knapsack_beats_uniform_on_skewed_layers():
    # Layer 0 needs only 2 slots to drop misses to 0; Layer 1 needs 6 slots.
    curves = np.array(
        [
            [100, 40, 0, 0, 0, 0, 0, 0, 0],
            [100, 90, 80, 65, 45, 20, 0, 0, 0],
        ],
        dtype=np.int64,
    )
    alloc, total_m = solve_nonuniform_allocation(curves, total_slots=8)
    assert alloc.tolist() == [2, 6]
    assert total_m == 0
    uniform_m = int(curves[0, 4] + curves[1, 4])
    assert total_m < uniform_m


def test_exclusive_oracle_strictly_reduces_nvme_misses_vs_inclusive():
    rng = np.random.default_rng(13)
    num_experts = 16
    probs = 1.0 / (np.arange(1, num_experts + 1) ** 0.8)
    probs /= probs.sum()
    topk = np.zeros((200, 4, 2), dtype=np.int32)
    for t in range(200):
        for l in range(4):
            topk[t, l] = rng.choice(num_experts, size=2, replace=False, p=probs)
    hw = HardwareProfile(
        slab_bytes=16 << 20,
        pcie_gb_s=50.0,
        pcie_fixed_us=5.0,
        nvme_gb_s=12.0,
        nvme_fixed_us=50.0,
        nvme_max_qd=16,
        doorbell_us=2.0,
        compute_overlap_penalty=0.05,
        pcie_nvme_contention=0.10,
        layer_compute_us=(200.0,) * 4,
    )
    bounds = compute_three_tier_oracle(
        topk,
        num_experts=num_experts,
        vram_slots_per_layer=np.array([4, 4, 4, 4]),
        ram_slots_per_layer=np.array([4, 4, 4, 4]),
        hw=hw,
    )
    assert bounds.nvme_misses_exclusive < bounds.nvme_misses_inclusive
    assert bounds.exclusive_nvme_reduction_pct > 0.0
    assert bounds.ceiling_tok_s_exclusive_oracle >= bounds.ceiling_tok_s_inclusive_oracle


def test_predictors_recover_correlated_routing_signal():
    rng = np.random.default_rng(99)
    t_total, layers, h_dim, num_experts, k = 160, 6, 32, 12, 2
    # Slowly drifting residual stream across layers so W[l+k] @ h_l is predictive.
    h0 = rng.standard_normal((t_total, h_dim)).astype(np.float32)
    hidden = np.zeros((t_total, layers, h_dim), dtype=np.float32)
    hidden[:, 0, :] = h0
    for l in range(1, layers):
        hidden[:, l, :] = 0.85 * hidden[:, l - 1, :] + 0.15 * rng.standard_normal((t_total, h_dim))

    router_w = rng.standard_normal((layers, num_experts, h_dim)).astype(np.float32)
    topk = np.zeros((t_total, layers, k), dtype=np.int32)
    for l in range(layers):
        logits = hidden[:, l, :] @ router_w[l].T
        topk[:, l, :] = np.argpartition(-logits, k - 1, axis=1)[:, :k]

    proj = evaluate_direct_router_projection(hidden, topk, router_w, horizons=(1, 2), budgets=(2, 4))
    assert proj[0].horizon == 1 and proj[0].mean_recall > 0.65

    probes = evaluate_low_rank_residual_probes(
        hidden[:100], topk[:100], hidden[100:], topk[100:], num_experts, horizons=(1, 2), budgets=(4,), rank=16
    )
    assert probes[0].mean_recall > 0.55

    markov = evaluate_markov_coactivation(topk[:100], topk[100:], num_experts, horizons=(1,), budgets=(4,))
    assert markov[0].mean_cond_entropy_bits is not None
    assert markov[0].mean_recall > 0.30

    tokens = np.arange(t_total, dtype=np.int32) % 20
    tok_pred = evaluate_token_ngram_predictor(tokens[:100], topk[:100], tokens[100:], topk[100:], num_experts, budgets=(4,))
    assert len(tok_pred) == 1


def test_simulator_exclusive_and_tier_aware_prefetch_improve_throughput():
    rng = np.random.default_rng(5)
    num_experts = 24
    layers = 8
    steps = 80
    probs = 1.0 / (np.arange(1, num_experts + 1) ** 0.7)
    probs /= probs.sum()
    topk = np.zeros((steps, layers, 2), dtype=np.int32)
    for s in range(steps):
        for l in range(layers):
            topk[s, l] = rng.choice(num_experts, size=2, replace=False, p=probs)

    hw = HardwareProfile(
        slab_bytes=12 << 20,
        pcie_gb_s=50.0,
        pcie_fixed_us=5.0,
        nvme_gb_s=10.0,
        nvme_fixed_us=60.0,
        nvme_max_qd=16,
        doorbell_us=2.0,
        compute_overlap_penalty=0.05,
        pcie_nvme_contention=0.10,
        layer_compute_us=(220.0,) * layers,
    )
    v_slots = np.full(layers, 6, dtype=np.int32)
    r_slots = np.full(layers, 6, dtype=np.int32)

    inc_reactive = simulate_three_tier(
        topk, num_experts, v_slots, r_slots, hw,
        SimPolicy(name="inclusive_reactive", exclusive_ram=False, dma_prefetch_m=0, nvme_warm_m=0),
    )
    exc_reactive = simulate_three_tier(
        topk, num_experts, v_slots, r_slots, hw,
        SimPolicy(name="exclusive_reactive", exclusive_ram=True, dma_prefetch_m=0, nvme_warm_m=0),
    )
    exc_pred = simulate_three_tier(
        topk, num_experts, v_slots, r_slots, hw,
        SimPolicy(
            name="exclusive_tier_aware_pred",
            exclusive_ram=True,
            tier_aware_prefetch=True,
            dma_horizon_layers=2,
            nvme_horizon_layers=6,
            dma_prefetch_m=3,
            nvme_warm_m=3,
            prefetch_recall=0.85,
            prefetch_precision=0.70,
        ),
    )

    assert exc_reactive.nvme_misses < inc_reactive.nvme_misses
    assert exc_reactive.tok_per_s > inc_reactive.tok_per_s
    assert exc_pred.tok_per_s > exc_reactive.tok_per_s
    assert exc_pred.prefetch_on_time > 0
