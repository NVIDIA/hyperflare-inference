# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Cycle-accurate 42-layer PCIe Gen5 + NVMe timeline simulator for GLM-5.3-Flash-NVFP4.

Replays real held-out autoregressive decode trajectories (ood_decode test_dec) across
all 42 MoE layers with exact knapsack VRAM/RAM partitioning, LRU eviction, horizon-pinned
prefetch slots, demand-first PCIe Gen5 DMA queue (49.2 GB/s), and NVMe io_uring queue
(5.9 GB/s). Compares k=1 vs k=2 vs two-horizon (k=2 + k=1) cascade and sweeps calibrated
row-relative top-8 margin thresholds tau before locking in the CUDA kernel and live export.
"""

from __future__ import annotations

import argparse
from collections import OrderedDict
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from scripts.expert_offload_sim.capture_glm53_traces import NUM_EXPERTS, NUM_MOE_LAYERS
from scripts.expert_offload_sim.shadow_recur_common import _fit_calibration_platt

SLAB_BYTES = 14_184_448  # 13.527 MiB packed NVFP4 slab for GLM-5.3
SURV_W = (1.0, 0.72, 0.52, 0.37, 0.27, 0.20, 0.15, 0.12)


class LayerCache:
    """Exact mirror of tiered_moe_offload.cu per-layer inclusive LRU VRAM + RAM caches."""

    def __init__(self, vcap: int, rcap: int, prio: np.ndarray) -> None:
        self.vcap = vcap
        self.rcap = rcap
        # OrderedDict: key = expert_id, value = (ready_time_ms, pin_step)
        self.vram: OrderedDict[int, tuple[float, int]] = OrderedDict()
        self.ram: OrderedDict[int, float] = OrderedDict()
        for e in prio[:vcap].tolist():
            self.vram[int(e)] = (0.0, 0)
        for e in prio[:rcap].tolist():
            self.ram[int(e)] = 0.0

    def evict_vram(self, step: int) -> None:
        if len(self.vram) < self.vcap:
            return
        # Evict oldest unpinned slot
        for k, (_rt, pin) in list(self.vram.items()):
            if pin < step:
                del self.vram[k]
                return
        # Fallback: pop oldest
        self.vram.popitem(last=False)

    def evict_ram(self, active_set: set[int]) -> None:
        if len(self.ram) < self.rcap:
            return
        for k in list(self.ram.keys()):
            if k not in active_set:
                del self.ram[k]
                return
        self.ram.popitem(last=False)


def simulate_policy(
    *,
    ids_test: list[np.ndarray],        # 42 arrays of [N_test, 8]
    seq_test: np.ndarray,              # [N_test]
    knap_weights: np.ndarray,          # [42]
    prio_order: np.ndarray,            # [42, 288]
    probs_k1: dict[int, np.ndarray] | None,   # layer -> [N_test, 288] calibrated P(e in top_8)
    probs_k2: dict[int, np.ndarray] | None,
    probs_k4: dict[int, np.ndarray] | None,
    vram_gb: float,
    ram_gb: float,
    w_spec: int = 4,
    tau_k1: float = 0.45,
    tau_k2: float = 0.45,
    tau_k4: float = 0.42,
    cap_dma: int = 12,
    cap_nvme: int = 8,
    pcie_gbps: float = 49.2,
    nvme_gbps: float = 5.9,
    base_layer_ms: float = 0.55,       # Attention + Norms + Shared + b12x MoE compute per layer (W=4)
    bypass_reserved_slots: int = 128,
) -> dict[str, Any]:
    total_vram_slots = max(0, int((vram_gb * (1 << 30)) // SLAB_BYTES) - bypass_reserved_slots)
    total_ram_slots = int((ram_gb * (1 << 30)) // SLAB_BYTES) if ram_gb > 0 else 0

    # Knapsack slot allocation across 42 layers (exact match to tiered_moe_init_kernel)
    v_alloc = np.clip(np.round(knap_weights * total_vram_slots).astype(int), 0, NUM_EXPERTS)
    r_alloc = np.clip(np.round(knap_weights * total_ram_slots).astype(int), 0, NUM_EXPERTS) if total_ram_slots > 0 else np.zeros(NUM_MOE_LAYERS, dtype=int)
    if total_ram_slots >= NUM_MOE_LAYERS * NUM_EXPERTS:
        r_alloc[:] = NUM_EXPERTS

    caches = [LayerCache(int(v_alloc[l]), int(r_alloc[l]), prio_order[l]) for l in range(NUM_MOE_LAYERS)]
    h2d_slab_ms = (SLAB_BYTES / (pcie_gbps * 1e9)) * 1000.0   # ~0.288 ms per 13.5 MiB slab
    nvme_slab_ms = (SLAB_BYTES / (nvme_gbps * 1e9)) * 1000.0  # ~2.404 ms per 13.5 MiB slab

    # Build W-token speculative windows respecting sequence boundaries
    windows: list[np.ndarray] = []
    for sid in np.unique(seq_test):
        idxs = np.where(seq_test == sid)[0]
        for s in range(0, len(idxs) - w_spec + 1, w_spec):
            windows.append(idxs[s : s + w_spec])

    surv = np.array(SURV_W[:w_spec], dtype=np.float64)[:, None]

    # Timeline clocks
    gpu_t = 0.0
    pcie_free_t = 0.0
    nvme_free_t = 0.0
    step_clock = 10

    total_active = 0
    vram_hits = 0
    pref_hits = 0
    ram_demands = 0
    nvme_demands = 0
    h2d_pref_issued = 0
    d2h_warm_issued = 0
    d2d_pref_issued = 0
    total_wait_ms = 0.0

    def _schedule_dma(start_t: float, from_ram: bool) -> float:
        nonlocal pcie_free_t, nvme_free_t
        if from_ram:
            t0 = max(start_t, pcie_free_t)
            t1 = t0 + h2d_slab_ms
            pcie_free_t = t1
            return t1
        # Disk -> Dev: serializes through NVMe queue + PCIe
        tn0 = max(start_t, nvme_free_t)
        tn1 = tn0 + nvme_slab_ms
        nvme_free_t = tn1
        tp0 = max(tn1, pcie_free_t)
        tp1 = tp0 + h2d_slab_ms
        pcie_free_t = tp1
        return tp1

    def _schedule_d2h(start_t: float) -> float:
        nonlocal nvme_free_t
        t0 = max(start_t, nvme_free_t)
        t1 = t0 + nvme_slab_ms
        nvme_free_t = t1
        return t1

    def _issue_prefetch(tl: int, p_mat: np.ndarray, tau: float, is_nvme: bool, cap: int, cur_t: float) -> None:
        nonlocal h2d_pref_issued, d2h_warm_issued, d2d_pref_issued
        c = caches[tl]
        has_ram = c.rcap > 0
        if is_nvme:
            if not has_ram or c.rcap >= NUM_EXPERTS:
                return
        else:
            if c.vcap <= 0:
                return
        # Union probability across W speculative tokens
        p_u = 1.0 - np.prod(1.0 - surv * p_mat.astype(np.float64), axis=0)
        cand = np.where(p_u >= tau)[0]
        if len(cand) == 0:
            return
        order = cand[np.argsort(-p_u[cand])]
        picked = 0
        for e in order.tolist():
            if picked >= cap:
                break
            if e in c.vram:
                continue
            if not is_nvme:
                if has_ram and e not in c.ram:
                    continue
                from_ram = (e in c.ram and c.ram[e] <= cur_t)
                if has_ram and not from_ram:
                    continue
                ready_t = _schedule_dma(cur_t, from_ram=from_ram)
                c.evict_vram(step_clock)
                c.vram[e] = (ready_t, step_clock + 5)
                # Put prefetched cold entries at LRU head so false positives expire right after target layer!
                c.vram.move_to_end(e, last=False)
                if from_ram:
                    h2d_pref_issued += 1
                    c.ram.move_to_end(e, last=True)
                else:
                    d2d_pref_issued += 1
                picked += 1
            else:
                if e in c.ram:
                    continue
                ready_t = _schedule_d2h(cur_t)
                c.evict_ram(set())
                c.ram[e] = ready_t
                c.ram.move_to_end(e, last=True)
                d2h_warm_issued += 1
                picked += 1

    # Warmup first 40 windows so caches reach steady state before measuring
    warmup_n = min(40, len(windows) // 5)
    t_meas_start = 0.0
    m_bytes_h2d_0 = 0
    m_bytes_d2d_0 = 0
    m_bytes_d2h_0 = 0
    m_wait_0 = 0.0

    for wi, sl in enumerate(windows):
        if wi == warmup_n:
            t_meas_start = gpu_t
            m_bytes_h2d_0 = (ram_demands + h2d_pref_issued) * SLAB_BYTES
            m_bytes_d2d_0 = (nvme_demands + d2d_pref_issued) * SLAB_BYTES
            m_bytes_d2h_0 = d2h_warm_issued * SLAB_BYTES
            m_wait_0 = total_wait_ms

        for l in range(NUM_MOE_LAYERS):
            step_clock += 1
            c = caches[l]
            active_e = np.unique(ids_test[l][sl]).tolist()
            active_set = set(active_e)
            total_active += len(active_e)

            # 1. Demand resolution (fires BEFORE predictor, highest priority!)
            wait_until = gpu_t
            for e in active_e:
                if e in c.vram:
                    ready_t, pin = c.vram[e]
                    if ready_t <= gpu_t:
                        vram_hits += 1
                    else:
                        pref_hits += 1
                        wait_until = max(wait_until, ready_t)
                    c.vram[e] = (ready_t, step_clock)
                    c.vram.move_to_end(e, last=True)
                    if e in c.ram:
                        c.ram.move_to_end(e, last=True)
                else:
                    in_ram = (e in c.ram)
                    if in_ram:
                        ram_demands += 1
                        start_t = max(gpu_t, c.ram[e])
                        ready_t = _schedule_dma(start_t, from_ram=True)
                        c.ram.move_to_end(e, last=True)
                    else:
                        nvme_demands += 1
                        ready_t = _schedule_dma(gpu_t, from_ram=False)
                        if c.rcap > 0:
                            c.evict_ram(active_set)
                            c.ram[e] = ready_t
                            c.ram.move_to_end(e, last=True)
                    wait_until = max(wait_until, ready_t)
                    if c.vcap > 0:
                        c.evict_vram(step_clock)
                        c.vram[e] = (ready_t, step_clock)
                        c.vram.move_to_end(e, last=True)

            # 2. Asynchronous predictor fires concurrently on auxiliary stream at gpu_t (+0.05ms kernel latency)
            pred_t = gpu_t + 0.05
            if probs_k2 is not None and l in probs_k2 and (l + 2) < NUM_MOE_LAYERS:
                _issue_prefetch(l + 2, probs_k2[l][sl], tau_k2, is_nvme=False, cap=cap_dma, cur_t=pred_t)
            if probs_k1 is not None and l in probs_k1 and (l + 1) < NUM_MOE_LAYERS:
                _issue_prefetch(l + 1, probs_k1[l][sl], tau_k1, is_nvme=False, cap=cap_dma, cur_t=pred_t)
            if probs_k4 is not None and l in probs_k4 and (l + 4) < NUM_MOE_LAYERS:
                _issue_prefetch(l + 4, probs_k4[l][sl], tau_k4, is_nvme=True, cap=cap_nvme, cur_t=pred_t)

            # 3. Wait for Layer l demand transfers + execute Layer l compute
            stall = max(0.0, wait_until - gpu_t)
            total_wait_ms += stall
            gpu_t = wait_until + base_layer_ms

    meas_wins = len(windows) - warmup_n
    meas_ms = gpu_t - t_meas_start
    # Typical GLM-5.3 MTP acceptance at W=4 is ~2.75 accepted tokens per step (1 + 1.75 draft accepted)
    acc_toks_per_step = {1: 1.0, 2: 1.78, 3: 2.35, 4: 2.75, 6: 3.15}.get(w_spec, 2.75)
    meas_toks = meas_wins * acc_toks_per_step
    ms_per_step = meas_ms / max(meas_wins, 1)
    tok_per_s = meas_toks / (meas_ms / 1000.0)
    h2d_gb = ((ram_demands + h2d_pref_issued) * SLAB_BYTES - m_bytes_h2d_0) / 1e9
    d2d_gb = ((nvme_demands + d2d_pref_issued) * SLAB_BYTES - m_bytes_d2d_0) / 1e9
    d2h_gb = (d2h_warm_issued * SLAB_BYTES - m_bytes_d2h_0) / 1e9
    gb_per_tok = (h2d_gb + d2d_gb) / max(meas_toks, 1.0)
    wait_ms_step = (total_wait_ms - m_wait_0) / max(meas_wins, 1)
    return {
        "tok_per_s": round(tok_per_s, 2),
        "ms_per_step": round(ms_per_step, 1),
        "wait_ms_step": round(wait_ms_step, 1),
        "gb_per_tok": round(gb_per_tok, 3),
        "h2d_gb": round(h2d_gb, 2),
        "d2d_gb": round(d2d_gb, 2),
        "d2h_gb": round(d2h_gb, 2),
        "eff_bw_gbps": round((h2d_gb + d2d_gb) / (meas_ms / 1000.0), 1),
    }


def calibrate_scores_dict(
    val_map: dict[int, torch.Tensor],
    test_map: dict[int, torch.Tensor],
    ids_val: list[torch.Tensor],
    k_off: int,
) -> dict[int, np.ndarray]:
    out: dict[int, np.ndarray] = {}
    for l, vt in val_map.items():
        tl = min(l + k_off, NUM_MOE_LAYERS - 1)
        a, b = _fit_calibration_platt(vt.float().cuda(), ids_val[tl])
        out[l] = torch.sigmoid(a * test_map[l].float().cuda() + b).cpu().numpy()
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", type=Path, default=Path("/data/flare-offload-research/traces/glm53_1m"))
    p.add_argument("--k1-scores", type=Path, required=True, help="OOD scores .pt from best k=1/k=4 Round B model")
    p.add_argument("--k2-scores", type=Path, required=True, help="OOD scores .pt from best k=2/k=4 Round B model (B8)")
    p.add_argument("--unroll-scores", type=Path, default=None, help="OOD scores .pt from unrolled k1+k2+k4 model (B5/B6)")
    args = p.parse_args()

    tr_dir = args.data_dir / "train_shards"
    ood_dir = args.data_dir / "ood_decode"
    knap_w = np.load(tr_dir / "knapsack_layer_weights.npy")
    prio = np.load(tr_dir / "knapsack_priority_order.npy")
    seq_ids = np.load(ood_dir / "seq_ids.npy")
    uniq = np.unique(seq_ids)
    val_seqs = set(uniq[: len(uniq) // 2].tolist())
    is_val = np.array([int(s) in val_seqs for s in seq_ids], dtype=bool)
    is_test = ~is_val
    seq_test = seq_ids[is_test]

    ids_val = [torch.from_numpy(np.load(ood_dir / f"ids_L{l:02d}.npy")[is_val]).long().cuda() for l in range(NUM_MOE_LAYERS)]
    ids_test = [np.load(ood_dir / f"ids_L{l:02d}.npy")[is_test] for l in range(NUM_MOE_LAYERS)]

    s1 = torch.load(args.k1_scores, map_location="cpu", weights_only=True)
    s2 = torch.load(args.k2_scores, map_location="cpu", weights_only=True)
    p1 = calibrate_scores_dict(s1["v1"], s1["t1"], ids_val, 1)
    p4 = calibrate_scores_dict(s1["v4"], s1["t4"], ids_val, 4)
    p2_b8 = calibrate_scores_dict(s2["v1"], s2["t1"], ids_val, 2)
    p4_b8 = calibrate_scores_dict(s2["v4"], s2["t4"], ids_val, 4)

    p1_u = p2_u = p4_u = None
    if args.unroll_scores is not None and args.unroll_scores.exists():
        su = torch.load(args.unroll_scores, map_location="cpu", weights_only=True)
        p1_u = calibrate_scores_dict(su["v1"], su["t1"], ids_val, 1)
        p2_u = calibrate_scores_dict(su["v2"], su["t2"], ids_val, 2)
        p4_u = calibrate_scores_dict(su["v4"], su["t4"], ids_val, 4)

    for vram, ram in ((52.0, 160.0), (58.0, 160.0), (52.0, 64.0), (32.0, 64.0), (52.0, 0.0)):
        print(f"\n================ SIMULATED LIVE TIMELINE: {vram:.0f}G VRAM / {ram:.0f}G RAM (W=4) ================")
        configs = [
            ("none (demand-only)",             None, None, None, 0.45, 0.45),
            ("k=2 (B8) tau=0.40",              None, p2_b8, p4_b8, 0.45, 0.40),
            ("k=2 (B8) tau=0.45",              None, p2_b8, p4_b8, 0.45, 0.45),
            ("k=2 (B8) tau=0.52",              None, p2_b8, p4_b8, 0.45, 0.52),
            ("k=1 (best) tau=0.38",            p1, None, p4, 0.38, 0.45),
            ("k=1 (best) tau=0.45",            p1, None, p4, 0.45, 0.45),
            ("k=1 (best) tau=0.52",            p1, None, p4, 0.52, 0.45),
            ("k=1 (best) tau=0.60",            p1, None, p4, 0.60, 0.45),
        ]
        if p1_u is not None and p2_u is not None:
            configs.extend([
                ("cascade k2@0.65 + k1@0.45",  p1_u, p2_u, p4_u, 0.45, 0.65),
                ("cascade k2@0.60 + k1@0.50",  p1_u, p2_u, p4_u, 0.50, 0.60),
                ("cascade k2@0.70 + k1@0.52",  p1_u, p2_u, p4_u, 0.52, 0.70),
            ])
        for label, pk1, pk2, pk4, t1, t2 in configs:
            r = simulate_policy(
                ids_test=ids_test, seq_test=seq_test, knap_weights=knap_w, prio_order=prio,
                probs_k1=pk1, probs_k2=pk2, probs_k4=pk4,
                vram_gb=vram, ram_gb=ram, w_spec=4, tau_k1=t1, tau_k2=t2,
                tau_k4=0.42 if ram > 0 else 0.52,
            )
            print(
                f"  {label:28s} | {r['tok_per_s']:5.2f} tok/s ({r['ms_per_step']:5.1f} ms/step, wait={r['wait_ms_step']:5.1f} ms) | "
                f"{r['gb_per_tok']:.3f} GB/tok | BW={r['eff_bw_gbps']:4.1f} GB/s | H2D={r['h2d_gb']:5.1f}G D2D={r['d2d_gb']:4.1f}G D2H={r['d2h_gb']:4.1f}G"
            )


if __name__ == "__main__":
    main()
