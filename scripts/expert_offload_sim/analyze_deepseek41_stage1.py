# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Stage-1 routing skew, knapsack allocation, direct projection baseline, and TP2 timeline sim for DeepSeek-V4.1-Flash."""

from __future__ import annotations

import argparse
from collections import OrderedDict
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

NUM_LAYERS = 40
NUM_EXPERTS = 384
TOP_K = 6
SLAB_BYTES_TP2 = 9_400_320  # 8.96484375 MiB per expert per TP2 rank (I_local=1152, MXFP4 QMMA_REPACKED)
SURV_W = (1.0, 0.80, 0.64, 0.51, 0.41, 0.33, 0.26, 0.21)


def _average_precision(scores: np.ndarray, labels: np.ndarray) -> float:
    order = np.argsort(-scores, kind="mergesort")
    y = labels[order]
    n_pos = int(y.sum())
    if n_pos == 0:
        return 0.0
    tp = np.cumsum(y, dtype=np.float64)
    prec = tp / np.arange(1, len(y) + 1, dtype=np.float64)
    return float((prec * y).sum() / n_pos)


def _precision_at_recall(scores: np.ndarray, labels: np.ndarray, target_rec: float) -> float:
    order = np.argsort(-scores, kind="mergesort")
    y = labels[order]
    n_pos = int(y.sum())
    if n_pos == 0:
        return 0.0
    tp = np.cumsum(y, dtype=np.float64)
    idx = min(int(np.searchsorted(tp, target_rec * n_pos, side="left")), len(y) - 1)
    return float(tp[idx] / float(idx + 1))


def compute_knapsack(
    train_ids: np.ndarray,
    total_vram_slots: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute per-layer frequency priority order and exact greedy marginal-gain knapsack weights."""
    L, E = NUM_LAYERS, NUM_EXPERTS
    counts = np.zeros((L, E), dtype=np.int64)
    for l in range(L):
        flat = train_ids[:, l, :].reshape(-1)
        flat = flat[(flat >= 0) & (flat < E)]
        counts[l] = np.bincount(flat, minlength=E)
    probs = counts.astype(np.float64) / np.maximum(counts.sum(axis=1, keepdims=True), 1)
    prio_order = np.argsort(-probs, axis=1).astype(np.int32)
    sorted_probs = np.take_along_axis(probs, prio_order, axis=1)

    # Exact greedy knapsack (concave marginal gains across experts sorted descending per layer!)
    alloc = np.zeros(L, dtype=np.int32)
    flat_gains = []
    for l in range(L):
        for r in range(E):
            flat_gains.append((sorted_probs[l, r], l))
    flat_gains.sort(key=lambda x: -x[0])
    budget = max(0, min(total_vram_slots, L * E))
    for _, l in flat_gains[:budget]:
        alloc[l] += 1
    weights = alloc.astype(np.float32) / max(float(alloc.sum()), 1.0)
    return prio_order, weights, alloc


class LayerCache:
    def __init__(self, vcap: int, rcap: int, prio: np.ndarray) -> None:
        self.vcap = vcap
        self.rcap = rcap
        self.vram: OrderedDict[int, tuple[float, int]] = OrderedDict()
        self.ram: OrderedDict[int, float] = OrderedDict()
        for e in prio[:vcap].tolist():
            self.vram[int(e)] = (0.0, 0)
        for e in prio[:rcap].tolist():
            self.ram[int(e)] = 0.0

    def evict_vram(self, step: int) -> None:
        if len(self.vram) < self.vcap:
            return
        for k, (_rt, pin) in list(self.vram.items()):
            if pin < step:
                del self.vram[k]
                return
        self.vram.popitem(last=False)

    def evict_ram(self, active_set: set[int]) -> None:
        if len(self.ram) < self.rcap:
            return
        for k in list(self.ram.keys()):
            if k not in active_set:
                del self.ram[k]
                return
        self.ram.popitem(last=False)


def simulate_tp2_timeline(
    *,
    ids_test: np.ndarray,             # [N, L, K]
    req_test: np.ndarray,             # [N]
    knap_weights: np.ndarray,         # [L]
    prio_order: np.ndarray,           # [L, E]
    probs_dma: dict[int, np.ndarray] | None,
    probs_nvme: dict[int, np.ndarray] | None,
    k_dma: int = 1,
    k_nvme: int = 4,
    vram_gib: float = 68.0,
    ram_gib: float = 68.0,
    w_spec: int = 1,
    acc_toks_per_step: float = 1.0,
    tau_dma: float = 0.40,
    tau_nvme: float = 0.35,
    cap_dma: int = 12,
    cap_nvme: int = 12,
    pcie_gibs: float = 52.81,         # Measured NODE pair (0,4) per-GPU concurrent H2D DMA
    nvme_gibs: float = 2.95,          # Per-rank share of RAID-0 NVMe (~5.9 GiB/s / 2)
    base_layer_ms: float = 0.45,
    bypass_slots: int = 128,
) -> dict[str, Any]:
    total_vram_slots = max(0, int((vram_gib * (1 << 30)) // SLAB_BYTES_TP2) - bypass_slots)
    total_ram_slots = int((ram_gib * (1 << 30)) // SLAB_BYTES_TP2) if ram_gib > 0 else 0
    v_alloc = np.clip(np.round(knap_weights * total_vram_slots).astype(int), 0, NUM_EXPERTS)
    if total_ram_slots >= NUM_LAYERS * NUM_EXPERTS:
        r_alloc = np.full(NUM_LAYERS, NUM_EXPERTS, dtype=int)
    elif total_ram_slots > 0:
        r_alloc = np.clip(np.round(knap_weights * total_ram_slots).astype(int), 0, NUM_EXPERTS)
    else:
        r_alloc = np.zeros(NUM_LAYERS, dtype=int)

    caches = [LayerCache(int(v_alloc[l]), int(r_alloc[l]), prio_order[l]) for l in range(NUM_LAYERS)]
    h2d_slab_ms = (SLAB_BYTES_TP2 / (pcie_gibs * (1 << 30))) * 1000.0
    nvme_slab_ms = (SLAB_BYTES_TP2 / (nvme_gibs * (1 << 30))) * 1000.0

    windows: list[np.ndarray] = []
    for rid in np.unique(req_test):
        idxs = np.where(req_test == rid)[0]
        for s in range(0, len(idxs) - w_spec + 1, w_spec):
            windows.append(idxs[s : s + w_spec])

    surv = np.array(SURV_W[:w_spec], dtype=np.float64)[:, None]
    gpu_t = pcie_free_t = nvme_free_t = 0.0
    step_clock = 10

    total_active = vram_hits = pref_hits = ram_demands = nvme_demands = 0
    h2d_pref_issued = d2h_warm_issued = d2d_pref_issued = 0
    total_wait_ms = 0.0

    def _sched_dma(start_t: float, from_ram: bool) -> float:
        nonlocal pcie_free_t, nvme_free_t
        if from_ram:
            t1 = max(start_t, pcie_free_t) + h2d_slab_ms
            pcie_free_t = t1
            return t1
        tn1 = max(start_t, nvme_free_t) + nvme_slab_ms
        nvme_free_t = tn1
        tp1 = max(tn1, pcie_free_t) + h2d_slab_ms
        pcie_free_t = tp1
        return tp1

    def _sched_d2h(start_t: float) -> float:
        nonlocal nvme_free_t
        t1 = max(start_t, nvme_free_t) + nvme_slab_ms
        nvme_free_t = t1
        return t1

    def _issue(tl: int, p_mat: np.ndarray, tau: float, is_nvme: bool, cap: int, cur_t: float) -> None:
        nonlocal h2d_pref_issued, d2h_warm_issued, d2d_pref_issued
        c = caches[tl]
        has_ram = c.rcap > 0
        if is_nvme:
            if not has_ram or c.rcap >= NUM_EXPERTS:
                return
        elif c.vcap <= 0:
            return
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
                ready_t = _sched_dma(cur_t, from_ram=from_ram)
                c.evict_vram(step_clock)
                c.vram[e] = (ready_t, step_clock + 5)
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
                ready_t = _sched_d2h(cur_t)
                c.evict_ram(set())
                c.ram[e] = ready_t
                c.ram.move_to_end(e, last=True)
                d2h_warm_issued += 1
                picked += 1

    warmup_n = min(32, len(windows) // 5)
    t0 = 0.0
    w0 = 0.0
    act0 = vh0 = ph0 = rd0 = nd0 = 0
    for wi, sl in enumerate(windows):
        if wi == warmup_n:
            t0, w0 = gpu_t, total_wait_ms
            act0, vh0, ph0, rd0, nd0 = total_active, vram_hits, pref_hits, ram_demands, nvme_demands
        for l in range(NUM_LAYERS):
            step_clock += 1
            c = caches[l]
            active_e = np.unique(ids_test[sl, l, :]).tolist()
            active_set = set(active_e)
            total_active += len(active_e)
            wait_until = gpu_t
            for e in active_e:
                if e in c.vram:
                    rt, _ = c.vram[e]
                    if rt <= gpu_t:
                        vram_hits += 1
                    else:
                        pref_hits += 1
                        wait_until = max(wait_until, rt)
                    c.vram[e] = (rt, step_clock)
                    c.vram.move_to_end(e, last=True)
                    if e in c.ram:
                        c.ram.move_to_end(e, last=True)
                else:
                    if e in c.ram:
                        ram_demands += 1
                        rt = _sched_dma(max(gpu_t, c.ram[e]), from_ram=True)
                        c.ram.move_to_end(e, last=True)
                    else:
                        nvme_demands += 1
                        rt = _sched_dma(gpu_t, from_ram=False)
                        if c.rcap > 0:
                            c.evict_ram(active_set)
                            c.ram[e] = rt
                            c.ram.move_to_end(e, last=True)
                    wait_until = max(wait_until, rt)
                    if c.vcap > 0:
                        c.evict_vram(step_clock)
                        c.vram[e] = (rt, step_clock)
                        c.vram.move_to_end(e, last=True)

            pred_t = gpu_t + 0.04
            if probs_dma is not None and l in probs_dma and (l + k_dma) < NUM_LAYERS:
                _issue(l + k_dma, probs_dma[l][sl], tau_dma, is_nvme=False, cap=cap_dma, cur_t=pred_t)
            if probs_nvme is not None and l in probs_nvme and (l + k_nvme) < NUM_LAYERS:
                _issue(l + k_nvme, probs_nvme[l][sl], tau_nvme, is_nvme=True, cap=cap_nvme, cur_t=pred_t)

            total_wait_ms += max(0.0, wait_until - gpu_t)
            gpu_t = wait_until + base_layer_ms

    meas_wins = max(len(windows) - warmup_n, 1)
    meas_ms = max(gpu_t - t0, 1e-6)
    meas_act = max(total_active - act0, 1)
    tok_s = (meas_wins * acc_toks_per_step) / (meas_ms / 1000.0)
    return {
        "tok_per_s": round(tok_s, 2),
        "ms_per_step": round(meas_ms / meas_wins, 2),
        "wait_ms_step": round((total_wait_ms - w0) / meas_wins, 2),
        "vram_hit_pct": round(100.0 * (vram_hits - vh0) / meas_act, 2),
        "pref_hit_pct": round(100.0 * (pref_hits - ph0) / meas_act, 2),
        "ram_demand_pct": round(100.0 * (ram_demands - rd0) / meas_act, 2),
        "nvme_demand_pct": round(100.0 * (nvme_demands - nd0) / meas_act, 2),
        "h2d_pref_issued": int(h2d_pref_issued),
        "d2h_warm_issued": int(d2h_warm_issued),
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", type=Path, default=Path("/data/flare-offload-research/traces/deepseek41"))
    p.add_argument("--base-layer-ms-w1", type=float, default=0.38)
    p.add_argument("--base-layer-ms-w6", type=float, default=0.58)
    p.add_argument("--vram-gib", type=float, default=68.0)
    args = p.parse_args()

    d = args.data_dir
    train_ids = np.load(d / "train_ids.npy")
    val_ids = np.load(d / "val_decode_ids.npy")
    ood_ids = np.load(d / "ood_decode_ids.npy")
    ood_req = np.load(d / "ood_decode_req_ids.npy")
    val_hid = torch.from_numpy(np.load(d / "val_decode_hidden.npy")).view(torch.bfloat16)
    ood_hid = torch.from_numpy(np.load(d / "ood_decode_hidden.npy")).view(torch.bfloat16)
    routers = torch.load(d / "routers.pt", map_location="cpu", weights_only=True)
    gw = routers["gate_weight"].cuda()
    gb = routers["gate_bias"].cuda()

    report: dict[str, Any] = {
        "train_tokens": int(train_ids.shape[0]),
        "val_decode_tokens": int(val_ids.shape[0]),
        "ood_decode_tokens": int(ood_ids.shape[0]),
        "slab_bytes_tp2": SLAB_BYTES_TP2,
        "knapsack_sweep": {},
        "direct_projection": {},
        "timeline_sim": {},
    }

    # 1. Static VRAM hit-rate sweep: Uniform vs Knapsack on OOD decode
    for vram_gib in (60.0, 64.0, 68.0, 72.0, 76.0):
        slots = max(0, int((vram_gib * (1 << 30)) // SLAB_BYTES_TP2) - 128)
        prio, kw, alloc = compute_knapsack(train_ids, slots)
        uni_cap = min(NUM_EXPERTS, slots // NUM_LAYERS)
        hits_uni = hits_knap = total = 0
        for l in range(NUM_LAYERS):
            ids_l = ood_ids[:, l, :]
            total += ids_l.size
            u_set = set(prio[l, :uni_cap].tolist())
            k_set = set(prio[l, : int(alloc[l])].tolist())
            hits_uni += int(np.isin(ids_l, list(u_set)).sum())
            hits_knap += int(np.isin(ids_l, list(k_set)).sum())
        report["knapsack_sweep"][f"{vram_gib:.0f}GiB"] = {
            "persist_slots": slots,
            "vram_frac": round(slots / (NUM_LAYERS * NUM_EXPERTS), 4),
            "uniform_ood_hit_pct": round(100.0 * hits_uni / total, 2),
            "knapsack_ood_hit_pct": round(100.0 * hits_knap / total, 2),
            "min_layer_slots": int(alloc.min()),
            "max_layer_slots": int(alloc.max()),
        }

    # Save knapsack profile at default vram_gib
    default_slots = max(0, int((args.vram_gib * (1 << 30)) // SLAB_BYTES_TP2) - 128)
    prio_def, kw_def, alloc_def = compute_knapsack(train_ids, default_slots)
    np.save(d / "knapsack_layer_weights.npy", kw_def)
    np.save(d / "knapsack_priority_order.npy", prio_def)

    # 2. Direct zero-weight router projection baseline: sqrtsoftplus(h_l @ W_{l+k}^T) + b_{l+k}
    direct_probs: dict[int, dict[int, np.ndarray]] = {1: {}, 2: {}, 4: {}}
    oracle_probs: dict[int, dict[int, np.ndarray]] = {1: {}, 2: {}, 4: {}}
    ood_hid_gpu = ood_hid.cuda()
    for k_off in (1, 2, 4):
        m16_list, ap_list, p50_list, p65_list = [], [], [], []
        for l in range(NUM_LAYERS - k_off):
            tl = l + k_off
            lg = ood_hid_gpu[:, l].float() @ gw[tl].float().t()
            sc = F.softplus(lg).sqrt() + gb[tl].unsqueeze(0)
            sc_np = sc.cpu().numpy()
            tk = ood_ids[:, tl, :]
            p16 = np.argpartition(-sc_np, 16, axis=1)[:, :16]
            rec = np.mean([len(set(p16[i].tolist()) & set(tk[i].tolist())) / TOP_K for i in range(len(tk))])
            m16_list.append(rec)

            v_mask = np.zeros(NUM_EXPERTS, dtype=bool)
            v_mask[prio_def[tl, : int(alloc_def[tl])]] = True
            miss = ~v_mask
            y = np.zeros((len(tk), NUM_EXPERTS), dtype=np.uint8)
            y[np.arange(len(tk))[:, None], tk] = 1
            if miss.any():
                ms = sc_np[:, miss].reshape(-1)
                my = y[:, miss].reshape(-1)
                ap_list.append(_average_precision(ms, my))
                p50_list.append(_precision_at_recall(ms, my, 0.50))
                p65_list.append(_precision_at_recall(ms, my, 0.65))
            # Soft rank probability proxy for direct timeline sim
            top_kp1 = np.sort(sc_np, axis=1)[:, -(TOP_K + 1) :]
            thresh = 0.5 * (top_kp1[:, 0:1] + top_kp1[:, 1:2])
            sd = max(float(sc_np.std()), 1e-3)
            direct_probs[k_off][l] = 1.0 / (1.0 + np.exp(-np.clip(3.5 * (sc_np - thresh) / sd, -12, 12)))
            oracle_probs[k_off][l] = y.astype(np.float32)

        report["direct_projection"][f"k={k_off}"] = {
            "m16_rec_pct": round(100.0 * float(np.mean(m16_list)), 2),
            "miss_pr_auc_pct": round(100.0 * float(np.mean(ap_list)), 2),
            "miss_p_r50_pct": round(100.0 * float(np.mean(p50_list)), 2),
            "miss_p_r65_pct": round(100.0 * float(np.mean(p65_list)), 2),
        }

    # 3. Timeline simulation across 256 GiB host (RAM=72 GiB/rank, 0 NVMe) and 128 GiB host (RAM=40 GiB/rank, NVMe spill)
    for host_name, ram_gib in (("host_256g_ram72", 72.0), ("host_128g_ram40", 40.0)):
        sim_host: dict[str, Any] = {}
        for mode_name, w_spec, acc, base_ms in (
            ("decode_W1", 1, 1.0, args.base_layer_ms_w1),
            ("dspark_W6_acc3.8", 6, 3.8, args.base_layer_ms_w6),
        ):
            sim_host[mode_name] = {
                "demand_only": simulate_tp2_timeline(
                    ids_test=ood_ids, req_test=ood_req, knap_weights=kw_def, prio_order=prio_def,
                    probs_dma=None, probs_nvme=None, vram_gib=args.vram_gib, ram_gib=ram_gib,
                    w_spec=w_spec, acc_toks_per_step=acc, base_layer_ms=base_ms,
                ),
                "direct_k1": simulate_tp2_timeline(
                    ids_test=ood_ids, req_test=ood_req, knap_weights=kw_def, prio_order=prio_def,
                    probs_dma=direct_probs[1], probs_nvme=direct_probs[4], k_dma=1, k_nvme=4,
                    vram_gib=args.vram_gib, ram_gib=ram_gib, w_spec=w_spec, acc_toks_per_step=acc,
                    base_layer_ms=base_ms, tau_dma=0.45, tau_nvme=0.40,
                ),
                "direct_k2": simulate_tp2_timeline(
                    ids_test=ood_ids, req_test=ood_req, knap_weights=kw_def, prio_order=prio_def,
                    probs_dma=direct_probs[2], probs_nvme=direct_probs[4], k_dma=2, k_nvme=4,
                    vram_gib=args.vram_gib, ram_gib=ram_gib, w_spec=w_spec, acc_toks_per_step=acc,
                    base_layer_ms=base_ms, tau_dma=0.45, tau_nvme=0.40,
                ),
                "oracle_k1": simulate_tp2_timeline(
                    ids_test=ood_ids, req_test=ood_req, knap_weights=kw_def, prio_order=prio_def,
                    probs_dma=oracle_probs[1], probs_nvme=oracle_probs[4], k_dma=1, k_nvme=4,
                    vram_gib=args.vram_gib, ram_gib=ram_gib, w_spec=w_spec, acc_toks_per_step=acc,
                    base_layer_ms=base_ms, tau_dma=0.5, tau_nvme=0.5,
                ),
                "oracle_k2": simulate_tp2_timeline(
                    ids_test=ood_ids, req_test=ood_req, knap_weights=kw_def, prio_order=prio_def,
                    probs_dma=oracle_probs[2], probs_nvme=oracle_probs[4], k_dma=2, k_nvme=4,
                    vram_gib=args.vram_gib, ram_gib=ram_gib, w_spec=w_spec, acc_toks_per_step=acc,
                    base_layer_ms=base_ms, tau_dma=0.5, tau_nvme=0.5,
                ),
            }
        report["timeline_sim"][host_name] = sim_host

    out_path = d / "stage1_analysis.json"
    out_path.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
