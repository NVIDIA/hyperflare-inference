# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Microsecond-level discrete-event simulator for 3-tier (VRAM / RAM / NVMe) MoE expert offloading."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
import heapq
import numpy as np

from .oracle import HardwareProfile


@dataclass(frozen=True)
class SimPolicy:
    """Configuration for one simulated 3-tier offloading policy."""

    name: str
    exclusive_ram: bool = True            # Option B (exclusive VRAM+RAM) vs Option A (inclusive RAM)
    tier_aware_prefetch: bool = True      # Short-horizon fetches RAM hits only; long-horizon warms NVMe->RAM
    bypass_vram_on_cold: bool = True      # Execute cold misses via transient scratch until admission score passes
    admission_threshold: int = 2          # Minimum decayed hits/misses before promoting into persistent VRAM slot
    dma_horizon_layers: int = 2           # Layers ahead for RAM->VRAM prefetch
    nvme_horizon_layers: int = 8          # Layers ahead for NVMe->RAM warm (0 = disabled)
    draft_lookahead_steps: int = 0        # Whole-step speculative draft warmups ahead (0 = disabled)
    dma_prefetch_m: int = 0               # Max predicted experts prefetched per layer over PCIe
    nvme_warm_m: int = 0                  # Max predicted experts warmed per layer from NVMe
    prefetch_recall: float = 0.0          # Synthetic or measured predictor recall (used when pred_scores absent)
    prefetch_precision: float = 0.0       # Synthetic or measured predictor precision (used when pred_scores absent)
    cancel_stale_epochs: bool = True      # Drop queued prefetches whose consumer layer already passed
    closed_loop_throttle: bool = True     # Dynamically throttle prefetch m based on on-time vs wasted ratio
    max_pcie_queue: int = 8               # Backpressure cap on queued non-demand PCIe prefetches
    max_nvme_queue: int = 16              # Backpressure cap on queued non-demand NVMe warms


@dataclass(frozen=True)
class SimResult:
    """Detailed latency, throughput, hit-rate, and timeliness breakdown from one simulation run."""

    policy_name: str
    total_tokens: int
    total_steps: int
    total_accesses: int
    vram_hits: int
    ram_hits: int
    nvme_misses: int
    bypass_executions: int
    vram_promotions: int
    prefetch_on_time: int
    prefetch_late: int
    prefetch_wasted: int
    prefetch_canceled: int
    harmful_evictions: int
    compute_us: float
    exposed_pcie_stall_us: float
    exposed_nvme_stall_us: float
    total_wall_us: float
    tok_per_s: float
    pct_of_vram_ceiling: float
    pcie_bytes_total: int
    nvme_bytes_total: int
    wasted_pcie_bytes: int
    wasted_nvme_bytes: int

    @property
    def vram_hit_rate(self) -> float:
        return self.vram_hits / max(self.total_accesses, 1)

    @property
    def ram_hit_rate_on_vram_miss(self) -> float:
        vmiss = self.ram_hits + self.nvme_misses
        return self.ram_hits / max(vmiss, 1)


class _SlotCache:
    """Per-layer or global LRU/decayed-frequency slot cache."""

    def __init__(self, capacity: int, initial: list[int] | None = None):
        self.capacity = int(capacity)
        self._lru: OrderedDict[int, int] = OrderedDict()
        if initial is not None:
            for item in initial[: self.capacity]:
                self._lru[int(item)] = 1

    def __contains__(self, key: int) -> bool:
        return key in self._lru

    def __len__(self) -> int:
        return len(self._lru)

    def touch(self, key: int) -> None:
        if key in self._lru:
            self._lru.move_to_end(key)

    def insert(self, key: int) -> int | None:
        """Insert key, returning evicted key if capacity exceeded."""
        if self.capacity <= 0:
            return None
        if key in self._lru:
            self._lru.move_to_end(key)
            return None
        evicted = None
        if len(self._lru) >= self.capacity:
            evicted, _ = self._lru.popitem(last=False)
        self._lru[key] = 1
        return evicted

    def remove(self, key: int) -> bool:
        return self._lru.pop(key, None) is not None


def _group_steps(topk_ids: np.ndarray, steps: np.ndarray | None) -> list[list[list[int]]]:
    """Return ``step_demands[s][l] = list of unique expert IDs`` required at step ``s``, layer ``l``."""
    num_tokens, num_layers, _ = topk_ids.shape
    if steps is None:
        return [
            [sorted(set(int(x) for x in topk_ids[t, l])) for l in range(num_layers)]
            for t in range(num_tokens)
        ]
    grouped: list[list[list[int]]] = []
    start = 0
    while start < num_tokens:
        cur = int(steps[start])
        end = start + 1
        while end < num_tokens and int(steps[end]) == cur:
            end += 1
        layers_req = [
            sorted(set(int(x) for x in topk_ids[start:end, l].reshape(-1)))
            for l in range(num_layers)
        ]
        grouped.append(layers_req)
        start = end
    return grouped


def simulate_three_tier(
    topk_ids: np.ndarray,
    num_experts: int,
    vram_slots_per_layer: np.ndarray,
    ram_slots_per_layer: np.ndarray,
    hw: HardwareProfile,
    policy: SimPolicy,
    steps: np.ndarray | None = None,
    dma_predictions: list[list[list[int]]] | None = None,
    nvme_predictions: list[list[list[int]]] | None = None,
    warm_start: bool = True,
    seed: int = 42,
) -> SimResult:
    """Run a microsecond discrete-event simulation of 3-tier VRAM / RAM / NVMe offloading.

    Args:
        topk_ids: Raw routed experts ``[T, L, K]``.
        num_experts: Canonical expert count per layer.
        vram_slots_per_layer: Array ``[L]`` of VRAM slots per layer.
        ram_slots_per_layer: Array ``[L]`` of RAM slots per layer.
        hw: Measured hardware latency/bandwidth profile.
        policy: Offloading policy and prefetching parameters.
        steps: Optional step index per token (groups concurrent batch/speculative tokens).
        dma_predictions: Optional explicit predicted expert lists ``[S][L]`` produced at
            ``L - dma_horizon_layers`` for short-horizon PCIe prefetching.
        nvme_predictions: Optional explicit predicted expert lists ``[S][L]`` produced at
            ``L - nvme_horizon_layers`` (or previous step) for long-horizon NVMe warming.
        warm_start: Preload highest-frequency experts into VRAM/RAM before step 0.
        seed: RNG seed for synthetic recall/precision sampling when explicit predictions are omitted.
    """
    rng = np.random.default_rng(seed)
    num_tokens, num_layers, _ = topk_ids.shape
    step_demands = _group_steps(topk_ids, steps)
    num_steps = len(step_demands)

    vram_caches: list[_SlotCache] = []
    ram_caches: list[_SlotCache] = []
    for l in range(num_layers):
        vc = int(vram_slots_per_layer[l])
        rc = int(ram_slots_per_layer[l])
        if warm_start:
            counts = np.bincount(topk_ids[:, l, :].reshape(-1), minlength=num_experts)
            order = [int(x) for x in np.argsort(-counts, kind="stable")]
            v_init = order[:vc]
            r_init = order[vc : vc + rc] if policy.exclusive_ram else order[:rc]
        else:
            v_init = []
            r_init = []
        vram_caches.append(_SlotCache(vc, v_init))
        ram_caches.append(_SlotCache(rc, r_init))

    # Per-layer access frequency for admission filtering and eviction tracking.
    miss_scores = np.zeros((num_layers, num_experts), dtype=np.int32)
    recent_evicted: list[dict[int, int]] = [{} for _ in range(num_layers)]

    # Hardware resource availability clocks (in microseconds) with true priority queueing:
    # Only the currently executing transfer occupies `*_hw_busy_until`; pending prefetches live
    # in preemptible host queues so DEMAND misses always jump ahead and CANCEL_EPOCH cancels
    # unstarted prefetches before they consume PCIe or NVMe bandwidth.
    gpu_t = 0.0
    pcie_hw_busy_until = 0.0
    nvme_hw_busy_until = 0.0

    # Pending preemptible host queues: list of [issue_t, consumer_epoch, layer, expert, ready_or_none]
    # Dispatched lazily as `gpu_t` advances whenever the hardware channel becomes free.
    pending_pcie_prefetches: list[tuple[int, float, int, int, float]] = []  # (consumer_epoch, min_start_t, l, e, issue_t)
    pending_nvme_warms: list[tuple[int, float, int, int]] = []             # (consumer_epoch, issue_t, l, e)

    # In-flight or completed transfers that actually started on hardware:
    # (layer, expert) -> (ready_t, is_prefetch, consumer_epoch)
    inflight_vram: dict[tuple[int, int], tuple[float, bool, int]] = {}
    inflight_ram: dict[tuple[int, int], tuple[float, int]] = {}

    # Timeliness & throttle state per layer.
    eff_dma_m = np.full(num_layers, policy.dma_prefetch_m, dtype=np.int32)
    eff_nvme_m = np.full(num_layers, policy.nvme_warm_m, dtype=np.int32)
    layer_window_useful = np.zeros(num_layers, dtype=np.int32)
    layer_window_wasted = np.zeros(num_layers, dtype=np.int32)

    # Counters.
    total_accesses = 0
    vram_hits = 0
    ram_hits = 0
    nvme_misses = 0
    bypass_execs = 0
    vram_promotions = 0
    pref_on_time = 0
    pref_late = 0
    pref_wasted = 0
    pref_canceled = 0
    harmful_evictions = 0
    compute_us_total = 0.0
    exposed_pcie_us = 0.0
    exposed_nvme_us = 0.0
    pcie_bytes_total = 0
    nvme_bytes_total = 0
    wasted_pcie_bytes = 0
    wasted_nvme_bytes = 0

    def sample_predicted(true_set: list[int], budget_m: int) -> list[int]:
        if budget_m <= 0 or policy.prefetch_recall <= 0.0:
            return []
        picked: list[int] = []
        true_s = set(true_set)
        for e in true_set:
            if len(picked) < budget_m and rng.random() < policy.prefetch_recall:
                picked.append(e)
        if policy.prefetch_precision > 0.0 and picked:
            desired_total = min(budget_m, max(len(picked), int(round(len(picked) / policy.prefetch_precision))))
            while len(picked) < desired_total:
                cand = int(rng.integers(0, num_experts))
                if cand not in true_s and cand not in picked:
                    picked.append(cand)
        return picked

    def start_nvme_hw(start_t: float) -> float:
        nonlocal nvme_hw_busy_until, nvme_bytes_total
        begin = max(start_t, nvme_hw_busy_until)
        concurrent_pcie = pcie_hw_busy_until > begin
        bw = hw.nvme_gb_s * 1e9 * (1.0 - (hw.pcie_nvme_contention if concurrent_pcie else 0.0))
        wire_us = (hw.slab_bytes / max(bw, 1.0)) * 1e6
        # Pipelined io_uring queue: controller serializes bandwidth (`wire_us`) while hiding
        # per-I/O submission/NAND fixed latency (`nvme_fixed_us`) across in-flight queue depth.
        nvme_hw_busy_until = begin + wire_us
        finish = nvme_hw_busy_until + hw.nvme_fixed_us
        nvme_bytes_total += hw.slab_bytes
        return finish

    def start_pcie_hw(start_t: float) -> float:
        nonlocal pcie_hw_busy_until, pcie_bytes_total
        begin = max(start_t, pcie_hw_busy_until)
        concurrent_nvme = nvme_hw_busy_until > begin
        bw = hw.pcie_gb_s * 1e9 * (1.0 - (hw.pcie_nvme_contention if concurrent_nvme else 0.0))
        wire_us = (hw.slab_bytes / max(bw, 1.0)) * 1e6
        pcie_hw_busy_until = begin + wire_us
        finish = pcie_hw_busy_until + hw.pcie_fixed_us
        pcie_bytes_total += hw.slab_bytes
        return finish

    def pump_background_queues(until_t: float, cur_epoch: int) -> None:
        """Dispatch pending background NVMe warms and PCIe prefetches into idle hardware slack up to ``until_t``."""
        nonlocal pref_canceled
        # Drop expired items before dispatching anything onto hardware.
        if policy.cancel_stale_epochs:
            kept_n = []
            for item in pending_nvme_warms:
                if item[0] < cur_epoch:
                    pref_canceled += 1
                else:
                    kept_n.append(item)
            pending_nvme_warms[:] = kept_n
            kept_p = []
            for item in pending_pcie_prefetches:
                if item[0] < cur_epoch:
                    pref_canceled += 1
                else:
                    kept_p.append(item)
            pending_pcie_prefetches[:] = kept_p

        # Dispatch NVMe warms earliest-consumer-first while hardware becomes idle before until_t.
        pending_nvme_warms.sort(key=lambda x: (x[0], x[1]))
        idx = 0
        while idx < len(pending_nvme_warms) and nvme_hw_busy_until < until_t:
            ce, issue_t, l, e = pending_nvme_warms[idx]
            if issue_t >= until_t:
                idx += 1
                continue
            pending_nvme_warms.pop(idx)
            if e in vram_caches[l] or e in ram_caches[l] or (l, e) in inflight_ram:
                continue
            fin = start_nvme_hw(issue_t)
            inflight_ram[(l, e)] = (fin, ce)

        # Dispatch PCIe prefetches earliest-consumer-first while hardware becomes idle before until_t.
        pending_pcie_prefetches.sort(key=lambda x: (x[0], x[1]))
        idx = 0
        while idx < len(pending_pcie_prefetches) and pcie_hw_busy_until < until_t:
            ce, min_start_t, l, e, issue_t = pending_pcie_prefetches[idx]
            # Refresh min_start_t if expert finished arriving in RAM via inflight_ram.
            if (l, e) in inflight_ram:
                min_start_t = max(min_start_t, inflight_ram[(l, e)][0])
            start_at = max(min_start_t, pcie_hw_busy_until)
            if start_at >= until_t:
                idx += 1
                continue
            pending_pcie_prefetches.pop(idx)
            if e in vram_caches[l] or (l, e) in inflight_vram:
                continue
            fin = start_pcie_hw(start_at)
            inflight_vram[(l, e)] = (fin, True, ce)

    def promote_vram(l: int, e: int, epoch: int) -> None:
        nonlocal vram_promotions
        evicted = vram_caches[l].insert(e)
        vram_promotions += 1
        if policy.exclusive_ram:
            ram_caches[l].remove(e)
            if evicted is not None:
                recent_evicted[l][evicted] = epoch
                ram_caches[l].insert(evicted)
        elif evicted is not None:
            recent_evicted[l][evicted] = epoch

    for s in range(num_steps):
        if policy.draft_lookahead_steps > 0 and policy.nvme_warm_m > 0:
            target_s = s + policy.draft_lookahead_steps
            if target_s < num_steps:
                for l in range(num_layers):
                    preds = (
                        nvme_predictions[target_s][l][: int(eff_nvme_m[l])]
                        if nvme_predictions is not None
                        else sample_predicted(step_demands[target_s][l], int(eff_nvme_m[l]))
                    )
                    for e in preds:
                        if e in vram_caches[l] or e in ram_caches[l] or (l, e) in inflight_ram:
                            continue
                        if len(pending_nvme_warms) >= policy.max_nvme_queue:
                            break
                        pending_nvme_warms.append(((target_s * num_layers) + l, gpu_t + hw.doorbell_us, l, e))

        for l in range(num_layers):
            epoch = s * num_layers + l

            # 1. Advance background hardware queues up to current gpu_t and drop stale prefetches.
            pump_background_queues(gpu_t, epoch)
            if policy.cancel_stale_epochs:
                stale_v = [k for k, (rt, is_p, ce) in inflight_vram.items() if is_p and ce < epoch]
                for k in stale_v:
                    rt, _, _ = inflight_vram.pop(k)
                    pref_wasted += 1
                    wasted_pcie_bytes += hw.slab_bytes
                    layer_window_wasted[k[0]] += 1
                stale_r = [k for k, (rt, ce) in inflight_ram.items() if ce < epoch]
                for k in stale_r:
                    rt, _ = inflight_ram.pop(k)
                    if rt <= gpu_t:
                        ram_caches[k[0]].insert(k[1])
                    wasted_nvme_bytes += hw.slab_bytes

            # 2. Enqueue lookahead prefetches into preemptible host priority queues.
            if policy.dma_horizon_layers > 0 and eff_dma_m[l] > 0:
                tl = l + policy.dma_horizon_layers
                ts = s
                if tl >= num_layers:
                    tl -= num_layers
                    ts += 1
                if ts < num_steps:
                    t_epoch = ts * num_layers + tl
                    preds = (
                        dma_predictions[ts][tl][: int(eff_dma_m[tl])]
                        if dma_predictions is not None
                        else sample_predicted(step_demands[ts][tl], int(eff_dma_m[tl]))
                    )
                    for e in preds:
                        if e in vram_caches[tl] or (tl, e) in inflight_vram:
                            continue
                        in_ram = e in ram_caches[tl]
                        ram_ready_t = gpu_t + hw.doorbell_us
                        if not in_ram and (tl, e) in inflight_ram:
                            ram_ready_t = max(ram_ready_t, inflight_ram[(tl, e)][0])
                            in_ram = True
                        if policy.tier_aware_prefetch and not in_ram:
                            continue
                        if len(pending_pcie_prefetches) >= policy.max_pcie_queue:
                            break
                        if not in_ram:
                            if len(pending_nvme_warms) < policy.max_nvme_queue:
                                pending_nvme_warms.append((t_epoch, gpu_t + hw.doorbell_us, tl, e))
                            continue
                        pending_pcie_prefetches.append((t_epoch, ram_ready_t, tl, e, gpu_t + hw.doorbell_us))

            if policy.nvme_horizon_layers > 0 and eff_nvme_m[l] > 0:
                tl = l + policy.nvme_horizon_layers
                ts = s
                while tl >= num_layers:
                    tl -= num_layers
                    ts += 1
                if ts < num_steps:
                    t_epoch = ts * num_layers + tl
                    preds = (
                        nvme_predictions[ts][tl][: int(eff_nvme_m[tl])]
                        if nvme_predictions is not None
                        else sample_predicted(step_demands[ts][tl], int(eff_nvme_m[tl]))
                    )
                    for e in preds:
                        if e in vram_caches[tl] or e in ram_caches[tl] or (tl, e) in inflight_ram:
                            continue
                        if len(pending_nvme_warms) >= policy.max_nvme_queue:
                            break
                        pending_nvme_warms.append((t_epoch, gpu_t + hw.doorbell_us, tl, e))

            # Immediately launch background work if hardware is idle right now.
            pump_background_queues(gpu_t + 1e-6, epoch)

            # 3. Consume actual routed experts for layer l (DEMAND preempts queued prefetches).
            demands = step_demands[s][l]
            layer_wait_pcie = 0.0
            layer_wait_nvme = 0.0
            layer_ready_t = gpu_t

            for e in demands:
                total_accesses += 1
                if e in recent_evicted[l] and (epoch - recent_evicted[l][e]) <= num_layers * 4:
                    harmful_evictions += 1
                    recent_evicted[l].pop(e, None)

                # Materialize any in-flight NVMe warmup for (l, e).
                if (l, e) in inflight_ram:
                    rt_ram, _ = inflight_ram.pop((l, e))
                    ram_caches[l].insert(e)
                    if rt_ram <= gpu_t:
                        # Arrived on time in RAM! Treat as RAM hit (or check inflight_vram below).
                        pass
                    else:
                        # Still reading from NVMe: wait remaining NVMe time, then DEMAND PCIe DMA.
                        layer_wait_nvme = max(layer_wait_nvme, rt_ram - gpu_t)
                        fin_dma = start_pcie_hw(rt_ram)
                        layer_wait_pcie = max(layer_wait_pcie, fin_dma - rt_ram)
                        layer_ready_t = max(layer_ready_t, fin_dma)
                        nvme_misses += 1
                        miss_scores[l, e] += 1
                        if not policy.bypass_vram_on_cold or miss_scores[l, e] >= policy.admission_threshold:
                            promote_vram(l, e, epoch)
                        else:
                            bypass_execs += 1
                        continue

                if e in vram_caches[l]:
                    vram_hits += 1
                    vram_caches[l].touch(e)
                    continue

                if (l, e) in inflight_vram:
                    rt_vram, _, _ = inflight_vram.pop((l, e))
                    ram_hits += 1
                    if rt_vram <= gpu_t:
                        pref_on_time += 1
                        layer_window_useful[l] += 1
                    else:
                        pref_late += 1
                        layer_window_useful[l] += 1
                        layer_wait_pcie = max(layer_wait_pcie, rt_vram - gpu_t)
                        layer_ready_t = max(layer_ready_t, rt_vram)
                    miss_scores[l, e] += 1
                    if not policy.bypass_vram_on_cold or miss_scores[l, e] >= policy.admission_threshold:
                        promote_vram(l, e, epoch)
                    else:
                        bypass_execs += 1
                    continue

                # Unpredicted DEMAND miss — preempts all pending queued prefetches immediately.
                miss_scores[l, e] += 1
                if e in ram_caches[l]:
                    ram_hits += 1
                    ram_caches[l].touch(e)
                    start_dma = gpu_t + hw.doorbell_us
                    fin_dma = start_pcie_hw(start_dma)
                    layer_wait_pcie = max(layer_wait_pcie, fin_dma - gpu_t)
                    layer_ready_t = max(layer_ready_t, fin_dma)
                else:
                    nvme_misses += 1
                    start_io = gpu_t + hw.doorbell_us
                    fin_io = start_nvme_hw(start_io)
                    ram_caches[l].insert(e)
                    fin_dma = start_pcie_hw(fin_io)
                    layer_wait_nvme = max(layer_wait_nvme, fin_io - gpu_t)
                    layer_wait_pcie = max(layer_wait_pcie, fin_dma - fin_io)
                    layer_ready_t = max(layer_ready_t, fin_dma)

                if not policy.bypass_vram_on_cold or miss_scores[l, e] >= policy.admission_threshold:
                    promote_vram(l, e, epoch)
                else:
                    bypass_execs += 1

            # 4. Execute layer compute; pump background queues across the layer's compute window.
            gpu_t = max(gpu_t, layer_ready_t)
            exposed_pcie_us += layer_wait_pcie
            exposed_nvme_us += layer_wait_nvme
            base_c = hw.layer_compute_us[l]
            dma_overlaps = pcie_hw_busy_until > gpu_t
            eff_c = base_c * (1.0 + (hw.compute_overlap_penalty if dma_overlaps else 0.0))
            compute_us_total += eff_c
            gpu_t += eff_c
            pump_background_queues(gpu_t, epoch + 1)

            # 5. Closed-loop prefetch throttling every 32 steps per layer.
            if policy.closed_loop_throttle and s > 0 and (s % 32 == 0):
                u = int(layer_window_useful[l])
                w = int(layer_window_wasted[l])
                if u + w >= 8:
                    prec = u / (u + w)
                    if prec < 0.25 and eff_dma_m[l] > 1:
                        eff_dma_m[l] = max(1, eff_dma_m[l] // 2)
                    elif prec > 0.55 and eff_dma_m[l] < policy.dma_prefetch_m:
                        eff_dma_m[l] = min(policy.dma_prefetch_m, eff_dma_m[l] + 1)
                layer_window_useful[l] = 0
                layer_window_wasted[l] = 0

        gpu_t += hw.non_layer_compute_us
        compute_us_total += hw.non_layer_compute_us
        pump_background_queues(gpu_t, (s + 1) * num_layers)

    # Remaining unused prefetches at trace end.
    for (l, _), (rt, is_p, _) in inflight_vram.items():
        if is_p and rt <= gpu_t:
            pref_wasted += 1
            wasted_pcie_bytes += hw.slab_bytes

    vram_only_us = num_steps * hw.total_compute_us
    tok_s = num_tokens / max(gpu_t * 1e-6, 1e-9)
    ceiling_tok_s = num_tokens / max(vram_only_us * 1e-6, 1e-9)

    return SimResult(
        policy_name=policy.name,
        total_tokens=num_tokens,
        total_steps=num_steps,
        total_accesses=total_accesses,
        vram_hits=vram_hits,
        ram_hits=ram_hits,
        nvme_misses=nvme_misses,
        bypass_executions=bypass_execs,
        vram_promotions=vram_promotions,
        prefetch_on_time=pref_on_time,
        prefetch_late=pref_late,
        prefetch_wasted=pref_wasted,
        prefetch_canceled=pref_canceled,
        harmful_evictions=harmful_evictions,
        compute_us=compute_us_total,
        exposed_pcie_stall_us=exposed_pcie_us,
        exposed_nvme_stall_us=exposed_nvme_us,
        total_wall_us=gpu_t,
        tok_per_s=tok_s,
        pct_of_vram_ceiling=(tok_s / max(ceiling_tok_s, 1e-9)) * 100.0,
        pcie_bytes_total=pcie_bytes_total,
        nvme_bytes_total=nvme_bytes_total,
        wasted_pcie_bytes=wasted_pcie_bytes,
        wasted_nvme_bytes=wasted_nvme_bytes,
    )
