# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Offline working-set, Belady MIN oracle, knapsack allocation, and roofline bounds for 3-tier MoE offloading."""

from __future__ import annotations

from dataclasses import dataclass
import heapq
import numpy as np


@dataclass(frozen=True)
class HardwareProfile:
    """Measured workstation transfer and compute parameters for roofline and discrete-event simulation."""

    slab_bytes: int
    pcie_gb_s: float
    pcie_fixed_us: float
    nvme_gb_s: float
    nvme_fixed_us: float
    nvme_max_qd: int
    doorbell_us: float
    compute_overlap_penalty: float  # fractional slowdown of GPU compute while DMA is active
    pcie_nvme_contention: float     # fractional throughput reduction under simultaneous NVMe + PCIe DMA
    layer_compute_us: tuple[float, ...]
    non_layer_compute_us: float = 0.0

    @property
    def pcie_transfer_us(self) -> float:
        return self.pcie_fixed_us + (self.slab_bytes / (self.pcie_gb_s * 1e9)) * 1e6

    @property
    def nvme_transfer_us(self) -> float:
        return self.nvme_fixed_us + (self.slab_bytes / (self.nvme_gb_s * 1e9)) * 1e6

    @property
    def total_compute_us(self) -> float:
        return float(sum(self.layer_compute_us)) + self.non_layer_compute_us


def mattson_reuse_curve(seq: np.ndarray, num_experts: int) -> np.ndarray:
    """Compute exact LRU miss count for every cache capacity 0..num_experts in one pass.

    Args:
        seq: 1-D integer sequence of expert accesses (shape ``[N]``).
        num_experts: Total canonical expert count ``E`` in this layer.

    Returns:
        ``misses[c]`` for ``c in 0..=num_experts`` (dtype ``int64``), counting exact LRU misses
        at capacity ``c`` on ``seq``.
    """
    n = int(seq.shape[0])
    misses = np.zeros(num_experts + 1, dtype=np.int64)
    if n == 0:
        return misses

    # Maintain recency stack via a Fenwick tree over access timestamps (O(N log N)).
    bit = np.zeros(n + 2, dtype=np.int32)
    last_pos = np.full(num_experts, -1, dtype=np.int32)
    dist_hist = np.zeros(num_experts + 1, dtype=np.int64)
    cold_misses = 0

    def bit_add(idx: int, delta: int) -> None:
        idx += 1
        limit = n + 1
        while idx <= limit:
            bit[idx] += delta
            idx += idx & -idx

    def bit_sum(idx: int) -> int:
        idx += 1
        total = 0
        while idx > 0:
            total += int(bit[idx])
            idx -= idx & -idx
        return total

    total_active = 0
    for t in range(n):
        e = int(seq[t])
        prev = int(last_pos[e])
        if prev < 0:
            cold_misses += 1
            total_active += 1
        else:
            # Distinct items seen strictly after `prev` equals stack depth (0-indexed).
            stack_depth = total_active - bit_sum(prev)
            if stack_depth < num_experts:
                dist_hist[stack_depth] += 1
            bit_add(prev, -1)
        bit_add(t, 1)
        last_pos[e] = t

    # Capacity c hits all accesses with stack_depth < c.
    hits = np.zeros(num_experts + 1, dtype=np.int64)
    hits[1:] = np.cumsum(dist_hist[:num_experts])
    misses[:] = n - hits
    return misses


def belady_min_misses(
    seq: np.ndarray,
    num_experts: int,
    capacity: int,
    initial_resident: np.ndarray | None = None,
) -> int:
    """Compute exact clairvoyant Belady MIN miss count for one expert access stream.

    Args:
        seq: 1-D integer sequence of expert accesses (shape ``[N]``).
        num_experts: Total canonical expert count ``E``.
        capacity: Number of cache slots available.
        initial_resident: Optional 1-D array of expert IDs preloaded before ``t = 0``.
    """
    n = int(seq.shape[0])
    if n == 0 or capacity >= num_experts:
        if initial_resident is None:
            return int(np.unique(seq).size) if capacity >= num_experts and n > 0 else 0
        init_set = set(int(x) for x in initial_resident)
        return sum(1 for x in np.unique(seq) if int(x) not in init_set)
    if capacity <= 0:
        return n

    # Precompute next-use index for every access position in O(N).
    inf = n + 1
    next_use = np.full(n, inf, dtype=np.int32)
    last_seen = np.full(num_experts, inf, dtype=np.int32)
    for t in range(n - 1, -1, -1):
        e = int(seq[t])
        next_use[t] = last_seen[e]
        last_seen[e] = t

    resident: set[int] = set()
    # Max-heap storing (-next_use_pos, expert_id); stale entries skipped lazily.
    heap: list[tuple[int, int]] = []
    cur_next = np.full(num_experts, inf, dtype=np.int32)

    if initial_resident is not None:
        for e_raw in initial_resident[:capacity]:
            e = int(e_raw)
            if e not in resident:
                resident.add(e)
                nu = int(last_seen[e])
                cur_next[e] = nu
                heapq.heappush(heap, (-nu, e))

    misses = 0
    for t in range(n):
        e = int(seq[t])
        nu = int(next_use[t])
        if e in resident:
            cur_next[e] = nu
            heapq.heappush(heap, (-nu, e))
            continue
        misses += 1
        if len(resident) >= capacity:
            # Evict resident expert with furthest next use.
            while heap:
                neg_pos, cand = heapq.heappop(heap)
                if cand in resident and cur_next[cand] == -neg_pos:
                    resident.remove(cand)
                    break
        resident.add(e)
        cur_next[e] = nu
        heapq.heappush(heap, (-nu, e))
    return misses


def step_unique_stream(topk_layer: np.ndarray, batch_steps: np.ndarray | None = None) -> np.ndarray:
    """Flatten per-token top-k routes for one layer into unique expert demands per decode step.

    When multiple tokens in the same step/batch/verify-round select the same expert, that
    expert is fetched once for the step.
    """
    if batch_steps is None:
        return topk_layer.reshape(-1)
    out: list[int] = []
    start = 0
    n = int(batch_steps.shape[0])
    while start < n:
        step = int(batch_steps[start])
        end = start + 1
        while end < n and int(batch_steps[end]) == step:
            end += 1
        uniq = np.unique(topk_layer[start:end].reshape(-1))
        out.extend(int(x) for x in uniq)
        start = end
    return np.asarray(out, dtype=np.int32)


def solve_nonuniform_allocation(
    layer_miss_curves: np.ndarray,
    total_slots: int,
    min_slots_per_layer: int = 0,
) -> tuple[np.ndarray, int]:
    """Allocate ``total_slots`` across layers to minimize aggregate misses.

    Uses exact dynamic programming when problem size is moderate and falls back to
    marginal-gain greedy allocation otherwise.

    Args:
        layer_miss_curves: Array of shape ``[L, E + 1]`` where ``[l, c]`` is misses at capacity ``c``.
        total_slots: Total slots to distribute across all ``L`` layers.
        min_slots_per_layer: Minimum floor per layer.

    Returns:
        ``(allocation[L], total_misses)``.
    """
    num_layers, cap_plus_one = layer_miss_curves.shape
    max_per_layer = cap_plus_one - 1
    total_slots = max(min_slots_per_layer * num_layers, min(total_slots, num_layers * max_per_layer))

    # Exact DP on granularity `grain` chosen so L * (total_slots/grain) * (max_per_layer/grain) <= 8e6.
    # This stays globally optimal across arbitrary non-convex thrashing cliffs (e.g., C=4 working sets)
    # while running in tens of milliseconds even for 48L x 512E models.
    grain = 1
    while (
        grain < max_per_layer
        and num_layers * ((total_slots // grain) + 1) * ((max_per_layer // grain) + 1) > 8_000_000
    ):
        grain *= 2

    lo_g = (min_slots_per_layer + grain - 1) // grain
    hi_g = max_per_layer // grain
    tot_g = total_slots // grain
    if lo_g * num_layers <= tot_g <= hi_g * num_layers:
        inf = 1 << 60
        dp = np.full((num_layers + 1, tot_g + 1), inf, dtype=np.int64)
        choice = np.zeros((num_layers, tot_g + 1), dtype=np.int32)
        dp[0, 0] = 0
        for l in range(num_layers):
            curve_g = layer_miss_curves[l, 0 : (hi_g + 1) * grain : grain]
            for s in range(lo_g * (l + 1), min(tot_g, hi_g * (l + 1)) + 1):
                c_max = min(hi_g, s - lo_g * l)
                c_min = max(lo_g, s - hi_g * l)
                prev_slice = dp[l, s - c_max : s - c_min + 1][::-1]
                vals = prev_slice + curve_g[c_min : c_max + 1]
                best_offset = int(np.argmin(vals))
                dp[l + 1, s] = int(vals[best_offset])
                choice[l, s] = c_min + best_offset
        alloc = np.zeros(num_layers, dtype=np.int32)
        rem_g = tot_g
        for l in range(num_layers - 1, -1, -1):
            c = int(choice[l, rem_g])
            alloc[l] = c * grain
            rem_g -= c
        remaining = total_slots - int(alloc.sum())
    else:
        alloc = np.full(num_layers, min_slots_per_layer, dtype=np.int32)
        remaining = total_slots - int(alloc.sum())

    # Distribute any sub-grain remainder slots by steepest 1-slot marginal miss reduction.
    while remaining > 0:
        best_l = -1
        best_gain = -1
        for l in range(num_layers):
            cur = int(alloc[l])
            if cur >= max_per_layer:
                continue
            gain = int(layer_miss_curves[l, cur] - layer_miss_curves[l, cur + 1])
            if gain > best_gain:
                best_gain = gain
                best_l = l
        if best_l < 0:
            break
        alloc[best_l] += 1
        remaining -= 1

    # Pairwise 1-slot swap polish to refine sub-grain boundaries.
    for _ in range(4):
        improved = False
        for i in range(num_layers):
            if alloc[i] <= min_slots_per_layer:
                continue
            cost_dec = int(layer_miss_curves[i, alloc[i] - 1] - layer_miss_curves[i, alloc[i]])
            best_j = -1
            best_net = 0
            for j in range(num_layers):
                if i == j or alloc[j] >= max_per_layer:
                    continue
                gain_inc = int(layer_miss_curves[j, alloc[j]] - layer_miss_curves[j, alloc[j] + 1])
                net = gain_inc - cost_dec
                if net > best_net:
                    best_net = net
                    best_j = j
            if best_j >= 0:
                alloc[i] -= 1
                alloc[best_j] += 1
                improved = True
        if not improved:
            break

    total_m = sum(int(layer_miss_curves[l, alloc[l]]) for l in range(num_layers))
    return alloc, total_m


@dataclass(frozen=True)
class OracleBounds:
    """Clairvoyant 3-tier lower bounds on misses, bandwidth, and achievable tok/s."""

    vram_slots: int
    ram_slots: int
    total_tokens: int
    total_steps: int
    total_accesses: int
    vram_misses_belady: int
    nvme_misses_inclusive: int
    nvme_misses_exclusive: int
    exclusive_nvme_reduction_pct: float
    pcie_bytes_per_token: float
    nvme_bytes_per_token_inclusive: float
    nvme_bytes_per_token_exclusive: float
    ceiling_tok_s_vram_only: float
    ceiling_tok_s_inclusive_oracle: float
    ceiling_tok_s_exclusive_oracle: float


def compute_three_tier_oracle(
    topk_ids: np.ndarray,
    num_experts: int,
    vram_slots_per_layer: np.ndarray,
    ram_slots_per_layer: np.ndarray,
    hw: HardwareProfile,
    steps: np.ndarray | None = None,
    warm_start: bool = True,
) -> OracleBounds:
    """Evaluate exact per-layer Belady MIN bounds for both inclusive and exclusive 3-tier hierarchies.

    Under perfect pipelining (100% overlap of compute, PCIe DMA, and NVMe I/O), total step time
    cannot fall below ``max(compute_time, pcie_dma_time, nvme_io_time)``.
    """
    num_tokens, num_layers, _ = topk_ids.shape
    num_steps = int(np.unique(steps).size) if steps is not None else num_tokens
    total_accesses = 0
    vram_misses = 0
    nvme_inc = 0
    nvme_exc = 0

    for l in range(num_layers):
        stream = step_unique_stream(topk_ids[:, l, :], steps)
        total_accesses += int(stream.shape[0])
        vc = int(vram_slots_per_layer[l])
        rc = int(ram_slots_per_layer[l])

        # Warm-start preloads top-frequency experts into VRAM / RAM to remove cold-start bias.
        if warm_start and stream.size > 0:
            counts = np.bincount(stream, minlength=num_experts)
            order = np.argsort(-counts, kind="stable")
            init_vram = order[:vc]
            init_inc = order[: max(vc, rc)]
            init_exc = order[: min(num_experts, vc + rc)]
        else:
            init_vram = init_inc = init_exc = None

        vram_misses += belady_min_misses(stream, num_experts, vc, init_vram)
        nvme_inc += belady_min_misses(stream, num_experts, max(vc, rc), init_inc)
        nvme_exc += belady_min_misses(stream, num_experts, min(num_experts, vc + rc), init_exc)

    pcie_bpt = (vram_misses * hw.slab_bytes) / max(num_tokens, 1)
    nvme_bpt_inc = (nvme_inc * hw.slab_bytes) / max(num_tokens, 1)
    nvme_bpt_exc = (nvme_exc * hw.slab_bytes) / max(num_tokens, 1)

    total_compute_s = (num_steps * hw.total_compute_us) * 1e-6
    pcie_eff_bw = hw.pcie_gb_s * 1e9 * (1.0 - hw.pcie_nvme_contention * (1.0 if nvme_exc > 0 else 0.0))
    nvme_eff_bw = hw.nvme_gb_s * 1e9 * (1.0 - hw.pcie_nvme_contention)
    pcie_s = (vram_misses * hw.slab_bytes) / max(pcie_eff_bw, 1.0)
    nvme_inc_s = (nvme_inc * hw.slab_bytes) / max(nvme_eff_bw, 1.0)
    nvme_exc_s = (nvme_exc * hw.slab_bytes) / max(nvme_eff_bw, 1.0)

    # Ideal overlap lower bound: max(compute, pcie, nvme).
    inc_time_s = max(total_compute_s, pcie_s, nvme_inc_s)
    exc_time_s = max(total_compute_s, pcie_s, nvme_exc_s)
    exc_red = 0.0 if nvme_inc == 0 else (1.0 - nvme_exc / nvme_inc) * 100.0

    return OracleBounds(
        vram_slots=int(vram_slots_per_layer.sum()),
        ram_slots=int(ram_slots_per_layer.sum()),
        total_tokens=num_tokens,
        total_steps=num_steps,
        total_accesses=total_accesses,
        vram_misses_belady=vram_misses,
        nvme_misses_inclusive=nvme_inc,
        nvme_misses_exclusive=nvme_exc,
        exclusive_nvme_reduction_pct=exc_red,
        pcie_bytes_per_token=pcie_bpt,
        nvme_bytes_per_token_inclusive=nvme_bpt_inc,
        nvme_bytes_per_token_exclusive=nvme_bpt_exc,
        ceiling_tok_s_vram_only=num_tokens / max(total_compute_s, 1e-9),
        ceiling_tok_s_inclusive_oracle=num_tokens / max(inc_time_s, 1e-9),
        ceiling_tok_s_exclusive_oracle=num_tokens / max(exc_time_s, 1e-9),
    )
