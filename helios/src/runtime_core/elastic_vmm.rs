/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Phase-elastic CUDA VMM scratch/KV physical handle aliasing ("Sliding Shared VRAM").
//!
//! Pure scratch slabs (such as `device-29`, 910 MiB on `gb202-tp3`) have a small lower region
//! used by decode/verify/vision/lifecycle graphs and a large upper tail used exclusively by
//! large prefill chunks. At startup, we reserve the full fixed virtual address of the scratch
//! slab, permanently map only `[0 .. perm_end)`, and leave `[perm_end .. total)` unmapped
//! before `Plan cache` sizes the KV cache.
//!
//! The freed physical VRAM naturally grows the KV cache across its planes. The top `K` 2 MiB
//! physical VMM handles of the KV cache (strictly above a granule-aligned boundary `P_fixed`
//! where NO page `< P_fixed` ever touches ANY elastic granule on ANY plane, and strictly
//! excluded from continuation-snapshot aliasing) form an **Elastic Handle Bank**:
//!
//! - **`KvMode` (steady state):** all `K` physical handles are mapped into the upper KV plane
//!   band `[P_fixed .. vram_pages)`. The scratch tail `[perm_end .. total)` stays **unmapped**
//!   as a hardware MMU guard. Decode/verify/vision/small-prefill run with zero overhead.
//! - **`ScratchMode` (large prefill):** after draining the GPU stream (and preserving any live
//!   elastic KV granules to a pre-allocated pinned host bounce buffer — zero copy when idle),
//!   the exact same `K` physical handles are unmapped from the KV planes and mapped into
//!   `[perm_end .. total)` + zeroed. Hysteresis keeps `ScratchMode` across consecutive large
//!   prefill chunks so a 128K prompt pays only one remap.

use std::{
    cmp::Reverse,
    collections::{HashMap, HashSet},
    ffi::c_void,
    ptr::null_mut,
    sync::{
        Arc, Mutex,
        atomic::{AtomicU8, Ordering},
    },
};

use flare_selene::CacheGeometry;

use super::{
    driver::{Access, CU_STREAM_NON_BLOCKING, Driver, Handle, Location},
    format::{Core, Memory, invalid},
    reachability::RankReachability,
};
use crate::{
    Result,
    execution::{ElasticPhase, ElasticVmmRankControl, ElasticVmmStats, GraphKind},
};

/// Default conservative safety headroom (MiB) above the maximum scanned non-prefill,
/// non-vision base offset in an elastic scratch allocation before the dynamic unmapped tail
/// begins.
///
/// On unmodified ABI `.core` artifacts, `reachability` records exact `[offset, offset + nbytes)`
/// ends for `Memset`, `Copy`, and `BatchMemOp` nodes, while `Node::Kernel` arguments expose only
/// pointer base offsets rather than dereferenced extents. Because this guard is a conservative
/// bound over unmodified kernel-argument bases (configurable explicitly via
/// `--elastic-scratch-guard-mib`), phase-elastic VMM is strictly opt-in behind
/// `--elastic-scratch-vmm`.
pub const DEFAULT_ELASTIC_SCRATCH_GUARD_MIB: usize = 64;

const MIB: u64 = 1 << 20;

/// Round `value` up to a multiple of `align` (which must be nonzero).
#[inline]
pub(crate) fn ceil_align(value: u64, align: u64) -> u64 {
    debug_assert!(align > 0);
    value.div_ceil(align).saturating_mul(align)
}

/// One fixed pure-scratch `Memory::Device` allocation split into a permanent lower prefix
/// `[0 .. perm_end_bytes)` and an elastic upper tail `[perm_end_bytes .. total_bytes)`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ElasticScratchSegment {
    pub alloc_name: String,
    pub base_address: u64,
    pub total_bytes: u64,
    pub perm_end_bytes: u64,
    pub elastic_bytes: u64,
    pub granule_bytes: u64,
    pub granule_count: usize,
}

impl ElasticScratchSegment {
    /// Virtual address of the start of the unmapped elastic tail.
    #[inline]
    pub fn elastic_base(&self) -> u64 {
        self.base_address + self.perm_end_bytes
    }

    /// Virtual address of the `slot`-th granule inside the elastic tail.
    #[inline]
    pub fn granule_va(&self, slot: usize) -> u64 {
        self.elastic_base() + (slot as u64) * self.granule_bytes
    }
}

/// Rank-symmetric plan describing which pure-scratch allocations are partially mapped at
/// startup and which graphs require `ElasticPhase::ScratchMode`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ElasticScratchPlan {
    /// Per-rank segment tables (same allocation names, `perm_end_bytes`, `elastic_bytes`, and
    /// `granule_count` across all ranks; `base_address` is each rank's fixed VA).
    pub per_rank_segments: Vec<Vec<ElasticScratchSegment>>,
    pub total_elastic_granules: usize,
    pub total_elastic_bytes: u64,
    pub granule_bytes: u64,
    /// Graph names requiring `ElasticPhase::ScratchMode`.
    pub scratch_graph_names: HashSet<String>,
    /// True when at least one terminal-capable `Prefill` graph runs in `KvMode` (or no
    /// `Prefill` graphs exist), guaranteeing progress even if `< P_fixed` is full.
    pub has_kv_mode_prefill_fallback: bool,
}

/// Inspect rank cores and load-time reachability to build a symmetric `ElasticScratchPlan`.
///
/// Prefill (`Prefill`, `TerminalPrefill`, `ScoredPrefill`, `Mixed`) and cache-disjoint `Vision`
/// graphs are eligible to run in `ScratchMode` with the full scratch slab mapped whenever their
/// scanned reachability exceeds `perm_end`. Decode, speculative verification, and lifecycle
/// graphs always execute in `KvMode`, so `perm_end` is sized from their maximum observed offset
/// (including exact `Memset`/`Copy`/`BatchMemOp` end extents and kernel pointer bases) plus the
/// explicit `guard_mib` headroom.
///
/// Fails closed (returns `None`) if reachability is unsafe on any rank, if no pure-scratch
/// allocation has a non-empty elastic tail above `max_non_elastic_base + guard_mib`, if ranks
/// disagree on eligible allocation sizes/alignments, or if a prefill-capable core lacks any
/// `KvMode`-safe prefill fallback shape.
pub(crate) fn plan_elastic_scratch(
    cores: &[Core],
    reachabilities: &[RankReachability],
    guard_mib: usize,
) -> Option<ElasticScratchPlan> {
    if cores.is_empty() || cores.len() != reachabilities.len() {
        return None;
    }
    if reachabilities.iter().any(|r| !r.va_scan_complete) {
        return None;
    }
    let guard_bytes = (guard_mib as u64).checked_mul(MIB)?;

    // Identify execution graph kinds on rank 0 (verified consistent across ranks).
    let mut graph_kinds: HashMap<&str, GraphKind> = HashMap::new();
    let mut prefill_graphs: Vec<(GraphKind, &str)> = Vec::new();
    if let Some(exec) = cores[0].execution.as_ref() {
        for g in &exec.graphs {
            if let Ok(kind) = GraphKind::try_from(g.kind.as_str()) {
                graph_kinds.insert(g.name.as_str(), kind);
                if matches!(
                    kind,
                    GraphKind::Prefill | GraphKind::TerminalPrefill | GraphKind::ScoredPrefill
                ) && g.batch_capacity == 1
                {
                    prefill_graphs.push((kind, g.name.as_str()));
                }
            }
        }
    }

    // Runtime-sized allocations (KV cache planes and continuation state) per rank.
    // A `GraphKind::Vision` graph is eligible for `ScratchMode` only if it references zero
    // runtime-sized cache allocations on every rank (fail-closed guard).
    let runtime_sized_allocs: Vec<HashSet<&str>> = cores
        .iter()
        .map(|core| {
            core.allocations
                .iter()
                .filter(|a| a.sizing.is_some())
                .map(|a| a.name.as_str())
                .collect()
        })
        .collect();

    let vision_touches_runtime_cache = |graph_name: &str| -> bool {
        reachabilities
            .iter()
            .zip(&runtime_sized_allocs)
            .any(|(reach, sized)| {
                reach
                    .graph_allocs
                    .get(graph_name)
                    .is_some_and(|allocs| allocs.iter().any(|a| sized.contains(a.as_str())))
                    || reach
                        .graph_max_offset
                        .get(graph_name)
                        .is_some_and(|offs| offs.keys().any(|a| sized.contains(a.as_str())))
            })
    };

    let is_elastic_scratch_graph = |graph_name: &str| -> bool {
        graph_kinds.get(graph_name).is_some_and(|kind| match kind {
            GraphKind::Prefill
            | GraphKind::TerminalPrefill
            | GraphKind::ScoredPrefill
            | GraphKind::Mixed => true,
            GraphKind::Vision => !vision_touches_runtime_cache(graph_name),
            _ => false,
        })
    };

    // Candidate allocations: fixed Memory::Device allocations that pass strict
    // `is_pure_elastic_scratch` on EVERY rank with identical nbytes and alignment.
    let mut candidate_names: Vec<String> = cores[0]
        .allocations
        .iter()
        .filter(|a| {
            matches!(a.memory, Memory::Device)
                && a.sizing.is_none()
                && a.address.is_some()
                && a.nbytes > 0
                && a.alignment > 0
                && (a.nbytes as u64).is_multiple_of(a.alignment as u64)
                && reachabilities[0]
                    .is_pure_elastic_scratch
                    .get(&a.name)
                    .copied()
                    .unwrap_or(false)
        })
        .map(|a| a.name.clone())
        .collect();
    candidate_names.sort();

    let mut chosen_specs: Vec<(String, u64, u64, u64)> = Vec::new(); // (name, total, perm_end, granule)
    let mut common_granule: Option<u64> = None;

    for name in candidate_names {
        let a0 = cores[0].allocations.iter().find(|a| a.name == name)?;
        let total_bytes = a0.nbytes as u64;
        let granule = a0.alignment as u64;
        // Verify identical eligibility, size, and alignment on all ranks.
        let symmetric = cores.iter().zip(reachabilities).all(|(core, reach)| {
            reach
                .is_pure_elastic_scratch
                .get(&name)
                .copied()
                .unwrap_or(false)
                && core.allocations.iter().any(|a| {
                    a.name == name
                        && matches!(a.memory, Memory::Device)
                        && a.sizing.is_none()
                        && a.address.is_some()
                        && a.nbytes as u64 == total_bytes
                        && a.alignment as u64 == granule
                })
        });
        if !symmetric {
            continue;
        }
        if let Some(prev_granule) = common_granule
            && prev_granule != granule
        {
            continue;
        }

        // Compute the max observed offset across ALL KvMode-only (non-prefill, non-vision)
        // graphs on ALL ranks.
        let mut max_non_elastic_base = 0u64;
        let mut touched_by_any_non_elastic = false;
        let mut touched_by_any_elastic = false;
        for (core, reach) in cores.iter().zip(reachabilities) {
            for graph in &core.graphs {
                if let Some(&off) = reach
                    .graph_max_offset
                    .get(&graph.name)
                    .and_then(|m| m.get(&name))
                {
                    if is_elastic_scratch_graph(&graph.name) {
                        touched_by_any_elastic = true;
                    } else {
                        touched_by_any_non_elastic = true;
                        max_non_elastic_base = max_non_elastic_base.max(off as u64);
                    }
                }
            }
        }
        if !touched_by_any_elastic {
            // No prefill or vision graph touches this slab; nothing to alias dynamically.
            continue;
        }

        let perm_end = if touched_by_any_non_elastic {
            ceil_align(max_non_elastic_base.saturating_add(guard_bytes), granule)
        } else {
            ceil_align(guard_bytes, granule)
        };
        if perm_end >= total_bytes {
            continue;
        }
        common_granule = Some(granule);
        chosen_specs.push((name, total_bytes, perm_end, granule));
    }

    let granule_bytes = common_granule?;
    if chosen_specs.is_empty() {
        return None;
    }

    // Build per-rank segment tables.
    let mut per_rank_segments = Vec::with_capacity(cores.len());
    for core in cores {
        let mut segments = Vec::with_capacity(chosen_specs.len());
        for &(ref name, total_bytes, perm_end_bytes, granule) in &chosen_specs {
            let alloc = core.allocations.iter().find(|a| a.name == *name)?;
            let base_address = alloc.address?;
            let elastic_bytes = total_bytes - perm_end_bytes;
            let granule_count = usize::try_from(elastic_bytes / granule).ok()?;
            segments.push(ElasticScratchSegment {
                alloc_name: name.clone(),
                base_address,
                total_bytes,
                perm_end_bytes,
                elastic_bytes,
                granule_bytes: granule,
                granule_count,
            });
        }
        per_rank_segments.push(segments);
    }

    let total_elastic_granules: usize = per_rank_segments[0]
        .iter()
        .map(|seg| seg.granule_count)
        .sum();
    let total_elastic_bytes: u64 = per_rank_segments[0]
        .iter()
        .map(|seg| seg.elastic_bytes)
        .sum();
    if total_elastic_granules == 0 {
        return None;
    }

    // Compute the rank-union set of graphs requiring `ScratchMode`.
    // Any eligible prefill or cache-disjoint vision graph touching a split slab with
    // `max_base + guard_bytes > perm_end_bytes` requires `ScratchMode`. By construction of
    // `perm_end_bytes`, no decode/verify/lifecycle graph can satisfy this condition.
    let mut scratch_graph_names = HashSet::new();
    for (core, reach) in cores.iter().zip(reachabilities) {
        for graph in &core.graphs {
            let Some(offsets) = reach.graph_max_offset.get(&graph.name) else {
                continue;
            };
            for &(ref name, _, perm_end_bytes, _) in &chosen_specs {
                if let Some(&max_base) = offsets.get(name)
                    && (max_base as u64).saturating_add(guard_bytes) > perm_end_bytes
                {
                    if !is_elastic_scratch_graph(&graph.name) {
                        // Should be mathematically impossible by construction; fail closed.
                        return None;
                    }
                    scratch_graph_names.insert(graph.name.clone());
                    break;
                }
            }
        }
    }

    // Verify every present batch-1 prefill variant (`Prefill`, `TerminalPrefill`, and
    // `ScoredPrefill`) retains at least one `KvMode`-safe graph by name so requests holding
    // elastic KV pages can always make forward progress, finish terminal completion with snapshot
    // capture, and serve scored-prefill requests without deadlock.
    let variant_has_fallback = |target_kind: GraphKind| -> bool {
        let mut saw_any = false;
        let mut saw_kv_safe = false;
        for &(kind, name) in &prefill_graphs {
            if kind == target_kind {
                saw_any = true;
                if !scratch_graph_names.contains(name) {
                    saw_kv_safe = true;
                }
            }
        }
        !saw_any || saw_kv_safe
    };
    let has_kv_mode_prefill_fallback = variant_has_fallback(GraphKind::Prefill)
        && variant_has_fallback(GraphKind::TerminalPrefill)
        && variant_has_fallback(GraphKind::ScoredPrefill);

    Some(ElasticScratchPlan {
        per_rank_segments,
        total_elastic_granules,
        total_elastic_bytes,
        granule_bytes,
        scratch_graph_names,
        has_kv_mode_prefill_fallback,
    })
}

/// Elastic granule slice selected from the upper end of one KV plane.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct PlaneElasticBand {
    pub plane_index: usize,
    pub plane_name: String,
    pub plane_address: u64,
    pub unit_bytes: u64,
    /// Byte offset where the elastic tail begins on this plane (multiple of `granule_bytes`).
    pub elastic_start_bytes: u64,
    /// Byte offset where the elastic tail ends on this plane (multiple of `granule_bytes`,
    /// `<= ceil_align(vram_pages * unit_bytes, granule_bytes)`).
    pub elastic_end_bytes: u64,
    pub elastic_granules: usize,
}

/// Exact mapping of the `K` elastic physical VMM handles across all KV planes and the
/// mathematically verified `kv_fixed_pages` boundary.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ElasticKvBandPlan {
    /// Pages `0 .. kv_fixed_pages` NEVER touch any byte of any elastic granule on ANY plane.
    pub kv_fixed_pages: u32,
    /// Device-VRAM KV pages (`local_device_pages.min(page_capacity)`).
    pub vram_pages: u32,
    /// Total KV pages (`page_capacity`).
    pub total_pages: u32,
    pub granule_bytes: u64,
    pub total_elastic_granules: usize,
    pub planes: Vec<PlaneElasticBand>,
}

impl ElasticKvBandPlan {
    /// Per-plane `(elastic_start_bytes, elastic_end_bytes)` ranges aligned with `geometry.planes`.
    pub fn plane_ranges(&self) -> Vec<(u64, u64)> {
        self.planes
            .iter()
            .map(|p| (p.elastic_start_bytes, p.elastic_end_bytes))
            .collect()
    }
}

/// Partition the device-VRAM KV planes of `geometry` to carve out `required_granules`
/// independent `granule_bytes` physical handles from the top of the planes while maximizing
/// `kv_fixed_pages` such that NO page `< kv_fixed_pages` overlaps ANY elastic granule on ANY plane.
///
/// Returns `None` if the device-VRAM KV pool cannot supply `required_granules` while leaving
/// at least 1 fixed KV page (`kv_fixed_pages >= 1`).
pub(crate) fn plan_elastic_kv_band(
    geometry: &CacheGeometry,
    vram_pages: u64,
    granule_bytes: u64,
    required_granules: usize,
) -> Option<ElasticKvBandPlan> {
    if required_granules == 0
        || granule_bytes == 0
        || geometry.planes.is_empty()
        || vram_pages == 0
        || vram_pages > geometry.page_capacity
    {
        return None;
    }

    let vram_granules: Vec<u64> = geometry
        .planes
        .iter()
        .map(|p| {
            if p.unit_bytes == 0 {
                return None;
            }
            let bytes = vram_pages.checked_mul(p.unit_bytes)?;
            Some(bytes.div_ceil(granule_bytes))
        })
        .collect::<Option<Vec<_>>>()?;

    let total_vram_granules: u64 = vram_granules.iter().copied().sum();
    if total_vram_granules < required_granules as u64 {
        return None;
    }

    // Binary search for the largest `p_fixed` in `1..=vram_pages` such that the sum of
    // granules strictly past `ceil_align(p_fixed * unit_bytes[p], granule_bytes)` across all
    // planes is at least `required_granules`.
    let available_above = |p_fixed: u64| -> u64 {
        geometry
            .planes
            .iter()
            .zip(&vram_granules)
            .map(|(plane, &total_g)| {
                let fixed_g = p_fixed
                    .saturating_mul(plane.unit_bytes)
                    .div_ceil(granule_bytes);
                total_g.saturating_sub(fixed_g)
            })
            .sum()
    };

    if available_above(1) < required_granules as u64 {
        return None;
    }
    let mut lo = 1u64;
    let mut hi = vram_pages;
    while lo < hi {
        let mid = lo + (hi - lo).div_ceil(2);
        if available_above(mid) >= required_granules as u64 {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    let base_fixed_pages = lo;

    // Collect every eligible granule `(plane_index, granule_idx)` strictly above
    // `base_fixed_pages` and pick the top `required_granules` ordered by highest logical
    // starting page ID first. Because `(g * granule_bytes) / unit_bytes` is monotonically
    // non-decreasing in `g` within each plane, sorting with `Reverse(g)` tie-breaking
    // guarantees a contiguous suffix `[start_g[p] .. vram_granules[p])` on every plane.
    let mut candidates: Vec<(u64, u64, usize)> = Vec::new();
    for (plane_idx, (plane, &total_g)) in geometry.planes.iter().zip(&vram_granules).enumerate() {
        let fixed_g = base_fixed_pages
            .saturating_mul(plane.unit_bytes)
            .div_ceil(granule_bytes);
        for g in fixed_g..total_g {
            let start_page = (g * granule_bytes) / plane.unit_bytes;
            candidates.push((start_page, g, plane_idx));
        }
    }
    candidates.sort_unstable_by_key(|&(start_page, g, plane_idx)| {
        (Reverse(start_page), Reverse(g), plane_idx)
    });
    candidates.truncate(required_granules);
    if candidates.len() != required_granules {
        return None;
    }

    let mut selected_counts = vec![0usize; geometry.planes.len()];
    let mut selected_min_g = vec![u64::MAX; geometry.planes.len()];
    for &(_, g, plane_idx) in &candidates {
        selected_counts[plane_idx] += 1;
        selected_min_g[plane_idx] = selected_min_g[plane_idx].min(g);
    }

    let mut planes = Vec::with_capacity(geometry.planes.len());
    let mut exact_fixed_pages = vram_pages;
    for (plane_idx, (plane, &total_g)) in geometry.planes.iter().zip(&vram_granules).enumerate() {
        let count = selected_counts[plane_idx];
        let start_g = total_g - count as u64;
        if count > 0 {
            // Confirm contiguity of the top suffix on this plane.
            debug_assert_eq!(selected_min_g[plane_idx], start_g);
        }
        let elastic_start_bytes = start_g * granule_bytes;
        let elastic_end_bytes = total_g * granule_bytes;
        // Every page `id` with `(id + 1) * unit_bytes <= elastic_start_bytes` is completely
        // below the elastic band on this plane: `id < floor(elastic_start_bytes / unit_bytes)`.
        let plane_fixed_pages = (elastic_start_bytes / plane.unit_bytes).min(vram_pages);
        exact_fixed_pages = exact_fixed_pages.min(plane_fixed_pages);
        planes.push(PlaneElasticBand {
            plane_index: plane_idx,
            plane_name: plane.name.clone(),
            plane_address: plane.address,
            unit_bytes: plane.unit_bytes,
            elastic_start_bytes,
            elastic_end_bytes,
            elastic_granules: count,
        });
    }

    if exact_fixed_pages == 0 || exact_fixed_pages >= vram_pages {
        return None;
    }

    // Hard mathematical post-condition verification across every plane.
    let total_selected: usize = planes.iter().map(|p| p.elastic_granules).sum();
    debug_assert_eq!(total_selected, required_granules);
    for p in &planes {
        let max_fixed_end = exact_fixed_pages.checked_mul(p.unit_bytes)?;
        if max_fixed_end > p.elastic_start_bytes {
            return None;
        }
    }

    Some(ElasticKvBandPlan {
        kv_fixed_pages: u32::try_from(exact_fixed_pages).ok()?,
        vram_pages: u32::try_from(vram_pages).ok()?,
        total_pages: u32::try_from(geometry.page_capacity).ok()?,
        granule_bytes,
        total_elastic_granules: total_selected,
        planes,
    })
}

/// Maximum total continuation rows (`execution + snapshots`) whose snapshot aliases fit
/// strictly below the elastic KV plane limits on all ranks.
pub(crate) fn max_rows_below_elastic_band(
    geometry: &CacheGeometry,
    execution: u64,
    requested_rows: u64,
    row_alignment: u64,
    elastic_band: &ElasticKvBandPlan,
) -> u64 {
    let eligible = super::cache_memory::eligible_planes(geometry, row_alignment);
    let kv_fixed = elastic_band.kv_fixed_pages as u64;
    let max_snapshot_bytes: u64 = elastic_band
        .planes
        .iter()
        .zip(&eligible)
        .filter(|(_, is_eligible)| **is_eligible)
        .map(|(p, _)| {
            let max_alias_bytes =
                kv_fixed.saturating_mul(p.unit_bytes) / row_alignment * row_alignment;
            p.elastic_start_bytes.min(max_alias_bytes)
        })
        .sum();
    let row_bytes = geometry.row.unit_bytes;
    let fixed_bytes = ceil_align(execution * row_bytes, row_alignment);
    let max_row_end = fixed_bytes.saturating_add(max_snapshot_bytes);
    // Find maximum `rows` in `execution..=requested_rows` with `ceil_align(rows * row_bytes, row_alignment) <= max_row_end`.
    let mut lo = execution;
    let mut hi = requested_rows.max(execution);
    while lo < hi {
        let mid = lo + (hi - lo).div_ceil(2);
        if ceil_align(mid * row_bytes, row_alignment) <= max_row_end {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    lo
}

/// One retained 2 MiB physical handle paired with its KV-mode VA and Scratch-mode VA.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ElasticGranuleSlot {
    /// Retained CUDA VMM physical handle (`0` when released during sleep or teardown).
    pub physical_handle: u64,
    pub kv_plane_name: String,
    pub kv_va: u64,
    pub kv_offset: u64,
    pub kv_unit_bytes: u64,
    pub kv_readers: Vec<(usize, i32)>,
    pub scratch_va: u64,
}

/// Contiguous unmapped scratch tail range cleared via `cuMemsetD8Async(0)` on `ScratchMode` entry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ScratchZeroSpan {
    pub va: u64,
    pub bytes: u64,
}

/// Abstraction over low-level CUDA VMM & DMA operations so the phase state machine can be
/// unit-tested exhaustively on CPU without a GPU.
pub(crate) trait VmmOps: Send {
    fn sync_all_contexts(&mut self) -> Result<()>;
    fn unmap(&mut self, va: u64, bytes: u64) -> Result<()>;
    fn map(&mut self, va: u64, bytes: u64, handle: u64) -> Result<()>;
    fn set_access(&mut self, va: u64, bytes: u64, readers: &[(usize, i32)]) -> Result<()>;
    fn memset_zero_async(&mut self, va: u64, bytes: u64) -> Result<()>;
    fn dtoh_async(&mut self, host_dst: u64, device_src: u64, bytes: u64) -> Result<()>;
    fn htod_async(&mut self, device_dst: u64, host_src: u64, bytes: u64) -> Result<()>;
    fn sync_vmm_stream(&mut self) -> Result<()>;
    fn alloc_bounce(&mut self, bytes: usize) -> Result<u64>;
    fn free_bounce(&mut self, host_ptr: u64);
    fn release_handle(&mut self, handle: u64);
    fn destroy_stream(&mut self);
}

/// Real CUDA driver backend for [`ElasticVmmCore`].
pub(crate) struct CudaVmmOps {
    driver: Arc<Driver>,
    context: Handle,
    execution_context: Handle,
    stream: Handle,
}

// SAFETY: Every CUDA operation binds `self.context` or `self.execution_context`, and all
// calls are serialized under `ElasticVmmRank`'s mutex.
unsafe impl Send for CudaVmmOps {}

impl CudaVmmOps {
    pub(crate) unsafe fn new(
        driver: Arc<Driver>,
        context: Handle,
        execution_context: Handle,
    ) -> Result<Self> {
        let mut stream = null_mut();
        unsafe {
            driver.check(
                "cuCtxSetCurrent(elastic_vmm)",
                (driver.context_set)(context),
            )?;
            driver.check(
                "cuStreamCreate(elastic_vmm)",
                (driver.stream_create)(&mut stream, CU_STREAM_NON_BLOCKING),
            )?;
        }
        Ok(Self {
            driver,
            context,
            execution_context,
            stream,
        })
    }

    fn bind_primary(&self) -> Result<()> {
        unsafe {
            self.driver.check(
                "cuCtxSetCurrent(elastic_vmm)",
                (self.driver.context_set)(self.context),
            )
        }
    }
}

impl VmmOps for CudaVmmOps {
    fn sync_all_contexts(&mut self) -> Result<()> {
        unsafe {
            self.bind_primary()?;
            self.driver.check(
                "cuCtxSynchronize(elastic_vmm)",
                (self.driver.context_sync)(),
            )?;
            if !self.execution_context.is_null() && self.execution_context != self.context {
                self.driver.check(
                    "cuCtxSetCurrent(elastic_vmm_exec)",
                    (self.driver.context_set)(self.execution_context),
                )?;
                self.driver.check(
                    "cuCtxSynchronize(elastic_vmm_exec)",
                    (self.driver.context_sync)(),
                )?;
                self.bind_primary()?;
            }
        }
        Ok(())
    }

    fn unmap(&mut self, va: u64, bytes: u64) -> Result<()> {
        self.bind_primary()?;
        unsafe {
            self.driver.check(
                "cuMemUnmap(elastic_vmm)",
                (self.driver.unmap)(va, bytes as usize),
            )
        }
    }

    fn map(&mut self, va: u64, bytes: u64, handle: u64) -> Result<()> {
        self.bind_primary()?;
        unsafe {
            self.driver.check(
                "cuMemMap(elastic_vmm)",
                (self.driver.map)(va, bytes as usize, 0, handle, 0),
            )
        }
    }

    fn set_access(&mut self, va: u64, bytes: u64, readers: &[(usize, i32)]) -> Result<()> {
        self.bind_primary()?;
        let access: Vec<Access> = readers
            .iter()
            .map(|&(_, device)| Access {
                location: Location { kind: 1, device },
                flags: 3,
            })
            .collect();
        unsafe {
            self.driver.check(
                "cuMemSetAccess(elastic_vmm)",
                (self.driver.access)(va, bytes as usize, access.as_ptr(), access.len()),
            )
        }
    }

    fn memset_zero_async(&mut self, va: u64, bytes: u64) -> Result<()> {
        self.bind_primary()?;
        unsafe {
            self.driver.check(
                "cuMemsetD8Async(elastic_vmm)",
                (self.driver.memset_d8_async)(va, 0, bytes as usize, self.stream),
            )
        }
    }

    fn dtoh_async(&mut self, host_dst: u64, device_src: u64, bytes: u64) -> Result<()> {
        self.bind_primary()?;
        unsafe {
            self.driver.check(
                "cuMemcpyDtoHAsync_v2(elastic_vmm)",
                (self.driver.download_async)(
                    host_dst as *mut c_void,
                    device_src,
                    bytes as usize,
                    self.stream,
                ),
            )
        }
    }

    fn htod_async(&mut self, device_dst: u64, host_src: u64, bytes: u64) -> Result<()> {
        self.bind_primary()?;
        unsafe {
            self.driver.check(
                "cuMemcpyHtoDAsync_v2(elastic_vmm)",
                (self.driver.upload_async)(
                    device_dst,
                    host_src as *const c_void,
                    bytes as usize,
                    self.stream,
                ),
            )
        }
    }

    fn sync_vmm_stream(&mut self) -> Result<()> {
        self.bind_primary()?;
        unsafe {
            self.driver.check(
                "cuStreamSynchronize(elastic_vmm)",
                (self.driver.stream_sync)(self.stream),
            )
        }
    }

    fn alloc_bounce(&mut self, bytes: usize) -> Result<u64> {
        self.bind_primary()?;
        let mut ptr = null_mut();
        unsafe {
            self.driver.check(
                "cuMemHostAlloc(elastic_vmm_bounce)",
                (self.driver.host_allocate)(&mut ptr, bytes, 0),
            )?;
        }
        Ok(ptr as u64)
    }

    fn free_bounce(&mut self, host_ptr: u64) {
        if host_ptr != 0 {
            let _ = self.bind_primary();
            unsafe {
                let _ = (self.driver.host_free)(host_ptr as Handle);
            }
        }
    }

    fn release_handle(&mut self, handle: u64) {
        if handle != 0 {
            let _ = self.bind_primary();
            unsafe {
                let _ = (self.driver.physical_release)(handle);
            }
        }
    }

    fn destroy_stream(&mut self) {
        if !self.stream.is_null() {
            let _ = self.bind_primary();
            unsafe {
                let _ = (self.driver.stream_destroy)(self.stream);
            }
            self.stream = null_mut();
        }
    }
}

/// Contiguous virtual address span for coalesced `cuMemUnmap` and `cuMemSetAccess` calls.
#[derive(Clone, Debug, PartialEq, Eq)]
struct CoalescedVmmSpan {
    va: u64,
    bytes: u64,
    readers: Vec<(usize, i32)>,
    slot_indices: Vec<usize>,
}

type VmmSpanItem = (usize, u64, Vec<(usize, i32)>);

/// Coalesce adjacent `granule_bytes` virtual ranges sharing identical reader access lists into
/// contiguous spans so `cuMemUnmap` and `cuMemSetAccess` issue 1 ioctl per contiguous range
/// instead of 1 per 2 MiB granule.
fn coalesce_vmm_spans<I>(granule_bytes: u64, items: I) -> Vec<CoalescedVmmSpan>
where
    I: IntoIterator<Item = VmmSpanItem>,
{
    let mut sorted: Vec<VmmSpanItem> = items.into_iter().collect();
    sorted.sort_unstable_by_key(|&(_, va, _)| va);
    let mut spans: Vec<CoalescedVmmSpan> = Vec::new();
    for (slot_idx, va, readers) in sorted {
        if let Some(last) = spans.last_mut()
            && last.va.checked_add(last.bytes) == Some(va)
            && last.readers == readers
        {
            last.bytes = last.bytes.saturating_add(granule_bytes);
            last.slot_indices.push(slot_idx);
        } else {
            spans.push(CoalescedVmmSpan {
                va,
                bytes: granule_bytes,
                readers,
                slot_indices: vec![slot_idx],
            });
        }
    }
    spans
}

/// Exact per-slot physical VMM mapping location tracked for failure-atomic rollback and teardown.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SlotMapping {
    Kv,
    Scratch,
    Unmapped,
}

/// Phase-elastic VMM state machine generic over [`VmmOps`].
pub(crate) struct ElasticVmmCore<B: VmmOps> {
    backend: B,
    granule_bytes: u64,
    slots: Vec<ElasticGranuleSlot>,
    slot_mappings: Vec<SlotMapping>,
    scratch_spans: Vec<CoalescedVmmSpan>,
    kv_spans: Vec<CoalescedVmmSpan>,
    zero_spans: Vec<ScratchZeroSpan>,
    phase: ElasticPhase,
    bounce_ptr: Option<u64>,
    saved_mask: Vec<bool>,
    bounce_dirty: bool,
    sleeping: bool,
    poisoned: bool,
    stats: ElasticVmmStats,
}

impl<B: VmmOps> ElasticVmmCore<B> {
    /// Construct a new state machine starting in [`ElasticPhase::KvMode`], pre-allocating the
    /// `K * granule_bytes` pinned host bounce buffer for live elastic KV preservation.
    pub(crate) fn new(
        mut backend: B,
        granule_bytes: u64,
        local_reader: (usize, i32),
        slots: Vec<ElasticGranuleSlot>,
        zero_spans: Vec<ScratchZeroSpan>,
    ) -> Result<Self> {
        if slots.is_empty() || granule_bytes == 0 {
            return Err(invalid(
                "elastic_vmm requires positive granule size and slot count",
            ));
        }
        let bounce_bytes = slots
            .len()
            .checked_mul(
                usize::try_from(granule_bytes).map_err(|_| invalid("granule size overflow"))?,
            )
            .ok_or_else(|| invalid("elastic_vmm bounce buffer size overflow"))?;
        let bounce_ptr = backend.alloc_bounce(bounce_bytes)?;
        let saved_mask = vec![false; slots.len()];
        let slot_mappings = vec![SlotMapping::Kv; slots.len()];
        let scratch_spans = coalesce_vmm_spans(
            granule_bytes,
            slots
                .iter()
                .enumerate()
                .map(|(idx, slot)| (idx, slot.scratch_va, vec![local_reader])),
        );
        let kv_spans = coalesce_vmm_spans(
            granule_bytes,
            slots
                .iter()
                .enumerate()
                .map(|(idx, slot)| (idx, slot.kv_va, slot.kv_readers.clone())),
        );
        Ok(Self {
            backend,
            granule_bytes,
            slots,
            slot_mappings,
            scratch_spans,
            kv_spans,
            zero_spans,
            phase: ElasticPhase::KvMode,
            bounce_ptr: Some(bounce_ptr),
            saved_mask,
            bounce_dirty: false,
            sleeping: false,
            poisoned: false,
            stats: ElasticVmmStats::default(),
        })
    }

    fn unmap_kv_elastic(&mut self) -> Result<()> {
        for span_idx in 0..self.kv_spans.len() {
            let (va, bytes) = (self.kv_spans[span_idx].va, self.kv_spans[span_idx].bytes);
            self.backend.unmap(va, bytes)?;
            for &slot_idx in &self.kv_spans[span_idx].slot_indices {
                self.slot_mappings[slot_idx] = SlotMapping::Unmapped;
            }
        }
        Ok(())
    }

    fn set_access_kv_elastic(&mut self) -> Result<()> {
        for span in &self.kv_spans {
            self.backend
                .set_access(span.va, span.bytes, &span.readers)?;
        }
        Ok(())
    }

    fn unmap_scratch_elastic(&mut self) -> Result<()> {
        for span_idx in 0..self.scratch_spans.len() {
            let (va, bytes) = (
                self.scratch_spans[span_idx].va,
                self.scratch_spans[span_idx].bytes,
            );
            self.backend.unmap(va, bytes)?;
            for &slot_idx in &self.scratch_spans[span_idx].slot_indices {
                self.slot_mappings[slot_idx] = SlotMapping::Unmapped;
            }
        }
        Ok(())
    }

    fn set_access_scratch_elastic(&mut self) -> Result<()> {
        for span in &self.scratch_spans {
            self.backend
                .set_access(span.va, span.bytes, &span.readers)?;
        }
        Ok(())
    }

    fn remap_kv_to_scratch(&mut self) -> Result<()> {
        self.unmap_kv_elastic()?;
        for idx in 0..self.slots.len() {
            let va = self.slots[idx].scratch_va;
            let handle = self.slots[idx].physical_handle;
            self.backend.map(va, self.granule_bytes, handle)?;
            self.slot_mappings[idx] = SlotMapping::Scratch;
        }
        self.set_access_scratch_elastic()
    }

    fn remap_scratch_to_kv(&mut self) -> Result<()> {
        self.unmap_scratch_elastic()?;
        for idx in 0..self.slots.len() {
            let va = self.slots[idx].kv_va;
            let handle = self.slots[idx].physical_handle;
            self.backend.map(va, self.granule_bytes, handle)?;
            self.slot_mappings[idx] = SlotMapping::Kv;
        }
        self.set_access_kv_elastic()
    }

    /// Roll back a partially-applied `KvMode -> ScratchMode` remap so every elastic handle is
    /// mapped back to its KV VA with access restored (and live KV granules restored from the
    /// bounce buffer if scratch zeroing may have dirtied them).
    fn rollback_to_kv(&mut self, restore_live_mask: Option<&[bool]>) -> Result<()> {
        for idx in 0..self.slots.len() {
            if self.slot_mappings[idx] == SlotMapping::Scratch {
                let va = self.slots[idx].scratch_va;
                self.backend.unmap(va, self.granule_bytes)?;
                self.slot_mappings[idx] = SlotMapping::Unmapped;
            }
        }
        for idx in 0..self.slots.len() {
            if self.slot_mappings[idx] == SlotMapping::Unmapped {
                let va = self.slots[idx].kv_va;
                let handle = self.slots[idx].physical_handle;
                self.backend.map(va, self.granule_bytes, handle)?;
                self.slot_mappings[idx] = SlotMapping::Kv;
            }
        }
        self.set_access_kv_elastic()?;
        if let Some(mask) = restore_live_mask {
            let bounce_base = self
                .bounce_ptr
                .ok_or_else(|| invalid("elastic_vmm pinned bounce buffer is unavailable"))?;
            for (idx, (&saved, slot)) in mask.iter().zip(&self.slots).enumerate() {
                if saved {
                    let host_src = bounce_base + (idx as u64) * self.granule_bytes;
                    self.backend
                        .htod_async(slot.kv_va, host_src, self.granule_bytes)?;
                }
            }
            self.backend.sync_vmm_stream()?;
        }
        Ok(())
    }

    /// Roll back a partially-applied `ScratchMode -> KvMode` remap so every elastic handle is
    /// mapped back to its scratch VA with access restored.
    fn rollback_to_scratch(&mut self) -> Result<()> {
        for idx in 0..self.slots.len() {
            if self.slot_mappings[idx] == SlotMapping::Kv {
                let va = self.slots[idx].kv_va;
                self.backend.unmap(va, self.granule_bytes)?;
                self.slot_mappings[idx] = SlotMapping::Unmapped;
            }
        }
        for idx in 0..self.slots.len() {
            if self.slot_mappings[idx] == SlotMapping::Unmapped {
                let va = self.slots[idx].scratch_va;
                let handle = self.slots[idx].physical_handle;
                self.backend.map(va, self.granule_bytes, handle)?;
                self.slot_mappings[idx] = SlotMapping::Scratch;
            }
        }
        self.set_access_scratch_elastic()
    }

    pub(crate) fn phase(&self) -> ElasticPhase {
        self.phase
    }

    pub(crate) fn is_poisoned(&self) -> bool {
        self.poisoned
    }

    pub(crate) fn stats(&self) -> ElasticVmmStats {
        self.stats
    }

    #[cfg(test)]
    pub(crate) fn bounce_dirty(&self) -> bool {
        self.bounce_dirty
    }

    #[cfg(test)]
    pub(crate) fn backend(&self) -> &B {
        &self.backend
    }

    #[cfg(test)]
    pub(crate) fn backend_mut(&mut self) -> &mut B {
        &mut self.backend
    }

    /// Compute which elastic granule indices overlap at least one page in `occupied_pages`
    /// (which must be sorted in ascending order).
    fn compute_live_granule_mask(&self, occupied_pages: &[u32]) -> Vec<bool> {
        let mut mask = vec![false; self.slots.len()];
        if occupied_pages.is_empty() {
            return mask;
        }
        for (idx, slot) in self.slots.iter().enumerate() {
            let unit = slot.kv_unit_bytes;
            if unit == 0 {
                continue;
            }
            let min_page = (slot.kv_offset / unit).min(u32::MAX as u64) as u32;
            let max_page_excl = slot
                .kv_offset
                .saturating_add(self.granule_bytes)
                .div_ceil(unit)
                .min(u32::MAX as u64) as u32;
            let pos = occupied_pages.partition_point(|&p| p < min_page);
            if pos < occupied_pages.len() && occupied_pages[pos] < max_page_excl {
                mask[idx] = true;
            }
        }
        mask
    }

    /// Transition to `target` phase. Returns `Ok(true)` if a remap occurred, `Ok(false)` if
    /// already in `target` (preserving hysteresis across consecutive large prefills).
    ///
    /// Failure-atomic: `saved_mask`, `bounce_dirty`, and `phase` are committed only after the
    /// remap completes. Any mid-remap failure triggers immediate rollback to the previous phase;
    /// if rollback also fails, the controller is marked `poisoned = true` so consensus phase
    /// checks fail closed and teardown cleans up only the actually-mapped ranges.
    pub(crate) fn set_phase(
        &mut self,
        target: ElasticPhase,
        occupied_elastic_pages: &[u32],
    ) -> Result<bool> {
        if self.poisoned {
            return Err(invalid(
                "elastic_vmm controller is poisoned after failed phase rollback",
            ));
        }
        if self.sleeping {
            return Err(invalid(
                "cannot switch elastic_vmm phase while GPU is sleeping",
            ));
        }
        if self.phase == target {
            return Ok(false);
        }
        match target {
            ElasticPhase::ScratchMode => {
                self.backend.sync_all_contexts()?;
                let live_mask = self.compute_live_granule_mask(occupied_elastic_pages);
                let live_count = live_mask.iter().filter(|&&b| b).count();
                if live_count > 0 {
                    let bounce_base = self.bounce_ptr.ok_or_else(|| {
                        invalid("elastic_vmm pinned bounce buffer is unavailable")
                    })?;
                    for (idx, (&live, slot)) in live_mask.iter().zip(&self.slots).enumerate() {
                        if live {
                            let host_dst = bounce_base + (idx as u64) * self.granule_bytes;
                            self.backend
                                .dtoh_async(host_dst, slot.kv_va, self.granule_bytes)?;
                        }
                    }
                    self.backend.sync_vmm_stream()?;
                }

                let mut started_zeroing = false;
                let remap_res = (|| -> Result<()> {
                    self.remap_kv_to_scratch()?;
                    started_zeroing = true;
                    for span in &self.zero_spans {
                        self.backend.memset_zero_async(span.va, span.bytes)?;
                    }
                    self.backend.sync_vmm_stream()
                })();
                if let Err(err) = remap_res {
                    let restore_mask =
                        (started_zeroing && live_count > 0).then_some(live_mask.as_slice());
                    if let Err(rb_err) = self.rollback_to_kv(restore_mask) {
                        self.poisoned = true;
                        return Err(invalid(format!(
                            "elastic_vmm KvMode->ScratchMode failed ({err}) and rollback failed ({rb_err}); controller poisoned"
                        )));
                    }
                    return Err(err);
                }

                if live_count > 0 {
                    self.saved_mask = live_mask;
                    self.bounce_dirty = true;
                    self.stats.bounce_spills += 1;
                    self.stats.bounce_bytes_saved = self
                        .stats
                        .bounce_bytes_saved
                        .saturating_add((live_count as u64) * self.granule_bytes);
                } else {
                    self.saved_mask.fill(false);
                    self.bounce_dirty = false;
                    self.stats.zero_copy_remaps += 1;
                }
                self.phase = ElasticPhase::ScratchMode;
                self.stats.kv_to_scratch += 1;
                Ok(true)
            }
            ElasticPhase::KvMode => {
                self.backend.sync_all_contexts()?;
                let mut restored = 0u64;
                let remap_res = (|| -> Result<()> {
                    self.remap_scratch_to_kv()?;
                    if self.bounce_dirty {
                        let bounce_base = self.bounce_ptr.ok_or_else(|| {
                            invalid("elastic_vmm pinned bounce buffer is unavailable")
                        })?;
                        for (idx, (&saved, slot)) in
                            self.saved_mask.iter().zip(&self.slots).enumerate()
                        {
                            if saved {
                                let host_src = bounce_base + (idx as u64) * self.granule_bytes;
                                self.backend.htod_async(
                                    slot.kv_va,
                                    host_src,
                                    self.granule_bytes,
                                )?;
                                restored += 1;
                            }
                        }
                        self.backend.sync_vmm_stream()?;
                    }
                    Ok(())
                })();
                if let Err(err) = remap_res {
                    if let Err(rb_err) = self.rollback_to_scratch() {
                        self.poisoned = true;
                        return Err(invalid(format!(
                            "elastic_vmm ScratchMode->KvMode failed ({err}) and rollback failed ({rb_err}); controller poisoned"
                        )));
                    }
                    return Err(err);
                }

                if self.bounce_dirty {
                    self.stats.bounce_bytes_restored = self
                        .stats
                        .bounce_bytes_restored
                        .saturating_add(restored * self.granule_bytes);
                    self.saved_mask.fill(false);
                    self.bounce_dirty = false;
                }
                self.phase = ElasticPhase::KvMode;
                self.stats.scratch_to_kv += 1;
                Ok(true)
            }
        }
    }

    /// Ensure `KvMode` (so `RankVmmState::active_mappings` accurately describes all mapped
    /// ranges) and release every retained physical handle before `sleep.rs` unmaps KV planes.
    /// Prefix cache is already evicted before sleep, so any saved bounce data is discarded.
    pub(crate) fn prepare_for_sleep(&mut self) -> Result<()> {
        if self.poisoned {
            return Err(invalid(
                "cannot sleep GPU while elastic_vmm controller is poisoned",
            ));
        }
        if self.sleeping {
            return Ok(());
        }
        self.saved_mask.fill(false);
        self.bounce_dirty = false;
        if self.phase == ElasticPhase::ScratchMode {
            self.backend.sync_all_contexts()?;
            if let Err(err) = self.remap_scratch_to_kv() {
                if let Err(rb_err) = self.rollback_to_scratch() {
                    self.poisoned = true;
                    return Err(invalid(format!(
                        "elastic_vmm sleep transition failed ({err}) and rollback failed ({rb_err}); controller poisoned"
                    )));
                }
                return Err(err);
            }
            self.phase = ElasticPhase::KvMode;
            self.stats.scratch_to_kv += 1;
        }
        for slot in &mut self.slots {
            if slot.physical_handle != 0 {
                self.backend.release_handle(slot.physical_handle);
                slot.physical_handle = 0;
            }
        }
        self.slot_mappings.fill(SlotMapping::Unmapped);
        self.sleeping = true;
        Ok(())
    }

    /// Re-attach fresh retained physical handles allocated during `wake_remap_and_restore_staged`.
    pub(crate) fn restore_after_wake(&mut self, new_handles: Vec<u64>) -> Result<()> {
        if new_handles.len() != self.slots.len() {
            return Err(invalid(format!(
                "elastic_vmm wake handle count ({}) differs from slot count ({})",
                new_handles.len(),
                self.slots.len()
            )));
        }
        for (slot, handle) in self.slots.iter_mut().zip(new_handles) {
            slot.physical_handle = handle;
        }
        self.slot_mappings.fill(SlotMapping::Kv);
        self.phase = ElasticPhase::KvMode;
        self.saved_mask.fill(false);
        self.bounce_dirty = false;
        self.poisoned = false;
        self.sleeping = false;
        Ok(())
    }

    /// Teardown during `NativeResources::destroy_execution_resources`: unmap every scratch VA
    /// currently mapped (coalesced when all slots are in `ScratchMode`, per-slot when poisoned
    /// mid-remap), release all retained physical handles, free the pinned bounce buffer, and
    /// destroy the VMM stream.
    ///
    /// Returns every KV `(va, nbytes)` range that is NOT currently mapped on the KV side (so
    /// `destroy_execution_resources` never double-unmaps it).
    pub(crate) fn teardown(&mut self) -> Vec<(u64, usize)> {
        let mut already_unmapped_kv = Vec::new();
        if !self.sleeping {
            let all_scratch = !self.slots.is_empty()
                && self
                    .slot_mappings
                    .iter()
                    .all(|&state| state == SlotMapping::Scratch);
            if all_scratch {
                for span in &self.scratch_spans {
                    let _ = self.backend.unmap(span.va, span.bytes);
                }
                for (idx, slot) in self.slots.iter().enumerate() {
                    self.slot_mappings[idx] = SlotMapping::Unmapped;
                    already_unmapped_kv.push((slot.kv_va, self.granule_bytes as usize));
                }
            } else {
                for (idx, slot) in self.slots.iter().enumerate() {
                    match self.slot_mappings[idx] {
                        SlotMapping::Scratch => {
                            let _ = self.backend.unmap(slot.scratch_va, self.granule_bytes);
                            self.slot_mappings[idx] = SlotMapping::Unmapped;
                            already_unmapped_kv.push((slot.kv_va, self.granule_bytes as usize));
                        }
                        SlotMapping::Unmapped => {
                            already_unmapped_kv.push((slot.kv_va, self.granule_bytes as usize));
                        }
                        SlotMapping::Kv => {}
                    }
                }
            }
            self.phase = ElasticPhase::KvMode;
        }
        for slot in &mut self.slots {
            if slot.physical_handle != 0 {
                self.backend.release_handle(slot.physical_handle);
                slot.physical_handle = 0;
            }
        }
        if let Some(ptr) = self.bounce_ptr.take() {
            self.backend.free_bounce(ptr);
        }
        self.backend.destroy_stream();
        self.saved_mask.clear();
        self.bounce_dirty = false;
        self.sleeping = true;
        already_unmapped_kv
    }
}

/// Thread-safe per-rank phase-elastic VMM controller shared between `NativeResources`,
/// `RankVmmState` (sleep/wake), and `ExecutionManifest` (`RankExecutor`).
pub(crate) struct ElasticVmmRank {
    /// Lock-free mirror of `inner.phase` / `inner.poisoned`
    /// (`0 = KvMode`, `1 = ScratchMode`, `2 = Poisoned`).
    phase: AtomicU8,
    inner: Mutex<ElasticVmmCore<CudaVmmOps>>,
}

impl std::fmt::Debug for ElasticVmmRank {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ElasticVmmRank")
            .field("phase", &self.phase())
            .field("poisoned", &self.is_poisoned())
            .finish()
    }
}

impl ElasticVmmRank {
    const KV_MODE_TAG: u8 = 0;
    const SCRATCH_MODE_TAG: u8 = 1;
    const POISONED_TAG: u8 = 2;

    fn tag_for(core: &ElasticVmmCore<CudaVmmOps>) -> u8 {
        if core.is_poisoned() {
            Self::POISONED_TAG
        } else {
            match core.phase() {
                ElasticPhase::KvMode => Self::KV_MODE_TAG,
                ElasticPhase::ScratchMode => Self::SCRATCH_MODE_TAG,
            }
        }
    }

    pub(crate) fn new(core: ElasticVmmCore<CudaVmmOps>) -> Self {
        let tag = Self::tag_for(&core);
        Self {
            phase: AtomicU8::new(tag),
            inner: Mutex::new(core),
        }
    }

    pub(crate) fn prepare_for_sleep(&self) -> Result<()> {
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let res = guard.prepare_for_sleep();
        self.phase.store(Self::tag_for(&guard), Ordering::Release);
        res
    }

    pub(crate) fn restore_after_wake(&self, new_handles: Vec<u64>) -> Result<()> {
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let res = guard.restore_after_wake(new_handles);
        self.phase.store(Self::tag_for(&guard), Ordering::Release);
        res
    }

    pub(crate) fn teardown(&self) -> Vec<(u64, usize)> {
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let skipped = guard.teardown();
        self.phase.store(Self::tag_for(&guard), Ordering::Release);
        skipped
    }
}

impl ElasticVmmRankControl for ElasticVmmRank {
    fn phase(&self) -> ElasticPhase {
        if self.phase.load(Ordering::Acquire) == Self::SCRATCH_MODE_TAG {
            ElasticPhase::ScratchMode
        } else {
            ElasticPhase::KvMode
        }
    }

    fn is_poisoned(&self) -> bool {
        self.phase.load(Ordering::Acquire) == Self::POISONED_TAG
    }

    fn set_phase(&self, target: ElasticPhase, occupied_elastic_pages: &[u32]) -> Result<bool> {
        // Lock-free fast path when healthy and already in the target phase.
        let tag = self.phase.load(Ordering::Acquire);
        if tag != Self::POISONED_TAG {
            let current = if tag == Self::SCRATCH_MODE_TAG {
                ElasticPhase::ScratchMode
            } else {
                ElasticPhase::KvMode
            };
            if current == target {
                return Ok(false);
            }
        }
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let res = guard.set_phase(target, occupied_elastic_pages);
        self.phase.store(Self::tag_for(&guard), Ordering::Release);
        res
    }

    fn stats(&self) -> ElasticVmmStats {
        let guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        guard.stats()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use flare_selene::Plane;

    const GRANULE: u64 = 2 << 20;

    /// Build exact DS4.1 `gb202-tp3` 8-plane `CacheGeometry` (`113,920 B/page`, `128 tok/page`).
    fn ds41_geometry(pages: u64, rows: u64) -> CacheGeometry {
        let units = [
            ("layer2.latent_page", 18_432u64),
            ("layer2.index_page", 4_352),
            ("layer8.latent_page", 18_432),
            ("layer8.index_page", 4_352),
            ("layer14.latent_page", 18_432),
            ("layer14.index_page", 4_352),
            ("layer20.latent_page", 36_864),
            ("layer20.index_page", 8_704),
        ];
        CacheGeometry {
            page_tokens: 128,
            page_capacity: pages,
            row_capacity: rows,
            row: Plane {
                name: "continuations".into(),
                address: 0x0820_0000_0000,
                unit_bytes: 3_043_840,
            },
            planes: units
                .iter()
                .enumerate()
                .map(|(i, &(name, unit_bytes))| Plane {
                    name: name.into(),
                    address: 0x0830_0000_0000 + (i as u64) * 0x0100_0000_0000,
                    unit_bytes,
                })
                .collect(),
            placement: Default::default(),
            codec_fields: Vec::new(),
            snapshot_pages: Vec::new(),
        }
    }

    #[test]
    fn ds41_8_plane_p_fixed_invariant_holds_strictly() {
        // Test both with-vision (K=323, 646 MiB) and no-vision (K=368, 736 MiB) across
        // realistic TP3 KV capacities.
        for (pages, k) in [
            (18_000u64, 323usize),
            (23_500, 323),
            (24_500, 368),
            (8_000, 323),
        ] {
            let geom = ds41_geometry(pages, 500);
            let band = plan_elastic_kv_band(&geom, pages, GRANULE, k)
                .expect("DS4.1 KV pool must carve elastic band");
            assert_eq!(band.total_elastic_granules, k);
            assert_eq!(band.vram_pages as u64, pages);
            assert!(band.kv_fixed_pages > 0);
            assert!((band.kv_fixed_pages as u64) < pages);

            // Exhaustive page-level proof: EVERY page < kv_fixed_pages lies strictly below
            // elastic_start_bytes on ALL 8 planes!
            for plane in &band.planes {
                assert_eq!(plane.elastic_start_bytes % GRANULE, 0);
                assert_eq!(plane.elastic_end_bytes % GRANULE, 0);
                assert_eq!(
                    (plane.elastic_end_bytes - plane.elastic_start_bytes) / GRANULE,
                    plane.elastic_granules as u64
                );
                let last_fixed_end = u64::from(band.kv_fixed_pages) * plane.unit_bytes;
                assert!(
                    last_fixed_end <= plane.elastic_start_bytes,
                    "plane {} fixed end {} overlaps elastic start {}",
                    plane.plane_name,
                    last_fixed_end,
                    plane.elastic_start_bytes
                );
            }

            // Snapshot rows capped strictly below the elastic band fit Layout with ZERO
            // elastic granule aliasing!
            let capped_rows = max_rows_below_elastic_band(&geom, 17, 500, GRANULE, &band);
            assert!(capped_rows >= 17);
            let mut geom_capped = geom.clone();
            geom_capped.row_capacity = capped_rows;
            let alignments = vec![GRANULE; geom.planes.len()];
            let ranges = band.plane_ranges();
            let layout = super::super::cache_memory::Layout::new_with_elastic(
                &geom_capped,
                17,
                &alignments,
                GRANULE,
                Some(&ranges),
            )
            .expect("Layout with elastic band must succeed");
            layout.verify_physical_invariants(&geom_capped, 17);
            assert_eq!(layout.elastic_chunk_count(), k);
            assert!(
                layout.verify_no_elastic_snapshot_alias(),
                "no elastic chunk may ever be aliased by a snapshot row"
            );
            for (slot, alias) in layout.aliases.iter().enumerate() {
                if !alias.is_empty() {
                    assert!(
                        alias.end <= band.kv_fixed_pages,
                        "snapshot slot {slot} alias {:?} crosses kv_fixed_pages={} (pages={pages}, k={k})",
                        alias,
                        band.kv_fixed_pages
                    );
                }
            }
        }
    }

    #[test]
    fn gb202_tp3_geometry_perm_end_with_and_without_vision() {
        use super::super::format::{Allocation, Context, Graph};
        use super::super::protobuf::wire::{Execution, ExecutionGraph};

        let make_core = |include_vision: bool| {
            let make_graph = |name: &str, nodes: usize| Graph {
                name: name.into(),
                flags: 0,
                resource: String::new(),
                node_count: nodes,
                edge_count: 0,
                functions: vec![],
                min_compute_sms: 0,
                max_cluster_size: 0,
            };
            let mut graphs = vec![
                make_graph("verify_b16", 500),
                make_graph("prefill64", 500),
                make_graph("prefill18432", 7000),
            ];
            let mut exec_graphs = vec![
                ExecutionGraph {
                    name: "verify_b16".into(),
                    kind: "speculative".into(),
                    batch_capacity: 16,
                    token_capacity: 6,
                    ..Default::default()
                },
                ExecutionGraph {
                    name: "prefill64".into(),
                    kind: "prefill".into(),
                    batch_capacity: 1,
                    token_capacity: 64,
                    ..Default::default()
                },
                ExecutionGraph {
                    name: "prefill18432".into(),
                    kind: "prefill".into(),
                    batch_capacity: 1,
                    token_capacity: 18432,
                    ..Default::default()
                },
            ];
            if include_vision {
                graphs.push(make_graph("vision9216", 900));
                exec_graphs.push(ExecutionGraph {
                    name: "vision9216".into(),
                    kind: "vision".into(),
                    batch_capacity: 1,
                    token_capacity: 9216,
                    ..Default::default()
                });
            }
            Core {
                resources: HashMap::new(),
                architecture: [12, 0],
                context: Context {
                    flags: 0,
                    cache: 0,
                    limits: vec![],
                },
                reservations: vec![],
                allocations: vec![
                    Allocation {
                        name: "device-29".into(),
                        memory: Memory::Device,
                        address: Some(0x0800_4d80_0000),
                        nbytes: 910 * (1 << 20),
                        alignment: GRANULE as usize,
                        file: None,
                        data_spans: vec![],
                        sources: vec![],
                        relocations: vec![],
                        sizing: None,
                    },
                    Allocation {
                        name: "device-25".into(),
                        memory: Memory::Device,
                        address: Some(0x0800_19e0_0000),
                        nbytes: 62 * (1 << 20),
                        alignment: GRANULE as usize,
                        file: None,
                        data_spans: vec![],
                        sources: vec![],
                        relocations: vec![],
                        sizing: None,
                    },
                ],
                modules: vec![],
                functions: vec![],
                events: vec![],
                graphs,
                external_extents: vec![],
                strided_initializers: vec![],
                execution: Some(Execution {
                    graphs: exec_graphs,
                    ..Default::default()
                }),
            }
        };

        let make_reach = |include_vision: bool| {
            let mut graph_max_offset: HashMap<String, HashMap<String, usize>> = HashMap::from([
                (
                    "verify_b16".into(),
                    HashMap::from([("device-29".into(), (108.17 * MIB as f64) as usize)]),
                ),
                (
                    "prefill64".into(),
                    HashMap::from([("device-29".into(), (67.52 * MIB as f64) as usize)]),
                ),
                (
                    "prefill18432".into(),
                    HashMap::from([
                        ("device-29".into(), (903.88 * MIB as f64) as usize),
                        ("device-25".into(), (45.66 * MIB as f64) as usize),
                    ]),
                ),
            ]);
            if include_vision {
                graph_max_offset.insert(
                    "vision9216".into(),
                    HashMap::from([("device-29".into(), (199.74 * MIB as f64) as usize)]),
                );
            }
            RankReachability {
                graph_allocs: HashMap::new(),
                graph_max_offset,
                is_pure_elastic_scratch: HashMap::from([
                    ("device-29".into(), true),
                    ("device-25".into(), false),
                ]),
                va_scan_complete: true,
                unresolved_vas: Vec::new(),
            }
        };

        // With cache-disjoint vision + 64 MiB guard: vision9216 (199.74 MiB) runs in ScratchMode
        // with the full 910 MiB slab mapped, so perm_end stays at ceil_2m(108.17 + 64) = 174 MiB
        // (elastic = 736 MiB / 368 granules) instead of relying on a 64 MiB guard above vision.
        let plan_vis = plan_elastic_scratch(
            &[make_core(true)],
            &[make_reach(true)],
            DEFAULT_ELASTIC_SCRATCH_GUARD_MIB,
        )
        .expect("plan with vision");
        assert_eq!(plan_vis.per_rank_segments[0].len(), 1);
        assert_eq!(plan_vis.per_rank_segments[0][0].alloc_name, "device-29");
        assert_eq!(plan_vis.per_rank_segments[0][0].perm_end_bytes, 174 * MIB);
        assert_eq!(plan_vis.total_elastic_bytes, 736 * MIB);
        assert_eq!(plan_vis.total_elastic_granules, 368);
        assert!(plan_vis.scratch_graph_names.contains("prefill18432"));
        assert!(plan_vis.scratch_graph_names.contains("vision9216"));
        assert!(!plan_vis.scratch_graph_names.contains("prefill64"));
        assert!(!plan_vis.scratch_graph_names.contains("verify_b16"));
        assert!(plan_vis.has_kv_mode_prefill_fallback);

        // Fail-closed check: if a vision graph ever references a runtime-sized KV cache allocation,
        // it must stay out of ScratchMode and raise perm_end above vision's base + guard (264 MiB).
        let mut core_vis_kv = make_core(true);
        core_vis_kv.allocations.push(Allocation {
            name: "kv_cache_plane".into(),
            memory: Memory::Device,
            address: Some(0x0830_0000_0000),
            nbytes: 0,
            alignment: GRANULE as usize,
            file: None,
            data_spans: vec![],
            sources: vec![],
            relocations: vec![],
            sizing: Some(super::super::wire::Sizing {
                capacity: super::super::wire::Capacity::KvPages as i32,
                unit_bytes: 18_432,
                minimum: 1,
                maximum: 4096,
                pin_in_device: false,
            }),
        });
        let mut reach_vis_kv = make_reach(true);
        reach_vis_kv.graph_allocs.insert(
            "vision9216".into(),
            HashSet::from(["device-29".into(), "kv_cache_plane".into()]),
        );
        let plan_vis_kv = plan_elastic_scratch(
            &[core_vis_kv],
            &[reach_vis_kv],
            DEFAULT_ELASTIC_SCRATCH_GUARD_MIB,
        )
        .expect("plan with cache-referencing vision");
        assert_eq!(
            plan_vis_kv.per_rank_segments[0][0].perm_end_bytes,
            264 * MIB
        );
        assert_eq!(plan_vis_kv.total_elastic_bytes, 646 * MIB);
        assert!(!plan_vis_kv.scratch_graph_names.contains("vision9216"));

        // Without vision + 64 MiB guard: ceil_2m(108.17 + 64) = 174 MiB -> elastic = 736 MiB (368 granules)
        let plan_novis = plan_elastic_scratch(
            &[make_core(false)],
            &[make_reach(false)],
            DEFAULT_ELASTIC_SCRATCH_GUARD_MIB,
        )
        .expect("plan without vision");
        assert_eq!(plan_novis.per_rank_segments[0][0].perm_end_bytes, 174 * MIB);
        assert_eq!(plan_novis.total_elastic_bytes, 736 * MIB);
        assert_eq!(plan_novis.total_elastic_granules, 368);
        assert!(plan_novis.scratch_graph_names.contains("prefill18432"));
    }

    #[test]
    fn kv_mode_prefill_fallback_matches_by_graph_name_across_prefill_variants() {
        use super::super::format::{Allocation, Context, Graph};
        use super::super::protobuf::wire::{Execution, ExecutionGraph};

        let make_graph = |name: &str| Graph {
            name: name.into(),
            flags: 0,
            resource: String::new(),
            node_count: 100,
            edge_count: 0,
            functions: vec![],
            min_compute_sms: 0,
            max_cluster_size: 0,
        };
        let make_core = |exec_graphs: Vec<ExecutionGraph>| Core {
            resources: HashMap::new(),
            architecture: [12, 0],
            context: Context {
                flags: 0,
                cache: 0,
                limits: vec![],
            },
            reservations: vec![],
            allocations: vec![Allocation {
                name: "device-29".into(),
                memory: Memory::Device,
                address: Some(0x0800_4d80_0000),
                nbytes: 512 * (1 << 20),
                alignment: GRANULE as usize,
                file: None,
                data_spans: vec![],
                sources: vec![],
                relocations: vec![],
                sizing: None,
            }],
            modules: vec![],
            functions: vec![],
            events: vec![],
            graphs: exec_graphs.iter().map(|g| make_graph(&g.name)).collect(),
            external_extents: vec![],
            strided_initializers: vec![],
            execution: Some(Execution {
                graphs: exec_graphs,
                ..Default::default()
            }),
        };

        // Case 1: Prefill("prefill512", cap=512) and TerminalPrefill("terminal_prefill256") are
        // KvMode-safe alongside ScratchMode TerminalPrefill("terminal_prefill512", cap=512).
        let core_same_cap = make_core(vec![
            ExecutionGraph {
                name: "decode_b1".into(),
                kind: "decode".into(),
                batch_capacity: 1,
                token_capacity: 1,
                ..Default::default()
            },
            ExecutionGraph {
                name: "prefill512".into(),
                kind: "prefill".into(),
                batch_capacity: 1,
                token_capacity: 512,
                ..Default::default()
            },
            ExecutionGraph {
                name: "terminal_prefill256".into(),
                kind: "terminal_prefill".into(),
                batch_capacity: 1,
                token_capacity: 256,
                ..Default::default()
            },
            ExecutionGraph {
                name: "terminal_prefill512".into(),
                kind: "terminal_prefill".into(),
                batch_capacity: 1,
                token_capacity: 512,
                ..Default::default()
            },
            ExecutionGraph {
                name: "prefill8192".into(),
                kind: "prefill".into(),
                batch_capacity: 1,
                token_capacity: 8192,
                ..Default::default()
            },
        ]);
        let reach_same_cap = RankReachability {
            graph_allocs: HashMap::new(),
            graph_max_offset: HashMap::from([
                (
                    "decode_b1".into(),
                    HashMap::from([("device-29".into(), 64 * (1 << 20))]),
                ),
                (
                    "prefill512".into(),
                    HashMap::from([("device-29".into(), 60 * (1 << 20))]),
                ),
                (
                    "terminal_prefill256".into(),
                    HashMap::from([("device-29".into(), 55 * (1 << 20))]),
                ),
                (
                    "terminal_prefill512".into(),
                    HashMap::from([("device-29".into(), 300 * (1 << 20))]),
                ),
                (
                    "prefill8192".into(),
                    HashMap::from([("device-29".into(), 450 * (1 << 20))]),
                ),
            ]),
            is_pure_elastic_scratch: HashMap::from([("device-29".into(), true)]),
            va_scan_complete: true,
            unresolved_vas: Vec::new(),
        };
        let plan = plan_elastic_scratch(
            &[core_same_cap],
            &[reach_same_cap],
            DEFAULT_ELASTIC_SCRATCH_GUARD_MIB,
        )
        .expect("elastic plan must succeed");
        assert!(
            plan.has_kv_mode_prefill_fallback,
            "KvMode-safe Prefill(\"prefill512\") and TerminalPrefill(\"terminal_prefill256\") must not be masked by TerminalPrefill at cap=512"
        );
        assert!(!plan.scratch_graph_names.contains("prefill512"));
        assert!(!plan.scratch_graph_names.contains("terminal_prefill256"));
        assert!(plan.scratch_graph_names.contains("terminal_prefill512"));
        assert!(plan.scratch_graph_names.contains("prefill8192"));

        // Case 1b: Prefill has a KvMode-safe fallback, but the ONLY declared TerminalPrefill
        // requires ScratchMode -> fail closed (has_kv_mode_prefill_fallback == false) so
        // elastic-page-holding requests never lose terminal prefill completion.
        let core_missing_terminal_fallback = make_core(vec![
            ExecutionGraph {
                name: "decode_b1".into(),
                kind: "decode".into(),
                batch_capacity: 1,
                token_capacity: 1,
                ..Default::default()
            },
            ExecutionGraph {
                name: "prefill512".into(),
                kind: "prefill".into(),
                batch_capacity: 1,
                token_capacity: 512,
                ..Default::default()
            },
            ExecutionGraph {
                name: "terminal_prefill512".into(),
                kind: "terminal_prefill".into(),
                batch_capacity: 1,
                token_capacity: 512,
                ..Default::default()
            },
        ]);
        let reach_missing_terminal = RankReachability {
            graph_allocs: HashMap::new(),
            graph_max_offset: HashMap::from([
                (
                    "decode_b1".into(),
                    HashMap::from([("device-29".into(), 64 * (1 << 20))]),
                ),
                (
                    "prefill512".into(),
                    HashMap::from([("device-29".into(), 60 * (1 << 20))]),
                ),
                (
                    "terminal_prefill512".into(),
                    HashMap::from([("device-29".into(), 300 * (1 << 20))]),
                ),
            ]),
            is_pure_elastic_scratch: HashMap::from([("device-29".into(), true)]),
            va_scan_complete: true,
            unresolved_vas: Vec::new(),
        };
        let plan_no_term = plan_elastic_scratch(
            &[core_missing_terminal_fallback],
            &[reach_missing_terminal],
            DEFAULT_ELASTIC_SCRATCH_GUARD_MIB,
        )
        .expect("elastic plan builds even without terminal fallback");
        assert!(
            !plan_no_term.has_kv_mode_prefill_fallback,
            "missing KvMode-safe TerminalPrefill fallback must fail closed"
        );

        // Case 2: All prefill-family graphs exceed perm_end -> has_kv_mode_prefill_fallback == false.
        let core_none_safe = make_core(vec![
            ExecutionGraph {
                name: "decode_b1".into(),
                kind: "decode".into(),
                batch_capacity: 1,
                token_capacity: 1,
                ..Default::default()
            },
            ExecutionGraph {
                name: "prefill8192".into(),
                kind: "prefill".into(),
                batch_capacity: 1,
                token_capacity: 8192,
                ..Default::default()
            },
            ExecutionGraph {
                name: "scored_prefill8192".into(),
                kind: "scored_prefill".into(),
                batch_capacity: 1,
                token_capacity: 8192,
                ..Default::default()
            },
        ]);
        let reach_none_safe = RankReachability {
            graph_allocs: HashMap::new(),
            graph_max_offset: HashMap::from([
                (
                    "decode_b1".into(),
                    HashMap::from([("device-29".into(), 64 * (1 << 20))]),
                ),
                (
                    "prefill8192".into(),
                    HashMap::from([("device-29".into(), 400 * (1 << 20))]),
                ),
                (
                    "scored_prefill8192".into(),
                    HashMap::from([("device-29".into(), 420 * (1 << 20))]),
                ),
            ]),
            is_pure_elastic_scratch: HashMap::from([("device-29".into(), true)]),
            va_scan_complete: true,
            unresolved_vas: Vec::new(),
        };
        let plan_none = plan_elastic_scratch(
            &[core_none_safe],
            &[reach_none_safe],
            DEFAULT_ELASTIC_SCRATCH_GUARD_MIB,
        )
        .expect("elastic plan builds even without fallback");
        assert!(!plan_none.has_kv_mode_prefill_fallback);
    }

    type AccessCall = (u64, u64, Vec<(usize, i32)>);

    #[derive(Debug, Default)]
    struct MockVmmOps {
        ops: Vec<String>,
        mapped: HashMap<u64, u64>,
        unmap_calls: Vec<(u64, u64)>,
        map_calls: Vec<(u64, u64, u64)>,
        map_attempts: usize,
        fail_map_attempts: HashSet<usize>,
        access_calls: Vec<AccessCall>,
        dtoh_count: usize,
        htod_count: usize,
        memset_count: usize,
        released_handles: Vec<u64>,
        bounce_freed: bool,
        stream_destroyed: bool,
    }

    impl VmmOps for MockVmmOps {
        fn sync_all_contexts(&mut self) -> Result<()> {
            self.ops.push("ctx_sync".into());
            Ok(())
        }
        fn unmap(&mut self, va: u64, bytes: u64) -> Result<()> {
            assert!(
                bytes > 0 && bytes.is_multiple_of(GRANULE),
                "unmap bytes ({bytes}) must be positive multiple of granule ({GRANULE})"
            );
            let count = bytes / GRANULE;
            for i in 0..count {
                let g_va = va + i * GRANULE;
                assert!(
                    self.mapped.remove(&g_va).is_some(),
                    "unmap called on unmapped VA {g_va:#x} (span {va:#x}+{bytes})"
                );
            }
            self.unmap_calls.push((va, bytes));
            self.ops.push(format!("unmap:{va:#x}+{bytes}"));
            Ok(())
        }
        fn map(&mut self, va: u64, bytes: u64, handle: u64) -> Result<()> {
            assert_eq!(bytes, GRANULE, "map must map one physical granule handle");
            self.map_attempts += 1;
            if self.fail_map_attempts.contains(&self.map_attempts) {
                return Err(invalid(format!(
                    "injected map failure at attempt {}",
                    self.map_attempts
                )));
            }
            assert!(
                self.mapped.insert(va, handle).is_none(),
                "map called on already-mapped VA {va:#x}"
            );
            self.map_calls.push((va, bytes, handle));
            self.ops.push(format!("map:{va:#x}<-{handle}"));
            Ok(())
        }
        fn set_access(&mut self, va: u64, bytes: u64, readers: &[(usize, i32)]) -> Result<()> {
            assert!(
                bytes > 0 && bytes.is_multiple_of(GRANULE),
                "set_access bytes ({bytes}) must be positive multiple of granule ({GRANULE})"
            );
            let count = bytes / GRANULE;
            for i in 0..count {
                let g_va = va + i * GRANULE;
                assert!(
                    self.mapped.contains_key(&g_va),
                    "set_access called on unmapped VA {g_va:#x} (span {va:#x}+{bytes})"
                );
            }
            self.access_calls.push((va, bytes, readers.to_vec()));
            self.ops.push(format!("access:{va:#x}+{bytes}"));
            Ok(())
        }
        fn memset_zero_async(&mut self, va: u64, bytes: u64) -> Result<()> {
            self.memset_count += 1;
            self.ops.push(format!("memset0:{va:#x}+{bytes}"));
            Ok(())
        }
        fn dtoh_async(&mut self, host_dst: u64, device_src: u64, bytes: u64) -> Result<()> {
            self.dtoh_count += 1;
            self.ops
                .push(format!("dtoh:{host_dst:#x}<-{device_src:#x}+{bytes}"));
            Ok(())
        }
        fn htod_async(&mut self, device_dst: u64, host_src: u64, bytes: u64) -> Result<()> {
            self.htod_count += 1;
            self.ops
                .push(format!("htod:{device_dst:#x}<-{host_src:#x}+{bytes}"));
            Ok(())
        }
        fn sync_vmm_stream(&mut self) -> Result<()> {
            self.ops.push("stream_sync".into());
            Ok(())
        }
        fn alloc_bounce(&mut self, bytes: usize) -> Result<u64> {
            self.ops.push(format!("alloc_bounce:{bytes}"));
            Ok(0x7000_0000)
        }
        fn free_bounce(&mut self, _host_ptr: u64) {
            self.bounce_freed = true;
            self.ops.push("free_bounce".into());
        }
        fn release_handle(&mut self, handle: u64) {
            self.released_handles.push(handle);
            self.ops.push(format!("release:{handle}"));
        }
        fn destroy_stream(&mut self) {
            self.stream_destroyed = true;
            self.ops.push("destroy_stream".into());
        }
    }

    fn make_mock_core() -> ElasticVmmCore<MockVmmOps> {
        let mut backend = MockVmmOps::default();
        // 3 granules on one KV plane (unit_bytes = 64 KiB -> 32 pages per 2 MiB granule):
        // granule 0: offset 20 MiB -> pages 320..352
        // granule 1: offset 22 MiB -> pages 352..384
        // granule 2: offset 24 MiB -> pages 384..416
        let slots: Vec<ElasticGranuleSlot> = (0..3)
            .map(|i| {
                let kv_offset = (10 + i as u64) * GRANULE;
                let kv_va = 0x1000_0000 + kv_offset;
                let scratch_va = 0x2000_0000 + (i as u64) * GRANULE;
                let handle = 100 + i as u64;
                backend.mapped.insert(kv_va, handle);
                ElasticGranuleSlot {
                    physical_handle: handle,
                    kv_plane_name: "kv-0".into(),
                    kv_va,
                    kv_offset,
                    kv_unit_bytes: 65_536,
                    kv_readers: vec![(0, 0)],
                    scratch_va,
                }
            })
            .collect();
        let zero_spans = vec![ScratchZeroSpan {
            va: 0x2000_0000,
            bytes: 3 * GRANULE,
        }];
        ElasticVmmCore::new(backend, GRANULE, (0, 0), slots, zero_spans).unwrap()
    }

    #[test]
    fn phase_machine_hysteresis_and_zero_copy_fast_path() {
        let mut core = make_mock_core();
        assert_eq!(core.phase(), ElasticPhase::KvMode);

        // No-op when already in KvMode.
        assert!(!core.set_phase(ElasticPhase::KvMode, &[]).unwrap());
        assert_eq!(core.stats().kv_to_scratch, 0);

        // Enter ScratchMode with zero occupied elastic pages -> ZERO PCIe bounce copy!
        assert!(core.set_phase(ElasticPhase::ScratchMode, &[]).unwrap());
        assert_eq!(core.phase(), ElasticPhase::ScratchMode);
        assert!(!core.bounce_dirty());
        assert_eq!(core.backend().dtoh_count, 0);
        assert_eq!(core.backend().htod_count, 0);
        assert_eq!(core.backend().memset_count, 1);
        assert_eq!(core.stats().zero_copy_remaps, 1);
        assert_eq!(core.stats().kv_to_scratch, 1);

        // Consecutive large prefill chunks stay in ScratchMode (hysteresis -> 0 extra remaps!).
        assert!(!core.set_phase(ElasticPhase::ScratchMode, &[]).unwrap());
        assert!(!core.set_phase(ElasticPhase::ScratchMode, &[]).unwrap());
        assert_eq!(core.stats().kv_to_scratch, 1);
        assert_eq!(core.backend().memset_count, 1);

        // Return to KvMode -> zero HtoD copies because nothing was spilled.
        assert!(core.set_phase(ElasticPhase::KvMode, &[]).unwrap());
        assert_eq!(core.phase(), ElasticPhase::KvMode);
        assert_eq!(core.backend().htod_count, 0);
        assert_eq!(core.stats().scratch_to_kv, 1);
    }

    #[test]
    fn phase_machine_partial_bounce_spill_and_restore() {
        let mut core = make_mock_core();
        // Only page 360 is occupied -> intersects ONLY granule 1 (pages 352..384)!
        assert!(core.set_phase(ElasticPhase::ScratchMode, &[360]).unwrap());
        assert!(core.bounce_dirty());
        assert_eq!(core.backend().dtoh_count, 1);
        assert_eq!(core.stats().bounce_spills, 1);
        assert_eq!(core.stats().bounce_bytes_saved, GRANULE);

        // Returning to KvMode restores ONLY granule 1 via HtoD and clears bounce_dirty!
        assert!(core.set_phase(ElasticPhase::KvMode, &[]).unwrap());
        assert!(!core.bounce_dirty());
        assert_eq!(core.backend().htod_count, 1);
        assert_eq!(core.stats().bounce_bytes_restored, GRANULE);
    }

    #[test]
    fn sleep_resets_scratch_mode_and_wake_rebinds_handles() {
        let mut core = make_mock_core();
        assert!(core.set_phase(ElasticPhase::ScratchMode, &[325]).unwrap());
        assert_eq!(core.phase(), ElasticPhase::ScratchMode);

        // Sleep forces return to KvMode and releases all 3 retained physical handles.
        core.prepare_for_sleep().unwrap();
        assert_eq!(core.phase(), ElasticPhase::KvMode);
        assert!(!core.bounce_dirty());
        assert_eq!(core.backend().released_handles, vec![100, 101, 102]);
        assert!(core.set_phase(ElasticPhase::ScratchMode, &[]).is_err());

        // Simulate sleep unmap + wake remap with fresh handles [200, 201, 202].
        core.restore_after_wake(vec![200, 201, 202]).unwrap();
        assert_eq!(core.phase(), ElasticPhase::KvMode);

        // ScratchMode now maps fresh handles [200, 201, 202].
        assert!(core.set_phase(ElasticPhase::ScratchMode, &[]).unwrap());
        assert_eq!(core.backend().mapped.get(&0x2000_0000), Some(&200));

        // Teardown directly from ScratchMode unmaps scratch, returns skipped KV VAs, releases
        // handles, frees bounce buffer, and destroys stream cleanly!
        let skipped = core.teardown();
        assert_eq!(skipped.len(), 3);
        assert_eq!(core.backend().mapped.len(), 0);
        assert!(core.backend().bounce_freed);
        assert!(core.backend().stream_destroyed);
        assert_eq!(
            core.backend().released_handles,
            vec![100, 101, 102, 200, 201, 202]
        );
    }

    #[test]
    fn coalesced_vmm_unmap_and_set_access_issue_one_call_per_contiguous_span() {
        // 5 granules split across 2 discontiguous KV planes (3 on plane 0, 2 on plane 1)
        // aliasing 1 contiguous 5-granule scratch tail.
        let mut backend = MockVmmOps::default();
        let mut slots = Vec::new();
        let plane0_base = 0x1000_0000u64;
        let plane1_base = 0x3000_0000u64;
        let scratch_base = 0x5000_0000u64;
        for i in 0..5u64 {
            let (plane_name, kv_va, kv_offset, kv_readers) = if i < 3 {
                (
                    "kv-0",
                    plane0_base + (10 + i) * GRANULE,
                    (10 + i) * GRANULE,
                    vec![(0, 0), (1, 1)],
                )
            } else {
                let j = i - 3;
                (
                    "kv-1",
                    plane1_base + (20 + j) * GRANULE,
                    (20 + j) * GRANULE,
                    vec![(0, 0)],
                )
            };
            let scratch_va = scratch_base + i * GRANULE;
            let handle = 1000 + i;
            backend.mapped.insert(kv_va, handle);
            slots.push(ElasticGranuleSlot {
                physical_handle: handle,
                kv_plane_name: plane_name.into(),
                kv_va,
                kv_offset,
                kv_unit_bytes: 65_536,
                kv_readers,
                scratch_va,
            });
        }
        let zero_spans = vec![ScratchZeroSpan {
            va: scratch_base,
            bytes: 5 * GRANULE,
        }];
        let mut core = ElasticVmmCore::new(backend, GRANULE, (0, 0), slots, zero_spans).unwrap();

        // KvMode -> ScratchMode: 2 coalesced KV unmaps + 5 granule maps + 1 coalesced scratch set_access!
        assert!(core.set_phase(ElasticPhase::ScratchMode, &[]).unwrap());
        assert_eq!(
            core.backend().unmap_calls,
            vec![
                (plane0_base + 10 * GRANULE, 3 * GRANULE),
                (plane1_base + 20 * GRANULE, 2 * GRANULE),
            ]
        );
        assert_eq!(core.backend().map_calls.len(), 5);
        assert_eq!(
            core.backend().access_calls,
            vec![(scratch_base, 5 * GRANULE, vec![(0, 0)])]
        );

        // ScratchMode -> KvMode: 1 coalesced scratch unmap + 5 granule maps + 2 coalesced KV set_access!
        assert!(core.set_phase(ElasticPhase::KvMode, &[]).unwrap());
        assert_eq!(
            core.backend().unmap_calls,
            vec![
                (plane0_base + 10 * GRANULE, 3 * GRANULE),
                (plane1_base + 20 * GRANULE, 2 * GRANULE),
                (scratch_base, 5 * GRANULE),
            ]
        );
        assert_eq!(core.backend().map_calls.len(), 10);
        assert_eq!(
            core.backend().access_calls,
            vec![
                (scratch_base, 5 * GRANULE, vec![(0, 0)]),
                (
                    plane0_base + 10 * GRANULE,
                    3 * GRANULE,
                    vec![(0, 0), (1, 1)]
                ),
                (plane1_base + 20 * GRANULE, 2 * GRANULE, vec![(0, 0)]),
            ]
        );
    }

    #[test]
    fn set_phase_mid_remap_failure_rolls_back_atomically_and_double_failure_poisons() {
        // Subtest A: mid-remap map failure on KvMode -> ScratchMode with an occupied elastic page
        // rolls back every slot to KvMode, never leaves bounce_dirty stale, and stays unpoisoned.
        let mut core = make_mock_core();
        core.backend_mut().fail_map_attempts.insert(2);
        let err = core
            .set_phase(ElasticPhase::ScratchMode, &[360])
            .expect_err("injected map failure must fail KvMode->ScratchMode");
        assert!(err.to_string().contains("injected map failure"));
        assert_eq!(core.phase(), ElasticPhase::KvMode);
        assert!(!core.is_poisoned());
        assert!(
            !core.bounce_dirty(),
            "failed KvMode->ScratchMode must never leave bounce_dirty stale"
        );
        assert_eq!(core.stats().kv_to_scratch, 0);
        // All 3 KV VAs are mapped back, zero scratch VAs remain mapped.
        for i in 0..3u64 {
            let kv_va = 0x1000_0000 + (10 + i) * GRANULE;
            let scratch_va = 0x2000_0000 + i * GRANULE;
            assert_eq!(core.backend().mapped.get(&kv_va), Some(&(100 + i)));
            assert!(!core.backend().mapped.contains_key(&scratch_va));
        }
        // Subsequent clean zero-copy transition must NOT restore stale bounce data.
        core.backend_mut().fail_map_attempts.clear();
        assert!(core.set_phase(ElasticPhase::ScratchMode, &[]).unwrap());
        assert!(core.set_phase(ElasticPhase::KvMode, &[]).unwrap());
        assert_eq!(core.backend().htod_count, 0);

        // Subtest B: mid-remap failure on ScratchMode -> KvMode with dirty bounce buffer rolls
        // back to ScratchMode while preserving bounce_dirty so a retry restores KV cleanly.
        assert!(core.set_phase(ElasticPhase::ScratchMode, &[360]).unwrap());
        assert!(core.bounce_dirty());
        let next_fail = core.backend().map_attempts + 2;
        core.backend_mut().fail_map_attempts.insert(next_fail);
        assert!(core.set_phase(ElasticPhase::KvMode, &[]).is_err());
        assert_eq!(core.phase(), ElasticPhase::ScratchMode);
        assert!(!core.is_poisoned());
        assert!(core.bounce_dirty());
        for i in 0..3u64 {
            let scratch_va = 0x2000_0000 + i * GRANULE;
            assert_eq!(core.backend().mapped.get(&scratch_va), Some(&(100 + i)));
        }
        core.backend_mut().fail_map_attempts.clear();
        assert!(core.set_phase(ElasticPhase::KvMode, &[]).unwrap());
        assert!(!core.bounce_dirty());
        assert_eq!(core.backend().htod_count, 1);

        // Subtest C: double failure (forward map fails on slot 1, rollback map fails on slot 0)
        // poisons the controller; further transitions and sleep fail closed, and teardown unmaps
        // only actually-mapped scratch slots and reports every non-KV slot without double-unmap.
        let mut poisoned_core = make_mock_core();
        // Attempt 1 maps scratch[0]; attempt 2 fails on scratch[1]; rollback unmaps scratch[0]
        // then attempt 3 fails trying to re-map kv[0].
        poisoned_core.backend_mut().fail_map_attempts.insert(2);
        poisoned_core.backend_mut().fail_map_attempts.insert(3);
        let err = poisoned_core
            .set_phase(ElasticPhase::ScratchMode, &[])
            .expect_err("double failure must poison controller");
        assert!(err.to_string().contains("poisoned"));
        assert!(poisoned_core.is_poisoned());
        assert!(
            poisoned_core.set_phase(ElasticPhase::KvMode, &[]).is_err(),
            "poisoned controller must reject subsequent transitions"
        );
        assert!(
            poisoned_core.prepare_for_sleep().is_err(),
            "poisoned controller must reject sleep"
        );
        let skipped = poisoned_core.teardown();
        assert_eq!(skipped.len(), 3);
        assert!(poisoned_core.backend().mapped.is_empty());
        assert_eq!(
            poisoned_core.backend().released_handles,
            vec![100, 101, 102]
        );
    }
}
