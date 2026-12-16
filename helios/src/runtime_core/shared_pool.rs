/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Single-owner whole-handle CUDA VMM sharing between export-certified phase-exclusive
//! disposable scratch allocations and an elastic device-VRAM KV cache band.
//!
//! Eligibility derives strictly from signed export metadata:
//! - `Allocation.disposable_scratch == true` certified by Heliopause's export verifier.
//! - Non-empty per-graph `Graph.allocations` reachability lists on every retained serving graph.
//!
//! No virtual-address scanning, binary inspection, base-offset heuristics, handle sub-slicing,
//! or simultaneous multi-VA handle aliasing are ever performed.

use std::{
    collections::{HashMap, HashSet},
    ptr::null_mut,
    sync::{
        Arc, Barrier, Mutex, Weak,
        atomic::{AtomicBool, Ordering},
    },
};

use flare_selene::CacheGeometry;

use super::{
    KvCacheExtend,
    driver::{Access, AllocationProperties, CU_STREAM_NON_BLOCKING, Driver, Handle, Location},
    format::{Core, Memory, invalid},
    memory::{
        HostPtBudget, device_tier_kv_bytes, host_tier_kv_bytes, row_backing_bytes,
        snapshot_rows_for_pages,
    },
    sleep::RankVmmState,
};
use crate::{
    Error, ExecutionError, Result,
    execution::{GraphKind, PoolOwner, SharedPoolController},
};

/// One fixed, zero-initialized, exporter-certified disposable scratch allocation eligible
/// to contribute physical backing to the rank's shared physical pool.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct ScratchSegment {
    pub(super) name: String,
    pub(super) address: u64,
    pub(super) nbytes: u64,
    pub(super) alignment: u64,
}

/// Cross-rank eligibility decision derived purely from signed core metadata.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct SharedPoolEligibility {
    /// Per-rank sorted list of eligible disposable scratch segments.
    pub(super) per_rank_scratch: Vec<Vec<ScratchSegment>>,
    /// Unanimous shared-pool byte budget available across every local rank (`min_r sum(nbytes)`).
    pub(super) pool_bytes: u64,
    /// Per-rank CUDA VMM granularity in bytes.
    pub(super) rank_granularities: Vec<u64>,
    /// Parallel to `Execution.graphs`: true for every serving graph that references at least one
    /// eligible disposable scratch allocation on any local rank.
    pub(super) graph_requires_shared_pool: Vec<bool>,
}

/// Unpinned `Capacity::KV_PAGES` plane geometry used to align and map the elastic KV band.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct UnpinnedKvPlane {
    pub(super) name: String,
    pub(super) address: u64,
    pub(super) unit_bytes: u64,
    pub(super) alignment: u64,
}

/// Chosen three-tier KV geometry for a shared physical pool:
/// `[0, permanent_pages)` permanent VRAM + snapshot aliases,
/// `[permanent_pages, permanent_pages + elastic_pages)` elastic VRAM backed by shared handles,
/// `[permanent_pages + elastic_pages, total_pages)` optional host-backed VMM KV.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct SharedPoolKvGeometry {
    pub(super) stride_pages: u64,
    pub(super) permanent_pages: u64,
    pub(super) elastic_pages: u64,
    pub(super) device_pages: u64,
    pub(super) snapshot_rows: u64,
}

/// One whole-handle VMM transfer unit: mapped at `offset = 0` with length `nbytes` to
/// `scratch_va` when `PoolOwner::PrefillScratch` or `kv_va` when `PoolOwner::KvBand`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct SharedChunk {
    pub(super) nbytes: u64,
    pub(super) scratch_alloc_name: String,
    pub(super) scratch_va: u64,
    pub(super) kv_plane_name: String,
    pub(super) kv_plane_base: u64,
    pub(super) kv_va: u64,
}

/// Unshared trailing subrange of a consumed scratch allocation that stays permanently mapped
/// as a standard fixed VMM allocation (zeroed on level-2 wake, 0 B level-1 host backup).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct FixedScratchTail {
    pub(super) name: String,
    pub(super) address: u64,
    pub(super) nbytes: u64,
}

/// Complete per-rank whole-handle chunk plan matching scratch allocations to elastic KV slices.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct RankSharedPoolPlan {
    pub(super) chunks: Vec<SharedChunk>,
    pub(super) consumed_scratch_names: HashSet<String>,
    pub(super) fixed_scratch_tails: Vec<FixedScratchTail>,
    pub(super) total_shared_bytes: u64,
}

/// Per-rank owner of retained whole `CUmemGenericAllocationHandle`s transferred exclusively
/// between `PrefillScratch` and `KvBand` (and released across VMM sleep/wake).
pub(super) struct RankSharedPool {
    pub(super) plan: RankSharedPoolPlan,
    pub(super) handles: Vec<u64>,
    pub(super) owner: PoolOwner,
    pub(super) zero_stream: Handle,
}

// SAFETY: Every CUDA operation on `RankSharedPool` runs under the owning `RankVmmState` mutex
// after binding `context` or `execution_context`.
unsafe impl Send for RankSharedPool {}

/// One freshly created handle staged during VMM wake before multi-rank commit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct StagedSharedHandle {
    pub(super) handle: u64,
    pub(super) scratch_va: u64,
    pub(super) nbytes: usize,
}

pub(super) fn is_phase_exclusive_kind(kind: GraphKind) -> bool {
    matches!(
        kind,
        GraphKind::Prefill
            | GraphKind::TerminalPrefill
            | GraphKind::ScoredPrefill
            | GraphKind::Mixed
            | GraphKind::Vision
            | GraphKind::DiffusionEncode
    )
}

pub(super) fn is_resident_kind(kind: GraphKind) -> bool {
    matches!(
        kind,
        GraphKind::Decode
            | GraphKind::Speculative
            | GraphKind::Resume
            | GraphKind::Init
            | GraphKind::Restore
            | GraphKind::Snapshot
            | GraphKind::DiffusionDenoise
            | GraphKind::DiffusionDecode
    )
}

fn gcd_u64(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}

fn checked_lcm_u64(a: u64, b: u64) -> Option<u64> {
    if a == 0 || b == 0 {
        return None;
    }
    let g = gcd_u64(a, b);
    (a / g).checked_mul(b)
}

/// Evaluate strict fail-closed eligibility for single-owner shared scratch/KV VMM across `cores`.
///
/// Returns `None` (falling back to standard fixed scratch mapping) whenever any invariant fails:
/// - multi-host cluster, integrated GPU, or non-VMM device allocation present;
/// - any retained serving, tuning, or persistent-worker graph lacks signed `Graph.allocations`;
/// - no allocation is certified `disposable_scratch == true`, phase-exclusive only, unreferenced
///   by resident/tuning/worker graphs and execution/peer metadata, and VMM-granularity aligned;
/// - any local rank has zero eligible shared scratch bytes.
pub(super) fn plan_shared_pool_eligibility(
    cores: &[Core],
    is_multi_host: bool,
    any_integrated: bool,
    rank_granularities: &[u64],
    rank_peer_readers: &[&HashMap<u64, Vec<(usize, i32)>>],
    rank_has_non_vmm_device: &[bool],
) -> Option<SharedPoolEligibility> {
    if cores.is_empty()
        || is_multi_host
        || any_integrated
        || cores.len() != rank_granularities.len()
        || cores.len() != rank_peer_readers.len()
        || cores.len() != rank_has_non_vmm_device.len()
        || rank_has_non_vmm_device.iter().any(|&non_vmm| non_vmm)
    {
        return None;
    }

    let mut per_rank_scratch = Vec::with_capacity(cores.len());
    let mut min_pool_bytes = u64::MAX;
    let mut expected_graph_count: Option<usize> = None;
    let mut graph_requires_shared_pool: Vec<bool> = Vec::new();

    for (rank_idx, core) in cores.iter().enumerate() {
        let granularity = rank_granularities[rank_idx];
        if granularity == 0 || !granularity.is_power_of_two() {
            return None;
        }
        let exec = core.execution.as_ref()?;
        if exec.graphs.is_empty() {
            return None;
        }
        match expected_graph_count {
            None => {
                expected_graph_count = Some(exec.graphs.len());
                graph_requires_shared_pool = vec![false; exec.graphs.len()];
            }
            Some(expected) if expected != exec.graphs.len() => return None,
            Some(_) => {}
        }

        let graph_allocs: HashMap<&str, &[String]> = core
            .graphs
            .iter()
            .map(|g| (g.name.as_str(), g.allocations.as_slice()))
            .collect();

        let mut phase_exclusive_allocs: HashSet<&str> = HashSet::new();
        let mut resident_allocs: HashSet<&str> = HashSet::new();
        let mut disallowed_allocs: HashSet<&str> = HashSet::new();

        for eg in &exec.graphs {
            let allocs = graph_allocs.get(eg.name.as_str()).copied()?;
            // Signed per-graph reachability from #1120 is mandatory on every retained serving graph.
            if allocs.is_empty() {
                return None;
            }
            let kind = GraphKind::try_from(eg.kind.as_str()).ok()?;
            if is_phase_exclusive_kind(kind) {
                for name in allocs {
                    phase_exclusive_allocs.insert(name.as_str());
                }
            } else if is_resident_kind(kind) {
                for name in allocs {
                    resident_allocs.insert(name.as_str());
                }
            } else {
                return None;
            }
        }

        for tg in &exec.tuning_graphs {
            let allocs = graph_allocs.get(tg.name.as_str()).copied()?;
            if allocs.is_empty() {
                return None;
            }
            for name in allocs {
                disallowed_allocs.insert(name.as_str());
            }
        }
        for pw in &exec.persistent_workers {
            let allocs = graph_allocs.get(pw.graph.as_str()).copied()?;
            if allocs.is_empty() {
                return None;
            }
            for name in allocs {
                disallowed_allocs.insert(name.as_str());
            }
            if let Some(stop_flag) = &pw.stop_flag {
                disallowed_allocs.insert(stop_flag.allocation.as_str());
            }
            if let Some(metrics) = &pw.metrics {
                disallowed_allocs.insert(metrics.allocation.as_str());
            }
        }
        for buf in &exec.buffers {
            if let Some(reference) = &buf.reference {
                disallowed_allocs.insert(reference.allocation.as_str());
            }
        }
        for channel in &exec.async_transfers {
            disallowed_allocs.insert(channel.device_pool.as_str());
            if let Some(control) = &channel.control {
                disallowed_allocs.insert(control.allocation.as_str());
            }
            if let Some(completions) = &channel.device_completions {
                disallowed_allocs.insert(completions.allocation.as_str());
            }
        }
        // All grammar-delivery buffers live in `exec.buffers` and are already excluded above.
        if let Some(gd) = &exec.grammar_delivery {
            let names = [
                gd.mailbox_buffer.as_str(),
                gd.row_mask_index_buffer.as_str(),
                gd.masks_buffer.as_str(),
            ];
            for buf in &exec.buffers {
                if names.contains(&buf.name.as_str())
                    && let Some(reference) = &buf.reference
                {
                    disallowed_allocs.insert(reference.allocation.as_str());
                }
            }
        }

        let peer_readers = rank_peer_readers[rank_idx];
        let mut eligible = Vec::new();
        let mut eligible_names: HashSet<&str> = HashSet::new();
        let mut rank_bytes = 0u64;

        for alloc in &core.allocations {
            if !alloc.disposable_scratch
                || !matches!(alloc.memory, Memory::Device)
                || alloc.sizing.is_some()
            {
                continue;
            }
            let Some(address) = alloc.address else {
                continue;
            };
            let nbytes = alloc.nbytes as u64;
            let alignment = alloc.alignment as u64;
            if nbytes == 0
                || alignment == 0
                || !alignment.is_multiple_of(granularity)
                || !nbytes.is_multiple_of(granularity)
                || !address.is_multiple_of(granularity)
            {
                continue;
            }
            if alloc.stored_bytes() != 0
                || !alloc.relocations.is_empty()
                || core.strided_destination_bytes(&alloc.name) != 0
            {
                continue;
            }
            if peer_readers
                .get(&address)
                .is_some_and(|readers| readers.iter().any(|&(reader, _)| reader != rank_idx))
            {
                continue;
            }
            let name = alloc.name.as_str();
            if !phase_exclusive_allocs.contains(name)
                || resident_allocs.contains(name)
                || disallowed_allocs.contains(name)
            {
                continue;
            }
            rank_bytes = rank_bytes.checked_add(nbytes)?;
            eligible_names.insert(name);
            eligible.push(ScratchSegment {
                name: alloc.name.clone(),
                address,
                nbytes,
                alignment,
            });
        }

        if eligible.is_empty() || rank_bytes == 0 {
            return None;
        }
        eligible.sort_by(|a, b| a.address.cmp(&b.address).then_with(|| a.name.cmp(&b.name)));
        min_pool_bytes = min_pool_bytes.min(rank_bytes);

        for (idx, eg) in exec.graphs.iter().enumerate() {
            let allocs = graph_allocs[eg.name.as_str()];
            if allocs
                .iter()
                .any(|name| eligible_names.contains(name.as_str()))
            {
                let kind = GraphKind::try_from(eg.kind.as_str()).ok()?;
                if !is_phase_exclusive_kind(kind) {
                    return None;
                }
                graph_requires_shared_pool[idx] = true;
            }
        }
        per_rank_scratch.push(eligible);
    }

    if min_pool_bytes == 0
        || min_pool_bytes == u64::MAX
        || !graph_requires_shared_pool.iter().any(|&req| req)
    {
        return None;
    }

    Some(SharedPoolEligibility {
        per_rank_scratch,
        pool_bytes: min_pool_bytes,
        rank_granularities: rank_granularities.to_vec(),
        graph_requires_shared_pool,
    })
}

/// Collect sorted unpinned (`!pin_in_device`) `Capacity::KV_PAGES` planes on one rank.
pub(super) fn unpinned_kv_planes(core: &Core, granularity: u64) -> Option<Vec<UnpinnedKvPlane>> {
    if granularity == 0 || !granularity.is_power_of_two() {
        return None;
    }
    let mut planes = Vec::new();
    for alloc in &core.allocations {
        let Some(sizing) = alloc.sizing.as_ref() else {
            continue;
        };
        if sizing.capacity != 1 || sizing.pin_in_device {
            continue;
        }
        let address = alloc.address?;
        let alignment = alloc.alignment as u64;
        if sizing.unit_bytes == 0
            || alignment == 0
            || !alignment.is_multiple_of(granularity)
            || !address.is_multiple_of(granularity)
        {
            return None;
        }
        planes.push(UnpinnedKvPlane {
            name: alloc.name.clone(),
            address,
            unit_bytes: sizing.unit_bytes,
            alignment,
        });
    }
    if planes.is_empty() {
        return None;
    }
    planes.sort_unstable_by(|a, b| a.name.cmp(&b.name));
    Some(planes)
}

/// Compute the common page stride `lcm_j(alignment_j / gcd(alignment_j, unit_bytes_j))`
/// across all unpinned `KV_PAGES` planes and all local ranks.
pub(super) fn common_unpinned_stride_pages(
    cores: &[Core],
    rank_granularities: &[u64],
) -> Option<(u64, Vec<Vec<UnpinnedKvPlane>>)> {
    if cores.is_empty() || cores.len() != rank_granularities.len() {
        return None;
    }
    let mut stride_pages = 1u64;
    let mut per_rank_planes = Vec::with_capacity(cores.len());
    for (core, &gran) in cores.iter().zip(rank_granularities) {
        let planes = unpinned_kv_planes(core, gran)?;
        for plane in &planes {
            let g = gcd_u64(plane.alignment, plane.unit_bytes);
            let plane_stride = plane.alignment / g;
            stride_pages = checked_lcm_u64(stride_pages, plane_stride)?;
        }
        per_rank_planes.push(planes);
    }
    (stride_pages > 0).then_some((stride_pages, per_rank_planes))
}

/// Compute the optimal three-tier `(D_perm, D_elastic)` device KV geometry that strictly
/// increases device VRAM KV capacity over `baseline_device_pages` while respecting every
/// permanent VRAM, extent, limit, alignment, and single-sequence invariant.
///
/// Snapshot row aliases are computed strictly against `D_perm` so `[D_perm, D_device)` never
/// carries continuation-row aliases.
#[allow(clippy::too_many_arguments)]
pub(super) fn plan_shared_pool_kv_geometry(
    cores: &[Core],
    available: &[u64],
    eligibility: &SharedPoolEligibility,
    execution: u64,
    minimum_pages: u64,
    max_sequence_pages: u64,
    max_allowed_pages: u64,
    baseline_device_pages: u64,
    capture_reserve: impl Fn(usize, u64) -> Option<u64>,
) -> Result<Option<SharedPoolKvGeometry>> {
    let Some((stride_pages, per_rank_planes)) =
        common_unpinned_stride_pages(cores, &eligibility.rank_granularities)
    else {
        return Ok(None);
    };

    let mut max_elastic_strides = u64::MAX;
    for planes in &per_rank_planes {
        let mut stride_bytes = 0u64;
        for plane in planes {
            let plane_bytes = stride_pages.checked_mul(plane.unit_bytes);
            let Some(plane_bytes) = plane_bytes else {
                return Ok(None);
            };
            let Some(sum) = stride_bytes.checked_add(plane_bytes) else {
                return Ok(None);
            };
            stride_bytes = sum;
        }
        if stride_bytes == 0 {
            return Ok(None);
        }
        max_elastic_strides = max_elastic_strides.min(eligibility.pool_bytes / stride_bytes);
    }
    if max_elastic_strides == 0 || max_elastic_strides == u64::MAX {
        return Ok(None);
    }

    let min_perm_pages = minimum_pages.max(max_sequence_pages).max(1);
    let min_perm_strides = min_perm_pages.div_ceil(stride_pages);
    let max_total_strides = max_allowed_pages / stride_pages;
    if min_perm_strides >= max_total_strides {
        return Ok(None);
    }

    let row_bytes: Vec<u64> = cores
        .iter()
        .map(|core| row_backing_bytes(core, execution))
        .collect::<Result<_>>()?;

    let fits_permanent_vram = |d_perm: u64, d_total: u64| -> Result<bool> {
        for (idx, core) in cores.iter().enumerate() {
            let Some(capture) = capture_reserve(idx, d_total) else {
                return Ok(false);
            };
            let kv = device_tier_kv_bytes(core, d_perm, d_total)?;
            let Some(need) = row_bytes[idx]
                .checked_add(kv)
                .and_then(|n| n.checked_add(capture))
            else {
                return Ok(false);
            };
            if need > available[idx] {
                return Ok(false);
            }
        }
        Ok(true)
    };

    let mut best: Option<(u64, u64)> = None; // (d_perm, d_elastic)
    let upper_elastic = max_elastic_strides.min(max_total_strides - min_perm_strides);
    for k_elastic in 1..=upper_elastic {
        let d_elastic = k_elastic * stride_pages;
        let max_k_perm = max_total_strides - k_elastic;
        if max_k_perm < min_perm_strides {
            continue;
        }
        if !fits_permanent_vram(
            min_perm_strides * stride_pages,
            (min_perm_strides + k_elastic) * stride_pages,
        )? {
            continue;
        }
        let mut lo = min_perm_strides;
        let mut hi = max_k_perm;
        while lo < hi {
            let mid = lo + (hi - lo).div_ceil(2);
            let d_perm = mid * stride_pages;
            let d_device = d_perm + d_elastic;
            if fits_permanent_vram(d_perm, d_device)? {
                lo = mid;
            } else {
                hi = mid - 1;
            }
        }
        let d_perm = lo * stride_pages;
        let d_device = d_perm + d_elastic;
        if d_device <= baseline_device_pages {
            continue;
        }
        let better = match best {
            None => true,
            Some((best_perm, best_elastic)) => {
                let best_total = best_perm + best_elastic;
                d_device > best_total || (d_device == best_total && d_perm > best_perm)
            }
        };
        if better {
            best = Some((d_perm, d_elastic));
        }
    }

    let Some((permanent_pages, elastic_pages)) = best else {
        return Ok(None);
    };
    let snapshot_rows = snapshot_rows_for_pages(cores, execution, permanent_pages)?;
    Ok(Some(SharedPoolKvGeometry {
        stride_pages,
        permanent_pages,
        elastic_pages,
        device_pages: permanent_pages + elastic_pages,
        snapshot_rows,
    }))
}

/// Optional three-tier KV extension (`[0, D_perm)` permanent VRAM + `[D_perm, D_device)` elastic
/// shared-scratch VRAM + `[D_device, total_pages)` host-backed CUDA VMM) when `--kv-cache-extend`
/// is active alongside an eligible shared scratch pool.
///
/// Returns `Ok(None)` to fall back cleanly to the baseline two-tier `HostKvPlan` whenever
/// combining shared scratch with host extension would not increase hot VRAM KV pages or would
/// shrink total KV capacity below the baseline host-extended plan.
#[allow(clippy::too_many_arguments)]
pub(super) fn plan_shared_pool_with_host_extension(
    cores: &[Core],
    available: &[u64],
    eligibility: &SharedPoolEligibility,
    base_geom: &SharedPoolKvGeometry,
    extend: KvCacheExtend,
    execution: u64,
    minimum_pages: u64,
    max_sequence_pages: u64,
    max_allowed_pages: u64,
    baseline_device_pages: u64,
    baseline_total_pages: u64,
    host_ram_available: u64,
    local_ranks: usize,
    host_pt_budget: &HostPtBudget,
    capture_reserve: impl Fn(usize, u64) -> Option<u64>,
) -> Result<Option<(SharedPoolKvGeometry, u64)>> {
    if baseline_total_pages <= base_geom.device_pages {
        return Ok(Some((base_geom.clone(), base_geom.device_pages)));
    }
    let stride = base_geom.stride_pages;
    let min_perm_strides = minimum_pages
        .max(max_sequence_pages)
        .max(1)
        .div_ceil(stride);
    let max_perm_strides = base_geom.permanent_pages / stride;
    if min_perm_strides > max_perm_strides {
        return Ok(None);
    }
    let elastic_pages = base_geom.elastic_pages;
    let ranks = (local_ranks as u64).max(1);
    let per_rank_host = match extend {
        KvCacheExtend::Off => return Ok(Some((base_geom.clone(), base_geom.device_pages))),
        KvCacheExtend::Auto => (host_ram_available / 2) / ranks,
        KvCacheExtend::Ram | KvCacheExtend::Tokens(_) => host_ram_available / ranks,
    };
    let row_bytes: Vec<u64> = cores
        .iter()
        .map(|core| row_backing_bytes(core, execution))
        .collect::<Result<_>>()?;
    let feasible = |d_perm: u64, d_total: u64| -> Result<bool> {
        let d_device = d_perm + elastic_pages;
        if d_device <= baseline_device_pages || d_total < d_device || d_total > max_allowed_pages {
            return Ok(false);
        }
        let mut peak_host = 0u64;
        for core in cores {
            peak_host = peak_host.max(host_tier_kv_bytes(core, d_device, d_total)?);
        }
        if peak_host > per_rank_host {
            return Ok(false);
        }
        let pt_bytes = host_pt_budget.pt_bytes(peak_host);
        for (idx, core) in cores.iter().enumerate() {
            let Some(capture) = capture_reserve(idx, d_total) else {
                return Ok(false);
            };
            let dev_kv = device_tier_kv_bytes(core, d_perm, d_total)?;
            let Some(need) = row_bytes[idx]
                .checked_add(dev_kv)
                .and_then(|n| n.checked_add(pt_bytes))
                .and_then(|n| n.checked_add(capture))
            else {
                return Ok(false);
            };
            if need > available[idx] {
                return Ok(false);
            }
        }
        Ok(true)
    };
    let max_perm_for_total = |d_total: u64| -> Result<Option<u64>> {
        let min_by_baseline = baseline_device_pages
            .saturating_add(1)
            .saturating_sub(elastic_pages)
            .div_ceil(stride);
        let lo_base = min_perm_strides.max(min_by_baseline);
        let hi_strides = max_perm_strides.min(d_total.saturating_sub(elastic_pages) / stride);
        if lo_base > hi_strides {
            return Ok(None);
        }
        // `peak_host(d_perm + elastic, d_total)` is monotonically non-increasing in `d_perm`.
        let host_fits = |k: u64| -> Result<bool> {
            let d_device = k * stride + elastic_pages;
            let mut peak_host = 0u64;
            for core in cores {
                peak_host = peak_host.max(host_tier_kv_bytes(core, d_device, d_total)?);
            }
            Ok(peak_host <= per_rank_host)
        };
        if !host_fits(hi_strides)? {
            return Ok(None);
        }
        let mut lo = lo_base;
        let mut hi = hi_strides;
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            if host_fits(mid)? {
                hi = mid;
            } else {
                lo = mid + 1;
            }
        }
        let host_min_k = lo;
        // Now find the largest `k in [host_min_k, hi_strides]` fitting VRAM.
        if !feasible(host_min_k * stride, d_total)? {
            return Ok(None);
        }
        let mut lo = host_min_k;
        let mut hi = hi_strides;
        while lo < hi {
            let mid = lo + (hi - lo).div_ceil(2);
            if feasible(mid * stride, d_total)? {
                lo = mid;
            } else {
                hi = mid - 1;
            }
        }
        Ok(Some(lo * stride))
    };

    let _ = eligibility;
    let (chosen_perm, chosen_total) = match extend {
        KvCacheExtend::Tokens(_) => {
            let Some(d_perm) = max_perm_for_total(baseline_total_pages)? else {
                return Ok(None);
            };
            (d_perm, baseline_total_pages)
        }
        KvCacheExtend::Auto | KvCacheExtend::Ram => {
            let Some(base_perm) = max_perm_for_total(baseline_total_pages)? else {
                return Ok(None);
            };
            let mut best = (base_perm, baseline_total_pages);
            let mut lo = baseline_total_pages;
            let mut hi = max_allowed_pages;
            while lo < hi {
                let mid = lo + (hi - lo).div_ceil(2);
                if let Some(d_perm) = max_perm_for_total(mid)? {
                    best = (d_perm, mid);
                    lo = mid;
                } else {
                    hi = mid - 1;
                }
            }
            best
        }
        KvCacheExtend::Off => unreachable!(),
    };
    let snapshot_rows = snapshot_rows_for_pages(cores, execution, chosen_perm)?;
    Ok(Some((
        SharedPoolKvGeometry {
            stride_pages: stride,
            permanent_pages: chosen_perm,
            elastic_pages,
            device_pages: chosen_perm + elastic_pages,
            snapshot_rows,
        },
        chosen_total,
    )))
}

/// Match one rank's eligible disposable scratch allocations against its elastic KV slices
/// `[permanent_pages, permanent_pages + elastic_pages)` into whole-handle VMM chunks.
///
/// Every produced `SharedChunk` is a positive multiple of `granularity`, lies wholly inside
/// one scratch allocation and wholly inside one unpinned KV plane, and is mapped at `offset = 0`
/// on both sides. Any unconsumed trailing scratch subrange is returned in `fixed_scratch_tails`.
pub(super) fn build_rank_chunk_plan(
    scratch_segments: &[ScratchSegment],
    unpinned_planes: &[UnpinnedKvPlane],
    permanent_pages: u64,
    elastic_pages: u64,
    granularity: u64,
) -> Result<RankSharedPoolPlan> {
    if granularity == 0 || !granularity.is_power_of_two() {
        return Err(invalid(
            "shared pool requires a power-of-two VMM granularity",
        ));
    }
    if elastic_pages == 0 || unpinned_planes.is_empty() || scratch_segments.is_empty() {
        return Err(invalid(
            "shared pool chunk plan requires non-empty scratch and elastic KV segments",
        ));
    }

    struct KvElasticSegment<'a> {
        plane_name: &'a str,
        plane_base: u64,
        va: u64,
        nbytes: u64,
    }
    let mut kv_segments = Vec::with_capacity(unpinned_planes.len());
    let mut total_kv_bytes = 0u64;
    for plane in unpinned_planes {
        let offset = permanent_pages
            .checked_mul(plane.unit_bytes)
            .ok_or_else(|| invalid("shared pool permanent KV offset overflow"))?;
        let nbytes = elastic_pages
            .checked_mul(plane.unit_bytes)
            .ok_or_else(|| invalid("shared pool elastic KV extent overflow"))?;
        if !offset.is_multiple_of(granularity) || !nbytes.is_multiple_of(granularity) || nbytes == 0
        {
            return Err(invalid(
                "shared pool elastic KV plane boundary is not VMM-granularity aligned",
            ));
        }
        let va = plane
            .address
            .checked_add(offset)
            .ok_or_else(|| invalid("shared pool elastic KV VA overflow"))?;
        total_kv_bytes = total_kv_bytes
            .checked_add(nbytes)
            .ok_or_else(|| invalid("shared pool total elastic KV bytes overflow"))?;
        kv_segments.push(KvElasticSegment {
            plane_name: plane.name.as_str(),
            plane_base: plane.address,
            va,
            nbytes,
        });
    }

    let total_scratch_bytes = scratch_segments.iter().try_fold(0u64, |acc, seg| {
        if seg.nbytes == 0
            || !seg.nbytes.is_multiple_of(granularity)
            || !seg.address.is_multiple_of(granularity)
        {
            return Err(invalid(
                "shared pool scratch segment is not VMM-granularity aligned",
            ));
        }
        acc.checked_add(seg.nbytes)
            .ok_or_else(|| invalid("shared pool scratch bytes overflow"))
    })?;
    if total_kv_bytes > total_scratch_bytes {
        return Err(invalid(format!(
            "shared pool elastic KV bytes ({total_kv_bytes}) exceed eligible scratch bytes ({total_scratch_bytes})"
        )));
    }

    let mut chunks = Vec::with_capacity(scratch_segments.len() + kv_segments.len());
    let mut consumed_scratch_names = HashSet::new();
    let mut fixed_scratch_tails = Vec::new();

    let mut s_idx = 0usize;
    let mut s_off = 0u64;
    let mut k_idx = 0usize;
    let mut k_off = 0u64;

    while k_idx < kv_segments.len() {
        let s_seg = &scratch_segments[s_idx];
        let k_seg = &kv_segments[k_idx];
        let s_rem = s_seg.nbytes - s_off;
        let k_rem = k_seg.nbytes - k_off;
        let step = s_rem.min(k_rem);
        debug_assert!(step > 0 && step.is_multiple_of(granularity));

        consumed_scratch_names.insert(s_seg.name.clone());
        chunks.push(SharedChunk {
            nbytes: step,
            scratch_alloc_name: s_seg.name.clone(),
            scratch_va: s_seg.address + s_off,
            kv_plane_name: k_seg.plane_name.to_owned(),
            kv_plane_base: k_seg.plane_base,
            kv_va: k_seg.va + k_off,
        });

        s_off += step;
        k_off += step;
        if s_off == s_seg.nbytes {
            s_idx += 1;
            s_off = 0;
        }
        if k_off == k_seg.nbytes {
            k_idx += 1;
            k_off = 0;
        }
    }

    if s_idx < scratch_segments.len() && s_off > 0 {
        let s_seg = &scratch_segments[s_idx];
        let tail_bytes = s_seg.nbytes - s_off;
        if tail_bytes > 0 {
            fixed_scratch_tails.push(FixedScratchTail {
                name: s_seg.name.clone(),
                address: s_seg.address + s_off,
                nbytes: tail_bytes,
            });
        }
    }

    Ok(RankSharedPoolPlan {
        chunks,
        consumed_scratch_names,
        fixed_scratch_tails,
        total_shared_bytes: total_kv_bytes,
    })
}

/// Filter `graph_requires_shared_pool` down to only those scratch allocations actually consumed
/// by at least one `SharedChunk` on any rank (so an unconsumed eligible allocation that remained
/// permanently fixed does not force unnecessary phase transitions).
pub(super) fn refine_graph_requires_shared_pool(
    cores: &[Core],
    rank_plans: &[RankSharedPoolPlan],
) -> Result<Vec<bool>> {
    let graph_count = cores[0]
        .execution
        .as_ref()
        .ok_or_else(|| invalid("core lacks execution metadata"))?
        .graphs
        .len();
    let mut requires = vec![false; graph_count];
    for (core, plan) in cores.iter().zip(rank_plans) {
        let exec = core
            .execution
            .as_ref()
            .ok_or_else(|| invalid("core lacks execution metadata"))?;
        let graph_allocs: HashMap<&str, &[String]> = core
            .graphs
            .iter()
            .map(|g| (g.name.as_str(), g.allocations.as_slice()))
            .collect();
        for (idx, eg) in exec.graphs.iter().enumerate() {
            if let Some(allocs) = graph_allocs.get(eg.name.as_str())
                && allocs
                    .iter()
                    .any(|name| plan.consumed_scratch_names.contains(name))
            {
                requires[idx] = true;
            }
        }
    }
    Ok(requires)
}

/// Estimate the peak Linux UVM RM handle charge added by `plan` on one rank
/// (each chunk holds 1 physical handle + at most `max(1, kv_plane_readers)` active mappings,
/// plus any leftover fixed scratch tail).
pub(super) fn plan_handle_charge(
    plan: &RankSharedPoolPlan,
    peer_readers: &HashMap<u64, Vec<(usize, i32)>>,
) -> Result<u64> {
    let mut total = 0u64;
    for chunk in &plan.chunks {
        let kv_readers = peer_readers
            .get(&chunk.kv_plane_base)
            .map_or(1u64, |r| r.len().max(1) as u64);
        total = total
            .checked_add(1)
            .and_then(|n| n.checked_add(kv_readers))
            .ok_or_else(|| invalid("shared pool handle count overflow"))?;
    }
    for _ in &plan.fixed_scratch_tails {
        total = total
            .checked_add(2)
            .ok_or_else(|| invalid("shared pool tail handle count overflow"))?;
    }
    Ok(total)
}

pub(super) type PlaneTailRange = (usize, u64, u64);

/// Build the per-plane elastic and host tail ranges appended to a permanent `[0, D_perm)`
/// `cache_memory::Layout`.
pub(super) fn compute_pinned_and_host_tails(
    geometry: &CacheGeometry,
    permanent_pages: u64,
    device_pages: u64,
    pinned_planes: &[bool],
    plane_alignments: &[u64],
) -> Result<(Vec<PlaneTailRange>, Vec<PlaneTailRange>)> {
    if geometry.planes.len() != pinned_planes.len()
        || geometry.planes.len() != plane_alignments.len()
    {
        return Err(invalid(
            "shared pool tail geometry length mismatch across KV planes",
        ));
    }
    let mut pinned_device_tails = Vec::new();
    let mut unpinned_host_tails = Vec::new();
    for (plane_idx, ((plane, &pinned), &alignment)) in geometry
        .planes
        .iter()
        .zip(pinned_planes)
        .zip(plane_alignments)
        .enumerate()
    {
        if alignment == 0 {
            return Err(invalid("KV plane requires non-zero alignment"));
        }
        let total_aligned = geometry
            .page_capacity
            .checked_mul(plane.unit_bytes)
            .and_then(|b| b.div_ceil(alignment).checked_mul(alignment))
            .ok_or_else(|| invalid("KV plane total extent overflow"))?;
        if pinned {
            let perm_aligned = permanent_pages
                .checked_mul(plane.unit_bytes)
                .and_then(|b| b.div_ceil(alignment).checked_mul(alignment))
                .ok_or_else(|| invalid("pinned KV plane permanent extent overflow"))?;
            if total_aligned > perm_aligned {
                pinned_device_tails.push((plane_idx, perm_aligned, total_aligned - perm_aligned));
            }
        } else if geometry.page_capacity > device_pages {
            let device_end = device_pages
                .checked_mul(plane.unit_bytes)
                .ok_or_else(|| invalid("unpinned KV plane device extent overflow"))?;
            if !device_end.is_multiple_of(alignment) {
                return Err(invalid(
                    "shared pool device KV boundary is not aligned to host VMM granularity",
                ));
            }
            if total_aligned > device_end {
                unpinned_host_tails.push((plane_idx, device_end, total_aligned - device_end));
            }
        }
    }
    Ok((pinned_device_tails, unpinned_host_tails))
}

fn device_allocation_properties(device: i32) -> AllocationProperties {
    AllocationProperties {
        kind: 1,
        handles: 0,
        location: Location { kind: 1, device },
        windows: null_mut(),
        flags: [0; 8],
    }
}

fn local_readwrite_access(device: i32) -> Access {
    Access {
        location: Location { kind: 1, device },
        flags: 3, // CU_MEM_ACCESS_FLAGS_PROT_READWRITE
    }
}

fn kv_readwrite_access(
    device: i32,
    kv_plane_base: u64,
    peer_readers: &HashMap<u64, Vec<(usize, i32)>>,
) -> Vec<Access> {
    let mut devices = vec![device];
    if let Some(readers) = peer_readers.get(&kv_plane_base) {
        for &(_, reader_device) in readers {
            if !devices.contains(&reader_device) {
                devices.push(reader_device);
            }
        }
    }
    devices
        .into_iter()
        .map(|dev| Access {
            location: Location {
                kind: 1,
                device: dev,
            },
            flags: 3,
        })
        .collect()
}

impl RankSharedPool {
    /// Replace the initial monolithic mappings of consumed disposable scratch allocations with
    /// exact chunk-matched retained handles (plus optional fixed tail mappings), starting with
    /// `owner == PoolOwner::PrefillScratch`.
    ///
    /// # Safety
    /// `context` and `execution_context` must be live CUDA contexts on `device`, and all VA
    /// reservations covering `plan.chunks` and `plan.fixed_scratch_tails` must remain valid.
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn create(
        driver: &Driver,
        context: Handle,
        execution_context: Handle,
        device: i32,
        plan: RankSharedPoolPlan,
        allocations: &mut HashMap<String, super::Storage>,
    ) -> Result<Self> {
        let props = device_allocation_properties(device);
        let local_access = local_readwrite_access(device);

        unsafe {
            driver.check(
                "cuCtxSetCurrent(shared_pool_init)",
                (driver.context_set)(context),
            )?;
            // Unmap the initial monolithic fixed scratch mappings first so physical VRAM is
            // returned before creating the exact replacement chunk-matched handles.
            for name in &plan.consumed_scratch_names {
                if let Some(storage) = allocations.get_mut(name) {
                    while let Some((address, nbytes)) = storage.mappings.pop() {
                        driver.check(
                            "cuMemUnmap(shared_pool_reback)",
                            (driver.unmap)(address, nbytes),
                        )?;
                    }
                }
            }

            driver.check(
                "cuCtxSetCurrent(shared_pool_stream)",
                (driver.context_set)(execution_context),
            )?;
            let mut zero_stream = null_mut();
            driver.check(
                "cuStreamCreate(shared_pool)",
                (driver.stream_create)(&mut zero_stream, CU_STREAM_NON_BLOCKING),
            )?;

            driver.check(
                "cuCtxSetCurrent(shared_pool_map)",
                (driver.context_set)(context),
            )?;
            let mut handles: Vec<u64> = Vec::with_capacity(plan.chunks.len());
            let mut mapped_chunks: Vec<(u64, usize)> = Vec::with_capacity(plan.chunks.len());
            let mut mapped_tails: Vec<(String, u64, usize)> =
                Vec::with_capacity(plan.fixed_scratch_tails.len());

            let init_result = (|| -> Result<()> {
                for chunk in &plan.chunks {
                    let bytes = usize::try_from(chunk.nbytes)
                        .map_err(|_| invalid("shared pool chunk size exceeds usize"))?;
                    let mut physical = 0u64;
                    driver.check(
                        "cuMemCreate(shared_pool)",
                        (driver.physical_create)(&mut physical, bytes, &props, 0),
                    )?;
                    let map_status = (driver.map)(chunk.scratch_va, bytes, 0, physical, 0);
                    if map_status != 0 {
                        let _ = (driver.physical_release)(physical);
                        driver.check("cuMemMap(shared_pool)", map_status)?;
                    }
                    handles.push(physical);
                    mapped_chunks.push((chunk.scratch_va, bytes));
                    driver.check(
                        "cuMemSetAccess(shared_pool)",
                        (driver.access)(chunk.scratch_va, bytes, &local_access, 1),
                    )?;
                }

                for tail in &plan.fixed_scratch_tails {
                    let bytes = usize::try_from(tail.nbytes)
                        .map_err(|_| invalid("shared pool tail size exceeds usize"))?;
                    let mut physical = 0u64;
                    driver.check(
                        "cuMemCreate(shared_pool_tail)",
                        (driver.physical_create)(&mut physical, bytes, &props, 0),
                    )?;
                    let map_status = (driver.map)(tail.address, bytes, 0, physical, 0);
                    let _ = (driver.physical_release)(physical);
                    driver.check("cuMemMap(shared_pool_tail)", map_status)?;
                    mapped_tails.push((tail.name.clone(), tail.address, bytes));
                    driver.check(
                        "cuMemSetAccess(shared_pool_tail)",
                        (driver.access)(tail.address, bytes, &local_access, 1),
                    )?;
                }

                driver.check(
                    "cuCtxSetCurrent(shared_pool_zero)",
                    (driver.context_set)(execution_context),
                )?;
                for &(va, bytes) in &mapped_chunks {
                    driver.check(
                        "cuMemsetD8Async(shared_pool)",
                        (driver.memset_d8_async)(va, 0, bytes, zero_stream),
                    )?;
                }
                for &(_, va, bytes) in &mapped_tails {
                    driver.check(
                        "cuMemsetD8Async(shared_pool_tail)",
                        (driver.memset_d8_async)(va, 0, bytes, zero_stream),
                    )?;
                }
                driver.check(
                    "cuStreamSynchronize(shared_pool_init)",
                    (driver.stream_sync)(zero_stream),
                )?;
                Ok(())
            })();

            if let Err(err) = init_result {
                let _ = (driver.context_set)(context);
                for (va, bytes) in mapped_chunks.into_iter().rev() {
                    let _ = (driver.unmap)(va, bytes);
                }
                for handle in handles.drain(..).rev() {
                    let _ = (driver.physical_release)(handle);
                }
                for (_, va, bytes) in mapped_tails.into_iter().rev() {
                    let _ = (driver.unmap)(va, bytes);
                }
                let _ = (driver.context_set)(execution_context);
                let _ = (driver.stream_destroy)(zero_stream);
                return Err(err);
            }

            for (name, va, bytes) in mapped_tails {
                if let Some(storage) = allocations.get_mut(&name) {
                    storage.mappings.push((va, bytes));
                }
            }

            Ok(Self {
                plan,
                handles,
                owner: PoolOwner::PrefillScratch,
                zero_stream,
            })
        }
    }

    /// Execute Phase B of a single-owner whole-handle transfer between `PrefillScratch` and `KvBand`.
    ///
    /// Caller must have already synchronized `execution_context` across EVERY local rank behind a
    /// cross-rank barrier before calling this method. Returns `(result, unmapped_any)` so the
    /// caller can poison all ranks fail-closed if any unmap already occurred.
    ///
    /// # Safety
    /// `context` and `execution_context` must be live and idle with zero references to the
    /// outgoing side.
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn remap_whole_handles(
        &mut self,
        driver: &Driver,
        context: Handle,
        execution_context: Handle,
        device: i32,
        peer_readers: &HashMap<u64, Vec<(usize, i32)>>,
        target: PoolOwner,
    ) -> (Result<()>, bool) {
        if self.owner == target {
            return (Ok(()), false);
        }
        if !matches!(target, PoolOwner::PrefillScratch | PoolOwner::KvBand)
            || self.owner == PoolOwner::Sleeping
            || self.handles.len() != self.plan.chunks.len()
        {
            return (
                Err(invalid(format!(
                    "invalid shared pool transition from {:?} to {:?}",
                    self.owner, target
                ))),
                false,
            );
        }
        let mut unmapped_any = false;
        let outgoing = self.owner;
        let local_access = local_readwrite_access(device);

        let result = unsafe {
            (|| -> Result<()> {
                driver.check(
                    "cuCtxSetCurrent(shared_pool_remap)",
                    (driver.context_set)(context),
                )?;
                // 1. Unmap every outgoing slice BEFORE mapping any incoming slice so no physical
                //    handle is ever simultaneously mapped at two virtual addresses.
                for chunk in &self.plan.chunks {
                    let old_va = match outgoing {
                        PoolOwner::PrefillScratch => chunk.scratch_va,
                        PoolOwner::KvBand => chunk.kv_va,
                        PoolOwner::Sleeping => unreachable!(),
                    };
                    driver.check(
                        "cuMemUnmap(shared_pool_swap)",
                        (driver.unmap)(old_va, chunk.nbytes as usize),
                    )?;
                    unmapped_any = true;
                }

                // 2. Map every retained handle WHOLE (offset = 0) at its new owner's VA and
                //    grant exact read/write permissions (local for scratch; local + peer_readers for KV).
                for (chunk, &handle) in self.plan.chunks.iter().zip(&self.handles) {
                    let bytes = chunk.nbytes as usize;
                    let new_va = match target {
                        PoolOwner::PrefillScratch => chunk.scratch_va,
                        PoolOwner::KvBand => chunk.kv_va,
                        PoolOwner::Sleeping => unreachable!(),
                    };
                    driver.check(
                        "cuMemMap(shared_pool_swap)",
                        (driver.map)(new_va, bytes, 0, handle, 0),
                    )?;
                    match target {
                        PoolOwner::PrefillScratch => {
                            driver.check(
                                "cuMemSetAccess(shared_pool_scratch)",
                                (driver.access)(new_va, bytes, &local_access, 1),
                            )?;
                        }
                        PoolOwner::KvBand => {
                            let access =
                                kv_readwrite_access(device, chunk.kv_plane_base, peer_readers);
                            driver.check(
                                "cuMemSetAccess(shared_pool_kv)",
                                (driver.access)(new_va, bytes, access.as_ptr(), access.len()),
                            )?;
                        }
                        PoolOwner::Sleeping => unreachable!(),
                    }
                }

                // 3. Zero every newly mapped slice asynchronously and drain the stream before
                //    returning so neither stale KV bytes nor stale scratch bytes can leak.
                driver.check(
                    "cuCtxSetCurrent(shared_pool_zero)",
                    (driver.context_set)(execution_context),
                )?;
                for chunk in &self.plan.chunks {
                    let new_va = match target {
                        PoolOwner::PrefillScratch => chunk.scratch_va,
                        PoolOwner::KvBand => chunk.kv_va,
                        PoolOwner::Sleeping => unreachable!(),
                    };
                    driver.check(
                        "cuMemsetD8Async(shared_pool_swap)",
                        (driver.memset_d8_async)(
                            new_va,
                            0,
                            chunk.nbytes as usize,
                            self.zero_stream,
                        ),
                    )?;
                }
                driver.check(
                    "cuStreamSynchronize(shared_pool_swap)",
                    (driver.stream_sync)(self.zero_stream),
                )?;
                self.owner = target;
                Ok(())
            })()
        };
        (result, unmapped_any)
    }

    /// Unmap whichever side currently owns the shared handles and release every physical handle
    /// on VMM GPU sleep (0 B host backup on both level-1 and level-2 sleep).
    ///
    /// # Safety
    /// `context` must be current and synchronized.
    pub(super) unsafe fn unmap_and_release_for_sleep(
        &mut self,
        driver: &Driver,
    ) -> (Result<u64>, bool) {
        if self.owner == PoolOwner::Sleeping {
            return (Ok(0), false);
        }
        let mut unmapped_any = false;
        let outgoing = self.owner;
        let mut reclaimed = 0u64;
        let result = unsafe {
            (|| -> Result<u64> {
                for chunk in &self.plan.chunks {
                    let va = match outgoing {
                        PoolOwner::PrefillScratch => chunk.scratch_va,
                        PoolOwner::KvBand => chunk.kv_va,
                        PoolOwner::Sleeping => unreachable!(),
                    };
                    driver.check(
                        "cuMemUnmap(sleep_shared_pool)",
                        (driver.unmap)(va, chunk.nbytes as usize),
                    )?;
                    unmapped_any = true;
                    reclaimed = reclaimed.saturating_add(chunk.nbytes);
                }
                for handle in self.handles.drain(..) {
                    driver.check(
                        "cuMemRelease(sleep_shared_pool)",
                        (driver.physical_release)(handle),
                    )?;
                }
                self.owner = PoolOwner::Sleeping;
                Ok(reclaimed)
            })()
        };
        if result.is_err() {
            // Release any remaining handles if an unmap/release errored midway to avoid leaks.
            for handle in self.handles.drain(..) {
                unsafe {
                    let _ = (driver.physical_release)(handle);
                }
            }
            self.owner = PoolOwner::Sleeping;
        }
        (result, unmapped_any)
    }

    /// Stage fresh physical handles mapped into `PrefillScratch` during VMM wake without
    /// committing `self.handles` or `self.owner`.
    ///
    /// On any failure (such as CUDA OOM), rolls back every freshly mapped/created handle before
    /// returning `Err` so zero GPU handles leak and wake remains cleanly retryable.
    ///
    /// # Safety
    /// `context` and `execution_context` must be live and `self.owner == PoolOwner::Sleeping`.
    pub(super) unsafe fn stage_wake(
        &self,
        driver: &Driver,
        context: Handle,
        execution_context: Handle,
        device: i32,
    ) -> Result<(Vec<StagedSharedHandle>, u64)> {
        if self.owner != PoolOwner::Sleeping {
            return Err(invalid("cannot wake shared pool while not sleeping"));
        }
        let props = device_allocation_properties(device);
        let local_access = local_readwrite_access(device);
        let mut staged = Vec::with_capacity(self.plan.chunks.len());
        let mut restored_bytes = 0u64;

        let result = unsafe {
            (|| -> Result<()> {
                driver.check(
                    "cuCtxSetCurrent(wake_shared_pool)",
                    (driver.context_set)(context),
                )?;
                for chunk in &self.plan.chunks {
                    let bytes = chunk.nbytes as usize;
                    let mut physical = 0u64;
                    driver.check(
                        "cuMemCreate(wake_shared_pool)",
                        (driver.physical_create)(&mut physical, bytes, &props, 0),
                    )?;
                    let map_status = (driver.map)(chunk.scratch_va, bytes, 0, physical, 0);
                    if map_status != 0 {
                        let _ = (driver.physical_release)(physical);
                        driver.check("cuMemMap(wake_shared_pool)", map_status)?;
                    }
                    staged.push(StagedSharedHandle {
                        handle: physical,
                        scratch_va: chunk.scratch_va,
                        nbytes: bytes,
                    });
                    driver.check(
                        "cuMemSetAccess(wake_shared_pool)",
                        (driver.access)(chunk.scratch_va, bytes, &local_access, 1),
                    )?;
                    restored_bytes = restored_bytes.saturating_add(chunk.nbytes);
                }
                driver.check(
                    "cuCtxSetCurrent(wake_shared_pool_zero)",
                    (driver.context_set)(execution_context),
                )?;
                for item in &staged {
                    driver.check(
                        "cuMemsetD8Async(wake_shared_pool)",
                        (driver.memset_d8_async)(item.scratch_va, 0, item.nbytes, self.zero_stream),
                    )?;
                }
                driver.check(
                    "cuStreamSynchronize(wake_shared_pool)",
                    (driver.stream_sync)(self.zero_stream),
                )?;
                driver.check(
                    "cuCtxSetCurrent(wake_shared_pool_done)",
                    (driver.context_set)(context),
                )?;
                Ok(())
            })()
        };

        if let Err(err) = result {
            unsafe {
                let _ = Self::rollback_staged_wake(driver, context, &staged);
            }
            return Err(err);
        }
        Ok((staged, restored_bytes))
    }

    /// Unmap and release every handle staged by [`Self::stage_wake`] on a single-rank or
    /// cross-rank wake rollback.
    ///
    /// # Safety
    /// `context` must be live and every entry in `staged` must currently be mapped and owned.
    pub(super) unsafe fn rollback_staged_wake(
        driver: &Driver,
        context: Handle,
        staged: &[StagedSharedHandle],
    ) -> Result<()> {
        if staged.is_empty() {
            return Ok(());
        }
        unsafe {
            driver.check(
                "cuCtxSetCurrent(wake_shared_rollback)",
                (driver.context_set)(context),
            )?;
            let mut first_err: Option<Error> = None;
            for item in staged.iter().rev() {
                if let Err(err) = driver.check(
                    "cuMemUnmap(wake_shared_rollback)",
                    (driver.unmap)(item.scratch_va, item.nbytes),
                ) && first_err.is_none()
                {
                    first_err = Some(err);
                }
                if let Err(err) = driver.check(
                    "cuMemRelease(wake_shared_rollback)",
                    (driver.physical_release)(item.handle),
                ) && first_err.is_none()
                {
                    first_err = Some(err);
                }
            }
            if let Some(err) = first_err {
                return Err(err);
            }
        }
        Ok(())
    }

    /// Commit staged wake handles after every rank succeeded.
    pub(super) fn commit_staged_wake(&mut self, staged: Vec<StagedSharedHandle>) {
        debug_assert_eq!(staged.len(), self.plan.chunks.len());
        self.handles = staged.into_iter().map(|s| s.handle).collect();
        self.owner = PoolOwner::PrefillScratch;
    }

    /// Unmap active shared slices, release all retained handles, and destroy the zeroing stream
    /// during rank teardown.
    ///
    /// # Safety
    /// `context` must be current and all GPU streams referencing this pool must have drained.
    pub(super) unsafe fn teardown(
        &mut self,
        driver: &Driver,
        context: Handle,
        execution_context: Handle,
    ) {
        unsafe {
            let _ = (driver.context_set)(context);
            if self.owner != PoolOwner::Sleeping {
                for chunk in &self.plan.chunks {
                    let va = match self.owner {
                        PoolOwner::PrefillScratch => chunk.scratch_va,
                        PoolOwner::KvBand => chunk.kv_va,
                        PoolOwner::Sleeping => unreachable!(),
                    };
                    let _ = (driver.unmap)(va, chunk.nbytes as usize);
                }
            }
            for handle in self.handles.drain(..).rev() {
                let _ = (driver.physical_release)(handle);
            }
            self.owner = PoolOwner::Sleeping;
            if !self.zero_stream.is_null() {
                let _ = (driver.context_set)(execution_context);
                let _ = (driver.stream_destroy)(self.zero_stream);
                self.zero_stream = null_mut();
                let _ = (driver.context_set)(context);
            }
        }
    }
}

/// Multi-rank lockstep `SharedPoolController` backed by `RankVmmState` across all local ranks.
///
/// Shares `transition_lock` with `ModelSleepController` so VMM sleep/wake and shared-pool
/// ownership transfers are strictly serialized even under concurrent callers.
pub(super) struct ModelSharedPoolController {
    ranks: Vec<Weak<Mutex<RankVmmState>>>,
    transition_lock: Arc<Mutex<()>>,
}

impl ModelSharedPoolController {
    pub(super) fn new(
        ranks: Vec<Weak<Mutex<RankVmmState>>>,
        transition_lock: Arc<Mutex<()>>,
    ) -> Arc<Self> {
        Arc::new(Self {
            ranks,
            transition_lock,
        })
    }

    fn upgrade_ranks(&self) -> Result<Vec<Arc<Mutex<RankVmmState>>>> {
        if self.ranks.is_empty() {
            return Err(Error::execution(
                ExecutionError::Closed,
                "shared physical pool has no active ranks",
            ));
        }
        self.ranks
            .iter()
            .map(|weak| {
                weak.upgrade().ok_or_else(|| {
                    Error::execution(
                        ExecutionError::Closed,
                        "native model was dropped while shared physical pool was active",
                    )
                })
            })
            .collect()
    }
}

impl SharedPoolController for ModelSharedPoolController {
    fn owner(&self) -> Result<PoolOwner> {
        let _guard = self
            .transition_lock
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let ranks = self.upgrade_ranks()?;
        let mut consensus: Option<PoolOwner> = None;
        for rank in &ranks {
            let state = rank.lock().unwrap_or_else(|e| e.into_inner());
            let rank_owner = state.shared_pool_owner()?;
            match consensus {
                None => consensus = Some(rank_owner),
                Some(prev) if prev != rank_owner => {
                    return Err(Error::execution(
                        ExecutionError::State,
                        format!(
                            "shared physical pool owner diverged across ranks ({prev:?} vs {rank_owner:?})"
                        ),
                    ));
                }
                Some(_) => {}
            }
        }
        consensus.ok_or_else(|| invalid("shared physical pool has no ranks"))
    }

    fn transition(&self, target: PoolOwner) -> Result<()> {
        if !matches!(target, PoolOwner::PrefillScratch | PoolOwner::KvBand) {
            return Err(invalid(format!(
                "shared physical pool can only transition to PrefillScratch or KvBand (got {target:?})"
            )));
        }
        let _guard = self
            .transition_lock
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let ranks = self.upgrade_ranks()?;
        let rank_count = ranks.len();

        // Check unanimous current owner before spawning worker threads.
        let mut current: Option<PoolOwner> = None;
        for rank in &ranks {
            let state = rank.lock().unwrap_or_else(|e| e.into_inner());
            let rank_owner = state.shared_pool_owner()?;
            match current {
                None => current = Some(rank_owner),
                Some(prev) if prev != rank_owner => {
                    return Err(Error::execution(
                        ExecutionError::State,
                        format!(
                            "shared physical pool owner diverged across ranks ({prev:?} vs {rank_owner:?})"
                        ),
                    ));
                }
                Some(_) => {}
            }
        }
        if current == Some(target) {
            return Ok(());
        }
        if current == Some(PoolOwner::Sleeping) {
            return Err(Error::execution(
                ExecutionError::State,
                "cannot transition shared physical pool while server is sleeping",
            ));
        }

        // Parallel 2-phase lockstep transition across all local ranks:
        // Phase A: Every rank synchronizes its execution context BEFORE any rank calls cuMemUnmap,
        // preventing P2P reads on one rank from faulting on another rank's unmapped KV slice.
        // Phase B: Every rank unmaps outgoing VAs, maps whole handles at offset 0 to incoming VAs,
        // grants exact local/P2P access, zeroes asynchronously, and drains its zeroing stream.
        let barrier = Barrier::new(rank_count);
        let phase_a_failed = AtomicBool::new(false);
        let phase_b_unmapped = AtomicBool::new(false);

        let outcomes: Vec<Result<()>> = std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(rank_count);
            for rank in &ranks {
                let barrier_ref = &barrier;
                let phase_a_failed_ref = &phase_a_failed;
                let phase_b_unmapped_ref = &phase_b_unmapped;
                handles.push(scope.spawn(move || -> Result<()> {
                    let mut state = rank.lock().unwrap_or_else(|e| e.into_inner());
                    let sync_res = state.sync_execution_context_for_shared_pool();
                    if sync_res.is_err() {
                        phase_a_failed_ref.store(true, Ordering::Release);
                    }
                    barrier_ref.wait();
                    sync_res?;
                    if phase_a_failed_ref.load(Ordering::Acquire) {
                        return Ok(());
                    }
                    let (remap_res, unmapped_any) = state.remap_shared_pool(target);
                    if unmapped_any {
                        phase_b_unmapped_ref.store(true, Ordering::Release);
                    }
                    remap_res
                }));
            }
            handles
                .into_iter()
                .map(|h| {
                    h.join().unwrap_or_else(|_| {
                        phase_b_unmapped.store(true, Ordering::Release);
                        Err(Error::execution(
                            ExecutionError::Worker,
                            "shared physical pool rank transition thread panicked",
                        ))
                    })
                })
                .collect()
        });

        let first_err = outcomes.into_iter().find_map(Result::err);
        if let Some(err) = first_err {
            // If any rank already unmapped a slice during Phase B, poison every rank fail-closed
            // so serving never runs with diverged or half-mapped VAs.
            if phase_b_unmapped.load(Ordering::Acquire) {
                for rank in &ranks {
                    let mut state = rank.lock().unwrap_or_else(|e| e.into_inner());
                    state.poison_for_shared_pool_fault();
                }
            }
            return Err(err);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::execution::{SleepController, SleepLevel};
    use crate::runtime_core::{
        Storage,
        cache_memory::Layout,
        driver::{
            CU_DEVICE_ATTRIBUTE_INTEGRATED, CU_MEMORYTYPE_DEVICE, CopyEndpoint, CopyParams,
            MemsetParams,
        },
        format::{Allocation, Context, Graph, Reference, Relocation, RelocationKind},
        memory::HostPtBudget,
        protobuf::wire,
        sleep::{DeviceReloadPlan, FixedVmmAllocation, ModelSleepController},
    };
    use flare_selene::Plane;

    const MIB: u64 = 1 << 20;
    const GRAN: u64 = 2 * MIB;

    fn make_alloc(
        name: &str,
        address: u64,
        nbytes: u64,
        alignment: u64,
        disposable_scratch: bool,
        sizing: Option<wire::Sizing>,
    ) -> Allocation {
        Allocation {
            name: name.to_owned(),
            nbytes: nbytes as usize,
            alignment: alignment as usize,
            file: None,
            data_spans: Vec::new(),
            sources: Vec::new(),
            relocations: Vec::new(),
            address: Some(address),
            memory: Memory::Device,
            sizing,
            disposable_scratch,
        }
    }

    fn make_graph(name: &str, allocations: &[&str]) -> Graph {
        Graph {
            name: name.to_owned(),
            flags: 0,
            resource: String::new(),
            node_count: 1,
            edge_count: 0,
            functions: Vec::new(),
            min_compute_sms: 0,
            max_cluster_size: 0,
            allocations: allocations.iter().map(|s| (*s).to_owned()).collect(),
        }
    }

    fn make_exec_graph(name: &str, kind: &str) -> wire::ExecutionGraph {
        wire::ExecutionGraph {
            name: name.to_owned(),
            kind: kind.to_owned(),
            batch_capacity: 1,
            token_capacity: 64,
            ..Default::default()
        }
    }

    /// Build a realistic 40-layer `gb202-tp3` MXFP4 rank core with 8 KV planes
    /// (4 unpinned latent planes + 4 pinned index planes), `prefill_graph_pool`, and
    /// `decode_graph_pool`.
    fn gb202_tp3_core(prefill_scratch_bytes: u64, disposable: bool) -> Core {
        let mut allocations = vec![
            make_alloc("weights", 0x1000_0000, 16 * MIB, GRAN, false, None),
            make_alloc(
                "decode_graph_pool",
                0x2000_0000,
                112 * MIB,
                GRAN,
                false,
                None,
            ),
            make_alloc(
                "prefill_graph_pool",
                0x3000_0000,
                prefill_scratch_bytes,
                GRAN,
                disposable,
                None,
            ),
            make_alloc(
                "state_rows",
                0x4000_0000,
                0,
                GRAN,
                false,
                Some(wire::Sizing {
                    capacity: 0,
                    unit_bytes: 2 * MIB,
                    minimum: 1,
                    maximum: 1024,
                    pin_in_device: false,
                }),
            ),
        ];
        // Real gb202-tp3 MXFP4 KV plane geometry:
        // 3x unpinned 18,432 B/page + 1x unpinned 36,864 B/page -> stride 1024 pages = 90 MiB
        // 3x pinned 4,352 B/page + 1x pinned 8,704 B/page -> 21,760 B/page
        let kv_specs = [
            ("layer2.latent_page", 0x1_0000_0000u64, 18_432u64, false),
            ("layer8.latent_page", 0x2_0000_0000, 18_432, false),
            ("layer14.latent_page", 0x3_0000_0000, 18_432, false),
            ("layer20.latent_page", 0x4_0000_0000, 36_864, false),
            ("layer2.index_page", 0x5_0000_0000, 4_352, true),
            ("layer8.index_page", 0x6_0000_0000, 4_352, true),
            ("layer14.index_page", 0x7_0000_0000, 4_352, true),
            ("layer20.index_page", 0x8_0000_0000, 8_704, true),
        ];
        for (name, addr, unit, pin) in kv_specs {
            allocations.push(make_alloc(
                name,
                addr,
                0,
                GRAN,
                false,
                Some(wire::Sizing {
                    capacity: 1,
                    unit_bytes: unit,
                    minimum: 1,
                    maximum: 65_536,
                    pin_in_device: pin,
                }),
            ));
        }

        let graphs = vec![
            make_graph("prefill_18432", &["weights", "prefill_graph_pool"]),
            make_graph("terminal_prefill_18432", &["weights", "prefill_graph_pool"]),
            make_graph("vision_4608", &["weights", "prefill_graph_pool"]),
            make_graph("speculative_b16", &["weights", "decode_graph_pool"]),
            make_graph("resume_b16", &["weights", "decode_graph_pool"]),
            make_graph("init_b16", &["weights", "decode_graph_pool"]),
            make_graph("restore_b16", &["weights", "decode_graph_pool"]),
            make_graph("snapshot_b16", &["weights", "decode_graph_pool"]),
        ];
        let exec = wire::Execution {
            max_active: 16,
            graphs: vec![
                make_exec_graph("prefill_18432", "prefill"),
                make_exec_graph("terminal_prefill_18432", "terminal_prefill"),
                make_exec_graph("vision_4608", "vision"),
                make_exec_graph("speculative_b16", "speculative"),
                make_exec_graph("resume_b16", "resume"),
                make_exec_graph("init_b16", "init"),
                make_exec_graph("restore_b16", "restore"),
                make_exec_graph("snapshot_b16", "snapshot"),
            ],
            ..Default::default()
        };

        Core {
            resources: HashMap::new(),
            architecture: [12, 0],
            allocations,
            modules: Vec::new(),
            functions: Vec::new(),
            graphs,
            reservations: Vec::new(),
            execution: Some(exec),
            context: Context::default(),
            events: Vec::new(),
            external_extents: Vec::new(),
            strided_initializers: Vec::new(),
        }
    }

    #[test]
    fn eligibility_accepts_certified_phase_exclusive_and_rejects_every_violation() {
        let empty_peers: HashMap<u64, Vec<(usize, i32)>> = HashMap::new();
        let peers = [&empty_peers, &empty_peers, &empty_peers];
        let grans = [GRAN, GRAN, GRAN];
        let vmm = [false, false, false];

        // 1. Positive 3-rank certified case.
        let cores = [
            gb202_tp3_core(840 * MIB, true),
            gb202_tp3_core(840 * MIB, true),
            gb202_tp3_core(840 * MIB, true),
        ];
        let elig =
            plan_shared_pool_eligibility(&cores, false, false, &grans, &peers, &vmm).unwrap();
        assert_eq!(elig.pool_bytes, 840 * MIB);
        assert_eq!(
            elig.graph_requires_shared_pool,
            vec![true, true, true, false, false, false, false, false]
        );

        // 2. Rejects missing `disposable_scratch` (zero VA scanner fallback!).
        let non_disposable = [gb202_tp3_core(840 * MIB, false)];
        assert!(
            plan_shared_pool_eligibility(
                &non_disposable,
                false,
                false,
                &[GRAN],
                &[&empty_peers],
                &[false]
            )
            .is_none()
        );

        // 3. Rejects missing `#1120` signed `Graph.allocations` on any retained serving graph.
        let mut missing_reach = [gb202_tp3_core(840 * MIB, true)];
        missing_reach[0].graphs[3].allocations.clear();
        assert!(
            plan_shared_pool_eligibility(
                &missing_reach,
                false,
                false,
                &[GRAN],
                &[&empty_peers],
                &[false]
            )
            .is_none()
        );

        // 4. Rejects `disposable_scratch` also referenced by a resident graph (Speculative/Decode).
        let mut resident_ref = [gb202_tp3_core(840 * MIB, true)];
        resident_ref[0].graphs[3]
            .allocations
            .push("prefill_graph_pool".to_owned());
        assert!(
            plan_shared_pool_eligibility(
                &resident_ref,
                false,
                false,
                &[GRAN],
                &[&empty_peers],
                &[false]
            )
            .is_none()
        );

        // 5. Rejects multi-host, integrated GPU, and non-VMM allocations.
        assert!(plan_shared_pool_eligibility(&cores, true, false, &grans, &peers, &vmm).is_none());
        assert!(plan_shared_pool_eligibility(&cores, false, true, &grans, &peers, &vmm).is_none());
        assert!(
            plan_shared_pool_eligibility(
                &cores,
                false,
                false,
                &grans,
                &peers,
                &[false, true, false]
            )
            .is_none()
        );

        // 6. Rejects peer-imported disposable scratch, stored payload bytes, and relocations.
        let mut peer_map = HashMap::new();
        peer_map.insert(0x3000_0000u64, vec![(0usize, 0i32), (1usize, 1i32)]);
        assert!(
            plan_shared_pool_eligibility(
                &cores[..1],
                false,
                false,
                &[GRAN],
                &[&peer_map],
                &[false]
            )
            .is_none()
        );

        let mut payload_backed = [gb202_tp3_core(840 * MIB, true)];
        payload_backed[0].allocations[2].data_spans.push([0, 4096]);
        assert!(
            plan_shared_pool_eligibility(
                &payload_backed,
                false,
                false,
                &[GRAN],
                &[&empty_peers],
                &[false]
            )
            .is_none()
        );

        let mut relocated = [gb202_tp3_core(840 * MIB, true)];
        relocated[0].allocations[2].relocations.push(Relocation {
            offset: 0,
            target: Reference {
                allocation: "weights".to_owned(),
                offset: 0,
            },
            kind: RelocationKind::Pointer,
        });
        assert!(
            plan_shared_pool_eligibility(
                &relocated,
                false,
                false,
                &[GRAN],
                &[&empty_peers],
                &[false]
            )
            .is_none()
        );

        // 7. Rejects asymmetric ranks where one rank lacks eligible scratch.
        let asymmetric = [
            gb202_tp3_core(840 * MIB, true),
            gb202_tp3_core(840 * MIB, false),
        ];
        assert!(
            plan_shared_pool_eligibility(
                &asymmetric,
                false,
                false,
                &[GRAN, GRAN],
                &[&empty_peers, &empty_peers],
                &[false, false],
            )
            .is_none()
        );
    }

    #[test]
    fn stride_and_geometry_match_real_gb202_tp3_mxfp4_kv_planes() {
        let cores = [
            gb202_tp3_core(840 * MIB, true),
            gb202_tp3_core(840 * MIB, true),
            gb202_tp3_core(840 * MIB, true),
        ];
        let empty_peers: HashMap<u64, Vec<(usize, i32)>> = HashMap::new();
        let peers = [&empty_peers, &empty_peers, &empty_peers];
        let grans = [GRAN, GRAN, GRAN];
        let elig = plan_shared_pool_eligibility(&cores, false, false, &grans, &peers, &[false; 3])
            .unwrap();

        let (stride, _) = common_unpinned_stride_pages(&cores, &grans).unwrap();
        assert_eq!(
            stride, 1024,
            "unpinned gb202-tp3 MXFP4 stride must be 1024 pages (90 MiB)"
        );

        // Realistic per-GPU free cache budget on RTX PRO 6000 Blackwell 96 GiB after model weights
        // + 840 MiB prefill_graph_pool (~2.02 GiB budget -> ~18,318 baseline pages = 2.34M tokens).
        let budget = 2_070 * MIB;
        let available = [budget; 3];
        let execution = 17u64;
        let minimum_pages = 1024u64;
        let max_seq_pages = 2048u64; // 262,144 tokens / 128 tokens per page
        let baseline_device_pages = 18_318u64;

        let geom = plan_shared_pool_kv_geometry(
            &cores,
            &available,
            &elig,
            execution,
            minimum_pages,
            max_seq_pages,
            65_536,
            baseline_device_pages,
            |_, _| Some(0),
        )
        .unwrap()
        .expect("gb202-tp3 840 MiB shared scratch must expand VRAM KV");

        assert_eq!(geom.stride_pages, 1024);
        assert_eq!(
            geom.elastic_pages,
            9 * 1024,
            "840 MiB / 90 MiB per stride = 9 strides (9,216 pages)"
        );
        assert_eq!(geom.permanent_pages % 1024, 0);
        assert!(geom.permanent_pages >= max_seq_pages);
        assert!(
            geom.device_pages > baseline_device_pages + 6_000,
            "expected massive VRAM KV jump over baseline (got {} vs {})",
            geom.device_pages,
            baseline_device_pages
        );
        // Verify snapshot rows are computed strictly against permanent_pages (zero elastic aliases!).
        assert_eq!(
            geom.snapshot_rows,
            snapshot_rows_for_pages(&cores, execution, geom.permanent_pages).unwrap()
        );

        // Verify fail-closed when D_perm < max_sequence_pages (no single-sequence prefill deadlock!).
        let too_tight_seq = plan_shared_pool_kv_geometry(
            &cores,
            &[300 * MIB; 3],
            &elig,
            execution,
            minimum_pages,
            8192,
            65_536,
            2048,
            |_, _| Some(0),
        )
        .unwrap();
        assert!(too_tight_seq.is_none());

        // Verify three-tier host extension (`--kv-cache-extend ram`):
        let (ext_geom, total_pages) = plan_shared_pool_with_host_extension(
            &cores,
            &available,
            &elig,
            &geom,
            KvCacheExtend::Ram,
            execution,
            minimum_pages,
            max_seq_pages,
            65_536,
            baseline_device_pages,
            32_768,
            32 * 1024 * MIB,
            3,
            &HostPtBudget::uniform(1),
            |_, _| Some(0),
        )
        .unwrap()
        .expect("three-tier host extension must succeed");
        assert!(ext_geom.device_pages > baseline_device_pages);
        assert!(total_pages > ext_geom.device_pages);
        assert_eq!(
            ext_geom.snapshot_rows,
            snapshot_rows_for_pages(&cores, execution, ext_geom.permanent_pages).unwrap()
        );
    }

    #[test]
    fn chunk_matching_handles_multi_segment_scratch_and_tails_without_subslicing() {
        let scratch = vec![
            ScratchSegment {
                name: "scratch_a".to_owned(),
                address: 0x3000_0000,
                nbytes: 300 * MIB,
                alignment: GRAN,
            },
            ScratchSegment {
                name: "scratch_b".to_owned(),
                address: 0x6000_0000,
                nbytes: 540 * MIB,
                alignment: GRAN,
            },
            ScratchSegment {
                name: "scratch_unconsumed".to_owned(),
                address: 0x9000_0000,
                nbytes: 100 * MIB,
                alignment: GRAN,
            },
        ];
        // Elastic pages = 9,216 (9 * 1024): planes need 162, 162, 162, 324 MiB = 810 MiB total.
        let planes = vec![
            UnpinnedKvPlane {
                name: "layer14.latent_page".to_owned(),
                address: 0x3_0000_0000,
                unit_bytes: 18_432,
                alignment: GRAN,
            },
            UnpinnedKvPlane {
                name: "layer2.latent_page".to_owned(),
                address: 0x1_0000_0000,
                unit_bytes: 18_432,
                alignment: GRAN,
            },
            UnpinnedKvPlane {
                name: "layer20.latent_page".to_owned(),
                address: 0x4_0000_0000,
                unit_bytes: 36_864,
                alignment: GRAN,
            },
            UnpinnedKvPlane {
                name: "layer8.latent_page".to_owned(),
                address: 0x2_0000_0000,
                unit_bytes: 18_432,
                alignment: GRAN,
            },
        ];
        let plan = build_rank_chunk_plan(&scratch, &planes, 16_384, 9_216, GRAN).unwrap();
        assert_eq!(plan.total_shared_bytes, 810 * MIB);
        assert!(
            plan.chunks.len() < 2 + planes.len(),
            "chunk count {} exceeds M + J - 1",
            plan.chunks.len()
        );
        assert!(plan.consumed_scratch_names.contains("scratch_a"));
        assert!(plan.consumed_scratch_names.contains("scratch_b"));
        assert!(!plan.consumed_scratch_names.contains("scratch_unconsumed"));
        assert_eq!(
            plan.fixed_scratch_tails,
            vec![FixedScratchTail {
                name: "scratch_b".to_owned(),
                address: 0x6000_0000 + 510 * MIB,
                nbytes: 30 * MIB,
            }]
        );
        for chunk in &plan.chunks {
            assert!(chunk.nbytes > 0 && chunk.nbytes % GRAN == 0);
            assert_eq!(chunk.scratch_va % GRAN, 0);
            assert_eq!(chunk.kv_va % GRAN, 0);
        }
        assert_eq!(plan.chunks.iter().map(|c| c.nbytes).sum::<u64>(), 810 * MIB);
    }

    #[test]
    fn layout_append_shared_pool_tails_skips_unmapped_elastic_gap_in_zero_ranges() {
        let d_perm = 1024u64;
        let d_elastic = 1024u64;
        let d_dev = d_perm + d_elastic;
        let d_total = d_dev + 512;
        let full_geom = CacheGeometry {
            page_tokens: 128,
            page_capacity: d_total,
            row_capacity: 24,
            row: Plane {
                name: "state_rows".to_owned(),
                address: 0x4000_0000,
                unit_bytes: 2 * MIB,
            },
            planes: vec![
                Plane {
                    name: "latent".to_owned(),
                    address: 0x1_0000_0000,
                    unit_bytes: 18_432,
                },
                Plane {
                    name: "index".to_owned(),
                    address: 0x2_0000_0000,
                    unit_bytes: 4_352,
                },
            ],
            placement: Default::default(),
            codec_fields: Vec::new(),
            snapshot_pages: Vec::new(),
        };
        let mut perm_geom = full_geom.clone();
        perm_geom.page_capacity = d_perm;
        let mut layout = Layout::new(&perm_geom, 17, &[GRAN, GRAN], GRAN).unwrap();
        let pins = [false, true];
        layout
            .append_shared_pool_tails(&full_geom, d_perm, d_dev, &pins)
            .unwrap();

        // Every snapshot alias must stay strictly below D_perm.
        for range in &layout.aliases {
            assert!(range.is_empty() || range.end as u64 <= d_perm);
        }

        let plane_nbytes = vec![
            (
                "latent".to_owned(),
                ((d_total * 18_432).div_ceil(GRAN) * GRAN) as usize,
            ),
            (
                "index".to_owned(),
                ((d_total * 4_352).div_ceil(GRAN) * GRAN) as usize,
            ),
        ];
        let plan = layout.physical_plan(
            &full_geom,
            &plane_nbytes,
            Some(Location { kind: 2, device: 0 }),
        );

        // Elastic gap on unpinned "latent" plane: [d_perm * 18432, d_dev * 18432).
        let gap_start = 0x1_0000_0000 + d_perm * 18_432;
        let gap_end = 0x1_0000_0000 + d_dev * 18_432;
        for &(addr, len) in &plan.zero_ranges {
            let end = addr + len as u64;
            assert!(
                end <= gap_start || addr >= gap_end,
                "zero_range [{addr:#x}, {end:#x}) overlaps unmapped elastic gap [{gap_start:#x}, {gap_end:#x})"
            );
        }
        // Pinned "index" plane must have full continuous zero coverage [0, aligned(d_total * 4352)).
        let idx_end = 0x2_0000_0000 + (d_total * 4_352).div_ceil(GRAN) * GRAN;
        assert!(
            plan.zero_ranges
                .iter()
                .any(|&(a, l)| a == 0x2_0000_0000 && a + l as u64 == idx_end),
            "pinned plane must be zeroed contiguously across permanent+elastic+host"
        );
    }

    #[test]
    fn live_cuda_multichunk_graph_exec_shared_pool_swaps_and_sleep_wake() {
        if std::env::var_os("FLARE_RUN_CUDA_TESTS").as_deref() != Some(std::ffi::OsStr::new("1")) {
            return;
        }
        let driver = Arc::new(Driver::load().expect("load CUDA driver"));
        let mut device = 0i32;
        let mut context: Handle = null_mut();
        let mut integrated = 0i32;
        let mut stream: Handle = null_mut();
        let mut scratch_va = 0u64;
        let mut kv_va = 0u64;
        let scratch_total = 16 * MIB;
        let kv_total = 16 * MIB;

        unsafe {
            driver.check("cuInit", (driver.init)(0)).unwrap();
            driver
                .check("cuDeviceGet", (driver.device)(&mut device, 0))
                .unwrap();
            driver
                .check(
                    "cuDeviceGetAttribute(INTEGRATED)",
                    (driver.device_attribute)(
                        &mut integrated,
                        CU_DEVICE_ATTRIBUTE_INTEGRATED,
                        device,
                    ),
                )
                .unwrap();
            assert_eq!(
                integrated, 0,
                "multi-chunk VMM shared-pool test requires discrete GPU"
            );
            driver
                .check(
                    "cuCtxCreate_v2",
                    (driver.context_create)(&mut context, 0, device),
                )
                .unwrap();
            driver
                .check("cuCtxSetCurrent", (driver.context_set)(context))
                .unwrap();
            driver
                .check(
                    "cuStreamCreate",
                    (driver.stream_create)(&mut stream, CU_STREAM_NON_BLOCKING),
                )
                .unwrap();
            driver
                .check(
                    "cuMemAddressReserve(scratch)",
                    (driver.reserve)(&mut scratch_va, scratch_total as usize, GRAN as usize, 0, 0),
                )
                .unwrap();
            driver
                .check(
                    "cuMemAddressReserve(kv)",
                    (driver.reserve)(&mut kv_va, kv_total as usize, GRAN as usize, 0, 0),
                )
                .unwrap();

            // Initially map monolithic scratch segments (6 MiB + 10 MiB) just like model load does,
            // then replace with chunk-matched whole handles (6 MiB, 2 MiB, 4 MiB) + 4 MiB fixed tail!
            let props = device_allocation_properties(device);
            let access = local_readwrite_access(device);
            let mut allocations: HashMap<String, Storage> = HashMap::new();
            for (name, va, nbytes) in [
                ("scratch_a", scratch_va, 6 * MIB),
                ("scratch_b", scratch_va + 6 * MIB, 10 * MIB),
            ] {
                let mut phys = 0u64;
                driver
                    .check(
                        "cuMemCreate(init_scratch)",
                        (driver.physical_create)(&mut phys, nbytes as usize, &props, 0),
                    )
                    .unwrap();
                let map_rc = (driver.map)(va, nbytes as usize, 0, phys, 0);
                let _ = (driver.physical_release)(phys);
                driver.check("cuMemMap(init_scratch)", map_rc).unwrap();
                driver
                    .check(
                        "cuMemSetAccess(init_scratch)",
                        (driver.access)(va, nbytes as usize, &access, 1),
                    )
                    .unwrap();
                allocations.insert(
                    name.to_owned(),
                    Storage {
                        base: 0,
                        address: va,
                        nbytes: nbytes as usize,
                        memory: Memory::Device,
                        fixed: true,
                        mappings: vec![(va, nbytes as usize)],
                    },
                );
            }

            // Two unpinned KV planes inside the single `kv_va` reservation:
            // plane 0: [kv_va, kv_va + 8 MiB) -> spans handle 0 (6 MiB) + handle 1 (2 MiB)!
            // plane 1: [kv_va + 8 MiB, kv_va + 12 MiB) -> handle 2 (4 MiB)!
            let scratch_segs = vec![
                ScratchSegment {
                    name: "scratch_a".to_owned(),
                    address: scratch_va,
                    nbytes: 6 * MIB,
                    alignment: GRAN,
                },
                ScratchSegment {
                    name: "scratch_b".to_owned(),
                    address: scratch_va + 6 * MIB,
                    nbytes: 10 * MIB,
                    alignment: GRAN,
                },
            ];
            let kv_planes = vec![
                UnpinnedKvPlane {
                    name: "kv_plane_0".to_owned(),
                    address: kv_va,
                    unit_bytes: 2 * MIB,
                    alignment: GRAN,
                },
                UnpinnedKvPlane {
                    name: "kv_plane_1".to_owned(),
                    address: kv_va + 8 * MIB,
                    unit_bytes: 1 * MIB,
                    alignment: GRAN,
                },
            ];
            let plan = build_rank_chunk_plan(&scratch_segs, &kv_planes, 0, 4, GRAN).unwrap();
            assert_eq!(
                plan.chunks.len(),
                3,
                "must produce 3 whole handles (6 MiB, 2 MiB, 4 MiB)"
            );
            assert_eq!(plan.chunks[0].nbytes, 6 * MIB);
            assert_eq!(plan.chunks[1].nbytes, 2 * MIB);
            assert_eq!(plan.chunks[2].nbytes, 4 * MIB);
            assert_eq!(plan.fixed_scratch_tails.len(), 1);
            assert_eq!(plan.fixed_scratch_tails[0].nbytes, 4 * MIB);

            let pool = RankSharedPool::create(
                &driver,
                context,
                context,
                device,
                plan.clone(),
                &mut allocations,
            )
            .unwrap();

            // Build `RankVmmState` + `ModelSharedPoolController` + `ModelSleepController` sharing lock.
            let tail = &plan.fixed_scratch_tails[0];
            let mut active_mappings = HashMap::new();
            active_mappings.insert(
                tail.name.clone(),
                vec![(tail.address, tail.nbytes as usize)],
            );
            let mut allocation_bases = HashMap::new();
            allocation_bases.insert(tail.name.clone(), scratch_va + 6 * MIB);
            let vmm = Arc::new(Mutex::new(RankVmmState::new_for_shared_pool_test(
                Arc::clone(&driver),
                context,
                context,
                device,
                0,
                false,
                vec![FixedVmmAllocation {
                    name: tail.name.clone(),
                    address: tail.address,
                    nbytes: tail.nbytes as usize,
                    pinned: false,
                    preserve_in_level1: false,
                    zero_on_level2_wake: true,
                }],
                active_mappings,
                allocation_bases,
                pool,
                Some(DeviceReloadPlan {
                    source_path: std::path::PathBuf::new(),
                    device_plan: crate::runtime_core::payload::DeviceLoadPlan::empty(),
                    relocations: Vec::new(),
                    capacity_target: None,
                    tuning_output_spans: Vec::new(),
                    cold_wake: None,
                }),
            )));
            let lock = Arc::new(Mutex::new(()));
            let sp_ctrl =
                ModelSharedPoolController::new(vec![Arc::downgrade(&vmm)], Arc::clone(&lock));
            let sleep_ctrl = ModelSleepController::new_with_codecs_and_lock(
                vec![Arc::downgrade(&vmm)],
                None,
                Arc::clone(&lock),
            );

            // Helper to build a real `CUgraphExec` with Memset + cross-boundary Copy!
            let build_graph = |label: &str,
                               dst_a: u64,
                               len_a: usize,
                               val: u8,
                               copy_src: u64,
                               copy_dst: u64,
                               copy_len: usize|
             -> Handle {
                let mut g: Handle = null_mut();
                let mut n1: Handle = null_mut();
                let mut n2: Handle = null_mut();
                let mut exec: Handle = null_mut();
                driver
                    .check(
                        &format!("cuGraphCreate({label})"),
                        (driver.graph_create)(&mut g, 0),
                    )
                    .unwrap();
                let ms = MemsetParams {
                    destination: dst_a,
                    pitch: len_a,
                    value: u32::from(val),
                    element_size: 1,
                    width: len_a,
                    height: 1,
                };
                driver
                    .check(
                        &format!("cuGraphAddMemsetNode({label})"),
                        (driver.graph_memset)(&mut n1, g, std::ptr::null(), 0, &ms, context),
                    )
                    .unwrap();
                let cp = CopyParams {
                    source: CopyEndpoint {
                        memory_type: CU_MEMORYTYPE_DEVICE as i32,
                        device: copy_src,
                        pitch: copy_len,
                        height: 1,
                        ..Default::default()
                    },
                    destination: CopyEndpoint {
                        memory_type: CU_MEMORYTYPE_DEVICE as i32,
                        device: copy_dst,
                        pitch: copy_len,
                        height: 1,
                        ..Default::default()
                    },
                    width: copy_len,
                    height: 1,
                    depth: 1,
                };
                driver
                    .check(
                        &format!("cuGraphAddMemcpyNode({label})"),
                        (driver.graph_copy)(&mut n2, g, &n1, 1, &cp, context),
                    )
                    .unwrap();
                driver
                    .check(
                        &format!("cuGraphInstantiate({label})"),
                        (driver.graph_instantiate)(&mut exec, g, 0),
                    )
                    .unwrap();
                let _ = (driver.graph_destroy)(g);
                exec
            };

            // Scratch graph (built while PrefillScratch is mapped): memset [scratch_va, +8 MiB) to 0x5A
            // (crosses 6 MiB handle 0->1 boundary!), then copy 4 MiB across 6 MiB & 8 MiB boundaries!
            let scratch_exec = build_graph(
                "scratch",
                scratch_va,
                (8 * MIB) as usize,
                0x5A,
                scratch_va + 4 * MIB,
                scratch_va + 8 * MIB,
                (4 * MIB) as usize,
            );
            // Temporarily switch to KvBand to instantiate kv_exec while kv_va is mapped, then switch back.
            sp_ctrl.transition(PoolOwner::KvBand).unwrap();
            // KV graph: memset [kv_va, +8 MiB) to 0xA5 (crosses 6 MiB handle 0->1 boundary inside kv_plane_0!),
            // then copy 4 MiB from kv_va+4 MiB (spanning handle 0 & handle 1!) -> kv_va+8 MiB (handle 2 = kv_plane_1!).
            let kv_exec = build_graph(
                "kv",
                kv_va,
                (8 * MIB) as usize,
                0xA5,
                kv_va + 4 * MIB,
                kv_va + 8 * MIB,
                (4 * MIB) as usize,
            );
            sp_ctrl.transition(PoolOwner::PrefillScratch).unwrap();

            let mut host_buf = vec![0u8; (4 * MIB) as usize];

            // 5 repeated PrefillScratch <-> KvBand cycles with real CUgraphExec execution & bit-exact checks!
            for cycle in 0..5 {
                assert_eq!(sp_ctrl.owner().unwrap(), PoolOwner::PrefillScratch);
                // Verify incoming scratch is zeroed before launch (no residue from prior KvBand!).
                driver
                    .check(
                        "cuMemcpyDtoH(zero_scratch)",
                        (driver.download)(
                            host_buf.as_mut_ptr().cast(),
                            scratch_va + 4 * MIB,
                            host_buf.len(),
                        ),
                    )
                    .unwrap();
                assert!(
                    host_buf.iter().all(|&b| b == 0),
                    "cycle {cycle}: scratch not zeroed"
                );

                driver
                    .check(
                        "cuGraphLaunch(scratch)",
                        (driver.graph_launch)(scratch_exec, stream),
                    )
                    .unwrap();
                driver
                    .check("cuStreamSynchronize", (driver.stream_sync)(stream))
                    .unwrap();
                driver
                    .check(
                        "cuMemcpyDtoH(scratch_out)",
                        (driver.download)(
                            host_buf.as_mut_ptr().cast(),
                            scratch_va + 8 * MIB,
                            host_buf.len(),
                        ),
                    )
                    .unwrap();
                assert!(
                    host_buf.iter().all(|&b| b == 0x5A),
                    "cycle {cycle}: scratch cross-chunk copy mismatch"
                );

                // Swap PrefillScratch -> KvBand.
                sp_ctrl.transition(PoolOwner::KvBand).unwrap();
                assert_eq!(sp_ctrl.owner().unwrap(), PoolOwner::KvBand);
                // Verify zeroing scrubbed 0x5A before KvBand reads.
                driver
                    .check(
                        "cuMemcpyDtoH(zero_kv)",
                        (driver.download)(
                            host_buf.as_mut_ptr().cast(),
                            kv_va + 4 * MIB,
                            host_buf.len(),
                        ),
                    )
                    .unwrap();
                assert!(
                    host_buf.iter().all(|&b| b == 0),
                    "cycle {cycle}: kv band not zeroed"
                );

                driver
                    .check("cuGraphLaunch(kv)", (driver.graph_launch)(kv_exec, stream))
                    .unwrap();
                driver
                    .check("cuStreamSynchronize", (driver.stream_sync)(stream))
                    .unwrap();
                driver
                    .check(
                        "cuMemcpyDtoH(kv_out)",
                        (driver.download)(
                            host_buf.as_mut_ptr().cast(),
                            kv_va + 8 * MIB,
                            host_buf.len(),
                        ),
                    )
                    .unwrap();
                assert!(
                    host_buf.iter().all(|&b| b == 0xA5),
                    "cycle {cycle}: kv cross-chunk copy mismatch"
                );

                // Swap back KvBand -> PrefillScratch.
                sp_ctrl.transition(PoolOwner::PrefillScratch).unwrap();
                assert_eq!(sp_ctrl.owner().unwrap(), PoolOwner::PrefillScratch);
            }

            // Exercise Level-1 sleep/wake starting from KvBand!
            sp_ctrl.transition(PoolOwner::KvBand).unwrap();
            let l1_sleep = sleep_ctrl.sleep(SleepLevel::Level1).unwrap();
            assert_eq!(
                l1_sleep.host_backup_bytes, 0,
                "disposable scratch must use 0 B Level-1 backup"
            );
            assert_eq!(l1_sleep.reclaimed_bytes, scratch_total);
            assert_eq!(sp_ctrl.owner().unwrap(), PoolOwner::Sleeping);
            let l1_wake = sleep_ctrl.wake().unwrap();
            assert_eq!(l1_wake.restored_bytes, scratch_total);
            assert_eq!(sp_ctrl.owner().unwrap(), PoolOwner::PrefillScratch);

            // Launch both graphs again after Level-1 wake!
            driver
                .check(
                    "cuGraphLaunch(scratch_post_l1)",
                    (driver.graph_launch)(scratch_exec, stream),
                )
                .unwrap();
            driver
                .check("cuStreamSynchronize", (driver.stream_sync)(stream))
                .unwrap();
            driver
                .check(
                    "cuMemcpyDtoH(post_l1)",
                    (driver.download)(
                        host_buf.as_mut_ptr().cast(),
                        scratch_va + 8 * MIB,
                        host_buf.len(),
                    ),
                )
                .unwrap();
            assert!(host_buf.iter().all(|&b| b == 0x5A));

            // Exercise Level-2 sleep/wake starting from PrefillScratch!
            let l2_sleep = sleep_ctrl.sleep(SleepLevel::Level2).unwrap();
            assert_eq!(l2_sleep.reclaimed_bytes, scratch_total);
            assert_eq!(sp_ctrl.owner().unwrap(), PoolOwner::Sleeping);
            let l2_wake = sleep_ctrl.wake().unwrap();
            assert_eq!(l2_wake.restored_bytes, scratch_total);
            assert_eq!(sp_ctrl.owner().unwrap(), PoolOwner::PrefillScratch);

            sp_ctrl.transition(PoolOwner::KvBand).unwrap();
            driver
                .check(
                    "cuGraphLaunch(kv_post_l2)",
                    (driver.graph_launch)(kv_exec, stream),
                )
                .unwrap();
            driver
                .check("cuStreamSynchronize", (driver.stream_sync)(stream))
                .unwrap();
            driver
                .check(
                    "cuMemcpyDtoH(post_l2)",
                    (driver.download)(
                        host_buf.as_mut_ptr().cast(),
                        kv_va + 8 * MIB,
                        host_buf.len(),
                    ),
                )
                .unwrap();
            assert!(host_buf.iter().all(|&b| b == 0xA5));

            // Exercise atomic wake-rollback (`stage_wake` -> `rollback_staged_wake`) while sleeping
            // to verify zero GPU handle/VRAM leaks on aborted multi-rank wake!
            let _ = sleep_ctrl.sleep(SleepLevel::Level2).unwrap();
            assert_eq!(sp_ctrl.owner().unwrap(), PoolOwner::Sleeping);
            let mut free_before_stage = 0usize;
            let mut total_mem = 0usize;
            driver
                .check("cuCtxSetCurrent", (driver.context_set)(context))
                .unwrap();
            driver
                .check(
                    "cuMemGetInfo_v2(before_stage)",
                    (driver.memory_info)(&mut free_before_stage, &mut total_mem),
                )
                .unwrap();
            let staged = {
                let state = vmm.lock().unwrap();
                state.stage_shared_pool_wake_for_test().unwrap()
            };
            assert_eq!(staged.len(), 3);
            RankSharedPool::rollback_staged_wake(&driver, context, &staged).unwrap();
            let mut free_after_rollback = 0usize;
            driver
                .check(
                    "cuMemGetInfo_v2(after_rollback)",
                    (driver.memory_info)(&mut free_after_rollback, &mut total_mem),
                )
                .unwrap();
            assert!(
                free_after_rollback.abs_diff(free_before_stage) <= (2 * MIB) as usize,
                "staged wake rollback leaked GPU memory (before={free_before_stage}, after={free_after_rollback})"
            );
            // Retry real wake cleanly after rollback!
            let _ = sleep_ctrl.wake().unwrap();
            assert_eq!(sp_ctrl.owner().unwrap(), PoolOwner::PrefillScratch);

            // Teardown cleanly.
            let _ = (driver.executable_destroy)(scratch_exec);
            let _ = (driver.executable_destroy)(kv_exec);
            let _ = (driver.stream_destroy)(stream);
            {
                let mut state = vmm.lock().unwrap();
                let mappings = state.take_teardown_mappings();
                for (addr, len) in mappings {
                    let _ = (driver.unmap)(addr, len);
                }
            }
            let _ = (driver.release_address)(scratch_va, scratch_total as usize);
            let _ = (driver.release_address)(kv_va, kv_total as usize);
            let _ = (driver.context_destroy)(context);
        }
    }
}
