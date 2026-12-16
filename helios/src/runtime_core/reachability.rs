/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Opt-in read-only VA/offset and pure-scratch slab scanner for `--elastic-scratch-vmm`.
//!
//! Invoked **only** when `--elastic-scratch-vmm` is explicitly enabled. Scans captured graph
//! records, module globals, and small initialized fixed device allocations directly from
//! unmodified `.core` packages to classify pure zero-initialized scratch slabs and record
//! per-graph maximum observed offsets fail-closed.

use std::collections::{HashMap, HashSet};
use std::thread;

use super::{
    format::{Core, Memory, Node, Relocation, invalid},
    payload::Files,
    protobuf::{self, wire},
};
use crate::Result;

/// Upper size limit for scanning initialized fixed `Memory::Device` allocations for embedded
/// 8-byte device/peer pointer tables (e.g. `device-21` -> `device-23, peer-*`).
const MAX_INDIRECT_SCAN_ALLOC_BYTES: usize = 64 * 1024 * 1024;

#[derive(Clone, Copy, Debug)]
struct VaInterval {
    start: u64,
    end: u64,
    alloc_idx: usize,
}

/// Per-rank read-only VA/offset and pure-scratch classification for `--elastic-scratch-vmm`.
#[derive(Clone, Debug, Default)]
pub(super) struct RankReachability {
    /// Per-graph reached allocation names (including module globals and transitive indirect edges).
    pub graph_allocs: HashMap<String, HashSet<String>>,
    /// Per-graph maximum observed byte offset per allocation name.
    /// For kernel pointer arguments and relocations this records the pointer base offset;
    /// for `Memset`, `Copy`, and `BatchMemOp` nodes it records the full `[offset, offset + nbytes)` end.
    pub graph_max_offset: HashMap<String, HashMap<String, usize>>,
    /// Strict pure-scratch eligibility per allocation name (used by Phase-Elastic VMM).
    pub is_pure_elastic_scratch: HashMap<String, bool>,
    /// Fail-closed flag: `true` only when every scanned graph had zero unresolved 8-byte aligned
    /// pointers falling inside the rank's VA reservations outside known allocations.
    pub va_scan_complete: bool,
    /// Unresolved aligned-8 virtual addresses that landed inside a reservation window.
    #[cfg(test)]
    pub unresolved_vas: Vec<u64>,
}

/// Deployment-wide read-only VA/offset scan across all local ranks.
#[derive(Clone, Debug, Default)]
pub(super) struct DeploymentReachability {
    pub ranks: Vec<RankReachability>,
    #[cfg(test)]
    pub va_scan_complete: bool,
}

/// Analyze all ranks' selected `Core`s directly from their graph and payload files.
///
/// Called only when `--elastic-scratch-vmm` is explicitly enabled.
pub(super) fn analyze_cores<F: Files>(
    cores: &[Core],
    files: &F,
    peer_memory: &[wire::PeerMemory],
    roce_pinned_addrs: &[Vec<u64>],
) -> Result<DeploymentReachability> {
    if cores.is_empty() {
        return Ok(DeploymentReachability::default());
    }
    let ranks = if cores.len() == 1 {
        let pinned = roce_pinned_addrs.first().map_or(&[][..], Vec::as_slice);
        vec![analyze_rank(0, &cores[0], files, peer_memory, pinned)?]
    } else {
        thread::scope(|scope| {
            let handles: Vec<_> = cores
                .iter()
                .enumerate()
                .map(|(rank_idx, core)| {
                    let pinned = roce_pinned_addrs
                        .get(rank_idx)
                        .map_or(&[][..], Vec::as_slice);
                    scope.spawn(move || analyze_rank(rank_idx, core, files, peer_memory, pinned))
                })
                .collect();
            handles
                .into_iter()
                .map(|handle| {
                    handle
                        .join()
                        .map_err(|_| invalid("elastic scratch scanner thread panicked"))?
                })
                .collect::<Result<Vec<_>>>()
        })?
    };
    #[cfg(test)]
    let va_scan_complete = ranks.iter().all(|rank| rank.va_scan_complete);
    Ok(DeploymentReachability {
        ranks,
        #[cfg(test)]
        va_scan_complete,
    })
}

fn analyze_rank<F: Files>(
    rank_idx: usize,
    core: &Core,
    files: &F,
    peer_memory: &[wire::PeerMemory],
    roce_pinned_addrs: &[u64],
) -> Result<RankReachability> {
    let alloc_index_by_name: HashMap<&str, usize> = core
        .allocations
        .iter()
        .enumerate()
        .map(|(idx, alloc)| (alloc.name.as_str(), idx))
        .collect();
    let module_index_by_name: HashMap<&str, usize> = core
        .modules
        .iter()
        .enumerate()
        .map(|(idx, module)| (module.name.as_str(), idx))
        .collect();
    let func_module_by_id: HashMap<usize, usize> = core
        .functions
        .iter()
        .filter_map(|func| {
            module_index_by_name
                .get(func.module.as_str())
                .map(|&mod_idx| (func.id, mod_idx))
        })
        .collect();

    // Build sorted fixed-VA intervals for every allocation with an address.
    let mut alloc_intervals: Vec<VaInterval> = core
        .allocations
        .iter()
        .enumerate()
        .filter_map(|(alloc_idx, alloc)| {
            let start = alloc.address?;
            let extent = alloc.extent() as u64;
            let end = start.checked_add(extent)?;
            (extent > 0).then_some(VaInterval {
                start,
                end,
                alloc_idx,
            })
        })
        .collect();
    alloc_intervals.sort_unstable_by_key(|iv| iv.start);

    // Build merged reservation intervals clipped to `[min_alloc_start, max_alloc_end)` within each
    // reservation so packed `(small_u32, dim)` constants landing in the unmapped `[res_base,
    // res_base + 2 MiB)` guard hole (e.g. `0x0800_0000_0006` = `(6, 2048)`) are ignored while any
    // unresolved pointer landing in an interior gap between allocations fails closed.
    let raw_reservations: Vec<(u64, u64)> = core
        .reservations
        .iter()
        .filter_map(|res| {
            let res_end = res.address.checked_add(res.nbytes as u64)?;
            if res.nbytes == 0 {
                return None;
            }
            let mut min_s = u64::MAX;
            let mut max_e = 0u64;
            for iv in &alloc_intervals {
                if iv.start >= res.address && iv.end <= res_end {
                    min_s = min_s.min(iv.start);
                    max_e = max_e.max(iv.end);
                }
            }
            (min_s < max_e).then_some((min_s, max_e))
        })
        .collect();
    let reservation_intervals = super::merge_sorted_intervals(raw_reservations);

    let va_floor = alloc_intervals
        .first()
        .map(|iv| iv.start)
        .into_iter()
        .chain(reservation_intervals.first().map(|&(s, _)| s))
        .min()
        .unwrap_or(u64::MAX);
    let va_ceil = alloc_intervals
        .iter()
        .map(|iv| iv.end)
        .chain(reservation_intervals.iter().map(|&(_, e)| e))
        .max()
        .unwrap_or(0);

    let mut sync_or_barrier_indices: HashSet<usize> = HashSet::new();
    let mut exec_buffer_indices: HashSet<usize> = HashSet::new();
    let mut peer_indices: HashSet<usize> = HashSet::new();

    // Identify PeerMemory owners and Memory::Peer imports.
    for (idx, alloc) in core.allocations.iter().enumerate() {
        if matches!(alloc.memory, Memory::Peer) {
            peer_indices.insert(idx);
        }
        if let Some(start) = alloc.address {
            let end = start.saturating_add(alloc.extent() as u64);
            if roce_pinned_addrs
                .iter()
                .any(|&addr| addr >= start && addr < end)
            {
                sync_or_barrier_indices.insert(idx);
            }
        }
    }
    for peer in peer_memory {
        let Some(peer_end) = peer.address.checked_add(peer.nbytes) else {
            continue;
        };
        for (idx, alloc) in core.allocations.iter().enumerate() {
            if let Some(start) = alloc.address {
                let end = start.saturating_add(alloc.extent() as u64);
                if start < peer_end
                    && peer.address < end
                    && (matches!(alloc.memory, Memory::Peer)
                        || (peer.owner as usize == rank_idx
                            && matches!(alloc.memory, Memory::Device)))
                {
                    peer_indices.insert(idx);
                }
            }
        }
    }

    // Collect Execution.buffers, PersistentWorker, and AsyncTransfer references.
    if let Some(execution) = &core.execution {
        for buffer in &execution.buffers {
            if let Some(reference) = &buffer.reference
                && let Some(&idx) = alloc_index_by_name.get(reference.allocation.as_str())
            {
                exec_buffer_indices.insert(idx);
            }
        }
        for worker in &execution.persistent_workers {
            if let Some(stop_flag) = &worker.stop_flag
                && let Some(&idx) = alloc_index_by_name.get(stop_flag.allocation.as_str())
            {
                sync_or_barrier_indices.insert(idx);
            }
            if let Some(metrics) = &worker.metrics
                && let Some(&idx) = alloc_index_by_name.get(metrics.allocation.as_str())
            {
                sync_or_barrier_indices.insert(idx);
            }
        }
        for channel in &execution.async_transfers {
            if let Some(&idx) = alloc_index_by_name.get(channel.device_pool.as_str()) {
                sync_or_barrier_indices.insert(idx);
            }
            if let Some(control) = &channel.control
                && let Some(&idx) = alloc_index_by_name.get(control.allocation.as_str())
            {
                sync_or_barrier_indices.insert(idx);
            }
            if let Some(completions) = &channel.device_completions
                && let Some(&idx) = alloc_index_by_name.get(completions.allocation.as_str())
            {
                sync_or_barrier_indices.insert(idx);
            }
        }
    }

    // Scan Module.globals for explicit relocations and fixed-VA pointers.
    let mut module_allocs: Vec<Vec<usize>> = vec![Vec::new(); core.modules.len()];
    for (mod_idx, module) in core.modules.iter().enumerate() {
        let mut touched = HashSet::new();
        for global in &module.globals {
            for reloc in &global.relocations {
                if let Some(&tgt_idx) = alloc_index_by_name.get(reloc.target.allocation.as_str()) {
                    touched.insert(tgt_idx);
                    sync_or_barrier_indices.insert(tgt_idx);
                }
            }
            if global.nbytes >= 8
                && !global.file.is_empty()
                && let Ok(bytes) = files.read(core, &global.file)
            {
                for window in bytes.windows(8) {
                    let val = u64::from_le_bytes(window.try_into().unwrap());
                    if val >= va_floor
                        && val <= va_ceil
                        && let Some((tgt_idx, _)) = lookup_va(&alloc_intervals, val)
                    {
                        touched.insert(tgt_idx);
                        sync_or_barrier_indices.insert(tgt_idx);
                    }
                }
            }
        }
        module_allocs[mod_idx] = touched.into_iter().collect();
    }

    // Build indirect pointer-table edges from explicit Allocation.relocations and initialized
    // fixed Memory::Device allocations <= 64 MiB.
    let mut indirect_edges_idx: Vec<Vec<usize>> = vec![Vec::new(); core.allocations.len()];
    let mut indirect_sources: HashSet<usize> = HashSet::new();
    let mut indirect_targets: HashSet<usize> = HashSet::new();
    for (alloc_idx, alloc) in core.allocations.iter().enumerate() {
        let mut targets = HashSet::new();
        for reloc in &alloc.relocations {
            if let Some(&tgt_idx) = alloc_index_by_name.get(reloc.target.allocation.as_str()) {
                targets.insert(tgt_idx);
            }
        }
        if matches!(alloc.memory, Memory::Device)
            && alloc.sizing.is_none()
            && alloc.nbytes <= MAX_INDIRECT_SCAN_ALLOC_BYTES
            && alloc.stored_bytes() > 0
        {
            scan_allocation_pointer_table(
                files,
                core,
                alloc,
                &alloc_intervals,
                va_floor,
                va_ceil,
                &mut targets,
            )?;
        }
        targets.remove(&alloc_idx);
        if !targets.is_empty() {
            indirect_sources.insert(alloc_idx);
            for &tgt_idx in &targets {
                indirect_targets.insert(tgt_idx);
            }
            indirect_edges_idx[alloc_idx] = targets.into_iter().collect();
        }
    }

    // Scan every graph in core.graphs.
    let mut graph_allocs = HashMap::with_capacity(core.graphs.len());
    let mut graph_max_offset = HashMap::with_capacity(core.graphs.len());
    let mut unresolved_vas = Vec::new();
    let mut unresolved_seen = HashSet::new();
    let all_have_fixed_va = core.allocations.iter().all(|a| a.address.is_some());
    let mut va_scan_complete = !core.graphs.is_empty() && all_have_fixed_va;

    for graph in &core.graphs {
        let mut reached_allocs: HashSet<usize> = HashSet::new();
        let mut max_off_by_alloc: HashMap<usize, usize> = HashMap::new();

        let mut records = match files.records(core, &graph.resource) {
            Ok(records) => records,
            Err(_) => {
                // Fail-closed: if graph records cannot be read (e.g. synthetic test core without
                // graph payloads), disable elastic scratch planning cleanly.
                va_scan_complete = false;
                continue;
            }
        };

        for _ in 0..graph.node_count {
            let wire_node = match records.read() {
                Ok(node) => node,
                Err(_) => {
                    va_scan_complete = false;
                    break;
                }
            };
            let node = match protobuf::node(wire_node) {
                Ok(node) => node,
                Err(_) => {
                    va_scan_complete = false;
                    break;
                }
            };
            match node {
                Node::Kernel {
                    function,
                    arguments,
                    attributes,
                    ..
                } => {
                    if let Some(&mod_idx) = func_module_by_id.get(&function) {
                        for &alloc_idx in &module_allocs[mod_idx] {
                            reached_allocs.insert(alloc_idx);
                        }
                    }
                    for blob in arguments
                        .iter()
                        .chain(attributes.iter().map(|attr| &attr.value))
                    {
                        scan_blob(
                            &blob.data,
                            &blob.relocations,
                            &alloc_index_by_name,
                            &alloc_intervals,
                            &reservation_intervals,
                            va_floor,
                            va_ceil,
                            &mut reached_allocs,
                            &mut max_off_by_alloc,
                            &mut unresolved_vas,
                            &mut unresolved_seen,
                        );
                    }
                }
                Node::Memset {
                    destination,
                    pitch,
                    element_size,
                    width,
                    height,
                    ..
                } => {
                    if let Some(&tgt_idx) = alloc_index_by_name.get(destination.allocation.as_str())
                    {
                        let esz = (element_size as usize).max(1);
                        let nbytes = if height <= 1 {
                            width.saturating_mul(esz)
                        } else {
                            height
                                .saturating_sub(1)
                                .saturating_mul(pitch)
                                .saturating_add(width.saturating_mul(esz))
                        };
                        reached_allocs.insert(tgt_idx);
                        record_max_offset(
                            &mut max_off_by_alloc,
                            tgt_idx,
                            destination.offset.saturating_add(nbytes),
                        );
                    } else {
                        va_scan_complete = false;
                    }
                }
                Node::Copy {
                    source,
                    destination,
                    nbytes,
                } => {
                    if let Some(&src_idx) = alloc_index_by_name.get(source.allocation.as_str()) {
                        reached_allocs.insert(src_idx);
                        record_max_offset(
                            &mut max_off_by_alloc,
                            src_idx,
                            source.offset.saturating_add(nbytes),
                        );
                    } else {
                        va_scan_complete = false;
                    }
                    if let Some(&dst_idx) = alloc_index_by_name.get(destination.allocation.as_str())
                    {
                        reached_allocs.insert(dst_idx);
                        record_max_offset(
                            &mut max_off_by_alloc,
                            dst_idx,
                            destination.offset.saturating_add(nbytes),
                        );
                    } else {
                        va_scan_complete = false;
                    }
                }
                Node::BatchMemOp { ops, .. } => {
                    for op in &ops {
                        if let Some(addr) = op.address() {
                            if let Some(&tgt_idx) =
                                alloc_index_by_name.get(addr.allocation.as_str())
                            {
                                reached_allocs.insert(tgt_idx);
                                sync_or_barrier_indices.insert(tgt_idx);
                                let width = op.access_width().unwrap_or(8);
                                record_max_offset(
                                    &mut max_off_by_alloc,
                                    tgt_idx,
                                    addr.offset.saturating_add(width),
                                );
                            } else {
                                va_scan_complete = false;
                            }
                        }
                    }
                }
                Node::EventWait { .. } | Node::Empty => {}
            }
        }

        // Also include declared graph function dependencies.
        for &func_id in &graph.functions {
            if let Some(&mod_idx) = func_module_by_id.get(&func_id) {
                for &alloc_idx in &module_allocs[mod_idx] {
                    reached_allocs.insert(alloc_idx);
                }
            }
        }

        // Compute transitive indirect pointer-table closure for this graph.
        let mut stack: Vec<usize> = reached_allocs.iter().copied().collect();
        while let Some(cur) = stack.pop() {
            for &next in &indirect_edges_idx[cur] {
                if reached_allocs.insert(next) {
                    stack.push(next);
                }
            }
        }

        graph_allocs.insert(
            graph.name.clone(),
            reached_allocs
                .into_iter()
                .map(|idx| core.allocations[idx].name.clone())
                .collect(),
        );
        graph_max_offset.insert(
            graph.name.clone(),
            max_off_by_alloc
                .into_iter()
                .map(|(idx, off)| (core.allocations[idx].name.clone(), off))
                .collect(),
        );
    }

    if !unresolved_vas.is_empty() {
        va_scan_complete = false;
    }

    // Compute strict pure-scratch eligibility for Phase-Elastic VMM.
    let mut is_pure_elastic_scratch = HashMap::with_capacity(core.allocations.len());
    for (idx, alloc) in core.allocations.iter().enumerate() {
        let is_pure = matches!(alloc.memory, Memory::Device)
            && alloc.sizing.is_none()
            && alloc.nbytes > 0
            && alloc.data_spans.is_empty()
            && alloc.sources.is_empty()
            && alloc.file.is_none()
            && alloc.relocations.is_empty()
            && core.strided_destination_bytes(&alloc.name) == 0
            && !peer_indices.contains(&idx)
            && !exec_buffer_indices.contains(&idx)
            && !indirect_sources.contains(&idx)
            && !indirect_targets.contains(&idx)
            && !sync_or_barrier_indices.contains(&idx);
        is_pure_elastic_scratch.insert(alloc.name.clone(), is_pure);
    }

    Ok(RankReachability {
        graph_allocs,
        graph_max_offset,
        is_pure_elastic_scratch,
        va_scan_complete,
        #[cfg(test)]
        unresolved_vas,
    })
}

fn scan_allocation_pointer_table<F: Files>(
    files: &F,
    core: &Core,
    alloc: &super::format::Allocation,
    alloc_intervals: &[VaInterval],
    va_floor: u64,
    va_ceil: u64,
    targets: &mut HashSet<usize>,
) -> Result<()> {
    let mut scan_bytes = |bytes: &[u8]| {
        for chunk in bytes.chunks_exact(8) {
            let val = u64::from_le_bytes(chunk.try_into().unwrap());
            if val >= va_floor
                && val <= va_ceil
                && let Some((tgt_idx, _)) = lookup_va(alloc_intervals, val)
            {
                targets.insert(tgt_idx);
            }
        }
    };
    if alloc.is_payload_bound() {
        for (source, &[_, nbytes]) in alloc.sources.iter().zip(alloc.data_spans.iter()) {
            if nbytes < 8 {
                continue;
            }
            if let Ok(bytes) = files.read_slice(core, &source.resource, source.offset, nbytes) {
                scan_bytes(&bytes);
            }
        }
    } else if let Some(file) = &alloc.file {
        let mut offset = 0u64;
        for &[_, nbytes] in &alloc.data_spans {
            if nbytes >= 8
                && let Ok(bytes) = files.read_slice(core, file, offset, nbytes)
            {
                scan_bytes(&bytes);
            }
            offset = offset.saturating_add(nbytes as u64);
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn scan_blob(
    data: &[u8],
    relocations: &[Relocation],
    alloc_index_by_name: &HashMap<&str, usize>,
    alloc_intervals: &[VaInterval],
    reservation_intervals: &[(u64, u64)],
    va_floor: u64,
    va_ceil: u64,
    reached_allocs: &mut HashSet<usize>,
    max_off_by_alloc: &mut HashMap<usize, usize>,
    unresolved_vas: &mut Vec<u64>,
    unresolved_seen: &mut HashSet<u64>,
) {
    for reloc in relocations {
        if let Some(&tgt_idx) = alloc_index_by_name.get(reloc.target.allocation.as_str()) {
            reached_allocs.insert(tgt_idx);
            record_max_offset(max_off_by_alloc, tgt_idx, reloc.target.offset);
        }
    }
    if data.len() < 8 || va_floor > va_ceil {
        return;
    }
    for (pos, window) in data.windows(8).enumerate() {
        let val = u64::from_le_bytes(window.try_into().unwrap());
        if val < va_floor || val > va_ceil {
            continue;
        }
        if let Some((tgt_idx, off)) = lookup_va(alloc_intervals, val) {
            reached_allocs.insert(tgt_idx);
            record_max_offset(max_off_by_alloc, tgt_idx, off);
        } else if pos % 8 == 0
            && !relocations
                .iter()
                .any(|r| pos >= r.offset && pos < r.offset.saturating_add(r.width()))
            && in_intervals(reservation_intervals, val)
            && unresolved_seen.insert(val)
        {
            unresolved_vas.push(val);
        }
    }
}

fn lookup_va(intervals: &[VaInterval], val: u64) -> Option<(usize, usize)> {
    let idx = intervals.partition_point(|iv| iv.start <= val);
    if idx == 0 {
        return None;
    }
    let iv = &intervals[idx - 1];
    if val < iv.end {
        Some((iv.alloc_idx, (val - iv.start) as usize))
    } else if val == iv.end {
        // Accept one-past-end pointers without triggering false unresolved-VA errors.
        Some((iv.alloc_idx, (iv.end - iv.start) as usize))
    } else {
        None
    }
}

fn in_intervals(intervals: &[(u64, u64)], val: u64) -> bool {
    let idx = intervals.partition_point(|&(start, _)| start <= val);
    idx > 0 && val < intervals[idx - 1].1
}

fn record_max_offset(map: &mut HashMap<usize, usize>, alloc_idx: usize, offset: usize) {
    let entry = map.entry(alloc_idx).or_insert(0);
    if offset > *entry {
        *entry = offset;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::runtime_core::format::{
        Allocation, Context, Function, Graph, Module, Reservation, Source,
    };
    use crate::runtime_core::payload::RecordReader;
    use prost::Message as _;

    struct FakeFiles {
        graph_records: HashMap<String, Vec<u8>>,
        blobs: HashMap<String, Vec<u8>>,
    }

    impl Files for FakeFiles {
        fn span<'a>(&self, core: &'a Core, key: &str) -> Result<&'a wire::Span> {
            core.resources
                .get(key)
                .ok_or_else(|| invalid(format!("missing resource {key}")))
        }
        fn source(&self, _span: &wire::Span) -> Result<(&super::super::archive::PayloadFile, u64)> {
            Err(invalid("not file-backed"))
        }
        fn read(&self, _core: &Core, key: &str) -> Result<Vec<u8>> {
            self.blobs
                .get(key)
                .cloned()
                .ok_or_else(|| invalid(format!("missing blob {key}")))
        }
        fn records<'a>(&'a self, _core: &Core, key: &str) -> Result<RecordReader<'a>> {
            let bytes = self
                .graph_records
                .get(key)
                .cloned()
                .ok_or_else(|| invalid(format!("missing graph {key}")))?;
            Ok(RecordReader::Slice { bytes, position: 0 })
        }
        fn path(&self) -> &std::path::Path {
            std::path::Path::new("/tmp/fake.core")
        }
        fn source_index(&self, _span: &wire::Span) -> Result<usize> {
            Ok(0)
        }
        fn asset_path(&self, _span: &wire::Span) -> Result<std::path::PathBuf> {
            Ok(std::path::PathBuf::from("/tmp/fake.core"))
        }
        fn release_page_cache(&self) {}
        fn retained_files(&self) -> Result<Vec<std::sync::Arc<std::fs::File>>> {
            Ok(Vec::new())
        }
        fn direct_files(
            &self,
        ) -> Box<dyn Iterator<Item = Result<std::sync::Arc<std::fs::File>>> + '_> {
            Box::new(std::iter::empty())
        }
        fn validate(&self, _core: &Core) -> Result<()> {
            Ok(())
        }
        fn resource_reader<'a>(
            &'a self,
            core: &Core,
            key: &str,
        ) -> Result<Box<dyn std::io::Read + 'a>> {
            let bytes = self.read(core, key)?;
            Ok(Box::new(std::io::Cursor::new(bytes)))
        }
    }

    fn encode_nodes(nodes: &[wire::Node]) -> Vec<u8> {
        let mut out = Vec::new();
        for node in nodes {
            let body = node.encode_to_vec();
            out.extend_from_slice(&(body.len() as u32).to_le_bytes());
            out.extend_from_slice(&body);
        }
        out
    }

    fn kernel_node(function: u64, ptrs: &[u64]) -> wire::Node {
        let arguments = ptrs
            .iter()
            .map(|&va| wire::Blob {
                data: va.to_le_bytes().to_vec(),
                relocations: Vec::new(),
            })
            .collect();
        wire::Node {
            operation: Some(wire::node::Operation::Kernel(wire::Kernel {
                function,
                grid: vec![1, 1, 1],
                block: vec![32, 1, 1],
                shared: 0,
                arguments,
                attributes: Vec::new(),
                cooperative_grid_policy: 0,
            })),
        }
    }

    fn batch_mem_op_node(alloc: &str, offset: u64) -> wire::Node {
        wire::Node {
            operation: Some(wire::node::Operation::BatchMemOp(wire::BatchMemOp {
                ops: vec![wire::BatchMemOpEntry {
                    operation: 2, // WRITE_VALUE_32
                    address: Some(wire::Reference {
                        allocation: alloc.into(),
                        offset,
                    }),
                    value: 1,
                    flags: 0,
                }],
                flags: 0,
            })),
        }
    }

    fn fixed_alloc(name: &str, addr: u64, nbytes: usize, memory: Memory) -> Allocation {
        Allocation {
            name: name.into(),
            nbytes,
            alignment: 2 << 20,
            file: None,
            data_spans: Vec::new(),
            sources: Vec::new(),
            relocations: Vec::new(),
            address: Some(addr),
            memory,
            sizing: None,
        }
    }

    #[test]
    fn synthetic_tp2_reachability_indirect_peer_dead_and_elastic_scratch() {
        // Models the exact gb202-tp3 allocation archetypes across 2 ranks:
        // - device-129 (weights), device-29 (910 MiB pure scratch), device-25 (62 MiB peer + BatchMemOp)
        // - device-21 (2 MiB INITIAL_STATE pointer table -> device-23 + peer-1)
        // - device-23 (22 MiB peer owner, ONLY reached indirectly via device-21!)
        // - device-24 (4 MiB peer owner, DEAD on all ranks!)
        // - device-20 (Rank-1-only 52 MiB prefill-only alloc, dropped when large prefill dropped)
        // - w4a8_repack (early-tuning graph touching ONLY device-129 + exclusive mod_repack)
        let r0_res = 0x0800_0000_0000u64;
        let r1_res = 0x0900_0000_0000u64;
        let mib = 1024 * 1024usize;

        let mut d21_r0 = fixed_alloc("device-21", r0_res + 0x0100_0000, 2 * mib, Memory::Device);
        d21_r0.data_spans = vec![[0, 16]];
        d21_r0.sources = vec![Source {
            resource: "init_r0_d21".into(),
            offset: 0,
            nbytes: 16,
        }];
        let d23_r0_addr = r0_res + 0x0200_0000;
        let d23_r1_addr = r1_res + 0x0200_0000;
        let d24_r0_addr = r0_res + 0x0400_0000;
        let d24_r1_addr = r1_res + 0x0400_0000;
        let d25_r0_addr = r0_res + 0x0600_0000;
        let d25_r1_addr = r1_res + 0x0600_0000;
        let d29_r0_addr = r0_res + 0x1000_0000;
        let d29_r1_addr = r1_res + 0x1000_0000;
        let d129_r0_addr = r0_res + 0x8000_0000;
        let d129_r1_addr = r1_res + 0x8000_0000;
        let d20_r1_addr = r1_res + 0x5000_0000;

        // Pointer table inside r0's device-21 points to r0's device-23 AND r1's peer device-23!
        let mut d21_r0_bytes = Vec::new();
        d21_r0_bytes.extend_from_slice(&d23_r0_addr.to_le_bytes());
        d21_r0_bytes.extend_from_slice(&d23_r1_addr.to_le_bytes());

        let mut d21_r1 = fixed_alloc("device-21", r1_res + 0x0100_0000, 2 * mib, Memory::Device);
        d21_r1.data_spans = vec![[0, 16]];
        d21_r1.sources = vec![Source {
            resource: "init_r1_d21".into(),
            offset: 0,
            nbytes: 16,
        }];
        let mut d21_r1_bytes = Vec::new();
        d21_r1_bytes.extend_from_slice(&d23_r1_addr.to_le_bytes());
        d21_r1_bytes.extend_from_slice(&d23_r0_addr.to_le_bytes());

        let mut d129_r0 = fixed_alloc("device-129", d129_r0_addr, 64 * mib, Memory::Device);
        d129_r0.data_spans = vec![[0, 64]];
        let mut d129_r1 = fixed_alloc("device-129", d129_r1_addr, 64 * mib, Memory::Device);
        d129_r1.data_spans = vec![[0, 64]];

        let peer_memory = vec![
            wire::PeerMemory {
                owner: 0,
                address: d23_r0_addr,
                nbytes: (22 * mib) as u64,
                readers: vec![0, 1],
            },
            wire::PeerMemory {
                owner: 1,
                address: d23_r1_addr,
                nbytes: (22 * mib) as u64,
                readers: vec![0, 1],
            },
            wire::PeerMemory {
                owner: 0,
                address: d24_r0_addr,
                nbytes: (4 * mib) as u64,
                readers: vec![0, 1],
            },
            wire::PeerMemory {
                owner: 1,
                address: d24_r1_addr,
                nbytes: (4 * mib) as u64,
                readers: vec![0, 1],
            },
            wire::PeerMemory {
                owner: 0,
                address: d25_r0_addr,
                nbytes: (62 * mib) as u64,
                readers: vec![0, 1],
            },
            wire::PeerMemory {
                owner: 1,
                address: d25_r1_addr,
                nbytes: (62 * mib) as u64,
                readers: vec![0, 1],
            },
        ];

        let make_exec = |_has_d20: bool| wire::Execution {
            buffers: vec![
                wire::Buffer {
                    name: "repack_status".into(),
                    nbytes: 4,
                    dtype: "int32".into(),
                    shape: vec![1],
                    strides: vec![1],
                    reference: Some(wire::Reference {
                        allocation: "device-129".into(),
                        offset: 0,
                    }),
                },
                wire::Buffer {
                    name: "repack_ready".into(),
                    nbytes: 8,
                    dtype: "int64".into(),
                    shape: vec![1],
                    strides: vec![1],
                    reference: Some(wire::Reference {
                        allocation: "device-129".into(),
                        offset: 8,
                    }),
                },
            ],
            graphs: vec![
                wire::ExecutionGraph {
                    name: "verify".into(),
                    kind: "speculative".into(),
                    ..Default::default()
                },
                wire::ExecutionGraph {
                    name: "prefill512".into(),
                    kind: "prefill".into(),
                    token_capacity: 512,
                    ..Default::default()
                },
            ],
            tuning_graphs: vec![wire::TuningGraph {
                name: "w4a8_resident_repack".into(),
                outputs: vec!["repack_ready".into()],
                status_buffer: "repack_status".into(),
            }],
            ..Default::default()
        };
        let _ = make_exec(false);

        let build_core = |rank: usize| {
            let base = if rank == 0 { r0_res } else { r1_res };
            let d129 = if rank == 0 {
                fixed_alloc("device-129", d129_r0_addr, 64 * mib, Memory::Device)
            } else {
                fixed_alloc("device-129", d129_r1_addr, 64 * mib, Memory::Device)
            };
            let mut d129 = d129;
            d129.data_spans = vec![[0, 64]];
            let mut allocs = vec![
                d129,
                if rank == 0 {
                    d21_r0.clone_for_test()
                } else {
                    d21_r1.clone_for_test()
                },
                fixed_alloc("device-23", base + 0x0200_0000, 22 * mib, Memory::Device),
                fixed_alloc("device-24", base + 0x0400_0000, 4 * mib, Memory::Device),
                fixed_alloc("device-25", base + 0x0600_0000, 62 * mib, Memory::Device),
                fixed_alloc("device-29", base + 0x1000_0000, 910 * mib, Memory::Device),
                fixed_alloc(
                    "peer-23",
                    if rank == 0 { d23_r1_addr } else { d23_r0_addr },
                    22 * mib,
                    Memory::Peer,
                ),
                fixed_alloc(
                    "peer-24",
                    if rank == 0 { d24_r1_addr } else { d24_r0_addr },
                    4 * mib,
                    Memory::Peer,
                ),
                fixed_alloc(
                    "peer-25",
                    if rank == 0 { d25_r1_addr } else { d25_r0_addr },
                    62 * mib,
                    Memory::Peer,
                ),
            ];
            if rank == 1 {
                allocs.push(fixed_alloc(
                    "device-20",
                    d20_r1_addr,
                    52 * mib,
                    Memory::Device,
                ));
            }
            Core {
                resources: HashMap::new(),
                architecture: [12, 0],
                allocations: allocs,
                modules: vec![
                    Module {
                        name: "mod_common".into(),
                        file: "m0".into(),
                        globals: Vec::new(),
                    },
                    Module {
                        name: "mod_repack".into(),
                        file: "m1".into(),
                        globals: Vec::new(),
                    },
                ],
                functions: vec![
                    Function {
                        id: 0,
                        module: "mod_common".into(),
                        symbol: "verify_k".into(),
                        parameter_sizes: Vec::new(),
                        attributes: Vec::new(),
                    },
                    Function {
                        id: 1,
                        module: "mod_repack".into(),
                        symbol: "repack_k".into(),
                        parameter_sizes: Vec::new(),
                        attributes: Vec::new(),
                    },
                ],
                graphs: vec![
                    Graph {
                        name: "verify".into(),
                        flags: 0,
                        resource: format!("g_verify_r{rank}"),
                        node_count: 1,
                        edge_count: 0,
                        functions: vec![0],
                        min_compute_sms: 0,
                        max_cluster_size: 0,
                    },
                    Graph {
                        name: "prefill512".into(),
                        flags: 0,
                        resource: format!("g_prefill_r{rank}"),
                        node_count: 2,
                        edge_count: 0,
                        functions: vec![0],
                        min_compute_sms: 0,
                        max_cluster_size: 0,
                    },
                    Graph {
                        name: "w4a8_resident_repack".into(),
                        flags: 0,
                        resource: format!("g_repack_r{rank}"),
                        node_count: 1,
                        edge_count: 0,
                        functions: vec![1],
                        min_compute_sms: 0,
                        max_cluster_size: 0,
                    },
                ],
                reservations: vec![Reservation {
                    address: base,
                    nbytes: 0x1_0000_0000, // 4 GiB window
                }],
                execution: Some(make_exec(rank == 1)),
                context: Context::default(),
                events: Vec::new(),
                external_extents: Vec::new(),
                strided_initializers: Vec::new(),
            }
        };

        let cores = vec![build_core(0), build_core(1)];
        let mut graph_records = HashMap::new();
        // Verify touches device-129, device-21 (indirect -> device-23 + peer-23), and device-29 + 100 MiB,
        // PLUS a packed-stride constant 0xbff000003ff OUTSIDE reservations (must be ignored!).
        graph_records.insert(
            "g_verify_r0".into(),
            encode_nodes(&[kernel_node(
                0,
                &[
                    d129_r0_addr,
                    r0_res + 0x0100_0000,
                    d29_r0_addr + (100 * mib) as u64,
                    0x0bff_0000_03ff,
                ],
            )]),
        );
        graph_records.insert(
            "g_verify_r1".into(),
            encode_nodes(&[kernel_node(
                0,
                &[
                    d129_r1_addr,
                    r1_res + 0x0100_0000,
                    d29_r1_addr + (100 * mib) as u64,
                    0x0bff_0000_03ff,
                ],
            )]),
        );
        // Prefill touches device-29 + 700 MiB and BatchMemOp on device-25 (and does NOT touch device-20!)
        graph_records.insert(
            "g_prefill_r0".into(),
            encode_nodes(&[
                kernel_node(0, &[d29_r0_addr + (700 * mib) as u64, d25_r0_addr]),
                batch_mem_op_node("device-25", 0),
            ]),
        );
        graph_records.insert(
            "g_prefill_r1".into(),
            encode_nodes(&[
                kernel_node(0, &[d29_r1_addr + (700 * mib) as u64, d25_r1_addr]),
                batch_mem_op_node("device-25", 0),
            ]),
        );
        // Tuning touches ONLY device-129 via mod_repack
        graph_records.insert(
            "g_repack_r0".into(),
            encode_nodes(&[kernel_node(1, &[d129_r0_addr + 1024])]),
        );
        graph_records.insert(
            "g_repack_r1".into(),
            encode_nodes(&[kernel_node(1, &[d129_r1_addr + 1024])]),
        );

        let mut blobs = HashMap::new();
        blobs.insert("init_r0_d21".into(), d21_r0_bytes);
        blobs.insert("init_r1_d21".into(), d21_r1_bytes);
        let files = FakeFiles {
            graph_records,
            blobs,
        };

        let analysis = analyze_cores(&cores, &files, &peer_memory, &[]).unwrap();
        assert!(
            analysis.va_scan_complete,
            "packed-stride constant outside reservations must not fail-close: {:?}",
            analysis.ranks[0].unresolved_vas
        );

        // Indirect closure: verify -> device-21 -> device-23 & peer-23!
        assert!(analysis.ranks[0].graph_allocs["verify"].contains("device-23"));
        assert!(analysis.ranks[0].graph_allocs["verify"].contains("peer-23"));
        assert_eq!(
            analysis.ranks[0].graph_max_offset["verify"]["device-29"],
            100 * mib
        );
        assert_eq!(
            analysis.ranks[0].graph_max_offset["prefill512"]["device-29"],
            700 * mib
        );

        // Strict pure elastic scratch classification:
        // device-29 passes; device-25 (PeerMemory + BatchMemOp) and device-21/129/23/24 fail!
        assert!(analysis.ranks[0].is_pure_elastic_scratch["device-29"]);
        assert!(!analysis.ranks[0].is_pure_elastic_scratch["device-25"]);
        assert!(!analysis.ranks[0].is_pure_elastic_scratch["device-23"]);
        assert!(!analysis.ranks[0].is_pure_elastic_scratch["device-21"]);
        assert!(!analysis.ranks[0].is_pure_elastic_scratch["device-129"]);
    }

    #[test]
    fn unresolved_pointer_inside_reservation_fails_closed() {
        let base = 0x0800_0000_0000u64;
        let mib = 1024 * 1024usize;
        let core = Core {
            resources: HashMap::new(),
            architecture: [12, 0],
            allocations: vec![
                fixed_alloc("used", base, 2 * mib, Memory::Device),
                fixed_alloc("unused", base + 4 * mib as u64, 4 * mib, Memory::Device),
            ],
            modules: vec![Module {
                name: "m0".into(),
                file: "f0".into(),
                globals: Vec::new(),
            }],
            functions: vec![Function {
                id: 0,
                module: "m0".into(),
                symbol: "k0".into(),
                parameter_sizes: Vec::new(),
                attributes: Vec::new(),
            }],
            graphs: vec![Graph {
                name: "g0".into(),
                flags: 0,
                resource: "g0".into(),
                node_count: 1,
                edge_count: 0,
                functions: vec![0],
                min_compute_sms: 0,
                max_cluster_size: 0,
            }],
            reservations: vec![Reservation {
                address: base,
                nbytes: 64 * mib,
            }],
            execution: None,
            context: Context::default(),
            events: Vec::new(),
            external_extents: Vec::new(),
            strided_initializers: Vec::new(),
        };
        let mut graph_records = HashMap::new();
        // Dangling aligned VA inside the reservation gap `[2 MiB, 4 MiB)`:
        graph_records.insert(
            "g0".into(),
            encode_nodes(&[kernel_node(0, &[base, base + 3 * mib as u64])]),
        );
        let files = FakeFiles {
            graph_records,
            blobs: HashMap::new(),
        };
        let analysis = analyze_cores(&[core], &files, &[], &[]).unwrap();
        assert!(!analysis.va_scan_complete);
        assert_eq!(
            analysis.ranks[0].unresolved_vas,
            vec![base + 3 * mib as u64]
        );
    }

    trait CloneTestAlloc {
        fn clone_for_test(&self) -> Allocation;
    }

    impl CloneTestAlloc for Allocation {
        fn clone_for_test(&self) -> Allocation {
            Allocation {
                name: self.name.clone(),
                nbytes: self.nbytes,
                alignment: self.alignment,
                file: self.file.clone(),
                data_spans: self.data_spans.clone(),
                sources: self.sources.clone(),
                relocations: self.relocations.clone(),
                address: self.address,
                memory: self.memory,
                sizing: self.sizing,
            }
        }
    }
}
