/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! CPU DDR5 host-embedding row gather and asynchronous Copy-Engine (H2D) staging.
//!
//! When a model parks its BF16/FP32 token embedding table in `Memory::MappedHost`
//! (`host_embed_table`) and declares a pinned `Memory::MappedHost` staging buffer
//! (`host_embed_stage`) plus an external readiness event (`host_embed_ready`),
//! Helios gathers each consuming graph's active rows on CPU DDR5 threads into
//! `host_embed_stage` and signals `host_embed_ready`. Inside the CUDA graph, an
//! `EventWait(host_embed_ready)` node precedes a `Node::Copy` (H2D Copy Engine DMA)
//! into transient graph-pool GPU memory (`0 B` persistent GPU VRAM), followed by
//! an optional release store of `submission_sequence` to `host_embed_consumed` so
//! the next pipelined chunk's CPU gather overlaps completely with the current
//! chunk's GPU execution.

use std::{
    sync::{
        Arc, Condvar, Mutex,
        atomic::{AtomicBool, AtomicI64, AtomicU32, AtomicU64, AtomicUsize, Ordering},
        mpsc,
    },
    thread::{self, JoinHandle},
    time::Duration,
};

use crate::{
    Error, ExecutionError, Result,
    cuda::{Event, PinnedHost, Stream},
    execution::{Dtype, ExecutionManifest, GraphDescriptor, Upload},
};

/// Registered `MappedHost` `[vocab_rows, hidden_size]` BF16/FP32 embedding table.
pub const TABLE_BUFFER: &str = "host_embed_table";
/// Registered `MappedHost` `[max_stage_rows, hidden_size]` staging buffer (same dtype/width as table).
pub const STAGE_BUFFER: &str = "host_embed_stage";
/// Optional registered `MappedHost` `[1]` Int64 release word written in-graph right after H2D copy.
pub const CONSUMED_BUFFER: &str = "host_embed_consumed";
/// External CUDA event waited on inside consuming graphs before `Node::Copy` H2D.
pub const READY_EVENT: &str = "host_embed_ready";

const STAGING_FRAMES: usize = 2;
const SPIN_ROUNDS: u32 = 1 << 12;
const NAP_GROWTH: Duration = Duration::from_micros(25);
const NAP_MAX: Duration = Duration::from_micros(250);
const PREFETCH_DISTANCE: usize = 4;
const MAX_PREFETCH_BYTES: usize = 512;
const PARALLEL_GATHER_MIN_BYTES: usize = 4 << 20;
#[cfg(test)]
const MAX_GATHER_THREADS: usize = 16;
#[cfg(test)]
const MAX_WAKE_DELAY_US: u64 = 500_000;
const WAKE_DELAY_SLICE: Duration = Duration::from_micros(500);

#[cfg(target_arch = "x86_64")]
const HOST_EMBED_MWAITX_LIMIT_US: u64 = 100;

/// Per-graph row mapping from global chunk tokens to rank-local `host_embed_stage` rows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GraphLayout {
    /// Graph does not consume CPU-staged host embeddings.
    None,
    /// Unsharded gather of rows `0..rows` in chunk order.
    Full { rows: usize },
    /// TP row-sharded (Half A, Half B) gather matching the sharded host-embedding
    /// staging contract:
    /// - rows `0..shard_rows`: global rows `[rank * shard_rows .. (rank + 1) * shard_rows)`
    /// - rows `shard_rows..2 * shard_rows`:
    ///   global rows `[half_tokens + rank * shard_rows .. half_tokens + (rank + 1) * shard_rows)`
    /// where `half_tokens = token_capacity / 2` and `shard_rows = half_tokens / world`.
    ShardedHalfPair {
        token_capacity: usize,
        shard_rows: usize,
    },
    /// Asymmetric TP row-sharded (Half A, Half B) gather (Wave 30 PF30-1, e.g. 13,12,11):
    /// - rows `0..shard_rows`: global rows `[shard_offset .. shard_offset + shard_rows)`
    /// - rows `shard_rows..2 * shard_rows`:
    ///   global rows `[half_tokens + shard_offset .. half_tokens + shard_offset + shard_rows)`
    /// where `half_tokens = token_capacity / 2` and `sum_r shard_rows[r] == half_tokens`.
    AsymShardedHalfPair {
        token_capacity: usize,
        shard_rows: usize,
        shard_offset: usize,
    },
}

impl GraphLayout {
    pub const fn is_active(self) -> bool {
        !matches!(self, Self::None)
    }

    pub const fn staged_rows(self) -> usize {
        match self {
            Self::None => 0,
            Self::Full { rows } => rows,
            Self::ShardedHalfPair { shard_rows, .. }
            | Self::AsymShardedHalfPair { shard_rows, .. } => shard_rows * 2,
        }
    }
}

/// Per-rank manifest binding for CPU-staged host embedding delivery.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Binding {
    pub rank: usize,
    pub world: usize,
    pub ready_event: usize,
    pub layouts: Vec<GraphLayout>,
}

/// Validated table and staging buffer geometry derived from an [`ExecutionManifest`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TableGeometry {
    pub table_address: usize,
    pub table_nbytes: usize,
    pub table_rows: usize,
    pub stage_address: usize,
    pub stage_nbytes: usize,
    pub max_stage_rows: usize,
    pub hidden_size: usize,
    pub row_bytes: usize,
    pub dtype: Dtype,
    pub consumed_address: Option<usize>,
}

/// Effective physical token row count staged for one graph: `packed_token_capacity` for
/// packed multi-request prefill and packed speculative graphs (`> 0`), else `token_capacity`.
pub(crate) const fn effective_token_capacity(graph: &GraphDescriptor) -> usize {
    if graph.packed_token_capacity > 0 {
        graph.packed_token_capacity
    } else {
        graph.token_capacity
    }
}

fn manifest_err(message: impl Into<String>) -> Error {
    Error::execution(ExecutionError::Manifest, message)
}

/// Validate `Node::EventWait("host_embed_ready")` and `Node::Copy` spans reading `host_embed_stage`
/// for one reconstructed graph. Returns the contiguous byte prefix copied from `host_embed_stage`,
/// or `0` when the graph does not use host-embedding staging.
#[cfg_attr(not(feature = "runtime-core"), allow(dead_code))]
pub(crate) fn validate_graph_copy_spans(
    has_ready_wait: bool,
    spans: &[(usize, usize)],
) -> Result<usize> {
    if !has_ready_wait {
        if !spans.is_empty() {
            return Err(manifest_err(
                "graph copies from host_embed_stage without waiting on host_embed_ready",
            ));
        }
        return Ok(0);
    }
    if spans.is_empty() {
        return Err(manifest_err(
            "graph waits on host_embed_ready without copying from host_embed_stage",
        ));
    }
    let mut sorted: Vec<(usize, usize)> = spans.to_vec();
    sorted.sort_unstable();
    let mut covered = 0usize;
    for (offset, nbytes) in sorted {
        if nbytes == 0 {
            return Err(manifest_err("empty host_embed_stage copy span"));
        }
        if offset > covered {
            return Err(manifest_err(
                "host_embed_stage copy spans must cover a contiguous prefix starting at offset 0",
            ));
        }
        let end = offset
            .checked_add(nbytes)
            .ok_or_else(|| manifest_err("host_embed_stage copy span overflow"))?;
        covered = covered.max(end);
    }
    if covered == 0 {
        return Err(manifest_err("empty host_embed_stage copy span"));
    }
    Ok(covered)
}

/// Resolve one graph's [`GraphLayout`] from its validated `host_embed_stage` H2D copy byte count.
#[cfg(test)]
pub(crate) fn resolve_graph_layout(
    copy_bytes: usize,
    row_bytes: usize,
    max_stage_rows: usize,
    token_capacity: usize,
    world: usize,
) -> Result<GraphLayout> {
    resolve_graph_layout_with_peers(
        copy_bytes,
        row_bytes,
        max_stage_rows,
        token_capacity,
        0,
        world,
        None,
    )
}

/// Resolve one graph's [`GraphLayout`] from its validated `host_embed_stage` H2D copy byte count,
/// optionally inspecting peer ranks' copy byte counts to deduce asymmetric TP row-sharding
/// (`AsymShardedHalfPair`, e.g. Wave 30 PF30-1 `13,12,11`).
#[cfg_attr(not(feature = "runtime-core"), allow(dead_code))]
pub(crate) fn resolve_graph_layout_with_peers(
    copy_bytes: usize,
    row_bytes: usize,
    max_stage_rows: usize,
    token_capacity: usize,
    rank: usize,
    world: usize,
    peer_copy_bytes: Option<&[usize]>,
) -> Result<GraphLayout> {
    if let Some(peers) = peer_copy_bytes
        && (peers.len() != world || rank >= world || peers[rank] != copy_bytes)
    {
        return Err(manifest_err(format!(
            "host_embed_stage peer copy table mismatch for rank {rank}/{world}"
        )));
    }
    let all_peers_equal = peer_copy_bytes.is_none_or(|peers| {
        peers.len() == world && peers.iter().all(|&b| b == copy_bytes)
    });
    if copy_bytes == 0 {
        if !all_peers_equal {
            return Err(manifest_err(
                "host_embed_stage copy size is zero on one rank but nonzero on a peer rank",
            ));
        }
        return Ok(GraphLayout::None);
    }
    if row_bytes == 0 || !copy_bytes.is_multiple_of(row_bytes) {
        return Err(manifest_err(format!(
            "host_embed_stage copy size ({copy_bytes} B) is not a multiple of embedding row width ({row_bytes} B)"
        )));
    }
    let copy_rows = copy_bytes / row_bytes;
    if copy_rows > max_stage_rows {
        return Err(manifest_err(format!(
            "host_embed_stage copy rows ({copy_rows}) exceed stage capacity ({max_stage_rows})"
        )));
    }
    if all_peers_equal && copy_rows == token_capacity {
        return Ok(GraphLayout::Full {
            rows: token_capacity,
        });
    }
    if world > 1
        && all_peers_equal
        && token_capacity.is_multiple_of(2 * world)
        && copy_rows == token_capacity / world
    {
        return Ok(GraphLayout::ShardedHalfPair {
            token_capacity,
            shard_rows: token_capacity / (2 * world),
        });
    }
    if world > 1
        && token_capacity.is_multiple_of(2)
        && copy_rows.is_multiple_of(2)
        && copy_rows > 0
        && let Some(peers) = peer_copy_bytes
        && peers.len() == world
        && rank < world
        && peers[rank] == copy_bytes
    {
        let mut peer_shards = Vec::with_capacity(world);
        let mut total_half = 0usize;
        let mut valid = true;
        for &pb in peers {
            if pb == 0 || !pb.is_multiple_of(2 * row_bytes) {
                valid = false;
                break;
            }
            let sh = pb / (2 * row_bytes);
            peer_shards.push(sh);
            total_half = total_half.saturating_add(sh);
        }
        if valid && total_half == token_capacity / 2 {
            let shard_offset: usize = peer_shards[..rank].iter().sum();
            return Ok(GraphLayout::AsymShardedHalfPair {
                token_capacity,
                shard_rows: peer_shards[rank],
                shard_offset,
            });
        }
    }
    Err(manifest_err(format!(
        "host_embed_stage copy rows ({copy_rows}) match neither full token_capacity ({token_capacity}) nor TP{world} sharded rows"
    )))
}

/// Validate a manifest's [`Binding`] and return its resolved [`TableGeometry`].
pub fn validate_manifest_binding(
    manifest: &ExecutionManifest,
    binding: &Binding,
) -> Result<TableGeometry> {
    if binding.world == 0 || binding.rank >= binding.world {
        return Err(manifest_err("invalid host_embed rank/world geometry"));
    }
    if binding.ready_event == 0 {
        return Err(manifest_err("host_embed requires a nonzero ready_event handle"));
    }
    if binding.layouts.len() != manifest.graphs.len() {
        return Err(manifest_err(
            "host_embed layouts length must match manifest graph count",
        ));
    }
    let table = manifest.buffer(TABLE_BUFFER)?;
    let stage = manifest.buffer(STAGE_BUFFER)?;
    if !matches!(table.dtype, Dtype::Bfloat16 | Dtype::Float16 | Dtype::Float32) {
        return Err(manifest_err(
            "host_embed_table must have bfloat16, float16, or float32 dtype",
        ));
    }
    if table.shape.len() != 2 || stage.shape.len() != 2 {
        return Err(manifest_err(
            "host_embed_table and host_embed_stage must be 2D contiguous tensors",
        ));
    }
    if stage.dtype != table.dtype || stage.shape[1] != table.shape[1] {
        return Err(manifest_err(
            "host_embed_stage dtype and hidden width must match host_embed_table",
        ));
    }
    let table_rows = table.shape[0];
    let hidden_size = table.shape[1];
    let max_stage_rows = stage.shape[0];
    let row_bytes = hidden_size
        .checked_mul(table.dtype.size())
        .ok_or_else(|| manifest_err("host_embed row byte width overflow"))?;

    let consumed_address = match manifest
        .buffers
        .iter()
        .find(|buffer| buffer.name == CONSUMED_BUFFER)
    {
        Some(buf) => {
            if buf.dtype != Dtype::Int64 || buf.shape != [1] || buf.strides != [1] || buf.nbytes != 8
            {
                return Err(manifest_err(
                    "host_embed_consumed must be a contiguous int64[1] buffer",
                ));
            }
            Some(buf.address)
        }
        None => None,
    };

    // Host-embed buffers are runtime-staged, never uploaded via InputCopyBatches.
    for graph in &manifest.graphs {
        for input in &graph.input_bindings {
            if matches!(
                input.buffer_name.as_str(),
                TABLE_BUFFER | STAGE_BUFFER | CONSUMED_BUFFER
            ) {
                return Err(manifest_err(format!(
                    "graph {} cannot bind {} as a host upload input",
                    graph.name, input.buffer_name
                )));
            }
        }
    }

    for (graph, &layout) in manifest.graphs.iter().zip(&binding.layouts) {
        if !layout.is_active() {
            continue;
        }
        let staged_rows = layout.staged_rows();
        if staged_rows == 0 || staged_rows > max_stage_rows {
            return Err(manifest_err(format!(
                "graph {} host_embed staged rows ({staged_rows}) exceed stage capacity ({max_stage_rows})",
                graph.name
            )));
        }
        let cap = effective_token_capacity(graph);
        match layout {
            GraphLayout::None => {}
            GraphLayout::Full { rows } => {
                if rows != cap {
                    return Err(manifest_err(format!(
                        "graph {} Full host_embed rows ({rows}) differ from effective token capacity ({cap})",
                        graph.name
                    )));
                }
            }
            GraphLayout::ShardedHalfPair {
                token_capacity,
                shard_rows,
            } => {
                if token_capacity != cap
                    || !token_capacity.is_multiple_of(2 * binding.world)
                    || shard_rows != token_capacity / (2 * binding.world)
                    || shard_rows == 0
                {
                    return Err(manifest_err(format!(
                        "graph {} ShardedHalfPair host_embed geometry ({token_capacity}, {shard_rows}) does not match effective token capacity={cap} world={}",
                        graph.name, binding.world
                    )));
                }
            }
            GraphLayout::AsymShardedHalfPair {
                token_capacity,
                shard_rows,
                shard_offset,
            } => {
                let half_tokens = token_capacity / 2;
                if token_capacity != cap
                    || !token_capacity.is_multiple_of(2)
                    || binding.world <= 1
                    || shard_rows == 0
                    || shard_offset.checked_add(shard_rows).is_none_or(|end| end > half_tokens)
                {
                    return Err(manifest_err(format!(
                        "graph {} AsymShardedHalfPair host_embed geometry ({token_capacity}, rows={shard_rows}, off={shard_offset}) does not match effective token capacity={cap} world={}",
                        graph.name, binding.world
                    )));
                }
            }
        }
        let has_token_ids = graph
            .input_bindings
            .iter()
            .any(|input| input.buffer_name == "token_ids");
        if !has_token_ids {
            return Err(manifest_err(format!(
                "host_embed graph {} must bind token_ids input",
                graph.name
            )));
        }
        let token_buf = manifest.buffer("token_ids")?;
        if !matches!(token_buf.dtype, Dtype::Int32 | Dtype::Int64)
            || token_buf.shape.len() != 1
            || token_buf.shape[0] < cap
        {
            return Err(manifest_err(format!(
                "host_embed graph {} requires 1D int32/int64 token_ids covering effective token capacity={cap}",
                graph.name
            )));
        }
    }

    Ok(TableGeometry {
        table_address: table.address,
        table_nbytes: table.nbytes,
        table_rows,
        stage_address: stage.address,
        stage_nbytes: stage.nbytes,
        max_stage_rows,
        hidden_size,
        row_bytes,
        dtype: table.dtype,
        consumed_address,
    })
}

fn read_int_le(bytes: &[u8], dtype: Dtype, index: usize) -> Option<i64> {
    match dtype {
        Dtype::Int32 => {
            let start = index.checked_mul(4)?;
            let slice = bytes.get(start..start + 4)?;
            Some(i32::from_le_bytes(slice.try_into().unwrap()) as i64)
        }
        Dtype::Int64 => {
            let start = index.checked_mul(8)?;
            let slice = bytes.get(start..start + 8)?;
            Some(i64::from_le_bytes(slice.try_into().unwrap()))
        }
        _ => None,
    }
}

/// Persistent CPU mirrors of uploaded integer control/token buffers so omitted or partial
/// uploads match resident GPU input buffer semantics identically.
struct InputMirror {
    token_ids: Vec<i64>,
    token_dtype: Option<Dtype>,
    query_lengths: Vec<i64>,
    query_lengths_dtype: Option<Dtype>,
    live_rows: i64,
    live_rows_dtype: Option<Dtype>,
}

impl InputMirror {
    fn from_manifest(manifest: &ExecutionManifest) -> Self {
        let token_buf = manifest.buffers.iter().find(|b| b.name == "token_ids");
        let token_len = token_buf.map_or(0, |b| b.shape[0]);
        let token_dtype = token_buf.map(|b| b.dtype);

        let ql_buf = manifest.buffers.iter().find(|b| b.name == "query_lengths");
        let ql_len = ql_buf.map_or(0, |b| b.shape[0]);
        let query_lengths_dtype = ql_buf.map(|b| b.dtype);

        let lr_buf = manifest.buffers.iter().find(|b| b.name == "live_rows");
        let live_rows_dtype = lr_buf.map(|b| b.dtype);

        Self {
            token_ids: vec![0; token_len],
            token_dtype,
            query_lengths: vec![0; ql_len],
            query_lengths_dtype,
            live_rows: 0,
            live_rows_dtype,
        }
    }

    /// Apply this step's uploads into the mirrors and return the active token count `live`
    /// clamped to `[0, effective_token_capacity(graph)]`.
    fn apply_and_live(&mut self, graph: &GraphDescriptor, uploads: &[Upload<'_>]) -> usize {
        let mut uploaded_token_end = 0usize;
        if let Some(dtype) = self.token_dtype {
            let elem = dtype.size();
            for upload in uploads.iter().filter(|u| u.buffer == "token_ids") {
                if elem == 0 || !upload.offset.is_multiple_of(elem) {
                    continue;
                }
                let base = upload.offset / elem;
                if base >= self.token_ids.len() {
                    continue;
                }
                let count = upload.bytes.len() / elem;
                let end = base
                    .checked_add(count)
                    .unwrap_or(self.token_ids.len())
                    .min(self.token_ids.len());
                for (i, dst) in self.token_ids[base..end].iter_mut().enumerate() {
                    if let Some(v) = read_int_le(upload.bytes, dtype, i) {
                        *dst = v;
                    }
                }
                uploaded_token_end = uploaded_token_end.max(end);
            }
        }

        let mut saw_query_lengths = false;
        if let Some(dtype) = self.query_lengths_dtype {
            let elem = dtype.size();
            for upload in uploads.iter().filter(|u| u.buffer == "query_lengths") {
                if elem == 0 || !upload.offset.is_multiple_of(elem) {
                    continue;
                }
                let base = upload.offset / elem;
                if base >= self.query_lengths.len() {
                    continue;
                }
                saw_query_lengths = true;
                let count = upload.bytes.len() / elem;
                let end = base
                    .checked_add(count)
                    .unwrap_or(self.query_lengths.len())
                    .min(self.query_lengths.len());
                for (i, dst) in self.query_lengths[base..end].iter_mut().enumerate() {
                    if let Some(v) = read_int_le(upload.bytes, dtype, i) {
                        *dst = v;
                    }
                }
            }
        }

        let mut saw_live_rows = false;
        if let Some(dtype) = self.live_rows_dtype {
            for upload in uploads.iter().filter(|u| u.buffer == "live_rows") {
                if upload.offset == 0
                    && let Some(v) = read_int_le(upload.bytes, dtype, 0)
                {
                    self.live_rows = v;
                    saw_live_rows = true;
                }
            }
        }

        let binds_ql = graph
            .input_bindings
            .iter()
            .any(|b| b.buffer_name == "query_lengths");
        let binds_lr = graph
            .input_bindings
            .iter()
            .any(|b| b.buffer_name == "live_rows");

        let cap = effective_token_capacity(graph);
        if binds_ql && (saw_query_lengths || !self.query_lengths.is_empty()) {
            let rows = if binds_lr && (saw_live_rows || self.live_rows > 0) {
                self.live_rows.clamp(0, graph.batch_capacity as i64) as usize
            } else if binds_lr {
                0
            } else {
                graph.batch_capacity.min(self.query_lengths.len())
            };
            let rows = rows.min(self.query_lengths.len());
            let total: i64 = self.query_lengths[..rows]
                .iter()
                .map(|&v| v.max(0))
                .fold(0i64, i64::saturating_add);
            total.clamp(0, cap as i64) as usize
        } else {
            uploaded_token_end.min(cap)
        }
    }
}

/// Map global chunk tokens into this rank's staged row IDs (`-1` for inactive zero rows).
///
/// Matches the sharded host-embedding staging contract bit-for-bit:
/// - `live` is clamped to `[0, capacity]`
/// - active rows satisfy `0 <= global_row < live`
/// - active token IDs are clamped into `[0, table_rows - 1]`
/// - inactive rows map to `-1` (filled with zero bytes)
pub fn plan_gather_ids(
    layout: GraphLayout,
    rank: usize,
    table_rows: usize,
    tokens: &[i64],
    live: usize,
    out_ids: &mut Vec<i64>,
) {
    out_ids.clear();
    if table_rows == 0 {
        return;
    }
    let max_id = (table_rows - 1) as i64;
    let map_row = |global_row: usize, live_clamped: usize| -> i64 {
        if global_row < live_clamped {
            tokens
                .get(global_row)
                .copied()
                .unwrap_or(0)
                .clamp(0, max_id)
        } else {
            -1
        }
    };
    match layout {
        GraphLayout::None => {}
        GraphLayout::Full { rows } => {
            let live_clamped = live.min(rows);
            out_ids.reserve(rows);
            for global_row in 0..rows {
                out_ids.push(map_row(global_row, live_clamped));
            }
        }
        GraphLayout::ShardedHalfPair {
            token_capacity,
            shard_rows,
        } => {
            let live_clamped = live.min(token_capacity);
            let half_tokens = token_capacity / 2;
            let off_a = rank * shard_rows;
            let off_b = half_tokens + off_a;
            out_ids.reserve(2 * shard_rows);
            for local in 0..shard_rows {
                out_ids.push(map_row(off_a + local, live_clamped));
            }
            for local in 0..shard_rows {
                out_ids.push(map_row(off_b + local, live_clamped));
            }
        }
        GraphLayout::AsymShardedHalfPair {
            token_capacity,
            shard_rows,
            shard_offset,
        } => {
            let live_clamped = live.min(token_capacity);
            let half_tokens = token_capacity / 2;
            let off_a = shard_offset;
            let off_b = half_tokens + off_a;
            out_ids.reserve(2 * shard_rows);
            for local in 0..shard_rows {
                out_ids.push(map_row(off_a + local, live_clamped));
            }
            for local in 0..shard_rows {
                out_ids.push(map_row(off_b + local, live_clamped));
            }
        }
    }
}

#[inline(always)]
unsafe fn prefetch_read(ptr: *const u8) {
    #[cfg(target_arch = "x86_64")]
    unsafe {
        core::arch::x86_64::_mm_prefetch::<{ core::arch::x86_64::_MM_HINT_T0 }>(ptr.cast::<i8>());
    }
    #[cfg(target_arch = "aarch64")]
    unsafe {
        std::arch::asm!(
            "prfm pldl1keep, [{p}]",
            p = in(reg) ptr,
            options(nostack, readonly)
        );
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        let _ = ptr;
    }
}

#[inline(always)]
unsafe fn prefetch_wide_row(base: *const u8, row_bytes: usize, id: i64) {
    if id >= 0 {
        let ptr = unsafe { base.add(id as usize * row_bytes) };
        let limit = row_bytes.min(MAX_PREFETCH_BYTES);
        let mut offset = 0;
        while offset < limit {
            unsafe { prefetch_read(ptr.add(offset)) };
            offset += 64;
        }
    }
}

/// Copy wide embedding rows (`row_bytes`, e.g. 10,240 B) from `table` into `output`
/// according to `ids`, zero-filling any negative IDs (coalescing consecutive zero runs).
pub fn copy_wide_rows(table: &[u8], row_bytes: usize, ids: &[i64], output: &mut [u8]) {
    if ids.is_empty() || row_bytes == 0 {
        return;
    }
    assert_eq!(output.len(), ids.len() * row_bytes);
    let base = table.as_ptr();
    let prefetch_init = ids.len().min(PREFETCH_DISTANCE);
    for &id in &ids[..prefetch_init] {
        // SAFETY: Nonnegative IDs were clamped to `< table_rows` by `plan_gather_ids`.
        unsafe { prefetch_wide_row(base, row_bytes, id) };
    }
    let mut row = 0usize;
    while row < ids.len() {
        let id = ids[row];
        if id < 0 {
            let run_start = row;
            row += 1;
            while row < ids.len() && ids[row] < 0 {
                row += 1;
            }
            output[run_start * row_bytes..row * row_bytes].fill(0);
            let look = (row + PREFETCH_DISTANCE).min(ids.len());
            for &next_id in &ids[row..look] {
                unsafe { prefetch_wide_row(base, row_bytes, next_id) };
            }
        } else {
            if let Some(&next_id) = ids.get(row + PREFETCH_DISTANCE) {
                unsafe { prefetch_wide_row(base, row_bytes, next_id) };
            }
            let src = id as usize * row_bytes;
            let dst = row * row_bytes;
            output[dst..dst + row_bytes].copy_from_slice(&table[src..src + row_bytes]);
            row += 1;
        }
    }
}

#[cfg(test)]
fn parse_gather_threads(value: Option<&str>, available_cpus: usize, world: usize) -> usize {
    let auto = (available_cpus / (2 * world.max(1))).clamp(1, 4);
    match value.map(str::trim) {
        None | Some("") => auto,
        Some(text) => match text.parse::<usize>() {
            Ok(n) if (1..=MAX_GATHER_THREADS).contains(&n) => n,
            _ => auto,
        },
    }
}

fn configured_gather_threads(world: usize) -> usize {
    let cpus = thread::available_parallelism()
        .map(std::num::NonZeroUsize::get)
        .unwrap_or(1);
    (cpus / (2 * world.max(1))).clamp(1, 4)
}

#[cfg(test)]
fn parse_wake_delay_us(value: Option<&str>) -> u64 {
    match value.map(str::trim) {
        None | Some("") => 0,
        Some(text) => match text.parse::<u64>() {
            Ok(us) => us.min(MAX_WAKE_DELAY_US),
            Err(_) => 0,
        },
    }
}

fn configured_wake_delay_us() -> u64 {
    0
}

fn sleep_cancellable(delay: Duration, cancelled: &AtomicBool) -> Result<()> {
    let deadline = std::time::Instant::now() + delay;
    loop {
        if cancelled.load(Ordering::Acquire) {
            return Err("host embedding gather cancelled".into());
        }
        let now = std::time::Instant::now();
        if now >= deadline {
            return Ok(());
        }
        thread::sleep((deadline - now).min(WAKE_DELAY_SLICE));
    }
}

#[cfg(target_arch = "x86_64")]
fn host_embed_mwaitx_enabled() -> bool {
    crate::execution::host_wait::mwaitx_available()
}

#[cfg(not(windows))]
fn yield_core(rounds: u32) {
    let nap = NAP_GROWTH
        .saturating_mul(rounds.saturating_add(1))
        .min(NAP_MAX);
    thread::sleep(nap);
}

#[cfg(windows)]
fn yield_core(_: u32) {
    std::hint::spin_loop();
}

/// Per-rank persistent worker helper pool so parallel ranks never contend on a global lock.
struct ParallelJob {
    table: *const u8,
    table_len: usize,
    ids: *const i64,
    ids_len: usize,
    output: *mut u8,
    row_bytes: usize,
    threads: usize,
    generation: u64,
    shutdown: bool,
}

// SAFETY: Synchronized via `ParallelShared::job` mutex + `remaining` atomic barrier; caller
// guarantees `table`, `ids`, and `output` remain live until `remaining == 0`.
unsafe impl Send for ParallelJob {}

struct ParallelShared {
    job: Mutex<ParallelJob>,
    wake: Condvar,
    remaining: AtomicUsize,
    panicked: AtomicBool,
}

struct WideGatherPool {
    shared: Arc<ParallelShared>,
    workers: Vec<JoinHandle<()>>,
}

impl WideGatherPool {
    fn new(rank: usize, threads: usize) -> Self {
        let helper_count = threads.saturating_sub(1);
        let shared = Arc::new(ParallelShared {
            job: Mutex::new(ParallelJob {
                table: std::ptr::null(),
                table_len: 0,
                ids: std::ptr::null(),
                ids_len: 0,
                output: std::ptr::null_mut(),
                row_bytes: 0,
                threads: 0,
                generation: 0,
                shutdown: false,
            }),
            wake: Condvar::new(),
            remaining: AtomicUsize::new(0),
            panicked: AtomicBool::new(false),
        });
        let mut workers = Vec::with_capacity(helper_count);
        for _ in 0..helper_count {
            let s = shared.clone();
            let chunk_idx = workers.len() + 1;
            if let Ok(handle) = thread::Builder::new()
                .name(format!("flare-hembed-r{rank}-w{chunk_idx}"))
                .spawn(move || {
                    crate::os::unpin_current_thread();
                    let mut seen = 0u64;
                    loop {
                        let (table, table_len, ids, ids_len, output, row_bytes, active_threads) = {
                            let mut guard = s.job.lock().unwrap_or_else(|e| e.into_inner());
                            while !guard.shutdown && guard.generation == seen {
                                guard = s.wake.wait(guard).unwrap_or_else(|e| e.into_inner());
                            }
                            if guard.shutdown {
                                break;
                            }
                            seen = guard.generation;
                            (
                                guard.table,
                                guard.table_len,
                                guard.ids,
                                guard.ids_len,
                                guard.output,
                                guard.row_bytes,
                                guard.threads,
                            )
                        };
                        if chunk_idx < active_threads {
                            let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                                let rows_per = ids_len.div_ceil(active_threads);
                                let start = chunk_idx * rows_per;
                                if start < ids_len {
                                    let end = (start + rows_per).min(ids_len);
                                    let table_slice =
                                        unsafe { std::slice::from_raw_parts(table, table_len) };
                                    let ids_slice = unsafe {
                                        std::slice::from_raw_parts(ids.add(start), end - start)
                                    };
                                    let out_slice = unsafe {
                                        std::slice::from_raw_parts_mut(
                                            output.add(start * row_bytes),
                                            (end - start) * row_bytes,
                                        )
                                    };
                                    copy_wide_rows(table_slice, row_bytes, ids_slice, out_slice);
                                }
                            }));
                            if res.is_err() {
                                s.panicked.store(true, Ordering::Release);
                            }
                            s.remaining.fetch_sub(1, Ordering::Release);
                        }
                    }
                })
            {
                workers.push(handle);
            }
        }
        Self { shared, workers }
    }

    fn gather(&self, table: &[u8], row_bytes: usize, ids: &[i64], output: &mut [u8]) {
        let max_threads = self.workers.len() + 1;
        if max_threads <= 1 || output.len() < PARALLEL_GATHER_MIN_BYTES || ids.len() < max_threads {
            copy_wide_rows(table, row_bytes, ids, output);
            return;
        }
        let rows_per = ids.len().div_ceil(max_threads);
        let active_chunks = ids.len().div_ceil(rows_per);
        if active_chunks <= 1 {
            copy_wide_rows(table, row_bytes, ids, output);
            return;
        }
        let helper_chunks = active_chunks - 1;
        self.shared.panicked.store(false, Ordering::Release);
        self.shared.remaining.store(helper_chunks, Ordering::Release);
        {
            let mut job = self.shared.job.lock().unwrap_or_else(|e| e.into_inner());
            job.table = table.as_ptr();
            job.table_len = table.len();
            job.ids = ids.as_ptr();
            job.ids_len = ids.len();
            job.output = output.as_mut_ptr();
            job.row_bytes = row_bytes;
            job.threads = active_chunks;
            job.generation = job.generation.wrapping_add(1);
            self.shared.wake.notify_all();
        }
        let end0 = rows_per.min(ids.len());
        let local_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            copy_wide_rows(
                table,
                row_bytes,
                &ids[..end0],
                &mut output[..end0 * row_bytes],
            );
        }));
        while self.shared.remaining.load(Ordering::Acquire) != 0 {
            std::hint::spin_loop();
        }
        if let Err(payload) = local_res {
            std::panic::resume_unwind(payload);
        }
        if self.shared.panicked.load(Ordering::Acquire) {
            panic!("host embedding gather helper panicked");
        }
    }
}

impl Drop for WideGatherPool {
    fn drop(&mut self) {
        {
            let mut job = self.shared.job.lock().unwrap_or_else(|e| e.into_inner());
            job.shutdown = true;
            self.shared.wake.notify_all();
        }
        for worker in self.workers.drain(..) {
            let _ = worker.join();
        }
    }
}

/// Per-frame double-buffered submission state for one rank.
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
struct SlotState {
    in_flight: bool,
    sequence: u64,
    generation: u32,
}

impl SlotState {
    fn validate(&self, sequence: u64) -> Result<()> {
        if sequence == 0 {
            return Err("invalid host embedding submission sequence".into());
        }
        if self.in_flight {
            return Err("host embedding staging frame reused before prior step completed".into());
        }
        if self.sequence >= sequence {
            return Err("host embedding submission sequence is not strictly monotonic".into());
        }
        Ok(())
    }

    fn prepare(&mut self, sequence: u64) -> Result<u32> {
        self.validate(sequence)?;
        let mut generation = self.generation.wrapping_add(1);
        if generation == 0 {
            generation = 1;
        }
        self.in_flight = true;
        self.sequence = sequence;
        self.generation = generation;
        Ok(generation)
    }

    fn finish(&mut self, sequence: u64) -> Result<()> {
        if !self.in_flight || self.sequence != sequence {
            return Err("host embedding completion does not match its submission".into());
        }
        self.in_flight = false;
        Ok(())
    }
}

#[derive(Clone, Copy)]
enum ReleaseWait {
    /// Wait until in-graph release word (`int64[1]`) reaches `>= prev_seq`.
    InGraphConsumed { ptr: usize },
    /// Fallback: wait until stream `cuStreamWriteValue32_v2` word reaches `>= sequence as u32`.
    StreamFreeWord { ptr: usize },
}

fn wait_consumed_i64(ptr: usize, target: i64, cancelled: &AtomicBool) -> Result<()> {
    if target <= 0 {
        return Ok(());
    }
    let word = unsafe { &*(ptr as *const AtomicI64) };
    #[cfg(target_arch = "x86_64")]
    if host_embed_mwaitx_enabled() {
        let u64_view = unsafe { &*(ptr as *const AtomicU64) };
        while word.load(Ordering::Acquire) < target {
            if cancelled.load(Ordering::Acquire) {
                return Err("host embedding gather cancelled".into());
            }
            let seen = u64_view.load(Ordering::Acquire);
            if (seen as i64) >= target {
                return Ok(());
            }
            let _ = crate::execution::host_wait::wait_u64_mwaitx(
                u64_view,
                seen,
                HOST_EMBED_MWAITX_LIMIT_US,
            );
        }
        return Ok(());
    }
    let mut spins = 0u32;
    while word.load(Ordering::Acquire) < target {
        if cancelled.load(Ordering::Acquire) {
            return Err("host embedding gather cancelled".into());
        }
        if spins < SPIN_ROUNDS {
            std::hint::spin_loop();
        } else {
            yield_core(spins - SPIN_ROUNDS);
        }
        spins = spins.saturating_add(1);
    }
    Ok(())
}

fn wait_free_word_u32(ptr: usize, sequence: u64, cancelled: &AtomicBool) -> Result<()> {
    let expected = sequence as u32;
    let flag = unsafe { &*(ptr as *const AtomicU32) };
    let mut spins = 0u32;
    loop {
        let seen = flag.load(Ordering::Acquire);
        // Signed difference matches CU_STREAM_WAIT_VALUE_GEQ wrap semantics.
        if seen != 0 && (seen.wrapping_sub(expected) as i32) >= 0 {
            return Ok(());
        }
        if cancelled.load(Ordering::Acquire) {
            return Err("host embedding gather cancelled".into());
        }
        if spins < SPIN_ROUNDS {
            std::hint::spin_loop();
        } else {
            yield_core(spins - SPIN_ROUNDS);
        }
        spins = spins.saturating_add(1);
    }
}

struct GatherJob {
    frame: usize,
    generation: u32,
    sequence: u64,
    prev_sequence: u64,
    ids: Vec<i64>,
}

/// CPU-visible pointers for one ready slot (decoupled from `PinnedHost` for CPU unit testing).
#[derive(Clone, Copy)]
struct ReadySlotPtrs {
    ready_ptr: usize,
}

impl ReadySlotPtrs {
    fn signal(self, generation: u32) {
        unsafe { &*(self.ready_ptr as *const AtomicU32) }.store(generation, Ordering::Release);
    }
}

#[allow(clippy::too_many_arguments)]
fn run_worker_loop(
    table_ptr: usize,
    table_nbytes: usize,
    stage_ptr: usize,
    stage_nbytes: usize,
    row_bytes: usize,
    release_wait: ReleaseWait,
    wake_delay_us: u64,
    ready_slots: [ReadySlotPtrs; STAGING_FRAMES],
    errors: Arc<[Mutex<Option<Error>>; STAGING_FRAMES]>,
    pool: WideGatherPool,
    receiver: mpsc::Receiver<GatherJob>,
    cancelled: Arc<AtomicBool>,
) {
    let table = unsafe { std::slice::from_raw_parts(table_ptr as *const u8, table_nbytes) };
    while let Ok(job) = receiver.recv() {
        let out_bytes = job.ids.len().saturating_mul(row_bytes);
        let mut stage_free = false;
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| -> Result<()> {
            if cancelled.load(Ordering::Acquire) {
                return Err("host embedding gather cancelled".into());
            }
            if out_bytes > stage_nbytes {
                return Err("host embedding gather exceeds mapped staging capacity".into());
            }
            match release_wait {
                ReleaseWait::InGraphConsumed { ptr } => {
                    wait_consumed_i64(ptr, job.prev_sequence as i64, &cancelled)?;
                }
                ReleaseWait::StreamFreeWord { ptr } => {
                    wait_free_word_u32(ptr, job.sequence, &cancelled)?;
                }
            }
            if wake_delay_us > 0 && job.prev_sequence > 0 {
                sleep_cancellable(Duration::from_micros(wake_delay_us), &cancelled)?;
            }
            if cancelled.load(Ordering::Acquire) {
                return Err("host embedding gather cancelled".into());
            }
            stage_free = true;
            if out_bytes > 0 {
                let output =
                    unsafe { std::slice::from_raw_parts_mut(stage_ptr as *mut u8, out_bytes) };
                pool.gather(table, row_bytes, &job.ids, output);
            }
            Ok(())
        }))
        .unwrap_or_else(|_| Err("host embedding gather worker panicked".into()));

        if let Err(error) = result {
            // Wave 31 FC-C2: Never zero `stage_ptr` unless the GPU release wait succeeded
            // without cancellation; otherwise the GPU may still be reading `stage_ptr`.
            if stage_free
                && !cancelled.load(Ordering::Acquire)
                && out_bytes > 0
                && out_bytes <= stage_nbytes
            {
                let output =
                    unsafe { std::slice::from_raw_parts_mut(stage_ptr as *mut u8, out_bytes) };
                output.fill(0);
            }
            *errors[job.frame]
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner()) = Some(error);
            cancelled.store(true, Ordering::Release);
        }
        // Always release the frame's ready flag (even on error/cancel) so stream drain never hangs.
        ready_slots[job.frame].signal(job.generation);
    }
}

struct ReadyFrame {
    word: PinnedHost,
    gpu_addr: usize,
}

impl ReadyFrame {
    fn signal(&self, generation: u32) {
        unsafe { &*(self.word.address() as *const AtomicU32) }.store(generation, Ordering::Release);
    }
}

/// Per-rank host-embedding CPU gather worker and CUDA transfer stream.
pub(crate) struct Transfers {
    stream: Stream,
    ready_event: usize,
    ready_frames: [ReadyFrame; STAGING_FRAMES],
    errors: Arc<[Mutex<Option<Error>>; STAGING_FRAMES]>,
    stream_free_word: Option<(usize, PinnedHost)>,
    rank: usize,
    table_rows: usize,
    layouts: Vec<GraphLayout>,
    graphs: Vec<GraphDescriptor>,
    mirror: InputMirror,
    states: [SlotState; STAGING_FRAMES],
    last_embed_sequence: u64,
    cancelled: Arc<AtomicBool>,
    sender: Option<mpsc::SyncSender<GatherJob>>,
    worker: Option<JoinHandle<()>>,
}

impl Transfers {
    pub fn new(binding: Binding, manifest: &ExecutionManifest) -> Result<Self> {
        let geometry = validate_manifest_binding(manifest, &binding)?;
        let stream = Stream::open(manifest.context, manifest.device)?;
        let table_host = stream
            .mapped_host_address(geometry.table_address, geometry.table_nbytes)?
            .ok_or("host_embed_table must reside in mapped host memory")?;
        let stage_host = stream
            .mapped_host_address(geometry.stage_address, geometry.stage_nbytes)?
            .ok_or("host_embed_stage must reside in mapped host memory")?;
        let (release_wait, stream_free_word) = match geometry.consumed_address {
            Some(consumed_addr) => {
                let consumed_host = stream
                    .mapped_host_address(consumed_addr, 8)?
                    .ok_or("host_embed_consumed must reside in mapped host memory")?;
                // Reset consumed counter to 0 for a fresh executor lifetime.
                unsafe { &*(consumed_host as *const AtomicI64) }.store(0, Ordering::Release);
                (
                    ReleaseWait::InGraphConsumed { ptr: consumed_host },
                    None,
                )
            }
            None => {
                let free_word = stream.mapped_host_buffer(4)?;
                let free_gpu = stream.mapped_address(&free_word)?;
                let free_ptr = free_word.address();
                (
                    ReleaseWait::StreamFreeWord { ptr: free_ptr },
                    Some((free_gpu, free_word)),
                )
            }
        };

        let mut ready_frames_vec = Vec::with_capacity(STAGING_FRAMES);
        let mut ready_ptrs = [ReadySlotPtrs { ready_ptr: 0 }; STAGING_FRAMES];
        for slot in &mut ready_ptrs {
            let word = stream.mapped_host_buffer(4)?;
            let gpu_addr = stream.mapped_address(&word)?;
            slot.ready_ptr = word.address();
            ready_frames_vec.push(ReadyFrame {
                word,
                gpu_addr,
            });
        }
        let ready_frames: [ReadyFrame; STAGING_FRAMES] = ready_frames_vec
            .try_into()
            .map_err(|_| "invalid host_embed ready frame count")?;
        let errors: Arc<[Mutex<Option<Error>>; STAGING_FRAMES]> =
            Arc::new(std::array::from_fn(|_| Mutex::new(None)));
        let cancelled = Arc::new(AtomicBool::new(false));
        let (sender, receiver) = mpsc::sync_channel::<GatherJob>(STAGING_FRAMES);
        let threads = configured_gather_threads(binding.world);
        let wake_delay_us = configured_wake_delay_us();
        let pool = WideGatherPool::new(binding.rank, threads);
        let worker_errors = errors.clone();
        let worker_cancelled = cancelled.clone();
        let rank = binding.rank;
        let table_nbytes = geometry.table_nbytes;
        let stage_nbytes = geometry.stage_nbytes;
        let row_bytes = geometry.row_bytes;

        let worker = thread::Builder::new()
            .name(format!("flare-hembed-r{rank}"))
            .spawn(move || {
                crate::os::unpin_current_thread();
                run_worker_loop(
                    table_host,
                    table_nbytes,
                    stage_host,
                    stage_nbytes,
                    row_bytes,
                    release_wait,
                    wake_delay_us,
                    ready_ptrs,
                    worker_errors,
                    pool,
                    receiver,
                    worker_cancelled,
                );
            })
            .map_err(|e| format!("start host embedding gather worker: {e}"))?;

        Ok(Self {
            stream,
            ready_event: binding.ready_event,
            ready_frames,
            errors,
            stream_free_word,
            rank,
            table_rows: geometry.table_rows,
            layouts: binding.layouts,
            graphs: manifest.graphs.clone(),
            mirror: InputMirror::from_manifest(manifest),
            states: [SlotState::default(); STAGING_FRAMES],
            last_embed_sequence: 0,
            cancelled,
            sender: Some(sender),
            worker: Some(worker),
        })
    }

    fn check_errors(&self) -> Result<()> {
        for slot in self.errors.iter() {
            if let Some(error) = slot
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .as_ref()
            {
                return Err(error.clone());
            }
        }
        Ok(())
    }

    pub fn validate(&self, sequence: u64, graph_index: usize) -> Result<()> {
        let Some(&layout) = self.layouts.get(graph_index) else {
            return Err("host_embed graph index out of range".into());
        };
        if !layout.is_active() {
            return Ok(());
        }
        self.check_errors()?;
        let frame = sequence as usize % STAGING_FRAMES;
        self.states[frame].validate(sequence)
    }

    pub fn enqueue(
        &mut self,
        sequence: u64,
        graph_index: usize,
        uploads: &[Upload<'_>],
        inputs_ready: &Event,
    ) -> Result<()> {
        let Some(&layout) = self.layouts.get(graph_index) else {
            return Err("host_embed graph index out of range".into());
        };
        let graph = &self.graphs[graph_index];
        // Keep CPU input mirrors synchronized on any step that uploads token_ids/query_lengths.
        let live = self.mirror.apply_and_live(graph, uploads);
        if !layout.is_active() {
            return Ok(());
        }
        self.check_errors()?;
        if self.sender.is_none() {
            return Err("host embedding gather worker is closed".into());
        }
        let frame = sequence as usize % STAGING_FRAMES;
        let saved_state = self.states[frame];
        let generation = self.states[frame].prepare(sequence)?;
        let prev_sequence = self.last_embed_sequence;

        let mut ids = Vec::with_capacity(layout.staged_rows());
        plan_gather_ids(
            layout,
            self.rank,
            self.table_rows,
            &self.mirror.token_ids,
            live,
            &mut ids,
        );

        // Wave 31 FC-H3: Enqueue CUDA stream waits/writes before mutating `last_embed_sequence`
        // or sending `GatherJob`, rolling back cleanly on any CUDA or channel error so the worker
        // never blocks on an un-enqueued `stream_free_word` and the GPU stream never deadlocks.
        // SAFETY: `stream_free_word` (when present), `ready_frames[frame]`, and `ready_event`
        // remain owned until `drain()` / `Drop` synchronizes `self.stream`.
        let wait_result = if let Some((free_gpu, _)) = &self.stream_free_word {
            self.stream.wait(inputs_ready).and_then(|()| unsafe {
                self.stream.write_then_wait_value(
                    *free_gpu,
                    sequence as u32,
                    self.ready_frames[frame].gpu_addr,
                    generation,
                )
            })
        } else {
            unsafe {
                self.stream
                    .wait_value(self.ready_frames[frame].gpu_addr, generation)
            }
        };
        if let Err(err) = wait_result {
            self.states[frame] = saved_state;
            return Err(err);
        }
        // SAFETY: `ready_event` remains owned until drain completes.
        if let Err(err) = unsafe { self.stream.record_borrowed(self.ready_event) } {
            // A `wait_value` on `ready_frames[frame]` is already enqueued on `self.stream`:
            // release it and cancel so teardown `stream.synchronize()` cannot hang.
            self.ready_frames[frame].signal(generation);
            self.states[frame] = saved_state;
            self.cancelled.store(true, Ordering::Release);
            return Err(err);
        }
        if let Err(_) = self
            .sender
            .as_ref()
            .ok_or("host embedding gather worker is closed")?
            .send(GatherJob {
                frame,
                generation,
                sequence,
                prev_sequence,
                ids,
            })
        {
            self.ready_frames[frame].signal(generation);
            self.states[frame] = saved_state;
            self.cancelled.store(true, Ordering::Release);
            return Err("host embedding gather worker disconnected".into());
        }
        self.last_embed_sequence = sequence;
        Ok(())
    }

    pub fn finish(&mut self, sequence: u64, graph_index: usize) -> Result<()> {
        let Some(&layout) = self.layouts.get(graph_index) else {
            return Err("host_embed graph index out of range".into());
        };
        if !layout.is_active() {
            return Ok(());
        }
        let frame = sequence as usize % STAGING_FRAMES;
        self.states[frame].finish(sequence)?;
        if let Some(error) = self.errors[frame]
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clone()
        {
            return Err(error);
        }
        Ok(())
    }

    pub fn cancel(&self) {
        self.cancelled.store(true, Ordering::Release);
    }

    pub fn drain(&self) -> Result<()> {
        self.stream.synchronize()
    }
}

impl Drop for Transfers {
    fn drop(&mut self) {
        self.cancelled.store(true, Ordering::Release);
        self.sender.take();
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
        // Wave 31 FC-C2: Ensure the CUDA transfer stream has completed all memory ops
        // referencing `ready_frames` and `stream_free_word` before dropping their PinnedHost.
        let _ = self.stream.synchronize();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::execution::{BufferDescriptor, GraphKind, InputBinding, SamplingMode};

    fn bf16_row(token: u16, width: usize) -> Vec<u8> {
        let mut out = Vec::with_capacity(width * 2);
        for col in 0..width {
            let val = token.wrapping_mul(31).wrapping_add(col as u16);
            out.extend_from_slice(&val.to_le_bytes());
        }
        out
    }

    #[test]
    fn sharded_half_pair_gather_matches_host_embedding_py_tp3() {
        // Exact DS41 TP3 geometry (scaled down width for fast unit verification):
        // token_capacity = 24, world = 3 -> half = 12, shard_rows = 4 per half -> 8 rows/rank.
        // Rank 0: Half A [0..4),  Half B [12..16)
        // Rank 1: Half A [4..8),  Half B [16..20)
        // Rank 2: Half A [8..12), Half B [20..24)
        let world = 3usize;
        let token_capacity = 24usize;
        let half = token_capacity / 2;
        let shard_rows = half / world;
        let table_rows = 100usize;
        let width = 64usize;
        let row_bytes = width * 2;

        let mut table = Vec::with_capacity(table_rows * row_bytes);
        for tok in 0..table_rows {
            table.extend_from_slice(&bf16_row(tok as u16 + 1, width));
        }

        // Include negative, in-range, and out-of-range (e.g. vision sentinel >= table_rows) tokens
        // plus partial live = 19 (so global rows 19..24 must be zeroed!).
        let tokens: Vec<i64> = (0..token_capacity)
            .map(|i| match i {
                0 => -5,      // clamps to 0
                5 => 999_999, // clamps to table_rows - 1 = 99
                18 => 42,
                _ => (i as i64 * 3 + 7) % table_rows as i64,
            })
            .collect();
        let live = 19usize;
        let layout = GraphLayout::ShardedHalfPair {
            token_capacity,
            shard_rows,
        };

        for rank in 0..world {
            let mut ids = Vec::new();
            plan_gather_ids(layout, rank, table_rows, &tokens, live, &mut ids);
            assert_eq!(ids.len(), 2 * shard_rows);
            let mut staged = vec![0xAAu8; 2 * shard_rows * row_bytes];
            copy_wide_rows(&table, row_bytes, &ids, &mut staged);

            // Compare row-by-row with exact host_embedding.py reference formula.
            let off_a = rank * shard_rows;
            let off_b = half + rank * shard_rows;
            for (half_idx, off) in [off_a, off_b].into_iter().enumerate() {
                for local in 0..shard_rows {
                    let global_row = off + local;
                    let stage_row = half_idx * shard_rows + local;
                    let actual = &staged[stage_row * row_bytes..(stage_row + 1) * row_bytes];
                    if global_row < live {
                        let clamped = tokens[global_row].clamp(0, (table_rows - 1) as i64) as usize;
                        let expected = &table[clamped * row_bytes..(clamped + 1) * row_bytes];
                        assert_eq!(
                            actual, expected,
                            "rank {rank} half {half_idx} local {local} global {global_row}"
                        );
                    } else {
                        assert!(
                            actual.iter().all(|&b| b == 0),
                            "inactive row rank {rank} global {global_row} must be zeroed"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn full_layout_and_zero_live_clamp_and_zero_fill() {
        let table_rows = 16usize;
        let row_bytes = 32usize;
        let mut table = vec![0u8; table_rows * row_bytes];
        for r in 0..table_rows {
            table[r * row_bytes..(r + 1) * row_bytes].fill((r + 1) as u8);
        }
        let tokens = [0i64, -3, 15, 25, 7, 8];
        let mut ids = Vec::new();
        plan_gather_ids(GraphLayout::Full { rows: 6 }, 0, table_rows, &tokens, 4, &mut ids);
        assert_eq!(ids, vec![0, 0, 15, 15, -1, -1]);
        let mut out = vec![0xFFu8; 6 * row_bytes];
        copy_wide_rows(&table, row_bytes, &ids, &mut out);
        assert_eq!(&out[0..row_bytes], &[1u8; 32]);
        assert_eq!(&out[row_bytes..2 * row_bytes], &[1u8; 32]);
        assert_eq!(&out[2 * row_bytes..3 * row_bytes], &[16u8; 32]);
        assert_eq!(&out[3 * row_bytes..4 * row_bytes], &[16u8; 32]);
        assert_eq!(&out[4 * row_bytes..6 * row_bytes], &[0u8; 64]);

        // live == 0 zeroes every row cleanly via coalesced fill.
        plan_gather_ids(GraphLayout::Full { rows: 6 }, 0, table_rows, &tokens, 0, &mut ids);
        assert_eq!(ids, vec![-1; 6]);
        out.fill(0xCC);
        copy_wide_rows(&table, row_bytes, &ids, &mut out);
        assert!(out.iter().all(|&b| b == 0));
    }

    #[test]
    fn parallel_wide_gather_pool_matches_single_threaded_for_large_payload() {
        // Exercise the parallel path (>= 4 MiB): 512 rows * 10,240 B = 5.0 MiB (DS41 row width).
        let row_bytes = 5120 * 2;
        let table_rows = 128usize;
        let mut table = vec![0u8; table_rows * row_bytes];
        for r in 0..table_rows {
            for b in 0..row_bytes {
                table[r * row_bytes + b] = ((r * 13 + b * 7) & 0xFF) as u8;
            }
        }
        let ids: Vec<i64> = (0..512)
            .map(|i| if i % 17 == 0 { -1 } else { (i * 29 % table_rows) as i64 })
            .collect();
        let mut expected = vec![0xAAu8; ids.len() * row_bytes];
        copy_wide_rows(&table, row_bytes, &ids, &mut expected);

        let pool = WideGatherPool::new(0, 4);
        let mut actual = vec![0x55u8; ids.len() * row_bytes];
        pool.gather(&table, row_bytes, &ids, &mut actual);
        assert_eq!(actual, expected);
    }

    #[test]
    fn validate_copy_spans_and_resolve_layout() {
        assert_eq!(validate_graph_copy_spans(false, &[]).unwrap(), 0);
        assert!(validate_graph_copy_spans(false, &[(0, 1024)]).is_err());
        assert!(validate_graph_copy_spans(true, &[]).is_err());
        assert!(validate_graph_copy_spans(true, &[(64, 1024)]).is_err());
        assert!(validate_graph_copy_spans(true, &[(0, 512), (1024, 512)]).is_err());
        assert_eq!(validate_graph_copy_spans(true, &[(0, 1024)]).unwrap(), 1024);
        // Contiguous two-half copy (Half A + Half B) merges cleanly.
        assert_eq!(
            validate_graph_copy_spans(true, &[(1024, 1024), (0, 1024)]).unwrap(),
            2048
        );

        let row_bytes = 5120 * 2;
        // DS41 TP3: C = 18432, W = 3 -> 6144 rows (3072 per half) = 60 MiB.
        let layout = resolve_graph_layout(6144 * row_bytes, row_bytes, 6144, 18432, 3).unwrap();
        assert_eq!(
            layout,
            GraphLayout::ShardedHalfPair {
                token_capacity: 18432,
                shard_rows: 3072,
            }
        );
        // Smaller sharded prefill chunk: C = 768, W = 3 -> 256 rows (128 per half).
        let small = resolve_graph_layout(256 * row_bytes, row_bytes, 6144, 768, 3).unwrap();
        assert_eq!(
            small,
            GraphLayout::ShardedHalfPair {
                token_capacity: 768,
                shard_rows: 128,
            }
        );
        // Full unsharded prefill: W = 1, C = 512 -> 512 rows.
        let full = resolve_graph_layout(512 * row_bytes, row_bytes, 6144, 512, 1).unwrap();
        assert_eq!(full, GraphLayout::Full { rows: 512 });
        // Mismatched row count or overflow rejects.
        assert!(resolve_graph_layout(100 * row_bytes, row_bytes, 6144, 18432, 3).is_err());
        assert!(resolve_graph_layout(6145 * row_bytes, row_bytes, 6144, 18432, 3).is_err());
        assert!(resolve_graph_layout(6144 * row_bytes + 1, row_bytes, 6144, 18432, 3).is_err());
    }

    #[test]
    fn slot_state_enforces_two_frame_retirement_and_wraparound() {
        let mut states = [SlotState::default(); STAGING_FRAMES];
        assert!(states[0].prepare(0).is_err());

        let g1 = states[1].prepare(1).unwrap();
        let g2 = states[0].prepare(2).unwrap();
        assert_eq!((g1, g2), (1, 1));
        // Frame 1 is still in flight; seq 3 cannot reuse it before finish(1).
        assert!(states[1].prepare(3).is_err());
        assert!(states[1].finish(2).is_err());
        states[1].finish(1).unwrap();
        // Double finish rejected.
        assert!(states[1].finish(1).is_err());
        // Now seq 3 can reuse frame 1 with generation 2.
        assert_eq!(states[1].prepare(3).unwrap(), 2);
        // Wraparound skips 0 cleanly.
        states[0].finish(2).unwrap();
        states[0].generation = u32::MAX;
        assert_eq!(states[0].prepare(4).unwrap(), 1);
    }

    #[test]
    fn double_buffered_in_graph_consumed_pipeline_is_race_free() {
        // Simulate 2-deep pipelining over 32 consecutive chunks sharing ONE `stage` buffer:
        // Worker must never overwrite `stage` for chunk `k` until simulated GPU marks
        // `consumed = k - 1` after verifying chunk `k - 1`'s bytes!
        let row_bytes = 128usize;
        let table_rows = 64usize;
        let rows_per_chunk = 16usize;
        let mut table = vec![0u8; table_rows * row_bytes];
        for r in 0..table_rows {
            table[r * row_bytes..(r + 1) * row_bytes].fill((r + 1) as u8);
        }
        let mut stage = vec![0u8; rows_per_chunk * row_bytes];
        let consumed = AtomicI64::new(0);
        let ready = [AtomicU32::new(0), AtomicU32::new(0)];
        let errors: Arc<[Mutex<Option<Error>>; STAGING_FRAMES]> =
            Arc::new(std::array::from_fn(|_| Mutex::new(None)));
        let cancelled = Arc::new(AtomicBool::new(false));
        let (tx, rx) = mpsc::sync_channel::<GatherJob>(STAGING_FRAMES);

        let table_ptr = table.as_ptr() as usize;
        let table_len = table.len();
        let stage_ptr = stage.as_mut_ptr() as usize;
        let stage_len = stage.len();
        let consumed_ptr = &consumed as *const AtomicI64 as usize;
        let ready_ptrs = [
            ReadySlotPtrs {
                ready_ptr: &ready[0] as *const AtomicU32 as usize,
            },
            ReadySlotPtrs {
                ready_ptr: &ready[1] as *const AtomicU32 as usize,
            },
        ];

        let worker_errors = errors.clone();
        let worker_cancelled = cancelled.clone();
        let handle = thread::spawn(move || {
            run_worker_loop(
                table_ptr,
                table_len,
                stage_ptr,
                stage_len,
                row_bytes,
                ReleaseWait::InGraphConsumed { ptr: consumed_ptr },
                0,
                ready_ptrs,
                worker_errors,
                WideGatherPool::new(0, 2),
                rx,
                worker_cancelled,
            );
        });

        let mut states = [SlotState::default(); STAGING_FRAMES];
        let mut expected_tokens = Vec::new();
        let total_chunks = 32u64;
        // Enqueue chunk 1, then pipeline chunk k+1 while chunk k is still "in flight" on GPU!
        let mut prev_seq = 0u64;
        let mut in_flight: Vec<(u64, usize, u32, Vec<i64>)> = Vec::new();

        for seq in 1..=total_chunks {
            let ids: Vec<i64> = (0..rows_per_chunk)
                .map(|r| ((seq as usize * 7 + r) % table_rows) as i64)
                .collect();
            let frame = seq as usize % STAGING_FRAMES;
            let generation = states[frame].prepare(seq).unwrap();
            tx.send(GatherJob {
                frame,
                generation,
                sequence: seq,
                prev_sequence: prev_seq,
                ids: ids.clone(),
            })
            .unwrap();
            prev_seq = seq;
            in_flight.push((seq, frame, generation, ids));

            // Keep up to 2 chunks queued before draining the oldest chunk (true 2-deep pipeline).
            if in_flight.len() == STAGING_FRAMES || seq == total_chunks {
                while !in_flight.is_empty() && (in_flight.len() == STAGING_FRAMES || seq == total_chunks)
                {
                    let (cur_seq, cur_frame, cur_gen, cur_ids) = in_flight.remove(0);
                    // Wait for worker to signal cur_frame ready (simulates GPU cuStreamWaitValue32).
                    while (ready[cur_frame]
                        .load(Ordering::Acquire)
                        .wrapping_sub(cur_gen) as i32)
                        < 0
                    {
                        thread::yield_now();
                    }
                    // Verify EVERY byte in `stage` BEFORE publishing `consumed = cur_seq`.
                    // If the worker had raced ahead on `cur_seq + 1`, this assertion would fail!
                    let snapshot =
                        unsafe { std::slice::from_raw_parts(stage_ptr as *const u8, stage_len) };
                    for (r, &tok) in cur_ids.iter().enumerate() {
                        let expected_byte = (tok + 1) as u8;
                        assert!(
                            snapshot[r * row_bytes..(r + 1) * row_bytes]
                                .iter()
                                .all(|&b| b == expected_byte),
                            "data race detected at seq {cur_seq} row {r}"
                        );
                    }
                    expected_tokens.push(cur_seq);
                    // Simulate GPU Node C releasing `host_embed_consumed = cur_seq`.
                    consumed.store(cur_seq as i64, Ordering::Release);
                    states[cur_frame].finish(cur_seq).unwrap();
                }
            }
        }
        drop(tx);
        handle.join().unwrap();
        assert_eq!(expected_tokens.len(), total_chunks as usize);
        for slot in errors.iter() {
            assert!(slot.lock().unwrap().is_none());
        }
    }

    #[test]
    fn cancellation_unblocks_waiting_worker_and_signals_ready_flag() {
        let table = vec![1u8; 64];
        let mut stage = vec![0xFFu8; 64];
        let consumed = AtomicI64::new(0); // Never advances to 5!
        let ready = [AtomicU32::new(0), AtomicU32::new(0)];
        let errors: Arc<[Mutex<Option<Error>>; STAGING_FRAMES]> =
            Arc::new(std::array::from_fn(|_| Mutex::new(None)));
        let cancelled = Arc::new(AtomicBool::new(false));
        let (tx, rx) = mpsc::sync_channel::<GatherJob>(STAGING_FRAMES);

        let table_ptr = table.as_ptr() as usize;
        let stage_ptr = stage.as_mut_ptr() as usize;
        let consumed_ptr = &consumed as *const AtomicI64 as usize;
        let ready_ptrs = [
            ReadySlotPtrs {
                ready_ptr: &ready[0] as *const AtomicU32 as usize,
            },
            ReadySlotPtrs {
                ready_ptr: &ready[1] as *const AtomicU32 as usize,
            },
        ];

        let worker_errors = errors.clone();
        let worker_cancelled = cancelled.clone();
        let handle = thread::spawn(move || {
            run_worker_loop(
                table_ptr,
                64,
                stage_ptr,
                64,
                16,
                ReleaseWait::InGraphConsumed { ptr: consumed_ptr },
                0,
                ready_ptrs,
                worker_errors,
                WideGatherPool::new(0, 1),
                rx,
                worker_cancelled,
            );
        });

        tx.send(GatherJob {
            frame: 1,
            generation: 7,
            sequence: 6,
            prev_sequence: 5,
            ids: vec![0, 1, 2, 3],
        })
        .unwrap();
        thread::sleep(Duration::from_millis(2));
        assert_eq!(ready[1].load(Ordering::Acquire), 0);
        cancelled.store(true, Ordering::Release);
        drop(tx);
        handle.join().unwrap();

        // Ready flag MUST still be signaled so CUDA stream drain never hangs!
        // Wave 31 FC-C2: Because `wait_consumed_i64` exited early due to cancellation before
        // the GPU released `stage`, the worker must NOT overwrite `stage` with zeros.
        assert_eq!(ready[1].load(Ordering::Acquire), 7);
        assert!(errors[1].lock().unwrap().is_some());
        assert!(stage.iter().all(|&b| b == 0xFF));
    }

    #[test]
    fn stream_free_word_fallback_unblocks_and_handles_u32_wrap() {
        let table = vec![7u8; 32];
        let mut stage = vec![0u8; 32];
        let free_word = AtomicU32::new(0);
        let ready = [AtomicU32::new(0), AtomicU32::new(0)];
        let errors: Arc<[Mutex<Option<Error>>; STAGING_FRAMES]> =
            Arc::new(std::array::from_fn(|_| Mutex::new(None)));
        let cancelled = Arc::new(AtomicBool::new(false));
        let (tx, rx) = mpsc::sync_channel::<GatherJob>(STAGING_FRAMES);

        let table_ptr = table.as_ptr() as usize;
        let stage_ptr = stage.as_mut_ptr() as usize;
        let free_ptr = &free_word as *const AtomicU32 as usize;
        let ready_ptrs = [
            ReadySlotPtrs {
                ready_ptr: &ready[0] as *const AtomicU32 as usize,
            },
            ReadySlotPtrs {
                ready_ptr: &ready[1] as *const AtomicU32 as usize,
            },
        ];

        let worker_errors = errors.clone();
        let worker_cancelled = cancelled.clone();
        let handle = thread::spawn(move || {
            run_worker_loop(
                table_ptr,
                32,
                stage_ptr,
                32,
                16,
                ReleaseWait::StreamFreeWord { ptr: free_ptr },
                0,
                ready_ptrs,
                worker_errors,
                WideGatherPool::new(0, 1),
                rx,
                worker_cancelled,
            );
        });

        let seq = (u32::MAX as u64) + 3; // wraps to 2 in u32!
        tx.send(GatherJob {
            frame: 0,
            generation: 1,
            sequence: seq,
            prev_sequence: 0,
            ids: vec![0, 1],
        })
        .unwrap();
        thread::sleep(Duration::from_millis(2));
        assert_eq!(ready[0].load(Ordering::Acquire), 0);
        // Simulate GPU stream passing inputs_ready and writing `seq as u32`.
        free_word.store(seq as u32, Ordering::Release);
        drop(tx);
        handle.join().unwrap();

        assert_eq!(ready[0].load(Ordering::Acquire), 1);
        assert!(errors[0].lock().unwrap().is_none());
        assert_eq!(stage, vec![7u8; 32]);
    }

    #[test]
    fn input_mirror_handles_partial_token_uploads_and_query_lengths() {
        let manifest = ExecutionManifest {
            engram: None,
            host_embed: None,
            collectives: None,
            async_transfers: None,
            cache: None,
            offload: None,
            abi_version: crate::execution::ABI_VERSION,
            completion_token_capacity: 8,
            context: 1,
            device: 0,
            max_active: 4,
            input_frame_bytes: 128,
            async_transfer_channels: 0,
            queued_upload_module: None,
            buffers: vec![
                BufferDescriptor {
                    name: "token_ids".into(),
                    address: 0x1000,
                    nbytes: 8 * 8,
                    dtype: Dtype::Int64,
                    shape: vec![8],
                    strides: vec![1],
                },
                BufferDescriptor {
                    name: "query_lengths".into(),
                    address: 0x2000,
                    nbytes: 4 * 4,
                    dtype: Dtype::Int32,
                    shape: vec![4],
                    strides: vec![1],
                },
                BufferDescriptor {
                    name: "live_rows".into(),
                    address: 0x3000,
                    nbytes: 4,
                    dtype: Dtype::Int32,
                    shape: vec![1],
                    strides: vec![1],
                },
            ],
            graphs: vec![GraphDescriptor {
                confidence_width: 0,
                draft_tokens: 0,
                name: "prefill8".into(),
                kind: GraphKind::Prefill,
                sampling_mode: SamplingMode::General,
                handle: 1,
                batch_capacity: 1,
                token_capacity: 8,
                packed_token_capacity: 0,
                prefill_capacity: 0,
                estimated_duration_ns: 0,
                input_bindings: vec![
                    InputBinding {
                        buffer_name: "token_ids".into(),
                        host_offset: 0,
                        nbytes: 64,
                    },
                    InputBinding {
                        buffer_name: "query_lengths".into(),
                        host_offset: 64,
                        nbytes: 16,
                    },
                    InputBinding {
                        buffer_name: "live_rows".into(),
                        host_offset: 80,
                        nbytes: 4,
                    },
                ],
                tuned_bindings: vec![],
            }],
            peer_copy_graphs: vec![],
            lazy_graphs: vec![],
            tuning_graphs: vec![],
            persistent_workers: vec![],
        };

        let mut mirror = InputMirror::from_manifest(&manifest);
        let toks: Vec<u8> = [10i64, 20, 30, 40, 50]
            .into_iter()
            .flat_map(i64::to_le_bytes)
            .collect();
        let ql: Vec<u8> = [5i32, 0, 0, 0]
            .into_iter()
            .flat_map(i32::to_le_bytes)
            .collect();
        let lr = 1i32.to_le_bytes();
        let uploads = [
            Upload {
                buffer: "token_ids",
                offset: 0,
                bytes: &toks,
            },
            Upload {
                buffer: "query_lengths",
                offset: 0,
                bytes: &ql,
            },
            Upload {
                buffer: "live_rows",
                offset: 0,
                bytes: &lr,
            },
        ];
        let live = mirror.apply_and_live(&manifest.graphs[0], &uploads);
        assert_eq!(live, 5);
        assert_eq!(&mirror.token_ids[..5], &[10, 20, 30, 40, 50]);

        // Partial offset upload preserves untouched elements and respects updated query_lengths.
        let patch: Vec<u8> = [99i64, 100].into_iter().flat_map(i64::to_le_bytes).collect();
        let ql2: Vec<u8> = [3i32, 0, 0, 0]
            .into_iter()
            .flat_map(i32::to_le_bytes)
            .collect();
        let uploads2 = [
            Upload {
                buffer: "token_ids",
                offset: 8, // element index 1
                bytes: &patch,
            },
            Upload {
                buffer: "query_lengths",
                offset: 0,
                bytes: &ql2,
            },
            Upload {
                buffer: "live_rows",
                offset: 0,
                bytes: &lr,
            },
        ];
        let live2 = mirror.apply_and_live(&manifest.graphs[0], &uploads2);
        assert_eq!(live2, 3);
        assert_eq!(&mirror.token_ids[..5], &[10, 99, 100, 40, 50]);
    }

    #[test]
    fn parse_gather_threads_bounds_and_auto() {
        assert_eq!(parse_gather_threads(None, 32, 3), 4);
        assert_eq!(parse_gather_threads(None, 12, 3), 2);
        assert_eq!(parse_gather_threads(None, 4, 3), 1);
        assert_eq!(parse_gather_threads(Some("8"), 32, 3), 8);
        assert_eq!(parse_gather_threads(Some("0"), 32, 3), 4);
        assert_eq!(parse_gather_threads(Some("99"), 32, 3), 4);
        assert_eq!(parse_gather_threads(Some("bad"), 32, 3), 4);
    }

    #[test]
    fn validate_manifest_binding_accepts_valid_and_rejects_bad_configs() {
        use crate::execution::{GraphKind, SamplingMode};

        let con_addr = 0x90_0000usize;
        let manifest = ExecutionManifest {
            engram: None,
            host_embed: None,
            collectives: None,
            async_transfers: None,
            cache: None,
            offload: None,
            abi_version: 6,
            completion_token_capacity: 1,
            context: 1,
            device: 0,
            max_active: 1,
            input_frame_bytes: 16 + 24 * 8,
            async_transfer_channels: 0,
            queued_upload_module: None,
            buffers: vec![
                BufferDescriptor {
                    name: "frame_index".into(),
                    address: 0x10_0000,
                    nbytes: 4,
                    dtype: Dtype::Int32,
                    shape: vec![1],
                    strides: vec![1],
                },
                BufferDescriptor {
                    name: "submission_sequence".into(),
                    address: 0x10_1000,
                    nbytes: 8,
                    dtype: Dtype::Int64,
                    shape: vec![1],
                    strides: vec![1],
                },
                BufferDescriptor {
                    name: "completion_records".into(),
                    address: 0x10_2000,
                    nbytes: 2 * 64,
                    dtype: Dtype::Int32,
                    shape: vec![2, 16],
                    strides: vec![16, 1],
                },
                BufferDescriptor {
                    name: "token_ids".into(),
                    address: 0x20_0000,
                    nbytes: 24 * 8,
                    dtype: Dtype::Int64,
                    shape: vec![24],
                    strides: vec![1],
                },
                BufferDescriptor {
                    name: TABLE_BUFFER.into(),
                    address: 0x40_0000,
                    nbytes: 128 * 16 * 2,
                    dtype: Dtype::Bfloat16,
                    shape: vec![128, 16],
                    strides: vec![16, 1],
                },
                BufferDescriptor {
                    name: STAGE_BUFFER.into(),
                    address: 0x80_0000,
                    nbytes: 8 * 16 * 2,
                    dtype: Dtype::Bfloat16,
                    shape: vec![8, 16],
                    strides: vec![16, 1],
                },
                BufferDescriptor {
                    name: CONSUMED_BUFFER.into(),
                    address: con_addr,
                    nbytes: 8,
                    dtype: Dtype::Int64,
                    shape: vec![1],
                    strides: vec![1],
                },
            ],
            graphs: vec![GraphDescriptor {
                confidence_width: 0,
                draft_tokens: 0,
                name: "prefill24".into(),
                kind: GraphKind::Prefill,
                sampling_mode: SamplingMode::General,
                handle: 1,
                batch_capacity: 1,
                token_capacity: 24,
                packed_token_capacity: 0,
                prefill_capacity: 0,
                estimated_duration_ns: 0,
                input_bindings: vec![
                    InputBinding {
                        buffer_name: "frame_index".into(),
                        host_offset: 0,
                        nbytes: 4,
                    },
                    InputBinding {
                        buffer_name: "submission_sequence".into(),
                        host_offset: 8,
                        nbytes: 8,
                    },
                    InputBinding {
                        buffer_name: "token_ids".into(),
                        host_offset: 16,
                        nbytes: 24 * 8,
                    },
                ],
                tuned_bindings: vec![],
            }],
            peer_copy_graphs: vec![],
            lazy_graphs: vec![],
            tuning_graphs: vec![],
            persistent_workers: vec![],
        };

        let mut layouts = vec![GraphLayout::None; manifest.graphs.len()];
        layouts[0] = GraphLayout::ShardedHalfPair {
            token_capacity: 24,
            shard_rows: 4,
        };
        let binding = Binding {
            rank: 1,
            world: 3,
            ready_event: 0xdead_beef,
            layouts: layouts.clone(),
        };
        let geom = validate_manifest_binding(&manifest, &binding).unwrap();
        assert_eq!(geom.table_rows, 128);
        assert_eq!(geom.max_stage_rows, 8);
        assert_eq!(geom.hidden_size, 16);
        assert_eq!(geom.row_bytes, 32);
        assert_eq!(geom.consumed_address, Some(con_addr));

        // Reject out-of-bounds rank.
        let mut bad_rank = binding.clone();
        bad_rank.rank = 3;
        assert!(validate_manifest_binding(&manifest, &bad_rank).is_err());

        // Reject zero ready_event.
        let mut bad_evt = binding.clone();
        bad_evt.ready_event = 0;
        assert!(validate_manifest_binding(&manifest, &bad_evt).is_err());

        // Reject stage width mismatch.
        let mut bad_manifest = manifest.clone();
        bad_manifest
            .buffers
            .iter_mut()
            .find(|b| b.name == STAGE_BUFFER)
            .unwrap()
            .shape = vec![8, 32];
        assert!(validate_manifest_binding(&bad_manifest, &binding).is_err());

        // Reject stage capacity too small.
        let mut bad_cap = binding.clone();
        bad_cap.layouts[0] = GraphLayout::Full { rows: 24 };
        assert!(validate_manifest_binding(&manifest, &bad_cap).is_err());
    }

    #[test]
    fn split_two_span_h2d_and_deferred_release_pipeline_is_race_free() {
        // 1. Verify manifest auto-discovery accepts two split contiguous Node::Copy spans
        //    (Half A + Half B across separate streams in arbitrary graph node order) and
        //    deduces DS41 TP3 `ShardedHalfPair { token_capacity: 18432, shard_rows: 3072 }`.
        let row_bytes = 5120 * 2;
        let shard_rows = 3072usize;
        let half_bytes = shard_rows * row_bytes; // 30 MiB per half, 60 MiB total
        for spans in [
            [(0usize, half_bytes), (half_bytes, half_bytes)],
            [(half_bytes, half_bytes), (0usize, half_bytes)],
        ] {
            let total = validate_graph_copy_spans(true, &spans).unwrap();
            assert_eq!(total, 2 * half_bytes);
            assert_eq!(
                resolve_graph_layout(total, row_bytes, 6144, 18432, 3).unwrap(),
                GraphLayout::ShardedHalfPair {
                    token_capacity: 18432,
                    shard_rows: 3072,
                }
            );
        }
        // Only Half A copied without Half B mismatches ShardedHalfPair / Full and is rejected.
        let only_half_a = validate_graph_copy_spans(true, &[(0, half_bytes)]).unwrap();
        assert!(resolve_graph_layout(only_half_a, row_bytes, 6144, 18432, 3).is_err());

        // 2. Simulate 2-deep pipelining with split Half-A H2D -> L0/L1 work -> Half-B H2D
        //    -> L2 work -> deferred `signal_host_embed_consumed`.
        let test_row_bytes = 64usize;
        let table_rows = 64usize;
        let half_rows = 8usize;
        let rows_per_chunk = 2 * half_rows;
        let mut table = vec![0u8; table_rows * test_row_bytes];
        for r in 0..table_rows {
            table[r * test_row_bytes..(r + 1) * test_row_bytes].fill((r + 1) as u8);
        }
        let mut stage = vec![0u8; rows_per_chunk * test_row_bytes];
        let consumed = AtomicI64::new(0);
        let ready = [AtomicU32::new(0), AtomicU32::new(0)];
        let errors: Arc<[Mutex<Option<Error>>; STAGING_FRAMES]> =
            Arc::new(std::array::from_fn(|_| Mutex::new(None)));
        let cancelled = Arc::new(AtomicBool::new(false));
        let (tx, rx) = mpsc::sync_channel::<GatherJob>(STAGING_FRAMES);

        let table_ptr = table.as_ptr() as usize;
        let stage_ptr = stage.as_mut_ptr() as usize;
        let stage_len = stage.len();
        let consumed_ptr = &consumed as *const AtomicI64 as usize;
        let ready_ptrs = [
            ReadySlotPtrs {
                ready_ptr: &ready[0] as *const AtomicU32 as usize,
            },
            ReadySlotPtrs {
                ready_ptr: &ready[1] as *const AtomicU32 as usize,
            },
        ];

        let worker_errors = errors.clone();
        let worker_cancelled = cancelled.clone();
        let handle = thread::spawn(move || {
            run_worker_loop(
                table_ptr,
                table_rows * test_row_bytes,
                stage_ptr,
                stage_len,
                test_row_bytes,
                ReleaseWait::InGraphConsumed { ptr: consumed_ptr },
                0,
                ready_ptrs,
                worker_errors,
                WideGatherPool::new(0, 2),
                rx,
                worker_cancelled,
            );
        });

        let mut states = [SlotState::default(); STAGING_FRAMES];
        let mut prev_seq = 0u64;
        let mut in_flight: Vec<(u64, usize, u32, Vec<i64>)> = Vec::new();
        let total_chunks = 16u64;

        for seq in 1..=total_chunks {
            let ids: Vec<i64> = (0..rows_per_chunk)
                .map(|r| ((seq as usize * 11 + r) % table_rows) as i64)
                .collect();
            let frame = seq as usize % STAGING_FRAMES;
            let generation = states[frame].prepare(seq).unwrap();
            tx.send(GatherJob {
                frame,
                generation,
                sequence: seq,
                prev_sequence: prev_seq,
                ids: ids.clone(),
            })
            .unwrap();
            prev_seq = seq;
            in_flight.push((seq, frame, generation, ids));

            if in_flight.len() == STAGING_FRAMES || seq == total_chunks {
                while !in_flight.is_empty()
                    && (in_flight.len() == STAGING_FRAMES || seq == total_chunks)
                {
                    let (cur_seq, cur_frame, cur_gen, cur_ids) = in_flight.remove(0);
                    while (ready[cur_frame]
                        .load(Ordering::Acquire)
                        .wrapping_sub(cur_gen) as i32)
                        < 0
                    {
                        thread::yield_now();
                    }
                    let snapshot =
                        unsafe { std::slice::from_raw_parts(stage_ptr as *const u8, stage_len) };
                    // Phase 1: Copy Half A (`0..half_rows`).
                    for r in 0..half_rows {
                        let expected_byte = (cur_ids[r] + 1) as u8;
                        assert!(
                            snapshot[r * test_row_bytes..(r + 1) * test_row_bytes]
                                .iter()
                                .all(|&b| b == expected_byte),
                            "Half A race at seq {cur_seq} row {r}"
                        );
                    }
                    // Simulate L0/L1 work before Half B H2D starts (next chunk is already queued!).
                    thread::sleep(Duration::from_micros(200));
                    // Phase 2: Copy Half B (`half_rows..2*half_rows`) — must remain intact!
                    for r in half_rows..rows_per_chunk {
                        let expected_byte = (cur_ids[r] + 1) as u8;
                        assert!(
                            snapshot[r * test_row_bytes..(r + 1) * test_row_bytes]
                                .iter()
                                .all(|&b| b == expected_byte),
                            "Half B race at seq {cur_seq} row {r}"
                        );
                    }
                    // Simulate L2 work before deferred `signal_host_embed_consumed`.
                    thread::sleep(Duration::from_micros(200));
                    consumed.store(cur_seq as i64, Ordering::Release);
                    states[cur_frame].finish(cur_seq).unwrap();
                }
            }
        }
        drop(tx);
        handle.join().unwrap();
        for slot in errors.iter() {
            assert!(slot.lock().unwrap().is_none());
        }
    }

    #[test]
    fn wake_delay_us_env_parsing_and_post_release_delay_behavior() {
        assert_eq!(parse_wake_delay_us(None), 0);
        assert_eq!(parse_wake_delay_us(Some("")), 0);
        assert_eq!(parse_wake_delay_us(Some("0")), 0);
        assert_eq!(parse_wake_delay_us(Some(" 2500 ")), 2500);
        assert_eq!(parse_wake_delay_us(Some("999999999")), MAX_WAKE_DELAY_US);
        assert_eq!(parse_wake_delay_us(Some("-5")), 0);
        assert_eq!(parse_wake_delay_us(Some("invalid")), 0);

        // `sleep_cancellable` aborts promptly when cancelled.
        let cancel_flag = AtomicBool::new(true);
        let t0 = std::time::Instant::now();
        assert!(sleep_cancellable(Duration::from_millis(200), &cancel_flag).is_err());
        assert!(t0.elapsed() < Duration::from_millis(20));

        // Worker applies `wake_delay_us` only after `prev_sequence > 0`, never on cold Chunk 1.
        let table = vec![5u8; 32];
        let mut stage = vec![0u8; 32];
        let consumed = AtomicI64::new(0);
        let ready = [AtomicU32::new(0), AtomicU32::new(0)];
        let errors: Arc<[Mutex<Option<Error>>; STAGING_FRAMES]> =
            Arc::new(std::array::from_fn(|_| Mutex::new(None)));
        let cancelled = Arc::new(AtomicBool::new(false));
        let (tx, rx) = mpsc::sync_channel::<GatherJob>(STAGING_FRAMES);

        let table_ptr = table.as_ptr() as usize;
        let stage_ptr = stage.as_mut_ptr() as usize;
        let consumed_ptr = &consumed as *const AtomicI64 as usize;
        let ready_ptrs = [
            ReadySlotPtrs {
                ready_ptr: &ready[0] as *const AtomicU32 as usize,
            },
            ReadySlotPtrs {
                ready_ptr: &ready[1] as *const AtomicU32 as usize,
            },
        ];

        let worker_errors = errors.clone();
        let worker_cancelled = cancelled.clone();
        let handle = thread::spawn(move || {
            run_worker_loop(
                table_ptr,
                32,
                stage_ptr,
                32,
                16,
                ReleaseWait::InGraphConsumed { ptr: consumed_ptr },
                10_000, // 10 ms escape-hatch delay
                ready_ptrs,
                worker_errors,
                WideGatherPool::new(0, 1),
                rx,
                worker_cancelled,
            );
        });

        // Chunk 1 (`prev_sequence == 0`) must NOT wait 10 ms.
        let c1_start = std::time::Instant::now();
        tx.send(GatherJob {
            frame: 1,
            generation: 1,
            sequence: 1,
            prev_sequence: 0,
            ids: vec![0, 1],
        })
        .unwrap();
        while ready[1].load(Ordering::Acquire) < 1 {
            thread::yield_now();
        }
        assert!(c1_start.elapsed() < Duration::from_millis(8));

        // Chunk 2 (`prev_sequence == 1`) waits for `consumed = 1` + 10 ms delay.
        tx.send(GatherJob {
            frame: 0,
            generation: 1,
            sequence: 2,
            prev_sequence: 1,
            ids: vec![0, 1],
        })
        .unwrap();
        let c2_release = std::time::Instant::now();
        consumed.store(1, Ordering::Release);
        while ready[0].load(Ordering::Acquire) < 1 {
            thread::yield_now();
        }
        assert!(
            c2_release.elapsed() >= Duration::from_millis(8),
            "expected >= 8ms delay after consumed release, got {:?}",
            c2_release.elapsed()
        );

        drop(tx);
        handle.join().unwrap();
        for slot in errors.iter() {
            assert!(slot.lock().unwrap().is_none());
        }
    }

    #[test]
    fn asym_sharded_half_pair_rank1_does_not_misclassify_uniform_and_rejects_bad_peers() {
        let row_bytes = 5120 * 2;
        // Wave 31 FC-H4: DS41 TP3 asymmetric split 13, 12, 11 for half=36 (token_capacity=72).
        // Rank 1 has 12 rows/half (24 total = 72/3), matching the uniform divisor, so it MUST
        // check all peers first and resolve to AsymShardedHalfPair with shard_offset=13 (NOT 12).
        let peers = [26 * row_bytes, 24 * row_bytes, 22 * row_bytes];
        let r0 = resolve_graph_layout_with_peers(peers[0], row_bytes, 64, 72, 0, 3, Some(&peers))
            .unwrap();
        let r1 = resolve_graph_layout_with_peers(peers[1], row_bytes, 64, 72, 1, 3, Some(&peers))
            .unwrap();
        let r2 = resolve_graph_layout_with_peers(peers[2], row_bytes, 64, 72, 2, 3, Some(&peers))
            .unwrap();
        assert_eq!(
            r0,
            GraphLayout::AsymShardedHalfPair {
                token_capacity: 72,
                shard_offset: 0,
                shard_rows: 13,
            }
        );
        assert_eq!(
            r1,
            GraphLayout::AsymShardedHalfPair {
                token_capacity: 72,
                shard_offset: 13,
                shard_rows: 12,
            }
        );
        assert_eq!(
            r2,
            GraphLayout::AsymShardedHalfPair {
                token_capacity: 72,
                shard_offset: 25,
                shard_rows: 11,
            }
        );

        // Uniform peers (12, 12, 12) resolve to ShardedHalfPair.
        let uniform = [24 * row_bytes, 24 * row_bytes, 24 * row_bytes];
        assert_eq!(
            resolve_graph_layout_with_peers(uniform[1], row_bytes, 64, 72, 1, 3, Some(&uniform))
                .unwrap(),
            GraphLayout::ShardedHalfPair {
                token_capacity: 72,
                shard_rows: 12,
            }
        );

        // Zero on one peer while others are nonzero MUST be rejected.
        let zero_mismatch = [0, 24 * row_bytes, 24 * row_bytes];
        assert!(resolve_graph_layout_with_peers(
            0,
            row_bytes,
            64,
            72,
            0,
            3,
            Some(&zero_mismatch)
        )
        .is_err());

        // Peer shards not summing to half=36 MUST be rejected.
        let bad_sum = [26 * row_bytes, 24 * row_bytes, 20 * row_bytes];
        assert!(resolve_graph_layout_with_peers(
            bad_sum[0],
            row_bytes,
            64,
            72,
            0,
            3,
            Some(&bad_sum)
        )
        .is_err());
    }

    #[test]
    fn wide_gather_pool_assigns_dense_worker_chunk_indices() {
        // Wave 31 FC-C3: With 4 total threads (main chunk 0 + 3 helper workers 1..=3),
        // every chunk across an uneven large payload must be populated with zero gaps.
        let row_bytes = 5120 * 2;
        let table_rows = 96usize;
        let mut table = vec![0u8; table_rows * row_bytes];
        for r in 0..table_rows {
            for b in 0..row_bytes {
                table[r * row_bytes + b] = ((r * 31 + b * 11 + 3) & 0xFF) as u8;
            }
        }
        // 601 rows (~6 MiB) is not divisible by 4, exercising uneven chunk boundaries.
        let ids: Vec<i64> = (0..601).map(|i| (i * 19 % table_rows) as i64).collect();
        let mut expected = vec![0u8; ids.len() * row_bytes];
        copy_wide_rows(&table, row_bytes, &ids, &mut expected);

        let pool = WideGatherPool::new(1, 4);
        assert_eq!(pool.workers.len(), 3);
        let mut actual = vec![0xEEu8; ids.len() * row_bytes];
        pool.gather(&table, row_bytes, &ids, &mut actual);
        assert_eq!(actual, expected);
    }

    #[test]
    fn input_mirror_apply_and_live_guards_bounds_overflow_and_alignment() {
        // Wave 31 FC-H3: Out-of-bounds base, misaligned offsets, and usize overflow must not panic.
        let manifest = ExecutionManifest {
            engram: None,
            host_embed: None,
            collectives: None,
            async_transfers: None,
            cache: None,
            offload: None,
            abi_version: crate::execution::ABI_VERSION,
            completion_token_capacity: 4,
            context: 1,
            device: 0,
            max_active: 2,
            input_frame_bytes: 64,
            async_transfer_channels: 0,
            queued_upload_module: None,
            buffers: vec![
                BufferDescriptor {
                    name: "token_ids".into(),
                    address: 0x1000,
                    nbytes: 4 * 8,
                    dtype: Dtype::Int64,
                    shape: vec![4],
                    strides: vec![1],
                },
                BufferDescriptor {
                    name: "query_lengths".into(),
                    address: 0x2000,
                    nbytes: 2 * 4,
                    dtype: Dtype::Int32,
                    shape: vec![2],
                    strides: vec![1],
                },
            ],
            graphs: vec![GraphDescriptor {
                confidence_width: 0,
                draft_tokens: 0,
                name: "prefill4".into(),
                kind: GraphKind::Prefill,
                sampling_mode: SamplingMode::General,
                handle: 1,
                batch_capacity: 1,
                token_capacity: 4,
                packed_token_capacity: 0,
                prefill_capacity: 0,
                estimated_duration_ns: 0,
                input_bindings: vec![],
                tuned_bindings: vec![],
            }],
            tuning_graphs: vec![],
            peer_copy_graphs: vec![],
            lazy_graphs: vec![],
            persistent_workers: vec![],
        };
        let mut mirror = InputMirror::from_manifest(&manifest);
        let tok_bytes = 42i64.to_le_bytes();
        let ql_bytes = 3i32.to_le_bytes();
        // Misaligned offset (3), out-of-bounds offset (64), and near-MAX overflow offset.
        let uploads = [
            Upload {
                buffer: "token_ids",
                offset: 3,
                bytes: &tok_bytes,
            },
            Upload {
                buffer: "token_ids",
                offset: 64,
                bytes: &tok_bytes,
            },
            Upload {
                buffer: "token_ids",
                offset: usize::MAX - 7,
                bytes: &tok_bytes,
            },
            Upload {
                buffer: "query_lengths",
                offset: 2,
                bytes: &ql_bytes,
            },
            Upload {
                buffer: "query_lengths",
                offset: 100,
                bytes: &ql_bytes,
            },
        ];
        let live = mirror.apply_and_live(&manifest.graphs[0], &uploads);
        assert_eq!(live, 0);
        assert_eq!(mirror.token_ids, vec![0, 0, 0, 0]);
        assert_eq!(mirror.query_lengths, vec![0, 0]);

        // Valid upload still works cleanly afterward.
        let valid = [Upload {
            buffer: "token_ids",
            offset: 8,
            bytes: &tok_bytes,
        }];
        let live = mirror.apply_and_live(&manifest.graphs[0], &valid);
        assert_eq!(live, 2);
        assert_eq!(mirror.token_ids, vec![0, 42, 0, 0]);
    }

    #[test]
    fn cancellation_during_release_wait_does_not_zero_live_stage_buffer() {
        // Wave 31 FC-C2: When `wait_consumed_i64` exits due to cancellation, the GPU may still
        // be reading `stage`, so the worker must NOT overwrite `stage` with zeros.
        let table = vec![7u8; 32];
        let mut stage = vec![0xAAu8; 32];
        let consumed = AtomicI64::new(0);
        let ready = [AtomicU32::new(0), AtomicU32::new(0)];
        let errors: Arc<[Mutex<Option<Error>>; STAGING_FRAMES]> =
            Arc::new(std::array::from_fn(|_| Mutex::new(None)));
        let cancelled = Arc::new(AtomicBool::new(false));
        let (tx, rx) = mpsc::sync_channel::<GatherJob>(STAGING_FRAMES);

        let table_ptr = table.as_ptr() as usize;
        let stage_ptr = stage.as_mut_ptr() as usize;
        let consumed_ptr = &consumed as *const AtomicI64 as usize;
        let ready_ptrs = [
            ReadySlotPtrs {
                ready_ptr: &ready[0] as *const AtomicU32 as usize,
            },
            ReadySlotPtrs {
                ready_ptr: &ready[1] as *const AtomicU32 as usize,
            },
        ];

        let worker_errors = errors.clone();
        let worker_cancelled = cancelled.clone();
        let handle = thread::spawn(move || {
            run_worker_loop(
                table_ptr,
                32,
                stage_ptr,
                32,
                16,
                ReleaseWait::InGraphConsumed { ptr: consumed_ptr },
                0,
                ready_ptrs,
                worker_errors,
                WideGatherPool::new(0, 1),
                rx,
                worker_cancelled,
            );
        });

        // Job waits for `consumed >= 1` which will never arrive; cancel instead.
        tx.send(GatherJob {
            frame: 0,
            generation: 1,
            sequence: 2,
            prev_sequence: 1,
            ids: vec![0, 1],
        })
        .unwrap();
        thread::sleep(Duration::from_millis(5));
        cancelled.store(true, Ordering::Release);
        drop(tx);
        handle.join().unwrap();

        assert!(
            stage.iter().all(|&b| b == 0xAA),
            "cancelled worker must not zero stage buffer while GPU may still read it"
        );
        assert_eq!(ready[0].load(Ordering::Acquire), 1);
        assert!(errors[0].lock().unwrap().is_some());
    }

    #[test]
    fn packed_prefill_uses_effective_token_capacity_for_layout_validation_and_live_sum() {
        use crate::execution::{
            ABI_VERSION, BufferDescriptor, GraphKind, InputBinding, SamplingMode,
        };

        // Contract 3 packed TerminalPrefill: B=8, W_req=128, P=1024.
        let packed_graph = GraphDescriptor {
            name: "terminal-prefill-b8-w128-p1024".into(),
            kind: GraphKind::TerminalPrefill,
            sampling_mode: SamplingMode::General,
            handle: 1,
            batch_capacity: 8,
            token_capacity: 128,
            prefill_capacity: 0,
            packed_token_capacity: 1024,
            draft_tokens: 0,
            confidence_width: 0,
            estimated_duration_ns: 0,
            input_bindings: vec![
                InputBinding {
                    buffer_name: "token_ids".into(),
                    host_offset: 0,
                    nbytes: 1024 * 8,
                },
                InputBinding {
                    buffer_name: "query_lengths".into(),
                    host_offset: 1024 * 8,
                    nbytes: 8 * 4,
                },
                InputBinding {
                    buffer_name: "live_rows".into(),
                    host_offset: 1024 * 8 + 32,
                    nbytes: 4,
                },
            ],
            tuned_bindings: vec![],
        };
        assert_eq!(effective_token_capacity(&packed_graph), 1024);

        let row_bytes = 16usize;
        // Full layout accepts P=1024 rows (not W_req=128).
        let full = resolve_graph_layout_with_peers(
            1024 * row_bytes,
            row_bytes,
            1024,
            effective_token_capacity(&packed_graph),
            0,
            1,
            None,
        )
        .unwrap();
        assert_eq!(full, GraphLayout::Full { rows: 1024 });

        // Asymmetric TP3 half-pair split for P=1024 (half=512 -> 171 + 171 + 170).
        let tp3_peers = [171 * 2 * row_bytes, 171 * 2 * row_bytes, 170 * 2 * row_bytes];
        let asym_r2 = resolve_graph_layout_with_peers(
            tp3_peers[2],
            row_bytes,
            1024,
            effective_token_capacity(&packed_graph),
            2,
            3,
            Some(&tp3_peers),
        )
        .unwrap();
        assert_eq!(
            asym_r2,
            GraphLayout::AsymShardedHalfPair {
                token_capacity: 1024,
                shard_rows: 170,
                shard_offset: 342,
            }
        );

        let manifest = ExecutionManifest {
            async_transfers: None,
            async_transfer_channels: 0,
            queued_upload_module: None,
            abi_version: ABI_VERSION,
            context: 1,
            device: 0,
            max_active: 8,
            completion_token_capacity: 1,
            input_frame_bytes: 1024 * 8 + 64,
            buffers: vec![
                BufferDescriptor {
                    name: TABLE_BUFFER.into(),
                    address: 0x1000,
                    nbytes: 2048 * row_bytes,
                    dtype: Dtype::Bfloat16,
                    shape: vec![2048, row_bytes / 2],
                    strides: vec![row_bytes / 2, 1],
                },
                BufferDescriptor {
                    name: STAGE_BUFFER.into(),
                    address: 0x2000_0000,
                    nbytes: 1024 * row_bytes,
                    dtype: Dtype::Bfloat16,
                    shape: vec![1024, row_bytes / 2],
                    strides: vec![row_bytes / 2, 1],
                },
                BufferDescriptor {
                    name: "token_ids".into(),
                    address: 0x3000_0000,
                    nbytes: 1024 * 8,
                    dtype: Dtype::Int64,
                    shape: vec![1024],
                    strides: vec![1],
                },
                BufferDescriptor {
                    name: "query_lengths".into(),
                    address: 0x3000_4000,
                    nbytes: 8 * 4,
                    dtype: Dtype::Int32,
                    shape: vec![8],
                    strides: vec![1],
                },
                BufferDescriptor {
                    name: "live_rows".into(),
                    address: 0x3000_5000,
                    nbytes: 4,
                    dtype: Dtype::Int32,
                    shape: vec![1],
                    strides: vec![1],
                },
            ],
            graphs: vec![packed_graph.clone()],
            tuning_graphs: vec![],
            persistent_workers: vec![],
            peer_copy_graphs: vec![],
            lazy_graphs: vec![],
            cache: None,
            collectives: None,
            engram: None,
            host_embed: None,
            offload: None,
        };
        let binding = Binding {
            rank: 0,
            world: 1,
            ready_event: 42,
            layouts: vec![full],
        };
        validate_manifest_binding(&manifest, &binding).unwrap();

        // Wrong W_req=128 layout must be rejected for P=1024 packed graph.
        let bad_binding = Binding {
            rank: 0,
            world: 1,
            ready_event: 42,
            layouts: vec![GraphLayout::Full { rows: 128 }],
        };
        assert!(validate_manifest_binding(&manifest, &bad_binding).is_err());

        // InputMirror::apply_and_live with 8 lanes summing to 800 (> W_req=128) must NOT truncate.
        let mut mirror = InputMirror::from_manifest(&manifest);
        let lens: [i32; 8] = [128, 128, 100, 120, 64, 96, 80, 84];
        let mut ql_bytes = Vec::with_capacity(32);
        for l in lens {
            ql_bytes.extend_from_slice(&l.to_le_bytes());
        }
        let lr_bytes = 8i32.to_le_bytes();
        let mut tok_bytes = Vec::with_capacity(800 * 8);
        for t in 0i64..800 {
            tok_bytes.extend_from_slice(&(10 + t).to_le_bytes());
        }
        let uploads = [
            Upload {
                buffer: "token_ids",
                offset: 0,
                bytes: &tok_bytes,
            },
            Upload {
                buffer: "query_lengths",
                offset: 0,
                bytes: &ql_bytes,
            },
            Upload {
                buffer: "live_rows",
                offset: 0,
                bytes: &lr_bytes,
            },
        ];
        let live = mirror.apply_and_live(&packed_graph, &uploads);
        assert_eq!(live, 800, "packed prefill live token count must not truncate at W_req=128");

        let mut gathered = Vec::new();
        plan_gather_ids(full, 0, 2048, &mirror.token_ids, live, &mut gathered);
        assert_eq!(gathered.len(), 1024);
        assert_eq!(gathered[0], 10);
        assert_eq!(gathered[128], 138);
        assert_eq!(gathered[799], 809);
        assert_eq!(gathered[800], -1);

        // Excess sum (> P=1024) clamps at P=1024 (not W_req=128).
        let over_lens: [i32; 8] = [200; 8];
        let mut over_ql = Vec::with_capacity(32);
        for l in over_lens {
            over_ql.extend_from_slice(&l.to_le_bytes());
        }
        let over_uploads = [Upload {
            buffer: "query_lengths",
            offset: 0,
            bytes: &over_ql,
        }];
        assert_eq!(mirror.apply_and_live(&packed_graph, &over_uploads), 1024);
    }
}
