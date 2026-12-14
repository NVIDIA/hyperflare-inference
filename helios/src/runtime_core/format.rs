/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

use std::collections::{HashMap, HashSet};

use crate::{Error, ExecutionError, Result};

pub(super) fn invalid(message: impl Into<String>) -> Error {
    Error::execution(ExecutionError::Manifest, message)
}

/// Resolved external extent table for one `AsyncTransfer` channel in payload-format cores.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct ExternalExtentTable {
    pub channel: String,
    pub segments: Vec<String>,
    pub directory: String,
}

/// One scattered 2D or 3D slice extracted from each record of a `StridedInitializer`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct StridedField {
    pub allocation: String,
    pub destination_offset: usize,
    pub destination_stride: usize,
    pub source_offset: usize,
    pub nbytes: usize,
    /// Inner repeat count per record (`1` for a single contiguous run per record).
    pub inner_count: usize,
    /// Source byte stride between consecutive inner runs when `inner_count > 1` (`0` otherwise).
    pub inner_source_stride: usize,
    /// Destination byte stride between consecutive inner runs when `inner_count > 1` (`0` otherwise).
    pub inner_destination_stride: usize,
}

/// Fixed-stride source records scattered into destination allocations during payload load.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct StridedInitializer {
    pub resource: String,
    pub offset: u64,
    pub record_stride: usize,
    pub record_count: usize,
    pub fields: Vec<StridedField>,
    /// True when authenticated as a `Weights` or `TunedWeights` payload (pure numeric weight
    /// bytes by core-format contract, never pointer tables).
    pub is_weight_payload: bool,
}

#[derive(Debug)]
pub(super) struct Core {
    pub resources: HashMap<String, super::protobuf::wire::Span>,
    pub architecture: [i32; 2],
    pub allocations: Vec<Allocation>,
    pub modules: Vec<Module>,
    pub functions: Vec<Function>,
    pub graphs: Vec<Graph>,
    pub reservations: Vec<Reservation>,
    pub execution: Option<super::protobuf::wire::Execution>,
    pub context: Context,
    pub events: Vec<String>,
    pub external_extents: Vec<ExternalExtentTable>,
    pub strided_initializers: Vec<StridedInitializer>,
}

impl Core {
    /// Total bytes written into `allocation` by `strided_initializers`.
    pub(super) fn strided_destination_bytes(&self, allocation: &str) -> usize {
        let mut total = 0usize;
        for strided in &self.strided_initializers {
            for field in &strided.fields {
                if field.allocation == allocation {
                    let inner = field.inner_count.max(1);
                    total = total.saturating_add(
                        strided
                            .record_count
                            .saturating_mul(inner)
                            .saturating_mul(field.nbytes),
                    );
                }
            }
        }
        total
    }

    /// Total source bytes read from storage by `strided_initializers`.
    #[cfg(test)]
    pub(super) fn strided_read_bytes(&self) -> u64 {
        let mut total = 0u64;
        for strided in &self.strided_initializers {
            let bytes = (strided.record_count as u64).saturating_mul(strided.record_stride as u64);
            total = total.saturating_add(bytes);
        }
        total
    }

    /// Preliminary source-byte estimate for `strided_initializers` that populate allocations in
    /// `memory`, used to size I/O plans and detect non-empty tiers before chunk collection.
    ///
    /// Single-tier initializers count their full record span (`record_count * record_stride`);
    /// mixed-tier initializers count only the bytes of fields targeting `memory` so each tier's
    /// sizing estimate stays bounded to its own fields. Exact progress totals and summaries come
    /// from the planned chunks rather than this estimate.
    pub(super) fn strided_read_bytes_for(&self, memory: Memory) -> u64 {
        let mut total = 0u64;
        for strided in &self.strided_initializers {
            let mut matching_field_bytes = 0u64;
            let mut has_match = false;
            let mut has_other = false;
            for field in &strided.fields {
                match self
                    .allocations
                    .iter()
                    .find(|a| a.name == field.allocation)
                    .map(|a| a.memory)
                {
                    Some(m) if m == memory => {
                        has_match = true;
                        matching_field_bytes = matching_field_bytes.saturating_add(
                            (field.inner_count.max(1) as u64).saturating_mul(field.nbytes as u64),
                        );
                    }
                    Some(_) => has_other = true,
                    None => {}
                }
            }
            if !has_match {
                continue;
            }
            let bytes = if has_other {
                (strided.record_count as u64).saturating_mul(matching_field_bytes)
            } else {
                (strided.record_count as u64).saturating_mul(strided.record_stride as u64)
            };
            total = total.saturating_add(bytes);
        }
        total
    }
}

#[derive(Debug, Default)]
pub(super) struct Context {
    pub flags: u32,
    pub cache: i32,
    pub limits: Vec<[usize; 2]>,
}

#[derive(Debug)]
pub(super) struct Reservation {
    pub address: u64,
    pub nbytes: usize,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) enum Memory {
    #[default]
    Device,
    MappedHost,
    /// Another rank's device allocation, referenced at its recorded address.
    Peer,
}

/// One contiguous stored run of a payload-bound allocation: which payload resource supplies the
/// bytes and where they start inside it. The destination offset comes from the parallel entry in
/// `Allocation::data_spans`, so a single allocation may be assembled from several payloads.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Source {
    pub resource: String,
    pub offset: u64,
    pub nbytes: u64,
    /// True when authenticated as a `Weights` or `TunedWeights` payload (pure numeric weight
    /// bytes by core-format contract, never pointer tables).
    pub is_weight_payload: bool,
}

/// Where one authenticated payload lives in an opened container, as resolved by the core
/// reader. `token` identifies an open file handle the archive holds; `offset` is the byte offset of
/// the payload inside that container.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Placement {
    pub token: String,
    pub offset: u64,
    pub nbytes: u64,
}

pub(super) type Placements = std::collections::BTreeMap<Vec<u8>, Placement>;

#[derive(Debug)]
pub(super) struct Allocation {
    pub name: String,
    pub nbytes: usize,
    pub alignment: usize,
    pub file: Option<String>,
    pub data_spans: Vec<[usize; 2]>,
    /// Parallel to `data_spans` when nonempty. Empty keeps the legacy rule: the allocation's whole
    /// payload is its resource, consumed sequentially in span order.
    pub sources: Vec<Source>,
    pub relocations: Vec<Relocation>,
    pub address: Option<u64>,
    pub memory: Memory,
    pub sizing: Option<super::protobuf::wire::Sizing>,
    pub disposable_scratch: bool,
}

impl Allocation {
    pub fn extent(&self) -> usize {
        self.sizing.as_ref().map_or(self.nbytes, |s| {
            (s.unit_bytes as usize * s.maximum as usize).div_ceil(self.alignment) * self.alignment
        })
    }

    pub fn spans(&self) -> impl Iterator<Item = [usize; 2]> + '_ {
        self.data_spans.iter().copied()
    }

    pub fn stored_bytes(&self) -> usize {
        self.spans().map(|span| span[1]).sum()
    }
    /// True when every span names its own payload resource.
    pub fn is_payload_bound(&self) -> bool {
        !self.sources.is_empty()
    }
}

#[derive(Clone, Debug)]
pub(super) struct Module {
    pub name: String,
    pub file: String,
    pub globals: Vec<Global>,
}

#[derive(Clone, Debug)]
pub(super) struct Global {
    pub symbol: String,
    pub file: String,
    pub nbytes: usize,
    pub relocations: Vec<Relocation>,
}

#[derive(Clone, Debug)]
pub(super) struct Function {
    pub id: usize,
    pub module: String,
    pub symbol: String,
    pub parameter_sizes: Vec<usize>,
    pub attributes: Vec<[i32; 2]>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Reference {
    pub allocation: String,
    pub offset: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum RelocationKind {
    Pointer,
    TensorMap,
}

#[derive(Clone, Debug)]
pub(super) struct Relocation {
    pub offset: usize,
    pub target: Reference,
    pub kind: RelocationKind,
}

impl Relocation {
    pub fn width(&self) -> usize {
        match self.kind {
            RelocationKind::Pointer => 8,
            RelocationKind::TensorMap => 128,
        }
    }
}

#[derive(Debug)]
pub(super) struct Blob {
    pub data: Vec<u8>,
    pub relocations: Vec<Relocation>,
}

#[derive(Debug)]
pub(super) struct Attribute {
    pub id: i32,
    pub value: Blob,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) enum CooperativeGridPolicy {
    #[default]
    Unspecified,
    ClampLargestAxis,
    Fixed,
}

/// `CU_STREAM_MEM_OP_WAIT_VALUE_32` (`cuda.h`).
pub const CU_STREAM_MEM_OP_WAIT_VALUE_32: u32 = 1;
/// `CU_STREAM_MEM_OP_WRITE_VALUE_32` (`cuda.h`).
pub const CU_STREAM_MEM_OP_WRITE_VALUE_32: u32 = 2;
/// `CU_STREAM_MEM_OP_FLUSH_REMOTE_WRITES` (`cuda.h`).
pub const CU_STREAM_MEM_OP_FLUSH_REMOTE_WRITES: u32 = 3;
/// `CU_STREAM_MEM_OP_WAIT_VALUE_64` (`cuda.h`).
pub const CU_STREAM_MEM_OP_WAIT_VALUE_64: u32 = 4;
/// `CU_STREAM_MEM_OP_WRITE_VALUE_64` (`cuda.h`).
pub const CU_STREAM_MEM_OP_WRITE_VALUE_64: u32 = 5;
/// `CU_STREAM_MEM_OP_BARRIER` (`cuda.h`).
pub const CU_STREAM_MEM_OP_BARRIER: u32 = 6;
/// `CU_STREAM_WAIT_VALUE_FLUSH` (`cuda.h`): flush outstanding remote writes after wait.
pub const CU_STREAM_WAIT_VALUE_FLUSH: u32 = 1 << 30;

/// Validated representation of a CUDA `CUstreamBatchMemOpParams` entry,
/// parameterized by address type (`Reference` in Helios, `u64` during
/// Heliopause recording, `&wire::Reference` during reachability).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ValidatedBatchMemOp<A> {
    Wait32 {
        address: A,
        value: u32,
        flags: u32,
    },
    Write32 {
        address: A,
        value: u32,
        flags: u32,
    },
    FlushRemoteWrites {
        flags: u32,
    },
    Wait64 {
        address: A,
        value: u64,
        flags: u32,
    },
    Write64 {
        address: A,
        value: u64,
        flags: u32,
    },
    Barrier {
        flags: u32,
    },
}

impl<A> ValidatedBatchMemOp<A> {
    pub fn address(&self) -> Option<&A> {
        match self {
            Self::Wait32 { address, .. }
            | Self::Write32 { address, .. }
            | Self::Wait64 { address, .. }
            | Self::Write64 { address, .. } => Some(address),
            Self::FlushRemoteWrites { .. } | Self::Barrier { .. } => None,
        }
    }

    pub fn access_width(&self) -> Option<usize> {
        match self {
            Self::Wait32 { .. } | Self::Write32 { .. } => Some(4),
            Self::Wait64 { .. } | Self::Write64 { .. } => Some(8),
            Self::FlushRemoteWrites { .. } | Self::Barrier { .. } => None,
        }
    }

    pub fn validate_flags(&self) -> Result<()> {
        match *self {
            Self::Wait32 { flags, .. } | Self::Wait64 { flags, .. } => {
                if (flags & !CU_STREAM_WAIT_VALUE_FLUSH) > 3 {
                    return Err(invalid(format!(
                        "unsupported wait batch mem op flags {flags:#x}"
                    )));
                }
            }
            Self::Write32 { flags, .. } | Self::Write64 { flags, .. } => {
                if flags > 1 {
                    return Err(invalid(format!(
                        "unsupported write batch mem op flags {flags:#x}"
                    )));
                }
            }
            Self::FlushRemoteWrites { flags } => {
                if flags != 0 {
                    return Err(invalid(format!(
                        "unsupported flush remote writes batch mem op flags {flags:#x}"
                    )));
                }
            }
            Self::Barrier { flags } => {
                if flags > 1 {
                    return Err(invalid(format!(
                        "unsupported barrier batch mem op flags {flags:#x}"
                    )));
                }
            }
        }
        Ok(())
    }
}

/// Validate node-level `BatchMemOp` invariants shared by export, reachability, and replay.
pub fn validate_batch_mem_op_header(op_count: usize, node_flags: u32) -> Result<()> {
    if node_flags != 0 {
        return Err(invalid(format!(
            "unsupported batch mem op node flags {node_flags}"
        )));
    }
    if op_count == 0 {
        return Err(invalid("batch mem op node has no operations"));
    }
    Ok(())
}

/// Validate target alignment shared by export (`aligned_reference`) and load (`validate_aligned_reference`).
pub fn validate_batch_mem_op_alignment(
    allocation: &str,
    alignment: u64,
    base_address: Option<u64>,
    offset: u64,
    width: u64,
) -> Result<()> {
    if alignment < width
        || offset % width != 0
        || base_address.is_some_and(|addr| addr % width != 0)
    {
        return Err(invalid(format!(
            "batch mem op target {allocation:?}+{offset} is not {width}-byte aligned"
        )));
    }
    Ok(())
}

/// Validate and classify a single `BatchMemOp` entry against the permanent wire contract.
pub fn validate_batch_mem_op_entry<A>(
    operation: u32,
    address: Option<A>,
    value: u64,
    flags: u32,
) -> Result<ValidatedBatchMemOp<A>> {
    let op = match operation {
        CU_STREAM_MEM_OP_WAIT_VALUE_32 => ValidatedBatchMemOp::Wait32 {
            address: address.ok_or_else(|| invalid("32-bit wait batch mem op lacks address"))?,
            value: u32::try_from(value)
                .map_err(|_| invalid("32-bit wait batch mem op value exceeds u32::MAX"))?,
            flags,
        },
        CU_STREAM_MEM_OP_WRITE_VALUE_32 => ValidatedBatchMemOp::Write32 {
            address: address.ok_or_else(|| invalid("32-bit write batch mem op lacks address"))?,
            value: u32::try_from(value)
                .map_err(|_| invalid("32-bit write batch mem op value exceeds u32::MAX"))?,
            flags,
        },
        CU_STREAM_MEM_OP_FLUSH_REMOTE_WRITES => {
            if address.is_some() || value != 0 {
                return Err(invalid(
                    "flush remote writes batch mem op must not carry an address or value",
                ));
            }
            ValidatedBatchMemOp::FlushRemoteWrites { flags }
        }
        CU_STREAM_MEM_OP_WAIT_VALUE_64 => ValidatedBatchMemOp::Wait64 {
            address: address.ok_or_else(|| invalid("64-bit wait batch mem op lacks address"))?,
            value,
            flags,
        },
        CU_STREAM_MEM_OP_WRITE_VALUE_64 => ValidatedBatchMemOp::Write64 {
            address: address.ok_or_else(|| invalid("64-bit write batch mem op lacks address"))?,
            value,
            flags,
        },
        CU_STREAM_MEM_OP_BARRIER => {
            if address.is_some() || value != 0 {
                return Err(invalid(
                    "barrier batch mem op must not carry an address or value",
                ));
            }
            ValidatedBatchMemOp::Barrier { flags }
        }
        other => {
            return Err(invalid(format!(
                "unsupported batch mem op operation {other}"
            )));
        }
    };
    op.validate_flags()?;
    Ok(op)
}

pub(super) type BatchMemOpKind = ValidatedBatchMemOp<Reference>;

#[derive(Debug)]
pub(super) enum Node {
    Kernel {
        function: usize,
        grid: [u32; 3],
        block: [u32; 3],
        shared: u32,
        arguments: Vec<Blob>,
        attributes: Vec<Attribute>,
        cooperative_grid_policy: CooperativeGridPolicy,
    },
    Memset {
        destination: Reference,
        pitch: usize,
        value: u32,
        element_size: u32,
        width: usize,
        height: usize,
    },
    Copy {
        source: Reference,
        destination: Reference,
        nbytes: usize,
    },
    Empty,
    EventWait {
        event: String,
    },
    BatchMemOp {
        ops: Vec<BatchMemOpKind>,
        flags: u32,
    },
}

#[derive(Clone, Copy, Debug)]
pub(super) struct Edge {
    pub source: usize,
    pub destination: usize,
    pub data: [u8; 8],
}

#[derive(Clone, Debug)]
pub(super) struct Graph {
    pub name: String,
    pub flags: u64,
    pub resource: String,
    pub node_count: usize,
    pub edge_count: usize,
    pub functions: Vec<usize>,
    pub min_compute_sms: u32,
    pub max_cluster_size: u32,
    /// Allocations reachable from this graph; empty on cores exported without reachability
    /// metadata, which load every allocation.
    pub allocations: Vec<String>,
}

/// `CU_LAUNCH_ATTRIBUTE_COOPERATIVE`: nonzero `u32` enables cooperative grid launch.
pub(super) const CU_LAUNCH_ATTRIBUTE_COOPERATIVE: i32 = 2;

/// `CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION`: 3D CTA cluster dimensions `(x, y, z)` in `u32` words.
pub const CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION: i32 = 4;

/// Decode raw `CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION` bytes into total CTAs per cluster.
///
/// Returns `Ok(0)` when all three dimensions are zero (unspecified cluster dimension), and an
/// error if fewer than 12 bytes are provided or the 3D product overflows `u32`.
pub fn kernel_cluster_size_from_bytes(bytes: &[u8]) -> Result<u32> {
    if bytes.len() < 12 {
        return Err(invalid("kernel cluster dimension attribute is truncated"));
    }
    let x = u32::from_ne_bytes(bytes[0..4].try_into().unwrap());
    let y = u32::from_ne_bytes(bytes[4..8].try_into().unwrap());
    let z = u32::from_ne_bytes(bytes[8..12].try_into().unwrap());
    if x == 0 && y == 0 && z == 0 {
        return Ok(0);
    }
    x.max(1)
        .checked_mul(y.max(1))
        .and_then(|xy| xy.checked_mul(z.max(1)))
        .ok_or_else(|| invalid("kernel cluster dimension overflows u32"))
}

/// Validate the eight annotation bytes of a dependency edge.
///
/// Shared by export (`check_edge_annotation`) and load (`Dependencies::add`) so
/// both accept the same six byte patterns already accepted by `Dependencies::add`:
/// source port `0..=2`, destination port `0`, dependency type `0..=1`, and five
/// reserved zero bytes (`[0; 5]`). All other byte combinations are rejected.
pub fn is_valid_edge_annotation(data: &[u8; 8]) -> bool {
    data[0] <= 2 && data[1] == 0 && data[2] <= 1 && data[3..].iter().all(|byte| *byte == 0)
}

pub(super) struct Dependencies {
    seen: HashSet<(usize, usize)>,
    indegree: Vec<usize>,
    successors: Vec<Vec<usize>>,
}
impl Dependencies {
    pub fn new(nodes: usize) -> Self {
        Self {
            seen: HashSet::new(),
            indegree: vec![0; nodes],
            successors: vec![vec![]; nodes],
        }
    }
    pub fn add(&mut self, edge: &Edge) -> Result<()> {
        if edge.source >= self.indegree.len()
            || edge.destination >= self.indegree.len()
            || !is_valid_edge_annotation(&edge.data)
            || !self.seen.insert((edge.source, edge.destination))
        {
            return Err(invalid("invalid graph dependency"));
        }
        self.indegree[edge.destination] += 1;
        self.successors[edge.source].push(edge.destination);
        Ok(())
    }
    pub fn finish(mut self) -> Result<()> {
        let mut ready: Vec<_> = self
            .indegree
            .iter()
            .enumerate()
            .filter_map(|(i, n)| (*n == 0).then_some(i))
            .collect();
        let mut visited = 0;
        while let Some(node) = ready.pop() {
            visited += 1;
            for &next in &self.successors[node] {
                self.indegree[next] -= 1;
                if self.indegree[next] == 0 {
                    ready.push(next);
                }
            }
        }
        if visited != self.indegree.len() {
            return Err(invalid("graph dependency cycle"));
        }
        Ok(())
    }
}

impl Core {
    pub fn validate(&self) -> Result<()> {
        if self.events.iter().any(String::is_empty)
            || self.events.iter().collect::<HashSet<_>>().len() != self.events.len()
        {
            return Err(invalid("external event names must be nonempty and unique"));
        }
        if self.allocations.is_empty() || self.graphs.is_empty() {
            return Err(invalid("unsupported or empty runtime core"));
        }
        if self.context.limits.iter().any(|limit| limit[0] > 6)
            || !(0..=3).contains(&self.context.cache)
        {
            return Err(invalid("unsupported CUDA context configuration"));
        }
        let mut allocations = HashMap::new();
        let mut addresses = Vec::new();
        let mut reservations = Vec::new();
        for r in &self.reservations {
            if r.address == 0 || r.nbytes == 0 || r.address.checked_add(r.nbytes as u64).is_none() {
                return Err(invalid("invalid device address reservation"));
            }
            reservations.push((r.address, r.address + r.nbytes as u64));
        }
        reservations.sort_unstable();
        if reservations.windows(2).any(|r| r[0].1 > r[1].0) {
            return Err(invalid("device address reservations overlap"));
        }
        for a in &self.allocations {
            if let Some(s) = &a.sizing {
                if a.nbytes != 0
                    || a.address.is_none()
                    || !matches!(a.memory, Memory::Device)
                    || a.file.is_some()
                    || !a.data_spans.is_empty()
                    || !a.relocations.is_empty()
                    || ![0, 1, 2].contains(&s.capacity)
                    || (s.pin_in_device && s.capacity != 1)
                    || s.unit_bytes == 0
                    || s.maximum == 0
                    || s.minimum > s.maximum
                    || s.maximum > i32::MAX as u64
                    || !a.alignment.is_power_of_two()
                    || s.unit_bytes
                        .checked_mul(s.maximum)
                        .and_then(|n| n.checked_add(a.alignment as u64 - 1))
                        .is_none_or(|n| n > usize::MAX as u64)
                {
                    return Err(invalid("invalid runtime-sized allocation"));
                }
            }
            let extent = a.extent();
            let mut end = 0;
            for [offset, size] in a.spans() {
                if size == 0
                    || offset < end
                    || offset.checked_add(size).is_none_or(|n| n > a.nbytes)
                {
                    return Err(invalid(
                        "allocation data spans must be ordered, disjoint, and in bounds",
                    ));
                }
                end = offset + size;
            }
            if a.is_payload_bound() {
                if a.file.is_some() || a.sources.len() != a.data_spans.len() {
                    return Err(invalid(
                        "payload-bound allocation must name one source per data span",
                    ));
                }
                for (source, span) in a.sources.iter().zip(&a.data_spans) {
                    if source.nbytes != span[1] as u64
                        || source.resource.is_empty()
                        || source
                            .offset
                            .checked_add(source.nbytes)
                            .is_none_or(|end| end > usize::MAX as u64)
                    {
                        return Err(invalid("allocation source does not match its data span"));
                    }
                }
                if a.stored_bytes() == 0 {
                    return Err(invalid("payload-bound allocation carries no stored bytes"));
                }
            } else if a.file.is_some() != (a.stored_bytes() > 0) {
                return Err(invalid("allocation payload file must match its data spans"));
            }
            if matches!(a.memory, Memory::Peer)
                && (a.address.is_none()
                    || a.file.is_some()
                    || a.is_payload_bound()
                    || !a.relocations.is_empty())
            {
                return Err(invalid(
                    "peer allocations require a recorded address and carry no payload",
                ));
            }
            if matches!(a.memory, Memory::MappedHost)
                && (a.nbytes % 4096 != 0 || a.address.is_none_or(|v| v % 4096 != 0))
            {
                return Err(invalid(
                    "mapped host allocations must cover complete host pages",
                ));
            }
            if a.name.is_empty()
                || extent == 0
                || !a.alignment.is_power_of_two()
                || a.nbytes.checked_add(a.alignment - 1).is_none()
                || allocations.insert(a.name.as_str(), extent).is_some()
            {
                return Err(invalid("invalid or duplicate runtime allocation"));
            }
            if let Some(address) = a.address {
                let end = address
                    .checked_add(extent as u64)
                    .ok_or_else(|| invalid("allocation address overflow"))?;
                if address == 0 || address % a.alignment as u64 != 0 {
                    return Err(invalid("invalid recorded allocation address"));
                }
                if matches!(a.memory, Memory::Device)
                    && !self
                        .reservations
                        .iter()
                        .any(|r| r.address <= address && end <= r.address + r.nbytes as u64)
                {
                    return Err(invalid(
                        "recorded device allocation lies outside its reservation",
                    ));
                }
                addresses.push((address, end));
            } else if matches!(a.memory, Memory::MappedHost) {
                return Err(invalid(
                    "mapped host allocation requires a recorded address",
                ));
            }
            // A tensor-map descriptor embeds a global address, so its 128 bytes must be stored
            // bytes rather than zero fill. The carrier is irrelevant: a legacy allocation file and
            // a payload-bound allocation both initialize through their data spans.
            let has_descriptor = a
                .relocations
                .iter()
                .any(|relocation| matches!(relocation.kind, RelocationKind::TensorMap));
            if has_descriptor {
                if a.file.is_none() && !a.is_payload_bound() {
                    return Err(invalid(
                        "tensor-map storage requires an initialized descriptor",
                    ));
                }
                if a.is_payload_bound() {
                    let mut spans: Vec<(usize, usize)> = a
                        .spans()
                        .map(|[offset, nbytes]| (offset, offset + nbytes))
                        .collect();
                    spans.sort_unstable();
                    let mut merged: Vec<(usize, usize)> = Vec::new();
                    for (start, end) in spans {
                        match merged.last_mut() {
                            Some(previous) if start <= previous.1 => {
                                previous.1 = previous.1.max(end)
                            }
                            _ => merged.push((start, end)),
                        }
                    }
                    for relocation in a
                        .relocations
                        .iter()
                        .filter(|relocation| matches!(relocation.kind, RelocationKind::TensorMap))
                    {
                        let end = relocation
                            .offset
                            .checked_add(128)
                            .ok_or_else(|| invalid("tensor-map relocation offset overflow"))?;
                        if !merged
                            .iter()
                            .any(|(start, stop)| *start <= relocation.offset && end <= *stop)
                        {
                            return Err(invalid(
                                "tensor-map descriptor bytes are not initialized by any source span",
                            ));
                        }
                    }
                }
            }
        }
        addresses.sort_unstable();
        if addresses.windows(2).any(|a| a[0].1 > a[1].0) {
            return Err(invalid("recorded allocation addresses overlap"));
        }
        for a in &self.allocations {
            self.validate_relocations(a.nbytes, &a.relocations)?;
        }
        if !self.strided_initializers.is_empty() {
            let mut plain_ranges: HashMap<&str, Vec<(u64, u64)>> = HashMap::new();
            let mut strided_ranges: HashMap<&str, Vec<crate::core::schema::StridedDestination>> =
                HashMap::new();
            for a in &self.allocations {
                if !a.data_spans.is_empty() {
                    let entry = plain_ranges.entry(a.name.as_str()).or_default();
                    for [offset, size] in a.spans() {
                        entry.push((offset as u64, (offset + size) as u64));
                    }
                }
            }
            for strided in &self.strided_initializers {
                if strided.resource.is_empty()
                    || strided.fields.is_empty()
                    || strided.fields.len() > crate::core::schema::MAX_STRIDED_FIELDS
                {
                    return Err(invalid("invalid strided initializer"));
                }
                let span = self
                    .resources
                    .get(&strided.resource)
                    .ok_or_else(|| invalid("strided initializer names an absent resource"))?;
                let slice_avail = span
                    .nbytes
                    .checked_sub(strided.offset)
                    .ok_or_else(|| invalid("strided initializer offset exceeds resource"))?;
                crate::core::schema::validate_strided_source(
                    strided.record_stride as u64,
                    strided.record_count as u64,
                    slice_avail,
                )
                .ok_or_else(|| invalid("strided initializer exceeds its source resource"))?;
                for field in &strided.fields {
                    let alloc = self
                        .allocations
                        .iter()
                        .find(|a| a.name == field.allocation)
                        .ok_or_else(|| invalid("strided initializer names an absent allocation"))?;
                    if alloc.sizing.is_some() || matches!(alloc.memory, Memory::Peer) {
                        return Err(invalid(
                            "strided initializer cannot target runtime-sized or peer allocations",
                        ));
                    }
                    let validated = crate::core::schema::validate_strided_field_3d(
                        strided.record_stride as u64,
                        strided.record_count as u64,
                        field.destination_offset as u64,
                        field.destination_stride as u64,
                        field.source_offset as u64,
                        field.nbytes as u64,
                        field.inner_count as u64,
                        field.inner_source_stride as u64,
                        field.inner_destination_stride as u64,
                        alloc.nbytes as u64,
                    )
                    .ok_or_else(|| invalid("invalid strided initializer field geometry"))?;
                    strided_ranges
                        .entry(field.allocation.as_str())
                        .or_default()
                        .push(crate::core::schema::StridedDestination {
                            destination_offset: field.destination_offset as u64,
                            outer_count: strided.record_count as u64,
                            outer_stride: field.destination_stride as u64,
                            inner_count: validated.inner_count,
                            inner_stride: validated.inner_destination_stride,
                            nbytes: field.nbytes as u64,
                        });
                }
            }
            for (name, strided) in &strided_ranges {
                let plain = plain_ranges.get(name).map_or(&[][..], Vec::as_slice);
                if !crate::core::schema::validate_allocation_disjointness(plain, strided) {
                    return Err(invalid("strided initializer destination ranges overlap"));
                }
            }
        }
        let mut modules = HashSet::new();
        for module in &self.modules {
            if module.name.is_empty() || !modules.insert(&module.name) {
                return Err(invalid("invalid or duplicate module name"));
            }
            let mut globals = HashSet::new();
            for global in &module.globals {
                if global.symbol.is_empty()
                    || global.symbol.contains('\0')
                    || global.nbytes == 0
                    || !globals.insert(&global.symbol)
                {
                    return Err(invalid("invalid or duplicate module global"));
                }
                self.validate_relocations(global.nbytes, &global.relocations)?;
            }
        }
        for function in &self.functions {
            if !modules.contains(&function.module)
                || function.symbol.is_empty()
                || function.symbol.contains('\0')
                || function.parameter_sizes.contains(&0)
                || function
                    .attributes
                    .iter()
                    .any(|a| ![8, 9, 14, 15].contains(&a[0]))
            {
                return Err(invalid("invalid runtime kernel definition"));
            }
        }
        let mut names = HashSet::new();
        for graph in &self.graphs {
            if graph.name.is_empty()
                || !names.insert(&graph.name)
                || graph.node_count == 0
                || graph.flags & !9 != 0
            {
                return Err(invalid("invalid or duplicate graph name"));
            }
            if graph.resource.is_empty()
                || graph
                    .functions
                    .iter()
                    .any(|id| !self.functions.iter().any(|f| f.id == *id))
            {
                return Err(invalid("invalid graph resource or function dependency"));
            }
        }
        if let Some(execution) = self.execution.as_ref() {
            super::protobuf::validate_persistent_workers(self, execution)?;
            super::protobuf::validate_async_transfers(self, execution)?;
            super::protobuf::validate_grammar_delivery(self, execution)?;
        } else if !self.external_extents.is_empty() {
            return Err(invalid(
                "external extent tables require an execution manifest",
            ));
        }
        self.validate_disposable_scratch()?;
        Ok(())
    }
    fn validate_disposable_scratch(&self) -> Result<()> {
        if !self.allocations.iter().any(|a| a.disposable_scratch) {
            return Ok(());
        }
        let disallowed = collect_disposable_scratch_disallowed_names(
            self.strided_initializers
                .iter()
                .flat_map(|s| &s.fields)
                .map(|f| f.allocation.as_str()),
            self.allocations
                .iter()
                .flat_map(|a| &a.relocations)
                .map(|r| r.target.allocation.as_str()),
            self.modules
                .iter()
                .flat_map(|m| &m.globals)
                .flat_map(|g| &g.relocations)
                .map(|r| r.target.allocation.as_str()),
            self.execution.as_ref(),
        );
        for a in &self.allocations {
            if !a.disposable_scratch {
                continue;
            }
            if !matches!(a.memory, Memory::Device)
                || a.address.is_none()
                || a.sizing.is_some()
                || a.nbytes % a.alignment != 0
                || !a.data_spans.is_empty()
                || a.file.is_some()
                || !a.sources.is_empty()
                || !a.relocations.is_empty()
                || disallowed.contains(a.name.as_str())
            {
                return Err(invalid("invalid disposable scratch allocation"));
            }
        }
        Ok(())
    }
    pub fn validate_reference(&self, r: &Reference, size: usize) -> Result<()> {
        if !self
            .allocations
            .iter()
            .find(|a| a.name == r.allocation)
            .is_some_and(|a| {
                r.offset
                    .checked_add(size)
                    .is_some_and(|end| end <= a.extent())
            })
        {
            return Err(invalid(format!(
                "reference exceeds allocation {:?}",
                r.allocation
            )));
        }
        Ok(())
    }
    fn validate_aligned_reference(&self, r: &Reference, width: usize) -> Result<()> {
        self.validate_reference(r, width)?;
        let alloc = self
            .allocations
            .iter()
            .find(|a| a.name == r.allocation)
            .unwrap();
        validate_batch_mem_op_alignment(
            &r.allocation,
            alloc.alignment as u64,
            alloc.address,
            r.offset as u64,
            width as u64,
        )
    }
    pub fn validate_relocations(&self, size: usize, values: &[Relocation]) -> Result<()> {
        let mut fields: Vec<_> = values.iter().collect();
        fields.sort_by_key(|r| r.offset);
        let mut end = 0;
        for r in fields {
            if r.offset < end || r.offset.checked_add(r.width()).is_none_or(|v| v > size) {
                return Err(invalid("invalid or overlapping relocation fields"));
            }
            self.validate_reference(&r.target, 1)?;
            // Reject explicit `RelocationKind::TensorMap` relocations targeting disposable
            // scratch (discovered kernels pass raw by-value CUtensorMap descriptors without
            // relocations, which are scanned as direct graph targets at export).
            if matches!(r.kind, RelocationKind::TensorMap)
                && self
                    .allocations
                    .iter()
                    .find(|a| a.name == r.target.allocation)
                    .is_some_and(|a| a.disposable_scratch)
            {
                return Err(invalid(
                    "tensor-map relocation cannot target a disposable scratch allocation",
                ));
            }
            end = r.offset + r.width();
        }
        Ok(())
    }
    pub fn validate_node(&self, node: &Node) -> Result<()> {
        match node {
            Node::Kernel {
                function,
                grid,
                block,
                arguments,
                attributes,
                cooperative_grid_policy,
                ..
            } => {
                let f = self
                    .functions
                    .iter()
                    .find(|f| f.id == *function)
                    .ok_or_else(|| invalid("unknown kernel"))?;
                if grid.contains(&0)
                    || block.contains(&0)
                    || arguments
                        .iter()
                        .map(|a| a.data.len())
                        .ne(f.parameter_sizes.iter().copied())
                {
                    return Err(invalid(
                        "kernel argument layout or launch dimensions are invalid",
                    ));
                }
                for a in arguments {
                    self.validate_relocations(a.data.len(), &a.relocations)?;
                }
                let mut ids = HashSet::new();
                let mut is_cooperative = false;
                for a in attributes {
                    if ![1, 2, 4, 5, 8, 9, 10, 11, 14].contains(&a.id)
                        || a.value.data.len() != 64
                        || !ids.insert(a.id)
                    {
                        return Err(invalid("unsupported or duplicate kernel-node attribute"));
                    }
                    self.validate_relocations(64, &a.value.relocations)?;
                    if a.id == CU_LAUNCH_ATTRIBUTE_COOPERATIVE
                        && u32::from_ne_bytes(a.value.data[0..4].try_into().unwrap()) != 0
                    {
                        is_cooperative = true;
                    }
                }
                if *cooperative_grid_policy != CooperativeGridPolicy::Unspecified
                    && !is_cooperative
                {
                    return Err(invalid(
                        "cooperative_grid_policy requires a cooperative kernel launch attribute",
                    ));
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
                let row = width
                    .checked_mul(*element_size as usize)
                    .ok_or_else(|| invalid("memset extent overflow"))?;
                if ![1, 2, 4].contains(element_size)
                    || row == 0
                    || *height == 0
                    || (*height > 1 && *pitch < row)
                {
                    return Err(invalid("invalid memset dimensions"));
                }
                let extent = (height - 1)
                    .checked_mul(*pitch)
                    .and_then(|v| v.checked_add(row))
                    .ok_or_else(|| invalid("memset extent overflow"))?;
                self.validate_reference(destination, extent)?;
            }
            Node::Copy {
                source,
                destination,
                nbytes,
            } => {
                if *nbytes == 0 {
                    return Err(invalid("empty graph copy"));
                }
                self.validate_reference(source, *nbytes)?;
                self.validate_reference(destination, *nbytes)?;
            }
            Node::Empty => {}
            Node::EventWait { event } => {
                if !self.events.contains(event) {
                    return Err(invalid("graph waits on an undeclared external event"));
                }
            }
            Node::BatchMemOp { ops, flags } => {
                validate_batch_mem_op_header(ops.len(), *flags)?;
                for op in ops {
                    op.validate_flags()?;
                    if let (Some(address), Some(width)) = (op.address(), op.access_width()) {
                        self.validate_aligned_reference(address, width)?;
                    }
                }
            }
        }
        Ok(())
    }
}

/// Visits allocation names referenced by `execution` that cannot be marked
/// `disposable_scratch` (`buffers`, `persistent_workers` `stop_flag`/`metrics`,
/// and `async_transfers` `device_pool`/`control`/`device_completions`).
pub fn visit_disposable_scratch_execution_disallowed<'a>(
    execution: &'a super::protobuf::wire::Execution,
    mut visit: impl FnMut(&'a str),
) {
    for buffer in &execution.buffers {
        if let Some(reference) = buffer.reference.as_ref() {
            visit(reference.allocation.as_str());
        }
    }
    for worker in &execution.persistent_workers {
        if let Some(stop_flag) = worker.stop_flag.as_ref() {
            visit(stop_flag.allocation.as_str());
        }
        if let Some(metrics) = worker.metrics.as_ref() {
            visit(metrics.allocation.as_str());
        }
    }
    for channel in &execution.async_transfers {
        visit(channel.device_pool.as_str());
        if let Some(control) = channel.control.as_ref() {
            visit(control.allocation.as_str());
        }
        if let Some(completions) = channel.device_completions.as_ref() {
            visit(completions.allocation.as_str());
        }
    }
}

/// Collects allocation names disqualified from `disposable_scratch` across
/// strided initializers, allocation relocations, module-global relocations,
/// and an optional `Execution` manifest.
pub fn collect_disposable_scratch_disallowed_names<'a>(
    strided_targets: impl IntoIterator<Item = &'a str>,
    allocation_relocation_targets: impl IntoIterator<Item = &'a str>,
    module_global_relocation_targets: impl IntoIterator<Item = &'a str>,
    execution: Option<&'a super::protobuf::wire::Execution>,
) -> HashSet<&'a str> {
    let mut disallowed: HashSet<&'a str> = strided_targets
        .into_iter()
        .chain(allocation_relocation_targets)
        .chain(module_global_relocation_targets)
        .collect();
    if let Some(execution) = execution {
        visit_disposable_scratch_execution_disallowed(execution, |name| {
            disallowed.insert(name);
        });
    }
    disallowed
}

/// Collects half-open `[start, end)` address intervals owned or read by `rank`
/// for RoCE transport and peer memory that cannot overlap a
/// `disposable_scratch` allocation.
pub fn disposable_scratch_transport_and_peer_ranges(
    roce: Option<&super::protobuf::wire::RoceTransport>,
    peers: &[super::protobuf::wire::PeerMemory],
    rank: u32,
) -> Result<Vec<(u64, u64)>> {
    let mut ranges = Vec::new();
    if let Some(roce) = roce {
        if roce.region_bytes > 0 {
            let end = roce
                .region_address
                .checked_add(roce.region_bytes)
                .ok_or_else(|| invalid("RoCE transport region address overflow"))?;
            ranges.push((roce.region_address, end));
        }
        if roce.counters_bytes > 0 {
            let end = roce
                .counters_address
                .checked_add(roce.counters_bytes)
                .ok_or_else(|| invalid("RoCE transport counters address overflow"))?;
            ranges.push((roce.counters_address, end));
        }
    }
    for peer in peers {
        if peer.nbytes > 0 && (peer.owner == rank || peer.readers.contains(&rank)) {
            let end = peer
                .address
                .checked_add(peer.nbytes)
                .ok_or_else(|| invalid("peer memory address overflow"))?;
            ranges.push((peer.address, end));
        }
    }
    Ok(ranges)
}

/// Returns true when the half-open interval `[start, end)` overlaps any
/// half-open interval `[lo, hi)` in `ranges`. Empty intervals (`start >= end`
/// or `lo >= hi`) never overlap.
pub fn range_overlaps_any(start: u64, end: u64, ranges: &[(u64, u64)]) -> bool {
    start < end && ranges.iter().any(|&(lo, hi)| lo < hi && start < hi && lo < end)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn core() -> Core {
        Core {
            resources: HashMap::new(),
            events: vec![],
            architecture: [12, 0],
            allocations: vec![Allocation {
                name: "state".into(),
                nbytes: 4096,
                alignment: 256,
                file: Some("state.bin".into()),
                data_spans: vec![[0, 4096]],
                sources: vec![],
                relocations: vec![],
                address: None,
                memory: Memory::Device,
                sizing: None,
                disposable_scratch: false,
            }],
            modules: vec![],
            functions: vec![],
            reservations: vec![],
            execution: None,
            context: Context::default(),
            external_extents: vec![],
            strided_initializers: vec![],
            graphs: vec![Graph {
                name: "copy".into(),
                flags: 0,
                resource: "copy".into(),
                node_count: 2,
                edge_count: 0,
                functions: vec![],
                min_compute_sms: 0,
                max_cluster_size: 0,
                allocations: vec![],
            }],
        }
    }

    #[test]
    fn execution_abi_labels_do_not_reject_core_resources() {
        for abi in [0, 1, 5, 6, 7, u32::MAX] {
            let mut value = core();
            value.execution = Some(super::super::protobuf::wire::Execution {
                abi_version: abi, ..Default::default()
            });
            value.validate().unwrap();
            value.allocations.clear();
            assert!(value.validate().is_err());
        }
    }

    #[test]
    fn streamed_dependencies_reject_cycles_duplicates_and_invalid_nodes() {
        let edge = |source, destination| Edge {
            source,
            destination,
            data: [0; 8],
        };
        let mut dependencies = Dependencies::new(4);
        for (source, destination) in [(0, 1), (0, 2), (1, 3), (2, 3)] {
            dependencies.add(&edge(source, destination)).unwrap();
        }
        dependencies.finish().unwrap();

        let mut dependencies = Dependencies::new(4);
        for (source, destination) in [(0, 1), (1, 2), (2, 1)] {
            dependencies.add(&edge(source, destination)).unwrap();
        }
        assert!(
            dependencies
                .finish()
                .unwrap_err()
                .to_string()
                .contains("cycle")
        );

        let mut dependencies = Dependencies::new(2);
        dependencies.add(&edge(0, 1)).unwrap();
        assert!(dependencies.add(&edge(0, 1)).is_err());
        assert!(dependencies.add(&edge(0, 2)).is_err());
    }

    #[test]
    fn edge_annotation_predicate_accepts_only_captured_patterns() {
        for annotation in [[0; 8], [1, 0, 1, 0, 0, 0, 0, 0], [2, 0, 0, 0, 0, 0, 0, 0]] {
            assert!(is_valid_edge_annotation(&annotation), "{annotation:?}");
        }
        for annotation in [
            [3, 0, 0, 0, 0, 0, 0, 0],
            [0, 1, 0, 0, 0, 0, 0, 0],
            [0, 0, 2, 0, 0, 0, 0, 0],
            [0, 0, 0, 1, 0, 0, 0, 0],
            [1, 0, 1, 0, 0, 0, 0, 1],
        ] {
            assert!(!is_valid_edge_annotation(&annotation), "{annotation:?}");
        }
    }

    #[test]
    fn recorded_device_spans_require_a_containing_reservation() {
        let mut value = core();
        value.allocations[0].address = Some(0x200000000000);
        assert!(value.validate().is_err());
        value.reservations.push(Reservation {
            address: 0x200000000000,
            nbytes: 8192,
        });
        assert!(value.validate().is_ok());
        value.allocations[0].nbytes = 8193;
        assert!(value.validate().is_err());
    }

    #[test]
    fn runtime_sizing_reserves_its_maximum_without_a_payload() {
        use super::super::protobuf::wire::Sizing;

        let mut value = core();
        let a = &mut value.allocations[0];
        a.address = Some(0x200000000000);
        a.nbytes = 0;
        a.file = None;
        a.data_spans.clear();
        a.sizing = Some(Sizing {
            capacity: 0,
            unit_bytes: 300,
            maximum: 100,
            minimum: 0,
            pin_in_device: false,
        });
        assert_eq!(a.extent(), 30208);
        value.reservations.push(Reservation {
            address: 0x200000000000,
            nbytes: 30208,
        });
        value.validate().unwrap();
        value.reservations[0].nbytes -= 1;
        assert!(value.validate().is_err());
        value.reservations[0].nbytes += 1;
        value.allocations[0].nbytes = 256;
        assert!(value.validate().is_err());
        value.allocations[0].nbytes = 0;
        value.allocations[0].sizing.as_mut().unwrap().unit_bytes = u64::MAX;
        assert!(value.validate().is_err());
    }

    #[test]
    fn packed_payload_spans_are_bounded_and_match_the_file() {
        let mut value = core();
        for spans in [
            vec![[0, 0]],
            vec![[4095, 2]],
            vec![[16, 32], [32, 16]],
            vec![],
        ] {
            value.allocations[0].data_spans = spans;
            assert!(value.validate().is_err());
        }
        value.allocations[0].data_spans = vec![[16, 32], [128, 64]];
        assert!(value.validate().is_ok());
        assert_eq!(value.allocations[0].stored_bytes(), 96);
        value.allocations[0].file = None;
        assert!(value.validate().is_err());
        value.allocations[0].data_spans.clear();
        assert!(value.validate().is_ok());
    }

    #[test]
    fn tensor_map_descriptors_must_be_initialized_by_source_spans() {
        let mut value = core();
        let relocation = |offset: usize| Relocation {
            offset,
            kind: RelocationKind::TensorMap,
            target: Reference {
                allocation: "state".into(),
                offset: 0,
            },
        };
        // Payload-bound storage: the descriptor must be covered by stored spans.
        value.allocations[0].file = None;
        value.allocations[0].data_spans = vec![[0, 128], [128, 128]];
        value.allocations[0].sources = vec![
            Source {
                resource: "a".into(),
                offset: 0,
                nbytes: 128,
                is_weight_payload: false,
            },
            Source {
                resource: "b".into(),
                offset: 0,
                nbytes: 128,
                is_weight_payload: false,
            },
        ];
        value.allocations[0].relocations = vec![relocation(0)];
        assert!(value.validate().is_ok());
        value.allocations[0].relocations = vec![relocation(64)];
        // Contiguous spans still cover the descriptor as one initialized range.
        assert!(value.validate().is_ok());
        value.allocations[0].data_spans = vec![[0, 128], [256, 128]];
        value.allocations[0].sources = vec![
            Source {
                resource: "a".into(),
                offset: 0,
                nbytes: 128,
                is_weight_payload: false,
            },
            Source {
                resource: "b".into(),
                offset: 0,
                nbytes: 128,
                is_weight_payload: false,
            },
        ];
        value.allocations[0].relocations = vec![relocation(128)];
        assert!(
            value.validate().is_err(),
            "a gap must not initialize a descriptor"
        );
        // Legacy carrier keeps its original rule.
        let mut legacy = core();
        legacy.allocations[0].relocations = vec![relocation(0)];
        assert!(legacy.validate().is_ok());
        legacy.allocations[0].file = None;
        legacy.allocations[0].data_spans.clear();
        assert!(
            legacy.validate().is_err(),
            "an uninitialized descriptor is rejected"
        );
    }

    #[test]
    fn pointer_fields_cannot_overlap_or_reference_an_allocation_end() {
        let mut value = core();
        let relocation = || Relocation {
            offset: 0,
            kind: RelocationKind::Pointer,
            target: Reference {
                allocation: "state".into(),
                offset: 4095,
            },
        };
        value.allocations[0].relocations.push(relocation());
        assert!(value.validate().is_ok());
        value.allocations[0].relocations[0].target.offset = 4096;
        assert!(value.validate().is_err());
        value.allocations[0].relocations = vec![relocation(), relocation()];
        assert!(value.validate().is_err());
    }

    #[test]
    fn mapped_host_extents_cover_complete_pages() {
        let mut value = core();
        value.allocations[0].memory = Memory::MappedHost;
        value.allocations[0].address = Some(0x100000000000);
        assert!(value.validate().is_ok());
        value.allocations[0].nbytes = 4000;
        value.allocations[0].data_spans = vec![[0, 4000]];
        assert!(value.validate().is_err());
    }

    #[test]
    fn graph_instantiation_flags_accept_auto_free_and_node_priority_only() {
        let mut value = core();
        for flags in [0, 1, 8, 9] {
            value.graphs[0].flags = flags;
            assert!(value.validate().is_ok(), "flags={flags}");
        }
        for flags in [2, 4, 16, u64::MAX] {
            value.graphs[0].flags = flags;
            assert!(value.validate().is_err(), "flags={flags}");
        }
    }

    #[test]
    fn sizing_minimum_and_strided_initializers_validate_bounds_and_overlap() {
        use super::super::protobuf::wire::Sizing;

        let mut value = core();
        value.allocations[0].address = Some(0x2000_0000_0000);
        value.allocations[0].nbytes = 0;
        value.allocations[0].file = None;
        value.allocations[0].data_spans.clear();
        value.allocations[0].sizing = Some(Sizing {
            capacity: 2,
            unit_bytes: 4096,
            minimum: 4,
            maximum: 8,
            pin_in_device: false,
        });
        value.reservations.push(Reservation {
            address: 0x2000_0000_0000,
            nbytes: 32768,
        });
        value.validate().unwrap();
        value.allocations[0].sizing.as_mut().unwrap().pin_in_device = true;
        assert!(value.validate().is_err());
        value.allocations[0].sizing.as_mut().unwrap().capacity = 0;
        assert!(value.validate().is_err());
        value.allocations[0].sizing.as_mut().unwrap().capacity = 1;
        value.validate().unwrap();
        value.allocations[0].sizing.as_mut().unwrap().capacity = 2;
        value.allocations[0].sizing.as_mut().unwrap().pin_in_device = false;
        value.allocations[0].sizing.as_mut().unwrap().minimum = 9;
        assert!(value.validate().is_err());

        let mut strided_core = core();
        strided_core.resources.insert(
            "strided/0".into(),
            super::super::protobuf::wire::Span {
                filename: String::new(),
                offset: 0,
                nbytes: 256,
            },
        );
        strided_core.allocations = vec![
            Allocation {
                name: "w1".into(),
                nbytes: 128,
                alignment: 64,
                file: None,
                data_spans: vec![],
                sources: vec![],
                relocations: vec![],
                address: None,
                memory: Memory::Device,
                sizing: None,
                disposable_scratch: false,
            },
            Allocation {
                name: "w2".into(),
                nbytes: 64,
                alignment: 64,
                file: None,
                data_spans: vec![],
                sources: vec![],
                relocations: vec![],
                address: None,
                memory: Memory::Device,
                sizing: None,
                disposable_scratch: false,
            },
        ];
        strided_core.strided_initializers.push(StridedInitializer {
            resource: "strided/0".into(),
            offset: 0,
            record_stride: 64,
            record_count: 4,
            is_weight_payload: false,
            fields: vec![
                StridedField {
                    allocation: "w1".into(),
                    destination_offset: 0,
                    destination_stride: 32,
                    source_offset: 0,
                    nbytes: 32,
                    inner_count: 1,
                    inner_source_stride: 0,
                    inner_destination_stride: 0,
                },
                StridedField {
                    allocation: "w2".into(),
                    destination_offset: 0,
                    destination_stride: 16,
                    source_offset: 32,
                    nbytes: 16,
                    inner_count: 1,
                    inner_source_stride: 0,
                    inner_destination_stride: 0,
                },
            ],
        });
        strided_core.validate().unwrap();
        assert_eq!(strided_core.strided_destination_bytes("w1"), 128);
        assert_eq!(strided_core.strided_destination_bytes("w2"), 64);
        assert_eq!(strided_core.strided_read_bytes(), 256);

        // Overlapping destination span with a contiguous data_span fails.
        strided_core.allocations[0].file = Some("w1.bin".into());
        strided_core.allocations[0].data_spans = vec![[32, 16]];
        assert!(strided_core.validate().is_err());
    }

    #[test]
    fn strided_3d_interleaved_column_shards_validate_disjointness_and_byte_totals() {
        let mut value = core();
        value.allocations = vec![Allocation {
            name: "experts".into(),
            nbytes: 2048,
            alignment: 64,
            file: None,
            data_spans: vec![],
            sources: vec![],
            relocations: vec![],
            address: None,
            memory: Memory::Device,
            sizing: None,
            disposable_scratch: false,
        }];
        for key in ["strided/0", "strided/1"] {
            value.resources.insert(
                key.into(),
                super::super::protobuf::wire::Span {
                    filename: String::new(),
                    offset: 0,
                    nbytes: 1024,
                },
            );
        }
        // Two column shards populate 4 experts of [8 rows, 64 bytes/row] = 2048 bytes.
        let shard = |resource: &str, destination_offset: usize| StridedInitializer {
            resource: resource.into(),
            offset: 0,
            record_stride: 256,
            record_count: 4,
            is_weight_payload: false,
            fields: vec![StridedField {
                allocation: "experts".into(),
                destination_offset,
                destination_stride: 512,
                source_offset: 0,
                nbytes: 32,
                inner_count: 8,
                inner_source_stride: 32,
                inner_destination_stride: 64,
            }],
        };
        value.strided_initializers.push(shard("strided/0", 0));
        value.strided_initializers.push(shard("strided/1", 32));
        value.validate().unwrap();
        assert_eq!(value.strided_destination_bytes("experts"), 2048);
        assert_eq!(value.strided_read_bytes(), 2048);

        // One-byte phase overlap between the two interleaved column shards is rejected.
        value.strided_initializers[1].fields[0].destination_offset = 31;
        assert!(value.validate().is_err());

        // Restoring disjoint offset succeeds; overlapping with a plain data span is rejected.
        value.strided_initializers[1].fields[0].destination_offset = 32;
        value.validate().unwrap();
        value.allocations[0].file = Some("plain.bin".into());
        value.allocations[0].data_spans = vec![[512, 32]];
        assert!(value.validate().is_err());

        // Inner stride smaller than nbytes is rejected.
        value.allocations[0].file = None;
        value.allocations[0].data_spans.clear();
        value.strided_initializers[0].fields[0].inner_destination_stride = 16;
        assert!(value.validate().is_err());

        // Nonzero inner stride with inner_count <= 1 is rejected.
        value.strided_initializers[0].fields[0].inner_destination_stride = 64;
        value.strided_initializers[0].fields[0].inner_count = 1;
        assert!(value.validate().is_err());
    }

    #[test]
    fn batch_mem_op_validation_and_wire_decode() {
        let value = core();
        // Cover all 6 CUDA stream mem op kinds (1..=6) and boundary flag values
        // (wait mode 3 | FLUSH, write NO_MEMORY_BARRIER = 1, barrier SYS = 0 and GPU = 1).
        let valid = Node::BatchMemOp {
            ops: vec![
                BatchMemOpKind::Wait32 {
                    address: Reference {
                        allocation: "state".into(),
                        offset: 0,
                    },
                    value: 1,
                    flags: 3 | (1 << 30), // NOR | FLUSH
                },
                BatchMemOpKind::Write32 {
                    address: Reference {
                        allocation: "state".into(),
                        offset: 4,
                    },
                    value: u32::MAX,
                    flags: 1, // NO_MEMORY_BARRIER
                },
                BatchMemOpKind::FlushRemoteWrites { flags: 0 },
                BatchMemOpKind::Wait64 {
                    address: Reference {
                        allocation: "state".into(),
                        offset: 8,
                    },
                    value: u64::MAX,
                    flags: 3 | (1 << 30), // NOR | FLUSH
                },
                BatchMemOpKind::Write64 {
                    address: Reference {
                        allocation: "state".into(),
                        offset: 16,
                    },
                    value: 0x0123_4567_89AB_CDEF,
                    flags: 1, // NO_MEMORY_BARRIER
                },
                BatchMemOpKind::Barrier { flags: 0 }, // SYS
                BatchMemOpKind::Barrier { flags: 1 }, // GPU_ONLY
            ],
            flags: 0,
        };
        assert!(value.validate_node(&valid).is_ok());

        // Reject empty ops and nonzero node flags.
        assert!(value
            .validate_node(&Node::BatchMemOp {
                ops: vec![],
                flags: 0,
            })
            .is_err());
        assert!(value
            .validate_node(&Node::BatchMemOp {
                ops: vec![BatchMemOpKind::Barrier { flags: 0 }],
                flags: 1,
            })
            .is_err());

        // Reject unaligned 4-byte / 8-byte offsets and out-of-bounds references.
        assert!(value
            .validate_node(&Node::BatchMemOp {
                ops: vec![BatchMemOpKind::Wait32 {
                    address: Reference {
                        allocation: "state".into(),
                        offset: 2,
                    },
                    value: 1,
                    flags: 0,
                }],
                flags: 0,
            })
            .is_err());
        assert!(value
            .validate_node(&Node::BatchMemOp {
                ops: vec![BatchMemOpKind::Write64 {
                    address: Reference {
                        allocation: "state".into(),
                        offset: 4,
                    },
                    value: 1,
                    flags: 0,
                }],
                flags: 0,
            })
            .is_err());
        assert!(value
            .validate_node(&Node::BatchMemOp {
                ops: vec![BatchMemOpKind::Wait64 {
                    address: Reference {
                        allocation: "state".into(),
                        offset: 4096,
                    },
                    value: 1,
                    flags: 0,
                }],
                flags: 0,
            })
            .is_err());

        // Exact alignment boundaries (4 for 32-bit, 8 for 64-bit) and recorded base-address alignment.
        let mut align4 = core();
        align4.allocations[0].alignment = 4;
        assert!(align4
            .validate_node(&Node::BatchMemOp {
                ops: vec![BatchMemOpKind::Wait32 {
                    address: Reference {
                        allocation: "state".into(),
                        offset: 0,
                    },
                    value: 1,
                    flags: 0,
                }],
                flags: 0,
            })
            .is_ok());
        assert!(align4
            .validate_node(&Node::BatchMemOp {
                ops: vec![BatchMemOpKind::Wait64 {
                    address: Reference {
                        allocation: "state".into(),
                        offset: 0,
                    },
                    value: 1,
                    flags: 0,
                }],
                flags: 0,
            })
            .is_err());
        let mut align8 = core();
        align8.allocations[0].alignment = 8;
        assert!(align8
            .validate_node(&Node::BatchMemOp {
                ops: vec![BatchMemOpKind::Write64 {
                    address: Reference {
                        allocation: "state".into(),
                        offset: 0,
                    },
                    value: 1,
                    flags: 0,
                }],
                flags: 0,
            })
            .is_ok());
        let mut unaligned_alloc = core();
        unaligned_alloc.allocations[0].alignment = 2;
        assert!(unaligned_alloc
            .validate_node(&Node::BatchMemOp {
                ops: vec![BatchMemOpKind::Wait32 {
                    address: Reference {
                        allocation: "state".into(),
                        offset: 0,
                    },
                    value: 1,
                    flags: 0,
                }],
                flags: 0,
            })
            .is_err());
        let mut bad_addr_4 = core();
        bad_addr_4.allocations[0].address = Some(0x1002);
        assert!(bad_addr_4
            .validate_node(&Node::BatchMemOp {
                ops: vec![BatchMemOpKind::Wait32 {
                    address: Reference {
                        allocation: "state".into(),
                        offset: 0,
                    },
                    value: 1,
                    flags: 0,
                }],
                flags: 0,
            })
            .is_err());
        let mut bad_addr_8 = core();
        bad_addr_8.allocations[0].address = Some(0x1004);
        assert!(bad_addr_8
            .validate_node(&Node::BatchMemOp {
                ops: vec![BatchMemOpKind::Wait32 {
                    address: Reference {
                        allocation: "state".into(),
                        offset: 0,
                    },
                    value: 1,
                    flags: 0,
                }],
                flags: 0,
            })
            .is_ok());
        assert!(bad_addr_8
            .validate_node(&Node::BatchMemOp {
                ops: vec![BatchMemOpKind::Wait64 {
                    address: Reference {
                        allocation: "state".into(),
                        offset: 0,
                    },
                    value: 1,
                    flags: 0,
                }],
                flags: 0,
            })
            .is_err());

        // Reject invalid per-op flags for each operation class.
        for bad_op in [
            BatchMemOpKind::Wait32 {
                address: Reference {
                    allocation: "state".into(),
                    offset: 0,
                },
                value: 0,
                flags: 4,
            },
            BatchMemOpKind::Write32 {
                address: Reference {
                    allocation: "state".into(),
                    offset: 0,
                },
                value: 0,
                flags: 2,
            },
            BatchMemOpKind::Wait64 {
                address: Reference {
                    allocation: "state".into(),
                    offset: 0,
                },
                value: 0,
                flags: 1 << 29,
            },
            BatchMemOpKind::Write64 {
                address: Reference {
                    allocation: "state".into(),
                    offset: 0,
                },
                value: 0,
                flags: 2,
            },
            BatchMemOpKind::FlushRemoteWrites { flags: 1 },
            BatchMemOpKind::Barrier { flags: 2 },
        ] {
            assert!(
                value
                    .validate_node(&Node::BatchMemOp {
                        ops: vec![bad_op],
                        flags: 0,
                    })
                    .is_err()
            );
        }

        // Protobuf decode positive coverage across all 6 opcodes (1..=6) and
        // negative rejections across every opcode and guard branch.
        use super::super::protobuf::{node as decode_node, wire};
        let valid_wire_all = wire::Node {
            operation: Some(wire::node::Operation::BatchMemOp(wire::BatchMemOp {
                ops: vec![
                    wire::BatchMemOpEntry {
                        operation: CU_STREAM_MEM_OP_WAIT_VALUE_32,
                        address: Some(wire::Reference {
                            allocation: "state".into(),
                            offset: 0,
                        }),
                        value: 7,
                        flags: 3 | CU_STREAM_WAIT_VALUE_FLUSH,
                    },
                    wire::BatchMemOpEntry {
                        operation: CU_STREAM_MEM_OP_WRITE_VALUE_32,
                        address: Some(wire::Reference {
                            allocation: "state".into(),
                            offset: 4,
                        }),
                        value: u64::from(u32::MAX),
                        flags: 1,
                    },
                    wire::BatchMemOpEntry {
                        operation: CU_STREAM_MEM_OP_FLUSH_REMOTE_WRITES,
                        address: None,
                        value: 0,
                        flags: 0,
                    },
                    wire::BatchMemOpEntry {
                        operation: CU_STREAM_MEM_OP_WAIT_VALUE_64,
                        address: Some(wire::Reference {
                            allocation: "state".into(),
                            offset: 8,
                        }),
                        value: u64::MAX,
                        flags: 3 | CU_STREAM_WAIT_VALUE_FLUSH,
                    },
                    wire::BatchMemOpEntry {
                        operation: CU_STREAM_MEM_OP_WRITE_VALUE_64,
                        address: Some(wire::Reference {
                            allocation: "state".into(),
                            offset: 16,
                        }),
                        value: 0x0123_4567_89AB_CDEF,
                        flags: 1,
                    },
                    wire::BatchMemOpEntry {
                        operation: CU_STREAM_MEM_OP_BARRIER,
                        address: None,
                        value: 0,
                        flags: 1,
                    },
                ],
                flags: 0,
            })),
        };
        let decoded_all = decode_node(valid_wire_all).unwrap();
        assert!(value.validate_node(&decoded_all).is_ok());
        match &decoded_all {
            Node::BatchMemOp { ops, flags } => {
                assert_eq!(*flags, 0);
                assert_eq!(
                    ops.as_slice(),
                    &[
                        BatchMemOpKind::Wait32 {
                            address: Reference {
                                allocation: "state".into(),
                                offset: 0,
                            },
                            value: 7,
                            flags: 3 | CU_STREAM_WAIT_VALUE_FLUSH,
                        },
                        BatchMemOpKind::Write32 {
                            address: Reference {
                                allocation: "state".into(),
                                offset: 4,
                            },
                            value: u32::MAX,
                            flags: 1,
                        },
                        BatchMemOpKind::FlushRemoteWrites { flags: 0 },
                        BatchMemOpKind::Wait64 {
                            address: Reference {
                                allocation: "state".into(),
                                offset: 8,
                            },
                            value: u64::MAX,
                            flags: 3 | CU_STREAM_WAIT_VALUE_FLUSH,
                        },
                        BatchMemOpKind::Write64 {
                            address: Reference {
                                allocation: "state".into(),
                                offset: 16,
                            },
                            value: 0x0123_4567_89AB_CDEF,
                            flags: 1,
                        },
                        BatchMemOpKind::Barrier { flags: 1 },
                    ]
                );
            }
            other => panic!("expected BatchMemOp, got {other:?}"),
        }

        let wrap = |entry: wire::BatchMemOpEntry| wire::Node {
            operation: Some(wire::node::Operation::BatchMemOp(wire::BatchMemOp {
                ops: vec![entry],
                flags: 0,
            })),
        };
        let dev_ref = || {
            Some(wire::Reference {
                allocation: "state".into(),
                offset: 0,
            })
        };
        for bad_entry in [
            // Unknown opcodes
            wire::BatchMemOpEntry { operation: 0, address: None, value: 0, flags: 0 },
            wire::BatchMemOpEntry { operation: 99, address: None, value: 0, flags: 0 },
            // Missing address on all four value ops (1, 2, 4, 5)
            wire::BatchMemOpEntry { operation: 1, address: None, value: 1, flags: 0 },
            wire::BatchMemOpEntry { operation: 2, address: None, value: 1, flags: 0 },
            wire::BatchMemOpEntry { operation: 4, address: None, value: 1, flags: 0 },
            wire::BatchMemOpEntry { operation: 5, address: None, value: 1, flags: 0 },
            // 32-bit value overflow on both 32-bit ops (1, 2)
            wire::BatchMemOpEntry { operation: 1, address: dev_ref(), value: u64::from(u32::MAX) + 1, flags: 0 },
            wire::BatchMemOpEntry { operation: 2, address: dev_ref(), value: u64::from(u32::MAX) + 1, flags: 0 },
            // Address present or nonzero value on both flush (3) and barrier (6)
            wire::BatchMemOpEntry { operation: 3, address: dev_ref(), value: 0, flags: 0 },
            wire::BatchMemOpEntry { operation: 3, address: None, value: 1, flags: 0 },
            wire::BatchMemOpEntry { operation: 6, address: dev_ref(), value: 0, flags: 0 },
            wire::BatchMemOpEntry { operation: 6, address: None, value: 1, flags: 0 },
            // Invalid per-op flags on all six opcodes (1..=6)
            wire::BatchMemOpEntry { operation: 1, address: dev_ref(), value: 0, flags: 4 },
            wire::BatchMemOpEntry { operation: 2, address: dev_ref(), value: 0, flags: 2 },
            wire::BatchMemOpEntry { operation: 3, address: None, value: 0, flags: 1 },
            wire::BatchMemOpEntry { operation: 4, address: dev_ref(), value: 0, flags: 4 },
            wire::BatchMemOpEntry { operation: 5, address: dev_ref(), value: 0, flags: 2 },
            wire::BatchMemOpEntry { operation: 6, address: None, value: 0, flags: 2 },
        ] {
            assert!(
                decode_node(wrap(bad_entry)).is_err(),
                "expected decode_node rejection"
            );
        }

        // Wire-bytes decoding round-trip (WAIT_VALUE_32 + BARRIER + WRITE_VALUE_32).
        use prost::Message as _;
        let wire_bytes: &[u8] = b"\x32\x2c\x0a\x14\x08\x01\x12\x0c\x0a\x0adevice-107\x18\x01\x20\x01\x0a\x02\x08\x06\x0a\x10\x08\x02\x12\x0c\x0a\x0adevice-107";
        let decoded_wire = wire::Node::decode(wire_bytes).unwrap();
        let decoded = decode_node(decoded_wire).unwrap();
        match &decoded {
            Node::BatchMemOp { ops, flags } => {
                assert_eq!(*flags, 0);
                assert_eq!(
                    ops.as_slice(),
                    &[
                        BatchMemOpKind::Wait32 {
                            address: Reference {
                                allocation: "device-107".into(),
                                offset: 0,
                            },
                            value: 1,
                            flags: 1,
                        },
                        BatchMemOpKind::Barrier { flags: 0 },
                        BatchMemOpKind::Write32 {
                            address: Reference {
                                allocation: "device-107".into(),
                                offset: 0,
                            },
                            value: 0,
                            flags: 0,
                        },
                    ]
                );
            }
            other => panic!("expected BatchMemOp, got {other:?}"),
        }
        let mut with_dev107 = core();
        with_dev107.allocations[0].name = "device-107".into();
        assert!(with_dev107.validate_node(&decoded).is_ok());
    }

    #[test]
    fn disposable_scratch_core_validation_checks_structural_invariants() {
        let base_core = || {
            let mut c = core();
            c.reservations.push(Reservation {
                address: 0x8000_0000,
                nbytes: 0x1_0000,
            });
            c.allocations.push(Allocation {
                name: "scratch".into(),
                nbytes: 4096,
                alignment: 256,
                file: None,
                data_spans: vec![],
                sources: vec![],
                relocations: vec![],
                address: Some(0x8000_0000),
                memory: Memory::Device,
                sizing: None,
                disposable_scratch: true,
            });
            c
        };

        let valid = base_core();
        assert!(valid.validate().is_ok());

        let assert_scratch_err = |res: Result<()>| {
            let msg = res.expect_err("expected disposable scratch rejection").to_string();
            assert!(msg.contains("disposable scratch"), "unexpected error: {msg}");
        };

        // Data spans / file reject
        let mut bad = base_core();
        bad.allocations.last_mut().unwrap().file = Some("s.bin".into());
        bad.allocations.last_mut().unwrap().data_spans = vec![[0, 64]];
        assert_scratch_err(bad.validate());

        // Payload-bound sources reject
        let mut bad = base_core();
        bad.allocations.last_mut().unwrap().data_spans = vec![[0, 64]];
        bad.allocations.last_mut().unwrap().sources = vec![Source {
            resource: "weights/0".into(),
            offset: 0,
            nbytes: 64,
            is_weight_payload: true,
        }];
        assert_scratch_err(bad.validate());

        // Standalone defense-in-depth checks for file-only, data_spans-only, and sources-only
        let mut bad = base_core();
        bad.allocations.last_mut().unwrap().file = Some("s.bin".into());
        assert_scratch_err(bad.validate_disposable_scratch());
        let mut bad = base_core();
        bad.allocations.last_mut().unwrap().data_spans = vec![[0, 64]];
        assert_scratch_err(bad.validate_disposable_scratch());
        let mut bad = base_core();
        bad.allocations.last_mut().unwrap().sources = vec![Source {
            resource: "weights/0".into(),
            offset: 0,
            nbytes: 64,
            is_weight_payload: true,
        }];
        assert_scratch_err(bad.validate_disposable_scratch());

        // Non-device memory (MappedHost and Peer) reject
        let mut bad = base_core();
        bad.allocations.last_mut().unwrap().memory = Memory::MappedHost;
        bad.allocations.last_mut().unwrap().alignment = 4096;
        assert_scratch_err(bad.validate());
        let mut bad = base_core();
        bad.allocations.last_mut().unwrap().memory = Memory::Peer;
        assert_scratch_err(bad.validate());

        // Runtime-sized reject
        let mut bad = base_core();
        {
            let alloc = bad.allocations.last_mut().unwrap();
            alloc.nbytes = 0;
            alloc.sizing = Some(super::super::protobuf::wire::Sizing {
                capacity: super::super::protobuf::wire::Capacity::KvPages as i32,
                unit_bytes: 4096,
                maximum: 4,
                minimum: 0,
                pin_in_device: false,
            });
        }
        assert_scratch_err(bad.validate());

        // Non-aligned nbytes reject
        let mut bad = base_core();
        bad.allocations.last_mut().unwrap().nbytes = 300;
        assert_scratch_err(bad.validate());

        // Missing fixed address reject
        let mut bad = base_core();
        bad.allocations.last_mut().unwrap().address = None;
        assert_scratch_err(bad.validate());

        // Outgoing relocation on scratch reject
        let mut bad = base_core();
        bad.allocations.last_mut().unwrap().relocations.push(Relocation {
            offset: 0,
            target: Reference {
                allocation: "state".into(),
                offset: 0,
            },
            kind: RelocationKind::Pointer,
        });
        assert_scratch_err(bad.validate());

        // Incoming relocation from another allocation reject
        let mut bad = base_core();
        bad.allocations[0].relocations.push(Relocation {
            offset: 0,
            target: Reference {
                allocation: "scratch".into(),
                offset: 0,
            },
            kind: RelocationKind::Pointer,
        });
        assert_scratch_err(bad.validate());

        // Incoming relocation from module global reject
        let mut bad = base_core();
        bad.modules.push(Module {
            name: "m".into(),
            file: "m.cubin".into(),
            globals: vec![Global {
                symbol: "g_ptr".into(),
                file: "g_ptr.bin".into(),
                nbytes: 8,
                relocations: vec![Relocation {
                    offset: 0,
                    target: Reference {
                        allocation: "scratch".into(),
                        offset: 0,
                    },
                    kind: RelocationKind::Pointer,
                }],
            }],
        });
        assert_scratch_err(bad.validate());

        // Strided initializer targeting scratch reject
        let mut bad = base_core();
        bad.resources.insert(
            "strided/0".into(),
            super::super::protobuf::wire::Span {
                filename: String::new(),
                offset: 0,
                nbytes: 64,
            },
        );
        bad.strided_initializers.push(StridedInitializer {
            resource: "strided/0".into(),
            offset: 0,
            record_stride: 32,
            record_count: 2,
            fields: vec![StridedField {
                allocation: "scratch".into(),
                destination_offset: 0,
                destination_stride: 16,
                source_offset: 0,
                nbytes: 16,
                inner_count: 1,
                inner_source_stride: 0,
                inner_destination_stride: 0,
            }],
            is_weight_payload: false,
        });
        assert_scratch_err(bad.validate());

        // Execution buffer referencing scratch reject
        let mut bad = base_core();
        bad.execution = Some(super::super::protobuf::wire::Execution {
            buffers: vec![super::super::protobuf::wire::Buffer {
                name: "buf".into(),
                nbytes: 64,
                dtype: "u8".into(),
                shape: vec![64],
                strides: vec![1],
                reference: Some(super::super::protobuf::wire::Reference {
                    allocation: "scratch".into(),
                    offset: 0,
                }),
            }],
            ..Default::default()
        });
        assert_scratch_err(bad.validate());

        // Execution persistent_workers stop_flag and metrics reject (standalone defense-in-depth;
        // Core::validate also enforces MappedHost for stop_flag/metrics).
        let mut bad = base_core();
        bad.execution = Some(super::super::protobuf::wire::Execution {
            persistent_workers: vec![super::super::protobuf::wire::PersistentWorker {
                worker_sm_count: 4,
                graph: "g".into(),
                stop_flag: Some(super::super::protobuf::wire::Reference {
                    allocation: "scratch".into(),
                    offset: 0,
                }),
                metrics: None,
                metrics_count: 0,
            }],
            ..Default::default()
        });
        assert_scratch_err(bad.validate_disposable_scratch());
        let mut bad = base_core();
        bad.execution = Some(super::super::protobuf::wire::Execution {
            persistent_workers: vec![super::super::protobuf::wire::PersistentWorker {
                worker_sm_count: 4,
                graph: "g".into(),
                stop_flag: None,
                metrics: Some(super::super::protobuf::wire::Reference {
                    allocation: "scratch".into(),
                    offset: 0,
                }),
                metrics_count: 1,
            }],
            ..Default::default()
        });
        assert_scratch_err(bad.validate_disposable_scratch());

        // Execution async_transfers device_pool and device_completions reject through full
        // Core::validate(), and control rejects in validate_disposable_scratch().
        let control_bytes = crate::async_transfer::required_control_bytes(16, 4).unwrap();
        let make_async_base = || {
            let mut c = base_core();
            c.allocations.push(Allocation {
                name: "ctrl".into(),
                nbytes: (control_bytes as usize).max(4096),
                alignment: 4096,
                file: None,
                data_spans: vec![],
                sources: vec![],
                relocations: vec![],
                address: Some(0x9000_0000),
                memory: Memory::MappedHost,
                sizing: None,
                disposable_scratch: false,
            });
            c
        };
        let mut bad = make_async_base();
        bad.execution = Some(super::super::protobuf::wire::Execution {
            async_transfers: vec![super::super::protobuf::wire::AsyncTransfer {
                name: "x".into(),
                device_pool: "scratch".into(),
                control: Some(super::super::protobuf::wire::Reference {
                    allocation: "ctrl".into(),
                    offset: 0,
                }),
                control_bytes,
                ring_capacity: 16,
                completion_slots: 4,
                alignment: 4096,
                device_completions: None,
                ..Default::default()
            }],
            ..Default::default()
        });
        assert_scratch_err(bad.validate());
        let mut bad = make_async_base();
        bad.execution = Some(super::super::protobuf::wire::Execution {
            async_transfers: vec![super::super::protobuf::wire::AsyncTransfer {
                name: "x".into(),
                device_pool: "state".into(),
                control: Some(super::super::protobuf::wire::Reference {
                    allocation: "ctrl".into(),
                    offset: 0,
                }),
                control_bytes,
                ring_capacity: 16,
                completion_slots: 4,
                alignment: 4096,
                device_completions: Some(super::super::protobuf::wire::Reference {
                    allocation: "scratch".into(),
                    offset: 0,
                }),
                ..Default::default()
            }],
            ..Default::default()
        });
        assert_scratch_err(bad.validate());
        let mut bad = base_core();
        bad.execution = Some(super::super::protobuf::wire::Execution {
            async_transfers: vec![super::super::protobuf::wire::AsyncTransfer {
                name: "x".into(),
                device_pool: "state".into(),
                control: Some(super::super::protobuf::wire::Reference {
                    allocation: "scratch".into(),
                    offset: 0,
                }),
                ..Default::default()
            }],
            ..Default::default()
        });
        assert_scratch_err(bad.validate_disposable_scratch());

        // Kernel TensorMap relocation targeting disposable_scratch reject (Pointer accepted)
        let mut c = base_core();
        c.functions.push(Function {
            id: 0,
            module: "m".into(),
            symbol: "k".into(),
            parameter_sizes: vec![128],
            attributes: vec![],
        });
        let kernel_tmap = Node::Kernel {
            function: 0,
            grid: [1, 1, 1],
            block: [1, 1, 1],
            shared: 0,
            arguments: vec![Blob {
                data: vec![0; 128],
                relocations: vec![Relocation {
                    offset: 0,
                    target: Reference {
                        allocation: "scratch".into(),
                        offset: 0,
                    },
                    kind: RelocationKind::TensorMap,
                }],
            }],
            attributes: vec![],
            cooperative_grid_policy: CooperativeGridPolicy::Unspecified,
        };
        assert_scratch_err(c.validate_node(&kernel_tmap));
        let kernel_ptr = Node::Kernel {
            function: 0,
            grid: [1, 1, 1],
            block: [1, 1, 1],
            shared: 0,
            arguments: vec![Blob {
                data: vec![0; 128],
                relocations: vec![Relocation {
                    offset: 0,
                    target: Reference {
                        allocation: "scratch".into(),
                        offset: 0,
                    },
                    kind: RelocationKind::Pointer,
                }],
            }],
            attributes: vec![],
            cooperative_grid_policy: CooperativeGridPolicy::Unspecified,
        };
        assert!(c.validate_node(&kernel_ptr).is_ok());
        // TensorMap targeting non-scratch allocation is accepted.
        let kernel_tmap_non_scratch = Node::Kernel {
            function: 0,
            grid: [1, 1, 1],
            block: [1, 1, 1],
            shared: 0,
            arguments: vec![Blob {
                data: vec![0; 128],
                relocations: vec![Relocation {
                    offset: 0,
                    target: Reference {
                        allocation: "state".into(),
                        offset: 0,
                    },
                    kind: RelocationKind::TensorMap,
                }],
            }],
            attributes: vec![],
            cooperative_grid_policy: CooperativeGridPolicy::Unspecified,
        };
        assert!(c.validate_node(&kernel_tmap_non_scratch).is_ok());
    }

    #[test]
    fn disposable_scratch_transport_and_peer_range_helpers_check_boundaries_and_overflow() {
        use super::super::protobuf::wire::{
            Buffer, Execution, PeerMemory, Reference as WireReference, RoceTransport,
        };

        // Empty / zero-length inputs yield no ranges.
        let zero_roce = RoceTransport {
            region_address: 0x1000,
            region_bytes: 0,
            counters_address: 0x2000,
            counters_bytes: 0,
            ..Default::default()
        };
        let zero_peer = PeerMemory {
            owner: 0,
            address: 0x3000,
            nbytes: 0,
            readers: vec![0, 1],
        };
        assert!(
            disposable_scratch_transport_and_peer_ranges(Some(&zero_roce), &[zero_peer], 0)
                .unwrap()
                .is_empty()
        );

        // Overflow checks fail closed.
        let overflow_region = RoceTransport {
            region_address: u64::MAX - 10,
            region_bytes: 16,
            ..Default::default()
        };
        assert!(
            disposable_scratch_transport_and_peer_ranges(Some(&overflow_region), &[], 0).is_err()
        );
        let overflow_counters = RoceTransport {
            counters_address: u64::MAX - 10,
            counters_bytes: 16,
            ..Default::default()
        };
        assert!(
            disposable_scratch_transport_and_peer_ranges(Some(&overflow_counters), &[], 0).is_err()
        );
        let overflow_peer = PeerMemory {
            owner: 0,
            address: u64::MAX - 10,
            nbytes: 16,
            readers: vec![0],
        };
        assert!(
            disposable_scratch_transport_and_peer_ranges(None, &[overflow_peer], 0).is_err()
        );

        // Owner, reader-only, and unrelated ranks are filtered accurately.
        let roce = RoceTransport {
            region_address: 0x1000,
            region_bytes: 0x200,
            counters_address: 0x2000,
            counters_bytes: 0x100,
            ..Default::default()
        };
        let peers = vec![
            PeerMemory {
                owner: 0,
                address: 0x3000,
                nbytes: 0x400,
                readers: vec![0, 1],
            },
            PeerMemory {
                owner: 1,
                address: 0x4000,
                nbytes: 0x400,
                readers: vec![1, 0],
            },
            PeerMemory {
                owner: 2,
                address: 0x5000,
                nbytes: 0x400,
                readers: vec![2, 3],
            },
        ];
        let ranges = disposable_scratch_transport_and_peer_ranges(Some(&roce), &peers, 0).unwrap();
        assert_eq!(
            ranges,
            vec![
                (0x1000, 0x1200),
                (0x2000, 0x2100),
                (0x3000, 0x3400),
                (0x4000, 0x4400),
            ]
        );

        // Exact half-open boundary checks (touching edges do not overlap; 1-byte overlaps do).
        assert!(!range_overlaps_any(0x0f00, 0x1000, &ranges));
        assert!(!range_overlaps_any(0x1200, 0x1300, &ranges));
        assert!(range_overlaps_any(0x0f00, 0x1001, &ranges));
        assert!(range_overlaps_any(0x11ff, 0x1300, &ranges));
        assert!(!range_overlaps_any(0x5000, 0x5400, &ranges));
        // Empty query and empty target intervals never overlap.
        assert!(!range_overlaps_any(0x1100, 0x1100, &ranges));
        assert!(!range_overlaps_any(0x1150, 0x1100, &ranges));
        assert!(!range_overlaps_any(0x1000, 0x1200, &[(0x1100, 0x1100)]));

        // Shared disallowed-name helper unions all four invariant sources.
        let exec = Execution {
            buffers: vec![Buffer {
                name: "buf".into(),
                reference: Some(WireReference {
                    allocation: "exec_buf".into(),
                    offset: 0,
                }),
                ..Default::default()
            }],
            ..Default::default()
        };
        let disallowed = collect_disposable_scratch_disallowed_names(
            ["strided_a"],
            ["alloc_reloc_b"],
            ["global_reloc_c"],
            Some(&exec),
        );
        assert_eq!(
            disallowed,
            HashSet::from(["strided_a", "alloc_reloc_b", "global_reloc_c", "exec_buf"])
        );
    }
}

#[cfg(kani)]
mod kani_proofs {
    use super::super::protobuf::wire::{PeerMemory, RoceTransport};
    use super::{disposable_scratch_transport_and_peer_ranges, range_overlaps_any};

    fn interval_overlaps_u128(start: u64, end: u64, base: u64, nbytes: u64) -> bool {
        if start >= end || nbytes == 0 {
            return false;
        }
        let s = u128::from(start);
        let e = u128::from(end);
        let lo = u128::from(base);
        let hi = lo + u128::from(nbytes);
        s < hi && lo < e
    }

    /// Proves that `disposable_scratch_transport_and_peer_ranges` and
    /// `range_overlaps_any` are overflow-free across arbitrary `u64` addresses
    /// and lengths and match an independent `u128` half-open interval oracle
    /// for RoCE transport and rank-filtered peer memory ranges.
    #[kani::proof]
    #[kani::unwind(8)]
    fn disposable_scratch_ranges_and_overlap_match_u128_oracle() {
        let rank: u32 = kani::any();
        let has_roce: bool = kani::any();
        let roce = RoceTransport {
            region_address: kani::any(),
            region_bytes: kani::any(),
            counters_address: kani::any(),
            counters_bytes: kani::any(),
            ..Default::default()
        };

        let make_peer = || {
            let reader_count = usize::from(kani::any::<u8>());
            kani::assume(reader_count <= 2);
            let raw_readers: [u32; 2] = kani::any();
            let mut readers = Vec::from(raw_readers);
            readers.truncate(reader_count);
            PeerMemory {
                owner: kani::any(),
                address: kani::any(),
                nbytes: kani::any(),
                readers,
            }
        };
        let peers_all = [make_peer(), make_peer()];
        let peer_count = usize::from(kani::any::<u8>());
        kani::assume(peer_count <= 2);
        let peers = &peers_all[..peer_count];

        let roce_opt = has_roce.then_some(&roce);
        let got = disposable_scratch_transport_and_peer_ranges(roce_opt, peers, rank);

        let roce_region_active = has_roce && roce.region_bytes > 0;
        let roce_counters_active = has_roce && roce.counters_bytes > 0;
        let roce_region_ok = !roce_region_active
            || u128::from(roce.region_address) + u128::from(roce.region_bytes)
                <= u128::from(u64::MAX);
        let roce_counters_ok = !roce_counters_active
            || u128::from(roce.counters_address) + u128::from(roce.counters_bytes)
                <= u128::from(u64::MAX);

        let mut peers_ok = true;
        let mut expected_count =
            usize::from(roce_region_active) + usize::from(roce_counters_active);
        for peer in peers {
            let active = peer.nbytes > 0 && (peer.owner == rank || peer.readers.contains(&rank));
            if active {
                expected_count += 1;
                if u128::from(peer.address) + u128::from(peer.nbytes) > u128::from(u64::MAX) {
                    peers_ok = false;
                }
            }
        }
        let expected_ok = roce_region_ok && roce_counters_ok && peers_ok;
        assert_eq!(got.is_ok(), expected_ok);

        if let Ok(ranges) = got {
            assert_eq!(ranges.len(), expected_count);
            for &(lo, hi) in &ranges {
                assert!(lo < hi);
            }

            let start: u64 = kani::any();
            let end: u64 = kani::any();
            let actual_overlap = range_overlaps_any(start, end, &ranges);

            let mut expected_overlap = false;
            if roce_region_active {
                expected_overlap |=
                    interval_overlaps_u128(start, end, roce.region_address, roce.region_bytes);
            }
            if roce_counters_active {
                expected_overlap |=
                    interval_overlaps_u128(start, end, roce.counters_address, roce.counters_bytes);
            }
            for peer in peers {
                if peer.nbytes > 0 && (peer.owner == rank || peer.readers.contains(&rank)) {
                    expected_overlap |=
                        interval_overlaps_u128(start, end, peer.address, peer.nbytes);
                }
            }
            assert_eq!(actual_overlap, expected_overlap);
        }
    }
}
