/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Asynchronous mid-graph grammar proposal polling and compact bitmask delivery.
//!
//! Captured graphs publish active lane descriptors, depth-1 committed tokens, and
//! draft proposals into a mapped-host mailbox before the target forward pass, then
//! await an external readiness event before logit masking. A dedicated host worker
//! (`flare-grammar`) computes conditional vocabulary bitmasks overlapped behind
//! target layer execution, stages compact rows into two-frame pinned memory, and
//! releases a mapped 32-bit flag waited on by the grammar transfer stream.

use std::any::Any;
use std::collections::HashMap;
use std::mem::size_of;
use std::sync::atomic::{AtomicBool, AtomicI64, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::thread::{self, JoinHandle};
use std::time::Duration;

use crate::cuda::{Event, PinnedHost, Stream};
use crate::execution::{ExecutionManifest, REQUEST_LANES};
use crate::{Error, ExecutionError, Failure, Result};

/// Number of int64 words in the proposal mailbox header.
pub const MAILBOX_HEADER_WORDS: usize = 4;
/// Number of int64 header words in each lane record.
pub const LANE_HEADER_WORDS: usize = 6;
/// Two-frame staging count matching `GraphExecutor`'s submission pipeline depth.
pub const STAGING_FRAMES: usize = 2;
/// Maximum tensor-parallel ranks supported by one local grammar controller.
const MAX_RANKS: usize = 16;

/// Number of int64 words occupied by one lane record in the proposal mailbox.
pub const fn lane_stride_words(commit_token_capacity: usize) -> Option<usize> {
    if commit_token_capacity == 0 {
        return None;
    }
    match commit_token_capacity.checked_mul(2) {
        Some(tokens) => tokens.checked_add(LANE_HEADER_WORDS),
        None => None,
    }
}

/// Total int64 words required by the mapped-host proposal mailbox.
pub const fn mailbox_words(request_capacity: usize, commit_token_capacity: usize) -> Option<usize> {
    if request_capacity == 0 || request_capacity > REQUEST_LANES {
        return None;
    }
    let Some(stride) = lane_stride_words(commit_token_capacity) else {
        return None;
    };
    let Some(lanes_words) = request_capacity.checked_mul(stride) else {
        return None;
    };
    match lanes_words.checked_add(MAILBOX_HEADER_WORDS) {
        Some(prefix) => prefix.checked_add(1),
        None => None,
    }
}

/// Total byte extent required by the mapped-host proposal mailbox.
pub const fn mailbox_bytes(request_capacity: usize, commit_token_capacity: usize) -> Option<usize> {
    match mailbox_words(request_capacity, commit_token_capacity) {
        Some(words) => words.checked_mul(size_of::<i64>()),
        None => None,
    }
}

/// Pure arithmetic validation of grammar delivery staging extents without heap allocation.
pub const fn validate_geometry(
    max_packed_rows: usize,
    mask_words: usize,
    commit_token_capacity: usize,
    readiness_interval: Option<usize>,
    request_capacity: usize,
    completion_token_capacity: usize,
) -> bool {
    let min_commit = if completion_token_capacity > 1 {
        completion_token_capacity
    } else {
        1
    };
    if max_packed_rows == 0 || mask_words == 0 || commit_token_capacity < min_commit {
        return false;
    }
    if mailbox_bytes(request_capacity, commit_token_capacity).is_none() {
        return false;
    }
    if max_packed_rows.checked_mul(size_of::<i32>()).is_none() {
        return false;
    }
    let Some(row_bytes) = mask_words.checked_mul(size_of::<i32>()) else {
        return false;
    };
    if max_packed_rows.checked_mul(row_bytes).is_none() {
        return false;
    }
    if let Some(idx) = readiness_interval {
        if idx >= crate::execution::MAX_READINESS_INTERVALS {
            return false;
        }
    }
    true
}

/// Static contract describing one rank's asynchronous grammar delivery channel.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Descriptor {
    pub mailbox_buffer: String,
    pub row_mask_index_buffer: String,
    pub masks_buffer: String,
    pub ready_event: String,
    pub max_packed_rows: usize,
    pub mask_words: usize,
    pub commit_token_capacity: usize,
    pub readiness_interval: Option<usize>,
}

/// Inline buffer for committed tokens per lane per step, avoiding per-step heap
/// allocations across typical decode and speculative bursts.
const INLINE_COMMITTED_TOKENS: usize = 16;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CommittedTokens {
    Inline {
        buf: [u32; INLINE_COMMITTED_TOKENS],
        len: u8,
    },
    Spill(Vec<u32>),
}

impl Default for CommittedTokens {
    fn default() -> Self {
        Self::Inline {
            buf: [0; INLINE_COMMITTED_TOKENS],
            len: 0,
        }
    }
}

impl CommittedTokens {
    pub fn clear(&mut self) {
        match self {
            Self::Inline { len, .. } => *len = 0,
            Self::Spill(vec) => vec.clear(),
        }
    }

    pub fn push(&mut self, token: u32) {
        match self {
            Self::Inline { buf, len } => {
                let idx = usize::from(*len);
                if idx < INLINE_COMMITTED_TOKENS {
                    buf[idx] = token;
                    *len += 1;
                } else {
                    let mut vec = Vec::with_capacity(INLINE_COMMITTED_TOKENS * 2);
                    vec.extend_from_slice(&buf[..]);
                    vec.push(token);
                    *self = Self::Spill(vec);
                }
            }
            Self::Spill(vec) => vec.push(token),
        }
    }

    pub fn as_slice(&self) -> &[u32] {
        match self {
            Self::Inline { buf, len } => &buf[..usize::from(*len)],
            Self::Spill(vec) => vec.as_slice(),
        }
    }
}

impl std::ops::Deref for CommittedTokens {
    type Target = [u32];

    fn deref(&self) -> &Self::Target {
        self.as_slice()
    }
}

impl From<Vec<u32>> for CommittedTokens {
    fn from(tokens: Vec<u32>) -> Self {
        if tokens.len() <= INLINE_COMMITTED_TOKENS {
            let mut buf = [0; INLINE_COMMITTED_TOKENS];
            buf[..tokens.len()].copy_from_slice(&tokens);
            Self::Inline {
                buf,
                len: tokens.len() as u8,
            }
        } else {
            Self::Spill(tokens)
        }
    }
}

impl Descriptor {
    /// Canonical geometry tuple shared across local layout checks and wire layout hashing.
    pub(crate) fn geometry_key(&self) -> [usize; 4] {
        [
            self.max_packed_rows,
            self.mask_words,
            self.commit_token_capacity,
            self.readiness_interval.map_or(0, |idx| idx + 1),
        ]
    }

    pub fn row_mask_index_bytes(&self) -> Option<usize> {
        self.max_packed_rows.checked_mul(size_of::<i32>())
    }

    pub fn mask_row_bytes(&self) -> Option<usize> {
        self.mask_words.checked_mul(size_of::<i32>())
    }

    pub fn masks_bytes(&self) -> Option<usize> {
        self.max_packed_rows.checked_mul(self.mask_row_bytes()?)
    }

    pub fn validate(&self, request_capacity: usize, completion_token_capacity: usize) -> Result<()> {
        if self.mailbox_buffer.is_empty()
            || self.row_mask_index_buffer.is_empty()
            || self.masks_buffer.is_empty()
            || self.ready_event.is_empty()
        {
            return Err(Error::execution(
                ExecutionError::Manifest,
                "grammar delivery requires nonempty buffer and event names",
            ));
        }
        if self.mailbox_buffer == self.row_mask_index_buffer
            || self.mailbox_buffer == self.masks_buffer
            || self.row_mask_index_buffer == self.masks_buffer
        {
            return Err(Error::execution(
                ExecutionError::Manifest,
                "grammar delivery buffers must be distinct",
            ));
        }
        if self.max_packed_rows == 0 || self.mask_words == 0 {
            return Err(Error::execution(
                ExecutionError::Manifest,
                "grammar delivery requires positive max_packed_rows and mask_words",
            ));
        }
        if self.commit_token_capacity < completion_token_capacity.max(1) {
            return Err(Error::execution(
                ExecutionError::Manifest,
                "grammar delivery commit_token_capacity is smaller than completion_token_capacity",
            ));
        }
        if mailbox_bytes(request_capacity, self.commit_token_capacity).is_none()
            || self.row_mask_index_bytes().is_none()
            || self.masks_bytes().is_none()
        {
            return Err(Error::execution(
                ExecutionError::Manifest,
                "grammar delivery staging extents overflow host address space",
            ));
        }
        if self
            .readiness_interval
            .is_some_and(|idx| idx >= crate::execution::MAX_READINESS_INTERVALS)
        {
            return Err(Error::execution(
                ExecutionError::Manifest,
                "grammar delivery readiness_interval exceeds maximum readiness intervals",
            ));
        }
        Ok(())
    }
}

/// Per-request grammar evaluator invoked asynchronously by `flare-grammar`.
pub trait GrammarEvaluator: Send + 'static {
    /// Advance the parser across committed tokens produced by an earlier step without
    /// recomputing intermediate masks.
    fn advance_committed(&mut self, tokens: &[u32]) -> Result<()>;

    /// Compute conditional bitmasks for `row_count` packed target rows given draft
    /// proposals `proposed[..row_count.saturating_sub(1)]`, writing `word_count`
    /// little-bit-order `i32` words per row starting at `word_offset`, then restore
    /// the parser to its pre-speculation committed state.
    ///
    /// Returns the number of reachable rows written (`1..=row_count`). Any trailing
    /// unreachable rows in `output` are zero-filled.
    fn compute_speculative_masks(
        &mut self,
        proposed: &[u32],
        row_count: usize,
        word_offset: usize,
        word_count: usize,
        output: &mut [i32],
    ) -> Result<usize>;

    /// Downcast helper for recovering concrete evaluator ownership on preemption.
    fn into_any(self: Box<Self>) -> Box<dyn Any + Send>;
}

/// Decoded per-lane mailbox record used by unit tests.
#[cfg(test)]
#[derive(Clone, Debug, PartialEq, Eq)]
struct DecodedLane {
    slot: usize,
    generation: u64,
    row_offset: usize,
    row_count: usize,
    last_commit_seq: u64,
    last_emitted: Vec<u32>,
    proposed: Vec<u32>,
}

/// Validated zero-allocation mailbox header geometry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct DecodedMailboxHeader {
    pub lane_count: usize,
    pub packed_rows: usize,
    pub stride: usize,
}

/// Validated zero-allocation view of one active lane inside the proposal mailbox.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct DecodedLaneSpan {
    pub slot: usize,
    pub generation: u64,
    pub row_offset: usize,
    pub row_count: usize,
    pub last_commit_seq: u64,
    pub emitted_start: usize,
    pub emitted_count: usize,
    pub proposed_start: usize,
    pub draft_count: usize,
}

/// Validate mailbox slice length and decode header counts without heap allocation.
pub(crate) fn decode_mailbox_header(
    words: &[i64],
    request_capacity: usize,
    max_packed_rows: usize,
    commit_token_capacity: usize,
) -> Option<DecodedMailboxHeader> {
    let required = mailbox_words(request_capacity, commit_token_capacity)?;
    if words.len() < required {
        return None;
    }
    let lane_count = usize::try_from(words[0]).ok()?;
    let packed_rows = usize::try_from(words[1]).ok()?;
    if lane_count > request_capacity || packed_rows > max_packed_rows {
        return None;
    }
    let stride = lane_stride_words(commit_token_capacity)?;
    Some(DecodedMailboxHeader {
        lane_count,
        packed_rows,
        stride,
    })
}

/// Validate and decode one lane record without heap allocation.
pub(crate) fn decode_mailbox_lane_at(
    words: &[i64],
    lane: usize,
    header: DecodedMailboxHeader,
    request_capacity: usize,
    commit_token_capacity: usize,
) -> Option<DecodedLaneSpan> {
    if lane >= header.lane_count {
        return None;
    }
    let base = MAILBOX_HEADER_WORDS.checked_add(lane.checked_mul(header.stride)?)?;
    let lane_end = base.checked_add(header.stride)?;
    if lane_end > words.len() {
        return None;
    }
    let slot = usize::try_from(words[base]).ok()?;
    if slot >= request_capacity {
        return None;
    }
    let generation = u64::try_from(words[base + 1]).ok()?;
    if generation == 0 {
        return None;
    }
    let row_offset = usize::try_from(words[base + 2]).ok()?;
    let row_count = usize::try_from(words[base + 3]).ok()?;
    let row_end = row_offset.checked_add(row_count)?;
    // A lane that finished on the preceding pipelined frame carries `row_count == 0`
    // (with `row_offset <= header.packed_rows`); only out-of-bounds spans are malformed.
    if row_count > commit_token_capacity || row_end > header.packed_rows {
        return None;
    }
    let last_commit_seq = u64::try_from(words[base + 4]).ok()?;
    let emitted_count = usize::try_from(words[base + 5]).ok()?;
    if emitted_count > commit_token_capacity {
        return None;
    }
    let emitted_start = base + LANE_HEADER_WORDS;
    let proposed_start = emitted_start + commit_token_capacity;
    let draft_count = row_count.saturating_sub(1);
    Some(DecodedLaneSpan {
        slot,
        generation,
        row_offset,
        row_count,
        last_commit_seq,
        emitted_start,
        emitted_count,
        proposed_start,
        draft_count,
    })
}

/// Decode active lane descriptors and token slices from an `i64` mailbox snapshot via
/// `decode_mailbox_into_scratch` for unit-test assertions.
#[cfg(test)]
fn decode_mailbox_lanes(
    words: &[i64],
    request_capacity: usize,
    max_packed_rows: usize,
    commit_token_capacity: usize,
) -> Result<(usize, Vec<DecodedLane>)> {
    let mut scratch = WorkerScratch::default();
    let packed_rows = decode_mailbox_into_scratch(
        words,
        request_capacity,
        max_packed_rows,
        commit_token_capacity,
        &mut scratch,
    )?;
    let lanes = scratch
        .lanes
        .iter()
        .map(|lane| DecodedLane {
            slot: lane.slot,
            generation: lane.generation,
            row_offset: lane.row_offset,
            row_count: lane.row_count,
            last_commit_seq: lane.last_commit_seq,
            last_emitted: scratch.emitted[lane.emitted_start..lane.emitted_start + lane.emitted_len]
                .to_vec(),
            proposed: scratch.proposed[lane.proposed_start..lane.proposed_start + lane.proposed_len]
                .to_vec(),
        })
        .collect();
    Ok((packed_rows, lanes))
}

struct SlotEntry {
    generation: u64,
    applied_commit_seq: u64,
    evaluator: Box<dyn GrammarEvaluator>,
    error: Option<Error>,
}

struct ScratchLane {
    slot: usize,
    generation: u64,
    row_offset: usize,
    row_count: usize,
    last_commit_seq: u64,
    emitted_start: usize,
    emitted_len: usize,
    proposed_start: usize,
    proposed_len: usize,
}

struct PlannedLane {
    lane_idx: usize,
    entry: SlotEntry,
    compact_base: usize,
    overflowed_dma: bool,
}

/// Reusable worker-owned buffers eliminating per-frame heap allocations on the
/// readiness-critical `flare-grammar` path.
#[derive(Default)]
struct WorkerScratch {
    lanes: Vec<ScratchLane>,
    emitted: Vec<u32>,
    proposed: Vec<u32>,
    planned: Vec<PlannedLane>,
    indices: Vec<i32>,
}

fn decode_mailbox_into_scratch(
    words: &[i64],
    request_capacity: usize,
    max_packed_rows: usize,
    commit_token_capacity: usize,
    scratch: &mut WorkerScratch,
) -> Result<usize> {
    let required = mailbox_words(request_capacity, commit_token_capacity).ok_or_else(|| {
        Error::execution(ExecutionError::Completion, "invalid grammar mailbox geometry")
    })?;
    if words.len() < required {
        return Err(Error::execution(
            ExecutionError::Completion,
            "grammar proposal mailbox slice is shorter than its contract",
        ));
    }
    let header = decode_mailbox_header(
        words,
        request_capacity,
        max_packed_rows,
        commit_token_capacity,
    )
    .ok_or_else(|| {
        Error::execution(ExecutionError::Completion, "invalid grammar mailbox header")
    })?;
    scratch.lanes.clear();
    scratch.emitted.clear();
    scratch.proposed.clear();
    for lane in 0..header.lane_count {
        let Some(span) = decode_mailbox_lane_at(
            words,
            lane,
            header,
            request_capacity,
            commit_token_capacity,
        ) else {
            return Err(Error::execution(
                ExecutionError::Completion,
                "malformed or out-of-bounds grammar mailbox lane record",
            ));
        };
        let emitted_start = scratch.emitted.len();
        for &raw in &words[span.emitted_start..span.emitted_start + span.emitted_count] {
            let tok = u32::try_from(raw).map_err(|_| {
                Error::execution(
                    ExecutionError::Completion,
                    "malformed emitted token in grammar mailbox lane record",
                )
            })?;
            scratch.emitted.push(tok);
        }
        let emitted_len = scratch.emitted.len() - emitted_start;
        let proposed_start = scratch.proposed.len();
        for &raw in &words[span.proposed_start..span.proposed_start + span.draft_count] {
            if let Ok(tok) = u32::try_from(raw) {
                scratch.proposed.push(tok);
            } else {
                // Invalid draft sentinel stops further speculation cleanly.
                break;
            }
        }
        let proposed_len = scratch.proposed.len() - proposed_start;
        scratch.lanes.push(ScratchLane {
            slot: span.slot,
            generation: span.generation,
            row_offset: span.row_offset,
            row_count: span.row_count,
            last_commit_seq: span.last_commit_seq,
            emitted_start,
            emitted_len,
            proposed_start,
            proposed_len,
        });
    }
    Ok(header.packed_rows)
}

#[allow(clippy::too_many_arguments)]
fn process_one_lane(
    item: &mut PlannedLane,
    last_commit_seq: u64,
    last_emitted: &[u32],
    proposed: &[u32],
    mask_slice: &mut [i32],
    indices: &mut [i32],
    effective_dma_rows: usize,
    mask_words: usize,
) {
    let count = indices.len();
    indices.fill(-1);
    if item.overflowed_dma {
        item.entry.error.get_or_insert_with(|| {
            Error::execution(
                ExecutionError::Completion,
                "constrained packed rows exceeded staged grammar DMA capacity",
            )
        });
        if effective_dma_rows > 0 {
            // Row 0 is reserved exclusively as an all-zero fail-closed fallback
            // whenever any lane overflows `effective_dma_rows`.
            indices.fill(0);
        }
        return;
    }
    if item.entry.error.is_some() {
        mask_slice.fill(0);
        for (r, slot_idx) in indices.iter_mut().enumerate() {
            *slot_idx = (item.compact_base + r) as i32;
        }
        return;
    }
    if last_commit_seq > item.entry.applied_commit_seq {
        if let Err(error) = item.entry.evaluator.advance_committed(last_emitted) {
            item.entry.error = Some(error);
            mask_slice.fill(0);
            for (r, slot_idx) in indices.iter_mut().enumerate() {
                *slot_idx = (item.compact_base + r) as i32;
            }
            return;
        }
        item.entry.applied_commit_seq = last_commit_seq;
    }
    match item.entry.evaluator.compute_speculative_masks(
        proposed,
        count,
        0,
        mask_words,
        mask_slice,
    ) {
        Ok(reachable) => {
            let reachable = reachable.min(count);
            let mut prev_slot: Option<(usize, i32)> = None;
            let last_reachable_idx =
                (reachable > 0).then(|| (item.compact_base + reachable - 1) as i32);
            for (r, slot_idx) in indices.iter_mut().enumerate() {
                if r >= reachable {
                    // Unreachable rows after an illegal or EOS draft alias the last reachable
                    // legal mask when row 0 succeeded (keeping target softmax finite for chain
                    // verification), or stay zeroed (compact_base + 0) when reachable == 0
                    // (stopped/error fail-closed).
                    *slot_idx = last_reachable_idx.unwrap_or(item.compact_base as i32);
                    continue;
                }
                let row_words = &mask_slice[r * mask_words..(r + 1) * mask_words];
                let prev_words = prev_slot
                    .map(|(prev_r, _)| &mask_slice[prev_r * mask_words..(prev_r + 1) * mask_words]);
                let mut all_ones = true;
                let mut matches_prev = prev_words.is_some();
                for (i, &w) in row_words.iter().enumerate() {
                    if all_ones && w != -1 {
                        all_ones = false;
                    }
                    if matches_prev && w != prev_words.unwrap()[i] {
                        matches_prev = false;
                    }
                    if !all_ones && !matches_prev {
                        break;
                    }
                }
                if all_ones {
                    // All vocabulary bits are permitted: skip device mask load.
                    *slot_idx = -1;
                    prev_slot = None;
                } else if matches_prev {
                    // Alias identical adjacent compact masks for GPU L2 locality.
                    *slot_idx = prev_slot.unwrap().1;
                } else {
                    let idx = (item.compact_base + r) as i32;
                    *slot_idx = idx;
                    prev_slot = Some((r, idx));
                }
            }
        }
        Err(error) => {
            item.entry.error = Some(error);
            mask_slice.fill(0);
            for (r, slot_idx) in indices.iter_mut().enumerate() {
                *slot_idx = (item.compact_base + r) as i32;
            }
        }
    }
}

fn evaluate_scratch_lanes(
    scratch: &mut WorkerScratch,
    slots: &mut [Option<SlotEntry>; REQUEST_LANES],
    row_mask_index: &mut [i32],
    compact_masks: &mut [i32],
    dma_rows: usize,
    mask_words: usize,
) {
    row_mask_index.fill(-1);
    scratch.planned.clear();

    let effective_dma_rows = if mask_words == 0 {
        0
    } else {
        dma_rows.min(compact_masks.len() / mask_words)
    };

    // Determine up front whether total matching rows exceed `effective_dma_rows`.
    // When overflow occurs and `effective_dma_rows > 0`, row 0 is reserved exclusively
    // as an all-zero fail-closed fallback so fitting peer lanes start at row 1 and
    // cannot overwrite the fallback mask.
    let mut seen_slots = 0u64;
    let mut total_matching_rows = 0usize;
    for lane in &scratch.lanes {
        if lane.row_count == 0
            || lane.slot >= REQUEST_LANES
            || (seen_slots & (1u64 << lane.slot)) != 0
        {
            continue;
        }
        let matches = slots[lane.slot]
            .as_ref()
            .is_some_and(|entry| entry.generation == lane.generation);
        if matches {
            seen_slots |= 1u64 << lane.slot;
            total_matching_rows = total_matching_rows.saturating_add(lane.row_count);
        }
    }

    let reserve_zero_row = total_matching_rows > effective_dma_rows && effective_dma_rows > 0;
    if reserve_zero_row {
        compact_masks[..mask_words].fill(0);
    }
    let mut cursor = usize::from(reserve_zero_row);
    let mut total_indices = 0usize;
    for (lane_idx, lane) in scratch.lanes.iter().enumerate() {
        if lane.row_count == 0 {
            continue;
        }
        let matches = slots
            .get(lane.slot)
            .and_then(Option::as_ref)
            .is_some_and(|entry| entry.generation == lane.generation);
        if !matches {
            continue;
        }
        let entry = slots[lane.slot].take().unwrap();
        let fits = cursor
            .checked_add(lane.row_count)
            .is_some_and(|end| end <= effective_dma_rows);
        let compact_base = if fits {
            let base = cursor;
            cursor += lane.row_count;
            base
        } else {
            0
        };
        total_indices += lane.row_count;
        scratch.planned.push(PlannedLane {
            lane_idx,
            entry,
            compact_base,
            overflowed_dma: !fits,
        });
    }

    if scratch.planned.is_empty() {
        return;
    }

    scratch.indices.clear();
    scratch.indices.resize(total_indices, -1);

    let lanes = &scratch.lanes;
    let emitted_buf = &scratch.emitted;
    let proposed_buf = &scratch.proposed;

    if scratch.planned.len() == 1 {
        let item = &mut scratch.planned[0];
        let lane = &lanes[item.lane_idx];
        let mask_slice = if item.overflowed_dma {
            &mut compact_masks[0..0]
        } else {
            let start = item.compact_base * mask_words;
            let end = (item.compact_base + lane.row_count) * mask_words;
            &mut compact_masks[start..end]
        };
        process_one_lane(
            item,
            lane.last_commit_seq,
            &emitted_buf[lane.emitted_start..lane.emitted_start + lane.emitted_len],
            &proposed_buf[lane.proposed_start..lane.proposed_start + lane.proposed_len],
            mask_slice,
            &mut scratch.indices[..lane.row_count],
            effective_dma_rows,
            mask_words,
        );
    } else {
        let mut rest_masks = compact_masks;
        let mut consumed_masks = 0usize;
        let mut rest_indices = scratch.indices.as_mut_slice();
        rayon::scope(|scope| {
            for item in &mut scratch.planned {
                let lane = &lanes[item.lane_idx];
                let (idx_slice, next_indices) = rest_indices.split_at_mut(lane.row_count);
                rest_indices = next_indices;
                let mask_slice = if item.overflowed_dma {
                    &mut [][..]
                } else {
                    let gap = (item.compact_base - consumed_masks) * mask_words;
                    let (_, after_gap) = rest_masks.split_at_mut(gap);
                    let len = lane.row_count * mask_words;
                    let (mine, tail) = after_gap.split_at_mut(len);
                    rest_masks = tail;
                    consumed_masks = item.compact_base + lane.row_count;
                    mine
                };
                let last_commit_seq = lane.last_commit_seq;
                let last_emitted =
                    &emitted_buf[lane.emitted_start..lane.emitted_start + lane.emitted_len];
                let proposed =
                    &proposed_buf[lane.proposed_start..lane.proposed_start + lane.proposed_len];
                scope.spawn(move |_| {
                    process_one_lane(
                        item,
                        last_commit_seq,
                        last_emitted,
                        proposed,
                        mask_slice,
                        idx_slice,
                        effective_dma_rows,
                        mask_words,
                    );
                });
            }
        });
    }

    let mut idx_cursor = 0usize;
    for item in scratch.planned.drain(..) {
        let lane = &scratch.lanes[item.lane_idx];
        let end = idx_cursor + lane.row_count;
        for (r, &idx) in scratch.indices[idx_cursor..end].iter().enumerate() {
            if let Some(dst) = row_mask_index.get_mut(lane.row_offset + r) {
                *dst = idx;
            }
        }
        idx_cursor = end;
        slots[lane.slot] = Some(item.entry);
    }
}

/// Core pure frame-processing routine shared by the live worker thread and deterministic CPU tests.
///
/// Advances each constrained lane's evaluator via depth-1 commit carryover when
/// `last_commit_seq > applied_commit_seq`, computes conditional speculative bitmasks
/// into compact staging rows, isolates per-slot evaluator errors by writing zero masks
/// (triggering GPU `INVALID_DISTRIBUTION` on that lane only), and populates `row_mask_index`.
#[cfg(test)]
fn evaluate_frame_lanes(
    lanes: &[DecodedLane],
    slots: &mut [Option<SlotEntry>; REQUEST_LANES],
    row_mask_index: &mut [i32],
    compact_masks: &mut [i32],
    dma_rows: usize,
    mask_words: usize,
) {
    let mut scratch = WorkerScratch::default();
    for lane in lanes {
        let emitted_start = scratch.emitted.len();
        scratch.emitted.extend_from_slice(&lane.last_emitted);
        let proposed_start = scratch.proposed.len();
        scratch.proposed.extend_from_slice(&lane.proposed);
        scratch.lanes.push(ScratchLane {
            slot: lane.slot,
            generation: lane.generation,
            row_offset: lane.row_offset,
            row_count: lane.row_count,
            last_commit_seq: lane.last_commit_seq,
            emitted_start,
            emitted_len: lane.last_emitted.len(),
            proposed_start,
            proposed_len: lane.proposed.len(),
        });
    }
    evaluate_scratch_lanes(
        &mut scratch,
        slots,
        row_mask_index,
        compact_masks,
        dma_rows,
        mask_words,
    );
}

struct Staging {
    row_mask_index: PinnedHost,
    masks: PinnedHost,
    ready: PinnedHost,
}

// SAFETY: `Staging` holds pinned CUDA host buffers whose lifetime is bounded by `Shared`
// and whose frame access is strictly serialized by `(frame_state, ready_flag, inputs_ready)`.
unsafe impl Send for Staging {}
unsafe impl Sync for Staging {}

#[derive(Default)]
struct FrameState {
    sequence: u64,
    generation: u32,
    dma_rows: usize,
    submitted_mask: usize,
    completed_mask: usize,
    /// True once rank zero queued `Command::ProcessFrame` onto `flare-grammar`.
    dispatched_worker: bool,
    /// True once `staging[frame].ready` has been released via remote `GRAMMAR`,
    /// fail-closed `abort_frame`, or `cancel()`.
    released_ready: bool,
    /// True once a multi-rank frame failed during enqueue and must reject late peers.
    aborted: bool,
    active: bool,
}

struct FrameTable {
    ranks: usize,
    frames: [FrameState; STAGING_FRAMES],
}

impl FrameTable {
    fn new(ranks: usize) -> Result<Self> {
        if ranks == 0 || ranks > MAX_RANKS {
            return Err(Error::execution(
                ExecutionError::Manifest,
                "grammar delivery rank count must lie in 1..=16",
            ));
        }
        Ok(Self {
            ranks,
            frames: std::array::from_fn(|_| FrameState::default()),
        })
    }

    fn all_ranks_mask(&self) -> usize {
        (1usize << self.ranks) - 1
    }

    fn validate_rank(&self, rank: usize) -> Result<()> {
        if rank >= self.ranks {
            return Err(Error::execution(
                ExecutionError::State,
                "grammar delivery rank index out of range",
            ));
        }
        Ok(())
    }

    fn validate_start(&self, rank: usize, sequence: u64) -> Result<()> {
        self.validate_rank(rank)?;
        let frame = sequence as usize % STAGING_FRAMES;
        let slot = &self.frames[frame];
        if slot.active {
            if slot.aborted {
                return Err(Error::execution(
                    ExecutionError::State,
                    "grammar delivery staging frame was aborted",
                ));
            }
            if slot.sequence == sequence && (slot.submitted_mask & (1usize << rank)) == 0 {
                return Ok(());
            }
            return Err(Error::execution(
                ExecutionError::State,
                "grammar delivery staging frame reused before prior submission finished",
            ));
        }
        Ok(())
    }

    fn begin_frame(
        &mut self,
        rank: usize,
        sequence: u64,
        resolve_dma_rows: impl FnOnce() -> usize,
    ) -> Result<(usize, u32, usize)> {
        self.validate_rank(rank)?;
        let frame = sequence as usize % STAGING_FRAMES;
        let slot = &mut self.frames[frame];
        if slot.active {
            if slot.aborted {
                return Err(Error::execution(
                    ExecutionError::State,
                    "grammar delivery staging frame was aborted",
                ));
            }
            if slot.sequence == sequence {
                if (slot.submitted_mask & (1usize << rank)) != 0 {
                    return Err(Error::execution(
                        ExecutionError::State,
                        "rank submitted grammar delivery staging frame twice",
                    ));
                }
                slot.submitted_mask |= 1usize << rank;
                return Ok((frame, slot.generation, slot.dma_rows));
            }
            return Err(Error::execution(
                ExecutionError::State,
                "grammar delivery staging frame reused before prior submission finished",
            ));
        }
        let next = slot.generation.wrapping_add(1);
        let generation = if next == 0 { 1 } else { next };
        let dma_rows = resolve_dma_rows();
        *slot = FrameState {
            sequence,
            generation,
            dma_rows,
            submitted_mask: 1usize << rank,
            completed_mask: 0,
            dispatched_worker: false,
            released_ready: false,
            aborted: false,
            active: true,
        };
        Ok((frame, generation, dma_rows))
    }

    /// Record an enqueue failure on `rank`. For single-rank frames, deactivates the slot so
    /// subsequent steps may proceed. For multi-rank frames, keeps the slot active and marked
    /// `aborted` so late-arriving peers fail closed without advancing `generation`, returning
    /// `(frame, generation, dma_rows)` when the caller must publish fail-closed staging to
    /// unblock peers that already queued `wait_value`.
    fn abort_frame(&mut self, rank: usize, sequence: u64) -> Option<(usize, u32, usize)> {
        if rank >= self.ranks {
            return None;
        }
        let frame = sequence as usize % STAGING_FRAMES;
        let slot = &mut self.frames[frame];
        if !slot.active || slot.sequence != sequence {
            return None;
        }
        slot.submitted_mask &= !(1usize << rank);
        if self.ranks == 1 {
            if slot.submitted_mask == 0 {
                slot.active = false;
            }
            return None;
        }
        slot.aborted = true;
        if slot.dma_rows > 0 && !slot.dispatched_worker && !slot.released_ready {
            slot.released_ready = true;
            Some((frame, slot.generation, slot.dma_rows))
        } else {
            None
        }
    }

    fn finish_frame(&mut self, rank: usize, sequence: u64) -> Result<()> {
        self.validate_rank(rank)?;
        let frame = sequence as usize % STAGING_FRAMES;
        let all_ranks = self.all_ranks_mask();
        let slot = &mut self.frames[frame];
        if !slot.active
            || slot.sequence != sequence
            || (slot.submitted_mask & (1usize << rank)) == 0
        {
            return Err(Error::execution(
                ExecutionError::State,
                "grammar delivery completion does not match its active staging frame",
            ));
        }
        if (slot.completed_mask & (1usize << rank)) != 0 {
            return Err(Error::execution(
                ExecutionError::State,
                "rank completed grammar delivery staging frame twice",
            ));
        }
        slot.completed_mask |= 1usize << rank;
        if slot.completed_mask == all_ranks {
            slot.active = false;
        }
        Ok(())
    }
}

fn apply_slot_register(
    slots: &mut [Option<SlotEntry>; REQUEST_LANES],
    request_capacity: usize,
    slot: usize,
    generation: u64,
    evaluator: Box<dyn GrammarEvaluator>,
) {
    if slot < request_capacity {
        slots[slot] = Some(SlotEntry {
            generation,
            applied_commit_seq: 0,
            evaluator,
            error: None,
        });
    }
}

fn apply_slot_confirm_committed(
    slots: &mut [Option<SlotEntry>; REQUEST_LANES],
    slot: usize,
    generation: u64,
    seq: u64,
    tokens: &[u32],
) {
    if let Some(entry) = slots.get_mut(slot).and_then(Option::as_mut)
        && entry.generation == generation
        && seq > entry.applied_commit_seq
        && entry.error.is_none()
    {
        if let Err(error) = entry.evaluator.advance_committed(tokens) {
            entry.error = Some(error);
        } else {
            entry.applied_commit_seq = seq;
        }
    }
}

fn apply_slot_unregister(
    slots: &mut [Option<SlotEntry>; REQUEST_LANES],
    slot: usize,
    generation: u64,
) {
    if let Some(entry) = slots.get(slot).and_then(Option::as_ref)
        && entry.generation == generation
    {
        slots[slot] = None;
    }
}

fn apply_slot_rekey(
    slots: &mut [Option<SlotEntry>; REQUEST_LANES],
    request_capacity: usize,
    slot: usize,
    old_generation: u64,
    new_generation: u64,
) -> std::result::Result<(), (Error, bool)> {
    if slot >= request_capacity || old_generation == 0 || new_generation == 0 {
        return Err((
            Error::execution(
                ExecutionError::State,
                "invalid slot or generation for grammar delivery rekey",
            ),
            false,
        ));
    }
    let Some(entry) = slots[slot].as_mut() else {
        return Err((
            Error::execution(
                ExecutionError::State,
                "async grammar evaluator missing during generation rekey",
            ),
            true,
        ));
    };
    if entry.generation != old_generation {
        return Err((
            Error::execution(
                ExecutionError::State,
                "async grammar generation mismatch during generation rekey",
            ),
            false,
        ));
    }
    if let Some(error) = entry.error.take() {
        slots[slot] = None;
        return Err((error, true));
    }
    entry.generation = new_generation;
    Ok(())
}

struct FrameJob {
    sequence: u64,
    frame: usize,
    generation: u32,
    mailbox_host: usize,
    mailbox_words: usize,
    dma_rows: usize,
}

enum Command {
    Register {
        slot: usize,
        generation: u64,
        evaluator: Box<dyn GrammarEvaluator>,
    },
    Rekey {
        slot: usize,
        old_generation: u64,
        new_generation: u64,
        reply: mpsc::SyncSender<std::result::Result<(), (Error, bool)>>,
    },
    ConfirmCommitted {
        slot: usize,
        generation: u64,
        seq: u64,
        tokens: CommittedTokens,
    },
    Unregister {
        slot: usize,
        generation: u64,
    },
    Take {
        slot: usize,
        generation: u64,
        reply: mpsc::SyncSender<(Option<(Box<dyn GrammarEvaluator>, Option<Error>)>, bool)>,
    },
    ProcessFrame(FrameJob),
    Shutdown,
}

/// Pre-encoded `GRAMMAR` wire payload forwarded from rank zero to multi-host peer ranks.
///
/// Encoding directly into one contiguous wire buffer in the grammar worker avoids
/// intermediate per-field allocations and a second memcpy on the coordinator thread.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct BroadcastFrame {
    pub sequence: u64,
    pub payload: Vec<u8>,
}

impl BroadcastFrame {
    pub(crate) fn encode(
        sequence: u64,
        dma_rows: usize,
        row_mask_index: &[u8],
        masks: &[u8],
    ) -> Self {
        let mut payload = Vec::with_capacity(32 + row_mask_index.len() + masks.len());
        payload.extend_from_slice(&sequence.to_le_bytes());
        payload.extend_from_slice(&(dma_rows as u64).to_le_bytes());
        payload.extend_from_slice(&(row_mask_index.len() as u64).to_le_bytes());
        payload.extend_from_slice(row_mask_index);
        payload.extend_from_slice(&(masks.len() as u64).to_le_bytes());
        payload.extend_from_slice(masks);
        Self { sequence, payload }
    }

    #[cfg(test)]
    pub(crate) fn decode(&self) -> (u64, usize, &[u8], &[u8]) {
        let p = &self.payload;
        let sequence = u64::from_le_bytes(p[0..8].try_into().unwrap());
        let dma_rows = u64::from_le_bytes(p[8..16].try_into().unwrap()) as usize;
        let rmi_len = u64::from_le_bytes(p[16..24].try_into().unwrap()) as usize;
        let rmi = &p[24..24 + rmi_len];
        let masks_off = 24 + rmi_len;
        let masks_len = u64::from_le_bytes(p[masks_off..masks_off + 8].try_into().unwrap()) as usize;
        let masks = &p[masks_off + 8..masks_off + 8 + masks_len];
        (sequence, dma_rows, rmi, masks)
    }
}

type BroadcastSink = Arc<Mutex<Option<(mpsc::Sender<BroadcastFrame>, Arc<AtomicBool>)>>>;

#[cfg(test)]
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct TestDeliveredFrame {
    pub sequence: u64,
    pub dma_rows: usize,
    pub row_mask_index: Vec<u8>,
    pub masks: Vec<u8>,
}

#[cfg(test)]
#[derive(Default)]
struct TestRemoteDelivery {
    delivered: Vec<TestDeliveredFrame>,
    cancelled_generations: Vec<(usize, u32)>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum StepPlan {
    Hinted(usize),
    Planned(usize),
}

/// Shared host controller and background `flare-grammar` worker for one rank group.
pub struct Controller {
    descriptor: Descriptor,
    request_capacity: usize,
    ranks: usize,
    remote_peer: bool,
    staging: Option<Arc<[Staging; STAGING_FRAMES]>>,
    unconstrained_index: Option<PinnedHost>,
    frames: Mutex<FrameTable>,
    step_plans: Mutex<HashMap<u64, StepPlan>>,
    broadcast_sink: BroadcastSink,
    #[cfg(test)]
    test_remote_delivery: Option<Arc<Mutex<TestRemoteDelivery>>>,
    slot_generations: Mutex<[u64; REQUEST_LANES]>,
    active_slots: AtomicU64,
    cancelled: Arc<AtomicBool>,
    sender: Mutex<Option<mpsc::Sender<Command>>>,
    worker: Mutex<Option<JoinHandle<()>>>,
}

// SAFETY: `unconstrained_index` is an immutable pinned host buffer read only by CUDA uploads.
unsafe impl Send for Controller {}
unsafe impl Sync for Controller {}

impl Drop for Controller {
    fn drop(&mut self) {
        self.cancel();
        if let Some(sender) = self.sender.lock().unwrap_or_else(|e| e.into_inner()).take() {
            let _ = sender.send(Command::Shutdown);
        }
        if let Some(handle) = self.worker.lock().unwrap_or_else(|e| e.into_inner()).take() {
            let _ = handle.join();
        }
    }
}

fn allocate_staging_buffers(
    descriptor: &Descriptor,
    context: usize,
    device: i32,
) -> Result<(Arc<[Staging; STAGING_FRAMES]>, PinnedHost)> {
    let stream = Stream::open(context, device)?;
    let index_bytes = descriptor.row_mask_index_bytes().unwrap();
    let masks_bytes = descriptor.masks_bytes().unwrap();
    let make_staging = || -> Result<Staging> {
        let mut row_mask_index = stream.mapped_host_buffer(index_bytes)?;
        for chunk in row_mask_index.bytes_mut().chunks_exact_mut(4) {
            chunk.copy_from_slice(&(-1i32).to_ne_bytes());
        }
        let mut masks = stream.mapped_host_buffer(masks_bytes)?;
        masks.bytes_mut().fill(0xff);
        let mut ready = stream.mapped_host_buffer(size_of::<u32>())?;
        ready.bytes_mut().fill(0);
        Ok(Staging {
            row_mask_index,
            masks,
            ready,
        })
    };
    let staging = Arc::new([make_staging()?, make_staging()?]);
    let mut unconstrained_index = stream.mapped_host_buffer(index_bytes)?;
    for chunk in unconstrained_index.bytes_mut().chunks_exact_mut(4) {
        chunk.copy_from_slice(&(-1i32).to_ne_bytes());
    }
    Ok((staging, unconstrained_index))
}

impl Controller {
    /// Allocate two-frame pinned staging buffers and spawn the `flare-grammar` worker thread
    /// for a single local rank.
    pub fn new(
        descriptor: Descriptor,
        request_capacity: usize,
        completion_token_capacity: usize,
        context: usize,
        device: i32,
    ) -> Result<Arc<Self>> {
        Self::new_with_ranks(
            descriptor,
            request_capacity,
            completion_token_capacity,
            1,
            context,
            device,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn from_parts(
        descriptor: Descriptor,
        request_capacity: usize,
        ranks: usize,
        remote_peer: bool,
        staging: Option<Arc<[Staging; STAGING_FRAMES]>>,
        unconstrained_index: Option<PinnedHost>,
        frames: FrameTable,
        broadcast_sink: BroadcastSink,
        cancelled: Arc<AtomicBool>,
        sender: Option<mpsc::Sender<Command>>,
        worker: Option<JoinHandle<()>>,
        #[cfg(test)] test_remote_delivery: Option<Arc<Mutex<TestRemoteDelivery>>>,
    ) -> Arc<Self> {
        Arc::new(Self {
            descriptor,
            request_capacity,
            ranks,
            remote_peer,
            staging,
            unconstrained_index,
            frames: Mutex::new(frames),
            step_plans: Mutex::new(HashMap::new()),
            broadcast_sink,
            #[cfg(test)]
            test_remote_delivery,
            slot_generations: Mutex::new([0; REQUEST_LANES]),
            active_slots: AtomicU64::new(0),
            cancelled,
            sender: Mutex::new(sender),
            worker: Mutex::new(worker),
        })
    }

    /// Allocate two-frame portable pinned staging buffers and spawn one `flare-grammar` worker
    /// shared across `ranks` local tensor-parallel GPUs.
    pub fn new_with_ranks(
        descriptor: Descriptor,
        request_capacity: usize,
        completion_token_capacity: usize,
        ranks: usize,
        context: usize,
        device: i32,
    ) -> Result<Arc<Self>> {
        descriptor.validate(request_capacity, completion_token_capacity)?;
        let frames = FrameTable::new(ranks)?;
        let (staging, unconstrained_index) = allocate_staging_buffers(&descriptor, context, device)?;
        let cancelled = Arc::new(AtomicBool::new(false));
        let broadcast_sink: BroadcastSink = Arc::new(Mutex::new(None));
        let (sender, receiver) = mpsc::channel();
        let worker_staging = Some(Arc::clone(&staging));
        let worker_cancelled = Arc::clone(&cancelled);
        let worker_broadcast = Arc::clone(&broadcast_sink);
        let worker_descriptor = descriptor.clone();
        let worker = thread::Builder::new()
            .name("flare-grammar".into())
            .spawn(move || {
                run_grammar_worker(
                    receiver,
                    worker_staging,
                    worker_cancelled,
                    worker_broadcast,
                    worker_descriptor,
                    request_capacity,
                );
            })
            .map_err(|error| {
                ExecutionError::Worker(Failure::caused_by(
                    format!("cannot start flare-grammar worker: {error}"),
                    error,
                ))
            })?;
        Ok(Self::from_parts(
            descriptor,
            request_capacity,
            ranks,
            false,
            Some(staging),
            Some(unconstrained_index),
            frames,
            broadcast_sink,
            cancelled,
            Some(sender),
            Some(worker),
            #[cfg(test)]
            None,
        ))
    }

    /// Allocate two-frame pinned staging buffers for a multi-host peer rank that receives
    /// evaluated compact masks over the rank control channel from rank zero.
    pub fn new_remote_peer(
        descriptor: Descriptor,
        request_capacity: usize,
        completion_token_capacity: usize,
        context: usize,
        device: i32,
    ) -> Result<Arc<Self>> {
        descriptor.validate(request_capacity, completion_token_capacity)?;
        let frames = FrameTable::new(1)?;
        let (staging, unconstrained_index) = allocate_staging_buffers(&descriptor, context, device)?;
        Ok(Self::from_parts(
            descriptor,
            request_capacity,
            1,
            true,
            Some(staging),
            Some(unconstrained_index),
            frames,
            Arc::new(Mutex::new(None)),
            Arc::new(AtomicBool::new(false)),
            None,
            None,
            #[cfg(test)]
            None,
        ))
    }

    #[cfg(test)]
    pub(crate) fn new_for_test(
        descriptor: Descriptor,
        request_capacity: usize,
        completion_token_capacity: usize,
    ) -> Result<Arc<Self>> {
        Self::new_for_test_with_ranks(descriptor, request_capacity, completion_token_capacity, 1)
    }

    #[cfg(test)]
    pub(crate) fn new_for_test_with_ranks(
        descriptor: Descriptor,
        request_capacity: usize,
        completion_token_capacity: usize,
        ranks: usize,
    ) -> Result<Arc<Self>> {
        descriptor.validate(request_capacity, completion_token_capacity)?;
        let frames = FrameTable::new(ranks)?;
        let cancelled = Arc::new(AtomicBool::new(false));
        let broadcast_sink: BroadcastSink = Arc::new(Mutex::new(None));
        let (sender, receiver) = mpsc::channel();
        let worker_cancelled = Arc::clone(&cancelled);
        let worker_broadcast = Arc::clone(&broadcast_sink);
        let worker_descriptor = descriptor.clone();
        let worker = thread::Builder::new()
            .name("flare-grammar-test".into())
            .spawn(move || {
                run_grammar_worker(
                    receiver,
                    None,
                    worker_cancelled,
                    worker_broadcast,
                    worker_descriptor,
                    request_capacity,
                );
            })
            .map_err(|error| {
                ExecutionError::Worker(Failure::caused_by(
                    format!("cannot start flare-grammar worker: {error}"),
                    error,
                ))
            })?;
        Ok(Self::from_parts(
            descriptor,
            request_capacity,
            ranks,
            false,
            None,
            None,
            frames,
            broadcast_sink,
            cancelled,
            Some(sender),
            Some(worker),
            Some(Arc::new(Mutex::new(TestRemoteDelivery::default()))),
        ))
    }

    #[cfg(test)]
    pub(crate) fn new_remote_peer_for_test(
        descriptor: Descriptor,
        request_capacity: usize,
        completion_token_capacity: usize,
    ) -> Result<Arc<Self>> {
        descriptor.validate(request_capacity, completion_token_capacity)?;
        let frames = FrameTable::new(1)?;
        Ok(Self::from_parts(
            descriptor,
            request_capacity,
            1,
            true,
            None,
            None,
            frames,
            Arc::new(Mutex::new(None)),
            Arc::new(AtomicBool::new(false)),
            None,
            None,
            Some(Arc::new(Mutex::new(TestRemoteDelivery::default()))),
        ))
    }

    pub(crate) fn rank_count(&self) -> usize {
        self.ranks
    }

    pub(crate) fn is_remote_peer(&self) -> bool {
        self.remote_peer
    }

    pub(crate) fn attach_remote_broadcast(&self) -> (mpsc::Receiver<BroadcastFrame>, Arc<AtomicBool>) {
        let (tx, rx) = mpsc::channel();
        let ready = Arc::new(AtomicBool::new(false));
        let mut sink = self
            .broadcast_sink
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        *sink = Some((tx, Arc::clone(&ready)));
        (rx, ready)
    }

    #[cfg(test)]
    pub(crate) fn emit_test_broadcast(&self, frame: BroadcastFrame) {
        emit_broadcast_frame(&self.broadcast_sink, frame);
    }

    #[cfg(test)]
    pub(crate) fn test_is_cancelled(&self) -> bool {
        self.cancelled.load(Ordering::Acquire)
    }

    #[cfg(test)]
    pub(crate) fn test_begin_frame(
        &self,
        rank: usize,
        sequence: u64,
        fallback_packed_rows: usize,
    ) -> Result<(usize, u32, usize)> {
        self.begin_frame(rank, sequence, fallback_packed_rows)
    }

    #[cfg(test)]
    pub(crate) fn test_finish_frame(&self, rank: usize, sequence: u64) -> Result<()> {
        self.finish_frame(rank, sequence)
    }

    #[cfg(test)]
    pub(crate) fn test_delivered_remote_frames(&self) -> Vec<TestDeliveredFrame> {
        self.test_remote_delivery
            .as_ref()
            .map(|d| d.lock().unwrap_or_else(|e| e.into_inner()).delivered.clone())
            .unwrap_or_default()
    }

    #[cfg(test)]
    pub(crate) fn test_cancelled_remote_generations(&self) -> Vec<(usize, u32)> {
        self.test_remote_delivery
            .as_ref()
            .map(|d| {
                d.lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .cancelled_generations
                    .clone()
            })
            .unwrap_or_default()
    }

    pub fn descriptor(&self) -> &Descriptor {
        &self.descriptor
    }

    pub fn request_capacity(&self) -> usize {
        self.request_capacity
    }

    /// Bitmask of physical slots currently registered with an async grammar evaluator.
    pub fn active_slot_mask(&self) -> u64 {
        self.active_slots.load(Ordering::Acquire)
    }

    /// Register a request's grammar evaluator before submitting its first graph frame.
    pub fn register_slot(
        &self,
        slot: usize,
        generation: u64,
        evaluator: Box<dyn GrammarEvaluator>,
    ) -> Result<()> {
        if slot >= self.request_capacity || generation == 0 {
            return Err(Error::execution(
                ExecutionError::State,
                "invalid slot or generation for grammar delivery registration",
            ));
        }
        let mut gens = self
            .slot_generations
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let prev_gen = gens[slot];
        gens[slot] = generation;
        self.active_slots
            .fetch_or(1u64 << slot, Ordering::Release);
        if let Err(error) = self.send(Command::Register {
            slot,
            generation,
            evaluator,
        }) {
            gens[slot] = prev_gen;
            if prev_gen == 0 {
                self.active_slots
                    .fetch_and(!(1u64 << slot), Ordering::Release);
            }
            return Err(error);
        }
        Ok(())
    }

    /// Atomically advance a registered slot's generation (for example, across a conditioned-window
    /// restore that increments the request handle's generation while idle).
    pub fn rekey_slot(
        &self,
        slot: usize,
        old_generation: u64,
        new_generation: u64,
    ) -> Result<()> {
        if slot >= self.request_capacity || old_generation == 0 || new_generation == 0 {
            return Err(Error::execution(
                ExecutionError::State,
                "invalid slot or generation for grammar delivery rekey",
            ));
        }
        let (reply_tx, reply_rx) = mpsc::sync_channel(1);
        if let Err(error) = self.send(Command::Rekey {
            slot,
            old_generation,
            new_generation,
            reply: reply_tx,
        }) {
            let mut gens = self
                .slot_generations
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            if gens[slot] == old_generation {
                gens[slot] = 0;
                self.active_slots
                    .fetch_and(!(1u64 << slot), Ordering::Release);
            }
            return Err(error);
        }
        match reply_rx.recv() {
            Ok(Ok(())) => {
                let mut gens = self
                    .slot_generations
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
                gens[slot] = new_generation;
                self.active_slots
                    .fetch_or(1u64 << slot, Ordering::Release);
                Ok(())
            }
            Ok(Err((error, cleared))) => {
                if cleared {
                    let mut gens = self
                        .slot_generations
                        .lock()
                        .unwrap_or_else(|e| e.into_inner());
                    gens[slot] = 0;
                    self.active_slots
                        .fetch_and(!(1u64 << slot), Ordering::Release);
                }
                Err(error)
            }
            Err(error) => {
                let mut gens = self
                    .slot_generations
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
                if gens[slot] == old_generation {
                    gens[slot] = 0;
                    self.active_slots
                        .fetch_and(!(1u64 << slot), Ordering::Release);
                }
                Err(ExecutionError::Worker(Failure::caused_by(
                    "flare-grammar worker exited during slot generation rekey",
                    error,
                ))
                .into())
            }
        }
    }

    /// Asynchronously record committed tokens after frame completion so slots that skip
    /// subsequent steps remain synchronized with emitted output.
    pub fn confirm_committed(
        &self,
        slot: usize,
        generation: u64,
        seq: u64,
        tokens: impl Into<CommittedTokens>,
    ) -> Result<()> {
        if slot >= self.request_capacity {
            return Ok(());
        }
        self.send(Command::ConfirmCommitted {
            slot,
            generation,
            seq,
            tokens: tokens.into(),
        })
    }

    /// Drop the slot's registered grammar evaluator once the request retires.
    pub fn unregister_slot(&self, slot: usize, generation: u64) {
        if slot < self.request_capacity {
            let mut gens = self
                .slot_generations
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            if gens[slot] == generation {
                gens[slot] = 0;
                self.active_slots
                    .fetch_and(!(1u64 << slot), Ordering::Release);
            }
            let _ = self.send(Command::Unregister { slot, generation });
        }
    }

    /// Synchronously reclaim the slot's evaluator (for example, on preemption/readmission).
    /// Callers must ensure no graph frames referencing `(slot, generation)` remain in flight.
    pub fn take_slot(
        &self,
        slot: usize,
        generation: u64,
    ) -> Result<Option<(Box<dyn GrammarEvaluator>, Option<Error>)>> {
        if slot >= self.request_capacity {
            return Ok(None);
        }
        let (reply_tx, reply_rx) = mpsc::sync_channel(1);
        if let Err(error) = self.send(Command::Take {
            slot,
            generation,
            reply: reply_tx,
        }) {
            let mut gens = self
                .slot_generations
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            if gens[slot] == generation {
                gens[slot] = 0;
                self.active_slots
                    .fetch_and(!(1u64 << slot), Ordering::Release);
            }
            return Err(error);
        }
        match reply_rx.recv() {
            Ok((taken, slot_empty)) => {
                if slot_empty {
                    let mut gens = self
                        .slot_generations
                        .lock()
                        .unwrap_or_else(|e| e.into_inner());
                    if gens[slot] == generation || taken.is_some() {
                        gens[slot] = 0;
                        self.active_slots
                            .fetch_and(!(1u64 << slot), Ordering::Release);
                    }
                }
                Ok(taken)
            }
            Err(error) => {
                let mut gens = self
                    .slot_generations
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
                if gens[slot] == generation {
                    gens[slot] = 0;
                    self.active_slots
                        .fetch_and(!(1u64 << slot), Ordering::Release);
                }
                Err(ExecutionError::Worker(Failure::caused_by(
                    "flare-grammar worker exited during slot reclamation",
                    error,
                ))
                .into())
            }
        }
    }

    /// Supply the exact upper bound on constrained packed rows for `sequence` right before
    /// `submit_step`, allowing unconstrained frames to bypass CPU wakeup and DMA entirely.
    pub fn stage_step_hint(&self, sequence: u64, constrained_rows: usize) {
        let mut plans = self.step_plans.lock().unwrap_or_else(|e| e.into_inner());
        plans.insert(
            sequence,
            StepPlan::Hinted(constrained_rows.min(self.descriptor.max_packed_rows)),
        );
    }

    /// Remove an unused step hint when submission returns `Ok(None)` or fails before launch.
    pub fn clear_step_hint(&self, sequence: u64) {
        let mut plans = self.step_plans.lock().unwrap_or_else(|e| e.into_inner());
        plans.remove(&sequence);
    }

    /// Resolve and record the exact `dma_rows` for a distributed commit before broadcasting
    /// `COMMIT` to multi-host peers so rank zero and every peer agree on the DMA row count.
    pub(crate) fn plan_remote_step(&self, sequence: u64, fallback_packed_rows: usize) -> usize {
        let mut plans = self.step_plans.lock().unwrap_or_else(|e| e.into_inner());
        let dma_rows = self.resolve_step_hint_locked(&mut plans, sequence, fallback_packed_rows);
        plans.insert(sequence, StepPlan::Planned(dma_rows));
        dma_rows
    }

    fn take_step_hint(&self, sequence: u64, fallback_packed_rows: usize) -> usize {
        let mut plans = self.step_plans.lock().unwrap_or_else(|e| e.into_inner());
        self.resolve_step_hint_locked(&mut plans, sequence, fallback_packed_rows)
    }

    fn resolve_step_hint_locked(
        &self,
        plans: &mut HashMap<u64, StepPlan>,
        sequence: u64,
        fallback_packed_rows: usize,
    ) -> usize {
        match plans.remove(&sequence) {
            Some(StepPlan::Planned(rows) | StepPlan::Hinted(rows)) => rows,
            None if self.active_slot_mask() == 0 => 0,
            None => fallback_packed_rows.min(self.descriptor.max_packed_rows),
        }
    }

    /// Copy rank zero's evaluated compact grammar masks into this peer's active staging frame
    /// and release the mapped ready flag awaited by the peer GPU transfer stream.
    pub(crate) fn deliver_remote_frame(
        &self,
        sequence: u64,
        dma_rows: usize,
        row_mask_index: &[u8],
        masks: &[u8],
    ) -> Result<()> {
        if !self.remote_peer {
            return Err(Error::execution(
                ExecutionError::State,
                "remote grammar delivery arrived on a non-peer controller",
            ));
        }
        let expected_index = self.descriptor.row_mask_index_bytes().unwrap();
        let expected_masks = dma_rows
            .checked_mul(self.descriptor.mask_row_bytes().unwrap())
            .ok_or_else(|| {
                Error::execution(
                    ExecutionError::State,
                    "remote grammar mask payload size overflow",
                )
            })?;
        if dma_rows == 0
            || dma_rows > self.descriptor.max_packed_rows
            || row_mask_index.len() != expected_index
            || masks.len() != expected_masks
        {
            return Err(Error::execution(
                ExecutionError::State,
                "remote grammar payload geometry differs from descriptor",
            ));
        }
        let frame = sequence as usize % STAGING_FRAMES;
        let mut table = self.frames.lock().unwrap_or_else(|e| e.into_inner());
        let slot = &mut table.frames[frame];
        if !slot.active
            || slot.sequence != sequence
            || slot.dma_rows != dma_rows
            || slot.released_ready
        {
            return Err(Error::execution(
                ExecutionError::State,
                "remote grammar payload does not match an active pending peer frame",
            ));
        }
        let generation = slot.generation;
        if let Some(frames) = self.staging.as_ref() {
            let staging = &frames[frame];
            // SAFETY: The staging frame is active for `sequence`, its GPU `wait_value` has not
            // been released yet, and `self.frames` serializes publication against `cancel()`.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    row_mask_index.as_ptr(),
                    staging.row_mask_index.address() as *mut u8,
                    expected_index,
                );
                std::ptr::copy_nonoverlapping(
                    masks.as_ptr(),
                    staging.masks.address() as *mut u8,
                    expected_masks,
                );
            }
            publish_staging_ready(staging, generation);
        }
        #[cfg(test)]
        if let Some(delivery) = &self.test_remote_delivery {
            delivery
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .delivered
                .push(TestDeliveredFrame {
                    sequence,
                    dma_rows,
                    row_mask_index: row_mask_index.to_vec(),
                    masks: masks.to_vec(),
                });
        }
        slot.released_ready = true;
        Ok(())
    }

    pub(crate) fn has_pending_remote_frame(&self) -> bool {
        if !self.remote_peer {
            return false;
        }
        let table = self.frames.lock().unwrap_or_else(|e| e.into_inner());
        table
            .frames
            .iter()
            .any(|slot| slot.active && slot.dma_rows > 0 && !slot.released_ready)
    }

    fn send(&self, command: Command) -> Result<()> {
        let guard = self.sender.lock().unwrap_or_else(|e| e.into_inner());
        let sender = guard.as_ref().ok_or_else(|| {
            Error::execution(ExecutionError::Closed, "flare-grammar worker is closed")
        })?;
        sender.send(command).map_err(|_| {
            Error::execution(
                ExecutionError::Worker,
                "flare-grammar worker channel disconnected",
            )
        })
    }

    fn release_fail_closed_locked(&self, frame: usize, generation: u32, dma_rows: usize) {
        if let Some(frames) = self.staging.as_ref() {
            write_fail_closed_staging(&frames[frame], &self.descriptor, dma_rows);
            publish_staging_ready(&frames[frame], generation);
        }
        #[cfg(test)]
        if let Some(delivery) = &self.test_remote_delivery {
            delivery
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .cancelled_generations
                .push((frame, generation));
        }
    }

    /// Atomically validate and dispatch `Command::ProcessFrame` under `self.frames` so
    /// concurrent `cancel()` never races with worker staging publication.
    fn dispatch_worker_frame(&self, job: FrameJob) -> Result<()> {
        let mut table = self.frames.lock().unwrap_or_else(|e| e.into_inner());
        let slot = &mut table.frames[job.frame];
        if self.cancelled.load(Ordering::Acquire)
            || !slot.active
            || slot.sequence != job.sequence
            || slot.aborted
            || slot.released_ready
        {
            if slot.active && slot.sequence == job.sequence && slot.dma_rows > 0 && !slot.released_ready {
                let (gen_val, rows) = (slot.generation, slot.dma_rows);
                slot.released_ready = true;
                if self.ranks > 1 {
                    slot.aborted = true;
                }
                self.release_fail_closed_locked(job.frame, gen_val, rows);
            }
            return Err(Error::execution(
                ExecutionError::Closed,
                "grammar delivery cancelled before worker dispatch",
            ));
        }
        let frame = job.frame;
        match self.send(Command::ProcessFrame(job)) {
            Ok(()) => {
                slot.dispatched_worker = true;
                Ok(())
            }
            Err(error) => {
                if !slot.released_ready {
                    let (gen_val, rows) = (slot.generation, slot.dma_rows);
                    slot.released_ready = true;
                    if self.ranks > 1 {
                        slot.aborted = true;
                    }
                    self.release_fail_closed_locked(frame, gen_val, rows);
                }
                Err(error)
            }
        }
    }

    pub fn cancel(&self) {
        self.cancelled.store(true, Ordering::SeqCst);
        let mut table = self.frames.lock().unwrap_or_else(|e| e.into_inner());
        for (frame, slot) in table.frames.iter_mut().enumerate() {
            if slot.active
                && slot.dma_rows > 0
                && !slot.released_ready
                && (self.remote_peer || !slot.dispatched_worker)
            {
                let (gen_val, rows) = (slot.generation, slot.dma_rows);
                slot.released_ready = true;
                if self.ranks > 1 {
                    slot.aborted = true;
                }
                self.release_fail_closed_locked(frame, gen_val, rows);
            }
        }
    }

    fn validate_start(&self, rank: usize, sequence: u64) -> Result<()> {
        let table = self.frames.lock().unwrap_or_else(|e| e.into_inner());
        if self.cancelled.load(Ordering::Acquire) {
            return Err(Error::execution(
                ExecutionError::Closed,
                "grammar delivery controller is cancelled",
            ));
        }
        table.validate_start(rank, sequence)
    }

    fn begin_frame(
        &self,
        rank: usize,
        sequence: u64,
        fallback_packed_rows: usize,
    ) -> Result<(usize, u32, usize)> {
        let mut table = self.frames.lock().unwrap_or_else(|e| e.into_inner());
        if self.cancelled.load(Ordering::Acquire) {
            return Err(Error::execution(
                ExecutionError::Closed,
                "grammar delivery controller is cancelled",
            ));
        }
        table.begin_frame(rank, sequence, || {
            self.take_step_hint(sequence, fallback_packed_rows)
        })
    }

    fn abort_frame(&self, rank: usize, sequence: u64) {
        let mut table = self.frames.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((frame, generation, dma_rows)) = table.abort_frame(rank, sequence) {
            self.release_fail_closed_locked(frame, generation, dma_rows);
        }
    }

    fn finish_frame(&self, rank: usize, sequence: u64) -> Result<()> {
        self.frames
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .finish_frame(rank, sequence)
    }
}

fn maybe_broadcast_staging(
    sink: &BroadcastSink,
    staging: &Staging,
    descriptor: &Descriptor,
    sequence: u64,
    dma_rows: usize,
) {
    let guard = sink.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((tx, ready)) = guard.as_ref() {
        let frame = copy_staging_to_broadcast(staging, descriptor, sequence, dma_rows);
        let _ = tx.send(frame);
        ready.store(true, Ordering::SeqCst);
    }
}

#[cfg(test)]
fn emit_broadcast_frame(sink: &BroadcastSink, frame: BroadcastFrame) {
    let guard = sink.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((tx, ready)) = guard.as_ref() {
        let _ = tx.send(frame);
        ready.store(true, Ordering::SeqCst);
    }
}

fn copy_staging_to_broadcast(
    staging: &Staging,
    descriptor: &Descriptor,
    sequence: u64,
    dma_rows: usize,
) -> BroadcastFrame {
    let index_bytes = descriptor.row_mask_index_bytes().unwrap();
    let mask_bytes = dma_rows * descriptor.mask_row_bytes().unwrap();
    let row_mask_index = unsafe {
        std::slice::from_raw_parts(staging.row_mask_index.address() as *const u8, index_bytes)
    };
    let masks = unsafe {
        std::slice::from_raw_parts(staging.masks.address() as *const u8, mask_bytes)
    };
    BroadcastFrame::encode(sequence, dma_rows, row_mask_index, masks)
}

fn run_grammar_worker(
    receiver: mpsc::Receiver<Command>,
    staging: Option<Arc<[Staging; STAGING_FRAMES]>>,
    cancelled: Arc<AtomicBool>,
    broadcast_sink: BroadcastSink,
    descriptor: Descriptor,
    request_capacity: usize,
) {
    let mut slots: [Option<SlotEntry>; REQUEST_LANES] = std::array::from_fn(|_| None);
    let mut scratch = WorkerScratch::default();
    while let Ok(command) = receiver.recv() {
        match command {
            Command::Register {
                slot,
                generation,
                evaluator,
            } => {
                apply_slot_register(&mut slots, request_capacity, slot, generation, evaluator);
            }
            Command::Rekey {
                slot,
                old_generation,
                new_generation,
                reply,
            } => {
                let result = apply_slot_rekey(
                    &mut slots,
                    request_capacity,
                    slot,
                    old_generation,
                    new_generation,
                );
                let _ = reply.send(result);
            }
            Command::ConfirmCommitted {
                slot,
                generation,
                seq,
                tokens,
            } => {
                apply_slot_confirm_committed(&mut slots, slot, generation, seq, &tokens);
            }
            Command::Unregister { slot, generation } => {
                apply_slot_unregister(&mut slots, slot, generation);
            }
            Command::Take {
                slot,
                generation,
                reply,
            } => {
                let taken = slots
                    .get(slot)
                    .and_then(Option::as_ref)
                    .is_some_and(|entry| entry.generation == generation)
                    .then(|| slots[slot].take())
                    .flatten()
                    .map(|entry| (entry.evaluator, entry.error));
                let slot_empty = slots.get(slot).is_none_or(Option::is_none);
                let _ = reply.send((taken, slot_empty));
            }
            Command::ProcessFrame(job) => {
                if let Some(frames) = staging.as_ref() {
                    process_frame_job(
                        &job,
                        &mut slots,
                        &mut scratch,
                        &frames[job.frame],
                        &cancelled,
                        &broadcast_sink,
                        &descriptor,
                        request_capacity,
                    );
                }
            }
            Command::Shutdown => break,
        }
    }
}

fn publish_staging_ready(staging: &Staging, generation: u32) {
    std::sync::atomic::fence(Ordering::Release);
    let flag_ptr = staging.ready.address() as *const AtomicU32;
    // SAFETY: `staging.ready` is a 4-byte aligned mapped-host allocation owned by `Shared`
    // for the full worker lifetime.
    unsafe { &*flag_ptr }.store(generation, Ordering::Release);
}

fn write_fail_closed_staging(staging: &Staging, descriptor: &Descriptor, dma_rows: usize) {
    let index_slice = unsafe {
        std::slice::from_raw_parts_mut(
            staging.row_mask_index.address() as *mut i32,
            descriptor.max_packed_rows,
        )
    };
    if dma_rows > 0 {
        let compact_masks = unsafe {
            std::slice::from_raw_parts_mut(
                staging.masks.address() as *mut i32,
                descriptor.max_packed_rows * descriptor.mask_words,
            )
        };
        if compact_masks.len() >= descriptor.mask_words {
            compact_masks[..descriptor.mask_words].fill(0);
            index_slice.fill(0);
        } else {
            index_slice.fill(-1);
        }
    } else {
        index_slice.fill(-1);
    }
}

/// Spin-wait for the GPU mailbox publication flag to reach `target`, checking `cancelled`
/// before every flag load so a pre-cancelled worker never dereferences `flag_ptr`.
///
/// Returns `true` when `target` is observed and `false` if cancelled first.
///
/// # Safety
/// Whenever `cancelled` is `false`, `flag_ptr` must be valid for aligned atomic `i64` reads.
unsafe fn wait_for_mailbox_flag(
    flag_ptr: *const AtomicI64,
    target: i64,
    cancelled: &AtomicBool,
) -> bool {
    let mut spins = 0u32;
    loop {
        if cancelled.load(Ordering::Acquire) {
            return false;
        }
        if unsafe { (*flag_ptr).load(Ordering::Acquire) } == target {
            return true;
        }
        spins = spins.saturating_add(1);
        if spins < 1024 {
            std::hint::spin_loop();
        } else if spins < 4096 {
            thread::yield_now();
        } else {
            thread::sleep(Duration::from_micros(10));
        }
    }
}

fn process_frame_job(
    job: &FrameJob,
    slots: &mut [Option<SlotEntry>; REQUEST_LANES],
    scratch: &mut WorkerScratch,
    staging: &Staging,
    cancelled: &AtomicBool,
    broadcast_sink: &BroadcastSink,
    descriptor: &Descriptor,
    request_capacity: usize,
) {
    let flag_ptr = (job.mailbox_host + (job.mailbox_words - 1) * size_of::<i64>()) as *const AtomicI64;
    let target = job.sequence as i64;
    // SAFETY: `job.mailbox_host` remains mapped while `flare-grammar` is live and uncancelled.
    if !unsafe { wait_for_mailbox_flag(flag_ptr, target, cancelled) } {
        // Always release staging on cancellation so `transfer.stream` drains cleanly,
        // failing closed to zeroed row 0 whenever DMA rows are staged.
        write_fail_closed_staging(staging, descriptor, job.dma_rows);
        publish_staging_ready(staging, job.generation);
        maybe_broadcast_staging(broadcast_sink, staging, descriptor, job.sequence, job.dma_rows);
        return;
    }

    // SAFETY: The GPU published `flag == target` with `scope="sys"` release semantics after
    // completing all mailbox lane writes, and the following frame cannot overwrite the
    // mailbox before this frame's `EventWait(ready_event)` completes.
    let mailbox_words = unsafe {
        std::slice::from_raw_parts(job.mailbox_host as *const i64, job.mailbox_words)
    };
    let row_mask_index = unsafe {
        std::slice::from_raw_parts_mut(
            staging.row_mask_index.address() as *mut i32,
            descriptor.max_packed_rows,
        )
    };
    let compact_masks = unsafe {
        std::slice::from_raw_parts_mut(
            staging.masks.address() as *mut i32,
            descriptor.max_packed_rows * descriptor.mask_words,
        )
    };

    match decode_mailbox_into_scratch(
        mailbox_words,
        request_capacity,
        descriptor.max_packed_rows,
        descriptor.commit_token_capacity,
        scratch,
    ) {
        Ok(_packed_rows) => {
            evaluate_scratch_lanes(
                scratch,
                slots,
                row_mask_index,
                compact_masks,
                job.dma_rows,
                descriptor.mask_words,
            );
        }
        Err(_) => {
            // Malformed mailbox: fail-closed with zeroed row 0 across all rows.
            if job.dma_rows > 0 && compact_masks.len() >= descriptor.mask_words {
                compact_masks[..descriptor.mask_words].fill(0);
                row_mask_index.fill(0);
            } else {
                row_mask_index.fill(-1);
            }
        }
    }
    publish_staging_ready(staging, job.generation);
    maybe_broadcast_staging(broadcast_sink, staging, descriptor, job.sequence, job.dma_rows);
}

/// Rank-bound handle stored on `ExecutionManifest` linking a core's CUDA event and controller.
#[derive(Clone)]
pub struct Binding {
    pub controller: Arc<Controller>,
    pub rank: usize,
    pub event: usize,
}

impl std::fmt::Debug for Binding {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GrammarDeliveryBinding")
            .field("rank", &self.rank)
            .field("descriptor", self.controller.descriptor())
            .finish()
    }
}

/// Per-rank CUDA transfer engine owned by `GraphExecutor`.
pub(crate) struct Transfers {
    binding: Binding,
    stream: Stream,
    flags: [usize; STAGING_FRAMES],
    mapped_index: [usize; STAGING_FRAMES],
    mapped_masks: [usize; STAGING_FRAMES],
    mapped_unconstrained: usize,
    mailbox_host: usize,
    mailbox_words: usize,
    device_row_mask_index: usize,
    device_masks: usize,
    device_index_unconstrained: bool,
}

impl Transfers {
    pub fn new(binding: Binding, manifest: &ExecutionManifest, map_data: bool) -> Result<Self> {
        let desc = binding.controller.descriptor();
        desc.validate(manifest.request_capacity(), manifest.completion_token_capacity)?;
        let stream = Stream::open(manifest.context, manifest.device)?;
        let mailbox_buf = manifest.buffer(&desc.mailbox_buffer)?;
        let required_words =
            mailbox_words(manifest.request_capacity(), desc.commit_token_capacity).ok_or_else(
                || {
                    Error::execution(
                        ExecutionError::Manifest,
                        "grammar proposal mailbox exceeds host address space",
                    )
                },
            )?;
        let required_bytes = required_words * size_of::<i64>();
        if mailbox_buf.nbytes < required_bytes {
            return Err(Error::execution(
                ExecutionError::Manifest,
                "grammar proposal mailbox buffer is smaller than declared capacity",
            ));
        }
        let mailbox_host = stream.host_address(mailbox_buf.address, mailbox_buf.nbytes)?;
        let rmi_buf = manifest.buffer(&desc.row_mask_index_buffer)?;
        let masks_buf = manifest.buffer(&desc.masks_buffer)?;
        if rmi_buf.nbytes < desc.row_mask_index_bytes().unwrap()
            || masks_buf.nbytes < desc.masks_bytes().unwrap()
        {
            return Err(Error::execution(
                ExecutionError::Manifest,
                "grammar delivery device mask buffers are smaller than declared geometry",
            ));
        }
        let staging_frames = binding.controller.staging.as_ref().ok_or_else(|| {
            Error::execution(
                ExecutionError::State,
                "grammar delivery controller lacks pinned CUDA staging buffers",
            )
        })?;
        let unconstrained_index = binding
            .controller
            .unconstrained_index
            .as_ref()
            .ok_or_else(|| {
                Error::execution(
                    ExecutionError::State,
                    "grammar delivery controller lacks unconstrained index buffer",
                )
            })?;
        let mut flags = [0usize; STAGING_FRAMES];
        let mut mapped_index = [0usize; STAGING_FRAMES];
        let mut mapped_masks = [0usize; STAGING_FRAMES];
        for (frame, staging) in staging_frames.iter().enumerate() {
            flags[frame] = stream.mapped_address(&staging.ready)?;
            if map_data {
                mapped_index[frame] = stream.mapped_address(&staging.row_mask_index)?;
                mapped_masks[frame] = stream.mapped_address(&staging.masks)?;
            }
        }
        let mapped_unconstrained = if map_data {
            stream.mapped_address(unconstrained_index)?
        } else {
            0
        };
        Ok(Self {
            binding,
            stream,
            flags,
            mapped_index,
            mapped_masks,
            mapped_unconstrained,
            mailbox_host,
            mailbox_words: required_words,
            device_row_mask_index: rmi_buf.address,
            device_masks: masks_buf.address,
            device_index_unconstrained: false,
        })
    }

    pub fn validate(&self, sequence: u64) -> Result<()> {
        self.binding.controller.validate_start(self.binding.rank, sequence)
    }

    pub fn enqueue(
        &mut self,
        sequence: u64,
        packed_tokens: usize,
        inputs_ready: &Event,
        compute: Option<&crate::queued_copy::QueuedCopy>,
    ) -> Result<()> {
        let (frame, generation, dma_rows) =
            self.binding
                .controller
                .begin_frame(self.binding.rank, sequence, packed_tokens)?;
        let desc = self.binding.controller.descriptor();
        let index_bytes = desc.row_mask_index_bytes().unwrap();

        if dma_rows == 0 {
            let result = (|| -> Result<()> {
                self.stream.wait(inputs_ready)?;
                if !self.device_index_unconstrained {
                    unsafe {
                        match compute {
                            Some(kernel) => kernel.copy(
                                &self.stream,
                                self.device_row_mask_index,
                                self.mapped_unconstrained,
                                index_bytes,
                            )?,
                            None => self.stream.upload(
                                self.device_row_mask_index,
                                self.binding
                                    .controller
                                    .unconstrained_index
                                    .as_ref()
                                    .expect("validated unconstrained index buffer"),
                                0,
                                index_bytes,
                            )?,
                        }
                    }
                    self.device_index_unconstrained = true;
                }
                unsafe {
                    self.stream.record_borrowed(self.binding.event)?;
                }
                Ok(())
            })();
            if let Err(error) = result {
                self.binding.controller.abort_frame(self.binding.rank, sequence);
                return Err(error);
            }
            return Ok(());
        }

        self.device_index_unconstrained = false;
        let mask_bytes = dma_rows * desc.mask_row_bytes().unwrap();
        let staging = &self
            .binding
            .controller
            .staging
            .as_ref()
            .expect("validated staging frames")[frame];

        // Queue `inputs_ready` and the staging-ready wait before sending `ProcessFrame` so a
        // stream-setup failure never leaves `flare-grammar` spinning without a matching drain.
        let wait_result = (|| -> Result<()> {
            self.stream.wait(inputs_ready)?;
            unsafe {
                match compute {
                    Some(kernel) => {
                        kernel.wait_for_rows(&self.stream, self.flags[frame], generation)?;
                    }
                    None => {
                        self.stream.wait_value(self.flags[frame], generation)?;
                    }
                }
            }
            Ok(())
        })();
        if let Err(error) = wait_result {
            self.binding.controller.abort_frame(self.binding.rank, sequence);
            return Err(error);
        }

        // Only rank zero of a non-peer controller polls its mailbox and drives `flare-grammar`.
        // Local single-host peers wait on the same portable `staging[frame].ready` flag, while
        // multi-host peers receive `GRAMMAR` payloads over the rank control socket.
        if self.binding.rank == 0 && !self.binding.controller.is_remote_peer() {
            let job = FrameJob {
                sequence,
                frame,
                generation,
                mailbox_host: self.mailbox_host,
                mailbox_words: self.mailbox_words,
                dma_rows,
            };
            if let Err(error) = self.binding.controller.dispatch_worker_frame(job) {
                self.binding.controller.abort_frame(self.binding.rank, sequence);
                return Err(error);
            }
        }

        let transfer_result = unsafe {
            match compute {
                Some(kernel) => kernel
                    .copy(
                        &self.stream,
                        self.device_row_mask_index,
                        self.mapped_index[frame],
                        index_bytes,
                    )
                    .and_then(|()| {
                        kernel.copy(
                            &self.stream,
                            self.device_masks,
                            self.mapped_masks[frame],
                            mask_bytes,
                        )
                    }),
                None => self
                    .stream
                    .upload(
                        self.device_row_mask_index,
                        &staging.row_mask_index,
                        0,
                        index_bytes,
                    )
                    .and_then(|()| {
                        self.stream
                            .upload(self.device_masks, &staging.masks, 0, mask_bytes)
                    }),
            }
            .and_then(|()| self.stream.record_borrowed(self.binding.event))
        };
        if let Err(error) = transfer_result {
            // Wake `flare-grammar` (or release peer staging) so queued stream waits drain cleanly
            // before returning the submission error.
            self.binding.controller.cancel();
            self.binding.controller.abort_frame(self.binding.rank, sequence);
            return Err(error);
        }
        Ok(())
    }

    pub fn finish(&self, sequence: u64) -> Result<()> {
        self.binding.controller.finish_frame(self.binding.rank, sequence)
    }

    pub fn cancel(&self) {
        self.binding.controller.cancel();
    }

    pub fn drain(&self) -> Result<()> {
        self.stream.synchronize()
    }
}

#[cfg(kani)]
mod kani_proofs {
    use super::*;

    #[kani::proof]
    fn mailbox_geometry_and_lane_offsets_stay_in_bounds() {
        let req_cap = kani::any::<u8>() as usize;
        let commit_cap = kani::any::<u8>() as usize;
        kani::assume((1..=REQUEST_LANES).contains(&req_cap));
        kani::assume((1..=64).contains(&commit_cap));
        let stride = lane_stride_words(commit_cap).unwrap();
        let total_words = mailbox_words(req_cap, commit_cap).unwrap();
        let total_bytes = mailbox_bytes(req_cap, commit_cap).unwrap();
        assert_eq!(total_bytes, total_words * size_of::<i64>());
        let lane = kani::any::<u8>() as usize;
        kani::assume(lane < req_cap);
        let base = MAILBOX_HEADER_WORDS + lane * stride;
        let proposed_end = base + LANE_HEADER_WORDS + 2 * commit_cap;
        assert!(proposed_end < total_words);
        // Flag word at `total_words - 1` never aliases any lane field.
        assert!(proposed_end <= total_words - 1);
    }

    #[kani::proof]
    fn descriptor_validation_bounds_compact_masks() {
        let max_packed_rows = kani::any::<u8>() as usize;
        let mask_words = kani::any::<u8>() as usize;
        let commit_cap = kani::any::<u8>() as usize;
        let req_cap = kani::any::<u8>() as usize;
        let comp_cap = kani::any::<u8>() as usize;
        let has_interval: bool = kani::any();
        let interval_val = kani::any::<u8>() as usize;
        let readiness_interval = if has_interval { Some(interval_val) } else { None };

        let got = validate_geometry(
            max_packed_rows,
            mask_words,
            commit_cap,
            readiness_interval,
            req_cap,
            comp_cap,
        );

        let min_commit = if comp_cap > 1 { comp_cap } else { 1 };
        let expected = max_packed_rows > 0
            && mask_words > 0
            && commit_cap >= min_commit
            && (1..=REQUEST_LANES).contains(&req_cap)
            && readiness_interval.is_none_or(|idx| idx < crate::execution::MAX_READINESS_INTERVALS);
        assert_eq!(got, expected);

        if got {
            let row = kani::any::<u8>() as usize;
            kani::assume(row < max_packed_rows);
            let start = row * mask_words;
            let end = start + mask_words;
            let total_words = max_packed_rows * mask_words;
            assert!(end <= total_words);
        }

        // Also check overflow rejection at the usize::MAX boundary.
        assert!(!validate_geometry(usize::MAX, 2, 1, None, 1, 1));
        assert!(!validate_geometry(2, usize::MAX, 1, None, 1, 1));
        assert!(!validate_geometry(1, 1, usize::MAX, None, 1, 1));
    }

    #[kani::proof]
    fn decode_mailbox_lanes_never_panics_and_enforces_bounds() {
        const REQ_CAP: usize = 2;
        const COMMIT_CAP: usize = 4;
        const MAX_ROWS: usize = 16;
        // MAILBOX_HEADER_WORDS(4) + 2 * (LANE_HEADER_WORDS(6) + 8) + 1 = 33 words.
        let raw: [i64; 33] = kani::any();
        let lane = kani::any::<u8>() as usize;
        kani::assume(lane <= REQ_CAP);
        if let Some(header) = decode_mailbox_header(&raw, REQ_CAP, MAX_ROWS, COMMIT_CAP) {
            assert!(header.lane_count <= REQ_CAP);
            assert!(header.packed_rows <= MAX_ROWS);
            if let Some(span) =
                decode_mailbox_lane_at(&raw, lane, header, REQ_CAP, COMMIT_CAP)
            {
                assert!(span.slot < REQ_CAP);
                assert!(span.generation >= 1);
                assert!(span.row_count <= COMMIT_CAP);
                assert!(span.row_offset + span.row_count <= header.packed_rows);
                assert!(span.emitted_count <= COMMIT_CAP);
                assert!(span.draft_count == span.row_count.saturating_sub(1));
                assert!(span.draft_count < COMMIT_CAP);
                assert!(span.emitted_start + span.emitted_count <= raw.len() - 1);
                assert!(span.proposed_start + span.draft_count <= raw.len() - 1);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct DeterministicSequenceEvaluator {
        allowed_sequence: Vec<u32>,
        pos: usize,
        fail_at: Option<usize>,
    }

    impl GrammarEvaluator for DeterministicSequenceEvaluator {
        fn advance_committed(&mut self, tokens: &[u32]) -> Result<()> {
            for &tok in tokens {
                if self.pos >= self.allowed_sequence.len() || self.allowed_sequence[self.pos] != tok
                {
                    return Err(Error::execution(
                        ExecutionError::Completion,
                        format!("unexpected committed token {tok} at {}", self.pos),
                    ));
                }
                self.pos += 1;
            }
            Ok(())
        }

        fn compute_speculative_masks(
            &mut self,
            proposed: &[u32],
            row_count: usize,
            word_offset: usize,
            word_count: usize,
            output: &mut [i32],
        ) -> Result<usize> {
            output.fill(0);
            if self.fail_at == Some(self.pos) {
                return Err(Error::execution(
                    ExecutionError::Completion,
                    "simulated evaluator error",
                ));
            }
            let mut cursor = self.pos;
            let mut reachable = 0usize;
            for r in 0..row_count {
                if cursor < self.allowed_sequence.len() {
                    let tok = self.allowed_sequence[cursor] as usize;
                    let word = tok / 32;
                    if word >= word_offset && word - word_offset < word_count {
                        output[r * word_count + (word - word_offset)] |= 1i32 << (tok % 32);
                    }
                    reachable = r + 1;
                } else {
                    break;
                }
                if r < proposed.len() {
                    if proposed[r] == self.allowed_sequence[cursor] {
                        cursor += 1;
                    } else {
                        break;
                    }
                }
            }
            Ok(reachable)
        }

        fn into_any(self: Box<Self>) -> Box<dyn Any + Send> {
            self
        }
    }

    #[test]
    fn mailbox_round_trip_and_depth1_commit_carryover() {
        let req_cap = 4;
        let commit_cap = 8;
        let max_rows = 16;
        let total = mailbox_words(req_cap, commit_cap).unwrap();
        let mut buf = vec![-1i64; total];
        buf[0] = 2; // 2 lanes
        buf[1] = 6; // 6 packed rows
        buf[2] = 0;
        buf[3] = 0;
        let stride = lane_stride_words(commit_cap).unwrap();
        // Lane 0: slot 1, gen 7, row_offset 0, row_count 4, commit_seq 10, emitted [5, 6], drafts [7, 99, 8]
        let b0 = MAILBOX_HEADER_WORDS;
        buf[b0] = 1;
        buf[b0 + 1] = 7;
        buf[b0 + 2] = 0;
        buf[b0 + 3] = 4;
        buf[b0 + 4] = 10;
        buf[b0 + 5] = 2;
        buf[b0 + 6] = 5;
        buf[b0 + 7] = 6;
        buf[b0 + 6 + commit_cap] = 7;
        buf[b0 + 6 + commit_cap + 1] = 99; // illegal draft at index 1
        buf[b0 + 6 + commit_cap + 2] = 8;
        // Lane 1: unconstrained slot 2, gen 3, row_offset 4, row_count 2
        let b1 = MAILBOX_HEADER_WORDS + stride;
        buf[b1] = 2;
        buf[b1 + 1] = 3;
        buf[b1 + 2] = 4;
        buf[b1 + 3] = 2;
        buf[b1 + 4] = 0;
        buf[b1 + 5] = 0;

        let (packed, lanes) = decode_mailbox_lanes(&buf, req_cap, max_rows, commit_cap).unwrap();
        assert_eq!(packed, 6);
        assert_eq!(lanes.len(), 2);

        let mut slots: [Option<SlotEntry>; REQUEST_LANES] = std::array::from_fn(|_| None);
        slots[1] = Some(SlotEntry {
            generation: 7,
            applied_commit_seq: 0,
            evaluator: Box::new(DeterministicSequenceEvaluator {
                allowed_sequence: vec![5, 6, 7, 8, 9],
                pos: 0,
                fail_at: None,
            }),
            error: None,
        });
        let mut rmi = vec![0i32; max_rows];
        let mut masks = vec![-1i32; max_rows * 2];
        evaluate_frame_lanes(&lanes, &mut slots, &mut rmi, &mut masks, 4, 2);

        // Slot 1 caught up [5, 6] -> row 0 expects 7, draft 0 == 7 -> row 1 expects 8,
        // draft 1 == 99 != 8 -> rows 2 and 3 are unreachable and alias last reachable row 1 (index 1).
        assert_eq!(slots[1].as_ref().unwrap().applied_commit_seq, 10);
        assert_eq!(rmi[0], 0);
        assert_eq!(rmi[1], 1);
        assert_eq!(rmi[2], 1);
        assert_eq!(rmi[3], 1);
        // Unconstrained slot 2 stays -1.
        assert_eq!(rmi[4], -1);
        assert_eq!(rmi[5], -1);
        assert_eq!(masks[0], 1 << 7);
        assert_eq!(masks[2], 1 << 8);
        assert_eq!(masks[4], 0);
        assert_eq!(masks[6], 0);
    }

    #[test]
    fn evaluator_error_isolates_failing_lane_without_affecting_peer_lane() {
        let lanes = vec![
            DecodedLane {
                slot: 0,
                generation: 1,
                row_offset: 0,
                row_count: 2,
                last_commit_seq: 0,
                last_emitted: vec![],
                proposed: vec![1],
            },
            DecodedLane {
                slot: 1,
                generation: 2,
                row_offset: 2,
                row_count: 2,
                last_commit_seq: 0,
                last_emitted: vec![],
                proposed: vec![3],
            },
        ];
        let mut slots: [Option<SlotEntry>; REQUEST_LANES] = std::array::from_fn(|_| None);
        slots[0] = Some(SlotEntry {
            generation: 1,
            applied_commit_seq: 0,
            evaluator: Box::new(DeterministicSequenceEvaluator {
                allowed_sequence: vec![1, 2],
                pos: 0,
                fail_at: Some(0),
            }),
            error: None,
        });
        slots[1] = Some(SlotEntry {
            generation: 2,
            applied_commit_seq: 0,
            evaluator: Box::new(DeterministicSequenceEvaluator {
                allowed_sequence: vec![3, 4],
                pos: 0,
                fail_at: None,
            }),
            error: None,
        });
        let mut rmi = vec![-1i32; 8];
        let mut masks = vec![-1i32; 8];
        evaluate_frame_lanes(&lanes, &mut slots, &mut rmi, &mut masks, 4, 1);

        // Slot 0 failed closed (zero masks); slot 1 received exact masks for tokens 3 and 4.
        assert!(slots[0].as_ref().unwrap().error.is_some());
        assert!(slots[1].as_ref().unwrap().error.is_none());
        assert_eq!(masks[rmi[0] as usize], 0);
        assert_eq!(masks[rmi[1] as usize], 0);
        assert_eq!(masks[rmi[2] as usize], 1 << 3);
        assert_eq!(masks[rmi[3] as usize], 1 << 4);
    }

    #[test]
    fn overflowed_dma_lane_uses_dedicated_zero_row_without_aliasing_fitting_peer() {
        // Case 1: overflowing lane first (8 rows > dma_rows=6), fitting peer second (2 rows).
        let lanes_overflow_first = vec![
            DecodedLane {
                slot: 0,
                generation: 1,
                row_offset: 0,
                row_count: 8,
                last_commit_seq: 0,
                last_emitted: vec![],
                proposed: vec![1, 2, 3, 4, 5, 6, 7],
            },
            DecodedLane {
                slot: 1,
                generation: 2,
                row_offset: 8,
                row_count: 2,
                last_commit_seq: 0,
                last_emitted: vec![],
                proposed: vec![3],
            },
        ];
        let mut slots: [Option<SlotEntry>; REQUEST_LANES] = std::array::from_fn(|_| None);
        slots[0] = Some(SlotEntry {
            generation: 1,
            applied_commit_seq: 0,
            evaluator: Box::new(DeterministicSequenceEvaluator {
                allowed_sequence: vec![1, 2, 3, 4, 5, 6, 7, 8],
                pos: 0,
                fail_at: None,
            }),
            error: None,
        });
        slots[1] = Some(SlotEntry {
            generation: 2,
            applied_commit_seq: 0,
            evaluator: Box::new(DeterministicSequenceEvaluator {
                allowed_sequence: vec![3, 4],
                pos: 0,
                fail_at: None,
            }),
            error: None,
        });
        let mut rmi = vec![-1i32; 10];
        let mut masks = vec![-1i32; 6];
        evaluate_frame_lanes(&lanes_overflow_first, &mut slots, &mut rmi, &mut masks, 6, 1);

        assert!(slots[0].as_ref().unwrap().error.is_some());
        assert!(slots[1].as_ref().unwrap().error.is_none());
        // Row 0 stays strictly all-zero; overflowing lane points exclusively at row 0.
        assert_eq!(masks[0], 0);
        assert!(rmi[0..8].iter().all(|&idx| idx == 0));
        // Fitting peer uses rows >= 1 and preserves its exact masks.
        assert!(rmi[8] >= 1 && rmi[9] >= 1);
        assert_eq!(masks[rmi[8] as usize], 1 << 3);
        assert_eq!(masks[rmi[9] as usize], 1 << 4);

        // Case 2: fitting peer first (3 rows), overflowing lane second (2 rows) with dma_rows=4.
        let lanes_fit_first = vec![
            DecodedLane {
                slot: 0,
                generation: 1,
                row_offset: 0,
                row_count: 3,
                last_commit_seq: 0,
                last_emitted: vec![],
                proposed: vec![1, 2],
            },
            DecodedLane {
                slot: 1,
                generation: 2,
                row_offset: 3,
                row_count: 2,
                last_commit_seq: 0,
                last_emitted: vec![],
                proposed: vec![5],
            },
        ];
        slots[0] = Some(SlotEntry {
            generation: 1,
            applied_commit_seq: 0,
            evaluator: Box::new(DeterministicSequenceEvaluator {
                allowed_sequence: vec![1, 2, 3],
                pos: 0,
                fail_at: None,
            }),
            error: None,
        });
        slots[1] = Some(SlotEntry {
            generation: 2,
            applied_commit_seq: 0,
            evaluator: Box::new(DeterministicSequenceEvaluator {
                allowed_sequence: vec![5, 6],
                pos: 0,
                fail_at: None,
            }),
            error: None,
        });
        let mut rmi = vec![-1i32; 5];
        let mut masks = vec![-1i32; 4];
        evaluate_frame_lanes(&lanes_fit_first, &mut slots, &mut rmi, &mut masks, 4, 1);

        assert!(slots[0].as_ref().unwrap().error.is_none());
        assert!(slots[1].as_ref().unwrap().error.is_some());
        assert_eq!(masks[0], 0);
        assert_eq!(rmi[3], 0);
        assert_eq!(rmi[4], 0);
        assert_eq!(rmi[0], 1);
        assert_eq!(rmi[1], 2);
        assert_eq!(rmi[2], 3);
        assert_eq!(masks[1], 1 << 1);
        assert_eq!(masks[2], 1 << 2);
        assert_eq!(masks[3], 1 << 3);
    }

    #[test]
    fn controller_rekey_slot_updates_generation_and_fails_on_missing_or_mismatch() {
        let controller = Controller::new_for_test(
            Descriptor {
                mailbox_buffer: "mb".into(),
                row_mask_index_buffer: "rmi".into(),
                masks_buffer: "masks".into(),
                ready_event: "ev".into(),
                max_packed_rows: 8,
                mask_words: 1,
                commit_token_capacity: 8,
                readiness_interval: None,
            },
            4,
            8,
        )
        .unwrap();
        let eval = DeterministicSequenceEvaluator {
            allowed_sequence: vec![1, 2],
            pos: 0,
            fail_at: None,
        };
        controller.register_slot(1, 7, Box::new(eval)).unwrap();
        assert_eq!(controller.active_slot_mask(), 1u64 << 1);

        // Wrong old generation fails without clobbering the live slot's active bit.
        assert!(controller.rekey_slot(1, 99, 8).is_err());
        assert_eq!(controller.active_slot_mask(), 1u64 << 1);

        // Rekey with matching generation succeeds and preserves evaluator.
        controller.rekey_slot(1, 7, 8).unwrap();
        assert_eq!(controller.active_slot_mask(), 1u64 << 1);

        // Stale generation calls preserve the live slot's active bit.
        assert!(controller.take_slot(1, 7).unwrap().is_none());
        assert_eq!(controller.active_slot_mask(), 1u64 << 1);
        controller.unregister_slot(1, 7);
        assert_eq!(controller.active_slot_mask(), 1u64 << 1);

        // Matching generation succeeds and clears the active bit.
        let taken = controller.take_slot(1, 8).unwrap();
        assert!(taken.is_some());
        assert_eq!(controller.active_slot_mask(), 0);

        // Missing slot fails rekey.
        assert!(controller.rekey_slot(1, 8, 9).is_err());

        // Failed register_slot on a closed worker rolls back the active slot bit.
        if let Some(sender) = controller
            .sender
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take()
        {
            let _ = sender.send(Command::Shutdown);
        }
        let eval_closed = DeterministicSequenceEvaluator {
            allowed_sequence: vec![1],
            pos: 0,
            fail_at: None,
        };
        assert!(controller.register_slot(2, 1, Box::new(eval_closed)).is_err());
        assert_eq!(controller.active_slot_mask(), 0);
    }

    #[test]
    fn malformed_mailbox_lane_and_header_fail_closed_instead_of_skipping() {
        let req_cap = 4;
        let commit_cap = 8;
        let max_rows = 19;
        let total = mailbox_words(req_cap, commit_cap).unwrap();
        let stride = lane_stride_words(commit_cap).unwrap();
        let mut scratch = WorkerScratch::default();

        // Out-of-bounds lane row span (row_end = 24 > packed_rows = 19) returns Err
        // instead of silently skipping the lane and leaving row_mask_index at -1.
        let mut oob_lane = vec![0i64; total];
        oob_lane[0] = 2; // 2 active lanes
        oob_lane[1] = 19; // packed_rows
        let b0 = MAILBOX_HEADER_WORDS;
        oob_lane[b0] = 0; // slot 0
        oob_lane[b0 + 1] = 1; // generation
        oob_lane[b0 + 2] = 0; // row_offset
        oob_lane[b0 + 3] = 6; // row_count
        let b1 = MAILBOX_HEADER_WORDS + stride;
        oob_lane[b1] = 1; // slot 1
        oob_lane[b1 + 1] = 1; // generation
        oob_lane[b1 + 2] = 18; // row_offset
        oob_lane[b1 + 3] = 6; // row_count -> row_end = 24 > 19
        assert!(
            decode_mailbox_into_scratch(&oob_lane, req_cap, max_rows, commit_cap, &mut scratch)
                .is_err()
        );
        assert!(decode_mailbox_lanes(&oob_lane, req_cap, max_rows, commit_cap).is_err());

        // Header packed_rows > max_packed_rows also returns Err.
        let mut oob_header = oob_lane.clone();
        oob_header[0] = 1;
        oob_header[1] = 24;
        assert!(
            decode_mailbox_into_scratch(&oob_header, req_cap, max_rows, commit_cap, &mut scratch)
                .is_err()
        );

        // Out-of-bounds slot returns Err.
        let mut bad_slot = oob_lane;
        bad_slot[b1] = req_cap as i64;
        bad_slot[b1 + 2] = 6;
        bad_slot[b1 + 3] = 2;
        assert!(
            decode_mailbox_into_scratch(&bad_slot, req_cap, max_rows, commit_cap, &mut scratch)
                .is_err()
        );

        // A lane that finished on an earlier pipelined frame reports `row_count = 0` with
        // `row_offset <= packed_rows` and must decode cleanly alongside active peers.
        let mut finished_peer = vec![0i64; total];
        finished_peer[0] = 2; // lane_count
        finished_peer[1] = 6; // packed_rows
        finished_peer[b0] = 0; // active lane slot 0
        finished_peer[b0 + 1] = 1; // generation
        finished_peer[b0 + 2] = 0; // row_offset
        finished_peer[b0 + 3] = 6; // row_count
        finished_peer[b1] = 1; // finished peer slot 1
        finished_peer[b1 + 1] = 2; // generation
        finished_peer[b1 + 2] = 6; // row_offset == packed_rows
        finished_peer[b1 + 3] = 0; // row_count == 0
        assert_eq!(
            decode_mailbox_into_scratch(
                &finished_peer,
                req_cap,
                max_rows,
                commit_cap,
                &mut scratch,
            )
            .unwrap(),
            6
        );
        assert_eq!(scratch.lanes.len(), 2);
        assert_eq!(scratch.lanes[1].row_count, 0);
    }

    #[test]
    fn single_pass_aliases_identical_and_unconstrained_masks() {
        let desc = Descriptor {
            mailbox_buffer: "mb".into(),
            row_mask_index_buffer: "rmi".into(),
            masks_buffer: "masks".into(),
            ready_event: "ev".into(),
            max_packed_rows: 8,
            mask_words: 4,
            commit_token_capacity: 8,
            readiness_interval: None,
        };
        desc.validate(4, 8).unwrap();

        struct FixedRows(Vec<Vec<i32>>);
        impl GrammarEvaluator for FixedRows {
            fn advance_committed(&mut self, _tokens: &[u32]) -> Result<()> {
                Ok(())
            }
            fn compute_speculative_masks(
                &mut self,
                _proposed: &[u32],
                row_count: usize,
                _word_offset: usize,
                word_count: usize,
                output: &mut [i32],
            ) -> Result<usize> {
                let n = row_count.min(self.0.len());
                for r in 0..n {
                    output[r * word_count..(r + 1) * word_count].copy_from_slice(&self.0[r]);
                }
                Ok(n)
            }
            fn into_any(self: Box<Self>) -> Box<dyn Any + Send> {
                self
            }
        }

        // Row 0: all -1 (unconstrained -> -1)
        // Row 1: [1, 2, 3, 4] (constrained -> compact_base + 1)
        // Row 2: [1, 2, 3, 4] (identical to row 1 -> aliases row 1)
        // Row 3: [1, 2, 3, 5] (differs at last word -> compact_base + 3)
        // Row 4: all -1 (unconstrained -> -1)
        let mut slots: [Option<SlotEntry>; REQUEST_LANES] = std::array::from_fn(|_| None);
        slots[0] = Some(SlotEntry {
            generation: 1,
            applied_commit_seq: 0,
            evaluator: Box::new(FixedRows(vec![
                vec![-1, -1, -1, -1],
                vec![1, 2, 3, 4],
                vec![1, 2, 3, 4],
                vec![1, 2, 3, 5],
                vec![-1, -1, -1, -1],
            ])),
            error: None,
        });
        let mut scratch = WorkerScratch::default();
        scratch.lanes.push(ScratchLane {
            slot: 0,
            generation: 1,
            row_offset: 0,
            row_count: 5,
            last_commit_seq: 0,
            emitted_start: 0,
            emitted_len: 0,
            proposed_start: 0,
            proposed_len: 0,
        });
        let mut row_mask_index = vec![-1i32; 8];
        let mut compact_masks = vec![0i32; 8 * 4];
        evaluate_scratch_lanes(
            &mut scratch,
            &mut slots,
            &mut row_mask_index,
            &mut compact_masks,
            8,
            4,
        );
        assert_eq!(&row_mask_index[..5], &[-1, 1, 1, 3, -1]);
    }

    #[test]
    fn malformed_commit_carryover_fields_fail_closed_without_advancing_commit_seq() {
        let req_cap = 2;
        let max_rows = 8;
        let commit_cap = 4;
        let total = mailbox_words(req_cap, commit_cap).unwrap();
        let b0 = MAILBOX_HEADER_WORDS;

        let make_base = || {
            let mut words = vec![0i64; total];
            words[0] = 1; // lane_count
            words[1] = 2; // packed_rows
            words[b0] = 0; // slot
            words[b0 + 1] = 1; // generation
            words[b0 + 2] = 0; // row_offset
            words[b0 + 3] = 2; // row_count
            words[b0 + 4] = 42; // last_commit_seq
            words[b0 + 5] = 2; // emitted_count
            words[b0 + LANE_HEADER_WORDS] = 10;
            words[b0 + LANE_HEADER_WORDS + 1] = 11;
            words
        };

        let mut scratch = WorkerScratch::default();

        // Negative last_commit_seq must fail closed.
        let mut neg_seq = make_base();
        neg_seq[b0 + 4] = -1;
        assert!(decode_mailbox_lanes(&neg_seq, req_cap, max_rows, commit_cap).is_err());
        assert!(
            decode_mailbox_into_scratch(&neg_seq, req_cap, max_rows, commit_cap, &mut scratch)
                .is_err()
        );

        // Negative emitted_count must fail closed.
        let mut neg_count = make_base();
        neg_count[b0 + 5] = -1;
        assert!(decode_mailbox_lanes(&neg_count, req_cap, max_rows, commit_cap).is_err());
        assert!(
            decode_mailbox_into_scratch(&neg_count, req_cap, max_rows, commit_cap, &mut scratch)
                .is_err()
        );

        // emitted_count > commit_token_capacity must fail closed.
        let mut oob_count = make_base();
        oob_count[b0 + 5] = (commit_cap + 1) as i64;
        assert!(decode_mailbox_lanes(&oob_count, req_cap, max_rows, commit_cap).is_err());
        assert!(
            decode_mailbox_into_scratch(&oob_count, req_cap, max_rows, commit_cap, &mut scratch)
                .is_err()
        );

        // Invalid emitted token word (e.g. -1 sentinel or > u32::MAX) must fail closed
        // without advancing applied_commit_seq so authoritative confirm_committed still applies.
        for bad_word in [-1i64, i64::from(u32::MAX) + 1] {
            let mut bad_tok = make_base();
            bad_tok[b0 + LANE_HEADER_WORDS + 1] = bad_word;
            assert!(decode_mailbox_lanes(&bad_tok, req_cap, max_rows, commit_cap).is_err());
            assert!(
                decode_mailbox_into_scratch(&bad_tok, req_cap, max_rows, commit_cap, &mut scratch)
                    .is_err()
            );
        }

        // End-to-end verification: rejecting the malformed mailbox leaves applied_commit_seq
        // untouched so the subsequent authoritative confirm_committed(seq=42) applies both tokens.
        let mut slots: [Option<SlotEntry>; REQUEST_LANES] = std::array::from_fn(|_| None);
        slots[0] = Some(SlotEntry {
            generation: 1,
            applied_commit_seq: 0,
            evaluator: Box::new(DeterministicSequenceEvaluator {
                allowed_sequence: vec![10, 11, 12],
                pos: 0,
                fail_at: None,
            }),
            error: None,
        });
        let mut bad_tok = make_base();
        bad_tok[b0 + LANE_HEADER_WORDS + 1] = -1;
        assert!(
            decode_mailbox_into_scratch(&bad_tok, req_cap, max_rows, commit_cap, &mut scratch)
                .is_err()
        );
        assert_eq!(slots[0].as_ref().unwrap().applied_commit_seq, 0);
        apply_slot_confirm_committed(&mut slots, 0, 1, 42, &[10, 11]);
        let entry = slots[0].as_ref().unwrap();
        assert_eq!(entry.applied_commit_seq, 42);
        assert!(entry.error.is_none());
    }

    #[test]
    fn committed_tokens_inline_and_spill_preserve_order() {
        let mut tokens = CommittedTokens::default();
        for tok in 0..INLINE_COMMITTED_TOKENS as u32 {
            tokens.push(tok);
        }
        assert!(matches!(tokens, CommittedTokens::Inline { .. }));
        assert_eq!(tokens.len(), INLINE_COMMITTED_TOKENS);
        tokens.push(99);
        assert!(matches!(tokens, CommittedTokens::Spill(_)));
        assert_eq!(tokens.len(), INLINE_COMMITTED_TOKENS + 1);
        assert_eq!(tokens[INLINE_COMMITTED_TOKENS], 99);
        tokens.clear();
        assert!(tokens.is_empty());
    }
}

#[cfg(test)]
mod lifecycle_tests {
    use super::*;

    struct ScriptedEvaluator {
        allowed: Vec<u32>,
        cursor: usize,
        fail_next: bool,
    }

    impl GrammarEvaluator for ScriptedEvaluator {
        fn advance_committed(&mut self, tokens: &[u32]) -> Result<()> {
            for &tok in tokens {
                if self.cursor >= self.allowed.len() || self.allowed[self.cursor] != tok {
                    return Err(Error::execution(
                        ExecutionError::Completion,
                        "unexpected committed token",
                    ));
                }
                self.cursor += 1;
            }
            Ok(())
        }

        fn compute_speculative_masks(
            &mut self,
            proposed: &[u32],
            row_count: usize,
            _word_offset: usize,
            word_count: usize,
            output: &mut [i32],
        ) -> Result<usize> {
            output.fill(0);
            if self.fail_next {
                return Err(Error::execution(
                    ExecutionError::Completion,
                    "injected lane fault",
                ));
            }
            let mut pos = self.cursor;
            let mut reachable = 0usize;
            for r in 0..row_count {
                if pos < self.allowed.len() {
                    let tok = self.allowed[pos] as usize;
                    output[r * word_count + (tok / 32)] |= 1i32 << (tok % 32);
                    reachable = r + 1;
                } else {
                    break;
                }
                if r < proposed.len() && proposed[r] == self.allowed[pos] {
                    pos += 1;
                } else {
                    break;
                }
            }
            Ok(reachable)
        }

        fn into_any(self: Box<Self>) -> Box<dyn Any + Send> {
            self
        }
    }

    struct Harness {
        frames: FrameTable,
        slots: [Option<SlotEntry>; REQUEST_LANES],
        slot_gen: [u64; 2],
        submitted: u64,
        completed: u64,
        stage: [u8; 2],
        constrained: [bool; 2],
        mailbox_seq: u64,
        mailbox: Vec<i64>,
        cancelled: bool,
        edges: Vec<([i64; 20], [i64; 3], [i64; 20])>,
    }

    impl Harness {
        const REQ_CAP: usize = 2;
        const COMMIT_CAP: usize = 4;
        const MAX_ROWS: usize = 8;

        fn new() -> Self {
            let words = mailbox_words(Self::REQ_CAP, Self::COMMIT_CAP).unwrap();
            Self {
                frames: FrameTable::new(1).unwrap(),
                slots: std::array::from_fn(|_| None),
                slot_gen: [0, 0],
                submitted: 0,
                completed: 0,
                stage: [0, 0],
                constrained: [false, false],
                mailbox_seq: 0,
                mailbox: vec![-1i64; words],
                cancelled: false,
                edges: Vec::new(),
            }
        }

        fn project(&self) -> [i64; 20] {
            let f0 = &self.frames.frames[0];
            let f1 = &self.frames.frames[1];
            let s0 = self.slots[0].as_ref();
            let s1 = self.slots[1].as_ref();
            [
                self.submitted as i64,
                self.completed as i64,
                i64::from(f0.active),
                i64::from(f1.active),
                if f0.active { f0.sequence as i64 } else { 0 },
                if f1.active { f1.sequence as i64 } else { 0 },
                self.stage[0] as i64,
                self.stage[1] as i64,
                i64::from(self.constrained[0]),
                i64::from(self.constrained[1]),
                self.mailbox_seq as i64,
                i64::from(s0.is_some()),
                i64::from(s1.is_some()),
                self.slot_gen[0] as i64,
                self.slot_gen[1] as i64,
                s0.map_or(0, |e| e.applied_commit_seq as i64),
                s1.map_or(0, |e| e.applied_commit_seq as i64),
                i64::from(s0.is_some_and(|e| e.error.is_some())),
                i64::from(s1.is_some_and(|e| e.error.is_some())),
                i64::from(self.cancelled),
            ]
        }

        fn record(&mut self, action: [i64; 3], f: impl FnOnce(&mut Self)) {
            let before = self.project();
            f(self);
            let after = self.project();
            self.edges.push((before, action, after));
        }

        fn register(&mut self, slot: usize, fail_next: bool) {
            self.record([1, slot as i64, 0], |h| {
                h.slot_gen[slot] += 1;
                let generation = h.slot_gen[slot];
                apply_slot_register(
                    &mut h.slots,
                    Self::REQ_CAP,
                    slot,
                    generation,
                    Box::new(ScriptedEvaluator {
                        allowed: vec![1, 2, 3, 4, 5, 6, 7, 8],
                        cursor: 0,
                        fail_next,
                    }),
                );
            });
        }

        fn unregister(&mut self, slot: usize) {
            self.record([2, slot as i64, 0], |h| {
                let generation = h.slot_gen[slot];
                apply_slot_unregister(&mut h.slots, slot, generation);
            });
        }

        fn begin_frame(&mut self, constrained: bool) -> usize {
            let seq = self.submitted + 1;
            let mut parity = 0;
            self.record([3, i64::from(constrained), 0], |h| {
                let (p, _gen, _rows) =
                    h.frames.begin_frame(0, seq, || usize::from(constrained)).unwrap();
                h.submitted = seq;
                h.constrained[p] = constrained;
                h.stage[p] = if constrained { 1 } else { 3 };
                parity = p;
            });
            parity
        }

        fn gpu_publish(
            &mut self,
            parity: usize,
            lanes: &[(usize, u64, &[u32], &[u32])],
        ) {
            self.record([4, parity as i64, 0], |h| {
                let seq = h.frames.frames[parity].sequence;
                h.mailbox.fill(-1);
                let stride = lane_stride_words(Self::COMMIT_CAP).unwrap();
                let mut packed_rows = 0usize;
                for (idx, &(slot, commit_seq, emitted, proposed)) in lanes.iter().enumerate() {
                    let row_count = proposed.len() + 1;
                    let base = MAILBOX_HEADER_WORDS + idx * stride;
                    h.mailbox[base] = slot as i64;
                    h.mailbox[base + 1] = h.slot_gen[slot] as i64;
                    h.mailbox[base + 2] = packed_rows as i64;
                    h.mailbox[base + 3] = row_count as i64;
                    h.mailbox[base + 4] = commit_seq as i64;
                    h.mailbox[base + 5] = emitted.len() as i64;
                    for (j, &tok) in emitted.iter().enumerate() {
                        h.mailbox[base + LANE_HEADER_WORDS + j] = i64::from(tok);
                    }
                    for (j, &tok) in proposed.iter().enumerate() {
                        h.mailbox[base + LANE_HEADER_WORDS + Self::COMMIT_CAP + j] =
                            i64::from(tok);
                    }
                    packed_rows += row_count;
                }
                h.mailbox[0] = lanes.len() as i64;
                h.mailbox[1] = packed_rows as i64;
                h.mailbox[2] = 0;
                h.mailbox[3] = 0;
                let last = h.mailbox.len() - 1;
                h.mailbox[last] = seq as i64;
                h.mailbox_seq = seq;
                h.stage[parity] = 2;
            });
        }

        fn worker_evaluate(&mut self, parity: usize, carry_mask: i64, fail_mask: i64) {
            self.record([5, parity as i64, carry_mask + 4 * fail_mask], |h| {
                let (packed, lanes) = decode_mailbox_lanes(
                    &h.mailbox,
                    Self::REQ_CAP,
                    Self::MAX_ROWS,
                    Self::COMMIT_CAP,
                )
                .unwrap();
                let mut rmi = vec![-1i32; Self::MAX_ROWS];
                let mut masks = vec![0i32; Self::MAX_ROWS];
                evaluate_frame_lanes(&lanes, &mut h.slots, &mut rmi, &mut masks, packed, 1);
                h.stage[parity] = 3;
            });
        }

        fn gpu_event_complete(&mut self, parity: usize) {
            self.record([6, parity as i64, 0], |h| {
                h.stage[parity] = 4;
            });
        }

        fn confirm_commit(&mut self, slot: usize, seq: u64, tokens: &[u32]) {
            self.record([7, slot as i64, seq as i64], |h| {
                apply_slot_confirm_committed(
                    &mut h.slots,
                    slot,
                    h.slot_gen[slot],
                    seq,
                    tokens,
                );
            });
        }

        fn finish_frame(&mut self, parity: usize) {
            self.record([8, parity as i64, 0], |h| {
                let seq = h.frames.frames[parity].sequence;
                h.frames.finish_frame(0, seq).unwrap();
                h.completed = seq;
                h.stage[parity] = 0;
                h.constrained[parity] = false;
            });
        }

        fn cancel(&mut self) {
            self.record([9, 0, 0], |h| {
                h.cancelled = true;
            });
        }

        fn cancel_release(&mut self, parity: usize) {
            self.record([10, parity as i64, 0], |h| {
                h.stage[parity] = 3;
            });
        }

        fn emit(&self) {
            for (before, action, after) in &self.edges {
                println!(
                    "GRAMMAR_DELIVERY_EDGE [{:?},{:?},{:?}]",
                    before, action, after
                );
            }
        }
    }

    #[test]
    fn grammar_delivery_matches_tla_model() {
        // Trace 1: 2-frame pipelining with depth-1 commit carryover, idempotent ConfirmCommit,
        // unconstrained fast path, parity wrap-around across seq 1..4, and slot re-registration.
        let mut h1 = Harness::new();
        h1.register(0, false);
        h1.register(1, false);
        let p1 = h1.begin_frame(true); // seq 1, parity 1
        assert!(h1.frames.validate_start(0, 3).is_err());
        let p2 = h1.begin_frame(true); // seq 2, parity 0 (pipelined!)
        h1.gpu_publish(p1, &[(0, 0, &[], &[1]), (1, 0, &[], &[1])]);
        h1.worker_evaluate(p1, 0, 0);
        h1.gpu_event_complete(p1);
        // Frame 2 publishes BEFORE Frame 1 is polled, carrying over seq 1's committed token [1].
        h1.gpu_publish(p2, &[(0, 1, &[1], &[2]), (1, 1, &[1], &[2])]);
        h1.worker_evaluate(p2, 3, 0); // carryMask = 3 (both slot 0 and slot 1 caught up to seq 1!)
        h1.gpu_event_complete(p2);
        h1.finish_frame(p1);
        // Host confirms seq 1 after carryover already applied it -> idempotent no-op.
        h1.confirm_commit(0, 1, &[1]);
        h1.confirm_commit(1, 1, &[1]);
        // Frame 3: unconstrained fast path skips worker completely.
        let p3 = h1.begin_frame(false);
        h1.finish_frame(p2);
        // Host confirms seq 2 on slot 0 and slot 1 (advances applied_commit_seq 1 -> 2).
        h1.confirm_commit(0, 2, &[2]);
        h1.confirm_commit(1, 2, &[2]);
        h1.gpu_event_complete(p3);
        h1.finish_frame(p3);
        // Re-register slot 0 at generation 2, run seq 4 with lane 0 fault isolated from lane 1.
        h1.unregister(0);
        h1.register(0, true);
        let p4 = h1.begin_frame(true);
        h1.gpu_publish(p4, &[(0, 0, &[], &[1]), (1, 2, &[2], &[3])]);
        h1.worker_evaluate(p4, 0, 1); // failMask = 1 (slot 0 fails; slot 1 unaffected)
        h1.gpu_event_complete(p4);
        h1.finish_frame(p4);
        h1.unregister(0);
        h1.unregister(1);
        h1.emit();

        // Trace 2: Mid-wait cancellation unblocks both Queued and Published frames cleanly.
        let mut h2 = Harness::new();
        h2.register(0, false);
        let q1 = h2.begin_frame(true);
        let q2 = h2.begin_frame(true);
        h2.gpu_publish(q1, &[(0, 0, &[], &[1])]);
        h2.cancel();
        h2.cancel_release(q1);
        h2.cancel_release(q2);
        h2.gpu_event_complete(q1);
        h2.gpu_event_complete(q2);
        h2.finish_frame(q1);
        h2.finish_frame(q2);
        h2.unregister(0);
        h2.emit();
    }

    #[test]
    fn wait_for_mailbox_flag_checks_cancelled_before_dereferencing_flag() {
        let cancelled = AtomicBool::new(true);
        let dangling = std::ptr::NonNull::<AtomicI64>::dangling().as_ptr();
        // SAFETY: `cancelled` is already `true`, so `wait_for_mailbox_flag` must return `false`
        // without dereferencing `dangling`.
        assert!(!unsafe { wait_for_mailbox_flag(dangling, 7, &cancelled) });

        let flag = Arc::new(AtomicI64::new(0));
        let flag_writer = Arc::clone(&flag);
        let cancelled = Arc::new(AtomicBool::new(false));
        let writer = thread::spawn(move || {
            thread::sleep(Duration::from_millis(2));
            flag_writer.store(42, Ordering::Release);
        });
        assert!(unsafe { wait_for_mailbox_flag(Arc::as_ptr(&flag), 42, &cancelled) });
        writer.join().unwrap();

        let flag = Arc::new(AtomicI64::new(0));
        let cancelled = Arc::new(AtomicBool::new(false));
        let canceller = Arc::clone(&cancelled);
        let killer = thread::spawn(move || {
            thread::sleep(Duration::from_millis(2));
            canceller.store(true, Ordering::Release);
        });
        assert!(!unsafe { wait_for_mailbox_flag(Arc::as_ptr(&flag), 99, &cancelled) });
        killer.join().unwrap();
    }

    #[test]
    fn multi_rank_frame_table_coordinates_all_ranks_and_blocks_premature_reuse() {
        let desc = Descriptor {
            mailbox_buffer: "mb".into(),
            row_mask_index_buffer: "rmi".into(),
            masks_buffer: "masks".into(),
            ready_event: "ev".into(),
            max_packed_rows: 8,
            mask_words: 4,
            commit_token_capacity: 8,
            readiness_interval: None,
        };
        let ctrl = Controller::new_for_test_with_ranks(desc, 4, 8, 2).unwrap();
        ctrl.stage_step_hint(1, 3);

        // Peer rank 1 arriving before rank 0 consumes the hint once and assigns generation.
        ctrl.validate_start(1, 1).unwrap();
        let (f1, g1, rows1) = ctrl.begin_frame(1, 1, 8).unwrap();
        assert_eq!((f1, rows1), (1, 3));
        assert_ne!(g1, 0);

        // Rank 0 joins the same frame with identical generation and dma_rows.
        ctrl.validate_start(0, 1).unwrap();
        let (f0, g0, rows0) = ctrl.begin_frame(0, 1, 8).unwrap();
        assert_eq!((f0, g0, rows0), (f1, g1, 3));

        // Duplicate submission by rank 0 on the same sequence is rejected.
        assert!(ctrl.begin_frame(0, 1, 8).is_err());

        // Finishing only rank 0 keeps the parity slot active so sequence 3 cannot overwrite staging.
        ctrl.finish_frame(0, 1).unwrap();
        assert!(ctrl.validate_start(0, 3).is_err());
        assert!(ctrl.begin_frame(0, 3, 8).is_err());

        // Finishing rank 1 releases the parity slot for sequence 3.
        ctrl.finish_frame(1, 1).unwrap();
        ctrl.stage_step_hint(3, 0);
        let (f3, g3, rows3) = ctrl.begin_frame(0, 3, 8).unwrap();
        assert_eq!((f3, rows3), (1, 0));
        assert_ne!(g3, g1);

        // Multi-rank abort before peer arrival keeps the slot aborted and rejects the late peer
        // without advancing generation, while releasing fail-closed staging once.
        let abort_ctrl = Controller::new_for_test_with_ranks(
            Descriptor {
                mailbox_buffer: "mb".into(),
                row_mask_index_buffer: "rmi".into(),
                masks_buffer: "masks".into(),
                ready_event: "ev".into(),
                max_packed_rows: 8,
                mask_words: 4,
                commit_token_capacity: 8,
                readiness_interval: None,
            },
            4,
            8,
            2,
        )
        .unwrap();
        abort_ctrl.stage_step_hint(1, 2);
        let (fa, ga, rows_a) = abort_ctrl.begin_frame(0, 1, 8).unwrap();
        assert_eq!((fa, rows_a), (1, 2));
        abort_ctrl.abort_frame(0, 1);
        assert_eq!(
            abort_ctrl.test_cancelled_remote_generations(),
            vec![(fa, ga)],
            "multi-rank abort must retain aborted slot and release fail-closed"
        );
        assert!(abort_ctrl.validate_start(1, 1).is_err());
        assert!(
            abort_ctrl.begin_frame(1, 1, 8).is_err(),
            "multi-rank abort must retain aborted slot and reject late peer"
        );

        // Peer rank 1 arriving when rank 0 fails before `gd.enqueue` is released by `cancel()`.
        let cancel_ctrl = Controller::new_for_test_with_ranks(
            Descriptor {
                mailbox_buffer: "mb".into(),
                row_mask_index_buffer: "rmi".into(),
                masks_buffer: "masks".into(),
                ready_event: "ev".into(),
                max_packed_rows: 8,
                mask_words: 4,
                commit_token_capacity: 8,
                readiness_interval: None,
            },
            4,
            8,
            2,
        )
        .unwrap();
        cancel_ctrl.stage_step_hint(1, 2);
        let (fc, gc, rows_c) = cancel_ctrl.begin_frame(1, 1, 8).unwrap();
        assert_eq!((fc, rows_c), (1, 2));
        cancel_ctrl.cancel();
        assert_eq!(
            cancel_ctrl.test_cancelled_remote_generations(),
            vec![(fc, gc)],
            "multi-rank cancel must release undispatched peer staging"
        );
        // A second cancel must not double-publish the same generation.
        cancel_ctrl.cancel();
        assert_eq!(
            cancel_ctrl.test_cancelled_remote_generations(),
            vec![(fc, gc)],
            "multi-rank cancel must release undispatched peer staging"
        );
    }

    #[test]
    fn cancel_before_peer_begin_frame_rejects_start_without_activating_slot() {
        let desc = Descriptor {
            mailbox_buffer: "mb".into(),
            row_mask_index_buffer: "rmi".into(),
            masks_buffer: "masks".into(),
            ready_event: "ev".into(),
            max_packed_rows: 8,
            mask_words: 4,
            commit_token_capacity: 8,
            readiness_interval: None,
        };
        let ctrl = Controller::new_for_test_with_ranks(desc, 4, 8, 2).unwrap();
        ctrl.stage_step_hint(1, 2);
        ctrl.cancel();

        assert!(matches!(
            ctrl.validate_start(1, 1),
            Err(Error::Execution(ExecutionError::Closed(_)))
        ));
        assert!(matches!(
            ctrl.begin_frame(1, 1, 8),
            Err(Error::Execution(ExecutionError::Closed(_)))
        ));
        assert!(ctrl.test_cancelled_remote_generations().is_empty());
        let table = ctrl.frames.lock().unwrap();
        assert!(table.frames.iter().all(|slot| !slot.active));
    }

    #[test]
    fn remote_peer_controller_delivers_payload_and_cancels_fail_closed() {
        let desc = Descriptor {
            mailbox_buffer: "mb".into(),
            row_mask_index_buffer: "rmi".into(),
            masks_buffer: "masks".into(),
            ready_event: "ev".into(),
            max_packed_rows: 4,
            mask_words: 2,
            commit_token_capacity: 8,
            readiness_interval: None,
        };
        let peer = Controller::new_remote_peer_for_test(desc.clone(), 4, 8).unwrap();
        assert!(peer.is_remote_peer());
        assert!(!peer.has_pending_remote_frame());

        // Step 1: constrained remote frame awaits delivery, then accepts exact payload bytes.
        peer.stage_step_hint(1, 2);
        let (frame1, _gen1, rows1) = peer.begin_frame(0, 1, 4).unwrap();
        assert_eq!((frame1, rows1), (1, 2));
        assert!(peer.has_pending_remote_frame());

        let rmi = vec![0i32, 1, -1, -1]
            .into_iter()
            .flat_map(i32::to_ne_bytes)
            .collect::<Vec<_>>();
        let masks = vec![0x11i32, 0x22, 0x33, 0x44]
            .into_iter()
            .flat_map(i32::to_ne_bytes)
            .collect::<Vec<_>>();
        // Wrong geometry or wrong sequence is rejected.
        assert!(peer.deliver_remote_frame(2, 2, &rmi, &masks).is_err());
        assert!(peer.deliver_remote_frame(1, 1, &rmi, &masks[..8]).is_err());
        peer.deliver_remote_frame(1, 2, &rmi, &masks).unwrap();
        assert!(!peer.has_pending_remote_frame());
        // Duplicate delivery for the same frame is rejected.
        assert!(peer.deliver_remote_frame(1, 2, &rmi, &masks).is_err());
        assert_eq!(peer.test_delivered_remote_frames().len(), 1);
        assert_eq!(peer.test_delivered_remote_frames()[0].masks, masks);
        peer.finish_frame(0, 1).unwrap();

        // Step 2: unconstrained remote frame (`dma_rows == 0`) never blocks waiting for GRAMMAR.
        peer.stage_step_hint(2, 0);
        let (_, _, rows2) = peer.begin_frame(0, 2, 4).unwrap();
        assert_eq!(rows2, 0);
        assert!(!peer.has_pending_remote_frame());
        peer.finish_frame(0, 2).unwrap();

        // Step 3: cancellation while a constrained remote frame is pending releases its generation.
        peer.stage_step_hint(3, 1);
        let (frame3, gen3, rows3) = peer.begin_frame(0, 3, 4).unwrap();
        assert_eq!((frame3, rows3), (1, 1));
        assert!(peer.has_pending_remote_frame());
        peer.cancel();
        assert!(!peer.has_pending_remote_frame());
        assert_eq!(peer.test_cancelled_remote_generations(), vec![(frame3, gen3)]);
    }

    #[test]
    fn multi_rank_grammar_delivery_matches_tla_model() {
        let make_ctrl = || {
            Controller::new_for_test_with_ranks(
                Descriptor {
                    mailbox_buffer: "mb".into(),
                    row_mask_index_buffer: "rmi".into(),
                    masks_buffer: "masks".into(),
                    ready_event: "ev".into(),
                    max_packed_rows: 8,
                    mask_words: 4,
                    commit_token_capacity: 8,
                    readiness_interval: None,
                },
                4,
                8,
                2,
            )
            .unwrap()
        };
        let project = |ctrl: &Controller| -> [usize; 19] {
            let table = ctrl.frames.lock().unwrap_or_else(|e| e.into_inner());
            let f0 = &table.frames[0];
            let f1 = &table.frames[1];
            let active = |f: &FrameState| usize::from(f.active);
            let seq = |f: &FrameState| if f.active { f.sequence as usize } else { 0 };
            let gen_of = |f: &FrameState| f.generation as usize;
            let constrained = |f: &FrameState| usize::from(f.active && f.dma_rows > 0);
            let sub = |f: &FrameState| if f.active { f.submitted_mask } else { 0 };
            let comp = |f: &FrameState| if f.active { f.completed_mask } else { 0 };
            let disp = |f: &FrameState| usize::from(f.active && f.dispatched_worker);
            let rel = |f: &FrameState| usize::from(f.active && (f.released_ready || f.dma_rows == 0));
            let abr = |f: &FrameState| usize::from(f.active && f.aborted);
            [
                active(f0),
                active(f1),
                seq(f0),
                seq(f1),
                gen_of(f0),
                gen_of(f1),
                constrained(f0),
                constrained(f1),
                sub(f0),
                sub(f1),
                comp(f0),
                comp(f1),
                disp(f0),
                disp(f1),
                rel(f0),
                rel(f1),
                abr(f0),
                abr(f1),
                usize::from(ctrl.cancelled.load(Ordering::Acquire)),
            ]
        };
        let emit = |before: [usize; 19], action: [usize; 3], after: [usize; 19]| {
            println!("MULTI_RANK_GRAMMAR_EDGE [{before:?},{action:?},{after:?}]");
        };

        // Trace 1: Normal 2-rank pipelined execution (peer arrives first on seq 1, unconstrained seq 2,
        // constrained seq 3 after both ranks finish seq 1).
        let ctrl = make_ctrl();
        ctrl.stage_step_hint(1, 2);
        let b = project(&ctrl);
        let (p1, g1, rows1) = ctrl.begin_frame(1, 1, 8).unwrap();
        assert_eq!((p1, rows1), (1, 2));
        emit(b, [1, 1, 1 * 2 + 1], project(&ctrl));

        let b = project(&ctrl);
        let (p1_0, g1_0, _) = ctrl.begin_frame(0, 1, 8).unwrap();
        assert_eq!((p1_0, g1_0), (p1, g1));
        emit(b, [1, 0, 1 * 2 + 1], project(&ctrl));

        let b = project(&ctrl);
        ctrl.dispatch_worker_frame(FrameJob {
            sequence: 1,
            frame: p1,
            generation: g1,
            mailbox_host: 0,
            mailbox_words: 0,
            dma_rows: 2,
        })
        .unwrap();
        emit(b, [2, p1, 0], project(&ctrl));

        // Simulate worker staging publication on parity p1.
        let b = project(&ctrl);
        {
            let mut table = ctrl.frames.lock().unwrap_or_else(|e| e.into_inner());
            table.frames[p1].released_ready = true;
        }
        emit(b, [3, p1, 0], project(&ctrl));

        // Pipeline unconstrained seq 2 on parity 0 while seq 1 is still active on parity 1.
        ctrl.stage_step_hint(2, 0);
        let b = project(&ctrl);
        let (p2, _, rows2) = ctrl.begin_frame(0, 2, 8).unwrap();
        assert_eq!((p2, rows2), (0, 0));
        emit(b, [1, 0, 2 * 2], project(&ctrl));

        let b = project(&ctrl);
        ctrl.begin_frame(1, 2, 8).unwrap();
        emit(b, [1, 1, 2 * 2], project(&ctrl));

        // Rank 0 finishes seq 1; parity 1 remains active until rank 1 also finishes.
        let b = project(&ctrl);
        ctrl.finish_frame(0, 1).unwrap();
        emit(b, [4, 0, p1], project(&ctrl));
        assert!(ctrl.begin_frame(0, 3, 8).is_err());

        let b = project(&ctrl);
        ctrl.finish_frame(1, 1).unwrap();
        emit(b, [4, 1, p1], project(&ctrl));

        // Now seq 3 can reuse parity 1, and both ranks finish seq 2 on parity 0.
        ctrl.stage_step_hint(3, 1);
        let b = project(&ctrl);
        ctrl.begin_frame(0, 3, 8).unwrap();
        emit(b, [1, 0, 3 * 2 + 1], project(&ctrl));

        let b = project(&ctrl);
        ctrl.finish_frame(0, 2).unwrap();
        emit(b, [4, 0, p2], project(&ctrl));
        let b = project(&ctrl);
        ctrl.finish_frame(1, 2).unwrap();
        emit(b, [4, 1, p2], project(&ctrl));

        // Trace 2: Rank 0 aborts constrained seq 1 before peer arrives -> slot stays aborted,
        // late peer is rejected, and staging is released fail-closed.
        let ctrl2 = make_ctrl();
        ctrl2.stage_step_hint(1, 2);
        let b = project(&ctrl2);
        let (p, _, _) = ctrl2.begin_frame(0, 1, 8).unwrap();
        emit(b, [1, 0, 1 * 2 + 1], project(&ctrl2));
        let b = project(&ctrl2);
        ctrl2.abort_frame(0, 1);
        emit(b, [5, 0, p], project(&ctrl2));
        assert!(ctrl2.begin_frame(1, 1, 8).is_err());

        // Trace 3: Peer rank 1 submits constrained seq 1 while rank 0 fails before `gd.enqueue`;
        // `cancel()` releases the undispatched frame so peer GPU drains cleanly.
        let ctrl3 = make_ctrl();
        ctrl3.stage_step_hint(1, 2);
        let b = project(&ctrl3);
        ctrl3.begin_frame(1, 1, 8).unwrap();
        emit(b, [1, 1, 1 * 2 + 1], project(&ctrl3));
        let b = project(&ctrl3);
        ctrl3.cancel();
        emit(b, [6, 0, 0], project(&ctrl3));
    }
}

#[cfg(all(test, feature = "runtime-core", feature = "grammar"))]
mod cuda_tests {
    use super::*;
    use crate::execution::{BufferDescriptor, Dtype, GraphDescriptor, GraphKind, SamplingMode};
    use crate::grammar::GrammarCompiler;
    use crate::runtime_core::driver::{CopyEndpoint, CopyParams, Driver};
    use serde_json::json;
    use std::ffi::{OsStr, c_void};
    use std::ptr::null_mut;

    fn write_mailbox(
        mailbox: *mut i64,
        total_words: usize,
        commit_cap: usize,
        sequence: u64,
        slot: usize,
        generation: u64,
        row_count: usize,
        last_commit_seq: u64,
        last_emitted: &[u32],
        proposed: &[u32],
    ) {
        unsafe {
            let slice = std::slice::from_raw_parts_mut(mailbox, total_words);
            slice[..total_words - 1].fill(-1);
            slice[0] = 1; // 1 lane
            slice[1] = row_count as i64;
            slice[2] = 0;
            slice[3] = 0;
            let base = MAILBOX_HEADER_WORDS;
            slice[base] = slot as i64;
            slice[base + 1] = generation as i64;
            slice[base + 2] = 0;
            slice[base + 3] = row_count as i64;
            slice[base + 4] = last_commit_seq as i64;
            slice[base + 5] = last_emitted.len() as i64;
            for (i, &tok) in last_emitted.iter().enumerate() {
                slice[base + LANE_HEADER_WORDS + i] = i64::from(tok);
            }
            for (i, &tok) in proposed.iter().enumerate() {
                slice[base + LANE_HEADER_WORDS + commit_cap + i] = i64::from(tok);
            }
            std::sync::atomic::fence(Ordering::Release);
            (&*(mailbox.add(total_words - 1) as *const AtomicI64))
                .store(sequence as i64, Ordering::Release);
        }
    }

    #[test]
    fn live_cuda_grammar_delivery_graph_end_to_end() {
        if std::env::var_os("FLARE_RUN_CUDA_TESTS").as_deref() != Some(OsStr::new("1")) {
            return;
        }
        let driver = Arc::new(Driver::load().expect("load CUDA driver"));
        let mut device = 0i32;
        let mut context = null_mut();
        unsafe {
            driver.check("cuInit", (driver.init)(0)).unwrap();
            driver.check("cuDeviceGet", (driver.device)(&mut device, 0)).unwrap();
            driver
                .check("cuCtxCreate_v2", (driver.context_create)(&mut context, 0, device))
                .unwrap();
        }
        let ctx_usize = context as usize;

        let tokenizer = crate::grammar::tests::byte_tokenizer();
        let model_vocab = 288usize;
        let mask_words = model_vocab.div_ceil(32);
        let compiler = GrammarCompiler::new(&tokenizer, model_vocab, &[256], &[]).unwrap();
        let schema = json!({"const": {"a": 12}});

        let req_cap = 2usize;
        let max_packed_rows = 8usize;
        let commit_cap = 8usize;
        let mb_words = mailbox_words(req_cap, commit_cap).unwrap();
        let mb_bytes = mb_words * size_of::<i64>();
        let rmi_bytes = max_packed_rows * size_of::<i32>();
        let masks_bytes = max_packed_rows * mask_words * size_of::<i32>();

        let model_stream = Stream::open(ctx_usize, device).unwrap();
        let mailbox_host_buf = model_stream.mapped_host_buffer(mb_bytes).unwrap();
        let mailbox_dev_addr = model_stream.mapped_address(&mailbox_host_buf).unwrap();
        let inputs_ready = model_stream.event().unwrap();

        let mut ready_event = null_mut();
        let mut dev_rmi = 0u64;
        let mut dev_masks = 0u64;
        let mut snap_rmi = 0u64;
        let mut snap_masks = 0u64;
        let mut graph = null_mut();
        let mut wait_node = null_mut();
        let mut copy_rmi_node = null_mut();
        let mut copy_masks_node = null_mut();
        let mut graph_exec = null_mut();
        unsafe {
            driver
                .check("cuEventCreate", (driver.event_create)(&mut ready_event, 0x2))
                .unwrap();
            driver.check("cuMemAlloc", (driver.allocate)(&mut dev_rmi, rmi_bytes)).unwrap();
            driver.check("cuMemAlloc", (driver.allocate)(&mut dev_masks, masks_bytes)).unwrap();
            driver.check("cuMemAlloc", (driver.allocate)(&mut snap_rmi, rmi_bytes)).unwrap();
            driver.check("cuMemAlloc", (driver.allocate)(&mut snap_masks, masks_bytes)).unwrap();
            driver.check("cuMemsetD8", (driver.zero)(dev_rmi, 0, rmi_bytes)).unwrap();
            driver.check("cuMemsetD8", (driver.zero)(dev_masks, 0, masks_bytes)).unwrap();
            driver.check("cuGraphCreate", (driver.graph_create)(&mut graph, 0)).unwrap();
            driver
                .check(
                    "cuGraphAddEventWaitNode",
                    (driver.graph_event_wait)(&mut wait_node, graph, std::ptr::null(), 0, ready_event),
                )
                .unwrap();
            let dev_ep = |ptr: u64| CopyEndpoint {
                x: 0,
                y: 0,
                z: 0,
                lod: 0,
                memory_type: 2, // CU_MEMORYTYPE_DEVICE
                host: null_mut(),
                device: ptr,
                array: null_mut(),
                reserved: null_mut(),
                pitch: 0,
                height: 0,
            };
            let rmi_copy = CopyParams {
                source: dev_ep(dev_rmi),
                destination: dev_ep(snap_rmi),
                width: rmi_bytes,
                height: 1,
                depth: 1,
            };
            let masks_copy = CopyParams {
                source: dev_ep(dev_masks),
                destination: dev_ep(snap_masks),
                width: masks_bytes,
                height: 1,
                depth: 1,
            };
            driver
                .check(
                    "cuGraphAddMemcpyNode(rmi)",
                    (driver.graph_copy)(&mut copy_rmi_node, graph, &wait_node, 1, &rmi_copy, context),
                )
                .unwrap();
            driver
                .check(
                    "cuGraphAddMemcpyNode(masks)",
                    (driver.graph_copy)(&mut copy_masks_node, graph, &wait_node, 1, &masks_copy, context),
                )
                .unwrap();
            driver
                .check(
                    "cuGraphInstantiateWithFlags",
                    (driver.graph_instantiate)(&mut graph_exec, graph, 0),
                )
                .unwrap();
        }

        let desc = Descriptor {
            mailbox_buffer: "grammar_mailbox".into(),
            row_mask_index_buffer: "grammar_row_mask_index".into(),
            masks_buffer: "grammar_masks".into(),
            ready_event: "grammar_ready".into(),
            max_packed_rows,
            mask_words,
            commit_token_capacity: commit_cap,
            readiness_interval: None,
        };
        let controller = Controller::new(desc, req_cap, commit_cap, ctx_usize, device).unwrap();
        let binding = Binding {
            controller: Arc::clone(&controller),
            rank: 0,
            event: ready_event as usize,
        };
        let manifest = ExecutionManifest {
            abi_version: 6,
            completion_token_capacity: commit_cap,
            context: ctx_usize,
            device,
            max_active: req_cap,
            input_frame_bytes: 16,
            buffers: vec![
                BufferDescriptor {
                    name: "grammar_mailbox".into(),
                    address: mailbox_dev_addr,
                    nbytes: mb_bytes,
                    dtype: Dtype::Int64,
                    shape: vec![mb_words],
                    strides: vec![1],
                },
                BufferDescriptor {
                    name: "grammar_row_mask_index".into(),
                    address: dev_rmi as usize,
                    nbytes: rmi_bytes,
                    dtype: Dtype::Int32,
                    shape: vec![max_packed_rows],
                    strides: vec![1],
                },
                BufferDescriptor {
                    name: "grammar_masks".into(),
                    address: dev_masks as usize,
                    nbytes: masks_bytes,
                    dtype: Dtype::Int32,
                    shape: vec![max_packed_rows, mask_words],
                    strides: vec![mask_words, 1],
                },
            ],
            graphs: vec![GraphDescriptor {
                name: "spec".into(),
                kind: GraphKind::Speculative,
                sampling_mode: SamplingMode::General,
                handle: graph_exec as usize,
                batch_capacity: 1,
                token_capacity: 4,
                packed_token_capacity: 4,
                prefill_capacity: 0,
                draft_tokens: 3,
                confidence_width: 0,
                estimated_duration_ns: 0,
                input_bindings: vec![],
                output_bindings: vec![],
                tuned_bindings: vec![],
                grammar_delivery: true,
            }],
            collectives: None,
            async_transfers: None,
            engram: None,
            grammar_delivery: Some(binding.clone()),
            cache: None,
            shared_host_kv: None,
            copy_gate: None,
            offload: None,
            async_transfer_channels: 0,
            queued_upload_module: None,
            peer_copy_graphs: vec![],
            video_outputs: vec![],
            audio_output_graphs: vec![],
            tuning_graphs: vec![],
            persistent_workers: vec![],
        };
        let mut transfers = Transfers::new(binding, &manifest, false).unwrap();

        let grammar = compiler.compile_json_schema(&schema).unwrap();
        let mut reference = compiler.compile_json_schema(&schema).unwrap();
        controller.register_slot(0, 1, Box::new(grammar)).unwrap();

        // Scenario 1: Constrained W=4 burst `{"a` across EventWait CUDA graph.
        controller.stage_step_hint(1, 4);
        model_stream.record(&inputs_ready).unwrap();
        transfers.enqueue(1, 4, &inputs_ready, None).unwrap();
        model_stream.launch(graph_exec as usize).unwrap();
        let burst1 = [u32::from(b'{'), u32::from(b'"'), u32::from(b'a')];
        write_mailbox(
            mailbox_host_buf.address() as *mut i64,
            mb_words,
            commit_cap,
            1,
            0,
            1,
            4,
            0,
            &[],
            &burst1,
        );
        model_stream.synchronize().unwrap();
        transfers.finish(1).unwrap();

        let mut host_rmi = vec![0i32; max_packed_rows];
        let mut host_masks = vec![0i32; max_packed_rows * mask_words];
        unsafe {
            driver
                .check(
                    "cuMemcpyDtoH(rmi)",
                    (driver.download)(host_rmi.as_mut_ptr() as *mut c_void, snap_rmi, rmi_bytes),
                )
                .unwrap();
            driver
                .check(
                    "cuMemcpyDtoH(masks)",
                    (driver.download)(
                        host_masks.as_mut_ptr() as *mut c_void,
                        snap_masks,
                        masks_bytes,
                    ),
                )
                .unwrap();
        }
        assert_eq!(&host_rmi[..4], &[0, 1, 2, 3]);
        assert_eq!(&host_rmi[4..], &[-1, -1, -1, -1]);
        for (row, opt_tok) in [None, Some(burst1[0]), Some(burst1[1]), Some(burst1[2])]
            .into_iter()
            .enumerate()
        {
            if let Some(tok) = opt_tok {
                reference.advance(tok).unwrap();
            }
            assert_eq!(
                &host_masks[row * mask_words..(row + 1) * mask_words],
                reference.mask(),
                "GPU delivered mask mismatch at row {row}"
            );
        }

        // Scenario 2: Depth-1 commit carryover (`{"a` committed in seq 1, NOT yet confirmed via
        // confirm_committed; seq 2 immediately carries over `{"a` and proposes `":1`).
        controller.stage_step_hint(2, 4);
        model_stream.record(&inputs_ready).unwrap();
        transfers.enqueue(2, 4, &inputs_ready, None).unwrap();
        model_stream.launch(graph_exec as usize).unwrap();
        let burst2 = [u32::from(b'"'), u32::from(b':'), u32::from(b'1')];
        write_mailbox(
            mailbox_host_buf.address() as *mut i64,
            mb_words,
            commit_cap,
            2,
            0,
            1,
            4,
            1,
            &burst1,
            &burst2,
        );
        model_stream.synchronize().unwrap();
        transfers.finish(2).unwrap();
        // Late host confirm_committed(1) is idempotent.
        controller.confirm_committed(0, 1, 1, burst1.to_vec()).unwrap();

        unsafe {
            driver
                .check(
                    "cuMemcpyDtoH(masks2)",
                    (driver.download)(
                        host_masks.as_mut_ptr() as *mut c_void,
                        snap_masks,
                        masks_bytes,
                    ),
                )
                .unwrap();
        }
        for (row, opt_tok) in [None, Some(burst2[0]), Some(burst2[1]), Some(burst2[2])]
            .into_iter()
            .enumerate()
        {
            if let Some(tok) = opt_tok {
                reference.advance(tok).unwrap();
            }
            assert_eq!(
                &host_masks[row * mask_words..(row + 1) * mask_words],
                reference.mask(),
                "GPU depth-1 carryover mask mismatch at row {row}"
            );
        }

        // Scenario 3: Unconstrained fast path (`dma_rows == 0`) skips worker and sets all -1.
        controller.stage_step_hint(3, 0);
        model_stream.record(&inputs_ready).unwrap();
        transfers.enqueue(3, 4, &inputs_ready, None).unwrap();
        model_stream.launch(graph_exec as usize).unwrap();
        model_stream.synchronize().unwrap();
        transfers.finish(3).unwrap();
        unsafe {
            driver
                .check(
                    "cuMemcpyDtoH(rmi3)",
                    (driver.download)(host_rmi.as_mut_ptr() as *mut c_void, snap_rmi, rmi_bytes),
                )
                .unwrap();
        }
        assert!(host_rmi.iter().all(|&v| v == -1));

        // Scenario 4: Mid-wait cancellation unblocks flare-grammar and drains cleanly.
        controller.stage_step_hint(4, 4);
        model_stream.record(&inputs_ready).unwrap();
        transfers.enqueue(4, 4, &inputs_ready, None).unwrap();
        model_stream.launch(graph_exec as usize).unwrap();
        transfers.cancel();
        transfers.drain().unwrap();
        model_stream.synchronize().unwrap();
        transfers.finish(4).unwrap();

        drop(transfers);
        drop(manifest);
        drop(controller);
        drop(inputs_ready);
        drop(mailbox_host_buf);
        drop(model_stream);
        unsafe {
            let _ = (driver.executable_destroy)(graph_exec);
            let _ = (driver.graph_destroy)(graph);
            let _ = (driver.free)(dev_rmi);
            let _ = (driver.free)(dev_masks);
            let _ = (driver.free)(snap_rmi);
            let _ = (driver.free)(snap_masks);
            let _ = (driver.event_destroy)(ready_event);
            let _ = (driver.context_destroy)(context);
        }
    }

    #[test]
    fn live_cuda_grammar_delivery_multi_rank_and_remote_peer_end_to_end() {
        if std::env::var_os("FLARE_RUN_CUDA_TESTS").as_deref() != Some(OsStr::new("1")) {
            return;
        }
        let driver = Arc::new(Driver::load().expect("load CUDA driver"));
        let mut device = 0i32;
        unsafe {
            driver.check("cuInit", (driver.init)(0)).unwrap();
            driver.check("cuDeviceGet", (driver.device)(&mut device, 0)).unwrap();
        }
        let tokenizer = crate::grammar::tests::byte_tokenizer();
        let model_vocab = 288usize;
        let mask_words = model_vocab.div_ceil(32);
        let compiler = GrammarCompiler::new(&tokenizer, model_vocab, &[256], &[]).unwrap();
        let schema = json!({"const": {"a": 12}});

        let req_cap = 2usize;
        let max_packed_rows = 8usize;
        let commit_cap = 8usize;
        let mb_words = mailbox_words(req_cap, commit_cap).unwrap();
        let mb_bytes = mb_words * size_of::<i64>();
        let rmi_bytes = max_packed_rows * size_of::<i32>();
        let masks_bytes = max_packed_rows * mask_words * size_of::<i32>();

        struct RankCudaHarness {
            driver: Arc<Driver>,
            context: *mut c_void,
            model_stream: Stream,
            mailbox_host_buf: PinnedHost,
            inputs_ready: Event,
            ready_event: *mut c_void,
            dev_rmi: u64,
            dev_masks: u64,
            snap_rmi: u64,
            snap_masks: u64,
            graph: *mut c_void,
            graph_exec: *mut c_void,
            manifest: ExecutionManifest,
            transfers: Transfers,
        }
        impl RankCudaHarness {
            fn new(
                driver: Arc<Driver>,
                device: i32,
                controller: Arc<Controller>,
                rank: usize,
                req_cap: usize,
                max_packed_rows: usize,
                mask_words: usize,
                commit_cap: usize,
                mb_words: usize,
                mb_bytes: usize,
                rmi_bytes: usize,
                masks_bytes: usize,
            ) -> Self {
                let mut context = null_mut();
                unsafe {
                    driver
                        .check("cuCtxCreate_v2", (driver.context_create)(&mut context, 0, device))
                        .unwrap();
                }
                let ctx_usize = context as usize;
                let model_stream = Stream::open(ctx_usize, device).unwrap();
                let mailbox_host_buf = model_stream.mapped_host_buffer(mb_bytes).unwrap();
                let mailbox_dev_addr = model_stream.mapped_address(&mailbox_host_buf).unwrap();
                let inputs_ready = model_stream.event().unwrap();

                let mut ready_event = null_mut();
                let mut dev_rmi = 0u64;
                let mut dev_masks = 0u64;
                let mut snap_rmi = 0u64;
                let mut snap_masks = 0u64;
                let mut graph = null_mut();
                let mut wait_node = null_mut();
                let mut copy_rmi_node = null_mut();
                let mut copy_masks_node = null_mut();
                let mut graph_exec = null_mut();
                unsafe {
                    driver
                        .check("cuEventCreate", (driver.event_create)(&mut ready_event, 0x2))
                        .unwrap();
                    driver.check("cuMemAlloc", (driver.allocate)(&mut dev_rmi, rmi_bytes)).unwrap();
                    driver.check("cuMemAlloc", (driver.allocate)(&mut dev_masks, masks_bytes)).unwrap();
                    driver.check("cuMemAlloc", (driver.allocate)(&mut snap_rmi, rmi_bytes)).unwrap();
                    driver.check("cuMemAlloc", (driver.allocate)(&mut snap_masks, masks_bytes)).unwrap();
                    driver.check("cuMemsetD8", (driver.zero)(dev_rmi, 0, rmi_bytes)).unwrap();
                    driver.check("cuMemsetD8", (driver.zero)(dev_masks, 0, masks_bytes)).unwrap();
                    driver.check("cuGraphCreate", (driver.graph_create)(&mut graph, 0)).unwrap();
                    driver
                        .check(
                            "cuGraphAddEventWaitNode",
                            (driver.graph_event_wait)(
                                &mut wait_node,
                                graph,
                                std::ptr::null(),
                                0,
                                ready_event,
                            ),
                        )
                        .unwrap();
                    let dev_ep = |ptr: u64| CopyEndpoint {
                        x: 0,
                        y: 0,
                        z: 0,
                        lod: 0,
                        memory_type: 2,
                        host: null_mut(),
                        device: ptr,
                        array: null_mut(),
                        reserved: null_mut(),
                        pitch: 0,
                        height: 0,
                    };
                    let rmi_copy = CopyParams {
                        source: dev_ep(dev_rmi),
                        destination: dev_ep(snap_rmi),
                        width: rmi_bytes,
                        height: 1,
                        depth: 1,
                    };
                    let masks_copy = CopyParams {
                        source: dev_ep(dev_masks),
                        destination: dev_ep(snap_masks),
                        width: masks_bytes,
                        height: 1,
                        depth: 1,
                    };
                    driver
                        .check(
                            "cuGraphAddMemcpyNode(rmi)",
                            (driver.graph_copy)(
                                &mut copy_rmi_node,
                                graph,
                                &wait_node,
                                1,
                                &rmi_copy,
                                context,
                            ),
                        )
                        .unwrap();
                    driver
                        .check(
                            "cuGraphAddMemcpyNode(masks)",
                            (driver.graph_copy)(
                                &mut copy_masks_node,
                                graph,
                                &wait_node,
                                1,
                                &masks_copy,
                                context,
                            ),
                        )
                        .unwrap();
                    driver
                        .check(
                            "cuGraphInstantiateWithFlags",
                            (driver.graph_instantiate)(&mut graph_exec, graph, 0),
                        )
                        .unwrap();
                }
                let binding = Binding {
                    controller,
                    rank,
                    event: ready_event as usize,
                };
                let manifest = ExecutionManifest {
                    abi_version: 6,
                    completion_token_capacity: commit_cap,
                    context: ctx_usize,
                    device,
                    max_active: req_cap,
                    input_frame_bytes: 16,
                    buffers: vec![
                        BufferDescriptor {
                            name: "grammar_mailbox".into(),
                            address: mailbox_dev_addr,
                            nbytes: mb_bytes,
                            dtype: Dtype::Int64,
                            shape: vec![mb_words],
                            strides: vec![1],
                        },
                        BufferDescriptor {
                            name: "grammar_row_mask_index".into(),
                            address: dev_rmi as usize,
                            nbytes: rmi_bytes,
                            dtype: Dtype::Int32,
                            shape: vec![max_packed_rows],
                            strides: vec![1],
                        },
                        BufferDescriptor {
                            name: "grammar_masks".into(),
                            address: dev_masks as usize,
                            nbytes: masks_bytes,
                            dtype: Dtype::Int32,
                            shape: vec![max_packed_rows, mask_words],
                            strides: vec![mask_words, 1],
                        },
                    ],
                    graphs: vec![GraphDescriptor {
                        name: "spec".into(),
                        kind: GraphKind::Speculative,
                        sampling_mode: SamplingMode::General,
                        handle: graph_exec as usize,
                        batch_capacity: 1,
                        token_capacity: 4,
                        packed_token_capacity: 4,
                        prefill_capacity: 0,
                        draft_tokens: 3,
                        confidence_width: 0,
                        estimated_duration_ns: 0,
                        input_bindings: vec![],
                        output_bindings: vec![],
                        tuned_bindings: vec![],
                        grammar_delivery: true,
                    }],
                    collectives: None,
                    async_transfers: None,
                    engram: None,
                    grammar_delivery: Some(binding.clone()),
                    cache: None,
                    shared_host_kv: None,
                    copy_gate: None,
                    offload: None,
                    async_transfer_channels: 0,
                    queued_upload_module: None,
                    peer_copy_graphs: vec![],
                    audio_output_graphs: vec![],
                    video_outputs: vec![],
                    persistent_workers: vec![],
                    tuning_graphs: vec![],
                };
                let transfers = Transfers::new(binding, &manifest, false).unwrap();
                Self {
                    driver,
                    context,
                    model_stream,
                    mailbox_host_buf,
                    inputs_ready,
                    ready_event,
                    dev_rmi,
                    dev_masks,
                    snap_rmi,
                    snap_masks,
                    graph,
                    graph_exec,
                    manifest,
                    transfers,
                }
            }

            fn bind(&self) {
                unsafe {
                    self.driver
                        .check("cuCtxSetCurrent", (self.driver.context_set)(self.context))
                        .unwrap();
                }
            }

            fn submit_and_launch(&mut self, sequence: u64, packed_tokens: usize) {
                self.bind();
                self.model_stream.record(&self.inputs_ready).unwrap();
                self.transfers
                    .enqueue(sequence, packed_tokens, &self.inputs_ready, None)
                    .unwrap();
                self.model_stream.launch(self.graph_exec as usize).unwrap();
            }

            fn sync_and_finish(&self, sequence: u64) {
                self.bind();
                self.model_stream.synchronize().unwrap();
                self.transfers.finish(sequence).unwrap();
            }

            fn read_snapshots(&self, max_packed_rows: usize, mask_words: usize) -> (Vec<i32>, Vec<i32>) {
                let mut host_rmi = vec![-99i32; max_packed_rows];
                let mut host_masks = vec![0i32; max_packed_rows * mask_words];
                self.bind();
                unsafe {
                    self.driver
                        .check(
                            "cuMemcpyDtoH(rmi)",
                            (self.driver.download)(
                                host_rmi.as_mut_ptr() as *mut c_void,
                                self.snap_rmi,
                                max_packed_rows * size_of::<i32>(),
                            ),
                        )
                        .unwrap();
                    self.driver
                        .check(
                            "cuMemcpyDtoH(masks)",
                            (self.driver.download)(
                                host_masks.as_mut_ptr() as *mut c_void,
                                self.snap_masks,
                                max_packed_rows * mask_words * size_of::<i32>(),
                            ),
                        )
                        .unwrap();
                }
                (host_rmi, host_masks)
            }

            fn destroy(self) {
                let Self {
                    driver,
                    context,
                    model_stream,
                    mailbox_host_buf,
                    inputs_ready,
                    ready_event,
                    dev_rmi,
                    dev_masks,
                    snap_rmi,
                    snap_masks,
                    graph,
                    graph_exec,
                    manifest,
                    transfers,
                } = self;
                unsafe {
                    let _ = (driver.context_set)(context);
                }
                drop(transfers);
                drop(manifest);
                drop(inputs_ready);
                drop(mailbox_host_buf);
                drop(model_stream);
                unsafe {
                    let _ = (driver.context_set)(context);
                    let _ = (driver.executable_destroy)(graph_exec);
                    let _ = (driver.graph_destroy)(graph);
                    let _ = (driver.free)(dev_rmi);
                    let _ = (driver.free)(dev_masks);
                    let _ = (driver.free)(snap_rmi);
                    let _ = (driver.free)(snap_masks);
                    let _ = (driver.event_destroy)(ready_event);
                    let _ = (driver.context_destroy)(context);
                }
            }
        }

        let desc = Descriptor {
            mailbox_buffer: "grammar_mailbox".into(),
            row_mask_index_buffer: "grammar_row_mask_index".into(),
            masks_buffer: "grammar_masks".into(),
            ready_event: "grammar_ready".into(),
            max_packed_rows,
            mask_words,
            commit_token_capacity: commit_cap,
            readiness_interval: None,
        };

        // Part 1: Single-host multi-rank shared portable staging across two distinct CUDA contexts.
        {
            let mut root_ctx_seed = null_mut();
            unsafe {
                driver
                    .check("cuCtxCreate_v2", (driver.context_create)(&mut root_ctx_seed, 0, device))
                    .unwrap();
            }
            let shared_ctrl = Controller::new_with_ranks(
                desc.clone(),
                req_cap,
                commit_cap,
                2,
                root_ctx_seed as usize,
                device,
            )
            .unwrap();
            let mut r0 = RankCudaHarness::new(
                Arc::clone(&driver),
                device,
                Arc::clone(&shared_ctrl),
                0,
                req_cap,
                max_packed_rows,
                mask_words,
                commit_cap,
                mb_words,
                mb_bytes,
                rmi_bytes,
                masks_bytes,
            );
            let mut r1 = RankCudaHarness::new(
                Arc::clone(&driver),
                device,
                Arc::clone(&shared_ctrl),
                1,
                req_cap,
                max_packed_rows,
                mask_words,
                commit_cap,
                mb_words,
                mb_bytes,
                rmi_bytes,
                masks_bytes,
            );
            shared_ctrl
                .register_slot(0, 1, Box::new(compiler.compile_json_schema(&schema).unwrap()))
                .unwrap();

            // Peer rank 1 enqueues BEFORE rank 0; rank 0 drives flare-grammar and both contexts
            // observe bit-exact masks via portable mapped staging.
            shared_ctrl.stage_step_hint(1, 4);
            r1.submit_and_launch(1, 4);
            r0.submit_and_launch(1, 4);

            write_mailbox(
                r0.mailbox_host_buf.address() as *mut i64,
                mb_words,
                commit_cap,
                1,
                0,
                1,
                4,
                0,
                &[],
                &[b'{' as u32, b'"' as u32, b'a' as u32],
            );
            r0.sync_and_finish(1);
            r1.sync_and_finish(1);

            let (rmi0, masks0) = r0.read_snapshots(max_packed_rows, mask_words);
            let (rmi1, masks1) = r1.read_snapshots(max_packed_rows, mask_words);
            assert_eq!(rmi0, rmi1);
            assert_eq!(masks0, masks1);
            assert_eq!(&rmi0[..4], &[0, 1, 2, 3]);
            let brace_word = b'{' as usize / 32;
            let brace_bit = 1i32 << (b'{' as usize % 32);
            assert_eq!(masks0[brace_word] & brace_bit, brace_bit);

            // Unconstrained step (dma_rows == 0) sets all -1 on both ranks.
            shared_ctrl.stage_step_hint(2, 0);
            r0.submit_and_launch(2, 4);
            r1.submit_and_launch(2, 4);
            r0.sync_and_finish(2);
            r1.sync_and_finish(2);
            let (rmi0_u, _) = r0.read_snapshots(max_packed_rows, mask_words);
            let (rmi1_u, _) = r1.read_snapshots(max_packed_rows, mask_words);
            assert!(rmi0_u.iter().all(|&v| v == -1));
            assert!(rmi1_u.iter().all(|&v| v == -1));

            // Failure path: peer rank 1 submits & launches while rank 0 never enters `gd.enqueue`.
            // `cancel()` must release fail-closed staging so rank 1's `wait_value` drains cleanly.
            shared_ctrl.stage_step_hint(3, 4);
            r1.submit_and_launch(3, 4);
            shared_ctrl.cancel();
            r1.bind();
            r1.transfers.drain().unwrap();
            r1.model_stream.synchronize().unwrap();

            // Destroy in LIFO context-creation order so `cuCtxDestroy` pops live contexts.
            r1.destroy();
            r0.destroy();
            drop(shared_ctrl);
            unsafe {
                let _ = (driver.context_set)(root_ctx_seed);
                let _ = (driver.context_destroy)(root_ctx_seed);
            }
        }

        // Part 2: Multi-host broadcast root -> remote peer CUDA delivery and mid-wait cancel drain.
        {
            let mut ctx0_seed = null_mut();
            let mut ctx1_seed = null_mut();
            unsafe {
                driver
                    .check("cuCtxCreate_v2", (driver.context_create)(&mut ctx0_seed, 0, device))
                    .unwrap();
                driver
                    .check("cuCtxCreate_v2", (driver.context_create)(&mut ctx1_seed, 0, device))
                    .unwrap();
            }
            let root_ctrl =
                Controller::new(desc.clone(), req_cap, commit_cap, ctx0_seed as usize, device)
                    .unwrap();
            let (rx, ready_flag) = root_ctrl.attach_remote_broadcast();
            let peer_ctrl = Controller::new_remote_peer(
                desc,
                req_cap,
                commit_cap,
                ctx1_seed as usize,
                device,
            )
            .unwrap();
            let mut root = RankCudaHarness::new(
                Arc::clone(&driver),
                device,
                Arc::clone(&root_ctrl),
                0,
                req_cap,
                max_packed_rows,
                mask_words,
                commit_cap,
                mb_words,
                mb_bytes,
                rmi_bytes,
                masks_bytes,
            );
            let mut peer = RankCudaHarness::new(
                Arc::clone(&driver),
                device,
                Arc::clone(&peer_ctrl),
                0,
                req_cap,
                max_packed_rows,
                mask_words,
                commit_cap,
                mb_words,
                mb_bytes,
                rmi_bytes,
                masks_bytes,
            );
            root_ctrl
                .register_slot(0, 1, Box::new(compiler.compile_json_schema(&schema).unwrap()))
                .unwrap();

            root_ctrl.stage_step_hint(1, 4);
            let dma_rows = root_ctrl.plan_remote_step(1, 4);
            assert_eq!(dma_rows, 4);
            peer_ctrl.stage_step_hint(1, dma_rows);

            root.submit_and_launch(1, 4);
            peer.submit_and_launch(1, 4);

            write_mailbox(
                root.mailbox_host_buf.address() as *mut i64,
                mb_words,
                commit_cap,
                1,
                0,
                1,
                4,
                0,
                &[],
                &[b'{' as u32, b'"' as u32, b'a' as u32],
            );
            let frame = rx.recv_timeout(Duration::from_secs(5)).unwrap();
            assert!(ready_flag.load(Ordering::Acquire));
            let (seq, dma_rows, rmi, masks) = frame.decode();
            assert_eq!(seq, frame.sequence);
            peer_ctrl
                .deliver_remote_frame(seq, dma_rows, rmi, masks)
                .unwrap();

            root.sync_and_finish(1);
            peer.sync_and_finish(1);

            let (rmi_root, masks_root) = root.read_snapshots(max_packed_rows, mask_words);
            let (rmi_peer, masks_peer) = peer.read_snapshots(max_packed_rows, mask_words);
            assert_eq!(rmi_root, rmi_peer);
            assert_eq!(masks_root, masks_peer);
            assert_eq!(&rmi_peer[..4], &[0, 1, 2, 3]);

            // Mid-wait peer cancel unblocks queued wait_value and drains cleanly.
            peer_ctrl.stage_step_hint(2, 4);
            peer.submit_and_launch(2, 4);
            peer.bind();
            peer.transfers.cancel();
            peer.transfers.drain().unwrap();
            peer.sync_and_finish(2);

            // Destroy in LIFO context-creation order so `cuCtxDestroy` pops live contexts.
            peer.destroy();
            root.destroy();
            drop(peer_ctrl);
            drop(root_ctrl);
            unsafe {
                let _ = (driver.context_set)(ctx1_seed);
                let _ = (driver.context_destroy)(ctx1_seed);
                let _ = (driver.context_set)(ctx0_seed);
                let _ = (driver.context_destroy)(ctx0_seed);
            }
        }
    }
}
