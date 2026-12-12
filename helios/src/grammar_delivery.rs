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
    pub vocab_word_offset: usize,
}

impl Descriptor {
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

/// Decoded per-lane mailbox record produced by a captured graph.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DecodedLane {
    pub slot: usize,
    pub generation: u64,
    pub row_offset: usize,
    pub row_count: usize,
    pub last_commit_seq: u64,
    pub last_emitted: Vec<u32>,
    pub proposed: Vec<u32>,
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

/// Validate mailbox slice length and decode clamped header counts without heap allocation.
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
    let lane_count = usize::try_from(words[0]).unwrap_or(0).min(request_capacity);
    let packed_rows = usize::try_from(words[1]).unwrap_or(0).min(max_packed_rows);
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
    if row_count == 0 || row_count > commit_token_capacity || row_end > header.packed_rows {
        return None;
    }
    let last_commit_seq = u64::try_from(words[base + 4]).unwrap_or(0);
    let emitted_count = usize::try_from(words[base + 5])
        .unwrap_or(0)
        .min(commit_token_capacity);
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

/// Decode active lane descriptors and token slices from an `i64` mailbox snapshot.
pub fn decode_mailbox_lanes(
    words: &[i64],
    request_capacity: usize,
    max_packed_rows: usize,
    commit_token_capacity: usize,
) -> Result<(usize, Vec<DecodedLane>)> {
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
    let mut lanes = Vec::with_capacity(header.lane_count);
    for lane in 0..header.lane_count {
        let Some(span) = decode_mailbox_lane_at(
            words,
            lane,
            header,
            request_capacity,
            commit_token_capacity,
        ) else {
            continue;
        };
        let mut last_emitted = Vec::with_capacity(span.emitted_count);
        for &raw in &words[span.emitted_start..span.emitted_start + span.emitted_count] {
            if let Ok(tok) = u32::try_from(raw) {
                last_emitted.push(tok);
            }
        }
        let mut proposed = Vec::with_capacity(span.draft_count);
        for &raw in &words[span.proposed_start..span.proposed_start + span.draft_count] {
            if let Ok(tok) = u32::try_from(raw) {
                proposed.push(tok);
            } else {
                // Invalid draft sentinel stops further speculation cleanly.
                break;
            }
        }
        lanes.push(DecodedLane {
            slot: span.slot,
            generation: span.generation,
            row_offset: span.row_offset,
            row_count: span.row_count,
            last_commit_seq: span.last_commit_seq,
            last_emitted,
            proposed,
        });
    }
    Ok((header.packed_rows, lanes))
}

struct SlotEntry {
    generation: u64,
    applied_commit_seq: u64,
    evaluator: Box<dyn GrammarEvaluator>,
    error: Option<Error>,
}

/// Core pure frame-processing routine shared by the live worker thread and deterministic CPU tests.
///
/// Advances each constrained lane's evaluator via depth-1 commit carryover when
/// `last_commit_seq > applied_commit_seq`, computes conditional speculative bitmasks
/// into compact staging rows, isolates per-slot evaluator errors by writing zero masks
/// (triggering GPU `INVALID_DISTRIBUTION` on that lane only), and populates `row_mask_index`.
fn evaluate_frame_lanes(
    lanes: &[DecodedLane],
    slots: &mut [Option<SlotEntry>; REQUEST_LANES],
    row_mask_index: &mut [i32],
    compact_masks: &mut [i32],
    dma_rows: usize,
    word_offset: usize,
    mask_words: usize,
) {
    row_mask_index.fill(-1);

    struct PlannedLane<'a> {
        lane: &'a DecodedLane,
        entry: SlotEntry,
        compact_base: usize,
        overflowed_dma: bool,
    }

    let mut planned: Vec<PlannedLane<'_>> = Vec::new();
    let mut cursor = 0usize;
    for lane in lanes {
        let matches = slots[lane.slot]
            .as_ref()
            .is_some_and(|entry| entry.generation == lane.generation);
        if !matches {
            continue;
        }
        let entry = slots[lane.slot].take().unwrap();
        let fits = cursor
            .checked_add(lane.row_count)
            .is_some_and(|end| end <= dma_rows);
        let compact_base = if fits {
            let base = cursor;
            cursor += lane.row_count;
            base
        } else {
            0
        };
        planned.push(PlannedLane {
            lane,
            entry,
            compact_base,
            overflowed_dma: !fits,
        });
    }

    if planned.is_empty() {
        return;
    }

    // Reserve row 0 as an all-zero fail-closed fallback if any lane overflowed dma_rows.
    let mut any_overflow = false;
    for item in &planned {
        if item.overflowed_dma {
            any_overflow = true;
            break;
        }
    }
    if any_overflow && dma_rows > 0 && compact_masks.len() >= mask_words {
        compact_masks[..mask_words].fill(0);
    }

    let process_one = |item: &mut PlannedLane<'_>, mask_slice: &mut [i32]| -> Vec<i32> {
        let count = item.lane.row_count;
        let mut indices = vec![-1i32; count];
        if item.overflowed_dma {
            item.entry.error.get_or_insert_with(|| {
                Error::execution(
                    ExecutionError::Completion,
                    "constrained packed rows exceeded staged grammar DMA capacity",
                )
            });
            if dma_rows > 0 {
                indices.fill(0);
            }
            return indices;
        }
        if item.entry.error.is_some() {
            mask_slice.fill(0);
            for (r, slot_idx) in indices.iter_mut().enumerate() {
                *slot_idx = (item.compact_base + r) as i32;
            }
            return indices;
        }
        if item.lane.last_commit_seq > item.entry.applied_commit_seq {
            if let Err(error) = item.entry.evaluator.advance_committed(&item.lane.last_emitted) {
                item.entry.error = Some(error);
                mask_slice.fill(0);
                for (r, slot_idx) in indices.iter_mut().enumerate() {
                    *slot_idx = (item.compact_base + r) as i32;
                }
                return indices;
            }
            item.entry.applied_commit_seq = item.lane.last_commit_seq;
        }
        match item.entry.evaluator.compute_speculative_masks(
            &item.lane.proposed,
            count,
            word_offset,
            mask_words,
            mask_slice,
        ) {
            Ok(reachable) => {
                let reachable = reachable.min(count);
                let mut prev_slot: Option<(usize, i32)> = None;
                let last_reachable_idx = (reachable > 0).then(|| (item.compact_base + reachable - 1) as i32);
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
                    if row_words.iter().all(|&w| w == -1) {
                        // All vocabulary bits are permitted: skip device mask load.
                        *slot_idx = -1;
                        prev_slot = None;
                    } else if let Some((prev_r, prev_idx)) = prev_slot
                        && row_words == &mask_slice[prev_r * mask_words..(prev_r + 1) * mask_words]
                    {
                        // Alias identical adjacent compact masks for GPU L2 locality.
                        *slot_idx = prev_idx;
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
        indices
    };

    let row_assignments: Vec<(usize, Vec<i32>)> = if planned.len() == 1 {
        let item = &mut planned[0];
        let slice = if item.overflowed_dma {
            &mut compact_masks[0..0]
        } else {
            let start = item.compact_base * mask_words;
            let end = (item.compact_base + item.lane.row_count) * mask_words;
            &mut compact_masks[start..end]
        };
        let indices = process_one(item, slice);
        vec![(item.lane.row_offset, indices)]
    } else {
        // Split `compact_masks` into disjoint mutable slices matching `compact_base` order.
        let mut slices: Vec<&mut [i32]> = Vec::with_capacity(planned.len());
        let mut rest = compact_masks;
        let mut consumed = 0usize;
        for item in &planned {
            if item.overflowed_dma {
                slices.push(&mut []);
            } else {
                let gap = (item.compact_base - consumed) * mask_words;
                let (_, after_gap) = rest.split_at_mut(gap);
                let len = item.lane.row_count * mask_words;
                let (mine, tail) = after_gap.split_at_mut(len);
                slices.push(mine);
                rest = tail;
                consumed = item.compact_base + item.lane.row_count;
            }
        }
        let mut results: Vec<(usize, Vec<i32>)> = planned
            .iter()
            .map(|p| (p.lane.row_offset, Vec::new()))
            .collect();
        rayon::scope(|scope| {
            for ((item, slice), out) in planned
                .iter_mut()
                .zip(slices.into_iter())
                .zip(results.iter_mut())
            {
                scope.spawn(move |_| {
                    out.1 = process_one(item, slice);
                });
            }
        });
        results
    };

    for (row_offset, indices) in row_assignments {
        for (r, idx) in indices.into_iter().enumerate() {
            if let Some(dst) = row_mask_index.get_mut(row_offset + r) {
                *dst = idx;
            }
        }
    }
    for item in planned {
        slots[item.lane.slot] = Some(item.entry);
    }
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
    active: bool,
}

#[derive(Default)]
struct FrameTable {
    frames: [FrameState; STAGING_FRAMES],
}

impl FrameTable {
    fn validate_start(&self, sequence: u64) -> Result<()> {
        let frame = sequence as usize % STAGING_FRAMES;
        if self.frames[frame].active {
            return Err(Error::execution(
                ExecutionError::State,
                "grammar delivery staging frame reused before prior submission finished",
            ));
        }
        Ok(())
    }

    fn begin_frame(&mut self, sequence: u64) -> Result<(usize, u32)> {
        let frame = sequence as usize % STAGING_FRAMES;
        if self.frames[frame].active {
            return Err(Error::execution(
                ExecutionError::State,
                "grammar delivery staging frame reused before prior submission finished",
            ));
        }
        let next = self.frames[frame].generation.wrapping_add(1);
        let generation = if next == 0 { 1 } else { next };
        self.frames[frame] = FrameState {
            sequence,
            generation,
            active: true,
        };
        Ok((frame, generation))
    }

    fn finish_frame(&mut self, sequence: u64) -> Result<()> {
        let frame = sequence as usize % STAGING_FRAMES;
        if !self.frames[frame].active || self.frames[frame].sequence != sequence {
            return Err(Error::execution(
                ExecutionError::State,
                "grammar delivery completion does not match its active staging frame",
            ));
        }
        self.frames[frame].active = false;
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
    ConfirmCommitted {
        slot: usize,
        generation: u64,
        seq: u64,
        tokens: Vec<u32>,
    },
    Unregister {
        slot: usize,
        generation: u64,
    },
    Take {
        slot: usize,
        generation: u64,
        reply: mpsc::SyncSender<Option<(Box<dyn GrammarEvaluator>, Option<Error>)>>,
    },
    ProcessFrame(FrameJob),
    Shutdown,
}

/// Shared host controller and background `flare-grammar` worker for one rank group.
pub struct Controller {
    descriptor: Descriptor,
    request_capacity: usize,
    staging: Arc<[Staging; STAGING_FRAMES]>,
    unconstrained_index: PinnedHost,
    frames: Mutex<FrameTable>,
    step_hints: Mutex<HashMap<u64, usize>>,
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

impl Controller {
    /// Allocate two-frame pinned staging buffers and spawn the `flare-grammar` worker thread.
    pub fn new(
        descriptor: Descriptor,
        request_capacity: usize,
        completion_token_capacity: usize,
        context: usize,
        device: i32,
    ) -> Result<Arc<Self>> {
        descriptor.validate(request_capacity, completion_token_capacity)?;
        let stream = Stream::open(context, device)?;
        let index_bytes = descriptor.row_mask_index_bytes().unwrap();
        let masks_bytes = descriptor.masks_bytes().unwrap();
        let make_staging = || -> Result<Staging> {
            let mut row_mask_index = stream.host_buffer(index_bytes)?;
            for chunk in row_mask_index.bytes_mut().chunks_exact_mut(4) {
                chunk.copy_from_slice(&(-1i32).to_ne_bytes());
            }
            let mut masks = stream.host_buffer(masks_bytes)?;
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
        let mut unconstrained_index = stream.host_buffer(index_bytes)?;
        for chunk in unconstrained_index.bytes_mut().chunks_exact_mut(4) {
            chunk.copy_from_slice(&(-1i32).to_ne_bytes());
        }
        let cancelled = Arc::new(AtomicBool::new(false));
        let (sender, receiver) = mpsc::channel();
        let worker_staging = Arc::clone(&staging);
        let worker_cancelled = Arc::clone(&cancelled);
        let worker_descriptor = descriptor.clone();
        let worker = thread::Builder::new()
            .name("flare-grammar".into())
            .spawn(move || {
                run_grammar_worker(
                    receiver,
                    worker_staging,
                    worker_cancelled,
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
        Ok(Arc::new(Self {
            descriptor,
            request_capacity,
            staging,
            unconstrained_index,
            frames: Mutex::new(FrameTable::default()),
            step_hints: Mutex::new(HashMap::new()),
            active_slots: AtomicU64::new(0),
            cancelled,
            sender: Mutex::new(Some(sender)),
            worker: Mutex::new(Some(worker)),
        }))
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
        self.active_slots
            .fetch_or(1u64 << slot, Ordering::Release);
        self.send(Command::Register {
            slot,
            generation,
            evaluator,
        })
    }

    /// Asynchronously record committed tokens after frame completion so slots that skip
    /// subsequent steps remain synchronized with emitted output.
    pub fn confirm_committed(
        &self,
        slot: usize,
        generation: u64,
        seq: u64,
        tokens: Vec<u32>,
    ) -> Result<()> {
        if slot >= self.request_capacity {
            return Ok(());
        }
        self.send(Command::ConfirmCommitted {
            slot,
            generation,
            seq,
            tokens,
        })
    }

    /// Drop the slot's registered grammar evaluator once the request retires.
    pub fn unregister_slot(&self, slot: usize, generation: u64) {
        if slot < self.request_capacity {
            self.active_slots
                .fetch_and(!(1u64 << slot), Ordering::Release);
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
        self.active_slots
            .fetch_and(!(1u64 << slot), Ordering::Release);
        let (reply_tx, reply_rx) = mpsc::sync_channel(1);
        self.send(Command::Take {
            slot,
            generation,
            reply: reply_tx,
        })?;
        reply_rx.recv().map_err(|error| {
            ExecutionError::Worker(Failure::caused_by(
                "flare-grammar worker exited during slot reclamation",
                error,
            ))
            .into()
        })
    }

    /// Supply the exact upper bound on constrained packed rows for `sequence` right before
    /// `submit_step`, allowing unconstrained frames to bypass CPU wakeup and DMA entirely.
    pub fn stage_step_hint(&self, sequence: u64, constrained_rows: usize) {
        let mut hints = self.step_hints.lock().unwrap_or_else(|e| e.into_inner());
        hints.insert(sequence, constrained_rows.min(self.descriptor.max_packed_rows));
    }

    /// Remove an unused step hint when submission returns `Ok(None)` or fails before launch.
    pub fn clear_step_hint(&self, sequence: u64) {
        let mut hints = self.step_hints.lock().unwrap_or_else(|e| e.into_inner());
        hints.remove(&sequence);
    }

    fn take_step_hint(&self, sequence: u64, fallback_packed_rows: usize) -> usize {
        let mut hints = self.step_hints.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(rows) = hints.remove(&sequence) {
            rows
        } else if self.active_slot_mask() == 0 {
            0
        } else {
            fallback_packed_rows.min(self.descriptor.max_packed_rows)
        }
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

    pub fn cancel(&self) {
        self.cancelled.store(true, Ordering::Release);
    }

    fn validate_start(&self, sequence: u64) -> Result<()> {
        self.frames
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .validate_start(sequence)
    }

    fn begin_frame(&self, sequence: u64) -> Result<(usize, u32)> {
        self.frames
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .begin_frame(sequence)
    }

    fn finish_frame(&self, sequence: u64) -> Result<()> {
        self.frames
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .finish_frame(sequence)
    }
}

fn run_grammar_worker(
    receiver: mpsc::Receiver<Command>,
    staging: Arc<[Staging; STAGING_FRAMES]>,
    cancelled: Arc<AtomicBool>,
    descriptor: Descriptor,
    request_capacity: usize,
) {
    let mut slots: [Option<SlotEntry>; REQUEST_LANES] = std::array::from_fn(|_| None);
    while let Ok(command) = receiver.recv() {
        match command {
            Command::Register {
                slot,
                generation,
                evaluator,
            } => {
                apply_slot_register(&mut slots, request_capacity, slot, generation, evaluator);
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
                let _ = reply.send(taken);
            }
            Command::ProcessFrame(job) => {
                process_frame_job(
                    &job,
                    &mut slots,
                    &staging[job.frame],
                    &cancelled,
                    &descriptor,
                    request_capacity,
                );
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

fn process_frame_job(
    job: &FrameJob,
    slots: &mut [Option<SlotEntry>; REQUEST_LANES],
    staging: &Staging,
    cancelled: &AtomicBool,
    descriptor: &Descriptor,
    request_capacity: usize,
) {
    let flag_addr = job.mailbox_host + (job.mailbox_words - 1) * size_of::<i64>();
    let flag = unsafe { &*(flag_addr as *const AtomicI64) };
    let target = job.sequence as i64;
    let mut spins = 0u32;
    while flag.load(Ordering::Acquire) != target {
        if cancelled.load(Ordering::Acquire) {
            // Always release staging on cancellation so `transfer.stream` drains cleanly.
            let index_slice = unsafe {
                std::slice::from_raw_parts_mut(
                    staging.row_mask_index.address() as *mut i32,
                    descriptor.max_packed_rows,
                )
            };
            index_slice.fill(-1);
            publish_staging_ready(staging, job.generation);
            return;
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

    match decode_mailbox_lanes(
        mailbox_words,
        request_capacity,
        descriptor.max_packed_rows,
        descriptor.commit_token_capacity,
    ) {
        Ok((_packed_rows, lanes)) => {
            evaluate_frame_lanes(
                &lanes,
                slots,
                row_mask_index,
                compact_masks,
                job.dma_rows,
                descriptor.vocab_word_offset,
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
}

/// Rank-bound handle stored on `ExecutionManifest` linking a core's CUDA event and controller.
#[derive(Clone)]
pub struct Binding {
    pub controller: Arc<Controller>,
    pub event: usize,
}

impl std::fmt::Debug for Binding {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GrammarDeliveryBinding")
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
        let mut flags = [0usize; STAGING_FRAMES];
        let mut mapped_index = [0usize; STAGING_FRAMES];
        let mut mapped_masks = [0usize; STAGING_FRAMES];
        for (frame, staging) in binding.controller.staging.iter().enumerate() {
            flags[frame] = stream.mapped_address(&staging.ready)?;
            if map_data {
                mapped_index[frame] = stream.mapped_address(&staging.row_mask_index)?;
                mapped_masks[frame] = stream.mapped_address(&staging.masks)?;
            }
        }
        let mapped_unconstrained = if map_data {
            stream.mapped_address(&binding.controller.unconstrained_index)?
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
        self.binding.controller.validate_start(sequence)
    }

    pub fn enqueue(
        &mut self,
        sequence: u64,
        packed_tokens: usize,
        inputs_ready: &Event,
        compute: Option<&crate::queued_copy::QueuedCopy>,
    ) -> Result<()> {
        let (frame, generation) = self.binding.controller.begin_frame(sequence)?;
        let dma_rows = self
            .binding
            .controller
            .take_step_hint(sequence, packed_tokens);
        let desc = self.binding.controller.descriptor();
        let index_bytes = desc.row_mask_index_bytes().unwrap();

        if dma_rows == 0 {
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
                            &self.binding.controller.unconstrained_index,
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
            return Ok(());
        }

        self.device_index_unconstrained = false;
        let mask_bytes = dma_rows * desc.mask_row_bytes().unwrap();
        let job = FrameJob {
            sequence,
            frame,
            generation,
            mailbox_host: self.mailbox_host,
            mailbox_words: self.mailbox_words,
            dma_rows,
        };
        if let Err(error) = self.binding.controller.send(Command::ProcessFrame(job)) {
            let _ = self.binding.controller.finish_frame(sequence);
            return Err(error);
        }
        let staging = &self.binding.controller.staging[frame];
        self.stream.wait(inputs_ready)?;
        unsafe {
            match compute {
                Some(kernel) => {
                    kernel.wait_for_rows(&self.stream, self.flags[frame], generation)?;
                    kernel.copy(
                        &self.stream,
                        self.device_row_mask_index,
                        self.mapped_index[frame],
                        index_bytes,
                    )?;
                    kernel.copy(
                        &self.stream,
                        self.device_masks,
                        self.mapped_masks[frame],
                        mask_bytes,
                    )?;
                }
                None => {
                    self.stream.wait_value(self.flags[frame], generation)?;
                    self.stream.upload(
                        self.device_row_mask_index,
                        &staging.row_mask_index,
                        0,
                        index_bytes,
                    )?;
                    self.stream
                        .upload(self.device_masks, &staging.masks, 0, mask_bytes)?;
                }
            }
            self.stream.record_borrowed(self.binding.event)?;
        }
        Ok(())
    }

    pub fn finish(&self, sequence: u64) -> Result<()> {
        self.binding.controller.finish_frame(sequence)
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
                assert!(span.row_count >= 1);
                assert!(span.row_count <= COMMIT_CAP);
                assert!(span.row_offset + span.row_count <= header.packed_rows);
                assert!(span.emitted_count <= COMMIT_CAP);
                assert!(span.draft_count == span.row_count - 1);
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
        evaluate_frame_lanes(&lanes, &mut slots, &mut rmi, &mut masks, 4, 0, 2);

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
        evaluate_frame_lanes(&lanes, &mut slots, &mut rmi, &mut masks, 4, 0, 1);

        // Slot 0 failed closed (zero masks); slot 1 received exact masks for tokens 3 and 4.
        assert!(slots[0].as_ref().unwrap().error.is_some());
        assert!(slots[1].as_ref().unwrap().error.is_none());
        assert_eq!(masks[rmi[0] as usize], 0);
        assert_eq!(masks[rmi[1] as usize], 0);
        assert_eq!(masks[rmi[2] as usize], 1 << 3);
        assert_eq!(masks[rmi[3] as usize], 1 << 4);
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
                frames: FrameTable::default(),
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
                let (p, _gen) = h.frames.begin_frame(seq).unwrap();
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
                evaluate_frame_lanes(&lanes, &mut h.slots, &mut rmi, &mut masks, packed, 0, 1);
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
                h.frames.finish_frame(seq).unwrap();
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
        assert!(h1.frames.validate_start(3).is_err());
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
            vocab_word_offset: 0,
        };
        let controller = Controller::new(desc, req_cap, commit_cap, ctx_usize, device).unwrap();
        let binding = Binding {
            controller: Arc::clone(&controller),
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
            offload: None,
            async_transfer_channels: 0,
            queued_upload_module: None,
            peer_copy_graphs: vec![],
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
}
