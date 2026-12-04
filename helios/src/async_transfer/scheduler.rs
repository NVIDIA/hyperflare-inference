/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Deterministic preemptible priority scheduler and lifecycle state machine for `AsyncTransfer`.
//!
//! This module contains no OS or CUDA calls so both unit tests and TLA+ trace conformance
//! exercise the exact production queueing, epoch-cancellation, hardware-depth bounding,
//! bounce-slot ownership, and shutdown-drain state transitions.

use std::collections::VecDeque;

use super::ring::{ChannelState, ErrorCode, ExtentEntry, Priority, ValidatedCommand};

/// Unique monotonic operation ID assigned to every accepted transfer.
pub type OpId = u64;

/// A validated operation waiting in the preemptible host priority queues.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QueuedOp {
    DiskToHost {
        op_id: OpId,
        priority: Priority,
        extent: ExtentEntry,
        host_offset: u64,
        epoch: u64,
        completion_slot: Option<u32>,
        signal_value: u64,
    },
    HostToDev {
        op_id: OpId,
        priority: Priority,
        host_offset: u64,
        device_offset: u64,
        nbytes: u64,
        epoch: u64,
        completion_slot: Option<u32>,
        signal_value: u64,
        /// Internal bounce slot owned by a fused `DiskToDev` op after its IO stage finishes.
        bounce_slot: Option<usize>,
        /// True when this DMA is stage 2 of a fused `DiskToDev` transfer.
        from_disk: bool,
    },
    DiskToDevIo {
        op_id: OpId,
        priority: Priority,
        extent: ExtentEntry,
        host_offset: Option<u64>,
        device_offset: u64,
        epoch: u64,
        completion_slot: Option<u32>,
        signal_value: u64,
    },
}

impl QueuedOp {
    #[inline]
    pub const fn priority(&self) -> Priority {
        match *self {
            Self::DiskToHost { priority, .. }
            | Self::HostToDev { priority, .. }
            | Self::DiskToDevIo { priority, .. } => priority,
        }
    }

    #[inline]
    pub const fn epoch(&self) -> u64 {
        match *self {
            Self::DiskToHost { epoch, .. }
            | Self::HostToDev { epoch, .. }
            | Self::DiskToDevIo { epoch, .. } => epoch,
        }
    }

    #[inline]
    pub const fn bounce_slot(&self) -> Option<usize> {
        match *self {
            Self::HostToDev { bounce_slot, .. } => bounce_slot,
            Self::DiskToHost { .. } | Self::DiskToDevIo { .. } => None,
        }
    }
}

/// An active disk-read operation submitted to the storage backend.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct InflightIo {
    pub op_id: OpId,
    pub priority: Priority,
    pub extent: ExtentEntry,
    pub host_offset: Option<u64>,
    pub bounce_slot: Option<usize>,
    pub device_offset: Option<u64>,
    pub epoch: u64,
    pub completion_slot: Option<u32>,
    pub signal_value: u64,
}

/// An active H2D DMA operation submitted to the Copy Engine stream.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct InflightDma {
    pub op_id: OpId,
    pub priority: Priority,
    pub host_offset: Option<u64>,
    pub bounce_slot: Option<usize>,
    pub device_offset: u64,
    pub nbytes: u64,
    pub epoch: u64,
    pub completion_slot: Option<u32>,
    pub signal_value: u64,
    pub from_disk: bool,
}

/// Completion notification emitted by the scheduler when an operation finishes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CompletionNotice {
    pub op_id: OpId,
    pub completion_slot: Option<u32>,
    pub signal_value: u64,
    pub error: ErrorCode,
    pub bytes_disk_to_host: u64,
    pub bytes_host_to_dev: u64,
    pub bytes_disk_to_dev: u64,
}

/// Deterministic scheduler and lifecycle state machine for one `AsyncTransfer` channel.
#[derive(Clone, Debug)]
pub struct TransferScheduler {
    state: ChannelState,
    active_epoch: u64,
    next_op_id: OpId,
    max_total_io: usize,
    max_bg_io: usize,
    max_total_dma: usize,
    max_bg_dma: usize,
    io_queues: [VecDeque<QueuedOp>; 3],
    dma_queues: [VecDeque<QueuedOp>; 3],
    inflight_io: Vec<InflightIo>,
    inflight_dma: Vec<InflightDma>,
    free_bounce_slots: Vec<usize>,
    total_bounce_slots: usize,
    pub submitted_cmds: u64,
    pub completed_cmds: u64,
    pub canceled_cmds: u64,
    pub rejected_cmds: u64,
}

impl TransferScheduler {
    /// Construct a new `Idle` scheduler with explicit total and background concurrency caps.
    pub fn new(
        max_total_io: usize,
        max_bg_io: usize,
        max_total_dma: usize,
        max_bg_dma: usize,
        bounce_slots: usize,
    ) -> Self {
        let max_total_io = max_total_io.max(1);
        let max_total_dma = max_total_dma.max(1);
        Self {
            state: ChannelState::Idle,
            active_epoch: 0,
            next_op_id: 1,
            max_total_io,
            max_bg_io: max_bg_io.min(max_total_io),
            max_total_dma,
            max_bg_dma: max_bg_dma.min(max_total_dma),
            io_queues: [VecDeque::new(), VecDeque::new(), VecDeque::new()],
            dma_queues: [VecDeque::new(), VecDeque::new(), VecDeque::new()],
            inflight_io: Vec::new(),
            inflight_dma: Vec::new(),
            free_bounce_slots: (0..bounce_slots).rev().collect(),
            total_bounce_slots: bounce_slots,
            submitted_cmds: 0,
            completed_cmds: 0,
            canceled_cmds: 0,
            rejected_cmds: 0,
        }
    }

    #[inline]
    pub const fn state(&self) -> ChannelState {
        self.state
    }

    #[inline]
    pub const fn active_epoch(&self) -> u64 {
        self.active_epoch
    }

    #[inline]
    pub fn inflight_io_count(&self) -> usize {
        self.inflight_io.len()
    }

    #[inline]
    pub fn inflight_dma_count(&self) -> usize {
        self.inflight_dma.len()
    }

    #[inline]
    pub fn bg_io_inflight(&self) -> usize {
        self.inflight_io
            .iter()
            .filter(|op| op.priority.is_background())
            .count()
    }

    #[inline]
    pub fn bg_dma_inflight(&self) -> usize {
        self.inflight_dma
            .iter()
            .filter(|op| op.priority.is_background())
            .count()
    }

    #[inline]
    pub fn queued_io_count(&self) -> usize {
        self.io_queues.iter().map(VecDeque::len).sum()
    }

    #[inline]
    pub fn queued_dma_count(&self) -> usize {
        self.dma_queues.iter().map(VecDeque::len).sum()
    }

    #[inline]
    pub fn free_bounce_count(&self) -> usize {
        self.free_bounce_slots.len()
    }

    #[inline]
    pub const fn total_bounce_slots(&self) -> usize {
        self.total_bounce_slots
    }

    #[inline]
    pub fn bounce_in_io(&self) -> usize {
        self.inflight_io
            .iter()
            .filter(|op| op.bounce_slot.is_some())
            .count()
    }

    #[inline]
    pub fn bounce_in_qdma(&self) -> usize {
        self.dma_queues
            .iter()
            .flat_map(|q| q.iter())
            .filter(|op| op.bounce_slot().is_some())
            .count()
    }

    #[inline]
    pub fn bounce_in_dma(&self) -> usize {
        self.inflight_dma
            .iter()
            .filter(|op| op.bounce_slot.is_some())
            .count()
    }

    /// True only when no storage I/O or Copy Engine DMA is in flight and the channel is idle or stopped.
    #[inline]
    pub fn can_release_memory(&self) -> bool {
        matches!(self.state, ChannelState::Idle | ChannelState::Stopped)
            && self.inflight_io.is_empty()
            && self.inflight_dma.is_empty()
    }

    /// Transition `Idle -> Running` (idempotent when already `Running`).
    pub fn start(&mut self) -> Result<(), &'static str> {
        match self.state {
            ChannelState::Idle => {
                self.state = ChannelState::Running;
                Ok(())
            }
            ChannelState::Running => Ok(()),
            ChannelState::Draining => Err("async transfer channel is draining"),
            ChannelState::Stopped => Err("async transfer channel has already been stopped"),
            ChannelState::FailedDrain => Err("async transfer channel failed to drain"),
        }
    }

    /// Record a rejected malformed command without mutating any hardware queue.
    pub fn record_rejected(&mut self) {
        self.rejected_cmds = self.rejected_cmds.saturating_add(1);
    }

    /// Advance the active epoch monotonically and drop every queued background op with
    /// `op.epoch < active_epoch`. `Demand` operations are never dropped by cancellation.
    pub fn advance_epoch(&mut self, min_epoch: u64) -> u64 {
        if min_epoch <= self.active_epoch {
            return 0;
        }
        self.active_epoch = min_epoch;
        let mut dropped = 0u64;
        for prio in [Priority::Prefetch.index(), Priority::Warm.index()] {
            let before_io = self.io_queues[prio].len();
            self.io_queues[prio].retain(|op| op.epoch() >= min_epoch);
            dropped += (before_io - self.io_queues[prio].len()) as u64;

            let mut kept = VecDeque::with_capacity(self.dma_queues[prio].len());
            while let Some(op) = self.dma_queues[prio].pop_front() {
                if op.epoch() < min_epoch {
                    if let Some(slot) = op.bounce_slot() {
                        self.free_bounce_slots.push(slot);
                    }
                    dropped += 1;
                } else {
                    kept.push_back(op);
                }
            }
            self.dma_queues[prio] = kept;
        }
        self.canceled_cmds = self.canceled_cmds.saturating_add(dropped);
        dropped
    }

    /// Admit one already-validated command into the preemptible host priority queues.
    ///
    /// Returns an immediate [`CompletionNotice`] for `CancelEpoch` or for background commands
    /// whose epoch is already strictly older than `active_epoch`.
    pub fn enqueue(&mut self, cmd: ValidatedCommand) -> Option<CompletionNotice> {
        if self.state != ChannelState::Running {
            self.rejected_cmds = self.rejected_cmds.saturating_add(1);
            return None;
        }
        self.submitted_cmds = self.submitted_cmds.saturating_add(1);
        match cmd {
            ValidatedCommand::CancelEpoch {
                min_epoch,
                completion_slot,
                signal_value,
            } => {
                self.advance_epoch(min_epoch);
                self.completed_cmds = self.completed_cmds.saturating_add(1);
                Some(CompletionNotice {
                    op_id: 0,
                    completion_slot,
                    signal_value,
                    error: ErrorCode::Ok,
                    bytes_disk_to_host: 0,
                    bytes_host_to_dev: 0,
                    bytes_disk_to_dev: 0,
                })
            }
            ValidatedCommand::DiskToHost {
                priority,
                extent,
                host_offset,
                epoch,
                completion_slot,
                signal_value,
            } => {
                if priority.is_background() && epoch < self.active_epoch {
                    self.canceled_cmds = self.canceled_cmds.saturating_add(1);
                    return None;
                }
                let op_id = self.next_op_id;
                self.next_op_id = self.next_op_id.wrapping_add(1).max(1);
                self.io_queues[priority.index()].push_back(QueuedOp::DiskToHost {
                    op_id,
                    priority,
                    extent,
                    host_offset,
                    epoch,
                    completion_slot,
                    signal_value,
                });
                None
            }
            ValidatedCommand::HostToDev {
                priority,
                host_offset,
                device_offset,
                nbytes,
                epoch,
                completion_slot,
                signal_value,
            } => {
                if priority.is_background() && epoch < self.active_epoch {
                    self.canceled_cmds = self.canceled_cmds.saturating_add(1);
                    return None;
                }
                let op_id = self.next_op_id;
                self.next_op_id = self.next_op_id.wrapping_add(1).max(1);
                self.dma_queues[priority.index()].push_back(QueuedOp::HostToDev {
                    op_id,
                    priority,
                    host_offset,
                    device_offset,
                    nbytes,
                    epoch,
                    completion_slot,
                    signal_value,
                    bounce_slot: None,
                    from_disk: false,
                });
                None
            }
            ValidatedCommand::DiskToDev {
                priority,
                extent,
                host_offset,
                device_offset,
                epoch,
                completion_slot,
                signal_value,
            } => {
                if priority.is_background() && epoch < self.active_epoch {
                    self.canceled_cmds = self.canceled_cmds.saturating_add(1);
                    return None;
                }
                let op_id = self.next_op_id;
                self.next_op_id = self.next_op_id.wrapping_add(1).max(1);
                self.io_queues[priority.index()].push_back(QueuedOp::DiskToDevIo {
                    op_id,
                    priority,
                    extent,
                    host_offset,
                    device_offset,
                    epoch,
                    completion_slot,
                    signal_value,
                });
                None
            }
        }
    }

    /// Pop the highest-priority eligible storage read allowed by total and background IO caps.
    pub fn pop_next_io(&mut self) -> Option<InflightIo> {
        if self.state != ChannelState::Running || self.inflight_io.len() >= self.max_total_io {
            return None;
        }
        let bg_used = self.bg_io_inflight();
        for prio in [Priority::Demand, Priority::Prefetch, Priority::Warm] {
            if prio.is_background() && bg_used >= self.max_bg_io {
                continue;
            }
            let queue = &mut self.io_queues[prio.index()];
            while let Some(front) = queue.front().copied() {
                if prio.is_background() && front.epoch() < self.active_epoch {
                    queue.pop_front();
                    self.canceled_cmds = self.canceled_cmds.saturating_add(1);
                    continue;
                }
                let needs_bounce = matches!(
                    front,
                    QueuedOp::DiskToDevIo {
                        host_offset: None,
                        ..
                    }
                );
                if needs_bounce && self.free_bounce_slots.is_empty() {
                    break;
                }
                let op = queue.pop_front().unwrap();
                let bounce_slot = if needs_bounce {
                    self.free_bounce_slots.pop()
                } else {
                    None
                };
                let inflight = match op {
                    QueuedOp::DiskToHost {
                        op_id,
                        priority,
                        extent,
                        host_offset,
                        epoch,
                        completion_slot,
                        signal_value,
                    } => InflightIo {
                        op_id,
                        priority,
                        extent,
                        host_offset: Some(host_offset),
                        bounce_slot: None,
                        device_offset: None,
                        epoch,
                        completion_slot,
                        signal_value,
                    },
                    QueuedOp::DiskToDevIo {
                        op_id,
                        priority,
                        extent,
                        host_offset,
                        device_offset,
                        epoch,
                        completion_slot,
                        signal_value,
                    } => InflightIo {
                        op_id,
                        priority,
                        extent,
                        host_offset,
                        bounce_slot,
                        device_offset: Some(device_offset),
                        epoch,
                        completion_slot,
                        signal_value,
                    },
                    QueuedOp::HostToDev { .. } => unreachable!(),
                };
                self.inflight_io.push(inflight);
                return Some(inflight);
            }
        }
        None
    }

    /// Record completion of an in-flight storage read.
    ///
    /// A successful fused `DiskToDev` read transitions into `dma_queues` while still `Running`
    /// (unless canceled by `active_epoch` as a background op); during `Draining`, fused stage 2
    /// is skipped and any bounce slot is returned so drain always terminates.
    pub fn complete_io(&mut self, op_id: OpId, ok: bool) -> Option<CompletionNotice> {
        let pos = self.inflight_io.iter().position(|op| op.op_id == op_id)?;
        let op = self.inflight_io.swap_remove(pos);

        if let Some(device_offset) = op.device_offset {
            let stale_bg = op.priority.is_background() && op.epoch < self.active_epoch;
            if ok && self.state == ChannelState::Running && !stale_bg {
                self.dma_queues[op.priority.index()].push_back(QueuedOp::HostToDev {
                    op_id: op.op_id,
                    priority: op.priority,
                    host_offset: op.host_offset.unwrap_or(0),
                    device_offset,
                    nbytes: op.extent.nbytes,
                    epoch: op.epoch,
                    completion_slot: op.completion_slot,
                    signal_value: op.signal_value,
                    bounce_slot: op.bounce_slot,
                    from_disk: true,
                });
                return None;
            }
            if let Some(slot) = op.bounce_slot {
                self.free_bounce_slots.push(slot);
            }
            if !ok {
                self.completed_cmds = self.completed_cmds.saturating_add(1);
                return Some(CompletionNotice {
                    op_id: op.op_id,
                    completion_slot: op.completion_slot,
                    signal_value: op.signal_value,
                    error: ErrorCode::IoFailure,
                    bytes_disk_to_host: 0,
                    bytes_host_to_dev: 0,
                    bytes_disk_to_dev: 0,
                });
            }
            self.canceled_cmds = self.canceled_cmds.saturating_add(1);
            return None;
        }

        self.completed_cmds = self.completed_cmds.saturating_add(1);
        Some(CompletionNotice {
            op_id: op.op_id,
            completion_slot: op.completion_slot,
            signal_value: op.signal_value,
            error: if ok {
                ErrorCode::Ok
            } else {
                ErrorCode::IoFailure
            },
            bytes_disk_to_host: if ok { op.extent.nbytes } else { 0 },
            bytes_host_to_dev: 0,
            bytes_disk_to_dev: 0,
        })
    }

    /// Pop the highest-priority eligible H2D DMA allowed by total and background DMA caps.
    pub fn pop_next_dma(&mut self) -> Option<InflightDma> {
        if self.state != ChannelState::Running || self.inflight_dma.len() >= self.max_total_dma {
            return None;
        }
        let bg_used = self.bg_dma_inflight();
        for prio in [Priority::Demand, Priority::Prefetch, Priority::Warm] {
            if prio.is_background() && bg_used >= self.max_bg_dma {
                continue;
            }
            let queue = &mut self.dma_queues[prio.index()];
            while let Some(op) = queue.pop_front() {
                if prio.is_background() && op.epoch() < self.active_epoch {
                    if let Some(slot) = op.bounce_slot() {
                        self.free_bounce_slots.push(slot);
                    }
                    self.canceled_cmds = self.canceled_cmds.saturating_add(1);
                    continue;
                }
                let QueuedOp::HostToDev {
                    op_id,
                    priority,
                    host_offset,
                    device_offset,
                    nbytes,
                    epoch,
                    completion_slot,
                    signal_value,
                    bounce_slot,
                    from_disk,
                } = op
                else {
                    unreachable!();
                };
                let inflight = InflightDma {
                    op_id,
                    priority,
                    host_offset: if bounce_slot.is_some() {
                        None
                    } else {
                        Some(host_offset)
                    },
                    bounce_slot,
                    device_offset,
                    nbytes,
                    epoch,
                    completion_slot,
                    signal_value,
                    from_disk,
                };
                self.inflight_dma.push(inflight);
                return Some(inflight);
            }
        }
        None
    }

    /// Record completion of an in-flight Copy Engine DMA transfer.
    pub fn complete_dma(&mut self, op_id: OpId, ok: bool) -> Option<CompletionNotice> {
        let pos = self.inflight_dma.iter().position(|op| op.op_id == op_id)?;
        let op = self.inflight_dma.swap_remove(pos);
        if let Some(slot) = op.bounce_slot {
            self.free_bounce_slots.push(slot);
        }
        self.completed_cmds = self.completed_cmds.saturating_add(1);
        Some(CompletionNotice {
            op_id: op.op_id,
            completion_slot: op.completion_slot,
            signal_value: op.signal_value,
            error: if ok {
                ErrorCode::Ok
            } else {
                ErrorCode::CudaFailure
            },
            bytes_disk_to_host: 0,
            bytes_host_to_dev: if ok && !op.from_disk { op.nbytes } else { 0 },
            bytes_disk_to_dev: if ok && op.from_disk { op.nbytes } else { 0 },
        })
    }

    /// Begin shutdown drain: transition `Running -> Draining` and drop all unstarted queued ops.
    ///
    /// Transitions `Idle -> Stopped` immediately. Returns `Err` if already `FailedDrain`.
    pub fn begin_drain(&mut self) -> Result<ChannelState, &'static str> {
        match self.state {
            ChannelState::Idle => {
                self.state = ChannelState::Stopped;
                Ok(self.state)
            }
            ChannelState::Running => {
                self.state = ChannelState::Draining;
                let mut dropped = 0u64;
                for q in &mut self.io_queues {
                    dropped += q.len() as u64;
                    q.clear();
                }
                for q in &mut self.dma_queues {
                    while let Some(op) = q.pop_front() {
                        if let Some(slot) = op.bounce_slot() {
                            self.free_bounce_slots.push(slot);
                        }
                        dropped += 1;
                    }
                }
                self.canceled_cmds = self.canceled_cmds.saturating_add(dropped);
                Ok(self.state)
            }
            ChannelState::Draining => Ok(self.state),
            ChannelState::Stopped => Ok(self.state),
            ChannelState::FailedDrain => Err("async transfer channel failed to drain"),
        }
    }

    /// Finalize drain after storage and CUDA stream drain attempts complete.
    ///
    /// Enters `Stopped` only if every in-flight IO and DMA finished and `stream_drained` is true;
    /// otherwise transitions to `FailedDrain` so callers retain backing memory until process exit.
    pub fn finish_drain(&mut self, stream_drained: bool) -> Result<(), &'static str> {
        match self.state {
            ChannelState::Stopped => Ok(()),
            ChannelState::Draining => {
                if stream_drained && self.inflight_io.is_empty() && self.inflight_dma.is_empty() {
                    self.state = ChannelState::Stopped;
                    Ok(())
                } else {
                    self.state = ChannelState::FailedDrain;
                    Err("async transfer channel failed to confirm hardware drain")
                }
            }
            ChannelState::Idle => {
                self.state = ChannelState::Stopped;
                Ok(())
            }
            ChannelState::Running => Err("cannot finish drain before begin_drain"),
            ChannelState::FailedDrain => Err("async transfer channel failed to drain"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ext(nbytes: u64) -> ExtentEntry {
        ExtentEntry {
            file_index: 0,
            offset: 4096,
            nbytes,
        }
    }

    #[test]
    fn demand_preempts_background_and_survives_cancel_epoch() {
        let mut sched = TransferScheduler::new(4, 1, 4, 1, 2);
        sched.start().unwrap();
        // Queue two warm/prefetch DMAs and one demand DMA in epoch 1.
        sched.enqueue(ValidatedCommand::HostToDev {
            priority: Priority::Warm,
            host_offset: 0,
            device_offset: 0,
            nbytes: 4096,
            epoch: 1,
            completion_slot: Some(0),
            signal_value: 1,
        });
        sched.enqueue(ValidatedCommand::HostToDev {
            priority: Priority::Prefetch,
            host_offset: 4096,
            device_offset: 4096,
            nbytes: 4096,
            epoch: 1,
            completion_slot: Some(1),
            signal_value: 2,
        });
        sched.enqueue(ValidatedCommand::HostToDev {
            priority: Priority::Demand,
            host_offset: 8192,
            device_offset: 8192,
            nbytes: 4096,
            epoch: 1,
            completion_slot: Some(2),
            signal_value: 3,
        });
        // Cancel epoch 2 drops Warm and Prefetch, leaving Demand intact.
        let notice = sched
            .enqueue(ValidatedCommand::CancelEpoch {
                min_epoch: 2,
                completion_slot: Some(3),
                signal_value: 99,
            })
            .unwrap();
        assert_eq!(notice.signal_value, 99);
        assert_eq!(sched.canceled_cmds, 2);
        assert_eq!(sched.queued_dma_count(), 1);
        let op = sched.pop_next_dma().unwrap();
        assert_eq!(op.priority, Priority::Demand);
        assert_eq!(op.signal_value, 3);
        assert!(sched.pop_next_dma().is_none());
    }

    #[test]
    fn background_depth_is_capped_while_demand_dispatches_immediately() {
        let mut sched = TransferScheduler::new(4, 1, 4, 1, 2);
        sched.start().unwrap();
        for i in 0..3u64 {
            sched.enqueue(ValidatedCommand::HostToDev {
                priority: Priority::Prefetch,
                host_offset: i * 4096,
                device_offset: i * 4096,
                nbytes: 4096,
                epoch: 5,
                completion_slot: Some(i as u32),
                signal_value: i + 1,
            });
        }
        // Only one background DMA may enter hardware (max_bg_dma = 1).
        let bg = sched.pop_next_dma().unwrap();
        assert_eq!(bg.priority, Priority::Prefetch);
        assert!(sched.pop_next_dma().is_none());
        // A newly arriving Demand op jumps ahead immediately despite bg_used == max_bg_dma.
        sched.enqueue(ValidatedCommand::HostToDev {
            priority: Priority::Demand,
            host_offset: 0,
            device_offset: 0,
            nbytes: 4096,
            epoch: 5,
            completion_slot: Some(7),
            signal_value: 77,
        });
        let dem = sched.pop_next_dma().unwrap();
        assert_eq!(dem.priority, Priority::Demand);
        assert_eq!(dem.signal_value, 77);
    }

    #[test]
    fn fused_disk_to_dev_preserves_bounce_slot_across_drain_and_completion() {
        let mut sched = TransferScheduler::new(2, 1, 2, 1, 1);
        sched.start().unwrap();
        sched.enqueue(ValidatedCommand::DiskToDev {
            priority: Priority::Demand,
            extent: ext(8192),
            host_offset: None,
            device_offset: 0,
            epoch: 1,
            completion_slot: Some(0),
            signal_value: 55,
        });
        let io = sched.pop_next_io().unwrap();
        assert_eq!(io.bounce_slot, Some(0));
        assert_eq!(sched.free_bounce_count(), 0);
        // Completing IO queues stage-2 DMA keeping bounce_slot=0.
        assert!(sched.complete_io(io.op_id, true).is_none());
        let dma = sched.pop_next_dma().unwrap();
        assert_eq!(dma.bounce_slot, Some(0));
        assert!(dma.from_disk);
        // Cannot release memory while DMA is in flight.
        assert!(!sched.can_release_memory());
        let notice = sched.complete_dma(dma.op_id, true).unwrap();
        assert_eq!(notice.bytes_disk_to_dev, 8192);
        assert_eq!(sched.free_bounce_count(), 1);
        sched.begin_drain().unwrap();
        sched.finish_drain(true).unwrap();
        assert!(sched.can_release_memory());
    }

    #[test]
    fn failed_drain_never_permits_memory_release() {
        let mut sched = TransferScheduler::new(2, 1, 2, 1, 1);
        sched.start().unwrap();
        sched.enqueue(ValidatedCommand::DiskToHost {
            priority: Priority::Demand,
            extent: ext(4096),
            host_offset: 0,
            epoch: 1,
            completion_slot: None,
            signal_value: 0,
        });
        let _io = sched.pop_next_io().unwrap();
        sched.begin_drain().unwrap();
        assert!(sched.finish_drain(true).is_err());
        assert_eq!(sched.state(), ChannelState::FailedDrain);
        assert!(!sched.can_release_memory());
    }
}
