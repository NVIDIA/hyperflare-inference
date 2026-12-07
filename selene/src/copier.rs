/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! The seam through which the GPU tier copies pages and rows to and from host slots.

use std::{
    sync::{Arc, Mutex},
    time::{Duration, Instant},
};

use crate::{JobId, Layout, PageId, Result, StateSlotId};

/// Jobs a store may have outstanding per rank; `submit` fails when full.
pub const QUEUE_DEPTH: usize = 16;
/// Longest `close` waits for outstanding jobs before reporting them.
pub const CLOSE_TIMEOUT: Duration = Duration::from_secs(30);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Direction {
    /// GPU ids to host slots.
    Out,
    /// Host slots to GPU ids.
    In,
}

/// One window of a record: up to [`crate::slab::WINDOW_PAGES`] pages and
/// optionally the row. `pages` pairs a GPU page id with the host address of
/// the page slot holding that page's record across ranks.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Job {
    pub id: JobId,
    pub window: u32,
    pub codec: Option<Arc<crate::codec_copy::Window>>,
    pub direction: Direction,
    /// Inbound pages and row contain one verified share, reused by every local rank.
    pub replication: crate::record::Replication,
    pub pages: Vec<(PageId, usize)>,
    pub row: Option<(StateSlotId, Vec<usize>)>,
}

/// Per-rank timing breakdown for one completed copier window.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RankTiming {
    /// Active transfer duration on this rank (worker dequeue to reply minus gate wait).
    pub active: Duration,
    /// Cumulative time this rank spent blocked acquiring the shared Copy Engine gate.
    pub gate_wait: Duration,
    /// Number of gated copy batches this rank executed on this window (`0` if ungated).
    pub gated_batches: u32,
}

#[derive(Debug)]
pub struct Reply {
    pub id: JobId,
    pub window: u32,
    pub direction: Direction,
    pub result: Result<()>,
    /// Bytes copied across every rank.
    pub bytes: u64,
    /// Wall time from submission to the last rank's completion.
    pub elapsed: Duration,
    /// Active transfer time on the slowest participating rank for a successful
    /// transfer, excluding worker queue wait, execution-gate wait, and host poll
    /// delay. Includes per-rank codec work and stream synchronization. `None`
    /// (for copiers that do not report it or on failed replies) falls back to
    /// [`Self::elapsed`].
    pub active_elapsed: Option<Duration>,
    /// Optional per-rank active/gate breakdown for multi-rank copiers. Empty when
    /// unavailable (consumers fall back to [`Self::active_elapsed`]).
    pub rank_timing: Vec<RankTiming>,
}

impl Reply {
    /// Active transfer duration for hardware capability pricing, falling back
    /// to wall-clock [`Self::elapsed`] when the copier does not report one.
    pub fn active_elapsed(&self) -> Duration {
        self.active_elapsed.unwrap_or(self.elapsed)
    }
}

/// Summary of non-overlapping copier wait across all windows of one restore.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct CopierWaitSummary {
    /// Total copier wait excluded from active transfer pricing (queue + gate + poll lag).
    pub(crate) excluded_wait: Duration,
    /// Portion of `excluded_wait` spent blocked in `CopyEngineGate`.
    pub(crate) gate_wait: Duration,
    /// Sum of per-window slowest-rank gated copy batch counts (`0` when ungated or unreported).
    pub(crate) gated_batches: u32,
}

/// Accumulates non-overlapping wall time spent with at least one copier job in
/// flight alongside the sum of per-job active durations so multi-window stores
/// (`DiskStore`, `PooledStore`) exclude copier queue wait, execution-gate wait,
/// and host poll lag without double-counting concurrent windows.
#[derive(Default, Debug)]
pub(crate) struct CopierWaitTracker {
    in_flight: usize,
    busy_since: Option<Instant>,
    total_excluded_wait: Duration,
    total_gate_wait: Duration,
    total_gated_batches: u32,
    burst_active: Duration,
    burst_rank_active: Vec<Duration>,
    burst_rank_gate_wait: Vec<Duration>,
    burst_gated_batches: u32,
    burst_missing_rank_timing: bool,
    reported_active: bool,
    missing_active: bool,
}

impl CopierWaitTracker {
    pub(crate) fn on_submit(&mut self) {
        if self.in_flight == 0 {
            self.busy_since = Some(Instant::now());
        }
        self.in_flight += 1;
    }

    pub(crate) fn on_reply(&mut self, ok: bool, active_elapsed: Option<Duration>) {
        self.on_reply_timing(ok, active_elapsed, &[]);
    }

    fn burst_totals(&self, burst_wall: Duration) -> (Duration, Duration, Duration, u32) {
        let raw_active = if !self.burst_missing_rank_timing && !self.burst_rank_active.is_empty() {
            self.burst_rank_active
                .iter()
                .copied()
                .max()
                .unwrap_or(Duration::ZERO)
        } else {
            self.burst_active
        };
        let active = raw_active.min(burst_wall);
        let excluded = burst_wall.saturating_sub(active);
        let (gate, batches) =
            if !self.burst_missing_rank_timing && !self.burst_rank_active.is_empty() {
                let mut best_gate = Duration::ZERO;
                for r in 0..self.burst_rank_active.len() {
                    let r_active = self.burst_rank_active[r];
                    let r_gate = self.burst_rank_gate_wait[r];
                    let r_total = r_active.saturating_add(r_gate);
                    // Only gate wait that actually pushed this rank past the active
                    // critical path can be attributed as recurring gate delay; host
                    // poll lag after every rank finished remains fixed wait.
                    let excess = r_total.saturating_sub(active).min(r_gate).min(excluded);
                    best_gate = best_gate.max(excess);
                }
                (best_gate, self.burst_gated_batches)
            } else {
                (Duration::ZERO, 0)
            };
        (active, excluded, gate, batches)
    }

    pub(crate) fn on_reply_timing(
        &mut self,
        ok: bool,
        active_elapsed: Option<Duration>,
        rank_timing: &[RankTiming],
    ) {
        if ok {
            match active_elapsed {
                Some(active) => {
                    self.burst_active = self.burst_active.saturating_add(active);
                    self.reported_active = true;
                    if rank_timing.is_empty() {
                        self.burst_missing_rank_timing = true;
                    } else {
                        if self.burst_rank_active.len() < rank_timing.len() {
                            self.burst_rank_active
                                .resize(rank_timing.len(), Duration::ZERO);
                            self.burst_rank_gate_wait
                                .resize(rank_timing.len(), Duration::ZERO);
                        }
                        let mut win_max_batches = 0u32;
                        for (r, rt) in rank_timing.iter().enumerate() {
                            self.burst_rank_active[r] =
                                self.burst_rank_active[r].saturating_add(rt.active);
                            self.burst_rank_gate_wait[r] =
                                self.burst_rank_gate_wait[r].saturating_add(rt.gate_wait);
                            win_max_batches = win_max_batches.max(rt.gated_batches);
                        }
                        self.burst_gated_batches =
                            self.burst_gated_batches.saturating_add(win_max_batches);
                    }
                }
                None => {
                    self.missing_active = true;
                    self.burst_missing_rank_timing = true;
                }
            }
        }
        self.in_flight = self.in_flight.saturating_sub(1);
        if self.in_flight == 0 {
            let burst_wall = self
                .busy_since
                .take()
                .map_or(Duration::ZERO, |s| s.elapsed());
            let (_active, excluded, gate, batches) = self.burst_totals(burst_wall);
            self.total_excluded_wait = self.total_excluded_wait.saturating_add(excluded);
            self.total_gate_wait = self.total_gate_wait.saturating_add(gate);
            self.total_gated_batches = self.total_gated_batches.saturating_add(batches);
            self.burst_active = Duration::ZERO;
            self.burst_rank_active.clear();
            self.burst_rank_gate_wait.clear();
            self.burst_gated_batches = 0;
            self.burst_missing_rank_timing = false;
        }
    }

    /// Wall wait attributable to copier queuing, execution-gate blocking, or
    /// host poll lag, plus gate-batch breakdown when reported. Returns zero
    /// unless every successful copier job reported `active_elapsed`.
    pub(crate) fn summary(&self) -> CopierWaitSummary {
        if !(self.reported_active && !self.missing_active) {
            return CopierWaitSummary::default();
        }
        let mut excluded_wait = self.total_excluded_wait;
        let mut gate_wait = self.total_gate_wait;
        let mut gated_batches = self.total_gated_batches;
        if let Some(since) = self.busy_since {
            let (_, ex, gw, gb) = self.burst_totals(since.elapsed());
            excluded_wait = excluded_wait.saturating_add(ex);
            gate_wait = gate_wait.saturating_add(gw);
            gated_batches = gated_batches.saturating_add(gb);
        }
        CopierWaitSummary {
            excluded_wait,
            gate_wait: gate_wait.min(excluded_wait),
            gated_batches,
        }
    }

    pub(crate) fn excluded_wait(&self) -> Duration {
        self.summary().excluded_wait
    }
}

/// Copies the pages and row a job names between GPU ids and host slots.
///
/// A job may not name a page id or a slot address twice. Memory and disk keep
/// independent copiers, so one tier's queue never delays the other's.
pub trait PageCopier: Send {
    /// The cross-rank record layout the copier moves.
    fn layout(&self) -> &Layout;

    /// Per-rank byte cap per gated Copy Engine batch when the copier reacquires
    /// a shared execution gate between batches (`None` when ungated).
    fn gate_batch_bytes(&self) -> Option<u64> {
        None
    }

    fn decode_counters(&self) -> Option<crate::codec_copy::DecodeCounters> {
        None
    }

    fn codec_profile(&self) -> Option<[u8; 32]> {
        None
    }
    /// Every codec profile this copier can decode on restore (write profile plus any
    /// read-through compatibility profile for mixed CPU/GPU caches).
    fn codec_receive_profiles(&self) -> Vec<[u8; 32]> {
        self.codec_profile().into_iter().collect()
    }
    /// When `Some`, `MemoryStore` captures raw bytes directly into its pinned
    /// DRAM slabs on the CUDA transfer thread and encodes them asynchronously
    /// on a bounded host worker pool before publishing the record.
    #[cfg(feature = "codec")]
    fn async_host_codec(&self) -> Option<crate::codec_copy::HostEncoder> {
        None
    }
    /// Queue the job on every rank without waiting.
    ///
    /// `Err` means the job was rejected and no reply follows. After `Ok`,
    /// exactly one [`Reply`] follows from `poll`, once every participating rank
    /// has drained, including when submission failed on some ranks: the ranks
    /// that did accept the job complete their copies and the reply carries the
    /// error. A failure is reported only after the destination ids are
    /// quiescent.
    fn submit(&mut self, job: Job) -> Result<()>;

    /// Collect replies whose every rank has completed.
    fn poll(&mut self, replies: &mut Vec<Reply>);

    /// Accepted jobs whose replies `poll` has not yet returned.
    fn in_flight(&self) -> usize;

    /// Wait up to [`CLOSE_TIMEOUT`] for outstanding jobs, discarding their
    /// replies, then stop the copier. `Err` means copies may still be running:
    /// the caller must keep every slot and GPU id they reference alive.
    fn close(&mut self) -> Result<()>;
}

/// A copier shared between the stores of one tier.
pub type SharedCopier = Arc<Mutex<dyn PageCopier>>;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn copier_wait_tracker_measures_non_overlapping_wall_union_and_requires_active_reports() {
        // Two overlapping windows: wall union is measured once while active sums both windows.
        let mut tracker = CopierWaitTracker::default();
        tracker.on_submit();
        std::thread::sleep(Duration::from_millis(25));
        tracker.on_submit();
        std::thread::sleep(Duration::from_millis(25));
        tracker.on_reply(true, Some(Duration::from_millis(2)));
        std::thread::sleep(Duration::from_millis(25));
        tracker.on_reply(true, Some(Duration::from_millis(3)));

        let excluded = tracker.excluded_wait();
        assert!(
            excluded >= Duration::from_millis(55) && excluded <= Duration::from_millis(300),
            "expected excluded wait to cover union wall (~75 ms) minus active (5 ms), got {excluded:?}"
        );

        // If any successful reply omits active_elapsed, excluded_wait conservatively returns zero.
        let mut partial = CopierWaitTracker::default();
        partial.on_submit();
        std::thread::sleep(Duration::from_millis(20));
        partial.on_reply(true, Some(Duration::from_millis(1)));
        partial.on_submit();
        std::thread::sleep(Duration::from_millis(20));
        partial.on_reply(true, None);
        assert_eq!(partial.excluded_wait(), Duration::ZERO);

        // Active exceeding wall saturates cleanly at zero without underflow.
        let mut fast = CopierWaitTracker::default();
        fast.on_submit();
        fast.on_reply(true, Some(Duration::from_secs(10)));
        assert_eq!(fast.excluded_wait(), Duration::ZERO);
    }

    #[test]
    fn non_critical_rank_gate_wait_never_converts_poll_lag_to_recurring_gate_wait() {
        let mut tracker = CopierWaitTracker::default();
        tracker.in_flight = 1;
        tracker.busy_since = Some(Instant::now() - Duration::from_millis(150));
        tracker.on_reply_timing(
            true,
            Some(Duration::from_millis(100)),
            &[
                RankTiming {
                    active: Duration::from_millis(100),
                    gate_wait: Duration::ZERO,
                    gated_batches: 1,
                },
                RankTiming {
                    active: Duration::from_millis(1),
                    gate_wait: Duration::from_millis(80),
                    gated_batches: 1,
                },
            ],
        );
        let summary = tracker.summary();
        assert!(
            summary.excluded_wait >= Duration::from_millis(45),
            "poll lag must stay in excluded_wait: {summary:?}"
        );
        assert_eq!(
            summary.gate_wait,
            Duration::ZERO,
            "poll lag must not be reclassified as recurring gate_wait: {summary:?}"
        );
        assert_eq!(summary.gated_batches, 1);
    }
}
