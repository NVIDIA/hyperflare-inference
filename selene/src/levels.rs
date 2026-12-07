/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Fixed copy priority and costs observed from completed restores.
use std::time::{Duration, Instant};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Level {
    ThisGpu,
    NeighbourGpu,
    HostDram,
    HostNvme,
    RemoteNvme,
}
impl Level {
    fn index(self) -> usize {
        match self {
            Self::ThisGpu => 0,
            Self::NeighbourGpu => 1,
            Self::HostDram => 2,
            Self::HostNvme => 3,
            Self::RemoteNvme => 4,
        }
    }
}

/// A pessimistic rate doubles back toward its seed every interval without a
/// new sample: a tier refused on its estimate would otherwise never be read
/// again, so one slow transfer would refuse its restores for good. A restore
/// in flight holds the estimate, so a slow device is probed once per interval.
/// Two slow samples in the median need two probe cycles to be outvoted.
const RECOVERY: Duration = Duration::from_secs(10);

/// Bytes per second, using the median of the last three completed transfers.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Rate {
    seed: f64,
    median: f64,
    samples: [f64; 3],
    count: usize,
    next: usize,
    last: Option<Instant>,
    #[cfg(test)]
    aged: Duration,
}
impl Rate {
    pub(crate) fn new(seed: f64) -> Self {
        Self {
            seed,
            median: seed,
            samples: [0.0; 3],
            count: 0,
            next: 0,
            last: None,
            #[cfg(test)]
            aged: Duration::ZERO,
        }
    }
    pub(crate) fn observe(&mut self, bytes: u64, elapsed: Duration) {
        if bytes == 0 || elapsed.is_zero() {
            return;
        }
        self.samples[self.next] = bytes as f64 / elapsed.as_secs_f64();
        self.next = (self.next + 1) % 3;
        self.count = (self.count + 1).min(3);
        self.last = Some(Instant::now());
        #[cfg(test)]
        {
            self.aged = Duration::ZERO;
        }
        let mut values = self.samples;
        values[..self.count].sort_by(f64::total_cmp);
        self.median = values[self.count / 2];
    }
    pub(crate) fn get(&self) -> f64 {
        match self.last {
            Some(last) if self.median < self.seed => {
                #[cfg(test)]
                let elapsed = last.elapsed().saturating_add(self.aged);
                #[cfg(not(test))]
                let elapsed = last.elapsed();
                (self.median * 2f64.powf(elapsed.as_secs_f64() / RECOVERY.as_secs_f64()))
                    .min(self.seed)
            }
            _ => self.median,
        }
    }
    /// A restore started: hold the estimate at the median until it reports.
    pub(crate) fn started(&mut self) {
        if self.median < self.seed {
            self.last = Some(Instant::now());
            #[cfg(test)]
            {
                self.aged = Duration::ZERO;
            }
        }
    }
    #[cfg(test)]
    pub(crate) fn age(&mut self, by: Duration) {
        if self.last.is_some() {
            self.aged = self.aged.saturating_add(by);
        }
    }
}

/// Floor below which decayed additive wait rounds to exact zero (1 microsecond,
/// matching the Prometheus wait gauge resolution) so transient spikes recover
/// cleanly to zero in finite time.
const WAIT_FLOOR_SECONDS: f64 = 1e-6;

/// Additive non-copy wait latency (queueing and GPU copy-engine gate wait) in
/// seconds, using the lower median of the last three completed restores.
///
/// Decays exponentially by half every [`RECOVERY`] interval while idle so
/// transient contention clears on its own, freezes the current decayed value
/// while one or more restores are in flight (`started()` / `finished()`)
/// without resurrecting a stale aged median, and uses the lower median on even
/// sample counts (optimistic for latency, symmetric with [`Rate`]'s upper
/// median for throughput) so a single fast probe clears a single slow spike.
fn idle_decay(last: Option<Instant>) -> f64 {
    match last {
        Some(last) => 0.5f64.powf(last.elapsed().as_secs_f64() / RECOVERY.as_secs_f64()),
        None => 1.0,
    }
}

fn floor_wait(seconds: f64) -> f64 {
    if seconds < WAIT_FLOOR_SECONDS {
        0.0
    } else {
        seconds
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct Latency {
    median: f64,
    samples: [f64; 3],
    count: usize,
    next: usize,
    last: Option<Instant>,
    in_flight: usize,
    held: f64,
    held_decay: f64,
    hold_started: Option<Instant>,
}

impl Latency {
    fn decayed_now(&self) -> f64 {
        if self.median <= 0.0 || self.last.is_none() {
            return 0.0;
        }
        floor_wait(self.median * idle_decay(self.last))
    }

    fn effective_decay(&self) -> f64 {
        if self.in_flight > 0 {
            self.held_decay
        } else {
            idle_decay(self.last)
        }
    }

    pub(crate) fn observe(&mut self, wait: Duration) {
        // Decay previously recorded samples by the effective idle decay (frozen at
        // `held_decay` while a restore is in flight) before adding the new sample
        // so a clean restore never resurrects stale aged spikes and an in-flight
        // hold never erodes while a primary is active.
        if self.last.is_some() {
            let decay = self.effective_decay();
            for sample in &mut self.samples[..self.count] {
                *sample = floor_wait(*sample * decay);
            }
        }
        self.samples[self.next] = wait.as_secs_f64();
        self.next = (self.next + 1) % 3;
        self.count = (self.count + 1).min(3);
        let now = Instant::now();
        self.last = Some(now);
        let mut values = self.samples;
        values[..self.count].sort_by(f64::total_cmp);
        self.median = values[(self.count - 1) / 2];
        if self.in_flight > 0 {
            self.held = self.median;
            self.held_decay = 1.0;
            self.hold_started = Some(now);
        }
    }

    /// Upward-only observation for coalesced followers riding a pre-existing
    /// primary transfer: may only raise (never lower) the held estimate, current
    /// decayed estimate, or stored rolling median.
    pub(crate) fn observe_upward(&mut self, wait: Duration) {
        let prev_get = self.get();
        let prev_median = self.median;
        let sample = wait.as_secs_f64();
        if sample <= prev_get.max(prev_median) {
            return;
        }
        let mut candidate = *self;
        if candidate.in_flight > 0 && candidate.last.is_some() {
            let decay = candidate.held_decay;
            for existing in &mut candidate.samples[..candidate.count] {
                *existing = floor_wait(*existing * decay);
            }
        }
        candidate.samples[candidate.next] = sample;
        candidate.next = (candidate.next + 1) % 3;
        candidate.count = (candidate.count + 1).min(3);
        let now = Instant::now();
        candidate.last = Some(now);
        let mut values = candidate.samples;
        values[..candidate.count].sort_by(f64::total_cmp);
        candidate.median = values[(candidate.count - 1) / 2];
        if candidate.in_flight > 0 {
            candidate.held = prev_get.max(candidate.median);
            candidate.held_decay = 1.0;
            candidate.hold_started = Some(now);
        }
        let ok = if self.in_flight > 0 {
            candidate.get() >= prev_get
        } else {
            candidate.get() >= prev_get && candidate.median >= prev_median
        };
        if ok {
            *self = candidate;
        }
    }

    pub(crate) fn get(&self) -> f64 {
        if self.in_flight > 0 {
            self.held
        } else {
            self.decayed_now()
        }
    }

    /// Un-decayed rolling median wait in seconds.
    #[cfg(test)]
    pub(crate) fn median(&self) -> f64 {
        self.median
    }

    /// A restore started: freeze the current wait estimate until all in-flight
    /// restores complete, without resurrecting an already-decayed spike.
    pub(crate) fn started(&mut self) {
        if self.in_flight == 0 {
            let now = Instant::now();
            self.held = self.decayed_now();
            self.held_decay = idle_decay(self.last);
            self.hold_started = Some(now);
        }
        self.in_flight += 1;
    }

    /// A restore finished (succeeded or failed): release its in-flight hold
    /// without counting the busy in-flight interval as idle recovery time.
    pub(crate) fn finished(&mut self) {
        debug_assert!(
            self.in_flight > 0,
            "Latency::finished called without a matching started()"
        );
        self.in_flight = self.in_flight.saturating_sub(1);
        if self.in_flight == 0 {
            if let Some(hold_started) = self.hold_started.take() {
                let now = Instant::now();
                let busy = now.saturating_duration_since(hold_started);
                self.last = self.last.map(|last| {
                    last.checked_add(busy)
                        .map_or(now, |shifted| shifted.min(now))
                });
            }
        }
    }

    #[cfg(test)]
    pub(crate) fn age(&mut self, by: Duration) {
        self.last = self
            .last
            .map(|last| last.checked_sub(by).expect("clock since boot"));
        self.hold_started = self
            .hold_started
            .map(|t| t.checked_sub(by).expect("clock since boot"));
    }
}

/// One paired restore observation combining active transfer cost, one-time
/// non-copy wait (queueing / host poll lag), and per-gated-batch wait.
///
/// Evaluating each paired sample at the candidate transfer byte count and taking
/// the median prediction prevents independent medians from mixing a fast active
/// copy from one restore with a zero wait from another restore, while accounting
/// for recurring `CopyEngineGate` reacquisitions on multi-batch transfers.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct RestoreSample {
    /// Active copy seconds per byte (`active_secs / bytes`; never zero for a
    /// positive-byte observation).
    seconds_per_byte: f64,
    /// Fixed per-restore non-copy wait in seconds (paid once per restore).
    fixed_wait: f64,
    /// Per-gated-batch wait in seconds (`gate_wait / observed_batches`; paid
    /// once per expected `CopyEngineGate` batch on the slowest rank).
    batch_wait: f64,
}

impl RestoreSample {
    fn decayed(self, decay: f64, seed_spb: f64) -> Self {
        // Pull active seconds-per-byte smoothly back toward the tier seed from
        // both slower and faster observations during idle periods.
        let seconds_per_byte = seed_spb + (self.seconds_per_byte - seed_spb) * decay;
        Self {
            seconds_per_byte,
            fixed_wait: floor_wait(self.fixed_wait * decay),
            batch_wait: floor_wait(self.batch_wait * decay),
        }
    }

    fn predict(self, bytes: u64, candidate_batches: u32) -> f64 {
        let batches = f64::from(candidate_batches.max(1));
        self.fixed_wait + batches * self.batch_wait + (bytes as f64) * self.seconds_per_byte
    }
}

fn lower_median_of(values: &mut [f64]) -> f64 {
    values.sort_by(f64::total_cmp);
    values[(values.len() - 1) / 2]
}

/// Minimum non-zero host-cache record alignment (4 KiB page) used as the
/// lower byte boundary for `RestoreCost::observe_upward` global dominance so
/// sub-millisecond poll-lag jitter at `bytes = 0` never rejects genuine
/// multi-kilobyte slowdowns while still proving dominance for every real
/// transfer `(bytes >= min_bytes, batches >= 1)`.
const MIN_DOMINANCE_BYTES: u64 = 4096;

/// Componentwise dominance between two affine restore-cost planes over every
/// `(bytes >= min_bytes, batches >= 1)`.
///
/// Rewriting `predict(b, k) = predict(min_bytes, 1) + (k - 1) * batch_wait + (b - min_bytes) * seconds_per_byte`
/// expresses the difference as a linear combination with non-negative
/// coefficients `(1, k - 1, b - min_bytes)`, so checking `predict(min_bytes, 1)`
/// and both slopes proves dominance across the entire domain.
fn sample_dominates(a: RestoreSample, b: RestoreSample, min_bytes: u64) -> bool {
    a.predict(min_bytes, 1) >= b.predict(min_bytes, 1)
        && a.batch_wait >= b.batch_wait
        && a.seconds_per_byte >= b.seconds_per_byte
}

/// Sufficient, dimensionally exact global dominance condition over every
/// `(bytes >= min_bytes, batches >= 1)` when adding or replacing one sample in
/// `RestoreCost::observe_upward`.
fn upward_dominates_everywhere(
    prev: &[RestoreSample],
    new_sample: RestoreSample,
    evict_idx: usize,
    seed_spb: f64,
    min_bytes: u64,
) -> bool {
    match prev.len() {
        0 => new_sample.seconds_per_byte >= seed_spb,
        1 => sample_dominates(new_sample, prev[0], min_bytes),
        // Inserting a 3rd plane into a 2-sample lower median (`min(p0, p1)`) yields
        // `median(p0, p1, new) >= min(p0, p1)` at every `(bytes, batches)`.
        2 => true,
        3 => {
            let old = prev[evict_idx];
            if sample_dominates(new_sample, old, min_bytes) {
                return true;
            }
            let o0 = prev[(evict_idx + 1) % 3];
            let o1 = prev[(evict_idx + 2) % 3];
            sample_dominates(new_sample, o0, min_bytes)
                && sample_dominates(new_sample, o1, min_bytes)
        }
        _ => false,
    }
}

/// Paired-observation restore duration estimator for admission pricing.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct RestoreCost {
    seed_rate: f64,
    gate_batch_bytes: Option<u64>,
    samples: [RestoreSample; 3],
    count: usize,
    next: usize,
    last: Option<Instant>,
    in_flight: usize,
    held_decay: f64,
    hold_started: Option<Instant>,
}

impl RestoreCost {
    pub(crate) fn new(seed_rate: f64, gate_batch_bytes: Option<u64>) -> Self {
        Self {
            seed_rate,
            gate_batch_bytes,
            samples: [RestoreSample::default(); 3],
            count: 0,
            next: 0,
            last: None,
            in_flight: 0,
            held_decay: 1.0,
            hold_started: None,
        }
    }

    pub(crate) fn set_gate_batch_bytes(&mut self, gate_batch_bytes: Option<u64>) {
        self.gate_batch_bytes = gate_batch_bytes;
    }

    fn seed_spb(&self) -> f64 {
        1.0 / self.seed_rate.max(1.0)
    }

    fn effective_decay(&self) -> f64 {
        if self.in_flight > 0 {
            self.held_decay
        } else {
            idle_decay(self.last)
        }
    }

    fn decayed_samples(&self, decay: f64) -> ([RestoreSample; 3], usize) {
        let seed_spb = self.seed_spb();
        let mut out = [RestoreSample::default(); 3];
        for (slot, sample) in out[..self.count]
            .iter_mut()
            .zip(&self.samples[..self.count])
        {
            *slot = sample.decayed(decay, seed_spb);
        }
        (out, self.count)
    }

    fn fallback_spb(&self) -> f64 {
        if self.count == 0 {
            return self.seed_spb();
        }
        let (decayed, n) = self.decayed_samples(self.effective_decay());
        let mut slopes = [0.0; 3];
        for (slot, sample) in slopes[..n].iter_mut().zip(&decayed[..n]) {
            *slot = sample.seconds_per_byte;
        }
        lower_median_of(&mut slopes[..n])
    }

    fn make_sample(
        &self,
        bytes: u64,
        active: Duration,
        fixed_wait: Duration,
        gate_wait: Duration,
        gated_batches: u32,
        fallback_batches: u32,
    ) -> RestoreSample {
        // Treat an unmeasurably short zero active duration as missing slope
        // evidence (matching `Rate::observe`) rather than infinite bandwidth.
        let seconds_per_byte = if active.is_zero() {
            self.fallback_spb()
        } else {
            active.as_secs_f64() / bytes as f64
        };
        let batch_wait = if !gate_wait.is_zero() {
            let obs_batches = if gated_batches > 0 {
                f64::from(gated_batches)
            } else {
                f64::from(fallback_batches.max(1))
            };
            gate_wait.as_secs_f64() / obs_batches
        } else {
            0.0
        };
        RestoreSample {
            seconds_per_byte,
            fixed_wait: fixed_wait.as_secs_f64(),
            batch_wait,
        }
    }

    pub(crate) fn observe(
        &mut self,
        bytes: u64,
        active: Duration,
        fixed_wait: Duration,
        gate_wait: Duration,
        gated_batches: u32,
        fallback_batches: u32,
    ) {
        if bytes == 0 {
            return;
        }
        let sample = self.make_sample(
            bytes,
            active,
            fixed_wait,
            gate_wait,
            gated_batches,
            fallback_batches,
        );
        if self.last.is_some() {
            let decay = self.effective_decay();
            let seed_spb = self.seed_spb();
            for existing in &mut self.samples[..self.count] {
                *existing = existing.decayed(decay, seed_spb);
            }
        }
        self.samples[self.next] = sample;
        self.next = (self.next + 1) % 3;
        self.count = (self.count + 1).min(3);
        let now = Instant::now();
        self.last = Some(now);
        if self.in_flight > 0 {
            self.held_decay = 1.0;
            self.hold_started = Some(now);
        }
    }

    /// Upward-only paired observation for coalesced disk followers riding a
    /// pre-existing transfer: only records when the follower's predicted time at
    /// `(bytes, candidate_batches)` exceeds both the current effective and
    /// un-decayed estimates, AND the sufficient componentwise dominance condition
    /// guarantees the resulting estimator cannot decrease at any `(bytes, batches)`.
    pub(crate) fn observe_upward(
        &mut self,
        bytes: u64,
        candidate_batches: u32,
        active: Duration,
        fixed_wait: Duration,
        gate_wait: Duration,
        gated_batches: u32,
    ) {
        if bytes == 0 {
            return;
        }
        let sample = self.make_sample(
            bytes,
            active,
            fixed_wait,
            gate_wait,
            gated_batches,
            candidate_batches,
        );
        let new_pred = sample.predict(bytes, candidate_batches);
        // Capture one decay factor so pre- and post-insertion comparisons evaluate
        // at a single instant and stale un-decayed spikes never block a slower
        // coalesced follower after idle decay.
        let decay = self.effective_decay();
        let prev_est = self.estimate_with_decay(bytes, candidate_batches, decay);
        if new_pred <= prev_est {
            return;
        }
        let (prev_eff_samples, prev_n) = self.decayed_samples(decay);
        let seed_spb = self.seed_spb();
        // A coalesced follower is upward-only and must not report an optimistically
        // faster active slope than the sample it would compete with or evict. When
        // fixed wait can absorb the difference, re-attribute that portion from
        // `fixed_wait` into `seconds_per_byte` so total predicted time at `bytes`
        // stays unchanged while preserving non-decreasing slope across sizes.
        let floor_spb = match prev_n {
            0 => seed_spb,
            1 => prev_eff_samples[0].seconds_per_byte,
            3 => prev_eff_samples[self.next].seconds_per_byte,
            _ => 0.0,
        };
        let mut sample = sample;
        if sample.seconds_per_byte < floor_spb {
            let delta = (floor_spb - sample.seconds_per_byte) * (bytes as f64);
            if delta <= sample.fixed_wait {
                sample.fixed_wait -= delta;
                sample.seconds_per_byte = floor_spb;
            }
        }
        let min_bytes = MIN_DOMINANCE_BYTES.min(bytes);
        if !upward_dominates_everywhere(
            &prev_eff_samples[..prev_n],
            sample,
            self.next,
            seed_spb,
            min_bytes,
        ) {
            return;
        }
        let mut candidate = *self;
        if candidate.last.is_some() {
            candidate.samples[..prev_n].copy_from_slice(&prev_eff_samples[..prev_n]);
        }
        candidate.samples[candidate.next] = sample;
        candidate.next = (candidate.next + 1) % 3;
        candidate.count = (candidate.count + 1).min(3);
        let now = Instant::now();
        candidate.last = Some(now);
        if candidate.in_flight > 0 {
            candidate.held_decay = 1.0;
            candidate.hold_started = Some(now);
        }
        if candidate.estimate_with_decay(bytes, candidate_batches, 1.0) >= prev_est {
            *self = candidate;
        }
    }

    fn estimate_with_decay(&self, bytes: u64, candidate_batches: u32, decay: f64) -> f64 {
        if bytes == 0 {
            return 0.0;
        }
        if self.count == 0 {
            return bytes as f64 / self.seed_rate.max(1.0);
        }
        let seed_spb = self.seed_spb();
        let mut predictions = [0.0; 3];
        for (slot, sample) in predictions[..self.count]
            .iter_mut()
            .zip(&self.samples[..self.count])
        {
            *slot = sample
                .decayed(decay, seed_spb)
                .predict(bytes, candidate_batches);
        }
        lower_median_of(&mut predictions[..self.count])
    }

    pub(crate) fn estimate_seconds(&self, bytes: u64, candidate_batches: u32) -> f64 {
        self.estimate_with_decay(bytes, candidate_batches, self.effective_decay())
    }

    pub(crate) fn started(&mut self) {
        if self.in_flight == 0 {
            let now = Instant::now();
            self.held_decay = idle_decay(self.last);
            self.hold_started = Some(now);
        }
        self.in_flight += 1;
    }

    pub(crate) fn finished(&mut self) {
        debug_assert!(
            self.in_flight > 0,
            "RestoreCost::finished called without a matching started()"
        );
        self.in_flight = self.in_flight.saturating_sub(1);
        if self.in_flight == 0 {
            if let Some(hold_started) = self.hold_started.take() {
                let now = Instant::now();
                let busy = now.saturating_duration_since(hold_started);
                self.last = self.last.map(|last| {
                    last.checked_add(busy)
                        .map_or(now, |shifted| shifted.min(now))
                });
            }
        }
    }

    #[cfg(test)]
    pub(crate) fn age(&mut self, by: Duration) {
        self.last = self
            .last
            .map(|last| last.checked_sub(by).expect("clock since boot"));
        self.hold_started = self
            .hold_started
            .map(|t| t.checked_sub(by).expect("clock since boot"));
    }
}

/// Per-level paired restore cost estimates mirroring [`Ranking`].
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct RestoreCostRanking {
    costs: [RestoreCost; 5],
}

impl RestoreCostRanking {
    pub(crate) fn from_ranking(ranking: &Ranking, gate_batch_bytes: Option<u64>) -> Self {
        Self {
            costs: std::array::from_fn(|i| {
                RestoreCost::new(ranking.rates[i].seed, gate_batch_bytes)
            }),
        }
    }

    pub(crate) fn observe(
        &mut self,
        level: Level,
        bytes: u64,
        active: Duration,
        fixed_wait: Duration,
        gate_wait: Duration,
        gated_batches: u32,
        fallback_batches: u32,
    ) {
        if level != Level::ThisGpu {
            self.costs[level.index()].observe(
                bytes,
                active,
                fixed_wait,
                gate_wait,
                gated_batches,
                fallback_batches,
            );
        }
    }

    pub(crate) fn started(&mut self, level: Level) {
        if level != Level::ThisGpu {
            self.costs[level.index()].started();
        }
    }

    pub(crate) fn finished(&mut self, level: Level) {
        if level != Level::ThisGpu {
            self.costs[level.index()].finished();
        }
    }

    pub(crate) fn estimate_seconds(&self, level: Level, bytes: u64, candidate_batches: u32) -> f64 {
        if level == Level::ThisGpu {
            bytes as f64 / self.costs[level.index()].seed_rate.max(1.0)
        } else {
            self.costs[level.index()].estimate_seconds(bytes, candidate_batches)
        }
    }

    #[cfg(test)]
    pub(crate) fn age(&mut self, level: Level, by: Duration) {
        if level != Level::ThisGpu {
            self.costs[level.index()].age(by);
        }
    }
}

/// Per-level additive wait latency estimates mirroring [`Ranking`].
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct LatencyRanking {
    waits: [Latency; 5],
}

impl LatencyRanking {
    pub(crate) fn observe(&mut self, level: Level, wait: Duration) {
        if level != Level::ThisGpu {
            self.waits[level.index()].observe(wait);
        }
    }

    pub(crate) fn started(&mut self, level: Level) {
        if level != Level::ThisGpu {
            self.waits[level.index()].started();
        }
    }

    pub(crate) fn finished(&mut self, level: Level) {
        if level != Level::ThisGpu {
            self.waits[level.index()].finished();
        }
    }

    pub(crate) fn get(&self, level: Level) -> f64 {
        if level == Level::ThisGpu {
            0.0
        } else {
            self.waits[level.index()].get()
        }
    }

    #[cfg(test)]
    pub(crate) fn age(&mut self, level: Level, by: Duration) {
        if level != Level::ThisGpu {
            self.waits[level.index()].age(by);
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Ranking {
    rates: [Rate; 5],
}
impl Default for Ranking {
    fn default() -> Self {
        use crate::store::{INITIAL_MEMORY_RATE, INITIAL_STAGED_DISK_RATE};
        Self {
            rates: [
                Rate::new(INITIAL_MEMORY_RATE),
                Rate::new(INITIAL_MEMORY_RATE),
                Rate::new(INITIAL_MEMORY_RATE),
                Rate::new(INITIAL_STAGED_DISK_RATE),
                Rate::new(400.0 * 1024.0 * 1024.0),
            ],
        }
    }
}
/// Pool restore levels paired with their metric labels, in the exact order
/// returned by [`Ranking::rates`].
pub const POOL_LEVELS: [(Level, &str); 4] = [
    (Level::NeighbourGpu, "neighbour_gpu"),
    (Level::HostDram, "host_dram"),
    (Level::HostNvme, "host_nvme"),
    (Level::RemoteNvme, "remote_nvme"),
];

impl Ranking {
    pub(crate) fn observe(&mut self, level: Level, bytes: u64, elapsed: Duration) {
        if level != Level::ThisGpu {
            self.rates[level.index()].observe(bytes, elapsed);
        }
    }
    pub(crate) fn started(&mut self, level: Level) {
        self.rates[level.index()].started();
    }
    pub fn part_seconds(&self, level: Level, bytes: u64) -> f64 {
        bytes as f64 / self.rates[level.index()].get()
    }
    /// Current transfer rates in bytes per second for pool restore levels,
    /// ordered by [`POOL_LEVELS`].
    pub fn rates(&self) -> [f64; 4] {
        POOL_LEVELS.map(|(level, _)| self.rates[level.index()].get())
    }
    pub(crate) fn is_degraded(&self, level: Level) -> bool {
        let rate = &self.rates[level.index()];
        rate.get() < rate.seed
    }
    #[cfg(test)]
    pub(crate) fn for_test(costs: &[(Level, f64)]) -> Self {
        let mut ranking = Self::default();
        for (level, us) in costs {
            ranking.rates[level.index()] = Rate::new(4096.0 * 1e6 / us);
        }
        ranking
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn rates_use_recent_completed_transfers_and_ignore_empty_samples() {
        let mut rate = Rate::new(1000.0);
        rate.observe(0, Duration::from_secs(1));
        rate.observe(500, Duration::ZERO);
        assert_eq!(rate.get(), 1000.0);
        for bytes in [4000, 1000, 100000, 2000] {
            rate.observe(bytes, Duration::from_secs(1));
        }
        assert_eq!(rate.get(), 2000.0);
    }
    #[test]
    fn a_slow_rate_recovers_toward_its_seed_without_new_samples() {
        let mut rate = Rate::new(3000.0);
        rate.observe(100, Duration::from_secs(1));
        assert!((rate.get() - 100.0).abs() < 1.0);
        rate.age(RECOVERY * 2);
        assert!((rate.get() - 400.0).abs() < 1.0);
        rate.age(RECOVERY * 10);
        assert_eq!(rate.get(), 3000.0);
        let mut fast = Rate::new(3000.0);
        fast.observe(9000, Duration::from_secs(1));
        fast.age(RECOVERY * 10);
        assert_eq!(fast.get(), 9000.0);
    }
    #[test]
    fn a_restore_in_flight_holds_a_slow_estimate() {
        let mut rate = Rate::new(3000.0);
        rate.observe(100, Duration::from_secs(1));
        rate.age(RECOVERY * 10);
        assert_eq!(rate.get(), 3000.0);
        rate.started();
        assert!((rate.get() - 100.0).abs() < 1.0);
        let mut fast = Rate::new(3000.0);
        fast.observe(9000, Duration::from_secs(1));
        fast.started();
        assert_eq!(fast.get(), 9000.0);
    }
    #[test]
    fn two_slow_samples_need_two_fast_ones_to_be_outvoted() {
        let mut rate = Rate::new(3000.0);
        rate.observe(100, Duration::from_secs(1));
        rate.observe(100, Duration::from_secs(1));
        rate.observe(9000, Duration::from_secs(1));
        assert!((rate.get() - 100.0).abs() < 1.0);
        rate.observe(9000, Duration::from_secs(1));
        assert_eq!(rate.get(), 9000.0);
    }
    #[test]
    fn unmeasured_levels_use_the_seeded_bandwidth() {
        let rates = Ranking::default();
        assert_eq!(rates.part_seconds(Level::HostDram, 20_000), 1e-6);
        assert_eq!(
            rates.part_seconds(Level::RemoteNvme, 400 * 1024 * 1024),
            1.0
        );
    }

    #[test]
    fn latency_uses_lower_median_recovers_toward_zero_and_holds_in_flight() {
        let mut wait = Latency::default();
        assert_eq!(wait.get(), 0.0);

        // Single contention spike is recorded and decays by half every RECOVERY interval.
        wait.observe(Duration::from_millis(200));
        assert!((wait.get() - 0.200).abs() < 0.005);
        wait.age(RECOVERY * 2);
        assert!((wait.get() - 0.050).abs() < 0.005);

        // Starting a restore freezes the current decayed estimate (~50 ms) without
        // resurrecting the stale 200 ms median, and holds it flat across long in-flight waits.
        wait.started();
        assert!((wait.get() - 0.050).abs() < 0.005);
        wait.age(RECOVERY * 5);
        assert!((wait.get() - 0.050).abs() < 0.005);

        // Overlapping restores keep the hold active until every restore finishes; a failed
        // restore releases its hold without counting busy time as idle recovery, and
        // subsequent post-release idle time decays normally.
        wait.started();
        wait.finished();
        assert!((wait.get() - 0.050).abs() < 0.005);
        wait.finished();
        assert!((wait.get() - 0.050).abs() < 0.005);
        wait.age(RECOVERY * 5);
        assert!(wait.get() < 0.005);

        // Decayed values below the 1 us floor round cleanly to exact zero.
        wait.age(RECOVERY * 25);
        assert_eq!(wait.get(), 0.0);

        // Lower median on even count: one zero-wait recovery probe clears one slow spike.
        let mut probe = Latency::default();
        probe.observe(Duration::from_millis(200));
        probe.started();
        probe.finished();
        probe.observe(Duration::ZERO);
        assert_eq!(probe.get(), 0.0);

        // Two slow spikes require two fast probes to be outvoted.
        let mut sticky = Latency::default();
        sticky.observe(Duration::from_millis(160));
        sticky.observe(Duration::from_millis(160));
        sticky.observe(Duration::ZERO);
        assert!((sticky.get() - 0.160).abs() < 0.005);
        sticky.observe(Duration::ZERO);
        assert_eq!(sticky.get(), 0.0);

        // Fully decayed spikes are never resurrected by a subsequent clean restore,
        // including when another restore is concurrently in flight.
        let mut aged = Latency::default();
        for _ in 0..3 {
            aged.observe(Duration::from_millis(200));
        }
        aged.age(RECOVERY * 25);
        assert_eq!(aged.get(), 0.0);
        aged.started();
        aged.observe(Duration::ZERO);
        assert_eq!(aged.get(), 0.0);
        assert_eq!(aged.median(), 0.0);
        aged.finished();
        assert_eq!(aged.get(), 0.0);
    }

    #[test]
    fn latency_ranking_tracks_levels_independently() {
        let mut waits = LatencyRanking::default();
        waits.observe(Level::HostNvme, Duration::from_millis(150));
        assert!((waits.get(Level::HostNvme) - 0.150).abs() < 0.005);
        assert_eq!(waits.get(Level::HostDram), 0.0);
        assert_eq!(waits.get(Level::ThisGpu), 0.0);
        waits.age(Level::HostNvme, RECOVERY);
        assert!((waits.get(Level::HostNvme) - 0.075).abs() < 0.005);
    }

    #[test]
    fn restore_cost_preserves_paired_observations_and_recurring_gate_batches() {
        // Blocker #1 counterexample: three equal-sized restores with (active, wait) =
        // (1 ms, 159 ms), (160 ms, 0 ms), (1 ms, 0 ms). Median wall time is 160 ms;
        // independent medians would predict 1 ms, whereas paired evaluation predicts 160 ms.
        const MB: u64 = 1 << 20;
        let mut paired = RestoreCost::new(20e9, None);
        paired.observe(
            MB,
            Duration::from_millis(1),
            Duration::from_millis(159),
            Duration::ZERO,
            0,
            1,
        );
        paired.observe(
            MB,
            Duration::from_millis(160),
            Duration::ZERO,
            Duration::ZERO,
            0,
            1,
        );
        paired.observe(
            MB,
            Duration::from_millis(1),
            Duration::ZERO,
            Duration::ZERO,
            0,
            1,
        );
        let est = paired.estimate_seconds(MB, 1);
        assert!(
            (est - 0.160).abs() < 0.002,
            "paired median must reflect 160 ms median wall time, got {est:.4}s"
        );
        assert!(!crate::worth_restore(est, 0.050));

        // Single isolated fixed wait (queue/poll): 20x larger lookup pays wait ONCE.
        let mut fixed = RestoreCost::new(20e9, None);
        fixed.observe(
            MB,
            Duration::from_millis(1),
            Duration::from_millis(160),
            Duration::ZERO,
            0,
            1,
        );
        let large_fixed = fixed.estimate_seconds(20 * MB, 1);
        assert!(
            (large_fixed - 0.180).abs() < 0.005,
            "fixed wait must remain additive across size, got {large_fixed:.4}s"
        );

        // Blocker #2: gated 16 MiB batches charge recurring gate wait per batch on
        // 10-batch lookups while avoiding linear multiplication within a single batch.
        let batch = 16 * MB;
        let mut gated = RestoreCost::new(20e9, Some(batch));
        gated.observe(
            batch,
            Duration::from_millis(1),
            Duration::ZERO,
            Duration::from_millis(40),
            1,
            1,
        );
        let ten_batch = gated.estimate_seconds(10 * batch, 10);
        assert!(
            (ten_batch - 0.410).abs() < 0.005,
            "10 gated batches after 40ms/batch wait must price ~410ms, got {ten_batch:.4}s"
        );
        assert!(!crate::worth_restore(ten_batch, 0.100));

        // Within a single gated batch: 1 MiB -> 16 MiB pays gate wait ONCE, not 16x.
        let mut intra_batch = RestoreCost::new(20e9, Some(batch));
        intra_batch.observe(
            MB,
            Duration::from_micros(100),
            Duration::ZERO,
            Duration::from_millis(160),
            1,
            1,
        );
        let full_batch = intra_batch.estimate_seconds(batch, 1);
        assert!(
            full_batch >= 0.160 && full_batch < 0.170,
            "within one 16 MiB batch, gate wait must not scale 16x: got {full_batch:.4}s"
        );

        // Multi-window sub-16 MiB restore: 2 windows under 16 MiB with 40 ms gate wait
        // + 1 ms active each -> same-shape 2-window lookup predicts exact 82 ms (rejects 50 ms).
        let mut multi_win = RestoreCost::new(20e9, Some(batch));
        multi_win.observe(
            2 * MB,
            Duration::from_millis(2),
            Duration::ZERO,
            Duration::from_millis(80),
            2,
            2,
        );
        let multi_win_est = multi_win.estimate_seconds(2 * MB, 2);
        assert!(
            (multi_win_est - 0.082).abs() < 0.002,
            "2-window sub-batch lookup must preserve 82ms observed cost, got {multi_win_est:.4}s"
        );
        assert!(!crate::worth_restore(multi_win_est, 0.050));

        // Isolated one-time gate spike on a 10-batch restore (40 ms across 10 batches = 4 ms/batch).
        let mut isolated_multi = RestoreCost::new(20e9, Some(batch));
        isolated_multi.observe(
            10 * batch,
            Duration::from_millis(10),
            Duration::ZERO,
            Duration::from_millis(40),
            10,
            10,
        );
        let re_ten = isolated_multi.estimate_seconds(10 * batch, 10);
        assert!(
            (re_ten - 0.050).abs() < 0.005,
            "10-batch restore with single 40 ms wait must price 10 batches at ~50 ms, got {re_ten:.4}s"
        );

        // Zero active duration preserves observed wait without erasing size-dependent slope.
        let mut zero_act = RestoreCost::new(20e9, None);
        zero_act.observe(
            MB,
            Duration::ZERO,
            Duration::from_millis(50),
            Duration::ZERO,
            0,
            1,
        );
        zero_act.age(Duration::from_secs(600));
        let large_20g = zero_act.estimate_seconds(20_000_000_000, 1);
        assert!(
            (large_20g - 1.0).abs() < 0.01,
            "zero-active observation must not erase size-dependent seed cost (~1.0s), got {large_20g:.4}s"
        );

        // Last outstanding completion after 30 s busy hold must not age history by busy time
        // when observe() runs before finished().
        let mut busy = RestoreCost::new(20e9, None);
        busy.observe(
            MB,
            Duration::from_millis(1),
            Duration::from_millis(120),
            Duration::ZERO,
            0,
            1,
        );
        busy.started();
        busy.age(Duration::from_secs(30));
        busy.observe(
            MB,
            Duration::from_millis(1),
            Duration::from_millis(200),
            Duration::ZERO,
            0,
            1,
        );
        busy.finished();
        let after_busy = busy.estimate_seconds(MB, 1);
        assert!(
            after_busy >= 0.120,
            "last completion under hold must preserve 120ms prior sample, got {after_busy:.4}s"
        );
    }

    #[test]
    fn coalesced_follower_never_lowers_held_wait_for_active_primary() {
        // Should Fix #2: 120 ms sample -> primary starts -> 10 s elapse -> first
        // qualifying follower (250 ms) must NOT decay 120 ms to 60 ms into the live hold.
        let mut wait = Latency::default();
        wait.observe(Duration::from_millis(120));
        wait.started();
        wait.age(RECOVERY);
        assert!((wait.get() - 0.120).abs() < 0.005);
        wait.observe_upward(Duration::from_millis(250));
        assert!(
            wait.get() >= 0.119 && wait.median() >= 0.119,
            "first follower lowered held wait: get={} median={}",
            wait.get(),
            wait.median()
        );
        wait.observe_upward(Duration::from_millis(260));
        assert!(
            wait.get() >= 0.245 && wait.median() >= 0.245,
            "second follower should raise held wait to ~250ms: get={} median={}",
            wait.get(),
            wait.median()
        );
        wait.finished();

        // Paired RestoreCost upward-only guard matches the exact invariant across all sizes.
        const MB: u64 = 1 << 20;
        let mut cost = RestoreCost::new(20e9, None);
        cost.observe(
            MB,
            Duration::from_millis(2),
            Duration::from_millis(120),
            Duration::ZERO,
            0,
            1,
        );
        cost.started();
        cost.age(RECOVERY);
        let held_before = cost.estimate_seconds(MB, 1);
        assert!(held_before >= 0.120);
        cost.observe_upward(
            MB,
            1,
            Duration::from_millis(2),
            Duration::from_millis(250),
            Duration::ZERO,
            0,
        );
        assert!(
            cost.estimate_seconds(MB, 1) >= held_before - 1e-6,
            "first follower lowered RestoreCost hold: before={held_before} after={}",
            cost.estimate_seconds(MB, 1)
        );
        cost.observe_upward(
            MB,
            1,
            Duration::from_millis(2),
            Duration::from_millis(260),
            Duration::ZERO,
            0,
        );
        assert!(cost.estimate_seconds(MB, 1) >= 0.250);
        cost.finished();

        // Crossing-slope followers at size B must not lower estimates at B/10 or 10*B.
        let mut cross_small = RestoreCost::new(20e9, None);
        cross_small.observe(
            MB,
            Duration::from_millis(1),
            Duration::from_millis(120),
            Duration::ZERO,
            0,
            1,
        );
        cross_small.started();
        let before_small = cross_small.estimate_seconds(MB / 10, 1);
        cross_small.observe_upward(
            MB,
            1,
            Duration::from_millis(250),
            Duration::ZERO,
            Duration::ZERO,
            0,
        );
        assert!(
            cross_small.estimate_seconds(MB / 10, 1) >= before_small - 1e-6,
            "follower must not lower active primary at B/10: before={before_small:.4}s after={:.4}s",
            cross_small.estimate_seconds(MB / 10, 1)
        );
        cross_small.finished();

        let mut cross_large = RestoreCost::new(20e9, None);
        cross_large.observe(
            MB,
            Duration::from_millis(100),
            Duration::ZERO,
            Duration::ZERO,
            0,
            1,
        );
        cross_large.observe(
            MB,
            Duration::from_millis(100),
            Duration::ZERO,
            Duration::ZERO,
            0,
            1,
        );
        cross_large.observe(
            MB,
            Duration::from_millis(1),
            Duration::from_millis(99),
            Duration::ZERO,
            0,
            1,
        );
        cross_large.started();
        let before_large = cross_large.estimate_seconds(10 * MB, 1);
        cross_large.observe_upward(
            MB,
            1,
            Duration::from_millis(1),
            Duration::from_millis(149),
            Duration::ZERO,
            0,
        );
        assert!(
            cross_large.estimate_seconds(10 * MB, 1) >= before_large - 1e-6,
            "follower must not lower active primary at 10*B: before={before_large:.4}s after={:.4}s",
            cross_large.estimate_seconds(10 * MB, 1)
        );
        cross_large.finished();

        // 1D slope counterexample: 0.5 ns/B sample must not be lowered at 1 GiB by a
        // faster-slope follower (0.1 ns/B + 10 ms) despite higher cost at 1 MiB.
        let mut slope_guard = RestoreCost::new(20e9, None);
        slope_guard.observe(
            1_000_000,
            Duration::from_micros(500),
            Duration::ZERO,
            Duration::ZERO,
            0,
            1,
        );
        slope_guard.started();
        let before_1gb = slope_guard.estimate_seconds(1_000_000_000, 1);
        slope_guard.observe_upward(
            1_000_000,
            1,
            Duration::from_micros(100),
            Duration::from_millis(10),
            Duration::ZERO,
            0,
        );
        let after_1gb = slope_guard.estimate_seconds(1_000_000_000, 1);
        assert!(
            after_1gb >= before_1gb - 1e-9,
            "faster-slope follower lowered 1 GB estimate: before={before_1gb:.4}s after={after_1gb:.4}s"
        );
        slope_guard.finished();

        // 2D interior counterexample: (bytes, batches) follower passing boundary slices
        // must not lower interior fragmented-window lookups like (3*B, 7).
        let unit = 16 * MB;
        let mut interior = RestoreCost::new(20e9, Some(unit));
        interior.observe(
            unit,
            Duration::from_millis(1),
            Duration::from_millis(1),
            Duration::from_millis(2),
            1,
            1,
        );
        interior.observe(
            unit,
            Duration::from_millis(5),
            Duration::from_millis(1),
            Duration::ZERO,
            1,
            1,
        );
        interior.observe(
            unit,
            Duration::from_millis(5),
            Duration::from_millis(2),
            Duration::ZERO,
            1,
            1,
        );
        interior.started();
        let before_3_7 = interior.estimate_seconds(3 * unit, 7);
        interior.observe_upward(
            unit / 4,
            1,
            Duration::from_micros(500),
            Duration::from_millis(2),
            Duration::from_millis(1),
            1,
        );
        let after_3_7 = interior.estimate_seconds(3 * unit, 7);
        assert!(
            after_3_7 >= before_3_7 - 1e-9,
            "2D follower lowered interior (3*unit, 7) estimate: before={before_3_7:.4}s after={after_3_7:.4}s"
        );
        interior.finished();

        // Idle-decayed faster-than-seed sample must not drop at 10x size when observe_upward
        // runs with in_flight == 0 and resets `last`.
        let mut idle_up = RestoreCost::new(10.0 * (MB as f64), None); // seed = 100 ms/MiB
        idle_up.observe(
            MB,
            Duration::from_millis(10),
            Duration::from_millis(100),
            Duration::ZERO,
            0,
            1,
        );
        idle_up.age(RECOVERY); // effective sample is now 50 ms + 55 ms/MiB (~600 ms at 10 MiB)
        let before_10mb = idle_up.estimate_seconds(10 * MB, 1);
        idle_up.observe_upward(
            MB,
            1,
            Duration::from_millis(200),
            Duration::from_millis(200),
            Duration::ZERO,
            0,
        );
        let after_10mb = idle_up.estimate_seconds(10 * MB, 1);
        assert!(
            after_10mb >= before_10mb - 1e-6,
            "idle observe_upward must not drop 10 MiB estimate: before={before_10mb:.4}s after={after_10mb:.4}s"
        );

        // Failed release after a long in-flight hold must not retroactively count busy time as idle.
        let mut failed_hold = RestoreCost::new(20e9, None);
        failed_hold.observe(
            MB,
            Duration::from_millis(1),
            Duration::from_millis(120),
            Duration::ZERO,
            0,
            1,
        );
        failed_hold.started();
        failed_hold.age(RECOVERY * 3);
        failed_hold.finished();
        assert!(
            failed_hold.estimate_seconds(MB, 1) >= 0.115,
            "failed release must preserve pre-hold estimate, got {:.4}s",
            failed_hold.estimate_seconds(MB, 1)
        );
    }
}
