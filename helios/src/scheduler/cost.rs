/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Retained duration estimates; zero denotes an unmeasured graph cost.

use super::ScheduledStep;
use crate::{
    Result,
    execution::{ExecutionTiming, GraphDescriptor, GraphKind},
};

#[cfg(test)]
thread_local! {
    /// Cost-table lookups on this thread, for tests that bound planning work.
    pub(super) static ENTRY_LOOKUPS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

pub(crate) fn observed_duration_ns(timing: ExecutionTiming) -> Option<u64> {
    timing
        .gpu_ns
        .into_iter()
        .flatten()
        .max()
        .filter(|ns| *ns > 0)
        .map(|ns| if timing.queued { ns } else { ns.max(timing.wall_ns) })
}

pub(super) fn gpu_sample_ns(timing: ExecutionTiming) -> Option<u64> {
    timing
        .gpu_ns
        .into_iter()
        .flatten()
        .max()
        .filter(|n| *n > 0)
        .map(|raw| raw.saturating_sub(timing.readiness_wait_ns()))
        .filter(|&s| s > 0)
}

/// Prefers the shortest positive measured duration, yielding `0` only when every
/// aggregated shape is unmeasured.
pub(super) fn min_measured_duration(current: Option<u64>, nanos: u64) -> Option<u64> {
    Some(match current {
        None | Some(0) => nanos,
        Some(old) if nanos == 0 => old,
        Some(old) => old.min(nanos),
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) struct Key {
    pub drafts: usize,
    pub kind: GraphKind,
    pub batch: usize,
    pub tokens: usize,
    pub prefill: usize,
    pub packed: usize,
}

impl Key {
    pub fn from_step(step: &ScheduledStep) -> Self {
        Self { drafts: step.draft_tokens, kind: step.kind, batch: step.batch_capacity, tokens: step.token_capacity,
            prefill: step.prefill_capacity(), packed: step.packed_token_capacity }
    }
}

#[derive(Clone, Copy)]
pub(super) struct PackedRoundShape {
    pub batch: usize,
    pub drafts: usize,
    pub width: usize,
    pub tokens: usize,
    pub nanos: u64,
}

const PREFILL_FILL_STRATA: usize = 4;
const PREFILL_NEAR_FULL_MIN_FILL: f64 = 0.85;
const PREFILL_NARROW_FILL_SPAN: f64 = 0.15;
const PREFILL_CTX_STRATA: usize = 4;
const PREFILL_STRATA: usize = PREFILL_FILL_STRATA * PREFILL_CTX_STRATA;
const PREFILL_CTX_SCALE: f64 = 4096.0;
const PREFILL_MIN_CTX_SPAN: f64 = 1.0;
const PREFILL_MAX_CONTEXT_SHARE: f64 = 0.75;
const PREFILL_MAX_CONTEXT_TO_BASE_RATIO: f64 =
    PREFILL_MAX_CONTEXT_SHARE / (1.0 - PREFILL_MAX_CONTEXT_SHARE);
const PREFILL_MAX_UPWARD_EXTRAPOLATION: f64 = 4.0;
/// Context-length boundary separating shallow (`<64K`) and deep (`>=64K`) speculative decode bins.
pub(super) const SPEC_DEEP_CONTEXT_THRESHOLD: u64 = 65_536;
/// Minimum active-lane fill fraction (`80%`) for a speculative observation to anchor
/// persistence or clamp restored/unmeasured narrower siblings. Because the on-disk cost cache
/// (`~/.cache/flare/scheduler-costs`) is shared across serving launches on the same core and GPU
/// regardless of `--max-concurrency`, requiring near-full lane occupancy together with full
/// active-cohort tokens prevents a concurrency-capped launch (for example `C=3` on `batch=4`)
/// or an EOS tail from persisting under-filled latency as a full prior.
const SPEC_NEAR_FULL_MIN_FILL_NUM: usize = 4;
const SPEC_NEAR_FULL_MIN_FILL_DEN: usize = 5;
/// Minimum relative occupancy increase (`> +25%`, i.e., `active * 4 > prev * 5`) in active lanes
/// or active tokens required for an in-domain speculative observation to reset the rolling window
/// and bypass the post-TTL MAD confirmation hold. Requiring a `> 25%` work-increase margin
/// prevents single-lane or single-token churn from discarding the 9-sample window while admitting
/// genuine latency jumps on cohort growth (for example `35 -> 60` or `3 -> 4` lanes).
const SPEC_OCCUPANCY_UPGRADE_NUM: usize = 5;
const SPEC_OCCUPANCY_UPGRADE_DEN: usize = 4;

fn spec_effective_width(key: Key) -> usize {
    key.tokens.min(key.drafts.saturating_add(1))
}

fn spec_target_tokens(key: Key) -> usize {
    if key.packed > 0 {
        key.packed
    } else {
        key.batch.saturating_mul(key.tokens)
    }
}

fn spec_cohort_target_tokens(key: Key, active_lanes: usize) -> usize {
    active_lanes
        .saturating_mul(spec_effective_width(key))
        .min(spec_target_tokens(key))
}

fn spec_is_near_full(key: Key, active_lanes: usize, active_tokens: usize) -> bool {
    key.batch > 0
        && active_lanes > 0
        && u128::from(active_lanes as u64) * u128::from(SPEC_NEAR_FULL_MIN_FILL_DEN as u64)
            >= u128::from(key.batch as u64) * u128::from(SPEC_NEAR_FULL_MIN_FILL_NUM as u64)
        && active_tokens >= spec_cohort_target_tokens(key, active_lanes)
}

fn spec_is_full_for_persistence_with_prev(
    key: Key,
    prev_batch: usize,
    lanes: usize,
    tokens: usize,
) -> bool {
    lanes > prev_batch && spec_is_near_full(key, lanes, tokens)
}

fn spec_is_occupancy_upgrade_ratio(prev: usize, active: usize) -> bool {
    prev > 0
        && u128::from(active as u64) * u128::from(SPEC_OCCUPANCY_UPGRADE_DEN as u64)
            > u128::from(prev as u64) * u128::from(SPEC_OCCUPANCY_UPGRADE_NUM as u64)
}

pub(super) fn spec_context_bin_for_pos(max_pos: u64) -> usize {
    usize::from(max_pos >= SPEC_DEEP_CONTEXT_THRESHOLD)
}

fn spec_context_bin(step: &ScheduledStep) -> usize {
    let max_pos = step
        .lanes
        .iter()
        .map(|lane| lane.start_position)
        .max()
        .unwrap_or(0);
    spec_context_bin_for_pos(max_pos)
}

fn mixed_step_prefill(step: &ScheduledStep) -> (usize, u64) {
    step.mixed
        .as_ref()
        .and_then(|m| m.prefill_row)
        .and_then(|row| step.lanes.get(row))
        .map_or((0, 0), |lane| (lane.tokens, lane.start_position))
}

#[cfg(any(test, all(feature = "server", feature = "runtime-core", target_os = "linux")))]
#[derive(Clone, Copy)]
struct MonotonicEntry {
    key: Key,
    nanos: u64,
    /// Observed active lanes (`0` when restored/seeded without live occupancy metadata).
    lanes: usize,
    /// Observed offered target tokens capped at capacity (`0` when restored/seeded).
    tokens: usize,
    /// Whether this entry may serve as a backward-min upper bound for strictly narrower siblings.
    can_clamp: bool,
}

/// Enforces monotonic non-decreasing durations per `(kind, batch)` ordered by
/// `(tokens, packed, prefill, drafts)` via backward-min clamping across positive
/// (measured) entries satisfying full work dominance (`a.tokens <= b.tokens &&
/// a.packed <= b.packed && a.prefill <= b.prefill && a.drafts <= b.drafts`).
///
/// For `GraphKind::Speculative`, a wider sibling may backward-clamp a narrower
/// sibling only when:
/// - `wider.can_clamp` is true (confirmed in-domain observation or eligible prior),
/// - `wider` does not undercut a strictly smaller-batch speculative peer performing
///   at most as much work (guarding against under-filled probes in restored caches), and
/// - `wider`'s execution occupancy dominates `cur`'s (`wider.lanes >= cur.lanes &&
///   wider.tokens >= cur.tokens` for live pairs; near-full when clamping a seeded
///   multi-batch prior; restored priors never clamp live measurements).
/// Unmeasured (`0`) entries stay `0`.
#[cfg(any(test, all(feature = "server", feature = "runtime-core", target_os = "linux")))]
fn enforce_monotonic_durations(
    items: &mut [MonotonicEntry],
    prev_spec_batch: impl Fn(usize) -> usize,
) {
    let mut cross_batch_undercut = vec![false; items.len()];
    for (idx, item) in items.iter().enumerate() {
        if item.key.kind != GraphKind::Speculative || item.nanos == 0 {
            continue;
        }
        cross_batch_undercut[idx] = items.iter().any(|smaller| {
            smaller.key.kind == GraphKind::Speculative
                && smaller.nanos > item.nanos
                && smaller.key.batch < item.key.batch
                && smaller.key.tokens <= item.key.tokens
                && spec_target_tokens(smaller.key) <= spec_target_tokens(item.key)
                && smaller.key.drafts <= item.key.drafts
                && smaller.key.prefill <= item.key.prefill
        });
    }
    let mut groups: std::collections::HashMap<(GraphKind, usize), Vec<usize>> =
        std::collections::HashMap::new();
    for (idx, item) in items.iter().enumerate() {
        groups.entry((item.key.kind, item.key.batch)).or_default().push(idx);
    }
    for mut group in groups.into_values() {
        group.sort_unstable_by_key(|&idx| {
            let k = items[idx].key;
            (k.tokens, k.packed, k.prefill, k.drafts)
        });
        for pos in (0..group.len()).rev() {
            let idx = group[pos];
            let cur = items[idx];
            if cur.nanos == 0 {
                continue;
            }
            let mut upper = cur.nanos;
            for &wider_idx in &group[(pos + 1)..] {
                let wider = items[wider_idx];
                if wider.nanos == 0 || !wider.can_clamp || cross_batch_undercut[wider_idx] {
                    continue;
                }
                if !(cur.key.tokens <= wider.key.tokens
                    && cur.key.packed <= wider.key.packed
                    && cur.key.prefill <= wider.key.prefill
                    && cur.key.drafts <= wider.key.drafts
                    && (cur.key.kind != GraphKind::Speculative
                        || spec_target_tokens(cur.key) <= spec_target_tokens(wider.key)))
                {
                    continue;
                }
                if cur.key.kind == GraphKind::Speculative {
                    let occupancy_ok = if cur.lanes > 0 && wider.lanes > 0 {
                        wider.lanes >= cur.lanes && wider.tokens >= cur.tokens
                    } else if cur.lanes == 0 && wider.lanes > 0 {
                        let prev_b = prev_spec_batch(wider.key.batch);
                        spec_is_full_for_persistence_with_prev(
                            wider.key,
                            prev_b,
                            wider.lanes,
                            wider.tokens,
                        )
                    } else if cur.lanes > 0 && wider.lanes == 0 {
                        false
                    } else {
                        true
                    };
                    if !occupancy_ok {
                        continue;
                    }
                }
                upper = upper.min(wider.nanos);
            }
            items[idx].nanos = upper;
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub(super) struct FullChunkAffine {
    pub exact_constant_ns: Option<u64>,
    pub intercept_ns: f64,
    pub slope_per_pos_ns: f64,
}

fn clamp_nanos(value: f64) -> u64 {
    if !value.is_finite() || value <= 1.0 {
        1
    } else if value >= u64::MAX as f64 {
        u64::MAX
    } else {
        value.round() as u64
    }
}

#[derive(Clone, Copy, Debug)]
pub(super) struct PrefillPredictor {
    capacity: usize,
    constant_nanos: Option<u64>,
    theta: [f64; 3],
    pos_u_min: f64,
    pos_u_max: f64,
    t_at_umin: f64,
    pos_t_at_umax: f64,
    pos_h_at_umax: f64,
    full_cap_nanos: u64,
    has_zero_fill: bool,
    has_deep_context: bool,
}

impl PrefillPredictor {
    pub fn constant(capacity: usize, nanos: u64) -> Self {
        let nanos_f = nanos as f64;
        Self {
            capacity: capacity.max(1),
            constant_nanos: Some(nanos),
            theta: [nanos_f, 0.0, 0.0],
            pos_u_min: 1.0,
            pos_u_max: 1.0,
            t_at_umin: nanos_f,
            pos_t_at_umax: nanos_f,
            pos_h_at_umax: 0.0,
            full_cap_nanos: 0,
            has_zero_fill: false,
            has_deep_context: false,
        }
    }

    #[cfg(any(test, all(feature = "server", feature = "runtime-core", target_os = "linux")))]
    pub fn with_context_slope(capacity: usize, nanos: u64, theta2: f64) -> Self {
        let nanos_f = nanos as f64;
        Self {
            capacity: capacity.max(1),
            constant_nanos: None,
            theta: [nanos_f, 0.0, theta2],
            pos_u_min: 1.0,
            pos_u_max: 1.0,
            t_at_umin: nanos_f,
            pos_t_at_umax: nanos_f,
            pos_h_at_umax: 0.0,
            full_cap_nanos: 0,
            has_zero_fill: false,
            has_deep_context: true,
        }
    }

    pub fn is_constant(&self) -> bool {
        self.constant_nanos.is_some()
    }

    #[cfg(test)]
    pub fn constant_ns(&self) -> Option<u64> {
        self.constant_nanos
    }

    pub fn has_positive_fill(&self) -> bool {
        self.pos_u_max > 0.0
    }

    pub fn has_deep_context(&self) -> bool {
        self.has_deep_context
    }

    pub fn context_slope_per_token(self) -> Option<f64> {
        (self.has_deep_context && self.theta[2] > 0.0 && self.theta[2].is_finite())
            .then_some(self.theta[2] / self.capacity.max(1) as f64)
    }

    pub fn with_borrowed_context_slope(mut self, theta2: f64) -> Self {
        if !self.has_deep_context && self.pos_u_max > 0.0 && theta2 > 0.0 && theta2.is_finite() {
            let applied_theta2 = if self.pos_h_at_umax > 0.0 && self.pos_h_at_umax.is_finite() {
                // Anchor the borrowed slope at the observed (pos_u_max, pos_h_at_umax) point so a
                // capacity only ever seen as a deep-context tail chunk keeps its measured
                // runtime at pos_h_at_umax and scales upward at deeper contexts rather than
                // staying flat forever and hijacking larger prefill capacities. Cap both shift
                // and theta[2] together at 0.75 * base_at_umax, absorbing from theta[1] * pos_u_max
                // first (matching h's linear scaling with u) and any remainder from theta[0] so
                // theta[0] == 0 fits still borrow context slope while keeping theta >= 0 and
                // base'_at_umax >= 0.25 * base_at_umax.
                let shift = theta2 * self.pos_h_at_umax;
                let base_at_umax = self.theta[0] + self.theta[1] * self.pos_u_max;
                let max_shift = PREFILL_MAX_CONTEXT_SHARE * base_at_umax;
                let applied_theta2 = if shift > max_shift {
                    max_shift / self.pos_h_at_umax
                } else {
                    theta2
                };
                let applied_shift = applied_theta2 * self.pos_h_at_umax;
                let from_t1 = applied_shift.min(self.theta[1] * self.pos_u_max);
                self.theta[1] = (self.theta[1] - from_t1 / self.pos_u_max).max(0.0);
                let from_t0 = applied_shift - from_t1;
                self.theta[0] = (self.theta[0] - from_t0).max(0.0);
                self.pos_t_at_umax = (self.pos_t_at_umax - applied_shift)
                    .max((1.0 - PREFILL_MAX_CONTEXT_SHARE) * self.pos_t_at_umax);
                applied_theta2
            } else {
                theta2
            };
            self.theta[2] = applied_theta2;
            self.constant_nanos = None;
        }
        self
    }

    /// Returns whether positive-fill observations reach the near-full stratum
    /// (`pos_u_max > PREFILL_NEAR_FULL_MIN_FILL`), anchoring full-chunk duration without
    /// long-range upward extrapolation.
    fn has_near_full_observation(&self) -> bool {
        self.pos_u_max > PREFILL_NEAR_FULL_MIN_FILL
    }

    /// Returns whether full-chunk duration is anchored by either a current near-full
    /// observation or a retained prior near-full baseline (`full_cap_nanos > 0`) that
    /// still bounds the zero-context full-chunk base cost.
    fn has_full_anchor(&self) -> bool {
        self.has_near_full_observation()
            || (self.has_positive_fill()
                && self.full_cap_nanos > 0
                && clamp_nanos(self.base_cost(1.0)) <= self.full_cap_nanos)
    }

    fn lower_extrapolation_floor(&self, u: f64) -> f64 {
        // Without a zero-fill observation, the intercept is unidentifiable across narrow
        // positive-fill spans; slight timing jitter can drop `theta[0]` to zero and extrapolate
        // tiny fills orders of magnitude below `predict(0, 0)` and the smallest measured sample.
        // Holding base cost at `theta[0] + theta[1] * pos_u_min` preserves continuity at
        // `pos_u_min`, reflects any borrowed context-slope de-biasing, and avoids a cliff when
        // jitter flips the fitted intercept sign.
        if !self.has_zero_fill
            && self.pos_u_max > 0.0
            && (self.pos_u_max - self.pos_u_min) < PREFILL_NARROW_FILL_SPAN
            && u < self.pos_u_min
        {
            self.theta[0] + self.theta[1] * self.pos_u_min
        } else {
            0.0
        }
    }

    fn upward_extrapolation_floor(&self, u: f64) -> f64 {
        if self.pos_u_max > 0.0
            && (self.pos_u_max - self.pos_u_min) < PREFILL_NARROW_FILL_SPAN
            && u > self.pos_u_max
        {
            self.pos_t_at_umax * (u / self.pos_u_max).min(PREFILL_MAX_UPWARD_EXTRAPOLATION)
        } else {
            0.0
        }
    }

    fn extrapolation_cap(&self, u: f64) -> Option<f64> {
        if self.full_cap_nanos == 0 || self.has_near_full_observation() || u <= self.pos_u_max {
            return None;
        }
        // Fixed graph overhead makes zero-intercept or low-fill secant scaling overestimate
        // full-chunk duration. Hold extrapolation at `full_cap_nanos` while `pos_t_at_umax`
        // stays within it, and extend continuously above `full_cap_nanos` on genuine slowdowns.
        let cap = self.full_cap_nanos as f64;
        let bound = if self.pos_t_at_umax <= cap {
            cap
        } else {
            let scale = (u / self.pos_u_max).min(PREFILL_MAX_UPWARD_EXTRAPOLATION);
            cap + (self.pos_t_at_umax - cap) * scale
        };
        Some(bound.max(self.theta[0] + self.theta[1] * self.pos_u_max))
    }

    fn base_cost(&self, u: f64) -> f64 {
        let mut base = (self.theta[0] + self.theta[1] * u)
            .max(self.lower_extrapolation_floor(u))
            .max(self.upward_extrapolation_floor(u));
        if let Some(cap) = self.extrapolation_cap(u) {
            base = base.min(cap);
        }
        base
    }

    /// Affine representation of full-chunk (`work == capacity`) duration as a function of
    /// `start_position`: `intercept_ns + slope_per_pos_ns * start_position`.
    pub fn full_chunk_affine(&self) -> FullChunkAffine {
        if let Some(nanos) = self.constant_nanos {
            return FullChunkAffine {
                exact_constant_ns: Some(nanos),
                intercept_ns: nanos as f64,
                slope_per_pos_ns: 0.0,
            };
        }
        if self.pos_u_max <= 0.0 {
            return FullChunkAffine {
                exact_constant_ns: Some(0),
                intercept_ns: 0.0,
                slope_per_pos_ns: 0.0,
            };
        }
        let intercept = self.base_cost(1.0);
        let slope = self.theta[2] / PREFILL_CTX_SCALE;
        if slope == 0.0 {
            let nanos = self.predict(self.capacity, 0);
            FullChunkAffine {
                exact_constant_ns: Some(nanos),
                intercept_ns: nanos as f64,
                slope_per_pos_ns: 0.0,
            }
        } else {
            FullChunkAffine {
                exact_constant_ns: None,
                intercept_ns: intercept,
                slope_per_pos_ns: slope,
            }
        }
    }

    pub fn predict(&self, work: usize, start_position: u64) -> u64 {
        if let Some(nanos) = self.constant_nanos {
            return nanos;
        }
        if work == 0 {
            // Only trust NNLS intercept `theta[0]` when an actual zero-fill sample anchors it;
            // barely sub-linear positive-fill pairs can otherwise fit a tiny positive intercept
            // and collapse decode-only pricing toward 1 ns.
            let base = if self.has_zero_fill && self.theta[0] > 0.0 && self.theta[0].is_finite() {
                self.theta[0]
            } else {
                self.t_at_umin
            };
            return clamp_nanos(base);
        }
        if self.pos_u_max <= 0.0 {
            // Only zero-fill (decode-only) samples have been observed; positive-fill duration
            // remains unmeasured (0 ns) until a positive-fill step executes.
            return 0;
        }
        let cap = self.capacity.max(1);
        let u = work.clamp(1, cap) as f64 / cap as f64;
        let h = u * (start_position as f64 / PREFILL_CTX_SCALE);
        // `base_cost` applies the narrow-span (`< PREFILL_NARROW_FILL_SPAN`) unanchored
        // lower-fill and bounded constant-throughput upward guards, plus any partial-fill
        // prior-baseline cap.
        let base = self.base_cost(u);
        clamp_nanos(base + self.theta[2] * h)
    }

    fn predict_sample(&self, u: f64, h: f64) -> u64 {
        if let Some(nanos) = self.constant_nanos {
            return nanos;
        }
        if self.pos_u_max <= 0.0 {
            return 0;
        }
        clamp_nanos(self.base_cost(u) + self.theta[2] * h)
    }
}

#[derive(Clone, Copy)]
struct Ring9<T> {
    samples: [T; 9],
    len: usize,
    next: usize,
}

impl<T: Copy + Default> Default for Ring9<T> {
    fn default() -> Self {
        Self {
            samples: [T::default(); 9],
            len: 0,
            next: 0,
        }
    }
}

impl<T: Copy + Default> Ring9<T> {
    fn push(&mut self, value: T) {
        self.samples[self.next] = value;
        self.next = (self.next + 1) % self.samples.len();
        self.len = (self.len + 1).min(self.samples.len());
    }

    fn reset(&mut self) {
        *self = Self::default();
    }

    fn sorted_by(&self, mut cmp: impl FnMut(&T, &T) -> std::cmp::Ordering) -> ([T; 9], usize) {
        let mut ordered = self.samples;
        ordered[..self.len].sort_unstable_by(&mut cmp);
        (ordered, self.len)
    }
}

/// Empirical spread multiplier (`4 * MAD`, ~2.7 sigma for Gaussian timing noise with a 50%
/// breakdown point) governing post-TTL single-step refresh vs two-step confirmation across
/// `ReplayTimes`, `PrefillBucket`, and `PrefillCostModel`.
const POST_TTL_MAD_MULTIPLIER: u64 = 4;
/// Minimum relative jitter floor (5%, matching `mark_cold_siblings_stale`'s 5% confirmed
/// sibling tolerance) preventing degenerate `MAD == 0` windows (restored cost-cache priors or
/// identical-sample 3-element windows) from forcing double probes on sub-percent GPU jitter.
const POST_TTL_MIN_BAND_DIVISOR: u64 = 20;
/// Minimum sample count for a median + MAD estimator to have nonzero outlier breakdown
/// (`floor((n - 1) / 2) >= 1`, so a single poisoned observation cannot corrupt both median and MAD).
/// Distinct from `ObservationState::Confirmed` on `Speculative` bins (which marks 2-sample
/// confirmation for cold-start sibling clamping).
const MIN_CONFIRMED_SAMPLES: usize = 3;

fn sorted_trim_count(len: usize) -> usize {
    if len >= 7 {
        2
    } else if len >= 3 {
        1
    } else {
        0
    }
}

/// Symmetric trimmed mean of a sorted `Ring9` slice: drops 2 samples from each end for
/// `len >= 7` (middle 3–5 samples, 2-outlier breakdown per side), drops 1 from each end
/// for `3 <= len <= 6` (exact median at `len == 3`, middle-pair mean at `len == 4`, middle
/// 3–4 samples at `len == 5..=6`), and returns the arithmetic mean for `len <= 2`.
fn sorted_trimmed_mean_u64(ordered: &[u64]) -> u64 {
    let len = ordered.len();
    if len == 0 {
        return 0;
    }
    let trim = sorted_trim_count(len);
    let core = &ordered[trim..len - trim];
    let count = core.len() as u128;
    let sum: u128 = core.iter().map(|&v| u128::from(v)).sum();
    ((sum + count / 2) / count) as u64
}

fn sorted_median_u64(ordered: &[u64]) -> u64 {
    let len = ordered.len();
    if len == 0 {
        return 0;
    }
    let mid = len / 2;
    if len % 2 == 0 {
        ((u128::from(ordered[mid - 1]) + u128::from(ordered[mid]) + 1) / 2) as u64
    } else {
        ordered[mid]
    }
}

fn median3_u64(a: u64, b: u64, c: u64) -> u64 {
    let mut vals = [a, b, c];
    vals.sort_unstable();
    vals[1]
}

fn sorted_mad_u64(ordered: &[u64], med: u64) -> u64 {
    let mut devs = [0u64; 9];
    let len = ordered.len();
    for (slot, &value) in devs.iter_mut().zip(ordered.iter()) {
        *slot = value.abs_diff(med);
    }
    devs[..len].sort_unstable();
    sorted_median_u64(&devs[..len])
}

fn within_band_u64(sample: u64, target: u64, mad: u64) -> bool {
    let diff = u128::from(sample.abs_diff(target));
    diff <= u128::from(mad) * u128::from(POST_TTL_MAD_MULTIPLIER)
        || diff * u128::from(POST_TTL_MIN_BAND_DIVISOR) <= u128::from(target)
}

fn within_mad_band_u64(ordered: &[u64], med: u64, sample: u64) -> bool {
    let mad = sorted_mad_u64(ordered, med);
    within_band_u64(sample, med, mad)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum BucketOutcome {
    /// Out-of-band sample held in `pending`; retained estimate unchanged.
    Unchanged,
    /// Fresh push, unconfirmed replace, in-band post-TTL append, or rejected spike.
    Refreshed,
    /// Pending sample resolved to an out-of-band estimate (confirmed regime shift).
    Shifted,
}

#[derive(Clone, Copy, Default)]
struct PrefillSample {
    nanos: u64,
    u: f64,
    h: f64,
}

#[derive(Clone, Copy, Default)]
struct PrefillBucket {
    ring: Ring9<PrefillSample>,
    pending: Option<PrefillSample>,
    observed_at_ns: u64,
    seeded: bool,
}

impl PrefillBucket {
    fn is_fresh(&self, now_ns: u64, ttl_ns: u64) -> bool {
        self.ring.len > 0
            && !self.seeded
            && now_ns.saturating_sub(self.observed_at_ns) < ttl_ns
    }

    #[cfg(any(test, all(feature = "server", feature = "runtime-core", target_os = "linux")))]
    fn seed_prior(&mut self, sample: PrefillSample) {
        self.ring.reset();
        self.pending = None;
        self.observed_at_ns = 0;
        self.seeded = true;
        for _ in 0..MIN_CONFIRMED_SAMPLES {
            self.ring.push(sample);
        }
    }

    fn reset_with(&mut self, sample: PrefillSample, now_ns: u64) {
        self.ring.reset();
        self.pending = None;
        self.ring.push(sample);
        self.observed_at_ns = now_ns;
        self.seeded = false;
    }

    fn resolve_with(
        &mut self,
        anchor: PrefillSample,
        first: PrefillSample,
        second: PrefillSample,
        now_ns: u64,
    ) {
        self.ring.reset();
        self.pending = None;
        self.ring.push(anchor);
        self.ring.push(first);
        self.ring.push(second);
        self.observed_at_ns = now_ns;
        self.seeded = false;
    }

    fn sorted_samples(&self) -> ([PrefillSample; 9], usize) {
        self.ring.sorted_by(|a, b| {
            a.nanos
                .cmp(&b.nanos)
                .then_with(|| a.u.total_cmp(&b.u))
                .then_with(|| a.h.total_cmp(&b.h))
        })
    }

    fn trimmed_sample_from(ordered: &[PrefillSample]) -> PrefillSample {
        let len = ordered.len();
        let trim = sorted_trim_count(len);
        let core = &ordered[trim..len - trim];
        let count = core.len();
        let sum_ns: u128 = core.iter().map(|s| u128::from(s.nanos)).sum();
        let nanos = ((sum_ns + (count as u128) / 2) / (count as u128)) as u64;
        let mut min_u = f64::INFINITY;
        let mut max_u = f64::NEG_INFINITY;
        let mut min_h = f64::INFINITY;
        let mut max_h = f64::NEG_INFINITY;
        let mut sum_u = 0.0f64;
        let mut sum_h = 0.0f64;
        for s in core {
            min_u = min_u.min(s.u);
            max_u = max_u.max(s.u);
            min_h = min_h.min(s.h);
            max_h = max_h.max(s.h);
            sum_u += s.u;
            sum_h += s.h;
        }
        // Clamp averages to the core convex hull so constant `(u, h)` values remain bit-exact
        // across IEEE-754 rounding and never cross stratum boundaries (such as `u == 0.85`).
        let u = (sum_u / count as f64).clamp(min_u, max_u);
        let h = (sum_h / count as f64).clamp(min_h, max_h);
        PrefillSample { nanos, u, h }
    }

    fn median_and_trimmed(&self) -> Option<(PrefillSample, PrefillSample, Option<u64>)> {
        let (ordered, len) = self.sorted_samples();
        if len == 0 {
            return None;
        }
        let mid = len / 2;
        let med_sample = if len % 2 == 0 {
            let lo = ordered[mid - 1];
            let hi = ordered[mid];
            let nanos = ((u128::from(lo.nanos) + u128::from(hi.nanos) + 1) / 2) as u64;
            PrefillSample {
                nanos,
                u: 0.5 * (lo.u + hi.u),
                h: 0.5 * (lo.h + hi.h),
            }
        } else {
            ordered[mid]
        };
        let trimmed_sample = Self::trimmed_sample_from(&ordered[..len]);
        let mad = (len >= MIN_CONFIRMED_SAMPLES).then(|| {
            let mut nanos = [0u64; 9];
            for (slot, sample) in nanos.iter_mut().zip(ordered.iter().take(len)) {
                *slot = sample.nanos;
            }
            sorted_mad_u64(&nanos[..len], med_sample.nanos)
        });
        Some((med_sample, trimmed_sample, mad))
    }

    fn median_sample_and_mad(&self) -> Option<(PrefillSample, Option<u64>)> {
        self.median_and_trimmed().map(|(med, _, mad)| (med, mad))
    }

    fn trimmed_estimate(&self) -> Option<(f64, f64, f64)> {
        let (ordered, len) = self.sorted_samples();
        if len == 0 {
            return None;
        }
        let s = Self::trimmed_sample_from(&ordered[..len]);
        Some((s.nanos as f64, s.u, s.h))
    }

    /// Uniform symmetric `max(4 * MAD, 5%)` post-TTL two-step update shared by `zero_fill`
    /// and every positive-fill stratum.
    fn observe_at(
        &mut self,
        sample: PrefillSample,
        now_ns: u64,
        ttl_ns: u64,
        model_confirmed: bool,
        pred_ns: u64,
        model_rel_mad: f64,
        any_confirmed_sibling: bool,
    ) -> BucketOutcome {
        let within_model = |val: u64, target: u64| -> bool {
            if target == 0 {
                return false;
            }
            let diff = u128::from(val.abs_diff(target));
            let empirical = (target as f64 * model_rel_mad * POST_TTL_MAD_MULTIPLIER as f64)
                .ceil()
                .max(0.0) as u128;
            diff <= empirical
                || diff * u128::from(POST_TTL_MIN_BAND_DIVISOR) <= u128::from(target)
        };
        if let Some(first) = self.pending.take() {
            let stats = self.median_and_trimmed();
            if let Some((med_sample, trimmed_sample, Some(mad))) = stats {
                // Confirmed bucket: a follow-up inside the prior MAD band or fitted model
                // prediction rejects the isolated outlier while preserving the full rolling ring.
                if within_band_u64(sample.nanos, med_sample.nanos, mad)
                    || within_model(sample.nanos, pred_ns)
                {
                    self.ring.push(sample);
                    self.observed_at_ns = now_ns;
                    self.seeded = false;
                    return BucketOutcome::Refreshed;
                }
                self.resolve_with(trimmed_sample, first, sample, now_ns);
                let new_est = median3_u64(trimmed_sample.nanos, first.nanos, sample.nanos);
                return if new_est != trimmed_sample.nanos
                    && !within_band_u64(new_est, med_sample.nanos, mad)
                    && !within_band_u64(new_est, trimmed_sample.nanos, mad)
                {
                    BucketOutcome::Shifted
                } else {
                    BucketOutcome::Refreshed
                };
            }
            // Empty or unconfirmed (< 3-sample) bucket gated by a confirmed model: never inject
            // a synthetic `pred_ns` sample into `ring`.
            let prior = stats.map(|(med, _, _)| med);
            if let Some(prior_sample) = prior
                && within_model(sample.nanos, prior_sample.nanos)
            {
                self.ring.push(sample);
                self.observed_at_ns = now_ns;
                self.seeded = false;
                return BucketOutcome::Refreshed;
            }
            if within_model(sample.nanos, pred_ns) {
                self.reset_with(sample, now_ns);
                return BucketOutcome::Refreshed;
            }
            let check_distributed_shift = |resolved_ns: u64| -> BucketOutcome {
                let distributed_shift = prior.is_some_and(|p| {
                    !any_confirmed_sibling
                        && !within_model(resolved_ns, p.nanos)
                        && !within_model(resolved_ns, pred_ns)
                });
                if distributed_shift {
                    BucketOutcome::Shifted
                } else {
                    BucketOutcome::Refreshed
                }
            };
            if within_model(sample.nanos, first.nanos) || within_model(first.nanos, sample.nanos) {
                self.ring.reset();
                self.ring.push(first);
                self.ring.push(sample);
                self.observed_at_ns = now_ns;
                self.seeded = false;
                let new_med = ((u128::from(first.nanos) + u128::from(sample.nanos) + 1) / 2) as u64;
                return check_distributed_shift(new_med);
            }
            // Both observations moved to the same side of the reference (e.g. streaming chunks
            // across a coarse bin or a noisy regime shift): adopt the real sample closer to the
            // reference (real-sample projection of median3 without injecting a synthetic anchor).
            let ref_ns = prior.map_or(pred_ns, |p| p.nanos);
            if ref_ns > 0 && ((first.nanos > ref_ns) == (sample.nanos > ref_ns)) {
                let chosen = if first.nanos.abs_diff(ref_ns) <= sample.nanos.abs_diff(ref_ns) {
                    first
                } else {
                    sample
                };
                self.reset_with(chosen, now_ns);
                return check_distributed_shift(chosen.nanos);
            }
            self.pending = Some(sample);
            return BucketOutcome::Unchanged;
        }
        if self.is_fresh(now_ns, ttl_ns) {
            self.ring.push(sample);
            self.observed_at_ns = now_ns;
            return BucketOutcome::Refreshed;
        }
        if let Some((anchor, Some(mad))) = self.median_sample_and_mad() {
            if within_band_u64(sample.nanos, anchor.nanos, mad)
                || within_model(sample.nanos, pred_ns)
            {
                self.ring.push(sample);
                self.observed_at_ns = now_ns;
                self.seeded = false;
                return BucketOutcome::Refreshed;
            }
            self.pending = Some(sample);
            return BucketOutcome::Unchanged;
        }
        if model_confirmed && pred_ns > 0 {
            if within_model(sample.nanos, pred_ns) {
                self.reset_with(sample, now_ns);
                return BucketOutcome::Refreshed;
            }
            self.pending = Some(sample);
            return BucketOutcome::Unchanged;
        }
        self.reset_with(sample, now_ns);
        BucketOutcome::Refreshed
    }
}

#[derive(Clone)]
struct PrefillCostModel {
    capacity: usize,
    zero_fill: PrefillBucket,
    strata: [PrefillBucket; PREFILL_STRATA],
    strata_observed_at_ns: u64,
    strata_seeded: bool,
    restored_theta2: Option<f64>,
    predictor: Option<PrefillPredictor>,
    /// Most recent near-full (`pos_u_max > PREFILL_NEAR_FULL_MIN_FILL`) zero-context full-chunk
    /// duration, de-biased with a borrowed peer context slope when observed in a single context
    /// stratum at nonzero position.
    last_measured_full_nanos: u64,
}

impl PrefillCostModel {
    fn new(capacity: usize) -> Self {
        Self {
            capacity: capacity.max(1),
            zero_fill: PrefillBucket::default(),
            strata: [PrefillBucket::default(); PREFILL_STRATA],
            strata_observed_at_ns: 0,
            strata_seeded: false,
            restored_theta2: None,
            predictor: None,
            last_measured_full_nanos: 0,
        }
    }

    #[cfg(test)]
    fn reset_with_full(&mut self, nanos: u64, now_ns: u64) {
        self.zero_fill = PrefillBucket::default();
        self.strata = [PrefillBucket::default(); PREFILL_STRATA];
        self.strata_seeded = false;
        self.restored_theta2 = None;
        self.last_measured_full_nanos = nanos;
        if nanos == 0 {
            self.strata_observed_at_ns = 0;
            self.predictor = None;
            return;
        }
        self.strata[(PREFILL_FILL_STRATA - 1) * PREFILL_CTX_STRATA]
            .reset_with(PrefillSample { nanos, u: 1.0, h: 0.0 }, now_ns);
        self.strata_observed_at_ns = now_ns;
        self.predictor = Some(PrefillPredictor::constant(self.capacity, nanos));
    }

    #[cfg(any(test, all(feature = "server", feature = "runtime-core", target_os = "linux")))]
    fn seed_prior(&mut self, nanos: u64, theta2: Option<f64>) {
        self.zero_fill = PrefillBucket::default();
        self.strata = [PrefillBucket::default(); PREFILL_STRATA];
        self.strata_observed_at_ns = 0;
        self.last_measured_full_nanos = nanos;
        if nanos == 0 {
            self.strata_seeded = false;
            self.restored_theta2 = None;
            self.predictor = None;
            return;
        }
        self.strata[(PREFILL_FILL_STRATA - 1) * PREFILL_CTX_STRATA]
            .seed_prior(PrefillSample { nanos, u: 1.0, h: 0.0 });
        self.strata_seeded = true;
        let valid_slope = theta2.filter(|&s| s > 0.0 && s.is_finite());
        self.restored_theta2 = valid_slope;
        self.predictor = match valid_slope {
            Some(slope) => Some(PrefillPredictor::with_context_slope(self.capacity, nanos, slope)),
            None => Some(PrefillPredictor::constant(self.capacity, nanos)),
        };
    }

    fn strata_total_samples(&self) -> usize {
        self.strata.iter().map(|bucket| bucket.ring.len).sum()
    }

    fn has_positive_strata(&self) -> bool {
        self.strata_total_samples() > 0
    }

    fn has_zero_fill(&self) -> bool {
        self.zero_fill.ring.len > 0
    }

    fn zero_fill_fresh(&self, now_ns: u64, ttl_ns: u64) -> bool {
        self.zero_fill.is_fresh(now_ns, ttl_ns)
    }

    fn strata_fresh(&self, now_ns: u64, ttl_ns: u64) -> bool {
        self.has_positive_strata()
            && !self.strata_seeded
            && now_ns.saturating_sub(self.strata_observed_at_ns) < ttl_ns
    }

    fn predict_with_borrowed(
        &self,
        work: usize,
        start_position: u64,
        borrowed_theta2: Option<f64>,
    ) -> u64 {
        let Some(predictor) = self.predictor else {
            return 0;
        };
        let predictor = match borrowed_theta2 {
            Some(theta2) if !predictor.has_deep_context() => {
                predictor.with_borrowed_context_slope(theta2)
            }
            _ => predictor,
        };
        predictor.predict(work, start_position)
    }

    fn max_strata_rel_mad(&self, borrowed_theta2: Option<f64>) -> f64 {
        let effective_pred = self.predictor.map(|predictor| match borrowed_theta2 {
            Some(theta2) if !predictor.has_deep_context() && predictor.has_positive_fill() => {
                predictor.with_borrowed_context_slope(theta2)
            }
            _ => predictor,
        });
        let mut max_rel_mad = 0.0f64;
        for bucket in &self.strata {
            if let Some((med_sample, Some(mad))) = bucket.median_sample_and_mad()
                && med_sample.nanos > 0
            {
                let raw_rel_mad = mad as f64 / med_sample.nanos as f64;
                // Bound raw intra-bin MAD by residual MAD relative to the fitted predictor so
                // deterministic (u, h) spread inside wide bins does not inflate the noise band.
                let rel_mad = if let Some(pred) = effective_pred {
                    let mut res = [0.0f64; 9];
                    let mut count = 0usize;
                    for s in bucket.ring.samples.iter().take(bucket.ring.len) {
                        let p = pred.predict_sample(s.u, s.h);
                        if p > 0 {
                            res[count] = s.nanos.abs_diff(p) as f64 / p as f64;
                            count += 1;
                        }
                    }
                    if count >= MIN_CONFIRMED_SAMPLES {
                        res[..count].sort_unstable_by(f64::total_cmp);
                        let mid = count / 2;
                        let residual_rel_mad = if count % 2 == 0 {
                            0.5 * (res[mid - 1] + res[mid])
                        } else {
                            res[mid]
                        };
                        raw_rel_mad.min(residual_rel_mad)
                    } else {
                        raw_rel_mad
                    }
                } else {
                    raw_rel_mad
                };
                max_rel_mad = max_rel_mad.max(rel_mad);
            }
        }
        max_rel_mad
    }

    /// Records a prefill or mixed-graph replay sample and returns `Some(baseline_nanos)` when the
    /// retained model refreshed or shifted (where `baseline_nanos` is the fitted full-fill,
    /// zero-context prediction retained as `Estimate::nanos`), or `None` when an out-of-band
    /// post-TTL sample was held in `pending` without altering the retained baseline.
    ///
    /// `zero_fill` (`work == 0`) and positive-fill `strata` (`work > 0`) age independently so
    /// post-TTL decode-only `Mixed` steps never wipe positive-fill strata. Each bucket applies
    /// the uniform symmetric `max(4 * MAD, 5%)` post-TTL two-step confirmation rule shared with
    /// `ReplayTimes`; sibling strata remain intact on in-band refreshes, in-model `(u, h)` shifts,
    /// rejected spikes, and newly calibrated empty strata, and stale sibling strata are cleared
    /// only when a confirmed regime shift resolves.
    fn observe(
        &mut self,
        nanos: u64,
        work: usize,
        start_position: u64,
        now_ns: u64,
        ttl_ns: u64,
        borrowed_theta2: Option<f64>,
    ) -> Option<u64> {
        if work == 0 {
            let outcome = self.zero_fill.observe_at(
                PrefillSample { nanos, u: 0.0, h: 0.0 },
                now_ns,
                ttl_ns,
                false,
                0,
                0.0,
                false,
            );
            if outcome == BucketOutcome::Unchanged {
                return None;
            }
        } else {
            let cap = self.capacity.max(1);
            let u = work.clamp(1, cap) as f64 / cap as f64;
            let h = u * (start_position as f64 / PREFILL_CTX_SCALE);
            let fill_bin = if u <= 0.0625 {
                0
            } else if u <= 0.45 {
                1
            } else if u <= PREFILL_NEAR_FULL_MIN_FILL {
                2
            } else {
                3
            };
            let ctx_bin = if start_position < 4096 {
                0
            } else if start_position < 32768 {
                1
            } else if start_position < 131_072 {
                2
            } else {
                3
            };
            let bucket_idx = fill_bin * PREFILL_CTX_STRATA + ctx_bin;
            let cur = PrefillSample { nanos, u, h };
            let strata_total = self.strata_total_samples();
            let strata_fresh = self.strata_fresh(now_ns, ttl_ns);
            if !strata_fresh && strata_total < MIN_CONFIRMED_SAMPLES {
                self.strata = [PrefillBucket::default(); PREFILL_STRATA];
                self.strata[bucket_idx].reset_with(cur, now_ns);
                self.strata_observed_at_ns = now_ns;
                self.strata_seeded = false;
                self.restored_theta2 = None;
            } else {
                let pred_cur = self.predict_with_borrowed(work, start_position, borrowed_theta2);
                let model_rel_mad = self.max_strata_rel_mad(borrowed_theta2);
                let apply_model_gate = strata_total >= MIN_CONFIRMED_SAMPLES
                    && (!strata_fresh || self.strata[bucket_idx].ring.len > 0);
                let any_confirmed_sibling = self
                    .strata
                    .iter()
                    .enumerate()
                    .any(|(idx, bucket)| {
                        idx != bucket_idx && bucket.ring.len >= MIN_CONFIRMED_SAMPLES
                    });
                let outcome = self.strata[bucket_idx].observe_at(
                    cur,
                    now_ns,
                    ttl_ns,
                    apply_model_gate,
                    pred_cur,
                    model_rel_mad,
                    any_confirmed_sibling,
                );
                if outcome == BucketOutcome::Unchanged {
                    return None;
                }
                if outcome == BucketOutcome::Shifted {
                    for (idx, bucket) in self.strata.iter_mut().enumerate() {
                        if idx != bucket_idx && !bucket.is_fresh(now_ns, ttl_ns) {
                            *bucket = PrefillBucket::default();
                        }
                    }
                    self.restored_theta2 = None;
                }
                self.strata_observed_at_ns = now_ns;
                self.strata_seeded = false;
            }
        }
        let (predictor, live_deep_context) = self.fit_with_meta();
        if live_deep_context {
            self.restored_theta2 = None;
        }
        self.predictor = Some(predictor);
        let baseline = if predictor.has_positive_fill() {
            let full = predictor.predict(self.capacity, 0);
            if predictor.has_near_full_observation() {
                self.last_measured_full_nanos = full;
            }
            full
        } else {
            predictor.predict(0, 0)
        };
        Some(baseline)
    }

    fn fit_with_meta(&self) -> (PrefillPredictor, bool) {
        let mut pts = [(0.0f64, 0.0f64, 0.0f64); PREFILL_STRATA + 1];
        let mut n = 0usize;
        let mut u_min = f64::INFINITY;
        let mut t_at_umin = 0.0f64;
        let mut h_at_umin = f64::INFINITY;
        let mut pos_u_min = f64::INFINITY;
        let mut pos_u_max = 0.0f64;
        let mut pos_t_at_umax = 0.0f64;
        let mut pos_h_at_umax = f64::INFINITY;
        let mut pos_ctx_min = f64::INFINITY;
        let mut pos_ctx_max = 0.0f64;
        let mut pos_u_at_min_ctx = 0.0f64;
        let mut pos_h_at_min_ctx = 0.0f64;
        let mut has_zero_fill = false;
        let mut ctx_strata_mask = 0u8;
        let mut record_point = |t: f64, u: f64, h: f64| {
            pts[n] = (t, u, h);
            n += 1;
            if u < u_min - 1e-12 || ((u - u_min).abs() <= 1e-12 && h < h_at_umin) {
                u_min = u;
                t_at_umin = t;
                h_at_umin = h;
            }
            if u > 0.0 {
                if u < pos_u_min - 1e-12 {
                    pos_u_min = u;
                }
                if u > pos_u_max + 1e-12 || ((u - pos_u_max).abs() <= 1e-12 && h < pos_h_at_umax) {
                    pos_u_max = u;
                    pos_t_at_umax = t;
                    pos_h_at_umax = h;
                }
                let ctx = h / u;
                if ctx > pos_ctx_max {
                    pos_ctx_max = ctx;
                }
                if ctx < pos_ctx_min - 1e-12
                    || ((ctx - pos_ctx_min).abs() <= 1e-12 && u > pos_u_at_min_ctx)
                {
                    pos_ctx_min = ctx;
                    pos_u_at_min_ctx = u;
                    pos_h_at_min_ctx = h;
                }
            }
        };
        if let Some((t, u, h)) = self.zero_fill.trimmed_estimate()
            && t > 0.0
            && t.is_finite()
        {
            has_zero_fill = true;
            record_point(t, u, h);
        }
        for (stratum_idx, bucket) in self.strata.iter().enumerate() {
            let Some((t, u, h)) = bucket.trimmed_estimate() else {
                continue;
            };
            if t <= 0.0 || !t.is_finite() {
                continue;
            }
            ctx_strata_mask |= 1u8 << (stratum_idx % PREFILL_CTX_STRATA);
            record_point(t, u, h);
        }
        // Identifying an entry's own context slope requires observations in at least two
        // distinct context strata separated by at least `PREFILL_MIN_CTX_SPAN` scale units
        // (4096 tokens); a single deep tail or narrow bin-straddling pair cannot identify
        // theta[2] reliably and must remain eligible to borrow the context slope from a larger
        // capacity.
        let has_deep_context = ctx_strata_mask.count_ones() >= 2
            && pos_u_max > 0.0
            && (pos_ctx_max - pos_ctx_min) >= PREFILL_MIN_CTX_SPAN - 1e-9;
        if n == 0 {
            return (PrefillPredictor::constant(self.capacity, 1), false);
        }
        let pts = &pts[..n];
        // Normal equations for relative-error weighted NNLS:
        // minimize sum_s ((theta_0 + theta_1*u_s + theta_2*h_s - t_s) / t_s)^2, theta >= 0.
        let mut ata = [[0.0f64; 3]; 3];
        let mut atb = [0.0f64; 3];
        for &(t, u, h) in pts {
            let inv = 1.0 / t;
            let row = [inv, u * inv, h * inv];
            for i in 0..3 {
                atb[i] += row[i];
                for j in 0..3 {
                    ata[i][j] += row[i] * row[j];
                }
            }
        }
        let fallback_t = if pos_u_max > 0.0 { pos_t_at_umax } else { t_at_umin };
        let mut best_theta = [fallback_t, 0.0, 0.0];
        let mut best_sse = f64::INFINITY;
        let mut best_params = usize::MAX;
        let mut consider = |theta: [f64; 3], k: usize| {
            let sse: f64 = pts
                .iter()
                .map(|&(t, u, h)| {
                    let err = (theta[0] + theta[1] * u + theta[2] * h - t) / t;
                    err * err
                })
                .sum();
            let better = sse + 1e-12 < best_sse
                || ((sse - best_sse).abs() <= 1e-12 && k < best_params);
            if better {
                best_sse = sse;
                best_theta = theta;
                best_params = k;
            }
        };
        for mask in 1u8..8u8 {
            // Require a positive base-cost parameter (`theta[0]` or `theta[1]`): a context-only
            // fit (`mask == 4`) predicts zero runtime at `start_position == 0` and collapses
            // `lower_extrapolation_floor` and persisted `last_measured_full_nanos` to zero.
            if (mask & 3) == 0 || (!has_deep_context && (mask & 4) != 0) {
                continue;
            }
            let mut idx = [0usize; 3];
            let mut k = 0usize;
            for j in 0..3 {
                if mask & (1 << j) != 0 {
                    idx[k] = j;
                    k += 1;
                }
            }
            let Some(sol) = solve_small_spd(&ata, &atb, &idx[..k]) else {
                continue;
            };
            if sol[..k].iter().any(|&v| !v.is_finite() || v < -1e-9) {
                continue;
            }
            let mut theta = [0.0f64; 3];
            for pos in 0..k {
                theta[idx[pos]] = sol[pos].max(0.0);
            }
            if theta[0] == 0.0 && theta[1] == 0.0 {
                continue;
            }
            // Enforce `PREFILL_MAX_CONTEXT_SHARE` (75% context share, >= 25% base cost) at the
            // shallowest observed positive-fill context position, matching
            // `with_borrowed_context_slope`. Violating unconstrained faces are handled by the
            // exact constrained boundary solve below so genuine deep-context-only fits retain a
            // continuous context slope instead of collapsing to `constant_nanos`.
            if pos_u_max > 0.0 {
                let base_at_min_ctx = theta[0] + theta[1] * pos_u_at_min_ctx;
                if theta[2] * pos_h_at_min_ctx
                    > PREFILL_MAX_CONTEXT_TO_BASE_RATIO * base_at_min_ctx + 1e-9
                {
                    continue;
                }
            }
            consider(theta, k);
        }
        // Solve the active share-constraint boundary
        // `theta[2] = PREFILL_MAX_CONTEXT_TO_BASE_RATIO * (theta[0] + theta[1] * pos_u_at_min_ctx) / pos_h_at_min_ctx`
        // across all non-empty subsets of `(theta[0], theta[1])` so the constrained cone yields
        // a globally continuous NNLS optimum without cliffs or constant-predictor collapse.
        if has_deep_context && pos_h_at_min_ctx > 0.0 {
            let alpha = PREFILL_MAX_CONTEXT_TO_BASE_RATIO / pos_h_at_min_ctx;
            let mut b_ata = [[0.0f64; 3]; 3];
            let mut b_atb = [0.0f64; 3];
            for &(t, u, h) in pts {
                let inv = 1.0 / t;
                let row = [
                    (1.0 + alpha * h) * inv,
                    (u + alpha * pos_u_at_min_ctx * h) * inv,
                ];
                for i in 0..2 {
                    b_atb[i] += row[i];
                    for j in 0..2 {
                        b_ata[i][j] += row[i] * row[j];
                    }
                }
            }
            for bmask in 1u8..4u8 {
                let mut idx = [0usize; 2];
                let mut bk = 0usize;
                for j in 0..2 {
                    if bmask & (1 << j) != 0 {
                        idx[bk] = j;
                        bk += 1;
                    }
                }
                let Some(sol) = solve_small_spd(&b_ata, &b_atb, &idx[..bk]) else {
                    continue;
                };
                if sol[..bk].iter().any(|&v| !v.is_finite() || v < -1e-9) {
                    continue;
                }
                let mut theta = [0.0f64; 3];
                for pos in 0..bk {
                    theta[idx[pos]] = sol[pos].max(0.0);
                }
                if theta[0] == 0.0 && theta[1] == 0.0 {
                    continue;
                }
                theta[2] = alpha * (theta[0] + theta[1] * pos_u_at_min_ctx);
                consider(theta, bk + 1);
            }
        }
        let wide_or_full_positive = pos_u_max > 0.0
            && (pos_u_max >= 1.0 - 1e-9
                || (pos_u_max - pos_u_min) >= PREFILL_NARROW_FILL_SPAN);
        let live_deep_context = has_deep_context;
        let mut has_deep_context = live_deep_context;
        if !has_deep_context
            && pos_u_max > 0.0
            && let Some(slope) = self.restored_theta2
        {
            let capped = if pos_h_at_min_ctx > 0.0 {
                let base_at_min_ctx = best_theta[0] + best_theta[1] * pos_u_at_min_ctx;
                let max_slope =
                    PREFILL_MAX_CONTEXT_TO_BASE_RATIO * base_at_min_ctx / pos_h_at_min_ctx;
                slope.min(max_slope)
            } else {
                slope
            };
            best_theta[2] = capped;
            has_deep_context = true;
        }
        let constant_nanos = (best_theta[1] == 0.0
            && best_theta[2] == 0.0
            && wide_or_full_positive)
            .then_some(clamp_nanos(best_theta[0]));
        (
            PrefillPredictor {
                capacity: self.capacity,
                constant_nanos,
                theta: best_theta,
                pos_u_min: if pos_u_max > 0.0 { pos_u_min } else { 0.0 },
                pos_u_max,
                t_at_umin,
                pos_t_at_umax,
                pos_h_at_umax: if pos_h_at_umax.is_finite() { pos_h_at_umax } else { 0.0 },
                full_cap_nanos: self.last_measured_full_nanos,
                has_zero_fill,
                has_deep_context,
            },
            live_deep_context,
        )
    }
}

fn solve_small_spd(a: &[[f64; 3]; 3], b: &[f64; 3], idx: &[usize]) -> Option<[f64; 3]> {
    let mut out = [0.0f64; 3];
    match idx.len() {
        1 => {
            let i = idx[0];
            if a[i][i] <= 1e-30 {
                return None;
            }
            out[0] = b[i] / a[i][i];
            Some(out)
        }
        2 => {
            let (i, j) = (idx[0], idx[1]);
            let (a00, a01, a11) = (a[i][i], a[i][j], a[j][j]);
            let det = a00 * a11 - a01 * a01;
            if det <= 1e-18 * (a00 * a11).max(1e-30) {
                return None;
            }
            out[0] = (b[i] * a11 - b[j] * a01) / det;
            out[1] = (a00 * b[j] - a01 * b[i]) / det;
            Some(out)
        }
        3 => {
            let mut m = [[0.0f64; 4]; 3];
            for r in 0..3 {
                for c in 0..3 {
                    m[r][c] = a[idx[r]][idx[c]];
                }
                m[r][3] = b[idx[r]];
            }
            let scale = (m[0][0] * m[1][1] * m[2][2]).max(1e-30);
            let mut det = 1.0;
            for col in 0..3 {
                let mut pivot = col;
                for r in (col + 1)..3 {
                    if m[r][col].abs() > m[pivot][col].abs() {
                        pivot = r;
                    }
                }
                if pivot != col {
                    m.swap(col, pivot);
                }
                let diag = m[col][col];
                if diag.abs() <= 1e-30 {
                    return None;
                }
                det *= diag.abs();
                for r in (col + 1)..3 {
                    let factor = m[r][col] / diag;
                    for c in col..4 {
                        m[r][c] -= factor * m[col][c];
                    }
                }
            }
            if det <= 1e-18 * scale {
                return None;
            }
            for r in (0..3).rev() {
                let mut rhs = m[r][3];
                for c in (r + 1)..3 {
                    rhs -= m[r][c] * out[c];
                }
                out[r] = rhs / m[r][r];
            }
            Some(out)
        }
        _ => None,
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum ObservationState {
    /// No valid observation in the current freshness epoch.
    #[default]
    Unmeasured,
    /// One observation in the current freshness epoch; eligible for early staleness if a
    /// confirmed warm sibling in the same batch is substantially faster.
    SingleSample,
    /// Single-sample observation marked stale after a warm sibling contradicted it,
    /// keeping its measured cost for ranking until funded refresh re-measures it.
    StaleSingleSample,
    /// Confirmed by repeated fresh observations, a completed recheck, or test setup.
    Confirmed,
}

#[derive(Clone, Copy, Default)]
struct SpecSample {
    nanos: u64,
    lanes: usize,
    tokens: usize,
}

#[derive(Clone, Copy, Default)]
struct SpecReplayTimes {
    ring: Ring9<SpecSample>,
    pending: Option<SpecSample>,
}

impl SpecReplayTimes {
    fn seed_prior(&mut self, nanos: u64) {
        self.ring.reset();
        self.pending = None;
        if nanos > 0 {
            let sample = SpecSample { nanos, lanes: 0, tokens: 0 };
            for _ in 0..MIN_CONFIRMED_SAMPLES {
                self.ring.push(sample);
            }
        }
    }

    fn reset(&mut self) {
        *self = Self::default();
    }

    fn reset_with(&mut self, sample: SpecSample) -> SpecSample {
        self.ring.reset();
        self.pending = None;
        self.ring.push(sample);
        sample
    }

    #[cfg(test)]
    fn set_single(&mut self, sample: SpecSample) {
        if sample.nanos > 0 {
            self.reset_with(sample);
        } else {
            self.reset();
        }
    }

    fn sorted_samples(&self) -> ([SpecSample; 9], usize) {
        self.ring.sorted_by(|a, b| {
            a.nanos
                .cmp(&b.nanos)
                .then_with(|| a.lanes.cmp(&b.lanes))
                .then_with(|| a.tokens.cmp(&b.tokens))
        })
    }

    fn trimmed_sample_from(ordered: &[SpecSample]) -> SpecSample {
        let len = ordered.len();
        if len == 0 {
            return SpecSample::default();
        }
        let trim = sorted_trim_count(len);
        let core = &ordered[trim..len - trim];
        let count = core.len() as u128;
        let sum_ns: u128 = core.iter().map(|s| u128::from(s.nanos)).sum();
        let nanos = ((sum_ns + count / 2) / count) as u64;
        // Take the conservative minimum occupancy across live (`lanes > 0`) samples in the
        // trimmed core; when the core consists solely of synthetic seeded anchors (`lanes == 0`),
        // fall back to live samples in the full ring so a live in-band replay on a restored prior
        // retains its observed occupancy.
        let mut live_lanes = usize::MAX;
        let mut live_tokens = usize::MAX;
        for s in core {
            if s.lanes > 0 {
                live_lanes = live_lanes.min(s.lanes);
                live_tokens = live_tokens.min(s.tokens);
            }
        }
        if live_lanes == usize::MAX {
            for s in ordered {
                if s.lanes > 0 {
                    live_lanes = live_lanes.min(s.lanes);
                    live_tokens = live_tokens.min(s.tokens);
                }
            }
        }
        if live_lanes == usize::MAX {
            live_lanes = 0;
            live_tokens = 0;
        }
        SpecSample { nanos, lanes: live_lanes, tokens: live_tokens }
    }

    fn estimate(&self) -> SpecSample {
        let (ordered, len) = self.sorted_samples();
        Self::trimmed_sample_from(&ordered[..len])
    }

    fn observe(&mut self, sample: SpecSample, fresh: bool) -> (SpecSample, bool) {
        if let Some(first) = self.pending.take()
            && self.ring.len > 0
        {
            let (ordered, len) = self.sorted_samples();
            let mut nanos = [0u64; 9];
            for (slot, item) in nanos.iter_mut().zip(ordered.iter().take(len)) {
                *slot = item.nanos;
            }
            let med = sorted_median_u64(&nanos[..len]);
            if within_mad_band_u64(&nanos[..len], med, sample.nanos) {
                // Follow-up returned to the prior distribution: discard the isolated outlier
                // and preserve the full rolling ring and breakdown point.
                self.ring.push(sample);
                return (self.estimate(), true);
            }
            let anchor = Self::trimmed_sample_from(&ordered[..len]);
            self.ring.reset();
            self.ring.push(anchor);
            self.ring.push(first);
            self.ring.push(sample);
            return (self.estimate(), true);
        }
        if !fresh {
            if self.ring.len < MIN_CONFIRMED_SAMPLES {
                return (self.reset_with(sample), true);
            }
            let (ordered, len) = self.sorted_samples();
            let mut nanos = [0u64; 9];
            for (slot, item) in nanos.iter_mut().zip(ordered.iter().take(len)) {
                *slot = item.nanos;
            }
            let med = sorted_median_u64(&nanos[..len]);
            if within_mad_band_u64(&nanos[..len], med, sample.nanos) {
                self.ring.push(sample);
                return (self.estimate(), true);
            }
            self.pending = Some(sample);
            return (Self::trimmed_sample_from(&ordered[..len]), false);
        }
        self.pending = None;
        self.ring.push(sample);
        (self.estimate(), true)
    }
}

#[derive(Default)]
struct SpecBinState {
    replays: SpecReplayTimes,
    nanos: u64,
    lanes: usize,
    tokens: usize,
    in_domain: bool,
    /// Most recent near-full (or restored) duration for this speculative context bin,
    /// retained across partial-occupancy traffic for cost-cache persistence.
    last_full_nanos: u64,
    observed_at_ns: u64,
    state: ObservationState,
    seeded: bool,
}

impl SpecBinState {
    fn fresh(&self, now_ns: u64, ttl_ns: u64) -> bool {
        self.nanos != 0
            && !self.seeded
            && matches!(
                self.state,
                ObservationState::SingleSample | ObservationState::Confirmed
            )
            && now_ns.saturating_sub(self.observed_at_ns) < ttl_ns
    }

    fn observed_at(&self) -> Option<u64> {
        (self.nanos != 0 && !self.seeded && self.state != ObservationState::Unmeasured)
            .then_some(self.observed_at_ns)
    }
}

struct Estimate {
    nanos: u64,
    replays: ReplayTimes,
    /// Two-bin context stratification for `GraphKind::Speculative`:
    /// index `0` = shallow context (`<64K` tokens), index `1` = deep context (`>=64K` tokens).
    spec_bins: [SpecBinState; 2],
    last_spec_bin: usize,
    prefill: Option<PrefillCostModel>,
    observed_at_ns: u64,
    last_attempt_ns: u64,
    state: ObservationState,
    // A restored timing is a prior, not a live observation.
    seeded: bool,
}

#[derive(Clone, Copy, Default)]
struct ReplayTimes {
    ring: Ring9<u64>,
    pending: Option<u64>,
}

impl ReplayTimes {
    #[cfg(any(test, all(feature = "server", feature = "runtime-core", target_os = "linux")))]
    fn seed_prior(&mut self, nanos: u64) {
        self.ring.reset();
        self.pending = None;
        if nanos > 0 {
            for _ in 0..MIN_CONFIRMED_SAMPLES {
                self.ring.push(nanos);
            }
        }
    }

    #[cfg(test)]
    fn reset(&mut self) {
        *self = Self::default();
    }

    fn reset_with(&mut self, sample: u64) -> u64 {
        self.ring.reset();
        self.pending = None;
        self.ring.push(sample);
        sample
    }

    #[cfg(test)]
    fn set_single(&mut self, nanos: u64) {
        if nanos > 0 {
            self.reset_with(nanos);
        } else {
            self.reset();
        }
    }

    fn estimate(&self) -> u64 {
        let (ordered, len) = self.ring.sorted_by(u64::cmp);
        sorted_trimmed_mean_u64(&ordered[..len])
    }

    fn observe(&mut self, sample: u64, fresh: bool) -> (u64, bool) {
        if let Some(first) = self.pending.take()
            && self.ring.len > 0
        {
            let (ordered, len) = self.ring.sorted_by(u64::cmp);
            let med = sorted_median_u64(&ordered[..len]);
            if within_mad_band_u64(&ordered[..len], med, sample) {
                // Follow-up returned to the prior distribution: discard the isolated outlier
                // and preserve the full rolling ring and breakdown point.
                self.ring.push(sample);
                return (self.estimate(), true);
            }
            let anchor = sorted_trimmed_mean_u64(&ordered[..len]);
            self.ring.reset();
            self.ring.push(anchor);
            self.ring.push(first);
            self.ring.push(sample);
            return (median3_u64(anchor, first, sample), true);
        }
        if !fresh {
            if self.ring.len < MIN_CONFIRMED_SAMPLES {
                return (self.reset_with(sample), true);
            }
            let (ordered, len) = self.ring.sorted_by(u64::cmp);
            let med = sorted_median_u64(&ordered[..len]);
            if within_mad_band_u64(&ordered[..len], med, sample) {
                self.ring.push(sample);
                return (self.estimate(), true);
            }
            self.pending = Some(sample);
            return (sorted_trimmed_mean_u64(&ordered[..len]), false);
        }
        self.pending = None;
        self.ring.push(sample);
        (self.estimate(), true)
    }
}

impl Estimate {
    fn fresh(&self, now_ns: u64, ttl_ns: u64) -> bool {
        self.nanos != 0
            && !self.seeded
            && matches!(
                self.state,
                ObservationState::SingleSample | ObservationState::Confirmed
            )
            && now_ns.saturating_sub(self.observed_at_ns) < ttl_ns
    }

    fn spec_bin_fresh(&self, bin: usize, now_ns: u64, ttl_ns: u64) -> bool {
        self.spec_bins[bin].fresh(now_ns, ttl_ns)
    }

    fn spec_nanos_for_bin(&self, bin: usize) -> u64 {
        let b = bin.min(1);
        if self.spec_bins[b].nanos > 0 {
            self.spec_bins[b].nanos
        } else {
            self.nanos
        }
    }

    fn is_measured(&self, kind: GraphKind) -> bool {
        self.nanos > 0 || (kind == GraphKind::Speculative && self.spec_bins[1].nanos > 0)
    }
}

struct FixedEstimate {
    nanos: u64,
    replays: ReplayTimes,
    observed_at_ns: u64,
    last_attempt_ns: u64,
}

impl FixedEstimate {
    fn fresh(&self, now_ns: u64, ttl_ns: u64) -> bool {
        self.nanos != 0 && now_ns.saturating_sub(self.observed_at_ns) < ttl_ns
    }
}

pub(super) struct FixedCostTable<K: Copy + Eq + std::hash::Hash> {
    entries: Vec<(K, FixedEstimate)>,
    index: std::collections::HashMap<K, usize>,
    now_ns: u64,
    ttl_ns: u64,
}

impl<K: Copy + Eq + std::hash::Hash> FixedCostTable<K> {
    pub fn new(keys: impl IntoIterator<Item = K>, ttl_ns: u64) -> Result<Self> {
        let mut entries = Vec::new();
        let mut index = std::collections::HashMap::new();
        for key in keys {
            if index.insert(key, entries.len()).is_some() {
                return Err("prepared graphs require unique shapes".into());
            }
            entries.push((
                key,
                FixedEstimate {
                    nanos: 0,
                    replays: ReplayTimes::default(),
                    observed_at_ns: 0,
                    last_attempt_ns: 0,
                },
            ));
        }
        Ok(Self {
            entries,
            index,
            now_ns: 0,
            ttl_ns,
        })
    }

    pub fn advance_to(&mut self, now_ns: u64, ttl_ns: u64) {
        self.now_ns = now_ns;
        self.ttl_ns = ttl_ns;
    }

    pub fn duration(&self, key: K) -> Option<u64> {
        self.entry(key).map(|estimate| estimate.nanos)
    }

    pub fn is_fresh(&self, key: K) -> bool {
        self.is_fresh_at(key, self.now_ns)
    }

    pub fn is_fresh_at(&self, key: K, now_ns: u64) -> bool {
        let now_ns = self.now_ns.max(now_ns);
        self.entry(key)
            .is_some_and(|estimate| estimate.fresh(now_ns, self.ttl_ns))
    }

    pub fn stale_keys(&self) -> impl Iterator<Item = K> + '_ {
        self.stale_keys_at(self.now_ns)
    }

    pub fn stale_keys_at(&self, now_ns: u64) -> impl Iterator<Item = K> + '_ {
        let now_ns = self.now_ns.max(now_ns);
        self.entries
            .iter()
            .filter(move |(_, estimate)| estimate.nanos != 0 && !estimate.fresh(now_ns, self.ttl_ns))
            .map(|(key, _)| *key)
    }

    pub fn refresh_order(&self, key: K) -> u64 {
        self.entry(key)
            .map_or(0, |estimate| estimate.observed_at_ns.max(estimate.last_attempt_ns))
    }

    pub fn record_attempt(&mut self, key: K) {
        if let Some(&index) = self.index.get(&key) {
            self.entries[index].1.last_attempt_ns = self.now_ns;
        }
    }

    pub fn observation(&self, key: K) -> Option<(u64, Option<u64>, bool)> {
        self.entry(key).map(|estimate| {
            (
                estimate.nanos,
                (estimate.nanos != 0).then_some(estimate.observed_at_ns),
                estimate.fresh(self.now_ns, self.ttl_ns),
            )
        })
    }

    pub fn observe(&mut self, key: K, timing: ExecutionTiming) -> Option<u64> {
        let sample = gpu_sample_ns(timing)?;
        let &index = self.index.get(&key)?;
        let estimate = &mut self.entries[index].1;
        let fresh = estimate.fresh(self.now_ns, self.ttl_ns);
        let (nanos, became_fresh) = estimate.replays.observe(sample, fresh);
        estimate.nanos = nanos;
        if became_fresh {
            estimate.observed_at_ns = self.now_ns;
        } else {
            estimate.last_attempt_ns = self.now_ns;
        }
        Some(estimate.nanos)
    }

    #[cfg(test)]
    pub fn set_measured(&mut self, key: K, nanos: u64) {
        if let Some(&index) = self.index.get(&key) {
            let estimate = &mut self.entries[index].1;
            estimate.nanos = nanos;
            estimate.replays.set_single(nanos);
            estimate.observed_at_ns = if nanos > 0 { self.now_ns } else { 0 };
        }
    }

    fn entry(&self, key: K) -> Option<&FixedEstimate> {
        self.index.get(&key).map(|&index| &self.entries[index].1)
    }
}

fn kind_index(kind: GraphKind) -> Option<usize> {
    match kind {
        GraphKind::Init => Some(0),
        GraphKind::Restore => Some(1),
        GraphKind::Snapshot => Some(2),
        GraphKind::Prefill => Some(3),
        GraphKind::TerminalPrefill => Some(4),
        GraphKind::ScoredPrefill => Some(5),
        GraphKind::Decode => Some(6),
        GraphKind::Speculative => Some(7),
        GraphKind::Mixed => Some(8),
        GraphKind::Resume => Some(9),
        GraphKind::Vision => Some(10),
        GraphKind::AudioEncode => Some(11),
        GraphKind::DiffusionEncode
        | GraphKind::DiffusionDenoise
        | GraphKind::DiffusionDecode
        | GraphKind::Encode
        | GraphKind::PatchBegin
        | GraphKind::PatchAccumulate
        | GraphKind::PatchCommit => None,
    }
}

fn prefill_kind_slot(kind: GraphKind) -> Option<usize> {
    match kind {
        GraphKind::Prefill => Some(0),
        GraphKind::TerminalPrefill => Some(1),
        GraphKind::ScoredPrefill => Some(2),
        _ => None,
    }
}

#[derive(Clone, Copy)]
struct MixedContextSlope {
    batch: usize,
    width: usize,
    prefill: usize,
    slope: f64,
    observed_at_ns: u64,
    seeded: bool,
}

/// Maximum consecutive active-age cold-seed completions without a usable GPU
/// timing sample before cold discovery falls back to natural fit (after
/// yielding once more to any eligible age-priced service lane).
const MAX_COLD_SEED_MISSES: u8 = 2;

#[derive(Clone, Copy, Default)]
struct ColdSeedState {
    backed_off: bool,
    consecutive_misses: u8,
}

impl ColdSeedState {
    fn arm(&mut self) {
        self.backed_off = true;
        self.consecutive_misses = self.consecutive_misses.saturating_add(1);
    }

    fn reset(&mut self) {
        self.backed_off = false;
        self.consecutive_misses = 0;
    }

    fn exhausted(self) -> bool {
        self.consecutive_misses >= MAX_COLD_SEED_MISSES
    }
}

#[derive(Clone, Copy, Default)]
pub(super) struct PrefillDiscoveryAvailability {
    pub has_measured_decode: bool,
    pub has_measured_ordinary_prefill: bool,
    pub has_measured_scored_prefill: bool,
    pub ordinary_cold_seed_backed_off: bool,
    pub scored_cold_seed_backed_off: bool,
    pub ordinary_cold_seed_exhausted: bool,
    pub scored_cold_seed_exhausted: bool,
    pub yield_backed_off_cold_seed: bool,
}

impl PrefillDiscoveryAvailability {
    pub fn has_measured_prefill_peer(self, kind: GraphKind) -> bool {
        match kind {
            GraphKind::Prefill | GraphKind::TerminalPrefill => self.has_measured_ordinary_prefill,
            GraphKind::ScoredPrefill => self.has_measured_scored_prefill,
            _ => false,
        }
    }

    pub fn cold_seed_backed_off(self, kind: GraphKind) -> bool {
        match kind {
            GraphKind::Prefill | GraphKind::TerminalPrefill => self.ordinary_cold_seed_backed_off,
            GraphKind::ScoredPrefill => self.scored_cold_seed_backed_off,
            _ => false,
        }
    }

    pub fn cold_seed_exhausted(self, kind: GraphKind) -> bool {
        match kind {
            GraphKind::Prefill | GraphKind::TerminalPrefill => self.ordinary_cold_seed_exhausted,
            GraphKind::ScoredPrefill => self.scored_cold_seed_exhausted,
            _ => false,
        }
    }
}

/// Persistent graph timing record written to and restored from the on-disk cost cache.
///
/// Speculative graphs store shallow (`< 64K`) and deep (`>= 64K`) context bins separately so a
/// deep-only observation never contaminates shallow priors across restarts. Single-request prefill
/// and mixed graphs additionally retain their measured context-scaling slope (`theta_2`) so warm
/// restarts preserve both shallow and deep context cost regimes.
#[cfg(any(test, all(feature = "server", feature = "runtime-core", target_os = "linux")))]
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(
    all(feature = "server", feature = "runtime-core", target_os = "linux"),
    derive(serde::Serialize, serde::Deserialize)
)]
pub struct RetainedGraphCost {
    pub key: String,
    pub nanos: u64,
    #[cfg_attr(
        all(feature = "server", feature = "runtime-core", target_os = "linux"),
        serde(default, skip_serializing_if = "Option::is_none")
    )]
    pub spec_deep_nanos: Option<u64>,
    #[cfg_attr(
        all(feature = "server", feature = "runtime-core", target_os = "linux"),
        serde(default, skip_serializing_if = "Option::is_none")
    )]
    pub prefill_context_slope_ns: Option<f64>,
}

#[derive(Default)]
pub(super) struct ActionCosts {
    entries: Vec<(Key, Estimate)>,
    index: std::collections::HashMap<Key, usize>,
    batches: [Vec<usize>; 12],
    /// Indices into `entries` for `GraphKind::Speculative`, grouped and sorted by `batch`
    /// so `mark_cold_siblings_stale` only scans peers in the same batch.
    spec_entries_by_batch: Vec<(usize, Vec<usize>)>,
    packed_round_durations: [Vec<Vec<Option<u64>>>; 2],
    /// True once any speculative entry carries a distinct deep-context (`bin == 1`) duration,
    /// allowing `refresh_packed_durations` to skip bin 1 on shallow-only workloads.
    has_deep_spec_costs: bool,
    /// Per prefill kind, measured `(capacity, theta_2 / capacity, observed_at_ns, seeded)` peers
    /// sorted descending by `capacity` so unmeasured-at-deep-context smaller capacities can
    /// borrow KV-attention scaling from strictly larger fresh peers (or restored priors as fallback)
    /// without extra lookups.
    prefill_context_slopes: [Vec<(usize, f64, u64, bool)>; 3],
    /// Measured peers for `GraphKind::Mixed`, sorted descending by `prefill`.
    mixed_context_slopes: Vec<MixedContextSlope>,
    measured_decode_count: usize,
    measured_ordinary_prefill_count: usize,
    measured_scored_prefill_count: usize,
    ordinary_cold_seed: ColdSeedState,
    scored_cold_seed: ColdSeedState,
    now_ns: u64,
    ttl_ns: u64,
    /// Monotonic counter incremented on every measured observation update (EMA, prefill, bin-0/1)
    /// so idle cost-cache flushes persist refinements even when measured entry count is unchanged.
    revision: u64,
}

impl ActionCosts {
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    #[cfg(all(feature = "server", feature = "runtime-core", target_os = "linux"))]
    pub fn cost_revision(&self) -> u64 {
        self.revision
    }

    #[cfg(test)]
    pub fn set_measured(&mut self, step: &ScheduledStep, nanos: u64) {
        let key = Key {
            drafts: step.draft_tokens,
            kind: step.kind,
            batch: step.batch_capacity,
            tokens: step.token_capacity,
            prefill: step.prefill_capacity(),
            packed: step.packed_token_capacity,
        };
        let (was_measured, is_measured) = {
            let estimate = &mut self.entries[self.index[&key]].1;
            let was = estimate.is_measured(key.kind);
            estimate.nanos = nanos;
            estimate.replays.set_single(nanos);
            if key.kind == GraphKind::Speculative {
                let target_tokens = spec_cohort_target_tokens(key, key.batch);
                let bin0 = &mut estimate.spec_bins[0];
                bin0.replays.set_single(SpecSample {
                    nanos,
                    lanes: key.batch,
                    tokens: target_tokens,
                });
                bin0.nanos = nanos;
                bin0.lanes = key.batch;
                bin0.tokens = target_tokens;
                bin0.in_domain = true;
                bin0.last_full_nanos = nanos;
                bin0.observed_at_ns = self.now_ns;
                bin0.state = ObservationState::Confirmed;
                bin0.seeded = false;
                estimate.last_spec_bin = 0;
            }
            if let Some(model) = estimate.prefill.as_mut() {
                model.reset_with_full(nanos, self.now_ns);
            }
            estimate.observed_at_ns = self.now_ns;
            estimate.state = ObservationState::Confirmed;
            estimate.seeded = false;
            (was, estimate.is_measured(key.kind))
        };
        self.update_measured_counts(key, was_measured, is_measured);
        if is_measured {
            self.reset_cold_seed_for(key);
        }
        self.refresh_packed_durations();
        if (key.kind.is_prefill() && key.batch == 1) || key.kind == GraphKind::Mixed {
            self.refresh_prefill_context_slopes();
        }
    }

    pub fn prepared(graphs: &[GraphDescriptor], token_capacity: usize) -> Result<Self> {
        let mut entries = Vec::with_capacity(graphs.len());
        let mut index = std::collections::HashMap::with_capacity(graphs.len());
        for graph in graphs {
            if graph.kind.is_diffusion() {
                continue;
            }
            let key = Key {
                drafts: graph.draft_tokens,
                kind: graph.kind,
                batch: graph.batch_capacity,
                tokens: graph.token_capacity,
                prefill: graph.prefill_capacity,
                packed: graph.packed_token_capacity,
            };
            if index.insert(key, entries.len()).is_some() {
                return Err("prepared graphs require unique shapes".into());
            }
            entries.push((
                key,
                Estimate {
                    nanos: 0,
                    replays: ReplayTimes::default(),
                    spec_bins: [SpecBinState::default(), SpecBinState::default()],
                    last_spec_bin: 0,
                    prefill: if key.kind.is_prefill() && key.batch == 1 {
                        Some(PrefillCostModel::new(key.tokens))
                    } else if key.kind == GraphKind::Mixed && key.prefill > 0 {
                        Some(PrefillCostModel::new(key.prefill))
                    } else {
                        None
                    },
                    observed_at_ns: 0,
                    last_attempt_ns: 0,
                    state: ObservationState::Unmeasured,
                    seeded: false,
                },
            ));
        }
        let index = entries.iter().enumerate().map(|(index, (key, _))| (*key, index)).collect();
        let mut batches: [Vec<usize>; 12] = Default::default();
        for (key, _) in &entries {
            if let Some(slot) = kind_index(key.kind) {
                batches[slot].push(key.batch);
            }
        }
        for list in &mut batches {
            list.sort_unstable();
            list.dedup();
        }
        let mut spec_by_batch: std::collections::BTreeMap<usize, Vec<usize>> =
            std::collections::BTreeMap::new();
        for (idx, (key, _)) in entries.iter().enumerate() {
            if key.kind == GraphKind::Speculative {
                spec_by_batch.entry(key.batch).or_default().push(idx);
            }
        }
        let spec_entries_by_batch: Vec<(usize, Vec<usize>)> = spec_by_batch.into_iter().collect();
        let mut costs = Self {
            entries,
            index,
            batches,
            spec_entries_by_batch,
            packed_round_durations: std::array::from_fn(|_| {
                (0..=super::REQUEST_LANES)
                    .map(|_| vec![None; token_capacity + 1])
                    .collect()
            }),
            ttl_ns: super::PolicyConfig::default().estimate_ttl_ns,
            ..Default::default()
        };
        costs.refresh_packed_durations();
        Ok(costs)
    }

    /// Largest strictly smaller prepared `Speculative` batch capacity, or `0` when
    /// `batch` is the smallest prepared speculative batch.
    pub(super) fn prev_speculative_batch(&self, batch: usize) -> usize {
        self.batches(GraphKind::Speculative)
            .iter()
            .copied()
            .take_while(|&b| b < batch)
            .last()
            .unwrap_or(0)
    }

    /// True when `active_lanes` belongs to `batch`'s own prepared batch domain
    /// (cannot fit inside a strictly smaller prepared `Speculative` batch).
    pub(super) fn spec_in_batch_domain(&self, batch: usize, active_lanes: usize) -> bool {
        active_lanes > self.prev_speculative_batch(batch)
    }

    /// True when `active_lanes` belongs to `key.batch`'s prepared batch domain and
    /// `active_tokens` meets `key`'s effective-width cohort token target so a funded
    /// `RefreshStart` probe will not be discarded by `token_underfilled_lower`.
    pub(super) fn spec_in_refresh_domain(
        &self,
        key: Key,
        active_lanes: usize,
        active_tokens: usize,
    ) -> bool {
        self.spec_in_batch_domain(key.batch, active_lanes)
            && active_tokens >= spec_cohort_target_tokens(key, active_lanes)
    }

    #[cfg(any(test, all(feature = "server", feature = "runtime-core", target_os = "linux")))]
    fn spec_is_full_for_persistence(&self, key: Key, lanes: usize, tokens: usize) -> bool {
        spec_is_full_for_persistence_with_prev(key, self.prev_speculative_batch(key.batch), lanes, tokens)
    }

    #[cfg(any(test, all(feature = "server", feature = "runtime-core", target_os = "linux")))]
    fn persistent_spec_bin_entry(
        &self,
        key: Key,
        estimate: &Estimate,
        bin: usize,
    ) -> MonotonicEntry {
        let state = &estimate.spec_bins[bin];
        let bin_nanos = state.nanos;
        if bin_nanos > 0 {
            if state.seeded {
                return MonotonicEntry {
                    key,
                    nanos: bin_nanos,
                    lanes: 0,
                    tokens: 0,
                    can_clamp: true,
                };
            }
            let lanes = state.lanes;
            let tokens = state.tokens;
            if self.spec_is_full_for_persistence(key, lanes, tokens) {
                return MonotonicEntry {
                    key,
                    nanos: bin_nanos,
                    lanes,
                    tokens,
                    can_clamp: state.in_domain && state.state == ObservationState::Confirmed,
                };
            }
            let fallback = state.last_full_nanos;
            return MonotonicEntry {
                key,
                nanos: fallback,
                lanes: 0,
                tokens: 0,
                can_clamp: fallback > 0,
            };
        }
        let fallback = if bin == 0 && estimate.spec_bins[1].nanos == 0 {
            estimate.nanos
        } else {
            0
        };
        MonotonicEntry {
            key,
            nanos: fallback,
            lanes: 0,
            tokens: 0,
            can_clamp: fallback > 0,
        }
    }

    #[cfg(any(test, all(feature = "server", feature = "runtime-core", target_os = "linux")))]
    fn persistent_key(key: Key) -> String {
        format!(
            "{:?}:{}:{}:{}:{}:{}",
            key.kind, key.batch, key.drafts, key.tokens, key.prefill, key.packed
        )
    }

    #[cfg(any(test, all(feature = "server", feature = "runtime-core", target_os = "linux")))]
    fn persistent_duration(
        &self,
        key: Key,
        estimate: &Estimate,
    ) -> (u64, Option<f64>) {
        if estimate.nanos == 0 {
            return (0, None);
        }
        let prefill_capacity = if key.kind.is_prefill() && key.batch == 1 {
            Some(key.tokens)
        } else if key.kind == GraphKind::Mixed && key.prefill > 0 {
            Some(key.prefill)
        } else {
            None
        };
        if let Some(capacity) = prefill_capacity
            && let Some(model) = estimate.prefill.as_ref()
            && let Some(persisted) =
                self.persistent_prefill_duration(key, capacity, estimate.nanos, model)
        {
            return persisted;
        }
        (estimate.nanos, None)
    }

    #[cfg(any(test, all(feature = "server", feature = "runtime-core", target_os = "linux")))]
    fn persistent_prefill_duration(
        &self,
        key: Key,
        capacity: usize,
        estimate_nanos: u64,
        model: &PrefillCostModel,
    ) -> Option<(u64, Option<f64>)> {
        let mut predictor = model.predictor?;
        // Persist only fits anchored by a near-full observation; partial-only fits fall back
        // to the retained zero-context baseline (or 0 if never observed near full).
        if !predictor.has_near_full_observation() {
            return Some((model.last_measured_full_nanos, None));
        }
        let slope = (predictor.has_deep_context()
            && predictor.theta[2] > 0.0
            && predictor.theta[2].is_finite())
        .then_some(predictor.theta[2]);
        if !predictor.has_deep_context()
            && let Some(theta2) = self.borrowed_context_slope_for_baseline(key)
        {
            predictor = predictor.with_borrowed_context_slope(theta2);
            return Some((predictor.predict(capacity, 0), None));
        }
        Some((estimate_nanos, slope))
    }

    #[cfg(any(test, all(feature = "server", feature = "runtime-core", target_os = "linux")))]
    pub(super) fn retained_durations(&self) -> Vec<RetainedGraphCost> {
        let mut shallow: Vec<MonotonicEntry> = Vec::with_capacity(self.entries.len());
        let mut deep: Vec<MonotonicEntry> = Vec::with_capacity(self.entries.len());
        let mut slopes: Vec<Option<f64>> = Vec::with_capacity(self.entries.len());
        for (key, estimate) in &self.entries {
            if key.kind == GraphKind::Speculative {
                shallow.push(self.persistent_spec_bin_entry(*key, estimate, 0));
                deep.push(self.persistent_spec_bin_entry(*key, estimate, 1));
                slopes.push(None);
            } else {
                let (base, slope) = self.persistent_duration(*key, estimate);
                shallow.push(MonotonicEntry {
                    key: *key,
                    nanos: base,
                    lanes: 0,
                    tokens: 0,
                    can_clamp: base > 0,
                });
                deep.push(MonotonicEntry {
                    key: *key,
                    nanos: 0,
                    lanes: 0,
                    tokens: 0,
                    can_clamp: false,
                });
                slopes.push(slope);
            }
        }
        let prev_spec = |batch| self.prev_speculative_batch(batch);
        enforce_monotonic_durations(&mut shallow, prev_spec);
        enforce_monotonic_durations(&mut deep, prev_spec);
        let mut records: Vec<_> = shallow
            .into_iter()
            .zip(deep)
            .zip(slopes)
            .map(|((s, d), slope)| RetainedGraphCost {
                key: Self::persistent_key(s.key),
                nanos: s.nanos,
                spec_deep_nanos: (d.nanos > 0).then_some(d.nanos),
                prefill_context_slope_ns: (s.nanos > 0).then_some(slope).flatten(),
            })
            .collect();
        records.sort_unstable_by(|a, b| a.key.cmp(&b.key));
        records
    }

    /// Load only a complete, matching physical catalog. Zero remains unknown;
    /// nonzero priors rank normally (after monotonic backward-min smoothing per
    /// context bin) but remain stale until replaced by fresh live execution.
    #[cfg(any(test, all(feature = "server", feature = "runtime-core", target_os = "linux")))]
    pub(super) fn restore_durations(&mut self, records: &[RetainedGraphCost]) -> Result<usize> {
        const MAX_DURATION_NS: u64 = 600_000_000_000;
        if records.len() != self.entries.len()
            || self
                .entries
                .iter()
                .any(|(key, estimate)| estimate.is_measured(key.kind))
        {
            return Err("scheduler cost cache does not match the unmeasured graph catalog".into());
        }
        let mut by_key = std::collections::HashMap::with_capacity(records.len());
        for record in records {
            if record.nanos > MAX_DURATION_NS
                || record.spec_deep_nanos.is_some_and(|d| d > MAX_DURATION_NS)
                || record
                    .prefill_context_slope_ns
                    .is_some_and(|s| !s.is_finite() || s < 0.0 || s > MAX_DURATION_NS as f64)
                || by_key.insert(record.key.as_str(), record).is_some()
            {
                return Err("scheduler cost cache does not match the unmeasured graph catalog".into());
            }
        }
        let mut shallow: Vec<MonotonicEntry> = Vec::with_capacity(self.entries.len());
        let mut deep: Vec<MonotonicEntry> = Vec::with_capacity(self.entries.len());
        let mut slopes: Vec<Option<f64>> = Vec::with_capacity(self.entries.len());
        for (key, estimate) in &self.entries {
            let Some(&record) = by_key.get(Self::persistent_key(*key).as_str()) else {
                return Err("scheduler cost cache does not match the unmeasured graph catalog".into());
            };
            if record.spec_deep_nanos.is_some() && key.kind != GraphKind::Speculative {
                return Err("scheduler cost cache deep bin applies only to speculative graphs".into());
            }
            if record.prefill_context_slope_ns.is_some()
                && (estimate.prefill.is_none() || record.nanos == 0)
            {
                return Err("scheduler cost cache context slope applies only to measured prefill/mixed graphs".into());
            }
            let deep_ns = record.spec_deep_nanos.unwrap_or(0);
            shallow.push(MonotonicEntry {
                key: *key,
                nanos: record.nanos,
                lanes: 0,
                tokens: 0,
                can_clamp: record.nanos > 0,
            });
            deep.push(MonotonicEntry {
                key: *key,
                nanos: deep_ns,
                lanes: 0,
                tokens: 0,
                can_clamp: deep_ns > 0,
            });
            slopes.push(record.prefill_context_slope_ns);
        }
        let prev_spec = |batch| self.prev_speculative_batch(batch);
        enforce_monotonic_durations(&mut shallow, prev_spec);
        enforce_monotonic_durations(&mut deep, prev_spec);
        let mut restored = 0;
        let mut restored_keys = Vec::new();
        let mut restored_deep_spec = false;
        for (((key, estimate), s), (d, slope)) in self
            .entries
            .iter_mut()
            .zip(shallow)
            .zip(deep.into_iter().zip(slopes))
        {
            let nanos = s.nanos;
            let deep_ns = d.nanos;
            if key.kind == GraphKind::Speculative {
                if nanos == 0 && deep_ns == 0 {
                    continue;
                }
                let was = estimate.is_measured(key.kind);
                if nanos != 0 {
                    estimate.nanos = nanos;
                    let bin0 = &mut estimate.spec_bins[0];
                    bin0.nanos = nanos;
                    bin0.replays.seed_prior(nanos);
                    bin0.lanes = 0;
                    bin0.tokens = 0;
                    bin0.in_domain = true;
                    bin0.last_full_nanos = nanos;
                    bin0.state = ObservationState::Unmeasured;
                    bin0.seeded = true;
                    estimate.state = ObservationState::Unmeasured;
                    estimate.seeded = true;
                }
                if deep_ns != 0 {
                    let bin1 = &mut estimate.spec_bins[1];
                    bin1.nanos = deep_ns;
                    bin1.replays.seed_prior(deep_ns);
                    bin1.lanes = 0;
                    bin1.tokens = 0;
                    bin1.in_domain = true;
                    bin1.last_full_nanos = deep_ns;
                    bin1.state = ObservationState::Unmeasured;
                    bin1.seeded = true;
                    restored_deep_spec = true;
                }
                restored += 1;
                if !was && estimate.is_measured(key.kind) {
                    restored_keys.push(*key);
                }
            } else if nanos != 0 {
                let was = estimate.is_measured(key.kind);
                estimate.nanos = nanos;
                if let Some(model) = estimate.prefill.as_mut() {
                    model.seed_prior(nanos, slope);
                } else {
                    estimate.replays.seed_prior(nanos);
                }
                estimate.seeded = true;
                restored += 1;
                if !was {
                    restored_keys.push(*key);
                }
            }
        }
        if restored_deep_spec {
            self.has_deep_spec_costs = true;
        }
        for key in restored_keys {
            self.update_measured_counts(key, false, true);
            self.reset_cold_seed_for(key);
        }
        self.refresh_packed_durations();
        self.refresh_prefill_context_slopes();
        Ok(restored)
    }

    pub fn batches(&self, kind: GraphKind) -> &[usize] {
        kind_index(kind).map_or(&[], |slot| &self.batches[slot])
    }

    pub fn advance_to(&mut self, now_ns: u64, ttl_ns: u64) {
        self.now_ns = now_ns;
        self.ttl_ns = ttl_ns;
    }

    pub fn duration(&self, kind: GraphKind, batch: usize, tokens: usize) -> Option<u64> {
        self.shape_duration(kind, batch, tokens, 0)
    }

    pub fn packed_prefill_duration(
        &self,
        kind: GraphKind,
        batch: usize,
        width: usize,
        packed: usize,
    ) -> Option<u64> {
        self.duration_key(Key {
            drafts: 0,
            kind,
            batch,
            tokens: width,
            prefill: 0,
            packed,
        })
    }

    pub fn prefill_duration(
        &self,
        kind: GraphKind,
        capacity: usize,
        work: usize,
        start_position: u64,
    ) -> Option<u64> {
        self.prefill_entry(kind, capacity)
            .map(|predictor| predictor.map_or(0, |p| p.predict(work, start_position)))
    }

    pub fn prefill_entry(
        &self,
        kind: GraphKind,
        capacity: usize,
    ) -> Option<Option<PrefillPredictor>> {
        let key = Key {
            drafts: 0,
            kind,
            batch: 1,
            tokens: capacity,
            prefill: 0,
            packed: 0,
        };
        let estimate = self.entry(key)?;
        if estimate.nanos == 0 {
            return Some(None);
        }
        let mut predictor = estimate
            .prefill
            .as_ref()
            .and_then(|model| model.predictor)
            .unwrap_or_else(|| PrefillPredictor::constant(capacity, estimate.nanos));
        if !predictor.has_deep_context()
            && let Some(theta2) = self.borrowed_prefill_context_slope(kind, capacity)
        {
            predictor = predictor.with_borrowed_context_slope(theta2);
        }
        Some(Some(predictor))
    }

    pub fn prefill_predictor(&self, kind: GraphKind, capacity: usize) -> Option<PrefillPredictor> {
        self.prefill_entry(kind, capacity).flatten()
    }

    pub fn mixed_entry(
        &self,
        batch: usize,
        width: usize,
        prefill: usize,
    ) -> Option<Option<PrefillPredictor>> {
        let key = Key {
            drafts: 0,
            kind: GraphKind::Mixed,
            batch,
            tokens: width,
            prefill,
            packed: 0,
        };
        let estimate = self.entry(key)?;
        if estimate.nanos == 0 {
            return Some(None);
        }
        let mut predictor = estimate
            .prefill
            .as_ref()
            .and_then(|model| model.predictor)
            .unwrap_or_else(|| PrefillPredictor::constant(prefill.max(1), estimate.nanos));
        if !predictor.has_deep_context()
            && let Some(theta2) = self.borrowed_mixed_context_slope(batch, width, prefill)
        {
            predictor = predictor.with_borrowed_context_slope(theta2);
        }
        Some(Some(predictor))
    }

    pub fn mixed_duration(
        &self,
        batch: usize,
        width: usize,
        prefill: usize,
        work: usize,
        start_position: u64,
    ) -> Option<u64> {
        self.mixed_entry(batch, width, prefill)
            .map(|predictor| predictor.map_or(0, |p| p.predict(work, start_position)))
    }

    fn update_measured_counts(&mut self, key: Key, was_measured: bool, is_measured: bool) {
        if was_measured == is_measured {
            return;
        }
        let counter = match key.kind {
            GraphKind::Decode | GraphKind::Speculative => &mut self.measured_decode_count,
            GraphKind::Prefill | GraphKind::TerminalPrefill => {
                &mut self.measured_ordinary_prefill_count
            }
            GraphKind::ScoredPrefill if key.batch == 1 => &mut self.measured_scored_prefill_count,
            _ => return,
        };
        if is_measured {
            *counter += 1;
        } else {
            *counter = counter.saturating_sub(1);
        }
    }

    fn reset_cold_seed_for(&mut self, key: Key) {
        match key.kind {
            GraphKind::Prefill | GraphKind::TerminalPrefill => {
                self.ordinary_cold_seed.reset();
            }
            GraphKind::ScoredPrefill if key.batch == 1 => {
                self.scored_cold_seed.reset();
            }
            _ => {}
        }
    }

    /// Return decode and per-family pure-prefill measurement availability in
    /// O(1) time from incrementally maintained counts.
    pub fn prefill_discovery_availability(&self) -> PrefillDiscoveryAvailability {
        PrefillDiscoveryAvailability {
            has_measured_decode: self.measured_decode_count > 0,
            has_measured_ordinary_prefill: self.measured_ordinary_prefill_count > 0,
            has_measured_scored_prefill: self.measured_scored_prefill_count > 0,
            ordinary_cold_seed_backed_off: self.ordinary_cold_seed.backed_off,
            scored_cold_seed_backed_off: self.scored_cold_seed.backed_off,
            ordinary_cold_seed_exhausted: self.ordinary_cold_seed.exhausted(),
            scored_cold_seed_exhausted: self.scored_cold_seed.exhausted(),
            yield_backed_off_cold_seed: false,
        }
    }

    /// Arm cold-seed backoff for the family of `kind` after an active-age cold-seed
    /// prefill completes without producing a positive GPU timing sample.
    pub fn arm_cold_seed_backoff(&mut self, kind: GraphKind) {
        match kind {
            GraphKind::Prefill | GraphKind::TerminalPrefill => {
                self.ordinary_cold_seed.arm();
            }
            GraphKind::ScoredPrefill => {
                self.scored_cold_seed.arm();
            }
            _ => {}
        }
    }

    /// Clear any pending cold-seed backoff after a waiting age-priced lane
    /// (decode, speculative, resume, mixed with decode/speculative/resume, or
    /// terminal cleanup) completes. Preserves `consecutive_misses` until a
    /// positive prefill sample arrives so persistently missing timings escalate.
    pub fn clear_cold_seed_backoff(&mut self) {
        self.ordinary_cold_seed.backed_off = false;
        self.scored_cold_seed.backed_off = false;
    }

    /// Whether any full forward-pass decode graph (`Decode` or `Speculative`,
    /// excluding LM-head-only `Resume`) has a positive measured duration.
    #[cfg(test)]
    pub fn has_measured_decode(&self) -> bool {
        self.prefill_discovery_availability().has_measured_decode
    }

    /// Whether any pure-prefill peer of `kind` (`Prefill` / `TerminalPrefill`
    /// share solo and packed siblings; `ScoredPrefill` is isolated) has a
    /// positive measured duration.
    pub fn has_measured_prefill_peer(&self, kind: GraphKind) -> bool {
        self.prefill_discovery_availability().has_measured_prefill_peer(kind)
    }

    /// Positive duration estimate for an unmeasured solo pure-prefill capacity
    /// derived strictly from already-measured GPU durations: first a measured
    /// solo sibling (`Prefill` <-> `TerminalPrefill`) at the same capacity (capped
    /// across all `work` by full-anchored peer interpolation and the nearest
    /// strictly larger full-anchored peer whenever the sibling lacks a current
    /// near-full observation or a retained prior baseline that still bounds
    /// zero-context full-chunk base cost), else a measured equal-capacity peer,
    /// else linear interpolation between the nearest measured smaller peer (or
    /// the fastest measured decode step as a forward-pass floor) and the nearest
    /// measured strictly larger peer, else upward secant extrapolation from two
    /// largest smaller peers, or the decode floor and the largest smaller peer)
    /// whenever the larger anchor is strictly slower. Peer interpolation prefers
    /// full-anchored peers before falling back to partial-only peers (capped by
    /// the nearest strictly larger full-anchored peer when one exists). Returns
    /// `None` when no valid measured match, bracket, or upward secant exists.
    pub fn interpolated_prefill_duration(
        &self,
        kind: GraphKind,
        capacity: usize,
        work: usize,
        start_position: u64,
    ) -> Option<u64> {
        let sibling = match kind {
            GraphKind::Prefill => Some(GraphKind::TerminalPrefill),
            GraphKind::TerminalPrefill => Some(GraphKind::Prefill),
            GraphKind::ScoredPrefill => None,
            _ => return None,
        };
        if let Some(sib) = sibling
            && let Some(pred) = self.prefill_predictor(sib, capacity)
            && pred.has_positive_fill()
        {
            let sib_ns = pred.predict(work, start_position).max(1);
            if pred.has_full_anchor() {
                return Some(sib_ns);
            }
            let (peer_ns, upper_ns) = self.interpolated_prefill_duration_impl(
                kind,
                sibling,
                capacity,
                start_position,
                false,
                true,
            );
            let clamped = [peer_ns, upper_ns]
                .into_iter()
                .flatten()
                .fold(sib_ns, u64::min);
            return Some(clamped);
        }
        self.interpolated_prefill_peer_duration(kind, sibling, capacity, start_position, false)
    }

    /// Positive duration estimate for an unmeasured packed multi-request
    /// prefill shape (`B >= 2`) with aggregate token capacity `packed`, derived
    /// from already-measured solo and packed pure-prefill peers (preferring
    /// full-anchored peers, then packed peers on equal capacity ties) and the
    /// measured decode floor.
    pub fn interpolated_packed_prefill_duration(
        &self,
        kind: GraphKind,
        packed: usize,
        start_position: u64,
    ) -> Option<u64> {
        let sibling = match kind {
            GraphKind::Prefill => Some(GraphKind::TerminalPrefill),
            GraphKind::TerminalPrefill => Some(GraphKind::Prefill),
            _ => return None,
        };
        self.interpolated_prefill_peer_duration(kind, sibling, packed, start_position, true)
    }

    fn interpolated_prefill_peer_duration(
        &self,
        kind: GraphKind,
        sibling: Option<GraphKind>,
        capacity: usize,
        start_position: u64,
        target_packed: bool,
    ) -> Option<u64> {
        let (peer_ns, upper_ns) = self.interpolated_prefill_duration_impl(
            kind,
            sibling,
            capacity,
            start_position,
            target_packed,
            true,
        );
        peer_ns.or_else(|| {
            self.interpolated_prefill_duration_impl(
                kind,
                sibling,
                capacity,
                start_position,
                target_packed,
                false,
            )
            .0
            .map(|ns| upper_ns.map_or(ns, |hi| ns.min(hi)))
        })
    }

    fn interpolated_prefill_duration_impl(
        &self,
        kind: GraphKind,
        sibling: Option<GraphKind>,
        capacity: usize,
        start_position: u64,
        target_packed: bool,
        anchored_only: bool,
    ) -> (Option<u64>, Option<u64>) {
        // Tie-break at equal token capacity prefers matching batch class (solo vs packed),
        // then matching GraphKind, then smaller full-capacity duration so results stay
        // independent of graph registration order.
        type Anchor = (usize, (bool, bool), u64);
        let better_rank = |rank: (bool, bool), ns: u64, cur_rank: (bool, bool), cur_ns: u64| {
            rank > cur_rank || (rank == cur_rank && ns < cur_ns)
        };
        let mut exact: Option<((bool, bool), u64)> = None;
        let mut lo: Option<Anchor> = None;
        let mut lo_prev: Option<Anchor> = None;
        let mut hi: Option<Anchor> = None;
        let mut decode_floor: Option<u64> = None;
        for (key, estimate) in &self.entries {
            if matches!(key.kind, GraphKind::Decode | GraphKind::Speculative) {
                let floor_ns = if key.kind == GraphKind::Speculative {
                    let s = estimate.spec_nanos_for_bin(0);
                    if s > 0 { s } else { estimate.spec_bins[1].nanos }
                } else {
                    estimate.nanos
                };
                if floor_ns > 0 {
                    decode_floor = Some(decode_floor.map_or(floor_ns, |f| f.min(floor_ns)));
                }
                continue;
            }
            if estimate.nanos == 0 {
                continue;
            }
            if key.kind != kind && Some(key.kind) != sibling {
                continue;
            }
            let (peer_cap, peer_packed) = if key.batch == 1 {
                (key.tokens, false)
            } else if key.batch >= 2
                && matches!(key.kind, GraphKind::Prefill | GraphKind::TerminalPrefill)
                && key.packed > 0
            {
                (key.packed, true)
            } else {
                continue;
            };
            let rank = (peer_packed == target_packed, key.kind == kind);
            if peer_cap == capacity {
                if exact.is_some_and(|(cur_rank, _)| cur_rank > rank) {
                    continue;
                }
            } else if peer_cap > capacity {
                if hi.is_some_and(|(c, cur_rank, _)| {
                    c < peer_cap || (peer_cap == c && cur_rank > rank)
                }) {
                    continue;
                }
            } else if let Some((lc, l_rank, _)) = lo {
                if (peer_cap == lc && l_rank > rank)
                    || (peer_cap < lc
                        && lo_prev.is_some_and(|(pc, p_rank, _)| {
                            peer_cap < pc || (peer_cap == pc && p_rank > rank)
                        }))
                {
                    continue;
                }
            }
            let full_ns = if peer_packed {
                estimate.nanos
            } else {
                let mut pred = estimate
                    .prefill
                    .as_ref()
                    .and_then(|model| model.predictor)
                    .unwrap_or_else(|| PrefillPredictor::constant(key.tokens, estimate.nanos));
                if anchored_only && !pred.has_near_full_observation() && pred.full_cap_nanos == 0 {
                    continue;
                }
                if !pred.has_deep_context()
                    && let Some(theta2) = self.borrowed_prefill_context_slope(key.kind, key.tokens)
                {
                    pred = pred.with_borrowed_context_slope(theta2);
                }
                if anchored_only && !pred.has_full_anchor() {
                    continue;
                }
                pred.predict(key.tokens, start_position)
            };
            if full_ns == 0 {
                continue;
            }
            if peer_cap == capacity {
                if exact.is_none_or(|(cur_rank, cur_ns)| better_rank(rank, full_ns, cur_rank, cur_ns))
                {
                    exact = Some((rank, full_ns));
                }
            } else if peer_cap > capacity {
                if hi.is_none_or(|(c, cur_rank, cur_ns)| {
                    peer_cap < c || (peer_cap == c && better_rank(rank, full_ns, cur_rank, cur_ns))
                }) {
                    hi = Some((peer_cap, rank, full_ns));
                }
            } else {
                match lo {
                    None => lo = Some((peer_cap, rank, full_ns)),
                    Some((lc, _, _)) if peer_cap > lc => {
                        lo_prev = lo;
                        lo = Some((peer_cap, rank, full_ns));
                    }
                    Some((lc, l_rank, l_ns)) if peer_cap == lc => {
                        if better_rank(rank, full_ns, l_rank, l_ns) {
                            lo = Some((peer_cap, rank, full_ns));
                        }
                    }
                    Some(_) => {
                        if lo_prev.is_none_or(|(pc, p_rank, p_ns)| {
                            peer_cap > pc
                                || (peer_cap == pc && better_rank(rank, full_ns, p_rank, p_ns))
                        }) {
                            lo_prev = Some((peer_cap, rank, full_ns));
                        }
                    }
                }
            }
        }
        let upper_peer = hi.map(|(_, _, t_hi)| t_hi.max(1));
        let peer_ns = (|| {
            if let Some((_, t_exact)) = exact {
                return Some(t_exact.max(1));
            }
            if let Some((c_hi, _, t_hi)) = hi {
                let (c_lo, t_lo) = match lo {
                    Some((c, _, t)) => (c, t),
                    None => (0, decode_floor?.min(t_hi)),
                };
                if t_hi <= t_lo {
                    return Some(t_hi.max(1));
                }
                let span = (c_hi - c_lo) as u128;
                let offset = (capacity - c_lo) as u128;
                let interp = u128::from(t_lo) + (u128::from(t_hi - t_lo) * offset) / span;
                return Some((interp.min(u128::from(u64::MAX)) as u64).max(1));
            }
            let (c_lo, _, t_lo) = lo?;
            let (c_0, t_0) = match lo_prev {
                Some((c_prev, _, t_prev)) if t_lo > t_prev => (c_prev, t_prev),
                _ => {
                    let floor = decode_floor?;
                    if t_lo <= floor {
                        return None;
                    }
                    (0, floor)
                }
            };
            let span = (c_lo - c_0) as u128;
            let offset = (capacity - c_lo) as u128;
            let extrap = u128::from(t_lo) + (u128::from(t_lo - t_0) * offset) / span;
            Some((extrap.min(u128::from(u64::MAX)) as u64).max(1))
        })();
        (peer_ns, upper_peer)
    }

    fn borrowed_prefill_context_slope(&self, kind: GraphKind, capacity: usize) -> Option<f64> {
        let slot = prefill_kind_slot(kind)?;
        let list = &self.prefill_context_slopes[slot];
        if let Some(theta2) = list
            .iter()
            .find(|&&(peer_cap, slope, observed_at_ns, seeded)| {
                peer_cap > capacity
                    && slope > 0.0
                    && !seeded
                    && self.now_ns.saturating_sub(observed_at_ns) < self.ttl_ns
            })
            .or_else(|| {
                list.iter()
                    .find(|&&(peer_cap, slope, _, seeded)| {
                        peer_cap > capacity && slope > 0.0 && seeded
                    })
            })
            .map(|&(_, slope, _, _)| slope * capacity.max(1) as f64)
        {
            return Some(theta2);
        }
        if kind == GraphKind::TerminalPrefill {
            return self.borrowed_prefill_context_slope(GraphKind::Prefill, capacity);
        }
        None
    }

    fn borrowed_prefill_context_slope_for_persistence(
        &self,
        kind: GraphKind,
        capacity: usize,
    ) -> Option<f64> {
        if let Some(theta2) = self.borrowed_prefill_context_slope(kind, capacity) {
            return Some(theta2);
        }
        let slot = prefill_kind_slot(kind)?;
        if let Some(theta2) = self.prefill_context_slopes[slot]
            .iter()
            .find(|&&(peer_cap, slope, _, _)| peer_cap > capacity && slope > 0.0)
            .map(|&(_, slope, _, _)| slope * capacity.max(1) as f64)
        {
            return Some(theta2);
        }
        if kind == GraphKind::TerminalPrefill {
            return self.prefill_context_slopes[prefill_kind_slot(GraphKind::Prefill)?]
                .iter()
                .find(|&&(peer_cap, slope, _, _)| peer_cap > capacity && slope > 0.0)
                .map(|&(_, slope, _, _)| slope * capacity.max(1) as f64);
        }
        None
    }

    fn borrowed_mixed_context_slope(
        &self,
        batch: usize,
        width: usize,
        prefill: usize,
    ) -> Option<f64> {
        self.mixed_context_slopes
            .iter()
            .find(|peer| {
                peer.batch == batch
                    && peer.width == width
                    && peer.prefill > prefill
                    && peer.slope > 0.0
                    && !peer.seeded
                    && self.now_ns.saturating_sub(peer.observed_at_ns) < self.ttl_ns
            })
            .or_else(|| {
                self.mixed_context_slopes.iter().find(|peer| {
                    peer.batch == batch
                        && peer.width == width
                        && peer.prefill > prefill
                        && peer.slope > 0.0
                        && peer.seeded
                })
            })
            .map(|peer| peer.slope * prefill.max(1) as f64)
    }

    fn borrowed_mixed_context_slope_for_persistence(
        &self,
        batch: usize,
        width: usize,
        prefill: usize,
    ) -> Option<f64> {
        self.borrowed_mixed_context_slope(batch, width, prefill)
            .or_else(|| {
                self.mixed_context_slopes
                    .iter()
                    .find(|peer| {
                        peer.batch == batch
                            && peer.width == width
                            && peer.prefill > prefill
                            && peer.slope > 0.0
                    })
                    .map(|peer| peer.slope * prefill.max(1) as f64)
            })
    }

    fn borrowed_context_slope_for_baseline(&self, key: Key) -> Option<f64> {
        if key.kind == GraphKind::Mixed {
            self.borrowed_mixed_context_slope_for_persistence(key.batch, key.tokens, key.prefill)
        } else if key.kind.is_prefill() && key.batch == 1 {
            self.borrowed_prefill_context_slope_for_persistence(key.kind, key.tokens)
        } else {
            None
        }
    }

    fn debias_last_measured_full_nanos(&mut self, index: usize, key: Key) {
        let Some(predictor) = self.entries[index]
            .1
            .prefill
            .as_ref()
            .and_then(|model| model.predictor)
        else {
            return;
        };
        if !predictor.has_near_full_observation()
            || predictor.has_deep_context()
            || predictor.pos_h_at_umax <= 0.0
        {
            return;
        }
        let Some(theta2) = self.borrowed_context_slope_for_baseline(key) else {
            return;
        };
        let capacity = if key.kind == GraphKind::Mixed {
            key.prefill
        } else {
            key.tokens
        };
        let debiased = predictor.with_borrowed_context_slope(theta2).predict(capacity, 0);
        if let Some(model) = self.entries[index].1.prefill.as_mut() {
            model.last_measured_full_nanos = debiased;
            if let Some(stored) = model.predictor.as_mut() {
                stored.full_cap_nanos = debiased;
            }
        }
    }

    fn refresh_prefill_context_slopes(&mut self) {
        for list in &mut self.prefill_context_slopes {
            list.clear();
        }
        self.mixed_context_slopes.clear();
        for (key, estimate) in &self.entries {
            if estimate.nanos == 0 {
                continue;
            }
            let Some(slope) = estimate
                .prefill
                .as_ref()
                .and_then(|model| model.predictor)
                .and_then(PrefillPredictor::context_slope_per_token)
            else {
                continue;
            };
            if key.batch == 1
                && let Some(slot) = prefill_kind_slot(key.kind)
            {
                self.prefill_context_slopes[slot].push((
                    key.tokens,
                    slope,
                    estimate.observed_at_ns,
                    estimate.seeded,
                ));
            } else if key.kind == GraphKind::Mixed && key.prefill > 0 {
                self.mixed_context_slopes.push(MixedContextSlope {
                    batch: key.batch,
                    width: key.tokens,
                    prefill: key.prefill,
                    slope,
                    observed_at_ns: estimate.observed_at_ns,
                    seeded: estimate.seeded,
                });
            }
        }
        for list in &mut self.prefill_context_slopes {
            list.sort_unstable_by(|a, b| b.0.cmp(&a.0));
        }
        self.mixed_context_slopes
            .sort_unstable_by(|a, b| b.prefill.cmp(&a.prefill));
    }

    fn refresh_packed_durations(&mut self) {
        let bins = if self.has_deep_spec_costs { 2 } else { 1 };
        for bin in 0..bins {
            for row in &mut self.packed_round_durations[bin] {
                row.fill(None);
            }
        }
        for (key, estimate) in &self.entries {
            if key.kind != GraphKind::Speculative || key.packed == 0 {
                continue;
            }
            let maximum = spec_effective_width(*key).min(key.packed);
            for bin in 0..bins {
                let Some(row) = self.packed_round_durations[bin].get_mut(key.batch) else {
                    continue;
                };
                let nanos = estimate.spec_nanos_for_bin(bin);
                for duration in row.iter_mut().take(maximum + 1).skip(1) {
                    *duration = min_measured_duration(*duration, nanos);
                }
            }
        }
    }

    #[cfg(test)]
    pub fn packed_round_duration(&self, batch: usize, width: usize) -> Option<u64> {
        self.packed_round_duration_for_bin(0, batch, width)
    }

    pub fn packed_round_duration_for_bin(&self, bin: usize, batch: usize, width: usize) -> Option<u64> {
        let bin = if bin > 0 && self.has_deep_spec_costs { 1 } else { 0 };
        self.packed_round_durations[bin].get(batch)?.get(width).copied().flatten()
    }

    #[cfg(test)]
    #[allow(dead_code)]
    pub fn packed_round_shapes(&self) -> impl Iterator<Item = PackedRoundShape> + '_ {
        self.packed_round_shapes_for_bin(0)
    }

    pub fn packed_round_shapes_for_bin(&self, bin: usize) -> impl Iterator<Item = PackedRoundShape> + '_ {
        let bin = bin.min(1);
        self.entries
            .iter()
            .filter(|(key, _)| key.kind == GraphKind::Speculative && key.packed != 0)
            .map(move |(key, estimate)| PackedRoundShape {
                batch: key.batch,
                drafts: key.drafts,
                width: key.tokens,
                tokens: key.packed,
                nanos: estimate.spec_nanos_for_bin(bin),
            })
    }

    pub fn packed_round_shapes_both_bins(
        &self,
    ) -> impl Iterator<Item = (PackedRoundShape, u64)> + '_ {
        self.entries
            .iter()
            .filter(|(key, _)| key.kind == GraphKind::Speculative && key.packed != 0)
            .map(|(key, estimate)| {
                (
                    PackedRoundShape {
                        batch: key.batch,
                        drafts: key.drafts,
                        width: key.tokens,
                        tokens: key.packed,
                        nanos: estimate.spec_nanos_for_bin(0),
                    },
                    estimate.spec_nanos_for_bin(1),
                )
            })
    }

    pub fn speculative_duration_for_bin(&self, bin: usize, batch: usize, tokens: usize) -> Option<u64> {
        let bin = bin.min(1);
        self.entry(Key {
            drafts: tokens.saturating_sub(1),
            kind: GraphKind::Speculative,
            batch,
            tokens,
            prefill: 0,
            packed: batch * tokens,
        })
        .map(|estimate| estimate.spec_nanos_for_bin(bin))
    }

    pub fn shape_duration(
        &self,
        kind: GraphKind,
        batch: usize,
        tokens: usize,
        prefill: usize,
    ) -> Option<u64> {
        self.exact_duration(kind, batch, tokens, prefill, 0)
    }

    fn exact_duration(&self, kind: GraphKind, batch: usize, tokens: usize, prefill: usize, packed: usize) -> Option<u64> {
        self.entry(Key {
            drafts: if kind == GraphKind::Speculative { tokens - 1 } else { 0 },
            kind,
            batch,
            tokens,
            prefill,
            packed: if kind == GraphKind::Speculative { batch * tokens } else { packed },
        })
        .map(|estimate| estimate.nanos)
    }

    pub fn duration_key(&self, key: Key) -> Option<u64> {
        self.entry(key).map(|estimate| estimate.nanos)
    }

    pub fn duration_for_spec_bin(&self, key: Key, spec_bin: usize) -> Option<u64> {
        self.entry(key).map(|estimate| {
            if key.kind == GraphKind::Speculative {
                estimate.spec_nanos_for_bin(spec_bin)
            } else {
                estimate.nanos
            }
        })
    }

    pub fn duration_for_step(&self, step: &ScheduledStep, key: Key) -> Option<u64> {
        if key.kind == GraphKind::Speculative {
            self.duration_for_spec_bin(key, spec_context_bin(step))
        } else if key.kind == GraphKind::Mixed {
            self.observation_for_mixed(key, mixed_step_prefill(step).0 > 0)
                .map(|(nanos, _, _)| nanos)
        } else {
            self.duration_key(key)
        }
    }

    pub fn is_fresh(&self, key: Key) -> bool {
        self.entry(key).is_some_and(|estimate| estimate.fresh(self.now_ns, self.ttl_ns))
    }

    pub fn is_fresh_for_spec_bin(&self, key: Key, spec_bin: usize) -> bool {
        let bin = spec_bin.min(1);
        self.entry(key).is_some_and(|estimate| {
            if key.kind == GraphKind::Speculative {
                estimate.spec_bin_fresh(bin, self.now_ns, self.ttl_ns)
            } else {
                estimate.fresh(self.now_ns, self.ttl_ns)
            }
        })
    }

    pub fn has_measured_mixed_mode(&self, key: Key, has_prefill: bool) -> bool {
        self.entry(key).is_some_and(|estimate| {
            let Some(model) = estimate.prefill.as_ref() else {
                return estimate.nanos > 0;
            };
            if has_prefill {
                model.has_positive_strata()
            } else {
                model.has_zero_fill()
            }
        })
    }

    pub fn is_fresh_for_mixed(&self, key: Key, has_prefill: bool) -> bool {
        self.entry(key).is_some_and(|estimate| {
            let Some(model) = estimate.prefill.as_ref() else {
                return estimate.fresh(self.now_ns, self.ttl_ns);
            };
            if has_prefill {
                model.strata_fresh(self.now_ns, self.ttl_ns)
            } else {
                model.zero_fill_fresh(self.now_ns, self.ttl_ns)
            }
        })
    }

    pub fn is_fresh_for_step(&self, step: &ScheduledStep, key: Key) -> bool {
        if key.kind == GraphKind::Speculative {
            self.is_fresh_for_spec_bin(key, spec_context_bin(step))
        } else if key.kind == GraphKind::Mixed {
            self.is_fresh_for_mixed(key, mixed_step_prefill(step).0 > 0)
        } else {
            self.is_fresh(key)
        }
    }

    #[cfg(test)]
    #[allow(dead_code)]
    pub fn fresh_duration(&self, kind: GraphKind, tokens: usize) -> Option<u64> {
        let batch = self.batches(kind).first().copied()?;
        let key = Key { drafts: 0, kind, batch, tokens, prefill: 0, packed: 0 };
        self.entry(key).filter(|estimate| estimate.fresh(self.now_ns, self.ttl_ns))
            .map(|estimate| estimate.nanos)
    }

    /// Returns the smallest declared batch with a positive measured duration,
    /// retaining measured estimates after `ttl_ns` expiry just like prefill costs.
    pub fn measured_duration(&self, kind: GraphKind, tokens: usize) -> Option<u64> {
        self.batches(kind).iter().find_map(|&batch| {
            let key = Key { drafts: 0, kind, batch, tokens, prefill: 0, packed: 0 };
            self.entry(key)
                .map(|estimate| estimate.nanos)
                .filter(|&nanos| nanos != 0)
        })
    }

    #[cfg(test)]
    pub fn stale_keys(&self) -> impl Iterator<Item = Key> + '_ {
        self.stale_keys_for_spec_bin(0)
    }

    #[cfg(test)]
    pub fn stale_keys_for_spec_bin(&self, spec_bin: usize) -> impl Iterator<Item = Key> + '_ {
        let bin = spec_bin.min(1);
        self.entries.iter().filter(move |(key, estimate)| {
            if key.kind == GraphKind::Speculative {
                estimate.spec_nanos_for_bin(bin) != 0
                    && !estimate.spec_bin_fresh(bin, self.now_ns, self.ttl_ns)
            } else if key.kind == GraphKind::Mixed
                && let Some(model) = estimate.prefill.as_ref()
            {
                let zero_stale =
                    model.has_zero_fill() && !model.zero_fill_fresh(self.now_ns, self.ttl_ns);
                let strata_stale =
                    model.has_positive_strata() && !model.strata_fresh(self.now_ns, self.ttl_ns);
                zero_stale || strata_stale
            } else {
                estimate.nanos != 0 && !estimate.fresh(self.now_ns, self.ttl_ns)
            }
        }).map(|(key, _)| *key)
    }

    #[cfg_attr(not(test), allow(dead_code))]
    pub fn stale_keys_any_bin(&self) -> impl Iterator<Item = Key> + '_ {
        self.stale_keys_for_refresh(self.has_deep_spec_costs)
    }

    pub fn stale_keys_for_refresh(
        &self,
        include_unmeasured_deep: bool,
    ) -> impl Iterator<Item = Key> + '_ {
        self.entries.iter().filter(move |(key, estimate)| {
            if key.kind == GraphKind::Speculative {
                let bin0_stale = estimate.spec_nanos_for_bin(0) != 0
                    && !estimate.spec_bin_fresh(0, self.now_ns, self.ttl_ns);
                let bin1_stale = if estimate.spec_bins[1].nanos != 0 {
                    !estimate.spec_bin_fresh(1, self.now_ns, self.ttl_ns)
                } else {
                    include_unmeasured_deep && estimate.spec_nanos_for_bin(1) != 0
                };
                bin0_stale || bin1_stale
            } else if key.kind == GraphKind::Mixed
                && let Some(model) = estimate.prefill.as_ref()
            {
                let zero_stale =
                    model.has_zero_fill() && !model.zero_fill_fresh(self.now_ns, self.ttl_ns);
                let strata_stale =
                    model.has_positive_strata() && !model.strata_fresh(self.now_ns, self.ttl_ns);
                zero_stale || strata_stale
            } else {
                estimate.nanos != 0 && !estimate.fresh(self.now_ns, self.ttl_ns)
            }
        }).map(|(key, _)| *key)
    }

    #[cfg_attr(not(test), allow(dead_code))]
    pub fn refresh_order(&self, key: Key) -> u64 {
        self.refresh_order_for_refresh(key, self.has_deep_spec_costs)
    }

    pub fn refresh_order_for_refresh(&self, key: Key, include_unmeasured_deep: bool) -> u64 {
        self.entry(key).map_or(0, |estimate| {
            let observed = if key.kind == GraphKind::Speculative {
                let bin0 = (estimate.spec_nanos_for_bin(0) != 0
                    && !estimate.spec_bin_fresh(0, self.now_ns, self.ttl_ns))
                .then_some(if estimate.spec_bins[0].nanos != 0 {
                    estimate.spec_bins[0].observed_at_ns
                } else {
                    0
                });
                let bin1 = if estimate.spec_bins[1].nanos != 0 {
                    (!estimate.spec_bin_fresh(1, self.now_ns, self.ttl_ns))
                        .then_some(estimate.spec_bins[1].observed_at_ns)
                } else {
                    (include_unmeasured_deep && estimate.spec_nanos_for_bin(1) != 0).then_some(0)
                };
                [bin0, bin1]
                    .into_iter()
                    .flatten()
                    .min()
                    .unwrap_or(estimate.observed_at_ns)
            } else if key.kind == GraphKind::Mixed
                && let Some(model) = estimate.prefill.as_ref()
            {
                let zero = (model.has_zero_fill()
                    && !model.zero_fill_fresh(self.now_ns, self.ttl_ns))
                .then_some(model.zero_fill.observed_at_ns);
                let strata = (model.has_positive_strata()
                    && !model.strata_fresh(self.now_ns, self.ttl_ns))
                .then_some(model.strata_observed_at_ns);
                [zero, strata]
                    .into_iter()
                    .flatten()
                    .min()
                    .unwrap_or(estimate.observed_at_ns)
            } else {
                estimate.observed_at_ns
            };
            observed.max(estimate.last_attempt_ns)
        })
    }

    pub fn record_attempt(&mut self, key: Key) {
        if let Some(&index) = self.index.get(&key) {
            let estimate = &mut self.entries[index].1;
            estimate.last_attempt_ns = self.now_ns;
        }
    }

    #[cfg(test)]
    pub fn observation(&self, key: Key) -> Option<(u64, Option<u64>, bool)> {
        self.observation_for_spec_bin(key, 0)
    }

    pub fn observation_for_spec_bin(
        &self,
        key: Key,
        spec_bin: usize,
    ) -> Option<(u64, Option<u64>, bool)> {
        let bin = spec_bin.min(1);
        self.entry(key).map(|estimate| {
            if key.kind == GraphKind::Speculative {
                let state = &estimate.spec_bins[bin];
                if state.nanos != 0 {
                    (
                        state.nanos,
                        state.observed_at(),
                        state.fresh(self.now_ns, self.ttl_ns),
                    )
                } else {
                    (estimate.spec_nanos_for_bin(bin), None, false)
                }
            } else {
                (
                    estimate.nanos,
                    (estimate.nanos != 0
                        && !estimate.seeded
                        && estimate.state != ObservationState::Unmeasured)
                        .then_some(estimate.observed_at_ns),
                    estimate.fresh(self.now_ns, self.ttl_ns),
                )
            }
        })
    }

    pub fn observation_for_mixed(
        &self,
        key: Key,
        has_prefill: bool,
    ) -> Option<(u64, Option<u64>, bool)> {
        self.entry(key).map(|estimate| {
            let Some(model) = estimate.prefill.as_ref() else {
                return (
                    estimate.nanos,
                    (estimate.nanos != 0 && !estimate.seeded).then_some(estimate.observed_at_ns),
                    estimate.fresh(self.now_ns, self.ttl_ns),
                );
            };
            if has_prefill {
                if !model.has_positive_strata() {
                    (0, None, false)
                } else {
                    let retained = model
                        .predictor
                        .map_or(estimate.nanos, |p| p.predict(model.capacity, 0));
                    (
                        retained,
                        (!model.strata_seeded).then_some(model.strata_observed_at_ns),
                        model.strata_fresh(self.now_ns, self.ttl_ns),
                    )
                }
            } else if !model.has_zero_fill() {
                if model.has_positive_strata() {
                    let retained = model
                        .predictor
                        .map_or(estimate.nanos, |p| p.predict(0, 0));
                    (retained, None, false)
                } else {
                    (0, None, false)
                }
            } else {
                let retained = model
                    .predictor
                    .map_or(estimate.nanos, |p| p.predict(0, 0));
                (
                    retained,
                    (!model.zero_fill.seeded).then_some(model.zero_fill.observed_at_ns),
                    model.zero_fill_fresh(self.now_ns, self.ttl_ns),
                )
            }
        })
    }

    fn entry(&self, key: Key) -> Option<&Estimate> {
        #[cfg(test)]
        ENTRY_LOOKUPS.set(ENTRY_LOOKUPS.get() + 1);
        self.index.get(&key).map(|&index| &self.entries[index].1)
    }

    pub fn get(&self, step: &ScheduledStep) -> Option<u64> {
        if step.kind.is_prefill() && step.batch_capacity == 1 {
            if let Some(lane) = step.lanes.first() {
                return self.prefill_duration(
                    step.kind,
                    step.token_capacity,
                    lane.tokens,
                    lane.start_position,
                );
            }
        }
        if step.kind == GraphKind::Mixed {
            let (work, start_position) = mixed_step_prefill(step);
            return self.mixed_duration(
                step.batch_capacity,
                step.token_capacity,
                step.prefill_capacity(),
                work,
                start_position,
            );
        }
        if step.kind == GraphKind::Speculative && !step.lanes.is_empty() {
            let bin = spec_context_bin(step);
            return self.entry(Key::from_step(step)).map(|estimate| {
                if estimate.spec_bins[bin].nanos > 0 {
                    estimate.spec_bins[bin].nanos
                } else {
                    estimate.nanos
                }
            });
        }
        self.duration_key(Key::from_step(step))
    }

    pub fn observe(&mut self, step: &ScheduledStep, timing: ExecutionTiming) {
        let serviced_age_priced = match step.kind {
            GraphKind::Decode | GraphKind::Speculative | GraphKind::Resume => true,
            GraphKind::Mixed => (0..step.lanes.len()).any(|row| {
                matches!(
                    step.lane_kind(row),
                    GraphKind::Decode | GraphKind::Speculative | GraphKind::Resume
                )
            }),
            _ => false,
        };
        if serviced_age_priced {
            self.clear_cold_seed_backoff();
        }
        let prefill = if step.kind == GraphKind::Mixed {
            if step.lanes.is_empty() {
                (step.prefill_capacity(), 0)
            } else {
                mixed_step_prefill(step)
            }
        } else {
            step.lanes
                .first()
                .map_or((step.token_capacity, 0), |lane| (lane.tokens, lane.start_position))
        };
        let key = Key::from_step(step);
        let (spec_bin, spec_occupancy) = if step.kind == GraphKind::Speculative {
            let (lanes, tokens) = if step.lanes.is_empty() {
                #[cfg(test)]
                {
                    (key.batch, spec_cohort_target_tokens(key, key.batch))
                }
                #[cfg(not(test))]
                {
                    debug_assert!(
                        !step.lanes.is_empty(),
                        "speculative ScheduledStep must carry active lanes"
                    );
                    (0, 0)
                }
            } else {
                debug_assert!(
                    step.lanes.len() <= key.batch,
                    "speculative ScheduledStep lane count exceeds batch_capacity"
                );
                let lanes = step.lanes.len().min(key.batch);
                let tokens = step
                    .lanes
                    .iter()
                    .take(lanes)
                    .map(|lane| lane.tokens)
                    .sum::<usize>()
                    .min(spec_cohort_target_tokens(key, lanes));
                (lanes, tokens)
            };
            (spec_context_bin(step), (lanes, tokens))
        } else {
            (0, (0, 0))
        };
        self.observe_key_with_prefill(key, timing, Some(prefill), spec_bin, spec_occupancy);
    }

    fn observe_key_with_prefill(
        &mut self,
        key: Key,
        timing: ExecutionTiming,
        prefill: Option<(usize, u64)>,
        spec_bin: usize,
        spec_occupancy: (usize, usize),
    ) {
        let raw_sample = timing.gpu_ns.into_iter().flatten().max().filter(|n| *n > 0);
        let Some(raw_sample) = raw_sample else {
            return;
        };
        let sample = raw_sample.saturating_sub(timing.readiness.map_or(0, |intervals| intervals.wait_ns()));
        if sample == 0 {
            return;
        }
        let (active_lanes, active_tokens) = spec_occupancy;
        if key.kind == GraphKind::Speculative && active_lanes == 0 {
            return;
        }
        if let Some(&index) = self.index.get(&key) {
            let borrowed_theta2 = self.borrowed_context_slope_for_baseline(key);
            let prev_batch = if key.kind == GraphKind::Speculative {
                self.prev_speculative_batch(key.batch)
            } else {
                0
            };
            let full_cohort_target_tokens = if key.kind == GraphKind::Speculative {
                spec_cohort_target_tokens(key, key.batch)
            } else {
                0
            };
            let cohort_target_tokens = if key.kind == GraphKind::Speculative {
                spec_cohort_target_tokens(key, active_lanes)
            } else {
                0
            };
            let in_batch_domain = key.kind == GraphKind::Speculative && active_lanes > prev_batch;
            let mut skipped = false;
            let (was_measured, is_measured, observed_deep_spec, spec_confirmed, updated_retained) = {
                let estimate = &mut self.entries[index].1;
                let was_measured = estimate.is_measured(key.kind);
                let fresh = if key.kind == GraphKind::Speculative {
                    estimate.spec_bin_fresh(spec_bin.min(1), self.now_ns, self.ttl_ns)
                } else {
                    estimate.fresh(self.now_ns, self.ttl_ns)
                };
                let mut observed_deep_spec = false;
                let mut spec_confirmed: Option<(usize, u64, usize, usize)> = None;
                let updated_retained;
                if let Some(model) = estimate.prefill.as_mut() {
                    let (work, start_position) = prefill.unwrap_or((key.tokens, 0));
                    if let Some(nanos) = model.observe(
                        sample,
                        work,
                        start_position,
                        self.now_ns,
                        self.ttl_ns,
                        borrowed_theta2,
                    ) {
                        estimate.nanos = nanos;
                        estimate.state = ObservationState::Confirmed;
                        updated_retained = true;
                        if work > 0 || !model.has_positive_strata() {
                            estimate.observed_at_ns = self.now_ns;
                            estimate.seeded = false;
                        } else {
                            // A decode-only Mixed step ages `zero_fill` independently without
                            // wiping or falsely freshening positive-fill strata; advance
                            // `last_attempt_ns` to avoid refresh-queue priority inversion.
                            estimate.last_attempt_ns = self.now_ns;
                        }
                    } else {
                        updated_retained = false;
                        estimate.last_attempt_ns = self.now_ns;
                    }
                    (
                        was_measured,
                        estimate.is_measured(key.kind),
                        observed_deep_spec,
                        spec_confirmed,
                        updated_retained,
                    )
                } else if key.kind == GraphKind::Speculative {
                    let bin = spec_bin.min(1);
                    let bin_fresh = fresh;
                    let (bin_state, bin_prev, prev_in_domain, prev_seeded, prev_lanes, prev_tokens, prev_observed_at) = {
                        let s = &estimate.spec_bins[bin];
                        (
                            s.state,
                            s.nanos,
                            s.in_domain,
                            s.seeded,
                            s.lanes,
                            s.tokens,
                            s.observed_at_ns,
                        )
                    };
                    let has_authoritative_prev = bin_prev > 0 && (prev_in_domain || prev_seeded);
                    // Reject out-of-domain executions (active lanes fit in a strictly smaller
                    // prepared batch) once an in-domain or restored full-batch estimate exists,
                    // and reject per-lane token-underfilled tails (below the active cohort's
                    // effective-width capacity `cohort_target_tokens`) pulling down a fuller-token
                    // estimate or restored prior. Cold unmeasured (`bin_prev == 0`) out-of-domain
                    // executions still record with `in_domain = false` so a cold catalog cannot
                    // loop on repeated discovery probes, while remaining blocked from clamping
                    // siblings, persisting to disk, or impeding a subsequent in-domain upgrade.
                    let token_underfilled_lower = in_batch_domain
                        && active_tokens < cohort_target_tokens
                        && bin_prev > 0
                        && sample < bin_prev
                        && (prev_tokens > active_tokens || prev_seeded);
                    if (!in_batch_domain && has_authoritative_prev) || token_underfilled_lower {
                        skipped = true;
                        (was_measured, was_measured, false, None, false)
                    } else {
                        let within_ttl = self.now_ns.saturating_sub(prev_observed_at) < self.ttl_ns;
                        let occupancy_upgrade = in_batch_domain
                            && bin_prev > 0
                            && !prev_seeded
                            && (!prev_in_domain
                                || (prev_tokens < full_cohort_target_tokens
                                    && spec_is_occupancy_upgrade_ratio(prev_tokens, active_tokens))
                                || spec_is_occupancy_upgrade_ratio(prev_lanes, active_lanes));
                        let spec_sample = SpecSample {
                            nanos: sample,
                            lanes: active_lanes,
                            tokens: active_tokens,
                        };
                        let slot = &mut estimate.spec_bins[bin];
                        let (est, became_fresh, next_state) = if occupancy_upgrade {
                            // Material lane/token growth or out-of-domain -> in-domain upgrade
                            // resets the rolling window and bypasses the post-TTL MAD hold.
                            (
                                slot.replays.reset_with(spec_sample),
                                true,
                                ObservationState::SingleSample,
                            )
                        } else if bin_state == ObservationState::StaleSingleSample
                            && !prev_seeded
                            && within_ttl
                        {
                            (
                                slot.replays.reset_with(spec_sample),
                                true,
                                ObservationState::Confirmed,
                            )
                        } else if bin_state == ObservationState::SingleSample
                            && bin_fresh
                            && u128::from(sample) * 4 < u128::from(bin_prev) * 3
                        {
                            // Discard an unconfirmed cold-start first replay when the follow-up replay
                            // is substantially faster so the spike does not bias the two-sample mean.
                            (
                                slot.replays.reset_with(spec_sample),
                                true,
                                ObservationState::Confirmed,
                            )
                        } else if prev_seeded
                            && let Some(first) = slot.replays.pending
                            && first.nanos < bin_prev
                            && u128::from(sample) * 4 < u128::from(first.nanos) * 3
                        {
                            // Discard a cold-start first replay on a restored prior only when
                            // both live replays are strictly faster than the restored prior.
                            (
                                slot.replays.reset_with(spec_sample),
                                true,
                                ObservationState::Confirmed,
                            )
                        } else {
                            let (est, became_fresh) = slot.replays.observe(spec_sample, bin_fresh);
                            let next_state = if !became_fresh {
                                bin_state
                            } else if slot.replays.ring.len < 2 {
                                ObservationState::SingleSample
                            } else {
                                ObservationState::Confirmed
                            };
                            (est, became_fresh, next_state)
                        };
                        slot.nanos = est.nanos;
                        slot.state = next_state;
                        updated_retained = became_fresh;
                        if became_fresh {
                            slot.lanes = est.lanes;
                            slot.tokens = est.tokens;
                            slot.in_domain = in_batch_domain;
                            if spec_is_full_for_persistence_with_prev(
                                key,
                                prev_batch,
                                est.lanes,
                                est.tokens,
                            ) {
                                slot.last_full_nanos = est.nanos;
                            }
                            slot.observed_at_ns = self.now_ns;
                            slot.seeded = false;
                        } else {
                            estimate.last_attempt_ns = self.now_ns;
                        }
                        if became_fresh && slot.state == ObservationState::Confirmed && slot.in_domain {
                            spec_confirmed = Some((bin, slot.nanos, slot.lanes, slot.tokens));
                        }
                        estimate.last_spec_bin = bin;
                        if bin == 0 {
                            estimate.nanos = estimate.spec_bins[0].nanos;
                            estimate.state = estimate.spec_bins[0].state;
                            if became_fresh {
                                estimate.observed_at_ns = self.now_ns;
                                estimate.seeded = false;
                            }
                        } else {
                            observed_deep_spec = true;
                        }
                        (
                            was_measured,
                            estimate.is_measured(key.kind),
                            observed_deep_spec,
                            spec_confirmed,
                            updated_retained,
                        )
                    }
                } else {
                    let (nanos, became_fresh) = estimate.replays.observe(sample, fresh);
                    estimate.nanos = nanos;
                    updated_retained = became_fresh;
                    if became_fresh {
                        estimate.state = ObservationState::Confirmed;
                        estimate.observed_at_ns = self.now_ns;
                        estimate.seeded = false;
                    } else {
                        estimate.last_attempt_ns = self.now_ns;
                    }
                    (
                        was_measured,
                        estimate.is_measured(key.kind),
                        observed_deep_spec,
                        spec_confirmed,
                        updated_retained,
                    )
                }
            };
            if skipped {
                return;
            }
            if observed_deep_spec {
                self.has_deep_spec_costs = true;
            }
            if updated_retained {
                self.revision = self.revision.wrapping_add(1);
            }
            self.update_measured_counts(key, was_measured, is_measured);
            if is_measured {
                self.reset_cold_seed_for(key);
            }
            if let Some((bin, warm_nanos, warm_lanes, warm_tokens)) = spec_confirmed {
                self.mark_cold_siblings_stale(key, warm_nanos, bin, warm_lanes, warm_tokens);
            }
            if updated_retained {
                self.refresh_packed_durations();
                if (key.kind.is_prefill() && key.batch == 1) || key.kind == GraphKind::Mixed {
                    self.refresh_prefill_context_slopes();
                    self.debias_last_measured_full_nanos(index, key);
                }
            }
        }
    }

    /// Marks dominated single-sample speculative siblings (`tokens <= warm.tokens &&
    /// packed <= warm.packed && drafts <= warm.drafts`) stale when slower than a confirmed
    /// sibling, and invalidates confirmed strictly narrower siblings that are >5% slower
    /// (`*20 > *21`) than a confirmed wider sibling in the same batch and context bin with
    /// immediate upper-bound clamping. Only in-domain executions whose occupancy dominates
    /// the narrower sibling's observed occupancy (or near-full executions when clamping a
    /// seeded/unmeasured multi-batch prior) may clamp narrower siblings.
    /// Strictly wider siblings are never marked anomalous for being slower than narrower ones.
    fn mark_cold_siblings_stale(
        &mut self,
        warm_key: Key,
        warm_nanos: u64,
        bin: usize,
        warm_lanes: usize,
        warm_tokens: usize,
    ) {
        let prev_batch = self.prev_speculative_batch(warm_key.batch);
        if warm_lanes <= prev_batch {
            return;
        }
        let Ok(batch_pos) = self
            .spec_entries_by_batch
            .binary_search_by_key(&warm_key.batch, |(batch, _)| *batch)
        else {
            return;
        };
        let now_ns = self.now_ns;
        let ttl_ns = self.ttl_ns;
        let warm_full_for_persistence =
            spec_is_full_for_persistence_with_prev(warm_key, prev_batch, warm_lanes, warm_tokens);
        let warm_target = spec_target_tokens(warm_key);
        let mut touched_deep = false;
        for &idx in &self.spec_entries_by_batch[batch_pos].1 {
            let (other_key, other) = &mut self.entries[idx];
            if *other_key == warm_key {
                continue;
            }
            let other_target = spec_target_tokens(*other_key);
            let dominated_work = other_key.tokens <= warm_key.tokens
                && other_key.packed <= warm_key.packed
                && other_key.drafts <= warm_key.drafts
                && other_target <= warm_target;
            let strictly_narrower = dominated_work
                && (other_key.tokens < warm_key.tokens
                    || other_key.packed < warm_key.packed
                    || other_key.drafts < warm_key.drafts
                    || other_target < warm_target);
            let other_lanes = other.spec_bins[bin].lanes;
            let other_tokens = other.spec_bins[bin].tokens;
            let occupancy_dominates = if other_lanes > 0 {
                warm_lanes >= other_lanes && warm_tokens >= other_tokens
            } else {
                warm_full_for_persistence
            };
            if !occupancy_dominates {
                continue;
            }
            if !other.spec_bin_fresh(bin, now_ns, ttl_ns) {
                if strictly_narrower && other.spec_nanos_for_bin(bin) > warm_nanos {
                    let slot = &mut other.spec_bins[bin];
                    let live_stale_recheck = slot.state == ObservationState::StaleSingleSample
                        && !slot.seeded
                        && now_ns.saturating_sub(slot.observed_at_ns) < ttl_ns;
                    slot.nanos = warm_nanos;
                    if warm_full_for_persistence
                        && ((!live_stale_recheck && slot.last_full_nanos == 0)
                            || slot.last_full_nanos > warm_nanos)
                    {
                        slot.last_full_nanos = warm_nanos;
                    }
                    if !live_stale_recheck {
                        if warm_full_for_persistence {
                            if slot.replays.ring.len >= MIN_CONFIRMED_SAMPLES && warm_nanos > 0 {
                                slot.replays.seed_prior(warm_nanos);
                            } else {
                                slot.replays.reset();
                            }
                            slot.lanes = 0;
                            slot.tokens = 0;
                            slot.seeded = true;
                        } else {
                            slot.replays.reset();
                            let clamped_lanes = warm_lanes.min(other_key.batch);
                            slot.lanes = clamped_lanes;
                            slot.tokens =
                                warm_tokens.min(spec_cohort_target_tokens(*other_key, clamped_lanes));
                            slot.seeded = false;
                        }
                        slot.in_domain = true;
                        slot.state = ObservationState::Unmeasured;
                        slot.observed_at_ns = 0;
                    }
                    if bin == 0 {
                        other.nanos = warm_nanos;
                        if !live_stale_recheck {
                            other.seeded = warm_full_for_persistence;
                            other.state = ObservationState::Unmeasured;
                            other.observed_at_ns = 0;
                        }
                    } else {
                        touched_deep = true;
                    }
                }
                continue;
            }
            let slot = &mut other.spec_bins[bin];
            let other_nanos = slot.nanos;
            let anomalous = match slot.state {
                ObservationState::SingleSample => dominated_work && other_nanos > warm_nanos,
                ObservationState::Confirmed if strictly_narrower => {
                    u128::from(other_nanos) * 20 > u128::from(warm_nanos) * 21
                }
                _ => false,
            };
            if anomalous {
                slot.replays.reset();
                slot.state = ObservationState::StaleSingleSample;
                if strictly_narrower && other_nanos > warm_nanos {
                    slot.nanos = warm_nanos;
                    if warm_full_for_persistence && slot.last_full_nanos > warm_nanos {
                        slot.last_full_nanos = warm_nanos;
                    }
                }
                if bin == 0 {
                    other.state = other.spec_bins[0].state;
                    other.nanos = other.spec_bins[0].nanos;
                }
            }
        }
        if touched_deep {
            self.has_deep_spec_costs = true;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{ActionCosts, ReplayTimes, ScheduledStep};
    use crate::execution::{GraphDescriptor, GraphKind, SamplingMode};

    #[test]
    fn restored_costs_are_known_but_not_fresh() {
        let graphs = super::super::tests::duration_graphs(1);
        let mut source = ActionCosts::prepared(&graphs, 8).unwrap();
        let key = source.entries[0].0;
        source.entries[0].1.nanos = 12_000_000;
        let records = source.retained_durations();
        let mut destination = ActionCosts::prepared(&graphs, 8).unwrap();
        assert_eq!(destination.restore_durations(&records).unwrap(), 1);
        assert_eq!(destination.duration_key(key), Some(12_000_000));
        assert_eq!(destination.observation(key), Some((12_000_000, None, false)));
        assert!(!destination.is_fresh(key));
        assert!(destination.stale_keys().any(|candidate| candidate == key));
        assert_eq!(destination.retained_durations(), records);
        assert!(destination.restore_durations(&records).is_err());
    }

    #[test]
    fn mismatched_or_invalid_records_do_not_modify_costs() {
        let graphs = super::super::tests::duration_graphs(1);
        let mut destination = ActionCosts::prepared(&graphs, 8).unwrap();
        let original = destination.retained_durations();
        let mut records = original.clone();
        records[0].nanos = 123;
        records[1].key.push_str("-wrong");
        assert!(destination.restore_durations(&records).is_err());
        assert_eq!(destination.retained_durations(), original);
        let mut records = original.clone();
        records[0].nanos = u64::MAX;
        assert!(destination.restore_durations(&records).is_err());
        assert_eq!(destination.retained_durations(), original);
    }

    #[test]
    fn persistence_separates_spec_bins_and_preserves_prefill_context_slope() {
        let spec_graph = |name: &str, drafts, width| GraphDescriptor {
            name: name.into(),
            kind: GraphKind::Speculative,
            sampling_mode: SamplingMode::General,
            confidence_width: drafts,
            draft_tokens: drafts,
            handle: 1,
            batch_capacity: 4,
            token_capacity: width,
            packed_token_capacity: 4 * width,
            prefill_capacity: 0,
            estimated_duration_ns: 0,
            input_bindings: vec![],
            tuned_bindings: vec![],
            output_bindings: Vec::new(),
            grammar_delivery: false,
        };
        let prefill_graph = |name: &str, tokens| GraphDescriptor {
            name: name.into(),
            kind: GraphKind::Prefill,
            sampling_mode: SamplingMode::General,
            confidence_width: 0,
            draft_tokens: 0,
            handle: 1,
            batch_capacity: 1,
            token_capacity: tokens,
            packed_token_capacity: 0,
            prefill_capacity: 0,
            estimated_duration_ns: 0,
            input_bindings: vec![],
            tuned_bindings: vec![],
            output_bindings: Vec::new(),
            grammar_delivery: false,
        };
        let graphs = vec![
            spec_graph("s_w2", 1, 2),
            spec_graph("s_w4", 3, 4),
            prefill_graph("p1024", 1024),
            prefill_graph("p4096", 4096),
        ];
        let mut src = ActionCosts::prepared(&graphs, 8).unwrap();
        src.advance_to(1_000, 30_000_000_000);

        let make_spec_step = |drafts, width, pos| ScheduledStep {
            draft_tokens: drafts,
            kind: GraphKind::Speculative,
            batch_capacity: 4,
            token_capacity: width,
            packed_token_capacity: 4 * width,
            mixed: None,
            lanes: (0..4)
                .map(|slot| super::super::ScheduledLane {
                    request: super::super::RequestHandle { slot, generation: 1 },
                    start_position: pos,
                    tokens: width,
                })
                .collect(),
            requires_feedback: false,
        };
        let make_prefill_step = |cap, pos| ScheduledStep {
            draft_tokens: 0,
            kind: GraphKind::Prefill,
            batch_capacity: 1,
            token_capacity: cap,
            packed_token_capacity: 0,
            mixed: None,
            lanes: vec![super::super::ScheduledLane {
                request: super::super::RequestHandle { slot: 0, generation: 1 },
                start_position: pos,
                tokens: cap,
            }],
            requires_feedback: false,
        };
        let timing = |ns| crate::execution::ExecutionTiming {
            gpu_ns: [Some(ns), None, None, None, None, None, None, None, None, None, None, None, None, None, None, None],
            wall_ns: ns,
            ..Default::default()
        };

        // s_w2 observed in BOTH shallow (10ms) and deep (25ms) bins.
        src.observe(&make_spec_step(1, 2, 1024), timing(10_000_000));
        src.observe(&make_spec_step(1, 2, 1024), timing(10_000_000));
        src.observe(&make_spec_step(1, 2, 80_000), timing(25_000_000));
        src.observe(&make_spec_step(1, 2, 80_000), timing(25_000_000));

        // s_w4 observed ONLY in deep bin (40ms): shallow must remain unmeasured (0) both in-process and after restart!
        src.observe(&make_spec_step(3, 4, 80_000), timing(40_000_000));
        src.observe(&make_spec_step(3, 4, 80_000), timing(40_000_000));
        assert_eq!(src.speculative_duration_for_bin(0, 4, 4), Some(0));
        assert_eq!(src.speculative_duration_for_bin(1, 4, 4), Some(40_000_000));

        // p4096 observed at shallow (0) and deep (65536) context to establish context slope.
        src.observe(&make_prefill_step(4096, 0), timing(50_000_000));
        src.observe(&make_prefill_step(4096, 65_536), timing(90_000_000));
        // p1024 observed only at shallow context (15ms); should borrow p4096's slope after restart.
        src.observe(&make_prefill_step(1024, 0), timing(15_000_000));

        let saved = src.retained_durations();
        let mut dst = ActionCosts::prepared(&graphs, 8).unwrap();
        assert_eq!(dst.restore_durations(&saved).unwrap(), 4);

        // s_w2 retains both shallow (10ms) and deep (25ms) priors independently.
        assert_eq!(dst.speculative_duration_for_bin(0, 4, 2), Some(10_000_000));
        assert_eq!(dst.speculative_duration_for_bin(1, 4, 2), Some(25_000_000));
        // s_w4 keeps deep (40ms) prior without contaminating shallow (must stay 0 / unmeasured).
        assert_eq!(dst.speculative_duration_for_bin(0, 4, 4), Some(0));
        assert_eq!(dst.speculative_duration_for_bin(1, 4, 4), Some(40_000_000));
        // p4096 preserves its context slope across restart, and p1024 borrows it immediately
        // AND still borrows it after server uptime exceeds the 30s TTL.
        dst.advance_to(31_000_000_000, 30_000_000_000);
        let p4096_shallow = dst.prefill_duration(GraphKind::Prefill, 4096, 4096, 0).unwrap();
        let p4096_deep = dst.prefill_duration(GraphKind::Prefill, 4096, 4096, 65_536).unwrap();
        assert!((p4096_shallow as i64 - 50_000_000).abs() < 2_000_000, "{p4096_shallow}");
        assert!((p4096_deep as i64 - 90_000_000).abs() < 2_000_000, "{p4096_deep}");
        let p1024_shallow = dst.prefill_duration(GraphKind::Prefill, 1024, 1024, 0).unwrap();
        let p1024_deep = dst.prefill_duration(GraphKind::Prefill, 1024, 1024, 65_536).unwrap();
        assert!(p1024_deep > p1024_shallow + 5_000_000, "p1024 must borrow restored slope past 30s TTL: {p1024_shallow} -> {p1024_deep}");
        assert_eq!(dst.retained_durations(), saved);
    }

    #[test]
    fn deep_only_speculative_and_seeded_shallow_clamp_keep_bins_consistent() {
        let make = |name: &str, drafts, width| GraphDescriptor {
            name: name.into(),
            kind: GraphKind::Speculative,
            sampling_mode: SamplingMode::General,
            confidence_width: drafts,
            draft_tokens: drafts,
            handle: 1,
            batch_capacity: 8,
            token_capacity: width,
            packed_token_capacity: 8 * width,
            prefill_capacity: 0,
            estimated_duration_ns: 0,
            input_bindings: vec![],
            tuned_bindings: vec![],
            output_bindings: Vec::new(),
            grammar_delivery: false,
        };
        let graphs = vec![make("w2", 1, 2), make("w4", 3, 4)];
        let step = |drafts, width, pos| ScheduledStep {
            draft_tokens: drafts,
            kind: GraphKind::Speculative,
            batch_capacity: 8,
            token_capacity: width,
            packed_token_capacity: 8 * width,
            mixed: None,
            lanes: (0..8)
                .map(|slot| super::super::ScheduledLane {
                    request: super::super::RequestHandle { slot, generation: 1 },
                    start_position: pos,
                    tokens: width,
                })
                .collect(),
            requires_feedback: false,
        };
        let timing = |ns| crate::execution::ExecutionTiming {
            gpu_ns: [Some(ns), None, None, None, None, None, None, None, None, None, None, None, None, None, None, None],
            wall_ns: ns,
            ..Default::default()
        };

        // 1. Deep-only observation counts as a measured decode without contaminating shallow bin 0.
        let mut deep_only = ActionCosts::prepared(&graphs, 8).unwrap();
        deep_only.advance_to(1_000, 30_000_000_000);
        let w4_deep = step(3, 4, 80_000);
        let w4_key = super::Key::from_step(&w4_deep);
        deep_only.observe(&w4_deep, timing(30_000_000));
        assert!(deep_only.has_measured_decode());
        assert_eq!(deep_only.duration_for_spec_bin(w4_key, 0), Some(0));
        assert_eq!(deep_only.duration_for_spec_bin(w4_key, 1), Some(30_000_000));
        assert_eq!(deep_only.packed_round_duration_for_bin(0, 8, 4), Some(0));
        assert_eq!(deep_only.packed_round_duration_for_bin(1, 8, 4), Some(30_000_000));

        // 2. Confirming a faster wider shape in bin 0 clamps a slower seeded narrower sibling's spec_bin_nanos[0].
        let mut src = ActionCosts::prepared(&graphs, 8).unwrap();
        src.advance_to(1_000, 30_000_000_000);
        src.observe(&step(1, 2, 1024), timing(20_000_000));
        src.observe(&step(3, 4, 1024), timing(22_000_000));
        let saved = src.retained_durations();
        let mut dst = ActionCosts::prepared(&graphs, 8).unwrap();
        dst.restore_durations(&saved).unwrap();
        dst.advance_to(1_000, 30_000_000_000);
        assert_eq!(dst.speculative_duration_for_bin(0, 8, 2), Some(20_000_000));
        // Confirm wider w4 at 12ms in shallow bin 0 -> must clamp seeded narrower w2 to 12ms!
        dst.observe(&step(3, 4, 1024), timing(12_000_000));
        dst.observe(&step(3, 4, 1024), timing(12_000_000));
        assert_eq!(
            dst.speculative_duration_for_bin(0, 8, 2),
            Some(12_000_000),
            "clamping a seeded shallow narrower sibling must update spec_bin_nanos[0]"
        );
        let clamped_saved = dst.retained_durations();
        let w2_record = clamped_saved.iter().find(|r| r.key == "Speculative:8:1:2:0:16").unwrap();
        assert_eq!(w2_record.nanos, 12_000_000);
    }

    #[test]
    fn mark_cold_siblings_stale_never_invalidates_strictly_wider_single_sample_shapes() {
        let make = |name: &str, drafts, width| GraphDescriptor {
            name: name.into(),
            kind: GraphKind::Speculative,
            sampling_mode: SamplingMode::General,
            confidence_width: drafts,
            draft_tokens: drafts,
            handle: 1,
            batch_capacity: 16,
            token_capacity: width,
            packed_token_capacity: 16 * width,
            prefill_capacity: 0,
            estimated_duration_ns: 0,
            input_bindings: vec![],
            tuned_bindings: vec![],
            output_bindings: Vec::new(),
            grammar_delivery: false,
        };
        let graphs = vec![make("w2", 1, 2), make("w6", 5, 6)];
        let mut costs = ActionCosts::prepared(&graphs, 8).unwrap();
        costs.advance_to(1_000, 30_000_000_000);
        let step = |drafts, width| ScheduledStep {
            draft_tokens: drafts,
            kind: GraphKind::Speculative,
            batch_capacity: 16,
            token_capacity: width,
            packed_token_capacity: 16 * width,
            mixed: None,
            lanes: (0..16)
                .map(|slot| super::super::ScheduledLane {
                    request: super::super::RequestHandle { slot, generation: 1 },
                    start_position: 1024,
                    tokens: width,
                })
                .collect(),
            requires_feedback: false,
        };
        let timing = |ns| crate::execution::ExecutionTiming {
            gpu_ns: [Some(ns), None, None, None, None, None, None, None, None, None, None, None, None, None, None, None],
            wall_ns: ns,
            ..Default::default()
        };
        // Observe strictly wider (w6) once at 20ms (> 1.25x narrower w2's 10ms).
        let w6 = step(5, 6);
        let w2 = step(1, 2);
        costs.observe(&w6, timing(20_000_000));
        assert!(costs.is_fresh_for_spec_bin(super::Key::from_step(&w6), 0));
        // Confirm narrower (w2) at 10ms: must NOT mark strictly wider w6 stale!
        costs.observe(&w2, timing(10_000_000));
        costs.observe(&w2, timing(10_000_000));
        assert!(
            costs.is_fresh_for_spec_bin(super::Key::from_step(&w6), 0),
            "confirming a faster narrower sibling must never invalidate a strictly wider SingleSample sibling"
        );
    }

    #[test]
    fn isolated_slow_replay_does_not_displace_the_steady_cost() {
        let mut replays = ReplayTimes::default();
        for _ in 0..9 {
            assert_eq!(replays.observe(8_000_000, true), (8_000_000, true));
        }
        assert_eq!(replays.observe(16_000_000, true), (8_000_000, true));
        for _ in 0..9 {
            assert_eq!(replays.observe(8_000_000, true), (8_000_000, true));
        }
    }

    #[test]
    fn sustained_cost_changes_replace_the_window_and_staleness_confirms_shifts_in_two_samples() {
        let mut replays = ReplayTimes::default();
        for _ in 0..9 {
            replays.observe(8, true);
        }
        // Up to 2 high outliers are trimmed completely (2-outlier breakdown per side);
        // sustained shifts then transition smoothly across samples 3..=7 to the new level.
        for _ in 0..2 {
            assert_eq!(replays.observe(16, true), (8, true));
        }
        for expected in [10, 11, 13, 14, 16] {
            assert_eq!(replays.observe(16, true), (expected, true));
        }
        // After TTL expiry, an out-of-band sample holds the retained estimate until a follow-up
        // replay resolves [anchor, first, second] or restores the prior ring.
        assert_eq!(replays.observe(32, false), (16, false));
        // An isolated spike followed by a normal sample resolves back to 16 and refreshes.
        assert_eq!(replays.observe(16, false), (16, true));
        // A sustained post-TTL shift (two consecutive 32s) adopts 32 cleanly in two samples.
        assert_eq!(replays.observe(32, false), (16, false));
        assert_eq!(replays.observe(32, false), (32, true));
    }

    #[test]
    fn even_sample_median_does_not_overflow() {
        let mut replays = ReplayTimes::default();
        assert_eq!(replays.observe(u64::MAX, true), (u64::MAX, true));
        assert_eq!(replays.observe(u64::MAX - 1, true), (u64::MAX, true));
    }

    #[test]
    fn unmeasured_packed_sibling_does_not_zero_measured_round_duration() {
        let make = |name: &str, drafts, width, packed| GraphDescriptor { grammar_delivery: false, output_bindings: vec![],
            name: name.into(),
            kind: GraphKind::Speculative,
            sampling_mode: SamplingMode::General,
            confidence_width: drafts,
            draft_tokens: drafts,
            handle: 1,
            batch_capacity: 16,
            token_capacity: width,
            packed_token_capacity: packed,
            prefill_capacity: 0,
            estimated_duration_ns: 0,
            input_bindings: vec![],
            tuned_bindings: vec![],
        };
        let step_for = |drafts, width, packed| ScheduledStep {
            draft_tokens: drafts,
            kind: GraphKind::Speculative,
            batch_capacity: 16,
            token_capacity: width,
            packed_token_capacity: packed,
            mixed: None,
            lanes: vec![],
            requires_feedback: false,
        };
        let graphs = vec![
            make("b16w4p64", 3, 4, 64),
            make("b16w6p39", 5, 6, 39),
        ];
        let mut costs = ActionCosts::prepared(&graphs, 8).unwrap();
        assert_eq!(costs.packed_round_duration(16, 4), Some(0));
        // Measured first entry must not be zeroed by trailing unmeasured sibling.
        costs.set_measured(&step_for(3, 4, 64), 24_000_000);
        assert_eq!(costs.packed_round_duration(16, 4), Some(24_000_000));
        assert_eq!(costs.packed_round_duration(16, 6), Some(0));
        // Measuring a faster second sibling replaces the positive minimum.
        costs.set_measured(&step_for(5, 6, 39), 18_000_000);
        assert_eq!(costs.packed_round_duration(16, 4), Some(18_000_000));
        assert_eq!(costs.packed_round_duration(16, 6), Some(18_000_000));

        // Reverse order: unmeasured first entry must not block a measured sibling.
        let mut reversed = ActionCosts::prepared(&graphs, 8).unwrap();
        reversed.set_measured(&step_for(5, 6, 39), 18_000_000);
        assert_eq!(reversed.packed_round_duration(16, 4), Some(18_000_000));
        assert_eq!(reversed.packed_round_duration(16, 6), Some(18_000_000));
    }

    fn snapshot_fixture(batches: &[usize]) -> ActionCosts {
        let graphs: Vec<_> = batches
            .iter()
            .map(|&batch| GraphDescriptor { grammar_delivery: false, output_bindings: vec![],
                name: format!("snapshot-b{batch}"),
                kind: GraphKind::Snapshot,
                sampling_mode: SamplingMode::General,
                confidence_width: 0,
                draft_tokens: 0,
                handle: 1,
                batch_capacity: batch,
                token_capacity: 1,
                packed_token_capacity: 0,
                prefill_capacity: 0,
                estimated_duration_ns: 0,
                input_bindings: vec![],
                tuned_bindings: vec![],
            })
            .collect();
        ActionCosts::prepared(&graphs, 1).unwrap()
    }

    fn snapshot_step(batch: usize) -> ScheduledStep {
        ScheduledStep {
            draft_tokens: 0,
            kind: GraphKind::Snapshot,
            batch_capacity: batch,
            token_capacity: 1,
            packed_token_capacity: 0,
            mixed: None,
            lanes: vec![],
            requires_feedback: false,
        }
    }

    #[test]
    fn measured_duration_uses_smallest_measured_batch_and_retains_after_ttl() {
        use crate::execution::ExecutionTiming;

        // Absent batch 1 falls back to batch 2.
        let mut b2_only = snapshot_fixture(&[2]);
        let step_b2 = snapshot_step(2);
        assert_eq!(b2_only.measured_duration(GraphKind::Snapshot, 1), None);
        b2_only.set_measured(&step_b2, 750_000);
        assert_eq!(
            b2_only.measured_duration(GraphKind::Snapshot, 1),
            Some(750_000)
        );

        // Multi-batch catalog falls back to a measured wider batch when batch 1 is
        // still unmeasured, prefers batch 1 once observed, retains after ttl expiry,
        // and resets its rolling window on the next observation after expiry.
        let mut costs = snapshot_fixture(&[1, 4]);
        let ttl = 30_000_000_000u64;
        costs.advance_to(0, ttl);
        assert_eq!(costs.measured_duration(GraphKind::Snapshot, 1), None);

        let step_b1 = snapshot_step(1);
        let step_b4 = snapshot_step(4);
        costs.set_measured(&step_b4, 900_000);
        assert_eq!(
            costs.measured_duration(GraphKind::Snapshot, 1),
            Some(900_000)
        );

        costs.set_measured(&step_b1, 400_000);
        assert_eq!(
            costs.measured_duration(GraphKind::Snapshot, 1),
            Some(400_000)
        );

        costs.advance_to(ttl, ttl);
        assert_eq!(
            costs.measured_duration(GraphKind::Snapshot, 1),
            Some(400_000)
        );

        let mut gpu_ns = [None; 16];
        gpu_ns[0] = Some(550_000);
        costs.observe(
            &step_b1,
            ExecutionTiming { gpu_ns, wall_ns: 550_000, queued: false, readiness: None, grammar_wait_ns: None },
        );
        assert_eq!(
            costs.measured_duration(GraphKind::Snapshot, 1),
            Some(550_000)
        );
    }

    #[test]
    fn prefill_cost_model_prevents_tail_poisoning_and_tracks_fill_and_context() {
        use crate::execution::ExecutionTiming;
        use crate::scheduler::{RequestHandle, ScheduledLane};

        let make_prefill = |name: &str, cap: usize| GraphDescriptor { grammar_delivery: false, output_bindings: vec![],
            name: name.into(),
            kind: GraphKind::Prefill,
            sampling_mode: SamplingMode::General,
            confidence_width: 0,
            draft_tokens: 0,
            handle: 1,
            batch_capacity: 1,
            token_capacity: cap,
            packed_token_capacity: 0,
            prefill_capacity: 0,
            estimated_duration_ns: 0,
            input_bindings: vec![],
            tuned_bindings: vec![],
        };
        let step_for = |cap: usize, tokens: usize, start_position: u64| ScheduledStep {
            draft_tokens: 0,
            kind: GraphKind::Prefill,
            batch_capacity: 1,
            token_capacity: cap,
            packed_token_capacity: 0,
            mixed: None,
            lanes: vec![ScheduledLane {
                request: RequestHandle { slot: 0, generation: 1 },
                start_position,
                tokens,
            }],
            requires_feedback: true,
        };
        let timing = |ns: u64| {
            let mut gpu_ns = [None; 16];
            gpu_ns[0] = Some(ns);
            ExecutionTiming {
                gpu_ns,
                wall_ns: ns,
                queued: false,
                readiness: None,
                grammar_wait_ns: None,
            }
        };

        let graphs = vec![make_prefill("p3584", 3584), make_prefill("p4096", 4096)];
        let mut costs = ActionCosts::prepared(&graphs, 1).unwrap();
        let ttl = 30_000_000_000u64;
        costs.advance_to(1_000_000_000, ttl);

        // Kimi K3.1 #485 scenario: 3584 full chunk takes 7.81 s, 4096 full chunk takes 1.76 s.
        costs.observe(&step_for(3584, 3584, 0), timing(7_810_000_000));
        costs.observe(&step_for(4096, 4096, 0), timing(1_760_000_000));

        // 100 consecutive 128-token tails at 1.51 s must NOT evict or poison the full-chunk cost.
        for _ in 0..100 {
            costs.observe(&step_for(3584, 128, 0), timing(1_510_000_000));
        }
        let tail_3584 = costs.prefill_duration(GraphKind::Prefill, 3584, 128, 0).unwrap();
        let mid_3584 = costs.prefill_duration(GraphKind::Prefill, 3584, 1792, 0).unwrap();
        let full_3584 = costs.prefill_duration(GraphKind::Prefill, 3584, 3584, 0).unwrap();
        let full_4096 = costs.prefill_duration(GraphKind::Prefill, 4096, 4096, 0).unwrap();
        assert!((tail_3584 as i64 - 1_510_000_000).abs() < 50_000_000, "tail={tail_3584}");
        assert!((mid_3584 as i64 - 4_547_000_000).abs() < 100_000_000, "mid={mid_3584}");
        assert!((full_3584 as i64 - 7_810_000_000).abs() < 50_000_000, "full={full_3584}");
        assert!(full_4096 < full_3584 / 4, "4096 ({full_4096}) must beat 3584 ({full_3584})");

        // Post-TTL in-band tail on confirmed p3584 preserves its full-chunk stratum (7.81 s).
        costs.advance_to(1_000_000_000 + ttl + 1, ttl);
        costs.observe(&step_for(3584, 128, 0), timing(1_510_000_000));
        assert_eq!(costs.prefill_duration(GraphKind::Prefill, 3584, 128, 0), Some(1_510_000_000));
        let preserved_full_3584 = costs.prefill_duration(GraphKind::Prefill, 3584, 3584, 0).unwrap();
        assert!(
            (preserved_full_3584 as i64 - 7_810_000_000).abs() < 50_000_000,
            "in-band tail refresh must preserve full-chunk stratum: {preserved_full_3584}"
        );

        // Cold entry with ONLY a single 128-token tail at 1.51 s: bounded upward
        // extrapolation must prevent 3584 full-chunk from looking cheaper than 4096 at 1.76 s
        // without exploding to an uncapped 28x (42.28 s) lockout cost.
        let mut cold_tail = ActionCosts::prepared(&graphs, 1).unwrap();
        cold_tail.advance_to(1_000_000_000, ttl);
        cold_tail.observe(&step_for(3584, 128, 0), timing(1_510_000_000));
        assert_eq!(cold_tail.prefill_duration(GraphKind::Prefill, 3584, 128, 0), Some(1_510_000_000));
        let guarded_full_3584 = cold_tail.prefill_duration(GraphKind::Prefill, 3584, 3584, 0).unwrap();
        let expected_capped = 1_510_000_000 * 4;
        assert!(
            guarded_full_3584 >= expected_capped - 10_000_000
                && guarded_full_3584 <= expected_capped + 10_000_000,
            "single tail must be bounded at 4x upward extrapolation: guarded={guarded_full_3584}"
        );
        assert!(
            guarded_full_3584 > 1_760_000_000 * 3,
            "guarded 3584 ({guarded_full_3584}) must still not undercut 4096 at 1.76 s"
        );

        // Deep KV context scaling: 4096 full chunk at start=0 (100 ms) vs start=32768 (260 ms).
        costs.advance_to(1_000_000_000 + 2 * ttl + 2, ttl);
        costs.observe(&step_for(4096, 4096, 0), timing(100_000_000));
        costs.observe(&step_for(4096, 4096, 32768), timing(260_000_000));
        let shallow = costs.prefill_duration(GraphKind::Prefill, 4096, 4096, 0).unwrap();
        let mid_ctx = costs.prefill_duration(GraphKind::Prefill, 4096, 4096, 16384).unwrap();
        let deep = costs.prefill_duration(GraphKind::Prefill, 4096, 4096, 32768).unwrap();
        assert!((shallow as i64 - 100_000_000).abs() < 2_000_000, "shallow={shallow}");
        assert!((mid_ctx as i64 - 180_000_000).abs() < 2_000_000, "mid_ctx={mid_ctx}");
        assert!((deep as i64 - 260_000_000).abs() < 2_000_000, "deep={deep}");

        // Flat unmasked graph: partial and full chunks have identical runtime -> constant predictor.
        costs.advance_to(1_000_000_000 + 3 * ttl + 3, ttl);
        costs.observe(&step_for(4096, 4096, 0), timing(50_000_000));
        costs.observe(&step_for(4096, 128, 0), timing(50_000_000));
        let pred = costs.prefill_predictor(GraphKind::Prefill, 4096).unwrap();
        assert!(pred.is_constant());
        assert_eq!(pred.constant_ns(), Some(50_000_000));
    }

    #[test]
    fn smaller_prefill_borrows_larger_peer_context_slope_to_prevent_run1_ladder_drift() {
        use crate::execution::ExecutionTiming;
        use crate::scheduler::{RequestHandle, ScheduledLane};

        let make_prefill = |name: &str, cap: usize| GraphDescriptor { grammar_delivery: false, output_bindings: vec![],
            name: name.into(),
            kind: GraphKind::Prefill,
            sampling_mode: SamplingMode::General,
            confidence_width: 0,
            draft_tokens: 0,
            handle: 1,
            batch_capacity: 1,
            token_capacity: cap,
            packed_token_capacity: 0,
            prefill_capacity: 0,
            estimated_duration_ns: 0,
            input_bindings: vec![],
            tuned_bindings: vec![],
        };
        let step_for = |cap: usize, tokens: usize, start_position: u64| ScheduledStep {
            draft_tokens: 0,
            kind: GraphKind::Prefill,
            batch_capacity: 1,
            token_capacity: cap,
            packed_token_capacity: 0,
            mixed: None,
            lanes: vec![ScheduledLane {
                request: RequestHandle { slot: 0, generation: 1 },
                start_position,
                tokens,
            }],
            requires_feedback: true,
        };
        let timing = |ns: u64| {
            let mut gpu_ns = [None; 16];
            gpu_ns[0] = Some(ns);
            ExecutionTiming {
                gpu_ns,
                wall_ns: ns,
                queued: false,
                readiness: None,
                grammar_wait_ns: None,
            }
        };

        let graphs = vec![
            make_prefill("p4096", 4096),
            make_prefill("p7168", 7168),
            make_prefill("p8192", 8192),
        ];
        let mut costs = ActionCosts::prepared(&graphs, 1).unwrap();
        let ttl = 30_000_000_000u64;
        costs.advance_to(1_000_000_000, ttl);

        // At start_position = 0, larger capacities are cheaper per token (24.4 vs 25.1 vs 26.9 ns/tok).
        costs.observe(&step_for(4096, 4096, 0), timing(110_000_000));
        costs.observe(&step_for(7168, 7168, 0), timing(180_000_000));
        costs.observe(&step_for(8192, 8192, 0), timing(200_000_000));

        // On Run 1 at 64k context, 8192 slows down by +80 ms (10 ms per 8k history).
        // 4096 and 7168 have never run at deep context yet.
        costs.observe(&step_for(8192, 8192, 65_536), timing(280_000_000));

        // At start_position = 0, borrowing must leave shallow costs untouched.
        assert_eq!(costs.prefill_duration(GraphKind::Prefill, 4096, 4096, 0), Some(110_000_000));
        assert_eq!(costs.prefill_duration(GraphKind::Prefill, 7168, 7168, 0), Some(180_000_000));

        // At start_position = 98304, 4096 and 7168 borrow 8192's per-token KV slope, so
        // 8192 stays strictly cheaper per token (no Run-1 ladder drift onto stale 0k smaller shapes).
        let ns_8192 = costs.prefill_duration(GraphKind::Prefill, 8192, 8192, 98_304).unwrap();
        let ns_7168 = costs.prefill_duration(GraphKind::Prefill, 7168, 7168, 98_304).unwrap();
        let ns_4096 = costs.prefill_duration(GraphKind::Prefill, 4096, 4096, 98_304).unwrap();
        assert!(
            u128::from(ns_8192) * 7168 < u128::from(ns_7168) * 8192,
            "8192 ({ns_8192}) must beat 7168 ({ns_7168}) per token at 96k"
        );
        assert!(
            u128::from(ns_8192) * 4096 < u128::from(ns_4096) * 8192,
            "8192 ({ns_8192}) must beat 4096 ({ns_4096}) per token at 96k"
        );

        // Once 4096 observes its own deep-context runtime, it uses its own fit rather than borrowing.
        costs.observe(&step_for(4096, 4096, 65_536), timing(120_000_000));
        let own_4096 = costs.prefill_duration(GraphKind::Prefill, 4096, 4096, 65_536).unwrap();
        assert!((own_4096 as i64 - 120_000_000).abs() < 2_000_000, "own_4096={own_4096}");
    }

    fn make_test_graph(name: &str, kind: GraphKind, batch: usize, cap: usize) -> GraphDescriptor {
        GraphDescriptor { output_bindings: vec![],
            grammar_delivery: false,
            name: name.into(),
            kind,
            sampling_mode: SamplingMode::General,
            confidence_width: 0,
            draft_tokens: 0,
            handle: 1,
            batch_capacity: batch,
            token_capacity: cap,
            packed_token_capacity: 0,
            prefill_capacity: 0,
            estimated_duration_ns: 0,
            input_bindings: vec![],
            tuned_bindings: vec![],
        }
    }

    fn make_test_step(kind: GraphKind, batch: usize, cap: usize, tokens: usize) -> ScheduledStep {
        use crate::scheduler::{RequestHandle, ScheduledLane};

        ScheduledStep {
            draft_tokens: 0,
            kind,
            batch_capacity: batch,
            token_capacity: cap,
            packed_token_capacity: 0,
            mixed: None,
            lanes: vec![ScheduledLane {
                request: RequestHandle { slot: 0, generation: 1 },
                start_position: 0,
                tokens,
            }],
            requires_feedback: true,
        }
    }

    fn make_test_timing(ns: u64) -> crate::execution::ExecutionTiming {
        let mut gpu_ns = [None; 16];
        gpu_ns[0] = Some(ns);
        crate::execution::ExecutionTiming { gpu_ns, wall_ns: ns, queued: false, readiness: None, grammar_wait_ns: None }
    }

    #[test]
    fn interpolated_prefill_duration_uses_sibling_or_measured_peers() {

        let graphs = vec![
            make_test_graph("p2048", GraphKind::Prefill, 1, 2048),
            make_test_graph("p4096", GraphKind::Prefill, 1, 4096),
            make_test_graph("p16384", GraphKind::Prefill, 1, 16384),
            make_test_graph("t2048", GraphKind::TerminalPrefill, 1, 2048),
            make_test_graph("d1", GraphKind::Decode, 1, 1),
        ];
        let mut costs = ActionCosts::prepared(&graphs, 1).unwrap();
        costs.advance_to(1_000_000_000, 30_000_000_000);

        // No measured peer or decode floor yet -> None.
        assert_eq!(costs.interpolated_prefill_duration(GraphKind::Prefill, 4096, 4096, 0), None);

        // Measure 16384 (1302 ms) and decode floor (18 ms).
        costs.observe(&make_test_step(GraphKind::Prefill, 1, 16384, 16384), make_test_timing(1_302_000_000));
        assert_eq!(costs.interpolated_prefill_duration(GraphKind::Prefill, 4096, 4096, 0), None);
        costs.observe(&make_test_step(GraphKind::Decode, 1, 1, 1), make_test_timing(18_000_000));
        let est_4k = costs.interpolated_prefill_duration(GraphKind::Prefill, 4096, 4096, 0).unwrap();
        let expected_4k = 18_000_000 + (1_302_000_000 - 18_000_000) / 4;
        assert_eq!(est_4k, expected_4k);
        // Strictly lower throughput than 16384 so solo zero-age prefill still prefers 16384.
        assert!(u128::from(est_4k) * 16384 > u128::from(1_302_000_000u64) * 4096);

        // Measuring sibling TerminalPrefill(2048) (240 ms) supplies both direct sibling fallback
        // for Prefill(2048) and a tighter lower peer for Prefill(4096).
        costs.observe(&make_test_step(GraphKind::TerminalPrefill, 1, 2048, 2048), make_test_timing(240_000_000));
        assert_eq!(
            costs.interpolated_prefill_duration(GraphKind::Prefill, 2048, 2048, 0),
            Some(240_000_000)
        );
        let est_4k_peer = costs.interpolated_prefill_duration(GraphKind::Prefill, 4096, 4096, 0).unwrap();
        let expected_4k_peer = 240_000_000 + (1_302_000_000 - 240_000_000) * 2048 / 14336;
        assert_eq!(est_4k_peer, expected_4k_peer);
    }

    #[test]
    fn interpolated_prefill_duration_is_order_independent_for_same_kind_and_sibling() {
        let build = |prefill_first: bool, with_lo: bool| -> ActionCosts {
            let mut graphs = vec![
                make_test_graph("p4096", GraphKind::Prefill, 1, 4096),
                make_test_graph("t4096", GraphKind::TerminalPrefill, 1, 4096),
                make_test_graph("d1", GraphKind::Decode, 1, 1),
            ];
            if prefill_first {
                graphs.push(make_test_graph("p2048", GraphKind::Prefill, 1, 2048));
                graphs.push(make_test_graph("t2048", GraphKind::TerminalPrefill, 1, 2048));
                graphs.push(make_test_graph("p16384", GraphKind::Prefill, 1, 16384));
                graphs.push(make_test_graph("t16384", GraphKind::TerminalPrefill, 1, 16384));
            } else {
                graphs.push(make_test_graph("t2048", GraphKind::TerminalPrefill, 1, 2048));
                graphs.push(make_test_graph("p2048", GraphKind::Prefill, 1, 2048));
                graphs.push(make_test_graph("t16384", GraphKind::TerminalPrefill, 1, 16384));
                graphs.push(make_test_graph("p16384", GraphKind::Prefill, 1, 16384));
            }
            let mut costs = ActionCosts::prepared(&graphs, 1).unwrap();
            costs.advance_to(1_000_000_000, 30_000_000_000);
            costs.observe(&make_test_step(GraphKind::Decode, 1, 1, 1), make_test_timing(18_000_000));
            costs.observe(&make_test_step(GraphKind::Prefill, 1, 16384, 16384), make_test_timing(1_312_000_000));
            costs.observe(
                &make_test_step(GraphKind::TerminalPrefill, 1, 16384, 16384),
                make_test_timing(1_200_000_000),
            );
            if with_lo {
                costs.observe(&make_test_step(GraphKind::Prefill, 1, 2048, 2048), make_test_timing(250_000_000));
                costs.observe(
                    &make_test_step(GraphKind::TerminalPrefill, 1, 2048, 2048),
                    make_test_timing(210_000_000),
                );
            }
            costs
        };

        // Upper peer only (decode floor): same-kind must strictly beat faster sibling regardless
        // of GraphDescriptor registration order.
        let pf_no_lo = build(true, false);
        let tf_no_lo = build(false, false);
        assert_eq!(
            pf_no_lo.interpolated_prefill_duration(GraphKind::Prefill, 4096, 4096, 0),
            Some(341_500_000)
        );
        assert_eq!(
            pf_no_lo.interpolated_prefill_duration(GraphKind::Prefill, 4096, 4096, 0),
            tf_no_lo.interpolated_prefill_duration(GraphKind::Prefill, 4096, 4096, 0)
        );
        assert_eq!(
            pf_no_lo.interpolated_prefill_duration(GraphKind::TerminalPrefill, 4096, 4096, 0),
            Some(313_500_000)
        );
        assert_eq!(
            pf_no_lo.interpolated_prefill_duration(GraphKind::TerminalPrefill, 4096, 4096, 0),
            tf_no_lo.interpolated_prefill_duration(GraphKind::TerminalPrefill, 4096, 4096, 0)
        );

        // Both lower and upper peers present with faster siblings at both boundaries.
        let pf_with_lo = build(true, true);
        let tf_with_lo = build(false, true);
        let expected_p = 250_000_000 + (1_312_000_000 - 250_000_000) * 2048 / 14336;
        let expected_t = 210_000_000 + (1_200_000_000 - 210_000_000) * 2048 / 14336;
        assert_eq!(
            pf_with_lo.interpolated_prefill_duration(GraphKind::Prefill, 4096, 4096, 0),
            Some(expected_p)
        );
        assert_eq!(
            pf_with_lo.interpolated_prefill_duration(GraphKind::Prefill, 4096, 4096, 0),
            tf_with_lo.interpolated_prefill_duration(GraphKind::Prefill, 4096, 4096, 0)
        );
        assert_eq!(
            pf_with_lo.interpolated_prefill_duration(GraphKind::TerminalPrefill, 4096, 4096, 0),
            Some(expected_t)
        );
        assert_eq!(
            pf_with_lo.interpolated_prefill_duration(GraphKind::TerminalPrefill, 4096, 4096, 0),
            tf_with_lo.interpolated_prefill_duration(GraphKind::TerminalPrefill, 4096, 4096, 0)
        );
    }

    #[test]
    fn interpolated_prefill_duration_isolates_scored_prefill_and_clamps_non_monotonic_timings() {
        // ScoredPrefill must never borrow same-capacity or peer timings from Prefill/TerminalPrefill.
        let scored_graphs = vec![
            make_test_graph("p2048", GraphKind::Prefill, 1, 2048),
            make_test_graph("t2048", GraphKind::TerminalPrefill, 1, 2048),
            make_test_graph("p16384", GraphKind::Prefill, 1, 16384),
            make_test_graph("t16384", GraphKind::TerminalPrefill, 1, 16384),
            make_test_graph("s2048", GraphKind::ScoredPrefill, 1, 2048),
            make_test_graph("s4096", GraphKind::ScoredPrefill, 1, 4096),
            make_test_graph("s16384", GraphKind::ScoredPrefill, 1, 16384),
            make_test_graph("d1", GraphKind::Decode, 1, 1),
        ];
        let mut costs = ActionCosts::prepared(&scored_graphs, 1).unwrap();
        costs.advance_to(1_000_000_000, 30_000_000_000);
        costs.observe(&make_test_step(GraphKind::Decode, 1, 1, 1), make_test_timing(18_000_000));
        costs.observe(&make_test_step(GraphKind::Prefill, 1, 2048, 2048), make_test_timing(200_000_000));
        costs.observe(&make_test_step(GraphKind::TerminalPrefill, 1, 2048, 2048), make_test_timing(210_000_000));
        costs.observe(&make_test_step(GraphKind::Prefill, 1, 16384, 16384), make_test_timing(1_300_000_000));
        costs.observe(&make_test_step(GraphKind::TerminalPrefill, 1, 16384, 16384), make_test_timing(1_310_000_000));
        assert_eq!(costs.interpolated_prefill_duration(GraphKind::ScoredPrefill, 2048, 2048, 0), None);
        assert_eq!(costs.interpolated_prefill_duration(GraphKind::ScoredPrefill, 4096, 4096, 0), None);

        // Once ScoredPrefill(16384) is measured, ScoredPrefill(4096) interpolates from Decode floor
        // to ScoredPrefill(16384) without borrowing Prefill(2048) as a lower peer.
        costs.observe(&make_test_step(GraphKind::ScoredPrefill, 1, 16384, 16384), make_test_timing(1_600_000_000));
        let expected_scored = 18_000_000 + (1_600_000_000 - 18_000_000) * 4096 / 16384;
        assert_eq!(
            costs.interpolated_prefill_duration(GraphKind::ScoredPrefill, 4096, 4096, 0),
            Some(expected_scored)
        );

        // Non-monotonic peer timings (t_hi < t_lo and t_hi == t_lo) clamp safely to t_hi.
        let mono_graphs = vec![
            make_test_graph("p2048", GraphKind::Prefill, 1, 2048),
            make_test_graph("p4096", GraphKind::Prefill, 1, 4096),
            make_test_graph("p16384", GraphKind::Prefill, 1, 16384),
            make_test_graph("d1", GraphKind::Decode, 1, 1),
        ];
        let mut inverted = ActionCosts::prepared(&mono_graphs, 1).unwrap();
        inverted.advance_to(1_000_000_000, 30_000_000_000);
        inverted.observe(&make_test_step(GraphKind::Prefill, 1, 2048, 2048), make_test_timing(500_000_000));
        inverted.observe(&make_test_step(GraphKind::Prefill, 1, 16384, 16384), make_test_timing(300_000_000));
        assert_eq!(
            inverted.interpolated_prefill_duration(GraphKind::Prefill, 4096, 4096, 0),
            Some(300_000_000)
        );

        let mut equal_peers = ActionCosts::prepared(&mono_graphs, 1).unwrap();
        equal_peers.advance_to(1_000_000_000, 30_000_000_000);
        equal_peers.observe(&make_test_step(GraphKind::Prefill, 1, 2048, 2048), make_test_timing(300_000_000));
        equal_peers.observe(&make_test_step(GraphKind::Prefill, 1, 16384, 16384), make_test_timing(300_000_000));
        assert_eq!(
            equal_peers.interpolated_prefill_duration(GraphKind::Prefill, 4096, 4096, 0),
            Some(300_000_000)
        );

        // Decode floor exceeding t_hi clamps cleanly to t_hi without underflow.
        let mut high_floor = ActionCosts::prepared(&mono_graphs, 1).unwrap();
        high_floor.advance_to(1_000_000_000, 30_000_000_000);
        high_floor.observe(&make_test_step(GraphKind::Decode, 1, 1, 1), make_test_timing(400_000_000));
        high_floor.observe(&make_test_step(GraphKind::Prefill, 1, 16384, 16384), make_test_timing(250_000_000));
        assert_eq!(
            high_floor.interpolated_prefill_duration(GraphKind::Prefill, 4096, 4096, 0),
            Some(250_000_000)
        );
    }

    #[test]
    fn interpolated_prefill_duration_excludes_resume_from_decode_floor() {
        let graphs = vec![
            make_test_graph("p128", GraphKind::Prefill, 1, 128),
            make_test_graph("p16384", GraphKind::Prefill, 1, 16384),
            make_test_graph("r1", GraphKind::Resume, 1, 1),
            make_test_graph("d1", GraphKind::Decode, 1, 1),
            make_test_graph("s1", GraphKind::Speculative, 1, 2),
        ];
        let mut costs = ActionCosts::prepared(&graphs, 1).unwrap();
        costs.advance_to(1_000_000_000, 30_000_000_000);
        costs.observe(&make_test_step(GraphKind::Prefill, 1, 16384, 16384), make_test_timing(225_000_000));
        costs.observe(&make_test_step(GraphKind::Resume, 1, 1, 1), make_test_timing(500_000));

        // Resume runs only vocabulary projection and sampling; it must not supply a forward-pass floor.
        assert_eq!(costs.interpolated_prefill_duration(GraphKind::Prefill, 128, 128, 0), None);

        // Once Decode is measured, interpolation uses the Decode floor rather than Resume.
        costs.observe(&make_test_step(GraphKind::Decode, 1, 1, 1), make_test_timing(18_000_000));
        let expected_decode = 18_000_000 + (225_000_000 - 18_000_000) * 128 / 16384;
        assert_eq!(
            costs.interpolated_prefill_duration(GraphKind::Prefill, 128, 128, 0),
            Some(expected_decode)
        );

        // Speculative steps also represent full forward passes and participate in the floor.
        costs.observe(&make_test_step(GraphKind::Speculative, 1, 2, 2), make_test_timing(15_000_000));
        let expected_spec = 15_000_000 + (225_000_000 - 15_000_000) * 128 / 16384;
        assert_eq!(
            costs.interpolated_prefill_duration(GraphKind::Prefill, 128, 128, 0),
            Some(expected_spec)
        );
    }

    #[test]
    fn mixed_cost_model_tracks_zero_fill_partial_fill_deep_context_and_peer_slope() {
        use crate::scheduler::{MixedStep, RequestHandle, ScheduledLane};

        let make_mixed = |name: &str, batch: usize, width: usize, prefill: usize| GraphDescriptor { grammar_delivery: false, output_bindings: vec![],
            name: name.into(),
            kind: GraphKind::Mixed,
            sampling_mode: SamplingMode::General,
            confidence_width: 0,
            draft_tokens: 0,
            handle: 1,
            batch_capacity: batch,
            token_capacity: width,
            packed_token_capacity: 0,
            prefill_capacity: prefill,
            estimated_duration_ns: 0,
            input_bindings: vec![],
            tuned_bindings: vec![],
        };
        let mixed_step = |batch: usize,
                          width: usize,
                          prefill: usize,
                          prompt: Option<(usize, u64)>| ScheduledStep {
            draft_tokens: 0,
            kind: GraphKind::Mixed,
            batch_capacity: batch,
            token_capacity: width,
            packed_token_capacity: 0,
            mixed: Some(MixedStep {
                prefill_capacity: prefill,
                prefill_row: prompt.map(|_| 0),
                speculative: width > 1,
            }),
            lanes: match prompt {
                Some((tokens, start_position)) => vec![
                    ScheduledLane {
                        request: RequestHandle { slot: 0, generation: 1 },
                        start_position,
                        tokens,
                    },
                    ScheduledLane {
                        request: RequestHandle { slot: 1, generation: 1 },
                        start_position: 128,
                        tokens: width,
                    },
                ],
                None => vec![ScheduledLane {
                    request: RequestHandle { slot: 1, generation: 1 },
                    start_position: 128,
                    tokens: width,
                }],
            },
            requires_feedback: true,
        };

        let graphs = vec![
            make_mixed("m4-1-512", 4, 1, 512),
            make_mixed("m4-1-2048", 4, 1, 2048),
            make_mixed("m2-1-512", 2, 1, 512),
        ];
        let mut costs = ActionCosts::prepared(&graphs, 1).unwrap();
        let ttl = 30_000_000_000u64;
        costs.advance_to(1_000_000_000, ttl);

        // Observe decode-only (work=0, 15 ms), full shallow prefill (2048 @ 0, 95 ms),
        // and deep-context full prefill (2048 @ 32768, 175 ms).
        costs.observe(&mixed_step(4, 1, 2048, None), make_test_timing(15_000_000));
        costs.observe(&mixed_step(4, 1, 2048, Some((2048, 0))), make_test_timing(95_000_000));
        costs.observe(&mixed_step(4, 1, 2048, Some((2048, 32_768))), make_test_timing(175_000_000));

        // 50 consecutive decode-only or short-tail steps must not poison full-chunk predictions.
        for _ in 0..50 {
            costs.observe(&mixed_step(4, 1, 2048, None), make_test_timing(15_000_000));
            costs.observe(&mixed_step(4, 1, 2048, Some((256, 0))), make_test_timing(25_000_000));
        }
        let decode_only = costs.mixed_duration(4, 1, 2048, 0, 0).unwrap();
        let quarter_fill = costs.mixed_duration(4, 1, 2048, 512, 0).unwrap();
        let full_shallow = costs.mixed_duration(4, 1, 2048, 2048, 0).unwrap();
        let full_mid_ctx = costs.mixed_duration(4, 1, 2048, 2048, 16_384).unwrap();
        let full_deep = costs.mixed_duration(4, 1, 2048, 2048, 32_768).unwrap();
        assert!((decode_only as i64 - 15_000_000).abs() < 2_000_000, "decode_only={decode_only}");
        assert!((quarter_fill as i64 - 35_000_000).abs() < 3_000_000, "quarter={quarter_fill}");
        assert!((full_shallow as i64 - 95_000_000).abs() < 3_000_000, "shallow={full_shallow}");
        assert!((full_mid_ctx as i64 - 135_000_000).abs() < 3_000_000, "mid={full_mid_ctx}");
        assert!((full_deep as i64 - 175_000_000).abs() < 3_000_000, "deep={full_deep}");

        // ActionCosts::get routes Mixed steps through (work, start_position).
        assert_eq!(costs.get(&mixed_step(4, 1, 2048, None)), Some(decode_only));
        assert_eq!(costs.get(&mixed_step(4, 1, 2048, Some((2048, 32_768)))), Some(full_deep));

        // Smaller same-(batch, width) Mixed peer borrows per-token KV-context slope from 2048,
        // while a different-batch peer (batch=2) does not cross-borrow.
        costs.observe(&mixed_step(4, 1, 512, Some((512, 0))), make_test_timing(35_000_000));
        costs.observe(&mixed_step(2, 1, 512, Some((512, 0))), make_test_timing(30_000_000));
        let borrowed_512 = costs.mixed_duration(4, 1, 512, 512, 32_768).unwrap();
        let isolated_b2 = costs.mixed_duration(2, 1, 512, 512, 32_768).unwrap();
        assert!(
            (borrowed_512 as i64 - 55_000_000).abs() < 3_000_000,
            "same-(B,W) peer must borrow 20ms KV slope at 32k: {borrowed_512}"
        );
        assert_eq!(isolated_b2, 30_000_000, "different batch must not borrow slope");

        // Super-linear fill without a work==0 sample (NNLS clamps theta_0 = 0) must fall back
        // to t_at_umin for work==0 instead of returning 1 ns.
        costs.advance_to(1_000_000_000 + ttl + 1, ttl);
        costs.observe(&mixed_step(2, 1, 512, Some((128, 0))), make_test_timing(20_000_000));
        costs.observe(&mixed_step(2, 1, 512, Some((512, 0))), make_test_timing(90_000_000));
        let safe_zero = costs.mixed_duration(2, 1, 512, 0, 0).unwrap();
        assert!(
            safe_zero >= 20_000_000,
            "zero-intercept fit must not extrapolate work==0 below t_at_umin: {safe_zero}"
        );

        // Barely sub-linear positive-fill observations without a zero_fill sample fit a tiny
        // positive theta[0]; predict(0, 0) must still return t_at_umin rather than collapsing to 1 ns.
        costs.advance_to(1_000_000_000 + 2 * ttl + 2, ttl);
        costs.observe(&mixed_step(2, 1, 512, Some((128, 0))), make_test_timing(20_000_000));
        costs.observe(&mixed_step(2, 1, 512, Some((512, 0))), make_test_timing(79_999_999));
        let guarded_zero = costs.mixed_duration(2, 1, 512, 0, 0).unwrap();
        assert_eq!(
            guarded_zero, 20_000_000,
            "barely sub-linear positive-fill points without zero_fill must not collapse work==0"
        );

        // Post-TTL decode-only (work==0) observations age `zero_fill` independently and must NOT
        // wipe confirmed positive-fill strata on a measured Mixed graph.
        costs.advance_to(1_000_000_000 + 3 * ttl + 3, ttl);
        costs.observe(&mixed_step(4, 1, 2048, None), make_test_timing(15_000_000));
        let preserved_pred = costs.mixed_entry(4, 1, 2048).flatten().unwrap();
        assert!(preserved_pred.has_positive_fill());
        assert_eq!(costs.mixed_duration(4, 1, 2048, 0, 0), Some(15_000_000));
        let preserved_full = costs.mixed_duration(4, 1, 2048, 2048, 0).unwrap();
        assert!((preserved_full as i64 - 95_000_000).abs() < 3_000_000, "preserved_full={preserved_full}");

        // A genuinely zero_fill-only Mixed entry must price decode-only (work==0) accurately while
        // leaving positive-fill queries unmeasured (0 ns, non-constant) until a positive-fill step
        // executes, so full-chunk prefills are never under-priced at decode_ns.
        let mut zero_only_costs = ActionCosts::prepared(&graphs, 1).unwrap();
        zero_only_costs.advance_to(1_000_000_000, ttl);
        zero_only_costs.observe(&mixed_step(4, 1, 2048, None), make_test_timing(15_000_000));
        let zero_only_pred = zero_only_costs.mixed_entry(4, 1, 2048).flatten().unwrap();
        assert_eq!(zero_only_pred.constant_ns(), None);
        assert!(!zero_only_pred.has_positive_fill());
        assert_eq!(zero_only_costs.mixed_duration(4, 1, 2048, 0, 0), Some(15_000_000));
        assert_eq!(zero_only_costs.mixed_duration(4, 1, 2048, 2048, 0), Some(0));
        assert_eq!(zero_only_costs.mixed_duration(4, 1, 2048, 2048, 32_768), Some(0));

        // Adding a single narrow positive tail (u=0.0625) on top of zero_fill must still apply
        // the bounded 4x upward floor over positive-fill strata (64 ms vs 31 ms raw NNLS).
        zero_only_costs.observe(&mixed_step(4, 1, 2048, Some((128, 0))), make_test_timing(16_000_000));
        let guarded_with_zero = zero_only_costs.mixed_duration(4, 1, 2048, 2048, 0).unwrap();
        assert_eq!(guarded_with_zero, 64_000_000);

        // Post-TTL single narrow positive tail (no zero_fill) applies bounded 4x upward floor.
        let mut narrow_only = ActionCosts::prepared(&graphs, 1).unwrap();
        narrow_only.advance_to(1_000_000_000, ttl);
        narrow_only.observe(&mixed_step(4, 1, 2048, Some((128, 0))), make_test_timing(20_000_000));
        let guarded = narrow_only.mixed_duration(4, 1, 2048, 2048, 0).unwrap();
        assert_eq!(guarded, 80_000_000);
    }

    #[test]
    fn interpolated_prefill_duration_extrapolates_upward_from_smaller_peers_or_decode_floor() {
        const MS: u64 = 1_000_000;
        let graphs = vec![
            make_test_graph("d2", GraphKind::Decode, 2, 1),
            make_test_graph("r1", GraphKind::Resume, 1, 1),
            make_test_graph("p128", GraphKind::Prefill, 1, 128),
            make_test_graph("p256", GraphKind::Prefill, 1, 256),
            make_test_graph("p512", GraphKind::Prefill, 1, 512),
            make_test_graph("p4096", GraphKind::Prefill, 1, 4096),
            make_test_graph("t4096", GraphKind::TerminalPrefill, 1, 4096),
            make_test_graph("s256", GraphKind::ScoredPrefill, 1, 256),
            make_test_graph("s4096", GraphKind::ScoredPrefill, 1, 4096),
        ];
        let mut costs = ActionCosts::prepared(&graphs, 1).unwrap();
        costs.advance_to(1_000_000_000, 30_000_000_000);
        costs.observe(&make_test_step(GraphKind::Decode, 2, 1, 1), make_test_timing(45 * MS));
        costs.observe(&make_test_step(GraphKind::Resume, 1, 1, 1), make_test_timing(500_000));
        costs.observe(&make_test_step(GraphKind::Prefill, 1, 256, 256), make_test_timing(145 * MS));

        assert!(costs.has_measured_decode());
        assert!(costs.has_measured_prefill_peer(GraphKind::Prefill));
        assert!(costs.has_measured_prefill_peer(GraphKind::TerminalPrefill));
        assert!(!costs.has_measured_prefill_peer(GraphKind::ScoredPrefill));

        // Upward secant from (0, decode_floor=45ms) through (256, 145ms):
        // slope = 100ms / 256 tok -> 512 => 245ms, 4096 => 1645ms (including TerminalPrefill sibling).
        assert_eq!(
            costs.interpolated_prefill_duration(GraphKind::Prefill, 512, 512, 0),
            Some(245 * MS)
        );
        assert_eq!(
            costs.interpolated_prefill_duration(GraphKind::Prefill, 4096, 4096, 0),
            Some(1645 * MS)
        );
        assert_eq!(
            costs.interpolated_prefill_duration(GraphKind::TerminalPrefill, 4096, 4096, 0),
            Some(1645 * MS)
        );
        // ScoredPrefill remains isolated from Prefill/TerminalPrefill peers.
        assert_eq!(
            costs.interpolated_prefill_duration(GraphKind::ScoredPrefill, 4096, 4096, 0),
            None
        );

        // Two smaller measured peers (lo_prev=128 @ 95ms, lo=256 @ 155ms) take precedence over decode_floor:
        // slope = 60ms / 128 tok -> 512 => 155 + 60 * 2 = 275ms.
        let mut two_peers = ActionCosts::prepared(&graphs, 1).unwrap();
        two_peers.advance_to(1_000_000_000, 30_000_000_000);
        two_peers.observe(&make_test_step(GraphKind::Decode, 2, 1, 1), make_test_timing(45 * MS));
        two_peers.observe(&make_test_step(GraphKind::Prefill, 1, 128, 128), make_test_timing(95 * MS));
        two_peers.observe(&make_test_step(GraphKind::Prefill, 1, 256, 256), make_test_timing(155 * MS));
        assert_eq!(
            two_peers.interpolated_prefill_duration(GraphKind::Prefill, 512, 512, 0),
            Some(275 * MS)
        );

        // Non-monotonic smaller peers (t_lo <= t_prev) fall back to decode_floor when t_lo > decode_floor.
        let mut non_mono = ActionCosts::prepared(&graphs, 1).unwrap();
        non_mono.advance_to(1_000_000_000, 30_000_000_000);
        non_mono.observe(&make_test_step(GraphKind::Decode, 2, 1, 1), make_test_timing(45 * MS));
        non_mono.observe(&make_test_step(GraphKind::Prefill, 1, 128, 128), make_test_timing(200 * MS));
        non_mono.observe(&make_test_step(GraphKind::Prefill, 1, 256, 256), make_test_timing(145 * MS));
        assert_eq!(
            non_mono.interpolated_prefill_duration(GraphKind::Prefill, 512, 512, 0),
            Some(245 * MS)
        );

        // When t_lo <= decode_floor and no strictly increasing smaller peer exists, return None
        // so fast/synthetic catalogs are never trapped on a tiny bucket.
        let below_graphs = vec![
            make_test_graph("d1", GraphKind::Decode, 1, 1),
            make_test_graph("p64", GraphKind::Prefill, 1, 64),
            make_test_graph("p4096", GraphKind::Prefill, 1, 4096),
        ];
        let mut below_floor = ActionCosts::prepared(&below_graphs, 1).unwrap();
        below_floor.advance_to(1_000_000_000, 30_000_000_000);
        below_floor.observe(&make_test_step(GraphKind::Decode, 1, 1, 1), make_test_timing(15 * MS));
        below_floor.observe(&make_test_step(GraphKind::Prefill, 1, 64, 64), make_test_timing(3 * MS));
        assert_eq!(
            below_floor.interpolated_prefill_duration(GraphKind::Prefill, 4096, 4096, 0),
            None
        );

        // Resume-only does not satisfy has_measured_decode or provide an upward floor.
        let resume_graphs = vec![
            make_test_graph("r1", GraphKind::Resume, 1, 1),
            make_test_graph("p256", GraphKind::Prefill, 1, 256),
            make_test_graph("p4096", GraphKind::Prefill, 1, 4096),
        ];
        let mut resume_only = ActionCosts::prepared(&resume_graphs, 1).unwrap();
        resume_only.advance_to(1_000_000_000, 30_000_000_000);
        resume_only.observe(&make_test_step(GraphKind::Resume, 1, 1, 1), make_test_timing(500_000));
        resume_only.observe(&make_test_step(GraphKind::Prefill, 1, 256, 256), make_test_timing(145 * MS));
        assert!(!resume_only.has_measured_decode());
        assert_eq!(
            resume_only.interpolated_prefill_duration(GraphKind::Prefill, 4096, 4096, 0),
            None
        );

        // Extreme durations clamp cleanly to u64::MAX without overflow.
        let mut extreme = ActionCosts::prepared(&below_graphs, 1).unwrap();
        extreme.advance_to(1_000_000_000, 30_000_000_000);
        extreme.observe(&make_test_step(GraphKind::Decode, 1, 1, 1), make_test_timing(1));
        extreme.observe(&make_test_step(GraphKind::Prefill, 1, 64, 64), make_test_timing(u64::MAX / 2));
        assert_eq!(
            extreme.interpolated_prefill_duration(GraphKind::Prefill, 4096, 4096, 0),
            Some(u64::MAX)
        );
    }

    #[test]
    fn interpolated_prefill_duration_upward_extrapolation_is_order_independent() {
        const MS: u64 = 1_000_000;
        let specs = [
            ("d1", GraphKind::Decode, 1usize, 1usize, Some(20 * MS)),
            ("p128", GraphKind::Prefill, 1, 128, Some(60 * MS)),
            ("p256", GraphKind::Prefill, 1, 256, Some(110 * MS)),
            ("t256", GraphKind::TerminalPrefill, 1, 256, Some(125 * MS)),
            ("p512", GraphKind::Prefill, 1, 512, Some(230 * MS)),
            ("t512", GraphKind::TerminalPrefill, 1, 512, Some(245 * MS)),
            ("p4096", GraphKind::Prefill, 1, 4096, None),
            ("t4096", GraphKind::TerminalPrefill, 1, 4096, None),
        ];
        let orderings: [[usize; 8]; 4] = [
            [0, 1, 2, 3, 4, 5, 6, 7],
            [7, 6, 5, 4, 3, 2, 1, 0],
            [5, 3, 1, 4, 2, 0, 6, 7],
            [2, 5, 1, 3, 4, 0, 7, 6],
        ];
        for perm in orderings {
            let graphs: Vec<_> = perm
                .iter()
                .map(|&i| {
                    let (name, kind, b, tok, _) = specs[i];
                    make_test_graph(name, kind, b, tok)
                })
                .collect();
            let mut costs = ActionCosts::prepared(&graphs, 1).unwrap();
            costs.advance_to(1_000_000_000, 30_000_000_000);
            for &i in &perm {
                let (_, kind, b, tok, dur) = specs[i];
                if let Some(ns) = dur {
                    costs.observe(&make_test_step(kind, b, tok, tok), make_test_timing(ns));
                }
            }
            assert_eq!(
                costs.interpolated_prefill_duration(GraphKind::Prefill, 4096, 4096, 0),
                Some(1910 * MS),
                "Prefill(4096) upward extrapolation depended on registration order {perm:?}"
            );
            assert_eq!(
                costs.interpolated_prefill_duration(GraphKind::TerminalPrefill, 4096, 4096, 0),
                Some(1925 * MS),
                "TerminalPrefill(4096) upward extrapolation depended on registration order {perm:?}"
            );
        }
    }

    #[test]
    fn interpolated_packed_prefill_duration_interpolates_extrapolates_and_prefers_packed_peers() {
        const MS: u64 = 1_000_000;
        let make_packed = |name: &str, kind: GraphKind, batch: usize, width: usize, packed: usize| {
            let mut g = make_test_graph(name, kind, batch, width);
            g.packed_token_capacity = packed;
            g
        };
        let make_packed_step = |kind: GraphKind, batch: usize, width: usize, packed: usize| {
            let mut step = make_test_step(kind, batch, width, packed);
            step.packed_token_capacity = packed;
            step
        };
        let graphs = vec![
            make_test_graph("d2", GraphKind::Decode, 2, 1),
            make_test_graph("p256", GraphKind::Prefill, 1, 256),
            make_test_graph("p1024", GraphKind::Prefill, 1, 1024),
            make_packed("tp-b4-w128-p512", GraphKind::TerminalPrefill, 4, 128, 512),
            make_packed("tp-b8-w128-p1024", GraphKind::TerminalPrefill, 8, 128, 1024),
            make_packed("tp-b16-w128-p1024", GraphKind::TerminalPrefill, 16, 128, 1024),
            make_packed("tp-b16-w128-p2048", GraphKind::TerminalPrefill, 16, 128, 2048),
        ];
        let mut costs = ActionCosts::prepared(&graphs, 1).unwrap();
        costs.advance_to(1_000_000_000, 30_000_000_000);
        costs.observe(&make_test_step(GraphKind::Decode, 2, 1, 1), make_test_timing(45 * MS));
        costs.observe(&make_test_step(GraphKind::Prefill, 1, 256, 256), make_test_timing(145 * MS));

        // Upward secant from (0, decode=45ms) through solo Prefill(256)=145ms:
        // slope = 100ms / 256 tok -> packed 512 => 245ms, packed 2048 => 845ms.
        assert_eq!(
            costs.interpolated_packed_prefill_duration(GraphKind::TerminalPrefill, 512, 0),
            Some(245 * MS)
        );
        assert_eq!(
            costs.interpolated_packed_prefill_duration(GraphKind::TerminalPrefill, 2048, 0),
            Some(845 * MS)
        );

        // Once packed (4, 128, 512) is measured at 265ms and solo Prefill(1024) at 465ms:
        // - packed 1024 matches exact capacity solo Prefill(1024) = 465ms.
        // - once packed (8, 128, 1024) is measured at 485ms, packed 1024 prefers the packed peer
        //   over solo Prefill(1024), and packed 2048 extrapolates from packed 512 (265ms) and
        //   packed 1024 (485ms) -> 485 + 220 * 2 = 925ms.
        costs.observe(
            &make_packed_step(GraphKind::TerminalPrefill, 4, 128, 512),
            make_test_timing(265 * MS),
        );
        costs.observe(&make_test_step(GraphKind::Prefill, 1, 1024, 1024), make_test_timing(465 * MS));
        assert_eq!(
            costs.interpolated_packed_prefill_duration(GraphKind::TerminalPrefill, 1024, 0),
            Some(465 * MS)
        );
        costs.observe(
            &make_packed_step(GraphKind::TerminalPrefill, 8, 128, 1024),
            make_test_timing(485 * MS),
        );
        assert_eq!(
            costs.interpolated_packed_prefill_duration(GraphKind::TerminalPrefill, 1024, 0),
            Some(485 * MS)
        );
        assert_eq!(
            costs.interpolated_packed_prefill_duration(GraphKind::TerminalPrefill, 2048, 0),
            Some(925 * MS)
        );
        // Solo query at 2048 still prefers solo Prefill(1024) (465ms) over packed (485ms) on equal capacity.
        assert_eq!(
            costs.interpolated_prefill_duration(GraphKind::Prefill, 2048, 2048, 0),
            Some(865 * MS)
        );
    }

    #[test]
    fn prefill_discovery_availability_tracks_measured_counts_across_transitions() {
        let mut packed_graph = make_test_graph("packed_512", GraphKind::TerminalPrefill, 4, 128);
        packed_graph.packed_token_capacity = 512;
        let graphs = vec![
            make_test_graph("decode_b1", GraphKind::Decode, 1, 1),
            make_test_graph("spec_b1", GraphKind::Speculative, 1, 4),
            make_test_graph("resume_b1", GraphKind::Resume, 1, 1),
            make_test_graph("prefill_256", GraphKind::Prefill, 1, 256),
            make_test_graph("tprefill_256", GraphKind::TerminalPrefill, 1, 256),
            make_test_graph("scored_256", GraphKind::ScoredPrefill, 1, 256),
            packed_graph,
        ];
        let mut costs = ActionCosts::prepared(&graphs, 256).unwrap();
        let dec = make_test_step(GraphKind::Decode, 1, 1, 1);
        let spec = make_test_step(GraphKind::Speculative, 1, 4, 4);
        let res = make_test_step(GraphKind::Resume, 1, 1, 1);
        let pref = make_test_step(GraphKind::Prefill, 1, 256, 256);
        let tpref = make_test_step(GraphKind::TerminalPrefill, 1, 256, 256);
        let scored = make_test_step(GraphKind::ScoredPrefill, 1, 256, 256);
        let mut packed_step = make_test_step(GraphKind::TerminalPrefill, 4, 128, 512);
        packed_step.packed_token_capacity = 512;

        let a0 = costs.prefill_discovery_availability();
        assert!(!a0.has_measured_decode);
        assert!(!a0.has_measured_ordinary_prefill);
        assert!(!a0.has_measured_scored_prefill);

        // Resume never counts toward decode availability.
        costs.set_measured(&res, 1_000_000);
        assert!(!costs.prefill_discovery_availability().has_measured_decode);

        // 0 -> >0 -> >0 must not double-count; clearing one of two keeps decode true until both clear.
        costs.set_measured(&dec, 2_000_000);
        costs.set_measured(&dec, 3_000_000);
        costs.set_measured(&spec, 4_000_000);
        assert!(costs.prefill_discovery_availability().has_measured_decode);
        costs.set_measured(&dec, 0);
        assert!(costs.prefill_discovery_availability().has_measured_decode);
        costs.set_measured(&spec, 0);
        assert!(!costs.prefill_discovery_availability().has_measured_decode);

        // Ordinary prefill (solo and packed Prefill | TerminalPrefill) stays isolated from ScoredPrefill.
        costs.set_measured(&pref, 5_000_000);
        costs.set_measured(&tpref, 6_000_000);
        costs.set_measured(&packed_step, 8_000_000);
        let a1 = costs.prefill_discovery_availability();
        assert!(a1.has_measured_ordinary_prefill);
        assert!(!a1.has_measured_scored_prefill);
        costs.set_measured(&pref, 0);
        costs.set_measured(&tpref, 0);
        assert!(costs.prefill_discovery_availability().has_measured_ordinary_prefill);
        costs.set_measured(&packed_step, 0);
        assert!(!costs.prefill_discovery_availability().has_measured_ordinary_prefill);

        costs.set_measured(&scored, 7_000_000);
        let a2 = costs.prefill_discovery_availability();
        assert!(!a2.has_measured_ordinary_prefill);
        assert!(a2.has_measured_scored_prefill);
        costs.set_measured(&scored, 0);
        assert!(!costs.prefill_discovery_availability().has_measured_scored_prefill);
    }

    #[test]
    fn prepared_skips_multi_aspect_ratio_diffusion_graphs_on_omni_cores() {
        let mut decode_landscape =
            make_test_graph("decode_b1_1024x512", GraphKind::DiffusionDecode, 1, 2048);
        decode_landscape.output_bindings = vec![crate::execution::OutputReadback {
            buffer_name: "rgb_landscape".into(),
            rank_zero_only: true,
        }];
        let mut decode_portrait =
            make_test_graph("decode_b1_512x1024", GraphKind::DiffusionDecode, 1, 2048);
        decode_portrait.output_bindings = vec![crate::execution::OutputReadback {
            buffer_name: "rgb_portrait".into(),
            rank_zero_only: true,
        }];
        let graphs = vec![
            make_test_graph("decode_b1", GraphKind::Decode, 1, 1),
            make_test_graph("prefill_256", GraphKind::Prefill, 1, 256),
            make_test_graph("encode_b1", GraphKind::DiffusionEncode, 1, 128),
            make_test_graph("denoise_b1_2048", GraphKind::DiffusionDenoise, 1, 2048),
            decode_landscape,
            decode_portrait,
        ];
        let costs = ActionCosts::prepared(&graphs, 256).unwrap();
        assert_eq!(costs.len(), 2);
        assert_eq!(costs.batches(GraphKind::Decode), &[1]);
        assert_eq!(costs.batches(GraphKind::Prefill), &[1]);
        assert!(costs.batches(GraphKind::DiffusionEncode).is_empty());
        assert!(costs.batches(GraphKind::DiffusionDenoise).is_empty());
        assert!(costs.batches(GraphKind::DiffusionDecode).is_empty());

        // Duplicate text graph shapes are still rejected.
        let duplicate_text = vec![
            make_test_graph("decode_b1_a", GraphKind::Decode, 1, 1),
            make_test_graph("decode_b1_b", GraphKind::Decode, 1, 1),
        ];
        assert!(ActionCosts::prepared(&duplicate_text, 256).is_err());
    }

    #[test]
    fn fixed_cost_table_tracks_medians_staleness_and_refresh_order() {
        use super::FixedCostTable;
        use crate::execution::ExecutionTiming;

        assert!(FixedCostTable::new([1u32, 1u32], 1_000).is_err());

        let mut table = FixedCostTable::new([1u32, 2u32], 100).unwrap();
        assert_eq!(table.duration(1), Some(0));
        assert_eq!(table.duration(99), None);
        assert!(!table.is_fresh(1));
        assert_eq!(table.observation(1), Some((0, None, false)));

        let timing = |ns: u64| {
            let mut gpu_ns = [None; 16];
            gpu_ns[0] = Some(ns);
            ExecutionTiming {
                gpu_ns,
                wall_ns: ns,
                queued: false,
                readiness: None,
                grammar_wait_ns: None,
            }
        };

        table.advance_to(10, 100);
        assert_eq!(table.observe(1, timing(50)), Some(50));
        assert!(table.is_fresh(1));
        assert_eq!(table.observation(1), Some((50, Some(10), true)));
        assert_eq!(table.stale_keys().collect::<Vec<_>>(), Vec::<u32>::new());

        table.advance_to(20, 100);
        assert_eq!(table.observe(2, timing(80)), Some(80));
        assert_eq!(table.refresh_order(1), 10);
        assert_eq!(table.refresh_order(2), 20);

        table.advance_to(125, 100);
        assert!(!table.is_fresh(1));
        assert!(!table.is_fresh(2));
        assert_eq!(table.stale_keys().collect::<Vec<_>>(), vec![1, 2]);
        table.record_attempt(1);
        assert_eq!(table.refresh_order(1), 125);
        assert_eq!(table.refresh_order(2), 20);

        // Stale observation resets the rolling window instead of blending old samples.
        assert_eq!(table.observe(1, timing(200)), Some(200));
        assert!(table.is_fresh(1));
        assert_eq!(table.duration(1), Some(200));
    }

    #[test]
    fn never_measured_deep_bin_is_not_fresh_and_reports_stale_without_shallow_timestamp() {
        let make = |name: &str, drafts, width| GraphDescriptor {
            name: name.into(),
            kind: GraphKind::Speculative,
            sampling_mode: SamplingMode::General,
            confidence_width: drafts,
            draft_tokens: drafts,
            handle: 1,
            batch_capacity: 4,
            token_capacity: width,
            packed_token_capacity: 4 * width,
            prefill_capacity: 0,
            estimated_duration_ns: 0,
            input_bindings: vec![],
            tuned_bindings: vec![],
            output_bindings: vec![],
            grammar_delivery: false,
        };
        let graphs = vec![make("w2", 1, 2), make("w4", 3, 4)];
        let step = |drafts, width, pos| ScheduledStep {
            draft_tokens: drafts,
            kind: GraphKind::Speculative,
            batch_capacity: 4,
            token_capacity: width,
            packed_token_capacity: 4 * width,
            mixed: None,
            lanes: (0..4)
                .map(|slot| super::super::ScheduledLane {
                    request: super::super::RequestHandle { slot, generation: 1 },
                    start_position: pos,
                    tokens: width,
                })
                .collect(),
            requires_feedback: false,
        };
        let timing = |ns| crate::execution::ExecutionTiming {
            gpu_ns: [Some(ns), None, None, None, None, None, None, None, None, None, None, None, None, None, None, None],
            wall_ns: ns,
            ..Default::default()
        };

        let mut costs = ActionCosts::prepared(&graphs, 8).unwrap();
        costs.advance_to(5_000_000, 30_000_000_000);
        let w2_shallow = step(1, 2, 1_024);
        let w4_shallow = step(3, 4, 1_024);
        let w2_deep = step(1, 2, 80_000);
        let w4_deep = step(3, 4, 80_000);
        let w2_key = super::Key::from_step(&w2_shallow);
        let w4_key = super::Key::from_step(&w4_shallow);

        // Fresh shallow observations for both shapes; neither has been observed in deep bin 1.
        costs.observe(&w2_shallow, timing(6_000_000));
        costs.observe(&w2_shallow, timing(6_000_000));
        costs.observe(&w4_shallow, timing(8_000_000));
        costs.observe(&w4_shallow, timing(8_000_000));

        // 1. Invariant: bin 0 is fresh, never-measured bin 1 is NEVER fresh.
        assert!(costs.is_fresh_for_spec_bin(w2_key, 0));
        assert!(!costs.is_fresh_for_spec_bin(w2_key, 1));
        assert!(!costs.is_fresh_for_step(&w2_deep, w2_key));
        assert!(costs.is_fresh_for_spec_bin(w4_key, 0));
        assert!(!costs.is_fresh_for_spec_bin(w4_key, 1));

        // 2. Invariant: observation_for_spec_bin(key, 1) reports shallow fallback prior as Stale
        //    with observed_at_ns = None (no bogus shallow timestamp), while duration_for_step > 0.
        assert_eq!(costs.observation_for_spec_bin(w2_key, 0), Some((6_000_000, Some(5_000_000), true)));
        assert_eq!(costs.observation_for_spec_bin(w2_key, 1), Some((6_000_000, None, false)));
        assert_eq!(costs.duration_for_step(&w2_deep, w2_key), Some(6_000_000));
        assert_eq!(costs.observation_for_spec_bin(w4_key, 1), Some((8_000_000, None, false)));
        assert_eq!(costs.duration_for_step(&w4_deep, w4_key), Some(8_000_000));

        // 3. Invariant: stale_keys_for_spec_bin(1) includes unmeasured deep bins immediately, and
        //    stale_keys_any_bin() exposes remaining unmeasured deep bins once has_deep_spec_costs is active.
        assert!(costs.stale_keys_for_spec_bin(1).any(|k| k == w4_key));
        assert!(
            !costs.stale_keys_any_bin().any(|k| k == w4_key),
            "shallow-only workloads do not churn stale_keys_any_bin for bin 1"
        );
        // Observe w2 in deep bin -> activates has_deep_spec_costs; w4 still has spec_bin_nanos[1] == 0.
        costs.observe(&w2_deep, timing(15_000_000));
        costs.observe(&w2_deep, timing(15_000_000));
        assert!(costs.is_fresh_for_spec_bin(w2_key, 1));
        assert!(!costs.is_fresh_for_spec_bin(w4_key, 1));
        assert!(
            costs.stale_keys_any_bin().any(|k| k == w4_key),
            "once deep spec costs are active, stale_keys_any_bin must expose unmeasured bin-1 shapes for funded refresh"
        );
        assert_eq!(costs.refresh_order(w4_key), 0);
    }

    #[test]
    fn clamping_unmeasured_deep_sibling_marks_bin_seeded_without_fake_zero_timestamp() {
        let make = |name: &str, drafts, width| GraphDescriptor {
            name: name.into(),
            kind: GraphKind::Speculative,
            sampling_mode: SamplingMode::General,
            confidence_width: drafts,
            draft_tokens: drafts,
            handle: 1,
            batch_capacity: 8,
            token_capacity: width,
            packed_token_capacity: 8 * width,
            prefill_capacity: 0,
            estimated_duration_ns: 0,
            input_bindings: vec![],
            tuned_bindings: vec![],
            output_bindings: vec![],
            grammar_delivery: false,
        };
        let graphs = vec![make("w2", 1, 2), make("w4", 3, 4)];
        let step = |drafts, width, pos| ScheduledStep {
            draft_tokens: drafts,
            kind: GraphKind::Speculative,
            batch_capacity: 8,
            token_capacity: width,
            packed_token_capacity: 8 * width,
            mixed: None,
            lanes: (0..8)
                .map(|slot| super::super::ScheduledLane {
                    request: super::super::RequestHandle { slot, generation: 1 },
                    start_position: pos,
                    tokens: width,
                })
                .collect(),
            requires_feedback: false,
        };
        let timing = |ns| crate::execution::ExecutionTiming {
            gpu_ns: [Some(ns), None, None, None, None, None, None, None, None, None, None, None, None, None, None, None],
            wall_ns: ns,
            ..Default::default()
        };

        let mut costs = ActionCosts::prepared(&graphs, 8).unwrap();
        costs.advance_to(10_000_000, 30_000_000_000);
        // Narrower w2 observed live in shallow bin 0 at 20ms, never observed in deep bin 1.
        let w2_shallow = step(1, 2, 1_024);
        let w2_key = super::Key::from_step(&w2_shallow);
        costs.observe(&w2_shallow, timing(20_000_000));
        costs.observe(&w2_shallow, timing(20_000_000));

        // Wider w4 confirmed in deep bin 1 at 12ms -> clamps narrower w2's unmeasured deep bin down to 12ms.
        let w4_deep = step(3, 4, 80_000);
        costs.observe(&w4_deep, timing(12_000_000));
        costs.observe(&w4_deep, timing(12_000_000));

        // Must report observed_at_ns = None (seeded prior), NOT Some(0), and stay Stale.
        assert_eq!(
            costs.observation_for_spec_bin(w2_key, 1),
            Some((12_000_000, None, false))
        );
        assert!(!costs.is_fresh_for_spec_bin(w2_key, 1));
        // Shallow bin 0 remains intact with its real live observation timestamp.
        assert_eq!(
            costs.observation_for_spec_bin(w2_key, 0),
            Some((20_000_000, Some(10_000_000), true))
        );
    }

    #[test]
    fn borrowed_context_slope_caps_theta2_and_preserves_measured_deep_anchor() {
        const MS: u64 = 1_000_000;
        let graphs = vec![
            make_test_graph("p4096", GraphKind::Prefill, 1, 4096),
            make_test_graph("p8192", GraphKind::Prefill, 1, 8192),
        ];
        let step_at = |kind, cap, work, pos| ScheduledStep {
            draft_tokens: 0,
            kind,
            batch_capacity: 1,
            token_capacity: cap,
            packed_token_capacity: 0,
            mixed: None,
            lanes: vec![super::super::ScheduledLane {
                request: super::super::RequestHandle { slot: 0, generation: 1 },
                start_position: pos,
                tokens: work,
            }],
            requires_feedback: false,
        };

        let mut costs = ActionCosts::prepared(&graphs, 1).unwrap();
        costs.advance_to(1_000_000_000, 30_000_000_000);
        // p8192 learns theta2(8192) = 0.8 ms per 4K (0.4 ms per 4K when scaled to 4096):
        // 20 ms at pos=0, 45.6 ms at pos=131_072 (h = 32 -> 25.6 ms / 32 = 0.8 ms).
        costs.observe(&step_at(GraphKind::Prefill, 8192, 8192, 0), make_test_timing(20 * MS));
        costs.observe(
            &step_at(GraphKind::Prefill, 8192, 8192, 131_072),
            make_test_timing(45_600_000),
        );
        // p4096 measured once at deep context: 12 ms at u = 1.0, start_position = 131_072 (h = 32).
        // Uncapped borrowed shift = 0.4 ms * 32 = 12.8 ms > 0.75 * 12 ms = 9 ms.
        costs.observe(
            &step_at(GraphKind::Prefill, 4096, 4096, 131_072),
            make_test_timing(12 * MS),
        );

        let pred = costs
            .prefill_predictor(GraphKind::Prefill, 4096)
            .expect("p4096 predictor must exist");
        assert_eq!(
            pred.predict(4096, 131_072),
            12 * MS,
            "capped borrowed slope must preserve the exact measured deep anchor (12 ms)"
        );
        assert_eq!(
            pred.predict(4096, 0),
            3 * MS,
            "zero-context floor must stay at 0.25 * base_at_umax (3 ms)"
        );
        assert_eq!(
            pred.predict(4096, 262_144),
            21 * MS,
            "deeper context must scale monotonically with the capped slope (3 + 9*2 = 21 ms)"
        );
        assert!(pred.theta[0] >= 0.0);

        // Also verify absorbing the borrowed shift from theta[1] * pos_u_max first (then theta[0])
        // up to 0.75 * base_at_umax: two observations in the same deep context stratum (>= 131_072)
        // keep has_deep_context = false, with theta = [4 ms, 8 ms, 0] at u = 0.5 -> 8 ms,
        // u = 1.0 -> 12 ms (max_shift = 0.75 * 12 = 9 ms; absorbs 8 ms from theta[1] and 1 ms
        // from theta[0], leaving theta' = [3 ms, 0 ms, 9/32 ms]).
        let mut partial_costs = ActionCosts::prepared(&graphs, 1).unwrap();
        partial_costs.advance_to(1_000_000_000, 30_000_000_000);
        partial_costs.observe(
            &step_at(GraphKind::Prefill, 8192, 8192, 0),
            make_test_timing(20 * MS),
        );
        partial_costs.observe(
            &step_at(GraphKind::Prefill, 8192, 8192, 131_072),
            make_test_timing(45_600_000),
        );
        partial_costs.observe(
            &step_at(GraphKind::Prefill, 4096, 2048, 131_072),
            make_test_timing(8 * MS),
        );
        partial_costs.observe(
            &step_at(GraphKind::Prefill, 4096, 4096, 131_072),
            make_test_timing(12 * MS),
        );
        let partial_pred = partial_costs
            .prefill_predictor(GraphKind::Prefill, 4096)
            .expect("p4096 partial+full predictor must exist");
        assert!(partial_pred.theta[0] >= 0.0 && partial_pred.theta[1] >= 0.0);
        assert_eq!(
            partial_pred.predict(4096, 131_072),
            12 * MS,
            "capped borrowed slope must preserve the exact measured deep anchor (12 ms)"
        );
        assert_eq!(
            partial_pred.predict(4096, 0),
            3 * MS,
            "capped zero-context prediction must equal 0.25 * base_at_umax (3 ms)"
        );
        assert_eq!(
            partial_pred.predict(4096, 262_144),
            21 * MS,
            "deeper context must scale monotonically beyond the measured deep anchor (3 + 9*2 = 21 ms)"
        );
    }

    #[test]
    fn single_stratum_theta0_zero_and_multi_position_fits_never_collapse_or_zero_borrowed_slope() {
        const MS: u64 = 1_000_000;
        let graphs = vec![
            make_test_graph("p8192", GraphKind::Prefill, 1, 8192),
            make_test_graph("p4096", GraphKind::Prefill, 1, 4096),
        ];
        let step_at = |cap, work, pos| ScheduledStep {
            draft_tokens: 0,
            kind: GraphKind::Prefill,
            batch_capacity: 1,
            token_capacity: cap,
            packed_token_capacity: 0,
            mixed: None,
            lanes: vec![super::super::ScheduledLane {
                request: super::super::RequestHandle { slot: 0, generation: 1 },
                start_position: pos,
                tokens: work,
            }],
            requires_feedback: false,
        };

        // Case 1: proportional single-stratum fill observations select mask = 2 (theta[0] == 0,
        // theta[1] = 8 ms). Borrowing context slope from p8192 must absorb from theta[1] rather
        // than choking on theta[0] == 0, preserving both measured points and scaling deeper context.
        let mut mask2_costs = ActionCosts::prepared(&graphs, 1).unwrap();
        mask2_costs.advance_to(1_000_000_000, 30_000_000_000);
        mask2_costs.observe(&step_at(8192, 8192, 0), make_test_timing(20 * MS));
        // h = 1.0 * 32768 / 4096 = 8.0 => theta2_8192 = 8 ms / 8 = 1.0 ms => borrowed theta2_4096 = 0.5 ms
        mask2_costs.observe(&step_at(8192, 8192, 32_768), make_test_timing(28 * MS));
        // Both points lie in ctx_bin = 1 (4K..32K): exact mask = 2 fit theta = [0, 8 ms, 0].
        mask2_costs.observe(&step_at(4096, 1024, 32_768), make_test_timing(2 * MS));
        mask2_costs.observe(&step_at(4096, 4096, 32_768), make_test_timing(8 * MS));
        let pred_m2 = mask2_costs
            .prefill_predictor(GraphKind::Prefill, 4096)
            .expect("p4096 mask=2 predictor must exist");
        assert!(!pred_m2.has_deep_context());
        assert!(pred_m2.theta[2] > 0.0, "theta[0] == 0 fit must still borrow positive context slope");
        assert_eq!(pred_m2.predict(1024, 32_768), 2 * MS);
        assert_eq!(pred_m2.predict(4096, 32_768), 8 * MS);
        assert_eq!(
            pred_m2.predict(4096, 131_072),
            20 * MS,
            "borrowed slope must scale deeper context (4 + 32 * 0.5 = 20 ms)"
        );

        // Case 2: two fill-bin observations at different positions within one context stratum
        // (ctx_bin = 1: 4K..32K). Previously fit() could choose mask = 4 (theta = [0, 0, theta2]),
        // causing with_borrowed_context_slope to zero theta[2] -> 1 ns everywhere and persist 1 ns.
        let mut single_stratum = ActionCosts::prepared(&graphs, 1).unwrap();
        single_stratum.advance_to(1_000_000_000, 30_000_000_000);
        single_stratum.observe(&step_at(8192, 8192, 0), make_test_timing(20 * MS));
        single_stratum.observe(&step_at(8192, 8192, 32_768), make_test_timing(28 * MS));
        single_stratum.observe(&step_at(4096, 1024, 4_096), make_test_timing(1 * MS));
        single_stratum.observe(&step_at(4096, 4096, 16_384), make_test_timing(16 * MS));

        let pred_ss = single_stratum
            .prefill_predictor(GraphKind::Prefill, 4096)
            .expect("p4096 single-stratum predictor must exist");
        assert!(!pred_ss.has_deep_context());
        assert!(
            pred_ss.theta[0] + pred_ss.theta[1] > 0.0,
            "single-stratum fit must never collapse base theta[0..2] to zero"
        );
        let dur_zero = single_stratum
            .prefill_duration(GraphKind::Prefill, 4096, 4096, 0)
            .expect("p4096 zero-context duration must exist");
        let dur_16k = single_stratum
            .prefill_duration(GraphKind::Prefill, 4096, 4096, 16_384)
            .expect("p4096 16k duration must exist");
        let dur_128k = single_stratum
            .prefill_duration(GraphKind::Prefill, 4096, 4096, 131_072)
            .expect("p4096 128k duration must exist");
        assert!(
            dur_zero >= 2 * MS,
            "zero-context prediction must stay positive and realistic, got {dur_zero} ns"
        );
        assert!(
            dur_16k >= 4 * MS && dur_128k > dur_16k,
            "single-stratum relative-error NNLS fit (80/17 ms = 4.71 ms at 16k) must remain anchored and grow with context: 16k={dur_16k}, 128k={dur_128k}"
        );
        let saved = single_stratum.retained_durations();
        let p4096_saved = saved
            .iter()
            .find(|r| r.key == "Prefill:1:0:4096:0:0")
            .expect("p4096 must be persisted");
        assert!(
            p4096_saved.nanos >= 1 * MS,
            "persisted zero-context estimate must never collapse to 1 ns, got {:?}",
            p4096_saved
        );
    }

    #[test]
    fn terminal_prefill_deep_observation_persists_and_recovers_borrowed_prefill_slope_after_restart() {
        const MS: u64 = 1_000_000;
        let graphs = vec![
            make_test_graph("p4096", GraphKind::Prefill, 1, 4096),
            make_test_graph("t1024", GraphKind::TerminalPrefill, 1, 1024),
            make_test_graph("s1024", GraphKind::ScoredPrefill, 1, 1024),
        ];
        let step_at = |kind, cap, pos| ScheduledStep {
            draft_tokens: 0,
            kind,
            batch_capacity: 1,
            token_capacity: cap,
            packed_token_capacity: 0,
            mixed: None,
            lanes: vec![super::super::ScheduledLane {
                request: super::super::RequestHandle { slot: 0, generation: 1 },
                start_position: pos,
                tokens: cap,
            }],
            requires_feedback: false,
        };

        let mut src = ActionCosts::prepared(&graphs, 1).unwrap();
        src.advance_to(1_000_000_000, 30_000_000_000);
        // Prefill(4096) learns theta2(4096) = 1.5 ms per 4K (40 ms at pos=0, 64 ms at pos=65_536, h=16).
        // Scaled to capacity 1024: theta2(1024) = 0.375 ms per 4K -> 6 ms shift at pos=65_536.
        src.observe(&step_at(GraphKind::Prefill, 4096, 0), make_test_timing(40 * MS));
        src.observe(&step_at(GraphKind::Prefill, 4096, 65_536), make_test_timing(64 * MS));
        // TerminalPrefill(1024) runs once at deep context (12 ms at pos=65_536) with no larger
        // TerminalPrefill peer; runtime and persistence must both borrow Prefill(4096)'s slope.
        src.observe(&step_at(GraphKind::TerminalPrefill, 1024, 65_536), make_test_timing(12 * MS));
        // ScoredPrefill(1024) must remain isolated and never borrow Prefill(4096)'s slope.
        src.observe(&step_at(GraphKind::ScoredPrefill, 1024, 65_536), make_test_timing(12 * MS));

        assert_eq!(src.prefill_duration(GraphKind::TerminalPrefill, 1024, 1024, 0), Some(6 * MS));
        assert_eq!(
            src.prefill_duration(GraphKind::TerminalPrefill, 1024, 1024, 65_536),
            Some(12 * MS)
        );
        assert_eq!(
            src.prefill_duration(GraphKind::ScoredPrefill, 1024, 1024, 65_536),
            Some(12 * MS)
        );
        assert_eq!(src.prefill_duration(GraphKind::ScoredPrefill, 1024, 1024, 0), Some(12 * MS));

        let saved = src.retained_durations();
        let t1024_saved = saved
            .iter()
            .find(|r| r.key == "TerminalPrefill:1:0:1024:0:0")
            .expect("TerminalPrefill(1024) must be persisted");
        assert_eq!(t1024_saved.nanos, 6 * MS);
        assert_eq!(t1024_saved.prefill_context_slope_ns, None);

        // Warm restart: TerminalPrefill(1024) must borrow Prefill(4096)'s restored slope so deep
        // predictions recover 12 ms (and 18 ms at 128K) both before and after the 30 s TTL.
        let mut dst = ActionCosts::prepared(&graphs, 1).unwrap();
        assert_eq!(dst.restore_durations(&saved).unwrap(), 3);
        for now_ns in [1_000_000_000u64, 35_000_000_000u64] {
            dst.advance_to(now_ns, 30_000_000_000);
            assert_eq!(
                dst.prefill_duration(GraphKind::TerminalPrefill, 1024, 1024, 0),
                Some(6 * MS),
                "TerminalPrefill(1024) shallow duration after restart at {now_ns} ns"
            );
            assert_eq!(
                dst.prefill_duration(GraphKind::TerminalPrefill, 1024, 1024, 65_536),
                Some(12 * MS),
                "TerminalPrefill(1024) must recover 12 ms deep duration via Prefill slope fallback at {now_ns} ns"
            );
            assert_eq!(
                dst.prefill_duration(GraphKind::TerminalPrefill, 1024, 1024, 131_072),
                Some(18 * MS),
                "TerminalPrefill(1024) must continue scaling past 64K at {now_ns} ns"
            );
            assert_eq!(
                dst.prefill_duration(GraphKind::ScoredPrefill, 1024, 1024, 65_536),
                Some(12 * MS),
                "ScoredPrefill must remain isolated from Prefill slope borrowing"
            );
        }
        assert_eq!(dst.retained_durations(), saved);
    }

    #[test]
    fn restored_speculative_priors_enter_single_sample_and_discard_cold_start_spike() {
        const MS: u64 = 1_000_000;
        let make = |name: &str, drafts, width| GraphDescriptor {
            name: name.into(),
            kind: GraphKind::Speculative,
            sampling_mode: SamplingMode::General,
            confidence_width: drafts,
            draft_tokens: drafts,
            handle: 1,
            batch_capacity: 8,
            token_capacity: width,
            packed_token_capacity: 8 * width,
            prefill_capacity: 0,
            estimated_duration_ns: 0,
            input_bindings: vec![],
            tuned_bindings: vec![],
            output_bindings: vec![],
            grammar_delivery: false,
        };
        let graphs = vec![make("w2", 1, 2), make("w4", 3, 4)];
        let step = |drafts, width, pos| ScheduledStep {
            draft_tokens: drafts,
            kind: GraphKind::Speculative,
            batch_capacity: 8,
            token_capacity: width,
            packed_token_capacity: 8 * width,
            mixed: None,
            lanes: (0..8)
                .map(|slot| super::super::ScheduledLane {
                    request: super::super::RequestHandle { slot, generation: 1 },
                    start_position: pos,
                    tokens: width,
                })
                .collect(),
            requires_feedback: false,
        };

        let mut src = ActionCosts::prepared(&graphs, 8).unwrap();
        src.advance_to(1_000, 30_000_000_000);
        // Shallow (bin 0): w2 = 20ms, w4 = 25ms. Deep (bin 1): w2 = 30ms, w4 = 40ms.
        for (drafts, width, pos, ns) in [
            (1, 2, 1_024, 20 * MS),
            (3, 4, 1_024, 25 * MS),
            (1, 2, 80_000, 30 * MS),
            (3, 4, 80_000, 40 * MS),
        ] {
            src.observe(&step(drafts, width, pos), make_test_timing(ns));
            src.observe(&step(drafts, width, pos), make_test_timing(ns));
        }
        let saved = src.retained_durations();

        let mut dst = ActionCosts::prepared(&graphs, 8).unwrap();
        assert_eq!(dst.restore_durations(&saved).unwrap(), 2);
        dst.advance_to(1_000, 30_000_000_000);

        let w2_shallow = step(1, 2, 1_024);
        let w4_shallow = step(3, 4, 1_024);
        let w4_deep = step(3, 4, 80_000);
        let w2_key = super::Key::from_step(&w2_shallow);
        let w4_key = super::Key::from_step(&w4_shallow);

        // Restored priors stay Unmeasured + seeded (not StaleSingleSample) and stale.
        for key in [w2_key, w4_key] {
            let entry = dst.entry(key).unwrap();
            assert_eq!(entry.state, super::ObservationState::Unmeasured);
            assert_eq!(
                [entry.spec_bins[0].state, entry.spec_bins[1].state],
                [super::ObservationState::Unmeasured; 2]
            );
            assert!(entry.seeded);
            assert_eq!([entry.spec_bins[0].seeded, entry.spec_bins[1].seeded], [true, true]);
            assert!(!dst.is_fresh_for_spec_bin(key, 0));
            assert!(!dst.is_fresh_for_spec_bin(key, 1));
        }

        // Shallow bin 0: first live replay of w4 has a 15ms cold-start spike (divergent from
        // restored 25ms prior). The uniform two-step confirmation holds 25ms (stale, Unmeasured)
        // and must NOT clamp w2 prematurely.
        dst.observe(&w4_shallow, make_test_timing(15 * MS));
        assert_eq!(dst.entry(w4_key).unwrap().spec_bins[0].state, super::ObservationState::Unmeasured);
        assert!(!dst.is_fresh_for_spec_bin(w4_key, 0));
        assert_eq!(dst.speculative_duration_for_bin(0, 8, 4), Some(25 * MS));
        assert_eq!(
            dst.speculative_duration_for_bin(0, 8, 2),
            Some(20 * MS),
            "unconfirmed first replay after restore must not fire mark_cold_siblings_stale prematurely"
        );
        // Follow-up replay at steady 5ms (5*4 < 15*3) must discard the 15ms cold spike, confirm at 5ms,
        // and only now clamp restored narrower sibling w2 down to 5ms.
        dst.observe(&w4_shallow, make_test_timing(5 * MS));
        assert_eq!(dst.entry(w4_key).unwrap().spec_bins[0].state, super::ObservationState::Confirmed);
        assert_eq!(
            dst.speculative_duration_for_bin(0, 8, 4),
            Some(5 * MS),
            "cold-start first replay >25% slower than sample 2 must be discarded instead of averaged into median"
        );
        assert_eq!(dst.speculative_duration_for_bin(0, 8, 2), Some(5 * MS));
        assert_eq!(dst.observation_for_spec_bin(w2_key, 0), Some((5 * MS, None, false)));

        // Deep bin 1: identical protection on restored deep prior (w4=40ms, w2=30ms).
        dst.observe(&w4_deep, make_test_timing(24 * MS));
        assert_eq!(dst.entry(w4_key).unwrap().spec_bins[1].state, super::ObservationState::Unmeasured);
        assert!(!dst.is_fresh_for_spec_bin(w4_key, 1));
        assert_eq!(dst.speculative_duration_for_bin(1, 8, 4), Some(40 * MS));
        assert_eq!(
            dst.speculative_duration_for_bin(1, 8, 2),
            Some(30 * MS),
            "deep unconfirmed first replay after restore must not clamp w2 prematurely"
        );
        dst.observe(&w4_deep, make_test_timing(8 * MS));
        assert_eq!(dst.entry(w4_key).unwrap().spec_bins[1].state, super::ObservationState::Confirmed);
        assert_eq!(dst.speculative_duration_for_bin(1, 8, 4), Some(8 * MS));
        assert_eq!(dst.speculative_duration_for_bin(1, 8, 2), Some(8 * MS));
        assert_eq!(dst.observation_for_spec_bin(w2_key, 1), Some((8 * MS, None, false)));

        // Verify an isolated 10x upward startup spike on restored w4 holds 25ms and recovers on
        // the normal follow-up replay without poisoning the baseline.
        let mut spike_dst = ActionCosts::prepared(&graphs, 8).unwrap();
        assert_eq!(spike_dst.restore_durations(&saved).unwrap(), 2);
        spike_dst.advance_to(1_000, 30_000_000_000);
        spike_dst.observe(&w4_shallow, make_test_timing(250 * MS));
        assert!(!spike_dst.is_fresh_for_spec_bin(w4_key, 0));
        assert_eq!(spike_dst.speculative_duration_for_bin(0, 8, 4), Some(25 * MS));
        spike_dst.observe(&w4_shallow, make_test_timing(25 * MS));
        assert!(spike_dst.is_fresh_for_spec_bin(w4_key, 0));
        assert_eq!(spike_dst.speculative_duration_for_bin(0, 8, 4), Some(25 * MS));

        // Also verify an unconfirmed replay of restored w2 stays stale, gets clamped once wider
        // w4 confirms faster, and preserves 3-anchor spike protection against a post-clamp 10x spike.
        let mut dst2 = ActionCosts::prepared(&graphs, 8).unwrap();
        assert_eq!(dst2.restore_durations(&saved).unwrap(), 2);
        dst2.advance_to(1_000, 30_000_000_000);
        dst2.observe(&w2_shallow, make_test_timing(18 * MS));
        assert!(!dst2.is_fresh_for_spec_bin(w2_key, 0));
        dst2.observe(&w4_shallow, make_test_timing(5 * MS));
        dst2.observe(&w4_shallow, make_test_timing(5 * MS));
        assert!(!dst2.is_fresh_for_spec_bin(w2_key, 0));
        assert_eq!(dst2.speculative_duration_for_bin(0, 8, 2), Some(5 * MS));
        dst2.observe(&w2_shallow, make_test_timing(50 * MS));
        assert!(!dst2.is_fresh_for_spec_bin(w2_key, 0));
        assert_eq!(dst2.speculative_duration_for_bin(0, 8, 2), Some(5 * MS));
        dst2.observe(&w2_shallow, make_test_timing(5 * MS));
        assert!(dst2.is_fresh_for_spec_bin(w2_key, 0));
        assert_eq!(dst2.speculative_duration_for_bin(0, 8, 2), Some(5 * MS));
    }

    #[test]
    fn sibling_clamped_unmeasured_and_expired_bins_preserve_single_sample_cold_spike_guard() {
        const MS: u64 = 1_000_000;
        const TTL: u64 = 30_000_000_000;
        let make = |name: &str, drafts, width| GraphDescriptor {
            name: name.into(),
            kind: GraphKind::Speculative,
            sampling_mode: SamplingMode::General,
            confidence_width: drafts,
            draft_tokens: drafts,
            handle: 1,
            batch_capacity: 8,
            token_capacity: width,
            packed_token_capacity: 8 * width,
            prefill_capacity: 0,
            estimated_duration_ns: 0,
            input_bindings: vec![],
            tuned_bindings: vec![],
            output_bindings: vec![],
            grammar_delivery: false,
        };
        let graphs = vec![make("w2", 1, 2), make("w4", 3, 4), make("w6", 5, 6)];
        let step = |drafts, width, pos| ScheduledStep {
            draft_tokens: drafts,
            kind: GraphKind::Speculative,
            batch_capacity: 8,
            token_capacity: width,
            packed_token_capacity: 8 * width,
            mixed: None,
            lanes: (0..8)
                .map(|slot| super::super::ScheduledLane {
                    request: super::super::RequestHandle { slot, generation: 1 },
                    start_position: pos,
                    tokens: width,
                })
                .collect(),
            requires_feedback: false,
        };
        let w2_shallow = step(1, 2, 1_024);
        let w4_shallow = step(3, 4, 1_024);
        let w6_shallow = step(5, 6, 1_024);
        let w4_deep = step(3, 4, 80_000);
        let w6_deep = step(5, 6, 80_000);
        let w2_key = super::Key::from_step(&w2_shallow);
        let w4_key = super::Key::from_step(&w4_shallow);

        // 1. Unmeasured deep bin (bin 1) clamped by a faster confirmed wider sibling (w6).
        let mut costs = ActionCosts::prepared(&graphs, 8).unwrap();
        costs.advance_to(1_000, TTL);
        costs.observe(&w2_shallow, make_test_timing(20 * MS));
        costs.observe(&w2_shallow, make_test_timing(20 * MS));
        costs.observe(&w4_shallow, make_test_timing(22 * MS));
        costs.observe(&w4_shallow, make_test_timing(22 * MS));
        // Confirm w6 in deep bin 1 at 18ms -> clamps unmeasured deep bins of w2 and w4 to 18ms.
        costs.observe(&w6_deep, make_test_timing(18 * MS));
        costs.observe(&w6_deep, make_test_timing(18 * MS));
        assert_eq!(costs.observation_for_spec_bin(w4_key, 1), Some((18 * MS, None, false)));
        assert_eq!(costs.entry(w4_key).unwrap().spec_bins[1].state, super::ObservationState::Unmeasured);
        assert!(costs.entry(w4_key).unwrap().spec_bins[1].seeded);

        // Slow first live deep replay of w4 at 16ms enters SingleSample and does NOT clamp w2 (18ms).
        costs.observe(&w4_deep, make_test_timing(16 * MS));
        assert_eq!(costs.entry(w4_key).unwrap().spec_bins[1].state, super::ObservationState::SingleSample);
        assert_eq!(costs.speculative_duration_for_bin(1, 8, 2), Some(18 * MS));
        // Faster follow-up replay at 6ms (6*4 < 16*3) discards 16ms spike -> 6ms Confirmed, clamps w2.
        costs.observe(&w4_deep, make_test_timing(6 * MS));
        assert_eq!(costs.entry(w4_key).unwrap().spec_bins[1].state, super::ObservationState::Confirmed);
        assert_eq!(costs.speculative_duration_for_bin(1, 8, 4), Some(6 * MS));
        assert_eq!(costs.speculative_duration_for_bin(1, 8, 2), Some(6 * MS));

        // 2. TTL-expired shallow bin (bin 0) clamped by a faster confirmed wider sibling (w6).
        let mut expired = ActionCosts::prepared(&graphs, 8).unwrap();
        expired.advance_to(1_000, TTL);
        expired.observe(&w2_shallow, make_test_timing(25 * MS));
        expired.observe(&w2_shallow, make_test_timing(25 * MS));
        expired.observe(&w4_shallow, make_test_timing(28 * MS));
        expired.observe(&w4_shallow, make_test_timing(28 * MS));

        // Expire w2 and w4 past TTL, then confirm w6 at 20ms.
        expired.advance_to(TTL + 10_000, TTL);
        expired.observe(&w6_shallow, make_test_timing(20 * MS));
        expired.observe(&w6_shallow, make_test_timing(20 * MS));
        // Clamping an expired bin must mark it seeded (observed_at_ns = None, NOT old 1_000) and Unmeasured.
        assert_eq!(expired.observation_for_spec_bin(w4_key, 0), Some((20 * MS, None, false)));
        assert_eq!(expired.entry(w4_key).unwrap().spec_bins[0].state, super::ObservationState::Unmeasured);
        assert!(expired.entry(w4_key).unwrap().spec_bins[0].seeded);
        assert!(expired.entry(w4_key).unwrap().seeded);

        // Slow first live replay after TTL-expired clamp enters SingleSample without clamping w2 (20ms).
        expired.observe(&w4_shallow, make_test_timing(16 * MS));
        assert_eq!(expired.entry(w4_key).unwrap().spec_bins[0].state, super::ObservationState::SingleSample);
        assert_eq!(expired.speculative_duration_for_bin(0, 8, 2), Some(20 * MS));
        // Faster follow-up replay at 6ms discards 16ms spike -> 6ms Confirmed and clamps w2 to 6ms.
        expired.observe(&w4_shallow, make_test_timing(6 * MS));
        assert_eq!(expired.entry(w4_key).unwrap().spec_bins[0].state, super::ObservationState::Confirmed);
        assert_eq!(expired.speculative_duration_for_bin(0, 8, 4), Some(6 * MS));
        assert_eq!(expired.speculative_duration_for_bin(0, 8, 2), Some(6 * MS));

        // 3. Live in-TTL StaleSingleSample promotes on recheck within TTL, but NOT after TTL expiry.
        let mut stale_ttl = ActionCosts::prepared(&graphs, 8).unwrap();
        stale_ttl.advance_to(1_000, TTL);
        stale_ttl.observe(&w2_shallow, make_test_timing(20 * MS));
        stale_ttl.observe(&w4_shallow, make_test_timing(12 * MS));
        stale_ttl.observe(&w4_shallow, make_test_timing(12 * MS));
        assert_eq!(
            stale_ttl.entry(w2_key).unwrap().spec_bins[0].state,
            super::ObservationState::StaleSingleSample
        );
        // Immediate recheck within TTL promotes directly to Confirmed and drops old 20ms sample.
        stale_ttl.observe(&w2_shallow, make_test_timing(10 * MS));
        assert_eq!(
            stale_ttl.entry(w2_key).unwrap().spec_bins[0].state,
            super::ObservationState::Confirmed
        );
        assert_eq!(stale_ttl.speculative_duration_for_bin(0, 8, 2), Some(10 * MS));

        // Repeat, but let TTL expire before re-observing: must start fresh as SingleSample.
        let mut stale_expired = ActionCosts::prepared(&graphs, 8).unwrap();
        stale_expired.advance_to(1_000, TTL);
        stale_expired.observe(&w2_shallow, make_test_timing(20 * MS));
        stale_expired.observe(&w4_shallow, make_test_timing(12 * MS));
        stale_expired.observe(&w4_shallow, make_test_timing(12 * MS));
        assert_eq!(
            stale_expired.entry(w2_key).unwrap().spec_bins[0].state,
            super::ObservationState::StaleSingleSample
        );
        stale_expired.advance_to(TTL + 10_000, TTL);
        stale_expired.observe(&w2_shallow, make_test_timing(16 * MS));
        assert_eq!(
            stale_expired.entry(w2_key).unwrap().spec_bins[0].state,
            super::ObservationState::SingleSample
        );
        stale_expired.observe(&w2_shallow, make_test_timing(5 * MS));
        assert_eq!(
            stale_expired.entry(w2_key).unwrap().spec_bins[0].state,
            super::ObservationState::Confirmed
        );
        assert_eq!(stale_expired.speculative_duration_for_bin(0, 8, 2), Some(5 * MS));
    }

    #[test]
    fn confirmed_speculative_bin_requires_followup_before_accepting_post_ttl_spike() {
        const MS: u64 = 1_000_000;
        const TTL: u64 = 30_000_000_000;
        let graphs = vec![GraphDescriptor {
            name: "spec1x8".into(),
            kind: GraphKind::Speculative,
            sampling_mode: SamplingMode::General,
            confidence_width: 7,
            draft_tokens: 7,
            handle: 1,
            batch_capacity: 1,
            token_capacity: 8,
            packed_token_capacity: 8,
            prefill_capacity: 0,
            estimated_duration_ns: 0,
            input_bindings: vec![],
            tuned_bindings: vec![],
            output_bindings: vec![],
            grammar_delivery: false,
        }];
        let mut costs = ActionCosts::prepared(&graphs, 8).unwrap();
        let step = ScheduledStep {
            kind: GraphKind::Speculative,
            batch_capacity: 1,
            draft_tokens: 7,
            token_capacity: 8,
            packed_token_capacity: 8,
            mixed: None,
            requires_feedback: true,
            lanes: vec![super::super::ScheduledLane {
                request: super::super::RequestHandle { slot: 0, generation: 1 },
                start_position: 1_024,
                tokens: 8,
            }],
        };
        let key = super::Key::from_step(&step);
        costs.advance_to(1_000, TTL);
        costs.observe(&step, make_test_timing(28 * MS));
        costs.observe(&step, make_test_timing(28 * MS));
        costs.observe(&step, make_test_timing(28 * MS));
        assert_eq!(costs.entry(key).unwrap().spec_bins[0].state, super::ObservationState::Confirmed);
        assert_eq!(costs.speculative_duration_for_bin(0, 1, 8), Some(28 * MS));

        // After TTL expiry, an isolated out-of-band spike retains 28 ms, stays stale for
        // follow-up confirmation, and advances last_attempt_ns while leaving `spec_bin_state`
        // as `Confirmed`.
        costs.advance_to(TTL + 2_000, TTL);
        costs.observe(&step, make_test_timing(40 * MS));
        assert_eq!(costs.entry(key).unwrap().spec_bins[0].state, super::ObservationState::Confirmed);
        assert!(!costs.is_fresh_for_spec_bin(key, 0));
        assert_eq!(costs.refresh_order(key), TTL + 2_000);
        assert_eq!(costs.speculative_duration_for_bin(0, 1, 8), Some(28 * MS));

        // A sustained slowdown confirms cleanly on the immediately following replay.
        costs.observe(&step, make_test_timing(40 * MS));
        assert_eq!(costs.entry(key).unwrap().spec_bins[0].state, super::ObservationState::Confirmed);
        assert!(costs.is_fresh_for_spec_bin(key, 0));
        assert_eq!(costs.speculative_duration_for_bin(0, 1, 8), Some(40 * MS));
    }

    #[test]
    fn post_ttl_partial_prefill_caps_extrapolation_at_prior_full_baseline_and_preserves_persistence() {
        const MS: u64 = 1_000_000;
        const TTL: u64 = 30_000_000_000;
        let graphs = vec![
            make_test_graph("p256", GraphKind::Prefill, 1, 256),
            make_test_graph("t4096", GraphKind::TerminalPrefill, 1, 4096),
        ];
        let step = |kind, cap, work| ScheduledStep {
            draft_tokens: 0,
            kind,
            batch_capacity: 1,
            token_capacity: cap,
            packed_token_capacity: 0,
            mixed: None,
            lanes: vec![super::super::ScheduledLane {
                request: super::super::RequestHandle { slot: 0, generation: 1 },
                start_position: 0,
                tokens: work,
            }],
            requires_feedback: true,
        };

        let mut costs = ActionCosts::prepared(&graphs, 1).unwrap();
        costs.advance_to(1_000, TTL);

        // Case 1: Narrow partial-only observation without any prior full baseline must not persist
        // its zero-intercept upward extrapolation to the cost cache.
        costs.observe(&step(GraphKind::Prefill, 256, 128), make_test_timing(82 * MS));
        assert_eq!(costs.prefill_duration(GraphKind::Prefill, 256, 128, 0), Some(82 * MS));
        assert_eq!(costs.prefill_duration(GraphKind::Prefill, 256, 256, 0), Some(164 * MS));
        let saved_partial_only = costs.retained_durations();
        let p256_partial = saved_partial_only
            .iter()
            .find(|r| r.key == "Prefill:1:0:256:0:0")
            .unwrap();
        assert_eq!(
            p256_partial.nanos, 0,
            "narrow partial-only extrapolation must not persist as a full-chunk prior"
        );

        // Case 2: Once a full baseline is established, a post-TTL partial fill consistent with it
        // caps upward extrapolation at the prior full baseline and persists that baseline.
        costs.observe(&step(GraphKind::Prefill, 256, 256), make_test_timing(84 * MS));
        costs.observe(&step(GraphKind::TerminalPrefill, 4096, 4096), make_test_timing(556 * MS));
        costs.advance_to(TTL + 2_000, TTL);
        costs.observe(&step(GraphKind::Prefill, 256, 128), make_test_timing(82 * MS));
        costs.observe(&step(GraphKind::TerminalPrefill, 4096, 1024), make_test_timing(386 * MS));
        assert_eq!(costs.prefill_duration(GraphKind::Prefill, 256, 128, 0), Some(82 * MS));
        assert_eq!(costs.prefill_duration(GraphKind::Prefill, 256, 256, 0), Some(84 * MS));
        assert_eq!(costs.prefill_duration(GraphKind::TerminalPrefill, 4096, 1024, 0), Some(386 * MS));
        assert_eq!(costs.prefill_duration(GraphKind::TerminalPrefill, 4096, 4096, 0), Some(556 * MS));

        let saved_after_ttl = costs.retained_durations();
        let p256_saved = saved_after_ttl
            .iter()
            .find(|r| r.key == "Prefill:1:0:256:0:0")
            .unwrap();
        let t4096_saved = saved_after_ttl
            .iter()
            .find(|r| r.key == "TerminalPrefill:1:0:4096:0:0")
            .unwrap();
        assert_eq!(p256_saved.nanos, 84 * MS);
        assert_eq!(t4096_saved.nanos, 556 * MS);

        // Case 3: Extrapolation extends continuously above the prior full baseline instead of
        // jumping discontinuously when a partial sample exceeds `full_cap_nanos` by 1 ms.
        costs.advance_to(2 * TTL + 4_000, TTL);
        costs.observe(&step(GraphKind::Prefill, 256, 128), make_test_timing(84 * MS));
        assert_eq!(costs.prefill_duration(GraphKind::Prefill, 256, 256, 0), Some(84 * MS));
        costs.advance_to(3 * TTL + 6_000, TTL);
        costs.observe(&step(GraphKind::Prefill, 256, 128), make_test_timing(85 * MS));
        assert_eq!(costs.prefill_duration(GraphKind::Prefill, 256, 256, 0), Some(86 * MS));
        costs.advance_to(4 * TTL + 8_000, TTL);
        costs.observe(&step(GraphKind::Prefill, 256, 128), make_test_timing(120 * MS));
        assert_eq!(costs.prefill_duration(GraphKind::Prefill, 256, 256, 0), Some(156 * MS));

        // Case 4: Two low-fill partial strata (fill_bin 0 + fill_bin 1, span >= 0.15) must stay
        // capped at the prior full baseline and must not overwrite persisted `last_measured_full_nanos`
        // either upward (steep secant) or downward (flat pair).
        costs.advance_to(5 * TTL + 10_000, TTL);
        costs.observe(&step(GraphKind::TerminalPrefill, 4096, 128), make_test_timing(150 * MS));
        costs.observe(&step(GraphKind::TerminalPrefill, 4096, 1024), make_test_timing(386 * MS));
        assert_eq!(costs.prefill_duration(GraphKind::TerminalPrefill, 4096, 4096, 0), Some(556 * MS));
        let t4096_steep = costs
            .retained_durations()
            .into_iter()
            .find(|r| r.key == "TerminalPrefill:1:0:4096:0:0")
            .unwrap();
        assert_eq!(t4096_steep.nanos, 556 * MS);

        costs.advance_to(6 * TTL + 12_000, TTL);
        costs.observe(&step(GraphKind::TerminalPrefill, 4096, 128), make_test_timing(150 * MS));
        costs.observe(&step(GraphKind::TerminalPrefill, 4096, 1024), make_test_timing(150 * MS));
        let t4096_flat = costs
            .retained_durations()
            .into_iter()
            .find(|r| r.key == "TerminalPrefill:1:0:4096:0:0")
            .unwrap();
        assert_eq!(t4096_flat.nanos, 556 * MS);
    }

    #[test]
    fn post_ttl_partial_prefill_uses_debiased_deep_context_baseline() {
        const MS: u64 = 1_000_000;
        const TTL: u64 = 30_000_000_000;
        let graphs = vec![
            make_test_graph("p4096", GraphKind::Prefill, 1, 4096),
            make_test_graph("t1024", GraphKind::TerminalPrefill, 1, 1024),
        ];
        let step_at = |kind, cap, work, pos| ScheduledStep {
            draft_tokens: 0,
            kind,
            batch_capacity: 1,
            token_capacity: cap,
            packed_token_capacity: 0,
            mixed: None,
            lanes: vec![super::super::ScheduledLane {
                request: super::super::RequestHandle { slot: 0, generation: 1 },
                start_position: pos,
                tokens: work,
            }],
            requires_feedback: true,
        };

        let mut costs = ActionCosts::prepared(&graphs, 1).unwrap();
        costs.advance_to(1_000, TTL);
        // Prefill(4096) establishes theta2(4096) = 1.5 ms per 4K (6 ms shift for cap=1024 at 64K).
        costs.observe(&step_at(GraphKind::Prefill, 4096, 4096, 0), make_test_timing(40 * MS));
        costs.observe(&step_at(GraphKind::Prefill, 4096, 4096, 65_536), make_test_timing(64 * MS));
        // TerminalPrefill(1024) runs full only at 64K (12 ms -> 6 ms de-biased zero-context baseline).
        costs.observe(
            &step_at(GraphKind::TerminalPrefill, 1024, 1024, 65_536),
            make_test_timing(12 * MS),
        );

        // After TTL expiry, a narrow partial must cap and persist the 6 ms de-biased baseline.
        costs.advance_to(TTL + 2_000, TTL);
        costs.observe(
            &step_at(GraphKind::TerminalPrefill, 1024, 256, 0),
            make_test_timing(5 * MS),
        );
        assert_eq!(costs.prefill_duration(GraphKind::TerminalPrefill, 1024, 1024, 0), Some(6 * MS));
        let t1024_saved = costs
            .retained_durations()
            .into_iter()
            .find(|r| r.key == "TerminalPrefill:1:0:1024:0:0")
            .unwrap();
        assert_eq!(t1024_saved.nanos, 6 * MS);
    }

    #[test]
    fn prefill_predictor_floors_narrow_unanchored_lower_fill_extrapolation() {
        const MS: u64 = 1_000_000;
        const TTL: u64 = 30_000_000_000;
        let graphs = vec![
            make_test_graph("p16384", GraphKind::Prefill, 1, 16384),
            make_test_graph("t16384", GraphKind::TerminalPrefill, 1, 16384),
            make_test_graph("p32768", GraphKind::Prefill, 1, 32768),
            GraphDescriptor {
                grammar_delivery: false,
                output_bindings: vec![],
                name: "m16384".into(),
                kind: GraphKind::Mixed,
                sampling_mode: SamplingMode::General,
                confidence_width: 0,
                draft_tokens: 0,
                handle: 99,
                batch_capacity: 2,
                token_capacity: 1,
                packed_token_capacity: 0,
                prefill_capacity: 16384,
                estimated_duration_ns: 0,
                input_bindings: vec![],
                tuned_bindings: vec![],
            },
        ];
        let step_at = |kind, cap, work, pos| ScheduledStep {
            draft_tokens: 0,
            kind,
            batch_capacity: 1,
            token_capacity: cap,
            packed_token_capacity: 0,
            mixed: None,
            lanes: vec![super::super::ScheduledLane {
                request: super::super::RequestHandle { slot: 0, generation: 1 },
                start_position: pos,
                tokens: work,
            }],
            requires_feedback: true,
        };
        let mixed_step = |work: Option<usize>, pos: u64| ScheduledStep {
            draft_tokens: 0,
            kind: GraphKind::Mixed,
            batch_capacity: 2,
            token_capacity: 1,
            packed_token_capacity: 0,
            mixed: Some(super::super::MixedStep {
                prefill_capacity: 16384,
                prefill_row: work.map(|_| 0),
                speculative: false,
            }),
            lanes: vec![super::super::ScheduledLane {
                request: super::super::RequestHandle { slot: 0, generation: 1 },
                start_position: pos,
                tokens: work.unwrap_or(1),
            }],
            requires_feedback: true,
        };

        let mut costs = ActionCosts::prepared(&graphs, 1).unwrap();
        costs.advance_to(1_000, TTL);

        // Case 1: Near-full narrow span (fill 1.0 at pos=0 and fill 0.916 at pos=16384, landing
        // in distinct context strata with span 0.084 < 0.15) whose affine intercept goes negative
        // under timing noise, so NNLS clamps theta[0] = 0.
        costs.observe(&step_at(GraphKind::TerminalPrefill, 16384, 16384, 0), make_test_timing(262 * MS));
        costs.observe(&step_at(GraphKind::TerminalPrefill, 16384, 15000, 16384), make_test_timing(236_800_000));
        let pred_zero_intercept = costs.prefill_predictor(GraphKind::TerminalPrefill, 16384).unwrap();
        assert_eq!(pred_zero_intercept.theta[0], 0.0, "fixture should trigger zero-intercept NNLS fit");
        let tail_2 = costs.prefill_duration(GraphKind::TerminalPrefill, 16384, 2, 1481).unwrap();
        let at_umin = costs.prefill_duration(GraphKind::TerminalPrefill, 16384, 15000, 0).unwrap();
        let at_full = costs.prefill_duration(GraphKind::TerminalPrefill, 16384, 16384, 0).unwrap();
        let at_zero = costs.prefill_duration(GraphKind::TerminalPrefill, 16384, 0, 0).unwrap();
        assert_eq!(tail_2, at_umin, "narrow-span lower fill must hold continuous at pos_u_min");
        assert!(tail_2 >= 236 * MS && at_zero == 236_800_000, "tail_2={tail_2}, at_zero={at_zero}");
        assert!(at_full > at_umin && at_full <= 262 * MS, "at_full={at_full}, at_umin={at_umin}");
        // Same-capacity sibling interpolation inherits the floored duration.
        assert_eq!(
            costs.interpolated_prefill_duration(GraphKind::Prefill, 16384, 2, 1481),
            Some(at_umin)
        );

        // Case 2: Narrow span across distinct context strata with slight jitter in the opposite
        // direction (positive theta[0]) still holds at the fitted value at pos_u_min instead of
        // dropping to a cliff.
        costs.advance_to(TTL + 2_000, TTL);
        costs.observe(&step_at(GraphKind::TerminalPrefill, 16384, 16384, 0), make_test_timing(262 * MS));
        costs.observe(&step_at(GraphKind::TerminalPrefill, 16384, 15000, 16384), make_test_timing(244 * MS));
        let pred_pos_intercept = costs.prefill_predictor(GraphKind::TerminalPrefill, 16384).unwrap();
        assert!(pred_pos_intercept.theta[0] > 0.0, "fixture should yield positive theta[0]");
        let pos_tail_2 = costs.prefill_duration(GraphKind::TerminalPrefill, 16384, 2, 0).unwrap();
        let pos_at_umin = costs.prefill_duration(GraphKind::TerminalPrefill, 16384, 15000, 0).unwrap();
        assert_eq!(pos_tail_2, pos_at_umin);

        // Case 3: Single-context-stratum narrow span straddling fill_bin 2/3 (0.84 and 0.90 at
        // pos=65536, span 0.06 < 0.15) with a borrowed context slope de-biases the lower floor.
        costs.advance_to(2 * TTL + 4_000, TTL);
        costs.observe(&step_at(GraphKind::Prefill, 32768, 32768, 0), make_test_timing(500 * MS));
        costs.observe(&step_at(GraphKind::Prefill, 32768, 32768, 65_536), make_test_timing(628 * MS));
        costs.observe(&step_at(GraphKind::Prefill, 16384, 14746, 65_536), make_test_timing(236 * MS));
        costs.observe(&step_at(GraphKind::Prefill, 16384, 13762, 65_536), make_test_timing(218 * MS));
        let deep_pred = costs.prefill_predictor(GraphKind::Prefill, 16384).unwrap();
        assert!(!deep_pred.has_deep_context(), "fixture should borrow context slope from 32768");
        let deep_tail_shallow = costs.prefill_duration(GraphKind::Prefill, 16384, 2, 0).unwrap();
        let deep_umin_shallow = costs.prefill_duration(GraphKind::Prefill, 16384, 13762, 0).unwrap();
        let deep_umin_deep = costs.prefill_duration(GraphKind::Prefill, 16384, 13762, 65_536).unwrap();
        assert_eq!(deep_tail_shallow, deep_umin_shallow);
        assert!(
            deep_umin_shallow < deep_umin_deep && deep_umin_shallow > 150 * MS,
            "borrowed context slope should de-bias lower floor: shallow={deep_umin_shallow}, deep={deep_umin_deep}"
        );

        // Case 4: Wide positive-fill span (>= 0.15) leaves the affine model unfloored.
        costs.advance_to(3 * TTL + 6_000, TTL);
        costs.observe(&step_at(GraphKind::Prefill, 16384, 4096, 0), make_test_timing(70 * MS));
        costs.observe(&step_at(GraphKind::Prefill, 16384, 16384, 0), make_test_timing(262 * MS));
        let wide_tail_2 = costs.prefill_duration(GraphKind::Prefill, 16384, 2, 0).unwrap();
        assert!(
            wide_tail_2 > 5 * MS && wide_tail_2 < 10 * MS,
            "wide-span affine intercept must remain unfloored: wide_tail_2={wide_tail_2}"
        );

        // Case 5: Zero-fill-anchored Mixed predictor trusts its measured intercept.
        costs.observe(&mixed_step(None, 0), make_test_timing(10 * MS));
        costs.observe(&mixed_step(Some(15000), 16384), make_test_timing(236_800_000));
        costs.observe(&mixed_step(Some(16384), 0), make_test_timing(262 * MS));
        let mixed_tail_2 = costs.mixed_duration(2, 1, 16384, 2, 0).unwrap();
        assert!(
            mixed_tail_2 >= 9 * MS && mixed_tail_2 < 15 * MS,
            "zero-fill-anchored Mixed fit must remain unfloored: mixed_tail_2={mixed_tail_2}"
        );

        // Case 6: Two closely spaced nonzero-position observations straddling the 32_768 context
        // boundary (`pos = 31_000` in `ctx_bin = 1` and `pos = 34_000` in `ctx_bin = 2`, span
        // 3_000 < 4096 tokens) must not fit a noisy self-identified context slope (`has_deep_context`
        // remains false), keeping base cost, lower-fill floor, and persisted full-chunk baseline
        // near the measured duration and eligible to borrow a real context slope.
        costs.advance_to(4 * TTL + 8_000, TTL);
        costs.observe(&step_at(GraphKind::Prefill, 16384, 16384, 31_000), make_test_timing(280 * MS));
        costs.observe(&step_at(GraphKind::Prefill, 16384, 15000, 34_000), make_test_timing(282 * MS));
        let pred_two_nonzero = costs.prefill_predictor(GraphKind::Prefill, 16384).unwrap();
        assert!(
            !pred_two_nonzero.has_deep_context(),
            "narrow bin-straddling context span (< 4096 tokens) must not self-fit context slope"
        );
        assert!(
            pred_two_nonzero.theta[0] + pred_two_nonzero.theta[1] > 0.0,
            "multi-stratum nonzero-position fit must keep positive base cost: {:?}",
            pred_two_nonzero.theta
        );
        let tail_pos0 = costs.prefill_duration(GraphKind::Prefill, 16384, 2, 0).unwrap();
        let tail_pos1481 = costs.prefill_duration(GraphKind::Prefill, 16384, 2, 1481).unwrap();
        let full_pos0 = costs.prefill_duration(GraphKind::Prefill, 16384, 16384, 0).unwrap();
        assert!(
            tail_pos0 >= 275 * MS && tail_pos1481 >= 275 * MS && full_pos0 >= 275 * MS,
            "narrow bin-straddling span must not collapse at shallow context: tail_pos0={tail_pos0}, tail_pos1481={tail_pos1481}, full_pos0={full_pos0}"
        );
        let p16k_saved = costs
            .retained_durations()
            .into_iter()
            .find(|r| r.key == "Prefill:1:0:16384:0:0")
            .expect("p16384 baseline must be retained");
        // `!has_deep_context()` keeps persistence eligible to de-bias against `p32768`'s
        // retained context slope (~30 ms at pos=31_000 -> ~251 ms) without collapsing to 1 ns.
        assert!(
            p16k_saved.nanos >= 240 * MS && p16k_saved.nanos <= 282 * MS,
            "persisted full-chunk baseline must stay near de-biased 280 ms (not 1 ns), got {:?}",
            p16k_saved
        );

        // Case 7: Well-separated nonzero-position strata (`pos = 31_000` and `pos = 36_000`, span
        // 5_000 >= 4096 tokens) across both the 75% context-share boundary (`~293_270_551 ns`) and
        // the unconstrained zero-intercept threshold (`~297_694_068 ns`) solve the constrained NNLS
        // boundary smoothly without any +/-1 ns cliff or collapse toward 1 ns.
        let mut prev_full_pos0 = None;
        for (idx, t_b_ns) in [293_270_550u64, 293_270_551, 297_694_067, 297_694_068]
            .into_iter()
            .enumerate()
        {
            costs.advance_to((5 + idx as u64) * TTL + 10_000, TTL);
            costs.observe(&step_at(GraphKind::Prefill, 16384, 16384, 31_000), make_test_timing(280 * MS));
            costs.observe(&step_at(GraphKind::Prefill, 16384, 15000, 36_000), make_test_timing(t_b_ns));
            let pred = costs.prefill_predictor(GraphKind::Prefill, 16384).unwrap();
            assert!(pred.has_deep_context(), "t_b_ns={t_b_ns} should identify deep context");
            assert!(!pred.is_constant(), "constrained boundary fit must retain context slope");
            let tail_pos0 = costs.prefill_duration(GraphKind::Prefill, 16384, 2, 0).unwrap();
            let tail_pos1481 = costs.prefill_duration(GraphKind::Prefill, 16384, 2, 1481).unwrap();
            let full_pos0 = costs.prefill_duration(GraphKind::Prefill, 16384, 16384, 0).unwrap();
            assert!(
                tail_pos0 >= 69 * MS && tail_pos1481 >= 69 * MS && full_pos0 >= 69 * MS,
                "t_b_ns={t_b_ns} must preserve >= 25% base cost: theta={:?}, tail_pos0={tail_pos0}, tail_pos1481={tail_pos1481}, full_pos0={full_pos0}",
                pred.theta
            );
            if let Some(prev) = prev_full_pos0 {
                assert!(
                    full_pos0.abs_diff(prev) < 2 * MS,
                    "constrained NNLS boundary must be continuous without cliff: prev={prev}, full_pos0={full_pos0}"
                );
            }
            prev_full_pos0 = Some(full_pos0);
            let saved = costs
                .retained_durations()
                .into_iter()
                .find(|r| r.key == "Prefill:1:0:16384:0:0")
                .expect("p16384 baseline must be retained");
            assert!(
                saved.nanos >= 69 * MS,
                "persisted full-chunk baseline must stay >= 25% of shallowest measurement, got {:?}",
                saved
            );
        }
    }

    #[test]
    fn prefill_predictor_preserves_deep_context_only_slope_on_constrained_boundary() {
        const MS: u64 = 1_000_000;
        const TTL: u64 = 30_000_000_000;
        let graphs = vec![
            make_test_graph("p4096", GraphKind::Prefill, 1, 4096),
            make_test_graph("p8192", GraphKind::Prefill, 1, 8192),
        ];
        let step_at = |cap, work, pos| ScheduledStep {
            draft_tokens: 0,
            kind: GraphKind::Prefill,
            batch_capacity: 1,
            token_capacity: cap,
            packed_token_capacity: 0,
            mixed: None,
            lanes: vec![super::super::ScheduledLane {
                request: super::super::RequestHandle { slot: 0, generation: 1 },
                start_position: pos,
                tokens: work,
            }],
            requires_feedback: true,
        };

        let mut costs = ActionCosts::prepared(&graphs, 1).unwrap();
        costs.advance_to(1_000, TTL);

        // True curve 100 ms + 20 ms/4K observed post-TTL exclusively at 64K (420 ms) and
        // 128K (740 ms). Context share at 64K is 320/420 = 76.2% > 75%, so the constrained NNLS
        // boundary solve activates and preserves the context slope instead of collapsing to a
        // constant ~498 ms predictor.
        costs.observe(&step_at(4096, 4096, 65_536), make_test_timing(420 * MS));
        costs.observe(&step_at(4096, 4096, 131_072), make_test_timing(740 * MS));
        let pred_4k = costs.prefill_predictor(GraphKind::Prefill, 4096).unwrap();
        assert!(pred_4k.has_deep_context());
        assert!(!pred_4k.is_constant(), "deep-context-only fit must not collapse to constant_nanos");
        assert!(
            pred_4k.context_slope_per_token().is_some(),
            "deep-context-only fit must preserve context_slope_per_token"
        );
        let at_0 = costs.prefill_duration(GraphKind::Prefill, 4096, 4096, 0).unwrap();
        let at_64k = costs.prefill_duration(GraphKind::Prefill, 4096, 4096, 65_536).unwrap();
        let at_128k = costs.prefill_duration(GraphKind::Prefill, 4096, 4096, 131_072).unwrap();
        assert!(
            at_0 >= 95 * MS && at_0 <= 115 * MS,
            "zero-context base should stay near 100 ms (not ~498 ms): at_0={at_0}"
        );
        assert!(
            at_64k.abs_diff(420 * MS) < 5 * MS && at_128k.abs_diff(740 * MS) < 5 * MS,
            "deep-context predictions must match observations: at_64k={at_64k}, at_128k={at_128k}"
        );

        // Steeper deep-context-only curve: 8192 at 32K (60 ms) and 128K (200 ms).
        costs.observe(&step_at(8192, 8192, 32_768), make_test_timing(60 * MS));
        costs.observe(&step_at(8192, 8192, 131_072), make_test_timing(200 * MS));
        let pred_8k = costs.prefill_predictor(GraphKind::Prefill, 8192).unwrap();
        assert!(pred_8k.has_deep_context());
        assert!(!pred_8k.is_constant());
        assert!(pred_8k.context_slope_per_token().is_some());
        let at_8k_0 = costs.prefill_duration(GraphKind::Prefill, 8192, 8192, 0).unwrap();
        let at_8k_32k = costs.prefill_duration(GraphKind::Prefill, 8192, 8192, 32_768).unwrap();
        let at_8k_128k = costs.prefill_duration(GraphKind::Prefill, 8192, 8192, 131_072).unwrap();
        assert!(
            at_8k_0 >= 12 * MS && at_8k_0 <= 18 * MS,
            "zero-context base should stay near 15 ms (not ~72 ms): at_8k_0={at_8k_0}"
        );
        assert!(
            at_8k_32k.abs_diff(60 * MS) < 2 * MS && at_8k_128k.abs_diff(200 * MS) < 5 * MS,
            "deep-context predictions must match observations: at_8k_32k={at_8k_32k}, at_8k_128k={at_8k_128k}"
        );
    }

    #[test]
    fn interpolated_prefill_duration_clamps_unanchored_partial_sibling_extrapolation() {
        const MS: u64 = 1_000_000;
        const TTL: u64 = 30_000_000_000;
        let mut packed_4k = make_test_graph("p-b2-w2048-p4096", GraphKind::Prefill, 2, 2048);
        packed_4k.packed_token_capacity = 4096;
        let graphs = vec![
            make_test_graph("d1", GraphKind::Decode, 1, 1),
            make_test_graph("p256", GraphKind::Prefill, 1, 256),
            make_test_graph("p2048", GraphKind::Prefill, 1, 2048),
            make_test_graph("p4096", GraphKind::Prefill, 1, 4096),
            make_test_graph("t4096", GraphKind::TerminalPrefill, 1, 4096),
            make_test_graph("p6144", GraphKind::Prefill, 1, 6144),
            make_test_graph("t8192", GraphKind::TerminalPrefill, 1, 8192),
            packed_4k,
        ];
        let observe_at = |costs: &mut ActionCosts,
                          kind: GraphKind,
                          cap: usize,
                          work: usize,
                          pos: u64,
                          ns: u64| {
            let mut step = make_test_step(kind, 1, cap, work);
            step.lanes[0].start_position = pos;
            costs.observe(&step, make_test_timing(ns));
        };
        let seeded = |samples: &[(GraphKind, usize, usize, u64)]| {
            let mut c = ActionCosts::prepared(&graphs, 1).unwrap();
            c.advance_to(1_000_000_000, TTL);
            for &(kind, cap, work, ns) in samples {
                observe_at(&mut c, kind, cap, work, 0, ns);
            }
            c
        };

        // Case 1: Partial-only sibling (2176/4096 = 406.2 ms -> 764.6 ms uncapped) is clamped by
        // the 2048..8192 bracket across all work (avoiding a 2176 -> 2177 non-monotonic cliff)
        // and excluded as a peer for packed and neighboring queries.
        let mut costs = seeded(&[
            (GraphKind::Decode, 1, 1, 20 * MS),
            (GraphKind::Prefill, 2048, 2048, 195 * MS),
            (GraphKind::TerminalPrefill, 4096, 2176, 406_200_000),
            (GraphKind::TerminalPrefill, 8192, 8192, 720_400_000),
        ]);
        let expected_4k = 195 * MS + (720_400_000 - 195 * MS) * 2048 / 6144;
        let expected_6k = 195 * MS + (720_400_000 - 195 * MS) * 4096 / 6144;
        let c1_1500 = costs.interpolated_prefill_duration(GraphKind::Prefill, 4096, 1500, 0).unwrap();
        let c1_2176 = costs.interpolated_prefill_duration(GraphKind::Prefill, 4096, 2176, 0).unwrap();
        let c1_2177 = costs.interpolated_prefill_duration(GraphKind::Prefill, 4096, 2177, 0).unwrap();
        let c1_4096 = costs.interpolated_prefill_duration(GraphKind::Prefill, 4096, 4096, 0).unwrap();
        assert_eq!((c1_1500, c1_2176, c1_2177, c1_4096), (expected_4k, expected_4k, expected_4k, expected_4k));
        assert!(c1_1500 <= c1_2176 && c1_2176 <= c1_2177 && c1_2177 <= c1_4096);
        assert_eq!(costs.interpolated_packed_prefill_duration(GraphKind::Prefill, 4096, 0), Some(expected_4k));
        assert_eq!(costs.interpolated_prefill_duration(GraphKind::Prefill, 6144, 6144, 0), Some(expected_6k));

        // Slow cold-spike partial sibling (800 ms > 8K 720.4 ms) is also capped across all work.
        let slow_spike = seeded(&[
            (GraphKind::Prefill, 2048, 2048, 195 * MS),
            (GraphKind::TerminalPrefill, 4096, 2176, 800 * MS),
            (GraphKind::TerminalPrefill, 8192, 8192, 720_400_000),
        ]);
        for work in [1500, 2176, 2177, 4096] {
            assert_eq!(
                slow_spike.interpolated_prefill_duration(GraphKind::Prefill, 4096, work, 0),
                Some(expected_4k)
            );
        }

        // Case 2: Near-full sibling (410 ms) and post-TTL retained prior baseline (full_cap_nanos)
        // anchor both direct sibling borrow and peer/packed lookup while zero-context full-chunk
        // base cost stays within full_cap_nanos; post-TTL partial observations that exceed
        // full_cap_nanos (cold spikes or un-de-biased deep-context chunks) lose anchor status and
        // are clamped across all work and excluded from anchored peer interpolation.
        observe_at(&mut costs, GraphKind::TerminalPrefill, 4096, 4096, 0, 410 * MS);
        assert_eq!(costs.interpolated_prefill_duration(GraphKind::Prefill, 4096, 4096, 0), Some(410 * MS));
        costs.advance_to(1_000_000_000 + TTL + 1, TTL);
        observe_at(&mut costs, GraphKind::TerminalPrefill, 4096, 2176, 0, 406_200_000);
        let expected_6k_post_ttl = 410 * MS + (720_400_000 - 410 * MS) * 2048 / 4096;
        assert_eq!(costs.interpolated_prefill_duration(GraphKind::Prefill, 4096, 4096, 0), Some(410 * MS));
        assert_eq!(costs.interpolated_packed_prefill_duration(GraphKind::Prefill, 4096, 0), Some(410 * MS));
        assert_eq!(
            costs.interpolated_prefill_duration(GraphKind::Prefill, 6144, 6144, 0),
            Some(expected_6k_post_ttl)
        );
        // Post-TTL partial spike (2176/4096 @ 800 ms > full_cap_nanos 410 ms): clamped across
        // all work and excluded from anchored_only packed/neighboring peer interpolation.
        costs.advance_to(1_000_000_000 + 2 * TTL + 2, TTL);
        observe_at(&mut costs, GraphKind::TerminalPrefill, 4096, 2176, 0, 800 * MS);
        let spike_pred = costs.prefill_predictor(GraphKind::TerminalPrefill, 4096).unwrap();
        assert_eq!(spike_pred.full_cap_nanos, 410 * MS);
        assert!(!spike_pred.has_full_anchor());
        for work in [1500, 2176, 2177, 4096] {
            assert_eq!(
                costs.interpolated_prefill_duration(GraphKind::Prefill, 4096, work, 0),
                Some(expected_4k)
            );
        }
        assert_eq!(costs.interpolated_packed_prefill_duration(GraphKind::Prefill, 4096, 0), Some(expected_4k));
        assert_eq!(costs.interpolated_prefill_duration(GraphKind::Prefill, 6144, 6144, 0), Some(expected_6k));
        // Post-TTL un-de-biased deep-context partial chunk (1024/4096 @ 500 ms at pos=131_072 >
        // full_cap_nanos 410 ms): loses anchor status and clamps across all work and peer lookup.
        costs.advance_to(1_000_000_000 + 3 * TTL + 3, TTL);
        observe_at(&mut costs, GraphKind::TerminalPrefill, 4096, 1024, 131_072, 500 * MS);
        let deep_partial_pred = costs.prefill_predictor(GraphKind::TerminalPrefill, 4096).unwrap();
        assert_eq!(deep_partial_pred.full_cap_nanos, 410 * MS);
        assert!(!deep_partial_pred.has_full_anchor());
        for work in [512, 1024, 1025, 4096] {
            assert_eq!(
                costs.interpolated_prefill_duration(GraphKind::Prefill, 4096, work, 0),
                Some(expected_4k)
            );
        }
        assert_eq!(costs.interpolated_packed_prefill_duration(GraphKind::Prefill, 4096, 0), Some(expected_4k));
        assert_eq!(costs.interpolated_prefill_duration(GraphKind::Prefill, 6144, 6144, 0), Some(expected_6k));
        // Once a deep-context slope peer de-biases a post-TTL deep-context partial chunk back
        // within full_cap_nanos (450 ms - 64 ms borrowed shift = 386 ms <= 410 ms), both sibling
        // and peer lookups evaluate has_full_anchor() after borrowing and stay consistent.
        let mut debiased = seeded(&[
            (GraphKind::Prefill, 2048, 2048, 195 * MS),
            (GraphKind::TerminalPrefill, 4096, 4096, 410 * MS),
        ]);
        debiased.advance_to(1_000_000_000 + TTL + 1, TTL);
        observe_at(&mut debiased, GraphKind::TerminalPrefill, 8192, 8192, 0, 720 * MS);
        observe_at(&mut debiased, GraphKind::TerminalPrefill, 8192, 8192, 32_768, 848 * MS);
        observe_at(&mut debiased, GraphKind::TerminalPrefill, 4096, 1024, 131_072, 450 * MS);
        assert!(debiased.prefill_predictor(GraphKind::TerminalPrefill, 4096).unwrap().has_full_anchor());
        assert_eq!(debiased.interpolated_prefill_duration(GraphKind::Prefill, 4096, 4096, 0), Some(410 * MS));
        assert_eq!(debiased.interpolated_packed_prefill_duration(GraphKind::Prefill, 4096, 0), Some(410 * MS));
        assert_eq!(
            debiased.interpolated_prefill_duration(GraphKind::Prefill, 6144, 6144, 0),
            Some(410 * MS + (720 * MS - 410 * MS) * 2048 / 4096)
        );

        // Case 3: Tighter unanchored sibling scaling preserves in-range partial timing below the
        // peer chord, stays monotone across 2176 -> 2177 -> 4096, and caps at the peer chord.
        let tighter = seeded(&[
            (GraphKind::Prefill, 2048, 2048, 195 * MS),
            (GraphKind::TerminalPrefill, 4096, 2176, 300 * MS),
            (GraphKind::TerminalPrefill, 8192, 8192, 720_400_000),
        ]);
        let expected_2177 = ((300.0 * MS as f64) * (2177.0 / 2176.0)).round() as u64;
        let expected_2500 = ((300.0 * MS as f64) * (2500.0 / 2176.0)).round() as u64;
        assert!(expected_2500 < expected_4k);
        let c3_2176 = tighter.interpolated_prefill_duration(GraphKind::Prefill, 4096, 2176, 0).unwrap();
        let c3_2177 = tighter.interpolated_prefill_duration(GraphKind::Prefill, 4096, 2177, 0).unwrap();
        let c3_2500 = tighter.interpolated_prefill_duration(GraphKind::Prefill, 4096, 2500, 0).unwrap();
        let c3_4096 = tighter.interpolated_prefill_duration(GraphKind::Prefill, 4096, 4096, 0).unwrap();
        assert_eq!((c3_2176, c3_2177, c3_2500, c3_4096), (300 * MS, expected_2177, expected_2500, expected_4k));
        assert!(c3_2176 <= c3_2177 && c3_2177 <= c3_2500 && c3_2500 <= c3_4096);

        // Case 4: Nearest strictly larger full-anchored peer alone upper-bounds unanchored solo
        // sibling (including slow cold spikes at work <= observed fill), packed exact-capacity
        // fallback, and non-sibling partial-bracket fallback.
        let upper_only = seeded(&[
            (GraphKind::TerminalPrefill, 4096, 2176, 406_200_000),
            (GraphKind::TerminalPrefill, 8192, 8192, 720_400_000),
        ]);
        assert_eq!(upper_only.interpolated_prefill_duration(GraphKind::Prefill, 4096, 2176, 0), Some(406_200_000));
        assert_eq!(upper_only.interpolated_prefill_duration(GraphKind::Prefill, 4096, 4096, 0), Some(720_400_000));
        assert_eq!(upper_only.interpolated_packed_prefill_duration(GraphKind::Prefill, 4096, 0), Some(720_400_000));
        let upper_only_spike = seeded(&[
            (GraphKind::TerminalPrefill, 4096, 2176, 800 * MS),
            (GraphKind::TerminalPrefill, 8192, 8192, 720_400_000),
        ]);
        for work in [1500, 2176, 2177, 4096] {
            assert_eq!(
                upper_only_spike.interpolated_prefill_duration(GraphKind::Prefill, 4096, work, 0),
                Some(720_400_000)
            );
        }
        let partial_bracket = seeded(&[
            (GraphKind::Prefill, 2048, 512, 150 * MS),
            (GraphKind::Prefill, 6144, 1536, 400 * MS),
            (GraphKind::TerminalPrefill, 8192, 8192, 720_400_000),
        ]);
        assert_eq!(
            partial_bracket.interpolated_prefill_duration(GraphKind::Prefill, 4096, 4096, 0),
            Some(720_400_000)
        );

        // Case 5: Without full-anchored peers, unanchored sibling and solo/packed peer fallbacks
        // still return positive estimates rather than None.
        let sib_only = seeded(&[(GraphKind::TerminalPrefill, 4096, 2176, 406_200_000)]);
        let expected_uncapped = (406_200_000.0f64 * (4096.0 / 2176.0)).round() as u64;
        assert_eq!(sib_only.interpolated_prefill_duration(GraphKind::Prefill, 4096, 4096, 0), Some(expected_uncapped));
        let partial_seed = seeded(&[
            (GraphKind::Decode, 1, 1, 20 * MS),
            (GraphKind::Prefill, 256, 128, 80 * MS),
        ]);
        assert_eq!(partial_seed.interpolated_prefill_duration(GraphKind::Prefill, 4096, 4096, 0), Some(2_260 * MS));
        assert_eq!(partial_seed.interpolated_packed_prefill_duration(GraphKind::Prefill, 4096, 0), Some(2_260 * MS));

        // Case 6: Observed packed peer qualifies as a full anchor, clamping an unanchored partial
        // solo sibling across all work and taking precedence over it for packed/neighboring queries.
        let mut with_packed = seeded(&[
            (GraphKind::TerminalPrefill, 4096, 2176, 406_200_000),
            (GraphKind::TerminalPrefill, 8192, 8192, 720_400_000),
        ]);
        let mut packed_step = make_test_step(GraphKind::Prefill, 2, 2048, 4096);
        packed_step.packed_token_capacity = 4096;
        with_packed.observe(&packed_step, make_test_timing(390 * MS));
        let expected_6k_from_packed = 390 * MS + (720_400_000 - 390 * MS) * 2048 / 4096;
        let c6_2176 = with_packed.interpolated_prefill_duration(GraphKind::Prefill, 4096, 2176, 0).unwrap();
        let c6_2177 = with_packed.interpolated_prefill_duration(GraphKind::Prefill, 4096, 2177, 0).unwrap();
        let c6_4096 = with_packed.interpolated_prefill_duration(GraphKind::Prefill, 4096, 4096, 0).unwrap();
        assert_eq!((c6_2176, c6_2177, c6_4096), (390 * MS, 390 * MS, 390 * MS));
        assert!(c6_2176 <= c6_2177 && c6_2177 <= c6_4096);
        assert_eq!(with_packed.interpolated_packed_prefill_duration(GraphKind::Prefill, 4096, 0), Some(390 * MS));
        assert_eq!(
            with_packed.interpolated_prefill_duration(GraphKind::Prefill, 6144, 6144, 0),
            Some(expected_6k_from_packed)
        );

        // Case 7: Deep-context clamping (`start_position > 0`) scales peers with context slope
        // and stays monotone across 2176 -> 2177 -> 4096.
        let mut deep = seeded(&[
            (GraphKind::Prefill, 2048, 2048, 195 * MS),
            (GraphKind::TerminalPrefill, 4096, 2176, 406_200_000),
            (GraphKind::TerminalPrefill, 8192, 8192, 720 * MS),
        ]);
        observe_at(&mut deep, GraphKind::TerminalPrefill, 8192, 8192, 32_768, 848 * MS);
        // TerminalPrefill(8192) grows from 720 ms (pos=0) to 848 ms (pos=32K), and TerminalPrefill(4096)
        // borrows its slope while Prefill(2048) remains unscaled (Prefill does not borrow from
        // TerminalPrefill). Bracket at 32K: 195 ms + (848 - 195) * 2048 / 6144 = 412_666_666 ns.
        let expected_4k_deep = 195 * MS + (848 * MS - 195 * MS) * 2048 / 6144;
        assert_eq!(deep.interpolated_prefill_duration(GraphKind::Prefill, 4096, 4096, 0), Some(370 * MS));
        let c7_2176 = deep.interpolated_prefill_duration(GraphKind::Prefill, 4096, 2176, 32_768).unwrap();
        let c7_2177 = deep.interpolated_prefill_duration(GraphKind::Prefill, 4096, 2177, 32_768).unwrap();
        let c7_4096 = deep.interpolated_prefill_duration(GraphKind::Prefill, 4096, 4096, 32_768).unwrap();
        assert_eq!((c7_2176, c7_2177, c7_4096), (expected_4k_deep, expected_4k_deep, expected_4k_deep));
        assert!(c7_2176 <= c7_2177 && c7_2177 <= c7_4096);

        // Case 8: Upward-secant clamping (hi == None), symmetric TerminalPrefill-from-Prefill
        // sibling clamping, and zero-fill-only sibling fallthrough to peer interpolation.
        let secant_only = seeded(&[
            (GraphKind::Decode, 1, 1, 20 * MS),
            (GraphKind::Prefill, 2048, 2048, 195 * MS),
            (GraphKind::TerminalPrefill, 4096, 2176, 406_200_000),
        ]);
        assert_eq!(secant_only.interpolated_prefill_duration(GraphKind::Prefill, 4096, 4096, 0), Some(370 * MS));
        let reverse = seeded(&[
            (GraphKind::Prefill, 2048, 2048, 195 * MS),
            (GraphKind::Prefill, 4096, 2176, 406_200_000),
            (GraphKind::TerminalPrefill, 8192, 8192, 720_400_000),
        ]);
        assert_eq!(
            reverse.interpolated_prefill_duration(GraphKind::TerminalPrefill, 4096, 4096, 0),
            Some(expected_4k)
        );
        let zero_fill_sib = seeded(&[
            (GraphKind::Prefill, 2048, 2048, 195 * MS),
            (GraphKind::TerminalPrefill, 4096, 0, 20 * MS),
            (GraphKind::TerminalPrefill, 8192, 8192, 720_400_000),
        ]);
        assert_eq!(
            zero_fill_sib.interpolated_prefill_duration(GraphKind::Prefill, 4096, 4096, 0),
            Some(expected_4k)
        );
    }

    fn make_mixed_test_graph(name: &str, batch: usize, width: usize, prefill: usize) -> GraphDescriptor {
        let mut g = make_test_graph(name, GraphKind::Mixed, batch, width);
        g.prefill_capacity = prefill;
        g
    }

    fn make_mixed_test_step(
        batch: usize,
        width: usize,
        prefill_cap: usize,
        prompt: Option<(usize, u64)>,
    ) -> ScheduledStep {
        let lane = |slot, tokens, pos| super::super::ScheduledLane {
            request: super::super::RequestHandle { slot, generation: 1 },
            start_position: pos,
            tokens,
        };
        ScheduledStep {
            draft_tokens: 0,
            kind: GraphKind::Mixed,
            batch_capacity: batch,
            token_capacity: width,
            packed_token_capacity: 0,
            mixed: Some(super::super::MixedStep {
                prefill_capacity: prefill_cap,
                prefill_row: prompt.map(|_| 0),
                speculative: false,
            }),
            lanes: match prompt {
                Some((tokens, pos)) => vec![lane(0, tokens, pos), lane(1, width, 128)],
                None => vec![lane(1, width, 128)],
            },
            requires_feedback: true,
        }
    }

    fn make_spec_test_graph(name: &str, batch: usize, drafts: usize, width: usize) -> GraphDescriptor {
        let mut g = make_test_graph(name, GraphKind::Speculative, batch, width);
        g.confidence_width = drafts;
        g.draft_tokens = drafts;
        g.packed_token_capacity = batch * width;
        g
    }

    fn make_family_step(
        kind: GraphKind,
        batch: usize,
        drafts: usize,
        tokens: usize,
        packed: usize,
        pos: u64,
    ) -> ScheduledStep {
        let mut step = make_test_step(kind, batch, tokens, tokens);
        step.draft_tokens = drafts;
        step.packed_token_capacity = packed;
        step.lanes[0].start_position = pos;
        step.requires_feedback = kind.is_prefill();
        step
    }

    #[test]
    fn post_ttl_two_step_confirmation_protects_all_graph_families_and_fixed_cost_table() {
        const MS: u64 = 1_000_000;
        const TTL: u64 = 30_000_000_000;
        let mut pp = make_test_graph("pp4x512", GraphKind::Prefill, 4, 512);
        pp.packed_token_capacity = 2048;
        let graphs = vec![
            make_test_graph("p8192", GraphKind::Prefill, 1, 8192),
            pp,
            make_test_graph("dec1", GraphKind::Decode, 1, 1),
            make_spec_test_graph("spec1x4", 1, 3, 4),
            make_test_graph("vis1", GraphKind::Vision, 1, 256),
            make_test_graph("aud1", GraphKind::AudioEncode, 1, 128),
            make_test_graph("init1", GraphKind::Init, 1, 1),
            make_test_graph("res1", GraphKind::Resume, 1, 1),
        ];
        let mut costs = ActionCosts::prepared(&graphs, 4).unwrap();
        let steps: Vec<(ScheduledStep, usize, u64)> = vec![
            (make_family_step(GraphKind::Prefill, 1, 0, 8192, 0, 0), 0, 500 * MS),
            (make_family_step(GraphKind::Prefill, 4, 0, 512, 2048, 0), 0, 220 * MS),
            (make_family_step(GraphKind::Decode, 1, 0, 1, 0, 0), 0, 20 * MS),
            (make_family_step(GraphKind::Speculative, 1, 3, 4, 4, 1_024), 0, 28 * MS),
            (make_family_step(GraphKind::Speculative, 1, 3, 4, 4, 80_000), 1, 44 * MS),
            (make_family_step(GraphKind::Vision, 1, 0, 256, 0, 0), 0, 90 * MS),
            (make_family_step(GraphKind::AudioEncode, 1, 0, 128, 0, 0), 0, 60 * MS),
            (make_family_step(GraphKind::Init, 1, 0, 1, 0, 0), 0, 12 * MS),
            (make_family_step(GraphKind::Resume, 1, 0, 1, 0, 0), 0, 16 * MS),
        ];

        // Warm up every family with 3 observations (minimum confirmed breakdown window).
        costs.advance_to(1_000, TTL);
        for (step, _, base) in &steps {
            for _ in 0..3 {
                costs.observe(step, make_test_timing(*base));
            }
        }

        // 1. Post-TTL 10x upward spike: holds baseline, stays stale, advances refresh_order,
        //    and recovers to baseline on the normal follow-up.
        let t1 = TTL + 10_000;
        costs.advance_to(t1, TTL);
        for (step, bin, base) in &steps {
            let key = super::Key::from_step(step);
            costs.observe(step, make_test_timing(base * 10));
            assert_eq!(costs.duration_for_spec_bin(key, *bin), Some(*base));
            assert!(!costs.is_fresh_for_spec_bin(key, *bin));
            assert_eq!(costs.refresh_order(key), t1);
            costs.observe(step, make_test_timing(*base));
            assert_eq!(costs.duration_for_spec_bin(key, *bin), Some(*base));
            assert!(costs.is_fresh_for_spec_bin(key, *bin));
        }

        // 2. Post-TTL 10x downward spike: symmetric protection.
        let t2 = 2 * TTL + 20_000;
        costs.advance_to(t2, TTL);
        for (step, bin, base) in &steps {
            let key = super::Key::from_step(step);
            costs.observe(step, make_test_timing(base / 10));
            assert_eq!(costs.duration_for_spec_bin(key, *bin), Some(*base));
            assert!(!costs.is_fresh_for_spec_bin(key, *bin));
            costs.observe(step, make_test_timing(*base));
            assert_eq!(costs.duration_for_spec_bin(key, *bin), Some(*base));
            assert!(costs.is_fresh_for_spec_bin(key, *bin));
        }

        // 3. Genuine post-TTL 2x slowdown and 2x speedup confirm in two samples.
        let t3 = 3 * TTL + 30_000;
        costs.advance_to(t3, TTL);
        for (step, bin, base) in &steps {
            let key = super::Key::from_step(step);
            costs.observe(step, make_test_timing(base * 2));
            assert_eq!(costs.duration_for_spec_bin(key, *bin), Some(*base));
            costs.observe(step, make_test_timing(base * 2));
            assert_eq!(costs.duration_for_spec_bin(key, *bin), Some(base * 2));
            assert!(costs.is_fresh_for_spec_bin(key, *bin));
        }
        let t4 = 4 * TTL + 40_000;
        costs.advance_to(t4, TTL);
        for (step, bin, base) in &steps {
            let key = super::Key::from_step(step);
            costs.observe(step, make_test_timing(*base));
            assert_eq!(costs.duration_for_spec_bin(key, *bin), Some(base * 2));
            costs.observe(step, make_test_timing(*base));
            assert_eq!(costs.duration_for_spec_bin(key, *bin), Some(*base));
            assert!(costs.is_fresh_for_spec_bin(key, *bin));
        }

        // 4. FixedCostTable (diffusion graphs) shares the exact same ReplayTimes estimator.
        let mut fixed = super::FixedCostTable::new([0u32, 1u32], TTL).unwrap();
        fixed.advance_to(1_000, TTL);
        for _ in 0..9 {
            fixed.observe(0, make_test_timing(100 * MS));
            fixed.observe(1, make_test_timing(100 * MS));
        }
        fixed.advance_to(TTL + 5_000, TTL);
        assert_eq!(fixed.observe(0, make_test_timing(1_000 * MS)), Some(100 * MS));
        assert!(!fixed.is_fresh(0));
        assert_eq!(fixed.refresh_order(0), TTL + 5_000);
        // Key 1 (untouched, refresh_order=1_000) stays ahead of held key 0 (refresh_order=TTL+5_000).
        assert!(fixed.refresh_order(1) < fixed.refresh_order(0));
        // Normal follow-up discards the rejected 1000 ms spike and preserves the full 9-sample
        // ring, so an immediate in-TTL spike still cannot move the estimate off 100 ms.
        assert_eq!(fixed.observe(0, make_test_timing(100 * MS)), Some(100 * MS));
        assert!(fixed.is_fresh(0));
        assert_eq!(fixed.observe(0, make_test_timing(1_000 * MS)), Some(100 * MS));

        // 5. Pending suspect survives a slow refresh-queue cycle (> TTL elapsed before
        //    follow-up) so low-frequency funded refreshes still confirm genuine shifts in two
        //    probes instead of expiring in a loop.
        fixed.advance_to(2 * TTL + 10_000, TTL);
        assert_eq!(fixed.observe(0, make_test_timing(25 * MS)), Some(100 * MS));
        assert!(!fixed.is_fresh(0));
        fixed.advance_to(3 * TTL + 20_000, TTL);
        assert_eq!(fixed.observe(0, make_test_timing(25 * MS)), Some(25 * MS));
        assert!(fixed.is_fresh(0));

        // 6. Noisy in-band post-TTL sample (within 4*MAD) appends and refreshes in one step.
        let mut noisy = super::FixedCostTable::new([0u32], TTL).unwrap();
        noisy.advance_to(1_000, TTL);
        for sample in [98 * MS, 99 * MS, 100 * MS, 101 * MS, 102 * MS] {
            noisy.observe(0, make_test_timing(sample));
        }
        noisy.advance_to(TTL + 2_000, TTL);
        assert_eq!(noisy.observe(0, make_test_timing(103 * MS)), Some(100_500_000));
        assert!(noisy.is_fresh(0));
    }

    #[test]
    fn post_ttl_decode_only_mixed_preserves_positive_fill_strata_and_guards_next_prefill_spike() {
        const MS: u64 = 1_000_000;
        const TTL: u64 = 30_000_000_000;
        let graphs = vec![make_mixed_test_graph("m4-1-2048", 4, 1, 2048)];
        let mixed_step = |prompt| make_mixed_test_step(4, 1, 2048, prompt);
        let mut costs = ActionCosts::prepared(&graphs, 1).unwrap();
        let key = super::Key::from_step(&mixed_step(Some((2048, 0))));
        costs.advance_to(1_000, TTL);
        for _ in 0..3 {
            costs.observe(&mixed_step(None), make_test_timing(15 * MS));
            costs.observe(&mixed_step(Some((2048, 0))), make_test_timing(100 * MS));
        }
        assert_eq!(costs.mixed_duration(4, 1, 2048, 0, 0), Some(15 * MS));
        assert_eq!(costs.mixed_duration(4, 1, 2048, 2048, 0), Some(100 * MS));

        // After TTL expiry, an intervening decode-only Mixed step (both normal and spiked)
        // must NOT wipe positive-fill strata or falsely mark positive-fill strata fresh.
        costs.advance_to(TTL + 5_000, TTL);
        costs.observe(&mixed_step(None), make_test_timing(150 * MS));
        assert_eq!(costs.mixed_duration(4, 1, 2048, 0, 0), Some(15 * MS));
        assert_eq!(costs.mixed_duration(4, 1, 2048, 2048, 0), Some(100 * MS));
        assert!(!costs.is_fresh(key));
        assert_eq!(costs.refresh_order(key), TTL + 5_000);
        costs.observe(&mixed_step(None), make_test_timing(15 * MS));
        assert_eq!(costs.mixed_duration(4, 1, 2048, 0, 0), Some(15 * MS));
        assert_eq!(costs.mixed_duration(4, 1, 2048, 2048, 0), Some(100 * MS));
        assert!(costs.is_fresh_for_mixed(key, false));
        assert!(!costs.is_fresh_for_mixed(key, true));
        assert_eq!(costs.observation_for_mixed(key, false), Some((15 * MS, Some(TTL + 5_000), true)));
        assert_eq!(costs.observation_for_mixed(key, true), Some((100 * MS, Some(1_000), false)));

        // A subsequent post-TTL positive-fill 10x spike is still guarded (not disarmed by
        // the intervening decode-only steps) and resolves cleanly on normal follow-up.
        costs.observe(&mixed_step(Some((2048, 0))), make_test_timing(1_000 * MS));
        assert_eq!(costs.mixed_duration(4, 1, 2048, 2048, 0), Some(100 * MS));
        assert!(!costs.is_fresh_for_mixed(key, true));
        costs.observe(&mixed_step(Some((2048, 0))), make_test_timing(100 * MS));
        assert_eq!(costs.mixed_duration(4, 1, 2048, 2048, 0), Some(100 * MS));
        assert!(costs.is_fresh_for_mixed(key, true));
    }

    #[test]
    fn restored_priors_resist_first_replay_spikes_across_all_families() {
        const MS: u64 = 1_000_000;
        const TTL: u64 = 30_000_000_000;
        let mut pp = make_test_graph("pp4x512", GraphKind::Prefill, 4, 512);
        pp.packed_token_capacity = 2048;
        let graphs = vec![
            make_test_graph("p8192", GraphKind::Prefill, 1, 8192),
            pp,
            make_test_graph("dec1", GraphKind::Decode, 1, 1),
            make_spec_test_graph("spec1x4", 1, 3, 4),
        ];
        let steps = vec![
            (make_family_step(GraphKind::Prefill, 1, 0, 8192, 0, 0), 500 * MS),
            (make_family_step(GraphKind::Prefill, 4, 0, 512, 2048, 0), 200 * MS),
            (make_family_step(GraphKind::Decode, 1, 0, 1, 0, 0), 18 * MS),
            (make_family_step(GraphKind::Speculative, 1, 3, 4, 4, 0), 30 * MS),
        ];

        let mut src = ActionCosts::prepared(&graphs, 4).unwrap();
        src.advance_to(1_000, TTL);
        for (step, base) in &steps {
            for _ in 0..3 {
                src.observe(step, make_test_timing(*base));
            }
        }
        // Also establish a deep-context slope on Prefill(8192) to verify restored_theta2 survival.
        for _ in 0..3 {
            src.observe(
                &make_family_step(GraphKind::Prefill, 1, 0, 8192, 0, 65_536),
                make_test_timing(900 * MS),
            );
        }
        let saved = src.retained_durations();

        // First live replay after restore hits a 10x startup spike on every family;
        // restored priors hold (staying Unmeasured/seeded) until the normal follow-up confirms.
        let mut dst = ActionCosts::prepared(&graphs, 4).unwrap();
        assert_eq!(dst.restore_durations(&saved).unwrap(), steps.len());
        dst.advance_to(2_000, TTL);
        for (step, base) in &steps {
            let key = super::Key::from_step(step);
            dst.observe(step, make_test_timing(base * 10));
            assert_eq!(dst.duration_key(key), Some(*base));
            assert!(!dst.is_fresh(key));
            assert_eq!(dst.refresh_order(key), 2_000);
            dst.observe(step, make_test_timing(*base));
            assert_eq!(dst.duration_key(key), Some(*base));
            assert!(dst.is_fresh(key));
        }

        // Restored Prefill(8192) deep-context slope survives an in-band shallow (pos=0) replay
        // right after restart until live deep context or a regime shift replaces it.
        let deep_after_shallow = dst.prefill_duration(GraphKind::Prefill, 8192, 8192, 65_536).unwrap();
        assert!(
            (deep_after_shallow as i64 - 900 * MS as i64).abs() < 25 * MS as i64,
            "shallow in-band replay must preserve restored Prefill context slope: {deep_after_shallow}"
        );

        // Genuine 2x slower hardware after restore adopts the new speed in two replays.
        let mut slower = ActionCosts::prepared(&graphs, 4).unwrap();
        assert_eq!(slower.restore_durations(&saved).unwrap(), steps.len());
        slower.advance_to(2_000, TTL);
        for (step, base) in &steps {
            let key = super::Key::from_step(step);
            slower.observe(step, make_test_timing(base * 2));
            assert_eq!(slower.duration_key(key), Some(*base));
            slower.observe(step, make_test_timing(base * 2));
            assert_eq!(slower.duration_key(key), Some(base * 2));
            assert!(slower.is_fresh(key));
        }

        // Restored prior refreshes in a single replay on normal +/-5% GPU jitter.
        let mut jitter_dst = ActionCosts::prepared(&graphs, 4).unwrap();
        assert_eq!(jitter_dst.restore_durations(&saved).unwrap(), steps.len());
        jitter_dst.advance_to(2_000, TTL);
        for (step, base) in &steps {
            let key = super::Key::from_step(step);
            let jittered = base + base / 40; // +2.5% within 5% floor
            jitter_dst.observe(step, make_test_timing(jittered));
            assert!(jitter_dst.is_fresh(key), "normal +2.5% restart jitter must refresh in 1 step");
            assert_eq!(jitter_dst.duration_key(key), Some(*base));
        }

        // Restored Speculative upward startup spike (300 ms) followed by normal (30 ms)
        // preserves breakdown protection for the next TTL, and followed by a downward glitch
        // (5 ms) retains the restored 30 ms prior.
        let spec_step = &steps[3].0;
        let spec_key = super::Key::from_step(spec_step);
        let mut spec_up = ActionCosts::prepared(&graphs, 4).unwrap();
        spec_up.restore_durations(&saved).unwrap();
        spec_up.advance_to(2_000, TTL);
        spec_up.observe(spec_step, make_test_timing(300 * MS));
        spec_up.observe(spec_step, make_test_timing(30 * MS));
        assert!(spec_up.is_fresh(spec_key));
        assert_eq!(spec_up.duration_key(spec_key), Some(30 * MS));
        spec_up.advance_to(TTL + 5_000, TTL);
        spec_up.observe(spec_step, make_test_timing(300 * MS));
        assert_eq!(spec_up.duration_key(spec_key), Some(30 * MS));
        assert!(!spec_up.is_fresh(spec_key));

        let mut spec_opp = ActionCosts::prepared(&graphs, 4).unwrap();
        spec_opp.restore_durations(&saved).unwrap();
        spec_opp.advance_to(2_000, TTL);
        spec_opp.observe(spec_step, make_test_timing(300 * MS));
        spec_opp.observe(spec_step, make_test_timing(5 * MS));
        assert!(spec_opp.is_fresh(spec_key));
        assert_eq!(spec_opp.duration_key(spec_key), Some(30 * MS));
    }

    #[test]
    fn post_ttl_prefill_preserves_siblings_blocks_cross_stratum_spike_and_handles_coarse_bins() {
        const MS: u64 = 1_000_000;
        const TTL: u64 = 30_000_000_000;
        let graphs = vec![
            make_test_graph("p8192", GraphKind::Prefill, 1, 8192),
            make_mixed_test_graph("m4-1-2048", 4, 1, 2048),
        ];
        let p_step = |work, pos| {
            let mut step = make_test_step(GraphKind::Prefill, 1, 8192, work);
            step.lanes[0].start_position = pos;
            step.requires_feedback = true;
            step
        };
        let mut costs = ActionCosts::prepared(&graphs, 1).unwrap();
        costs.advance_to(1_000, TTL);
        // Linear cost: 500 ms + 25 ms * (pos / 4096) -> pos=0 is 500 ms, pos=131_072 is 1300 ms,
        // pos=524_288 is 3700 ms (same ctx_bin=3 as 131_072).
        for _ in 0..5 {
            costs.observe(&p_step(8192, 0), make_test_timing(500 * MS));
            costs.observe(&p_step(8192, 131_072), make_test_timing(1_300 * MS));
        }
        assert!(costs.prefill_predictor(GraphKind::Prefill, 8192).unwrap().has_deep_context());

        // 1. Coarse-bin (u, h) shift matching fitted predictor (pos=524_288 @ 3700 ms in ctx_bin=3)
        //    must refresh directly without holding or wiping shallow strata[12] (500 ms), AND must
        //    not inflate residual MAD enough to let a 3x spike (1500 ms) bypass strata[12]'s guard.
        costs.advance_to(TTL + 5_000, TTL);
        for _ in 0..4 {
            costs.observe(&p_step(8192, 524_288), make_test_timing(3_700 * MS));
        }
        let pred = costs.prefill_predictor(GraphKind::Prefill, 8192).unwrap();
        assert!(pred.has_deep_context(), "in-model coarse-bin shift must keep context slope");
        assert_eq!(costs.prefill_duration(GraphKind::Prefill, 8192, 8192, 0), Some(500 * MS));
        // Even with 4x 1300 ms + 4x 3700 ms in strata[15], a 3x spike (1500 ms) on stale strata[12]
        // must still be held (deterministic intra-bin spread must not widen the noise band).
        costs.observe(&p_step(8192, 0), make_test_timing(1_500 * MS));
        assert_eq!(costs.prefill_duration(GraphKind::Prefill, 8192, 8192, 0), Some(500 * MS));
        costs.observe(&p_step(8192, 0), make_test_timing(500 * MS));
        assert_eq!(costs.prefill_duration(GraphKind::Prefill, 8192, 8192, 0), Some(500 * MS));

        // 2. Post-TTL 10x spike in strata[12] followed by normal replay in strata[13]
        //    must neither lock in 5000 ms nor wipe strata[12].
        costs.advance_to(2 * TTL + 10_000, TTL);
        costs.observe(&p_step(8192, 0), make_test_timing(5_000 * MS));
        assert_eq!(costs.prefill_duration(GraphKind::Prefill, 8192, 8192, 0), Some(500 * MS));
        costs.observe(&p_step(8192, 8_192), make_test_timing(550 * MS));
        assert_eq!(costs.prefill_duration(GraphKind::Prefill, 8192, 8192, 0), Some(500 * MS));
        costs.observe(&p_step(8192, 0), make_test_timing(500 * MS));
        assert_eq!(costs.prefill_duration(GraphKind::Prefill, 8192, 8192, 0), Some(500 * MS));

        // 3. Empty-stratum [spike, normal, normal] and [downward_glitch, normal, normal] after TTL
        //    must NEVER inject a synthetic pred_ns sample into the bucket ring.
        let mut empty_spike = ActionCosts::prepared(&graphs, 1).unwrap();
        empty_spike.advance_to(1_000, TTL);
        for _ in 0..5 {
            empty_spike.observe(&p_step(8192, 0), make_test_timing(500 * MS));
        }
        empty_spike.advance_to(TTL + 5_000, TTL);
        empty_spike.observe(&p_step(512, 0), make_test_timing(5_000 * MS)); // 10x spike in empty strata[0]
        empty_spike.observe(&p_step(512, 0), make_test_timing(60 * MS)); // disagrees with 5000 & 500 -> pending=60
        empty_spike.observe(&p_step(512, 0), make_test_timing(60 * MS)); // confirms [60, 60] (no fake 500)
        assert_eq!(empty_spike.prefill_duration(GraphKind::Prefill, 8192, 8192, 0), Some(500 * MS));
        let p512 = empty_spike.prefill_duration(GraphKind::Prefill, 8192, 512, 0).unwrap();
        assert!((p512 as i64 - 60 * MS as i64).abs() < 15 * MS as i64, "p512={p512}");

        let mut empty_down = ActionCosts::prepared(&graphs, 1).unwrap();
        empty_down.advance_to(1_000, TTL);
        for _ in 0..5 {
            empty_down.observe(&p_step(8192, 0), make_test_timing(500 * MS));
        }
        empty_down.advance_to(TTL + 5_000, TTL);
        empty_down.observe(&p_step(8192, 131_072), make_test_timing(50 * MS)); // downward glitch in empty strata[15]
        empty_down.observe(&p_step(8192, 131_072), make_test_timing(1_300 * MS));
        empty_down.observe(&p_step(8192, 131_072), make_test_timing(1_300 * MS));
        assert!(empty_down.prefill_predictor(GraphKind::Prefill, 8192).unwrap().has_deep_context());
        assert_eq!(empty_down.prefill_duration(GraphKind::Prefill, 8192, 8192, 0), Some(500 * MS));
        assert_eq!(empty_down.prefill_duration(GraphKind::Prefill, 8192, 8192, 131_072), Some(1_300 * MS));

        // 4. Stale 2-sample deep stratum remains protected against a 10x spike even after
        //    shallow strata[12] refreshed first (making strata_fresh == true).
        let mut stale_sib = ActionCosts::prepared(&graphs, 1).unwrap();
        stale_sib.advance_to(1_000, TTL);
        for _ in 0..5 {
            stale_sib.observe(&p_step(8192, 0), make_test_timing(500 * MS));
        }
        for _ in 0..2 {
            stale_sib.observe(&p_step(8192, 65_536), make_test_timing(900 * MS));
        }
        stale_sib.advance_to(TTL + 5_000, TTL);
        stale_sib.observe(&p_step(8192, 0), make_test_timing(500 * MS)); // refreshes strata[12]
        stale_sib.observe(&p_step(8192, 65_536), make_test_timing(9_000 * MS)); // 10x spike on stale 2-sample strata[14]
        assert_eq!(stale_sib.prefill_duration(GraphKind::Prefill, 8192, 8192, 65_536), Some(900 * MS));
        stale_sib.observe(&p_step(8192, 65_536), make_test_timing(900 * MS));
        assert_eq!(stale_sib.prefill_duration(GraphKind::Prefill, 8192, 8192, 65_536), Some(900 * MS));

        // 5. Distributed 3x1-sample model (no single bucket >= 3) clears stale siblings when a
        //    permanent noisy 2x shift (930 ms, 1070 ms; > 5% apart) confirms on one bucket.
        let mut dist = ActionCosts::prepared(&graphs, 1).unwrap();
        dist.advance_to(1_000, TTL);
        dist.observe(&p_step(8192, 0), make_test_timing(500 * MS));
        dist.observe(&p_step(8192, 65_536), make_test_timing(900 * MS));
        dist.observe(&p_step(8192, 131_072), make_test_timing(1_300 * MS));
        let before = dist.prefill_duration(GraphKind::Prefill, 8192, 8192, 0).unwrap();
        assert!(dist.prefill_predictor(GraphKind::Prefill, 8192).unwrap().has_deep_context());
        dist.advance_to(TTL + 5_000, TTL);
        dist.observe(&p_step(8192, 0), make_test_timing(930 * MS));
        assert_eq!(dist.prefill_duration(GraphKind::Prefill, 8192, 8192, 0), Some(before));
        dist.observe(&p_step(8192, 0), make_test_timing(1_070 * MS));
        assert_eq!(dist.prefill_duration(GraphKind::Prefill, 8192, 8192, 0), Some(930 * MS));
        assert!(!dist.prefill_predictor(GraphKind::Prefill, 8192).unwrap().has_deep_context());

        // 5b. Streaming deep chunks (32K -> 40K, > 5% step) and varied-length partial prompts
        //     (1024 -> 2048, > 5% step) in empty coarse strata converge in two steps without
        //     livelocking `pending`.
        let mut stream_deep = ActionCosts::prepared(&graphs, 1).unwrap();
        stream_deep.advance_to(1_000, TTL);
        for _ in 0..5 {
            stream_deep.observe(&p_step(8192, 0), make_test_timing(500 * MS));
        }
        stream_deep.advance_to(TTL + 5_000, TTL);
        stream_deep.observe(&p_step(8192, 32_768), make_test_timing(700 * MS));
        stream_deep.observe(&p_step(8192, 40_960), make_test_timing(750 * MS));
        assert!(
            stream_deep.prefill_predictor(GraphKind::Prefill, 8192).unwrap().has_deep_context(),
            "streaming coarse-bin deep chunks must converge in two steps"
        );
        assert_eq!(stream_deep.prefill_duration(GraphKind::Prefill, 8192, 8192, 0), Some(500 * MS));

        let mut varied_partial = ActionCosts::prepared(&graphs, 1).unwrap();
        varied_partial.advance_to(1_000, TTL);
        for _ in 0..5 {
            varied_partial.observe(&p_step(8192, 0), make_test_timing(500 * MS));
        }
        varied_partial.advance_to(TTL + 5_000, TTL);
        varied_partial.observe(&p_step(1024, 0), make_test_timing(80 * MS));
        varied_partial.observe(&p_step(2048, 0), make_test_timing(140 * MS));
        let p2048 = varied_partial.prefill_duration(GraphKind::Prefill, 8192, 2048, 0).unwrap();
        assert!(p2048 < 200 * MS, "varied fill_bin=1 prompts must converge in two steps: {p2048}");

        // 6. Restored Mixed context slope survives decode-only (work == 0) replays before
        //    any positive-fill replay arrives.
        let m_step = |prompt| make_mixed_test_step(4, 1, 2048, prompt);
        let mut src = ActionCosts::prepared(&graphs, 1).unwrap();
        src.advance_to(1_000, TTL);
        for _ in 0..3 {
            src.observe(&m_step(Some((2048, 0))), make_test_timing(100 * MS));
            src.observe(&m_step(Some((2048, 32_768))), make_test_timing(180 * MS));
        }
        let saved = src.retained_durations();
        let mut dst = ActionCosts::prepared(&graphs, 1).unwrap();
        dst.restore_durations(&saved).unwrap();
        dst.advance_to(2_000, TTL);
        let deep_before = dst.mixed_duration(4, 1, 2048, 2048, 32_768).unwrap();
        assert!(deep_before > 160 * MS, "restored Mixed slope must be active: {deep_before}");
        dst.observe(&m_step(None), make_test_timing(15 * MS));
        let deep_after = dst.mixed_duration(4, 1, 2048, 2048, 32_768).unwrap();
        assert_eq!(deep_after, deep_before, "decode-only Mixed must preserve restored context slope");
    }

    #[test]
    fn ring9_trimmed_mean_preserves_two_outlier_breakdown_and_retains_baseline_on_held_spike() {
        const MS: u64 = 1_000_000;
        const TTL: u64 = 30_000_000_000;
        // 1. Verify trim schedule across every length 0..=9 and u64::MAX overflow safety.
        assert_eq!(super::sorted_median_u64(&[]), 0);
        assert_eq!(super::sorted_trimmed_mean_u64(&[]), 0);
        assert_eq!(super::sorted_trimmed_mean_u64(&[10]), 10);
        assert_eq!(super::sorted_trimmed_mean_u64(&[10, 20]), 15);
        assert_eq!(super::sorted_trimmed_mean_u64(&[1, 10, 1000]), 10);
        assert_eq!(super::sorted_trimmed_mean_u64(&[1, 10, 20, 1000]), 15);
        assert_eq!(super::sorted_trimmed_mean_u64(&[1, 10, 20, 30, 1000]), 20);
        assert_eq!(super::sorted_trimmed_mean_u64(&[1, 10, 20, 30, 40, 1000]), 25);
        assert_eq!(super::sorted_trimmed_mean_u64(&[1, 2, 10, 20, 30, 1000, 2000]), 20);
        assert_eq!(super::sorted_trimmed_mean_u64(&[1, 2, 10, 20, 30, 40, 1000, 2000]), 25);
        assert_eq!(super::sorted_trimmed_mean_u64(&[1, 2, 10, 20, 30, 40, 50, 1000, 2000]), 30);
        for len in 1..=9 {
            let maxes = [u64::MAX; 9];
            assert_eq!(super::sorted_trimmed_mean_u64(&maxes[..len]), u64::MAX);
        }

        // 2. ReplayTimes: 2 low glitches + 5 skewed inliers + 2 high 10x spikes -> middle 5 = 110 ms.
        let mut replays = super::ReplayTimes::default();
        let mut last = 0;
        for sample in [
            1 * MS,
            2 * MS,
            80 * MS,
            90 * MS,
            100 * MS,
            130 * MS,
            150 * MS,
            1_000 * MS,
            2_000 * MS,
        ] {
            let (est, fresh) = replays.observe(sample, true);
            assert!(fresh);
            last = est;
        }
        assert_eq!(last, 110 * MS);
        // Post-TTL 10x spike holds exact trimmed mean (110 ms, NOT 100 ms median).
        assert_eq!(replays.observe(2_000 * MS, false), (110 * MS, false));
        // Tight skewed ring (`med = 100`, `MAD = 1`, `band = 5`, `trimmed = 110` outside
        // `[95, 105]`): opposing out-of-band spikes `[2000, 5]` MUST enter the 3-sample
        // `[trimmed_anchor, first, second]` resolution branch (`ring.len == 3`) and preserve
        // `110 ms` (not snap to `100 ms` median).
        let mut opp_replays = super::ReplayTimes::default();
        for sample in [98, 99, 100, 100, 100, 100, 150, 160, 200] {
            opp_replays.observe(sample * MS, true);
        }
        assert_eq!(opp_replays.observe(2_000 * MS, false), (110 * MS, false));
        assert_eq!(opp_replays.observe(5 * MS, false), (110 * MS, true));
        assert_eq!(opp_replays.ring.len, 3);

        // 3. PrefillBucket / PrefillCostModel: tight skewed ring + opposing out-of-band spikes
        //    must resolve via `[trimmed_anchor, 2000, 5] -> 110 ms` without wiping stale
        //    deep-context sibling strata (even though `110 ms` lies outside `med`'s `[95, 105]`).
        let graphs = vec![
            make_test_graph("p8192", GraphKind::Prefill, 1, 8192),
            make_test_graph("p2000", GraphKind::Prefill, 1, 2000),
        ];
        let p_step = |cap, work, pos| {
            let mut step = make_test_step(GraphKind::Prefill, 1, cap, work);
            step.lanes[0].start_position = pos;
            step.requires_feedback = true;
            step
        };
        let mut skewed = ActionCosts::prepared(&graphs, 1).unwrap();
        skewed.advance_to(1_000, TTL);
        for sample in [98, 99, 100, 100, 100, 100, 150, 160, 200] {
            skewed.observe(&p_step(8192, 8192, 0), make_test_timing(sample * MS));
        }
        for _ in 0..3 {
            skewed.observe(&p_step(8192, 8192, 65_536), make_test_timing(310 * MS));
        }
        assert_eq!(skewed.prefill_duration(GraphKind::Prefill, 8192, 8192, 0), Some(110 * MS));
        assert!(skewed.prefill_predictor(GraphKind::Prefill, 8192).unwrap().has_deep_context());
        // Post-TTL opposing out-of-band spikes [+2000 ms, 5 ms] preserve 110 ms AND keep stale
        // deep-context sibling intact.
        skewed.advance_to(TTL + 5_000, TTL);
        skewed.observe(&p_step(8192, 8192, 0), make_test_timing(2_000 * MS));
        assert_eq!(skewed.prefill_duration(GraphKind::Prefill, 8192, 8192, 0), Some(110 * MS));
        skewed.observe(&p_step(8192, 8192, 0), make_test_timing(5 * MS));
        assert_eq!(skewed.prefill_duration(GraphKind::Prefill, 8192, 8192, 0), Some(110 * MS));
        assert!(
            skewed.prefill_predictor(GraphKind::Prefill, 8192).unwrap().has_deep_context(),
            "opposing spikes on skewed trimmed bucket must not wipe stale deep-context siblings"
        );

        // 4. Coarse-bin affine preservation under 2-per-side outliers: 5 points on
        //    t = 100 ms + 400 ms * u + 25 ms * (pos / 4096) in ctx_bin=3 plus 2 low + 2 high.
        let mut affine = ActionCosts::prepared(&graphs, 1).unwrap();
        affine.advance_to(1_000, TTL);
        for _ in 0..5 {
            affine.observe(&p_step(8192, 8192, 0), make_test_timing(500 * MS));
        }
        for (pos, ms) in [
            (131_072, 10),     // low outlier 1
            (131_072, 20),     // low outlier 2
            (131_072, 1_300),  // h=32  -> 500 + 800 = 1300
            (196_608, 1_700),  // h=48  -> 500 + 1200 = 1700
            (262_144, 2_100),  // h=64  -> 500 + 1600 = 2100
            (327_680, 2_500),  // h=80  -> 500 + 2000 = 2500
            (393_216, 2_900),  // h=96  -> 500 + 2400 = 2900
            (393_216, 20_000), // high outlier 1
            (393_216, 30_000), // high outlier 2
        ] {
            affine.observe(&p_step(8192, 8192, pos), make_test_timing(ms * MS));
        }
        let pred_262k = affine.prefill_duration(GraphKind::Prefill, 8192, 8192, 262_144).unwrap();
        assert!((pred_262k as i64 - 2_100 * MS as i64).abs() < 5 * MS as i64, "pred_262k={pred_262k}");

        // 5. IEEE-754 u == 0.85 boundary invariance (capacity=2000, work=1700 -> u = 0.85 exact):
        //    9 samples in fill_bin=2 must NOT cross 0.85 into has_near_full_observation().
        let mut boundary = ActionCosts::prepared(&graphs, 1).unwrap();
        boundary.advance_to(1_000, TTL);
        for _ in 0..9 {
            boundary.observe(&p_step(2000, 1700, 0), make_test_timing(200 * MS));
        }
        let pred = boundary.prefill_predictor(GraphKind::Prefill, 2000).unwrap();
        assert!(
            !pred.has_near_full_observation(),
            "9 samples at exact u = 0.85 must stay strictly <= 0.85"
        );
        assert!(
            !boundary
                .retained_durations()
                .iter()
                .any(|d| d.nanos > 0),
            "unanchored u = 0.85 partial observations must not persist as full-chunk duration"
        );
    }

    #[test]
    fn underfilled_speculative_probes_do_not_poison_or_backward_clamp_full_batch_costs() {
        const TTL: u64 = 30_000_000_000;
        let make_spec = |name: &str, batch: usize, drafts: usize, width: usize, packed: usize| {
            GraphDescriptor {
                name: name.into(),
                kind: GraphKind::Speculative,
                sampling_mode: SamplingMode::General,
                confidence_width: drafts,
                draft_tokens: drafts,
                handle: 1,
                batch_capacity: batch,
                token_capacity: width,
                packed_token_capacity: packed,
                prefill_capacity: 0,
                estimated_duration_ns: 0,
                input_bindings: vec![],
                tuned_bindings: vec![],
                output_bindings: vec![],
                grammar_delivery: false,
            }
        };
        let make_step = |batch: usize,
                         drafts: usize,
                         width: usize,
                         packed: usize,
                         active_lanes: usize,
                         tokens_per_lane: usize,
                         pos: u64| ScheduledStep {
            draft_tokens: drafts,
            kind: GraphKind::Speculative,
            batch_capacity: batch,
            token_capacity: width,
            packed_token_capacity: packed,
            mixed: None,
            lanes: (0..active_lanes)
                .map(|slot| super::super::ScheduledLane {
                    request: super::super::RequestHandle {
                        slot: slot as u32,
                        generation: 1,
                    },
                    start_position: pos,
                    tokens: tokens_per_lane,
                })
                .collect(),
            requires_feedback: false,
        };
        let graphs = vec![
            make_spec("tree1x8", 1, 7, 8, 8),
            make_spec("s2x8", 2, 7, 8, 16),
            make_spec("s4x1", 4, 0, 1, 4),
            make_spec("s4d6p7", 4, 6, 8, 7),
            make_spec("s4d7p8", 4, 7, 8, 8),
            make_spec("s4d7p16", 4, 7, 8, 16),
            make_spec("s4d7p28", 4, 7, 8, 28),
            make_spec("s4d7p32", 4, 7, 8, 32),
            make_spec("s32d7p128", 32, 7, 8, 128),
            make_spec("s64x1", 64, 0, 1, 64),
            make_spec("s64d7p96", 64, 7, 8, 96),
            make_spec("s64d7p111", 64, 7, 8, 111),
            make_spec("s64d7p128", 64, 7, 8, 128),
        ];

        let mut costs = ActionCosts::prepared(&graphs, 8).unwrap();
        costs.advance_to(1_000, TTL);

        // 1. Establish full-batch baseline costs across B=1, B=4, B=32, B=64.
        let s1_8 = make_step(1, 7, 8, 8, 1, 8, 1_024);
        let s4_7 = make_step(4, 6, 8, 7, 4, 7, 1_024);
        let s4_8 = make_step(4, 7, 8, 8, 4, 8, 1_024);
        let s4_16 = make_step(4, 7, 8, 16, 4, 8, 1_024);
        let s4_28 = make_step(4, 7, 8, 28, 4, 8, 1_024);
        let s32_128 = make_step(32, 7, 8, 128, 32, 8, 1_024);
        let s64_x1 = make_step(64, 0, 1, 64, 60, 1, 1_024);
        let s64_96 = make_step(64, 7, 8, 96, 60, 8, 1_024);
        let s64_111 = make_step(64, 7, 8, 111, 60, 8, 1_024);
        let s64_128 = make_step(64, 7, 8, 128, 60, 8, 1_024);

        for (step, ns) in [
            (&s1_8, 6_610_000u64),
            (&s4_7, 7_630_000),
            (&s4_8, 8_020_000),
            (&s4_16, 10_970_000),
            (&s4_28, 14_110_000),
            (&s32_128, 33_420_000),
            (&s64_x1, 21_840_000),
            (&s64_96, 29_680_000),
            (&s64_111, 31_650_000),
            (&s64_128, 34_890_000),
        ] {
            costs.observe(step, make_test_timing(ns));
            costs.observe(step, make_test_timing(ns));
        }

        let k4_7 = super::Key::from_step(&s4_7);
        let k4_8 = super::Key::from_step(&s4_8);
        let k4_16 = super::Key::from_step(&s4_16);
        let k4_28 = super::Key::from_step(&s4_28);
        let k64_x1 = super::Key::from_step(&s64_x1);
        let k64_96 = super::Key::from_step(&s64_96);
        let k64_111 = super::Key::from_step(&s64_111);
        let k64_128 = super::Key::from_step(&s64_128);

        // 2. Out-of-domain C=1 probes after TTL expiry must NOT overwrite B=4 or B=64 estimates
        //    and must NOT backward-clamp Speculative:4:6:8:0:7 below tree1x8 (6.61 ms).
        costs.advance_to(TTL + 5_000, TTL);
        let c1_on_4_7 = make_step(4, 6, 8, 7, 1, 7, 1_024);
        let c1_on_4_8 = make_step(4, 7, 8, 8, 1, 8, 1_024);
        let c1_on_4_28 = make_step(4, 7, 8, 28, 1, 8, 1_024);
        let c1_on_64_x1 = make_step(64, 0, 1, 64, 1, 1, 1_024);
        for _ in 0..3 {
            costs.observe(&c1_on_4_7, make_test_timing(6_200_000));
            costs.observe(&c1_on_4_8, make_test_timing(6_100_000));
            costs.observe(&c1_on_4_28, make_test_timing(7_870_000));
            costs.observe(&c1_on_64_x1, make_test_timing(8_390_000));
        }
        assert_eq!(costs.duration_for_spec_bin(k4_7, 0), Some(7_630_000));
        assert_eq!(costs.duration_for_spec_bin(k4_8, 0), Some(8_020_000));
        assert_eq!(costs.duration_for_spec_bin(k4_16, 0), Some(10_970_000));
        assert_eq!(costs.duration_for_spec_bin(k4_28, 0), Some(14_110_000));
        assert_eq!(costs.duration_for_spec_bin(k64_x1, 0), Some(21_840_000));

        // 3. Out-of-domain C=1 deep probes on unmeasured deep bin 1 must NOT backward-clamp
        //    siblings and must NOT persist into retained_durations().
        let c1_deep_4_8 = make_step(4, 7, 8, 8, 1, 8, 80_000);
        costs.observe(&c1_deep_4_8, make_test_timing(4_790_000));
        costs.observe(&c1_deep_4_8, make_test_timing(4_790_000));
        assert_eq!(
            costs.duration_for_spec_bin(k4_7, 1),
            Some(7_630_000),
            "out-of-domain C=1 deep probe on 4:7:8:0:8 must not clamp 4:6:8:0:7 deep fallback"
        );
        let saved_after_c1 = costs.retained_durations();
        let rec_4_8 = saved_after_c1.iter().find(|r| r.key == "Speculative:4:7:8:0:8").unwrap();
        assert_eq!(
            rec_4_8.spec_deep_nanos, None,
            "out-of-domain-only deep observation must not persist as a full-batch deep prior"
        );
        // Width-1 s64_x1 observed at 60/64 lanes (93.75% >= 80%, full cohort tokens 60 == 60*1)
        // must anchor last_full_nanos and persist in retained_durations().
        assert_eq!(costs.entry(k64_x1).unwrap().spec_bins[0].last_full_nanos, 21_840_000);
        assert_eq!(
            saved_after_c1.iter().find(|r| r.key == "Speculative:64:0:1:0:64").unwrap().nanos,
            21_840_000,
            "near-full 60/64-lane width-1 speculative shape must persist in retained_durations()"
        );

        // 4. Partial in-domain B=64 ramp-down (35 lanes, 25.84 ms) on 64:7:8:0:128 must NOT
        //    backward-clamp 64:7:8:0:96 (29.68 ms) or 64:7:8:0:111 (31.65 ms) live or on save,
        //    and retained_durations() preserves 64:7:8:0:128's near-full 34.89 ms baseline.
        let s64_128_partial = make_step(64, 7, 8, 128, 35, 8, 1_024);
        costs.observe(&s64_128_partial, make_test_timing(25_840_000));
        costs.observe(&s64_128_partial, make_test_timing(25_840_000));
        assert_eq!(costs.duration_for_spec_bin(k64_128, 0), Some(25_840_000));
        assert_eq!(
            costs.duration_for_spec_bin(k64_96, 0),
            Some(29_680_000),
            "35-lane B=64 execution must not backward-clamp 60-lane 64:7:8:0:96"
        );
        assert_eq!(
            costs.duration_for_spec_bin(k64_111, 0),
            Some(31_650_000),
            "35-lane B=64 execution must not backward-clamp 60-lane 64:7:8:0:111"
        );
        let saved_after_partial = costs.retained_durations();
        assert_eq!(
            saved_after_partial.iter().find(|r| r.key == "Speculative:64:7:8:0:96").unwrap().nanos,
            29_680_000
        );
        assert_eq!(
            saved_after_partial.iter().find(|r| r.key == "Speculative:64:7:8:0:111").unwrap().nanos,
            31_650_000
        );
        assert_eq!(
            saved_after_partial.iter().find(|r| r.key == "Speculative:64:7:8:0:128").unwrap().nanos,
            34_890_000,
            "partial-occupancy B=64 window must fall back to last near-full baseline on persistence"
        );

        // 5. Occupancy upgrade (35 -> 60 lanes) immediately discards the under-filled 25.84 ms
        //    window and accepts 34.89 ms (+35%) without post_ttl_spike rejection.
        costs.advance_to(2 * TTL + 10_000, TTL);
        costs.observe(&s64_128, make_test_timing(34_890_000));
        assert_eq!(costs.duration_for_spec_bin(k64_128, 0), Some(34_890_000));

        // 6. Token-underfilled tail on B=1 (2 tokens before EOS) must not pull down 8-token tree1x8.
        let s1_8_tail = make_step(1, 7, 8, 8, 1, 2, 1_024);
        costs.observe(&s1_8_tail, make_test_timing(4_100_000));
        assert_eq!(costs.duration_for_spec_bin(super::Key::from_step(&s1_8), 0), Some(6_610_000));
    }

    #[test]
    fn restore_durations_blocks_cross_batch_undercut_backward_clamping() {
        let make_spec = |name: &str, batch: usize, drafts: usize, width: usize, packed: usize| {
            GraphDescriptor {
                name: name.into(),
                kind: GraphKind::Speculative,
                sampling_mode: SamplingMode::General,
                confidence_width: drafts,
                draft_tokens: drafts,
                handle: 1,
                batch_capacity: batch,
                token_capacity: width,
                packed_token_capacity: packed,
                prefill_capacity: 0,
                estimated_duration_ns: 0,
                input_bindings: vec![],
                tuned_bindings: vec![],
                output_bindings: vec![],
                grammar_delivery: false,
            }
        };
        let graphs = vec![
            make_spec("tree1x8", 1, 7, 8, 8),
            make_spec("s4d6p7", 4, 6, 8, 7),
            make_spec("s4d7p8", 4, 7, 8, 8),
            make_spec("s32d7p128", 32, 7, 8, 128),
            make_spec("s64d7p96", 64, 7, 8, 96),
            make_spec("s64d7p111", 64, 7, 8, 111),
            make_spec("s64d7p128", 64, 7, 8, 128),
        ];
        let mut records = ActionCosts::prepared(&graphs, 8).unwrap().retained_durations();
        for rec in &mut records {
            match rec.key.as_str() {
                "Speculative:1:7:8:0:8" => {
                    rec.nanos = 7_190_000;
                    rec.spec_deep_nanos = Some(7_030_000);
                }
                "Speculative:4:6:8:0:7" => {
                    rec.nanos = 7_630_000;
                    rec.spec_deep_nanos = Some(7_460_000);
                }
                // Poisoned under-filled B=4 wider entry undercutting B=1:
                "Speculative:4:7:8:0:8" => {
                    rec.nanos = 6_760_000;
                    rec.spec_deep_nanos = Some(4_790_000);
                }
                "Speculative:32:7:8:0:128" => {
                    rec.nanos = 31_410_000;
                    rec.spec_deep_nanos = Some(20_800_000);
                }
                "Speculative:64:7:8:0:96" => {
                    rec.nanos = 29_680_000;
                    rec.spec_deep_nanos = Some(19_500_000);
                }
                "Speculative:64:7:8:0:111" => {
                    rec.nanos = 31_650_000;
                    rec.spec_deep_nanos = Some(21_000_000);
                }
                // Poisoned under-filled B=64 wider entry undercutting B=32:
                "Speculative:64:7:8:0:128" => {
                    rec.nanos = 25_840_000;
                    rec.spec_deep_nanos = Some(17_090_000);
                }
                _ => {}
            }
        }
        let mut restored = ActionCosts::prepared(&graphs, 8).unwrap();
        restored.restore_durations(&records).unwrap();
        let after = restored.retained_durations();
        let find = |k: &str| after.iter().find(|r| r.key == k).unwrap();
        // 4:6:8:0:7 must NOT be backward-clamped down to 4:7:8:0:8's undercut values.
        assert_eq!(find("Speculative:4:6:8:0:7").nanos, 7_630_000);
        assert_eq!(find("Speculative:4:6:8:0:7").spec_deep_nanos, Some(7_460_000));
        // 64:7:8:0:96 and 64:7:8:0:111 must NOT be backward-clamped down to 25.84 ms / 17.09 ms.
        assert_eq!(find("Speculative:64:7:8:0:96").nanos, 29_680_000);
        assert_eq!(find("Speculative:64:7:8:0:111").nanos, 31_650_000);
        assert_eq!(find("Speculative:64:7:8:0:96").spec_deep_nanos, Some(19_500_000));
        assert_eq!(find("Speculative:64:7:8:0:111").spec_deep_nanos, Some(21_000_000));
        // Round-trip idempotence holds on restored records.
        assert_eq!(after, records);
    }

    #[test]
    fn spec_bin_last_full_nanos_requires_near_full_median_not_single_incoming_sample() {
        const TTL: u64 = 30_000_000_000;
        let make_spec = |name: &str, batch: usize, drafts: usize, width: usize, packed: usize| {
            GraphDescriptor {
                name: name.into(),
                kind: GraphKind::Speculative,
                sampling_mode: SamplingMode::General,
                confidence_width: drafts,
                draft_tokens: drafts,
                handle: 1,
                batch_capacity: batch,
                token_capacity: width,
                packed_token_capacity: packed,
                prefill_capacity: 0,
                estimated_duration_ns: 0,
                input_bindings: vec![],
                tuned_bindings: vec![],
                output_bindings: vec![],
                grammar_delivery: false,
            }
        };
        let make_step = |batch: usize, active_lanes: usize| ScheduledStep {
            draft_tokens: 7,
            kind: GraphKind::Speculative,
            batch_capacity: batch,
            token_capacity: 8,
            packed_token_capacity: 128,
            mixed: None,
            lanes: (0..active_lanes)
                .map(|slot| super::super::ScheduledLane {
                    request: super::super::RequestHandle {
                        slot: slot as u32,
                        generation: 1,
                    },
                    start_position: 1_024,
                    tokens: 8,
                })
                .collect(),
            requires_feedback: false,
        };
        let graphs = vec![
            make_spec("s32d7p128", 32, 7, 8, 128),
            make_spec("s64d7p128", 64, 7, 8, 128),
        ];
        let mut costs = ActionCosts::prepared(&graphs, 8).unwrap();
        costs.advance_to(1_000, TTL);

        // Establish a near-full baseline (60/64 lanes, 35 ms) in spec_bin_last_full_nanos.
        let s64_full = make_step(64, 60);
        costs.observe(&s64_full, make_test_timing(35_000_000));
        costs.observe(&s64_full, make_test_timing(35_000_000));

        // After TTL expiry, collect five 45-lane partial-occupancy samples (28 ms).
        costs.advance_to(TTL + 5_000, TTL);
        let s64_45 = make_step(64, 45);
        for _ in 0..5 {
            costs.observe(&s64_45, make_test_timing(28_000_000));
        }

        // Feed one 52-lane near-full sample (52/64 = 81.25% >= 80%, while 52*4 <= 45*5 so
        // occupancy_upgrade is false and keep_window is true). The 6-sample rolling median
        // stays at 28 ms / 45 lanes; spec_bin_last_full_nanos must retain the 35 ms baseline.
        let s64_52 = make_step(64, 52);
        costs.observe(&s64_52, make_test_timing(34_000_000));
        assert_eq!(costs.duration_for_spec_bin(super::Key::from_step(&s64_full), 0), Some(28_000_000));
        let saved = costs.retained_durations();
        assert_eq!(
            saved.iter().find(|r| r.key == "Speculative:64:7:8:0:128").unwrap().nanos,
            35_000_000,
            "single near-full incoming sample must not overwrite last_full_nanos with a partial median"
        );
    }

    #[test]
    fn cross_batch_undercut_handles_rectangular_and_ragged_speculative_peers() {
        let make_spec = |name: &str, batch: usize, drafts: usize, width: usize, packed: usize| {
            GraphDescriptor {
                name: name.into(),
                kind: GraphKind::Speculative,
                sampling_mode: SamplingMode::General,
                confidence_width: drafts,
                draft_tokens: drafts,
                handle: 1,
                batch_capacity: batch,
                token_capacity: width,
                packed_token_capacity: packed,
                prefill_capacity: 0,
                estimated_duration_ns: 0,
                input_bindings: vec![],
                tuned_bindings: vec![],
                output_bindings: vec![],
                grammar_delivery: false,
            }
        };
        // Case 1: rectangular B=1 (packed == 0, target 8 tokens) vs ragged B=4 (packed == 8).
        let graphs_rect_small = vec![
            make_spec("rect1x8", 1, 7, 8, 0),
            make_spec("rag4d6p7", 4, 6, 8, 7),
            make_spec("rag4d7p8", 4, 7, 8, 8),
        ];
        let mut records_1 = ActionCosts::prepared(&graphs_rect_small, 8)
            .unwrap()
            .retained_durations();
        for rec in &mut records_1 {
            match rec.key.as_str() {
                "Speculative:1:7:8:0:0" => rec.nanos = 7_200_000,
                "Speculative:4:6:8:0:7" => rec.nanos = 7_600_000,
                // Under-filled ragged B=4 undercuts rectangular B=1:
                "Speculative:4:7:8:0:8" => rec.nanos = 6_500_000,
                _ => {}
            }
        }
        let mut restored_1 = ActionCosts::prepared(&graphs_rect_small, 8).unwrap();
        restored_1.restore_durations(&records_1).unwrap();
        let after_1 = restored_1.retained_durations();
        assert_eq!(
            after_1.iter().find(|r| r.key == "Speculative:4:6:8:0:7").unwrap().nanos,
            7_600_000,
            "ragged B=4 undercutting rectangular B=1 must not backward-clamp narrower B=4 sibling"
        );

        // Case 2: ragged B=1 (packed == 8, target 8 tokens) vs rectangular B=4 (packed == 0, target 32 tokens).
        let graphs_rag_small = vec![
            make_spec("rag1x8", 1, 7, 8, 8),
            make_spec("rect4d6", 4, 6, 8, 0),
            make_spec("rect4d7", 4, 7, 8, 0),
        ];
        let mut records_2 = ActionCosts::prepared(&graphs_rag_small, 8)
            .unwrap()
            .retained_durations();
        for rec in &mut records_2 {
            match rec.key.as_str() {
                "Speculative:1:7:8:0:8" => rec.nanos = 7_200_000,
                "Speculative:4:6:8:0:0" => rec.nanos = 14_000_000,
                // Under-filled rectangular B=4 undercuts ragged B=1:
                "Speculative:4:7:8:0:0" => rec.nanos = 6_500_000,
                _ => {}
            }
        }
        let mut restored_2 = ActionCosts::prepared(&graphs_rag_small, 8).unwrap();
        restored_2.restore_durations(&records_2).unwrap();
        let after_2 = restored_2.retained_durations();
        assert_eq!(
            after_2.iter().find(|r| r.key == "Speculative:4:6:8:0:0").unwrap().nanos,
            14_000_000,
            "rectangular B=4 undercutting ragged B=1 must not backward-clamp narrower B=4 sibling"
        );
    }

    #[test]
    fn partial_in_domain_sibling_clamp_preserves_last_full_baseline_for_persistence() {
        const TTL: u64 = 30_000_000_000;
        let make_spec = |name: &str, batch: usize, drafts: usize, width: usize, packed: usize| {
            GraphDescriptor {
                name: name.into(),
                kind: GraphKind::Speculative,
                sampling_mode: SamplingMode::General,
                confidence_width: drafts,
                draft_tokens: drafts,
                handle: 1,
                batch_capacity: batch,
                token_capacity: width,
                packed_token_capacity: packed,
                prefill_capacity: 0,
                estimated_duration_ns: 0,
                input_bindings: vec![],
                tuned_bindings: vec![],
                output_bindings: vec![],
                grammar_delivery: false,
            }
        };
        let make_step = |packed: usize, active_lanes: usize, pos: u64| ScheduledStep {
            draft_tokens: 7,
            kind: GraphKind::Speculative,
            batch_capacity: 64,
            token_capacity: 8,
            packed_token_capacity: packed,
            mixed: None,
            lanes: (0..active_lanes)
                .map(|slot| super::super::ScheduledLane {
                    request: super::super::RequestHandle {
                        slot: slot as u32,
                        generation: 1,
                    },
                    start_position: pos,
                    tokens: 8,
                })
                .collect(),
            requires_feedback: false,
        };
        let graphs = vec![
            make_spec("s32d7p128", 32, 7, 8, 128),
            make_spec("s64x1", 64, 0, 1, 64),
            make_spec("s64d7p96", 64, 7, 8, 96),
            make_spec("s64d7p128", 64, 7, 8, 128),
        ];
        let mut costs = ActionCosts::prepared(&graphs, 8).unwrap();
        costs.advance_to(1_000, TTL);

        // Establish 60-lane near-full shallow baselines in spec_bins[0].last_full_nanos.
        let s64_96_60 = make_step(96, 60, 1_024);
        let s64_128_60 = make_step(128, 60, 1_024);
        let k64_96 = super::Key::from_step(&s64_96_60);
        for (step, ns) in [(&s64_96_60, 35_000_000u64), (&s64_128_60, 36_000_000)] {
            costs.observe(step, make_test_timing(ns));
            costs.observe(step, make_test_timing(ns));
        }

        // Case 1 (fresh sibling): after TTL, measure both shapes at 40 lanes (in-domain > 32,
        // but 62.5% < 80% near-full threshold). 64:7:8:0:128 at 25 ms (>5% faster than 28 ms)
        // clamps live 64:7:8:0:96 to 25 ms, while last_full_nanos and persistence
        // retain the 60-lane 35 ms baseline.
        costs.advance_to(TTL + 5_000, TTL);
        let s64_96_40 = make_step(96, 40, 1_024);
        let s64_128_40 = make_step(128, 40, 1_024);
        costs.observe(&s64_96_40, make_test_timing(28_000_000));
        costs.observe(&s64_96_40, make_test_timing(28_000_000));
        costs.observe(&s64_128_40, make_test_timing(25_000_000));
        costs.observe(&s64_128_40, make_test_timing(25_000_000));

        assert_eq!(costs.duration_for_spec_bin(k64_96, 0), Some(25_000_000));
        assert_eq!(costs.entry(k64_96).unwrap().spec_bins[0].last_full_nanos, 35_000_000);
        let saved_fresh = costs.retained_durations();
        assert_eq!(
            saved_fresh.iter().find(|r| r.key == "Speculative:64:7:8:0:96").unwrap().nanos,
            35_000_000,
            "fresh 40-lane sibling clamp must retain 60-lane last_full baseline on persistence"
        );
        assert_eq!(
            saved_fresh.iter().find(|r| r.key == "Speculative:64:7:8:0:128").unwrap().nanos,
            36_000_000
        );

        // Case 2 (stale sibling): re-measure 64:7:8:0:96 and width-1 64:0:1:0:64 at 40 lanes,
        // expire TTL so both are stale (!live_stale_recheck), then observe 40-lane 64:7:8:0:128
        // at 24 ms. Stale clamping must keep seeded == false, report observed_at_ns == None
        // (never Some(0)), remain stale even at now_ns == 0, cap width-1 tokens at 40 (cohort
        // target, never 64), preserve last_full_nanos == 35 ms, and never persist 24 ms.
        let s64_x1_40 = ScheduledStep {
            draft_tokens: 0,
            kind: GraphKind::Speculative,
            batch_capacity: 64,
            token_capacity: 1,
            packed_token_capacity: 64,
            mixed: None,
            lanes: (0..40)
                .map(|slot| super::super::ScheduledLane {
                    request: super::super::RequestHandle {
                        slot: slot as u32,
                        generation: 1,
                    },
                    start_position: 1_024,
                    tokens: 1,
                })
                .collect(),
            requires_feedback: false,
        };
        let k64_x1 = super::Key::from_step(&s64_x1_40);
        costs.advance_to(2 * TTL + 10_000, TTL);
        costs.observe(&s64_96_40, make_test_timing(28_000_000));
        costs.observe(&s64_96_40, make_test_timing(28_000_000));
        costs.observe(&s64_x1_40, make_test_timing(26_000_000));
        costs.observe(&s64_x1_40, make_test_timing(26_000_000));
        costs.advance_to(3 * TTL + 15_000, TTL);
        assert!(!costs.is_fresh_for_spec_bin(k64_96, 0));
        costs.observe(&s64_128_40, make_test_timing(24_000_000));
        costs.observe(&s64_128_40, make_test_timing(24_000_000));

        assert_eq!(costs.duration_for_spec_bin(k64_96, 0), Some(24_000_000));
        assert_eq!(
            costs.observation_for_spec_bin(k64_96, 0),
            Some((24_000_000, None, false)),
            "partial-occupancy stale sibling clamp must report observed_at_ns = None, not Some(0)"
        );
        let entry_96 = costs.entry(k64_96).unwrap();
        assert!(!entry_96.spec_bins[0].seeded);
        assert_eq!(entry_96.spec_bins[0].state, super::ObservationState::Unmeasured);
        assert!(!entry_96.spec_bin_fresh(0, 0, TTL));
        assert!(!entry_96.fresh(0, TTL));
        assert_eq!(entry_96.spec_bins[0].lanes, 40);
        assert_eq!(entry_96.spec_bins[0].tokens, 96);
        assert_eq!(entry_96.spec_bins[0].last_full_nanos, 35_000_000);
        let entry_x1 = costs.entry(k64_x1).unwrap();
        assert_eq!(entry_x1.spec_bins[0].lanes, 40);
        assert_eq!(
            entry_x1.spec_bins[0].tokens, 40,
            "clamping width-1 sibling from 40-lane wider shape must cap tokens to 40*1, not 64"
        );
        let saved_stale = costs.retained_durations();
        assert_eq!(
            saved_stale.iter().find(|r| r.key == "Speculative:64:7:8:0:96").unwrap().nanos,
            35_000_000,
            "stale 40-lane sibling clamp must retain 60-lane last_full baseline on persistence"
        );
        assert_eq!(
            saved_stale.iter().find(|r| r.key == "Speculative:64:7:8:0:128").unwrap().nanos,
            36_000_000
        );

        // Case 3 (stale sibling without prior near-full baseline on deep bin 1): 40-lane clamp
        // must leave last_full_nanos == 0, report observed_at_ns == None, and persist None.
        let s64_96_40_deep = make_step(96, 40, 80_000);
        let s64_128_40_deep = make_step(128, 40, 80_000);
        costs.observe(&s64_96_40_deep, make_test_timing(20_000_000));
        costs.observe(&s64_96_40_deep, make_test_timing(20_000_000));
        costs.advance_to(4 * TTL + 20_000, TTL);
        costs.observe(&s64_128_40_deep, make_test_timing(17_000_000));
        costs.observe(&s64_128_40_deep, make_test_timing(17_000_000));
        assert_eq!(
            costs.observation_for_spec_bin(k64_96, 1),
            Some((17_000_000, None, false))
        );
        let entry_96_deep = costs.entry(k64_96).unwrap();
        assert!(!entry_96_deep.spec_bins[1].seeded);
        assert_eq!(entry_96_deep.spec_bins[1].last_full_nanos, 0);
        let saved_deep = costs.retained_durations();
        assert_eq!(
            saved_deep.iter().find(|r| r.key == "Speculative:64:7:8:0:96").unwrap().spec_deep_nanos,
            None,
            "40-lane stale clamp without a near-full deep prior must not persist a partial deep cost"
        );
    }

    #[test]
    fn restored_batch_one_speculative_prior_rejects_token_underfilled_lower_tail() {
        const TTL: u64 = 30_000_000_000;
        let graphs = vec![GraphDescriptor {
            name: "tree1x8".into(),
            kind: GraphKind::Speculative,
            sampling_mode: SamplingMode::General,
            confidence_width: 7,
            draft_tokens: 7,
            handle: 1,
            batch_capacity: 1,
            token_capacity: 8,
            packed_token_capacity: 8,
            prefill_capacity: 0,
            estimated_duration_ns: 0,
            input_bindings: vec![],
            tuned_bindings: vec![],
            output_bindings: vec![],
            grammar_delivery: false,
        }];
        let mut records = ActionCosts::prepared(&graphs, 8).unwrap().retained_durations();
        records[0].nanos = 6_610_000;

        let mut costs = ActionCosts::prepared(&graphs, 8).unwrap();
        costs.restore_durations(&records).unwrap();
        costs.advance_to(1_000, TTL);

        let make_b1_step = |tokens: usize| ScheduledStep {
            draft_tokens: 7,
            kind: GraphKind::Speculative,
            batch_capacity: 1,
            token_capacity: 8,
            packed_token_capacity: 8,
            mixed: None,
            lanes: vec![super::super::ScheduledLane {
                request: super::super::RequestHandle { slot: 0, generation: 1 },
                start_position: 1_024,
                tokens,
            }],
            requires_feedback: false,
        };
        let tail_step = make_b1_step(2);
        let full_step = make_b1_step(8);
        let key = super::Key::from_step(&full_step);

        // Restored batch=1 prior (prev_seeded == true, prev_batch == 0) must reject a faster
        // 2-token EOS tail so partial-width decode steps cannot pull down the full-width prior.
        costs.observe(&tail_step, make_test_timing(4_100_000));
        costs.observe(&tail_step, make_test_timing(4_100_000));
        assert_eq!(costs.duration_for_spec_bin(key, 0), Some(6_610_000));
        assert_eq!(costs.retained_durations()[0].nanos, 6_610_000);

        // A full-width 8-token observation updates the restored 3-anchor prior via symmetric
        // two-step post-TTL confirmation (6.20 ms is >5% below 6.61 ms).
        costs.observe(&full_step, make_test_timing(6_200_000));
        assert_eq!(costs.duration_for_spec_bin(key, 0), Some(6_610_000));
        costs.observe(&full_step, make_test_timing(6_200_000));
        assert_eq!(costs.duration_for_spec_bin(key, 0), Some(6_200_000));
        assert_eq!(costs.retained_durations()[0].nanos, 6_200_000);
    }

    #[test]
    fn out_of_domain_non_power_of_two_batch_never_persists() {
        const TTL: u64 = 30_000_000_000;
        let make_spec = |name: &str, batch: usize, packed: usize| GraphDescriptor {
            name: name.into(),
            kind: GraphKind::Speculative,
            sampling_mode: SamplingMode::General,
            confidence_width: 7,
            draft_tokens: 7,
            handle: 1,
            batch_capacity: batch,
            token_capacity: 8,
            packed_token_capacity: packed,
            prefill_capacity: 0,
            estimated_duration_ns: 0,
            input_bindings: vec![],
            tuned_bindings: vec![],
            output_bindings: vec![],
            grammar_delivery: false,
        };
        let graphs = vec![make_spec("s8", 8, 64), make_spec("s10", 10, 64)];
        let mut costs = ActionCosts::prepared(&graphs, 8).unwrap();
        costs.advance_to(1_000, TTL);

        // 8 active lanes on batch=10 satisfies 8/10 = 80%, but fits in prev_batch=8
        // so it is out of batch=10's domain and must not persist or anchor last_full_nanos.
        let out_of_domain = ScheduledStep {
            draft_tokens: 7,
            kind: GraphKind::Speculative,
            batch_capacity: 10,
            token_capacity: 8,
            packed_token_capacity: 64,
            mixed: None,
            lanes: (0..8)
                .map(|slot| super::super::ScheduledLane {
                    request: super::super::RequestHandle {
                        slot: slot as u32,
                        generation: 1,
                    },
                    start_position: 1_024,
                    tokens: 8,
                })
                .collect(),
            requires_feedback: false,
        };
        costs.observe(&out_of_domain, make_test_timing(12_000_000));
        costs.observe(&out_of_domain, make_test_timing(12_000_000));
        let key10 = super::Key::from_step(&out_of_domain);
        assert_eq!(costs.entry(key10).unwrap().spec_bins[0].last_full_nanos, 0);
        let saved = costs.retained_durations();
        assert_eq!(
            saved
                .iter()
                .find(|r| r.key == "Speculative:10:7:8:0:64")
                .unwrap()
                .nanos,
            0,
            "out-of-domain 8-lane observation on batch=10 (prev_batch=8) must not persist"
        );
    }

    #[test]
    fn near_full_width_one_and_rectangular_speculative_shapes_persist_and_reject_eos_tails() {
        const TTL: u64 = 30_000_000_000;
        let make_spec = |name: &str, batch: usize, drafts: usize, width: usize, packed: usize| {
            GraphDescriptor {
                name: name.into(),
                kind: GraphKind::Speculative,
                sampling_mode: SamplingMode::General,
                confidence_width: drafts,
                draft_tokens: drafts,
                handle: 1,
                batch_capacity: batch,
                token_capacity: width,
                packed_token_capacity: packed,
                prefill_capacity: 0,
                estimated_duration_ns: 0,
                input_bindings: vec![],
                tuned_bindings: vec![],
                output_bindings: vec![],
                grammar_delivery: false,
            }
        };
        let make_lanes = |lane_tokens: &[usize]| -> Vec<super::super::ScheduledLane> {
            lane_tokens
                .iter()
                .enumerate()
                .map(|(slot, &tokens)| super::super::ScheduledLane {
                    request: super::super::RequestHandle {
                        slot: slot as u32,
                        generation: 1,
                    },
                    start_position: 1_024,
                    tokens,
                })
                .collect()
        };
        let graphs = vec![
            make_spec("s8d7p64", 8, 7, 8, 64),
            make_spec("s16d7p128", 16, 7, 8, 128),
            make_spec("s32x1", 32, 0, 1, 32),
            make_spec("s64x1", 64, 0, 1, 64),
        ];
        let mut costs = ActionCosts::prepared(&graphs, 8).unwrap();
        costs.advance_to(1_000, TTL);

        // 1. Rectangular B=16, W=8, P=128 at 13/16 full-width lanes (81.25% >= 80%, 104 tokens)
        //    must anchor last_full_nanos and persist; 13/16 lanes with an EOS tail (98 < 104)
        //    must not persist.
        let s16_eos = ScheduledStep {
            draft_tokens: 7,
            kind: GraphKind::Speculative,
            batch_capacity: 16,
            token_capacity: 8,
            packed_token_capacity: 128,
            mixed: None,
            lanes: make_lanes(&[8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 2]),
            requires_feedback: false,
        };
        costs.observe(&s16_eos, make_test_timing(16_000_000));
        costs.observe(&s16_eos, make_test_timing(16_000_000));
        let k16 = super::Key::from_step(&s16_eos);
        assert_eq!(costs.entry(k16).unwrap().spec_bins[0].last_full_nanos, 0);
        assert_eq!(
            costs
                .retained_durations()
                .iter()
                .find(|r| r.key == "Speculative:16:7:8:0:128")
                .unwrap()
                .nanos,
            0
        );

        let s16_near_full = ScheduledStep {
            lanes: make_lanes(&[8; 13]),
            ..s16_eos.clone()
        };
        costs.advance_to(TTL + 5_000, TTL);
        costs.observe(&s16_near_full, make_test_timing(20_000_000));
        costs.observe(&s16_near_full, make_test_timing(20_000_000));
        assert_eq!(costs.entry(k16).unwrap().spec_bins[0].last_full_nanos, 20_000_000);
        assert_eq!(
            costs
                .retained_durations()
                .iter()
                .find(|r| r.key == "Speculative:16:7:8:0:128")
                .unwrap()
                .nanos,
            20_000_000
        );

        // 2. Width-1 B=64, W=1, P=64 at 52/64 lanes (81.25% >= 80%, 52 tokens) persists;
        //    51/64 lanes (79.7% < 80%) does not.
        let s64_51 = ScheduledStep {
            draft_tokens: 0,
            kind: GraphKind::Speculative,
            batch_capacity: 64,
            token_capacity: 1,
            packed_token_capacity: 64,
            mixed: None,
            lanes: make_lanes(&[1; 51]),
            requires_feedback: false,
        };
        let k64_x1 = super::Key::from_step(&s64_51);
        costs.observe(&s64_51, make_test_timing(19_000_000));
        costs.observe(&s64_51, make_test_timing(19_000_000));
        assert_eq!(costs.entry(k64_x1).unwrap().spec_bins[0].last_full_nanos, 0);

        let s64_52 = ScheduledStep {
            lanes: make_lanes(&[1; 52]),
            ..s64_51
        };
        costs.advance_to(2 * TTL + 10_000, TTL);
        costs.observe(&s64_52, make_test_timing(21_000_000));
        costs.observe(&s64_52, make_test_timing(21_000_000));
        assert_eq!(costs.entry(k64_x1).unwrap().spec_bins[0].last_full_nanos, 21_000_000);
        assert_eq!(
            costs
                .retained_durations()
                .iter()
                .find(|r| r.key == "Speculative:64:0:1:0:64")
                .unwrap()
                .nanos,
            21_000_000
        );
    }

    #[test]
    fn sub_full_in_domain_speculative_refresh_clears_staleness_without_poisoning_last_full_prior() {
        const TTL: u64 = 30_000_000_000;
        let make_spec = |name: &str, batch: usize, drafts: usize, width: usize, packed: usize| {
            GraphDescriptor {
                name: name.into(),
                kind: GraphKind::Speculative,
                sampling_mode: SamplingMode::General,
                confidence_width: drafts,
                draft_tokens: drafts,
                handle: 1,
                batch_capacity: batch,
                token_capacity: width,
                packed_token_capacity: packed,
                prefill_capacity: 0,
                estimated_duration_ns: 0,
                input_bindings: vec![],
                tuned_bindings: vec![],
                output_bindings: vec![],
                grammar_delivery: false,
            }
        };
        let make_step = |batch: usize,
                         drafts: usize,
                         width: usize,
                         packed: usize,
                         lane_tokens: &[usize]| ScheduledStep {
            draft_tokens: drafts,
            kind: GraphKind::Speculative,
            batch_capacity: batch,
            token_capacity: width,
            packed_token_capacity: packed,
            mixed: None,
            lanes: lane_tokens
                .iter()
                .enumerate()
                .map(|(slot, &tokens)| super::super::ScheduledLane {
                    request: super::super::RequestHandle {
                        slot: slot as u32,
                        generation: 1,
                    },
                    start_position: 1_024,
                    tokens,
                })
                .collect(),
            requires_feedback: false,
        };
        let graphs = vec![
            make_spec("s2d7p16", 2, 7, 8, 16),
            make_spec("s4d7p28", 4, 7, 8, 28),
            make_spec("s4d7p32", 4, 7, 8, 32),
            make_spec("s32x1", 32, 0, 1, 32),
            make_spec("s64x1", 64, 0, 1, 64),
        ];
        let mut records = ActionCosts::prepared(&graphs, 8).unwrap().retained_durations();
        for rec in &mut records {
            match rec.key.as_str() {
                "Speculative:2:7:8:0:16" => rec.nanos = 9_000_000,
                "Speculative:4:7:8:0:28" => rec.nanos = 13_500_000,
                "Speculative:4:7:8:0:32" => rec.nanos = 14_500_000,
                "Speculative:32:0:1:0:32" => rec.nanos = 12_000_000,
                "Speculative:64:0:1:0:64" => rec.nanos = 22_000_000,
                _ => {}
            }
        }
        let mut costs = ActionCosts::prepared(&graphs, 8).unwrap();
        costs.restore_durations(&records).unwrap();
        costs.advance_to(1_000, TTL);

        // 1. C=3 EOS tail on restored B=4, W=8, P=32 (18 < cohort target 24) must still be rejected.
        let s4_32_c3_eos = make_step(4, 7, 8, 32, &[8, 8, 2]);
        let k4_32 = super::Key::from_step(&s4_32_c3_eos);
        costs.observe(&s4_32_c3_eos, make_test_timing(9_000_000));
        assert!(!costs.is_fresh_for_spec_bin(k4_32, 0));
        assert_eq!(costs.duration_for_spec_bin(k4_32, 0), Some(14_500_000));

        // 2. Full-width C=3 in-domain probes (24 == cohort target 24) on restored 3-anchor priors
        //    for B=4, W=8, P=32 and B=4, W=8, P=28 with sample < bin_prev (>5% below prior)
        //    confirm in two samples and clear staleness while preserving last_full_nanos.
        let s4_32_c3 = make_step(4, 7, 8, 32, &[8, 8, 8]);
        let s4_28_c3 = make_step(4, 7, 8, 28, &[8, 8, 8]);
        let k4_28 = super::Key::from_step(&s4_28_c3);
        costs.observe(&s4_32_c3, make_test_timing(11_500_000));
        costs.observe(&s4_32_c3, make_test_timing(11_500_000));
        costs.observe(&s4_28_c3, make_test_timing(11_000_000));
        costs.observe(&s4_28_c3, make_test_timing(11_000_000));
        assert!(costs.is_fresh_for_spec_bin(k4_32, 0));
        assert!(costs.is_fresh_for_spec_bin(k4_28, 0));
        assert_eq!(costs.duration_for_spec_bin(k4_32, 0), Some(11_500_000));
        assert_eq!(costs.duration_for_spec_bin(k4_28, 0), Some(11_000_000));
        assert_eq!(costs.entry(k4_32).unwrap().spec_bins[0].last_full_nanos, 14_500_000);
        assert_eq!(costs.entry(k4_28).unwrap().spec_bins[0].last_full_nanos, 13_500_000);

        // 3. Full-width C=50 in-domain sub-full probes on restored B=64, W=1, P=64 with
        //    sample < bin_prev confirm in two samples and clear staleness while preserving 22 ms.
        let s64_x1_c50 = make_step(64, 0, 1, 64, &[1; 50]);
        let k64_x1 = super::Key::from_step(&s64_x1_c50);
        costs.observe(&s64_x1_c50, make_test_timing(18_000_000));
        costs.observe(&s64_x1_c50, make_test_timing(18_000_000));
        assert!(costs.is_fresh_for_spec_bin(k64_x1, 0));
        assert_eq!(costs.duration_for_spec_bin(k64_x1, 0), Some(18_000_000));
        assert_eq!(costs.entry(k64_x1).unwrap().spec_bins[0].last_full_nanos, 22_000_000);

        // Persisted costs retain all near-full/restored baselines untouched.
        let saved = costs.retained_durations();
        assert_eq!(
            saved.iter().find(|r| r.key == "Speculative:4:7:8:0:32").unwrap().nanos,
            14_500_000
        );
        assert_eq!(
            saved.iter().find(|r| r.key == "Speculative:4:7:8:0:28").unwrap().nanos,
            13_500_000
        );
        assert_eq!(
            saved.iter().find(|r| r.key == "Speculative:64:0:1:0:64").unwrap().nanos,
            22_000_000
        );
    }

    #[test]
    fn min_batch_above_one_catalog_enforces_near_full_persistence_and_tail_rejection() {
        const TTL: u64 = 30_000_000_000;
        let make_spec = |name: &str, drafts: usize, width: usize, packed: usize| GraphDescriptor {
            name: name.into(),
            kind: GraphKind::Speculative,
            sampling_mode: SamplingMode::General,
            confidence_width: drafts,
            draft_tokens: drafts,
            handle: 1,
            batch_capacity: 4,
            token_capacity: width,
            packed_token_capacity: packed,
            prefill_capacity: 0,
            estimated_duration_ns: 0,
            input_bindings: vec![],
            tuned_bindings: vec![],
            output_bindings: vec![],
            grammar_delivery: false,
        };
        let make_step = |drafts: usize, width: usize, packed: usize, lane_tokens: &[usize]| {
            ScheduledStep {
                draft_tokens: drafts,
                kind: GraphKind::Speculative,
                batch_capacity: 4,
                token_capacity: width,
                packed_token_capacity: packed,
                mixed: None,
                lanes: lane_tokens
                    .iter()
                    .enumerate()
                    .map(|(slot, &tokens)| super::super::ScheduledLane {
                        request: super::super::RequestHandle {
                            slot: slot as u32,
                            generation: 1,
                        },
                        start_position: 1_024,
                        tokens,
                    })
                    .collect(),
                requires_feedback: false,
            }
        };
        // Legal catalog whose smallest prepared speculative batch is B_min = 4 (prev_batch == 0).
        let graphs = vec![
            make_spec("s4d3p16", 3, 4, 16),
            make_spec("s4d7p32", 7, 8, 32),
        ];
        let mut costs = ActionCosts::prepared(&graphs, 8).unwrap();
        costs.advance_to(1_000, TTL);

        // 1. A 1-lane, 1-token (or 1-lane, 8-token) probe on B_min = 4 must NOT anchor
        //    last_full_nanos or persist to disk.
        let one_lane_one_tok = make_step(7, 8, 32, &[1]);
        let one_lane_full = make_step(7, 8, 32, &[8]);
        let k4_w8 = super::Key::from_step(&one_lane_full);
        costs.observe(&one_lane_one_tok, make_test_timing(5_000_000));
        costs.observe(&one_lane_one_tok, make_test_timing(5_000_000));
        costs.observe(&one_lane_full, make_test_timing(6_000_000));
        costs.observe(&one_lane_full, make_test_timing(6_000_000));
        assert_eq!(costs.entry(k4_w8).unwrap().spec_bins[0].last_full_nanos, 0);
        assert_eq!(
            costs
                .retained_durations()
                .iter()
                .find(|r| r.key == "Speculative:4:7:8:0:32")
                .unwrap()
                .nanos,
            0,
            "1-lane observation on B_min=4 must not persist as a full-batch prior"
        );

        // 2. Full 4-lane observation persists cleanly; restored prior must NOT be clamped by
        //    a 1-lane probe on the wider sibling and must reject a faster 4-lane EOS tail.
        let full_w4 = make_step(3, 4, 16, &[4, 4, 4, 4]);
        let full_w8 = make_step(7, 8, 32, &[8, 8, 8, 8]);
        let k4_w4 = super::Key::from_step(&full_w4);
        costs.advance_to(TTL + 5_000, TTL);
        costs.observe(&full_w4, make_test_timing(11_000_000));
        costs.observe(&full_w4, make_test_timing(11_000_000));
        costs.observe(&full_w8, make_test_timing(15_000_000));
        costs.observe(&full_w8, make_test_timing(15_000_000));
        let saved = costs.retained_durations();
        assert_eq!(
            saved.iter().find(|r| r.key == "Speculative:4:3:4:0:16").unwrap().nanos,
            11_000_000
        );
        assert_eq!(
            saved.iter().find(|r| r.key == "Speculative:4:7:8:0:32").unwrap().nanos,
            15_000_000
        );

        let mut restored = ActionCosts::prepared(&graphs, 8).unwrap();
        restored.restore_durations(&saved).unwrap();
        restored.advance_to(1_000, TTL);
        // Faster 4-lane EOS tail (12 < 32 tokens) must be rejected on restored B_min = 4 prior.
        let eos_tail = make_step(7, 8, 32, &[8, 2, 1, 1]);
        restored.observe(&eos_tail, make_test_timing(9_000_000));
        assert_eq!(restored.duration_for_spec_bin(k4_w8, 0), Some(15_000_000));
        // 1-lane probe on wider w8 must NOT clamp restored narrower sibling w4 (11 ms).
        restored.observe(&one_lane_full, make_test_timing(6_000_000));
        restored.observe(&one_lane_full, make_test_timing(6_000_000));
        assert_eq!(
            restored.duration_for_spec_bin(k4_w4, 0),
            Some(11_000_000),
            "1-lane observation on B_min=4 wider sibling must not clamp restored narrower sibling"
        );
        assert_eq!(
            restored
                .retained_durations()
                .iter()
                .find(|r| r.key == "Speculative:4:7:8:0:32")
                .unwrap()
                .nanos,
            15_000_000
        );
    }

    #[test]
    fn occupancy_upgrade_requires_material_lane_or_token_jump_without_one_token_churn() {
        const TTL: u64 = 30_000_000_000;
        let make_spec = |name: &str, batch: usize, drafts: usize, width: usize, packed: usize| {
            GraphDescriptor {
                name: name.into(),
                kind: GraphKind::Speculative,
                sampling_mode: SamplingMode::General,
                confidence_width: drafts,
                draft_tokens: drafts,
                handle: 1,
                batch_capacity: batch,
                token_capacity: width,
                packed_token_capacity: packed,
                prefill_capacity: 0,
                estimated_duration_ns: 0,
                input_bindings: vec![],
                tuned_bindings: vec![],
                output_bindings: vec![],
                grammar_delivery: false,
            }
        };
        let make_step = |batch: usize,
                         drafts: usize,
                         width: usize,
                         packed: usize,
                         lane_tokens: &[usize]| ScheduledStep {
            draft_tokens: drafts,
            kind: GraphKind::Speculative,
            batch_capacity: batch,
            token_capacity: width,
            packed_token_capacity: packed,
            mixed: None,
            lanes: lane_tokens
                .iter()
                .enumerate()
                .map(|(slot, &tokens)| super::super::ScheduledLane {
                    request: super::super::RequestHandle {
                        slot: slot as u32,
                        generation: 1,
                    },
                    start_position: 1_024,
                    tokens,
                })
                .collect(),
            requires_feedback: false,
        };
        let graphs = vec![
            make_spec("s2d7p16", 2, 7, 8, 16),
            make_spec("s4d7p32", 4, 7, 8, 32),
            make_spec("s32x1", 32, 0, 1, 32),
            make_spec("s64x1", 64, 0, 1, 64),
        ];
        let mut costs = ActionCosts::prepared(&graphs, 8).unwrap();
        costs.advance_to(1_000, TTL);

        // 1. +1 token (31 -> 32 on B=4, W=8, P=32) must NOT reset Ring9, demote Confirmed
        //    to SingleSample, or bypass post_ttl_spike.
        let s4_31 = make_step(4, 7, 8, 32, &[8, 8, 8, 7]);
        let s4_32 = make_step(4, 7, 8, 32, &[8, 8, 8, 8]);
        let k4_32 = super::Key::from_step(&s4_32);
        for _ in 0..3 {
            costs.observe(&s4_31, make_test_timing(14_000_000));
        }
        assert_eq!(costs.entry(k4_32).unwrap().spec_bins[0].state, super::ObservationState::Confirmed);
        // Fresh +1 token observation keeps Ring9 (3x 14 ms + 1x 15 ms -> median 14 ms) and Confirmed.
        costs.observe(&s4_32, make_test_timing(15_000_000));
        assert_eq!(costs.entry(k4_32).unwrap().spec_bins[0].state, super::ObservationState::Confirmed);
        assert_eq!(costs.duration_for_spec_bin(k4_32, 0), Some(14_000_000));
        // After TTL expiry, an isolated out-of-band spike on 31 -> 32 tokens is held by the
        // uniform post-TTL MAD confirmation gate (retains 14 ms, remains stale in Confirmed).
        costs.advance_to(TTL + 5_000, TTL);
        costs.observe(&s4_32, make_test_timing(20_000_000));
        assert_eq!(
            costs.entry(k4_32).unwrap().spec_bins[0].state,
            super::ObservationState::Confirmed
        );
        assert!(!costs.is_fresh_for_spec_bin(k4_32, 0));
        assert_eq!(costs.duration_for_spec_bin(k4_32, 0), Some(14_000_000));

        // 2. Width-1 s64_x1: +1 lane (40 -> 41) keeps Confirmed and respects post-TTL MAD hold,
        //    whereas >+25% jump (40 -> 51: 51*4 > 40*5) triggers occupancy_upgrade and accepts
        //    the higher full-cohort latency immediately without waiting for two-step confirmation.
        let s64_40 = make_step(64, 0, 1, 64, &[1; 40]);
        let s64_41 = make_step(64, 0, 1, 64, &[1; 41]);
        let s64_51 = make_step(64, 0, 1, 64, &[1; 51]);
        let k64_x1 = super::Key::from_step(&s64_40);
        costs.advance_to(2 * TTL + 10_000, TTL);
        for _ in 0..3 {
            costs.observe(&s64_40, make_test_timing(16_000_000));
        }
        costs.observe(&s64_41, make_test_timing(17_000_000));
        assert_eq!(costs.entry(k64_x1).unwrap().spec_bins[0].state, super::ObservationState::Confirmed);
        assert_eq!(costs.duration_for_spec_bin(k64_x1, 0), Some(16_000_000));

        costs.advance_to(3 * TTL + 15_000, TTL);
        costs.observe(&s64_41, make_test_timing(24_000_000));
        assert_eq!(
            costs.entry(k64_x1).unwrap().spec_bins[0].state,
            super::ObservationState::Confirmed
        );
        assert!(!costs.is_fresh_for_spec_bin(k64_x1, 0));
        assert_eq!(costs.duration_for_spec_bin(k64_x1, 0), Some(16_000_000));

        // Material >+25% lane jump (40 -> 51) resets window and bypasses post-TTL MAD hold.
        costs.advance_to(4 * TTL + 20_000, TTL);
        costs.observe(&s64_51, make_test_timing(24_000_000));
        assert_eq!(
            costs.entry(k64_x1).unwrap().spec_bins[0].state,
            super::ObservationState::SingleSample
        );
        assert!(costs.is_fresh_for_spec_bin(k64_x1, 0));
        assert_eq!(costs.duration_for_spec_bin(k64_x1, 0), Some(24_000_000));
    }

    #[test]
    fn narrowed_draft_packed_speculative_graphs_persist_and_clear_staleness_at_effective_width() {
        const TTL: u64 = 30_000_000_000;
        let make_spec = |name: &str, batch: usize, drafts: usize, width: usize, packed: usize| {
            GraphDescriptor {
                name: name.into(),
                kind: GraphKind::Speculative,
                sampling_mode: SamplingMode::General,
                confidence_width: drafts,
                draft_tokens: drafts,
                handle: 1,
                batch_capacity: batch,
                token_capacity: width,
                packed_token_capacity: packed,
                prefill_capacity: 0,
                estimated_duration_ns: 0,
                input_bindings: vec![],
                tuned_bindings: vec![],
                output_bindings: vec![],
                grammar_delivery: false,
            }
        };
        let make_step = |batch: usize,
                         drafts: usize,
                         width: usize,
                         packed: usize,
                         lane_tokens: &[usize]| ScheduledStep {
            draft_tokens: drafts,
            kind: GraphKind::Speculative,
            batch_capacity: batch,
            token_capacity: width,
            packed_token_capacity: packed,
            mixed: None,
            lanes: lane_tokens
                .iter()
                .enumerate()
                .map(|(slot, &tokens)| super::super::ScheduledLane {
                    request: super::super::RequestHandle {
                        slot: slot as u32,
                        generation: 1,
                    },
                    start_position: 1_024,
                    tokens,
                })
                .collect(),
            requires_feedback: false,
        };
        // Narrowed-draft packed graphs (`drafts + 1 < token_capacity`):
        // effective per-lane width is `min(6, 3 + 1) = 4`, so 100%-occupancy token counts are
        // 4 on `B=1, D=3, W=6, P=6` and 16 on `B=4, D=3, W=6, P=24`.
        let graphs = vec![
            make_spec("s1d3w6p6", 1, 3, 6, 6),
            make_spec("s2d3w6p12", 2, 3, 6, 12),
            make_spec("s4d3w6p24", 4, 3, 6, 24),
            make_spec("s4d5w6p24", 4, 5, 6, 24),
        ];
        let mut costs = ActionCosts::prepared(&graphs, 6).unwrap();
        costs.advance_to(1_000, TTL);

        let b1_eos = make_step(1, 3, 6, 6, &[2]);
        let b1_full = make_step(1, 3, 6, 6, &[4]);
        let b4_eos = make_step(4, 3, 6, 24, &[4, 4, 4, 2]);
        let b4_c3 = make_step(4, 3, 6, 24, &[4, 4, 4]);
        let b4_full = make_step(4, 3, 6, 24, &[4, 4, 4, 4]);
        let b4_wider_c3 = make_step(4, 5, 6, 24, &[6, 6, 6]);
        let b4_wider_full = make_step(4, 5, 6, 24, &[6, 6, 6, 6]);
        let k1 = super::Key::from_step(&b1_full);
        let k4 = super::Key::from_step(&b4_full);

        // 1. Per-lane EOS tails below effective cohort width (2 < 4 on B=1, 14 < 16 on B=4)
        //    must not anchor last_full_nanos or persist.
        costs.observe(&b1_eos, make_test_timing(4_500_000));
        costs.observe(&b1_eos, make_test_timing(4_500_000));
        costs.observe(&b4_eos, make_test_timing(9_000_000));
        costs.observe(&b4_eos, make_test_timing(9_000_000));
        assert_eq!(costs.entry(k1).unwrap().spec_bins[0].last_full_nanos, 0);
        assert_eq!(costs.entry(k4).unwrap().spec_bins[0].last_full_nanos, 0);
        let saved_eos = costs.retained_durations();
        assert_eq!(saved_eos.iter().find(|r| r.key == "Speculative:1:3:6:0:6").unwrap().nanos, 0);
        assert_eq!(saved_eos.iter().find(|r| r.key == "Speculative:4:3:6:0:24").unwrap().nanos, 0);

        // 2. 100%-occupancy observations at effective width (1x4=4 and 4x4=16) anchor
        //    last_full_nanos and persist via retained_durations().
        costs.advance_to(TTL + 5_000, TTL);
        costs.observe(&b1_full, make_test_timing(6_400_000));
        costs.observe(&b1_full, make_test_timing(6_400_000));
        costs.observe(&b4_full, make_test_timing(12_800_000));
        costs.observe(&b4_full, make_test_timing(12_800_000));
        assert_eq!(costs.entry(k1).unwrap().spec_bins[0].last_full_nanos, 6_400_000);
        assert_eq!(costs.entry(k4).unwrap().spec_bins[0].last_full_nanos, 12_800_000);
        let saved_full = costs.retained_durations();
        assert_eq!(
            saved_full.iter().find(|r| r.key == "Speculative:1:3:6:0:6").unwrap().nanos,
            6_400_000
        );
        assert_eq!(
            saved_full.iter().find(|r| r.key == "Speculative:4:3:6:0:24").unwrap().nanos,
            12_800_000
        );

        // 3. Restored Schema-4 priors reject faster EOS tails while accepting faster
        //    effective-width full-occupancy live observations and clearing staleness.
        let mut restored = ActionCosts::prepared(&graphs, 6).unwrap();
        restored.restore_durations(&saved_full).unwrap();
        restored.advance_to(1_000, TTL);
        restored.observe(&b1_eos, make_test_timing(4_000_000));
        restored.observe(&b4_eos, make_test_timing(8_500_000));
        assert!(!restored.is_fresh_for_spec_bin(k1, 0));
        assert!(!restored.is_fresh_for_spec_bin(k4, 0));
        assert_eq!(restored.duration_for_spec_bin(k1, 0), Some(6_400_000));
        assert_eq!(restored.duration_for_spec_bin(k4, 0), Some(12_800_000));

        restored.observe(&b1_full, make_test_timing(5_800_000));
        restored.observe(&b1_full, make_test_timing(5_800_000));
        restored.observe(&b4_full, make_test_timing(11_400_000));
        restored.observe(&b4_full, make_test_timing(11_400_000));
        assert!(restored.is_fresh_for_spec_bin(k1, 0));
        assert!(restored.is_fresh_for_spec_bin(k4, 0));
        assert_eq!(restored.duration_for_spec_bin(k1, 0), Some(5_800_000));
        assert_eq!(restored.duration_for_spec_bin(k4, 0), Some(11_400_000));
        assert_eq!(restored.entry(k1).unwrap().spec_bins[0].last_full_nanos, 5_800_000);
        assert_eq!(restored.entry(k4).unwrap().spec_bins[0].last_full_nanos, 11_400_000);

        // 4. After both partial-occupancy and full-occupancy sibling clamping from wider
        //    B=4, D=5, W=6, P=24 onto stale B=4, D=3, W=6, P=24, clamped tokens respect
        //    effective cohort width (12 for 3 lanes) and a faster full-occupancy observation
        //    updates cleanly and clears staleness without looping RefreshStart.
        restored.advance_to(TTL + 5_000, TTL);
        restored.observe(&b4_c3, make_test_timing(11_000_000));
        restored.observe(&b4_c3, make_test_timing(11_000_000));
        restored.advance_to(2 * TTL + 10_000, TTL);
        restored.observe(&b4_wider_c3, make_test_timing(10_200_000));
        restored.observe(&b4_wider_c3, make_test_timing(10_200_000));
        assert_eq!(restored.entry(k4).unwrap().spec_bins[0].lanes, 3);
        assert_eq!(restored.entry(k4).unwrap().spec_bins[0].tokens, 12);
        assert!(!restored.is_fresh_for_spec_bin(k4, 0));
        restored.observe(&b4_c3, make_test_timing(9_800_000));
        assert!(restored.is_fresh_for_spec_bin(k4, 0));
        assert_eq!(restored.duration_for_spec_bin(k4, 0), Some(9_800_000));

        restored.advance_to(3 * TTL + 15_000, TTL);
        restored.observe(&b4_wider_full, make_test_timing(9_500_000));
        restored.observe(&b4_wider_full, make_test_timing(9_500_000));
        assert!(restored.entry(k4).unwrap().spec_bins[0].seeded);
        assert!(!restored.is_fresh_for_spec_bin(k4, 0));
        restored.observe(&b4_full, make_test_timing(9_100_000));
        assert!(restored.is_fresh_for_spec_bin(k4, 0));
        assert_eq!(restored.duration_for_spec_bin(k4, 0), Some(9_100_000));
        assert_eq!(restored.entry(k4).unwrap().spec_bins[0].last_full_nanos, 9_100_000);

        // 5. set_measured records full effective cohort tokens (16, not 24) so a subsequent
        //    faster full-occupancy live observation is not rejected as token-underfilled.
        let mut seeded_by_helper = ActionCosts::prepared(&graphs, 6).unwrap();
        seeded_by_helper.advance_to(1_000, TTL);
        seeded_by_helper.set_measured(&b4_full, 12_000_000);
        assert_eq!(seeded_by_helper.entry(k4).unwrap().spec_bins[0].tokens, 16);
        seeded_by_helper.advance_to(TTL + 5_000, TTL);
        seeded_by_helper.observe(&b4_full, make_test_timing(10_500_000));
        assert!(seeded_by_helper.is_fresh_for_spec_bin(k4, 0));
        assert_eq!(seeded_by_helper.duration_for_spec_bin(k4, 0), Some(10_500_000));
    }

    #[test]
    fn near_full_wider_sibling_clamp_keeps_last_full_consistent_across_repeated_samples() {
        const TTL: u64 = 30_000_000_000;
        let make_spec = |name: &str, batch: usize, drafts: usize, width: usize, packed: usize| {
            GraphDescriptor {
                name: name.into(),
                kind: GraphKind::Speculative,
                sampling_mode: SamplingMode::General,
                confidence_width: drafts,
                draft_tokens: drafts,
                handle: 1,
                batch_capacity: batch,
                token_capacity: width,
                packed_token_capacity: packed,
                prefill_capacity: 0,
                estimated_duration_ns: 0,
                input_bindings: vec![],
                tuned_bindings: vec![],
                output_bindings: vec![],
                grammar_delivery: false,
            }
        };
        let make_step = |batch: usize,
                         drafts: usize,
                         width: usize,
                         packed: usize,
                         lane_tokens: &[usize]| ScheduledStep {
            draft_tokens: drafts,
            kind: GraphKind::Speculative,
            batch_capacity: batch,
            token_capacity: width,
            packed_token_capacity: packed,
            mixed: None,
            lanes: lane_tokens
                .iter()
                .enumerate()
                .map(|(slot, &tokens)| super::super::ScheduledLane {
                    request: super::super::RequestHandle {
                        slot: slot as u32,
                        generation: 1,
                    },
                    start_position: 1_024,
                    tokens,
                })
                .collect(),
            requires_feedback: false,
        };
        let graphs = vec![
            make_spec("s2d7p16", 2, 7, 8, 16),
            make_spec("s4d3p16", 4, 3, 4, 16),
            make_spec("s4d7p32", 4, 7, 8, 32),
        ];
        let narrow_c3 = make_step(4, 3, 4, 16, &[4, 4, 4]);
        let narrow_full = make_step(4, 3, 4, 16, &[4, 4, 4, 4]);
        let wide_full = make_step(4, 7, 8, 32, &[8, 8, 8, 8]);
        let k_narrow = super::Key::from_step(&narrow_full);

        // Case 1: narrower sibling observed only at partial occupancy (C=3 on B=4,
        // last_full_nanos == 0). Repeated faster near-full observations on the wider sibling
        // clamp the live estimate while keeping last_full_nanos == 0 and persisted nanos == 0
        // identically after both the first (fresh branch) and follow-up (live_stale_recheck)
        // clamping passes.
        let mut costs = ActionCosts::prepared(&graphs, 8).unwrap();
        costs.advance_to(1_000, TTL);
        costs.observe(&narrow_c3, make_test_timing(14_000_000));
        costs.observe(&narrow_c3, make_test_timing(14_000_000));
        assert_eq!(costs.entry(k_narrow).unwrap().spec_bins[0].last_full_nanos, 0);

        // First confirmed near-full wider clamping pass (12 ms < 14 ms by >5%): fresh branch.
        costs.observe(&wide_full, make_test_timing(12_000_000));
        costs.observe(&wide_full, make_test_timing(12_000_000));
        assert_eq!(costs.duration_for_spec_bin(k_narrow, 0), Some(12_000_000));
        assert_eq!(
            costs.entry(k_narrow).unwrap().spec_bins[0].state,
            super::ObservationState::StaleSingleSample
        );
        assert_eq!(costs.entry(k_narrow).unwrap().spec_bins[0].last_full_nanos, 0);
        assert_eq!(
            costs
                .retained_durations()
                .iter()
                .find(|r| r.key == "Speculative:4:3:4:0:16")
                .unwrap()
                .nanos,
            0
        );

        // Follow-up faster near-full wider observations lowering the trimmed mean to 11.0 ms
        // (7 samples: 2x 12 ms + 5x 11 ms drops 2 extremes per side) enter the !spec_bin_fresh
        // live_stale_recheck path and keep last_full_nanos == 0.
        for _ in 0..5 {
            costs.observe(&wide_full, make_test_timing(11_000_000));
        }
        assert_eq!(costs.duration_for_spec_bin(k_narrow, 0), Some(11_000_000));
        assert_eq!(costs.entry(k_narrow).unwrap().spec_bins[0].last_full_nanos, 0);
        assert_eq!(
            costs
                .retained_durations()
                .iter()
                .find(|r| r.key == "Speculative:4:3:4:0:16")
                .unwrap()
                .nanos,
            0
        );

        // Case 2: narrower sibling already carries a near-full baseline (13 ms), then observes
        // fresh partial-occupancy 14 ms. Both the first (12 ms) and follow-up (11 ms) near-full
        // wider clamping passes tighten last_full_nanos consistently.
        let mut with_baseline = ActionCosts::prepared(&graphs, 8).unwrap();
        with_baseline.advance_to(1_000, TTL);
        with_baseline.observe(&narrow_full, make_test_timing(13_000_000));
        with_baseline.observe(&narrow_full, make_test_timing(13_000_000));
        with_baseline.advance_to(TTL + 5_000, TTL);
        with_baseline.observe(&narrow_c3, make_test_timing(14_000_000));
        with_baseline.observe(&narrow_c3, make_test_timing(14_000_000));
        assert_eq!(with_baseline.entry(k_narrow).unwrap().spec_bins[0].last_full_nanos, 13_000_000);

        with_baseline.observe(&wide_full, make_test_timing(12_000_000));
        with_baseline.observe(&wide_full, make_test_timing(12_000_000));
        assert_eq!(with_baseline.entry(k_narrow).unwrap().spec_bins[0].last_full_nanos, 12_000_000);
        for _ in 0..5 {
            with_baseline.observe(&wide_full, make_test_timing(11_000_000));
        }
        assert_eq!(with_baseline.entry(k_narrow).unwrap().spec_bins[0].last_full_nanos, 11_000_000);
        assert_eq!(
            with_baseline
                .retained_durations()
                .iter()
                .find(|r| r.key == "Speculative:4:3:4:0:16")
                .unwrap()
                .nanos,
            11_000_000
        );
    }
}
