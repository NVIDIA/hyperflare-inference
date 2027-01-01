/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Domain-agnostic weight-patching adapter cohort types and runtime controller trait.

use std::collections::HashSet;

use blake2::{Blake2s256, Digest};

use crate::{AdmissionError, Error, Result};

/// One requested adapter entry from an inference request (`"adapters": [{"id", "scale"}]`).
#[derive(Clone, Debug, PartialEq)]
pub struct AdapterSpec {
    pub id: String,
    /// Optional FP32 multiplier; `None` selects the adapter core's declared `default_scale`.
    pub scale: Option<f32>,
}

/// One resolved, validated adapter in a canonical active cohort.
#[derive(Clone, Debug)]
pub struct ResolvedAdapter {
    pub id: String,
    pub adapter_name: String,
    pub core_id: [u8; 32],
    /// Canonical finite nonzero FP32 scale (`-0.0` is dropped along with `+0.0`).
    pub scale: f32,
}

impl PartialEq for ResolvedAdapter {
    fn eq(&self, other: &Self) -> bool {
        self.core_id == other.core_id && self.scale.to_bits() == other.scale.to_bits()
    }
}

impl Eq for ResolvedAdapter {}

impl std::hash::Hash for ResolvedAdapter {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.core_id.hash(state);
        self.scale.to_bits().hash(state);
    }
}

/// Canonical, order-independent set of active weight-patching adapters.
///
/// Empty represents the unmodified base model. Nonzero adapters are deduplicated by
/// `core_id`, canonicalized (`-0.0` and `+0.0` omitted), and sorted by `(core_id, id)`.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct AdapterCohort {
    entries: Vec<ResolvedAdapter>,
}

impl AdapterCohort {
    /// Empty cohort representing the unmodified base model weights.
    pub const fn base() -> Self {
        Self {
            entries: Vec::new(),
        }
    }

    /// Canonicalize and validate resolved adapters into a deterministic cohort.
    pub fn from_resolved(resolved: Vec<ResolvedAdapter>) -> Result<Self> {
        let mut seen = HashSet::with_capacity(resolved.len());
        let mut entries = Vec::with_capacity(resolved.len());
        for mut item in resolved {
            if !item.scale.is_finite() {
                return Err(Error::admission(
                    AdmissionError::Invalid,
                    format!("adapter '{}' scale must be a finite float", item.id),
                ));
            }
            if !seen.insert(item.core_id) {
                return Err(Error::admission(
                    AdmissionError::Invalid,
                    format!("duplicate adapter '{}' in request", item.id),
                ));
            }
            if item.scale == 0.0 {
                continue;
            }
            item.scale = canonical_scale(item.scale);
            entries.push(item);
        }
        entries.sort_by(|a, b| a.core_id.cmp(&b.core_id).then_with(|| a.id.cmp(&b.id)));
        Ok(Self { entries })
    }

    pub fn is_base(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn entries(&self) -> &[ResolvedAdapter] {
        &self.entries
    }

    /// Canonical 256-bit digest identifying this exact adapter cohort and its FP32 scales.
    pub fn digest(&self) -> [u8; 32] {
        let mut hasher = Blake2s256::new();
        hasher.update(b"flare.adapter.cohort.v1");
        hasher.update((self.entries.len() as u64).to_le_bytes());
        for entry in &self.entries {
            hasher.update(entry.core_id);
            hasher.update(entry.scale.to_bits().to_le_bytes());
        }
        hasher.finalize().into()
    }
}

/// Normalize `-0.0` to `+0.0` while preserving all other finite FP32 bit patterns.
pub fn canonical_scale(value: f32) -> f32 {
    if value == 0.0 { 0.0 } else { value }
}

/// Ordered execution phases of a weight-patching adapter core.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PatchPhase {
    Begin,
    Accumulate,
    Commit,
}

impl PatchPhase {
    pub const ALL: [Self; 3] = [Self::Begin, Self::Accumulate, Self::Commit];

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Begin => "patch_begin",
            Self::Accumulate => "patch_accumulate",
            Self::Commit => "patch_commit",
        }
    }
}

/// Public discovery metadata returned by `GET /v1/adapters`.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(
    any(feature = "server", feature = "runtime-core"),
    derive(serde::Serialize, serde::Deserialize)
)]
pub struct AdapterDescriptor {
    pub id: String,
    pub adapter_name: String,
    pub core_id: String,
    pub base_model_identity: String,
    pub default_scale: f32,
    pub phases: Vec<String>,
    pub touched_bytes: u64,
    pub weight_bytes: u64,
    pub loaded: bool,
    pub active: bool,
    pub active_scale: Option<f32>,
}

/// Result of applying a target [`AdapterCohort`] onto a quiesced serving runtime.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct AdapterSwitchOutcome {
    pub switched: bool,
    pub restored_base: bool,
    /// Total clean base-weight payload bytes reloaded across all ranks during this switch.
    pub reloaded_bytes: u64,
    pub phases_executed: usize,
    pub elapsed_ms: f64,
}

/// Sort and coalesce overlapping or adjacent half-open virtual-address intervals `[start, end)`.
#[cfg(any(feature = "runtime-core", test))]
pub(crate) fn merge_va_ranges(mut ranges: Vec<(u64, u64)>) -> Vec<(u64, u64)> {
    ranges.retain(|&(start, end)| start < end);
    ranges.sort_unstable();
    let mut merged: Vec<(u64, u64)> = Vec::with_capacity(ranges.len());
    for (start, end) in ranges {
        if let Some(last) = merged.last_mut()
            && start <= last.1
        {
            last.1 = last.1.max(end);
        } else {
            merged.push((start, end));
        }
    }
    merged
}

/// Merge `additional` half-open `[start, end)` intervals into `existing` in place, keeping
/// `existing` sorted and coalesced.
#[cfg(any(feature = "runtime-core", test))]
pub(crate) fn union_va_ranges(existing: &mut Vec<(u64, u64)>, additional: &[(u64, u64)]) {
    if additional.is_empty() {
        return;
    }
    existing.extend_from_slice(additional);
    *existing = merge_va_ranges(std::mem::take(existing));
}

/// Return true if half-open `[start, end)` overlaps any sorted, merged interval in `ranges`.
#[cfg(any(feature = "runtime-core", test))]
pub(crate) fn va_range_overlaps(ranges: &[(u64, u64)], start: u64, end: u64) -> bool {
    if start >= end || ranges.is_empty() {
        return false;
    }
    let idx = ranges.partition_point(|&(_, r_end)| r_end <= start);
    ranges.get(idx).is_some_and(|&(r_start, _)| r_start < end)
}

/// Manages discovery, cryptographic verification, and quiesced VMM weight-patch execution for
/// signed adapter cores bound to one loaded base model.
pub trait AdapterController: Send + Sync {
    /// Discover verified adapters compatible with the loaded base model core.
    fn list_adapters(&self) -> Result<Vec<AdapterDescriptor>>;

    /// Validate and canonicalize requested adapters against the loaded base model without
    /// mutating GPU state.
    fn resolve_cohort(&self, requested: &[AdapterSpec]) -> Result<AdapterCohort>;

    /// Return the currently applied adapter cohort on GPU.
    fn active_cohort(&self) -> AdapterCohort;

    /// Apply `target` to every managed rank. Callers must drain all active serving work and
    /// synchronize execution streams before calling.
    fn apply_cohort(&self, target: &AdapterCohort) -> Result<AdapterSwitchOutcome>;

    /// Record that the base core's clean weights were reloaded externally (for example after a
    /// level-2 VMM sleep/wake cycle), resetting the active cohort to Base.
    fn note_base_weights_restored(&self);

    /// True when a failed patch left unconfirmed GPU work running on any managed rank.
    fn has_undrained_work(&self) -> bool {
        false
    }

    /// True when an unrecoverable error left base weights or controller state unusable.
    fn is_poisoned(&self) -> bool {
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn resolved(id: &str, byte: u8, scale: f32) -> ResolvedAdapter {
        ResolvedAdapter {
            id: id.to_string(),
            adapter_name: id.to_string(),
            core_id: [byte; 32],
            scale,
        }
    }

    #[test]
    fn cohort_canonicalizes_order_zero_and_negative_zero() {
        let a = AdapterCohort::from_resolved(vec![
            resolved("b", 2, 0.75),
            resolved("zero", 3, 0.0),
            resolved("neg_zero", 4, -0.0),
            resolved("a", 1, 0.5),
        ])
        .unwrap();
        let b = AdapterCohort::from_resolved(vec![
            resolved("a", 1, 0.5),
            resolved("b", 2, 0.75),
        ])
        .unwrap();
        assert_eq!(a, b);
        assert_eq!(a.digest(), b.digest());
        assert_eq!(a.entries().len(), 2);
        assert_eq!(a.entries()[0].id, "a");
        assert_eq!(a.entries()[1].id, "b");
    }

    #[test]
    fn cohort_all_zeros_reduces_to_base() {
        let cohort = AdapterCohort::from_resolved(vec![
            resolved("a", 1, 0.0),
            resolved("b", 2, -0.0),
        ])
        .unwrap();
        assert!(cohort.is_base());
        assert_eq!(cohort, AdapterCohort::base());
        assert_eq!(cohort.digest(), AdapterCohort::base().digest());
    }

    #[test]
    fn cohort_rejects_duplicate_and_non_finite() {
        assert!(
            AdapterCohort::from_resolved(vec![resolved("a", 1, 0.5), resolved("a2", 1, 0.8)])
                .is_err()
        );
        assert!(AdapterCohort::from_resolved(vec![resolved("a", 1, f32::NAN)]).is_err());
        assert!(AdapterCohort::from_resolved(vec![resolved("a", 1, f32::INFINITY)]).is_err());
        assert!(AdapterCohort::from_resolved(vec![resolved("a", 1, f32::NEG_INFINITY)]).is_err());
    }

    #[test]
    fn va_range_union_merges_overlaps_adjacents_and_checks_overlap() {
        let mut dirty = merge_va_ranges(vec![(300, 400), (100, 200), (200, 250), (50, 50)]);
        assert_eq!(dirty, vec![(100, 250), (300, 400)]);

        union_va_ranges(&mut dirty, &[(240, 310), (500, 600)]);
        assert_eq!(dirty, vec![(100, 400), (500, 600)]);

        assert!(!va_range_overlaps(&dirty, 0, 100));
        assert!(va_range_overlaps(&dirty, 99, 101));
        assert!(va_range_overlaps(&dirty, 399, 450));
        assert!(!va_range_overlaps(&dirty, 400, 500));
        assert!(va_range_overlaps(&dirty, 450, 550));
        assert!(!va_range_overlaps(&dirty, 600, 700));
        assert!(!va_range_overlaps(&dirty, 200, 200));
    }
}
