/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Domain-agnostic GPU virtual memory sleep and wake control contracts.

use crate::{AdmissionError, Error, Result};

/// Physical backing retention policy while the server is sleeping.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(
    any(feature = "frontend", feature = "runtime-core", feature = "server"),
    derive(serde::Serialize, serde::Deserialize)
)]
pub enum SleepLevel {
    /// Copy fixed device weight slabs to host RAM and release GPU physical handles.
    Level1 = 1,
    /// Release GPU physical handles without host-RAM weight copies and reload from local core files on wake.
    Level2 = 2,
}

impl SleepLevel {
    /// Integrated ranks release weights from shared DRAM and reload them on wake.
    pub fn for_memory_topology(any_integrated: bool) -> Self {
        if any_integrated { Self::Level2 } else { Self::Level1 }
    }

    pub fn from_u8(value: u8) -> Result<Self> {
        match value {
            1 => Ok(Self::Level1),
            2 => Ok(Self::Level2),
            _ => Err(Error::admission(
                AdmissionError::Invalid,
                format!("unsupported sleep level {value}; expected 1 or 2"),
            )),
        }
    }

    pub const fn as_u8(self) -> u8 {
        self as u8
    }
}

/// Physical GPU memory transition metrics reported after entering sleep.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[cfg_attr(
    any(feature = "frontend", feature = "runtime-core", feature = "server"),
    derive(serde::Serialize, serde::Deserialize)
)]
pub struct SleepOutcome {
    pub level: u8,
    pub reclaimed_bytes: u64,
    pub kept_mapped_bytes: u64,
    pub host_backup_bytes: u64,
}

/// Physical GPU memory transition metrics reported after waking from sleep.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[cfg_attr(
    any(feature = "frontend", feature = "runtime-core", feature = "server"),
    derive(serde::Serialize, serde::Deserialize)
)]
pub struct WakeOutcome {
    pub restored_bytes: u64,
}

/// Current hibernation state of a serving runtime's VMM physical allocations.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[cfg_attr(
    any(feature = "frontend", feature = "runtime-core", feature = "server"),
    derive(serde::Serialize, serde::Deserialize)
)]
pub struct SleepStatus {
    pub is_sleeping: bool,
    pub level: Option<u8>,
    pub reclaimed_bytes: u64,
    pub kept_mapped_bytes: u64,
    pub host_backup_bytes: u64,
    /// Lower-bound count of host-stored prefix checkpoints confirmed at sleep
    /// entry, populated by the serving runtime (rank controllers report zero).
    pub warm_sleep_prefixes: usize,
}

/// Default 16 MiB physical chunk granule for progressive Host-VMM -> Device-VMM wake promotion.
pub const DEFAULT_PROGRESSIVE_CHUNK_BYTES: usize = 16 << 20;

/// Default 64 MiB per-rank byte budget promoted per quiesced idle pause/sync fence.
/// Batches four default 16 MiB chunks per cross-rank worker pause/resume cycle to amortize
/// persistent-worker and `Execution.async_transfers` drain/restart overhead while keeping
/// request preemption bounded.
pub const DEFAULT_IDLE_PROMOTION_BUDGET_BYTES: usize = 64 << 20;

/// Validate a progressive Host-VMM chunk size parameter (`1..=isize::MAX`).
pub fn validate_progressive_chunk_bytes(field: &str, bytes: usize) -> Result<()> {
    if bytes == 0 || bytes > isize::MAX as usize {
        return Err(Error::admission(
            AdmissionError::Invalid,
            format!("{field} must be between 1 and isize::MAX"),
        ));
    }
    Ok(())
}

/// Validate a Host-VMM sleep request (level 1 only and `chunk_bytes` in `1..=isize::MAX`).
pub fn validate_host_vmm_sleep_request(level: SleepLevel, chunk_bytes: usize) -> Result<()> {
    if level != SleepLevel::Level1 {
        return Err(Error::admission(
            AdmissionError::Invalid,
            "Host-VMM sleep backing is only supported for level 1",
        ));
    }
    validate_progressive_chunk_bytes("chunk_bytes", chunk_bytes)
}

/// Opt-in wake strategy for `SleepController::wake_with_mode`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[cfg_attr(
    any(feature = "frontend", feature = "runtime-core", feature = "server"),
    derive(serde::Serialize, serde::Deserialize)
)]
pub enum WakeMode {
    /// Allocate all device VRAM handles and finish restoring weights before returning.
    #[default]
    Blocking,
    /// Map host-backed CUDA VMM physical handles directly onto fixed virtual addresses on level-1
    /// wake so captured graphs can replay immediately, then promote chunks back into local device
    /// VRAM between idle-stream boundaries. `upgrade_chunk_bytes` is used only when upgrading
    /// classic host-RAM level-1 backups on wake (existing Host-VMM sleep backups keep the chunk
    /// granule chosen at sleep time).
    ProgressiveHostVmm { upgrade_chunk_bytes: usize },
}

/// Aggregate progressive Host-VMM -> Device-VMM promotion status across managed ranks.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[cfg_attr(
    any(feature = "frontend", feature = "runtime-core", feature = "server"),
    derive(serde::Serialize, serde::Deserialize)
)]
pub struct ProgressivePromotionStatus {
    pub active: bool,
    pub total_chunks: usize,
    pub device_chunks: usize,
    pub host_chunks: usize,
    pub total_bytes: u64,
    pub device_bytes: u64,
    pub host_bytes: u64,
}

/// Result of one incremental `promote_budget_bytes` step.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[cfg_attr(
    any(feature = "frontend", feature = "runtime-core", feature = "server"),
    derive(serde::Serialize, serde::Deserialize)
)]
pub struct PromotionStepOutcome {
    pub promoted_chunks: usize,
    pub promoted_bytes: u64,
    pub remaining_chunks: usize,
    pub remaining_bytes: u64,
    pub complete: bool,
}

/// Result of resetting or selectively evicting unpinned GPU prefix-cache checkpoints.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[cfg_attr(
    any(feature = "frontend", feature = "runtime-core", feature = "server"),
    derive(serde::Serialize, serde::Deserialize)
)]
pub struct CacheResetReport {
    pub evicted_checkpoints: usize,
    pub evicted_pages: usize,
    pub evicted_snapshots: usize,
    pub remaining_checkpoints: usize,
}

/// Neutral alias for partial or full GPU prefix-cache eviction reports.
pub type CacheEvictionReport = CacheResetReport;

/// Device KV cache geometry for live resizing across local ranks.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[cfg_attr(
    any(feature = "frontend", feature = "runtime-core", feature = "server"),
    derive(serde::Serialize, serde::Deserialize)
)]
pub struct CacheCapacityVmmGeometry {
    pub max_device_pages: u32,
    /// Exclusive upper page bound of the range eligible for resizing.
    pub resizable_device_end: u32,
    pub active_device_pages: u32,
    pub page_bytes: u64,
    pub granule_pages: u32,
    /// Minimum active page count, including pages above the resizable range.
    pub min_device_pages: u32,
    pub max_device_bytes: u64,
    pub active_device_bytes: u64,
}

/// Physical VMM transition result returned by `SleepController::resize_device_kv`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[cfg_attr(
    any(feature = "frontend", feature = "runtime-core", feature = "server"),
    derive(serde::Serialize, serde::Deserialize)
)]
pub struct CacheResizeVmmOutcome {
    pub active_device_pages: u32,
    pub active_device_bytes: u64,
    pub reclaimed_bytes: u64,
    pub restored_bytes: u64,
}

/// Live KV cache capacity reported by `GET /v1/cache/capacity`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[cfg_attr(
    any(feature = "frontend", feature = "runtime-core", feature = "server"),
    derive(serde::Serialize, serde::Deserialize)
)]
pub struct CacheCapacityStatus {
    pub supported: bool,
    pub active_device_pages: u32,
    pub max_device_pages: u32,
    pub active_device_bytes: u64,
    pub max_device_bytes: u64,
    pub reclaimed_bytes: u64,
    pub page_bytes: u64,
    pub granule_pages: u32,
}

/// Result of resizing the live KV cache (`POST /v1/cache/capacity`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[cfg_attr(
    any(feature = "frontend", feature = "runtime-core", feature = "server"),
    derive(serde::Serialize, serde::Deserialize)
)]
pub struct CacheResizeOutcome {
    pub previous_device_pages: u32,
    pub active_device_pages: u32,
    pub max_device_pages: u32,
    pub active_device_bytes: u64,
    pub max_device_bytes: u64,
    pub reclaimed_bytes: u64,
    pub restored_bytes: u64,
    pub migrated_pages: usize,
    pub evicted_pages: usize,
    pub elapsed_ms: u64,
}

/// Sleep level policy for automatic idle sleep (`auto` selects level 2 on integrated GPUs and
/// level 1 on discrete GPUs).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum IdleSleepLevel {
    #[default]
    Auto,
    Level1,
    Level2,
}

impl IdleSleepLevel {
    pub fn resolve(self, default_level: SleepLevel) -> SleepLevel {
        match self {
            Self::Auto => default_level,
            Self::Level1 => SleepLevel::Level1,
            Self::Level2 => SleepLevel::Level2,
        }
    }
}

impl std::fmt::Display for IdleSleepLevel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Auto => f.write_str("auto"),
            Self::Level1 => f.write_str("1"),
            Self::Level2 => f.write_str("2"),
        }
    }
}

impl std::str::FromStr for IdleSleepLevel {
    type Err = String;

    fn from_str(s: &str) -> std::result::Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "1" => Ok(Self::Level1),
            "2" => Ok(Self::Level2),
            other => Err(format!(
                "invalid idle sleep level {other:?}: expected 1, 2, or auto"
            )),
        }
    }
}

/// Parse `off` or a positive whole-second idle-sleep duration (`s`, `m`, `h`, or bare seconds).
pub fn parse_sleep_on_idle(text: &str) -> std::result::Result<std::time::Duration, String> {
    let text = text.trim();
    if text == "off" {
        return Ok(std::time::Duration::ZERO);
    }
    let err = || {
        "sleep_on_idle must be off or a positive whole-second duration of at least 1s (such as 5m or 300s)".to_owned()
    };
    let (number, scale) = [("s", 1.0), ("m", 60.0), ("h", 3600.0)]
        .into_iter()
        .find_map(|(suffix, scale)| text.strip_suffix(suffix).map(|n| (n, scale)))
        .unwrap_or((text, 1.0));
    let raw = number.parse::<f64>().map_err(|_| err())?;
    let seconds = raw * scale;
    if !(seconds.is_finite()
        && seconds >= 1.0
        && seconds < (1u64 << 63) as f64
        && seconds.fract() == 0.0)
    {
        return Err(err());
    }
    Ok(std::time::Duration::from_secs(seconds as u64))
}

/// Controls zero-recapture VMM physical memory release and re-backing across fixed virtual addresses.
pub trait SleepController: Send + Sync {
    /// Validate that every rank can enter `level` without mutating any allocation or worker state.
    fn validate(&self, level: SleepLevel) -> Result<()>;

    /// Validate that every rank can enter `level` with optional Host-VMM chunked level-1 backing.
    fn validate_with_backing(
        &self,
        level: SleepLevel,
        host_vmm_chunk_bytes: Option<usize>,
    ) -> Result<()> {
        if let Some(chunk_bytes) = host_vmm_chunk_bytes {
            validate_host_vmm_sleep_request(level, chunk_bytes)?;
            return Err(Error::admission(
                AdmissionError::Feature,
                "Host-VMM sleep backing is not supported by this sleep controller",
            ));
        }
        self.validate(level)
    }

    /// Return the current sleep state.
    fn status(&self) -> SleepStatus;

    /// Preferred sleep level for this hardware topology (`Level2` on unified-memory integrated
    /// GPUs, `Level1` on discrete GPUs).
    fn default_sleep_level(&self) -> SleepLevel {
        SleepLevel::Level1
    }

    /// Pause background workers, synchronize contexts, and release unpinned VMM physical backing.
    /// Callers must drain all active requests, executor streams, and GPU prefix cache references first.
    fn sleep(&self, level: SleepLevel) -> Result<SleepOutcome>;

    /// Recreate VMM physical backing, restore multi-VA aliases, P2P access, and weights, and restart workers.
    fn wake(&self) -> Result<WakeOutcome>;

    /// Returns true when `wake()` defers `Execution.tuning_graphs` replay to a coordinated
    /// multi-host `TUNE`/`TUNED` step after every rank finishes VMM remap and channel startup.
    fn defers_wake_tuning(&self) -> bool {
        false
    }

    /// Pause workers, back up preserved level-1 allocations into granule-aligned Host-VMM handles
    /// sized to `chunk_bytes` (must be non-zero), and unmap Device VRAM backing.
    fn sleep_with_host_vmm(
        &self,
        level: SleepLevel,
        chunk_bytes: usize,
    ) -> Result<SleepOutcome> {
        validate_host_vmm_sleep_request(level, chunk_bytes)?;
        Err(Error::admission(
            AdmissionError::Feature,
            "Host-VMM sleep backing is not supported by this sleep controller",
        ))
    }

    /// Wake using an explicit `WakeMode` (`Blocking` or `ProgressiveHostVmm`).
    fn wake_with_mode(&self, mode: WakeMode) -> Result<WakeOutcome> {
        match mode {
            WakeMode::Blocking => self.wake(),
            WakeMode::ProgressiveHostVmm { upgrade_chunk_bytes } => {
                validate_progressive_chunk_bytes("upgrade_chunk_bytes", upgrade_chunk_bytes)?;
                Err(Error::admission(
                    AdmissionError::Feature,
                    "progressive Host-VMM wake is not supported by this sleep controller",
                ))
            }
        }
    }

    /// Return aggregate progressive Host-VMM -> Device-VMM promotion progress across ranks.
    fn progressive_status(&self) -> ProgressivePromotionStatus {
        ProgressivePromotionStatus::default()
    }

    /// Promote at least one pending Host-VMM chunk per rank (up to `budget_bytes_per_rank`)
    /// into local Device VRAM between quiesced idle-stream boundaries.
    fn promote_budget_bytes(&self, _budget_bytes_per_rank: usize) -> Result<PromotionStepOutcome> {
        Err(Error::admission(
            AdmissionError::Feature,
            "progressive Host-VMM promotion is not supported by this sleep controller",
        ))
    }

    /// Returns true when a failed wake left an unconfirmed CUDA stream running on any managed rank.
    /// Callers must treat teardown as undrained and retain GPU and host resources until process exit.
    fn has_undrained_work(&self) -> bool {
        false
    }

    /// Return live KV cache geometry when the runtime backs KV pages with fixed VMM
    /// virtual addresses that can be unmapped and remapped without CUDA graph recapture and at
    /// least one device KV chunk above the minimum capacity (`min_device_pages`) can be unmapped
    /// on every local rank. `None` means live KV cache resizing is unsupported.
    fn cache_capacity_geometry(&self) -> Option<CacheCapacityVmmGeometry> {
        None
    }

    /// Round `target_device_pages` up to the nearest safe VMM chunk boundary across all local
    /// ranks and KV planes so no unmapped chunk ever straddles a live page below the ceiling.
    /// Only eligible chunks lie in the hole: device KV chunks whose physical allocation has one
    /// KV-plane mapping plus at most one snapshot `STATE_ROWS` alias whose every row the
    /// scheduler withholds while the hole covers the chunk's pages. Chunks aliasing execution
    /// rows or other allocations stay mapped.
    fn align_cache_capacity_pages(&self, _target_device_pages: u32) -> Result<u32> {
        Err(Error::admission(
            AdmissionError::Invalid,
            "live KV cache resizing is not supported by this runtime",
        ))
    }

    /// Select the smallest attainable aligned device page capacity across all local ranks whose
    /// total physical mapped KV bytes is at least `target_device_bytes`.
    fn align_cache_capacity_bytes(&self, target_device_bytes: u64) -> Result<u32> {
        let Some(geom) = self.cache_capacity_geometry() else {
            return Err(Error::admission(
                AdmissionError::Invalid,
                "live KV cache resizing is not supported by this runtime",
            ));
        };
        if target_device_bytes > geom.max_device_bytes {
            return Err(Error::admission(
                AdmissionError::Invalid,
                format!(
                    "target_kv_bytes ({target_device_bytes}) exceeds max device KV bytes ({})",
                    geom.max_device_bytes
                ),
            ));
        }
        let raw_pages = u32::try_from(target_device_bytes.div_ceil(geom.page_bytes.max(1)))
            .unwrap_or(geom.max_device_pages)
            .min(geom.max_device_pages);
        self.align_cache_capacity_pages(raw_pages)
    }

    /// Return the total physical mapped device KV bytes across all local ranks when active
    /// capacity is aligned to `target_device_pages`.
    fn cache_capacity_bytes_at_pages(&self, target_device_pages: u32) -> Result<u64> {
        let Some(geom) = self.cache_capacity_geometry() else {
            return Err(Error::admission(
                AdmissionError::Invalid,
                "live KV cache resizing is not supported by this runtime",
            ));
        };
        let aligned = self.align_cache_capacity_pages(target_device_pages)?;
        Ok(u64::from(aligned)
            .saturating_mul(geom.page_bytes)
            .min(geom.max_device_bytes))
    }

    /// Unmap every alias of eligible device KV cache chunks at or above
    /// `target_device_pages` on shrink (the KV-plane mapping and any withheld snapshot
    /// `STATE_ROWS` alias, so the driver frees the physical allocation), or allocate one physical
    /// allocation per chunk, map it behind every alias, grant P2P access, and zero it on grow,
    /// with zero graph recapture. Callers must drain all active and cached references above
    /// `target_device_pages`, including snapshots whose aliased rows lie in the hole, before
    /// shrinking.
    fn resize_device_kv(&self, _target_device_pages: u32) -> Result<CacheResizeVmmOutcome> {
        Err(Error::admission(
            AdmissionError::Invalid,
            "live KV cache resizing is not supported by this runtime",
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    #[test]
    fn parse_sleep_on_idle_accepts_off_and_whole_seconds_and_rejects_subsecond() {
        assert_eq!(parse_sleep_on_idle("off").unwrap(), Duration::ZERO);
        assert_eq!(parse_sleep_on_idle(" off ").unwrap(), Duration::ZERO);
        assert_eq!(parse_sleep_on_idle("1s").unwrap(), Duration::from_secs(1));
        assert_eq!(parse_sleep_on_idle("60").unwrap(), Duration::from_secs(60));
        assert_eq!(parse_sleep_on_idle("5m").unwrap(), Duration::from_secs(300));
        assert_eq!(parse_sleep_on_idle("1.5m").unwrap(), Duration::from_secs(90));
        assert_eq!(parse_sleep_on_idle("2h").unwrap(), Duration::from_secs(7200));

        for bad in [
            "0",
            "0s",
            "-5s",
            "500ms",
            "1000ms",
            "0.5s",
            "1.5s",
            "9223372036854775808s",
            "1e20s",
            "on",
            "NaN",
            "inf",
            "",
        ] {
            let err = parse_sleep_on_idle(bad).unwrap_err();
            assert!(
                err.contains("sleep_on_idle"),
                "expected sleep-specific error for {bad:?}, got {err:?}"
            );
        }
    }
}
