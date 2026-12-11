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

/// Result of resetting unpinned GPU prefix-cache checkpoints.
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

    /// Pause background workers, synchronize contexts, and release unpinned VMM physical backing.
    /// Callers must drain all active requests, executor streams, and GPU prefix cache references first.
    fn sleep(&self, level: SleepLevel) -> Result<SleepOutcome>;

    /// Recreate VMM physical backing, restore multi-VA aliases, P2P access, and weights, and restart workers.
    fn wake(&self) -> Result<WakeOutcome>;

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
        Ok(PromotionStepOutcome {
            complete: true,
            ..Default::default()
        })
    }

    /// Returns true when a failed wake left an unconfirmed CUDA stream running on any managed rank.
    /// Callers must treat teardown as undrained and retain GPU and host resources until process exit.
    fn has_undrained_work(&self) -> bool {
        false
    }
}
