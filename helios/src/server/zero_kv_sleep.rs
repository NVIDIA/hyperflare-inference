/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Shared VMM GPU sleep-phase state machine, fail-closed transition guards, and
//! async-transfer health plumbing for zero-KV single-worker runtimes
//! (`DiffusionRuntime` and `EncodeRuntime`).

use crate::{
    AdmissionError, Error, ExecutionError, Result,
    execution::{
        ExecutionManifest, RankPeers, SleepController, SleepLevel, SleepOutcome, SleepStatus,
        WakeOutcome,
    },
};
use std::{
    sync::{
        Arc, Mutex, OnceLock,
        atomic::{AtomicBool, AtomicU64, Ordering},
        mpsc,
    },
    time::{Duration, Instant},
};

pub(crate) const SLEEP_PHASE_MASK: u64 = 0b11;
pub(crate) const SLEEP_PHASE_AWAKE: u64 = 0;
pub(crate) const SLEEP_PHASE_TRANSITIONING: u64 = 1;
pub(crate) const SLEEP_PHASE_SLEEPING: u64 = 2;

/// Advance the versioned `(generation << 2) | phase` word atomically so readers cannot
/// suffer ABA across a complete sleep -> wake cycle.
pub(crate) fn set_sleep_phase(word: &AtomicU64, target: u64) {
    let masked = target & SLEEP_PHASE_MASK;
    let mut prev = word.load(Ordering::Acquire);
    loop {
        let next_gen = (prev >> 2).wrapping_add(1);
        let next = (next_gen << 2) | masked;
        match word.compare_exchange_weak(prev, next, Ordering::AcqRel, Ordering::Acquire) {
            Ok(_) => return,
            Err(actual) => prev = actual,
        }
    }
}

pub(crate) fn require_sleep_controller(
    slot: &OnceLock<Arc<dyn SleepController>>,
) -> Result<Arc<dyn SleepController>> {
    slot.get().cloned().ok_or_else(|| {
        Error::admission(
            AdmissionError::Feature,
            "VMM GPU sleep is not configured for this runtime",
        )
    })
}

/// Evaluate transfer health coherently against the versioned sleep phase word.
/// If a strict awake check fails while a sleep/wake transition advances the phase
/// generation, retry against the updated phase rather than reporting a spurious outage.
#[cfg(test)]
pub(crate) fn check_transfer_health_with_phase(
    phase_word: &AtomicU64,
    check_strict: impl FnMut() -> bool,
    check_fatal_only: impl FnMut() -> bool,
) -> bool {
    static NEVER_PAUSED: AtomicU64 = AtomicU64::new(0);
    check_transfer_health_with_phase_and_pause(
        phase_word,
        &NEVER_PAUSED,
        check_strict,
        check_fatal_only,
    )
}

/// Evaluate transfer health coherently against both the versioned sleep phase word and an
/// odd/even channel-pause epoch (such as an in-place adapter weight switch that pauses
/// async-transfer channels without pausing admission).
pub(crate) fn check_transfer_health_with_phase_and_pause(
    phase_word: &AtomicU64,
    pause_epoch: &AtomicU64,
    mut check_strict: impl FnMut() -> bool,
    mut check_fatal_only: impl FnMut() -> bool,
) -> bool {
    loop {
        let phase_before = phase_word.load(Ordering::Acquire);
        let pause_before = pause_epoch.load(Ordering::Acquire);
        if (phase_before & SLEEP_PHASE_MASK) != SLEEP_PHASE_AWAKE || (pause_before & 1) != 0 {
            return check_fatal_only();
        }
        if check_strict() {
            return true;
        }
        let phase_after = phase_word.load(Ordering::Acquire);
        let pause_after = pause_epoch.load(Ordering::Acquire);
        if phase_after == phase_before && pause_after == pause_before {
            return false;
        }
    }
}

/// RAII odd/even epoch fence bracketing a non-sleep channel pause (e.g. dynamic adapter cohort
/// switching) so concurrent health probes use fatal-only checks without treating intentional
/// channel draining as an outage.
pub(crate) struct ChannelPauseGuard<'a>(&'a AtomicU64);

impl<'a> ChannelPauseGuard<'a> {
    pub(crate) fn enter(epoch: &'a AtomicU64) -> Self {
        epoch.fetch_add(1, Ordering::AcqRel);
        Self(epoch)
    }
}

impl Drop for ChannelPauseGuard<'_> {
    fn drop(&mut self) {
        self.0.fetch_add(1, Ordering::AcqRel);
    }
}

pub(crate) fn collect_async_transfer_health(
    manifest: &ExecutionManifest,
    peers: Option<&RankPeers>,
) -> Vec<crate::execution::AsyncTransferHealth> {
    let mut checks = Vec::new();
    if let Some(health) = &manifest.async_transfers {
        checks.push(health.clone());
    }
    if let Some(RankPeers::Threads(peer_manifests)) = peers {
        for peer in peer_manifests {
            if let Some(health) = &peer.async_transfers {
                checks.push(health.clone());
            }
        }
    }
    checks
}

/// Serializes request enqueueing with the sleep-drain cutoff so every accepted request
/// is guaranteed to be visible in `receiver` before drain begins, and no new request can
/// slip past the cutoff while draining or sleeping.
pub(crate) struct AdmissionGate<T> {
    pub(crate) accepting: bool,
    pub(crate) sender: mpsc::SyncSender<T>,
}

/// Enters `SLEEP_PHASE_TRANSITIONING` and fails closed (staying in `Transitioning`) if
/// dropped on a fatal error or panic without an explicit `commit` or `rollback`.
pub(crate) struct PhaseTransitionGuard<'a> {
    phase: &'a AtomicU64,
    rollback_to: u64,
}

impl<'a> PhaseTransitionGuard<'a> {
    pub(crate) fn enter(phase: &'a AtomicU64, rollback_to: u64) -> Self {
        set_sleep_phase(phase, SLEEP_PHASE_TRANSITIONING);
        Self { phase, rollback_to }
    }

    pub(crate) fn commit(self, target: u64) {
        set_sleep_phase(self.phase, target);
    }

    pub(crate) fn rollback(self) {
        set_sleep_phase(self.phase, self.rollback_to);
    }
}

/// Pauses direct request admission and fails closed (staying paused) if dropped on a
/// fatal error or panic without an explicit `reopen()` after a recoverable rejection.
pub(crate) struct AdmissionPauseGuard<T> {
    gate: Arc<Mutex<AdmissionGate<T>>>,
}

impl<T> AdmissionPauseGuard<T> {
    pub(crate) fn pause(gate: Arc<Mutex<AdmissionGate<T>>>) -> Self {
        gate.lock().unwrap_or_else(|e| e.into_inner()).accepting = false;
        Self { gate }
    }

    pub(crate) fn reopen(self) {
        self.gate.lock().unwrap_or_else(|e| e.into_inner()).accepting = true;
    }
}

pub(crate) enum ZeroKvAdminCommand {
    Sleep {
        level: SleepLevel,
        timeout: Duration,
        reply: mpsc::SyncSender<Result<super::runtime::SleepReport>>,
    },
    Wake(mpsc::SyncSender<Result<super::runtime::WakeReport>>),
}

pub(crate) trait ZeroKvSleepExecutor {
    fn has_async_transfers(&self) -> bool;
    fn synchronize_idle(&self) -> Result<()>;
    fn validate_peers_sleep(&mut self, level: SleepLevel) -> Result<()>;
    fn sleep_peers(&mut self, level: SleepLevel, timeout: Duration) -> Result<Option<SleepOutcome>>;
    fn downgrade_peers(&mut self, timeout: Duration) -> Result<Option<SleepOutcome>>;
    fn wake_peers(
        &mut self,
        current_level: SleepLevel,
        timeout: Duration,
    ) -> Result<Option<WakeOutcome>>;
    fn coordinates_wake_tuning(&self) -> bool;
    fn replay_wake_tuning(&mut self, timeout: Duration) -> Result<()>;
}

pub(crate) struct ZeroKvSleepHandles<T> {
    pub(crate) admission_gate: Arc<Mutex<AdmissionGate<T>>>,
    pub(crate) sleep_controller: Arc<OnceLock<Arc<dyn SleepController>>>,
    pub(crate) sleep_state: Arc<Mutex<SleepStatus>>,
    pub(crate) sleep_phase: Arc<AtomicU64>,
    pub(crate) adapter_pause_epoch: Arc<AtomicU64>,
    pub(crate) metrics: Arc<super::metrics::Metrics>,
    pub(crate) healthy: Arc<AtomicBool>,
    pub(crate) admin_cancel: Arc<AtomicBool>,
}

impl<T> Clone for ZeroKvSleepHandles<T> {
    fn clone(&self) -> Self {
        Self {
            admission_gate: self.admission_gate.clone(),
            sleep_controller: self.sleep_controller.clone(),
            sleep_state: self.sleep_state.clone(),
            sleep_phase: self.sleep_phase.clone(),
            adapter_pause_epoch: self.adapter_pause_epoch.clone(),
            metrics: self.metrics.clone(),
            healthy: self.healthy.clone(),
            admin_cancel: self.admin_cancel.clone(),
        }
    }
}

impl<T> ZeroKvSleepHandles<T> {
    pub(crate) fn is_admin_cancelled(&self) -> bool {
        self.admin_cancel.load(Ordering::Acquire)
    }

    pub(crate) fn sleeping_level(&self) -> Option<SleepLevel> {
        let status = *self.sleep_state.lock().unwrap_or_else(|e| e.into_inner());
        if !status.is_sleeping {
            return None;
        }
        status
            .level
            .and_then(|level| SleepLevel::from_u8(level).ok())
    }

    pub(crate) fn set_sleep_status(&self, status: SleepStatus) {
        *self.sleep_state.lock().unwrap_or_else(|e| e.into_inner()) = status;
    }

    pub(crate) fn check_async_transfers(&self) -> Result<()> {
        super::runtime::check_async_transfers_health(&self.metrics)
    }

    fn commit_sleep_outcome(
        &self,
        level: SleepLevel,
        local: SleepOutcome,
        peer: Option<SleepOutcome>,
        transition: PhaseTransitionGuard<'_>,
    ) -> super::runtime::SleepReport {
        let reclaimed_bytes = local
            .reclaimed_bytes
            .saturating_add(peer.map_or(0, |p| p.reclaimed_bytes));
        let kept_mapped_bytes = local
            .kept_mapped_bytes
            .saturating_add(peer.map_or(0, |p| p.kept_mapped_bytes));
        let host_backup_bytes = local
            .host_backup_bytes
            .saturating_add(peer.map_or(0, |p| p.host_backup_bytes));
        self.set_sleep_status(SleepStatus {
            is_sleeping: true,
            level: Some(level.as_u8()),
            reclaimed_bytes,
            kept_mapped_bytes,
            host_backup_bytes,
            warm_sleep_prefixes: 0,
        });
        transition.commit(SLEEP_PHASE_SLEEPING);
        super::runtime::SleepReport {
            level: level.as_u8(),
            reclaimed_bytes,
            kept_mapped_bytes,
            host_backup_bytes,
            evicted_checkpoints: 0,
            evicted_pages: 0,
            warm_preserved_checkpoints: 0,
        }
    }

    pub(crate) fn handle_sleep<E: ZeroKvSleepExecutor>(
        &self,
        executor: &mut E,
        level: SleepLevel,
        timeout: Duration,
        drain: impl FnOnce(&mut E, Duration) -> Result<()>,
    ) -> Result<super::runtime::SleepReport> {
        if self.is_admin_cancelled() {
            return Err(Error::admission(
                AdmissionError::Unavailable,
                "native runtime is stopping",
            ));
        }
        let controller = require_sleep_controller(&self.sleep_controller)?;
        if let Some(current) = self.sleeping_level() {
            if current == level {
                let status = *self.sleep_state.lock().unwrap_or_else(|e| e.into_inner());
                return Ok(super::runtime::SleepReport {
                    level: level.as_u8(),
                    reclaimed_bytes: status.reclaimed_bytes,
                    kept_mapped_bytes: status.kept_mapped_bytes,
                    host_backup_bytes: status.host_backup_bytes,
                    evicted_checkpoints: 0,
                    evicted_pages: 0,
                    warm_preserved_checkpoints: 0,
                });
            }
            if current == SleepLevel::Level2 && level == SleepLevel::Level1 {
                return Err(Error::admission(
                    AdmissionError::Invalid,
                    "server is already sleeping at level 2; wake before sleeping at level 1",
                ));
            }
            // Level 1 -> Level 2 downgrade while already sleeping.
            if controller.defers_wake_tuning() != executor.coordinates_wake_tuning() {
                return Err(Error::admission(
                    AdmissionError::Invalid,
                    "VMM sleep controller wake-tuning mode disagrees with executor multi-host coordination",
                ));
            }
            controller.validate(level)?;
            executor.validate_peers_sleep(level)?;
            let transition =
                PhaseTransitionGuard::enter(self.sleep_phase.as_ref(), SLEEP_PHASE_SLEEPING);
            let local = match controller.sleep(level) {
                Ok(local) => local,
                Err(err) => {
                    if matches!(err, Error::Admission(_)) {
                        transition.rollback();
                    }
                    return Err(err);
                }
            };
            let peer = match executor.downgrade_peers(timeout) {
                Ok(peer) => peer,
                Err(err) => {
                    return Err(Error::execution(
                        ExecutionError::Worker,
                        format!(
                            "multi-rank level-1 -> level-2 downgrade failed on peers after rank 0 committed: {err}"
                        ),
                    ));
                }
            };
            return Ok(self.commit_sleep_outcome(level, local, peer, transition));
        }

        if controller.defers_wake_tuning() != executor.coordinates_wake_tuning() {
            return Err(Error::admission(
                AdmissionError::Invalid,
                "VMM sleep controller wake-tuning mode disagrees with executor multi-host coordination",
            ));
        }
        controller.validate(level)?;
        // Close direct request admission atomically with the enqueue lock before draining so
        // every request accepted before cutoff completes and no new work can enter during drain.
        // Admission stays closed by default on fatal errors or panics and reopens only on an
        // explicit recoverable rejection or successful rollback.
        let admission_pause = AdmissionPauseGuard::pause(self.admission_gate.clone());
        let drain_result: Result<()> = (|| {
            drain(executor, timeout)?;
            if self.is_admin_cancelled() {
                return Err(Error::admission(
                    AdmissionError::Unavailable,
                    "native runtime is stopping",
                ));
            }
            executor.validate_peers_sleep(level)?;
            executor.synchronize_idle()?;
            Ok(())
        })();
        if let Err(err) = drain_result {
            if matches!(err, Error::Admission(_)) {
                admission_pause.reopen();
            }
            return Err(err);
        }

        let transition = PhaseTransitionGuard::enter(self.sleep_phase.as_ref(), SLEEP_PHASE_AWAKE);
        let peer = match executor.sleep_peers(level, timeout) {
            Ok(peer) => peer,
            Err(err) => {
                if matches!(err, Error::Admission(_)) {
                    transition.rollback();
                    admission_pause.reopen();
                }
                return Err(err);
            }
        };
        let local = match controller.sleep(level) {
            Ok(local) => local,
            Err(err) => {
                if matches!(err, Error::Admission(_)) {
                    if peer.is_some() {
                        if executor.has_async_transfers() {
                            return Err(Error::execution(
                                ExecutionError::Worker,
                                format!(
                                    "sleep failed on rank 0 after peers slept on an Execution.async_transfers core: {err}"
                                ),
                            ));
                        }
                        if let Err(wake_err) = executor.wake_peers(level, Duration::from_secs(600)) {
                            return Err(Error::execution(
                                ExecutionError::Worker,
                                format!(
                                    "sleep rollback failed to wake already-sleeping peers after rank 0 rejected ({err}): {wake_err}"
                                ),
                            ));
                        }
                    }
                    transition.rollback();
                    admission_pause.reopen();
                }
                return Err(err);
            }
        };
        Ok(self.commit_sleep_outcome(level, local, peer, transition))
    }

    pub(crate) fn handle_wake<E: ZeroKvSleepExecutor>(
        &self,
        executor: &mut E,
    ) -> Result<super::runtime::WakeReport> {
        if self.is_admin_cancelled() {
            return Err(Error::admission(
                AdmissionError::Unavailable,
                "native runtime is stopping",
            ));
        }
        let controller = require_sleep_controller(&self.sleep_controller)?;
        let Some(current_level) = self.sleeping_level() else {
            return Ok(super::runtime::WakeReport {
                restored_bytes: 0,
                progressive: None,
                warm_preserved_checkpoints: 0,
            });
        };
        super::runtime::check_async_transfers_fatal_only(&self.metrics)?;
        if controller.defers_wake_tuning() != executor.coordinates_wake_tuning() {
            return Err(Error::execution(
                ExecutionError::State,
                "VMM sleep controller wake-tuning mode disagrees with executor multi-host coordination",
            ));
        }
        let wake_timeout = Duration::from_secs(600);
        let wake_started = Instant::now();
        let transition =
            PhaseTransitionGuard::enter(self.sleep_phase.as_ref(), SLEEP_PHASE_SLEEPING);
        let peer = match executor.wake_peers(current_level, wake_timeout) {
            Ok(peer) => peer,
            Err(err) => {
                if matches!(err, Error::Admission(_)) {
                    transition.rollback();
                }
                return Err(err);
            }
        };
        let local = match controller.wake() {
            Ok(local) => local,
            Err(err) => {
                if matches!(err, Error::Admission(_)) {
                    if peer.is_some()
                        && let Err(resleep_err) = executor.sleep_peers(current_level, wake_timeout)
                    {
                        return Err(Error::execution(
                            ExecutionError::Worker,
                            format!(
                                "wake rollback failed to re-sleep already-awake peers after rank 0 rejected ({err}): {resleep_err}"
                            ),
                        ));
                    }
                    transition.rollback();
                }
                return Err(err);
            }
        };
        let remaining_wake = wake_timeout.saturating_sub(wake_started.elapsed());
        executor.replay_wake_tuning(remaining_wake)?;
        let restored_bytes = local
            .restored_bytes
            .saturating_add(peer.map_or(0, |p| p.restored_bytes));
        self.set_sleep_status(SleepStatus::default());
        transition.commit(SLEEP_PHASE_AWAKE);
        self.admission_gate
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .accepting = true;
        Ok(super::runtime::WakeReport {
            restored_bytes,
            progressive: None,
            warm_preserved_checkpoints: 0,
        })
    }

    pub(crate) fn finish_admin_reply<R: Clone>(
        &self,
        reply: mpsc::SyncSender<Result<R>>,
        outcome: std::thread::Result<Result<R>>,
        worker_label: &str,
    ) -> Result<()> {
        let result = match outcome {
            Ok(result) => result,
            Err(_) => Err(Error::execution(
                ExecutionError::Worker,
                format!("native {worker_label} worker panicked during admin command"),
            )),
        };
        let fatal = result
            .as_ref()
            .err()
            .is_some_and(|error| !matches!(error, Error::Admission(_)));
        // Clear worker health BEFORE sending or dropping a fatal reply so HTTP handlers
        // and direct callers never observe stale healthy=true after a partial transition.
        if fatal {
            self.healthy.store(false, Ordering::Release);
        }
        let _ = reply.send(result.clone());
        if fatal {
            result.map(|_| ())
        } else {
            Ok(())
        }
    }

    pub(crate) fn handle_admin_command<E: ZeroKvSleepExecutor>(
        &self,
        executor: &mut E,
        command: ZeroKvAdminCommand,
        worker_label: &str,
        drain: impl FnOnce(&mut E, Duration) -> Result<()>,
    ) -> Result<()> {
        match command {
            ZeroKvAdminCommand::Sleep {
                level,
                timeout,
                reply,
            } => {
                let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    self.handle_sleep(executor, level, timeout, drain)
                }));
                self.finish_admin_reply(reply, outcome, worker_label)
            }
            ZeroKvAdminCommand::Wake(reply) => {
                let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    self.handle_wake(executor)
                }));
                self.finish_admin_reply(reply, outcome, worker_label)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn set_sleep_phase_increments_generation_by_one_and_preserves_phase_bits() {
        let word = AtomicU64::new(SLEEP_PHASE_AWAKE);
        set_sleep_phase(&word, SLEEP_PHASE_TRANSITIONING);
        assert_eq!(word.load(Ordering::Acquire), (1 << 2) | SLEEP_PHASE_TRANSITIONING);
        set_sleep_phase(&word, SLEEP_PHASE_SLEEPING);
        assert_eq!(word.load(Ordering::Acquire), (2 << 2) | SLEEP_PHASE_SLEEPING);
        set_sleep_phase(&word, SLEEP_PHASE_AWAKE);
        assert_eq!(word.load(Ordering::Acquire), (3 << 2) | SLEEP_PHASE_AWAKE);
    }

    #[test]
    fn handle_sleep_and_wake_abort_when_admin_cancel_is_set() {
        struct RejectController;
        impl SleepController for RejectController {
            fn validate(&self, _: SleepLevel) -> Result<()> {
                Ok(())
            }
            fn sleep(&self, _: SleepLevel) -> Result<SleepOutcome> {
                panic!("controller.sleep() must not run after admin_cancel");
            }
            fn wake(&self) -> Result<WakeOutcome> {
                panic!("controller.wake() must not run after admin_cancel");
            }
            fn status(&self) -> SleepStatus {
                SleepStatus::default()
            }
        }
        struct UnusedExecutor;
        impl ZeroKvSleepExecutor for UnusedExecutor {
            fn has_async_transfers(&self) -> bool {
                false
            }
            fn synchronize_idle(&self) -> Result<()> {
                Ok(())
            }
            fn validate_peers_sleep(&mut self, _: SleepLevel) -> Result<()> {
                Ok(())
            }
            fn sleep_peers(&mut self, _: SleepLevel, _: Duration) -> Result<Option<SleepOutcome>> {
                Ok(None)
            }
            fn downgrade_peers(&mut self, _: Duration) -> Result<Option<SleepOutcome>> {
                Ok(None)
            }
            fn wake_peers(
                &mut self,
                _: SleepLevel,
                _: Duration,
            ) -> Result<Option<WakeOutcome>> {
                Ok(None)
            }
            fn coordinates_wake_tuning(&self) -> bool {
                false
            }
            fn replay_wake_tuning(&mut self, _: Duration) -> Result<()> {
                Ok(())
            }
        }

        let (tx, _rx) = mpsc::sync_channel::<()>(1);
        let controller = Arc::new(OnceLock::<Arc<dyn SleepController>>::new());
        let _ = controller.set(Arc::new(RejectController));
        let handles = ZeroKvSleepHandles {
            admission_gate: Arc::new(Mutex::new(AdmissionGate {
                accepting: true,
                sender: tx,
            })),
            sleep_controller: controller,
            sleep_state: Arc::new(Mutex::new(SleepStatus::default())),
            sleep_phase: Arc::new(AtomicU64::new(SLEEP_PHASE_AWAKE)),
            adapter_pause_epoch: Arc::new(AtomicU64::new(0)),
            metrics: Arc::new(super::super::metrics::Metrics::new(0, 0, 0, 0)),
            healthy: Arc::new(AtomicBool::new(true)),
            admin_cancel: Arc::new(AtomicBool::new(true)),
        };
        let mut exec = UnusedExecutor;
        let sleep_err = handles
            .handle_sleep(&mut exec, SleepLevel::Level1, Duration::from_secs(30), |_, _| {
                panic!("drain must not run when admin_cancel is already set");
            })
            .unwrap_err();
        assert!(matches!(
            sleep_err,
            Error::Admission(AdmissionError::Unavailable(_))
        ));
        let wake_err = handles.handle_wake(&mut exec).unwrap_err();
        assert!(matches!(
            wake_err,
            Error::Admission(AdmissionError::Unavailable(_))
        ));
    }
}
