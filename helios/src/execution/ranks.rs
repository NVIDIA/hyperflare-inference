/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Direct scheduler execution on one CUDA rank or a coordinated rank group.

#[cfg(any(feature = "server", test))]
use super::ElasticPhase;
use super::{
    ElasticVmmRankControl, ExecutionManifest, FrameCompletion, GraphExecutor, RankStream,
    SleepLevel, SleepOutcome, TensorParallelExecutor, Upload, WakeOutcome,
};
#[cfg(any(feature = "server", test))]
use crate::{Error, ExecutionError};
use crate::{Result, Shutdown, cache::Fence, offload::PeerGraphLeases};

pub enum RankPeers {
    Processes(Vec<RankStream>),
    Threads(Vec<ExecutionManifest>),
}

enum RankExecutorInner {
    Threaded(Box<super::threaded::ThreadedExecutor>),
    Local(Box<GraphExecutor>),
    Parallel(Box<TensorParallelExecutor>),
}

impl RankExecutorInner {
    #[cfg_attr(not(feature = "server"), allow(dead_code))]
    fn submit_step(
        &mut self,
        graph: usize,
        uploads: &[Upload<'_>],
        requires_empty_queue: bool,
        blocks_following: bool,
    ) -> Result<Option<Fence>> {
        match self {
            Self::Local(executor) => {
                executor.submit_step(graph, uploads, requires_empty_queue, blocks_following)
            }
            Self::Parallel(executor) => {
                executor.submit_step(graph, uploads, requires_empty_queue, blocks_following)
            }
            Self::Threaded(executor) => {
                executor.submit_step(graph, uploads, requires_empty_queue, blocks_following)
            }
        }
    }

    #[allow(dead_code)]
    fn submit(
        &mut self,
        graph: usize,
        uploads: &[Upload<'_>],
        grammar: bool,
    ) -> Result<Option<Fence>> {
        match self {
            Self::Local(executor) => executor.submit(graph, uploads, grammar),
            Self::Parallel(executor) => executor.submit(graph, uploads, grammar),
            Self::Threaded(executor) => executor.submit(graph, uploads, grammar),
        }
    }

    fn poll(&mut self) -> Result<Option<FrameCompletion>> {
        match self {
            Self::Local(executor) => executor.poll(),
            Self::Parallel(executor) => executor.poll(),
            Self::Threaded(executor) => executor.poll(),
        }
    }

    fn park(&self) -> bool {
        match self {
            Self::Local(executor) => executor.park(),
            Self::Parallel(executor) => executor.park(),
            Self::Threaded(_) => false,
        }
    }

    fn outstanding(&self) -> usize {
        match self {
            Self::Local(executor) => executor.outstanding(),
            Self::Parallel(executor) => executor.outstanding(),
            Self::Threaded(executor) => executor.outstanding(),
        }
    }

    #[cfg(feature = "server")]
    fn manifest(&self) -> &ExecutionManifest {
        match self {
            Self::Local(executor) => executor.manifest(),
            Self::Parallel(executor) => executor.manifest(),
            Self::Threaded(executor) => executor.manifest(),
        }
    }

    #[cfg(feature = "server")]
    fn can_submit_step(&self, graph: usize, requires_empty_queue: bool, blocks_following: bool) -> bool {
        match self {
            Self::Local(executor) => {
                executor.can_submit_step(graph, requires_empty_queue, blocks_following)
            }
            Self::Parallel(executor) => {
                executor.can_submit_step(graph, requires_empty_queue, blocks_following)
            }
            Self::Threaded(executor) => {
                executor.can_submit_step(graph, requires_empty_queue, blocks_following)
            }
        }
    }

    #[cfg(feature = "server")]
    fn next_fence(&self) -> Result<Fence> {
        match self {
            Self::Local(executor) => executor.next_fence(),
            Self::Parallel(executor) => executor.next_fence(),
            Self::Threaded(executor) => executor.next_fence(),
        }
    }

    fn is_poisoned(&self) -> bool {
        match self {
            Self::Local(executor) => executor.is_poisoned(),
            Self::Parallel(executor) => executor.is_poisoned(),
            Self::Threaded(executor) => executor.is_poisoned(),
        }
    }

    fn synchronize_idle(&self) -> Result<()> {
        match self {
            Self::Local(executor) => executor.synchronize_idle(),
            Self::Parallel(executor) => executor.synchronize_idle(),
            Self::Threaded(executor) => executor.synchronize_idle(),
        }
    }

    fn validate_peers_sleep(&mut self, level: SleepLevel) -> Result<()> {
        match self {
            Self::Local(_) | Self::Threaded(_) => Ok(()),
            Self::Parallel(executor) => executor.validate_peers_sleep(level),
        }
    }

    fn sleep_peers(
        &mut self,
        level: SleepLevel,
        timeout: std::time::Duration,
    ) -> Result<Option<SleepOutcome>> {
        match self {
            Self::Local(_) | Self::Threaded(_) => Ok(None),
            Self::Parallel(executor) => executor.sleep_peers(level, timeout).map(Some),
        }
    }

    fn downgrade_peers(
        &mut self,
        timeout: std::time::Duration,
    ) -> Result<Option<SleepOutcome>> {
        match self {
            Self::Local(_) | Self::Threaded(_) => Ok(None),
            Self::Parallel(executor) => executor.downgrade_peers(timeout).map(Some),
        }
    }

    fn wake_peers(
        &mut self,
        current_level: SleepLevel,
        timeout: std::time::Duration,
    ) -> Result<Option<WakeOutcome>> {
        match self {
            Self::Local(_) | Self::Threaded(_) => Ok(None),
            Self::Parallel(executor) => executor.wake_peers(current_level, timeout).map(Some),
        }
    }

    fn close(&mut self) -> Shutdown {
        match self {
            Self::Local(executor) => executor.close(),
            Self::Parallel(executor) => executor.close(),
            Self::Threaded(executor) => executor.close(),
        }
    }
}

pub(crate) struct RankExecutor {
    inner: RankExecutorInner,
    leases: PeerGraphLeases,
    /// Per-rank phase-elastic VMM controllers (rank 0 followed by local in-process peer ranks).
    #[cfg_attr(not(feature = "server"), allow(dead_code))]
    elastic_controllers: Vec<std::sync::Arc<dyn ElasticVmmRankControl>>,
}

fn merge_peer_copy_graphs(manifest: &ExecutionManifest, peers: Option<&RankPeers>) -> Vec<bool> {
    let mut merged = manifest.peer_copy_graphs.clone();
    if let Some(RankPeers::Threads(ranks)) = peers {
        for peer in ranks {
            if peer.peer_copy_graphs.len() > merged.len() {
                merged.resize(peer.peer_copy_graphs.len(), false);
            }
            for (dst, &src) in merged.iter_mut().zip(&peer.peer_copy_graphs) {
                *dst |= src;
            }
        }
    }
    merged
}

impl RankExecutor {
    /// # Safety
    /// Prepared graphs, contexts, buffers, and b12x IPC allocations must remain
    /// retained until coordinated drain. Peer sockets identify ranks 1..world.
    pub(crate) unsafe fn new(
        manifest: ExecutionManifest,
        peers: Option<RankPeers>,
    ) -> Result<Self> {
        let copy_gate = manifest.offload.as_ref().and_then(|b| b.copy_gate());
        let peer_copy_graphs = merge_peer_copy_graphs(&manifest, peers.as_ref());
        let mut elastic_controllers = Vec::new();
        if let Some(ctrl) = manifest
            .elastic_vmm
            .as_ref()
            .and_then(|e| e.controller.clone())
        {
            elastic_controllers.push(ctrl);
            if let Some(RankPeers::Threads(ranks)) = &peers {
                for peer in ranks {
                    if let Some(ctrl) = peer
                        .elastic_vmm
                        .as_ref()
                        .and_then(|e| e.controller.clone())
                    {
                        elastic_controllers.push(ctrl);
                    }
                }
            }
        }
        let inner = match peers {
            Some(RankPeers::Threads(ranks)) => {
                unsafe { super::threaded::ThreadedExecutor::new(manifest, ranks) }
                    .map(|executor| RankExecutorInner::Threaded(Box::new(executor)))?
            }
            Some(RankPeers::Processes(peers)) => {
                unsafe { TensorParallelExecutor::new(manifest, peers) }
                    .map(|executor| RankExecutorInner::Parallel(Box::new(executor)))?
            }
            None => unsafe { GraphExecutor::new(manifest) }
                .map(|executor| RankExecutorInner::Local(Box::new(executor)))?,
        };
        Ok(Self {
            inner,
            leases: PeerGraphLeases::new(copy_gate, peer_copy_graphs),
            elastic_controllers,
        })
    }

    #[cfg_attr(not(feature = "server"), allow(dead_code))]
    pub(crate) fn submit_step(
        &mut self,
        graph: usize,
        uploads: &[Upload<'_>],
        requires_empty_queue: bool,
        blocks_following: bool,
    ) -> Result<Option<Fence>> {
        let inner = &mut self.inner;
        self.leases.with_submit_lease(
            graph,
            inner,
            |inner| inner.submit_step(graph, uploads, requires_empty_queue, blocks_following),
            |inner| inner.is_poisoned(),
        )
    }

    #[allow(dead_code)]
    pub(crate) fn submit(
        &mut self,
        graph: usize,
        uploads: &[Upload<'_>],
        grammar: bool,
    ) -> Result<Option<Fence>> {
        let inner = &mut self.inner;
        self.leases.with_submit_lease(
            graph,
            inner,
            |inner| inner.submit(graph, uploads, grammar),
            |inner| inner.is_poisoned(),
        )
    }

    pub(crate) fn poll(&mut self) -> Result<Option<FrameCompletion>> {
        match self.inner.poll() {
            Ok(completion) => {
                if let Some(ref frame) = completion {
                    self.leases.release_through(frame.fence);
                }
                Ok(completion)
            }
            Err(error) => {
                if self.inner.is_poisoned() && !self.leases.is_empty() {
                    self.leases.poison(error.to_string());
                }
                Err(error)
            }
        }
    }

    /// Wait briefly for this rank's running frame; false when the caller should keep polling.
    pub(crate) fn park(&self) -> bool {
        self.inner.park()
    }

    pub(crate) fn outstanding(&self) -> usize {
        self.inner.outstanding()
    }

    #[cfg(feature = "server")]
    pub(crate) fn manifest(&self) -> &ExecutionManifest {
        self.inner.manifest()
    }

    #[cfg(feature = "server")]
    pub(crate) fn can_submit_step(
        &self,
        graph: usize,
        requires_empty_queue: bool,
        blocks_following: bool,
    ) -> bool {
        !self.leases.should_drain_for_offload()
            && self
                .inner
                .can_submit_step(graph, requires_empty_queue, blocks_following)
    }

    #[cfg(feature = "server")]
    pub(crate) fn next_fence(&self) -> Result<Fence> {
        self.inner.next_fence()
    }

    #[cfg(feature = "server")]
    pub(crate) fn has_copy_gate(&self) -> bool {
        self.leases.has_gate()
    }

    #[cfg(feature = "server")]
    pub(crate) fn set_offload_background_urgent(&self, urgent: bool) {
        self.leases.set_background_urgent(urgent);
    }

    #[cfg(feature = "server")]
    pub(crate) fn synchronize_idle(&self) -> Result<()> {
        self.inner.synchronize_idle()
    }

    #[cfg(feature = "server")]
    pub(crate) fn validate_peers_sleep(&mut self, level: SleepLevel) -> Result<()> {
        self.inner.validate_peers_sleep(level)
    }

    #[cfg(feature = "server")]
    pub(crate) fn sleep_peers(
        &mut self,
        level: SleepLevel,
        timeout: std::time::Duration,
    ) -> Result<Option<SleepOutcome>> {
        self.inner.sleep_peers(level, timeout)
    }

    #[cfg(feature = "server")]
    pub(crate) fn downgrade_peers(
        &mut self,
        timeout: std::time::Duration,
    ) -> Result<Option<SleepOutcome>> {
        self.inner.downgrade_peers(timeout)
    }

    #[cfg(feature = "server")]
    pub(crate) fn wake_peers(
        &mut self,
        current_level: SleepLevel,
        timeout: std::time::Duration,
    ) -> Result<Option<WakeOutcome>> {
        self.inner.wake_peers(current_level, timeout)
    }

    #[cfg(feature = "server")]
    pub(crate) fn is_multi_host(&self) -> bool {
        matches!(self.inner, RankExecutorInner::Parallel(_))
    }

    /// True when this executor supports copying KV pages between device VRAM and host-backed VMM tiers.
    #[cfg(feature = "server")]
    pub(crate) fn supports_kv_page_migration(&self) -> bool {
        self.manifest().cache.is_some()
    }

    #[cfg(feature = "server")]
    pub(crate) fn migrate_kv_pages(
        &mut self,
        pairs: &[(crate::cache::PageId, crate::cache::PageId)],
    ) -> Result<()> {
        match &mut self.inner {
            RankExecutorInner::Local(executor) => executor.migrate_kv_pages(pairs),
            RankExecutorInner::Threaded(executor) => executor.migrate_kv_pages(pairs),
            RankExecutorInner::Parallel(executor) => executor.migrate_kv_pages(pairs),
        }
    }

    /// Returns the consensus `ElasticPhase` across all local controllers, or `None` when
    /// phase-elastic VMM is inactive or local TP ranks have diverged across phases.
    #[cfg(feature = "server")]
    pub(crate) fn elastic_phase(&self) -> Option<ElasticPhase> {
        elastic_phase_of(&self.elastic_controllers)
    }

    #[cfg(feature = "server")]
    pub(crate) fn graph_needs_elastic_scratch(&self, graph: usize) -> bool {
        self.inner
            .manifest()
            .elastic_vmm
            .as_ref()
            .and_then(|e| e.needs_elastic_scratch.get(graph))
            .copied()
            .unwrap_or(false)
    }

    #[cfg(feature = "server")]
    pub(crate) fn elastic_kv_boundary(&self) -> Option<(u32, u32)> {
        self.inner
            .manifest()
            .elastic_vmm
            .as_ref()
            .map(|e| (e.kv_fixed_pages, e.vram_pages))
    }

    /// Lockstep phase transition across all local TP ranks (parallelized via scoped threads).
    /// Caller must ensure `self.outstanding() == 0` and no host-store DMA touches elastic KV pages.
    ///
    /// On partial failure across ranks, rolls back all controllers to the prior consensus phase
    /// before returning the error so local ranks never silently remain split.
    #[cfg(feature = "server")]
    pub(crate) fn ensure_elastic_phase(
        &mut self,
        target: ElasticPhase,
        occupied_elastic_pages: &[u32],
    ) -> Result<bool> {
        if self.elastic_controllers.is_empty() {
            return Ok(false);
        }
        let Some(current) = self.elastic_phase() else {
            return Err(Error::execution(
                ExecutionError::State,
                "local TP ranks are in divergent phase-elastic VMM states",
            ));
        };
        if current == target {
            return Ok(false);
        }
        if self.inner.outstanding() != 0 {
            return Err(Error::execution(
                ExecutionError::State,
                "cannot switch phase-elastic VMM mode while frames are outstanding",
            ));
        }
        self.inner.synchronize_idle()?;
        ensure_elastic_phase_controllers(&self.elastic_controllers, target, occupied_elastic_pages)
    }

    pub(crate) fn close(&mut self) -> Shutdown {
        let shutdown = self.inner.close();
        self.leases.finish_shutdown(&shutdown);
        shutdown
    }
}

impl Drop for RankExecutor {
    fn drop(&mut self) {
        let _ = self.close();
    }
}

/// Returns the consensus `ElasticPhase` when all local controllers agree and none are poisoned,
/// or `None` when no controllers are installed or any rank has diverged or been poisoned.
#[cfg(any(feature = "server", test))]
fn elastic_phase_of(
    controllers: &[std::sync::Arc<dyn ElasticVmmRankControl>],
) -> Option<ElasticPhase> {
    let first = controllers.first()?;
    if first.is_poisoned() {
        return None;
    }
    let phase = first.phase();
    controllers
        .iter()
        .all(|ctrl| !ctrl.is_poisoned() && ctrl.phase() == phase)
        .then_some(phase)
}

#[cfg(any(feature = "server", test))]
fn run_elastic_phase_parallel(
    controllers: &[std::sync::Arc<dyn ElasticVmmRankControl>],
    target: ElasticPhase,
    occupied_elastic_pages: &[u32],
) -> Vec<Result<bool>> {
    if controllers.len() == 1 {
        return vec![controllers[0].set_phase(target, occupied_elastic_pages)];
    }
    std::thread::scope(|scope| {
        let handles: Vec<_> = controllers
            .iter()
            .map(|ctrl| {
                let ctrl = std::sync::Arc::clone(ctrl);
                scope.spawn(move || ctrl.set_phase(target, occupied_elastic_pages))
            })
            .collect();
        handles
            .into_iter()
            .map(|h| {
                h.join().unwrap_or_else(|_| {
                    Err(Error::execution(
                        ExecutionError::Worker,
                        "phase-elastic VMM transition thread panicked",
                    ))
                })
            })
            .collect()
    })
}

/// Lockstep multi-rank phase transition with best-effort rollback on partial rank failure.
#[cfg(any(feature = "server", test))]
fn ensure_elastic_phase_controllers(
    controllers: &[std::sync::Arc<dyn ElasticVmmRankControl>],
    target: ElasticPhase,
    occupied_elastic_pages: &[u32],
) -> Result<bool> {
    if controllers.is_empty() {
        return Ok(false);
    }
    let Some(prev_phase) = elastic_phase_of(controllers) else {
        return Err(Error::execution(
            ExecutionError::State,
            "local TP ranks are in divergent phase-elastic VMM states",
        ));
    };
    if prev_phase == target {
        return Ok(false);
    }
    let results = run_elastic_phase_parallel(controllers, target, occupied_elastic_pages);
    let mut changed = false;
    let mut first_err: Option<Error> = None;
    for res in results {
        match res {
            Ok(c) => changed |= c,
            Err(err) => {
                first_err.get_or_insert(err);
            }
        }
    }
    if let Some(err) = first_err {
        // Attempt rollback across all local controllers so ranks that already switched do not
        // stay split from ranks that failed. Any rank still in `prev_phase` is a no-op; ranks
        // that switched `KvMode -> ScratchMode` restore bounced pages when rolling back to KvMode.
        let rollback_results = run_elastic_phase_parallel(controllers, prev_phase, &[]);
        let rollback_err = rollback_results.into_iter().find_map(Result::err);
        if let Some(rb_err) = rollback_err {
            return Err(Error::execution(
                ExecutionError::State,
                format!(
                    "phase-elastic VMM transition failed ({err}); rollback to {prev_phase:?} also failed ({rb_err})"
                ),
            ));
        }
        return Err(err);
    }
    Ok(changed)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::execution::{ElasticVmmStats, tests::manifest};
    use std::sync::{
        Arc, Barrier, Mutex,
        atomic::{AtomicU8, AtomicUsize, Ordering},
    };

    #[test]
    fn merge_peer_copy_graphs_unions_asymmetric_local_ranks() {
        let mut root = manifest();
        root.peer_copy_graphs = vec![false, true];
        let mut peer = manifest();
        peer.peer_copy_graphs = vec![true, false, true];
        let peers = RankPeers::Threads(vec![peer]);

        let merged = merge_peer_copy_graphs(&root, Some(&peers));
        assert_eq!(merged, vec![true, true, true]);
    }

    #[test]
    fn manifest_rejects_mismatched_peer_copy_graphs_length() {
        let mut bad = manifest();
        bad.peer_copy_graphs = vec![true, false];
        let err = bad
            .validate()
            .expect_err("mismatched peer_copy_graphs length must fail validation");
        assert!(
            err.to_string().contains("peer_copy_graphs"),
            "unexpected validation error: {err}"
        );
    }

    #[derive(Debug)]
    struct BarrierMockElasticController {
        phase: AtomicU8,
        poisoned: std::sync::atomic::AtomicBool,
        barrier: Arc<Barrier>,
        fail_next_targets: Mutex<Vec<ElasticPhase>>,
        calls: AtomicUsize,
    }

    impl BarrierMockElasticController {
        fn new(barrier: Arc<Barrier>) -> Self {
            Self {
                phase: AtomicU8::new(0),
                poisoned: std::sync::atomic::AtomicBool::new(false),
                barrier,
                fail_next_targets: Mutex::new(Vec::new()),
                calls: AtomicUsize::new(0),
            }
        }

        fn fail_on(&self, target: ElasticPhase) {
            self.fail_next_targets.lock().unwrap().push(target);
        }

        fn tag_of(phase: ElasticPhase) -> u8 {
            match phase {
                ElasticPhase::KvMode => 0,
                ElasticPhase::ScratchMode => 1,
            }
        }
    }

    impl ElasticVmmRankControl for BarrierMockElasticController {
        fn phase(&self) -> ElasticPhase {
            if self.phase.load(Ordering::Acquire) == 1 {
                ElasticPhase::ScratchMode
            } else {
                ElasticPhase::KvMode
            }
        }

        fn is_poisoned(&self) -> bool {
            self.poisoned.load(Ordering::Acquire)
        }

        fn set_phase(&self, target: ElasticPhase, _occupied_elastic_pages: &[u32]) -> Result<bool> {
            self.calls.fetch_add(1, Ordering::AcqRel);
            // Blocking cross-rank barrier proves all rank controllers execute concurrently in
            // lockstep; serialized execution would deadlock here.
            self.barrier.wait();
            if self.phase() == target {
                return Ok(false);
            }
            let mut fail_list = self.fail_next_targets.lock().unwrap();
            if let Some(pos) = fail_list.iter().position(|&p| p == target) {
                fail_list.remove(pos);
                return Err(Error::execution(
                    ExecutionError::State,
                    format!("injected cuMemMap failure transitioning to {target:?}"),
                ));
            }
            self.phase.store(Self::tag_of(target), Ordering::Release);
            Ok(true)
        }

        fn stats(&self) -> ElasticVmmStats {
            ElasticVmmStats::default()
        }
    }

    #[test]
    fn elastic_phase_lockstep_barrier_rollback_and_divergence_detection() {
        let barrier = Arc::new(Barrier::new(3));
        let r0 = Arc::new(BarrierMockElasticController::new(Arc::clone(&barrier)));
        let r1 = Arc::new(BarrierMockElasticController::new(Arc::clone(&barrier)));
        let r2 = Arc::new(BarrierMockElasticController::new(Arc::clone(&barrier)));
        let controllers: Vec<Arc<dyn ElasticVmmRankControl>> = vec![
            Arc::clone(&r0) as Arc<dyn ElasticVmmRankControl>,
            Arc::clone(&r1) as Arc<dyn ElasticVmmRankControl>,
            Arc::clone(&r2) as Arc<dyn ElasticVmmRankControl>,
        ];

        // 1. Concurrent lockstep KvMode -> ScratchMode passes through the 3-rank barrier.
        assert_eq!(elastic_phase_of(&controllers), Some(ElasticPhase::KvMode));
        assert!(
            ensure_elastic_phase_controllers(&controllers, ElasticPhase::ScratchMode, &[])
                .unwrap()
        );
        assert_eq!(
            elastic_phase_of(&controllers),
            Some(ElasticPhase::ScratchMode)
        );
        assert_eq!(r0.calls.load(Ordering::Acquire), 1);
        assert_eq!(r1.calls.load(Ordering::Acquire), 1);
        assert_eq!(r2.calls.load(Ordering::Acquire), 1);

        // 2. Partial failure on ScratchMode -> KvMode (rank 1 fails while ranks 0 & 2 switch):
        //    must roll ranks 0 & 2 back to ScratchMode and return Err with consistent consensus.
        r1.fail_on(ElasticPhase::KvMode);
        let err = ensure_elastic_phase_controllers(&controllers, ElasticPhase::KvMode, &[])
            .expect_err("partial rank failure must return Err");
        assert!(err.to_string().contains("injected cuMemMap failure"), "{err}");
        assert_eq!(
            elastic_phase_of(&controllers),
            Some(ElasticPhase::ScratchMode),
            "rollback must return all ranks to ScratchMode"
        );
        assert_eq!(r0.phase(), ElasticPhase::ScratchMode);
        assert_eq!(r1.phase(), ElasticPhase::ScratchMode);
        assert_eq!(r2.phase(), ElasticPhase::ScratchMode);

        // 3. Return cleanly to KvMode, then inject failure on rank 1 during KvMode -> ScratchMode
        //    AND failure on rank 2 during rollback back to KvMode -> ranks diverge!
        assert!(ensure_elastic_phase_controllers(&controllers, ElasticPhase::KvMode, &[]).unwrap());
        assert_eq!(elastic_phase_of(&controllers), Some(ElasticPhase::KvMode));
        r1.fail_on(ElasticPhase::ScratchMode);
        r2.fail_on(ElasticPhase::KvMode);
        let err = ensure_elastic_phase_controllers(&controllers, ElasticPhase::ScratchMode, &[])
            .expect_err("double failure must return Err");
        assert!(err.to_string().contains("rollback"), "{err}");
        // Rank 0 rolled back to KvMode, rank 1 stayed in KvMode, rank 2 remained stuck in ScratchMode.
        assert_eq!(r0.phase(), ElasticPhase::KvMode);
        assert_eq!(r1.phase(), ElasticPhase::KvMode);
        assert_eq!(r2.phase(), ElasticPhase::ScratchMode);
        // elastic_phase_of MUST detect divergence instead of blindly reporting rank 0's KvMode!
        assert_eq!(elastic_phase_of(&controllers), None);
        // Subsequent transitions must fail closed immediately with divergent-state error.
        let div_err = ensure_elastic_phase_controllers(&controllers, ElasticPhase::KvMode, &[])
            .expect_err("divergent ranks must fail closed");
        assert!(div_err.to_string().contains("divergent"), "{div_err}");

        // 4. Even if all controllers report the same phase, a poisoned rank must still cause
        //    elastic_phase_of() to return None and reject subsequent transitions.
        r2.phase.store(0, Ordering::Release);
        assert_eq!(elastic_phase_of(&controllers), Some(ElasticPhase::KvMode));
        r1.poisoned.store(true, Ordering::Release);
        assert_eq!(elastic_phase_of(&controllers), None);
        assert!(
            ensure_elastic_phase_controllers(&controllers, ElasticPhase::ScratchMode, &[]).is_err()
        );
    }
}
