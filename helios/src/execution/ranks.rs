/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Direct scheduler execution on one CUDA rank or a coordinated rank group.

use super::{
    ExecutionManifest, FrameCompletion, GraphExecutor, RankStream, SleepLevel, SleepOutcome,
    TensorParallelExecutor, Upload, WakeOutcome,
};
use crate::{
    Result, Shutdown,
    cache::{Fence, PageId},
    offload::PeerGraphLeases,
};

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
        cleared_pages: &[PageId],
        requires_empty_queue: bool,
        blocks_following: bool,
    ) -> Result<Option<Fence>> {
        match self {
            Self::Local(executor) => executor.submit_step(
                graph,
                uploads,
                cleared_pages,
                requires_empty_queue,
                blocks_following,
            ),
            // Multi-process / cross-node socket ranks (`RankPeers::Processes`) retain the
            // single-flag wire protocol and conservatively drain the queue before any
            // `blocks_following` step.
            Self::Parallel(executor) => {
                let cold_lazy = !executor.is_graph_resident(graph);
                executor.submit(
                    graph,
                    uploads,
                    cleared_pages,
                    requires_empty_queue || blocks_following || cold_lazy,
                )
            }
            Self::Threaded(executor) => executor.submit_step(
                graph,
                uploads,
                cleared_pages,
                requires_empty_queue,
                blocks_following,
            ),
        }
    }

    #[allow(dead_code)]
    fn submit(
        &mut self,
        graph: usize,
        uploads: &[Upload<'_>],
        cleared_pages: &[PageId],
        grammar: bool,
    ) -> Result<Option<Fence>> {
        match self {
            Self::Local(executor) => executor.submit(graph, uploads, cleared_pages, grammar),
            Self::Parallel(executor) => executor.submit(graph, uploads, cleared_pages, grammar),
            Self::Threaded(executor) => executor.submit(graph, uploads, cleared_pages, grammar),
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
            Self::Threaded(executor) => executor.park(),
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
                let cold_lazy = !executor.is_graph_resident(graph);
                executor.can_submit(requires_empty_queue || blocks_following || cold_lazy)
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

    #[cfg(feature = "server")]
    fn zero_kv_pages(&mut self, pages: &[u32]) -> Result<()> {
        match self {
            Self::Local(executor) => executor.zero_kv_pages(pages),
            Self::Parallel(executor) => executor.zero_kv_pages(pages),
            Self::Threaded(executor) => executor.zero_kv_pages(pages),
        }
    }

    #[cfg(feature = "server")]
    fn can_prewarm_in_flight(&self) -> bool {
        match self {
            Self::Local(executor) => executor.can_prewarm_in_flight(),
            Self::Parallel(_) => false,
            Self::Threaded(executor) => executor.can_prewarm_in_flight(),
        }
    }

    #[cfg(feature = "server")]
    fn prewarm_lazy_graph(&mut self, graph_index: usize) -> Result<bool> {
        match self {
            Self::Local(executor) => {
                let safe_completed = executor.completed_fence();
                executor.prewarm_lazy_graph(graph_index, safe_completed)
            }
            Self::Parallel(_) => Ok(false),
            Self::Threaded(executor) => executor.prewarm_lazy_graph(graph_index),
        }
    }

    #[cfg(feature = "server")]
    fn can_evict_idle_prefill(&self) -> bool {
        match self {
            Self::Local(executor) => executor.can_evict_idle_prefill(),
            Self::Parallel(_) => false,
            Self::Threaded(executor) => executor.can_evict_idle_prefill(),
        }
    }

    #[cfg(feature = "server")]
    fn evict_idle_prefill(&mut self) -> Result<bool> {
        match self {
            Self::Local(executor) => executor.evict_idle_prefill(),
            Self::Parallel(_) => Ok(false),
            Self::Threaded(executor) => executor.evict_idle_prefill(),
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
        })
    }

    #[cfg_attr(not(feature = "server"), allow(dead_code))]
    pub(crate) fn submit_step(
        &mut self,
        graph: usize,
        uploads: &[Upload<'_>],
        cleared_pages: &[PageId],
        requires_empty_queue: bool,
        blocks_following: bool,
    ) -> Result<Option<Fence>> {
        let inner = &mut self.inner;
        self.leases.with_submit_lease(
            graph,
            inner,
            |inner| {
                inner.submit_step(
                    graph,
                    uploads,
                    cleared_pages,
                    requires_empty_queue,
                    blocks_following,
                )
            },
            |inner| inner.is_poisoned(),
        )
    }

    #[allow(dead_code)]
    pub(crate) fn submit(
        &mut self,
        graph: usize,
        uploads: &[Upload<'_>],
        cleared_pages: &[PageId],
        grammar: bool,
    ) -> Result<Option<Fence>> {
        let inner = &mut self.inner;
        self.leases.with_submit_lease(
            graph,
            inner,
            |inner| inner.submit(graph, uploads, cleared_pages, grammar),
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

    #[cfg(feature = "server")]
    pub(crate) fn zero_kv_pages(&mut self, pages: &[u32]) -> Result<()> {
        self.inner.zero_kv_pages(pages)
    }

    #[cfg(feature = "server")]
    pub(crate) fn can_prewarm_in_flight(&self) -> bool {
        self.inner.can_prewarm_in_flight()
    }

    #[cfg(feature = "server")]
    pub(crate) fn prewarm_lazy_graph(&mut self, graph_index: usize) -> Result<bool> {
        self.inner.prewarm_lazy_graph(graph_index)
    }

    #[cfg(feature = "server")]
    pub(crate) fn can_evict_idle_prefill(&self) -> bool {
        self.inner.can_evict_idle_prefill()
    }

    #[cfg(feature = "server")]
    pub(crate) fn evict_idle_prefill(&mut self) -> Result<bool> {
        self.inner.evict_idle_prefill()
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::execution::tests::manifest;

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

    #[test]
    fn pipelined_nonterminal_prefill_peer_graphs_coordinate_gate_without_deadlock_or_starvation() {
        use std::collections::VecDeque;
        use std::sync::{
            Arc,
            atomic::{AtomicBool, AtomicUsize, Ordering},
        };
        use std::thread;
        use std::time::Duration;

        use crate::execution::{
            GraphKind,
            threaded::protocol::{PendingFrame, can_submit_pending},
        };
        use crate::offload::CopyEngineGate;

        struct StubPending {
            fence: Fence,
            graph: usize,
            grammar: bool,
            ready: Vec<bool>,
            completions: Vec<Option<FrameCompletion>>,
        }
        impl PendingFrame for StubPending {
            fn fence(&self) -> Fence { self.fence }
            fn graph(&self) -> usize { self.graph }
            fn blocks_following(&self) -> bool { self.grammar }
            fn committed(&self) -> bool { true }
            fn ready(&self) -> &[bool] { &self.ready }
            fn ready_mut(&mut self) -> &mut [bool] { &mut self.ready }
            fn completions(&self) -> &[Option<FrameCompletion>] { &self.completions }
            fn completions_mut(&mut self) -> &mut [Option<FrameCompletion>] { &mut self.completions }
        }

        let mut m = manifest();
        m.graphs[0].kind = GraphKind::Prefill;
        let mut term = m.graphs[0].clone();
        term.name = "terminal-prefill".into();
        term.kind = GraphKind::TerminalPrefill;
        m.graphs.push(term);
        m.peer_copy_graphs = vec![true, true];

        let gate = Arc::new(CopyEngineGate::new());
        let offload_completed = Arc::new(AtomicUsize::new(0));
        let stop = Arc::new(AtomicBool::new(false));

        let g_worker = Arc::clone(&gate);
        let s_worker = Arc::clone(&stop);
        let c_worker = Arc::clone(&offload_completed);
        let offload = thread::spawn(move || {
            for _ in 0..6 {
                let _guard = g_worker
                    .enter_offload_batch(crate::offload::OffloadPriority::Urgent)
                    .unwrap();
                c_worker.fetch_add(1, Ordering::Relaxed);
                thread::sleep(Duration::from_millis(1));
            }
            s_worker.store(true, Ordering::Release);
        });

        let mut leases = PeerGraphLeases::new(Some(Arc::clone(&gate)), m.peer_copy_graphs.clone());
        let mut pending: VecDeque<StubPending> = VecDeque::new();
        let mut next_fence = 1u64;
        let mut pipelined_pairs = 0usize;

        for round in 0..40 {
            let terminal = round % 7 == 6;
            let graph = usize::from(terminal);
            let barrier = m.graphs[graph].kind.requires_empty_queue();
            let blocks_following = m.graphs[graph].kind.blocks_following();
            while !(!leases.should_drain_for_offload() && can_submit_pending(&pending, barrier, &m)) {
                let done = pending.pop_front().expect("drained empty queue while blocked");
                leases.release_through(done.fence);
            }
            let guard = leases.enter(graph).unwrap();
            let fence = Fence(next_fence);
            next_fence += 1;
            leases.track(Some(fence), guard);
            pending.push_back(StubPending {
                fence,
                graph,
                grammar: blocks_following,
                ready: vec![],
                completions: vec![],
            });
            if pending.len() == 2 {
                pipelined_pairs += 1;
            }
            if terminal {
                assert!(!can_submit_pending(&pending, false, &m));
                while let Some(done) = pending.pop_front() {
                    leases.release_through(done.fence);
                }
            } else if pending.len() == 2 && !stop.load(Ordering::Acquire) {
                thread::sleep(Duration::from_millis(1));
                let done = pending.pop_front().unwrap();
                leases.release_through(done.fence);
            }
        }
        while let Some(done) = pending.pop_front() {
            leases.release_through(done.fence);
        }
        leases.clear();
        offload.join().unwrap();
        assert!(pipelined_pairs >= 4, "expected 2-frame pipelined Prefill submissions");
        assert_eq!(offload_completed.load(Ordering::Acquire), 6);
    }
}
