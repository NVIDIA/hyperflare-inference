/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Direct scheduler execution on one CUDA rank or a coordinated rank group.

use std::collections::VecDeque;
use std::sync::Arc;

use super::{
    ExecutionManifest, FrameCompletion, GraphExecutor, RankStream, TensorParallelExecutor, Upload,
};
use crate::{
    Result, Shutdown,
    cache::Fence,
    offload::{CopyEngineGate, PeerGraphGuard},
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

pub(crate) struct RankExecutor {
    inner: RankExecutorInner,
    copy_gate: Option<Arc<CopyEngineGate>>,
    peer_copy_graphs: Vec<bool>,
    peer_guards: VecDeque<(Fence, PeerGraphGuard)>,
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
        let copy_gate = manifest.offload.as_ref().map(|b| b.copy_gate());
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
            copy_gate,
            peer_copy_graphs,
            peer_guards: VecDeque::new(),
        })
    }

    pub(crate) fn submit(
        &mut self,
        graph: usize,
        uploads: &[Upload<'_>],
        grammar: bool,
    ) -> Result<Option<Fence>> {
        let guard = if self.peer_copy_graphs.get(graph).copied().unwrap_or(false) {
            self.copy_gate
                .as_ref()
                .map(CopyEngineGate::enter_peer_graph)
        } else {
            None
        };
        let submitted = match &mut self.inner {
            RankExecutorInner::Local(executor) => executor.submit(graph, uploads, grammar),
            RankExecutorInner::Parallel(executor) => executor.submit(graph, uploads, grammar),
            RankExecutorInner::Threaded(executor) => executor.submit(graph, uploads, grammar),
        }?;
        if let (Some(fence), Some(guard)) = (submitted, guard) {
            self.peer_guards.push_back((fence, guard));
        }
        Ok(submitted)
    }

    pub(crate) fn poll(&mut self) -> Result<Option<FrameCompletion>> {
        let completion = match &mut self.inner {
            RankExecutorInner::Local(executor) => executor.poll(),
            RankExecutorInner::Parallel(executor) => executor.poll(),
            RankExecutorInner::Threaded(executor) => executor.poll(),
        }?;
        if let Some(ref frame) = completion {
            while self
                .peer_guards
                .front()
                .is_some_and(|(fence, _)| *fence <= frame.fence)
            {
                self.peer_guards.pop_front();
            }
        }
        Ok(completion)
    }

    /// Wait briefly for this rank's running frame; false when the caller should keep polling.
    pub(crate) fn park(&self) -> bool {
        match &self.inner {
            RankExecutorInner::Local(executor) => executor.park(),
            RankExecutorInner::Parallel(executor) => executor.park(),
            RankExecutorInner::Threaded(_) => false,
        }
    }

    pub(crate) fn outstanding(&self) -> usize {
        match &self.inner {
            RankExecutorInner::Local(executor) => executor.outstanding(),
            RankExecutorInner::Parallel(executor) => executor.outstanding(),
            RankExecutorInner::Threaded(executor) => executor.outstanding(),
        }
    }

    #[cfg(feature = "server")]
    pub(crate) fn manifest(&self) -> &ExecutionManifest {
        match &self.inner {
            RankExecutorInner::Local(executor) => executor.manifest(),
            RankExecutorInner::Parallel(executor) => executor.manifest(),
            RankExecutorInner::Threaded(executor) => executor.manifest(),
        }
    }

    #[cfg(feature = "server")]
    pub(crate) fn can_submit(&self, grammar: bool) -> bool {
        match &self.inner {
            RankExecutorInner::Local(executor) => executor.can_submit(grammar),
            RankExecutorInner::Parallel(executor) => executor.can_submit(grammar),
            RankExecutorInner::Threaded(executor) => executor.can_submit(grammar),
        }
    }

    #[cfg(feature = "server")]
    pub(crate) fn next_fence(&self) -> Result<Fence> {
        match &self.inner {
            RankExecutorInner::Local(executor) => executor.next_fence(),
            RankExecutorInner::Parallel(executor) => executor.next_fence(),
            RankExecutorInner::Threaded(executor) => executor.next_fence(),
        }
    }

    pub(crate) fn close(&mut self) -> Shutdown {
        let shutdown = match &mut self.inner {
            RankExecutorInner::Local(executor) => executor.close(),
            RankExecutorInner::Parallel(executor) => executor.close(),
            RankExecutorInner::Threaded(executor) => executor.close(),
        };
        // Release any uncompleted peer-copy leases after drain (or error teardown)
        // so host-store close cannot block waiting on paused offload threads.
        self.peer_guards.clear();
        shutdown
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
        assert!(!manifest().has_peer_copies(0));
        assert!(root.has_peer_copies(1));
        assert!(!root.has_peer_copies(99));
    }
}
