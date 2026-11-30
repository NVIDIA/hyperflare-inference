/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Coordinates host prefix-cache Copy Engine transfers against in-graph peer copies.
//!
//! Tensor-parallel graphs that drive peer-to-peer transfers through CUDA Copy Engine
//! nodes (`Node::Copy` targeting `Memory::Peer`, such as `b12x`'s PCIe DMA ring
//! collectives) can deadlock on discrete PCIe GPUs when another stream issues
//! concurrent device-to-host or host-to-device Copy Engine batches on the same
//! devices. This gate lets offload workers issue batches concurrently across ranks
//! while no peer-copy graph is in flight, and pauses new offload batches between
//! `BATCH_BYTES` windows while any peer-copy graph executes.

use std::sync::{Arc, Condvar, Mutex};

#[derive(Default, Debug)]
struct State {
    peer_graphs_active: usize,
    peer_graphs_waiting: usize,
    offload_batches_active: usize,
}

/// Per-runtime gate serializing offload Copy Engine batches against peer-copy graphs.
///
/// Offload workers on different ranks may hold [`OffloadBatchGuard`] concurrently.
/// Multiple pipelined peer-copy graphs may hold [`PeerGraphGuard`] concurrently.
/// Peer-copy graphs take priority once waiting so sustained offload traffic cannot
/// starve prefill launch, and every guard releases on drop including panic unwind.
#[derive(Default, Debug)]
pub struct CopyEngineGate {
    state: Mutex<State>,
    changed: Condvar,
}

impl CopyEngineGate {
    pub fn new() -> Self {
        Self::default()
    }

    /// Wait for any in-flight offload Copy Engine batches to finish and hold the
    /// gate open for a peer-copy graph until the returned guard drops.
    pub fn enter_peer_graph(self: &Arc<Self>) -> PeerGraphGuard {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        state.peer_graphs_waiting += 1;
        while state.offload_batches_active > 0 {
            state = self.changed.wait(state).unwrap_or_else(|e| e.into_inner());
        }
        state.peer_graphs_waiting -= 1;
        state.peer_graphs_active += 1;
        PeerGraphGuard {
            gate: Arc::clone(self),
        }
    }

    /// Wait until no peer-copy graph is waiting or active, then permit one offload
    /// Copy Engine batch until the returned guard drops.
    pub fn enter_offload_batch(&self) -> OffloadBatchGuard<'_> {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        while state.peer_graphs_active > 0 || state.peer_graphs_waiting > 0 {
            state = self.changed.wait(state).unwrap_or_else(|e| e.into_inner());
        }
        state.offload_batches_active += 1;
        OffloadBatchGuard { gate: self }
    }
}

/// Active peer-copy graph lease; dropping resumes paused offload batches once the
/// last active peer-copy graph completes.
#[derive(Debug)]
pub struct PeerGraphGuard {
    gate: Arc<CopyEngineGate>,
}

impl Drop for PeerGraphGuard {
    fn drop(&mut self) {
        let mut state = self.gate.state.lock().unwrap_or_else(|e| e.into_inner());
        state.peer_graphs_active = state.peer_graphs_active.saturating_sub(1);
        if state.peer_graphs_active == 0 {
            self.gate.changed.notify_all();
        }
    }
}

/// Active offload Copy Engine batch lease; dropping unblocks waiting peer-copy
/// graphs once all active offload batches finish.
#[derive(Debug)]
pub struct OffloadBatchGuard<'a> {
    gate: &'a CopyEngineGate,
}

impl Drop for OffloadBatchGuard<'_> {
    fn drop(&mut self) {
        let mut state = self.gate.state.lock().unwrap_or_else(|e| e.into_inner());
        state.offload_batches_active = state.offload_batches_active.saturating_sub(1);
        if state.offload_batches_active == 0 {
            self.gate.changed.notify_all();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{
        Barrier,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    };
    use std::thread;
    use std::time::{Duration, Instant};

    #[test]
    fn offload_batches_run_concurrently_across_ranks() {
        let gate = Arc::new(CopyEngineGate::new());
        let barrier = Arc::new(Barrier::new(2));
        let workers: Vec<_> = (0..2)
            .map(|_| {
                let gate = Arc::clone(&gate);
                let barrier = Arc::clone(&barrier);
                thread::spawn(move || {
                    let _guard = gate.enter_offload_batch();
                    barrier.wait();
                })
            })
            .collect();
        for worker in workers {
            worker.join().unwrap();
        }
    }

    #[test]
    fn peer_graph_waits_for_active_offload_and_blocks_new_batches_until_all_complete() {
        let gate = Arc::new(CopyEngineGate::new());
        let offload_started = Arc::new(Barrier::new(2));
        let release_offload = Arc::new(Barrier::new(2));
        let peer_entered = Arc::new(AtomicBool::new(false));
        let second_offload_entered = Arc::new(AtomicBool::new(false));

        // 1. Start an offload batch and hold it active.
        let g1 = Arc::clone(&gate);
        let started = Arc::clone(&offload_started);
        let release = Arc::clone(&release_offload);
        let first_offload = thread::spawn(move || {
            let _guard = g1.enter_offload_batch();
            started.wait();
            release.wait();
        });
        offload_started.wait();

        // 2. Request a peer-copy graph: it must block while first_offload is active.
        let g2 = Arc::clone(&gate);
        let entered = Arc::clone(&peer_entered);
        let peer_ready = Arc::new(Barrier::new(2));
        let peer_release = Arc::new(Barrier::new(2));
        let pr = Arc::clone(&peer_ready);
        let pl = Arc::clone(&peer_release);
        let peer_thread = thread::spawn(move || {
            let _guard1 = g2.enter_peer_graph();
            // Pipelined second peer-copy graph must enter immediately without blocking.
            let _guard2 = g2.enter_peer_graph();
            entered.store(true, Ordering::Release);
            pr.wait();
            drop(_guard1);
            // Still holding _guard2: new offload batches must stay blocked.
            thread::sleep(Duration::from_millis(20));
            pl.wait();
            drop(_guard2);
        });

        thread::sleep(Duration::from_millis(15));
        assert!(
            !peer_entered.load(Ordering::Acquire),
            "peer-copy graph entered while offload batch was active"
        );

        // 3. Release first offload -> peer-copy graph enters.
        release_offload.wait();
        first_offload.join().unwrap();
        peer_ready.wait();
        assert!(peer_entered.load(Ordering::Acquire));

        // 4. Start a second offload batch while _guard2 is still active -> must block.
        let g3 = Arc::clone(&gate);
        let second_entered = Arc::clone(&second_offload_entered);
        let second_offload = thread::spawn(move || {
            let _guard = g3.enter_offload_batch();
            second_entered.store(true, Ordering::Release);
        });

        thread::sleep(Duration::from_millis(15));
        assert!(
            !second_offload_entered.load(Ordering::Acquire),
            "offload batch entered while pipelined peer-copy graph was still active"
        );

        // 5. Release _guard2 -> second offload completes.
        peer_release.wait();
        peer_thread.join().unwrap();
        second_offload.join().unwrap();
        assert!(second_offload_entered.load(Ordering::Acquire));
    }

    #[test]
    fn peer_graph_takes_priority_over_continuous_offload_stream() {
        let gate = Arc::new(CopyEngineGate::new());
        let stop = Arc::new(AtomicBool::new(false));
        let completed = Arc::new(AtomicUsize::new(0));
        let workers: Vec<_> = (0..2)
            .map(|_| {
                let gate = Arc::clone(&gate);
                let stop = Arc::clone(&stop);
                let completed = Arc::clone(&completed);
                thread::spawn(move || {
                    while !stop.load(Ordering::Acquire) {
                        let _guard = gate.enter_offload_batch();
                        completed.fetch_add(1, Ordering::Relaxed);
                        thread::sleep(Duration::from_millis(1));
                    }
                })
            })
            .collect();

        while completed.load(Ordering::Relaxed) < 4 {
            thread::yield_now();
        }
        let started = Instant::now();
        let guard = gate.enter_peer_graph();
        assert!(
            started.elapsed() < Duration::from_secs(1),
            "peer-copy graph was starved by continuous offload batches"
        );
        drop(guard);
        stop.store(true, Ordering::Release);
        for worker in workers {
            worker.join().unwrap();
        }
    }

    #[test]
    fn panic_unwind_releases_guards_without_stranding_waiters() {
        let gate = Arc::new(CopyEngineGate::new());
        let g = Arc::clone(&gate);
        let _ = thread::spawn(move || {
            let _guard = g.enter_peer_graph();
            panic!("simulated panic holding peer graph guard");
        })
        .join();
        // Subsequent offload batch must acquire immediately.
        let _offload = gate.enter_offload_batch();
        drop(_offload);

        let g = Arc::clone(&gate);
        let _ = thread::spawn(move || {
            let _guard = g.enter_offload_batch();
            panic!("simulated panic holding offload batch guard");
        })
        .join();
        // Subsequent peer-copy graph must acquire immediately.
        let _peer = gate.enter_peer_graph();
    }
}
