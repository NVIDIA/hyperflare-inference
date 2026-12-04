/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Bounded trace conformance against `verification/helios-lifecycle/AsyncTransfer.tla`.

use std::{collections::BTreeSet, fs, path::Path};

use super::{
    ring::{ChannelState, ExtentEntry, Priority, ValidatedCommand},
    scheduler::TransferScheduler,
};

/// Compact 13-integer projection shared with `AsyncTransfer.tla`.
///
/// `[phase, active_epoch, q_io, q_dma, in_dem_io, in_bg_io, in_dem_dma, in_bg_dma,
///   b_in_io, b_q_dma, b_in_dma, free_bounce, can_release]`
type Projection = [i64; 13];

fn project(sched: &TransferScheduler) -> Projection {
    let in_bg_io = sched.bg_io_inflight();
    let in_dem_io = sched.inflight_io_count() - in_bg_io;
    let in_bg_dma = sched.bg_dma_inflight();
    let in_dem_dma = sched.inflight_dma_count() - in_bg_dma;
    [
        sched.state() as i64,
        sched.active_epoch() as i64,
        sched.queued_io_count() as i64,
        sched.queued_dma_count() as i64,
        in_dem_io as i64,
        in_bg_io as i64,
        in_dem_dma as i64,
        in_bg_dma as i64,
        sched.bounce_in_io() as i64,
        sched.bounce_in_qdma() as i64,
        sched.bounce_in_dma() as i64,
        sched.free_bounce_count() as i64,
        i64::from(sched.can_release_memory()),
    ]
}

fn format_json_vec(v: &Projection) -> String {
    format!(
        "[{}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}]",
        v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7], v[8], v[9], v[10], v[11], v[12]
    )
}

fn dummy_extent() -> ExtentEntry {
    ExtentEntry {
        file_index: 0,
        offset: 4096,
        nbytes: 4096,
    }
}

/// Explore bounded operation sequences on the production [`TransferScheduler`] and assert every
/// lifecycle, priority-preemption, epoch-cancellation, bounce-slot, and drain safety invariant.
///
/// Emits `ASYNC_TRANSFER_EDGE [before, [action_kind, 0, 0], after]` lines on stdout for
/// `verification/helios-lifecycle/check.py` observed-edge conformance against `AsyncTransfer.tla`.
#[test]
fn async_transfer_scheduler_matches_lifecycle_model() {
    let max_total_io = 2usize;
    let max_bg_io = 1usize;
    let max_total_dma = 2usize;
    let max_bg_dma = 1usize;
    let bounce_slots = 1usize;

    let initial = TransferScheduler::new(
        max_total_io,
        max_bg_io,
        max_total_dma,
        max_bg_dma,
        bounce_slots,
    );

    let mut edges: BTreeSet<(Projection, i64, Projection)> = BTreeSet::new();
    let mut visited: BTreeSet<(Projection, usize, usize)> = BTreeSet::new();
    let mut frontier: Vec<(TransferScheduler, Vec<u64>, Vec<u64>, usize)> =
        vec![(initial, Vec::new(), Vec::new(), 0)];

    while let Some((sched, io_ids, dma_ids, depth)) = frontier.pop() {
        let before = project(&sched);
        // Core safety assertions on every reachable Rust state.
        assert!(
            sched.bg_io_inflight() <= max_bg_io,
            "background IO depth exceeded cap"
        );
        assert!(
            sched.bg_dma_inflight() <= max_bg_dma,
            "background DMA depth exceeded cap"
        );
        assert!(sched.inflight_io_count() <= max_total_io);
        assert!(sched.inflight_dma_count() <= max_total_dma);
        assert_eq!(
            sched.free_bounce_count()
                + sched.bounce_in_io()
                + sched.bounce_in_qdma()
                + sched.bounce_in_dma(),
            bounce_slots,
            "bounce slot conservation violated"
        );
        if sched.inflight_io_count() > 0 || sched.inflight_dma_count() > 0 {
            assert!(
                !sched.can_release_memory(),
                "in-flight work must block memory release"
            );
        }
        if sched.state() == ChannelState::FailedDrain {
            assert!(
                !sched.can_release_memory(),
                "failed drain must retain pinned memory"
            );
        }
        if sched.state() == ChannelState::Stopped {
            assert_eq!(sched.inflight_io_count(), 0);
            assert_eq!(sched.inflight_dma_count(), 0);
            assert_eq!(
                sched.free_bounce_count(),
                bounce_slots,
                "stopped channel leaked bounce slot"
            );
            assert!(sched.can_release_memory());
        }

        if depth >= 7 {
            continue;
        }
        let key = (before, io_ids.len(), dma_ids.len());
        if !visited.insert(key) {
            continue;
        }

        let mut push_next =
            |action: i64, next: TransferScheduler, next_io: Vec<u64>, next_dma: Vec<u64>| {
                let after = project(&next);
                edges.insert((before, action, after));
                frontier.push((next, next_io, next_dma, depth + 1));
            };

        // 1. Start
        if sched.state() == ChannelState::Idle {
            let mut n = sched.clone();
            n.start().unwrap();
            push_next(1, n, io_ids.clone(), dma_ids.clone());
        }

        // 2. Enqueue commands while Running (bounded queue size for finite exploration).
        if sched.state() == ChannelState::Running
            && sched.queued_io_count() + sched.queued_dma_count() < 2
        {
            for (prio, epoch) in [
                (Priority::Demand, 0u64),
                (Priority::Prefetch, 0u64),
                (Priority::Warm, 1u64),
            ] {
                // DiskToHost
                let mut n = sched.clone();
                n.enqueue(ValidatedCommand::DiskToHost {
                    priority: prio,
                    extent: dummy_extent(),
                    host_offset: 0,
                    epoch,
                    completion_slot: Some(0),
                    signal_value: 1,
                });
                push_next(2, n, io_ids.clone(), dma_ids.clone());

                // HostToDev
                let mut n = sched.clone();
                n.enqueue(ValidatedCommand::HostToDev {
                    priority: prio,
                    host_offset: 0,
                    device_offset: 0,
                    nbytes: 4096,
                    epoch,
                    completion_slot: Some(0),
                    signal_value: 2,
                });
                push_next(2, n, io_ids.clone(), dma_ids.clone());

                // Fused DiskToDev (bounce slot)
                let mut n = sched.clone();
                n.enqueue(ValidatedCommand::DiskToDev {
                    priority: prio,
                    extent: dummy_extent(),
                    host_offset: None,
                    device_offset: 0,
                    epoch,
                    completion_slot: Some(0),
                    signal_value: 3,
                });
                push_next(2, n, io_ids.clone(), dma_ids.clone());
            }

            // 3. CancelEpoch (0 -> 1 -> 2)
            if sched.active_epoch() < 2 {
                let mut n = sched.clone();
                n.enqueue(ValidatedCommand::CancelEpoch {
                    min_epoch: sched.active_epoch() + 1,
                    completion_slot: None,
                    signal_value: 0,
                });
                push_next(3, n, io_ids.clone(), dma_ids.clone());
            }
        }

        // 4. Dispatch IO
        {
            let mut n = sched.clone();
            if let Some(op) = n.pop_next_io() {
                if op.priority.is_background() {
                    assert!(op.epoch >= sched.active_epoch());
                }
                let mut n_io = io_ids.clone();
                n_io.push(op.op_id);
                push_next(4, n, n_io, dma_ids.clone());
            }
        }

        // 5. Dispatch DMA
        {
            let mut n = sched.clone();
            if let Some(op) = n.pop_next_dma() {
                if op.priority.is_background() {
                    assert!(op.epoch >= sched.active_epoch());
                }
                let mut n_dma = dma_ids.clone();
                n_dma.push(op.op_id);
                push_next(5, n, io_ids.clone(), n_dma);
            }
        }

        // 6. Complete any in-flight IO (both ok=true and ok=false)
        for (idx, &op_id) in io_ids.iter().enumerate() {
            for ok in [true, false] {
                let mut n = sched.clone();
                let _ = n.complete_io(op_id, ok);
                let mut n_io = io_ids.clone();
                n_io.remove(idx);
                push_next(6, n, n_io, dma_ids.clone());
            }
        }

        // 7. Complete any in-flight DMA
        for (idx, &op_id) in dma_ids.iter().enumerate() {
            for ok in [true, false] {
                let mut n = sched.clone();
                let _ = n.complete_dma(op_id, ok);
                let mut n_dma = dma_ids.clone();
                n_dma.remove(idx);
                push_next(7, n, io_ids.clone(), n_dma);
            }
        }

        // 8. BeginDrain
        if matches!(sched.state(), ChannelState::Idle | ChannelState::Running) {
            let mut n = sched.clone();
            n.begin_drain().unwrap();
            push_next(8, n, io_ids.clone(), dma_ids.clone());
        }

        // 9 / 10. FinishDrain (confirmed and unconfirmed)
        if sched.state() == ChannelState::Draining {
            for stream_drained in [true, false] {
                let mut n = sched.clone();
                let res = n.finish_drain(stream_drained);
                if stream_drained && io_ids.is_empty() && dma_ids.is_empty() {
                    assert!(res.is_ok());
                    assert_eq!(n.state(), ChannelState::Stopped);
                    push_next(9, n, io_ids.clone(), dma_ids.clone());
                } else {
                    assert!(
                        res.is_err(),
                        "unconfirmed drain must not complete into Stopped"
                    );
                    assert_eq!(n.state(), ChannelState::FailedDrain);
                    push_next(10, n, io_ids.clone(), dma_ids.clone());
                }
            }
        }
    }

    // Explicit guard check: CancelEpoch must drop stale Prefetch/Warm but preserve Demand.
    {
        let mut s = TransferScheduler::new(2, 1, 2, 1, 1);
        s.start().unwrap();
        s.enqueue(ValidatedCommand::HostToDev {
            priority: Priority::Demand,
            host_offset: 0,
            device_offset: 0,
            nbytes: 4096,
            epoch: 0,
            completion_slot: Some(0),
            signal_value: 7,
        });
        s.enqueue(ValidatedCommand::HostToDev {
            priority: Priority::Prefetch,
            host_offset: 4096,
            device_offset: 4096,
            nbytes: 4096,
            epoch: 0,
            completion_slot: Some(0),
            signal_value: 8,
        });
        s.advance_epoch(1);
        assert_eq!(
            s.queued_dma_count(),
            1,
            "cancel_epoch must preserve Demand and drop stale Prefetch"
        );
    }

    assert!(
        edges.len() >= 200,
        "expected rich explored transition graph, observed only {} edges",
        edges.len()
    );

    for (before, action, after) in &edges {
        println!(
            "ASYNC_TRANSFER_EDGE [{}, [{action}, 0, 0], {}]",
            format_json_vec(before),
            format_json_vec(after)
        );
    }

    if let Ok(path) = std::env::var("FLARE_ASYNC_TRANSFER_TRACE") {
        let mut out = String::new();
        for (before, action, after) in &edges {
            out.push_str(&format!(
                "[{}, [{action}, 0, 0], {}]\n",
                format_json_vec(before),
                format_json_vec(after)
            ));
        }
        fs::write(Path::new(&path), out).expect("write AsyncTransfer trace edges");
    }
}
