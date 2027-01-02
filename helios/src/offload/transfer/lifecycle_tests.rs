//! CPU ownership checks for two transfer keys and two or three ranks.
//!
//! Channels inject rank acceptance and replies into the production transfer
//! coordinator. Rank replies occur once per accepted job in each rank's FIFO
//! order. CUDA copies, stream draining, and worker channel lifetimes are outside
//! this fixture; parked threads satisfy the coordinator's worker-liveness check.

use std::collections::BTreeSet;

use super::*;
use flare_selene::testing::geometry;

struct Fixture {
    transfers: Transfers,
    replies: Sender<RankReply>,
    parks: Vec<Sender<()>>,
}

impl Fixture {
    fn new(ranks: usize) -> Self {
        let (replies, receiver) = mpsc::channel();
        let mut parks = Vec::new();
        let ranks = (0..ranks)
            .map(|_| {
                let (park, parked) = mpsc::channel::<()>();
                parks.push(park);
                RankThread {
                    sender: None,
                    worker: WorkerThread::Running(std::thread::spawn(move || {
                        let _ = parked.recv();
                    })),
                    outstanding: 0,
                    exit_drained: None,
                    reaped: false,
                }
            })
            .collect();
        Self {
            transfers: Transfers {
                decode: None,
                profile: None,
                receive_profiles: Vec::new(),
                async_host_codec: None,
                layout: Layout::new(&[geometry(64, &[("k", 8192)], 4096)]).unwrap(),
                ranks,
                receiver,
                pending: HashMap::new(),
            },
            replies,
            parks,
        }
    }

    fn submit(&mut self, job: Job, accepted: usize, full: bool) -> Result<()> {
        let mut queues = Vec::new();
        for (rank, thread) in self.transfers.ranks.iter_mut().enumerate() {
            let (sender, receiver) = mpsc::sync_channel(1);
            if accepted & (1 << rank) != 0 {
                queues.push((rank, receiver));
            } else if full {
                sender.try_send(job.clone()).unwrap();
                queues.push((rank, receiver));
            }
            thread.sender = Some(sender);
        }
        let result = self.transfers.submit(job.clone());
        for (rank, queue) in queues {
            assert_eq!(queue.try_recv().unwrap(), job);
            assert!(
                queue.try_recv().is_err(),
                "rank {rank} accepted a duplicate job"
            );
        }
        result
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        self.parks.clear();
    }
}

fn job(window: usize, distinct_ids: bool) -> Job {
    Job {
        codec: None,
        id: JobId(if distinct_ids { window as u64 + 1 } else { 1 }),
        window: if distinct_ids { 0 } else { window as u32 },
        direction: if window == 0 {
            Direction::Out
        } else {
            Direction::In
        },
        pages: vec![],
        row: None,
        replication: Default::default(),
    }
}

fn error_code(error: &Error) -> usize {
    let text = error.to_string();
    if let Some(rank) = text.strip_prefix("copy rank ") {
        return 4 + rank.parse::<usize>().unwrap();
    }
    let rank = text
        .strip_prefix("rank ")
        .unwrap()
        .split(' ')
        .next()
        .unwrap();
    1 + rank.parse::<usize>().unwrap()
}

fn projection(
    transfers: &Transfers,
    accepted: [usize; 2],
    done: [usize; 2],
    jobs: &[Job; 2],
    replies: &[Reply],
) -> Vec<usize> {
    let mut result = Vec::new();
    for window in 0..2 {
        let key = (jobs[window].id, jobs[window].window);
        let pending = transfers.pending.get(&key);
        let finished: Vec<_> = replies
            .iter()
            .filter(|reply| (reply.id, reply.window) == key)
            .collect();
        let error = pending
            .and_then(|pending| pending.error.as_ref())
            .or_else(|| {
                finished
                    .first()
                    .and_then(|reply| reply.result.as_ref().err())
            });
        let bytes = pending
            .map(|pending| pending.bytes)
            .or_else(|| finished.first().map(|reply| reply.bytes))
            .unwrap_or(0);
        result.extend([
            accepted[window],
            done[window],
            usize::from(pending.is_some()),
            finished.len(),
            error.map(error_code).unwrap_or(0),
            bytes as usize,
        ]);
    }
    result.extend(transfers.ranks.iter().map(|rank| rank.outstanding));
    result.resize(15, 0);
    result.push(transfers.ranks.len());
    result
}

fn record(
    edges: &mut BTreeSet<Vec<Vec<usize>>>,
    before: Vec<usize>,
    action: [usize; 3],
    after: Vec<usize>,
) {
    edges.insert(vec![before, action.to_vec(), after]);
}

fn schedules(accepted: [usize; 2], ranks: usize) -> Vec<Vec<(usize, usize)>> {
    fn visit(
        accepted: [usize; 2],
        ranks: usize,
        done: [usize; 2],
        path: &mut Vec<(usize, usize)>,
        result: &mut Vec<Vec<(usize, usize)>>,
    ) {
        if done == accepted {
            result.push(path.clone());
            return;
        }
        for window in 0..2 {
            for rank in 0..ranks {
                let bit = 1 << rank;
                if accepted[window] & bit == 0 || done[window] & bit != 0 {
                    continue;
                }
                if window == 1 && accepted[0] & bit != 0 && done[0] & bit == 0 {
                    continue;
                }
                let mut next = done;
                next[window] |= bit;
                path.push((window, rank));
                visit(accepted, ranks, next, path, result);
                path.pop();
            }
        }
    }
    let mut result = Vec::new();
    visit(accepted, ranks, [0; 2], &mut Vec::new(), &mut result);
    result
}

#[test]
fn offload_transfers_match_model() {
    let mut edges = BTreeSet::new();
    let mut cases = 0;
    for ranks in 2..=3 {
        let mut fixture = Fixture::new(ranks);
        for first in 0..1 << ranks {
            for second in 0..1 << ranks {
                let masks = [first, second];
                for path in schedules(masks, ranks) {
                    for failures in 0..1 << path.len() {
                        for distinct_ids in [false, true] {
                            for full in [false, true] {
                                cases += 1;
                                let jobs = [job(0, distinct_ids), job(1, distinct_ids)];
                                let mut accepted = [0; 2];
                                let mut done = [0; 2];
                                let mut replies = Vec::new();
                                let mut bytes = [0; 2];
                                let mut errors = [0; 2];
                                assert_eq!(fixture.transfers.in_flight(), 0);
                                for window in 0..2 {
                                    let before = projection(
                                        &fixture.transfers,
                                        accepted,
                                        done,
                                        &jobs,
                                        &replies,
                                    );
                                    let result =
                                        fixture.submit(jobs[window].clone(), masks[window], full);
                                    assert_eq!(result.is_ok(), masks[window] != 0);
                                    if result.is_ok() {
                                        accepted[window] = masks[window];
                                        errors[window] = (0..ranks)
                                            .find(|rank| masks[window] & (1 << rank) == 0)
                                            .map_or(0, |rank| 1 + rank);
                                    }
                                    record(
                                        &mut edges,
                                        before,
                                        [1, window, masks[window]],
                                        projection(
                                            &fixture.transfers,
                                            accepted,
                                            done,
                                            &jobs,
                                            &replies,
                                        ),
                                    );
                                    if result.is_ok() {
                                        let before = projection(
                                            &fixture.transfers,
                                            accepted,
                                            done,
                                            &jobs,
                                            &replies,
                                        );
                                        let error = fixture
                                            .transfers
                                            .submit(jobs[window].clone())
                                            .unwrap_err();
                                        assert!(error.to_string().contains("already in flight"));
                                        record(
                                            &mut edges,
                                            before,
                                            [4, window, 0],
                                            projection(
                                                &fixture.transfers,
                                                accepted,
                                                done,
                                                &jobs,
                                                &replies,
                                            ),
                                        );
                                    }
                                }
                                for (index, &(window, rank)) in path.iter().enumerate() {
                                    let failed = failures & (1 << index) != 0;
                                    let before = projection(
                                        &fixture.transfers,
                                        accepted,
                                        done,
                                        &jobs,
                                        &replies,
                                    );
                                    let reply = RankReply {
                                        id: jobs[window].id,
                                        window: jobs[window].window,
                                        rank,
                                        result: if failed {
                                            Err(invalid(format!("copy rank {rank}")))
                                        } else {
                                            Ok(())
                                        },
                                        bytes: if failed { 0 } else { rank as u64 + 1 },
                                        active_elapsed: Duration::ZERO,
                                    };
                                    if index % 2 == 0 {
                                        fixture.replies.send(reply).unwrap();
                                        fixture.transfers.poll(&mut replies);
                                    } else {
                                        fixture.transfers.absorb(reply, &mut replies);
                                    }
                                    done[window] |= 1 << rank;
                                    if failed && errors[window] == 0 {
                                        errors[window] = 4 + rank;
                                    }
                                    if !failed {
                                        bytes[window] += rank as u64 + 1;
                                    }
                                    for w in 0..2 {
                                        let key = (jobs[w].id, jobs[w].window);
                                        let remaining =
                                            (accepted[w] & !done[w]).count_ones() as usize;
                                        assert_eq!(
                                            fixture.transfers.pending.contains_key(&key),
                                            remaining != 0,
                                            "accepted rank replies must retain pending ownership until the final reply"
                                        );
                                        if let Some(pending) = fixture.transfers.pending.get(&key) {
                                            assert_eq!(pending.remaining, remaining);
                                        }
                                        let aggregate: Vec<_> = replies
                                            .iter()
                                            .filter(|reply| (reply.id, reply.window) == key)
                                            .collect();
                                        assert_eq!(
                                            aggregate.len(),
                                            usize::from(accepted[w] != 0 && remaining == 0),
                                            "exactly one aggregate reply follows all accepted rank replies"
                                        );
                                        if let Some(reply) = aggregate.first() {
                                            assert_eq!(reply.direction, jobs[w].direction);
                                            assert_eq!(reply.bytes, bytes[w]);
                                            assert_eq!(
                                                reply
                                                    .result
                                                    .as_ref()
                                                    .err()
                                                    .map(error_code)
                                                    .unwrap_or(0),
                                                errors[w]
                                            );
                                        }
                                    }
                                    for rank in 0..ranks {
                                        assert_eq!(
                                            fixture.transfers.ranks[rank].outstanding,
                                            (0..2)
                                                .filter(
                                                    |&w| accepted[w] & !done[w] & (1 << rank) != 0
                                                )
                                                .count()
                                        );
                                    }
                                    record(
                                        &mut edges,
                                        before,
                                        [2, window, rank + 3 * usize::from(failed)],
                                        projection(
                                            &fixture.transfers,
                                            accepted,
                                            done,
                                            &jobs,
                                            &replies,
                                        ),
                                    );
                                }
                                let before =
                                    projection(&fixture.transfers, accepted, done, &jobs, &replies);
                                fixture.transfers.poll(&mut replies);
                                record(
                                    &mut edges,
                                    before,
                                    [3, 0, 0],
                                    projection(&fixture.transfers, accepted, done, &jobs, &replies),
                                );
                                assert_eq!(
                                    replies.len(),
                                    masks.iter().filter(|&&mask| mask != 0).count()
                                );
                            }
                        }
                    }
                }
            }
        }
    }
    println!(
        "offload transfer scenarios {cases}; distinct edges {}",
        edges.len()
    );
    for edge in edges {
        println!("OFFLOAD_EDGE {edge:?}");
    }
}

#[test]
fn a_failed_packed_decode_fences_the_other_two_ranks_before_release() {
    let mut f = Fixture::new(3);
    let mut work = job(1, true);
    work.codec = Some(flare_selene::codec_copy::Window::restore_pinned(0, vec![]));
    f.submit(work.clone(), 7, false).unwrap();
    let mut replies = Vec::new();
    for rank in [1, 2, 0] {
        f.transfers.absorb(
            RankReply {
                id: work.id,
                window: work.window,
                rank,
                result: if rank == 1 {
                    Err(invalid("original codec checksum mismatch"))
                } else {
                    Ok(())
                },
                bytes: 0,
                active_elapsed: Duration::ZERO,
            },
            &mut replies,
        );
        if rank != 0 {
            assert!(replies.is_empty());
            assert_eq!(f.transfers.in_flight(), 1);
        }
    }
    assert_eq!(replies.len(), 1);
    assert!(replies.pop().unwrap().result.is_err());
    assert_eq!(f.transfers.in_flight(), 0);
}

#[test]
fn single_rank_worker_panic_is_detected_by_poll_without_stranding_pending() {
    let mut fixture = Fixture::new(2);
    let (panic_tx, panic_rx) = mpsc::sync_channel::<()>(1);
    fixture.transfers.ranks[1].worker = WorkerThread::Running(std::thread::spawn(move || {
        let _ = panic_rx.recv();
        panic!("simulated rank 1 offload panic");
    }));

    let j = job(0, false);
    fixture.submit(j.clone(), 0b11, false).unwrap();
    panic_tx.send(()).unwrap();
    while !fixture.transfers.ranks[1].is_stopped() {
        std::thread::yield_now();
    }

    fixture
        .replies
        .send(RankReply {
            id: j.id,
            window: j.window,
            rank: 0,
            result: Ok(()),
            bytes: 4096,
            active_elapsed: Duration::from_micros(10),
        })
        .unwrap();

    let mut replies = Vec::new();
    fixture.transfers.poll(&mut replies);

    assert_eq!(
        fixture.transfers.in_flight(),
        0,
        "pending job stranded after single-rank panic (replies={})",
        replies.len()
    );
    assert_eq!(replies.len(), 1);
    assert!(replies[0].result.is_err());
    assert_eq!(fixture.transfers.ranks[0].outstanding, 0);
    assert_eq!(fixture.transfers.ranks[1].outstanding, 0);
}

#[test]
fn single_rank_worker_panic_fences_pending_until_healthy_sibling_replies() {
    let mut fixture = Fixture::new(2);
    let (panic_tx, panic_rx) = mpsc::sync_channel::<()>(1);
    fixture.transfers.ranks[1].worker = WorkerThread::Running(std::thread::spawn(move || {
        let _ = panic_rx.recv();
        panic!("simulated rank 1 offload panic");
    }));

    let j = job(0, false);
    fixture.submit(j.clone(), 0b11, false).unwrap();
    panic_tx.send(()).unwrap();
    while !fixture.transfers.ranks[1].is_stopped() {
        std::thread::yield_now();
    }

    // Repeated polls (and any duplicate rank-1 reply) while rank 0 is still copying
    // must keep the job in flight (preserving slab/page ownership) and must not
    // double-decrement remaining.
    let mut replies = Vec::new();
    fixture.transfers.poll(&mut replies);
    fixture
        .replies
        .send(RankReply {
            id: j.id,
            window: j.window,
            rank: 1,
            result: Ok(()),
            bytes: 0,
            active_elapsed: Duration::ZERO,
        })
        .unwrap();
    fixture.transfers.poll(&mut replies);
    assert!(replies.is_empty());
    assert_eq!(fixture.transfers.in_flight(), 1);
    assert_eq!(fixture.transfers.ranks[0].outstanding, 1);
    assert_eq!(fixture.transfers.ranks[1].outstanding, 0);

    // Once rank 0 finishes its copy, the merged failed reply is emitted.
    fixture
        .replies
        .send(RankReply {
            id: j.id,
            window: j.window,
            rank: 0,
            result: Ok(()),
            bytes: 4096,
            active_elapsed: Duration::from_micros(10),
        })
        .unwrap();
    fixture.transfers.poll(&mut replies);
    assert_eq!(fixture.transfers.in_flight(), 0);
    assert_eq!(replies.len(), 1);
    let err = replies[0].result.as_ref().unwrap_err().to_string();
    assert!(err.contains("rank 1"), "{err}");
    assert_eq!(fixture.transfers.ranks[0].outstanding, 0);
    assert_eq!(fixture.transfers.ranks[1].outstanding, 0);
}

#[test]
fn single_rank_worker_panic_does_not_stall_close_and_reports_panicked_rank() {
    let (reply_tx, receiver) = mpsc::channel();
    let geometry = geometry(64, &[("k", 8192)], 4096);
    let layout = Layout::new(&[geometry.clone(), geometry]).unwrap();

    // Rank 0 behaves like a real healthy worker: replies to jobs and stays parked
    // in `jobs.recv()`, keeping its `Sender<RankReply>` alive until `close()` drops
    // its job sender.
    let (tx0, rx0) = mpsc::sync_channel::<Job>(QUEUE_DEPTH);
    let replies0 = reply_tx.clone();
    let thread0 = std::thread::spawn(move || {
        while let Ok(job) = rx0.recv() {
            let _ = replies0.send(RankReply {
                id: job.id,
                window: job.window,
                rank: 0,
                result: Ok(()),
                bytes: 4096,
                active_elapsed: Duration::from_micros(10),
            });
        }
    });

    // Rank 1 panics after close() begins waiting on pending jobs.
    let (tx1, rx1) = mpsc::sync_channel::<Job>(QUEUE_DEPTH);
    let (panic_tx, panic_rx) = mpsc::sync_channel::<()>(1);
    let replies1 = reply_tx;
    let thread1 = std::thread::spawn(move || {
        let _keep_sender_until_panic = replies1;
        let _job = rx1.recv();
        let _ = panic_rx.recv();
        panic!("simulated rank 1 mid-close panic");
    });

    let mut transfers = Transfers {
        decode: None,
        profile: None,
        receive_profiles: Vec::new(),
        async_host_codec: None,
        layout,
        ranks: vec![
            RankThread {
                sender: Some(tx0),
                worker: WorkerThread::Running(thread0),
                outstanding: 0,
                exit_drained: None,
                reaped: false,
            },
            RankThread {
                sender: Some(tx1),
                worker: WorkerThread::Running(thread1),
                outstanding: 0,
                exit_drained: None,
                reaped: false,
            },
        ],
        receiver,
        pending: HashMap::new(),
    };

    transfers.submit(job(0, false)).unwrap();
    // Release rank 1 to panic shortly after close() enters its wait loop.
    let releaser = std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(30));
        let _ = panic_tx.send(());
    });

    let started = Instant::now();
    let error = transfers.close().unwrap_err();
    let elapsed = started.elapsed();
    releaser.join().unwrap();

    assert!(
        elapsed < Duration::from_secs(2),
        "close() stalled for {elapsed:?} instead of detecting rank 1 panic promptly"
    );
    assert_eq!(transfers.in_flight(), 0);
    assert!(
        error.to_string().contains("ranks [1] panicked"),
        "expected panicked rank 1 error, got: {error}"
    );
}

#[test]
fn single_rank_worker_panic_resolves_multiple_queued_jobs_and_rejects_resubmit() {
    let mut fixture = Fixture::new(2);
    let (panic_tx, panic_rx) = mpsc::sync_channel::<()>(1);
    fixture.transfers.ranks[1].worker = WorkerThread::Running(std::thread::spawn(move || {
        let _ = panic_rx.recv();
        panic!("simulated rank 1 multi-job panic");
    }));

    let (tx0, _rx0) = mpsc::sync_channel(QUEUE_DEPTH);
    let (tx1, _rx1) = mpsc::sync_channel(QUEUE_DEPTH);
    fixture.transfers.ranks[0].sender = Some(tx0);
    fixture.transfers.ranks[1].sender = Some(tx1);

    let j0 = job(0, true);
    let j1 = job(1, true);
    fixture.transfers.submit(j0.clone()).unwrap();
    fixture.transfers.submit(j1.clone()).unwrap();
    assert_eq!(fixture.transfers.in_flight(), 2);
    assert_eq!(fixture.transfers.ranks[1].outstanding, 2);

    panic_tx.send(()).unwrap();
    while !fixture.transfers.ranks[1].is_stopped() {
        std::thread::yield_now();
    }

    for j in [&j0, &j1] {
        fixture
            .replies
            .send(RankReply {
                id: j.id,
                window: j.window,
                rank: 0,
                result: Ok(()),
                bytes: 4096,
                active_elapsed: Duration::from_micros(5),
            })
            .unwrap();
    }

    let mut replies = Vec::new();
    fixture.transfers.poll(&mut replies);
    assert_eq!(fixture.transfers.in_flight(), 0);
    assert_eq!(replies.len(), 2);
    assert!(replies.iter().all(|r| r.result.is_err()));
    assert_eq!(fixture.transfers.ranks[0].outstanding, 0);
    assert_eq!(fixture.transfers.ranks[1].outstanding, 0);

    // Subsequent submissions must be rejected immediately once rank 1 stopped.
    let err = fixture.transfers.submit(job(0, false)).unwrap_err();
    assert!(err.to_string().contains("rank 1 has stopped"), "{err}");
}

#[test]
fn single_rank_worker_panic_with_unconfirmed_stream_drain_retains_pending_and_fails_close() {
    let (reply_tx, receiver) = mpsc::channel();
    let geometry = geometry(64, &[("k", 8192)], 4096);
    let layout = Layout::new(&[geometry.clone(), geometry]).unwrap();

    let (tx0, rx0) = mpsc::sync_channel::<Job>(QUEUE_DEPTH);
    let replies0 = reply_tx.clone();
    let thread0 = std::thread::spawn(move || {
        while let Ok(job) = rx0.recv() {
            let _ = replies0.send(RankReply {
                id: job.id,
                window: job.window,
                rank: 0,
                result: Ok(()),
                bytes: 4096,
                active_elapsed: Duration::from_micros(10),
            });
        }
    });

    let (tx1, rx1) = mpsc::sync_channel::<Job>(QUEUE_DEPTH);
    let (panic_tx, panic_rx) = mpsc::sync_channel::<()>(1);
    let replies1 = reply_tx;
    // Simulates a CUDA worker whose unwind `Drop` drain could NOT be confirmed.
    let exit_drained1 = Arc::new(AtomicBool::new(false));
    let thread1 = std::thread::spawn(move || {
        let _keep_sender_until_panic = replies1;
        let _job = rx1.recv();
        let _ = panic_rx.recv();
        panic!("simulated rank 1 panic with unconfirmed stream drain");
    });

    let mut transfers = Transfers {
        decode: None,
        profile: None,
        receive_profiles: Vec::new(),
        async_host_codec: None,
        layout,
        ranks: vec![
            RankThread {
                sender: Some(tx0),
                worker: WorkerThread::Running(thread0),
                outstanding: 0,
                exit_drained: Some(Arc::new(AtomicBool::new(false))),
                reaped: false,
            },
            RankThread {
                sender: Some(tx1),
                worker: WorkerThread::Running(thread1),
                outstanding: 0,
                exit_drained: Some(exit_drained1),
                reaped: false,
            },
        ],
        receiver,
        pending: HashMap::new(),
    };

    transfers.submit(job(0, false)).unwrap();
    panic_tx.send(()).unwrap();
    while !transfers.ranks[1].is_stopped() {
        std::thread::yield_now();
    }

    // Even after healthy rank 0 replies, `poll()` must NOT release the pending job
    // because rank 1's CUDA stream drain was unconfirmed (preventing slab/page UAF).
    let deadline = Instant::now() + Duration::from_secs(2);
    let mut replies = Vec::new();
    while transfers.ranks[0].outstanding > 0 && Instant::now() < deadline {
        transfers.poll(&mut replies);
        std::thread::yield_now();
    }
    transfers.poll(&mut replies);
    assert_eq!(transfers.ranks[0].outstanding, 0);
    assert!(
        replies.is_empty(),
        "unconfirmed stream drain must not release pending job to caller"
    );
    assert_eq!(transfers.in_flight(), 1);

    // `close()` must not stall 30s once every remaining pending job awaits only
    // stopped ranks; it shuts down healthy rank 0, joins panicked rank 1, leaves
    // the unconfirmed job pinned, and reports the panic + unconfirmed drain.
    let started = Instant::now();
    let error = transfers.close().unwrap_err();
    let elapsed = started.elapsed();
    assert!(
        elapsed < Duration::from_secs(2),
        "close() stalled for {elapsed:?} on unconfirmed-drain panic"
    );
    assert_eq!(transfers.in_flight(), 1);
    let message = error.to_string();
    assert!(message.contains("ranks [1] panicked"), "{message}");
    assert!(message.contains("unconfirmed stream drain"), "{message}");
}

#[test]
fn single_rank_worker_ok_reply_before_next_job_panic_preserves_completed_job() {
    let mut fixture = Fixture::new(2);
    let (panic_tx, panic_rx) = mpsc::sync_channel::<()>(1);
    let replies1 = fixture.replies.clone();
    let j0 = job(0, true);
    let j1 = job(1, true);
    let j0_for_rank1 = j0.clone();
    fixture.transfers.ranks[1].worker = WorkerThread::Running(std::thread::spawn(move || {
        let _ = panic_rx.recv();
        // Send a normal Ok reply for job 0 immediately before panicking on job 1.
        replies1
            .send(RankReply {
                id: j0_for_rank1.id,
                window: j0_for_rank1.window,
                rank: 1,
                result: Ok(()),
                bytes: 2048,
                active_elapsed: Duration::from_micros(7),
            })
            .unwrap();
        panic!("simulated rank 1 panic on second job");
    }));

    let (tx0, _rx0) = mpsc::sync_channel(QUEUE_DEPTH);
    let (tx1, _rx1) = mpsc::sync_channel(QUEUE_DEPTH);
    fixture.transfers.ranks[0].sender = Some(tx0);
    fixture.transfers.ranks[1].sender = Some(tx1);
    fixture.transfers.ranks[1].exit_drained = Some(Arc::new(AtomicBool::new(true)));

    fixture.transfers.submit(j0.clone()).unwrap();
    fixture.transfers.submit(j1.clone()).unwrap();
    for j in [&j0, &j1] {
        fixture
            .replies
            .send(RankReply {
                id: j.id,
                window: j.window,
                rank: 0,
                result: Ok(()),
                bytes: 2048,
                active_elapsed: Duration::from_micros(5),
            })
            .unwrap();
    }
    panic_tx.send(()).unwrap();
    while !fixture.transfers.ranks[1].is_stopped() {
        std::thread::yield_now();
    }

    let mut replies = Vec::new();
    fixture.transfers.poll(&mut replies);
    assert_eq!(fixture.transfers.in_flight(), 0);
    assert_eq!(replies.len(), 2);
    let r0 = replies.iter().find(|r| r.id == j0.id).unwrap();
    let r1 = replies.iter().find(|r| r.id == j1.id).unwrap();
    assert!(
        r0.result.is_ok(),
        "job 0 completed before rank 1 panicked and must stay Ok, got: {:?}",
        r0.result
    );
    assert_eq!(r0.bytes, 4096);
    assert!(r1.result.is_err());
}

#[test]
fn single_rank_worker_single_gpu_close_confirmed_drain_reaps_after_disconnected_and_join() {
    let (reply_tx, receiver) = mpsc::channel();
    let geometry = geometry(64, &[("k", 8192)], 4096);
    let layout = Layout::new(&[geometry]).unwrap();
    let (tx0, rx0) = mpsc::sync_channel::<Job>(QUEUE_DEPTH);
    let (panic_tx, panic_rx) = mpsc::sync_channel::<()>(1);
    let exit_drained0 = Arc::new(AtomicBool::new(false));
    let worker_drained0 = exit_drained0.clone();

    // Mirrors `RankWorker::serve`: `replies` drops during unwind BEFORE
    // `RankWorker::drop` finishes stream drain and stores `exit_drained = true`.
    let thread0 = std::thread::spawn(move || {
        struct SimulatedRankWorkerDrop(Arc<AtomicBool>);
        impl Drop for SimulatedRankWorkerDrop {
            fn drop(&mut self) {
                std::thread::sleep(Duration::from_millis(40));
                self.0.store(true, Ordering::Release);
            }
        }
        let _worker_drop = SimulatedRankWorkerDrop(worker_drained0);
        let _keep_replies = reply_tx;
        let _job = rx0.recv();
        let _ = panic_rx.recv();
        drop(_keep_replies);
        panic!("simulated single-rank panic with delayed confirmed drain");
    });

    let mut transfers = Transfers {
        decode: None,
        profile: None,
        receive_profiles: Vec::new(),
        async_host_codec: None,
        layout,
        ranks: vec![RankThread {
            sender: Some(tx0),
            worker: WorkerThread::Running(thread0),
            outstanding: 0,
            exit_drained: Some(exit_drained0),
            reaped: false,
        }],
        receiver,
        pending: HashMap::new(),
    };

    transfers.submit(job(0, false)).unwrap();
    let releaser = std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(15));
        let _ = panic_tx.send(());
    });

    let error = transfers.close().unwrap_err();
    releaser.join().unwrap();
    let message = error.to_string();
    assert!(message.contains("ranks [0] panicked"), "{message}");
    assert!(
        !message.contains("unconfirmed stream drain"),
        "confirmed-drain single-rank panic must not be misreported as unconfirmed: {message}"
    );
    assert_eq!(
        transfers.in_flight(),
        0,
        "confirmed-drain single-rank panic must clear pending after join"
    );
    assert_eq!(transfers.ranks[0].outstanding, 0);
}

#[test]
fn single_rank_worker_joined_stopped_rank_stays_visible_to_poll_and_close() {
    let mut fixture = Fixture::new(2);
    let (panic_tx, panic_rx) = mpsc::sync_channel::<()>(1);
    fixture.transfers.ranks[1].worker = WorkerThread::Running(std::thread::spawn(move || {
        let _ = panic_rx.recv();
        panic!("simulated rank 1 panic joined on timeout");
    }));

    let j = job(0, false);
    fixture.submit(j.clone(), 0b11, false).unwrap();
    panic_tx.send(()).unwrap();
    while !fixture.transfers.ranks[1].is_stopped() {
        std::thread::yield_now();
    }

    // Simulate the timeout branch joining rank 1 before a subsequent poll()/close().
    assert!(fixture.transfers.ranks[1].join_if_finished());
    assert!(fixture.transfers.ranks[1].is_stopped());
    assert!(!fixture.transfers.ranks[1].reaped);

    fixture
        .replies
        .send(RankReply {
            id: j.id,
            window: j.window,
            rank: 0,
            result: Ok(()),
            bytes: 4096,
            active_elapsed: Duration::from_micros(5),
        })
        .unwrap();

    let mut replies = Vec::new();
    fixture.transfers.poll(&mut replies);
    assert_eq!(fixture.transfers.in_flight(), 0);
    assert_eq!(replies.len(), 1);
    assert!(replies[0].result.is_err());

    // Subsequent close() still reports rank 1's recorded panic without stalling.
    fixture.parks.clear();
    let error = fixture.transfers.close().unwrap_err();
    assert!(error.to_string().contains("ranks [1] panicked"), "{error}");
}
