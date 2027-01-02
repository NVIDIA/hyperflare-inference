/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

use std::collections::VecDeque;
#[cfg(target_os = "linux")]
use std::net::Shutdown as NetShutdown;
use std::net::{TcpListener, TcpStream};
use std::sync::{Arc, Condvar, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use super::*;
use crate::execution::{
    BufferReadback, CompletionRecord, Dtype, FrameCompletion, GraphKind, OutputReadback,
    TokenVector,
};
use crate::offload::{CopyEngineGate, OffloadPriority, PeerGraphLeases};

#[derive(Clone, Debug, PartialEq, Eq)]
struct RecordedUpload {
    buffer: String,
    offset: usize,
    bytes: Vec<u8>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct SubmittedFrame {
    fence: Fence,
    graph: usize,
    blocks_following: bool,
    uploads: Vec<RecordedUpload>,
}

struct TimedBarrierState {
    arrived: usize,
    generation: u64,
    total_arrivals: usize,
    broken: bool,
}

/// Reusable blocking cross-rank barrier with a bounded 10-second timeout so any
/// COMMIT-before-local-launch regression fails cleanly instead of hanging CI.
struct TimedBarrier {
    parties: usize,
    state: Mutex<TimedBarrierState>,
    changed: Condvar,
}

impl TimedBarrier {
    fn new(parties: usize) -> Arc<Self> {
        Arc::new(Self {
            parties,
            state: Mutex::new(TimedBarrierState {
                arrived: 0,
                generation: 0,
                total_arrivals: 0,
                broken: false,
            }),
            changed: Condvar::new(),
        })
    }

    fn wait(&self) -> Result<()> {
        let mut state = self.state.lock().unwrap();
        if state.broken {
            return Err(invalid("cross-rank COMMIT barrier previously timed out"));
        }
        let generation = state.generation;
        state.arrived += 1;
        state.total_arrivals += 1;
        if state.arrived == self.parties {
            state.arrived = 0;
            state.generation += 1;
            self.changed.notify_all();
            return Ok(());
        }
        let (mut state, timeout) = self
            .changed
            .wait_timeout_while(state, Duration::from_secs(10), |s| {
                s.generation == generation && !s.broken
            })
            .unwrap();
        if state.broken {
            return Err(invalid("cross-rank COMMIT barrier previously timed out"));
        }
        if timeout.timed_out() && state.generation == generation {
            state.broken = true;
            self.changed.notify_all();
            return Err(invalid(format!(
                "cross-rank COMMIT barrier timed out after 10s (arrived={}/{})",
                state.arrived, self.parties
            )));
        }
        Ok(())
    }

    fn arrivals(&self) -> usize {
        self.state.lock().unwrap().total_arrivals
    }
}

#[derive(Default)]
struct EngineState {
    next_fence: u64,
    outstanding: usize,
    outstanding_frames: VecDeque<(Fence, usize, bool)>,
    submitted: Vec<SubmittedFrame>,
    ready_completions: VecDeque<FrameCompletion>,
    tuning_runs: Vec<usize>,
    wake_tuning_runs: Vec<usize>,
    wake_tuning_deadlines: Vec<Instant>,
    wake_tuning_barrier: Option<Arc<TimedBarrier>>,
    wake_tuning_events: Option<Arc<Mutex<Vec<String>>>>,
    wake_tuning_rank_label: &'static str,
    wake_tuning_delay_on_graph: Option<(usize, Duration)>,
    fail_tuning: Option<(usize, String)>,
    fail_wake_tuning: Option<(usize, String, bool)>,
    tuning_undrained: bool,
    poison: Option<Error>,
    fail_finish_startup: Option<String>,
    override_validate_on_call: Option<(usize, Result<Option<Fence>>)>,
    validate_calls: usize,
    parked_after_validate: bool,
    #[cfg_attr(not(unix), allow(dead_code))]
    sleep_hint: Option<Duration>,
    #[cfg_attr(not(unix), allow(dead_code))]
    hint_queries_after_validate: usize,
    fail_submit_on_call: Option<(usize, Result<Option<Fence>>)>,
    commit_barrier: Option<Arc<TimedBarrier>>,
    submit_calls: usize,
    fail_close_drained: bool,
    close_calls: usize,
    abandon_calls: usize,
    shutdown: Option<Shutdown>,
}

struct MockControl {
    state: Mutex<EngineState>,
    changed: Condvar,
}

impl MockControl {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            state: Mutex::new(EngineState {
                next_fence: 1,
                ..Default::default()
            }),
            changed: Condvar::new(),
        })
    }

    fn wait_submitted(&self, count: usize) -> Vec<SubmittedFrame> {
        let mut state = self.state.lock().unwrap();
        let deadline = Instant::now() + Duration::from_secs(10);
        while state.submitted.len() < count {
            let remaining = deadline.saturating_duration_since(Instant::now());
            assert!(
                !remaining.is_zero(),
                "timed out waiting for {count} submitted frames (have {})",
                state.submitted.len()
            );
            let (guard, _) = self.changed.wait_timeout(state, remaining).unwrap();
            state = guard;
        }
        state.submitted.clone()
    }

    #[cfg(target_os = "linux")]
    fn wait_validated(&self, count: usize) {
        let mut state = self.state.lock().unwrap();
        let deadline = Instant::now() + Duration::from_secs(10);
        while state.validate_calls < count {
            let remaining = deadline.saturating_duration_since(Instant::now());
            assert!(
                !remaining.is_zero(),
                "timed out waiting for {count} validated frames (have {})",
                state.validate_calls
            );
            let (guard, _) = self.changed.wait_timeout(state, remaining).unwrap();
            state = guard;
        }
    }

    fn wait_validated_and_parked(&self, count: usize) {
        let mut state = self.state.lock().unwrap();
        let deadline = Instant::now() + Duration::from_secs(10);
        while state.validate_calls < count || !state.parked_after_validate {
            let remaining = deadline.saturating_duration_since(Instant::now());
            assert!(
                !remaining.is_zero(),
                "timed out waiting for peer to validate {count} frames and park (validate_calls={}, parked={})",
                state.validate_calls,
                state.parked_after_validate
            );
            let (guard, _) = self.changed.wait_timeout(state, remaining).unwrap();
            state = guard;
        }
    }

    fn complete_frame(&self, completion: FrameCompletion) {
        let mut state = self.state.lock().unwrap();
        state.ready_completions.push_back(completion);
        self.changed.notify_all();
    }
}

struct MockEngine {
    manifest: ExecutionManifest,
    control: Arc<MockControl>,
}

impl MockEngine {
    fn new(manifest: ExecutionManifest, control: Arc<MockControl>) -> Self {
        Self { manifest, control }
    }
}

fn default_completion(
    manifest: &ExecutionManifest,
    fence: Fence,
    graph: usize,
    gpu_ns: u64,
) -> FrameCompletion {
    let vector = if manifest.completion_token_capacity > 1 {
        let mut tokens = vec![-1; manifest.completion_token_capacity];
        tokens[0] = 42;
        Some(TokenVector {
            emitted_count: 1,
            offered_drafts: 0,
            accepted_drafts: 0,
            verification_width: 1,
            tokens,
            ..Default::default()
        })
    } else {
        None
    };
    let record = CompletionRecord {
        generation: 1,
        submission_sequence: fence.0 as i64,
        consumed_tokens: 4,
        generated_tokens: 1,
        token_id: 42,
        status: 1,
        error_code: 0,
        reserved: 0,
        vector,
    };
    let mut timing = crate::execution::ExecutionTiming::default();
    timing.gpu_ns[0] = Some(gpu_ns);
    FrameCompletion {
        logprobs: None,
        prompt_logprobs: None,
        proposal_confidence: None,
        speculative_survival: None,
        outputs: Vec::new(),
        video_outputs: Vec::new(),
        fence,
        graph_index: graph,
        timing,
        records: vec![record; manifest.request_capacity()].into(),
    }
}

impl ParallelRankEngine for MockEngine {
    fn manifest(&self) -> &ExecutionManifest {
        &self.manifest
    }

    fn outstanding(&self) -> usize {
        self.control.state.lock().unwrap().outstanding
    }

    fn park(&self) -> bool {
        let mut state = self.control.state.lock().unwrap();
        state.parked_after_validate = true;
        self.control.changed.notify_all();
        if state.outstanding == 0 || !state.ready_completions.is_empty() {
            return false;
        }
        let _ = self
            .control
            .changed
            .wait_timeout(state, Duration::from_millis(5))
            .unwrap();
        true
    }

    fn park_sleep_hint(&self) -> Option<Duration> {
        let mut state = self.control.state.lock().unwrap();
        if state.hint_queries_after_validate < 2 {
            state.hint_queries_after_validate += 1;
            self.control.changed.notify_all();
        }
        state.sleep_hint
    }

    fn can_submit(&self, grammar: bool) -> bool {
        let state = self.control.state.lock().unwrap();
        state.shutdown.is_none()
            && state.outstanding < 2
            && !state.outstanding_frames.iter().any(|&(_, _, blocks)| blocks)
            && (!grammar || state.outstanding == 0)
    }

    fn can_submit_step(
        &self,
        graph: usize,
        requires_empty_queue: bool,
        blocks_following: bool,
    ) -> bool {
        let Some(descriptor) = self.manifest.graphs.get(graph) else {
            return false;
        };
        let (requires_empty_queue, blocks_following) =
            protocol::effective_step_barriers(descriptor, requires_empty_queue, blocks_following);
        let state = self.control.state.lock().unwrap();
        let pending_matches_predecessor = protocol::pending_matches_predecessor(
            descriptor.kind,
            state
                .outstanding_frames
                .iter()
                .map(|&(_, g, blocks)| (blocks, self.manifest.graphs[g].kind)),
        );
        let must_be_empty = protocol::step_requires_empty_queue(
            descriptor.kind,
            requires_empty_queue,
            blocks_following,
            pending_matches_predecessor,
        );
        state.shutdown.is_none()
            && state.outstanding < 2
            && !state.outstanding_frames.iter().any(|&(_, _, blocks)| blocks)
            && (!must_be_empty || state.outstanding == 0)
    }

    fn next_fence(&self) -> Result<Fence> {
        let state = self.control.state.lock().unwrap();
        Ok(Fence(state.next_fence))
    }

    fn validate_submission_step(
        &mut self,
        graph: usize,
        _uploads: &[Upload<'_>],
        requires_empty_queue: bool,
        blocks_following: bool,
    ) -> Result<Option<Fence>> {
        if graph >= self.manifest.graphs.len() {
            return Err(invalid("mock graph out of bounds"));
        }
        if let Err(err) = self.manifest.check_async_transfers() {
            self.control.state.lock().unwrap().poison = Some(err.clone());
            return Err(err);
        }
        let (requires_empty_queue, blocks_following) = protocol::effective_step_barriers(
            &self.manifest.graphs[graph],
            requires_empty_queue,
            blocks_following,
        );
        let mut state = self.control.state.lock().unwrap();
        state.validate_calls += 1;
        state.parked_after_validate = false;
        state.hint_queries_after_validate = 0;
        self.control.changed.notify_all();
        if let Some((call, result)) = &state.override_validate_on_call
            && *call == state.validate_calls
        {
            return result.clone();
        }
        let pending_matches_predecessor = protocol::pending_matches_predecessor(
            self.manifest.graphs[graph].kind,
            state
                .outstanding_frames
                .iter()
                .map(|&(_, g, blocks)| (blocks, self.manifest.graphs[g].kind)),
        );
        let must_be_empty = protocol::step_requires_empty_queue(
            self.manifest.graphs[graph].kind,
            requires_empty_queue,
            blocks_following,
            pending_matches_predecessor,
        );
        if state.outstanding >= 2
            || state.outstanding_frames.iter().any(|&(_, _, blocks)| blocks)
            || (must_be_empty && state.outstanding != 0)
        {
            return Ok(None);
        }
        Ok(Some(Fence(state.next_fence)))
    }

    fn submit_step(
        &mut self,
        graph: usize,
        uploads: &[Upload<'_>],
        requires_empty_queue: bool,
        blocks_following: bool,
    ) -> Result<Option<Fence>> {
        if graph >= self.manifest.graphs.len() {
            return Err(invalid("mock graph out of bounds"));
        }
        if let Err(err) = self.manifest.check_async_transfers() {
            self.control.state.lock().unwrap().poison = Some(err.clone());
            return Err(err);
        }
        let (requires_empty_queue, blocks_following) = protocol::effective_step_barriers(
            &self.manifest.graphs[graph],
            requires_empty_queue,
            blocks_following,
        );
        let barrier = {
            let mut state = self.control.state.lock().unwrap();
            state.submit_calls += 1;
            if let Some((call, result)) = &state.fail_submit_on_call
                && *call == state.submit_calls
            {
                return result.clone();
            }
            let pending_matches_predecessor = protocol::pending_matches_predecessor(
                self.manifest.graphs[graph].kind,
                state
                    .outstanding_frames
                    .iter()
                    .map(|&(_, g, blocks)| (blocks, self.manifest.graphs[g].kind)),
            );
            let must_be_empty = protocol::step_requires_empty_queue(
                self.manifest.graphs[graph].kind,
                requires_empty_queue,
                blocks_following,
                pending_matches_predecessor,
            );
            if state.shutdown.is_some()
                || state.outstanding >= 2
                || state.outstanding_frames.iter().any(|&(_, _, blocks)| blocks)
                || (must_be_empty && state.outstanding != 0)
            {
                return Ok(None);
            }
            state.commit_barrier.clone()
        };
        if let Some(barrier) = barrier {
            // Simulate a blocking multi-GPU collective inside cuGraphLaunch: rank 0 must
            // publish COMMIT to every peer before entering local.submit_step(), otherwise this
            // bounded cross-rank barrier returns Err within 10s so ParallelCoordinator poisons cleanly.
            barrier.wait()?;
        }
        let mut state = self.control.state.lock().unwrap();
        let fence = Fence(state.next_fence);
        state.next_fence += 1;
        state.outstanding += 1;
        state
            .outstanding_frames
            .push_back((fence, graph, blocks_following));
        state.submitted.push(SubmittedFrame {
            fence,
            graph,
            blocks_following,
            uploads: uploads
                .iter()
                .map(|upload| RecordedUpload {
                    buffer: upload.buffer.to_owned(),
                    offset: upload.offset,
                    bytes: upload.bytes.to_vec(),
                })
                .collect(),
        });
        self.control.changed.notify_all();
        Ok(Some(fence))
    }

    fn poll(&mut self) -> Result<Option<FrameCompletion>> {
        let mut state = self.control.state.lock().unwrap();
        let Some(completion) = state.ready_completions.pop_front() else {
            return Ok(None);
        };
        drop(state);
        self.manifest.check_async_transfers()?;
        let mut state = self.control.state.lock().unwrap();
        state.outstanding = state.outstanding.saturating_sub(1);
        if let Some(pos) = state
            .outstanding_frames
            .iter()
            .position(|&(fence, graph, _)| {
                fence == completion.fence && graph == completion.graph_index
            })
        {
            state.outstanding_frames.remove(pos);
        }
        self.control.changed.notify_all();
        Ok(Some(completion))
    }

    fn run_tuning_graph(&mut self, index: usize) -> Result<()> {
        self.manifest.check_async_transfers()?;
        let mut state = self.control.state.lock().unwrap();
        state.tuning_runs.push(index);
        if let Some((fail_index, message)) = &state.fail_tuning
            && *fail_index == index
        {
            return Err(invalid(message.clone()));
        }
        Ok(())
    }

    fn replay_wake_tuning_graph(&mut self, index: usize, deadline: Instant) -> Result<()> {
        if let Some(error) = self.control.state.lock().unwrap().poison.clone() {
            return Err(error);
        }
        if deadline
            .checked_duration_since(Instant::now())
            .is_none_or(|d| d.is_zero())
        {
            return Err(invalid(format!("wake tuning graph {index} deadline expired")));
        }
        if let Some(collectives) = &self.manifest.collectives {
            collectives.check_running()?;
        }
        self.manifest.check_async_transfers()?;
        let (barrier, events, rank_label, delay, failure) = {
            let mut state = self.control.state.lock().unwrap();
            state.wake_tuning_runs.push(index);
            state.wake_tuning_deadlines.push(deadline);
            (
                state.wake_tuning_barrier.clone(),
                state.wake_tuning_events.clone(),
                state.wake_tuning_rank_label,
                state.wake_tuning_delay_on_graph,
                state.fail_wake_tuning.clone(),
            )
        };
        if let Some(events) = &events {
            events
                .lock()
                .unwrap()
                .push(format!("{rank_label}:tune_enter:{index}"));
        }
        if let Some(barrier) = barrier {
            barrier.wait()?;
        }
        if let Some((delay_idx, duration)) = delay
            && delay_idx == index
        {
            thread::sleep(duration);
        }
        if let Some(collectives) = &self.manifest.collectives {
            collectives.health()?;
        }
        self.manifest.check_async_transfers()?;
        if let Some((fail_index, message, undrained)) = failure
            && fail_index == index
        {
            if undrained {
                self.control.state.lock().unwrap().tuning_undrained = true;
            }
            return Err(invalid(message));
        }
        if let Some(events) = &events {
            events
                .lock()
                .unwrap()
                .push(format!("{rank_label}:tune_exit:{index}"));
        }
        Ok(())
    }

    fn poison_error(&self) -> Option<Error> {
        self.control.state.lock().unwrap().poison.clone()
    }

    fn has_undrained_tuning(&self) -> bool {
        self.control.state.lock().unwrap().tuning_undrained
    }

    fn finish_startup(&mut self) -> Result<()> {
        let state = self.control.state.lock().unwrap();
        if let Some(message) = &state.fail_finish_startup {
            return Err(invalid(message.clone()));
        }
        Ok(())
    }

    fn close(&mut self) -> Shutdown {
        let mut state = self.control.state.lock().unwrap();
        state.close_calls += 1;
        if let Some(shutdown) = &state.shutdown {
            return shutdown.clone();
        }
        let shutdown = if state.fail_close_drained {
            Shutdown {
                drained: false,
                error: Some(invalid("mock local stream failed to drain")),
            }
        } else {
            Shutdown {
                drained: true,
                error: None,
            }
        };
        state.shutdown = Some(shutdown.clone());
        self.control.changed.notify_all();
        shutdown
    }

    fn abandon(&mut self, error: Error) -> Shutdown {
        let mut state = self.control.state.lock().unwrap();
        state.abandon_calls += 1;
        let shutdown = Shutdown {
            drained: false,
            error: Some(error),
        };
        state.shutdown = Some(shutdown.clone());
        self.control.changed.notify_all();
        shutdown
    }
}

fn pipelined_manifest() -> ExecutionManifest {
    let mut manifest = super::super::tests::manifest();
    manifest.graphs[0].kind = GraphKind::Decode;
    let mut second = manifest.graphs[0].clone();
    second.name = "decode_alt".into();
    second.handle += 0x100;
    manifest.graphs.push(second);
    manifest.validate().unwrap();
    manifest
}

fn tcp_pair() -> (RankStream, RankStream) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let client = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
    let (server, _) = listener.accept().unwrap();
    client.set_nodelay(true).unwrap();
    server.set_nodelay(true).unwrap();
    (client.into(), server.into())
}

fn handshake_raw_peer(
    channel: &mut Channel,
    manifest: &ExecutionManifest,
    rank: usize,
    world: usize,
) {
    let mut hello = Vec::new();
    number(&mut hello, rank);
    number(&mut hello, world);
    hello.extend(layout(manifest));
    channel.send(HELLO, &hello).unwrap();
    assert!(channel.receive(READY).unwrap().is_empty());
    channel.send(STARTED, &[]).unwrap();
}

fn start_coordinator_with_raw_peers(
    manifest: ExecutionManifest,
    local_control: Arc<MockControl>,
    peer_count: usize,
) -> (ParallelCoordinator<MockEngine>, Vec<Channel>) {
    let world = peer_count + 1;
    let mut root_sockets = Vec::with_capacity(peer_count);
    let mut peer_channels = Vec::with_capacity(peer_count);
    for _ in 0..peer_count {
        let (root_stream, peer_stream) = crate::execution::rank_stream::test_pair().unwrap();
        root_sockets.push(root_stream);
        peer_channels.push(Channel::new(peer_stream).unwrap());
    }
    let peer_manifest = manifest.clone();
    let handshake = thread::spawn(move || {
        for (index, channel) in peer_channels.iter_mut().enumerate() {
            let mut hello = Vec::new();
            number(&mut hello, index + 1);
            number(&mut hello, world);
            hello.extend(layout(&peer_manifest));
            channel.send(HELLO, &hello).unwrap();
        }
        for channel in &mut peer_channels {
            assert!(channel.receive(READY).unwrap().is_empty());
        }
        for channel in &mut peer_channels {
            channel.send(STARTED, &[]).unwrap();
        }
        peer_channels
    });
    let coordinator = ParallelCoordinator::new_with(manifest, root_sockets, move |m| {
        Ok(MockEngine::new(m, local_control))
    })
    .unwrap();
    let peers = handshake.join().unwrap();
    (coordinator, peers)
}

fn poll_until_some(coordinator: &mut ParallelCoordinator<MockEngine>) -> FrameCompletion {
    let deadline = Instant::now() + Duration::from_secs(10);
    while Instant::now() < deadline {
        if let Some(completion) = coordinator.poll().unwrap() {
            return completion;
        }
        thread::sleep(Duration::from_millis(2));
    }
    panic!("coordinator.poll() did not return a completion in time");
}

fn poll_until_err(coordinator: &mut ParallelCoordinator<MockEngine>) -> String {
    let deadline = Instant::now() + Duration::from_secs(10);
    while Instant::now() < deadline {
        match coordinator.poll() {
            Ok(None) => thread::sleep(Duration::from_millis(2)),
            Ok(Some(c)) => panic!("expected coordinator error, got completion {:?}", c.fence),
            Err(error) => return error.to_string(),
        }
    }
    panic!("coordinator.poll() did not return an error in time");
}

fn wait_channel_message(channel: &mut Channel) -> Result<(u8, Vec<u8>)> {
    channel.nonblocking(false)?;
    channel
        .stream
        .set_read_timeout(Some(Duration::from_secs(10)))
        .unwrap();
    let message = channel.poll();
    let _ = channel.stream.set_read_timeout(Some(TIMEOUT));
    message?.ok_or_else(|| invalid("test wait_channel_message deadline expired"))
}

fn assert_channel_closed(channel: &mut Channel) {
    channel.nonblocking(false).unwrap();
    channel
        .stream
        .set_read_timeout(Some(Duration::from_secs(2)))
        .unwrap();
    let result = channel.poll();
    let _ = channel.stream.set_read_timeout(Some(TIMEOUT));
    let err = match result {
        Ok(Some((tag, _))) => panic!("expected closed peer channel, got message tag {tag}"),
        Ok(None) => panic!("expected closed peer channel, hit read timeout"),
        Err(error) => error.to_string(),
    };
    assert!(
        err.contains("disconnected") || err.contains("control socket failed"),
        "expected EOF or socket error on closed channel, got: {err}"
    );
}

fn close_poisoned_idle_coordinator(
    coord: &mut ParallelCoordinator<MockEngine>,
    mut peer: Channel,
) -> Shutdown {
    let peer_thread = thread::spawn(move || {
        let (tag, bytes) = wait_channel_message(&mut peer).unwrap();
        assert_eq!(tag, DRAIN, "poisoned idle coordinator must drain idle peer");
        assert!(bytes.is_empty(), "DRAIN payload must be empty");
        peer.send(DRAINED, &[]).unwrap();
        assert_channel_closed(&mut peer);
    });
    let shutdown = coord.close();
    peer_thread.join().unwrap();
    shutdown
}

fn poll_until_submitted(
    coordinator: &mut ParallelCoordinator<MockEngine>,
    local: &MockControl,
    expected: usize,
) {
    let deadline = Instant::now() + Duration::from_secs(10);
    while local.state.lock().unwrap().submitted.len() < expected {
        assert!(
            Instant::now() < deadline,
            "timed out waiting for coordinator to commit {expected} frames"
        );
        assert!(coordinator.poll().unwrap().is_none());
        thread::sleep(Duration::from_millis(2));
    }
}

#[test]
fn three_rank_pipelined_execution_and_coordinated_drain_on_unix_and_tcp() {
    for use_tcp in [false, true] {
        let mut manifest = super::super::tests::tuning_manifest();
        manifest.graphs[0].kind = GraphKind::Decode;
        manifest.validate().unwrap();

        let local_ctrl = MockControl::new();
        let peer1_ctrl = MockControl::new();
        let peer2_ctrl = MockControl::new();
        // Couple rank-zero local.submit() with both live peer COMMIT handlers through a
        // blocking 3-party collective barrier on both Unix and TCP transports.
        let commit_barrier = TimedBarrier::new(3);
        for ctrl in [&local_ctrl, &peer1_ctrl, &peer2_ctrl] {
            ctrl.state.lock().unwrap().commit_barrier = Some(commit_barrier.clone());
        }

        let (root1, peer1) = if use_tcp {
            tcp_pair()
        } else {
            crate::execution::rank_stream::test_pair().unwrap()
        };
        let (root2, peer2) = if use_tcp {
            tcp_pair()
        } else {
            crate::execution::rank_stream::test_pair().unwrap()
        };

        let m1 = manifest.clone();
        let c1 = peer1_ctrl.clone();
        let t1 = thread::spawn(move || {
            serve_rank_with(
                peer1,
                1,
                3,
                PeerGraphLeases::new(None, Vec::new()),
                MockEngine::new(m1, c1),
            )
        });
        let m2 = manifest.clone();
        let c2 = peer2_ctrl.clone();
        let t2 = thread::spawn(move || {
            serve_rank_with(
                peer2,
                2,
                3,
                PeerGraphLeases::new(None, Vec::new()),
                MockEngine::new(m2, c2),
            )
        });

        let c0 = local_ctrl.clone();
        let mut coordinator =
            ParallelCoordinator::new_with(manifest.clone(), vec![root1, root2], move |m| {
                Ok(MockEngine::new(m, c0))
            })
            .unwrap();
        assert_eq!(local_ctrl.state.lock().unwrap().tuning_runs, vec![0]);
        assert_eq!(peer1_ctrl.state.lock().unwrap().tuning_runs, vec![0]);
        assert_eq!(peer2_ctrl.state.lock().unwrap().tuning_runs, vec![0]);
        assert!(coordinator.can_submit(false));
        assert_eq!(coordinator.next_fence().unwrap(), Fence(1));

        let payload1 = 77_i64.to_le_bytes();
        let uploads1 = [Upload {
            buffer: "tokens",
            offset: 0,
            bytes: &payload1,
        }];
        assert_eq!(
            coordinator.submit(0, &uploads1, false).unwrap(),
            Some(Fence(1))
        );
        // While frame 1 is uncommitted, a second frame cannot be submitted yet.
        assert!(!coordinator.can_submit(false));
        assert_eq!(coordinator.next_fence().unwrap(), Fence(2));

        // Poll until both peers send READY and coordinator commits frame 1.
        let deadline = Instant::now() + Duration::from_secs(10);
        while !coordinator.can_submit(false) {
            assert!(Instant::now() < deadline, "frame 1 never committed");
            assert!(coordinator.poll().unwrap().is_none());
            thread::sleep(Duration::from_millis(2));
        }
        assert!(!coordinator.can_submit(true));
        assert_eq!(commit_barrier.arrivals(), 3);
        let p1_sub = peer1_ctrl.wait_submitted(1);
        let p2_sub = peer2_ctrl.wait_submitted(1);
        assert_eq!(p1_sub[0].fence, Fence(1));
        assert_eq!(p1_sub[0].graph, 0);
        assert!(!p1_sub[0].blocks_following);
        assert_eq!(p1_sub[0].uploads[0].buffer, "tokens");
        assert_eq!(p1_sub[0].uploads[0].offset, 0);
        assert_eq!(p1_sub[0].uploads[0].bytes, payload1);
        assert_eq!(p2_sub[0].uploads[0].bytes, payload1);

        // Pipeline frame 2 while frame 1 is still executing on all 3 ranks.
        let payload2 = 88_i64.to_le_bytes();
        let uploads2 = [Upload {
            buffer: "tokens",
            offset: 8,
            bytes: &payload2,
        }];
        assert_eq!(
            coordinator.submit(0, &uploads2, false).unwrap(),
            Some(Fence(2))
        );
        assert!(!coordinator.can_submit(false));
        let deadline = Instant::now() + Duration::from_secs(10);
        while local_ctrl.state.lock().unwrap().submitted.len() < 2 {
            assert!(Instant::now() < deadline, "frame 2 never committed");
            assert!(coordinator.poll().unwrap().is_none());
            thread::sleep(Duration::from_millis(2));
        }
        peer1_ctrl.wait_submitted(2);
        peer2_ctrl.wait_submitted(2);
        assert_eq!(commit_barrier.arrivals(), 6);
        assert_eq!(coordinator.outstanding(), 2);

        // Complete frame 1 across all 3 ranks and verify merged timings & queued flag.
        local_ctrl.complete_frame(default_completion(&manifest, Fence(1), 0, 100));
        assert!(coordinator.poll().unwrap().is_none());
        assert_eq!(coordinator.local.outstanding(), 1);
        assert!(coordinator.park());
        assert!(local_ctrl.state.lock().unwrap().parked_after_validate,
            "rank zero must still service its second local frame");
        peer1_ctrl.complete_frame(default_completion(&manifest, Fence(1), 0, 200));
        peer2_ctrl.complete_frame(default_completion(&manifest, Fence(1), 0, 300));
        let c_frame1 = poll_until_some(&mut coordinator);
        assert_eq!(c_frame1.fence, Fence(1));
        assert!(!c_frame1.timing.queued);
        assert_eq!(c_frame1.timing.gpu_ns[0], Some(100));
        assert_eq!(c_frame1.timing.gpu_ns[1], Some(200));
        assert_eq!(c_frame1.timing.gpu_ns[2], Some(300));
        assert_eq!(coordinator.outstanding(), 1);
        assert!(coordinator.can_submit(false));

        // Complete frame 2 and verify queued=true.
        local_ctrl.complete_frame(default_completion(&manifest, Fence(2), 0, 110));
        peer1_ctrl.complete_frame(default_completion(&manifest, Fence(2), 0, 210));
        peer2_ctrl.complete_frame(default_completion(&manifest, Fence(2), 0, 310));
        let c_frame2 = poll_until_some(&mut coordinator);
        assert_eq!(c_frame2.fence, Fence(2));
        assert!(c_frame2.timing.queued);
        assert_eq!(c_frame2.timing.gpu_ns[0], Some(110));
        assert_eq!(c_frame2.timing.gpu_ns[1], Some(210));
        assert_eq!(c_frame2.timing.gpu_ns[2], Some(310));
        assert_eq!(coordinator.outstanding(), 0);

        let shutdown0 = coordinator.close();
        assert!(
            shutdown0.drained && shutdown0.error.is_none(),
            "{shutdown0:?}"
        );
        // Idempotent close returns the cached Shutdown without touching sockets.
        let shutdown0_again = coordinator.close();
        assert!(shutdown0_again.drained && shutdown0_again.error.is_none());
        assert_eq!(local_ctrl.state.lock().unwrap().close_calls, 1);
        let shutdown1 = t1.join().unwrap();
        let shutdown2 = t2.join().unwrap();
        assert!(
            shutdown1.drained && shutdown1.error.is_none(),
            "{shutdown1:?}"
        );
        assert!(
            shutdown2.drained && shutdown2.error.is_none(),
            "{shutdown2:?}"
        );
    }
}

#[test]
fn delayed_ready_preserves_the_full_graph_window_and_queued_completion() {
    let manifest = pipelined_manifest();
    let local = MockControl::new();
    let barrier = TimedBarrier::new(2);
    local.state.lock().unwrap().commit_barrier = Some(barrier.clone());
    let (mut coord, mut channels) = start_coordinator_with_raw_peers(manifest.clone(), local.clone(), 1);
    let mut peer = channels.pop().unwrap();
    let start = Instant::now();
    let clock = Arc::new(Mutex::new(start));
    coord.watchdog_state.graph_clock.set(clock.clone()).unwrap();
    assert_eq!(coord.submit(0, &[], false).unwrap(), Some(Fence(1)));
    assert_eq!(wait_channel_message(&mut peer).unwrap().0, PREPARE);
    let step = TIMEOUT - Duration::from_secs(1);
    *clock.lock().unwrap() += step;
    assert!(coord.poll().unwrap().is_none());
    let commit = thread::spawn(move || {
        peer.send(READY, &identity(Fence(1), 0)).unwrap();
        let (tag, bytes) = wait_channel_message(&mut peer).unwrap();
        assert_eq!((tag, bytes.as_slice()), (COMMIT, identity(Fence(1), 0).as_slice()));
        barrier.wait().unwrap();
        peer
    });
    poll_until_submitted(&mut coord, &local, 1);
    let mut peer = commit.join().unwrap();

    // Reports arrive just inside each stall window, including the first one after COMMIT.
    let limit = Instant::now() + Duration::from_secs(5);
    for sequence in 1..=4 {
        *clock.lock().unwrap() += step;
        peer.send(DISK_PROGRESS, &progress_packet(Fence(1), 0, sequence)).unwrap();
        while coord.pending[0].peer_results[0].progress_sequence < sequence {
            assert!(Instant::now() < limit, "missing disk progress report {sequence}");
            assert!(coord.poll().unwrap().is_none());
        }
    }
    *clock.lock().unwrap() += step;
    assert!(coord.poll().unwrap().is_none(), "the ceiling starts at COMMIT, not PREPARE");

    // Both completions are available when rank zero polls past the ceiling.
    local.complete_frame(default_completion(&manifest, Fence(1), 0, 100));
    let remote = default_completion(&manifest, Fence(1), 0, 200);
    peer.send(COMPLETE, &completion_with_outputs(&remote)).unwrap();
    *clock.lock().unwrap() = start + TIMEOUT * 6;
    let frame = coord.poll().unwrap().unwrap();
    assert_eq!(frame.fence, Fence(1));
    assert_eq!(frame.timing.wall_ns, (TIMEOUT * 6).as_nanos() as u64);
    assert!(close_released_idle_coordinator(&mut coord, peer).drained);
}

#[test]
fn commit_waits_for_all_peers_ready_and_rejects_bad_readiness_over_socket() {
    let manifest = pipelined_manifest();

    // 1. Commit must not fire until every peer sends READY.
    let local_ctrl = MockControl::new();
    let (mut coord, mut peers) =
        start_coordinator_with_raw_peers(manifest.clone(), local_ctrl.clone(), 2);
    assert_eq!(coord.submit(0, &[], false).unwrap(), Some(Fence(1)));
    for peer in &mut peers {
        assert_eq!(wait_channel_message(peer).unwrap().0, PREPARE);
    }
    peers[0].send(READY, &identity(Fence(1), 0)).unwrap();
    assert!(coord.poll().unwrap().is_none());
    assert_eq!(local_ctrl.state.lock().unwrap().submitted.len(), 0);
    for peer in &mut peers {
        peer.nonblocking(true).unwrap();
        assert!(
            peer.poll().unwrap().is_none(),
            "COMMIT sent before all peers READY"
        );
        peer.nonblocking(false).unwrap();
    }
    peers[1].send(READY, &identity(Fence(1), 0)).unwrap();
    poll_until_submitted(&mut coord, &local_ctrl, 1);
    for peer in &mut peers {
        let (tag, payload) = wait_channel_message(peer).unwrap();
        assert_eq!(tag, COMMIT);
        assert_eq!(read_identity(&payload).unwrap(), (Fence(1), 0));
    }
    // Now a late READY for an already-committed frame must fail and poison.
    peers[0].send(READY, &identity(Fence(1), 0)).unwrap();
    let err = poll_until_err(&mut coord);
    assert!(err.contains("readiness identity or state differs"), "{err}");
    assert!(!coord.can_submit(false));
    assert!(coord.next_fence().is_err());
    assert!(coord.submit(0, &[], false).is_err());
    let shutdown = coord.close();
    assert!(!shutdown.drained && shutdown.error.is_some());
    for peer in &mut peers {
        assert_channel_closed(peer);
    }

    // 2. Bad readiness cases: wrong fence, wrong graph, unexpected tag.
    for (tag, payload, expected) in [
        (
            READY,
            identity(Fence(99), 0).as_slice(),
            "unexpected rank readiness fence",
        ),
        (
            READY,
            identity(Fence(1), 1).as_slice(),
            "readiness identity or state differs",
        ),
        (DRAIN, &[], "unexpected rank message"),
    ] {
        let local_ctrl = MockControl::new();
        let (mut coord, mut peers) =
            start_coordinator_with_raw_peers(manifest.clone(), local_ctrl.clone(), 1);
        assert_eq!(coord.submit(0, &[], false).unwrap(), Some(Fence(1)));
        assert_eq!(wait_channel_message(&mut peers[0]).unwrap().0, PREPARE);
        peers[0].send(tag, payload).unwrap();
        let err = poll_until_err(&mut coord);
        assert!(err.contains(expected), "tag={tag}: {err}");
        assert_eq!(local_ctrl.state.lock().unwrap().submitted.len(), 0);
        let shutdown = coord.close();
        assert!(!shutdown.drained);
    }

    // 3. Duplicate READY from the same peer before the second peer is ready.
    let local_ctrl = MockControl::new();
    let (mut coord, mut peers) = start_coordinator_with_raw_peers(manifest, local_ctrl.clone(), 2);
    assert_eq!(coord.submit(0, &[], false).unwrap(), Some(Fence(1)));
    for peer in &mut peers {
        assert_eq!(wait_channel_message(peer).unwrap().0, PREPARE);
    }
    peers[0].send(READY, &identity(Fence(1), 0)).unwrap();
    assert!(coord.poll().unwrap().is_none());
    peers[0].send(READY, &identity(Fence(1), 0)).unwrap();
    let err = poll_until_err(&mut coord);
    assert!(err.contains("readiness identity or state differs"), "{err}");
    assert_eq!(local_ctrl.state.lock().unwrap().submitted.len(), 0);
    let shutdown = coord.close();
    assert!(!shutdown.drained);
}

#[cfg(unix)]
#[test]
fn pipelined_commit_services_the_socket_without_a_local_fence_wake() {
    for hint in [None, Some(Duration::from_millis(1))] {
        let manifest = pipelined_manifest();
        let ctrl = MockControl::new();
        ctrl.state.lock().unwrap().sleep_hint = hint;
        let (root, peer) = tcp_pair();
        let mut channel = Channel::new(root).unwrap();
        let engine = MockEngine::new(manifest.clone(), ctrl.clone());
        let worker = thread::spawn(move || {
            serve_rank_with(peer, 1, 2, PeerGraphLeases::new(None, vec![]), engine)
        });
        channel.receive(HELLO).unwrap();
        channel.send(READY, &[]).unwrap();
        channel.receive(STARTED).unwrap();
        for seq in 1..=2 {
            let fence = Fence(seq);
            wire::prepare_with_grammar_into(&mut Vec::new(), &manifest, fence, 0, false, false, 0, &[], |tag, bytes| channel.send(tag, bytes)).unwrap();
            assert_eq!(read_identity(&channel.receive(READY).unwrap()).unwrap(), (fence, 0));
            if seq == 2 {
                // Two decisions after READY distinguish skipping the first fence-only park
                // from merely observing the loop before it calls park().
                let (state, _) = ctrl.changed.wait_timeout_while(
                    ctrl.state.lock().unwrap(), Duration::from_secs(5),
                    |s| s.hint_queries_after_validate < 2,
                ).unwrap();
                assert_eq!(state.hint_queries_after_validate, 2);
                assert_eq!(state.outstanding, 1);
                assert!(!state.parked_after_validate, "socket-blind wait before COMMIT");
            }
            channel.send(COMMIT, &identity(fence, 0)).unwrap();
            ctrl.wait_submitted(seq as usize);
        }
        for seq in 1..=2 {
            ctrl.complete_frame(default_completion(&manifest, Fence(seq), 0, 200));
            channel.receive(COMPLETE).unwrap();
        }
        channel.send(DRAIN, &[]).unwrap();
        channel.receive(DRAINED).unwrap();
        channel.send(RELEASE, &[]).unwrap();
        assert!(worker.join().unwrap().drained);
    }
}

fn wait_for_offload_turn(gate: &Arc<CopyEngineGate>) {
    gate.wait_offload_waiting(1, Duration::from_secs(5));
    for _ in 0..64 {
        if gate.should_yield_to_offload() {
            break;
        }
        let _guard = gate.enter_peer_graph().unwrap();
    }
    assert!(gate.should_yield_to_offload());
}

#[test]
fn early_ready_peer_survives_a_disk_renewed_head_while_another_peer_drains_for_offload() {
    use crate::engram::{Binding, Index, Shared};

    let manifest = pipelined_manifest();
    let ranks = [MockControl::new(), MockControl::new(), MockControl::new()];
    let barrier = TimedBarrier::new(ranks.len());
    for rank in &ranks {
        rank.state.lock().unwrap().commit_barrier = Some(barrier.clone());
    }
    let (mut coord, channels) = start_coordinator_with_raw_peers(manifest.clone(), ranks[0].clone(), 2);
    let clock = Arc::new(Mutex::new(Instant::now()));
    coord.watchdog_state.graph_clock.set(clock.clone()).unwrap();
    let gate = Arc::new(CopyEngineGate::new());
    let leases = [
        PeerGraphLeases::default(),
        PeerGraphLeases::new(Some(gate.clone()), vec![true; manifest.graphs.len()]),
    ];
    let mut peers = Vec::new();
    for ((mut channel, mut leases), rank) in channels.into_iter().zip(leases).zip(&ranks[1..]) {
        let mut engine = MockEngine::new(manifest.clone(), rank.clone());
        let shared = Shared::layout_fixture(Index { tables: vec![] }, 1);
        let stats = shared.stats();
        engine.manifest.engram = Some(Binding { shared, rank: 0, events: vec![] });
        let watchdog = Arc::new(WatchdogState::for_ranks([engine.manifest()]));
        watchdog.graph_clock.set(clock.clone()).unwrap();
        let handle = thread::spawn(move || {
            serve_rank_loop(&mut engine, &mut channel, &mut leases, &watchdog, TIMEOUT, None, None)
        });
        peers.push((stats, handle));
    }

    assert_eq!(coord.submit(0, &[], false).unwrap(), Some(Fence(1)));
    poll_until_submitted(&mut coord, &ranks[0], 1);
    let offload_gate = gate.clone();
    let offload = thread::spawn(move || {
        let _guard = offload_gate.enter_offload_batch(OffloadPriority::Urgent).unwrap();
    });
    wait_for_offload_turn(&gate);
    assert_eq!(coord.submit(0, &[], false).unwrap(), Some(Fence(2)));
    ranks[2].wait_validated_and_parked(2);
    let limit = Instant::now() + Duration::from_secs(5);
    while !coord.pending[1].ready[0] {
        assert!(Instant::now() < limit, "missing READY from the ungated peer");
        assert!(coord.poll().unwrap().is_none());
    }
    // Each report confirms that the peer processed the clock tick with frame 1 in flight.
    for sequence in 1..=5 {
        *clock.lock().unwrap() += TIMEOUT / 3;
        for (stats, _) in &peers {
            stats.record_disk_progress(1);
        }
        while coord.pending[0].peer_results.iter().any(|p| p.progress_sequence < sequence) {
            assert!(Instant::now() < limit, "missing disk progress report {sequence}");
            assert!(coord.poll().unwrap().is_none());
            thread::yield_now();
        }
        assert_eq!(coord.pending[1].ready, [true, false]);
        assert!(!coord.pending[1].committed);
    }
    for fence in [Fence(1), Fence(2)] {
        poll_until_submitted(&mut coord, &ranks[0], fence.0 as usize);
        for rank in &ranks {
            rank.complete_frame(default_completion(&manifest, fence, 0, 200));
        }
        assert_eq!(poll_until_some(&mut coord).fence, fence);
    }
    offload.join().unwrap();
    assert!(coord.close().drained);
    for (_, peer) in peers {
        peer.join().unwrap().unwrap();
    }
}

#[test]
fn peer_ready_pending_drains_offload_copy_gate_before_acknowledging_frame_two() {
    for pair in [crate::execution::rank_stream::test_pair, crate::execution::rank_stream::test_tcp_pair] {
        assert_ready_withheld_for_offload(pair().unwrap());
    }
}

fn assert_ready_withheld_for_offload((root_stream, peer_stream): (RankStream, RankStream)) {
    let manifest = pipelined_manifest();

    let gate = Arc::new(CopyEngineGate::new());
    let peer_ctrl = MockControl::new();
    let mut root_chan = Channel::new(root_stream).unwrap();
    let peer_manifest = manifest.clone();
    let c = peer_ctrl.clone();
    let g = gate.clone();
    let peer_thread = thread::spawn(move || {
        serve_rank_with(
            peer_stream,
            1,
            2,
            PeerGraphLeases::new(Some(g), vec![true; peer_manifest.graphs.len()]),
            MockEngine::new(peer_manifest, c),
        )
    });
    assert_eq!(wait_channel_message(&mut root_chan).unwrap().0, HELLO);
    root_chan.send(READY, &[]).unwrap();
    assert!(root_chan.receive(STARTED).unwrap().is_empty());

    // Prepare and commit frame 1 so the peer holds an active CopyEngineGate lease.
    wire::prepare_with_grammar_into(&mut Vec::new(), &manifest, Fence(1), 0, false, false, 0, &[], |tag, bytes| {
        root_chan.send(tag, bytes)
    })
    .unwrap();
    assert_eq!(
        read_identity(&root_chan.receive(READY).unwrap()).unwrap(),
        (Fence(1), 0)
    );
    root_chan.send(COMMIT, &identity(Fence(1), 0)).unwrap();
    peer_ctrl.wait_submitted(1);

    // An offload thread now blocks in enter_offload_batch(); exhaust the peer streak so
    // CopyEngineGate::should_yield_to_offload() becomes true while frame 1 stays active.
    let offload_gate = gate.clone();
    let offload_entered = Arc::new((Mutex::new(false), Condvar::new()));
    let offload_flag = offload_entered.clone();
    let offload_thread = thread::spawn(move || {
        let _guard = offload_gate.enter_offload_batch(OffloadPriority::Urgent).unwrap();
        *offload_flag.0.lock().unwrap() = true;
        offload_flag.1.notify_all();
    });
    wait_for_offload_turn(&gate);

    // Send PREPARE for frame 2: wait until the peer has validated frame 2, passed the
    // should_drain_for_offload() check, and parked in the active loop, then verify READY
    // was held rather than emitted while frame 1 remains active.
    wire::prepare_with_grammar_into(&mut Vec::new(), &manifest, Fence(2), 0, false, false, 0, &[], |tag, bytes| {
        root_chan.send(tag, bytes)
    })
    .unwrap();
    peer_ctrl.wait_validated_and_parked(2);
    root_chan.nonblocking(true).unwrap();
    assert!(
        root_chan.poll().unwrap().is_none(),
        "peer emitted READY while offload drain was pending"
    );
    root_chan.nonblocking(false).unwrap();

    // Complete frame 1: peer releases lease, wakes offload, sends COMPLETE(1) and held READY(2).
    peer_ctrl.complete_frame(default_completion(&manifest, Fence(1), 0, 200));
    let (tag1, _) = wait_channel_message(&mut root_chan).unwrap();
    assert_eq!(tag1, COMPLETE);
    assert_eq!(
        read_identity(&root_chan.receive(READY).unwrap()).unwrap(),
        (Fence(2), 0)
    );
    offload_thread.join().unwrap();
    assert!(*offload_entered.0.lock().unwrap());

    // Finish frame 2 and drain cleanly.
    root_chan.send(COMMIT, &identity(Fence(2), 0)).unwrap();
    peer_ctrl.wait_submitted(2);
    peer_ctrl.complete_frame(default_completion(&manifest, Fence(2), 0, 200));
    assert_eq!(wait_channel_message(&mut root_chan).unwrap().0, COMPLETE);
    root_chan.send(DRAIN, &[]).unwrap();
    assert!(root_chan.receive(DRAINED).unwrap().is_empty());
    root_chan.send(RELEASE, &[]).unwrap();
    let shutdown = peer_thread.join().unwrap();
    assert!(shutdown.drained && shutdown.error.is_none(), "{shutdown:?}");
}

#[test]
fn peer_control_loop_rejects_protocol_violations() {
    let manifest = pipelined_manifest();

    // 2. COMMIT arriving while ready_pending is rejected with FAILED + abandoned shutdown.
    let gate = Arc::new(CopyEngineGate::new());
    let peer_ctrl = MockControl::new();
    let (root_stream, peer_stream) = crate::execution::rank_stream::test_pair().unwrap();
    let mut root_chan = Channel::new(root_stream).unwrap();
    let pm = manifest.clone();
    let c = peer_ctrl.clone();
    let g = gate.clone();
    let peer_thread = thread::spawn(move || {
        serve_rank_with(
            peer_stream,
            1,
            2,
            PeerGraphLeases::new(Some(g), vec![true; pm.graphs.len()]),
            MockEngine::new(pm, c),
        )
    });
    assert_eq!(wait_channel_message(&mut root_chan).unwrap().0, HELLO);
    root_chan.send(READY, &[]).unwrap();
    assert!(root_chan.receive(STARTED).unwrap().is_empty());
    wire::prepare_with_grammar_into(&mut Vec::new(), &manifest, Fence(1), 0, false, false, 0, &[], |tag, bytes| {
        root_chan.send(tag, bytes)
    })
    .unwrap();
    assert_eq!(
        read_identity(&root_chan.receive(READY).unwrap()).unwrap(),
        (Fence(1), 0)
    );
    root_chan.send(COMMIT, &identity(Fence(1), 0)).unwrap();
    peer_ctrl.wait_submitted(1);
    let og = gate.clone();
    let ot = thread::spawn(move || {
        assert!(og.enter_offload_batch(OffloadPriority::Urgent).is_err());
    });
    wait_for_offload_turn(&gate);
    wire::prepare_with_grammar_into(&mut Vec::new(), &manifest, Fence(2), 0, false, false, 0, &[], |tag, bytes| {
        root_chan.send(tag, bytes)
    })
    .unwrap();
    root_chan.send(COMMIT, &identity(Fence(2), 0)).unwrap();
    let err = root_chan.receive(READY).unwrap_err().to_string();
    assert!(err.contains("commit arrived before READY"), "{err}");
    let shutdown = peer_thread.join().unwrap();
    assert!(!shutdown.drained && shutdown.error.is_some());
    ot.join().unwrap();

    // 3. Peer loop protocol violations: bad PREPARE, COMMIT without PREPARE, mismatched COMMIT, duplicate PREPARE, unknown tag.
    for case in [
        "bad-prepare-graph",
        "commit-unprepared",
        "commit-mismatch",
        "double-prepare",
        "unknown-cmd",
    ] {
        let peer_ctrl = MockControl::new();
        let (root_stream, peer_stream) = crate::execution::rank_stream::test_pair().unwrap();
        let mut root_chan = Channel::new(root_stream).unwrap();
        let pm = manifest.clone();
        let peer_thread = thread::spawn(move || {
            serve_rank_with(
                peer_stream,
                1,
                2,
                PeerGraphLeases::new(None, Vec::new()),
                MockEngine::new(pm, peer_ctrl),
            )
        });
        assert_eq!(wait_channel_message(&mut root_chan).unwrap().0, HELLO);
        root_chan.send(READY, &[]).unwrap();
        assert!(root_chan.receive(STARTED).unwrap().is_empty());
        let expected = match case {
            "bad-prepare-graph" => {
                wire::prepare_with_grammar_into(&mut Vec::new(), &manifest, Fence(1), 99, false, false, 0, &[], |tag, bytes| {
                    root_chan.send(tag, bytes)
                })
                .unwrap();
                "mock graph out of bounds"
            }
            "commit-unprepared" => {
                root_chan.send(COMMIT, &identity(Fence(1), 0)).unwrap();
                "commit arrived without preparation"
            }
            "commit-mismatch" => {
                wire::prepare_with_grammar_into(&mut Vec::new(), &manifest, Fence(1), 0, false, false, 0, &[], |tag, bytes| {
                    root_chan.send(tag, bytes)
                })
                .unwrap();
                assert_eq!(
                    read_identity(&root_chan.receive(READY).unwrap()).unwrap(),
                    (Fence(1), 0)
                );
                root_chan.send(COMMIT, &identity(Fence(1), 1)).unwrap();
                "commit identity differs"
            }
            "double-prepare" => {
                wire::prepare_with_grammar_into(&mut Vec::new(), &manifest, Fence(1), 0, false, false, 0, &[], |tag, bytes| {
                    root_chan.send(tag, bytes)
                })
                .unwrap();
                assert_eq!(
                    read_identity(&root_chan.receive(READY).unwrap()).unwrap(),
                    (Fence(1), 0)
                );
                wire::prepare_with_grammar_into(&mut Vec::new(), &manifest, Fence(2), 0, false, false, 0, &[], |tag, bytes| {
                    root_chan.send(tag, bytes)
                })
                .unwrap();
                "already has a prepared frame"
            }
            _ => {
                root_chan.send(HELLO, &[]).unwrap();
                "unexpected rank command"
            }
        };
        let err = root_chan.receive(COMPLETE).unwrap_err().to_string();
        assert!(err.contains(expected), "{case}: {err}");
        let shutdown = peer_thread.join().unwrap();
        assert!(
            !shutdown.drained && shutdown.error.is_some(),
            "{case}: {shutdown:?}"
        );
    }
}

#[test]
fn coordinator_enforces_completion_identity_order_size_and_agreement_over_socket() {
    let manifest = pipelined_manifest();

    // 1. Peer COMPLETE before frame is committed.
    {
        let local_ctrl = MockControl::new();
        let (mut coord, mut peers) =
            start_coordinator_with_raw_peers(manifest.clone(), local_ctrl, 1);
        assert_eq!(coord.submit(0, &[], false).unwrap(), Some(Fence(1)));
        assert_eq!(wait_channel_message(&mut peers[0]).unwrap().0, PREPARE);
        let bytes = completion(&default_completion(&manifest, Fence(1), 0, 200));
        peers[0].send(COMPLETE, &bytes).unwrap();
        let err = poll_until_err(&mut coord);
        assert!(
            err.contains("completion order or identity differs"),
            "{err}"
        );
        assert!(!coord.close().drained);
    }

    // 2. Out-of-order COMPLETE(2) before COMPLETE(1) in a 2-frame pipelined window.
    {
        let local_ctrl = MockControl::new();
        let (mut coord, mut peers) =
            start_coordinator_with_raw_peers(manifest.clone(), local_ctrl.clone(), 1);
        for seq in [1u64, 2u64] {
            assert_eq!(coord.submit(0, &[], false).unwrap(), Some(Fence(seq)));
            assert_eq!(wait_channel_message(&mut peers[0]).unwrap().0, PREPARE);
            peers[0].send(READY, &identity(Fence(seq), 0)).unwrap();
            poll_until_submitted(&mut coord, &local_ctrl, seq as usize);
            assert_eq!(wait_channel_message(&mut peers[0]).unwrap().0, COMMIT);
        }
        let out_of_order = completion(&default_completion(&manifest, Fence(2), 0, 200));
        peers[0].send(COMPLETE, &out_of_order).unwrap();
        let err = poll_until_err(&mut coord);
        assert!(
            err.contains("completion order or identity differs"),
            "{err}"
        );
        assert!(!coord.close().drained);
    }

    // 3. Wrong graph index & wrong completion ABI byte length.
    for (bad_bytes, expected) in [
        (
            completion(&default_completion(&manifest, Fence(1), 1, 200)),
            "completion order or identity differs",
        ),
        (
            {
                let mut bytes = completion(&default_completion(&manifest, Fence(1), 0, 200));
                bytes.pop();
                bytes
            },
            "completion size differs from its ABI",
        ),
    ] {
        let local_ctrl = MockControl::new();
        let (mut coord, mut peers) =
            start_coordinator_with_raw_peers(manifest.clone(), local_ctrl.clone(), 1);
        assert_eq!(coord.submit(0, &[], false).unwrap(), Some(Fence(1)));
        assert_eq!(wait_channel_message(&mut peers[0]).unwrap().0, PREPARE);
        peers[0].send(READY, &identity(Fence(1), 0)).unwrap();
        poll_until_submitted(&mut coord, &local_ctrl, 1);
        assert_eq!(wait_channel_message(&mut peers[0]).unwrap().0, COMMIT);
        peers[0].send(COMPLETE, &bad_bytes).unwrap();
        let err = poll_until_err(&mut coord);
        assert!(err.contains(expected), "{err}");
        assert!(!coord.close().drained);
    }

    // 4. Non-speculative lane agreement mismatch poisons coordinator; idle close drains peer and withholds RELEASE.
    {
        let local_ctrl = MockControl::new();
        let (mut coord, mut peers) =
            start_coordinator_with_raw_peers(manifest.clone(), local_ctrl.clone(), 1);
        assert_eq!(coord.submit(0, &[], false).unwrap(), Some(Fence(1)));
        assert_eq!(wait_channel_message(&mut peers[0]).unwrap().0, PREPARE);
        peers[0].send(READY, &identity(Fence(1), 0)).unwrap();
        poll_until_submitted(&mut coord, &local_ctrl, 1);
        assert_eq!(wait_channel_message(&mut peers[0]).unwrap().0, COMMIT);
        local_ctrl.complete_frame(default_completion(&manifest, Fence(1), 0, 100));
        let mut peer_done = default_completion(&manifest, Fence(1), 0, 200);
        peer_done.records[0].consumed_tokens += 1;
        peers[0].send(COMPLETE, &completion(&peer_done)).unwrap();
        let err = poll_until_err(&mut coord);
        assert!(err.contains("rank 1:"), "{err}");
        let shutdown = close_poisoned_idle_coordinator(&mut coord, peers.remove(0));
        assert!(!shutdown.drained && shutdown.error.is_some());
        assert_eq!(local_ctrl.state.lock().unwrap().abandon_calls, 1);
    }

    // 5. Speculative graph agreement mismatch (token_id differs on active lane).
    {
        let mut spec_manifest = pipelined_manifest();
        spec_manifest.graphs[0].kind = GraphKind::Speculative;
        spec_manifest.graphs[0].token_capacity = 6;
        spec_manifest.graphs[0].packed_token_capacity = 8;
        spec_manifest.graphs[0].draft_tokens = 1;
        spec_manifest.validate().unwrap();
        assert!(spec_manifest.completion_token_capacity > 1);

        let local_ctrl = MockControl::new();
        let (mut coord, mut peers) =
            start_coordinator_with_raw_peers(spec_manifest.clone(), local_ctrl.clone(), 1);
        assert_eq!(coord.submit(0, &[], false).unwrap(), Some(Fence(1)));
        assert_eq!(wait_channel_message(&mut peers[0]).unwrap().0, PREPARE);
        peers[0].send(READY, &identity(Fence(1), 0)).unwrap();
        poll_until_submitted(&mut coord, &local_ctrl, 1);
        assert_eq!(wait_channel_message(&mut peers[0]).unwrap().0, COMMIT);
        local_ctrl.complete_frame(default_completion(&spec_manifest, Fence(1), 0, 100));
        let mut peer_done = default_completion(&spec_manifest, Fence(1), 0, 200);
        peer_done.records[0].token_id = 999;
        let vector = peer_done.records[0]
            .vector
            .as_mut()
            .expect("speculative manifest must populate bounded token vector");
        vector.tokens[0] = 999;
        peers[0].send(COMPLETE, &completion(&peer_done)).unwrap();
        let err = poll_until_err(&mut coord);
        assert!(err.contains("speculative rank completion"), "{err}");
        assert!(!close_poisoned_idle_coordinator(&mut coord, peers.remove(0)).drained);
    }

    // 6. Unexpected peer COMPLETE when no frame is pending, local completion mismatch, and peer EOF mid-frame.
    {
        let local_ctrl = MockControl::new();
        let (mut coord, mut peers) =
            start_coordinator_with_raw_peers(manifest.clone(), local_ctrl.clone(), 1);
        peers[0]
            .send(
                COMPLETE,
                &completion(&default_completion(&manifest, Fence(1), 0, 200)),
            )
            .unwrap();
        let err = poll_until_err(&mut coord);
        assert!(err.contains("unexpected rank completion"), "{err}");
        assert!(!close_poisoned_idle_coordinator(&mut coord, peers.remove(0)).drained);
    }
    {
        let local_ctrl = MockControl::new();
        let (mut coord, mut peers) =
            start_coordinator_with_raw_peers(manifest.clone(), local_ctrl.clone(), 1);
        assert_eq!(coord.submit(0, &[], false).unwrap(), Some(Fence(1)));
        assert_eq!(wait_channel_message(&mut peers[0]).unwrap().0, PREPARE);
        peers[0].send(READY, &identity(Fence(1), 0)).unwrap();
        poll_until_submitted(&mut coord, &local_ctrl, 1);
        assert_eq!(wait_channel_message(&mut peers[0]).unwrap().0, COMMIT);
        local_ctrl.complete_frame(default_completion(&manifest, Fence(99), 0, 100));
        let err = poll_until_err(&mut coord);
        assert!(
            err.contains("unexpected rank-zero completion fence"),
            "{err}"
        );
        assert!(!coord.close().drained);
    }
    {
        let local_ctrl = MockControl::new();
        let (mut coord, mut peers) =
            start_coordinator_with_raw_peers(manifest.clone(), local_ctrl.clone(), 1);
        assert_eq!(coord.submit(0, &[], false).unwrap(), Some(Fence(1)));
        assert_eq!(wait_channel_message(&mut peers[0]).unwrap().0, PREPARE);
        peers[0].send(READY, &identity(Fence(1), 0)).unwrap();
        poll_until_submitted(&mut coord, &local_ctrl, 1);
        assert_eq!(wait_channel_message(&mut peers[0]).unwrap().0, COMMIT);
        drop(peers);
        let err = poll_until_err(&mut coord);
        assert!(err.contains("disconnected"), "{err}");
        assert!(!coord.close().drained);
    }
}

#[cfg(target_os = "linux")]
#[test]
fn partial_prepare_dispatch_poisons_coordinator_and_abandons_prepared_peer() {
    let manifest = pipelined_manifest();
    let local_ctrl = MockControl::new();
    let peer1_ctrl = MockControl::new();

    let (root1, peer1) = crate::execution::rank_stream::test_pair().unwrap();
    let (root2, peer2) = crate::execution::rank_stream::test_pair().unwrap();

    let m1 = manifest.clone();
    let c1 = peer1_ctrl.clone();
    let t1 = thread::spawn(move || {
        serve_rank_with(
            peer1,
            1,
            3,
            PeerGraphLeases::new(None, Vec::new()),
            MockEngine::new(m1, c1),
        )
    });
    let m2 = manifest.clone();
    let mut peer2_chan = Channel::new(peer2).unwrap();
    let h2 = thread::spawn(move || {
        handshake_raw_peer(&mut peer2_chan, &m2, 2, 3);
        peer2_chan
    });

    let c0 = local_ctrl.clone();
    let mut coord = ParallelCoordinator::new_with(manifest, vec![root1, root2], move |m| {
        Ok(MockEngine::new(m, c0))
    })
    .unwrap();
    let peer2_chan = h2.join().unwrap();

    // Shut down peer 2's socket before dropping so root2 immediately observes EPIPE
    // on write even if another test thread concurrently forks a subprocess.
    peer2_chan.stream.shutdown(NetShutdown::Both).unwrap();
    drop(peer2_chan);
    let err = coord.submit(0, &[], false).unwrap_err().to_string();
    assert!(err.contains("control socket failed"), "{err}");
    assert!(!coord.can_submit(false));
    assert!(coord.next_fence().is_err());
    assert!(coord.poll().is_err());
    assert_eq!(local_ctrl.state.lock().unwrap().submitted.len(), 0);
    peer1_ctrl.wait_validated(1);

    let shutdown0 = coord.close();
    drop(coord);
    assert!(!shutdown0.drained && shutdown0.error.is_some());
    assert_eq!(local_ctrl.state.lock().unwrap().abandon_calls, 1);
    let shutdown1 = t1.join().unwrap();
    assert!(!shutdown1.drained && shutdown1.error.is_some());
    assert_eq!(peer1_ctrl.state.lock().unwrap().submitted.len(), 0);
    assert_eq!(peer1_ctrl.state.lock().unwrap().abandon_calls, 1);
}

#[test]
fn partial_commit_dispatch_and_local_launch_failures_poison_and_abandon() {
    let manifest = pipelined_manifest();

    // 1. Partial COMMIT dispatch: peer 1 receives COMMIT, peer 2 fails write -> local.submit() never runs.
    // Relies on Linux AF_UNIX SHUT_RD causing immediate EPIPE on remote write without peer EOF.
    #[cfg(target_os = "linux")]
    {
        let local_ctrl = MockControl::new();
        let (mut coord, mut peers) =
            start_coordinator_with_raw_peers(manifest.clone(), local_ctrl.clone(), 2);
        assert_eq!(coord.submit(0, &[], false).unwrap(), Some(Fence(1)));
        for peer in &mut peers {
            assert_eq!(wait_channel_message(peer).unwrap().0, PREPARE);
            peer.send(READY, &identity(Fence(1), 0)).unwrap();
        }
        // Shut down only peer 2's read half after it sent READY: coordinator polls READY
        // without seeing EOF on peer 2's write half, sends COMMIT to peer 1, then hits EPIPE
        // writing COMMIT to peer 2 before local.submit() can run.
        peers[1].stream.shutdown(NetShutdown::Read).unwrap();
        let err = poll_until_err(&mut coord);
        assert!(err.contains("control socket failed"), "{err}");
        assert_eq!(
            local_ctrl.state.lock().unwrap().submit_calls,
            0,
            "local.submit must not execute when peer COMMIT fails"
        );
        assert_eq!(wait_channel_message(&mut peers[0]).unwrap().0, COMMIT);
        assert!(!coord.can_submit(false));
        let shutdown = coord.close();
        assert!(!shutdown.drained && shutdown.error.is_some());
        assert_channel_closed(&mut peers[0]);
        drop(peers);
    }

    // 2. Local validate_submission drift before COMMIT sends COMMIT to zero peers.
    {
        let local_ctrl = MockControl::new();
        local_ctrl.state.lock().unwrap().override_validate_on_call = Some((2, Ok(Some(Fence(99)))));
        let (mut coord, mut peers) =
            start_coordinator_with_raw_peers(manifest.clone(), local_ctrl.clone(), 1);
        assert_eq!(coord.submit(0, &[], false).unwrap(), Some(Fence(1)));
        assert_eq!(wait_channel_message(&mut peers[0]).unwrap().0, PREPARE);
        peers[0].send(READY, &identity(Fence(1), 0)).unwrap();
        let err = poll_until_err(&mut coord);
        assert!(err.contains("reservation changed before commit"), "{err}");
        assert_eq!(local_ctrl.state.lock().unwrap().submit_calls, 0);
        assert!(!coord.close().drained);
        assert_channel_closed(&mut peers[0]);
    }

    // 3. Local submit reservation drift (Ok(None)) and launch error (Err) after COMMIT sent to live peer.
    for (submit_result, expected) in [
        (Ok(None), "submission changed after coordinated validation"),
        (Err(invalid("mock launch failed")), "mock launch failed"),
    ] {
        let local_ctrl = MockControl::new();
        local_ctrl.state.lock().unwrap().fail_submit_on_call = Some((1, submit_result));
        let peer_ctrl = MockControl::new();
        let (root_stream, peer_stream) = crate::execution::rank_stream::test_pair().unwrap();
        let pm = manifest.clone();
        let pc = peer_ctrl.clone();
        let peer_thread = thread::spawn(move || {
            serve_rank_with(
                peer_stream,
                1,
                2,
                PeerGraphLeases::new(None, Vec::new()),
                MockEngine::new(pm, pc),
            )
        });
        let lc = local_ctrl.clone();
        let mut coord = ParallelCoordinator::new_with(manifest.clone(), vec![root_stream], move |m| {
            Ok(MockEngine::new(m, lc))
        })
        .unwrap();
        assert_eq!(coord.submit(0, &[], false).unwrap(), Some(Fence(1)));
        let err = poll_until_err(&mut coord);
        assert!(err.contains(expected), "{err}");
        peer_ctrl.wait_submitted(1);
        let shutdown0 = coord.close();
        drop(coord);
        assert!(!shutdown0.drained && shutdown0.error.is_some());
        assert_eq!(local_ctrl.state.lock().unwrap().abandon_calls, 1);
        let shutdown1 = peer_thread.join().unwrap();
        assert!(!shutdown1.drained && shutdown1.error.is_some());
    }
}

#[test]
fn drain_and_release_invariants_across_normal_inflight_and_failure_shutdowns() {
    let manifest = pipelined_manifest();

    // 1. close() while a frame is in-flight polls it to completion before DRAIN/DRAINED/RELEASE.
    {
        let local_ctrl = MockControl::new();
        let peer_ctrl = MockControl::new();
        let (root_stream, peer_stream) = crate::execution::rank_stream::test_pair().unwrap();
        let pm = manifest.clone();
        let pc = peer_ctrl.clone();
        let peer_thread = thread::spawn(move || {
            serve_rank_with(
                peer_stream,
                1,
                2,
                PeerGraphLeases::new(None, Vec::new()),
                MockEngine::new(pm, pc),
            )
        });
        let lc = local_ctrl.clone();
        let mut coord = ParallelCoordinator::new_with(manifest.clone(), vec![root_stream], move |m| {
            Ok(MockEngine::new(m, lc))
        })
        .unwrap();
        assert_eq!(coord.submit(0, &[], false).unwrap(), Some(Fence(1)));
        let m_done = manifest.clone();
        let l_done = local_ctrl.clone();
        let p_done = peer_ctrl.clone();
        let finisher = thread::spawn(move || {
            l_done.wait_submitted(1);
            p_done.wait_submitted(1);
            l_done.complete_frame(default_completion(&m_done, Fence(1), 0, 100));
            p_done.complete_frame(default_completion(&m_done, Fence(1), 0, 200));
        });
        let shutdown0 = coord.close();
        finisher.join().unwrap();
        let shutdown1 = peer_thread.join().unwrap();
        assert!(
            shutdown0.drained && shutdown0.error.is_none(),
            "{shutdown0:?}"
        );
        assert!(
            shutdown1.drained && shutdown1.error.is_none(),
            "{shutdown1:?}"
        );
    }

    // 2. If local.close() reports drained=false, RELEASE is NOT sent and live peer abandons.
    {
        let local_ctrl = MockControl::new();
        local_ctrl.state.lock().unwrap().fail_close_drained = true;
        let peer_ctrl = MockControl::new();
        let (root_stream, peer_stream) = crate::execution::rank_stream::test_pair().unwrap();
        let pm = manifest.clone();
        let peer_thread = thread::spawn(move || {
            serve_rank_with(
                peer_stream,
                1,
                2,
                PeerGraphLeases::new(None, Vec::new()),
                MockEngine::new(pm, peer_ctrl),
            )
        });
        let lc = local_ctrl.clone();
        let mut coord = ParallelCoordinator::new_with(manifest.clone(), vec![root_stream], move |m| {
            Ok(MockEngine::new(m, lc))
        })
        .unwrap();
        let shutdown0 = coord.close();
        drop(coord);
        assert!(!shutdown0.drained && shutdown0.error.is_some());
        let shutdown1 = peer_thread.join().unwrap();
        assert!(!shutdown1.drained && shutdown1.error.is_some());
    }

    // 3. If peer 2 sends a bad DRAINED payload, coordinator withholds RELEASE from healthy peer 1.
    {
        let local_ctrl = MockControl::new();
        let peer1_ctrl = MockControl::new();
        let (root1, peer1) = crate::execution::rank_stream::test_pair().unwrap();
        let (root2, peer2) = crate::execution::rank_stream::test_pair().unwrap();
        let m1 = manifest.clone();
        let t1 = thread::spawn(move || {
            serve_rank_with(
                peer1,
                1,
                3,
                PeerGraphLeases::new(None, Vec::new()),
                MockEngine::new(m1, peer1_ctrl),
            )
        });
        let m2 = manifest.clone();
        let mut peer2_chan = Channel::new(peer2).unwrap();
        let t2 = thread::spawn(move || {
            handshake_raw_peer(&mut peer2_chan, &m2, 2, 3);
            assert!(peer2_chan.receive(DRAIN).unwrap().is_empty());
            peer2_chan.send(DRAINED, b"extra").unwrap();
        });
        let lc = local_ctrl.clone();
        let mut coord = ParallelCoordinator::new_with(manifest.clone(), vec![root1, root2], move |m| {
            Ok(MockEngine::new(m, lc))
        })
        .unwrap();
        let shutdown0 = coord.close();
        drop(coord);
        t2.join().unwrap();
        let shutdown1 = t1.join().unwrap();
        assert!(!shutdown0.drained);
        assert!(
            shutdown0
                .error
                .as_ref()
                .unwrap()
                .to_string()
                .contains("unexpected rank drain payload")
        );
        assert!(
            !shutdown1.drained && shutdown1.error.is_some(),
            "healthy peer must not report drained without RELEASE: {shutdown1:?}"
        );
    }

    // 4. Peer rejects DRAIN arriving while a frame is prepared or active, and rejects non-empty RELEASE.
    for case in ["drain-prepared", "drain-active", "bad-release"] {
        let peer_ctrl = MockControl::new();
        let (root_stream, peer_stream) = crate::execution::rank_stream::test_pair().unwrap();
        let mut root_chan = Channel::new(root_stream).unwrap();
        let pm = manifest.clone();
        let pc = peer_ctrl.clone();
        let peer_thread = thread::spawn(move || {
            serve_rank_with(
                peer_stream,
                1,
                2,
                PeerGraphLeases::new(None, Vec::new()),
                MockEngine::new(pm, pc),
            )
        });
        assert_eq!(wait_channel_message(&mut root_chan).unwrap().0, HELLO);
        root_chan.send(READY, &[]).unwrap();
        assert!(root_chan.receive(STARTED).unwrap().is_empty());
        match case {
            "drain-prepared" => {
                wire::prepare_with_grammar_into(&mut Vec::new(), &manifest, Fence(1), 0, false, false, 0, &[], |tag, bytes| {
                    root_chan.send(tag, bytes)
                })
                .unwrap();
                assert_eq!(
                    read_identity(&root_chan.receive(READY).unwrap()).unwrap(),
                    (Fence(1), 0)
                );
                root_chan.send(DRAIN, &[]).unwrap();
                let err = root_chan.receive(DRAINED).unwrap_err().to_string();
                assert!(
                    err.contains("drain arrived with outstanding frames"),
                    "{err}"
                );
            }
            "drain-active" => {
                wire::prepare_with_grammar_into(&mut Vec::new(), &manifest, Fence(1), 0, false, false, 0, &[], |tag, bytes| {
                    root_chan.send(tag, bytes)
                })
                .unwrap();
                assert_eq!(
                    read_identity(&root_chan.receive(READY).unwrap()).unwrap(),
                    (Fence(1), 0)
                );
                root_chan.send(COMMIT, &identity(Fence(1), 0)).unwrap();
                peer_ctrl.wait_submitted(1);
                root_chan.send(DRAIN, &[]).unwrap();
                let err = root_chan.receive(DRAINED).unwrap_err().to_string();
                assert!(
                    err.contains("drain arrived with outstanding frames"),
                    "{err}"
                );
            }
            _ => {
                root_chan.send(DRAIN, &[]).unwrap();
                assert!(root_chan.receive(DRAINED).unwrap().is_empty());
                root_chan.send(RELEASE, b"junk").unwrap();
                let err = root_chan.receive(DRAINED).unwrap_err().to_string();
                assert!(err.contains("unexpected rank release payload"), "{err}");
            }
        }
        let shutdown = peer_thread.join().unwrap();
        assert!(
            !shutdown.drained && shutdown.error.is_some(),
            "{case}: {shutdown:?}"
        );
    }

    // 5. Startup failure in local.finish_startup() drains live peer cleanly (DRAIN -> DRAINED -> RELEASE).
    {
        let local_ctrl = MockControl::new();
        local_ctrl.state.lock().unwrap().fail_finish_startup = Some("startup failed".into());
        let peer_ctrl = MockControl::new();
        let (root_stream, peer_stream) = crate::execution::rank_stream::test_pair().unwrap();
        let pm = manifest.clone();
        let peer_thread = thread::spawn(move || {
            serve_rank_with(
                peer_stream,
                1,
                2,
                PeerGraphLeases::new(None, Vec::new()),
                MockEngine::new(pm, peer_ctrl),
            )
        });
        let lc = local_ctrl.clone();
        let err = ParallelCoordinator::new_with(manifest, vec![root_stream], move |m| {
            Ok(MockEngine::new(m, lc))
        })
        .err()
        .expect("startup failure must propagate")
        .to_string();
        assert!(err.contains("startup failed"), "{err}");
        let shutdown1 = peer_thread.join().unwrap();
        assert!(
            shutdown1.drained && shutdown1.error.is_none(),
            "peer should drain cleanly on startup abort: {shutdown1:?}"
        );
    }
}

#[test]
fn startup_handshake_tuning_and_peer_failed_propagation_over_socket() {
    let manifest = pipelined_manifest();

    // 1. World size bounds (< 2 and > 16) and peer identity guard.
    {
        let lc = MockControl::new();
        let err = ParallelCoordinator::new_with(manifest.clone(), Vec::new(), move |m| {
            Ok(MockEngine::new(m, lc))
        })
        .err()
        .expect("world < 2 must fail")
        .to_string();
        assert!(err.contains("at least two ranks"), "{err}");

        let mut too_many = Vec::with_capacity(16);
        let mut peer_ends = Vec::with_capacity(16);
        for _ in 0..16 {
            let (root, peer) = crate::execution::rank_stream::test_pair().unwrap();
            too_many.push(root);
            peer_ends.push(peer);
        }
        let lc = MockControl::new();
        let err = ParallelCoordinator::new_with(manifest.clone(), too_many, move |m| {
            Ok(MockEngine::new(m, lc))
        })
        .err()
        .expect("world > 16 must fail")
        .to_string();
        assert!(err.contains("at most sixteen ranks"), "{err}");
        drop(peer_ends);

        let (_root, peer) = crate::execution::rank_stream::test_pair().unwrap();
        let shutdown = serve_rank_with(
            peer,
            0,
            2,
            PeerGraphLeases::new(None, Vec::new()),
            MockEngine::new(manifest.clone(), MockControl::new()),
        );
        assert!(
            !shutdown.drained
                && shutdown
                    .error
                    .as_ref()
                    .unwrap()
                    .to_string()
                    .contains("invalid tensor-parallel peer identity")
        );
    }

    // 2. HELLO identity mismatch is rejected before local engine construction.
    {
        let (root_stream, peer_stream) = crate::execution::rank_stream::test_pair().unwrap();
        let mut peer_chan = Channel::new(peer_stream).unwrap();
        let pm = manifest.clone();
        let peer_thread = thread::spawn(move || {
            let mut hello = Vec::new();
            number(&mut hello, 2); // Wrong rank: coordinator expects rank 1.
            number(&mut hello, 2);
            hello.extend(layout(&pm));
            peer_chan.send(HELLO, &hello).unwrap();
        });
        let err = ParallelCoordinator::<MockEngine>::new_with(manifest.clone(), vec![root_stream], |_| {
            panic!("local engine must not be built when HELLO mismatches");
        })
        .err()
        .expect("HELLO mismatch must fail")
        .to_string();
        assert!(
            err.contains("identity, protocol version, graph I/O schema, or cache ownership layout differs"),
            "{err}"
        );
        peer_thread.join().unwrap();
    }

    // 3. Peer startup tuning failure propagates error via TUNED and drains peer cleanly.
    {
        let mut tuning = super::super::tests::tuning_manifest();
        tuning.graphs[0].kind = GraphKind::Decode;
        tuning.validate().unwrap();
        let local_ctrl = MockControl::new();
        let peer_ctrl = MockControl::new();
        peer_ctrl.state.lock().unwrap().fail_tuning = Some((0, "peer tuning failed".into()));
        let (root_stream, peer_stream) = crate::execution::rank_stream::test_pair().unwrap();
        let pm = tuning.clone();
        let pc = peer_ctrl.clone();
        let peer_thread = thread::spawn(move || {
            serve_rank_with(
                peer_stream,
                1,
                2,
                PeerGraphLeases::new(None, Vec::new()),
                MockEngine::new(pm, pc),
            )
        });
        let lc = local_ctrl.clone();
        let err = ParallelCoordinator::new_with(tuning, vec![root_stream], move |m| {
            Ok(MockEngine::new(m, lc))
        })
        .err()
        .expect("peer tuning failure must propagate")
        .to_string();
        assert!(err.contains("peer tuning failed"), "{err}");
        let shutdown1 = peer_thread.join().unwrap();
        assert!(
            shutdown1.drained && shutdown1.error.is_none(),
            "peer should drain cleanly after tuning error: {shutdown1:?}"
        );
    }

    // 4. Live peer launch failure emits FAILED, poisoning coordinator and abandoning sibling peer.
    {
        let local_ctrl = MockControl::new();
        let peer1_ctrl = MockControl::new();
        peer1_ctrl.state.lock().unwrap().fail_submit_on_call =
            Some((1, Err(invalid("peer launch boom"))));
        let peer2_ctrl = MockControl::new();
        let (root1, peer1) = crate::execution::rank_stream::test_pair().unwrap();
        let (root2, peer2) = crate::execution::rank_stream::test_pair().unwrap();
        let m1 = manifest.clone();
        let c1 = peer1_ctrl.clone();
        let t1 = thread::spawn(move || {
            serve_rank_with(
                peer1,
                1,
                3,
                PeerGraphLeases::new(None, Vec::new()),
                MockEngine::new(m1, c1),
            )
        });
        let m2 = manifest.clone();
        let c2 = peer2_ctrl.clone();
        let t2 = thread::spawn(move || {
            serve_rank_with(
                peer2,
                2,
                3,
                PeerGraphLeases::new(None, Vec::new()),
                MockEngine::new(m2, c2),
            )
        });
        let lc = local_ctrl.clone();
        let mut coord = ParallelCoordinator::new_with(manifest, vec![root1, root2], move |m| {
            Ok(MockEngine::new(m, lc))
        })
        .unwrap();
        assert_eq!(coord.submit(0, &[], false).unwrap(), Some(Fence(1)));
        let err = poll_until_err(&mut coord);
        assert!(
            err.contains("tensor-parallel peer failed: peer launch boom"),
            "{err}"
        );
        assert!(!coord.can_submit(false));
        let shutdown0 = coord.close();
        drop(coord);
        assert!(!shutdown0.drained && shutdown0.error.is_some());
        assert_eq!(local_ctrl.state.lock().unwrap().abandon_calls, 1);
        let shutdown1 = t1.join().unwrap();
        let shutdown2 = t2.join().unwrap();
        assert!(!shutdown1.drained && shutdown1.error.is_some());
        assert!(!shutdown2.drained && shutdown2.error.is_some());
    }
}

#[test]
fn peer_rank_async_transfer_fault_aborts_before_sending_complete() {
    use crate::async_transfer::{ChannelState, ErrorCode, validate_channel_health};
    use crate::execution::AsyncTransferHealth;
    use std::sync::atomic::{AtomicU32, Ordering};

    let mut manifest0 = pipelined_manifest();
    manifest0.async_transfers = Some(AsyncTransferHealth::new(Arc::new(|| Ok(()))));
    let mut manifest1 = pipelined_manifest();
    let peer_fault = Arc::new(AtomicU32::new(ErrorCode::Ok as u32));
    let peer_fault_reader = peer_fault.clone();
    manifest1.async_transfers = Some(AsyncTransferHealth::new(Arc::new(move || {
        let raw = peer_fault_reader.load(Ordering::Acquire);
        let code = ErrorCode::from_u32(raw).filter(|c| c.is_fatal_transfer_fault());
        let state = if code.is_some() {
            ChannelState::Stopped
        } else {
            ChannelState::Running
        };
        validate_channel_health("experts", 1, state, code)
    })));

    let local_ctrl = MockControl::new();
    let peer_ctrl = MockControl::new();
    let (root_stream, peer_stream) = crate::execution::rank_stream::test_pair().unwrap();
    let m1 = manifest1.clone();
    let c1 = peer_ctrl.clone();
    let peer_thread = thread::spawn(move || {
        serve_rank_with(
            peer_stream,
            1,
            2,
            PeerGraphLeases::new(None, Vec::new()),
            MockEngine::new(m1, c1),
        )
    });

    let lc = local_ctrl.clone();
    let mut coord = ParallelCoordinator::new_with(
        manifest0.clone(),
        vec![root_stream],
        move |m| Ok(MockEngine::new(m, lc)),
    )
    .unwrap();

    // Submit frame 1 across both ranks while rank 1's async transfer channel is healthy,
    // and drive poll() until rank 1 sends READY and rank 0 sends COMMIT.
    assert_eq!(coord.submit(0, &[], false).unwrap(), Some(Fence(1)));
    let deadline = Instant::now() + Duration::from_secs(10);
    while !coord.can_submit(false) {
        assert!(Instant::now() < deadline, "frame 1 never committed");
        assert!(coord.poll().unwrap().is_none());
        thread::sleep(Duration::from_millis(2));
    }
    let _ = peer_ctrl.wait_submitted(1);

    // Fault rank 1's async transfer channel before its GPU frame completion is published.
    peer_fault.store(ErrorCode::IoFailure as u32, Ordering::Release);
    local_ctrl.complete_frame(default_completion(&manifest0, Fence(1), 0, 100));
    peer_ctrl.complete_frame(default_completion(&manifest1, Fence(1), 0, 100));

    // Rank 1 must fail in poll() before sending COMPLETE and send FAILED to rank 0.
    let err = poll_until_err(&mut coord);
    assert!(
        err.contains("async transfer channel") && err.contains("IoFailure"),
        "rank 0 must receive peer async transfer fault instead of COMPLETE: {err}"
    );
    let shutdown0 = coord.close();
    drop(coord);
    assert!(!shutdown0.drained && shutdown0.error.is_some());
    let shutdown1 = peer_thread.join().unwrap();
    assert!(!shutdown1.drained && shutdown1.error.is_some());
}

#[test]
fn sleep_and_wake_peers_round_trip_and_resume_steps() {
    use crate::execution::{SleepController, SleepLevel, SleepOutcome, SleepStatus, WakeOutcome};

    struct MockPeerSleep {
        log: Mutex<Vec<&'static str>>,
        status: Mutex<SleepStatus>,
    }

    impl MockPeerSleep {
        fn new() -> Self {
            Self {
                log: Mutex::new(Vec::new()),
                status: Mutex::new(SleepStatus::default()),
            }
        }
    }

    impl SleepController for MockPeerSleep {
        fn validate(&self, _level: SleepLevel) -> Result<()> {
            Ok(())
        }

        fn sleep(&self, level: SleepLevel) -> Result<SleepOutcome> {
            let mut log = self.log.lock().unwrap();
            let mut status = self.status.lock().unwrap();
            match level {
                SleepLevel::Level1 => log.push("sleep_l1"),
                SleepLevel::Level2 => log.push("sleep_l2"),
            }
            status.is_sleeping = true;
            status.level = Some(level.as_u8());
            status.reclaimed_bytes = 4 << 30;
            status.kept_mapped_bytes = 64 << 20;
            status.host_backup_bytes = if level == SleepLevel::Level1 { 2 << 30 } else { 0 };
            Ok(SleepOutcome {
                level: level.as_u8(),
                reclaimed_bytes: 4 << 30,
                kept_mapped_bytes: 64 << 20,
                host_backup_bytes: status.host_backup_bytes,
            })
        }

        fn wake(&self) -> Result<WakeOutcome> {
            self.log.lock().unwrap().push("wake");
            *self.status.lock().unwrap() = SleepStatus::default();
            Ok(WakeOutcome {
                restored_bytes: 4 << 30,
            })
        }

        fn status(&self) -> SleepStatus {
            *self.status.lock().unwrap()
        }
    }

    let mut manifest = pipelined_manifest();
    let local_ctrl = MockControl::new();
    let peer_ctrl = MockControl::new();
    let peer_sleep = Arc::new(MockPeerSleep::new());
    let peer_sleep_for_thread: Arc<dyn SleepController> = peer_sleep.clone();
    let (root_stream, peer_stream) = crate::execution::rank_stream::test_pair().unwrap();
    let commit_cap = manifest.completion_token_capacity;
    let mb_words =
        crate::grammar_delivery::mailbox_words(manifest.request_capacity(), commit_cap).unwrap();
    manifest.buffers.push(crate::execution::BufferDescriptor {
        name: "gd_mailbox".into(),
        address: 0x40_0000,
        nbytes: mb_words * 8,
        dtype: Dtype::Int64,
        shape: vec![mb_words],
        strides: vec![1],
    });
    manifest.buffers.push(crate::execution::BufferDescriptor {
        name: "gd_rmi".into(),
        address: 0x50_0000,
        nbytes: 4 * 4,
        dtype: Dtype::Int32,
        shape: vec![4],
        strides: vec![1],
    });
    manifest.buffers.push(crate::execution::BufferDescriptor {
        name: "gd_masks".into(),
        address: 0x60_0000,
        nbytes: 4 * 2 * 4,
        dtype: Dtype::Int32,
        shape: vec![4, 2],
        strides: vec![2, 1],
    });
    let gd_desc = crate::grammar_delivery::Descriptor {
        mailbox_buffer: "gd_mailbox".into(),
        row_mask_index_buffer: "gd_rmi".into(),
        masks_buffer: "gd_masks".into(),
        ready_event: "gd_ready".into(),
        max_packed_rows: 4,
        mask_words: 2,
        commit_token_capacity: commit_cap,
        readiness_interval: None,
    };
    let coord_gd = crate::grammar_delivery::Controller::new_for_test(
        gd_desc.clone(),
        manifest.request_capacity(),
        commit_cap,
    )
    .unwrap();
    let peer_gd = crate::grammar_delivery::Controller::new_peer_for_test(
        gd_desc,
        manifest.request_capacity(),
        commit_cap,
    )
    .unwrap();
    manifest.grammar_delivery = Some(crate::grammar_delivery::Binding {
        controller: coord_gd,
        rank: 0,
        event: 0x1234,
    });
    let mut pm = manifest.clone();
    pm.grammar_delivery = Some(crate::grammar_delivery::Binding {
        controller: peer_gd.clone(),
        rank: 0,
        event: 0x5678,
    });
    let pc = peer_ctrl.clone();
    let peer_thread = thread::spawn(move || {
        serve_rank_with_controllers_inner(
            peer_stream,
            1,
            2,
            PeerGraphLeases::new(None, Vec::new()),
            MockEngine::new(pm, pc),
            Some(peer_sleep_for_thread),
            None,
        )
    });
    let lc = local_ctrl.clone();
    let mut coord = ParallelCoordinator::new_with(manifest.clone(), vec![root_stream], move |m| {
        Ok(MockEngine::new(m, lc))
    })
    .unwrap();

    // Run a step before sleep.
    assert_eq!(coord.submit(0, &[], false).unwrap(), Some(Fence(1)));
    while local_ctrl.state.lock().unwrap().submitted.is_empty() {
        assert!(coord.poll().unwrap().is_none());
        thread::sleep(Duration::from_millis(1));
    }
    peer_ctrl.wait_submitted(1);
    local_ctrl.complete_frame(default_completion(&manifest, Fence(1), 0, 100));
    peer_ctrl.complete_frame(default_completion(&manifest, Fence(1), 0, 200));
    assert_eq!(poll_until_some(&mut coord).fence, Fence(1));

    // Level-1 sleep -> wake -> Level-2 sleep -> wake over the rank socket.
    coord.validate_peers_sleep(SleepLevel::Level1).unwrap();
    let slept_l1 = coord
        .sleep_peers(SleepLevel::Level1, Duration::from_secs(30))
        .unwrap();
    assert_eq!(slept_l1.level, 1);
    assert_eq!(slept_l1.reclaimed_bytes, 4 << 30);
    assert_eq!(slept_l1.kept_mapped_bytes, 64 << 20);
    assert_eq!(slept_l1.host_backup_bytes, 2 << 30);
    assert_eq!(peer_gd.device_reset_epoch(), 0);
    let woken_l1 = coord
        .wake_peers(SleepLevel::Level1, Duration::from_secs(60))
        .unwrap();
    assert_eq!(woken_l1.restored_bytes, 4 << 30);
    assert_eq!(peer_gd.device_reset_epoch(), 1);

    coord.validate_peers_sleep(SleepLevel::Level2).unwrap();
    let slept_l2 = coord
        .sleep_peers(SleepLevel::Level2, Duration::from_secs(30))
        .unwrap();
    assert_eq!(slept_l2.level, 2);
    assert_eq!(slept_l2.host_backup_bytes, 0);
    assert_eq!(peer_gd.device_reset_epoch(), 1);
    let woken_l2 = coord
        .wake_peers(SleepLevel::Level2, Duration::from_secs(60))
        .unwrap();
    assert_eq!(woken_l2.restored_bytes, 4 << 30);
    assert_eq!(peer_gd.device_reset_epoch(), 2);

    // Run another step after wake to prove the protocol stays aligned.
    assert_eq!(coord.submit(0, &[], false).unwrap(), Some(Fence(2)));
    while local_ctrl.state.lock().unwrap().submitted.len() < 2 {
        assert!(coord.poll().unwrap().is_none());
        thread::sleep(Duration::from_millis(1));
    }
    peer_ctrl.wait_submitted(2);
    local_ctrl.complete_frame(default_completion(&manifest, Fence(2), 0, 100));
    peer_ctrl.complete_frame(default_completion(&manifest, Fence(2), 0, 200));
    assert_eq!(poll_until_some(&mut coord).fence, Fence(2));

    assert_eq!(
        *peer_sleep.log.lock().unwrap(),
        vec!["sleep_l1", "wake", "sleep_l2", "wake"]
    );
    let shutdown0 = coord.close();
    drop(coord);
    assert!(shutdown0.drained && shutdown0.error.is_none());
    let shutdown1 = peer_thread.join().unwrap();
    assert!(shutdown1.drained && shutdown1.error.is_none());
}

#[test]
fn peer_sleep_recoverable_rejection_does_not_poison_coordinator() {
    use crate::error::AdmissionError;
    use crate::execution::{SleepController, SleepLevel, SleepOutcome, SleepStatus, WakeOutcome};
    use std::sync::atomic::{AtomicUsize, Ordering as AtomicOrdering};

    struct RejectingPeerSleep {
        fail_sleep_remaining: AtomicUsize,
        fail_wake_remaining: AtomicUsize,
        status: Mutex<SleepStatus>,
    }

    impl SleepController for RejectingPeerSleep {
        fn validate(&self, _level: SleepLevel) -> Result<()> {
            Ok(())
        }

        fn sleep(&self, level: SleepLevel) -> Result<SleepOutcome> {
            if self
                .fail_sleep_remaining
                .fetch_update(AtomicOrdering::AcqRel, AtomicOrdering::Acquire, |n| {
                    n.checked_sub(1)
                })
                .is_ok()
            {
                return Err(Error::Admission(AdmissionError::Capacity(
                    crate::error::Failure::new("insufficient host RAM for level-1 sleep backup"),
                )));
            }
            let mut status = self.status.lock().unwrap();
            status.is_sleeping = true;
            status.level = Some(level.as_u8());
            status.reclaimed_bytes = 2 << 30;
            Ok(SleepOutcome {
                level: level.as_u8(),
                reclaimed_bytes: 2 << 30,
                kept_mapped_bytes: 0,
                host_backup_bytes: 1 << 30,
            })
        }

        fn wake(&self) -> Result<WakeOutcome> {
            if self
                .fail_wake_remaining
                .fetch_update(AtomicOrdering::AcqRel, AtomicOrdering::Acquire, |n| {
                    n.checked_sub(1)
                })
                .is_ok()
            {
                return Err(Error::Admission(AdmissionError::Capacity(
                    crate::error::Failure::new("insufficient GPU memory to wake rank"),
                )));
            }
            *self.status.lock().unwrap() = SleepStatus::default();
            Ok(WakeOutcome {
                restored_bytes: 2 << 30,
            })
        }

        fn status(&self) -> SleepStatus {
            *self.status.lock().unwrap()
        }
    }

    let manifest = pipelined_manifest();
    let local_ctrl = MockControl::new();
    let peer_ctrl = MockControl::new();
    let peer_sleep = Arc::new(RejectingPeerSleep {
        fail_sleep_remaining: AtomicUsize::new(1),
        fail_wake_remaining: AtomicUsize::new(1),
        status: Mutex::new(SleepStatus::default()),
    });
    let peer_sleep_for_thread: Arc<dyn SleepController> = peer_sleep.clone();
    let (root_stream, peer_stream) = crate::execution::rank_stream::test_pair().unwrap();
    let pm = manifest.clone();
    let pc = peer_ctrl.clone();
    let peer_thread = thread::spawn(move || {
        serve_rank_with_controllers_inner(
            peer_stream,
            1,
            2,
            PeerGraphLeases::new(None, Vec::new()),
            MockEngine::new(pm, pc),
            Some(peer_sleep_for_thread),
            None,
        )
    });
    let lc = local_ctrl.clone();
    let mut coord = ParallelCoordinator::new_with(manifest.clone(), vec![root_stream], move |m| {
        Ok(MockEngine::new(m, lc))
    })
    .unwrap();

    // First sleep attempt fails with recoverable Capacity; coordinator must stay healthy.
    let err = coord
        .sleep_peers(SleepLevel::Level1, Duration::from_secs(30))
        .unwrap_err();
    assert!(matches!(err, Error::Admission(AdmissionError::Capacity(_))), "{err:?}");

    // Retry sleep succeeds.
    let slept = coord
        .sleep_peers(SleepLevel::Level1, Duration::from_secs(30))
        .unwrap();
    assert_eq!(slept.level, 1);

    // First wake attempt fails with recoverable Capacity; peer stays sleeping and retry succeeds.
    let err = coord
        .wake_peers(SleepLevel::Level1, Duration::from_secs(60))
        .unwrap_err();
    assert!(matches!(err, Error::Admission(AdmissionError::Capacity(_))), "{err:?}");
    let woken = coord
        .wake_peers(SleepLevel::Level1, Duration::from_secs(60))
        .unwrap();
    assert_eq!(woken.restored_bytes, 2 << 30);

    // Steps still succeed after recoverable sleep and wake rejections.
    assert_eq!(coord.submit(0, &[], false).unwrap(), Some(Fence(1)));
    while local_ctrl.state.lock().unwrap().submitted.is_empty() {
        assert!(coord.poll().unwrap().is_none());
        thread::sleep(Duration::from_millis(1));
    }
    peer_ctrl.wait_submitted(1);
    local_ctrl.complete_frame(default_completion(&manifest, Fence(1), 0, 100));
    peer_ctrl.complete_frame(default_completion(&manifest, Fence(1), 0, 200));
    assert_eq!(poll_until_some(&mut coord).fence, Fence(1));

    let shutdown0 = coord.close();
    drop(coord);
    assert!(shutdown0.drained && shutdown0.error.is_none());
    let shutdown1 = peer_thread.join().unwrap();
    assert!(shutdown1.drained && shutdown1.error.is_none());
}

#[test]
fn peer_downgrade_partial_failure_does_not_wake_peers_and_poisons_coordinator() {
    use crate::error::AdmissionError;
    use crate::execution::{SleepController, SleepLevel, SleepOutcome, SleepStatus, WakeOutcome};
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering as AtomicOrdering};

    struct DowngradePeerSleep {
        fail_l2: AtomicBool,
        wake_calls: AtomicUsize,
        status: Mutex<SleepStatus>,
    }

    impl SleepController for DowngradePeerSleep {
        fn validate(&self, _level: SleepLevel) -> Result<()> {
            Ok(())
        }

        fn sleep(&self, level: SleepLevel) -> Result<SleepOutcome> {
            if level == SleepLevel::Level2 && self.fail_l2.load(AtomicOrdering::Acquire) {
                return Err(Error::Admission(AdmissionError::Capacity(
                    crate::error::Failure::new("host OOM slicing tuning backup"),
                )));
            }
            let mut status = self.status.lock().unwrap();
            status.is_sleeping = true;
            status.level = Some(level.as_u8());
            status.reclaimed_bytes = 2 << 30;
            status.host_backup_bytes = if level == SleepLevel::Level1 { 1 << 30 } else { 0 };
            Ok(SleepOutcome {
                level: level.as_u8(),
                reclaimed_bytes: status.reclaimed_bytes,
                kept_mapped_bytes: 0,
                host_backup_bytes: status.host_backup_bytes,
            })
        }

        fn wake(&self) -> Result<WakeOutcome> {
            self.wake_calls.fetch_add(1, AtomicOrdering::AcqRel);
            *self.status.lock().unwrap() = SleepStatus::default();
            Ok(WakeOutcome {
                restored_bytes: 2 << 30,
            })
        }

        fn status(&self) -> SleepStatus {
            *self.status.lock().unwrap()
        }
    }

    let manifest = pipelined_manifest();
    let local_ctrl = MockControl::new();
    let peer1_ctrl = MockControl::new();
    let peer2_ctrl = MockControl::new();
    let sleep1 = Arc::new(DowngradePeerSleep {
        fail_l2: AtomicBool::new(true),
        wake_calls: AtomicUsize::new(0),
        status: Mutex::new(SleepStatus::default()),
    });
    let sleep2 = Arc::new(DowngradePeerSleep {
        fail_l2: AtomicBool::new(true),
        wake_calls: AtomicUsize::new(0),
        status: Mutex::new(SleepStatus::default()),
    });
    let (root1, peer1) = crate::execution::rank_stream::test_pair().unwrap();
    let (root2, peer2) = crate::execution::rank_stream::test_pair().unwrap();

    let t1 = {
        let pm = manifest.clone();
        let pc = peer1_ctrl.clone();
        let sc: Arc<dyn SleepController> = sleep1.clone();
        thread::spawn(move || {
            serve_rank_with_controllers_inner(
                peer1,
                1,
                3,
                PeerGraphLeases::new(None, Vec::new()),
                MockEngine::new(pm, pc),
                Some(sc),
                None,
            )
        })
    };
    let t2 = {
        let pm = manifest.clone();
        let pc = peer2_ctrl.clone();
        let sc: Arc<dyn SleepController> = sleep2.clone();
        thread::spawn(move || {
            serve_rank_with_controllers_inner(
                peer2,
                2,
                3,
                PeerGraphLeases::new(None, Vec::new()),
                MockEngine::new(pm, pc),
                Some(sc),
                None,
            )
        })
    };

    let lc = local_ctrl.clone();
    let mut coord = ParallelCoordinator::new_with(
        manifest.clone(),
        vec![root1, root2],
        move |m| Ok(MockEngine::new(m, lc)),
    )
    .unwrap();

    // Enter Level 1 cleanly on both peers.
    coord
        .sleep_peers(SleepLevel::Level1, Duration::from_secs(30))
        .unwrap();

    // Unanimous recoverable rejection during L1 -> L2 downgrade must neither wake peers nor poison.
    let err = coord.downgrade_peers(Duration::from_secs(30)).unwrap_err();
    assert!(
        matches!(err, Error::Admission(AdmissionError::Capacity(_))),
        "{err:?}"
    );
    assert_eq!(sleep1.wake_calls.load(AtomicOrdering::Acquire), 0);
    assert_eq!(sleep2.wake_calls.load(AtomicOrdering::Acquire), 0);
    assert_eq!(sleep1.status().level, Some(1));
    assert_eq!(sleep2.status().level, Some(1));

    // Partial downgrade (peer 1 commits L2, peer 2 fails with Capacity) must NOT call wake_peers
    // and must poison the coordinator so the cluster fails closed instead of running split.
    sleep1.fail_l2.store(false, AtomicOrdering::Release);
    let err = coord.downgrade_peers(Duration::from_secs(30)).unwrap_err();
    assert!(matches!(err, Error::Execution(_)), "{err:?}");
    assert_eq!(
        sleep1.wake_calls.load(AtomicOrdering::Acquire),
        0,
        "downgrade failure must never wake already-sleeping peers"
    );
    assert_eq!(sleep2.wake_calls.load(AtomicOrdering::Acquire), 0);
    assert!(coord.poison.is_some());
    let poisoned_err = coord
        .wake_peers(SleepLevel::Level1, Duration::from_secs(30))
        .unwrap_err();
    assert!(matches!(poisoned_err, Error::Execution(_)), "{poisoned_err:?}");

    let _ = coord.close();
    drop(coord);
    let _ = t1.join().unwrap();
    let _ = t2.join().unwrap();
}

#[test]
fn malformed_sleep_and_wake_replies_poison_coordinator() {
    for (send_op, malformed_reply) in [
        ("sleep", Vec::new()),
        ("sleep", vec![99u8]),
        ("sleep", vec![REPLY_OK, 1u8]),
        ("wake", Vec::new()),
        ("wake", vec![99u8]),
        ("wake", vec![REPLY_OK, 1u8]),
    ] {
        let manifest = pipelined_manifest();
        let local_ctrl = MockControl::new();
        let (mut coord, mut peers) = start_coordinator_with_raw_peers(manifest, local_ctrl, 1);
        let mut peer = peers.remove(0);

        let reply_bytes = malformed_reply.clone();
        let responder = thread::spawn(move || {
            let (tag, _bytes) = wait_channel_message(&mut peer).unwrap();
            let reply_tag = if send_op == "sleep" {
                assert_eq!(tag, SLEEP);
                SLEPT
            } else {
                assert_eq!(tag, WAKE);
                WOKEN
            };
            peer.send(reply_tag, &reply_bytes).unwrap();
            peer
        });

        let err = if send_op == "sleep" {
            coord
                .sleep_peers(SleepLevel::Level1, Duration::from_secs(30))
                .unwrap_err()
        } else {
            coord
                .wake_peers(SleepLevel::Level1, Duration::from_secs(30))
                .unwrap_err()
        };
        let peer = responder.join().unwrap();
        assert!(
            matches!(err, Error::Execution(_)),
            "malformed {send_op} reply {malformed_reply:?} must fail as Execution error, got {err:?}"
        );
        assert!(
            coord.poison.is_some(),
            "malformed {send_op} reply {malformed_reply:?} must poison coordinator"
        );
        let follow_up = coord.validate_peers_sleep(SleepLevel::Level1).unwrap_err();
        assert!(matches!(follow_up, Error::Execution(_)), "{follow_up:?}");
        let shutdown = close_poisoned_idle_coordinator(&mut coord, peer);
        assert!(shutdown.error.is_some());
    }
}

#[test]
fn peer_wake_partial_oom_rolls_back_woken_peers_and_poisons_on_failed_resleep() {
    use crate::error::AdmissionError;
    use crate::execution::{SleepController, SleepLevel, SleepOutcome, SleepStatus, WakeOutcome};
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering as AtomicOrdering};

    struct PartialWakePeerSleep {
        fail_wake: AtomicBool,
        fail_sleep: AtomicBool,
        sleep_calls: AtomicUsize,
        wake_calls: AtomicUsize,
        status: Mutex<SleepStatus>,
    }

    impl PartialWakePeerSleep {
        fn new() -> Self {
            Self {
                fail_wake: AtomicBool::new(false),
                fail_sleep: AtomicBool::new(false),
                sleep_calls: AtomicUsize::new(0),
                wake_calls: AtomicUsize::new(0),
                status: Mutex::new(SleepStatus::default()),
            }
        }
    }

    impl SleepController for PartialWakePeerSleep {
        fn validate(&self, _level: SleepLevel) -> Result<()> {
            Ok(())
        }

        fn sleep(&self, level: SleepLevel) -> Result<SleepOutcome> {
            self.sleep_calls.fetch_add(1, AtomicOrdering::AcqRel);
            let mut status = self.status.lock().unwrap();
            if status.is_sleeping && status.level == Some(level.as_u8()) {
                return Ok(SleepOutcome {
                    level: level.as_u8(),
                    reclaimed_bytes: status.reclaimed_bytes,
                    kept_mapped_bytes: status.kept_mapped_bytes,
                    host_backup_bytes: status.host_backup_bytes,
                });
            }
            if self.fail_sleep.load(AtomicOrdering::Acquire) {
                return Err(Error::Admission(AdmissionError::Capacity(
                    crate::error::Failure::new("host OOM re-sleeping peer"),
                )));
            }
            status.is_sleeping = true;
            status.level = Some(level.as_u8());
            status.reclaimed_bytes = 2 << 30;
            status.host_backup_bytes = if level == SleepLevel::Level1 {
                1 << 30
            } else {
                0
            };
            Ok(SleepOutcome {
                level: level.as_u8(),
                reclaimed_bytes: status.reclaimed_bytes,
                kept_mapped_bytes: 0,
                host_backup_bytes: status.host_backup_bytes,
            })
        }

        fn wake(&self) -> Result<WakeOutcome> {
            self.wake_calls.fetch_add(1, AtomicOrdering::AcqRel);
            if self.fail_wake.load(AtomicOrdering::Acquire) {
                return Err(Error::Admission(AdmissionError::Capacity(
                    crate::error::Failure::new("CUDA OOM waking peer"),
                )));
            }
            *self.status.lock().unwrap() = SleepStatus::default();
            Ok(WakeOutcome {
                restored_bytes: 2 << 30,
            })
        }

        fn status(&self) -> SleepStatus {
            *self.status.lock().unwrap()
        }
    }

    let manifest = pipelined_manifest();
    let local_ctrl = MockControl::new();
    let peer1_ctrl = MockControl::new();
    let peer2_ctrl = MockControl::new();
    let sleep1 = Arc::new(PartialWakePeerSleep::new());
    let sleep2 = Arc::new(PartialWakePeerSleep::new());
    let (root1, peer1) = crate::execution::rank_stream::test_pair().unwrap();
    let (root2, peer2) = crate::execution::rank_stream::test_pair().unwrap();

    let t1 = {
        let pm = manifest.clone();
        let pc = peer1_ctrl.clone();
        let sc: Arc<dyn SleepController> = sleep1.clone();
        thread::spawn(move || {
            serve_rank_with_controllers_inner(
                peer1,
                1,
                3,
                PeerGraphLeases::new(None, Vec::new()),
                MockEngine::new(pm, pc),
                Some(sc),
                None,
            )
        })
    };
    let t2 = {
        let pm = manifest.clone();
        let pc = peer2_ctrl.clone();
        let sc: Arc<dyn SleepController> = sleep2.clone();
        thread::spawn(move || {
            serve_rank_with_controllers_inner(
                peer2,
                2,
                3,
                PeerGraphLeases::new(None, Vec::new()),
                MockEngine::new(pm, pc),
                Some(sc),
                None,
            )
        })
    };

    let lc = local_ctrl.clone();
    let mut coord = ParallelCoordinator::new_with(
        manifest.clone(),
        vec![root1, root2],
        move |m| Ok(MockEngine::new(m, lc)),
    )
    .unwrap();

    // 1. Both peers enter Level 1.
    coord
        .sleep_peers(SleepLevel::Level1, Duration::from_secs(30))
        .unwrap();
    assert_eq!(sleep1.status().level, Some(1));
    assert_eq!(sleep2.status().level, Some(1));

    // 2. Peer 1 wakes while peer 2 hits CUDA OOM -> coordinator re-sleeps peer 1 back to Level 1
    // and returns recoverable Capacity without poisoning so wake remains retryable.
    sleep2.fail_wake.store(true, AtomicOrdering::Release);
    let err = coord
        .wake_peers(SleepLevel::Level1, Duration::from_secs(30))
        .unwrap_err();
    assert!(
        matches!(err, Error::Admission(AdmissionError::Capacity(_))),
        "{err:?}"
    );
    assert!(coord.poison.is_none());
    assert!(sleep1.status().is_sleeping);
    assert_eq!(sleep1.status().level, Some(1));
    assert!(sleep2.status().is_sleeping);
    assert_eq!(sleep2.status().level, Some(1));
    assert_eq!(sleep1.sleep_calls.load(AtomicOrdering::Acquire), 2);
    assert_eq!(sleep2.sleep_calls.load(AtomicOrdering::Acquire), 2);

    // 3. Clearing peer 2's OOM lets retry wake both peers cleanly and resume step execution.
    sleep2.fail_wake.store(false, AtomicOrdering::Release);
    let woken = coord
        .wake_peers(SleepLevel::Level1, Duration::from_secs(30))
        .unwrap();
    assert_eq!(woken.restored_bytes, 4 << 30);
    assert!(!sleep1.status().is_sleeping);
    assert!(!sleep2.status().is_sleeping);

    assert_eq!(coord.submit(0, &[], false).unwrap(), Some(Fence(1)));
    while local_ctrl.state.lock().unwrap().submitted.is_empty() {
        assert!(coord.poll().unwrap().is_none());
        thread::sleep(Duration::from_millis(1));
    }
    peer1_ctrl.wait_submitted(1);
    peer2_ctrl.wait_submitted(1);
    local_ctrl.complete_frame(default_completion(&manifest, Fence(1), 0, 100));
    peer1_ctrl.complete_frame(default_completion(&manifest, Fence(1), 0, 200));
    peer2_ctrl.complete_frame(default_completion(&manifest, Fence(1), 0, 300));
    assert_eq!(poll_until_some(&mut coord).fence, Fence(1));

    // 4. Re-enter Level 1; when peer 1 wakes, peer 2 hits CUDA OOM, and peer 1 fails rollback
    // re-sleep (host OOM), the coordinator must poison and return fatal Execution without recursing.
    coord
        .sleep_peers(SleepLevel::Level1, Duration::from_secs(30))
        .unwrap();
    sleep1.fail_sleep.store(true, AtomicOrdering::Release);
    sleep2.fail_wake.store(true, AtomicOrdering::Release);
    let fatal = coord
        .wake_peers(SleepLevel::Level1, Duration::from_secs(30))
        .unwrap_err();
    assert!(matches!(fatal, Error::Execution(_)), "{fatal:?}");
    assert!(coord.poison.is_some());

    let _ = coord.close();
    drop(coord);
    let _ = t1.join().unwrap();
    let _ = t2.join().unwrap();
}

#[test]
fn submit_step_chains_trailing_barrier_behind_prefill_with_commit_barrier_and_park_guard() {
    let mut manifest = super::super::tests::manifest();
    let mut decode = manifest.graphs[0].clone();
    decode.name = "decode".into();
    decode.kind = GraphKind::Decode;
    decode.handle += 0x200;
    manifest.graphs[0].kind = GraphKind::Prefill;
    manifest.graphs[0].batch_capacity = 1;
    let mut terminal = manifest.graphs[0].clone();
    terminal.name = "terminal_prefill".into();
    terminal.kind = GraphKind::TerminalPrefill;
    terminal.handle += 0x100;
    manifest.graphs.push(terminal);
    manifest.graphs.push(decode);
    manifest.validate().unwrap();

    let local_ctrl = MockControl::new();
    let peer1_ctrl = MockControl::new();
    let peer2_ctrl = MockControl::new();
    let commit_barrier = TimedBarrier::new(3);
    for ctrl in [&local_ctrl, &peer1_ctrl, &peer2_ctrl] {
        ctrl.state.lock().unwrap().commit_barrier = Some(commit_barrier.clone());
    }

    let (root1, peer1) = tcp_pair();
    let (root2, peer2) = tcp_pair();

    let t1 = {
        let m = manifest.clone();
        let c = peer1_ctrl.clone();
        thread::spawn(move || {
            serve_rank_with(peer1, 1, 3, PeerGraphLeases::new(None, Vec::new()), MockEngine::new(m, c))
        })
    };
    let t2 = {
        let m = manifest.clone();
        let c = peer2_ctrl.clone();
        thread::spawn(move || {
            serve_rank_with(peer2, 2, 3, PeerGraphLeases::new(None, Vec::new()), MockEngine::new(m, c))
        })
    };

    let lc = local_ctrl.clone();
    let mut coord = ParallelCoordinator::new_with(manifest.clone(), vec![root1, root2], move |m| {
        Ok(MockEngine::new(m, lc))
    })
    .unwrap();

    // 1. Submit non-barrier Prefill (graph 0); park() must service peers, not local.park().
    assert_eq!(coord.submit_step(0, &[], false, false).unwrap(), Some(Fence(1)));
    let _ = coord.park();
    assert!(
        !local_ctrl.state.lock().unwrap().parked_after_validate,
        "coordinator must not call local.park() while frame 1 awaits READY"
    );
    poll_until_submitted(&mut coord, &local_ctrl, 1);
    assert_eq!(commit_barrier.arrivals(), 3);

    // 2. Single-flag submit() on non-pipelining TerminalPrefill drains the queue instead of chaining,
    // and out-of-bounds submit_step() fails immediately even while a frame is in flight.
    assert_eq!(coord.submit(1, &[], false).unwrap(), None);
    let oob_err = coord.submit_step(99, &[], false, false).unwrap_err();
    assert!(
        oob_err.to_string().contains("graph index out of range"),
        "{oob_err}"
    );
    assert_eq!(coord.outstanding(), 1);

    // Chain TerminalPrefill (graph 1, trailing barrier) directly behind running Prefill.
    // Trailing-barrier Prefill (graph 0) also chains; Decode trailing barrier and explicit
    // requires_empty_queue=true do not.
    assert!(coord.can_submit_step(0, false, true));
    assert!(coord.can_submit_step(1, false, true));
    assert!(!coord.can_submit_step(1, true, true));
    assert!(!coord.can_submit_step(2, false, true));
    assert_eq!(coord.submit_step(1, &[], false, true).unwrap(), Some(Fence(2)));
    // Even though Fence(1) is active on local GPU and sleep_hint is None (Wfet path),
    // park() must not call local.park() while Fence(2) awaits peer READY over TCP.
    let _ = coord.park();
    assert!(
        !local_ctrl.state.lock().unwrap().parked_after_validate,
        "coordinator must not call local.park() while frame 2 awaits peer READY"
    );
    poll_until_submitted(&mut coord, &local_ctrl, 2);
    assert_eq!(commit_barrier.arrivals(), 6);
    peer1_ctrl.wait_submitted(2);
    peer2_ctrl.wait_submitted(2);

    // Trailing barrier blocks any following submission until TerminalPrefill completes.
    assert!(!coord.can_submit_step(0, false, false));
    assert_eq!(coord.submit_step(0, &[], false, false).unwrap(), None);

    // Complete Fence(1) and Fence(2) across all 3 ranks.
    local_ctrl.complete_frame(default_completion(&manifest, Fence(1), 0, 100));
    peer1_ctrl.complete_frame(default_completion(&manifest, Fence(1), 0, 120));
    peer2_ctrl.complete_frame(default_completion(&manifest, Fence(1), 0, 140));
    assert_eq!(poll_until_some(&mut coord).fence, Fence(1));

    local_ctrl.complete_frame(default_completion(&manifest, Fence(2), 1, 200));
    peer1_ctrl.complete_frame(default_completion(&manifest, Fence(2), 1, 220));
    peer2_ctrl.complete_frame(default_completion(&manifest, Fence(2), 1, 240));
    assert_eq!(poll_until_some(&mut coord).fence, Fence(2));

    // 3. Submit Decode (graph 2); TerminalPrefill (graph 1) must NOT chain behind Decode.
    assert!(coord.can_submit_step(2, false, false));
    assert_eq!(coord.submit_step(2, &[], false, false).unwrap(), Some(Fence(3)));
    poll_until_submitted(&mut coord, &local_ctrl, 3);
    assert_eq!(commit_barrier.arrivals(), 9);
    assert!(!coord.can_submit_step(1, false, true));
    assert_eq!(coord.submit_step(1, &[], false, true).unwrap(), None);
    local_ctrl.complete_frame(default_completion(&manifest, Fence(3), 2, 150));
    peer1_ctrl.complete_frame(default_completion(&manifest, Fence(3), 2, 160));
    peer2_ctrl.complete_frame(default_completion(&manifest, Fence(3), 2, 170));
    assert_eq!(poll_until_some(&mut coord).fence, Fence(3));
    assert!(coord.can_submit_step(1, false, true));

    let s0 = coord.close();
    assert!(s0.drained && s0.error.is_none(), "{s0:?}");
    let s1 = t1.join().unwrap();
    let s2 = t2.join().unwrap();
    assert!(s1.drained && s1.error.is_none(), "{s1:?}");
    assert!(s2.drained && s2.error.is_none(), "{s2:?}");
}

fn readback_manifest() -> ExecutionManifest {
    let mut manifest = pipelined_manifest();
    manifest.buffers.push(crate::execution::BufferDescriptor {
        name: "rgb".into(),
        address: 0x10_0000,
        nbytes: 4 * 2 * 2 * 3,
        dtype: Dtype::Uint8,
        shape: vec![4, 2, 2, 3],
        strides: vec![2 * 2 * 3, 2 * 3, 3, 1],
    });
    manifest.buffers.push(crate::execution::BufferDescriptor {
        name: "sidecar".into(),
        address: 0x20_0000,
        nbytes: 4 * 2 * 4,
        dtype: Dtype::Float32,
        shape: vec![4, 2],
        strides: vec![2, 1],
    });
    let mut decode = manifest.graphs[0].clone();
    decode.name = "diffusion_decode".into();
    decode.kind = GraphKind::DiffusionDecode;
    decode.handle += 0x200;
    decode.output_bindings = vec![
        OutputReadback {
            buffer_name: "rgb".into(),
            rank_zero_only: false,
        },
        OutputReadback {
            buffer_name: "sidecar".into(),
            rank_zero_only: true,
        },
    ];
    manifest.graphs.push(decode);
    manifest.validate().unwrap();
    manifest
}

fn drive_raw_peer_frame(
    coord: &mut ParallelCoordinator<MockEngine>,
    peer: &mut Channel,
    local: &MockControl,
    graph: usize,
) {
    assert_eq!(coord.submit(graph, &[], false).unwrap(), Some(Fence(1)));
    assert_eq!(wait_channel_message(peer).unwrap().0, PREPARE);
    peer.send(READY, &identity(Fence(1), graph)).unwrap();
    poll_until_submitted(coord, local, 1);
    assert_eq!(wait_channel_message(peer).unwrap().0, COMMIT);
}

fn close_released_idle_coordinator(
    coord: &mut ParallelCoordinator<MockEngine>,
    mut peer: Channel,
) -> Shutdown {
    let peer_thread = thread::spawn(move || {
        let (tag, bytes) = wait_channel_message(&mut peer).unwrap();
        assert_eq!(tag, DRAIN);
        assert!(bytes.is_empty());
        peer.send(DRAINED, &[]).unwrap();
        let (tag, bytes) = wait_channel_message(&mut peer).unwrap();
        assert_eq!(tag, RELEASE, "a drained coordinator releases its peer");
        assert!(bytes.is_empty());
        assert_channel_closed(&mut peer);
    });
    let shutdown = coord.close();
    peer_thread.join().unwrap();
    shutdown
}

/// Completion packet as a peer sends it: records, then any all-rank output copies.
fn completion_with_outputs(value: &FrameCompletion) -> Vec<u8> {
    let mut packet = completion(value);
    append_output_digests(&mut packet, &value.outputs);
    packet
}

#[test]
fn completion_packet_carries_all_rank_outputs_only_when_present() -> Result<()> {
    let manifest = readback_manifest();
    let decode = manifest.graphs.len() - 1;
    let image = (0..48u8)
        .map(|value| value.wrapping_mul(3))
        .collect::<Vec<_>>();
    let plain = default_completion(&manifest, Fence(7), 0, 100);
    assert_eq!(completion_with_outputs(&plain), completion(&plain));

    let mut done = default_completion(&manifest, Fence(7), decode, 100);
    done.outputs.push(BufferReadback {
        buffer_name: "rgb".into(),
        dtype: Dtype::Uint8,
        shape: vec![4, 2, 2, 3],
        bytes: image.clone(),
    });
    let outputs_of = |packet: &[u8], graph: usize| -> Result<Vec<protocol::OutputDigest>> {
        let mut reader = Reader(packet);
        reader.number()?;
        reader.number()?;
        timing(&mut reader)?;
        proposal_confidence(
            &mut reader,
            manifest.request_capacity(),
            manifest.completion_token_capacity,
        )?;
        speculative_survival(
            &mut reader,
            manifest.request_capacity(),
            manifest.completion_token_capacity,
        )?;
        reader.bytes(manifest.completion_bytes())?;
        let outputs = wire::output_digests(&mut reader, &manifest, graph)?;
        reader.end()?;
        Ok(outputs)
    };
    let packet = completion_with_outputs(&done);
    // Compact digest trailer: 8-byte count + 40 bytes (nbytes + 32-byte Blake2b-256) per binding.
    assert_eq!(
        packet.len() - completion(&done).len(),
        8 + wire::OUTPUT_DIGEST_WIRE_BYTES
    );
    assert_eq!(
        outputs_of(&packet, decode)?,
        vec![protocol::OutputDigest {
            buffer_name: "rgb".into(),
            nbytes: image.len(),
            digest: protocol::output_digest(&image),
        }]
    );

    let after_records = |suffix: &[u8]| {
        let mut packet = completion(&done);
        packet.extend_from_slice(suffix);
        packet
    };
    let mut wrong_count = Vec::new();
    number(&mut wrong_count, 2);
    let mut wrong_size = Vec::new();
    number(&mut wrong_size, 1);
    number(&mut wrong_size, 47);
    let mut short_payload = Vec::new();
    number(&mut short_payload, 1);
    number(&mut short_payload, 48);
    short_payload.extend_from_slice(&protocol::output_digest(&image)[..24]);
    let mut trailing = packet.clone();
    trailing.push(0);
    for (packet, graph, expected) in [
        (after_records(&[]), decode, "truncated tensor-parallel control packet"),
        (
            after_records(&wrong_count),
            decode,
            "rank output readback count differs from its ABI",
        ),
        (
            after_records(&wrong_size),
            decode,
            "rank output readback size differs from its ABI",
        ),
        (
            after_records(&short_payload),
            decode,
            "truncated tensor-parallel control packet",
        ),
        (trailing, decode, "trailing tensor-parallel control bytes"),
        (
            packet.clone(),
            0,
            "rank completion size differs from its ABI",
        ),
    ] {
        assert_eq!(
            outputs_of(&packet, graph).unwrap_err().to_string(),
            expected
        );
    }
    Ok(())
}

#[test]
fn coordinator_verifies_all_rank_outputs_received_over_socket() {
    let manifest = readback_manifest();
    let decode = manifest.graphs.len() - 1;
    let image = (0..48u8)
        .map(|value| value.wrapping_mul(3))
        .collect::<Vec<_>>();
    let mut divergent = image.clone();
    divergent[17] ^= 0x80;
    let rgb = |bytes: &[u8]| BufferReadback {
        buffer_name: "rgb".into(),
        dtype: Dtype::Uint8,
        shape: vec![4, 2, 2, 3],
        bytes: bytes.to_vec(),
    };
    let sidecar = BufferReadback {
        buffer_name: "sidecar".into(),
        dtype: Dtype::Float32,
        shape: vec![4, 2],
        bytes: vec![0; 4 * 2 * 4],
    };
    let peer_done = |bytes: &[u8]| {
        let mut done = default_completion(&manifest, Fence(1), decode, 200);
        done.outputs.push(rgb(bytes));
        done
    };
    let rank_zero = || {
        let mut done = default_completion(&manifest, Fence(1), decode, 100);
        done.outputs = vec![rgb(&image), sidecar.clone()];
        done
    };

    // 1. An agreeing peer copy publishes rank zero's bindings in declaration order.
    {
        let local_ctrl = MockControl::new();
        let (mut coord, mut peers) =
            start_coordinator_with_raw_peers(manifest.clone(), local_ctrl.clone(), 1);
        drive_raw_peer_frame(&mut coord, &mut peers[0], &local_ctrl, decode);
        local_ctrl.complete_frame(rank_zero());
        peers[0]
            .send(COMPLETE, &completion_with_outputs(&peer_done(&image)))
            .unwrap();
        let published = poll_until_some(&mut coord);
        assert_eq!(published.fence, Fence(1));
        assert_eq!(published.graph_index, decode);
        assert_eq!(published.outputs, rank_zero().outputs);
        assert_eq!(published.timing.gpu_ns[1], Some(200));
        let shutdown = close_released_idle_coordinator(&mut coord, peers.remove(0));
        assert!(shutdown.drained && shutdown.error.is_none(), "{shutdown:?}");
    }

    // 2. A differing peer copy fails the frame before publication and poisons the coordinator.
    {
        let local_ctrl = MockControl::new();
        let (mut coord, mut peers) =
            start_coordinator_with_raw_peers(manifest.clone(), local_ctrl.clone(), 1);
        drive_raw_peer_frame(&mut coord, &mut peers[0], &local_ctrl, decode);
        local_ctrl.complete_frame(rank_zero());
        peers[0]
            .send(COMPLETE, &completion_with_outputs(&peer_done(&divergent)))
            .unwrap();
        let err = poll_until_err(&mut coord);
        assert!(
            err.contains("rank 1: output readback \"rgb\" differs between rank zero and the peer"),
            "{err}"
        );
        assert_eq!(coord.outstanding(), 0);
        let shutdown = close_poisoned_idle_coordinator(&mut coord, peers.remove(0));
        assert!(!shutdown.drained && shutdown.error.is_some());
        assert_eq!(local_ctrl.state.lock().unwrap().abandon_calls, 1);
    }

    // 3. A missing, miscounted, resized, truncated, or padded payload fails closed. The
    //    rejected completion leaves the frame pending, so close() abandons the coordinator
    //    without draining the peer.
    let agreeing = peer_done(&image);
    let mut wrong_count = Vec::new();
    number(&mut wrong_count, 2);
    let mut wrong_size = Vec::new();
    number(&mut wrong_size, 1);
    number(&mut wrong_size, 47);
    let mut short_payload = Vec::new();
    number(&mut short_payload, 1);
    number(&mut short_payload, 48);
    short_payload.extend_from_slice(&protocol::output_digest(&image)[..24]);
    let with_suffix = |suffix: &[u8]| {
        let mut packet = completion(&agreeing);
        packet.extend_from_slice(suffix);
        packet
    };
    let mut trailing = completion_with_outputs(&agreeing);
    trailing.push(0);
    for (packet, expected) in [
        (
            completion(&agreeing),
            "truncated tensor-parallel control packet",
        ),
        (
            with_suffix(&wrong_count),
            "rank output readback count differs from its ABI",
        ),
        (
            with_suffix(&wrong_size),
            "rank output readback size differs from its ABI",
        ),
        (
            with_suffix(&short_payload),
            "truncated tensor-parallel control packet",
        ),
        (trailing, "trailing tensor-parallel control bytes"),
    ] {
        let local_ctrl = MockControl::new();
        let (mut coord, mut peers) =
            start_coordinator_with_raw_peers(manifest.clone(), local_ctrl.clone(), 1);
        drive_raw_peer_frame(&mut coord, &mut peers[0], &local_ctrl, decode);
        local_ctrl.complete_frame(rank_zero());
        peers[0].send(COMPLETE, &packet).unwrap();
        let err = poll_until_err(&mut coord);
        assert!(err.contains(expected), "{err}");
        assert!(!coord.close().drained);
    }

    // 4. A graph without all-rank bindings keeps its packet shape, so padding is rejected
    //    and leaves the frame pending.
    {
        let local_ctrl = MockControl::new();
        let (mut coord, mut peers) =
            start_coordinator_with_raw_peers(manifest.clone(), local_ctrl.clone(), 1);
        drive_raw_peer_frame(&mut coord, &mut peers[0], &local_ctrl, 0);
        local_ctrl.complete_frame(default_completion(&manifest, Fence(1), 0, 100));
        let mut padded = completion(&default_completion(&manifest, Fence(1), 0, 200));
        padded.push(0);
        peers[0].send(COMPLETE, &padded).unwrap();
        let err = poll_until_err(&mut coord);
        assert!(err.contains("rank completion size differs from its ABI"), "{err}");
        assert!(!coord.close().drained);
    }
}

#[test]
fn socket_peer_transports_all_rank_outputs_and_rank_zero_publishes_its_copy() {
    for use_tcp in [false, true] {
        let manifest = readback_manifest();
        let decode = manifest.graphs.len() - 1;
        let rgb = |bytes: &[u8]| BufferReadback {
            buffer_name: "rgb".into(),
            dtype: Dtype::Uint8,
            shape: vec![4, 2, 2, 3],
            bytes: bytes.to_vec(),
        };
        let sidecar = BufferReadback {
            buffer_name: "sidecar".into(),
            dtype: Dtype::Float32,
            shape: vec![4, 2],
            bytes: vec![0; 4 * 2 * 4],
        };
        let local_ctrl = MockControl::new();
        let peer_ctrl = MockControl::new();
        let (root, peer) = if use_tcp {
            tcp_pair()
        } else {
            crate::execution::rank_stream::test_pair().unwrap()
        };
        let m1 = manifest.clone();
        let c1 = peer_ctrl.clone();
        let peer_thread = thread::spawn(move || {
            serve_rank_with(
                peer,
                1,
                2,
                PeerGraphLeases::new(None, Vec::new()),
                MockEngine::new(m1, c1),
            )
        });
        let c0 = local_ctrl.clone();
        let mut coordinator =
            ParallelCoordinator::new_with(manifest.clone(), vec![root], move |m| {
                Ok(MockEngine::new(m, c0))
            })
            .unwrap();

        for fence in [1u64, 2] {
            let image = (0..48u8)
                .map(|value| value.wrapping_mul(fence as u8 + 3))
                .collect::<Vec<_>>();
            assert_eq!(
                coordinator.submit(decode, &[], false).unwrap(),
                Some(Fence(fence))
            );
            let deadline = Instant::now() + Duration::from_secs(10);
            while local_ctrl.state.lock().unwrap().submitted.len() < fence as usize {
                assert!(Instant::now() < deadline, "frame {fence} never committed");
                assert!(coordinator.poll().unwrap().is_none());
                thread::sleep(Duration::from_millis(2));
            }
            peer_ctrl.wait_submitted(fence as usize);
            let outputs = vec![rgb(&image), sidecar.clone()];
            let mut rank_zero = default_completion(&manifest, Fence(fence), decode, 100);
            rank_zero.outputs = outputs.clone();
            local_ctrl.complete_frame(rank_zero);
            let mut peer_done = default_completion(&manifest, Fence(fence), decode, 200);
            peer_done.outputs.push(rgb(&image));
            peer_ctrl.complete_frame(peer_done);
            let published = poll_until_some(&mut coordinator);
            assert_eq!(published.fence, Fence(fence));
            assert_eq!(published.outputs, outputs);
            assert_eq!(published.timing.gpu_ns[1], Some(200));
        }

        let shutdown = coordinator.close();
        assert!(shutdown.drained && shutdown.error.is_none(), "{shutdown:?}");
        let peer_shutdown = peer_thread.join().unwrap();
        assert!(
            peer_shutdown.drained && peer_shutdown.error.is_none(),
            "{peer_shutdown:?}"
        );
    }
}

fn two_graph_async_transfer_tuning_manifest() -> ExecutionManifest {
    use crate::execution::{
        AsyncTransferHealth, BufferDescriptor, TunedBinding, TuningGraphDescriptor,
    };

    let mut manifest = super::super::tests::tuning_manifest();
    manifest.graphs[0].kind = GraphKind::Decode;
    manifest.buffers.push(BufferDescriptor {
        name: "choice2".into(),
        dtype: Dtype::Int32,
        shape: vec![1],
        strides: vec![1],
        nbytes: 4,
        address: 0x3_2000,
    });
    manifest.buffers.push(BufferDescriptor {
        name: "tuning_status2".into(),
        dtype: Dtype::Int32,
        shape: vec![1],
        strides: vec![1],
        nbytes: 4,
        address: 0x3_3000,
    });
    manifest.tuning_graphs.push(TuningGraphDescriptor {
        name: "select_2".into(),
        handle: 0x9_1000,
        outputs: vec!["choice2".into()],
        status_buffer: "tuning_status2".into(),
        completed: false,
    });
    manifest.graphs[0].tuned_bindings.push(TunedBinding {
        buffer: "choice2".into(),
        tuning_graph: "select_2".into(),
    });
    manifest.async_transfers = Some(AsyncTransferHealth::new(Arc::new(|| Ok(()))));
    manifest.validate().unwrap();
    manifest
}

#[test]
fn multi_host_async_transfers_wake_splits_vmm_barrier_and_concurrent_tune_replay() {
    use crate::error::AdmissionError;
    use crate::execution::{SleepController, SleepLevel, SleepOutcome, SleepStatus, WakeOutcome};
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering as AtomicOrdering};

    struct OrderedPeerSleep {
        label: &'static str,
        events: Arc<Mutex<Vec<String>>>,
        fail_wake: AtomicBool,
        sleep_calls: AtomicUsize,
        wake_calls: AtomicUsize,
        status: Mutex<SleepStatus>,
    }

    impl OrderedPeerSleep {
        fn new(label: &'static str, events: Arc<Mutex<Vec<String>>>) -> Self {
            Self {
                label,
                events,
                fail_wake: AtomicBool::new(false),
                sleep_calls: AtomicUsize::new(0),
                wake_calls: AtomicUsize::new(0),
                status: Mutex::new(SleepStatus::default()),
            }
        }
    }

    impl SleepController for OrderedPeerSleep {
        fn validate(&self, _level: SleepLevel) -> Result<()> {
            Ok(())
        }

        fn sleep(&self, level: SleepLevel) -> Result<SleepOutcome> {
            self.sleep_calls.fetch_add(1, AtomicOrdering::AcqRel);
            let mut status = self.status.lock().unwrap();
            status.is_sleeping = true;
            status.level = Some(level.as_u8());
            status.reclaimed_bytes = 2 << 30;
            Ok(SleepOutcome {
                level: level.as_u8(),
                reclaimed_bytes: 2 << 30,
                kept_mapped_bytes: 0,
                host_backup_bytes: if level == SleepLevel::Level1 { 1 << 30 } else { 0 },
            })
        }

        fn wake(&self) -> Result<WakeOutcome> {
            self.wake_calls.fetch_add(1, AtomicOrdering::AcqRel);
            if self.fail_wake.load(AtomicOrdering::Acquire) {
                return Err(Error::Admission(AdmissionError::Capacity(
                    crate::error::Failure::new("CUDA OOM waking peer"),
                )));
            }
            *self.status.lock().unwrap() = SleepStatus::default();
            self.events
                .lock()
                .unwrap()
                .push(format!("{}:vmm_and_channels_ready", self.label));
            Ok(WakeOutcome {
                restored_bytes: 2 << 30,
            })
        }

        fn status(&self) -> SleepStatus {
            *self.status.lock().unwrap()
        }

        fn defers_wake_tuning(&self) -> bool {
            true
        }
    }

    let manifest = two_graph_async_transfer_tuning_manifest();
    let events = Arc::new(Mutex::new(Vec::<String>::new()));
    let tune_barrier = TimedBarrier::new(3);
    let commit_barrier = TimedBarrier::new(3);

    let local_ctrl = MockControl::new();
    let peer1_ctrl = MockControl::new();
    let peer2_ctrl = MockControl::new();
    for (ctrl, label) in [
        (&local_ctrl, "rank0"),
        (&peer1_ctrl, "rank1"),
        (&peer2_ctrl, "rank2"),
    ] {
        let mut st = ctrl.state.lock().unwrap();
        st.wake_tuning_barrier = Some(tune_barrier.clone());
        st.wake_tuning_events = Some(events.clone());
        st.wake_tuning_rank_label = label;
        st.commit_barrier = Some(commit_barrier.clone());
    }

    let sleep1 = Arc::new(OrderedPeerSleep::new("rank1", events.clone()));
    let sleep2 = Arc::new(OrderedPeerSleep::new("rank2", events.clone()));
    let (root1, peer1) = crate::execution::rank_stream::test_pair().unwrap();
    let (root2, peer2) = crate::execution::rank_stream::test_pair().unwrap();

    let t1 = {
        let pm = manifest.clone();
        let pc = peer1_ctrl.clone();
        let sc: Arc<dyn SleepController> = sleep1.clone();
        thread::spawn(move || {
            serve_rank_with_controllers_inner(
                peer1,
                1,
                3,
                PeerGraphLeases::new(None, Vec::new()),
                MockEngine::new(pm, pc),
                Some(sc),
                None,
            )
        })
    };
    let t2 = {
        let pm = manifest.clone();
        let pc = peer2_ctrl.clone();
        let sc: Arc<dyn SleepController> = sleep2.clone();
        thread::spawn(move || {
            serve_rank_with_controllers_inner(
                peer2,
                2,
                3,
                PeerGraphLeases::new(None, Vec::new()),
                MockEngine::new(pm, pc),
                Some(sc),
                None,
            )
        })
    };

    let lc = local_ctrl.clone();
    let mut coord = ParallelCoordinator::new_with(
        manifest.clone(),
        vec![root1, root2],
        move |m| Ok(MockEngine::new(m, lc)),
    )
    .unwrap();
    assert_eq!(local_ctrl.state.lock().unwrap().tuning_runs, vec![0, 1]);
    assert_eq!(peer1_ctrl.state.lock().unwrap().tuning_runs, vec![0, 1]);
    assert_eq!(peer2_ctrl.state.lock().unwrap().tuning_runs, vec![0, 1]);

    // Cycle 1: sleep -> cross-host VMM remap + channel start barrier -> concurrent TUNE/TUNED -> step.
    coord
        .sleep_peers(SleepLevel::Level1, Duration::from_secs(30))
        .unwrap();
    let woken = coord
        .wake_peers(SleepLevel::Level1, Duration::from_secs(60))
        .unwrap();
    assert_eq!(woken.restored_bytes, 4 << 30);
    events
        .lock()
        .unwrap()
        .push("rank0:vmm_and_channels_ready".into());
    coord.replay_wake_tuning(Duration::from_secs(60)).unwrap();

    // Every rank must finish VMM remap + channel start before any rank enters graph 0,
    // and every rank must finish graph 0 before any rank enters graph 1.
    let log = events.lock().unwrap().clone();
    let last_ready = log
        .iter()
        .rposition(|e| e.ends_with(":vmm_and_channels_ready"))
        .unwrap();
    let first_tune0 = log
        .iter()
        .position(|e| e.ends_with(":tune_enter:0"))
        .unwrap();
    let last_tune0_exit = log
        .iter()
        .rposition(|e| e.ends_with(":tune_exit:0"))
        .unwrap();
    let first_tune1 = log
        .iter()
        .position(|e| e.ends_with(":tune_enter:1"))
        .unwrap();
    assert!(last_ready < first_tune0, "VMM barrier violated: {log:?}");
    assert!(
        last_tune0_exit < first_tune1,
        "per-graph TUNE/TUNED barrier violated: {log:?}"
    );
    assert_eq!(tune_barrier.arrivals(), 6);
    assert_eq!(local_ctrl.state.lock().unwrap().wake_tuning_runs, vec![0, 1]);
    assert_eq!(peer1_ctrl.state.lock().unwrap().wake_tuning_runs, vec![0, 1]);
    assert_eq!(peer2_ctrl.state.lock().unwrap().wake_tuning_runs, vec![0, 1]);

    // Forward step after wake executes concurrently across all 3 ranks.
    assert_eq!(coord.submit(0, &[], false).unwrap(), Some(Fence(1)));
    while local_ctrl.state.lock().unwrap().submitted.is_empty() {
        assert!(coord.poll().unwrap().is_none());
        thread::sleep(Duration::from_millis(1));
    }
    peer1_ctrl.wait_submitted(1);
    peer2_ctrl.wait_submitted(1);
    local_ctrl.complete_frame(default_completion(&manifest, Fence(1), 0, 100));
    peer1_ctrl.complete_frame(default_completion(&manifest, Fence(1), 0, 200));
    peer2_ctrl.complete_frame(default_completion(&manifest, Fence(1), 0, 300));
    assert_eq!(poll_until_some(&mut coord).fence, Fence(1));
    assert_eq!(commit_barrier.arrivals(), 3);

    // Cycle 2: L2 sleep -> peer 2 OOM rolls back peer 1 -> retry succeeds -> TUNE/TUNED replays again.
    coord
        .sleep_peers(SleepLevel::Level2, Duration::from_secs(30))
        .unwrap();
    sleep2.fail_wake.store(true, AtomicOrdering::Release);
    let oom = coord
        .wake_peers(SleepLevel::Level2, Duration::from_secs(60))
        .unwrap_err();
    assert!(
        matches!(oom, Error::Admission(AdmissionError::Capacity(_))),
        "{oom:?}"
    );
    assert!(sleep1.status().is_sleeping && sleep2.status().is_sleeping);
    assert_eq!(tune_barrier.arrivals(), 6);

    sleep2.fail_wake.store(false, AtomicOrdering::Release);
    coord
        .wake_peers(SleepLevel::Level2, Duration::from_secs(60))
        .unwrap();
    coord.replay_wake_tuning(Duration::from_secs(60)).unwrap();
    assert_eq!(tune_barrier.arrivals(), 12);
    assert_eq!(
        local_ctrl.state.lock().unwrap().wake_tuning_runs,
        vec![0, 1, 0, 1]
    );

    let shutdown0 = coord.close();
    drop(coord);
    assert!(shutdown0.drained && shutdown0.error.is_none());
    let shutdown1 = t1.join().unwrap();
    let shutdown2 = t2.join().unwrap();
    assert!(shutdown1.drained && shutdown1.error.is_none());
    assert!(shutdown2.drained && shutdown2.error.is_none());
}

#[test]
fn multi_host_async_transfers_wake_tuning_failure_propagates_and_handles_drained_vs_undrained() {
    use crate::execution::{
        CollectiveHandle, CollectiveTransport, SleepController, SleepLevel, SleepOutcome,
        SleepStatus, WakeOutcome,
    };
    use std::sync::atomic::{AtomicBool, Ordering as AtomicOrdering};

    struct NoopSleep(Mutex<SleepStatus>);
    impl SleepController for NoopSleep {
        fn validate(&self, _level: SleepLevel) -> Result<()> {
            Ok(())
        }
        fn sleep(&self, level: SleepLevel) -> Result<SleepOutcome> {
            let mut s = self.0.lock().unwrap();
            s.is_sleeping = true;
            s.level = Some(level.as_u8());
            Ok(SleepOutcome {
                level: level.as_u8(),
                ..Default::default()
            })
        }
        fn wake(&self) -> Result<WakeOutcome> {
            *self.0.lock().unwrap() = SleepStatus::default();
            Ok(WakeOutcome { restored_bytes: 0 })
        }
        fn status(&self) -> SleepStatus {
            *self.0.lock().unwrap()
        }
        fn defers_wake_tuning(&self) -> bool {
            true
        }
    }

    // 1. Drained vs undrained peer wake-tuning failure:
    //    - Both propagate the error via TUNED, poison the coordinator, and preserve
    //      FailureRetainsOwnership (`!shutdown1.drained`).
    //    - When drained (`undrained = false`), the peer stays in the loop to honor `DRAIN`
    //      and calls `executor.close()` (`close_calls == 1`) before `RELEASE` is withheld.
    //    - When undrained (`undrained = true`), the peer exits immediately without calling
    //      `executor.close()` (`close_calls == 0`, `abandon_calls == 1`) so it never hangs
    //      in `cuStreamSynchronize` on a stranded stream.
    for undrained in [false, true] {
        let manifest = two_graph_async_transfer_tuning_manifest();
        let local_ctrl = MockControl::new();
        let peer_ctrl = MockControl::new();
        peer_ctrl.state.lock().unwrap().fail_wake_tuning =
            Some((1, "wake tuning graph failed with status 7".into(), undrained));
        let (root_stream, peer_stream) = crate::execution::rank_stream::test_pair().unwrap();
        let pm = manifest.clone();
        let pc = peer_ctrl.clone();
        let sc: Arc<dyn SleepController> = Arc::new(NoopSleep(Mutex::new(SleepStatus::default())));
        let peer_thread = thread::spawn(move || {
            serve_rank_with_controllers_inner(
                peer_stream,
                1,
                2,
                PeerGraphLeases::new(None, Vec::new()),
                MockEngine::new(pm, pc),
                Some(sc),
                None,
            )
        });
        let lc = local_ctrl.clone();
        let mut coord = ParallelCoordinator::new_with(
            manifest.clone(),
            vec![root_stream],
            move |m| Ok(MockEngine::new(m, lc)),
        )
        .unwrap();
        coord
            .sleep_peers(SleepLevel::Level1, Duration::from_secs(30))
            .unwrap();
        coord
            .wake_peers(SleepLevel::Level1, Duration::from_secs(60))
            .unwrap();
        let err = coord
            .replay_wake_tuning(Duration::from_secs(60))
            .unwrap_err();
        assert!(
            err.to_string()
                .contains("rank 1 wake tuning graph 1 failed: wake tuning graph failed with status 7"),
            "unexpected error (undrained={undrained}): {err}"
        );
        assert!(coord.poison.is_some());
        let shutdown0 = coord.close();
        drop(coord);
        assert!(!shutdown0.drained && shutdown0.error.is_some());
        let shutdown1 = peer_thread.join().unwrap();
        assert!(!shutdown1.drained && shutdown1.error.is_some());
        let peer_state = peer_ctrl.state.lock().unwrap();
        if undrained {
            assert_eq!(
                peer_state.close_calls, 0,
                "peer must exit to abandon immediately when wake tuning fails undrained"
            );
            assert_eq!(peer_state.abandon_calls, 1);
            assert!(
                shutdown1
                    .error
                    .as_ref()
                    .unwrap()
                    .to_string()
                    .contains("status 7"),
                "{shutdown1:?}"
            );
        } else {
            assert_eq!(peer_state.close_calls, 1);
            assert_eq!(peer_state.abandon_calls, 1);
        }
    }

    // 2. Collective transport fault on rank 0 during wake tuning replay fails closed and poisons.
    struct FaultingCollectives(AtomicBool);
    impl CollectiveTransport for FaultingCollectives {
        fn check_running(&self) -> Result<()> {
            if self.0.load(AtomicOrdering::Acquire) {
                return Err(invalid("RoCE QP fault during wake tuning"));
            }
            Ok(())
        }
        fn health(&self) -> Result<()> {
            self.check_running()
        }
    }

    let fault = Arc::new(FaultingCollectives(AtomicBool::new(false)));
    let mut manifest = two_graph_async_transfer_tuning_manifest();
    manifest.collectives = Some(CollectiveHandle::new(fault.clone()));
    let local_ctrl = MockControl::new();
    let peer_ctrl = MockControl::new();
    let (root_stream, peer_stream) = crate::execution::rank_stream::test_pair().unwrap();
    let pm = manifest.clone();
    let pc = peer_ctrl.clone();
    let sc: Arc<dyn SleepController> = Arc::new(NoopSleep(Mutex::new(SleepStatus::default())));
    let peer_thread = thread::spawn(move || {
        serve_rank_with_controllers_inner(
            peer_stream,
            1,
            2,
            PeerGraphLeases::new(None, Vec::new()),
            MockEngine::new(pm, pc),
            Some(sc),
            None,
        )
    });
    let lc = local_ctrl.clone();
    let mut coord = ParallelCoordinator::new_with(
        manifest.clone(),
        vec![root_stream],
        move |m| Ok(MockEngine::new(m, lc)),
    )
    .unwrap();
    coord
        .sleep_peers(SleepLevel::Level1, Duration::from_secs(30))
        .unwrap();
    coord
        .wake_peers(SleepLevel::Level1, Duration::from_secs(60))
        .unwrap();
    fault.0.store(true, AtomicOrdering::Release);
    let err = coord
        .replay_wake_tuning(Duration::from_secs(60))
        .unwrap_err();
    assert!(
        err.to_string().contains("RoCE QP fault during wake tuning"),
        "{err}"
    );
    assert!(coord.poison.is_some());
    let _ = coord.close();
    drop(coord);
    let _ = peer_thread.join().unwrap();
}

#[test]
fn multi_host_async_transfers_partial_sleep_fails_closed_without_waking_subset() {
    use crate::error::AdmissionError;
    use crate::execution::{SleepController, SleepLevel, SleepOutcome, SleepStatus, WakeOutcome};
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering as AtomicOrdering};

    struct PartialSleepPeer {
        fail_sleep: AtomicBool,
        wake_calls: AtomicUsize,
        status: Mutex<SleepStatus>,
    }

    impl SleepController for PartialSleepPeer {
        fn validate(&self, _level: SleepLevel) -> Result<()> {
            Ok(())
        }
        fn sleep(&self, level: SleepLevel) -> Result<SleepOutcome> {
            if self.fail_sleep.load(AtomicOrdering::Acquire) {
                return Err(Error::Admission(AdmissionError::Capacity(
                    crate::error::Failure::new("host RAM OOM during peer sleep"),
                )));
            }
            let mut s = self.status.lock().unwrap();
            s.is_sleeping = true;
            s.level = Some(level.as_u8());
            Ok(SleepOutcome {
                level: level.as_u8(),
                reclaimed_bytes: 2 << 30,
                kept_mapped_bytes: 0,
                host_backup_bytes: 1 << 30,
            })
        }
        fn wake(&self) -> Result<WakeOutcome> {
            self.wake_calls.fetch_add(1, AtomicOrdering::AcqRel);
            *self.status.lock().unwrap() = SleepStatus::default();
            Ok(WakeOutcome {
                restored_bytes: 2 << 30,
            })
        }
        fn status(&self) -> SleepStatus {
            *self.status.lock().unwrap()
        }
        fn defers_wake_tuning(&self) -> bool {
            true
        }
    }

    let manifest = two_graph_async_transfer_tuning_manifest();
    let local_ctrl = MockControl::new();
    let peer1_ctrl = MockControl::new();
    let peer2_ctrl = MockControl::new();
    let sleep1 = Arc::new(PartialSleepPeer {
        fail_sleep: AtomicBool::new(false),
        wake_calls: AtomicUsize::new(0),
        status: Mutex::new(SleepStatus::default()),
    });
    let sleep2 = Arc::new(PartialSleepPeer {
        fail_sleep: AtomicBool::new(true),
        wake_calls: AtomicUsize::new(0),
        status: Mutex::new(SleepStatus::default()),
    });
    let (root1, peer1) = crate::execution::rank_stream::test_pair().unwrap();
    let (root2, peer2) = crate::execution::rank_stream::test_pair().unwrap();

    let t1 = {
        let pm = manifest.clone();
        let pc = peer1_ctrl.clone();
        let sc: Arc<dyn SleepController> = sleep1.clone();
        thread::spawn(move || {
            serve_rank_with_controllers_inner(
                peer1,
                1,
                3,
                PeerGraphLeases::new(None, Vec::new()),
                MockEngine::new(pm, pc),
                Some(sc),
                None,
            )
        })
    };
    let t2 = {
        let pm = manifest.clone();
        let pc = peer2_ctrl.clone();
        let sc: Arc<dyn SleepController> = sleep2.clone();
        thread::spawn(move || {
            serve_rank_with_controllers_inner(
                peer2,
                2,
                3,
                PeerGraphLeases::new(None, Vec::new()),
                MockEngine::new(pm, pc),
                Some(sc),
                None,
            )
        })
    };

    let lc = local_ctrl.clone();
    let mut coord = ParallelCoordinator::new_with(
        manifest.clone(),
        vec![root1, root2],
        move |m| Ok(MockEngine::new(m, lc)),
    )
    .unwrap();

    // Peer 1 sleeps while peer 2 rejects with Capacity: on an async_transfers core, coordinator
    // must poison and fail closed without calling wake_peers on the half-slept subset.
    let err = coord
        .sleep_peers(SleepLevel::Level1, Duration::from_secs(30))
        .unwrap_err();
    assert!(
        matches!(err, Error::Execution(_)),
        "partial sleep on Execution.async_transfers core must poison without waking subset: {err:?}"
    );
    assert!(err.to_string().contains("Execution.async_transfers"), "{err}");
    assert!(coord.poison.is_some());
    assert_eq!(sleep1.wake_calls.load(AtomicOrdering::Acquire), 0);
    assert_eq!(sleep2.wake_calls.load(AtomicOrdering::Acquire), 0);

    let _ = coord.close();
    drop(coord);
    let _ = t1.join().unwrap();
    let _ = t2.join().unwrap();
}

#[test]
fn peer_wake_tuning_deadline_starts_at_first_tune_and_rejects_unsolicited_tune() {
    use crate::execution::{SleepController, SleepLevel, SleepOutcome, SleepStatus, WakeOutcome};

    struct DeferredSleep(Mutex<SleepStatus>);
    impl SleepController for DeferredSleep {
        fn validate(&self, _level: SleepLevel) -> Result<()> {
            Ok(())
        }
        fn sleep(&self, level: SleepLevel) -> Result<SleepOutcome> {
            let mut s = self.0.lock().unwrap();
            s.is_sleeping = true;
            s.level = Some(level.as_u8());
            Ok(SleepOutcome {
                level: level.as_u8(),
                ..Default::default()
            })
        }
        fn wake(&self) -> Result<WakeOutcome> {
            *self.0.lock().unwrap() = SleepStatus::default();
            Ok(WakeOutcome { restored_bytes: 0 })
        }
        fn status(&self) -> SleepStatus {
            *self.0.lock().unwrap()
        }
        fn defers_wake_tuning(&self) -> bool {
            true
        }
    }

    // 1. Unsolicited TUNE without a preceding successful WAKE is rejected by the peer.
    {
        let manifest = two_graph_async_transfer_tuning_manifest();
        let local_ctrl = MockControl::new();
        let peer_ctrl = MockControl::new();
        let (root_stream, peer_stream) = crate::execution::rank_stream::test_pair().unwrap();
        let pm = manifest.clone();
        let pc = peer_ctrl.clone();
        let sc: Arc<dyn SleepController> = Arc::new(DeferredSleep(Mutex::new(SleepStatus::default())));
        let peer_thread = thread::spawn(move || {
            serve_rank_with_controllers_inner(
                peer_stream,
                1,
                2,
                PeerGraphLeases::new(None, Vec::new()),
                MockEngine::new(pm, pc),
                Some(sc),
                None,
            )
        });
        let lc = local_ctrl.clone();
        let mut coord = ParallelCoordinator::new_with(
            manifest.clone(),
            vec![root_stream],
            move |m| Ok(MockEngine::new(m, lc)),
        )
        .unwrap();
        let err = coord
            .replay_wake_tuning(Duration::from_secs(5))
            .expect_err("peer must reject TUNE when WakeTuningState is Closed");
        assert!(coord.poison.is_some(), "expected poison on unsolicited TUNE: {err}");
        let _ = coord.close();
        drop(coord);
        let peer_shutdown = peer_thread.join().unwrap();
        assert!(!peer_shutdown.drained);
        assert!(
            peer_shutdown
                .error
                .as_ref()
                .unwrap()
                .to_string()
                .contains("without a preceding successful WAKE"),
            "{peer_shutdown:?}"
        );
    }

    // 2. WAKE -> SLEEP resets peer wake-tuning state to Closed so subsequent TUNE is rejected.
    {
        let manifest = two_graph_async_transfer_tuning_manifest();
        let local_ctrl = MockControl::new();
        let peer_ctrl = MockControl::new();
        let (root_stream, peer_stream) = crate::execution::rank_stream::test_pair().unwrap();
        let pm = manifest.clone();
        let pc = peer_ctrl.clone();
        let sc: Arc<dyn SleepController> = Arc::new(DeferredSleep(Mutex::new(SleepStatus::default())));
        let peer_thread = thread::spawn(move || {
            serve_rank_with_controllers_inner(
                peer_stream,
                1,
                2,
                PeerGraphLeases::new(None, Vec::new()),
                MockEngine::new(pm, pc),
                Some(sc),
                None,
            )
        });
        let lc = local_ctrl.clone();
        let mut coord = ParallelCoordinator::new_with(
            manifest.clone(),
            vec![root_stream],
            move |m| Ok(MockEngine::new(m, lc)),
        )
        .unwrap();
        coord.sleep_peers(SleepLevel::Level1, Duration::from_secs(5)).unwrap();
        coord.wake_peers(SleepLevel::Level1, Duration::from_secs(5)).unwrap();
        coord.sleep_peers(SleepLevel::Level1, Duration::from_secs(5)).unwrap();
        let _ = coord.replay_wake_tuning(Duration::from_secs(5)).unwrap_err();
        let _ = coord.close();
        drop(coord);
        let peer_shutdown = peer_thread.join().unwrap();
        assert!(!peer_shutdown.drained);
        assert!(
            peer_shutdown
                .error
                .as_ref()
                .unwrap()
                .to_string()
                .contains("without a preceding successful WAKE"),
            "{peer_shutdown:?}"
        );
    }

    // 3. Peer honors caller timeout (< 540 s) propagated in TUNE, seeds its tuning deadline on
    //    the first TUNE packet rather than at WAKE completion (clamped to WAKE_TUNING_TIMEOUT),
    //    keeps subsequent graphs monotonically bounded by that deadline, and auto-closes
    //    WakeTuningState after the final graph completes.
    {
        let manifest = two_graph_async_transfer_tuning_manifest();
        let local_ctrl = MockControl::new();
        let peer_ctrl = MockControl::new();
        let (root_stream, peer_stream) = crate::execution::rank_stream::test_pair().unwrap();
        let pm = manifest.clone();
        let pc = peer_ctrl.clone();
        let sc: Arc<dyn SleepController> = Arc::new(DeferredSleep(Mutex::new(SleepStatus::default())));
        let peer_thread = thread::spawn(move || {
            serve_rank_with_controllers_inner(
                peer_stream,
                1,
                2,
                PeerGraphLeases::new(None, Vec::new()),
                MockEngine::new(pm, pc),
                Some(sc),
                None,
            )
        });
        let lc = local_ctrl.clone();
        let mut coord = ParallelCoordinator::new_with(
            manifest.clone(),
            vec![root_stream],
            move |m| Ok(MockEngine::new(m, lc)),
        )
        .unwrap();

        // Cycle A: caller timeout = 5 s (< 540 s) bounds peer deadline to ~5 s, not 540 s.
        coord.sleep_peers(SleepLevel::Level1, Duration::from_secs(5)).unwrap();
        coord.wake_peers(SleepLevel::Level1, Duration::from_secs(5)).unwrap();
        let before_short = Instant::now();
        coord.replay_wake_tuning(Duration::from_secs(5)).unwrap();
        let after_short = Instant::now();
        let short_deadlines = peer_ctrl.state.lock().unwrap().wake_tuning_deadlines.clone();
        assert_eq!(short_deadlines.len(), 2);
        assert!(
            short_deadlines[0] <= after_short + Duration::from_secs(6),
            "peer must honor caller timeout < WAKE_TUNING_TIMEOUT, got {:?}",
            short_deadlines[0].saturating_duration_since(before_short)
        );
        assert!(
            short_deadlines[1] <= short_deadlines[0],
            "second tuning graph deadline must not exceed aggregate deadline"
        );

        // Cycle B: caller timeout = 600 s after an 80 ms post-WAKE delay seeds peer deadline at
        // first TUNE clamped to WAKE_TUNING_TIMEOUT (540 s).
        coord.sleep_peers(SleepLevel::Level1, Duration::from_secs(5)).unwrap();
        coord.wake_peers(SleepLevel::Level1, Duration::from_secs(5)).unwrap();
        thread::sleep(Duration::from_millis(80));
        let before_long = Instant::now();
        coord.replay_wake_tuning(Duration::from_secs(600)).unwrap();
        let long_deadlines = peer_ctrl.state.lock().unwrap().wake_tuning_deadlines.clone();
        assert_eq!(long_deadlines.len(), 4);
        assert!(
            long_deadlines[3] <= long_deadlines[2],
            "all wake tuning graphs in one wake cycle must share one bounded aggregate deadline"
        );
        let expected_min = before_long + crate::execution::transport::WAKE_TUNING_TIMEOUT
            - Duration::from_millis(5);
        assert!(
            long_deadlines[2] >= expected_min,
            "peer tuning deadline was seeded before first TUNE: delta={:?}",
            expected_min.saturating_duration_since(long_deadlines[2])
        );

        // Auto-close: after the final tuning graph completes, a second replay_wake_tuning without
        // a fresh WAKE must be rejected by the peer.
        let err = coord
            .replay_wake_tuning(Duration::from_secs(5))
            .expect_err("peer must auto-close WakeTuningState after final tuning graph");
        assert!(coord.poison.is_some(), "expected poison on extra post-wake TUNE: {err}");

        let _ = coord.close();
        drop(coord);
        let shutdown1 = peer_thread.join().unwrap();
        assert!(!shutdown1.drained);
        assert!(
            shutdown1
                .error
                .as_ref()
                .unwrap()
                .to_string()
                .contains("without a preceding successful WAKE"),
            "{shutdown1:?}"
        );
    }

    // 4. Out-of-order post-wake TUNE (graph 1 before graph 0) is rejected by the peer.
    {
        let manifest = two_graph_async_transfer_tuning_manifest();
        let local_ctrl = MockControl::new();
        let peer_ctrl = MockControl::new();
        let (root_stream, peer_stream) = crate::execution::rank_stream::test_pair().unwrap();
        let pm = manifest.clone();
        let pc = peer_ctrl.clone();
        let sc: Arc<dyn SleepController> = Arc::new(DeferredSleep(Mutex::new(SleepStatus::default())));
        let peer_thread = thread::spawn(move || {
            serve_rank_with_controllers_inner(
                peer_stream,
                1,
                2,
                PeerGraphLeases::new(None, Vec::new()),
                MockEngine::new(pm, pc),
                Some(sc),
                None,
            )
        });
        let lc = local_ctrl.clone();
        let mut coord = ParallelCoordinator::new_with(
            manifest.clone(),
            vec![root_stream],
            move |m| Ok(MockEngine::new(m, lc)),
        )
        .unwrap();
        coord.sleep_peers(SleepLevel::Level1, Duration::from_secs(5)).unwrap();
        coord.wake_peers(SleepLevel::Level1, Duration::from_secs(5)).unwrap();

        let mut bad_tune = Vec::with_capacity(16);
        wire::number(&mut bad_tune, 1);
        wire::number(&mut bad_tune, 5_000);
        coord.peers[0].channel.send(wire::TUNE, &bad_tune).unwrap();
        let _ = coord.peers[0]
            .channel
            .receive_until(wire::TUNED, Instant::now() + Duration::from_secs(5));
        let _ = coord.close();
        drop(coord);
        let shutdown1 = peer_thread.join().unwrap();
        assert!(
            !shutdown1.drained,
            "peer must reject out-of-order post-wake TUNE graphs: {shutdown1:?}"
        );
        assert!(
            shutdown1
                .error
                .as_ref()
                .unwrap()
                .to_string()
                .contains("graph order differs from the manifest"),
            "peer must reject out-of-order post-wake TUNE graphs: {shutdown1:?}"
        );
    }
}

#[test]
fn replay_wake_tuning_pre_broadcast_checks_prevent_stranding_peers_in_collective() {
    use crate::execution::{
        AsyncTransferHealth, CollectiveHandle, CollectiveTransport, SleepController, SleepLevel,
        SleepOutcome, SleepStatus, WakeOutcome,
    };
    use std::sync::atomic::{AtomicBool, Ordering as AtomicOrdering};

    struct DeferredSleep(Mutex<SleepStatus>);
    impl SleepController for DeferredSleep {
        fn validate(&self, _level: SleepLevel) -> Result<()> {
            Ok(())
        }
        fn sleep(&self, level: SleepLevel) -> Result<SleepOutcome> {
            let mut s = self.0.lock().unwrap();
            s.is_sleeping = true;
            s.level = Some(level.as_u8());
            Ok(SleepOutcome {
                level: level.as_u8(),
                ..Default::default()
            })
        }
        fn wake(&self) -> Result<WakeOutcome> {
            *self.0.lock().unwrap() = SleepStatus::default();
            Ok(WakeOutcome { restored_bytes: 0 })
        }
        fn status(&self) -> SleepStatus {
            *self.0.lock().unwrap()
        }
        fn defers_wake_tuning(&self) -> bool {
            true
        }
    }

    struct LocalCollective(AtomicBool);
    impl CollectiveTransport for LocalCollective {
        fn check_running(&self) -> Result<()> {
            if self.0.load(AtomicOrdering::Acquire) {
                return Err(invalid("rank 0 local collective fault"));
            }
            Ok(())
        }
        fn health(&self) -> Result<()> {
            self.check_running()
        }
    }

    // 1. Rank-0 local-only collective fault fails before broadcasting TUNE so healthy peer never
    //    enters the cross-rank collective barrier.
    {
        let rank0_fault = Arc::new(LocalCollective(AtomicBool::new(false)));
        let peer_fault = Arc::new(LocalCollective(AtomicBool::new(false)));
        let mut local_manifest = two_graph_async_transfer_tuning_manifest();
        local_manifest.collectives = Some(CollectiveHandle::new(rank0_fault.clone()));
        let mut peer_manifest = two_graph_async_transfer_tuning_manifest();
        peer_manifest.collectives = Some(CollectiveHandle::new(peer_fault));

        let tune_barrier = TimedBarrier::new(2);
        let local_ctrl = MockControl::new();
        let peer_ctrl = MockControl::new();
        local_ctrl.state.lock().unwrap().wake_tuning_barrier = Some(tune_barrier.clone());
        peer_ctrl.state.lock().unwrap().wake_tuning_barrier = Some(tune_barrier.clone());

        let (root_stream, peer_stream) = crate::execution::rank_stream::test_pair().unwrap();
        let pc = peer_ctrl.clone();
        let sc: Arc<dyn SleepController> = Arc::new(DeferredSleep(Mutex::new(SleepStatus::default())));
        let peer_thread = thread::spawn(move || {
            serve_rank_with_controllers_inner(
                peer_stream,
                1,
                2,
                PeerGraphLeases::new(None, Vec::new()),
                MockEngine::new(peer_manifest, pc),
                Some(sc),
                None,
            )
        });
        let lc = local_ctrl.clone();
        let mut coord = ParallelCoordinator::new_with(
            local_manifest,
            vec![root_stream],
            move |m| Ok(MockEngine::new(m, lc)),
        )
        .unwrap();
        coord.sleep_peers(SleepLevel::Level1, Duration::from_secs(5)).unwrap();
        coord.wake_peers(SleepLevel::Level1, Duration::from_secs(5)).unwrap();
        rank0_fault.0.store(true, AtomicOrdering::Release);

        let err = coord.replay_wake_tuning(Duration::from_secs(30)).unwrap_err();
        assert!(err.to_string().contains("rank 0 local collective fault"), "{err}");
        assert!(coord.poison.is_some());
        let _ = coord.close();
        drop(coord);
        let peer_shutdown = peer_thread.join().unwrap();
        assert!(
            peer_ctrl.state.lock().unwrap().wake_tuning_runs.is_empty(),
            "rank zero must check local collectives and async_transfers before broadcasting TUNE"
        );
        assert_eq!(
            tune_barrier.arrivals(),
            0,
            "rank zero must check local collectives and async_transfers before broadcasting TUNE"
        );
        assert_eq!(peer_ctrl.state.lock().unwrap().close_calls, 1);
        assert!(!peer_shutdown.drained);
    }

    // 2. Rank-0 local-only async_transfers fault fails before broadcasting TUNE.
    {
        let rank0_async_fault = Arc::new(AtomicBool::new(false));
        let rank0_async_flag = rank0_async_fault.clone();
        let mut local_manifest = two_graph_async_transfer_tuning_manifest();
        local_manifest.async_transfers = Some(AsyncTransferHealth::new(Arc::new(move || {
            if rank0_async_flag.load(AtomicOrdering::Acquire) {
                Err(invalid("rank 0 local NVMe async transfer fault"))
            } else {
                Ok(())
            }
        })));
        let peer_manifest = two_graph_async_transfer_tuning_manifest();

        let tune_barrier = TimedBarrier::new(2);
        let local_ctrl = MockControl::new();
        let peer_ctrl = MockControl::new();
        local_ctrl.state.lock().unwrap().wake_tuning_barrier = Some(tune_barrier.clone());
        peer_ctrl.state.lock().unwrap().wake_tuning_barrier = Some(tune_barrier.clone());

        let (root_stream, peer_stream) = crate::execution::rank_stream::test_pair().unwrap();
        let pc = peer_ctrl.clone();
        let sc: Arc<dyn SleepController> = Arc::new(DeferredSleep(Mutex::new(SleepStatus::default())));
        let peer_thread = thread::spawn(move || {
            serve_rank_with_controllers_inner(
                peer_stream,
                1,
                2,
                PeerGraphLeases::new(None, Vec::new()),
                MockEngine::new(peer_manifest, pc),
                Some(sc),
                None,
            )
        });
        let lc = local_ctrl.clone();
        let mut coord = ParallelCoordinator::new_with(
            local_manifest,
            vec![root_stream],
            move |m| Ok(MockEngine::new(m, lc)),
        )
        .unwrap();
        coord.sleep_peers(SleepLevel::Level1, Duration::from_secs(5)).unwrap();
        coord.wake_peers(SleepLevel::Level1, Duration::from_secs(5)).unwrap();
        rank0_async_fault.store(true, AtomicOrdering::Release);

        let err = coord.replay_wake_tuning(Duration::from_secs(30)).unwrap_err();
        assert!(err.to_string().contains("rank 0 local NVMe async transfer fault"), "{err}");
        assert!(coord.poison.is_some());
        let _ = coord.close();
        drop(coord);
        let _ = peer_thread.join().unwrap();
        assert!(
            peer_ctrl.state.lock().unwrap().wake_tuning_runs.is_empty(),
            "rank zero must reject local poison before broadcasting TUNE"
        );
        assert_eq!(
            tune_barrier.arrivals(),
            0,
            "rank zero must reject local poison before broadcasting TUNE"
        );
    }

    // 3. Expired deadline (Duration::ZERO before graph 0, and mid-sequence before graph 1) fails
    //    before broadcasting TUNE for the skipped graph.
    {
        let manifest = two_graph_async_transfer_tuning_manifest();
        let tune_barrier = TimedBarrier::new(2);
        let local_ctrl = MockControl::new();
        let peer_ctrl = MockControl::new();
        local_ctrl.state.lock().unwrap().wake_tuning_barrier = Some(tune_barrier.clone());
        peer_ctrl.state.lock().unwrap().wake_tuning_barrier = Some(tune_barrier.clone());

        let (root_stream, peer_stream) = crate::execution::rank_stream::test_pair().unwrap();
        let pm = manifest.clone();
        let pc = peer_ctrl.clone();
        let sc: Arc<dyn SleepController> = Arc::new(DeferredSleep(Mutex::new(SleepStatus::default())));
        let peer_thread = thread::spawn(move || {
            serve_rank_with_controllers_inner(
                peer_stream,
                1,
                2,
                PeerGraphLeases::new(None, Vec::new()),
                MockEngine::new(pm, pc),
                Some(sc),
                None,
            )
        });
        let lc = local_ctrl.clone();
        let mut coord = ParallelCoordinator::new_with(
            manifest,
            vec![root_stream],
            move |m| Ok(MockEngine::new(m, lc)),
        )
        .unwrap();
        coord.sleep_peers(SleepLevel::Level1, Duration::from_secs(5)).unwrap();
        coord.wake_peers(SleepLevel::Level1, Duration::from_secs(5)).unwrap();

        let err = coord.replay_wake_tuning(Duration::ZERO).unwrap_err();
        assert!(err.to_string().contains("aggregate completion deadline"), "{err}");
        assert!(coord.poison.is_some());
        let _ = coord.close();
        drop(coord);
        let _ = peer_thread.join().unwrap();
        assert!(
            peer_ctrl.state.lock().unwrap().wake_tuning_runs.is_empty(),
            "rank zero must reject local poison before broadcasting TUNE"
        );
        assert_eq!(
            tune_barrier.arrivals(),
            0,
            "rank zero must reject local poison before broadcasting TUNE"
        );
    }
    {
        let manifest = two_graph_async_transfer_tuning_manifest();
        let tune_barrier = TimedBarrier::new(2);
        let local_ctrl = MockControl::new();
        let peer_ctrl = MockControl::new();
        local_ctrl.state.lock().unwrap().wake_tuning_barrier = Some(tune_barrier.clone());
        local_ctrl.state.lock().unwrap().wake_tuning_delay_on_graph =
            Some((0, Duration::from_millis(45)));
        peer_ctrl.state.lock().unwrap().wake_tuning_barrier = Some(tune_barrier.clone());

        let (root_stream, peer_stream) = crate::execution::rank_stream::test_pair().unwrap();
        let pm = manifest.clone();
        let pc = peer_ctrl.clone();
        let sc: Arc<dyn SleepController> = Arc::new(DeferredSleep(Mutex::new(SleepStatus::default())));
        let peer_thread = thread::spawn(move || {
            serve_rank_with_controllers_inner(
                peer_stream,
                1,
                2,
                PeerGraphLeases::new(None, Vec::new()),
                MockEngine::new(pm, pc),
                Some(sc),
                None,
            )
        });
        let lc = local_ctrl.clone();
        let mut coord = ParallelCoordinator::new_with(
            manifest,
            vec![root_stream],
            move |m| Ok(MockEngine::new(m, lc)),
        )
        .unwrap();
        coord.sleep_peers(SleepLevel::Level1, Duration::from_secs(5)).unwrap();
        coord.wake_peers(SleepLevel::Level1, Duration::from_secs(5)).unwrap();

        let err = coord
            .replay_wake_tuning(Duration::from_millis(25))
            .unwrap_err();
        assert!(err.to_string().contains("aggregate completion deadline"), "{err}");
        assert!(coord.poison.is_some());
        let _ = coord.close();
        drop(coord);
        let _ = peer_thread.join().unwrap();
        assert_eq!(peer_ctrl.state.lock().unwrap().wake_tuning_runs, vec![0]);
        assert_eq!(tune_barrier.arrivals(), 2);
    }

    // 4. Local-only executor poison is rejected before broadcasting TUNE, and submit_step mirrors
    //    local validation poison into ParallelCoordinator::poison.
    {
        let manifest = two_graph_async_transfer_tuning_manifest();
        let tune_barrier = TimedBarrier::new(2);
        let local_ctrl = MockControl::new();
        let peer_ctrl = MockControl::new();
        local_ctrl.state.lock().unwrap().wake_tuning_barrier = Some(tune_barrier.clone());
        peer_ctrl.state.lock().unwrap().wake_tuning_barrier = Some(tune_barrier.clone());

        let (root_stream, peer_stream) = crate::execution::rank_stream::test_pair().unwrap();
        let pm = manifest.clone();
        let pc = peer_ctrl.clone();
        let sc: Arc<dyn SleepController> = Arc::new(DeferredSleep(Mutex::new(SleepStatus::default())));
        let peer_thread = thread::spawn(move || {
            serve_rank_with_controllers_inner(
                peer_stream,
                1,
                2,
                PeerGraphLeases::new(None, Vec::new()),
                MockEngine::new(pm, pc),
                Some(sc),
                None,
            )
        });
        let lc = local_ctrl.clone();
        let mut coord = ParallelCoordinator::new_with(
            manifest,
            vec![root_stream],
            move |m| Ok(MockEngine::new(m, lc)),
        )
        .unwrap();
        coord.sleep_peers(SleepLevel::Level1, Duration::from_secs(5)).unwrap();
        coord.wake_peers(SleepLevel::Level1, Duration::from_secs(5)).unwrap();
        local_ctrl.state.lock().unwrap().poison = Some(invalid("pre-existing local rank 0 poison"));

        let err = coord.replay_wake_tuning(Duration::from_secs(30)).unwrap_err();
        assert!(
            err.to_string().contains("pre-existing local rank 0 poison"),
            "{err}"
        );
        assert!(coord.poison.is_some());
        let _ = coord.close();
        drop(coord);
        let _ = peer_thread.join().unwrap();
        assert!(
            peer_ctrl.state.lock().unwrap().wake_tuning_runs.is_empty(),
            "rank zero must reject local poison before broadcasting TUNE"
        );
        assert_eq!(
            tune_barrier.arrivals(),
            0,
            "rank zero must reject local poison before broadcasting TUNE"
        );
    }
    {
        let rank0_async_fault = Arc::new(AtomicBool::new(false));
        let rank0_async_flag = rank0_async_fault.clone();
        let mut local_manifest = two_graph_async_transfer_tuning_manifest();
        local_manifest.async_transfers = Some(AsyncTransferHealth::new(Arc::new(move || {
            if rank0_async_flag.load(AtomicOrdering::Acquire) {
                Err(invalid("local async transfer poisoned during validate_submission_step"))
            } else {
                Ok(())
            }
        })));
        let peer_manifest = two_graph_async_transfer_tuning_manifest();
        let local_ctrl = MockControl::new();
        let peer_ctrl = MockControl::new();
        let (root_stream, peer_stream) = crate::execution::rank_stream::test_pair().unwrap();
        let pc = peer_ctrl.clone();
        let peer_thread = thread::spawn(move || {
            serve_rank_with(
                peer_stream,
                1,
                2,
                PeerGraphLeases::new(None, Vec::new()),
                MockEngine::new(peer_manifest, pc),
            )
        });
        let lc = local_ctrl.clone();
        let mut coord = ParallelCoordinator::new_with(
            local_manifest,
            vec![root_stream],
            move |m| Ok(MockEngine::new(m, lc)),
        )
        .unwrap();
        rank0_async_fault.store(true, AtomicOrdering::Release);
        let err = coord.submit(0, &[], false).unwrap_err();
        assert!(
            err.to_string()
                .contains("local async transfer poisoned during validate_submission_step"),
            "{err}"
        );
        assert!(
            coord.poison.is_some(),
            "submit_step must mirror local validation poison into ParallelCoordinator::poison"
        );
        let _ = coord.close();
        drop(coord);
        let _ = peer_thread.join().unwrap();
    }
}

#[test]
fn wire_layout_and_peer_sleep_enforce_async_transfers_agreement() {
    use crate::error::AdmissionError;
    use crate::execution::{SleepController, SleepLevel, SleepOutcome, SleepStatus, WakeOutcome};

    // 1. Ranks disagreeing on async_transfers presence or channel count fail HELLO layout check.
    let mut with_async = two_graph_async_transfer_tuning_manifest();
    with_async.async_transfer_channels = 2;
    let mut without_async = two_graph_async_transfer_tuning_manifest();
    without_async.async_transfers = None;
    without_async.async_transfer_channels = 0;
    let mut diff_channels = two_graph_async_transfer_tuning_manifest();
    diff_channels.async_transfer_channels = 1;

    assert_ne!(wire::layout(&with_async), wire::layout(&without_async));
    assert_ne!(wire::layout(&with_async), wire::layout(&diff_channels));

    // 2. Peer whose SleepController does not defer wake tuning rejects SLEEP on an async_transfers core.
    struct NonDeferredSleep;
    impl SleepController for NonDeferredSleep {
        fn validate(&self, _level: SleepLevel) -> Result<()> {
            Ok(())
        }
        fn sleep(&self, _level: SleepLevel) -> Result<SleepOutcome> {
            unreachable!("must reject before mutating sleep state")
        }
        fn wake(&self) -> Result<WakeOutcome> {
            unreachable!("must reject before mutating wake state")
        }
        fn status(&self) -> SleepStatus {
            SleepStatus::default()
        }
    }

    let manifest = two_graph_async_transfer_tuning_manifest();
    let local_ctrl = MockControl::new();
    let peer_ctrl = MockControl::new();
    let (root_stream, peer_stream) = crate::execution::rank_stream::test_pair().unwrap();
    let pm = manifest.clone();
    let pc = peer_ctrl.clone();
    let sc: Arc<dyn SleepController> = Arc::new(NonDeferredSleep);
    let peer_thread = thread::spawn(move || {
        serve_rank_with_controllers_inner(
            peer_stream,
            1,
            2,
            PeerGraphLeases::new(None, Vec::new()),
            MockEngine::new(pm, pc),
            Some(sc),
            None,
        )
    });
    let lc = local_ctrl.clone();
    let mut coord = ParallelCoordinator::new_with(
        manifest.clone(),
        vec![root_stream],
        move |m| Ok(MockEngine::new(m, lc)),
    )
    .unwrap();
    let err = coord.validate_peers_sleep(SleepLevel::Level1).unwrap_err();
    assert!(
        matches!(err, Error::Admission(AdmissionError::Invalid(_))),
        "expected AdmissionError::Invalid when peer controller does not defer wake tuning, got {err:?}"
    );
    let shutdown0 = coord.close();
    drop(coord);
    assert!(shutdown0.drained && shutdown0.error.is_none());
    let shutdown1 = peer_thread.join().unwrap();
    assert!(shutdown1.drained && shutdown1.error.is_none());
}

struct MockPeerResizeController {
    max_pages: u32,
    resizable_end: u32,
    granule_pages: u32,
    min_pages: u32,
    page_bytes: u64,
    active_pages: Mutex<u32>,
    fail_next_resize: Mutex<Option<Error>>,
    wrong_active_reply: Mutex<Option<u32>>,
    wrong_align_reply: Mutex<Option<u32>>,
    calls: Mutex<Vec<u32>>,
}

impl MockPeerResizeController {
    fn new(max_pages: u32, granule_pages: u32, min_pages: u32, page_bytes: u64) -> Self {
        Self {
            max_pages,
            resizable_end: max_pages,
            granule_pages,
            min_pages,
            page_bytes,
            active_pages: Mutex::new(max_pages),
            fail_next_resize: Mutex::new(None),
            wrong_active_reply: Mutex::new(None),
            wrong_align_reply: Mutex::new(None),
            calls: Mutex::new(Vec::new()),
        }
    }

    fn active(&self) -> u32 {
        *self.active_pages.lock().unwrap()
    }
}

impl crate::execution::SleepController for MockPeerResizeController {
    fn validate(&self, _level: crate::execution::SleepLevel) -> Result<()> {
        Ok(())
    }

    fn sleep(
        &self,
        level: crate::execution::SleepLevel,
    ) -> Result<crate::execution::SleepOutcome> {
        Ok(crate::execution::SleepOutcome {
            level: level.as_u8(),
            ..Default::default()
        })
    }

    fn wake(&self) -> Result<crate::execution::WakeOutcome> {
        Ok(crate::execution::WakeOutcome::default())
    }

    fn status(&self) -> crate::execution::SleepStatus {
        crate::execution::SleepStatus::default()
    }

    fn cache_capacity_geometry(&self) -> Option<crate::execution::CacheCapacityVmmGeometry> {
        let active = *self.active_pages.lock().unwrap();
        Some(crate::execution::CacheCapacityVmmGeometry {
            max_device_pages: self.max_pages,
            resizable_device_end: self.resizable_end,
            active_device_pages: active,
            page_bytes: self.page_bytes,
            granule_pages: self.granule_pages,
            min_device_pages: self.min_pages,
            max_device_bytes: u64::from(self.max_pages) * self.page_bytes,
            active_device_bytes: u64::from(active) * self.page_bytes,
        })
    }

    fn align_cache_capacity_pages(&self, target_device_pages: u32) -> Result<u32> {
        if let Some(forced) = self.wrong_align_reply.lock().unwrap().take() {
            return Ok(forced);
        }
        let clamped = target_device_pages.max(self.min_pages);
        let aligned = clamped
            .div_ceil(self.granule_pages)
            .saturating_mul(self.granule_pages)
            .min(self.max_pages);
        Ok(aligned)
    }

    fn resize_device_kv(
        &self,
        target_device_pages: u32,
    ) -> Result<crate::execution::CacheResizeVmmOutcome> {
        self.calls.lock().unwrap().push(target_device_pages);
        if let Some(err) = self.fail_next_resize.lock().unwrap().take() {
            return Err(err);
        }
        let mut active = self.active_pages.lock().unwrap();
        let prev = *active;
        *active = target_device_pages;
        let reported = self
            .wrong_active_reply
            .lock()
            .unwrap()
            .take()
            .unwrap_or(target_device_pages);
        Ok(crate::execution::CacheResizeVmmOutcome {
            active_device_pages: reported,
            active_device_bytes: u64::from(target_device_pages) * self.page_bytes,
            reclaimed_bytes: u64::from(prev.saturating_sub(target_device_pages)) * self.page_bytes,
            restored_bytes: u64::from(target_device_pages.saturating_sub(prev)) * self.page_bytes,
        })
    }
}

#[test]
fn peer_resize_kv_query_align_shrink_grow_and_resumes_steps() {
    let manifest = pipelined_manifest();
    let local_ctrl = MockControl::new();
    let peer1_ctrl = MockControl::new();
    let peer2_ctrl = MockControl::new();
    let resize1 = Arc::new(MockPeerResizeController::new(64, 8, 8, 2 << 20));
    let resize2 = Arc::new(MockPeerResizeController::new(64, 12, 12, 4 << 20));
    let (r1, p1) = crate::execution::rank_stream::test_pair().unwrap();
    let (r2, p2) = crate::execution::rank_stream::test_pair().unwrap();

    let pm1 = manifest.clone();
    let pc1 = peer1_ctrl.clone();
    let sc1: Arc<dyn crate::execution::SleepController> = resize1.clone();
    let t1 = thread::spawn(move || {
        serve_rank_with_controllers_inner(
            p1,
            1,
            3,
            PeerGraphLeases::new(None, Vec::new()),
            MockEngine::new(pm1, pc1),
            Some(sc1),
            None,
        )
    });
    let pm2 = manifest.clone();
    let pc2 = peer2_ctrl.clone();
    let sc2: Arc<dyn crate::execution::SleepController> = resize2.clone();
    let t2 = thread::spawn(move || {
        serve_rank_with_controllers_inner(
            p2,
            2,
            3,
            PeerGraphLeases::new(None, Vec::new()),
            MockEngine::new(pm2, pc2),
            Some(sc2),
            None,
        )
    });
    let lc = local_ctrl.clone();
    let mut coord = ParallelCoordinator::new_with(manifest.clone(), vec![r1, r2], move |m| {
        Ok(MockEngine::new(m, lc))
    })
    .unwrap();

    let geoms = coord.query_peers_cache_capacity().unwrap();
    assert_eq!(geoms.len(), 2);
    assert_eq!(geoms[0].unwrap().granule_pages, 8);
    assert_eq!(geoms[0].unwrap().page_bytes, 2 << 20);
    assert_eq!(geoms[1].unwrap().granule_pages, 12);
    assert_eq!(geoms[1].unwrap().page_bytes, 4 << 20);

    // Alignment takes max across peers and sums mapped bytes at each peer's aligned ceiling.
    assert_eq!(coord.align_peers_cache_capacity(10).unwrap().0, 16);
    assert_eq!(
        coord.align_peers_cache_capacity(24).unwrap(),
        (24, 24 * (6 << 20))
    );

    let shrunk = coord
        .resize_kv_peers(24, 64, Duration::from_secs(30))
        .unwrap();
    assert_eq!(shrunk.active_device_pages, 24);
    assert_eq!(shrunk.active_device_bytes, 24 * (6 << 20));
    assert_eq!(shrunk.reclaimed_bytes, 40 * (6 << 20));
    assert_eq!(shrunk.restored_bytes, 0);
    assert_eq!(resize1.active(), 24);
    assert_eq!(resize2.active(), 24);

    // Execute a graph step while shrunk to confirm peer streams remain live.
    assert_eq!(coord.submit(0, &[], false).unwrap(), Some(Fence(1)));
    while local_ctrl.state.lock().unwrap().submitted.is_empty() {
        assert!(coord.poll().unwrap().is_none());
        thread::sleep(Duration::from_millis(1));
    }
    peer1_ctrl.wait_submitted(1);
    peer2_ctrl.wait_submitted(1);
    local_ctrl.complete_frame(default_completion(&manifest, Fence(1), 0, 100));
    peer1_ctrl.complete_frame(default_completion(&manifest, Fence(1), 0, 200));
    peer2_ctrl.complete_frame(default_completion(&manifest, Fence(1), 0, 300));
    assert_eq!(poll_until_some(&mut coord).fence, Fence(1));

    let grown = coord
        .resize_kv_peers(64, 24, Duration::from_secs(30))
        .unwrap();
    assert_eq!(grown.active_device_pages, 64);
    assert_eq!(grown.active_device_bytes, 64 * (6 << 20));
    assert_eq!(grown.reclaimed_bytes, 0);
    assert_eq!(grown.restored_bytes, 40 * (6 << 20));
    assert_eq!(resize1.active(), 64);
    assert_eq!(resize2.active(), 64);

    assert_eq!(coord.submit(0, &[], false).unwrap(), Some(Fence(2)));
    while local_ctrl.state.lock().unwrap().submitted.len() < 2 {
        assert!(coord.poll().unwrap().is_none());
        thread::sleep(Duration::from_millis(1));
    }
    peer1_ctrl.wait_submitted(2);
    peer2_ctrl.wait_submitted(2);
    local_ctrl.complete_frame(default_completion(&manifest, Fence(2), 0, 100));
    peer1_ctrl.complete_frame(default_completion(&manifest, Fence(2), 0, 200));
    peer2_ctrl.complete_frame(default_completion(&manifest, Fence(2), 0, 300));
    assert_eq!(poll_until_some(&mut coord).fence, Fence(2));

    let shutdown0 = coord.close();
    drop(coord);
    assert!(shutdown0.drained && shutdown0.error.is_none());
    assert!(t1.join().unwrap().drained);
    assert!(t2.join().unwrap().drained);
}

#[test]
fn peer_resize_kv_partial_grow_oom_rolls_back_and_keeps_coordinator_healthy() {
    let manifest = pipelined_manifest();
    let local_ctrl = MockControl::new();
    let peer1_ctrl = MockControl::new();
    let peer2_ctrl = MockControl::new();
    let resize1 = Arc::new(MockPeerResizeController::new(64, 8, 8, 2 << 20));
    let resize2 = Arc::new(MockPeerResizeController::new(64, 8, 8, 2 << 20));
    let (r1, p1) = crate::execution::rank_stream::test_pair().unwrap();
    let (r2, p2) = crate::execution::rank_stream::test_pair().unwrap();

    let pm1 = manifest.clone();
    let pc1 = peer1_ctrl.clone();
    let sc1: Arc<dyn crate::execution::SleepController> = resize1.clone();
    let t1 = thread::spawn(move || {
        serve_rank_with_controllers_inner(
            p1,
            1,
            3,
            PeerGraphLeases::new(None, Vec::new()),
            MockEngine::new(pm1, pc1),
            Some(sc1),
            None,
        )
    });
    let pm2 = manifest.clone();
    let pc2 = peer2_ctrl.clone();
    let sc2: Arc<dyn crate::execution::SleepController> = resize2.clone();
    let t2 = thread::spawn(move || {
        serve_rank_with_controllers_inner(
            p2,
            2,
            3,
            PeerGraphLeases::new(None, Vec::new()),
            MockEngine::new(pm2, pc2),
            Some(sc2),
            None,
        )
    });
    let lc = local_ctrl.clone();
    let mut coord = ParallelCoordinator::new_with(manifest.clone(), vec![r1, r2], move |m| {
        Ok(MockEngine::new(m, lc))
    })
    .unwrap();

    coord
        .resize_kv_peers(24, 64, Duration::from_secs(30))
        .unwrap();
    *resize2.fail_next_resize.lock().unwrap() = Some(Error::admission(
        AdmissionError::Capacity,
        "peer 2 VRAM OOM during KV cache grow",
    ));
    let err = coord
        .resize_kv_peers(64, 24, Duration::from_secs(30))
        .unwrap_err();
    assert!(
        matches!(err, Error::Admission(AdmissionError::Capacity(_))),
        "{err:?}"
    );
    assert!(coord.poison.is_none());
    assert_eq!(resize1.active(), 24, "peer 1 must roll back to 24 pages");
    assert_eq!(resize2.active(), 24, "peer 2 must stay at 24 pages");

    // Retry succeeds and step execution remains healthy.
    let grown = coord
        .resize_kv_peers(64, 24, Duration::from_secs(30))
        .unwrap();
    assert_eq!(grown.active_device_pages, 64);
    assert_eq!(resize1.active(), 64);
    assert_eq!(resize2.active(), 64);

    let shutdown0 = coord.close();
    drop(coord);
    assert!(shutdown0.drained && shutdown0.error.is_none());
    assert!(t1.join().unwrap().drained);
    assert!(t2.join().unwrap().drained);
}

#[test]
fn peer_resize_kv_mismatched_reply_or_downward_align_poisons_coordinator() {
    for downward_align in [true, false] {
        let manifest = pipelined_manifest();
        let local_ctrl = MockControl::new();
        let peer_ctrl = MockControl::new();
        let resize = Arc::new(MockPeerResizeController::new(64, 8, 8, 2 << 20));
        if downward_align {
            *resize.wrong_align_reply.lock().unwrap() = Some(16);
        } else {
            *resize.wrong_active_reply.lock().unwrap() = Some(32);
        }
        let (r1, p1) = crate::execution::rank_stream::test_pair().unwrap();
        let pm = manifest.clone();
        let pc = peer_ctrl.clone();
        let sc: Arc<dyn crate::execution::SleepController> = resize.clone();
        let t1 = thread::spawn(move || {
            serve_rank_with_controllers_inner(
                p1,
                1,
                2,
                PeerGraphLeases::new(None, Vec::new()),
                MockEngine::new(pm, pc),
                Some(sc),
                None,
            )
        });
        let lc = local_ctrl.clone();
        let mut coord = ParallelCoordinator::new_with(manifest.clone(), vec![r1], move |m| {
            Ok(MockEngine::new(m, lc))
        })
        .unwrap();

        let err = if downward_align {
            coord.align_peers_cache_capacity(24).expect_err(
                "coordinator must poison when a peer aligns KV cache target downward",
            )
        } else {
            coord
                .resize_kv_peers(24, 64, Duration::from_secs(30))
                .expect_err(
                    "coordinator must poison when a peer reports active_device_pages != target_pages",
                )
        };
        assert!(matches!(err, Error::Execution(_)), "{err:?}");
        assert!(
            coord.poison.is_some(),
            "protocol invariant violation must poison coordinator"
        );
        let _ = coord.close();
        drop(coord);
        let _ = t1.join().unwrap();
    }
}

#[test]
fn peer_resize_kv_without_sleep_controller_fails_recoverable_without_poison() {
    let manifest = pipelined_manifest();
    let local_ctrl = MockControl::new();
    let peer_ctrl = MockControl::new();
    let (r1, p1) = crate::execution::rank_stream::test_pair().unwrap();
    let pm = manifest.clone();
    let pc = peer_ctrl.clone();
    let t1 = thread::spawn(move || {
        serve_rank_with_controllers_inner(
            p1,
            1,
            2,
            PeerGraphLeases::new(None, Vec::new()),
            MockEngine::new(pm, pc),
            None,
            None,
        )
    });
    let lc = local_ctrl.clone();
    let mut coord = ParallelCoordinator::new_with(manifest.clone(), vec![r1], move |m| {
        Ok(MockEngine::new(m, lc))
    })
    .unwrap();

    assert_eq!(coord.query_peers_cache_capacity().unwrap(), vec![None]);
    let align_err = coord.align_peers_cache_capacity(24).unwrap_err();
    assert!(
        matches!(align_err, Error::Admission(AdmissionError::Feature(_))),
        "{align_err:?}"
    );
    let exec_err = coord
        .resize_kv_peers(24, 64, Duration::from_secs(30))
        .unwrap_err();
    assert!(
        matches!(exec_err, Error::Admission(AdmissionError::Feature(_))),
        "{exec_err:?}"
    );
    assert!(coord.poison.is_none());

    let shutdown0 = coord.close();
    drop(coord);
    assert!(shutdown0.drained && shutdown0.error.is_none());
    let shutdown1 = t1.join().unwrap();
    assert!(shutdown1.drained && shutdown1.error.is_none());
}

#[test]
fn peer_apply_adapter_aggregates_rolls_back_on_partial_rejection_and_resets_on_level2_wake() {
    use crate::execution::{
        AdapterCohort, AdapterController, AdapterDescriptor, AdapterSpec, AdapterSwitchOutcome,
        ResolvedAdapter, SleepController, SleepLevel, SleepOutcome, WakeOutcome,
    };

    struct MockPeerAdapter {
        active: Mutex<AdapterCohort>,
        reject_core: Option<[u8; 32]>,
        reloaded: u64,
        phases: usize,
        restored_notes: std::sync::atomic::AtomicUsize,
    }

    impl AdapterController for MockPeerAdapter {
        fn list_adapters(&self) -> Result<Vec<AdapterDescriptor>> {
            Ok(Vec::new())
        }
        fn resolve_cohort(&self, _requested: &[AdapterSpec]) -> Result<AdapterCohort> {
            Ok(AdapterCohort::base())
        }
        fn active_cohort(&self) -> AdapterCohort {
            self.active.lock().unwrap().clone()
        }
        fn apply_cohort(&self, target: &AdapterCohort) -> Result<AdapterSwitchOutcome> {
            if let Some(reject) = self.reject_core
                && target.entries().iter().any(|e| e.core_id == reject)
            {
                return Err(Error::admission(
                    AdmissionError::Invalid,
                    "simulated peer missing adapter core",
                ));
            }
            let mut active = self.active.lock().unwrap();
            let switched = *active != *target;
            let restored_base = switched && !active.is_base();
            *active = target.clone();
            Ok(AdapterSwitchOutcome {
                switched,
                restored_base,
                reloaded_bytes: if restored_base { self.reloaded } else { 0 },
                phases_executed: if target.is_base() { 0 } else { self.phases },
                elapsed_ms: 0.1,
            })
        }
        fn note_base_weights_restored(&self) {
            *self.active.lock().unwrap() = AdapterCohort::base();
            self.restored_notes
                .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        }
    }

    struct MockPeerSleep;
    impl SleepController for MockPeerSleep {
        fn status(&self) -> crate::execution::SleepStatus {
            crate::execution::SleepStatus::default()
        }
        fn validate(&self, _level: SleepLevel) -> Result<()> {
            Ok(())
        }
        fn sleep(&self, level: SleepLevel) -> Result<SleepOutcome> {
            Ok(SleepOutcome {
                level: level.as_u8(),
                reclaimed_bytes: 0,
                kept_mapped_bytes: 0,
                host_backup_bytes: 0,
            })
        }
        fn wake(&self) -> Result<WakeOutcome> {
            Ok(WakeOutcome { restored_bytes: 0 })
        }
    }

    let cohort_a = AdapterCohort::from_resolved(vec![ResolvedAdapter {
        id: "a".into(),
        adapter_name: "a".into(),
        core_id: [0x11; 32],
        scale: 0.75,
    }])
    .unwrap();
    let cohort_b = AdapterCohort::from_resolved(vec![ResolvedAdapter {
        id: "b".into(),
        adapter_name: "b".into(),
        core_id: [0x22; 32],
        scale: 1.0,
    }])
    .unwrap();

    let manifest = pipelined_manifest();
    let local_ctrl = MockControl::new();
    let (r1, p1) = crate::execution::rank_stream::test_pair().unwrap();
    let (r2, p2) = crate::execution::rank_stream::test_pair().unwrap();

    let peer1_adapter = Arc::new(MockPeerAdapter {
        active: Mutex::new(AdapterCohort::base()),
        reject_core: None,
        reloaded: 4096,
        phases: 3,
        restored_notes: std::sync::atomic::AtomicUsize::new(0),
    });
    let peer2_adapter = Arc::new(MockPeerAdapter {
        active: Mutex::new(AdapterCohort::base()),
        reject_core: Some([0x22; 32]),
        reloaded: 8192,
        phases: 5,
        restored_notes: std::sync::atomic::AtomicUsize::new(0),
    });

    let m1 = manifest.clone();
    let a1: Arc<dyn AdapterController> = peer1_adapter.clone();
    let s1: Arc<dyn SleepController> = Arc::new(MockPeerSleep);
    let t1 = thread::spawn(move || {
        serve_rank_with_controllers_inner(
            p1,
            1,
            3,
            PeerGraphLeases::new(None, Vec::new()),
            MockEngine::new(m1, MockControl::new()),
            Some(s1),
            Some(a1),
        )
    });
    let m2 = manifest.clone();
    let a2: Arc<dyn AdapterController> = peer2_adapter.clone();
    let s2: Arc<dyn SleepController> = Arc::new(MockPeerSleep);
    let t2 = thread::spawn(move || {
        serve_rank_with_controllers_inner(
            p2,
            2,
            3,
            PeerGraphLeases::new(None, Vec::new()),
            MockEngine::new(m2, MockControl::new()),
            Some(s2),
            Some(a2),
        )
    });

    let lc = local_ctrl.clone();
    let mut coord = ParallelCoordinator::new_with(manifest, vec![r1, r2], move |m| {
        Ok(MockEngine::new(m, lc))
    })
    .unwrap();

    // 1. Applying cohort A across both peers aggregates phases and leaves both on cohort A.
    let out = coord
        .apply_adapter_peers(&cohort_a, Duration::from_secs(30))
        .unwrap();
    assert!(out.switched);
    assert_eq!(out.phases_executed, 8);
    assert_eq!(peer1_adapter.active_cohort(), cohort_a);
    assert_eq!(peer2_adapter.active_cohort(), cohort_a);

    // 2. Applying cohort B fails recoverably on peer 2 after peer 1 switched -> coordinator rolls
    //    both peers back to Base without poisoning.
    let err = coord
        .apply_adapter_peers(&cohort_b, Duration::from_secs(30))
        .unwrap_err();
    assert!(matches!(err, Error::Admission(AdmissionError::Invalid(_))));
    assert!(coord.poison.is_none());
    assert_eq!(peer1_adapter.active_cohort(), AdapterCohort::base());
    assert_eq!(peer2_adapter.active_cohort(), AdapterCohort::base());

    // 3. Switch back to cohort A, then Level-2 sleep + wake notifies peer adapter controllers.
    coord
        .apply_adapter_peers(&cohort_a, Duration::from_secs(30))
        .unwrap();
    coord
        .sleep_peers(SleepLevel::Level2, Duration::from_secs(30))
        .unwrap();
    coord
        .wake_peers(SleepLevel::Level2, Duration::from_secs(30))
        .unwrap();
    assert_eq!(peer1_adapter.active_cohort(), AdapterCohort::base());
    assert_eq!(peer2_adapter.active_cohort(), AdapterCohort::base());
    assert_eq!(
        peer1_adapter
            .restored_notes
            .load(std::sync::atomic::Ordering::SeqCst),
        1
    );
    assert_eq!(
        peer2_adapter
            .restored_notes
            .load(std::sync::atomic::Ordering::SeqCst),
        1
    );

    let shutdown0 = coord.close();
    drop(coord);
    assert!(shutdown0.drained && shutdown0.error.is_none());
    let shutdown1 = t1.join().unwrap();
    let shutdown2 = t2.join().unwrap();
    assert!(shutdown1.drained && shutdown1.error.is_none());
    assert!(shutdown2.drained && shutdown2.error.is_none());
}

#[test]
fn peer_apply_adapter_non_base_all_reject_rolls_peers_back_to_base_and_drain_poisons() {
    use crate::execution::{
        AdapterCohort, AdapterController, AdapterDescriptor, AdapterSpec, AdapterSwitchOutcome,
        ResolvedAdapter,
    };

    struct RejectingPeerAdapter {
        active: Mutex<AdapterCohort>,
        reject_core: Mutex<Option<[u8; 32]>>,
        fail_drain: std::sync::atomic::AtomicBool,
    }

    impl AdapterController for RejectingPeerAdapter {
        fn list_adapters(&self) -> Result<Vec<AdapterDescriptor>> {
            Ok(Vec::new())
        }
        fn resolve_cohort(&self, _requested: &[AdapterSpec]) -> Result<AdapterCohort> {
            Ok(AdapterCohort::base())
        }
        fn active_cohort(&self) -> AdapterCohort {
            self.active.lock().unwrap().clone()
        }
        fn apply_cohort(&self, target: &AdapterCohort) -> Result<AdapterSwitchOutcome> {
            if self
                .fail_drain
                .swap(false, std::sync::atomic::Ordering::AcqRel)
            {
                return Err(Error::execution(
                    crate::ExecutionError::Drain,
                    "simulated unpoisoned drain error",
                ));
            }
            if let Some(reject) = *self.reject_core.lock().unwrap()
                && target.entries().iter().any(|e| e.core_id == reject)
            {
                return Err(Error::admission(
                    AdmissionError::Invalid,
                    "simulated missing adapter core",
                ));
            }
            let mut active = self.active.lock().unwrap();
            let switched = *active != *target;
            let restored_base = switched && !active.is_base();
            *active = target.clone();
            Ok(AdapterSwitchOutcome {
                switched,
                restored_base,
                reloaded_bytes: 0,
                phases_executed: usize::from(!target.is_base()),
                elapsed_ms: 0.1,
            })
        }
        fn note_base_weights_restored(&self) {
            *self.active.lock().unwrap() = AdapterCohort::base();
        }
    }

    let cohort_a = AdapterCohort::from_resolved(vec![ResolvedAdapter {
        id: "a".into(),
        adapter_name: "a".into(),
        core_id: [0x11; 32],
        scale: 1.0,
    }])
    .unwrap();
    let cohort_b = AdapterCohort::from_resolved(vec![ResolvedAdapter {
        id: "b".into(),
        adapter_name: "b".into(),
        core_id: [0x22; 32],
        scale: 1.0,
    }])
    .unwrap();

    // 1. 2-host cluster on cohort_a: peer 1 rejects cohort_b pre-load (any_applied == false).
    //    Coordinator must still send APPLY_ADAPTER(Base) so peer 1 converges to Base with rank 0.
    let manifest = pipelined_manifest();
    let (r1, p1) = crate::execution::rank_stream::test_pair().unwrap();
    let peer1_adapter = Arc::new(RejectingPeerAdapter {
        active: Mutex::new(AdapterCohort::base()),
        reject_core: Mutex::new(Some([0x22; 32])),
        fail_drain: std::sync::atomic::AtomicBool::new(false),
    });
    let m1 = manifest.clone();
    let a1: Arc<dyn AdapterController> = peer1_adapter.clone();
    let t1 = thread::spawn(move || {
        serve_rank_with_controllers_inner(
            p1,
            1,
            2,
            PeerGraphLeases::new(None, Vec::new()),
            MockEngine::new(m1, MockControl::new()),
            None,
            Some(a1),
        )
    });
    let mut coord = ParallelCoordinator::new_with(manifest.clone(), vec![r1], move |m| {
        Ok(MockEngine::new(m, MockControl::new()))
    })
    .unwrap();

    coord
        .apply_adapter_peers(&cohort_a, Duration::from_secs(30))
        .unwrap();
    assert_eq!(peer1_adapter.active_cohort(), cohort_a);

    let err = coord
        .apply_adapter_peers(&cohort_b, Duration::from_secs(30))
        .unwrap_err();
    assert!(matches!(err, Error::Admission(AdmissionError::Invalid(_))));
    assert!(coord.poison.is_none());
    assert_eq!(
        peer1_adapter.active_cohort(),
        AdapterCohort::base(),
        "peer must roll back to Base even when no peer applied cohort_b"
    );

    // 2. Peer ExecutionError::Drain is NEVER downgraded into recoverable AdmissionError::Capacity
    //    and poisons the coordinator immediately.
    peer1_adapter
        .fail_drain
        .store(true, std::sync::atomic::Ordering::Release);
    let fatal_err = coord
        .apply_adapter_peers(&cohort_a, Duration::from_secs(30))
        .unwrap_err();
    assert!(
        matches!(fatal_err, Error::Execution(_)),
        "expected fatal execution error on peer drain failure, got {fatal_err:?}"
    );
    assert!(coord.poison.is_some());

    let _ = coord.close();
    drop(coord);
    let shutdown1 = t1.join().unwrap();
    assert!(shutdown1.error.is_some());
}

#[test]
fn peer_level2_sleep_partial_rollback_reconciles_all_peers_to_base_and_poisons_on_restore_failure() {
    use crate::execution::{
        AdapterCohort, AdapterController, AdapterDescriptor, AdapterSpec, AdapterSwitchOutcome,
        ResolvedAdapter, SleepController, SleepLevel, SleepOutcome, SleepStatus, WakeOutcome,
    };
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    struct PartialPeerSleep {
        reject_sleep: AtomicBool,
        sleeping: Mutex<Option<SleepLevel>>,
    }

    impl SleepController for PartialPeerSleep {
        fn validate(&self, _level: SleepLevel) -> Result<()> {
            Ok(())
        }
        fn status(&self) -> SleepStatus {
            let level = *self.sleeping.lock().unwrap();
            SleepStatus {
                is_sleeping: level.is_some(),
                level: level.map(SleepLevel::as_u8),
                ..Default::default()
            }
        }
        fn sleep(&self, level: SleepLevel) -> Result<SleepOutcome> {
            if self.reject_sleep.load(Ordering::Acquire) {
                return Err(Error::admission(
                    AdmissionError::Capacity,
                    "simulated peer sleep admission rejection",
                ));
            }
            *self.sleeping.lock().unwrap() = Some(level);
            Ok(SleepOutcome {
                level: level.as_u8(),
                reclaimed_bytes: 1024,
                kept_mapped_bytes: 0,
                host_backup_bytes: 0,
            })
        }
        fn wake(&self) -> Result<WakeOutcome> {
            let prev = self.sleeping.lock().unwrap().take();
            Ok(WakeOutcome {
                restored_bytes: if prev.is_some() { 1024 } else { 0 },
            })
        }
    }

    struct TrackingPeerAdapter {
        active: Mutex<AdapterCohort>,
        restored_notes: AtomicUsize,
        fail_base_restore: AtomicBool,
    }

    impl AdapterController for TrackingPeerAdapter {
        fn list_adapters(&self) -> Result<Vec<AdapterDescriptor>> {
            Ok(Vec::new())
        }
        fn resolve_cohort(&self, _requested: &[AdapterSpec]) -> Result<AdapterCohort> {
            Ok(AdapterCohort::base())
        }
        fn active_cohort(&self) -> AdapterCohort {
            self.active.lock().unwrap().clone()
        }
        fn apply_cohort(&self, target: &AdapterCohort) -> Result<AdapterSwitchOutcome> {
            if target.is_base() && self.fail_base_restore.load(Ordering::Acquire) {
                return Err(Error::execution(
                    crate::ExecutionError::Worker,
                    "simulated peer base-weight restore failure",
                ));
            }
            let mut active = self.active.lock().unwrap();
            let switched = *active != *target;
            let restored_base = switched && !active.is_base();
            *active = target.clone();
            Ok(AdapterSwitchOutcome {
                switched,
                restored_base,
                reloaded_bytes: if switched { 4096 } else { 0 },
                phases_executed: usize::from(switched),
                elapsed_ms: 0.1,
            })
        }
        fn note_base_weights_restored(&self) {
            *self.active.lock().unwrap() = AdapterCohort::base();
            self.restored_notes.fetch_add(1, Ordering::AcqRel);
        }
    }

    let cohort_a = AdapterCohort::from_resolved(vec![ResolvedAdapter {
        id: "a".into(),
        adapter_name: "a".into(),
        core_id: [0x11; 32],
        scale: 1.0,
    }])
    .unwrap();

    let manifest = pipelined_manifest();
    let (r1, p1) = crate::execution::rank_stream::test_pair().unwrap();
    let (r2, p2) = crate::execution::rank_stream::test_pair().unwrap();

    let peer1_sleep = Arc::new(PartialPeerSleep {
        reject_sleep: AtomicBool::new(false),
        sleeping: Mutex::new(None),
    });
    let peer2_sleep = Arc::new(PartialPeerSleep {
        reject_sleep: AtomicBool::new(true),
        sleeping: Mutex::new(None),
    });
    let peer1_adapter = Arc::new(TrackingPeerAdapter {
        active: Mutex::new(AdapterCohort::base()),
        restored_notes: AtomicUsize::new(0),
        fail_base_restore: AtomicBool::new(false),
    });
    let peer2_adapter = Arc::new(TrackingPeerAdapter {
        active: Mutex::new(AdapterCohort::base()),
        restored_notes: AtomicUsize::new(0),
        fail_base_restore: AtomicBool::new(false),
    });

    let m1 = manifest.clone();
    let s1: Arc<dyn SleepController> = peer1_sleep.clone();
    let a1: Arc<dyn AdapterController> = peer1_adapter.clone();
    let t1 = thread::spawn(move || {
        serve_rank_with_controllers_inner(
            p1,
            1,
            3,
            PeerGraphLeases::new(None, Vec::new()),
            MockEngine::new(m1, MockControl::new()),
            Some(s1),
            Some(a1),
        )
    });
    let m2 = manifest.clone();
    let s2: Arc<dyn SleepController> = peer2_sleep.clone();
    let a2: Arc<dyn AdapterController> = peer2_adapter.clone();
    let t2 = thread::spawn(move || {
        serve_rank_with_controllers_inner(
            p2,
            2,
            3,
            PeerGraphLeases::new(None, Vec::new()),
            MockEngine::new(m2, MockControl::new()),
            Some(s2),
            Some(a2),
        )
    });

    let mut coord = ParallelCoordinator::new_with(manifest, vec![r1, r2], move |m| {
        Ok(MockEngine::new(m, MockControl::new()))
    })
    .unwrap();

    // 1. Level-1 partial sleep rollback preserves cohort_a on both peers (Level-1 wake restores
    //    host backups intact without wiping active adapters).
    coord
        .apply_adapter_peers(&cohort_a, Duration::from_secs(30))
        .unwrap();
    let l1_err = coord
        .sleep_peers(SleepLevel::Level1, Duration::from_secs(30))
        .unwrap_err();
    assert!(matches!(l1_err, Error::Admission(AdmissionError::Capacity(_))));
    assert!(coord.poison.is_none());
    assert_eq!(peer1_adapter.active_cohort(), cohort_a);
    assert_eq!(peer2_adapter.active_cohort(), cohort_a);

    // 2. Level-2 partial sleep rollback: peer 1 sleeps at Level 2 and wakes onto Base while peer 2
    //    rejected sleep on cohort_a. Coordinator must reconcile peer 2 onto Base without poisoning.
    let l2_err = coord
        .sleep_peers(SleepLevel::Level2, Duration::from_secs(30))
        .unwrap_err();
    assert!(matches!(l2_err, Error::Admission(AdmissionError::Capacity(_))));
    assert!(coord.poison.is_none());
    assert_eq!(peer1_adapter.restored_notes.load(Ordering::Acquire), 1);
    assert_eq!(peer2_adapter.restored_notes.load(Ordering::Acquire), 0);
    assert_eq!(
        peer1_adapter.active_cohort(),
        AdapterCohort::base(),
        "slept peer 1 must be on Base after Level-2 rollback"
    );
    assert_eq!(
        peer2_adapter.active_cohort(),
        AdapterCohort::base(),
        "un-slept peer 2 must be reconciled to Base after Level-2 partial sleep rollback"
    );

    // 3. Re-apply cohort_a and inject a Base-restore failure on peer 2 during Level-2 rollback ->
    //    coordinator must fail closed and poison rather than returning recoverable Admission.
    coord
        .apply_adapter_peers(&cohort_a, Duration::from_secs(30))
        .unwrap();
    peer2_adapter
        .fail_base_restore
        .store(true, Ordering::Release);
    let fatal_err = coord
        .sleep_peers(SleepLevel::Level2, Duration::from_secs(30))
        .unwrap_err();
    assert!(
        matches!(fatal_err, Error::Execution(_)),
        "failed Level-2 rollback adapter reconciliation must fail closed: {fatal_err:?}"
    );
    assert!(coord.poison.is_some());

    let _ = coord.close();
    drop(coord);
    let _ = t1.join().unwrap();
    let _ = t2.join().unwrap();
}
