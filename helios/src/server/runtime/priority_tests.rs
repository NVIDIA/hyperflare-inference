/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

use super::*;
use crate::scheduler::{PolicyConfig, PriorityConfig, ServiceTier};

fn enable_priority(worker: &mut Worker<'_>, max_interactive_burst: u32) {
    worker.scheduler.configure_policy(PolicyConfig {
        priority: PriorityConfig { enabled: true, max_interactive_burst },
        ..Default::default()
    }).unwrap();
}

fn prompt(id: u32, length: usize, service_tier: ServiceTier) -> Prompt {
    let mut prompt = Fixture::prompt_for(
        vec![id; length],
        1,
        PromptData {
            positions: (0..length).map(|n| [n as i64; 3]).collect(),
            vision_token_indices: vec![-1; length],
            ..Default::default()
        },
    );
    prompt.service_tier = service_tier;
    prompt
}

#[test]
fn priority_cold_storm_serves_interactive_first_and_ages_all_32_under_continuous_arrivals() {
    const BULK: usize = 32;
    let fixture = Fixture::new();
    let (runtime, receiver) = group_runtime(&fixture, BULK + fixture.config.limits.max_active);
    let mut worker = fixture.worker(receiver);
    worker.queue_capacity = BULK;
    enable_priority(&mut worker, 2);
    let mut bulk = runtime
        .generate_many(
            (0..BULK)
                .map(|i| prompt(10 + i as u32, 65, ServiceTier::Flex))
                .collect(),
        )
        .unwrap();
    let mut chat = runtime
        .generate(prompt(100, 7, ServiceTier::Standard))
        .unwrap();
    assert_eq!(worker.admit().unwrap(), ControlFlow::Continue(true));
    assert_eq!(worker.pending.len(), BULK);
    assert!(chat.admission.try_recv().unwrap().is_ok());
    assert!(bulk.iter_mut().all(|g| matches!(
        g.admission.try_recv(),
        Err(oneshot::error::TryRecvError::Empty)
    )));
    advance(&mut worker, GraphKind::Init, 1, None);
    advance(&mut worker, GraphKind::Prefill, 2, Some(1));
    assert_eq!(
        chat.first_token
            .as_mut()
            .unwrap()
            .try_recv()
            .unwrap()
            .unwrap(),
        0
    );
    assert_eq!(budget_events(&mut chat).0, [1]);
    drop(chat);
    worker.publish().unwrap();

    // Keep short requests competing for every release. Distinct token IDs make
    // every prompt cold. A bulk prompt requires Init and two separate chunks.
    let mut interactive = Vec::<Generation>::new();
    let mut admitted = 0;
    let mut reserved_skips = 0u64;
    let mut delivered = 0;
    for sequence in 3..=1536 {
        interactive.retain(|g| !g.events.is_closed());
        if interactive.len() < fixture.config.limits.max_active {
            interactive.push(
                runtime
                    .generate(prompt(100 + sequence as u32, 7, ServiceTier::Standard))
                    .unwrap(),
            );
        }
        let clock_before = worker.scheduler.admission_clock();
        let bulk_active_before = worker
            .active
            .iter()
            .filter_map(|slot| slot.as_ref())
            .filter(|active| active.incoming.prompt.service_tier == ServiceTier::Flex)
            .count();
        let _ = worker.admit().unwrap();
        let admitted_before = admitted;
        while admitted < BULK {
            match bulk[admitted].admission.try_recv() {
                Ok(result) => {
                    result.unwrap();
                    admitted += 1;
                }
                Err(oneshot::error::TryRecvError::Empty) => break,
                Err(error) => panic!("{error}"),
            }
        }
        // When max_active - 1 bulk requests are already active, the remaining slot is reserved
        // for interactive arrivals even on an aging boundary, deferring the next bulk admission.
        if admitted == admitted_before
            && bulk_active_before + 1 >= fixture.config.limits.max_active
            && worker.scheduler.admission_clock() > clock_before
            && clock_before % 3 == 2
        {
            reserved_skips += 1;
        }
        assert!(
            admitted == BULK
                || worker.scheduler.admission_clock() < 3 * (admitted as u64 + reserved_skips + 1)
        );
        let step = worker
            .plan()
            .unwrap()
            .0
            .expect("cold requests must make progress");
        worker.reserve_and_pack(&step, Fence(sequence)).unwrap();
        let lane = &step.lanes[0];
        let live = worker.scheduler.request(lane.request).unwrap();
        assert_eq!(live.reused_prompt_tokens(), 0);
        let samples = step.kind == GraphKind::Prefill
            && lane.start_position + lane.tokens as u64 == live.prompt_tokens as u64;
        let frame = completion(&worker, &step, sequence, samples.then_some(1));
        worker.complete(step.kind, frame).unwrap();
        worker.publish().unwrap();
        for generation in &mut bulk {
            if let Some(first) = &mut generation.first_token
                && let Ok(reused) = first.try_recv()
            {
                assert_eq!(reused.unwrap(), 0);
                assert_eq!(budget_events(generation).0, [1]);
                generation.first_token = None;
                delivered += 1;
            }
        }
        if delivered == BULK {
            assert_eq!(admitted, BULK);
            return;
        }
    }
    panic!("only {admitted} admitted and {delivered} served under interactive load");
}

#[test]
fn default_admission_keeps_fifo_and_the_non_omni_queue_limit() {
    let mut fixture = Fixture::new();
    fixture.config.limits.max_active = 1;
    let (sender, receiver) = mpsc::channel();
    let mut worker = fixture.worker(receiver);
    worker.queue_capacity = 2;
    let (mut first, mut bulk) = fixture.incoming(vec![1; 5], 1);
    first.prompt.service_tier = ServiceTier::Flex;
    let (mut second, mut urgent) = fixture.incoming(vec![2; 7], 1);
    second.prompt.service_tier = ServiceTier::Priority;
    let (third, _waiting) = fixture.incoming(vec![3; 5], 1);
    for incoming in [first, second, third] {
        sender.send(WorkerMessage::Text(vec![incoming])).unwrap();
    }
    let _ = worker.drain_and_reap().unwrap();
    assert_eq!(worker.pending.len(), 2);
    let next = next_admission(&worker.scheduler, &worker.parked, &worker.pending).unwrap();
    assert_eq!(next.prompt_tokens, 5);
    let _ = worker.admit().unwrap();
    bulk.admission.try_recv().unwrap().unwrap();
    assert!(matches!(urgent.admission.try_recv(), Err(oneshot::error::TryRecvError::Empty)));
}

#[test]
fn priority_flex_reserves_a_slot_and_ties_keep_queue_order() {
    let fixture = Fixture::new();
    let (runtime, receiver) = group_runtime(&fixture, 8);
    let mut worker = fixture.worker(receiver);
    enable_priority(&mut worker, 3);
    let mut bulk = runtime
        .generate_many(
            (10..14)
                .map(|id| prompt(id, 65, ServiceTier::Flex))
                .collect(),
        )
        .unwrap();
    let _ = worker.admit().unwrap();
    assert_eq!(worker.pending.len(), 1);
    for generation in &mut bulk[..3] {
        generation.admission.try_recv().unwrap().unwrap();
    }
    advance(&mut worker, GraphKind::Init, 1, None);
    let mut late = runtime
        .generate(prompt(20, 5, ServiceTier::Standard))
        .unwrap();
    let _ = worker.admit().unwrap();
    late.admission.try_recv().unwrap().unwrap();
    advance(&mut worker, GraphKind::Init, 2, None);
    advance(&mut worker, GraphKind::Prefill, 3, Some(1));
    assert_eq!(budget_events(&mut late).0, [1]);
    assert!(matches!(
        bulk[3].admission.try_recv(),
        Err(oneshot::error::TryRecvError::Empty)
    ));
}

fn vision_fixture() -> Fixture {
    let mut fixture = Fixture::new();
    fixture.config.contract.vision = crate::model::VisionCapabilities {
        feature_slots: 1,
        features_per_request: 64,
        max_images: 1,
        patches_per_feature: 4,
        patch_capacities: vec![256],
        patch_features: 0,
    };
    fixture.config.contract.frontend =
        serde_json::from_str::<crate::model::contract::PreparedContract>(include_str!(
            "../../../tests/support/contracts/qwen38.json"
        ))
        .unwrap()
        .frontend;
    fixture
}

#[test]
fn priority_window_snapshot_shortage_preserves_age_and_releases_image_slot() {
    let mut fixture = vision_fixture();
    fixture.config.limits.snapshots = 1;
    fixture.config.contract.vision.feature_slots = 2;
    fixture.config.contract.vision.max_images = 2;
    fixture.config.contract.vision.features_per_request = 16;
    let (sender, receiver) = mpsc::channel();
    let mut worker = fixture.worker(receiver);
    enable_priority(&mut worker, 1);
    let windows = || {
        vec![
            described_image(1..17, 0..16),
            described_image(18..34, 16..32),
        ]
    };
    let (mut waiter, mut waiting) = fixture.incoming(vec![1; 35], 1);
    waiter.prompt.service_tier = ServiceTier::Flex;
    waiter.prompt.conditioned_inputs = windows();
    let (mut holder, holding) = fixture.incoming(vec![2; 35], 1);
    holder.prompt.conditioned_inputs = windows();
    let (small, mut backfill) = fixture.incoming(vec![3], 1);
    sender
        .send(WorkerMessage::Text(vec![waiter, holder, small]))
        .unwrap();
    let _ = worker.admit().unwrap();
    assert_eq!(worker.scheduler.free_snapshot_count(), 0);
    assert!(worker.scheduler.has_available_image_slot());
    assert_eq!(worker.scheduler.admission_clock(), 1);
    assert!(matches!(
        worker.pending[0].blocked,
        Some(AdmissionBlock::Capacity(_))
    ));
    assert!(matches!(
        backfill.admission.try_recv(),
        Err(oneshot::error::TryRecvError::Empty)
    ));
    holding.cancelled.store(true, Ordering::Release);
    let _ = worker.admit().unwrap();
    waiting.admission.try_recv().unwrap().unwrap();
    backfill.admission.try_recv().unwrap().unwrap();
    assert_eq!(worker.scheduler.admission_clock(), 3);
}

#[test]
fn priority_aged_image_waiter_keeps_its_turn_across_decode_completions() {
    let fixture = vision_fixture();
    let (sender, receiver) = mpsc::channel();
    let mut worker = fixture.worker(receiver);
    enable_priority(&mut worker, 2);
    let (mut waiter, mut waiting) = fixture.incoming(vec![1; 30], 1);
    waiter.prompt.service_tier = ServiceTier::Flex;
    waiter.prompt.conditioned_inputs = vec![described_image(10..26, 0..16)];
    let (decoder, _decoding) = fixture.incoming(vec![0; 13], 8);
    let (mut holder, holding) = fixture.incoming(vec![2; 30], 1);
    holder.prompt.conditioned_inputs = vec![described_image(10..26, 0..16)];
    let (small, mut backfill) = fixture.incoming(vec![3], 1);
    sender
        .send(WorkerMessage::Text(vec![waiter, decoder, holder, small]))
        .unwrap();
    let _ = worker.admit().unwrap();
    assert!(!worker.scheduler.has_available_image_slot());
    let mut decodes = 0;
    for sequence in 1..=8 {
        assert_eq!(worker.scheduler.admission_clock(), 2);
        assert!(matches!(
            worker.pending[0].blocked,
            Some(AdmissionBlock::Capacity(_))
        ));
        assert!(matches!(
            backfill.admission.try_recv(),
            Err(oneshot::error::TryRecvError::Empty)
        ));
        if decodes == 2 {
            break;
        }
        let step = worker.plan().unwrap().0.unwrap();
        worker.reserve_and_pack(&step, Fence(sequence)).unwrap();
        decodes += usize::from(step.kind == GraphKind::Decode);
        let sample = matches!(step.kind, GraphKind::Prefill | GraphKind::Decode).then_some(1);
        let frame = completion(&worker, &step, sequence, sample);
        worker.complete(step.kind, frame).unwrap();
        let _ = worker.admit().unwrap();
    }
    assert_eq!(decodes, 2);
    holding.cancelled.store(true, Ordering::Release);
    let _ = worker.admit().unwrap();
    waiting.admission.try_recv().unwrap().unwrap();
    backfill.admission.try_recv().unwrap().unwrap();
    assert_eq!(worker.scheduler.admission_clock(), 4);
}

#[test]
fn priority_failed_stop_setup_does_not_spend_an_admission() {
    let fixture = Fixture::new();
    let (sender, receiver) = mpsc::channel();
    let mut worker = fixture.worker(receiver);
    enable_priority(&mut worker, 8);
    let (mut bad, mut rejected) = fixture.incoming(vec![1], 1);
    bad.prompt.stop_sequences = vec![vec![]];
    sender.send(WorkerMessage::Text(vec![bad])).unwrap();
    let _ = worker.admit().unwrap();
    assert!(matches!(
        rejected.admission.try_recv().unwrap(),
        Err(Error::Admission(AdmissionError::Invalid(_)))
    ));
    assert_eq!(worker.scheduler.admission_clock(), 0);
    assert_eq!(worker.scheduler.active_request_count(), 0);
}

#[test]
fn priority_aged_cold_reservation_stops_smaller_backfill_until_pages_are_free() {
    let mut fixture = Fixture::new();
    fixture.config.limits.pages = 3;
    let (sender, receiver) = mpsc::channel();
    let mut worker = fixture.worker(receiver);
    enable_priority(&mut worker, 1);
    let (mut bulk, mut waiting) = fixture.incoming(vec![1; 65], 1);
    bulk.prompt.service_tier = ServiceTier::Flex;
    let (first, _running) = fixture.incoming(vec![2; 65], 1);
    let (small, mut backfill) = fixture.incoming(vec![3], 1);
    sender
        .send(WorkerMessage::Text(vec![bulk, first, small]))
        .unwrap();
    let _ = worker.admit().unwrap();
    assert_eq!(worker.scheduler.free_page_count(), 1);
    assert!(matches!(
        backfill.admission.try_recv(),
        Err(oneshot::error::TryRecvError::Empty)
    ));
    let handle = worker.active[0].as_ref().unwrap().request;
    worker.retire(&[handle]).unwrap();
    let _ = worker.admit().unwrap();
    waiting.admission.try_recv().unwrap().unwrap();
    assert_eq!(
        worker.active[0]
            .as_ref()
            .unwrap()
            .incoming
            .prompt
            .service_tier,
        ServiceTier::Flex
    );
}

#[test]
fn priority_aged_standard_waiter_stops_standard_backfill_after_priority_admission() {
    let mut fixture = Fixture::new();
    fixture.config.limits.pages = 3;
    let (sender, receiver) = mpsc::channel();
    let mut worker = fixture.worker(receiver);
    enable_priority(&mut worker, 1);
    let (mut urgent, _urgent_gen) = fixture.incoming(vec![1; 65], 1);
    urgent.prompt.service_tier = ServiceTier::Priority;
    let (old_standard, mut old_standard_gen) = fixture.incoming(vec![2; 65], 1);
    let (small_standard, mut small_standard_gen) = fixture.incoming(vec![3], 1);
    sender
        .send(WorkerMessage::Text(vec![
            old_standard,
            urgent,
            small_standard,
        ]))
        .unwrap();
    let _ = worker.admit().unwrap();
    assert_eq!(worker.scheduler.admission_clock(), 1);
    assert_eq!(worker.scheduler.free_page_count(), 1);
    assert_eq!(
        worker.active[0]
            .as_ref()
            .unwrap()
            .incoming
            .prompt
            .service_tier,
        ServiceTier::Priority
    );
    assert!(matches!(
        small_standard_gen.admission.try_recv(),
        Err(oneshot::error::TryRecvError::Empty)
    ));
    let handle = worker.active[0].as_ref().unwrap().request;
    worker.retire(&[handle]).unwrap();
    let _ = worker.admit().unwrap();
    old_standard_gen.admission.try_recv().unwrap().unwrap();
}

#[test]
fn priority_aged_interactive_waiter_keeps_turn_and_non_backfill_on_reserved_slot() {
    let mut fixture = Fixture::new();
    fixture.config.limits.max_active = 2;
    fixture.config.limits.pages = 4;
    let (sender, receiver) = mpsc::channel();
    let mut worker = fixture.worker(receiver);
    enable_priority(&mut worker, 1);
    let (mut active_bulk, mut active_bulk_gen) = fixture.incoming(vec![1; 65], 1);
    active_bulk.prompt.service_tier = ServiceTier::Flex;
    let (mut older_chat, mut older_chat_gen) = fixture.incoming(vec![2; 65], 1);
    older_chat.prompt.service_tier = ServiceTier::Standard;
    older_chat.queued_at = 0;
    let (mut urgent_chat, mut urgent_chat_gen) = fixture.incoming(vec![3; 5], 1);
    urgent_chat.prompt.service_tier = ServiceTier::Priority;
    urgent_chat.queued_at = 1;
    sender.send(WorkerMessage::Text(vec![active_bulk])).unwrap();
    let _ = worker.admit().unwrap();
    active_bulk_gen.admission.try_recv().unwrap().unwrap();
    assert_eq!(worker.scheduler.admission_clock(), 1);
    worker.pending.push_back(older_chat);
    worker.pending.push_back(urgent_chat);
    let _ = worker.admit().unwrap();
    older_chat_gen.admission.try_recv().unwrap().unwrap();
    assert!(matches!(
        urgent_chat_gen.admission.try_recv(),
        Err(oneshot::error::TryRecvError::Empty)
    ));
}

#[test]
fn priority_drain_and_reap_surfaces_priority_tier_behind_full_standard_pending_queue() {
    let mut fixture = Fixture::new();
    fixture.config.limits.pages = 2;
    let (runtime, receiver) = group_runtime(&fixture, 2 + fixture.config.limits.max_active);
    let mut worker = fixture.worker(receiver);
    enable_priority(&mut worker, 8);
    worker.queue_capacity = 2;
    let mut active = runtime
        .generate(prompt(1, 65, ServiceTier::Standard))
        .unwrap();
    let _ = worker.admit().unwrap();
    active.admission.try_recv().unwrap().unwrap();
    let mut zero_a = runtime
        .generate(prompt(2, 65, ServiceTier::Standard))
        .unwrap();
    let mut zero_b = runtime
        .generate(prompt(3, 65, ServiceTier::Standard))
        .unwrap();
    let _ = worker.admit().unwrap();
    assert_eq!(worker.pending.len(), 2);
    let mut urgent = runtime
        .generate(prompt(4, 5, ServiceTier::Priority))
        .unwrap();
    let _ = worker.drain_and_reap().unwrap();
    assert_eq!(
        worker.pending.len(),
        3,
        "priority arrival must be drained from channel"
    );
    let handle = worker.active[0].as_ref().unwrap().request;
    worker.retire(&[handle]).unwrap();
    let _ = worker.admit().unwrap();
    urgent.admission.try_recv().unwrap().unwrap();
    assert!(matches!(
        zero_a.admission.try_recv(),
        Err(oneshot::error::TryRecvError::Empty)
    ));
    assert!(matches!(
        zero_b.admission.try_recv(),
        Err(oneshot::error::TryRecvError::Empty)
    ));
}

#[test]
fn priority_requeue_preserves_original_queued_at_for_aging() {
    let fixture = Fixture::new();
    let (runtime, receiver) = group_runtime(&fixture, 8);
    let mut worker = fixture.worker(receiver);
    enable_priority(&mut worker, 8);
    let mut early = runtime.generate(prompt(1, 5, ServiceTier::Flex)).unwrap();
    let _ = worker.admit().unwrap();
    early.admission.try_recv().unwrap().unwrap();
    let handle = worker.active[0].as_ref().unwrap().request;
    let original_queued_at = worker.active[0].as_ref().unwrap().incoming.queued_at;
    assert_eq!(original_queued_at, 0);
    let mut second = runtime
        .generate(prompt(2, 5, ServiceTier::Standard))
        .unwrap();
    let _ = worker.admit().unwrap();
    second.admission.try_recv().unwrap().unwrap();
    assert!(worker.scheduler.admission_clock() > original_queued_at);
    worker.requeue(handle, false);
    let (parked_incoming, _) = worker.parked.front().unwrap();
    assert_eq!(
        parked_incoming.queued_at, original_queued_at,
        "requeue must preserve original queued_at so preempted requests do not lose aging order"
    );
}

#[test]
fn external_waiters_never_take_aged_admission_or_export_headroom() {
    let fixture = Fixture::new();
    for block in [AdmissionBlock::GroupLeader(7), AdmissionBlock::KvMigration, AdmissionBlock::StoreInbound] {
        let (_sender, receiver) = mpsc::channel();
        let mut worker = fixture.worker(receiver);
        enable_priority(&mut worker, 1);
        let (mut waiter, _waiting) = fixture.incoming(vec![1; 65], 1);
        waiter.prompt.service_tier = ServiceTier::Flex;
        waiter.blocked = Some(block);
        worker.pending.push_back(waiter);
        let (mut ready, _running) = fixture.incoming(vec![2; 7], 1);
        ready.prompt.service_tier = ServiceTier::Priority;
        worker.pending.push_back(ready);
        let scheduler = &mut worker.scheduler;
        let resources = AdmissionResources::snapshot(scheduler);
        for tick in 0..4 {
            let next = next_admittable_index(
                scheduler,
                &worker.parked,
                &worker.pending,
                &worker.active_cohort,
                resources,
                std::time::Instant::now(),
            );
            assert_eq!(next, Some(1), "{block:?} at tick {tick}");
            let headroom = next_admission(scheduler, &worker.parked, &worker.pending).unwrap();
            assert_eq!(headroom.prompt_tokens, 7, "{block:?} at tick {tick}");
            scheduler.record_text_admission();
        }
    }
}

#[test]
fn priority_next_admission_reserves_export_headroom_for_blocked_aged_waiter() {
    let mut fixture = Fixture::new();
    fixture.config.limits.pages = 3;
    let (sender, receiver) = mpsc::channel();
    let mut worker = fixture.worker(receiver);
    enable_priority(&mut worker, 1);
    let (mut bulk, _waiting) = fixture.incoming(vec![1; 65], 1);
    bulk.prompt.service_tier = ServiceTier::Flex;
    let (first, _running) = fixture.incoming(vec![2; 65], 1);
    let (small, _backfill) = fixture.incoming(vec![3; 5], 1);
    sender
        .send(WorkerMessage::Text(vec![bulk, first, small]))
        .unwrap();
    let _ = worker.admit().unwrap();
    let next = next_admission(&worker.scheduler, &worker.parked, &worker.pending)
        .expect("next_admission must reserve headroom for the blocked aged waiter");
    assert_eq!(next.prompt_tokens, 65);
}
