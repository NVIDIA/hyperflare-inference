/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

use super::*;

fn bind_sampling_grammar_enabled(config: &mut ModelConfig) {
    use crate::model::contract::{GraphOperation, InputIndexing, ValueBinding, ValueSource};
    for graph in &mut config.contract.graphs {
        if matches!(
            graph.kind,
            GraphOperation::Prefill
                | GraphOperation::TerminalPrefill
                | GraphOperation::ScoredPrefill
                | GraphOperation::Decode
                | GraphOperation::Speculative
                | GraphOperation::Mixed
                | GraphOperation::Resume
        ) && !graph
            .inputs
            .iter()
            .any(|b| b.source == ValueSource::GrammarEnabled)
        {
            graph.inputs.push(ValueBinding {
                buffer: "sampling_grammar_enabled".into(),
                source: ValueSource::GrammarEnabled,
                indexing: InputIndexing::RequestRow,
                value_offset: 0,
                padding: 0,
                tensor: String::new(),
                parameter: String::new(),
            });
        }
    }
}

fn forced_span_fixture() -> (Fixture, crate::grammar::GrammarCompiler, u32) {
    let mut fixture = Fixture::reasoning();
    fixture.config.speculative_widths = vec![1, 8];
    fixture.config.speculative_fixed_width = Some(8);
    bind_sampling_grammar_enabled(&mut fixture.config);
    let eos = fixture.frontend.tokenizer().token_to_id("<eos>").unwrap();
    let compiler = crate::grammar::GrammarCompiler::new(
        fixture.frontend.tokenizer(),
        fixture.config.contract.vocabulary,
        &[eos],
        &[],
    )
    .unwrap();
    (fixture, compiler, eos)
}

fn upload_slice(worker: &Worker<'_>, buffer: &str, offset: usize, len: usize) -> Option<Vec<u8>> {
    worker
        .inputs
        .as_ref()
        .unwrap()
        .uploads()
        .into_iter()
        .find(|u| u.buffer == buffer && u.offset <= offset && offset + len <= u.offset + u.bytes.len())
        .map(|u| {
            let start = offset - u.offset;
            u.bytes[start..start + len].to_vec()
        })
}

fn sampling_mask_upload_bytes(worker: &Worker<'_>, slot: usize) -> Option<Vec<u8>> {
    let bytes = worker.config.contract.vocabulary.div_ceil(32) * size_of::<i32>();
    upload_slice(worker, "sampling_grammar_mask", slot * bytes, bytes)
}

fn sampling_grammar_enabled_slot_value(worker: &Worker<'_>, slot: usize) -> Option<i32> {
    upload_slice(
        worker,
        "sampling_grammar_enabled",
        slot * size_of::<i32>(),
        size_of::<i32>(),
    )
    .map(|b| i32::from_ne_bytes(b.try_into().unwrap()))
}

fn drain_events(
    generation: &mut Generation,
) -> (
    Vec<u32>,
    Option<(usize, u32, crate::output::Termination)>,
) {
    let mut tokens = Vec::new();
    let mut finished = None;
    while let Ok(event) = generation.events.try_recv() {
        match event {
            GenerationEvent::Token(token) => tokens.push(token),
            GenerationEvent::LogprobToken(lp) => tokens.push(lp.token),
            GenerationEvent::Finished {
                prompt_tokens,
                generated_tokens,
                termination,
                ..
            } => finished = Some((prompt_tokens, generated_tokens, termination)),
            _ => {}
        }
    }
    (tokens, finished)
}

#[test]
fn forced_span_arms_packs_disabled_device_gate_and_commits_multi_token_burst_in_one_round() {
    let (fixture, compiler, eos) = forced_span_fixture();
    // Tokens: 0="a", 1="b", 2="c", 3="d", 4="x".
    let grammar = compiler.compile_lark("start: \"abcd\"").unwrap();
    let (sender, receiver) = mpsc::channel();
    let (mut incoming, mut generation) = fixture.incoming(vec![0, 1], 16);
    incoming.prompt.grammar = Some(grammar);
    // Helios positive-temperature greedy mode (`top_k == 1`).
    incoming.prompt.sampling = crate::model::SamplingParameters {
        temperature: 1.0,
        top_k: 1,
        top_p: 1.0,
        min_p: 0.0,
        ..Default::default()
    };
    sender.send(WorkerMessage::Text(vec![incoming])).unwrap();

    let mut worker = fixture.worker(receiver);
    enable_speculative_worker(&mut worker, &fixture.config);
    assert_eq!(worker.admit().unwrap(), ControlFlow::Continue(true));
    let handle = worker.active[0].as_ref().unwrap().request;
    let slot = handle.slot as usize;

    advance(&mut worker, GraphKind::Init, 1, None);
    // Prefill emits first forced token 0 ("a"); remaining deterministic span is "bcd" + bonus EOS.
    advance(&mut worker, GraphKind::Prefill, 2, Some(0));
    advance(&mut worker, GraphKind::Snapshot, 3, None);

    // Calling plan_unified() (production path) and plan() repeatedly before submission
    // must arm the forced span once and never double-count proposals_armed.
    let (first_plan, _) = worker.plan_unified().unwrap();
    let crate::scheduler::UnifiedPlan::Text(first_plan) = first_plan.unwrap() else {
        panic!("expected UnifiedPlan::Text for forced-span decode");
    };
    assert_eq!(first_plan.kind, GraphKind::Speculative);
    assert_eq!(first_plan.lanes[0].tokens, 4);
    assert!(first_plan.requires_feedback);
    assert_eq!(worker.scheduler.forced_span_metrics().proposals_armed, 1);

    let (second_plan, _) = worker.plan().unwrap();
    let step = second_plan.unwrap();
    assert_eq!(step.lanes[0].tokens, 4);
    assert_eq!(worker.scheduler.forced_span_metrics().proposals_armed, 1);

    // reserve_and_pack temporarily switches admission to Disabled (GrammarEnabled = 0) and uploads
    // all-ones mask so speculative GPU kernels verify all W tokens without clamping to prefix == 0.
    worker.reserve_and_pack(&step, Fence(4)).unwrap();
    assert!(matches!(
        worker.admissions[slot].as_ref().unwrap().grammar,
        crate::model::AdmissionGrammar::Disabled
    ));
    assert_eq!(sampling_grammar_enabled_slot_value(&worker, slot), Some(0));
    let mask_bytes = sampling_mask_upload_bytes(&worker, slot)
        .expect("forced-span speculative step must upload all-ones sampling_grammar_mask");
    assert!(mask_bytes.iter().all(|&b| b == 0xff));

    // Complete all 4 tokens ("b", "c", "d", <eos>) in a single speculative round.
    let live = worker.scheduler.request(handle).unwrap();
    let frame = speculative_burst_frame(
        &worker,
        &step,
        4,
        slot,
        live.consumed_tokens as i64,
        live.generated_tokens as i64,
        &[1, 2, 3, eos],
        true,
    );
    worker.complete(GraphKind::Speculative, frame).unwrap();

    // Admission grammar is unconditionally restored to Masked after completion.
    assert!(matches!(
        worker.admissions[slot].as_ref().unwrap().grammar,
        crate::model::AdmissionGrammar::Masked(_)
    ));
    if worker
        .scheduler
        .request(handle)
        .is_ok_and(|r| r.phase == RequestPhase::Snapshot)
    {
        advance(&mut worker, GraphKind::Snapshot, 5, None);
    }
    assert!(worker.publish().unwrap());

    let metrics = worker.scheduler.forced_span_metrics();
    assert_eq!(metrics.proposals_armed, 1);
    assert_eq!(metrics.rounds_scheduled, 1);
    assert_eq!(metrics.tokens_offered, 3);
    assert_eq!(metrics.tokens_accepted, 3);
    assert_eq!(metrics.divergence_rollbacks, 0);

    let (tokens, finished) = drain_events(&mut generation);
    assert_eq!(tokens, vec![0, 1, 2, 3, eos]);
    assert_eq!(finished, Some((2, 5, crate::output::Termination::Eos)));
}

#[test]
fn forced_span_stays_disabled_when_core_omits_grammar_enabled_binding() {
    // Speculative core without per-step `ValueSource::GrammarEnabled` cannot toggle the device
    // grammar gate off for a single round; arm_grammar_forced_spans must fail closed to W = 1.
    let mut fixture = Fixture::reasoning();
    fixture.config.speculative_widths = vec![1, 8];
    fixture.config.speculative_fixed_width = Some(8);
    let eos = fixture.frontend.tokenizer().token_to_id("<eos>").unwrap();
    let compiler = crate::grammar::GrammarCompiler::new(
        fixture.frontend.tokenizer(),
        fixture.config.contract.vocabulary,
        &[eos],
        &[],
    )
    .unwrap();
    let grammar = compiler.compile_lark("start: \"abcd\"").unwrap();
    let (sender, receiver) = mpsc::channel();
    let (mut incoming, _generation) = fixture.incoming(vec![0, 1], 16);
    incoming.prompt.grammar = Some(grammar);
    incoming.prompt.sampling = crate::model::SamplingParameters {
        temperature: 1.0,
        top_k: 1,
        top_p: 1.0,
        min_p: 0.0,
        ..Default::default()
    };
    sender.send(WorkerMessage::Text(vec![incoming])).unwrap();

    let mut worker = fixture.worker(receiver);
    enable_speculative_worker(&mut worker, &fixture.config);
    assert!(!worker.can_toggle_grammar_in_place);
    assert_eq!(worker.admit().unwrap(), ControlFlow::Continue(true));
    let handle = worker.active[0].as_ref().unwrap().request;

    advance(&mut worker, GraphKind::Init, 1, None);
    advance(&mut worker, GraphKind::Prefill, 2, Some(0));
    advance(&mut worker, GraphKind::Snapshot, 3, None);

    let step = planned(&mut worker, GraphKind::Speculative, 4);
    assert_eq!(step.lanes[0].tokens, 1);
    assert_eq!(worker.scheduler.request(handle).unwrap().forced_span_width(), 0);
    assert_eq!(worker.scheduler.forced_span_metrics().proposals_armed, 0);
    assert!(matches!(
        worker.admissions[0].as_ref().unwrap().grammar,
        crate::model::AdmissionGrammar::Masked(_)
    ));
}

#[test]
fn forced_span_divergence_rolls_back_tail_and_forces_masked_width_one_fallback() {
    let (fixture, compiler, eos) = forced_span_fixture();
    // Singleton forced span "abcd" under truncated nucleus sampling (top_p = 0.9, top_k = 20).
    let grammar = compiler.compile_lark("start: \"abcd\"").unwrap();
    let (sender, receiver) = mpsc::channel();
    let (mut incoming, mut generation) = fixture.incoming(vec![0, 1], 16);
    incoming.prompt.grammar = Some(grammar);
    incoming.prompt.sampling = crate::model::SamplingParameters {
        temperature: 0.7,
        top_k: 20,
        top_p: 0.9,
        min_p: 0.0,
        ..Default::default()
    };
    sender.send(WorkerMessage::Text(vec![incoming])).unwrap();

    let mut worker = fixture.worker(receiver);
    enable_speculative_worker(&mut worker, &fixture.config);
    assert_eq!(worker.admit().unwrap(), ControlFlow::Continue(true));
    let handle = worker.active[0].as_ref().unwrap().request;
    let slot = handle.slot as usize;

    advance(&mut worker, GraphKind::Init, 1, None);
    // Prefill emits 0 ("a"); remaining singleton span is "bcd" (3 tokens, no bonus under top_p).
    advance(&mut worker, GraphKind::Prefill, 2, Some(0));
    advance(&mut worker, GraphKind::Snapshot, 3, None);

    let step = planned(&mut worker, GraphKind::Speculative, 4);
    assert_eq!(step.lanes[0].tokens, 3);
    assert!(step.requires_feedback);
    assert_eq!(sampling_grammar_enabled_slot_value(&worker, slot), Some(0));

    // GPU emits 1 ("b") accepted, then 4 ("x") forbidden, followed by 3 ("d") tail.
    let live = worker.scheduler.request(handle).unwrap();
    let frame = speculative_burst_frame(
        &worker,
        &step,
        4,
        slot,
        live.consumed_tokens as i64,
        live.generated_tokens as i64,
        &[1, 4, 3],
        false,
    );
    worker.complete(GraphKind::Speculative, frame).unwrap();

    // Diverged request must be parked at exact prefix (prompt [0, 1] + accepted [0, 1]).
    assert!(worker.active[slot].is_none());
    assert_eq!(worker.parked.len(), 1);
    assert_eq!(worker.parked[0].0.prompt.tokens, vec![0, 1, 0, 1]);
    assert_eq!(worker.parked[0].0.forced_span_divergences, 1);
    assert_eq!(worker.parked[0].0.forced_span_skip_until_generated, 3);
    assert_eq!(worker.scheduler.forced_span_metrics().divergence_rollbacks, 1);

    // Re-admit and verify masked recovery finishes without leaking the forbidden token.
    assert_eq!(worker.admit().unwrap(), ControlFlow::Continue(true));
    let h2 = worker.active.iter().flatten().next().unwrap().request;
    let s2 = h2.slot as usize;
    assert!(matches!(
        worker.admissions[s2].as_ref().unwrap().grammar,
        crate::model::AdmissionGrammar::Masked(_)
    ));

    advance(&mut worker, GraphKind::Restore, 5, None);
    // Prefill computes the 2 newly accepted tokens and emits masked token 2 ("c").
    advance(&mut worker, GraphKind::Prefill, 6, Some(2));
    if worker
        .scheduler
        .request(h2)
        .is_ok_and(|r| r.phase == RequestPhase::Snapshot)
    {
        advance(&mut worker, GraphKind::Snapshot, 7, None);
    }
    let step_d = planned(&mut worker, GraphKind::Speculative, 8);
    assert_eq!(step_d.lanes[0].tokens, 1);
    assert_eq!(sampling_grammar_enabled_slot_value(&worker, s2), Some(1));
    let mask_bytes = sampling_mask_upload_bytes(&worker, s2)
        .expect("masked fallback step must upload constrained grammar mask");
    assert!(
        mask_bytes.iter().any(|&b| b != 0xff),
        "masked fallback must upload exact grammar bitmask, not all-ones"
    );
    let live = worker.scheduler.request(h2).unwrap();
    let frame_d = speculative_burst_frame(
        &worker,
        &step_d,
        8,
        s2,
        live.consumed_tokens as i64,
        live.generated_tokens as i64,
        &[3],
        false,
    );
    worker.complete(GraphKind::Speculative, frame_d).unwrap();

    let step_eos = planned(&mut worker, GraphKind::Speculative, 9);
    assert_eq!(step_eos.lanes[0].tokens, 1);
    let live = worker.scheduler.request(h2).unwrap();
    let frame_eos = speculative_burst_frame(
        &worker,
        &step_eos,
        9,
        s2,
        live.consumed_tokens as i64,
        live.generated_tokens as i64,
        &[eos],
        true,
    );
    worker.complete(GraphKind::Speculative, frame_eos).unwrap();
    if worker
        .scheduler
        .request(h2)
        .is_ok_and(|r| r.phase == RequestPhase::Snapshot)
    {
        advance(&mut worker, GraphKind::Snapshot, 10, None);
    }
    assert!(worker.publish().unwrap());

    // Forbidden token 4 ("x") and rolled-back tail were never emitted to the client.
    let (tokens, finished) = drain_events(&mut generation);
    assert_eq!(tokens, vec![0, 1, 2, 3, eos]);
    assert_eq!(finished, Some((2, 5, crate::output::Termination::Eos)));
}

#[test]
fn forced_span_divergence_forces_masked_width_one_even_with_long_remaining_span() {
    let (fixture, compiler, _eos) = forced_span_fixture();
    // Long singleton span "abcdabcd" so after rollback there is still a multi-token forced span
    // available; cooldown MUST force masked W = 1 on Decode at the diverged position before re-arming.
    let grammar = compiler.compile_lark("start: \"abcdabcd\"").unwrap();
    let (sender, receiver) = mpsc::channel();
    let (mut incoming, _generation) = fixture.incoming(vec![0, 1], 16);
    incoming.prompt.grammar = Some(grammar);
    incoming.prompt.sampling = crate::model::SamplingParameters {
        temperature: 1.0,
        top_k: 1,
        top_p: 1.0,
        min_p: 0.0,
        ..Default::default()
    };
    sender.send(WorkerMessage::Text(vec![incoming])).unwrap();

    let mut worker = fixture.worker(receiver);
    enable_speculative_worker(&mut worker, &fixture.config);
    assert_eq!(worker.admit().unwrap(), ControlFlow::Continue(true));
    let handle = worker.active[0].as_ref().unwrap().request;
    let slot = handle.slot as usize;

    advance(&mut worker, GraphKind::Init, 1, None);
    advance(&mut worker, GraphKind::Prefill, 2, Some(0));
    advance(&mut worker, GraphKind::Snapshot, 3, None);

    let step = planned(&mut worker, GraphKind::Speculative, 4);
    assert_eq!(step.lanes[0].tokens, 8);

    // Diverge at position 0 (emitted_total = 1, accepted = 0 -> rollback to exact prompt+1).
    let orig_seed = worker.active[slot].as_ref().unwrap().incoming.prompt.sampling.seed;
    let live = worker.scheduler.request(handle).unwrap();
    let frame = speculative_burst_frame(
        &worker,
        &step,
        4,
        slot,
        live.consumed_tokens as i64,
        live.generated_tokens as i64,
        &[4, 2, 3],
        false,
    );
    worker.complete(GraphKind::Speculative, frame).unwrap();
    assert_eq!(worker.parked.len(), 1);
    assert_eq!(worker.parked[0].0.prompt.tokens, vec![0, 1, 0]);
    assert_ne!(worker.parked[0].0.prompt.sampling.seed, orig_seed);
    assert_eq!(worker.parked[0].0.forced_span_skip_until_generated, 2);

    assert_eq!(worker.admit().unwrap(), ControlFlow::Continue(true));
    let h2 = worker.active.iter().flatten().next().unwrap().request;
    let s2 = h2.slot as usize;
    advance(&mut worker, GraphKind::Restore, 5, None);
    assert!(matches!(
        worker.admissions[s2].as_ref().unwrap().grammar,
        crate::model::AdmissionGrammar::Masked(_)
    ));
    advance(&mut worker, GraphKind::Prefill, 6, Some(1));
    if worker
        .scheduler
        .request(h2)
        .is_ok_and(|r| r.phase == RequestPhase::Snapshot)
    {
        advance(&mut worker, GraphKind::Snapshot, 7, None);
    }
    // Now emitted_total == 2 == skip_until_generated -> forced-span re-arms cleanly!
    let rearmed = planned(&mut worker, GraphKind::Speculative, 8);
    assert!(rearmed.lanes[0].tokens > 1);
    assert!(matches!(
        worker.admissions[s2].as_ref().unwrap().grammar,
        crate::model::AdmissionGrammar::Disabled
    ));

    // Second consecutive divergence at emitted_total == 2 sets cooldown = 2 -> skip_until = 4.
    let seed_before_second = worker.active[s2].as_ref().unwrap().incoming.prompt.sampling.seed;
    let live = worker.scheduler.request(h2).unwrap();
    let frame2 = speculative_burst_frame(
        &worker,
        &rearmed,
        8,
        s2,
        live.consumed_tokens as i64,
        live.generated_tokens as i64,
        &[4, 3],
        false,
    );
    worker.complete(GraphKind::Speculative, frame2).unwrap();
    assert_eq!(worker.parked.len(), 1);
    assert_eq!(worker.parked[0].0.forced_span_divergences, 2);
    assert_eq!(worker.parked[0].0.forced_span_skip_until_generated, 4);
    assert_ne!(worker.parked[0].0.prompt.sampling.seed, seed_before_second);

    assert_eq!(worker.admit().unwrap(), ControlFlow::Continue(true));
    let h3 = worker.active.iter().flatten().next().unwrap().request;
    let s3 = h3.slot as usize;
    advance(&mut worker, GraphKind::Restore, 9, None);
    // Masked Prefill emits token 2 ("c"), reaching emitted_total == 3 < skip_until_generated (4).
    advance(&mut worker, GraphKind::Prefill, 10, Some(2));
    if worker
        .scheduler
        .request(h3)
        .is_ok_and(|r| r.phase == RequestPhase::Snapshot)
    {
        advance(&mut worker, GraphKind::Snapshot, 11, None);
    }
    // Speculative Decode step at emitted_total == 3 MUST stay strictly masked W = 1!
    let cooldown_step = planned(&mut worker, GraphKind::Speculative, 12);
    assert_eq!(cooldown_step.lanes[0].tokens, 1);
    assert_eq!(sampling_grammar_enabled_slot_value(&worker, s3), Some(1));
    assert!(matches!(
        worker.admissions[s3].as_ref().unwrap().grammar,
        crate::model::AdmissionGrammar::Masked(_)
    ));
    let mask_bytes = sampling_mask_upload_bytes(&worker, s3)
        .expect("cooldown decode step must upload constrained grammar mask");
    assert!(mask_bytes.iter().any(|&b| b != 0xff));
    let live = worker.scheduler.request(h3).unwrap();
    let frame_d = speculative_burst_frame(
        &worker,
        &cooldown_step,
        12,
        s3,
        live.consumed_tokens as i64,
        live.generated_tokens as i64,
        &[3],
        false,
    );
    worker.complete(GraphKind::Speculative, frame_d).unwrap();

    // Now emitted_total == 4 == skip_until_generated -> forced-span re-arms for "abcd"!
    let rearmed2 = planned(&mut worker, GraphKind::Speculative, 13);
    assert!(rearmed2.lanes[0].tokens > 1);
    assert_eq!(sampling_grammar_enabled_slot_value(&worker, s3), Some(0));
    assert!(matches!(
        worker.admissions[s3].as_ref().unwrap().grammar,
        crate::model::AdmissionGrammar::Disabled
    ));
}

#[test]
fn forced_span_stays_masked_width_one_for_non_singleton_truncated_sampling() {
    let (fixture, compiler, _eos) = forced_span_fixture();
    // After "a" is emitted during Prefill, Decode starts at ("b" | "c") "d" (non-singleton).
    // Under truncated sampling (top_p = 0.9), unmasked speculation MUST stay masked W = 1.
    let grammar = compiler.compile_lark("start: \"a\" (\"b\" | \"c\") \"d\"").unwrap();
    let (sender, receiver) = mpsc::channel();
    let (mut incoming, _generation) = fixture.incoming(vec![0, 1], 16);
    incoming.prompt.grammar = Some(grammar);
    incoming.prompt.sampling = crate::model::SamplingParameters {
        temperature: 0.8,
        top_k: 20,
        top_p: 0.9,
        min_p: 0.0,
        ..Default::default()
    };
    sender.send(WorkerMessage::Text(vec![incoming])).unwrap();

    let mut worker = fixture.worker(receiver);
    enable_speculative_worker(&mut worker, &fixture.config);
    assert_eq!(worker.admit().unwrap(), ControlFlow::Continue(true));
    let handle = worker.active[0].as_ref().unwrap().request;

    advance(&mut worker, GraphKind::Init, 1, None);
    advance(&mut worker, GraphKind::Prefill, 2, Some(0));
    advance(&mut worker, GraphKind::Snapshot, 3, None);

    let step = planned(&mut worker, GraphKind::Speculative, 4);
    assert_eq!(step.lanes[0].tokens, 1);
    assert_eq!(sampling_grammar_enabled_slot_value(&worker, 0), Some(1));
    assert_eq!(worker.scheduler.request(handle).unwrap().forced_span_width(), 0);
    assert_eq!(worker.scheduler.forced_span_metrics().proposals_armed, 0);
    assert!(matches!(
        worker.admissions[0].as_ref().unwrap().grammar,
        crate::model::AdmissionGrammar::Masked(_)
    ));
}

#[test]
fn forced_span_pure_softmax_accepts_and_rolls_back_with_injective_seeds() {
    let (fixture, compiler, eos) = forced_span_fixture();
    // Pure untruncated softmax (temperature = 0.8, top_k = 0, top_p = 1.0, min_p = 0.0) allows
    // trailing bonus tokens and rolls back with domain-separated non-colliding seeds.
    let grammar = compiler.compile_lark("start: \"abcd\"").unwrap();
    let (sender, receiver) = mpsc::channel();
    let (mut incoming, mut generation) = fixture.incoming(vec![0, 1], 16);
    incoming.prompt.grammar = Some(grammar);
    incoming.prompt.sampling = crate::model::SamplingParameters {
        seed: 42,
        temperature: 0.8,
        top_k: 0,
        top_p: 1.0,
        min_p: 0.0,
        ..Default::default()
    };
    sender.send(WorkerMessage::Text(vec![incoming])).unwrap();

    let mut worker = fixture.worker(receiver);
    enable_speculative_worker(&mut worker, &fixture.config);
    assert_eq!(worker.admit().unwrap(), ControlFlow::Continue(true));
    let handle = worker.active[0].as_ref().unwrap().request;
    let slot = handle.slot as usize;

    advance(&mut worker, GraphKind::Init, 1, None);
    advance(&mut worker, GraphKind::Prefill, 2, Some(0));
    advance(&mut worker, GraphKind::Snapshot, 3, None);

    // Remaining "bcd" + bonus EOS = width 4 under pure softmax.
    let step = planned(&mut worker, GraphKind::Speculative, 4);
    assert_eq!(step.lanes[0].tokens, 4);
    assert_eq!(sampling_grammar_enabled_slot_value(&worker, slot), Some(0));

    // Diverge on position 1 (accept "b", reject "x").
    let live = worker.scheduler.request(handle).unwrap();
    let frame = speculative_burst_frame(
        &worker,
        &step,
        4,
        slot,
        live.consumed_tokens as i64,
        live.generated_tokens as i64,
        &[1, 4, 3],
        false,
    );
    worker.complete(GraphKind::Speculative, frame).unwrap();
    assert_eq!(worker.parked.len(), 1);
    let parked_seed = worker.parked[0].0.prompt.sampling.seed;
    let expected_base = continuation_seed(42, 2);
    assert_ne!(parked_seed, expected_base);
    assert_eq!(
        parked_seed,
        continuation_seed(expected_base ^ 0xD1B5_4A32_D192_ED03, 1)
    );
    // Verify the algebraic pair (287291, 6765) cannot collide with (0, 0) under the injective hash.
    let seed_0_0 = continuation_seed(42, 0);
    let seed_pair = continuation_seed(continuation_seed(42, 287_291) ^ 0xD1B5_4A32_D192_ED03, 6_765);
    assert_ne!(seed_0_0, seed_pair);

    // Re-admit and complete the rest under pure softmax cleanly.
    assert_eq!(worker.admit().unwrap(), ControlFlow::Continue(true));
    let h2 = worker.active.iter().flatten().next().unwrap().request;
    let s2 = h2.slot as usize;
    advance(&mut worker, GraphKind::Restore, 5, None);
    advance(&mut worker, GraphKind::Prefill, 6, Some(2));
    if worker
        .scheduler
        .request(h2)
        .is_ok_and(|r| r.phase == RequestPhase::Snapshot)
    {
        advance(&mut worker, GraphKind::Snapshot, 7, None);
    }
    // Remaining "d" + bonus EOS = width 2 under pure softmax!
    let step2 = planned(&mut worker, GraphKind::Speculative, 8);
    assert_eq!(step2.lanes[0].tokens, 2);
    let live = worker.scheduler.request(h2).unwrap();
    let frame2 = speculative_burst_frame(
        &worker,
        &step2,
        8,
        s2,
        live.consumed_tokens as i64,
        live.generated_tokens as i64,
        &[3, eos],
        true,
    );
    worker.complete(GraphKind::Speculative, frame2).unwrap();
    if worker
        .scheduler
        .request(h2)
        .is_ok_and(|r| r.phase == RequestPhase::Snapshot)
    {
        advance(&mut worker, GraphKind::Snapshot, 9, None);
    }
    assert!(worker.publish().unwrap());
    let (tokens, finished) = drain_events(&mut generation);
    assert_eq!(tokens, vec![0, 1, 2, 3, eos]);
    assert_eq!(finished, Some((2, 5, crate::output::Termination::Eos)));
}

#[test]
fn forced_span_mid_burst_user_stop_reports_committed_prefix_without_tail_logprobs() {
    let (mut fixture, compiler, eos) = forced_span_fixture();
    fixture.config.max_top_logprobs = 2;
    let grammar = compiler.compile_lark("start: \"abcd\"").unwrap();
    let (sender, receiver) = mpsc::channel();
    let (mut incoming, mut generation) = fixture.incoming(vec![0, 1], 16);
    incoming.prompt.grammar = Some(grammar);
    incoming.prompt.logprobs = true;
    // User stop on token 2 ("c"): burst [1, 2, 3, eos] passes grammar verification completely,
    // but host cuts at token 2 ("c"), committing only 2 tokens (1 extra draft) and dropping tail.
    incoming.prompt.stop_sequences = vec![vec![2]];
    incoming.prompt.sampling = crate::model::SamplingParameters {
        temperature: 1.0,
        top_k: 1,
        top_p: 1.0,
        min_p: 0.0,
        ..Default::default()
    };
    sender.send(WorkerMessage::Text(vec![incoming])).unwrap();

    let mut worker = fixture.worker(receiver);
    enable_speculative_worker(&mut worker, &fixture.config);
    assert_eq!(worker.admit().unwrap(), ControlFlow::Continue(true));
    let handle = worker.active[0].as_ref().unwrap().request;
    let slot = handle.slot as usize;

    advance(&mut worker, GraphKind::Init, 1, None);
    let step_pf = planned(&mut worker, GraphKind::Prefill, 2);
    let mut frame_pf = completion(&worker, &step_pf, 2, Some(0));
    let mut lp_pf: Vec<Vec<Option<crate::execution::TokenLogprobs>>> =
        vec![vec![None; 8]; crate::execution::REQUEST_LANES];
    lp_pf[slot][0] = Some(crate::execution::TokenLogprobs {
        token: 0,
        logprob: -0.1,
        top: vec![(0, -0.1)],
    });
    frame_pf.logprobs = Some(lp_pf);
    worker.complete(GraphKind::Prefill, frame_pf).unwrap();
    advance(&mut worker, GraphKind::Snapshot, 3, None);

    let step = planned(&mut worker, GraphKind::Speculative, 4);
    assert_eq!(step.lanes[0].tokens, 4);
    let live = worker.scheduler.request(handle).unwrap();
    let mut frame = speculative_burst_frame(
        &worker,
        &step,
        4,
        slot,
        live.consumed_tokens as i64,
        live.generated_tokens as i64,
        &[1, 2, 3, eos],
        true,
    );
    let mut lp: Vec<Vec<Option<crate::execution::TokenLogprobs>>> =
        vec![vec![None; 8]; crate::execution::REQUEST_LANES];
    for (idx, &tok) in [1u32, 2, 3].iter().enumerate() {
        lp[slot][idx] = Some(crate::execution::TokenLogprobs {
            token: tok,
            logprob: -0.1,
            top: vec![(tok, -0.1)],
        });
    }
    frame.logprobs = Some(lp);
    worker.complete(GraphKind::Speculative, frame).unwrap();

    // Scheduler must record committed extra tokens (2 - 1 = 1), NOT the dropped tail (3).
    let metrics = worker.scheduler.forced_span_metrics();
    assert_eq!(metrics.tokens_offered, 3);
    assert_eq!(metrics.tokens_accepted, 1);
    assert_eq!(metrics.divergence_rollbacks, 0);

    // Token 3 ("d") and <eos> logprob/token events must never be emitted after stop at 2 ("c").
    let (tokens, finished) = drain_events(&mut generation);
    assert_eq!(tokens, vec![0, 1]);
    assert_eq!(finished, Some((2, 3, crate::output::Termination::UserStop)));
}

#[test]
fn forced_span_mixed_batch_isolates_armed_and_masked_lanes() {
    let (fixture, compiler, _eos) = forced_span_fixture();
    // Masked request allows {"b", "c"} at every decode position (never singleton under top_p=0.9).
    let g_masked = compiler.compile_lark("start: \"a\" (\"b\" | \"c\")+").unwrap();
    let g_armed = compiler.compile_lark("start: \"abcdabcd\"").unwrap();
    let (sender, receiver) = mpsc::channel();
    let (mut inc_masked, _gen_masked) = fixture.incoming(vec![1, 0], 16);
    inc_masked.prompt.grammar = Some(g_masked);
    inc_masked.prompt.sampling = crate::model::SamplingParameters {
        temperature: 0.8,
        top_k: 20,
        top_p: 0.9,
        min_p: 0.0,
        ..Default::default()
    };
    sender.send(WorkerMessage::Text(vec![inc_masked])).unwrap();

    let (mut inc_armed, _gen_armed) = fixture.incoming(vec![0, 1], 16);
    inc_armed.prompt.grammar = Some(g_armed);
    inc_armed.prompt.sampling = crate::model::SamplingParameters {
        temperature: 1.0,
        top_k: 1,
        top_p: 1.0,
        min_p: 0.0,
        ..Default::default()
    };
    sender.send(WorkerMessage::Text(vec![inc_armed])).unwrap();

    let mut worker = fixture.worker(receiver);
    let mut graphs = crate::model::testing::manifest(&fixture.config).graphs;
    for graph in &mut graphs {
        graph.estimated_duration_ns = if graph.kind == GraphKind::Speculative {
            100
        } else {
            10
        };
    }
    worker.scheduler.measured_graph_durations(&graphs).unwrap();
    worker.scheduler.enable_speculation(&[1, 8]).unwrap();
    worker.scheduler.fixed_speculative_width(Some(8)).unwrap();

    assert_eq!(worker.admit().unwrap(), ControlFlow::Continue(true));
    assert!(worker.active[0].is_some() && worker.active[1].is_some());
    let masked_slot = 0usize;
    let armed_slot = 1usize;

    // Drive both requests through Init/Prefill/Snapshot into Decode (cheaper than Speculative).
    let mut seq = 1u64;
    loop {
        let h_masked = worker.active[masked_slot].as_ref().unwrap().request;
        let h_armed = worker.active[armed_slot].as_ref().unwrap().request;
        if worker.scheduler.request(h_masked).unwrap().phase == RequestPhase::Decode
            && worker.scheduler.request(h_armed).unwrap().phase == RequestPhase::Decode
        {
            break;
        }
        let (step, _) = worker.plan().unwrap();
        let step = step.unwrap();
        assert_ne!(step.kind, GraphKind::Speculative);
        worker.reserve_and_pack(&step, Fence(seq)).unwrap();
        let sampled = if step.kind.is_prefill() { Some(0) } else { None };
        let frame = completion(&worker, &step, seq, sampled);
        worker.complete(step.kind, frame).unwrap();
        seq += 1;
    }

    // Joint speculative batch: armed_slot gets W > 1 with Disabled (GrammarEnabled = 0, all-ones
    // mask) while masked_slot stays W = 1 with Masked (GrammarEnabled = 1, constrained bitmask).
    let step = planned(&mut worker, GraphKind::Speculative, seq);
    let lane_armed = step
        .lanes
        .iter()
        .find(|l| l.request.slot as usize == armed_slot)
        .unwrap();
    let lane_masked = step
        .lanes
        .iter()
        .find(|l| l.request.slot as usize == masked_slot)
        .unwrap();
    assert!(lane_armed.tokens > 1);
    assert_eq!(lane_masked.tokens, 1);
    assert!(matches!(
        worker.admissions[armed_slot].as_ref().unwrap().grammar,
        crate::model::AdmissionGrammar::Disabled
    ));
    assert!(matches!(
        worker.admissions[masked_slot].as_ref().unwrap().grammar,
        crate::model::AdmissionGrammar::Masked(_)
    ));
    assert_eq!(sampling_grammar_enabled_slot_value(&worker, armed_slot), Some(0));
    assert_eq!(sampling_grammar_enabled_slot_value(&worker, masked_slot), Some(1));
    assert!(sampling_mask_upload_bytes(&worker, armed_slot)
        .unwrap()
        .iter()
        .all(|&b| b == 0xff));
    assert!(sampling_mask_upload_bytes(&worker, masked_slot)
        .unwrap()
        .iter()
        .any(|&b| b != 0xff));
}

#[test]
fn forced_span_restores_masked_grammar_on_device_error() {
    let (fixture, compiler, _eos) = forced_span_fixture();
    let grammar = compiler.compile_lark("start: \"abcd\"").unwrap();
    let (sender, receiver) = mpsc::channel();
    let (mut incoming, mut generation) = fixture.incoming(vec![0, 1], 16);
    incoming.prompt.grammar = Some(grammar);
    incoming.prompt.sampling = crate::model::SamplingParameters {
        temperature: 1.0,
        top_k: 1,
        top_p: 1.0,
        min_p: 0.0,
        ..Default::default()
    };
    sender.send(WorkerMessage::Text(vec![incoming])).unwrap();

    let mut worker = fixture.worker(receiver);
    enable_speculative_worker(&mut worker, &fixture.config);
    assert_eq!(worker.admit().unwrap(), ControlFlow::Continue(true));
    let handle = worker.active[0].as_ref().unwrap().request;
    let slot = handle.slot as usize;

    advance(&mut worker, GraphKind::Init, 1, None);
    advance(&mut worker, GraphKind::Prefill, 2, Some(0));
    advance(&mut worker, GraphKind::Snapshot, 3, None);

    let step = planned(&mut worker, GraphKind::Speculative, 4);
    assert_eq!(step.lanes[0].tokens, 4);
    assert!(matches!(
        worker.admissions[slot].as_ref().unwrap().grammar,
        crate::model::AdmissionGrammar::Disabled
    ));

    // Device reports status == 3 (error_code = 1) on the in-flight forced-span step.
    let live = worker.scheduler.request(handle).unwrap();
    let mut err_frame = completion(&worker, &step, 4, None);
    err_frame.records[slot].status = 3;
    err_frame.records[slot].error_code = 1;
    err_frame.records[slot].consumed_tokens = live.consumed_tokens as i64;
    err_frame.records[slot].generated_tokens = live.generated_tokens as i64;
    err_frame.records[slot].vector = Some(crate::execution::TokenVector {
        verification_width: step.token_capacity as i64,
        offered_drafts: step.lanes[0].tokens as i64 - 1,
        emitted_count: 0,
        accepted_drafts: 0,
        draft_cache_consumed: 2,
        tokens: vec![-1; 16],
        ..Default::default()
    });
    worker.complete(GraphKind::Speculative, err_frame).unwrap();

    // Must restore Masked immediately and not panic on missing pending_forced_span_round.
    assert!(matches!(
        worker.admissions[slot].as_ref().unwrap().grammar,
        crate::model::AdmissionGrammar::Masked(_)
    ));
    assert!(worker.active[slot].as_ref().unwrap().in_flight_forced_span.is_none());
    assert!(worker.publish().unwrap());
    assert!(worker.active[slot].is_none());

    let mut saw_error = false;
    while let Ok(event) = generation.events.try_recv() {
        if matches!(event, GenerationEvent::Error(_)) {
            saw_error = true;
        }
    }
    assert!(saw_error, "device error must propagate cleanly to client");
}

#[test]
fn forced_span_stopped_before_tail_finishes_cleanly_without_leaking_tail_tokens() {
    // Include a multi-byte merged token "cd" so the forced span "cd" finishes in 1 token while
    // the armed speculative lane has room for 3 tokens (merged "cd", <eos>, plus trailing "x").
    let mut fixture = Fixture::with_template(b"a{% mark %}assistant", &["<eos>"], &["cd"]);
    fixture.config.speculative_widths = vec![1, 8];
    fixture.config.speculative_fixed_width = Some(8);
    bind_sampling_grammar_enabled(&mut fixture.config);
    for graph in &mut fixture.config.contract.graphs {
        graph.inputs.retain(|binding| {
            !matches!(
                binding.source,
                crate::model::contract::ValueSource::ImageFeatureIndex
                    | crate::model::contract::ValueSource::ImageFeatureSlot
            )
        });
    }
    let eos = fixture.frontend.tokenizer().token_to_id("<eos>").unwrap();
    let cd = fixture.frontend.tokenizer().token_to_id("cd").unwrap();
    let compiler = crate::grammar::GrammarCompiler::new(
        fixture.frontend.tokenizer(),
        fixture.config.contract.vocabulary,
        &[eos],
        &[],
    )
    .unwrap();

    let grammar = compiler.compile_lark("start: \"bcd\"").unwrap();
    let (sender, receiver) = mpsc::channel();
    let (mut incoming, mut generation) = fixture.incoming(vec![0, 1], 16);
    incoming.prompt.grammar = Some(grammar);
    incoming.prompt.ignore_eos = true;
    incoming.prompt.sampling = crate::model::SamplingParameters {
        temperature: 1.0,
        top_k: 1,
        top_p: 1.0,
        min_p: 0.0,
        ..Default::default()
    };
    sender.send(WorkerMessage::Text(vec![incoming])).unwrap();

    let mut worker = fixture.worker(receiver);
    enable_speculative_worker(&mut worker, &fixture.config);
    assert_eq!(worker.admit().unwrap(), ControlFlow::Continue(true));
    let handle = worker.active[0].as_ref().unwrap().request;
    let slot = handle.slot as usize;

    advance(&mut worker, GraphKind::Init, 1, None);
    advance(&mut worker, GraphKind::Prefill, 2, Some(1));
    advance(&mut worker, GraphKind::Snapshot, 3, None);

    // Remaining grammar is "cd" (2 single-byte tokens + 1 greedy bonus = width 3).
    let step = planned(&mut worker, GraphKind::Speculative, 4);
    assert_eq!(step.lanes[0].tokens, 3);

    // Emit merged "cd", <eos>, plus a trailing bogus token 4 ("x") within the 3-token lane!
    let live = worker.scheduler.request(handle).unwrap();
    let frame = speculative_burst_frame(
        &worker,
        &step,
        4,
        slot,
        live.consumed_tokens as i64,
        live.generated_tokens as i64,
        &[cd, eos, 4],
        false,
    );
    worker.complete(GraphKind::Speculative, frame).unwrap();

    // Slot must be retired cleanly with exact accepted prefix ("b", "cd", <eos>); token 4 dropped.
    assert!(worker.active[slot].is_none());
    assert!(worker.parked.is_empty());

    let (tokens, finished) = drain_events(&mut generation);
    assert_eq!(tokens, vec![1, cd, eos]);
    assert_eq!(finished, Some((2, 3, crate::output::Termination::Eos)));
}

#[test]
fn forced_span_full_burst_ending_on_grammar_eos_with_ignore_eos_finishes_cleanly() {
    let mut fixture = Fixture::with_template(b"a{% mark %}assistant", &["<eos>"], &["cd"]);
    fixture.config.speculative_widths = vec![1, 8];
    fixture.config.speculative_fixed_width = Some(8);
    bind_sampling_grammar_enabled(&mut fixture.config);
    for graph in &mut fixture.config.contract.graphs {
        graph.inputs.retain(|binding| {
            !matches!(
                binding.source,
                crate::model::contract::ValueSource::ImageFeatureIndex
                    | crate::model::contract::ValueSource::ImageFeatureSlot
            )
        });
    }
    let eos = fixture.frontend.tokenizer().token_to_id("<eos>").unwrap();
    let cd = fixture.frontend.tokenizer().token_to_id("cd").unwrap();
    let compiler = crate::grammar::GrammarCompiler::new(
        fixture.frontend.tokenizer(),
        fixture.config.contract.vocabulary,
        &[eos],
        &[],
    )
    .unwrap();

    let grammar = compiler.compile_lark("start: \"bcd\"").unwrap();
    let (sender, receiver) = mpsc::channel();
    let (mut incoming, mut generation) = fixture.incoming(vec![0, 1], 16);
    incoming.prompt.grammar = Some(grammar);
    incoming.prompt.ignore_eos = true;
    incoming.prompt.sampling = crate::model::SamplingParameters {
        temperature: 1.0,
        top_k: 1,
        top_p: 1.0,
        min_p: 0.0,
        ..Default::default()
    };
    sender.send(WorkerMessage::Text(vec![incoming])).unwrap();

    let mut worker = fixture.worker(receiver);
    enable_speculative_worker(&mut worker, &fixture.config);
    assert_eq!(worker.admit().unwrap(), ControlFlow::Continue(true));
    let handle = worker.active[0].as_ref().unwrap().request;
    let slot = handle.slot as usize;

    advance(&mut worker, GraphKind::Init, 1, None);
    advance(&mut worker, GraphKind::Prefill, 2, Some(1));
    advance(&mut worker, GraphKind::Snapshot, 3, None);

    let step = planned(&mut worker, GraphKind::Speculative, 4);
    assert_eq!(step.lanes[0].tokens, 3);

    // Emit exactly [cd, eos] (no trailing token, non-terminal status == 1 because ignore_eos=true):
    // must finish immediately without leaving a stopped grammar live for another decode round.
    let live = worker.scheduler.request(handle).unwrap();
    let frame = speculative_burst_frame(
        &worker,
        &step,
        4,
        slot,
        live.consumed_tokens as i64,
        live.generated_tokens as i64,
        &[cd, eos],
        false,
    );
    worker.complete(GraphKind::Speculative, frame).unwrap();

    assert!(worker.active[slot].is_none());
    assert!(worker.parked.is_empty());

    let (tokens, finished) = drain_events(&mut generation);
    assert_eq!(tokens, vec![1, cd, eos]);
    assert_eq!(finished, Some((2, 3, crate::output::Termination::Eos)));
}
