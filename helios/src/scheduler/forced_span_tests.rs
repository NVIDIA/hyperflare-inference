/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Scheduler and grammar integration tests for deterministic forced-span speculative injection.

use super::*;
use crate::execution::{DEFAULT_COMPLETION_TOKEN_CAPACITY, TokenVector};

fn run_to_decode(s: &mut RequestScheduler, handles: &[RequestHandle]) -> u64 {
    let mut fence = 1u64;
    while handles
        .iter()
        .any(|&h| s.request(h).unwrap().phase != RequestPhase::Decode)
    {
        let step = s.plan().unwrap();
        s.commit(&step, Fence(fence)).unwrap();
        let recs: Vec<CompletionRecord> = match step.kind {
            GraphKind::Init | GraphKind::Snapshot => tests::state_records(s, &step, fence),
            GraphKind::Prefill => {
                let mut rows = vec![CompletionRecord::default(); s.limits.request_slots];
                for lane in &step.lanes {
                    let row = tests::records(lane.request, fence, 64, 1, 9, 1);
                    rows[lane.request.slot as usize] = row[lane.request.slot as usize].clone();
                }
                rows
            }
            other => panic!("unexpected setup graph {other:?}"),
        };
        s.complete(Fence(fence), &recs, Default::default()).unwrap();
        fence += 1;
    }
    fence
}

fn speculative_vector_row(
    handle: RequestHandle,
    fence: u64,
    consumed: i64,
    generated: i64,
    verification_width: i64,
    offered_drafts: i64,
    accepted_drafts: i64,
    emitted: &[u32],
) -> CompletionRecord {
    let mut tokens = vec![-1_i64; DEFAULT_COMPLETION_TOKEN_CAPACITY];
    for (dst, &tok) in tokens.iter_mut().zip(emitted) {
        *dst = i64::from(tok);
    }
    let pending = emitted.last().map_or(-1_i64, |&t| i64::from(t));
    CompletionRecord {
        generation: handle.generation as i64,
        submission_sequence: fence as i64,
        consumed_tokens: consumed,
        generated_tokens: generated,
        token_id: pending,
        status: 1,
        error_code: 0,
        reserved: 0,
        vector: Some(TokenVector {
            offered_drafts,
            accepted_drafts,
            emitted_count: emitted.len() as i64,
            copy_offered_mask: 0,
            model_reserved: -1,
            draft_cache_consumed: consumed.saturating_sub(1),
            verification_width,
            tokens,
        }),
    }
}

#[test]
fn plan_clear_commit_rejects_stale_widened_plan_via_epoch() {
    let mut s = tests::scheduler(2, 64, 4);
    s.enable_speculation(&[1, 2, 4, 8]).unwrap();
    let mut graphs = tests::duration_graphs(2);
    graphs
        .iter_mut()
        .filter(|g| g.kind == GraphKind::Speculative)
        .for_each(|g| g.estimated_duration_ns = 100);
    s.measured_graph_durations(&graphs).unwrap();

    let mut spec = tests::spec(64, 32);
    spec.grammar_constrained = true;
    let h = s.admit(spec).unwrap();
    let fence = run_to_decode(&mut s, &[h]);

    s.set_grammar_forced_span(h, 5).unwrap();
    let widened_plan = s.plan().unwrap();
    assert_eq!(widened_plan.lanes[0].tokens, 5);

    // Clearing forced-span width increments the request epoch and invalidates widened_plan.
    s.clear_grammar_forced_span(h).unwrap();
    assert!(s.commit(&widened_plan, Fence(fence)).is_err());

    // Re-planning produces width 1 and commits cleanly.
    let safe_plan = s.plan().unwrap();
    assert_eq!(safe_plan.lanes[0].tokens, 1);
    s.commit(&safe_plan, Fence(fence)).unwrap();
}

#[test]
fn fence_bound_observation_rejects_unsubmitted_wrong_fence_and_duplicates() {
    let mut s = tests::scheduler(2, 64, 4);
    s.enable_speculation(&[1, 2, 4, 8]).unwrap();
    let mut graphs = tests::duration_graphs(2);
    graphs
        .iter_mut()
        .filter(|g| g.kind == GraphKind::Speculative)
        .for_each(|g| g.estimated_duration_ns = 100);
    s.measured_graph_durations(&graphs).unwrap();

    let mut spec = tests::spec(64, 32);
    spec.grammar_constrained = true;
    let h = s.admit(spec).unwrap();
    let fence = run_to_decode(&mut s, &[h]);

    // Never-submitted round must be rejected.
    assert!(s.observe_grammar_forced_span(h, Fence(fence), 1, false).is_err());

    // Arm, commit, and complete a forced-span round at `fence`.
    s.set_grammar_forced_span(h, 4).unwrap();
    let step = s.plan().unwrap();
    assert_eq!(step.lanes[0].tokens, 4);
    s.commit(&step, Fence(fence)).unwrap();

    let mut rows = vec![CompletionRecord::default(); s.limits.request_slots];
    rows[h.slot as usize] = speculative_vector_row(
        h,
        fence,
        68,
        5,
        step.token_capacity as i64,
        3,
        3,
        &[10, 11, 12, 13],
    );
    s.complete(Fence(fence), &rows, Default::default()).unwrap();

    // Wrong fence is rejected without consuming pending observation.
    assert!(s.observe_grammar_forced_span(h, Fence(fence + 99), 3, false).is_err());

    // Matching fence succeeds exactly once.
    s.observe_grammar_forced_span(h, Fence(fence), 3, false).unwrap();
    assert_eq!(s.forced_span_metrics().tokens_offered, 3);
    assert_eq!(s.forced_span_metrics().tokens_accepted, 3);

    // Duplicate observation for the same fence is rejected.
    assert!(s.observe_grammar_forced_span(h, Fence(fence), 3, false).is_err());

    // Re-arming for a later round invalidates any unconsumed observation from a previous round.
    s.set_grammar_forced_span(h, 4).unwrap();
    let step2 = s.plan().unwrap();
    let fence2 = fence + 1;
    s.commit(&step2, Fence(fence2)).unwrap();
    let mut rows2 = vec![CompletionRecord::default(); s.limits.request_slots];
    rows2[h.slot as usize] = speculative_vector_row(
        h,
        fence2,
        70,
        7,
        step2.token_capacity as i64,
        3,
        1,
        &[14, 15],
    );
    s.complete(Fence(fence2), &rows2, Default::default()).unwrap();
    s.set_grammar_forced_span(h, 4).unwrap();
    assert!(s.observe_grammar_forced_span(h, Fence(fence2), 1, true).is_err());
}

#[test]
fn mixed_batch_forced_span_excludes_calibration_while_clamped_width_one_keeps_normal_path() {
    let mut s = tests::scheduler(3, 128, 6);
    s.enable_speculation(&[1, 2, 4, 8]).unwrap();
    let mut graphs = tests::duration_graphs(3);
    for g in &mut graphs {
        g.estimated_duration_ns = if g.kind == GraphKind::Speculative { 100 } else { 10 };
    }
    s.measured_graph_durations(&graphs).unwrap();

    // Lane 0: grammar-constrained, armed forced span.
    let mut g_armed = tests::spec(64, 32);
    g_armed.grammar_constrained = true;
    let h_armed = s.admit(g_armed).unwrap();

    // Lane 1: unconstrained speculative request.
    let mut free = tests::spec(64, 32);
    free.grammar_constrained = false;
    let h_free = s.admit(free).unwrap();

    // Lane 2: grammar-constrained at remaining budget 1 (clamped to width 1 even if armed!).
    let mut g_clamped = tests::spec(64, 2);
    g_clamped.grammar_constrained = true;
    let h_clamped = s.admit(g_clamped).unwrap();

    // Cannot arm forced span on unconstrained request.
    assert!(s.set_grammar_forced_span(h_free, 4).is_err());

    let fence = run_to_decode(&mut s, &[h_armed, h_free, h_clamped]);

    s.set_grammar_forced_span(h_armed, 5).unwrap();
    s.set_grammar_forced_span(h_clamped, 5).unwrap();
    assert_eq!(s.speculative_tokens(s.request(h_armed).unwrap(), 8), 5);
    assert_eq!(s.speculative_tokens(s.request(h_free).unwrap(), 8), 8);
    // Remaining output budget is 1 (max_new_tokens=2, generated=1), so h_clamped stays W=1.
    assert_eq!(s.speculative_tokens(s.request(h_clamped).unwrap(), 8), 1);

    let step = s.plan().unwrap();
    assert_eq!(step.kind, GraphKind::Speculative);
    assert!(step.requires_feedback);

    let armed_before_rounds = s.request(h_armed).unwrap().acceptance().rounds();
    let free_before_rounds = s.request(h_free).unwrap().acceptance().rounds();

    s.commit(&step, Fence(fence)).unwrap();
    let mut rows = vec![CompletionRecord::default(); s.limits.request_slots];
    for lane in &step.lanes {
        if lane.request == h_armed {
            rows[lane.request.slot as usize] = speculative_vector_row(
                h_armed,
                fence,
                64 + lane.tokens as i64,
                1 + lane.tokens as i64,
                step.token_capacity as i64,
                (lane.tokens - 1) as i64,
                (lane.tokens - 1) as i64,
                &vec![20u32; lane.tokens],
            );
        } else if lane.request == h_free {
            rows[lane.request.slot as usize] = speculative_vector_row(
                h_free,
                fence,
                64 + lane.tokens as i64,
                1 + lane.tokens as i64,
                step.token_capacity as i64,
                (lane.tokens - 1) as i64,
                (lane.tokens - 1) as i64,
                &vec![30u32; lane.tokens],
            );
        } else {
            rows[lane.request.slot as usize] = speculative_vector_row(
                h_clamped,
                fence,
                65,
                2,
                step.token_capacity as i64,
                0,
                0,
                &[40u32],
            );
        }
    }
    s.complete(Fence(fence), &rows, Default::default()).unwrap();

    // Forced-span lane must NOT mutate ordinary request acceptance profile; unconstrained lane must.
    assert_eq!(s.request(h_armed).unwrap().acceptance().rounds(), armed_before_rounds);
    if step.lanes.iter().any(|l| l.request == h_free && l.tokens > 1) {
        assert_eq!(
            s.request(h_free).unwrap().acceptance().rounds(),
            free_before_rounds + 1
        );
    }

    // Observe forced-span divergence on h_armed -> throttles width 5 down to 3 (1 + (4 >> 1)).
    s.observe_grammar_forced_span(h_armed, Fence(fence), 1, true)
        .unwrap();
    assert_eq!(s.forced_span_metrics().divergence_rollbacks, 1);
    s.set_grammar_forced_span(h_armed, 5).unwrap();
    assert_eq!(s.speculative_tokens(s.request(h_armed).unwrap(), 8), 3);

    // Park and cancel cleanly disarm armed state and count explicit disarms.
    let disarms_before = s.forced_span_metrics().disarms;
    s.finish_for_park(h_armed).unwrap();
    assert_eq!(s.forced_span_metrics().disarms, disarms_before + 1);
    assert_eq!(s.request(h_armed).unwrap().forced_span_width(), 0);

    s.cancel(h_armed).unwrap();
    s.cancel(h_free).unwrap();
    s.cancel(h_clamped).unwrap();
}


#[test]
fn gpu_confidence_forecasts_exclude_forced_span_lanes_only() {
    let mut s = tests::scheduler(2, 128, 4);
    s.enable_speculation(&[1, 2, 4, 8]).unwrap();
    let mut graphs = tests::duration_graphs(2);
    for g in &mut graphs {
        g.estimated_duration_ns = if g.kind == GraphKind::Speculative { 100 } else { 10 };
    }
    s.measured_graph_durations(&graphs).unwrap();

    let mut g_req = tests::spec(64, 32);
    g_req.grammar_constrained = true;
    let h_forced = s.admit(g_req).unwrap();
    let mut u_req = tests::spec(64, 32);
    u_req.grammar_constrained = false;
    let h_free = s.admit(u_req).unwrap();
    let fence = run_to_decode(&mut s, &[h_forced, h_free]);

    s.set_grammar_forced_span(h_forced, 4).unwrap();
    let step = s.plan().unwrap();
    assert_eq!(step.kind, GraphKind::Speculative);

    let mut rows = vec![CompletionRecord::default(); s.limits.request_slots];
    for lane in &step.lanes {
        rows[lane.request.slot as usize] = speculative_vector_row(
            lane.request,
            fence,
            64 + lane.tokens as i64,
            1 + lane.tokens as i64,
            step.token_capacity as i64,
            (lane.tokens - 1) as i64,
            (lane.tokens - 1) as i64,
            &vec![11u32; lane.tokens],
        );
    }

    let confidence = vec![vec![0.99f32; 7]; s.limits.request_slots];
    let mut forced_mask = [false; REQUEST_LANES];
    for (row, lane) in step.lanes.iter().enumerate() {
        if lane.request == h_forced {
            forced_mask[row] = true;
        }
    }

    s.observe_packed_forecasts_filtered(&step, &rows, &confidence, &[], &forced_mask);
    // Forced-span lane must not populate request forecast state; unconstrained lane may.
    assert!(!s.forecasts.has_request_forecast(h_forced.slot as usize));
    if step.lanes.iter().any(|l| l.request == h_free) {
        assert!(s.forecasts.has_request_forecast(h_free.slot as usize));
    }
}


#[test]
fn mixed_step_speculative_decode_lane_wider_than_one_commits_cleanly() {
    let mut s = tests::scheduler(2, 128, 4);
    s.enable_speculation(&[1, 2, 4, 8]).unwrap();
    s.mixed_graphs(&[(2, 4, 64)]).unwrap();
    let mut graphs = tests::duration_graphs(2);
    for g in &mut graphs {
        g.estimated_duration_ns = if g.kind == GraphKind::Speculative { 100 } else { 10 };
    }
    s.measured_graph_durations(&graphs).unwrap();

    let mut r0 = tests::spec(64, 32);
    r0.grammar_constrained = false;
    let h0 = s.admit(r0).unwrap();
    let fence = run_to_decode(&mut s, &[h0]);

    let mut r1 = tests::spec(64, 32);
    r1.prompt[0] ^= 1;
    let h1 = s.admit(r1).unwrap();
    let init = s.plan().unwrap();
    assert_eq!(init.kind, GraphKind::Init);
    s.commit(&init, Fence(fence)).unwrap();
    let recs = tests::state_records(&s, &init, fence);
    s.complete(Fence(fence), &recs, Default::default()).unwrap();

    // Construct a valid Mixed step (draft_tokens == 0, token_capacity == 4, speculative
    // decode lane width 4 on h0 + prefill lane on h1) and verify commit() accepts it.
    let plan = ScheduledPlan {
        step: ScheduledStep {
            kind: GraphKind::Mixed,
            batch_capacity: 2,
            draft_tokens: 0,
            token_capacity: 4,
            packed_token_capacity: 0,
            mixed: Some(MixedStep {
                prefill_capacity: 64,
                prefill_row: Some(1),
                speculative: true,
            }),
            lanes: vec![
                ScheduledLane {
                    request: h0,
                    start_position: 64,
                    tokens: 4,
                },
                ScheduledLane {
                    request: h1,
                    start_position: 0,
                    tokens: 64,
                },
            ],
            requires_feedback: true,
        },
        epochs: vec![s.request(h0).unwrap().epoch, s.request(h1).unwrap().epoch],
        estimated_duration_ns: 100,
        rate: ValueRate::new(100, 1.0, 0.0),
        selection_value_rate: 1.0,
        selection_log_scale: 0.0,
        selected_cost: SelectedCost::default(),
        origin: PlanOrigin::Ordinary,
        checkpoint_plans: Vec::new(),
        cold_seed_prefill: false,
        owner: Arc::clone(&s.plan_owner),
    };
    s.commit(&plan, Fence(fence + 1)).unwrap();
}

#[cfg(feature = "server")]
mod grammar_integration {
    use super::*;
    use crate::grammar::{
        DivergenceReason, ForcedSpanOutcome, GrammarCompiler, SamplingInvariance,
    };
    use serde_json::json;
    use std::collections::HashMap;
    use tokenizers::Tokenizer;

    fn gpt2_byte_char(b: u8) -> char {
        let mut bs: Vec<u8> = (b'!'..=b'~')
            .chain(0xA1..=0xAC)
            .chain(0xAE..=0xFF)
            .collect();
        let mut cs: Vec<u32> = bs.iter().map(|&x| u32::from(x)).collect();
        let mut n = 0u32;
        for byte in 0u8..=255 {
            if !bs.contains(&byte) {
                bs.push(byte);
                cs.push(256 + n);
                n += 1;
            }
        }
        let pos = bs.iter().position(|&x| x == b).unwrap();
        char::from_u32(cs[pos]).unwrap()
    }

    fn encode_byte_level(s: &str, map: &[char]) -> String {
        s.bytes().map(|b| map[b as usize]).collect()
    }

    fn tool_call_tokenizer() -> (Tokenizer, HashMap<String, u32>) {
        let byte_to_char: Vec<char> = (0u8..=255).map(gpt2_byte_char).collect();
        let mut vocab = serde_json::Map::new();
        for b in 0u8..=255 {
            vocab.insert(byte_to_char[b as usize].to_string(), json!(b));
        }
        let mut next_id = 256u32;
        let mut merges: Vec<serde_json::Value> = Vec::new();
        let mut add_merge = |left: &str, right: &str| {
            let l = encode_byte_level(left, &byte_to_char);
            let r = encode_byte_level(right, &byte_to_char);
            let merged = format!("{l}{r}");
            if !vocab.contains_key(&merged) {
                merges.push(json!(format!("{l} {r}")));
                vocab.insert(merged, json!(next_id));
                next_id += 1;
            }
        };
        add_merge("{", "\"");
        add_merge("\"", ":");
        add_merge("\":", "\"");
        add_merge("\"", ",");
        add_merge("\",", "\"");
        add_merge("n", "a");
        add_merge("na", "m");
        add_merge("nam", "e");
        add_merge("a", "r");
        add_merge("ar", "g");
        add_merge("arg", "s");
        add_merge("p", "a");
        add_merge("pa", "t");
        add_merge("pat", "h");

        let eos_id = next_id;
        let tokenizer_json = json!({
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": [
                {"id": eos_id, "content": "<|eos|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}
            ],
            "normalizer": null,
            "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false, "use_regex": false},
            "post_processor": null,
            "decoder": {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false, "use_regex": false},
            "model": {
                "type": "BPE",
                "dropout": null,
                "unk_token": null,
                "continuing_subword_prefix": "",
                "end_of_word_suffix": "",
                "fuse_unk": false,
                "vocab": vocab,
                "merges": merges
            }
        });
        let tokenizer = Tokenizer::from_bytes(tokenizer_json.to_string()).unwrap();
        let lookup: HashMap<String, u32> = tokenizer.get_vocab(true).into_iter().collect();
        (tokenizer, lookup)
    }

    #[test]
    fn forced_span_widens_grammar_speculative_round_and_disarms_on_completion() {
        let (tokenizer, vocab) = tool_call_tokenizer();
        let eos = vocab["<|eos|>"];
        let compiler = GrammarCompiler::new(&tokenizer, vocab.len() + 16, &[eos], &[]).unwrap();
        let lark = r#"start: "{\"name\":\"read\",\"args\":{\"path\":\"" /[^"]+/ "\"}}""#;
        let mut grammar = compiler.compile_lark(lark).unwrap();

        let mut s = tests::scheduler(2, 64, 4);
        s.enable_speculation(&[1, 2, 4, 8]).unwrap();
        let mut graphs = tests::duration_graphs(2);
        graphs
            .iter_mut()
            .filter(|g| g.kind == GraphKind::Speculative)
            .for_each(|g| g.estimated_duration_ns = 100);
        s.measured_graph_durations(&graphs).unwrap();

        let mut spec = tests::spec(64, 32);
        spec.grammar_constrained = true;
        let handle = s.admit(spec).unwrap();
        let fence = run_to_decode(&mut s, &[handle]);

        // Without arming forced span, grammar-constrained request stays capped at width 1.
        let baseline = s.plan().unwrap();
        assert_eq!(baseline.kind, GraphKind::Speculative);
        assert_eq!(baseline.lanes[0].tokens, 1);
        assert!(baseline.requires_feedback);

        // Arming from deterministic forced-span proposal widens the speculative verify round while
        // keeping requires_feedback = true so the CPU grammar matcher validates before any next step.
        let proposal = grammar
            .forced_span_proposal(16, SamplingInvariance::greedy())
            .unwrap()
            .expect("strict tool-call grammar must produce a forced span");
        assert!(proposal.exact_verify_width >= 4);
        s.set_grammar_forced_span(handle, proposal.exact_verify_width)
            .unwrap();
        assert_eq!(
            s.request(handle).unwrap().forced_span_width(),
            proposal.exact_verify_width
        );

        let widened = s.plan().unwrap();
        assert_eq!(widened.kind, GraphKind::Speculative);
        assert!(
            widened.lanes[0].tokens >= 4,
            "expected widened lane, got {}",
            widened.lanes[0].tokens
        );
        assert!(widened.requires_feedback);

        let planned_width = widened.lanes[0].tokens;
        s.commit(&widened, Fence(fence)).unwrap();
        // Pending GPU work blocks re-arming until completion feedback arrives.
        assert!(s.set_grammar_forced_span(handle, 4).is_err());

        let emitted: Vec<u32> = proposal.tokens.iter().copied().take(planned_width).collect();
        let outcome = grammar
            .verify_proposed_prefix_burst(&proposal.tokens, &emitted, SamplingInvariance::greedy())
            .unwrap();
        assert_eq!(
            outcome,
            ForcedSpanOutcome::Accepted {
                accepted: planned_width,
                matched_prefix: planned_width,
                stopped: false,
            }
        );

        let mut rows = vec![CompletionRecord::default(); s.limits.request_slots];
        rows[handle.slot as usize] = speculative_vector_row(
            handle,
            fence,
            64 + planned_width as i64,
            1 + planned_width as i64,
            widened.token_capacity as i64,
            (planned_width - 1) as i64,
            (planned_width - 1) as i64,
            &emitted,
        );
        s.complete(Fence(fence), &rows, Default::default()).unwrap();
        assert_eq!(s.request(handle).unwrap().forced_span_width(), 0);
        s.observe_grammar_forced_span(
            handle,
            Fence(fence),
            planned_width - 1,
            outcome.is_diverged(),
        )
        .unwrap();

        let metrics = s.forced_span_metrics();
        assert_eq!(metrics.proposals_armed, 1);
        assert_eq!(metrics.rounds_scheduled, 1);
        assert_eq!(metrics.tokens_offered, (planned_width - 1) as u64);
        assert_eq!(metrics.tokens_accepted, (planned_width - 1) as u64);
        assert_eq!(metrics.divergence_rollbacks, 0);
        assert_eq!(metrics.disarms, 0);

        // Without re-arming, the next plan falls back cleanly to W=1.
        let next = s.plan().unwrap();
        assert_eq!(next.lanes[0].tokens, 1);

        // Verify mid-span divergence on the remaining forced span triggers exact rollback & backoff.
        let next_prop = grammar
            .forced_span_proposal(8, SamplingInvariance::greedy())
            .unwrap()
            .unwrap();
        let saved = grammar.checkpoint();
        let bad = u32::from(b'Z');
        let div_outcome = grammar
            .verify_proposed_prefix_burst(
                &next_prop.tokens,
                &[next_prop.tokens[0], bad],
                SamplingInvariance::greedy(),
            )
            .unwrap();
        assert_eq!(
            div_outcome,
            ForcedSpanOutcome::Diverged {
                accepted: 1,
                matched_prefix: 1,
                rejected_token: bad,
                rollback_tokens: 1,
                reason: DivergenceReason::GrammarForbidden,
            }
        );
        grammar.restore(saved).unwrap();
    }
}
