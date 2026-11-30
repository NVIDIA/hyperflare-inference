/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Selection with a price on the wait for first output.

use super::*;

const PREFILL: [usize; 4] = [64, 256, 1024, 4096];

fn prefill_ns(capacity: usize) -> u64 {
    15 * MS + capacity as u64 * MS / 10
}

/// Which prefill families the catalog holds beside ordinary prefill.
#[derive(Clone, Copy, Default)]
struct Catalog {
    terminal: bool,
    scored: bool,
    vision: bool,
}

/// A catalog shaped like a tensor-parallel core: a prefill launch costs 15 ms plus
/// 0.1 ms per token of capacity, a generation round 15 to 30 ms for one stream plus
/// 2 ms for each further row, a vision graph 20 ms, and a state operation 0.1 ms.
fn catalog_engine(active: usize, price: f64, catalog: Catalog) -> RequestScheduler {
    let mut s = RequestScheduler::new(
        [23; 32],
        SchedulerLimits {
            max_active: active,
            request_slots: active.next_power_of_two(),
            max_sequence_tokens: 65536,
            prefill_chunk_size: 4096,
            pages: 32768,
            snapshots: 256,
        },
        SchedulerCapabilities {
            completion_token_capacity: 16,
            vocabulary: 1024,
            page_tokens: 64,
            vision: if catalog.vision {
                crate::model::VisionCapabilities {
                    feature_slots: active,
                    features_per_request: 4096,
                    max_images: 4,
                    patches_per_feature: 4,
                    patch_capacities: vec![256, 1024],
                }
            } else {
                crate::model::VisionCapabilities::disabled()
            },
            draft_pages_per_request: 0,
            completion_inputs: vec![],
            speculative_allocations: vec![],
            state_rows_per_request: None,
        },
    )
    .unwrap();
    s.prefill_graphs(&PREFILL).unwrap();
    if catalog.terminal {
        s.terminal_prefill_graphs(&[256, 1024, 4096]).unwrap();
    }
    if catalog.scored {
        s.scored_prefill_graphs(&PREFILL).unwrap();
    }
    s.enable_speculation(&[1, 3, 8]).unwrap();
    let mut graphs = super::super::tests::duration_graphs(active);
    graphs.retain(|g| g.kind != GraphKind::Prefill || PREFILL.contains(&g.token_capacity));
    for kind in [GraphKind::TerminalPrefill, GraphKind::ScoredPrefill] {
        let family: Vec<_> = graphs
            .iter()
            .filter(|g| g.kind == GraphKind::Prefill)
            .cloned()
            .map(|mut graph| {
                graph.kind = kind;
                graph.name = format!("{kind:?}-{}", graph.token_capacity);
                graph
            })
            .collect();
        graphs.extend(family);
    }
    for g in &mut graphs {
        g.estimated_duration_ns = match g.kind {
            GraphKind::Prefill => prefill_ns(g.token_capacity),
            GraphKind::TerminalPrefill => prefill_ns(g.token_capacity) + 2 * MS,
            GraphKind::ScoredPrefill => prefill_ns(g.token_capacity) + 5 * MS,
            GraphKind::Decode => (15 + 2 * (g.batch_capacity as u64 - 1)) * MS,
            GraphKind::Speculative => {
                let solo = match g.token_capacity {
                    1 => 15 * MS,
                    3 => 17_300_000,
                    8 => 30 * MS,
                    n => (15 + 2 * n as u64) * MS,
                };
                solo + 2 * (g.batch_capacity as u64 - 1) * MS
            }
            GraphKind::Vision => 20 * MS,
            _ => MS / 10,
        };
    }
    s.measured_graph_durations(&graphs).unwrap();
    s.configure_policy(PolicyConfig { first_output_age_price: price, ..s.policy }).unwrap();
    s
}

fn returning_engine(active: usize, price: f64) -> RequestScheduler {
    catalog_engine(active, price, Catalog::default())
}

/// Admits `count` streams and steps them into generation with learned full acceptance.
fn decoders(s: &mut RequestScheduler, count: usize) -> Vec<RequestHandle> {
    let handles: Vec<_> = (0..count).map(|id| add(s, 100 + id as u32, 64, 4096)).collect();
    ready(s, &handles);
    for &handle in &handles {
        for _ in 0..128 {
            s.request_mut(handle)
                .unwrap()
                .acceptance
                .observe(0, 7, 7, true, None);
        }
    }
    for _ in 0..40 {
        step(s, 7);
    }
    handles
}

fn generation(kind: GraphKind) -> bool {
    matches!(kind, GraphKind::Speculative | GraphKind::Decode)
}

/// Steps until `handle` publishes its first output. Returns the elapsed time, the
/// generation rounds that ran first, and the graphs that served the request.
fn first_output(
    s: &mut RequestScheduler,
    handle: RequestHandle,
) -> (u64, usize, Vec<(GraphKind, usize)>) {
    let start = s.now_ns;
    let mut rounds = 0;
    let mut served = Vec::new();
    for _ in 0..4000 {
        if s.request(handle).unwrap().phase == RequestPhase::Vision {
            s.conditioned_inputs_ready(handle, true).unwrap();
        }
        let plan = step(s, 7);
        if plan.lanes.iter().any(|lane| lane.request == handle) {
            served.push((plan.kind, plan.token_capacity));
        }
        if s.request(handle).is_ok_and(|r| r.generated_tokens > 0) {
            return (s.now_ns - start, rounds, served);
        }
        rounds += usize::from(generation(plan.kind));
    }
    panic!("request did not reach its first output");
}

/// Runs a turn of `prompt` prompt tokens and `output` generated tokens to its
/// terminal checkpoint on an otherwise idle scheduler and returns its history.
fn seed_turn(s: &mut RequestScheduler, id: u32, prompt: usize, output: u32) -> Vec<u32> {
    let seed = add(s, id, prompt, output);
    while s.request(seed).is_ok() {
        step(s, 0);
    }
    let mut tokens = vec![id; prompt];
    tokens.extend(std::iter::repeat_n(99, output as usize));
    tokens
}

fn spec(prompt: Vec<u32>, message_boundaries: Vec<usize>) -> RequestSpec {
    RequestSpec {
        prompt,
        message_boundaries,
        conditioning: vec![],
        max_new_tokens: 64,
        grammar_constrained: false,
        prompt_logprobs: false,
        growable_output: false,
    }
}

/// Admits the continuation of a seeded turn: its history, `appended` tool-result
/// tokens that end a message, and a two-token generation prefix.
fn returning(s: &mut RequestScheduler, mut tokens: Vec<u32>, appended: usize) -> RequestHandle {
    tokens.extend(std::iter::repeat_n(7, appended));
    let boundary = tokens.len();
    tokens.extend([8; 2]);
    s.admit(spec(tokens, vec![boundary])).unwrap()
}

/// What a request needed to reach its first output beside `count` decoders.
fn fresh_prompt(count: usize, price: f64) -> (u64, usize, Vec<(GraphKind, usize)>) {
    let mut s = returning_engine(32, price);
    decoders(&mut s, count);
    let prompt = add(&mut s, 1, 197, 4096);
    first_output(&mut s, prompt)
}

#[test]
fn short_prompt_beside_decoders_reaches_first_output_within_a_few_rounds() {
    for count in [8, 16, 31] {
        let (elapsed, rounds, served) = fresh_prompt(count, 1.0);
        assert_eq!(served, [(GraphKind::Init, 1), (GraphKind::Prefill, 256)]);
        assert!(rounds <= 4, "count={count} rounds={rounds}");
        assert!(elapsed <= 300 * MS, "count={count} elapsed={} ms", elapsed / MS);
        // Without the price the same prompt waits behind many rounds.
        let (unpriced, waited, _) = fresh_prompt(count, 0.0);
        assert!(waited >= 15, "count={count} rounds={waited}");
        assert!(unpriced >= 3 * elapsed, "count={count} unpriced={} ms", unpriced / MS);
    }
}

fn returning_prompt(count: usize, price: f64) -> (u64, usize, Vec<(GraphKind, usize)>) {
    let mut s = returning_engine(32, price);
    let history = seed_turn(&mut s, 1, 2048, 16);
    decoders(&mut s, count);
    let prompt = returning(&mut s, history, 197);
    assert_eq!(s.request(prompt).unwrap().phase, RequestPhase::Restore);
    assert_eq!(s.request(prompt).unwrap().reused_prompt_tokens(), 2063);
    first_output(&mut s, prompt)
}

#[test]
fn returning_request_runs_restore_prefill_snapshot_and_tail_within_a_few_rounds() {
    let sequence = [
        (GraphKind::Restore, 1),
        (GraphKind::Prefill, 256),
        (GraphKind::Snapshot, 1),
        (GraphKind::Prefill, 64),
    ];
    for count in [8, 16, 31] {
        let (elapsed, rounds, served) = returning_prompt(count, 1.0);
        assert_eq!(served, sequence);
        assert!(rounds <= 8, "count={count} rounds={rounds}");
        assert!(elapsed <= 600 * MS, "count={count} elapsed={} ms", elapsed / MS);
        let (unpriced, waited, served) = returning_prompt(count, 0.0);
        assert_eq!(served, sequence);
        assert!(waited >= 25, "count={count} rounds={waited}");
        assert!(unpriced >= 3 * elapsed, "count={count} unpriced={} ms", unpriced / MS);
    }
}

#[test]
fn terminal_scored_and_vision_prompts_earn_the_price_through_their_own_graphs() {
    let terminal = Catalog { terminal: true, ..Default::default() };
    let scored = Catalog { scored: true, ..Default::default() };
    let vision = Catalog { vision: true, ..Default::default() };
    let run = |catalog: Catalog, price: f64| {
        let mut s = catalog_engine(32, price, catalog);
        decoders(&mut s, 16);
        let prompt = if catalog.scored {
            let mut spec = spec(vec![1; 700], vec![]);
            spec.prompt_logprobs = true;
            s.admit(spec).unwrap()
        } else if catalog.vision {
            let mut spec = spec(vec![1; 104], vec![]);
            spec.conditioning = vec![ConditioningEvent { position: 17, identity: [3; 32] }];
            let prompt = s.admit(spec).unwrap();
            let image = ConditionedInput { token_span: 17..81, feature_range: 0..64, patches: 256 };
            s.set_conditioned_inputs(prompt, &[image]).unwrap();
            prompt
        } else {
            add(&mut s, 1, 1500, 4096)
        };
        first_output(&mut s, prompt)
    };
    for (catalog, kinds) in [
        (terminal, vec![GraphKind::Init, GraphKind::TerminalPrefill]),
        (scored, vec![GraphKind::Init, GraphKind::ScoredPrefill]),
        (vision, vec![GraphKind::Init, GraphKind::Vision, GraphKind::Prefill]),
    ] {
        let (elapsed, rounds, served) = run(catalog, 1.0);
        let (unpriced, waited, _) = run(catalog, 0.0);
        let mut order: Vec<_> = served.iter().map(|(kind, _)| *kind).collect();
        order.dedup();
        assert_eq!(order, kinds);
        assert!(3 * elapsed <= 2 * unpriced && rounds < waited,
            "{kinds:?} elapsed={} ms rounds={rounds} unpriced={} ms rounds={waited}",
            elapsed / MS, unpriced / MS);
    }
}

/// A 24,244-token prompt, then twelve 197-token prompts 250 ms apart, beside sixteen
/// decoders. Returns the long prompt's time to first output, the short prompts'
/// times, and the longest gap between two deliveries of one decoder.
fn long_prompt_and_short_arrivals(price: f64) -> (u64, Vec<u64>, u64) {
    let mut s = returning_engine(32, price);
    let streams = decoders(&mut s, 16);
    let long = add(&mut s, 1, 24_244, 4096);
    let start = s.now_ns;
    let mut shorts: Vec<(RequestHandle, u64, Option<u64>)> = Vec::new();
    let mut long_done = None;
    let mut last = vec![s.now_ns; streams.len()];
    let mut gap = 0;
    for _ in 0..4000 {
        if shorts.len() < 12 && s.now_ns >= start + (shorts.len() as u64 + 1) * 250 * MS {
            let short = add(&mut s, 2 + shorts.len() as u32, 197, 4096);
            shorts.push((short, s.now_ns, None));
        }
        let plan = step(&mut s, 7);
        if generation(plan.kind) {
            for lane in &plan.lanes {
                if let Some(stream) = streams.iter().position(|h| *h == lane.request) {
                    gap = gap.max(s.now_ns - last[stream]);
                    last[stream] = s.now_ns;
                }
            }
        }
        for (short, arrival, done) in &mut shorts {
            if done.is_none() && s.request(*short).unwrap().generated_tokens > 0 {
                *done = Some(s.now_ns - *arrival);
            }
        }
        if long_done.is_none() && s.request(long).unwrap().generated_tokens > 0 {
            long_done = Some(s.now_ns - start);
        }
        if long_done.is_some() && shorts.len() == 12 && shorts.iter().all(|short| short.2.is_some()) {
            break;
        }
    }
    let shorts = shorts.into_iter().map(|short| short.2.expect("short prompt finished")).collect();
    (long_done.expect("long prompt finished"), shorts, gap)
}

#[test]
fn long_prompt_completes_beside_repeated_short_arrivals() {
    let (long, shorts, gap) = long_prompt_and_short_arrivals(1.0);
    let (unpriced_long, unpriced_shorts, unpriced_gap) = long_prompt_and_short_arrivals(0.0);
    assert!(shorts.iter().all(|wait| *wait <= 400 * MS), "shorts={shorts:?}");
    assert!(unpriced_shorts.iter().all(|wait| *wait >= 1000 * MS), "shorts={unpriced_shorts:?}");
    // Serving the short prompts earlier does not hold the long prompt back, and the
    // decoders' longest gap does not grow.
    assert!(long <= unpriced_long + unpriced_long / 20,
        "long={} ms unpriced={} ms", long / MS, unpriced_long / MS);
    assert!(gap <= unpriced_gap + unpriced_gap / 4,
        "gap={} ms unpriced={} ms", gap / MS, unpriced_gap / MS);
}

/// Admits prompts of `lengths` 70 ms apart beside eight decoders and returns the
/// prompt, capacity, and tokens of each prefill launch until all have first output.
fn staggered_prompts(price: f64, lengths: [usize; 3]) -> Vec<(usize, usize, usize)> {
    let mut s = returning_engine(32, price);
    decoders(&mut s, 8);
    let start = s.now_ns;
    let mut prompts = Vec::new();
    let mut launches = Vec::new();
    for _ in 0..3000 {
        if prompts.len() < 3 && s.now_ns >= start + prompts.len() as u64 * 70 * MS {
            prompts.push(add(&mut s, 1 + prompts.len() as u32, lengths[prompts.len()], 4096));
        }
        let plan = step(&mut s, 7);
        if plan.kind.is_prefill() {
            let prompt = prompts.iter().position(|h| *h == plan.lanes[0].request).unwrap();
            launches.push((prompt, plan.token_capacity, plan.lanes[0].tokens));
        }
        if prompts.len() == 3 && prompts.iter().all(|h| s.request(*h).unwrap().generated_tokens > 0) {
            return launches;
        }
    }
    panic!("prompts did not reach first output");
}

#[test]
fn prompts_of_unequal_age_are_served_oldest_first_and_shortest_first() {
    // Equal prompts run in arrival order. Without the price the newest ran first.
    let fitted = |prompt| (prompt, 1024, 900);
    assert_eq!(staggered_prompts(1.0, [900; 3]), [fitted(0), fitted(1), fitted(2)]);
    assert_eq!(staggered_prompts(0.0, [900; 3])[0], fitted(2));
    // A short prompt outranks older, longer ones, and the 3,000-token prompt still
    // advances through the capacities its tokens fill.
    for lengths in [[3000, 900, 197], [197, 900, 3000]] {
        let launches = staggered_prompts(1.0, lengths);
        let length = |launch: &(usize, usize, usize)| lengths[launch.0];
        assert_eq!((length(&launches[0]), launches[0].1, launches[0].2), (197, 256, 197));
        assert_eq!((length(&launches[1]), launches[1].1, launches[1].2), (900, 1024, 900));
        let long: Vec<_> = launches[2..].iter().map(|launch| {
            assert_eq!(length(launch), 3000);
            (launch.1, launch.2)
        }).collect();
        assert_eq!(long, [(1024, 1024), (1024, 1024), (1024, 952)]);
    }
}

/// The values of one decision and every field of the plan it selects.
type Decision = (Vec<[u64; 10]>, u64, u64, Option<(GraphKind, usize, usize, Vec<ScheduledLane>, u64, u64)>);

fn decision(s: &RequestScheduler) -> Decision {
    let (values, age_price, scale) = s.lane_values(s.window_remaining().unwrap_or(0));
    let values = values
        .iter()
        .map(|v| [v.prefill_token, v.output_token, v.delivery, v.terminal, v.age_price, v.age_ms,
            v.reference_delivery_ms, v.first_output_age_price, v.first_output_reference_ms,
            v.first_output_age_ms].map(f64::to_bits))
        .collect();
    let plan = s.plan().map(|plan| (plan.kind, plan.batch_capacity, plan.token_capacity,
        plan.lanes.clone(), plan.selection_value_rate().to_bits(), plan.selection_log_scale().to_bits()));
    (values, age_price.to_bits(), scale.to_bits(), plan)
}

/// Decisions over prompts of unequal age and length with no decoder, until the first
/// of them is about to produce output.
fn prompt_only_decisions(price: f64) -> Vec<Decision> {
    let mut s = returning_engine(8, price);
    let lengths = [24_244, 12_000, 8_300, 9_000];
    let start = s.now_ns;
    let mut prompts = Vec::new();
    let mut decisions = Vec::new();
    loop {
        if prompts.len() < lengths.len() && s.now_ns >= start + prompts.len() as u64 * 70 * MS {
            prompts.push(add(&mut s, 1 + prompts.len() as u32, lengths[prompts.len()], 4096));
        }
        decisions.push(decision(&s));
        let plan = s.plan().unwrap();
        if plan.kind.is_prefill() {
            let request = s.request(plan.lanes[0].request).unwrap();
            if request.consumed_tokens as usize + plan.lanes[0].tokens == request.prompt_tokens {
                return decisions;
            }
        }
        step(&mut s, 7);
    }
}

#[test]
fn prompts_without_a_decoder_select_the_same_graphs_at_any_price() {
    let unpriced = prompt_only_decisions(0.0);
    // Several capacities ran and the prompts waited for unequal times.
    let capacities: std::collections::BTreeSet<_> = unpriced.iter()
        .filter_map(|decision| decision.3.as_ref())
        .filter(|plan| plan.0 == GraphKind::Prefill)
        .map(|plan| plan.2)
        .collect();
    assert!(capacities.len() >= 2 && unpriced.len() >= 8, "{capacities:?} {}", unpriced.len());
    for price in [0.5, 1.0, 1e6] {
        assert!(prompt_only_decisions(price) == unpriced, "price={price}");
    }
}

#[test]
fn price_zero_and_the_throughput_preset_carry_no_first_output_term() {
    assert_eq!(PolicyConfig::default().first_output_age_price, 0.0);
    assert_eq!(PolicyConfig::throughput().first_output_age_price, 0.0);
    let mut s = returning_engine(32, 0.0);
    let streams = decoders(&mut s, 8);
    let prompts = [add(&mut s, 1, 197, 4096), add(&mut s, 2, 3000, 4096)];
    s.advance_to(s.now_ns + 50 * MS).unwrap();
    let (values, age_price, scale) = s.lane_values(0);
    assert!(values.iter().all(|value| value.first_output_age_price == 0.0
        && value.first_output(40.0, 0.0) == 0.0));
    s.policy.first_output_age_price = 1.0;
    let (priced_values, priced_age_price, priced_scale) = s.lane_values(0);
    // The price credits the waiting prompts and leaves the decoders' clocks, the
    // common waiting cost, and the scale of this decision as they were.
    assert_eq!((priced_age_price, priced_scale), (age_price, scale));
    for stream in streams {
        let (before, after) = (values[stream.slot as usize], priced_values[stream.slot as usize]);
        assert_eq!((after.age_price, after.age_ms, after.reference_delivery_ms, after.delivery,
            after.first_output_age_price),
            (before.age_price, before.age_ms, before.reference_delivery_ms, before.delivery, 0.0));
    }
    // Ten clocked streams would share the eight rows of the 29 ms width-one round.
    for prompt in prompts {
        let value = priced_values[prompt.slot as usize];
        assert_eq!(value.first_output_age_price, (-scale).exp());
        assert_eq!(value.first_output_reference_ms, 10.0 * 29.0 / 8.0);
        assert_eq!(value.first_output_age_ms, 50.0);
        assert_eq!(value.age_price, 0.0);
    }
}

#[test]
fn readmitted_request_waits_from_its_last_published_output() {
    let mut s = returning_engine(32, 1.0);
    decoders(&mut s, 8);
    let now = s.now_ns;
    let first = add(&mut s, 1, 197, 4096);
    let readmitted = add(&mut s, 2, 197, 4096);
    s.set_arrival(first, now - 900 * MS, None).unwrap();
    s.set_arrival(readmitted, now - 900 * MS, Some(now - 100 * MS)).unwrap();
    assert!(s.set_arrival(readmitted, now, Some(now + 1)).is_err());
    let (values, _, _) = s.lane_values(0);
    assert_eq!(values[first.slot as usize].first_output_age_ms, 900.0);
    assert_eq!(values[readmitted.slot as usize].first_output_age_ms, 100.0);
}

/// The batch-one candidate of a state operation in the next decision.
fn candidate(s: &RequestScheduler, kind: GraphKind) -> Candidate {
    let (values, age_price, _) = s.lane_values(0);
    let mut candidates = Vec::new();
    s.candidates(&mut candidates, &values, age_price);
    candidates.into_iter().find(|c| c.kind == kind && c.batch == 1).unwrap()
}

/// A returning request in its restore phase beside eight decoders.
fn restoring(price: f64) -> (RequestScheduler, RequestHandle) {
    let mut s = returning_engine(32, price);
    let history = seed_turn(&mut s, 1, 2048, 16);
    decoders(&mut s, 8);
    let prompt = returning(&mut s, history, 197);
    s.advance_to(s.now_ns + 30 * MS).unwrap();
    (s, prompt)
}

#[test]
fn remaining_work_counts_measured_chunks_snapshots_and_tails() {
    let (mut s, prompt) = restoring(1.0);
    let (chunk, tail, copy) = (prefill_ns(256), prefill_ns(64), MS / 10);
    let request = s.request(prompt).unwrap();
    let consumed = request.consumed_tokens as usize;
    // The terminal checkpoint of the seed turn omits its last generated token. The
    // message boundary bounds the chunk at 198 tokens, although the 256-token
    // graph could hold the whole 200-token remainder.
    assert_eq!(request.prompt_tokens - consumed, 200);
    assert_eq!(s.estimated_checkpoint_cut(request), Some(consumed + 198));
    assert_eq!(s.prefill_work(request, 256), 198);
    assert_eq!(s.first_output_remaining_ns(request, None, GraphKind::Restore, 0), Some(chunk + copy + tail));
    assert_eq!(s.first_output_remaining_ns(request, None, GraphKind::Prefill, 198), Some(copy + tail));
    // A chunk that stops short of the boundary leaves the rest of that interval too.
    assert_eq!(s.first_output_remaining_ns(request, None, GraphKind::Prefill, 64),
        Some(chunk + copy + tail));
    // The restore earns the price while every graph on the way is measured. An
    // unmeasured tail or snapshot leaves no estimate, and the restore scores as it
    // does without the price.
    let restore = |s: &mut RequestScheduler, price: f64| {
        s.policy.first_output_age_price = price;
        let rate = candidate(s, GraphKind::Restore).rate;
        s.policy.first_output_age_price = 1.0;
        rate.score
    };
    assert!(restore(&mut s, 1.0) > restore(&mut s, 0.0));
    for (kind, capacity, nanos) in [(GraphKind::Prefill, 64, tail), (GraphKind::Snapshot, 1, copy)] {
        let batches = if kind == GraphKind::Snapshot {
            s.costs.batches(kind).to_vec()
        } else {
            vec![1]
        };
        for &batch in &batches {
            set_cost(&mut s, kind, batch, capacity, 0);
        }
        let request = s.request(prompt).unwrap();
        assert_eq!(s.first_output_remaining_ns(request, None, GraphKind::Restore, 0), None);
        assert_eq!(s.first_output_remaining_ns(request, None, GraphKind::Prefill, 198), None);
        assert_eq!(restore(&mut s, 1.0), restore(&mut s, 0.0));
        for &batch in &batches {
            set_cost(&mut s, kind, batch, capacity, nanos);
        }
    }
}

#[test]
fn snapshot_before_a_tail_leaves_only_the_tail() {
    let (mut s, prompt) = restoring(1.0);
    for _ in 0..200 {
        if s.request(prompt).unwrap().phase == RequestPhase::Snapshot {
            break;
        }
        step(&mut s, 7);
    }
    let request = s.request(prompt).unwrap();
    assert_eq!(request.phase, RequestPhase::Snapshot);
    assert_eq!(request.prompt_tokens - request.consumed_tokens as usize, 2);
    assert_eq!(s.first_output_remaining_ns(request, None, GraphKind::Snapshot, 0), Some(prefill_ns(64)));
    assert_eq!(s.first_output_remaining_ns(request, None, GraphKind::Prefill, 2), Some(0));
}

/// Score of the best sequence of a 0.1 ms state operation and a prefill chunk for
/// `prompt`, with the first-output value counted once, over the whole sequence.
fn sequence_score(s: &RequestScheduler, prompt: RequestHandle) -> f64 {
    let (values, age_price, _) = s.lane_values(0);
    let request = s.request(prompt).unwrap();
    let value = values[prompt.slot as usize];
    assert!(value.first_output_age_price > 0.0);
    PREFILL
        .iter()
        .map(|&capacity| {
            let work = s.prefill_work(request, capacity);
            let horizon = MS / 10 + prefill_ns(capacity);
            let remaining = s.first_output_remaining_ns(request, None, GraphKind::Prefill, work).unwrap();
            let finishes = request.consumed_tokens as usize + work == request.prompt_tokens;
            let expected = value.prefill(work, finishes)
                + value.first_output(horizon as f64 / 1e6, remaining as f64 / 1e6);
            ValueRate::new(horizon, expected, age_price)
        })
        .max_by(|a, b| a.compare(*b))
        .unwrap()
        .score
}

#[test]
fn two_stage_lookahead_credits_a_first_output_lane_once() {
    let (mut s, prompt) = restoring(1.0);
    let restore = candidate(&s, GraphKind::Restore);
    assert_eq!(restore.mask, 1 << prompt.slot);
    let expected = sequence_score(&s, prompt);
    assert!((restore.rate.score - expected).abs() <= 1e-12 * expected, "{} {expected}", restore.rate.score);
    for _ in 0..200 {
        if s.request(prompt).unwrap().phase == RequestPhase::Snapshot {
            break;
        }
        step(&mut s, 7);
    }
    let snapshot = candidate(&s, GraphKind::Snapshot);
    assert_eq!(snapshot.mask, 1 << prompt.slot);
    let expected = sequence_score(&s, prompt);
    assert!((snapshot.rate.score - expected).abs() <= 1e-12 * expected, "{} {expected}", snapshot.rate.score);
}

/// Admits a prompt with `images` 256-patch images and `text` further tokens, and
/// steps it into its vision phase without marking its inputs ready, so that no
/// vision graph runs yet.
fn vision_prompt(s: &mut RequestScheduler, id: u32, images: usize, text: usize) -> RequestHandle {
    let mut spec = spec(vec![id; 40 + 80 * images + text], vec![]);
    spec.conditioning = (0..images)
        .map(|image| ConditioningEvent { position: (17 + 80 * image) as u64, identity: [id as u8 + image as u8; 32] })
        .collect();
    let prompt = s.admit(spec).unwrap();
    let inputs: Vec<_> = (0..images)
        .map(|image| ConditionedInput {
            token_span: 17 + 80 * image..81 + 80 * image,
            feature_range: 64 * image..64 * (image + 1),
            patches: 256,
        })
        .collect();
    s.set_conditioned_inputs(prompt, &inputs).unwrap();
    for _ in 0..200 {
        if s.request(prompt).unwrap().phase == RequestPhase::Vision {
            return prompt;
        }
        step(s, 7);
    }
    panic!("request did not reach its vision phase");
}

#[test]
fn vision_before_the_finishing_prefill_leaves_no_remaining_work() {
    let mut s = catalog_engine(32, 1.0, Catalog { vision: true, ..Default::default() });
    decoders(&mut s, 8);
    let prompt = vision_prompt(&mut s, 1, 1, 0);
    s.conditioned_inputs_ready(prompt, true).unwrap();
    s.advance_to(s.now_ns + 500 * MS).unwrap();
    let (values, age_price, _) = s.lane_values(0);
    let request = s.request(prompt).unwrap();
    let value = values[prompt.slot as usize];
    assert!(value.first_output_age_price > 0.0);
    let vision = 20 * MS;
    let whole = request.prompt_tokens - request.consumed_tokens as usize;
    // The sequence executes the image, so only prompt work after the chunk remains.
    assert_eq!(s.first_output_remaining_ns(request, Some(GraphKind::Vision), GraphKind::Prefill, whole), Some(0));
    assert_eq!(s.first_output_remaining_ns(request, None, GraphKind::Prefill, whole), Some(vision));
    let expected = PREFILL
        .iter()
        .map(|&capacity| {
            let work = s.prefill_work(request, capacity);
            let horizon = vision + prefill_ns(capacity);
            let remaining = s
                .first_output_remaining_ns(request, Some(GraphKind::Vision), GraphKind::Prefill, work)
                .unwrap();
            let finishes = request.consumed_tokens as usize + work == request.prompt_tokens;
            ValueRate::new(
                horizon,
                value.prefill(work, finishes) + value.first_output(horizon as f64 / 1e6, remaining as f64 / 1e6),
                age_price,
            )
        })
        .max_by(|a, b| a.compare(*b))
        .unwrap()
        .score;
    let candidate = candidate(&s, GraphKind::Vision);
    assert_eq!(candidate.mask, 1 << prompt.slot);
    assert!((candidate.rate.score - expected).abs() <= 1e-12 * expected, "{} {expected}", candidate.rate.score);
}

#[test]
fn a_request_that_needs_another_prerequisite_competes_by_its_age() {
    // Only the younger request can enter a vision-then-prefill sequence: the older
    // one has a second image and a longer prompt. While the two have waited
    // equally the younger has less work left and its sequence earns more per
    // millisecond. Returns whether the batch-one vision graph serves the older
    // request after it has waited `wait_ms` longer than the younger. Without
    // `measured` the vision graphs have no known duration.
    let serves_older = |price: f64, wait_ms: u64, measured: bool| {
        let mut s = catalog_engine(32, price, Catalog { vision: true, ..Default::default() });
        if !measured {
            for capacity in [256, 1024] {
                set_cost(&mut s, GraphKind::Vision, 1, capacity, 0);
            }
        }
        decoders(&mut s, 8);
        let older = vision_prompt(&mut s, 1, 2, 800);
        s.advance_to(s.now_ns + wait_ms * MS).unwrap();
        let younger = vision_prompt(&mut s, 2, 1, 0);
        for handle in [older, younger] {
            s.conditioned_inputs_ready(handle, true).unwrap();
        }
        s.advance_to(s.now_ns + 300 * MS).unwrap();
        let mask = candidate(&s, GraphKind::Vision).mask;
        assert!(mask == 1 << older.slot || mask == 1 << younger.slot);
        mask == 1 << older.slot
    };
    assert!(serves_older(1.0, 5000, true));
    // The sequence keeps the graph while its rate is higher, and at price zero.
    assert!(!serves_older(1.0, 0, true));
    assert!(!serves_older(0.0, 5000, true));
    // A graph of unknown duration earns no age value, so a nonzero price alone
    // does not bring the standalone cohort into the comparison.
    assert!(!serves_older(0.0, 5000, false));
    assert!(!serves_older(1e-12, 5000, false));
}

#[test]
fn remaining_work_uses_the_graph_family_each_chunk_needs() {
    let mut s = catalog_engine(32, 1.0, Catalog { terminal: true, ..Default::default() });
    decoders(&mut s, 8);
    let prompt = add(&mut s, 1, 1200, 4096);
    for _ in 0..200 {
        if s.request(prompt).unwrap().phase == RequestPhase::Prefill {
            break;
        }
        step(&mut s, 7);
    }
    let remaining = |s: &RequestScheduler| {
        let request = s.request(prompt).unwrap();
        assert_eq!(request.consumed_tokens, 0);
        s.first_output_remaining_ns(request, None, GraphKind::Init, 0)
    };
    assert!(remaining(&s).is_some());
    // The chunk that completes the prompt runs as terminal prefill. Its ordinary
    // sibling of the same capacity is measured and is not a substitute.
    for capacity in [1024, 4096] {
        set_cost(&mut s, GraphKind::TerminalPrefill, 1, capacity, 0);
    }
    assert_eq!(remaining(&s), None);
    for capacity in [1024, 4096] {
        set_cost(&mut s, GraphKind::TerminalPrefill, 1, capacity, prefill_ns(capacity) + 2 * MS);
    }
    assert_eq!(remaining(&s), Some(prefill_ns(4096) + 2 * MS));
    // A larger graph that consumes no more of a tail than a smaller one is padding
    // that selection drops, so the tail takes the smaller graph's duration.
    let tail = |s: &RequestScheduler| {
        s.first_output_remaining_ns(s.request(prompt).unwrap(), None, GraphKind::Prefill, 1200 - 44)
    };
    assert_eq!(tail(&s), Some(prefill_ns(64)));
    set_cost(&mut s, GraphKind::TerminalPrefill, 1, 256, MS);
    assert_eq!(tail(&s), Some(prefill_ns(64)));
    set_cost(&mut s, GraphKind::TerminalPrefill, 1, 256, prefill_ns(256) + 2 * MS);
    // Whole strides of the capacity cheapest per token stop where the remainder
    // fits one graph: dispatch runs that remainder as terminal prefill, and an
    // unmeasured terminal graph is not replaced by ordinary strides.
    set_cost(&mut s, GraphKind::Prefill, 1, 64, MS);
    assert_eq!(remaining(&s), Some(prefill_ns(4096) + 2 * MS));
    for capacity in [1024, 4096] {
        set_cost(&mut s, GraphKind::TerminalPrefill, 1, capacity, 0);
    }
    assert_eq!(remaining(&s), None);
    set_cost(&mut s, GraphKind::Prefill, 1, 64, prefill_ns(64));
    for capacity in [1024, 4096] {
        set_cost(&mut s, GraphKind::TerminalPrefill, 1, capacity, prefill_ns(capacity) + 2 * MS);
    }
    // The request's first conditioned window ends at token 200. Its chunk ends
    // there as terminal prefill, and the second window adds its snapshot and
    // restore.
    let window = |prefill_end: usize| ConditionedWindow {
        inputs: 0..0,
        token_start: 0,
        prefill_end,
        features: vec![],
        patches: VecDeque::new(),
    };
    s.request_mut(prompt).unwrap().conditioned_windows = [window(200), window(1200)].into();
    assert_eq!(remaining(&s), Some(prefill_ns(256) + prefill_ns(1024) + 4 * MS + 2 * (MS / 10)));
    // An end kept by checkpoint accounting from before a readmission is not one.
    s.request_mut(prompt).unwrap().checkpoints.retain_window_ends([700].into_iter());
    assert_eq!(remaining(&s), Some(prefill_ns(256) + prefill_ns(1024) + 4 * MS + 2 * (MS / 10)));
    set_cost(&mut s, GraphKind::TerminalPrefill, 1, 256, 0);
    assert_eq!(remaining(&s), None);
}

#[test]
fn fixed_width_reference_uses_the_round_a_short_request_would_run() {
    let mut s = super::fixed_host_round_engine(4, 5);
    s.configure_policy(PolicyConfig { first_output_age_price: 1.0, ..s.policy }).unwrap();
    super::fixed_host_requests(&mut s, &[8]);
    let short = add(&mut s, 7, 64, 6);
    let long = add(&mut s, 8, 64, 7);
    let (values, _, _) = s.lane_values(0);
    // Three streams hold a clock. The graph that completes a prompt emits one
    // token, so a limit of six leaves a five-token first round, which fits one
    // five-position lane inside the 1 ms five-position graph (feasible batch 1,
    // giving sigma = 3 * 1 / 1 = 3 ms). A limit of seven leaves six tokens and
    // needs the 10 ms four-row 32-position graph (feasible batch 4, serving 3
    // streams, giving sigma = 3 * 10 / 3 = 10 ms).
    let reference = |handle: RequestHandle| values[handle.slot as usize].first_output_reference_ms;
    assert!((reference(short) - 3.0 * 1.0 / 1.0).abs() < 1e-9, "{}", reference(short));
    assert!((reference(long) - 3.0 * 10.0 / 3.0).abs() < 1e-9, "{}", reference(long));
}

const CORE_PREFILL: [usize; 11] = [128, 256, 512, 1024, 2048, 3072, 4096, 5120, 6144, 7168, 8192];

/// A catalog shaped like a tensor-parallel core with terminal prefill: eleven prefill
/// capacities from 128 to 8,192 tokens, a terminal graph for each capacity above the
/// smallest that takes 22.6 ms longer, an ordinary graph of 16.5 ms at 128 tokens
/// rising to 189.3 ms at 8,192, generation rounds of 6 to 47 ms, and state
/// operations of 0.1 to 0.2 ms.
fn core_shaped_engine() -> RequestScheduler {
    let mut s = RequestScheduler::new(
        [23; 32],
        SchedulerLimits {
            max_active: 32,
            request_slots: 32,
            max_sequence_tokens: 1 << 20,
            prefill_chunk_size: 8192,
            pages: 1 << 18,
            snapshots: 4096,
        },
        SchedulerCapabilities {
            completion_token_capacity: 16,
            vocabulary: 1024,
            page_tokens: 128,
            vision: crate::model::VisionCapabilities::disabled(),
            draft_pages_per_request: 0,
            completion_inputs: vec![],
            speculative_allocations: vec![],
            state_rows_per_request: None,
        },
    )
    .unwrap();
    s.prefill_graphs(&CORE_PREFILL).unwrap();
    s.terminal_prefill_graphs(&CORE_PREFILL[1..]).unwrap();
    s.enable_speculation(&[1, 3, 8]).unwrap();
    let ordinary_ms = [16.5, 16.6, 23.3, 39.3, 71.3, 91.2, 110.4, 129.3, 149.3, 169.3, 189.3];
    let round_ms = [[5.9, 6.71, 8.58], [6.6, 8.0, 11.81], [7.5, 10.8, 17.22],
        [8.41, 15.79, 20.87], [11.9, 23.05, 28.95], [14.3, 31.5, 47.0]];
    let prefill = |capacity: usize| {
        let index = CORE_PREFILL.iter().position(|c| *c == capacity).unwrap();
        (ordinary_ms[index] * 1e6) as u64
    };
    let mut graphs = super::super::tests::duration_graphs(32);
    graphs.retain(|g| g.kind != GraphKind::Prefill || CORE_PREFILL.contains(&g.token_capacity));
    let terminal: Vec<_> = graphs
        .iter()
        .filter(|g| g.kind == GraphKind::Prefill && g.token_capacity > 128)
        .cloned()
        .map(|mut graph| {
            graph.kind = GraphKind::TerminalPrefill;
            graph.name = format!("TerminalPrefill-{}", graph.token_capacity);
            graph
        })
        .collect();
    graphs.extend(terminal);
    for g in &mut graphs {
        let rounds = round_ms[g.batch_capacity.ilog2() as usize];
        g.estimated_duration_ns = match g.kind {
            GraphKind::Prefill => prefill(g.token_capacity),
            GraphKind::TerminalPrefill => prefill(g.token_capacity) + 22_600_000,
            GraphKind::Decode => (rounds[0] * 1e6) as u64,
            GraphKind::Speculative => {
                let column = [1, 3, 8].iter().position(|w| *w >= g.token_capacity).unwrap();
                (rounds[column] * 1e6) as u64
            }
            GraphKind::Snapshot => 90_000,
            _ => 160_000,
        };
    }
    s.measured_graph_durations(&graphs).unwrap();
    s.configure_policy(PolicyConfig { first_output_age_price: 1.0, ..s.policy }).unwrap();
    s
}

/// Admits a prompt of `prompt` tokens that ends a message, with a two-token tail,
/// beside `count` decoders. Returns the estimate, taken at admission, of the work
/// that remains after the request's Init graph, the summed estimates of the
/// prefill, snapshot, and restore graphs dispatch then ran for it through its first
/// output, and its prefill launches as kind, capacity, and tokens.
fn estimate_and_dispatch(prompt: usize, count: usize, accepted: usize) -> (u64, u64, Vec<(GraphKind, usize, usize)>) {
    let mut s = core_shaped_engine();
    if count > 0 {
        decoders(&mut s, count);
    }
    let mut tokens = vec![5; prompt];
    tokens.extend([8; 2]);
    let handle = s.admit(spec(tokens, vec![prompt])).unwrap();
    let estimate = s
        .first_output_remaining_ns(s.request(handle).unwrap(), None, GraphKind::Init, 0)
        .expect("every graph of the catalog is measured");
    let mut ran = 0;
    let mut launches = Vec::new();
    for _ in 0..20_000 {
        let plan = step(&mut s, accepted);
        if plan.lanes.iter().any(|lane| lane.request == handle) && !generation(plan.kind) {
            if plan.kind != GraphKind::Init {
                ran += plan.estimated_duration_ns();
            }
            if plan.kind.is_prefill() {
                launches.push((plan.kind, plan.token_capacity, plan.lanes[0].tokens));
            }
        }
        if s.request(handle).unwrap().generated_tokens > 0 {
            return (estimate, ran, launches);
        }
    }
    panic!("request did not reach its first output");
}

#[test]
fn remaining_work_estimate_matches_dispatch_for_one_chunk_and_is_close_for_many() {
    // A prompt that fits one graph runs as one terminal chunk to its message
    // boundary, a snapshot, and the two-token tail in the smallest ordinary graph.
    // The estimate of the work after Init is exactly the summed estimates of those
    // graphs, with or without decoders.
    for count in [0, 8, 16] {
        for (prompt, capacity) in [(200, 256), (300, 512), (700, 1024), (1500, 2048), (2338, 3072), (5000, 5120)] {
            let (estimate, ran, launches) = estimate_and_dispatch(prompt, count, 7);
            assert_eq!(launches, [(GraphKind::TerminalPrefill, capacity, prompt), (GraphKind::Prefill, 128, 2)]);
            assert_eq!(estimate, ran, "prompt={prompt} count={count}");
        }
    }
    for prompt in [9000, 24_245, 60_000] {
        // With no decoder dispatch runs the full 8,192-token chunks the estimate
        // assumes.
        let (estimate, ran, launches) = estimate_and_dispatch(prompt, 0, 7);
        assert!(launches.len() >= 3 && launches[0] == (GraphKind::Prefill, 8192, 8192), "{launches:?}");
        assert_eq!(estimate, ran, "prompt={prompt}");
        // Beside 8, 16, and 31 decoders that accept seven or two drafts a round, the
        // estimate stays within a tenth of the time dispatch ran. It is a bound in
        // neither direction: the selector can take 6,144- and 7,168-token chunks,
        // which cost more per token than the 8,192-token chunks the estimate
        // assumes, and dispatch can split a prompt so that a cheaper terminal graph
        // remains than whole 8,192-token strides leave.
        for (count, accepted) in [(8, 7), (16, 7), (31, 7), (8, 2), (16, 2), (31, 2)] {
            let (estimate, ran, launches) = estimate_and_dispatch(prompt, count, accepted);
            assert!(estimate.abs_diff(ran) <= ran / 10,
                "prompt={prompt} count={count} accepted={accepted} estimate={} ms ran={} ms {launches:?}",
                estimate / MS, ran / MS);
        }
    }
}

#[test]
fn non_terminal_catalog_skips_unmeasured_non_target_buckets_for_first_output_only() {
    let mut s = catalog_engine(4, 1.0, Catalog::default());
    decoders(&mut s, 1);
    // Clear the smallest prefill bucket while keeping 256+ measured.
    set_cost(&mut s, GraphKind::Prefill, 1, 64, 0);
    // A 200-token prompt targets capacity 256 (measured), so exact remaining_prompt_ns
    // succeeds and first-output age pricing activates despite the unmeasured 64 bucket.
    let mid = add(&mut s, 11, 200, 64);
    assert_eq!(
        s.remaining_prompt_ns(s.request(mid).unwrap(), 0, false, false),
        Some(prefill_ns(256))
    );
    let (values, _, _) = s.lane_values(0);
    assert!(values[mid.slot as usize].first_output_age_price > 0.0);

    // A 50-token prompt targets capacity 64 itself (unmeasured), so remaining_prompt_ns
    // and first_output_remaining_ns still return None.
    let short = add(&mut s, 12, 50, 64);
    assert_eq!(s.remaining_prompt_ns(s.request(short).unwrap(), 0, false, false), None);
    assert_eq!(
        s.first_output_remaining_ns(s.request(short).unwrap(), None, GraphKind::Init, 0),
        None
    );

    // At first_output_age_price == 0.0, an unmeasured target bucket (50-token prompt
    // targeting capacity 64) still causes checkpoint budgeting to report unknown cost.
    let mut unpriced = catalog_engine(4, 0.0, Catalog::default());
    set_cost(&mut unpriced, GraphKind::Prefill, 1, 64, 0);
    let mut prompt = vec![9; 50];
    prompt[29] = 8;
    let handle = unpriced.admit(spec(prompt, vec![30, 48])).unwrap();
    let plan = step(&mut unpriced, 0);
    assert_eq!(plan.kind, GraphKind::Init);
    let before = unpriced.stats().checkpoint_skip_unknown_cost;
    let plan = step(&mut unpriced, 0);
    assert_eq!(plan.kind, GraphKind::Prefill);
    assert!(
        unpriced.stats().checkpoint_skip_unknown_cost > before,
        "zero-price checkpoint work budgeting must report unknown cost when the target bucket is unmeasured"
    );
    assert!(unpriced.request(handle).is_ok());
}

#[test]
fn checkpoint_cut_tail_preserves_first_output_wait_while_multichunk_resets() {
    let mut s = core_shaped_engine();
    let history = seed_turn(&mut s, 1, 1024, 64);
    decoders(&mut s, 16);

    // Returning prompt: 202 new tokens to message boundary + 2-token tail (fits 256 graph),
    // and cross-bucket cuts (127 + 2 = 129, 255 + 2 = 257) whose truncated chunk runs in a
    // smaller bucket (128 or 256) than the uncut prompt (256 or 512) while still fitting
    // a single prefill graph in the catalog.
    for new_tokens in [202usize, 127, 255] {
        let ret = returning(&mut s, history.clone(), new_tokens);
        let arrival_ns = s.request(ret).unwrap().accounting().first_output_wait_start_ns();
        let boundary = s.request(ret).unwrap().prompt_tokens as u64 - 2;

        // Step until the checkpoint-cut prefill commits new_tokens and transitions to Snapshot.
        let mut saw_cut = false;
        let mut saw_tail_prefill = false;
        for _ in 0..5000 {
            let plan = step(&mut s, 7);
            let live = s.request(ret).unwrap();
            if live.consumed_tokens == boundary && live.phase == RequestPhase::Snapshot {
                saw_cut = true;
                assert_eq!(
                    live.accounting().first_output_wait_start_ns(),
                    arrival_ns,
                    "single-graph checkpoint cut (new_tokens={new_tokens}) must preserve first_output_wait_ns across the cut"
                );
                assert!(
                    live.accounting().last_progress_ns > arrival_ns,
                    "last_progress_ns must advance on prefill progress"
                );
            }
            if saw_cut && live.consumed_tokens == boundary && live.phase == RequestPhase::Prefill {
                saw_tail_prefill = true;
                assert_eq!(
                    live.accounting().first_output_wait_start_ns(),
                    arrival_ns,
                    "post-cut snapshot (new_tokens={new_tokens}) must preserve first_output_wait_ns for the tail"
                );
                break;
            }
            if plan.lanes.iter().any(|l| l.request == ret) && live.generated_tokens > 0 {
                break;
            }
        }
        assert!(
            saw_cut && saw_tail_prefill,
            "expected cut at boundary followed by tail prefill for new_tokens={new_tokens}"
        );
        s.cancel(ret).unwrap();
    }

    // A multi-chunk 24k-token prompt cannot fit a single 8,192 graph, so its
    // first_output_wait_ns must reset after its first chunk.
    let mut long_tokens = vec![4; 24_000];
    long_tokens[8191] = 3;
    let long = s.admit(spec(long_tokens, vec![8192, 23_998])).unwrap();
    let long_arrival_ns = s.request(long).unwrap().accounting().first_output_wait_start_ns();
    let mut saw_first_chunk = false;
    for _ in 0..5000 {
        let plan = step(&mut s, 7);
        let live = s.request(long).unwrap();
        if plan.lanes.iter().any(|l| l.request == long)
            && plan.kind.is_prefill()
            && live.consumed_tokens > 0
            && live.consumed_tokens < live.prompt_tokens as u64
        {
            saw_first_chunk = true;
            assert_eq!(
                live.accounting().first_output_wait_start_ns(),
                s.now_ns,
                "multi-chunk prompt must reset first_output_wait_ns at each chunk"
            );
            assert!(live.accounting().first_output_wait_start_ns() > long_arrival_ns);
            break;
        }
    }
    assert!(saw_first_chunk, "expected multi-chunk prompt to complete its first chunk");
}

#[test]
fn first_output_pricing_enumerates_intermediate_declared_batch_capacities() {
    // Speculative catalog: clear all batch capacities except intermediate batch 6.
    let mut s = returning_engine(8, 1.0);
    let snapshot_batches = s.costs.batches(GraphKind::Snapshot).to_vec();
    for batch in snapshot_batches {
        set_cost(&mut s, GraphKind::Snapshot, batch, 1, if batch == 6 { 250_000 } else { 0 });
    }
    assert_eq!(s.measured_batch_duration(GraphKind::Snapshot), Some(250_000));

    let spec_batches: Vec<(usize, Vec<usize>)> = s.speculative_catalog.clone();
    for (batch, widths) in spec_batches {
        for width in widths {
            let ns = if batch == 6 && width == 3 { 18 * MS } else { 0 };
            set_cost(&mut s, GraphKind::Speculative, batch, width, ns);
        }
    }
    let prompt = add(&mut s, 5, 128, 64);
    let request = s.request(prompt).unwrap();
    // 18 ms across 6 rows = 3 ms/stream; with 6 clocked streams sigma = 18.0 ms.
    let reference = s.first_output_reference_ms(request, 6, 6).expect("intermediate batch 6 reference");
    assert!((reference - 18.0).abs() <= 1e-9, "got {reference}");

    // Ordinary Decode catalog (no speculation): clear all Decode batches except intermediate batch 6.
    let mut d = returning_engine(8, 1.0);
    d.speculative_widths.clear();
    d.speculative_catalog.clear();
    let decode_batches = d.costs.batches(GraphKind::Decode).to_vec();
    for batch in decode_batches {
        set_cost(&mut d, GraphKind::Decode, batch, 1, if batch == 6 { 12 * MS } else { 0 });
    }
    let prompt = add(&mut d, 6, 128, 64);
    let request = d.request(prompt).unwrap();
    let reference = d.first_output_reference_ms(request, 6, 6).expect("intermediate decode batch 6 reference");
    assert!((reference - 12.0).abs() <= 1e-9, "got {reference}");
}

#[test]
fn pipelined_prefill_projects_first_output_wait_from_queued_finish() {
    let mut s = returning_engine(8, 1.0);
    decoders(&mut s, 4);
    // Admit a multi-chunk prompt (12,000 tokens > 4,096 max chunk) and complete Init.
    let long = add(&mut s, 50, 12_000, 64);
    let init = s.phase_plan(GraphKind::Init, Some(long));
    let f1 = Fence(s.submitted.0 + 1);
    s.commit(&init, f1).unwrap();
    let d1 = init.estimated_duration_ns();
    let now = s.now_ns + d1;
    s.advance_to(now).unwrap();
    complete_timed(
        &mut s,
        &init,
        f1,
        0,
        true,
        ExecutionTiming {
            wall_ns: d1,
            gpu_ns: [Some(d1), None, None, None, None, None, None, None, None, None, None, None, None, None, None, None],
            queued: false,
            readiness: Default::default(),
        },
    );
    // Advance clock so the prompt has accumulated substantial pre-chunk wait.
    let now = s.now_ns + 500 * MS;
    s.advance_to(now).unwrap();
    // Submit a nonterminal first prefill chunk (4,096 tokens, pipelines without feedback).
    let chunk = s.phase_plan(GraphKind::Prefill, Some(long));
    assert!(!chunk.step.requires_feedback);
    let f2 = Fence(s.submitted.0 + 1);
    s.commit(&chunk, f2).unwrap();
    let window = s.window_remaining().expect("pipelined prefill leaves remaining window");
    let (values, _, _) = s.lane_values(window);
    assert_eq!(
        values[long.slot as usize].first_output_age_ms, 0.0,
        "projected first_output_age_ms at the queued nonterminal prefill's finish must be 0"
    );
}

#[test]
fn pipelined_prefill_does_not_shrink_fixed_width_first_output_reference() {
    let mut s = super::fixed_host_round_engine(4, 5);
    s.configure_policy(PolicyConfig { first_output_age_price: 1.0, ..s.policy }).unwrap();
    super::fixed_host_requests(&mut s, &[8]);
    // Multi-chunk prompt with output limit 7 (first decode round needs 6 tokens,
    // which requires the 10 ms full graph rather than the 1 ms 5-position graph).
    let long = add(&mut s, 9, 4096, 7);
    let init = s.phase_plan(GraphKind::Init, Some(long));
    let f1 = Fence(s.submitted.0 + 1);
    s.commit(&init, f1).unwrap();
    let d1 = init.estimated_duration_ns();
    let now = s.now_ns + d1;
    s.advance_to(now).unwrap();
    complete_timed(
        &mut s,
        &init,
        f1,
        0,
        true,
        ExecutionTiming {
            wall_ns: d1,
            gpu_ns: [Some(d1), None, None, None, None, None, None, None, None, None, None, None, None, None, None, None],
            queued: false,
            readiness: Default::default(),
        },
    );
    let (before_values, _, _) = s.lane_values(0);
    let ref_before = before_values[long.slot as usize].first_output_reference_ms;
    // Submit a nonterminal pipelined prefill chunk so pending_ceiling > 0.
    let chunk = s.phase_plan(GraphKind::Prefill, Some(long));
    assert!(!chunk.step.requires_feedback);
    let f2 = Fence(s.submitted.0 + 1);
    s.commit(&chunk, f2).unwrap();
    let window = s.window_remaining().expect("pipelined prefill leaves remaining window");
    let (after_values, _, _) = s.lane_values(window);
    let ref_after = after_values[long.slot as usize].first_output_reference_ms;
    assert!(
        (ref_before - 10.0).abs() < 1e-9 && (ref_after - 10.0).abs() < 1e-9,
        "queued prefill must not alter first_output_reference_ms: before={ref_before}, after={ref_after}"
    );
}

#[test]
fn deferred_prefill_remaining_work_matches_dispatch_and_skips_infeasible_ordinary_graphs() {
    let mut s = RequestScheduler::new(
        [23; 32],
        SchedulerLimits {
            max_active: 4,
            request_slots: 4,
            max_sequence_tokens: 4096,
            prefill_chunk_size: 512,
            pages: 1024,
            snapshots: 32,
        },
        SchedulerCapabilities {
            completion_token_capacity: 8,
            vocabulary: 1024,
            page_tokens: 64,
            vision: crate::model::VisionCapabilities::disabled(),
            draft_pages_per_request: 0,
            completion_inputs: vec![],
            speculative_allocations: vec![],
            state_rows_per_request: None,
        },
    )
    .unwrap();
    // Ordinary capacities 64, 256, 512; terminal catalog only at 256.
    // The inferred tail-protection window is 512 (largest ordinary capacity absent
    // from terminal_prefill_catalog).
    s.prefill_graphs(&[64, 256, 512]).unwrap();
    s.terminal_prefill_graphs(&[256]).unwrap();
    let mut graphs = super::super::tests::duration_graphs(4);
    graphs.retain(|g| g.kind != GraphKind::Prefill || [64, 256, 512].contains(&g.token_capacity));
    let mut term = graphs
        .iter()
        .find(|g| g.kind == GraphKind::Prefill && g.token_capacity == 256)
        .unwrap()
        .clone();
    term.kind = GraphKind::TerminalPrefill;
    term.name = "term-256".into();
    term.estimated_duration_ns = 0;
    graphs.push(term);
    for g in &mut graphs {
        g.estimated_duration_ns = match g.kind {
            GraphKind::Prefill => match g.token_capacity {
                64 => MS,
                256 => 2 * MS,
                512 => 2 * MS,
                _ => MS,
            },
            GraphKind::TerminalPrefill => 0,
            GraphKind::Decode => 10 * MS,
            _ => MS / 10,
        };
    }
    s.measured_graph_durations(&graphs).unwrap();
    s.configure_policy(PolicyConfig { first_output_age_price: 1.0, ..s.policy }).unwrap();

    // Prompt of 806 tokens: first nonterminal 256 chunk leaves 550 tokens and sets
    // deferred_prefill = true. At 550 remaining tokens with terminal_window = 512:
    // - Prefill(512) leaves 38 <= 512 -> needs terminal -> absent at 512 -> infeasible!
    // - TerminalPrefill(256) leaves 294 <= 512 -> needs terminal -> unmeasured!
    let prompt = add(&mut s, 77, 806, 64);
    let init = s.phase_plan(GraphKind::Init, Some(prompt));
    let f1 = Fence(s.submitted.0 + 1);
    s.commit(&init, f1).unwrap();
    let d1 = init.estimated_duration_ns();
    let now = s.now_ns + d1;
    s.advance_to(now).unwrap();
    complete_timed(
        &mut s,
        &init,
        f1,
        0,
        true,
        ExecutionTiming {
            wall_ns: d1,
            gpu_ns: [Some(d1), None, None, None, None, None, None, None, None, None, None, None, None, None, None, None],
            queued: false,
            readiness: Default::default(),
        },
    );
    // Pricing a candidate Prefill(256) from position 0 must see that taking it enters
    // deferred_prefill=true and then requires the unmeasured TerminalPrefill(256).
    let req = s.request(prompt).unwrap();
    assert_eq!(
        s.first_output_remaining_ns_for(req, None, GraphKind::Prefill, 256, 256),
        None,
        "candidate nonterminal Prefill(256) must propagate deferred state and return None when TerminalPrefill(256) is unmeasured"
    );
    // Simulate committing that nonterminal Prefill(256) and verify dispatch selects
    // TerminalPrefill(256) while remaining_prompt_ns returns None.
    s.request_mut(prompt).unwrap().consumed_tokens = 256;
    s.request_mut(prompt).unwrap().scheduled_consumed = 256;
    s.request_mut(prompt).unwrap().deferred_prefill = true;
    let plan = s.plan().expect("plan after deferred nonterminal chunk");
    assert_eq!(plan.step.kind, GraphKind::TerminalPrefill);
    assert_eq!(plan.step.token_capacity, 256);
    let req = s.request(prompt).unwrap();
    assert_eq!(
        s.first_output_remaining_ns(req, None, GraphKind::Init, 0),
        None,
        "deferred request must not price infeasible ordinary 512/64 graphs when TerminalPrefill(256) is unmeasured"
    );
}

#[test]
fn mixed_graph_scoring_does_not_project_deferred_prefill_state() {
    let mut s = RequestScheduler::new(
        [23; 32],
        SchedulerLimits {
            max_active: 4,
            request_slots: 4,
            max_sequence_tokens: 4096,
            prefill_chunk_size: 256,
            pages: 1024,
            snapshots: 32,
        },
        SchedulerCapabilities {
            completion_token_capacity: 8,
            vocabulary: 1024,
            page_tokens: 64,
            vision: crate::model::VisionCapabilities::disabled(),
            draft_pages_per_request: 0,
            completion_inputs: vec![],
            speculative_allocations: vec![],
            state_rows_per_request: None,
        },
    )
    .unwrap();
    // Ordinary capacities [64, 256]; terminal only at [256]; mixed (2, 1, 256).
    s.prefill_graphs(&[64, 256]).unwrap();
    s.terminal_prefill_graphs(&[256]).unwrap();
    s.mixed_graphs(&[(2, 1, 256)]).unwrap();
    let mut graphs = super::super::tests::duration_graphs(4);
    graphs.retain(|g| g.kind != GraphKind::Prefill || [64, 256].contains(&g.token_capacity));
    let mut term = graphs
        .iter()
        .find(|g| g.kind == GraphKind::Prefill && g.token_capacity == 256)
        .unwrap()
        .clone();
    term.kind = GraphKind::TerminalPrefill;
    term.name = "term-256".into();
    graphs.push(term);
    let mut mixed = graphs
        .iter()
        .find(|g| g.kind == GraphKind::Decode && g.batch_capacity == 2)
        .unwrap()
        .clone();
    mixed.kind = GraphKind::Mixed;
    mixed.name = "mixed-b2-w1-p256".into();
    mixed.prefill_capacity = 256;
    graphs.push(mixed);
    for g in &mut graphs {
        g.estimated_duration_ns = match g.kind {
            GraphKind::Prefill => 2 * MS,
            // Very expensive terminal prefill vs cheap ordinary 64-token prefill.
            GraphKind::TerminalPrefill => 40 * MS,
            GraphKind::Mixed => 10 * MS,
            GraphKind::Decode => 10 * MS,
            _ => MS / 10,
        };
    }
    s.measured_graph_durations(&graphs).unwrap();
    s.configure_policy(PolicyConfig {
        token_fairness: 0.0,
        delivery_fairness: 0.0,
        decode_age_price: 0.0,
        first_output_age_price: 1.0,
        ..s.policy
    })
    .unwrap();
    let dec = add(&mut s, 1, 64, 64);
    ready(&mut s, &[dec]);
    let prompt = add(&mut s, 2, 320, 64);
    let init = s.phase_plan(GraphKind::Init, Some(prompt));
    let f1 = Fence(s.submitted.0 + 1);
    s.commit(&init, f1).unwrap();
    let d1 = init.estimated_duration_ns();
    let now = s.now_ns + d1;
    s.advance_to(now).unwrap();
    complete_timed(
        &mut s,
        &init,
        f1,
        0,
        true,
        ExecutionTiming {
            wall_ns: d1,
            gpu_ns: [Some(d1), None, None, None, None, None, None, None, None, None, None, None, None, None, None, None],
            queued: false,
            readiness: Default::default(),
        },
    );
    let now = s.now_ns + 500 * MS;
    s.advance_to(now).unwrap();
    // Direct mixed scoring must price the 64-token remainder as ordinary Prefill(64) = 2 ms
    // (because Mixed does not set deferred_prefill), not TerminalPrefill(256) = 40 ms.
    let (values, _, _) = s.lane_values(0);
    let req = s.request(prompt).unwrap();
    let expected_remaining = s.first_output_remaining_ns_for(req, None, GraphKind::Prefill, 0, 256);
    assert_eq!(expected_remaining, Some(2 * MS));
    // Verify the actual Mixed plan's selection_value_rate reflects the 2 ms remainder rather than 40 ms.
    let plan = s.plan().expect("mixed plan");
    assert_eq!(plan.step.kind, GraphKind::Mixed);
    let mixed_ms = 10.0;
    let prompt_lane = values[prompt.slot as usize].prefill(256, false)
        + values[prompt.slot as usize].first_output(mixed_ms, 2.0);
    let decode_lane = values[dec.slot as usize].decode(1.0, mixed_ms);
    let expected_rate = (prompt_lane + decode_lane) / mixed_ms;
    assert!(
        (plan.selection_value_rate() - expected_rate).abs() < 1e-6,
        "mixed plan rate={} expected={} (deferred bug would price 40ms remainder)",
        plan.selection_value_rate(),
        expected_rate
    );
}
