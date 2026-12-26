/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

use super::*;
use crate::server::{HttpState, router};
use axum::{body::Body, extract::Request, http::StatusCode, response::Response};
use serde_json::{Value, json};
use std::{convert::Infallible, time::Duration};
use tokio::time::timeout;

const WAIT: Duration = Duration::from_secs(5);

fn server(max_active: usize) -> (Arc<HttpState>, mpsc::Receiver<WorkerMessage>) {
    let mut fixture = Fixture::with_template(
        b"{% for m in messages %}{{ m.content }}<eos>{% mark %}{% endfor %}<assistant>",
        &["<eos>", "<assistant>"],
        &["A", "B", "C"],
    );
    fixture.config.limits.max_active = max_active;
    fixture.config.max_top_logprobs = crate::execution::MAX_TOP_LOGPROBS;
    fixture.config.logprob_token_id_capacity = crate::execution::MAX_LOGPROB_TOKEN_IDS;
    // Even a one-message worker queue can take a whole generation group.
    let (sender, receiver) = mpsc::sync_channel(1);
    (http_state_for(fixture, sender, None, &[]), receiver)
}

fn predicates(count: usize) -> Value {
    // The fixture tokenizer drops digits. Use distinct tokens so the worker admits each prompt.
    let questions: Vec<_> = (1..=count)
        .map(|n| json!({"type":"predicate", "instructions":"x".repeat(n)}))
        .collect();
    json!({"model":"local", "input":"abc", "questions":questions})
}

fn post(
    state: &Arc<HttpState>,
    path: &str,
    body: Value,
) -> tokio::task::JoinHandle<(StatusCode, Value)> {
    async fn dispatch(
        mut app: impl axum::ServiceExt<Request, Response = Response, Error = Infallible>,
        request: Request,
    ) -> Response {
        app.call(request).await.unwrap()
    }

    let app = router(state.clone(), &[], state.max_body_bytes);
    let request = Request::builder()
        .method("POST")
        .uri(path)
        .header("content-type", "application/json")
        .body(Body::from(body.to_string()))
        .unwrap();
    tokio::spawn(async move {
        let response = timeout(WAIT, dispatch(app, request)).await.unwrap();
        let status = response.status();
        let bytes = axum::body::to_bytes(response.into_body(), 65536)
            .await
            .unwrap();
        (status, serde_json::from_slice(&bytes).unwrap())
    })
}

fn receive(receiver: &mpsc::Receiver<WorkerMessage>) -> Vec<Incoming> {
    receiver.recv_timeout(WAIT).unwrap().into_text()
}

fn finish(request: &Incoming, values: &[f32], reused: u64) {
    let ids = &request.prompt.logprob_token_ids;
    assert_eq!(ids.len(), values.len());
    request.notify_admission(Ok(()));
    request.observe_token(ids[0], reused);
    request.emit(GenerationEvent::LogprobToken(
        crate::execution::TokenLogprobs {
            token: ids[0],
            logprob: values[0],
            top: ids
                .iter()
                .copied()
                .zip(values.iter().copied())
                .rev()
                .collect(),
        },
    ));
    request.emit_finished(GenerationEvent::Finished {
        prompt_tokens: request.prompt.tokens.len(),
        generated_tokens: 1,
        reused_prompt_tokens: reused,
        reason: "length",
        termination: crate::output::Termination::OutputLimit,
        stop_sequence: None,
    });
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn ordered_mixed_answers_and_usage_span_concurrent_groups() {
    let (state, receiver) = server(3);
    let model = state.runtime.as_text().unwrap();
    let response = post(
        &state,
        "/v1/decisions",
        json!({
            "model":"local", "input":"abc", "questions":[
                {"type":"predicate", "instructions":"a"},
                {"type":"choice", "name":"b", "instructions":"b", "choices":[
                    {"value":"false"}, {"value":false}, {"value":"other"}]},
                {"type":"score", "instructions":"c", "levels":[{"label":"low"}, {"label":"high"}]},
                {"type":"predicate", "name":"last", "instructions":"d"}
            ]
        }),
    );
    // Wave 0 seeds question 0 alone before fanning out questions 1..N-1 concurrently.
    let seed = receive(&receiver);
    assert_eq!(seed.len(), 1);
    assert_eq!(model.capacity.available_permits(), 3);
    assert_eq!(state.ingress_slots.available_permits(), 3);
    assert_eq!(state.frontend_slots.available_permits(), 1);
    let prefix = seed[0].prompt.message_boundaries[1];
    assert!(seed[0].prompt.logprobs && seed[0].prompt.ignore_eos && !seed[0].prompt.prompt_logprobs);
    assert_eq!(seed[0].prompt.max_new_tokens, 1);
    let mut input = seed[0].prompt.tokens.len();
    assert!(matches!(
        receiver.try_recv(),
        Err(mpsc::TryRecvError::Empty)
    ));
    finish(&seed[0], &[-2.0, -1.0], 0);
    let seed_prefix = seed[0].prompt.tokens[..prefix].to_vec();
    drop(seed);

    // Wave 1 runs questions 1..=3 concurrently and completes out of order.
    let group = receive(&receiver);
    assert_eq!(group.len(), 3);
    assert_eq!(model.capacity.available_permits(), 1);
    assert_eq!(state.ingress_slots.available_permits(), 1);
    for request in &group {
        let prompt = &request.prompt;
        assert_eq!(&prompt.tokens[..prefix], seed_prefix.as_slice());
        assert!(prompt.logprobs && prompt.ignore_eos && !prompt.prompt_logprobs);
        assert_eq!(prompt.max_new_tokens, 1);
        input += prompt.tokens.len();
    }
    finish(&group[2], &[-1.0, -3.0], 4);
    timeout(WAIT, group[2].events.closed()).await.unwrap();
    assert!(!response.is_finished());
    assert_eq!(model.capacity.available_permits(), 1);
    assert!(matches!(
        receiver.try_recv(),
        Err(mpsc::TryRecvError::Empty)
    ));
    finish(&group[1], &[-1.0, -1.0], 3);
    finish(&group[0], &[-3.0, -1.0, -2.0], 2);
    drop(group);
    let (status, body) = response.await.unwrap();
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body["model"], state.runtime.config().model_id);
    let answers = body["answers"].as_array().unwrap();
    assert_eq!(answers.len(), 4);
    assert_eq!(answers[0]["type"], "predicate");
    assert!(answers[0]["probability"].as_f64().unwrap() > 0.73);
    assert_eq!(answers[1]["name"], "b");
    assert_eq!(answers[1]["choice"], false);
    assert_eq!(answers[1]["probabilities"][0]["value"], "false");
    assert!((answers[1]["confidence"].as_f64().unwrap() - (-1.0f64).exp()).abs() < 1e-15);
    assert_eq!(answers[2]["score"], 0.5);
    assert_eq!(answers[3]["name"], "last");
    assert!(answers[3]["probability"].as_f64().unwrap() < 0.12);
    assert_eq!(
        body["usage"],
        json!({
            "input_tokens":input, "input_tokens_details":{"cached_tokens":9,"cache_write_tokens":0},
            "output_tokens":4, "output_tokens_details":{"reasoning_tokens":0}, "total_tokens":input+4
        })
    );
    assert_eq!(model.metrics.completed.load(Ordering::Relaxed), 4);
    assert_eq!(model.capacity.available_permits(), 4);
    assert_eq!(state.ingress_slots.available_permits(), 4);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn one_active_slot_and_competing_http_or_native_owners_bound_fanout() {
    for (active, ingress, native) in [(1, 0, 0), (3, 3, 0), (3, 0, 3)] {
        let (state, receiver) = server(active);
        let model = state.runtime.as_text().unwrap();
        let _ingress = state.ingress_slots.try_acquire_many(ingress).unwrap();
        let reserved = model.capacity.try_acquire_many(native).unwrap();
        let response = post(&state, "/v1/decisions", predicates(3));
        let first = receive(&receiver);
        assert_eq!(first.len(), 1);
        drop(reserved);
        finish(&first[0], &[-1.0, -1.0], 0);
        drop(first);
        let remaining = receive(&receiver);
        assert_eq!(remaining.len(), if native > 0 { 2 } else { 1 });
        for request in &remaining {
            finish(request, &[-1.0, -1.0], 1);
        }
        if remaining.len() == 1 {
            finish(&receive(&receiver)[0], &[-1.0, -1.0], 2);
        }
        let (status, body) = response.await.unwrap();
        assert_eq!(status, StatusCode::OK, "{body}");
        assert_eq!(body["usage"]["output_tokens"], 3);
        assert_eq!(body["answers"].as_array().unwrap().len(), 3);
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn earlier_error_wins_and_unfinished_siblings_are_cancelled_without_refill() {
    for earlier_fails in [true, false] {
        let (state, receiver) = server(3);
        let model = state.runtime.as_text().unwrap();
        let response = post(&state, "/v1/decisions", predicates(5));
        let seed = receive(&receiver);
        assert_eq!(seed.len(), 1);
        finish(&seed[0], &[-2.0, -1.0], 0);
        drop(seed);
        let group = receive(&receiver);
        assert_eq!(group.len(), 3);
        group[1].reject_admission(Error::admission(AdmissionError::Capacity, "second"));
        timeout(WAIT, group[1].events.closed()).await.unwrap();
        assert!(!response.is_finished());
        if earlier_fails {
            group[0].fail(Error::execution(ExecutionError::Worker, "first"));
        } else {
            finish(&group[0], &[-2.0, -1.0], 0);
        }
        let (status, body) = response.await.unwrap();
        if earlier_fails {
            assert_eq!(status, StatusCode::INTERNAL_SERVER_ERROR);
            assert_eq!(body["error"]["message"], "first");
        } else {
            assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
            assert_eq!(body["error"]["code"], "capacity_exhausted");
            assert_eq!(body["error"]["message"], "second");
        }
        assert!(body.get("answers").is_none());
        assert!(group[2].cancelled.load(Ordering::Acquire));
        assert!(group[2].events.is_closed());
        assert!(matches!(
            receiver.try_recv(),
            Err(mpsc::TryRecvError::Empty)
        ));
        assert_eq!(state.ingress_slots.available_permits(), 4);
        assert_eq!(model.capacity.available_permits(), 1);
        drop(group);
        assert_eq!(model.capacity.available_permits(), 4);
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn dropping_http_request_cancels_active_group_and_worker_reclaims_slots() {
    let (state, receiver) = server(3);
    let model = state.runtime.as_text().unwrap();
    let response = post(&state, "/v1/decisions", predicates(64));
    let seed = receive(&receiver);
    assert_eq!(seed.len(), 1);
    finish(&seed[0], &[-2.0, -1.0], 0);
    drop(seed);
    let group = receive(&receiver);
    assert_eq!(group.len(), 3);
    let stop = AtomicBool::new(false);
    let mut worker = worker_for_http_state(&state, &stop, receiver);
    worker.enqueue(group);
    assert_eq!(worker.admit().unwrap(), ControlFlow::Continue(true));
    assert_eq!(worker.scheduler.stats().active_requests, 3);
    response.abort();
    assert!(response.await.unwrap_err().is_cancelled());
    assert_eq!(state.ingress_slots.available_permits(), 4);
    assert_eq!(model.capacity.available_permits(), 1);
    assert_eq!(worker.admit().unwrap(), ControlFlow::Continue(true));
    assert_eq!(worker.scheduler.stats().active_requests, 0);
    assert!(worker.pending.is_empty());
    assert_eq!(model.metrics.cancelled.load(Ordering::Relaxed), 3);
    assert_eq!(model.metrics.failed.load(Ordering::Relaxed), 0);
    assert_eq!(model.capacity.available_permits(), 4);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn malformed_or_closed_output_fails_only_the_reader_and_drops_its_sibling() {
    for (scored, plain, terminal) in [
        (0, false, None),
        (0, true, None),
        (0, false, Some(1)),
        (2, false, None),
        (1, false, Some(2)),
    ] {
        let (state, receiver) = server(2);
        let model = state.runtime.as_text().unwrap();
        let response = post(&state, "/v1/decisions", predicates(3));
        let seed = receive(&receiver);
        assert_eq!(seed.len(), 1);
        finish(&seed[0], &[-2.0, -1.0], 0);
        drop(seed);
        let mut group = receive(&receiver);
        assert_eq!(group.len(), 2);
        let first = group.remove(0);
        let ids = &first.prompt.logprob_token_ids;
        if plain {
            first.emit_token(ids[0]);
        }
        for _ in 0..scored {
            first.emit(GenerationEvent::LogprobToken(
                crate::execution::TokenLogprobs {
                    token: ids[0],
                    logprob: -1.0,
                    top: vec![(ids[0], -1.0), (ids[1], -2.0)],
                },
            ));
        }
        if let Some(generated_tokens) = terminal {
            first.emit_finished(GenerationEvent::Finished {
                prompt_tokens: first.prompt.tokens.len(),
                generated_tokens,
                reused_prompt_tokens: 0,
                reason: "length",
                termination: crate::output::Termination::OutputLimit,
                stop_sequence: None,
            });
        }
        drop(first);
        let (status, body) = response.await.unwrap();
        assert_eq!(
            status,
            StatusCode::INTERNAL_SERVER_ERROR,
            "{scored} scored, plain={plain}, terminal={terminal:?}: {body}"
        );
        assert_eq!(body["error"]["code"], "server_error");
        assert!(group[0].cancelled.load(Ordering::Acquire));
        assert_eq!(model.metrics.failed.load(Ordering::Relaxed), 1);
        assert_eq!(model.metrics.completed.load(Ordering::Relaxed), 1);
    }
}

#[tokio::test]
async fn rejects_invalid_questions_or_full_admission_without_partial_submission() {
    let (state, receiver) = server(3);
    let model = state.runtime.as_text().unwrap();
    let assert_generation_rejections = |count: u64| {
        let expected = format!(
            "flare_admission_rejections_total{{reason=\"generation_capacity\"}} {count}"
        );
        assert!(model.metrics.render().lines().any(|line| line == expected), "{expected}");
    };
    let mut body = predicates(2);
    body["questions"][1]["type"] = json!("unknown");
    let (status, _) = post(&state, "/v1/decisions", body).await.unwrap();
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_generation_rejections(0);
    let permit = model.capacity.try_acquire_many(4).unwrap();
    let (status, body) = post(&state, "/v1/decisions", predicates(2)).await.unwrap();
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(body["error"]["code"], "capacity_exhausted");
    assert_generation_rejections(1);
    drop(permit);
    let _ingress = state.ingress_slots.try_acquire_many(4).unwrap();
    let (status, body) = post(&state, "/v1/decisions", predicates(2)).await.unwrap();
    assert_eq!(status, StatusCode::TOO_MANY_REQUESTS);
    assert_eq!(body["error"]["type"], "rate_limit_error");
    assert_generation_rejections(1);
    assert!(matches!(
        receiver.try_recv(),
        Err(mpsc::TryRecvError::Empty)
    ));
    assert_eq!(model.capacity.available_permits(), 4);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn systemone_preserves_serial_named_questions_and_usage() {
    let (state, receiver) = server(3);
    let response = post(
        &state,
        "/v1/systemone",
        json!({
            "model":"local", "state":"abc", "questions":{"b":{"type":"noul"},"a":{"type":"noul"}}
        }),
    );
    for values in [[-2.0, -1.0], [-1.0, -2.0]] {
        let group = receive(&receiver);
        assert_eq!(group.len(), 1);
        finish(&group[0], &values, 0);
    }
    let (status, body) = response.await.unwrap();
    assert_eq!(status, StatusCode::OK, "{body}");
    assert!(body["answers"]["b"]["noul"].as_f64().unwrap() > 0.5);
    assert!(body["answers"]["a"]["noul"].as_f64().unwrap() < 0.5);
    assert_eq!(body["usage"]["output_tokens"], 2);
    assert!(body["usage"].get("input_tokens_details").is_none());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn generate_for_output_up_to_shrinks_group_atomically_under_capacity_contention() {
    let (state, receiver) = server(3);
    let model = state.runtime.as_text().unwrap();
    // Hold 2 of 4 capacity permits so only 2 native slots remain.
    let held = model.capacity.try_acquire_many(2).unwrap();
    let prompts: Vec<Prompt> = (0..3)
        .map(|i| {
            let mut prompt = Fixture::prompt_for(
                vec![0, 1 + i as u32],
                1,
                PromptData {
                    positions: vec![[0; 3], [1; 3]],
                    vision_token_indices: vec![-1, -1],
                    ..Default::default()
                },
            );
            prompt.sampling.top_k = 0;
            prompt.ignore_eos = true;
            prompt
        })
        .collect();
    let (generations, remainder) = model.generate_for_output_up_to(prompts, None, None).unwrap();
    assert_eq!(generations.len(), 2);
    assert_eq!(remainder.len(), 1);
    assert_eq!(remainder[0].tokens, vec![0, 3]);
    assert_eq!(model.capacity.available_permits(), 0);
    // With 0 remaining slots, a subsequent call returns Capacity without partial submission.
    let err = model
        .generate_for_output_up_to(remainder, None, None)
        .err()
        .expect("0 free capacity slots must return Capacity");
    assert_eq!(crate::server::status(&err), StatusCode::SERVICE_UNAVAILABLE);
    let group = receive(&receiver);
    assert_eq!(group.len(), 2);
    assert_eq!(group[0].prompt.tokens, vec![0, 1]);
    assert_eq!(group[1].prompt.tokens, vec![0, 2]);
    drop(generations);
    drop(group);
    drop(held);
    assert_eq!(model.capacity.available_permits(), 4);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn continuation_wave_waits_for_prior_wave_incoming_drop_under_full_capacity() {
    let (state, receiver) = server(3);
    let model = state.runtime.as_text().unwrap();
    // Competing owners hold capacity - 1 permits (3 of 4), leaving 1 slot for wave 0.
    let held = model.capacity.try_acquire_many(3).unwrap();
    let response = post(
        &state,
        "/v1/decisions",
        json!({
            "model": "local", "input": "abc", "questions": [
                {"type": "predicate", "instructions": "first"},
                {"type": "predicate", "instructions": "second"}
            ]
        }),
    );
    let wave0 = receive(&receiver);
    assert_eq!(wave0.len(), 1);
    assert_eq!(model.capacity.available_permits(), 0);
    // Simulate Worker::publish() emitting Finished BEFORE clear_active_slot() drops Incoming.
    finish(&wave0[0], &[-2.0, -1.0], 0);
    timeout(WAIT, wave0[0].events.closed()).await.unwrap();
    // Hold Incoming briefly so wave 1 enters wait_for_generation_slot() while capacity == 0.
    tokio::time::sleep(Duration::from_millis(20)).await;
    assert!(!response.is_finished());
    // Dropping Incoming releases wave 0's permit; wave 1 must proceed without spurious 503.
    drop(wave0);
    let wave1 = receive(&receiver);
    assert_eq!(wave1.len(), 1);
    finish(&wave1[0], &[-1.0, -2.0], 1);
    drop(wave1);
    let (status, body) = response.await.unwrap();
    assert_eq!(status, StatusCode::OK, "{body}");
    let answers = body["answers"].as_array().unwrap();
    assert_eq!(answers.len(), 2);
    assert!(answers[0]["probability"].as_f64().unwrap() > 0.73);
    assert!(answers[1]["probability"].as_f64().unwrap() < 0.27);
    drop(held);
    assert_eq!(model.capacity.available_permits(), 4);
    assert_eq!(state.ingress_slots.available_permits(), 4);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn continuation_wave_wait_exits_unavailable_on_runtime_stop() {
    let (state, receiver) = server(3);
    let model = state.runtime.as_text().unwrap();
    let held = model.capacity.try_acquire_many(3).unwrap();
    let response = post(&state, "/v1/decisions", predicates(2));
    let wave0 = receive(&receiver);
    assert_eq!(wave0.len(), 1);
    finish(&wave0[0], &[-2.0, -1.0], 0);
    timeout(WAIT, wave0[0].events.closed()).await.unwrap();
    tokio::time::sleep(Duration::from_millis(15)).await;
    // Stop runtime while wave 1 is waiting for a permit; must fail promptly with 503.
    model.request_stop();
    let (status, body) = response.await.unwrap();
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE, "{body}");
    drop(wave0);
    drop(held);
    assert_eq!(model.capacity.available_permits(), 4);
    assert_eq!(state.ingress_slots.available_permits(), 4);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn score_shrinks_extra_ingress_and_preserves_question_order_when_capacity_is_tighter() {
    let (state, receiver) = server(4);
    let model = state.runtime.as_text().unwrap();
    let total = model.capacity.available_permits();
    assert!(total >= 4);
    // Leave all ingress_slots open while holding total - 2 native permits.
    // Wave 0 seeds q0 alone (len=1); wave 1 borrows 3 extra ingress permits (count=4 for q1..q4),
    // shrinks to taken=2 (q1, q2), splits extra down to 1 (returning 2 spare ingress permits
    // immediately), and pushes [q3, q4] back to the front in exact question order.
    let held = model.capacity.try_acquire_many((total - 2) as u32).unwrap();
    let response = post(
        &state,
        "/v1/decisions",
        json!({
            "model": "local", "input": "abc", "questions": [
                {"type": "predicate", "name": "q0", "instructions": "s"},
                {"type": "predicate", "name": "q1", "instructions": "a"},
                {"type": "predicate", "name": "q2", "instructions": "ab"},
                {"type": "predicate", "name": "q3", "instructions": "a b c a b c"},
                {"type": "predicate", "name": "q4", "instructions": "a"}
            ]
        }),
    );
    let seed = receive(&receiver);
    assert_eq!(seed.len(), 1);
    finish(&seed[0], &[-2.0, -1.0], 0);
    drop(seed);

    let wave1 = receive(&receiver);
    assert_eq!(wave1.len(), 2);
    assert_eq!(model.capacity.available_permits(), 0);
    // Handler owns 1 ingress permit + 1 split extra permit => total - 2 ingress permits remain free.
    assert_eq!(state.ingress_slots.available_permits(), total - 2);
    finish(&wave1[0], &[-2.0, -1.0], 1);
    finish(&wave1[1], &[-1.0, -2.0], 2);
    drop(wave1);

    let wave2 = receive(&receiver);
    assert_eq!(wave2.len(), 2);
    // Verify q3 (longer prompt) precedes q4 (shorter prompt) after .rev() push_front.
    assert!(wave2[0].prompt.tokens.len() > wave2[1].prompt.tokens.len());
    finish(&wave2[0], &[-2.0, -1.0], 3);
    finish(&wave2[1], &[-1.0, -2.0], 4);
    drop(wave2);

    let (status, body) = response.await.unwrap();
    assert_eq!(status, StatusCode::OK, "{body}");
    let answers = body["answers"].as_array().unwrap();
    assert_eq!(answers.len(), 5);
    assert_eq!(answers[0]["name"], "q0");
    assert!(answers[0]["probability"].as_f64().unwrap() > 0.73);
    assert_eq!(answers[1]["name"], "q1");
    assert!(answers[1]["probability"].as_f64().unwrap() > 0.73);
    assert_eq!(answers[2]["name"], "q2");
    assert!(answers[2]["probability"].as_f64().unwrap() < 0.27);
    assert_eq!(answers[3]["name"], "q3");
    assert!(answers[3]["probability"].as_f64().unwrap() > 0.73);
    assert_eq!(answers[4]["name"], "q4");
    assert!(answers[4]["probability"].as_f64().unwrap() < 0.27);
    drop(held);
    assert_eq!(model.capacity.available_permits(), total);
    assert_eq!(state.ingress_slots.available_permits(), total);
}

#[test]
fn try_acquire_up_to_short_circuits_closed_semaphore() {
    let sem = Arc::new(tokio::sync::Semaphore::new(64));
    sem.close();
    assert!(try_acquire_up_to(&sem, 64).is_none());
}


#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn wait_for_generation_slot_preserves_fifo_order_across_recheck_intervals() {
    let (state, _receiver) = server(2);
    let model = state.runtime.as_text().unwrap();
    let total = model.capacity.available_permits();
    let mut held = model.capacity.try_acquire_many(total as u32).unwrap();
    assert_eq!(model.capacity.available_permits(), 0);

    let m1 = model.clone();
    let w1 = tokio::spawn(async move { m1.wait_for_generation_slot().await });
    // Cross multiple 5 ms recheck intervals so an unpinned loop would drop and requeue w1.
    tokio::time::sleep(Duration::from_millis(25)).await;
    assert!(!w1.is_finished());

    let m2 = model.clone();
    let w2 = tokio::spawn(async move { m2.wait_for_generation_slot().await });
    tokio::time::sleep(Duration::from_millis(25)).await;
    assert!(!w1.is_finished());
    assert!(!w2.is_finished());

    // Release exactly one permit: FIFO waiter w1 must acquire it while w2 stays pending.
    let one = held.split(1).unwrap();
    drop(one);
    let p1 = timeout(WAIT, w1).await.unwrap().unwrap().unwrap();
    tokio::time::sleep(Duration::from_millis(15)).await;
    assert!(!w2.is_finished(), "second waiter must not overtake first waiter");

    // Release remaining permits: w2 acquires next and all permits return cleanly.
    drop(p1);
    let p2 = timeout(WAIT, w2).await.unwrap().unwrap().unwrap();
    drop(p2);
    drop(held);
    assert_eq!(model.capacity.available_permits(), total);
}
