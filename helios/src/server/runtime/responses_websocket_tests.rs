/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! End-to-end HTTP and WebSocket integration tests for `GET /v1/responses`
//! WebSocket transport, connection-local `previous_response_id` delta
//! continuation, warmup, auth, and cancellation.

use super::*;
use crate::server::router;
use axum::http::StatusCode;
use futures_util::{SinkExt, StreamExt};
use serde_json::{Value, json};
use std::{net::SocketAddr, time::Duration};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio_tungstenite::{
    connect_async,
    tungstenite::{Message as WsMessage, client::IntoClientRequest},
};

/// Byte-level ChatML fixture with `<think>...</think>` reasoning and Qwen function-tag tool calls.
fn responses_tool_fixture() -> Fixture {
    let mut defaults = serde_json::Map::new();
    defaults.insert("add_generation_prompt".into(), Value::Bool(true));
    responses_tool_fixture_with_defaults(defaults)
}

fn responses_tool_fixture_with_defaults(
    template_defaults: serde_json::Map<String, Value>,
) -> Fixture {
    static SERIAL: AtomicUsize = AtomicUsize::new(0);
    let directory = std::env::temp_dir().join(format!(
        "flare-responses-ws-{}-{}",
        std::process::id(),
        SERIAL.fetch_add(1, Ordering::Relaxed)
    ));
    let _ = std::fs::create_dir_all(&directory);
    let mut alphabet: Vec<_> = tokenizers::pre_tokenizers::byte_level::ByteLevel::alphabet()
        .into_iter()
        .collect();
    alphabet.sort_unstable();
    let vocabulary: tokenizers::models::bpe::Vocab = alphabet
        .into_iter()
        .enumerate()
        .map(|(id, ch)| (ch.to_string(), id as u32))
        .collect();
    let mut tokenizer = tokenizers::Tokenizer::new(
        tokenizers::models::bpe::BPE::builder()
            .vocab_and_merges(vocabulary, vec![])
            .build()
            .unwrap(),
    );
    tokenizer.with_pre_tokenizer(Some(
        tokenizers::pre_tokenizers::byte_level::ByteLevel::new(false, true, false),
    ));
    tokenizer.with_decoder(Some(tokenizers::decoders::byte_level::ByteLevel::default()));
    tokenizer
        .add_special_tokens(
            [
                "<|im_start|>",
                "<|im_end|>",
                "<think>",
                "</think>",
                "<tool_call>",
                "</tool_call>",
                "</function>",
                "</parameter>",
            ]
            .map(|s| tokenizers::AddedToken::from(s, true)),
        )
        .unwrap();
    let eos = tokenizer.token_to_id("<|im_end|>").unwrap();
    let template = concat!(
        "{% for m in messages %}<|im_start|>{{ m.role }}\n",
        "{% if m.reasoning_content %}<think>{{ m.reasoning_content }}</think>{% endif %}",
        "{% if m.content is string %}{{ m.content }}{% endif %}",
        "{% if m.tool_calls %}{% for tc in m.tool_calls %}",
        "<tool_call><function={{ tc.function.name }}>",
        "{% for k, v in tc.function.arguments|items %}<parameter={{ k }}>{{ v }}</parameter>{% endfor %}",
        "</function></tool_call>",
        "{% endfor %}{% endif %}",
        "<|im_end|>\n{% mark %}{% endfor %}<|im_start|>assistant\n"
    );
    let tok_bytes = tokenizer.to_string(false).unwrap();
    let tok_path = directory.join("tokenizer.json");
    let tpl_path = directory.join("chat_template.jinja");
    std::fs::write(&tok_path, &tok_bytes).unwrap();
    std::fs::write(&tpl_path, template).unwrap();
    let frontend = Frontend::load(
        FrontendAssets {
            tokenizer: Asset {
                path: tok_path,
                sha256: format!("{:x}", Sha256::digest(tok_bytes.as_bytes())),
                range: None,
            },
            tokens: crate::frontend::TokenizerSettings::default(),
            chat_template: Some(Asset {
                path: tpl_path,
                sha256: format!("{:x}", Sha256::digest(template.as_bytes())),
                range: None,
            }),
        },
        template_defaults,
    )
    .unwrap();

    let mut fixture = Fixture::new();
    fixture.frontend = frontend;
    fixture.config.eos_token_ids = vec![eos];
    fixture.config.limits.max_sequence_tokens = 16_384;
    fixture.config.max_new_tokens = 512;
    fixture.config.contract.frontend.assistant_marker = "<|im_start|>assistant\n".into();
    fixture.config.contract.frontend.reasoning = Some(crate::model::contract::ReasoningParser {
        kind: crate::model::contract::ReasoningParserKind::ThinkTags,
        open: "<think>".into(),
        close: "</think>".into(),
        wrapping_newlines: 0,
        terminal_markers: vec![],
    });
    fixture.config.contract.frontend.tools = Some(crate::model::contract::ToolParser {
        kind: crate::model::contract::ToolParserKind::QwenCoder,
        open: "<tool_call>".into(),
        close: "</tool_call>".into(),
        tag_separator: "=".into(),
        wrapping_newlines: 0,
        args_marker: String::new(),
        call_id_marker: String::new(),
    });
    for graph in &mut fixture.config.contract.graphs {
        graph.inputs.retain(|binding| {
            !matches!(
                binding.source,
                crate::model::contract::ValueSource::ImageFeatureIndex
                    | crate::model::contract::ValueSource::ImageFeatureSlot
            )
        });
    }
    fixture
}

fn ws_test_state(
    sender: mpsc::SyncSender<WorkerMessage>,
    api_key: Option<String>,
) -> Arc<crate::server::HttpState> {
    http_state_for(responses_tool_fixture(), sender, api_key, &[])
}

fn feed_reply(incoming: Incoming, frontend: &Frontend, reply_text: &str) {
    let tokens = frontend.encode(reply_text, false).unwrap();
    let prompt_tokens = incoming.prompt.tokens.len();
    if let Some(admission) = incoming.admission.lock().unwrap().take() {
        let _ = admission.send(Ok(()));
    }
    for &tok in &tokens {
        let _ = incoming.events.blocking_send(GenerationEvent::Token(tok));
    }
    let _ = incoming.events.blocking_send(GenerationEvent::Finished {
        prompt_tokens,
        generated_tokens: tokens.len() as u32,
        reused_prompt_tokens: 0,
        reason: "stop",
        termination: crate::output::Termination::Eos,
        stop_sequence: None,
    });
}

fn decode_chunked(mut input: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    while let Some(pos) = input.windows(2).position(|w| w == b"\r\n") {
        let size_str = std::str::from_utf8(&input[..pos]).unwrap().trim();
        let size = usize::from_str_radix(size_str.split(';').next().unwrap(), 16).unwrap();
        input = &input[pos + 2..];
        if size == 0 {
            break;
        }
        out.extend_from_slice(&input[..size]);
        input = &input[size + 2..];
    }
    out
}

async fn send_http(
    addr: SocketAddr,
    method: &str,
    uri: &str,
    body: Option<Value>,
    auth: Option<&str>,
) -> (StatusCode, Value) {
    let mut stream = tokio::net::TcpStream::connect(addr).await.unwrap();
    let payload = body.as_ref().map(Value::to_string).unwrap_or_default();
    let mut req = format!("{method} {uri} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n");
    if let Some(token) = auth {
        req.push_str(&format!("Authorization: Bearer {token}\r\n"));
    }
    if body.is_some() {
        req.push_str(&format!(
            "Content-Type: application/json\r\nContent-Length: {}\r\n",
            payload.len()
        ));
    }
    req.push_str("\r\n");
    req.push_str(&payload);
    stream.write_all(req.as_bytes()).await.unwrap();
    let mut raw = Vec::new();
    stream.read_to_end(&mut raw).await.unwrap();
    let split = raw
        .windows(4)
        .position(|w| w == b"\r\n\r\n")
        .expect("missing HTTP header terminator");
    let head = std::str::from_utf8(&raw[..split]).unwrap();
    let status_code: u16 = head
        .lines()
        .next()
        .unwrap()
        .split_whitespace()
        .nth(1)
        .unwrap()
        .parse()
        .unwrap();
    let body_bytes = &raw[split + 4..];
    let decoded = if head
        .to_ascii_lowercase()
        .contains("transfer-encoding: chunked")
    {
        decode_chunked(body_bytes)
    } else {
        body_bytes.to_vec()
    };
    let text = std::str::from_utf8(&decoded).unwrap();
    (
        StatusCode::from_u16(status_code).unwrap(),
        serde_json::from_str(text).unwrap(),
    )
}

async fn read_ws_json(
    ws: &mut tokio_tungstenite::WebSocketStream<
        tokio_tungstenite::MaybeTlsStream<tokio::net::TcpStream>,
    >,
) -> Value {
    loop {
        let msg = tokio::time::timeout(Duration::from_secs(5), ws.next())
            .await
            .expect("timed out waiting for WebSocket event")
            .expect("WebSocket closed unexpectedly")
            .expect("WebSocket read error");
        match msg {
            WsMessage::Text(text) => return serde_json::from_str(text.as_str()).unwrap(),
            WsMessage::Ping(_) | WsMessage::Pong(_) => continue,
            other => panic!("unexpected WebSocket frame: {other:?}"),
        }
    }
}

#[tokio::test]
async fn http_responses_rejects_unknown_previous_id_unsupported_controls_and_plain_get() {
    let (sender, _receiver) = mpsc::sync_channel::<WorkerMessage>(4);
    let state = ws_test_state(sender, None);
    let app = router(state.clone(), &[], state.max_body_bytes);
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let server_task = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });

    for body in [
        json!({"model": "qwen-worker-phases", "input": "hi", "background": true}),
        json!({"model": "qwen-worker-phases", "input": "hi", "conversation": "c"}),
    ] {
        let (status, resp) = send_http(addr, "POST", "/v1/responses", Some(body), None).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{resp}");
        assert_eq!(resp["error"]["code"], "unsupported_feature", "{resp}");
    }

    let (missing_status, missing_resp) = send_http(
        addr,
        "POST",
        "/v1/responses",
        Some(json!({"model": "qwen-worker-phases", "input": "hi", "previous_response_id": "resp-1"})),
        None,
    )
    .await;
    assert_eq!(missing_status, StatusCode::BAD_REQUEST, "{missing_resp}");
    assert_eq!(missing_resp["error"]["code"], "previous_response_not_found");
    assert_eq!(missing_resp["error"]["param"], "previous_response_id");

    let (get_status, get_resp) = send_http(addr, "GET", "/v1/responses", None, None).await;
    assert_eq!(get_status, StatusCode::BAD_REQUEST, "{get_resp}");
    assert_eq!(get_resp["error"]["code"], "invalid_request_error");

    for method in ["GET", "DELETE"] {
        let (status, resp) = send_http(addr, method, "/v1/responses/resp-missing", None, None).await;
        assert_eq!(status, StatusCode::NOT_FOUND, "{method}: {resp}");
        assert_eq!(resp["error"]["code"], "not_found_error");
    }

    server_task.abort();
}

#[tokio::test]
async fn websocket_responses_multi_turn_tool_loop_local_cache_warmup_parity_and_auth() {
    let (sender, receiver) = mpsc::sync_channel::<WorkerMessage>(8);
    let state = ws_test_state(sender, Some("secret-key".into()));
    let frontend = state.frontend.clone();
    let app = router(state.clone(), &[], state.max_body_bytes);

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let server_task = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });

    // Unauthenticated upgrade is rejected with 401.
    let unauth_err = connect_async(format!("ws://{addr}/v1/responses"))
        .await
        .expect_err("unauthenticated WS upgrade must be rejected");
    assert!(unauth_err.to_string().contains("401"), "{unauth_err}");

    // Authenticated upgrade succeeds; opening 5 idle sockets must hold zero ingress slots
    // even when ingress_capacity is 4.
    let connect_authed = || async {
        let mut req = format!("ws://{addr}/v1/responses")
            .into_client_request()
            .unwrap();
        req.headers_mut()
            .insert("authorization", "Bearer secret-key".parse().unwrap());
        connect_async(req).await.unwrap().0
    };
    let mut idle_sockets = Vec::new();
    for _ in 0..5 {
        idle_sockets.push(connect_authed().await);
    }
    assert_eq!(
        state.ingress_slots.available_permits(),
        state.ingress_capacity,
        "idle WebSocket connections must not hold generation ingress permits"
    );

    let mut ws = idle_sockets.pop().unwrap();
    let mut ws2 = idle_sockets.pop().unwrap();

    // background: true is rejected over WebSocket as well.
    ws.send(WsMessage::Text(
        json!({
            "type": "response.create",
            "model": "qwen-worker-phases",
            "background": true,
            "input": "hi"
        })
        .to_string()
        .into(),
    ))
    .await
    .unwrap();
    let bg_err = read_ws_json(&mut ws).await;
    assert_eq!(bg_err["type"], "error");
    assert_eq!(bg_err["status"], 400);
    assert_eq!(bg_err["error"]["code"], "unsupported_feature");

    // 1. Warmup (`generate: false`) does not touch the worker and yields a chainable response ID.
    ws.send(WsMessage::Text(
        json!({
            "type": "response.create",
            "model": "qwen-worker-phases",
            "generate": false,
            "store": false,
            "instructions": "Be terse.",
            "input": "Project context loaded."
        })
        .to_string()
        .into(),
    ))
    .await
    .unwrap();
    let mut warmup_events = Vec::new();
    loop {
        let ev = read_ws_json(&mut ws).await;
        let done = ev["type"] == "response.completed";
        warmup_events.push(ev);
        if done {
            break;
        }
    }
    assert_eq!(warmup_events[0]["type"], "response.created");
    let warmup_resp = &warmup_events.last().unwrap()["response"];
    assert_eq!(warmup_resp["status"], "completed");
    assert_eq!(warmup_resp["store"], false);
    assert_eq!(warmup_resp["output"], json!([]));
    assert_eq!(warmup_resp["usage"]["output_tokens"], 0);
    assert!(warmup_resp["usage"]["input_tokens"].as_u64().unwrap() > 0);
    let warmup_id = warmup_resp["id"].as_str().unwrap().to_owned();
    assert!(
        receiver.try_recv().is_err(),
        "generate=false must not submit to GPU worker"
    );
    let warmup_metrics = state.runtime.metrics().render();
    for expected in [
        "\nflare_request_e2e_seconds_count 0\n",
        "\nflare_request_choices_count 0\n",
        "\nflare_request_max_choice_generated_tokens_count 0\n",
        "\nflare_time_to_first_response_seconds_count 0\n",
    ] {
        assert!(
            warmup_metrics.contains(expected),
            "warmup must not enter delivery histograms: missing {expected}"
        );
    }

    let captured_prompts = Arc::new(Mutex::new(Vec::<Vec<u32>>::new()));
    let worker_prompts = captured_prompts.clone();
    let worker_frontend = frontend.clone();
    let worker = thread::spawn(move || {
        let replies = [
            "<think>Need lookup.</think><tool_call><function=lookup><parameter=city>NYC</parameter></function></tool_call>",
            "NYC is 65F.",
            "Stateless baseline.",
        ];
        for reply in replies {
            let Ok(message) = receiver.recv() else { break };
            let mut batch = message.into_text();
            let incoming = batch.remove(0);
            worker_prompts
                .lock()
                .unwrap()
                .push(incoming.prompt.tokens.clone());
            feed_reply(incoming, &worker_frontend, reply);
        }
    });

    let tools = json!([{
        "type": "function",
        "name": "lookup",
        "description": "Look up weather.",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"]
        }
    }]);

    // 2. Turn 1 on socket 1 chaining from warmup_id -> emits reasoning + function call.
    ws.send(WsMessage::Text(
        json!({
            "type": "response.create",
            "model": "qwen-worker-phases",
            "store": false,
            "previous_response_id": warmup_id,
            "instructions": "Be terse.",
            "input": "Check NYC.",
            "tools": tools
        })
        .to_string()
        .into(),
    ))
    .await
    .unwrap();
    let mut turn1_events = Vec::new();
    loop {
        let ev = read_ws_json(&mut ws).await;
        let done = ev["type"] == "response.completed";
        turn1_events.push(ev);
        if done {
            break;
        }
    }
    assert!(
        turn1_events
            .iter()
            .any(|e| e["type"] == "response.function_call_arguments.delta")
    );
    let turn1_resp = &turn1_events.last().unwrap()["response"];
    let turn1_id = turn1_resp["id"].as_str().unwrap().to_owned();
    assert_eq!(turn1_resp["store"], false);
    assert_eq!(turn1_resp["previous_response_id"], warmup_id);
    let output1 = turn1_resp["output"].as_array().unwrap();
    assert_eq!(output1.len(), 2);
    let call_id = output1[1]["call_id"].as_str().unwrap().to_owned();
    let turn1_metrics = state.runtime.metrics().render();
    for expected in [
        "\nflare_request_e2e_seconds_count 1\n",
        "\nflare_request_choices_count 1\n",
        "\nflare_request_max_choice_generated_tokens_count 1\n",
        "\nflare_time_to_first_response_seconds_count 1\n",
    ] {
        assert!(
            turn1_metrics.contains(expected),
            "WebSocket turn must record delivery histograms: missing {expected}"
        );
    }

    // Socket 2 cannot reference socket 1's connection-local state.
    ws2.send(WsMessage::Text(
        json!({
            "type": "response.create",
            "model": "qwen-worker-phases",
            "previous_response_id": turn1_id,
            "input": "cross-socket"
        })
        .to_string()
        .into(),
    ))
    .await
    .unwrap();
    let err_ev = read_ws_json(&mut ws2).await;
    assert_eq!(err_ev["type"], "error");
    assert_eq!(err_ev["status"], 400);
    assert_eq!(err_ev["error"]["code"], "previous_response_not_found");
    assert_eq!(err_ev["error"]["param"], "previous_response_id");

    // A standalone delivery shares the delta with the result of the pending call.
    let delivery =
        json!({"type":"function_call_output","name":"receive","output":"Use Fahrenheit."});
    ws.send(WsMessage::Text(
        json!({
            "type": "response.create",
            "model": "qwen-worker-phases",
            "store": false,
            "previous_response_id": turn1_id,
            "instructions": "Be terse.",
            "input": [delivery, {"type": "function_call_output", "call_id": call_id, "output": "65F"}],
            "tools": tools
        })
        .to_string()
        .into(),
    ))
    .await
    .unwrap();
    let mut turn2_events = Vec::new();
    loop {
        let ev = read_ws_json(&mut ws).await;
        let done = ev["type"] == "response.completed";
        assert_ne!(ev["type"], "error", "{ev}");
        turn2_events.push(ev);
        if done {
            break;
        }
    }
    let turn2_resp = &turn2_events.last().unwrap()["response"];
    assert_eq!(turn2_resp["previous_response_id"], turn1_id);
    assert_eq!(turn2_resp["output"][0]["content"][0]["text"], "NYC is 65F.");

    // Connection-local cache retains only the latest entry: referencing stale turn1_id now fails cleanly.
    ws.send(WsMessage::Text(
        json!({
            "type": "response.create",
            "model": "qwen-worker-phases",
            "previous_response_id": turn1_id,
            "input": "stale"
        })
        .to_string()
        .into(),
    ))
    .await
    .unwrap();
    let stale_ev = read_ws_json(&mut ws).await;
    assert_eq!(stale_ev["type"], "error");
    assert_eq!(stale_ev["status"], 400);
    assert_eq!(stale_ev["error"]["code"], "previous_response_not_found");

    // 4. Stateless HTTP baseline matching Turn 2 produces identical prompt tokens.
    let (baseline_status, _) = send_http(
        addr,
        "POST",
        "/v1/responses",
        Some(json!({
            "model": "qwen-worker-phases",
            "instructions": "Be terse.",
            "input": [
                {"type": "message", "role": "user", "content": "Project context loaded."},
                {"type": "message", "role": "user", "content": "Check NYC."},
                output1[0],
                output1[1],
                delivery,
                {"type": "function_call_output", "call_id": call_id, "output": "65F"}
            ],
            "tools": tools
        })),
        Some("secret-key"),
    )
    .await;
    assert_eq!(baseline_status, StatusCode::OK);

    worker.join().unwrap();
    let prompts = captured_prompts.lock().unwrap();
    assert_eq!(prompts.len(), 3);
    assert_eq!(
        prompts[1], prompts[2],
        "WebSocket delta previous_response_id turn must tokenize identically to stateless full history"
    );

    drop(idle_sockets);
    drop(ws);
    drop(ws2);
    let _ = state.shutdown_tx.send(true);
    server_task.abort();
}

#[tokio::test]
async fn websocket_disconnect_and_cancel_abort_generation_and_release_permits() {
    let (sender, receiver) = mpsc::sync_channel::<WorkerMessage>(8);
    let state = ws_test_state(sender, None);
    let frontend = state.frontend.clone();
    let app = router(state.clone(), &[], state.max_body_bytes);

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let server_task = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });

    // Case 1: Mid-stream client disconnect cancels native generation and releases permits.
    let (mut ws1, _) = connect_async(format!("ws://{addr}/v1/responses"))
        .await
        .unwrap();
    ws1.send(WsMessage::Text(
        json!({
            "type": "response.create",
            "model": "qwen-worker-phases",
            "input": "stream forever"
        })
        .to_string()
        .into(),
    ))
    .await
    .unwrap();
    let incoming1 =
        tokio::task::spawn_blocking(move || receiver.recv().unwrap().into_text().remove(0))
        .await
        .unwrap();
    let cancel1 = incoming1.cancelled.clone();
    let tok = frontend.encode("hello", false).unwrap()[0];
    incoming1.events.send(GenerationEvent::Token(tok)).await.unwrap();
    let created = read_ws_json(&mut ws1).await;
    assert_eq!(created["type"], "response.created");
    drop(ws1);

    let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
    while !cancel1.load(Ordering::Acquire) {
        assert!(
            tokio::time::Instant::now() < deadline,
            "dropping WebSocket did not cancel active generation"
        );
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    drop(incoming1);
    while state.ingress_slots.available_permits() != state.ingress_capacity {
        assert!(tokio::time::Instant::now() < deadline);
        tokio::time::sleep(Duration::from_millis(5)).await;
    }

    // Case 2: Explicit `response.cancel` cancels the active turn, does not cache it, and keeps the socket usable.
    let (sender2, receiver2) = mpsc::sync_channel::<WorkerMessage>(8);
    let state2 = ws_test_state(sender2, None);
    let frontend2 = state2.frontend.clone();
    let app2 = router(state2.clone(), &[], state2.max_body_bytes);
    let listener2 = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr2 = listener2.local_addr().unwrap();
    let server_task2 = tokio::spawn(async move {
        let _ = axum::serve(listener2, app2).await;
    });

    let (mut ws2, _) = connect_async(format!("ws://{addr2}/v1/responses"))
        .await
        .unwrap();
    ws2.send(WsMessage::Text(
        json!({
            "type": "response.create",
            "model": "qwen-worker-phases",
            "input": "cancel me"
        })
        .to_string()
        .into(),
    ))
    .await
    .unwrap();
    let (tx_rec, rx_rec) = tokio::sync::oneshot::channel();
    let worker2 = thread::spawn(move || {
        let first = receiver2.recv().unwrap().into_text().remove(0);
        let _ = tx_rec.send(first);
        let second = receiver2.recv().unwrap().into_text().remove(0);
        feed_reply(second, &frontend2, "after cancel");
    });
    let incoming2 = rx_rec.await.unwrap();
    let cancel2 = incoming2.cancelled.clone();
    let ev = read_ws_json(&mut ws2).await;
    assert_eq!(ev["type"], "response.created");
    let cancelled_id = ev["response"]["id"].as_str().unwrap().to_owned();
    ws2.send(WsMessage::Text(
        json!({"type": "response.cancel"}).to_string().into(),
    ))
    .await
    .unwrap();
    loop {
        let ev = read_ws_json(&mut ws2).await;
        if ev["type"] == "response.cancelled" {
            break;
        }
    }
    assert!(cancel2.load(Ordering::Acquire));
    drop(incoming2);

    // Cancelled response must not be cached for previous_response_id.
    ws2.send(WsMessage::Text(
        json!({
            "type": "response.create",
            "model": "qwen-worker-phases",
            "previous_response_id": cancelled_id,
            "input": "should fail"
        })
        .to_string()
        .into(),
    ))
    .await
    .unwrap();
    let err = read_ws_json(&mut ws2).await;
    assert_eq!(err["type"], "error");
    assert_eq!(err["status"], 400);
    assert_eq!(err["error"]["code"], "previous_response_not_found");

    // Socket remains usable for a subsequent turn after response.cancel.
    ws2.send(WsMessage::Text(
        json!({
            "type": "response.create",
            "model": "qwen-worker-phases",
            "input": "next turn"
        })
        .to_string()
        .into(),
    ))
    .await
    .unwrap();
    loop {
        let ev = read_ws_json(&mut ws2).await;
        if ev["type"] == "response.completed" {
            assert_eq!(
                ev["response"]["output"][0]["content"][0]["text"],
                "after cancel"
            );
            break;
        }
    }
    worker2.join().unwrap();
    drop(ws2);
    let _ = state.shutdown_tx.send(true);
    let _ = state2.shutdown_tx.send(true);
    server_task.abort();
    server_task2.abort();
}

#[tokio::test]
async fn websocket_rapid_sequential_pipelining_never_rejects_next_turn() {
    let turns = 25usize;
    let (sender, receiver) = mpsc::sync_channel::<WorkerMessage>(16);
    let state = ws_test_state(sender, None);
    let frontend = state.frontend.clone();
    let app = router(state.clone(), &[], state.max_body_bytes);

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let server_task = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });

    let worker = thread::spawn(move || {
        for turn in 0..turns {
            let incoming = receiver.recv().unwrap().into_text().remove(0);
            feed_reply(incoming, &frontend, &format!("reply-{turn}"));
        }
    });

    let (mut ws, _) = connect_async(format!("ws://{addr}/v1/responses"))
        .await
        .unwrap();
    let mut prev_id: Option<String> = None;
    for turn in 0..turns {
        let mut req = json!({
            "type": "response.create",
            "model": "qwen-worker-phases",
            "input": format!("turn-{turn}")
        });
        if let Some(ref id) = prev_id {
            req["previous_response_id"] = json!(id);
        }
        ws.send(WsMessage::Text(req.to_string().into()))
            .await
            .unwrap();
        let completed = loop {
            let ev = read_ws_json(&mut ws).await;
            assert_ne!(
                ev["type"], "error",
                "spurious WebSocket error on rapid turn {turn}: {ev}"
            );
            if ev["type"] == "response.completed" {
                break ev;
            }
        };
        assert_eq!(
            completed["response"]["output"][0]["content"][0]["text"],
            format!("reply-{turn}")
        );
        prev_id = Some(completed["response"]["id"].as_str().unwrap().to_owned());
    }

    worker.join().unwrap();
    drop(ws);
    let _ = state.shutdown_tx.send(true);
    server_task.abort();
}

#[tokio::test]
async fn websocket_control_errors_and_cancel_preserve_prior_cache_and_sequence() {
    let (sender, receiver) = mpsc::sync_channel::<WorkerMessage>(8);
    let state = ws_test_state(sender, None);
    let frontend = state.frontend.clone();
    let app = router(state.clone(), &[], state.max_body_bytes);

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let server_task = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });

    let (tx_turn2, rx_turn2) = tokio::sync::oneshot::channel();
    let worker = thread::spawn(move || {
        // Turn 1 completes normally.
        let t1 = receiver.recv().unwrap().into_text().remove(0);
        feed_reply(t1, &frontend, "first answer");
        // Turn 2 is handed to the test so it stays active until cancelled.
        let t2 = receiver.recv().unwrap().into_text().remove(0);
        let _ = tx_turn2.send(t2);
        // Turn 3 chains from Turn 1 after Turn 2 is cancelled.
        let t3 = receiver.recv().unwrap().into_text().remove(0);
        feed_reply(t3, &frontend, "third answer");
    });

    let (mut ws, _) = connect_async(format!("ws://{addr}/v1/responses"))
        .await
        .unwrap();

    // Idle response.cancel and stream: false emit 400 error events without closing the socket.
    ws.send(WsMessage::Text(
        json!({"type": "response.cancel"}).to_string().into(),
    ))
    .await
    .unwrap();
    let idle_cancel_err = read_ws_json(&mut ws).await;
    assert_eq!(idle_cancel_err["type"], "error");
    assert_eq!(idle_cancel_err["status"], 400);

    ws.send(WsMessage::Text(
        json!({
            "type": "response.create",
            "model": "qwen-worker-phases",
            "stream": false,
            "input": "non-streaming"
        })
        .to_string()
        .into(),
    ))
    .await
    .unwrap();
    let stream_false_err = read_ws_json(&mut ws).await;
    assert_eq!(stream_false_err["type"], "error");
    assert_eq!(stream_false_err["status"], 400);

    // Turn 1 populates the connection-local cache.
    ws.send(WsMessage::Text(
        json!({
            "type": "response.create",
            "model": "qwen-worker-phases",
            "input": "turn 1"
        })
        .to_string()
        .into(),
    ))
    .await
    .unwrap();
    let turn1_id = loop {
        let ev = read_ws_json(&mut ws).await;
        if ev["type"] == "response.completed" {
            break ev["response"]["id"].as_str().unwrap().to_owned();
        }
    };

    // Turn 2 chains from Turn 1; while active, concurrent response.create returns 400
    // and leaves Turn 2 running until response.cancel arrives.
    ws.send(WsMessage::Text(
        json!({
            "type": "response.create",
            "model": "qwen-worker-phases",
            "previous_response_id": turn1_id,
            "input": "turn 2"
        })
        .to_string()
        .into(),
    ))
    .await
    .unwrap();
    let incoming2 = rx_turn2.await.unwrap();
    let cancel2 = incoming2.cancelled.clone();
    let created2 = read_ws_json(&mut ws).await;
    assert_eq!(created2["type"], "response.created");
    let turn2_id = created2["response"]["id"].as_str().unwrap().to_owned();
    let mut last_seq = created2["sequence_number"].as_u64().unwrap();

    // Concurrent response.create mid-turn emits 400 error while Turn 2 stays active.
    ws.send(WsMessage::Text(
        json!({
            "type": "response.create",
            "model": "qwen-worker-phases",
            "input": "concurrent"
        })
        .to_string()
        .into(),
    ))
    .await
    .unwrap();
    loop {
        let ev = read_ws_json(&mut ws).await;
        if let Some(seq) = ev.get("sequence_number").and_then(Value::as_u64) {
            last_seq = seq;
        }
        if ev["type"] == "error" {
            assert_eq!(ev["status"], 400);
            break;
        }
    }

    // Cancel Turn 2 and verify response.cancelled carries a monotonic sequence_number.
    ws.send(WsMessage::Text(
        json!({"type": "response.cancel"}).to_string().into(),
    ))
    .await
    .unwrap();
    let cancelled_ev = loop {
        let ev = read_ws_json(&mut ws).await;
        if ev["type"] == "response.cancelled" {
            break ev;
        }
        if let Some(seq) = ev.get("sequence_number").and_then(Value::as_u64) {
            last_seq = seq;
        }
    };
    assert_eq!(cancelled_ev["sequence_number"], json!(last_seq + 1));
    assert_eq!(cancelled_ev["response"]["id"], turn2_id);
    assert_eq!(cancelled_ev["response"]["status"], "cancelled");
    assert!(cancel2.load(Ordering::Acquire));
    drop(incoming2);

    // Turn 2's cancelled ID is not cached, while Turn 1's ID remains intact and chainable.
    ws.send(WsMessage::Text(
        json!({
            "type": "response.create",
            "model": "qwen-worker-phases",
            "previous_response_id": turn2_id,
            "input": "from cancelled"
        })
        .to_string()
        .into(),
    ))
    .await
    .unwrap();
    let missing_ev = read_ws_json(&mut ws).await;
    assert_eq!(missing_ev["type"], "error");
    assert_eq!(missing_ev["error"]["code"], "previous_response_not_found");

    ws.send(WsMessage::Text(
        json!({
            "type": "response.create",
            "model": "qwen-worker-phases",
            "previous_response_id": turn1_id,
            "input": "turn 3 from preserved turn 1"
        })
        .to_string()
        .into(),
    ))
    .await
    .unwrap();
    loop {
        let ev = read_ws_json(&mut ws).await;
        if ev["type"] == "response.completed" {
            assert_eq!(ev["response"]["previous_response_id"], turn1_id);
            assert_eq!(
                ev["response"]["output"][0]["content"][0]["text"],
                "third answer"
            );
            break;
        }
    }

    worker.join().unwrap();
    drop(ws);
    let _ = state.shutdown_tx.send(true);
    server_task.abort();
}

#[tokio::test]
async fn websocket_oversized_entry_clears_connection_local_cache() {
    let (sender, _receiver) = mpsc::sync_channel::<WorkerMessage>(4);
    let state = ws_test_state(sender, None);
    let app = axum::Router::new()
        .route(
            "/v1/responses",
            axum::routing::get(
                |axum::extract::State(state): axum::extract::State<Arc<crate::server::HttpState>>,
                 headers: axum::http::HeaderMap,
                 upgrade: std::result::Result<
                    axum::extract::ws::WebSocketUpgrade,
                    axum::extract::ws::rejection::WebSocketUpgradeRejection,
                >| async move {
                    crate::server::websocket::responses_websocket_with_limits(
                        state,
                        &headers,
                        None,
                        upgrade,
                        64,
                        crate::server::websocket::WebSocketTimeouts::default(),
                    )
                    .await
                },
            ),
        )
        .with_state(state.clone());

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let server_task = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });

    let (mut ws, _) = connect_async(format!("ws://{addr}/v1/responses"))
        .await
        .unwrap();
    // Warmup produces a CachedResponse larger than the 64-byte limit, clearing local_cache.
    ws.send(WsMessage::Text(
        json!({
            "type": "response.create",
            "model": "qwen-worker-phases",
            "generate": false,
            "input": "This input easily exceeds sixty-four bytes once rendered and cached."
        })
        .to_string()
        .into(),
    ))
    .await
    .unwrap();
    let oversized_id = loop {
        let ev = read_ws_json(&mut ws).await;
        if ev["type"] == "response.completed" {
            break ev["response"]["id"].as_str().unwrap().to_owned();
        }
    };

    ws.send(WsMessage::Text(
        json!({
            "type": "response.create",
            "model": "qwen-worker-phases",
            "generate": false,
            "previous_response_id": oversized_id,
            "input": "chained"
        })
        .to_string()
        .into(),
    ))
    .await
    .unwrap();
    let err_ev = read_ws_json(&mut ws).await;
    assert_eq!(err_ev["type"], "error");
    assert_eq!(err_ev["status"], 400);
    assert_eq!(err_ev["error"]["code"], "previous_response_not_found");

    drop(ws);
    let _ = state.shutdown_tx.send(true);
    server_task.abort();
}

#[tokio::test]
async fn idle_websocket_closes_after_ping_timeout_and_releases_permit_and_cache() {
    use tokio_tungstenite::tungstenite::protocol::frame::coding::CloseCode;
    use futures_util::StreamExt;

    let (sender, _receiver) = mpsc::sync_channel::<WorkerMessage>(4);
    let mut state = ws_test_state(sender, None);
    let ws_limits = Arc::new(crate::server::websocket::WebSocketLimits::new(1, 1024 * 1024));
    Arc::get_mut(&mut state).unwrap().websockets = ws_limits.clone();

    let app = axum::Router::new()
        .route(
            "/v1/responses",
            axum::routing::get(
                |axum::extract::State(state): axum::extract::State<Arc<crate::server::HttpState>>,
                 headers: axum::http::HeaderMap,
                 upgrade: std::result::Result<
                    axum::extract::ws::WebSocketUpgrade,
                    axum::extract::ws::rejection::WebSocketUpgradeRejection,
                >| async move {
                    crate::server::websocket::responses_websocket_with_limits(
                        state,
                        &headers,
                        None,
                        upgrade,
                        1024 * 1024,
                        crate::server::websocket::WebSocketTimeouts {
                            idle_timeout: Duration::from_millis(80),
                            ping_timeout: Duration::from_millis(80),
                        },
                    )
                    .await
                },
            ),
        )
        .with_state(state.clone());

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let server_task = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });

    let (mut ws, _) = connect_async(format!("ws://{addr}/v1/responses"))
        .await
        .unwrap();
    ws.send(WsMessage::Text(
        json!({
            "type": "response.create",
            "model": "qwen-worker-phases",
            "generate": false,
            "input": "retain local cache until idle ping timeout"
        })
        .to_string()
        .into(),
    ))
    .await
    .unwrap();
    loop {
        let ev = read_ws_json(&mut ws).await;
        if ev["type"] == "response.completed" {
            break;
        }
    }
    assert_eq!(ws_limits.active_connections(), 1);
    assert!(ws_limits.cached_bytes() > 0);

    // A second WebSocket connection is rejected while the single permit is occupied.
    let err = connect_async(format!("ws://{addr}/v1/responses"))
        .await
        .unwrap_err();
    match err {
        tokio_tungstenite::tungstenite::Error::Http(resp) => {
            assert_eq!(resp.status(), axum::http::StatusCode::TOO_MANY_REQUESTS);
        }
        other => panic!("expected HTTP 429 for excess WebSocket, got {other:?}"),
    }

    // Stop polling `ws` as soon as the server's Ping arrives: tungstenite auto-queues
    // a Pong frame on Ping receipt and flushes it on the next poll, which would keep
    // the connection alive instead of exercising the unanswered ping timeout.
    let deadline = tokio::time::Instant::now() + Duration::from_secs(2);
    loop {
        match tokio::time::timeout_at(deadline, ws.next()).await {
            Ok(Some(Ok(WsMessage::Ping(_)))) => break,
            Ok(Some(Ok(_))) => {}
            Ok(Some(Err(err))) => panic!("unexpected WebSocket error before Ping: {err}"),
            Ok(None) => panic!("WebSocket closed before sending Ping"),
            Err(_) => panic!("server did not send a Ping frame before deadline"),
        }
    }

    // Permit and global cache bytes must be released promptly after unanswered ping timeout.
    tokio::time::timeout(Duration::from_secs(2), async {
        while ws_limits.active_connections() != 0 || ws_limits.cached_bytes() != 0 {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .expect("WebSocket permit and cache bytes must be released on timeout");

    // After the server closes the connection, observing Close/EOF finishes cleanly.
    let closed = tokio::time::timeout(Duration::from_secs(2), ws.next()).await;
    match closed {
        Ok(Some(Ok(WsMessage::Close(frame)))) => {
            if let Some(frame) = frame {
                let _ = CloseCode::from(frame.code);
            }
        }
        Ok(None) | Ok(Some(Err(_))) => {}
        other => panic!("expected server close or EOF after ping timeout, got {other:?}"),
    }

    let _ = state.shutdown_tx.send(true);
    server_task.abort();
}

async fn send_http_raw(
    addr: SocketAddr,
    method: &str,
    uri: &str,
    body: Option<Value>,
    auth: Option<&str>,
) -> (StatusCode, String) {
    let mut stream = tokio::net::TcpStream::connect(addr).await.unwrap();
    let payload = body.as_ref().map(Value::to_string).unwrap_or_default();
    let mut req = format!("{method} {uri} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n");
    if let Some(token) = auth {
        req.push_str(&format!("Authorization: Bearer {token}\r\n"));
    }
    if body.is_some() {
        req.push_str(&format!(
            "Content-Type: application/json\r\nContent-Length: {}\r\n",
            payload.len()
        ));
    }
    req.push_str("\r\n");
    req.push_str(&payload);
    stream.write_all(req.as_bytes()).await.unwrap();
    let mut raw = Vec::new();
    stream.read_to_end(&mut raw).await.unwrap();
    let split = raw
        .windows(4)
        .position(|w| w == b"\r\n\r\n")
        .expect("missing HTTP header terminator");
    let head = std::str::from_utf8(&raw[..split]).unwrap();
    let status_code: u16 = head
        .lines()
        .next()
        .unwrap()
        .split_whitespace()
        .nth(1)
        .unwrap()
        .parse()
        .unwrap();
    let body_bytes = &raw[split + 4..];
    let decoded = if head
        .to_ascii_lowercase()
        .contains("transfer-encoding: chunked")
    {
        decode_chunked(body_bytes)
    } else {
        body_bytes.to_vec()
    };
    (
        StatusCode::from_u16(status_code).unwrap(),
        String::from_utf8(decoded).unwrap(),
    )
}

fn parse_sse_data(body: &str) -> Vec<Value> {
    body.lines()
        .filter_map(|line| line.strip_prefix("data: "))
        .map(|data| serde_json::from_str(data).unwrap())
        .collect()
}

#[tokio::test]
async fn http_stateful_responses_store_chain_branch_get_delete_and_auth() {
    let (sender, receiver) = mpsc::sync_channel::<WorkerMessage>(16);
    let state = ws_test_state(sender, Some("secret-key".into()));
    let frontend = state.frontend.clone();
    let app = router(state.clone(), &[], state.max_body_bytes);
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let server_task = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });

    let captured_prompts = Arc::new(Mutex::new(Vec::<Vec<u32>>::new()));
    let worker_prompts = captured_prompts.clone();
    let worker = thread::spawn(move || {
        let replies = [
            "ephemeral reply",
            "<think>Need lookup.</think><tool_call><function=lookup><parameter=city>NYC</parameter></function></tool_call>",
            "NYC is 65F.",
            "Stateless baseline.",
            "Branch answer.",
            "Streamed branch.",
            "Unstored leaf.",
        ];
        for reply in replies {
            let Ok(message) = receiver.recv() else { break };
            let incoming = message.into_text().remove(0);
            worker_prompts
                .lock()
                .unwrap()
                .push(incoming.prompt.tokens.clone());
            feed_reply(incoming, &frontend, reply);
        }
    });

    let auth = Some("secret-key");
    // 1. Default store=false is not retained.
    let (st, eph) = send_http(
        addr,
        "POST",
        "/v1/responses",
        Some(json!({"model": "qwen-worker-phases", "input": "hello"})),
        auth,
    )
    .await;
    assert_eq!(st, StatusCode::OK, "{eph}");
    assert_eq!(eph["store"], false);
    let eph_id = eph["id"].as_str().unwrap();
    let (st, _) = send_http(addr, "GET", &format!("/v1/responses/{eph_id}"), None, auth).await;
    assert_eq!(st, StatusCode::NOT_FOUND);
    let (st, _) = send_http(addr, "DELETE", &format!("/v1/responses/{eph_id}"), None, auth).await;
    assert_eq!(st, StatusCode::NOT_FOUND);

    // 2. Warmup with store=true and generate=false is retained without invoking worker.
    let (st, warmup) = send_http(
        addr,
        "POST",
        "/v1/responses",
        Some(json!({
            "model": "qwen-worker-phases",
            "instructions": "Be terse.",
            "input": "Project context loaded.",
            "generate": false,
            "store": true
        })),
        auth,
    )
    .await;
    assert_eq!(st, StatusCode::OK, "{warmup}");
    assert_eq!(warmup["store"], true);
    assert_eq!(warmup["status"], "completed");
    assert_eq!(warmup["output"], json!([]));
    let warmup_id = warmup["id"].as_str().unwrap().to_owned();

    // GET/DELETE require bearer authentication when api_key is configured.
    let (st, _) = send_http(addr, "GET", &format!("/v1/responses/{warmup_id}"), None, None).await;
    assert_eq!(st, StatusCode::UNAUTHORIZED);
    let (st, _) = send_http(addr, "DELETE", &format!("/v1/responses/{warmup_id}"), None, None).await;
    assert_eq!(st, StatusCode::UNAUTHORIZED);

    // GET succeeds even while all generation ingress slots are exhausted.
    let held_permits = state
        .ingress_slots
        .acquire_many(state.ingress_capacity as u32)
        .await
        .unwrap();
    let (st, fetched_warmup) = send_http(
        addr,
        "GET",
        &format!("/v1/responses/{warmup_id}"),
        None,
        auth,
    )
    .await;
    assert_eq!(st, StatusCode::OK, "{fetched_warmup}");
    assert_eq!(fetched_warmup, warmup);
    drop(held_permits);

    let tools = json!([{
        "type": "function",
        "name": "lookup",
        "description": "Look up weather.",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"]
        }
    }]);

    // 3. Turn 1 chains from warmup with store=true and returns reasoning + tool call.
    let (st, turn1) = send_http(
        addr,
        "POST",
        "/v1/responses",
        Some(json!({
            "model": "qwen-worker-phases",
            "store": true,
            "previous_response_id": warmup_id,
            "instructions": "Be terse.",
            "input": "Check NYC.",
            "tools": tools
        })),
        auth,
    )
    .await;
    assert_eq!(st, StatusCode::OK, "{turn1}");
    assert_eq!(turn1["store"], true);
    assert_eq!(turn1["previous_response_id"], warmup_id);
    let turn1_id = turn1["id"].as_str().unwrap().to_owned();
    let output1 = turn1["output"].as_array().unwrap();
    let call_id = output1[1]["call_id"].as_str().unwrap().to_owned();

    // 4. Turn 2 chains from turn1 with delta function_call_output only.
    let (st, turn2) = send_http(
        addr,
        "POST",
        "/v1/responses",
        Some(json!({
            "model": "qwen-worker-phases",
            "store": true,
            "previous_response_id": turn1_id,
            "instructions": "Be terse.",
            "input": [{"type": "function_call_output", "call_id": call_id, "output": "65F"}],
            "tools": tools
        })),
        auth,
    )
    .await;
    assert_eq!(st, StatusCode::OK, "{turn2}");
    assert_eq!(turn2["output"][0]["content"][0]["text"], "NYC is 65F.");
    let turn2_id = turn2["id"].as_str().unwrap().to_owned();
    let (st, fetched_turn2) =
        send_http(addr, "GET", &format!("/v1/responses/{turn2_id}"), None, auth).await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(fetched_turn2["id"], turn2_id);
    assert_eq!(fetched_turn2["store"], true);
    assert_eq!(fetched_turn2["output"], turn2["output"]);

    // 5. Stateless baseline matching Turn 2 tokenizes identically.
    let (st, _) = send_http(
        addr,
        "POST",
        "/v1/responses",
        Some(json!({
            "model": "qwen-worker-phases",
            "instructions": "Be terse.",
            "input": [
                {"type": "message", "role": "user", "content": "Project context loaded."},
                {"type": "message", "role": "user", "content": "Check NYC."},
                output1[0],
                output1[1],
                {"type": "function_call_output", "call_id": call_id, "output": "65F"}
            ],
            "tools": tools
        })),
        auth,
    )
    .await;
    assert_eq!(st, StatusCode::OK);

    // 6. Branching from earlier turn1_id remains valid after turn2 completed.
    let (st, branch) = send_http(
        addr,
        "POST",
        "/v1/responses",
        Some(json!({
            "model": "qwen-worker-phases",
            "store": true,
            "previous_response_id": turn1_id,
            "instructions": "Be terse.",
            "input": [{"type": "function_call_output", "call_id": call_id, "output": "70F"}],
            "tools": tools
        })),
        auth,
    )
    .await;
    assert_eq!(st, StatusCode::OK, "{branch}");
    assert_eq!(branch["previous_response_id"], turn1_id);

    // 7. Streaming SSE with store=true emits store=true and retains the completed response.
    let (st, sse_raw) = send_http_raw(
        addr,
        "POST",
        "/v1/responses",
        Some(json!({
            "model": "qwen-worker-phases",
            "stream": true,
            "store": true,
            "previous_response_id": turn1_id,
            "input": [{"type": "function_call_output", "call_id": call_id, "output": "72F"}]
        })),
        auth,
    )
    .await;
    assert_eq!(st, StatusCode::OK, "{sse_raw}");
    let sse_events = parse_sse_data(&sse_raw);
    assert_eq!(sse_events[0]["type"], "response.created");
    assert_eq!(sse_events[0]["response"]["store"], true);
    let sse_done = sse_events
        .iter()
        .find(|ev| ev["type"] == "response.completed")
        .expect("missing response.completed SSE event");
    assert_eq!(sse_done["response"]["store"], true);
    let sse_id = sse_done["response"]["id"].as_str().unwrap().to_owned();
    let (st, fetched_sse) =
        send_http(addr, "GET", &format!("/v1/responses/{sse_id}"), None, auth).await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(fetched_sse["output"][0]["content"][0]["text"], "Streamed branch.");

    // 8. store=false request can chain from a stored response without retaining itself.
    let (st, leaf) = send_http(
        addr,
        "POST",
        "/v1/responses",
        Some(json!({
            "model": "qwen-worker-phases",
            "store": false,
            "previous_response_id": sse_id,
            "input": "one-off"
        })),
        auth,
    )
    .await;
    assert_eq!(st, StatusCode::OK, "{leaf}");
    assert_eq!(leaf["store"], false);
    let leaf_id = leaf["id"].as_str().unwrap();
    let (st, _) = send_http(addr, "GET", &format!("/v1/responses/{leaf_id}"), None, auth).await;
    assert_eq!(st, StatusCode::NOT_FOUND);

    // 9. DELETE removes the entry and blocks subsequent GET, DELETE, and chaining.
    let (st, deleted) = send_http(
        addr,
        "DELETE",
        &format!("/v1/responses/{turn1_id}"),
        None,
        auth,
    )
    .await;
    assert_eq!(st, StatusCode::OK, "{deleted}");
    assert_eq!(
        deleted,
        json!({"id": turn1_id, "object": "response.deleted", "deleted": true})
    );
    let (st, _) = send_http(addr, "GET", &format!("/v1/responses/{turn1_id}"), None, auth).await;
    assert_eq!(st, StatusCode::NOT_FOUND);
    let (st, _) = send_http(addr, "DELETE", &format!("/v1/responses/{turn1_id}"), None, auth).await;
    assert_eq!(st, StatusCode::NOT_FOUND);
    let (st, err) = send_http(
        addr,
        "POST",
        "/v1/responses",
        Some(json!({
            "model": "qwen-worker-phases",
            "previous_response_id": turn1_id,
            "input": "after delete"
        })),
        auth,
    )
    .await;
    assert_eq!(st, StatusCode::BAD_REQUEST);
    assert_eq!(err["error"]["code"], "previous_response_not_found");

    worker.join().unwrap();
    let prompts = captured_prompts.lock().unwrap();
    assert_eq!(prompts.len(), 7);
    assert_eq!(
        prompts[2], prompts[3],
        "HTTP delta previous_response_id turn must tokenize identically to stateless full history"
    );

    let _ = state.shutdown_tx.send(true);
    server_task.abort();
}

#[tokio::test]
async fn failed_http_and_websocket_store_true_cross_transport_behavior() {
    let (sender, receiver) = mpsc::sync_channel::<WorkerMessage>(8);
    let state = ws_test_state(sender, None);
    let frontend = state.frontend.clone();
    let app = router(state.clone(), &[], state.max_body_bytes);
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let server_task = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });

    let worker = thread::spawn(move || {
        // 1. Fail the first HTTP store=true generation.
        let failed = receiver.recv().unwrap().into_text().remove(0);
        if let Some(admission) = failed.admission.lock().unwrap().take() {
            let _ = admission.send(Ok(()));
        }
        let _ = failed
            .events
            .blocking_send(GenerationEvent::Error(crate::Error::execution(
                crate::ExecutionError::Worker,
                "boom",
            )));
        // 2. Complete the HTTP turn chained from the WebSocket store=true warmup.
        let chained = receiver.recv().unwrap().into_text().remove(0);
        feed_reply(chained, &frontend, "from http after ws");
    });

    // Failed store=true request must not retain an entry.
    let (st, failed_id, fail_body) = send_raw_http_with_headers(
        addr,
        "POST",
        "/v1/responses",
        &[],
        Some(json!({"model": "qwen-worker-phases", "input": "fail", "store": true})),
    )
    .await;
    assert_eq!(st, StatusCode::INTERNAL_SERVER_ERROR, "{fail_body}");
    let failed_id = failed_id.expect("missing x-request-id on failed /v1/responses");
    assert!(
        failed_id
            .strip_prefix("resp-")
            .is_some_and(|hex| hex.len() == 32
                && hex
                    .bytes()
                    .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))),
        "unexpected response id format: {failed_id}"
    );
    assert!(state.responses.get(&failed_id).is_none());
    assert_eq!(state.responses.stats().0, 0);

    // WebSocket store=true warmup is visible via HTTP GET and chainable from HTTP.
    let (mut ws, _) = connect_async(format!("ws://{addr}/v1/responses"))
        .await
        .unwrap();
    ws.send(WsMessage::Text(
        json!({
            "type": "response.create",
            "model": "qwen-worker-phases",
            "generate": false,
            "store": true,
            "input": "shared context"
        })
        .to_string()
        .into(),
    ))
    .await
    .unwrap();
    let ws_id = loop {
        let ev = read_ws_json(&mut ws).await;
        if ev["type"] == "response.completed" {
            assert_eq!(ev["response"]["store"], true);
            break ev["response"]["id"].as_str().unwrap().to_owned();
        }
    };
    drop(ws);

    // Remains retrievable and chainable after the WebSocket disconnects.
    let (st, fetched) = send_http(addr, "GET", &format!("/v1/responses/{ws_id}"), None, None).await;
    assert_eq!(st, StatusCode::OK, "{fetched}");
    assert_eq!(fetched["id"], ws_id);
    assert_eq!(fetched["store"], true);

    let (st, chained) = send_http(
        addr,
        "POST",
        "/v1/responses",
        Some(json!({
            "model": "qwen-worker-phases",
            "previous_response_id": ws_id,
            "input": "follow up over http"
        })),
        None,
    )
    .await;
    assert_eq!(st, StatusCode::OK, "{chained}");
    assert_eq!(chained["output"][0]["content"][0]["text"], "from http after ws");

    let (st, _) = send_http(addr, "GET", &format!("/v1/responses/{failed_id}"), None, None).await;
    assert_eq!(st, StatusCode::NOT_FOUND);
    assert_ne!(failed_id, ws_id);

    // WebSocket store=false (default) warmup stays connection-local and is invisible over HTTP.
    let (mut ws_local, _) = connect_async(format!("ws://{addr}/v1/responses"))
        .await
        .unwrap();
    ws_local
        .send(WsMessage::Text(
            json!({
                "type": "response.create",
                "model": "qwen-worker-phases",
                "generate": false,
                "input": "local only"
            })
            .to_string()
            .into(),
        ))
        .await
        .unwrap();
    let local_id = loop {
        let ev = read_ws_json(&mut ws_local).await;
        if ev["type"] == "response.completed" {
            assert_eq!(ev["response"]["store"], false);
            break ev["response"]["id"].as_str().unwrap().to_owned();
        }
    };
    let (st, _) = send_http(addr, "GET", &format!("/v1/responses/{local_id}"), None, None).await;
    assert_eq!(st, StatusCode::NOT_FOUND);

    // A subsequent store=true turn on the same socket clears the connection-local
    // cache and lives exclusively in ResponseStore: chaining works while present,
    // and DELETE invalidates chaining on the originating socket (as well as the
    // cleared prior store=false entry).
    ws_local
        .send(WsMessage::Text(
            json!({
                "type": "response.create",
                "model": "qwen-worker-phases",
                "generate": false,
                "store": true,
                "input": "stored on ws"
            })
            .to_string()
            .into(),
        ))
        .await
        .unwrap();
    let ws_stored_id = loop {
        let ev = read_ws_json(&mut ws_local).await;
        if ev["type"] == "response.completed" {
            assert_eq!(ev["response"]["store"], true);
            break ev["response"]["id"].as_str().unwrap().to_owned();
        }
    };
    ws_local
        .send(WsMessage::Text(
            json!({
                "type": "response.create",
                "model": "qwen-worker-phases",
                "generate": false,
                "previous_response_id": local_id,
                "input": "stale local"
            })
            .to_string()
            .into(),
        ))
        .await
        .unwrap();
    let stale_ev = read_ws_json(&mut ws_local).await;
    assert_eq!(stale_ev["type"], "error");
    assert_eq!(stale_ev["status"], 400);
    assert_eq!(stale_ev["error"]["code"], "previous_response_not_found");

    // Chaining from ws_stored_id succeeds via ResponseStore before DELETE.
    ws_local
        .send(WsMessage::Text(
            json!({
                "type": "response.create",
                "model": "qwen-worker-phases",
                "generate": false,
                "store": true,
                "previous_response_id": ws_stored_id,
                "input": "still stored"
            })
            .to_string()
            .into(),
        ))
        .await
        .unwrap();
    let ws_chained_id = loop {
        let ev = read_ws_json(&mut ws_local).await;
        if ev["type"] == "response.completed" {
            assert_eq!(ev["response"]["previous_response_id"], ws_stored_id);
            break ev["response"]["id"].as_str().unwrap().to_owned();
        }
    };

    // Deleting the most recent store=true response must invalidate chaining on
    // the originating socket (proving it was not duplicated into local_cache).
    let (st, _) = send_http(
        addr,
        "DELETE",
        &format!("/v1/responses/{ws_chained_id}"),
        None,
        None,
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    ws_local
        .send(WsMessage::Text(
            json!({
                "type": "response.create",
                "model": "qwen-worker-phases",
                "generate": false,
                "previous_response_id": ws_chained_id,
                "input": "after delete"
            })
            .to_string()
            .into(),
        ))
        .await
        .unwrap();
    let deleted_ev = read_ws_json(&mut ws_local).await;
    assert_eq!(deleted_ev["type"], "error");
    assert_eq!(deleted_ev["status"], 400);
    assert_eq!(deleted_ev["error"]["code"], "previous_response_not_found");
    drop(ws_local);

    worker.join().unwrap();
    let _ = state.shutdown_tx.send(true);
    server_task.abort();
}

async fn send_raw_http_with_headers(
    addr: SocketAddr,
    method: &str,
    uri: &str,
    extra_headers: &[(&str, &str)],
    body: Option<Value>,
) -> (StatusCode, Option<String>, Value) {
    let mut stream = tokio::net::TcpStream::connect(addr).await.unwrap();
    let payload = body.as_ref().map(Value::to_string).unwrap_or_default();
    let mut req = format!("{method} {uri} HTTP/1.1\r\nHost: 127.0.0.1:8000\r\nConnection: close\r\n");
    for (name, value) in extra_headers {
        req.push_str(&format!("{name}: {value}\r\n"));
    }
    if body.is_some() {
        req.push_str(&format!(
            "Content-Type: application/json\r\nContent-Length: {}\r\n",
            payload.len()
        ));
    }
    req.push_str("\r\n");
    req.push_str(&payload);
    stream.write_all(req.as_bytes()).await.unwrap();
    let mut raw = Vec::new();
    stream.read_to_end(&mut raw).await.unwrap();
    let split = raw
        .windows(4)
        .position(|w| w == b"\r\n\r\n")
        .expect("missing HTTP header terminator");
    let head = std::str::from_utf8(&raw[..split]).unwrap();
    let status_code: u16 = head
        .lines()
        .next()
        .unwrap()
        .split_whitespace()
        .nth(1)
        .unwrap()
        .parse()
        .unwrap();
    let request_id = head.lines().find_map(|line| {
        let (name, value) = line.split_once(':')?;
        name.trim()
            .eq_ignore_ascii_case("x-request-id")
            .then(|| value.trim().to_owned())
    });
    let body_bytes = &raw[split + 4..];
    let decoded = if head
        .to_ascii_lowercase()
        .contains("transfer-encoding: chunked")
    {
        decode_chunked(body_bytes)
    } else {
        body_bytes.to_vec()
    };
    let text = std::str::from_utf8(&decoded).unwrap();
    let json_body = serde_json::from_str(text).unwrap_or_else(|_| json!({ "raw": text }));
    (StatusCode::from_u16(status_code).unwrap(), request_id, json_body)
}

#[tokio::test]
async fn unauthenticated_state_changing_routes_reject_cross_origin_browser_requests() {
    let (sender, _receiver) = mpsc::sync_channel::<WorkerMessage>(8);
    let mut state = ws_test_state(sender, None);
    Arc::get_mut(&mut state).unwrap().allowed_origins = vec!["http://localhost:3000".to_owned()];
    let app = router(state.clone(), &[], state.max_body_bytes);
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let server_task = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });

    for path in [
        "/v1/sleep",
        "/v1/cache/reset",
        "/v1/audio/voices",
        "/v1/chat/completions",
        "/v1/responses",
    ] {
        // Cross-origin Origin header must be rejected with 403 before reaching handlers.
        let (st, _, body) = send_raw_http_with_headers(
            addr,
            "POST",
            path,
            &[("Origin", "http://evil.example")],
            Some(json!({})),
        )
        .await;
        assert_eq!(st, StatusCode::FORBIDDEN, "path={path} body={body}");
        assert!(
            body["error"]["message"]
                .as_str()
                .unwrap_or_default()
                .contains("cross-origin request rejected"),
            "path={path} body={body}"
        );

        // Sec-Fetch-Site: cross-site without an allowlisted Origin must be rejected with 403.
        let (st, _, body) = send_raw_http_with_headers(
            addr,
            "POST",
            path,
            &[("Sec-Fetch-Site", "cross-site")],
            Some(json!({})),
        )
        .await;
        assert_eq!(st, StatusCode::FORBIDDEN, "path={path} body={body}");

        // Non-browser clients without Origin or Sec-Fetch-Site must pass middleware.
        let (st, _, body) =
            send_raw_http_with_headers(addr, "POST", path, &[], Some(json!({}))).await;
        assert_ne!(st, StatusCode::FORBIDDEN, "path={path} body={body}");

        // Explicitly allowlisted origins must pass middleware even with Sec-Fetch-Site: cross-site.
        let (st, _, body) = send_raw_http_with_headers(
            addr,
            "POST",
            path,
            &[
                ("Origin", "http://localhost:3000"),
                ("Sec-Fetch-Site", "cross-site"),
            ],
            Some(json!({})),
        )
        .await;
        assert_ne!(st, StatusCode::FORBIDDEN, "path={path} body={body}");
    }

    for delete_path in [
        "/v1/responses/resp-missing",
        "/v1/videos/vid_missing",
        "/v1/audio/voices/missing",
    ] {
        let (st, _, body) = send_raw_http_with_headers(
            addr,
            "DELETE",
            delete_path,
            &[("Origin", "http://evil.example")],
            None,
        )
        .await;
        assert_eq!(st, StatusCode::FORBIDDEN, "path={delete_path} body={body}");

        let (st, _, body) = send_raw_http_with_headers(
            addr,
            "DELETE",
            delete_path,
            &[("Sec-Fetch-Site", "same-site")],
            None,
        )
        .await;
        assert_eq!(st, StatusCode::FORBIDDEN, "path={delete_path} body={body}");

        let (st, _, body) =
            send_raw_http_with_headers(addr, "DELETE", delete_path, &[], None).await;
        assert_ne!(st, StatusCode::FORBIDDEN, "path={delete_path} body={body}");
    }

    // Authenticated requests with a valid API key remain accepted.
    let (auth_sender, _auth_receiver) = mpsc::sync_channel::<WorkerMessage>(4);
    let auth_state = ws_test_state(auth_sender, Some("secret-token".into()));
    let auth_app = router(auth_state.clone(), &[], auth_state.max_body_bytes);
    let auth_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let auth_addr = auth_listener.local_addr().unwrap();
    let auth_task = tokio::spawn(async move {
        let _ = axum::serve(auth_listener, auth_app).await;
    });
    let (st, _, body) = send_raw_http_with_headers(
        auth_addr,
        "POST",
        "/v1/responses",
        &[
            ("Authorization", "Bearer secret-token"),
            ("Origin", "http://other.example"),
        ],
        Some(json!({})),
    )
    .await;
    assert_ne!(st, StatusCode::FORBIDDEN, "{body}");
    assert_ne!(st, StatusCode::UNAUTHORIZED, "{body}");

    let _ = auth_state.shutdown_tx.send(true);
    auth_task.abort();
    let _ = state.shutdown_tx.send(true);
    server_task.abort();
}

#[tokio::test]
async fn websocket_upgrade_enforces_origin_and_generates_random_response_ids() {
    for api_key in [None, Some("ws-secret".to_owned())] {
        let (sender, _receiver) = mpsc::sync_channel::<WorkerMessage>(4);
        let mut state = ws_test_state(sender, api_key.clone());
        Arc::get_mut(&mut state).unwrap().allowed_origins =
            vec!["http://localhost:3000".to_owned()];
        let app = router(state.clone(), &[], state.max_body_bytes);
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server_task = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let connect_with_headers = |origin: Option<&str>, sec_fetch_site: Option<&str>| {
            let mut req = format!("ws://{addr}/v1/responses")
                .into_client_request()
                .unwrap();
            if let Some(key) = &api_key {
                req.headers_mut().insert(
                    axum::http::header::AUTHORIZATION,
                    format!("Bearer {key}").parse().unwrap(),
                );
            }
            if let Some(origin) = origin {
                req.headers_mut()
                    .insert(axum::http::header::ORIGIN, origin.parse().unwrap());
            }
            if let Some(site) = sec_fetch_site {
                req.headers_mut()
                    .insert("sec-fetch-site", site.parse().unwrap());
            }
            req
        };

        // Cross-origin Origin must be rejected with 403 before upgrade regardless of api_key.
        let err = connect_async(connect_with_headers(Some("http://evil.example"), None))
            .await
            .expect_err("cross-origin WebSocket upgrade must be rejected");
        match err {
            tokio_tungstenite::tungstenite::Error::Http(resp) => {
                assert_eq!(resp.status(), StatusCode::FORBIDDEN);
            }
            other => panic!("expected HTTP 403 rejection, got {other:?}"),
        }

        // Sec-Fetch-Site: cross-site without an allowlisted Origin must be rejected with 403.
        let err = connect_async(connect_with_headers(None, Some("cross-site")))
            .await
            .expect_err("cross-site Fetch Metadata WebSocket upgrade must be rejected");
        match err {
            tokio_tungstenite::tungstenite::Error::Http(resp) => {
                assert_eq!(resp.status(), StatusCode::FORBIDDEN);
            }
            other => panic!("expected HTTP 403 rejection, got {other:?}"),
        }

        // Same-origin, allowlisted Origin, and missing Origin must be accepted.
        let same_origin = format!("http://{addr}");
        for allowed in [None, Some(same_origin.as_str()), Some("http://localhost:3000")] {
            let (mut ws, resp) = connect_async(connect_with_headers(allowed, None))
                .await
                .unwrap_or_else(|e| panic!("origin={allowed:?} should connect: {e}"));
            assert_eq!(resp.status(), StatusCode::SWITCHING_PROTOCOLS);

            // Verify generated response IDs use 128-bit lowercase hexadecimal entropy.
            if api_key.is_none() && allowed.is_none() {
                let mut ids = std::collections::HashSet::new();
                for _ in 0..4 {
                    ws.send(WsMessage::Text(
                        json!({
                            "type": "response.create",
                            "model": "qwen-worker-phases",
                            "generate": false,
                            "input": "hello"
                        })
                        .to_string()
                        .into(),
                    ))
                    .await
                    .unwrap();
                    let id = loop {
                        let ev = read_ws_json(&mut ws).await;
                        if ev["type"] == "response.completed" {
                            break ev["response"]["id"].as_str().unwrap().to_owned();
                        }
                    };
                    let hex = id
                        .strip_prefix("resp-")
                        .unwrap_or_else(|| panic!("expected resp- prefix on {id}"));
                    assert_eq!(hex.len(), 32, "unexpected response id length: {id}");
                    assert!(
                        hex.bytes()
                            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b)),
                        "expected lowercase hex response id: {id}"
                    );
                    assert!(ids.insert(id), "duplicate response id generated");
                }
            }
            drop(ws);
        }

        let _ = state.shutdown_tx.send(true);
        server_task.abort();
    }
}

#[tokio::test]
async fn websocket_upgrade_after_zero_receiver_shutdown_receives_close_frame() {
    let (sender, _receiver) = mpsc::sync_channel::<WorkerMessage>(8);
    let state = ws_test_state(sender, None);
    let app = router(state.clone(), &[], state.max_body_bytes);

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let server_task = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });

    // Publish shutdown while no WebSocket receiver is subscribed yet.
    assert_eq!(state.shutdown_tx.receiver_count(), 0);
    state.signal_shutdown();
    assert!(*state.shutdown_tx.borrow());

    let (mut ws, resp) = connect_async(format!("ws://{addr}/v1/responses"))
        .await
        .expect("WebSocket upgrade should complete before serve_socket closes it");
    assert_eq!(resp.status(), StatusCode::SWITCHING_PROTOCOLS);

    let next = tokio::time::timeout(Duration::from_secs(2), ws.next())
        .await
        .expect("late WebSocket subscriber must close immediately after shutdown");
    assert!(
        matches!(next, Some(Ok(WsMessage::Close(_)))),
        "expected Close frame after shutdown, got {next:?}"
    );

    server_task.abort();
}

#[tokio::test]
async fn responses_compaction_http_sse_stateless_and_store_true_flows() {
    let (sender, receiver) = mpsc::sync_channel::<WorkerMessage>(8);
    let state = ws_test_state(sender, None);
    let frontend = state.frontend.clone();
    let app = router(state.clone(), &[], state.max_body_bytes);
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let server_task = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });

    let captured = Arc::new(Mutex::new(Vec::<(Vec<u32>, bool)>::new()));
    let worker_captured = captured.clone();
    let worker_frontend = frontend.clone();
    let worker = thread::spawn(move || {
        let replies: &[(&str, u64)] = &[
            // 0: Turn 1 (normal assistant turn with reasoning + text)
            ("<think>Checked bug.</think>{\"ok\":true}", 0),
            // 1: Turn 2 (stateless SSE compaction)
            (
                "<think>Distill context.</think>Goal: fix calculator.py.\nCompleted: verified add() bug.\nNext: patch and run unittest.",
                96,
            ),
            // 2: Turn 3 (stateless post-compaction replay with new user message)
            ("{\"ok\":true}", 0),
            // 3: Turn 4 (stateless auto-compaction mid-turn replay ending on compaction item)
            ("{\"ok\":true}", 0),
            // 4: Turn 5 (store: true compaction via previous_response_id)
            (
                "Goal: fix calculator.py.\nCompleted: verified add() bug.\nNext: patch and run unittest.",
                96,
            ),
            // 5: Turn 6 (stateful continuation from store: true compaction)
            ("{\"ok\":true}", 0),
            // 6: Turn 7 (stateless baseline matching Turn 6)
            ("{\"ok\":true}", 0),
        ];
        for &(reply, reused) in replies {
            let Ok(message) = receiver.recv() else { break };
            let incoming = message.into_text().remove(0);
            worker_captured
                .lock()
                .unwrap()
                .push((incoming.prompt.tokens.clone(), incoming.prompt.grammar.is_some()));
            let tokens = worker_frontend.encode(reply, false).unwrap();
            let prompt_tokens = incoming.prompt.tokens.len();
            if let Some(admission) = incoming.admission.lock().unwrap().take() {
                let _ = admission.send(Ok(()));
            }
            for &tok in &tokens {
                let _ = incoming.events.blocking_send(GenerationEvent::Token(tok));
            }
            let _ = incoming.events.blocking_send(GenerationEvent::Finished {
                prompt_tokens,
                generated_tokens: tokens.len() as u32,
                reused_prompt_tokens: reused,
                reason: "stop",
                termination: crate::output::Termination::Eos,
                stop_sequence: None,
            });
        }
    });

    let tools = json!([{
        "type": "function",
        "name": "lookup",
        "description": "Look up file content.",
        "strict": true,
        "parameters": {
            "type": "object",
            "additionalProperties": false,
            "required": ["path"],
            "properties": {"path": {"type": "string"}}
        }
    }]);
    let text_ctrl = json!({
        "format": {
            "type": "json_schema",
            "name": "status_reply",
            "schema": {
                "type": "object",
                "additionalProperties": false,
                "required": ["ok"],
                "properties": {"ok": {"type": "boolean"}}
            }
        }
    });

    // 1. Pre-compaction Turn 1 with full Codex-style controls and store=true.
    let (st, turn1) = send_http(
        addr,
        "POST",
        "/v1/responses",
        Some(json!({
            "model": "qwen-worker-phases",
            "store": true,
            "instructions": "Be concise and accurate.",
            "tools": tools,
            "parallel_tool_calls": true,
            "reasoning": {"effort": "high"},
            "text": text_ctrl,
            "input": [{"type": "message", "role": "user", "content": "Inspect calculator.py and fix add()."}]
        })),
        None,
    )
    .await;
    assert_eq!(st, StatusCode::OK, "{turn1}");
    let turn1_id = turn1["id"].as_str().unwrap().to_owned();
    let turn1_output = turn1["output"].as_array().unwrap().clone();

    // 2. Stateless HTTP SSE compaction pass preserving all request controls.
    let mut compact_input = vec![json!({
        "type": "message",
        "role": "user",
        "content": "Inspect calculator.py and fix add()."
    })];
    compact_input.extend(turn1_output.iter().cloned());
    compact_input.push(json!({"type": "compaction_trigger"}));
    let (st, sse_raw) = send_http_raw(
        addr,
        "POST",
        "/v1/responses",
        Some(json!({
            "model": "qwen-worker-phases",
            "stream": true,
            "store": false,
            "instructions": "Be concise and accurate.",
            "tools": tools,
            "parallel_tool_calls": true,
            "reasoning": {"effort": "high"},
            "text": text_ctrl,
            "input": compact_input
        })),
        None,
    )
    .await;
    assert_eq!(st, StatusCode::OK, "{sse_raw}");
    let sse_events = parse_sse_data(&sse_raw);
    let event_types: Vec<&str> = sse_events
        .iter()
        .map(|ev| ev["type"].as_str().unwrap())
        .collect();
    assert_eq!(
        event_types,
        vec![
            "response.created",
            "response.in_progress",
            "response.output_item.added",
            "response.output_item.done",
            "response.completed",
        ],
        "compaction SSE must emit only standard compaction item lifecycle: {sse_events:?}"
    );
    let compaction_item = sse_events[3]["item"].clone();
    assert_eq!(compaction_item, sse_events[2]["item"]);
    assert_eq!(compaction_item["type"], "compaction");
    assert!(
        compaction_item["id"]
            .as_str()
            .unwrap()
            .starts_with("cmp_")
    );
    assert!(
        compaction_item["encrypted_content"]
            .as_str()
            .unwrap()
            .starts_with("flare-compaction-v1:")
    );
    assert_eq!(
        state
            .responses
            .compaction()
            .open(compaction_item["encrypted_content"].as_str().unwrap())
            .unwrap(),
        "Goal: fix calculator.py.\nCompleted: verified add() bug.\nNext: patch and run unittest.",
        "compaction under text.format must strip <think>...</think> reasoning before sealing"
    );
    let completed = &sse_events[4]["response"];
    assert_eq!(completed["status"], "completed");
    assert_eq!(completed["output"], json!([compaction_item]));
    assert_eq!(completed["usage"]["input_tokens_details"]["cached_tokens"], 96);
    assert_eq!(completed["parallel_tool_calls"], true);
    assert_eq!(completed["text"]["format"]["type"], "json_schema");

    // 3. Stateless post-compaction replay (retained user item + compaction + new user message).
    let (st, turn3) = send_http(
        addr,
        "POST",
        "/v1/responses",
        Some(json!({
            "model": "qwen-worker-phases",
            "store": false,
            "instructions": "Be concise and accurate.",
            "tools": tools,
            "parallel_tool_calls": true,
            "reasoning": {"effort": "high"},
            "text": text_ctrl,
            "input": [
                {"type": "message", "role": "user", "content": "Original goal"},
                compaction_item,
                {"type": "message", "role": "user", "content": "Apply the fix."}
            ]
        })),
        None,
    )
    .await;
    assert_eq!(st, StatusCode::OK, "{turn3}");

    // 4. Auto-compaction mid-turn replay ending directly on the compaction item.
    let (st, turn4) = send_http(
        addr,
        "POST",
        "/v1/responses",
        Some(json!({
            "model": "qwen-worker-phases",
            "store": false,
            "instructions": "Be concise and accurate.",
            "tools": tools,
            "text": text_ctrl,
            "input": [
                {"type": "message", "role": "user", "content": "Original goal"},
                compaction_item
            ]
        })),
        None,
    )
    .await;
    assert_eq!(st, StatusCode::OK, "{turn4}");

    // 5. Rejections: duplicate trigger, non-terminal trigger, generate=false, foreign and tampered envelopes.
    for (body, expected_code) in [
        (
            json!({"model": "qwen-worker-phases", "input": [{"type": "compaction_trigger"}, {"type": "message", "role": "user", "content": "x"}]}),
            "invalid_request_error",
        ),
        (
            json!({"model": "qwen-worker-phases", "input": [{"type": "message", "role": "user", "content": "x"}, {"type": "compaction_trigger"}, {"type": "compaction_trigger"}]}),
            "invalid_request_error",
        ),
        (
            json!({"model": "qwen-worker-phases", "generate": false, "input": [{"type": "message", "role": "user", "content": "x"}, {"type": "compaction_trigger"}]}),
            "invalid_request_error",
        ),
        (
            json!({"model": "qwen-worker-phases", "input": [{"type": "compaction", "encrypted_content": "gAAAAABforeignOpaquePayload"}]}),
            "unsupported_feature",
        ),
        (
            json!({"model": "qwen-worker-phases", "input": [{"type": "compaction", "encrypted_content": format!("{}tampered", compaction_item["encrypted_content"].as_str().unwrap())}]}),
            "invalid_request_error",
        ),
    ] {
        let (st, err) = send_http(addr, "POST", "/v1/responses", Some(body), None).await;
        assert_eq!(st, StatusCode::BAD_REQUEST, "{err}");
        assert_eq!(err["error"]["code"], expected_code, "{err}");
    }

    // 6. Stateful store=true compaction via previous_response_id + GET + chained continuation.
    let (st, stored_compact) = send_http(
        addr,
        "POST",
        "/v1/responses",
        Some(json!({
            "model": "qwen-worker-phases",
            "store": true,
            "previous_response_id": turn1_id,
            "instructions": "Be concise and accurate.",
            "tools": tools,
            "parallel_tool_calls": true,
            "reasoning": {"effort": "high"},
            "text": text_ctrl,
            "input": [{"type": "compaction_trigger"}]
        })),
        None,
    )
    .await;
    assert_eq!(st, StatusCode::OK, "{stored_compact}");
    let stored_compact_id = stored_compact["id"].as_str().unwrap().to_owned();
    let stored_compact_item = stored_compact["output"][0].clone();
    assert_eq!(stored_compact_item["type"], "compaction");
    let (st, fetched) = send_http(
        addr,
        "GET",
        &format!("/v1/responses/{stored_compact_id}"),
        None,
        None,
    )
    .await;
    assert_eq!(st, StatusCode::OK, "{fetched}");
    assert_eq!(fetched["output"], json!([stored_compact_item]));

    // Chaining from the stored compaction response replaces pre-compaction history with the summary.
    let (st, chained_after) = send_http(
        addr,
        "POST",
        "/v1/responses",
        Some(json!({
            "model": "qwen-worker-phases",
            "store": false,
            "previous_response_id": stored_compact_id,
            "instructions": "Be concise and accurate.",
            "tools": tools,
            "parallel_tool_calls": true,
            "reasoning": {"effort": "high"},
            "text": text_ctrl,
            "input": "Next step."
        })),
        None,
    )
    .await;
    assert_eq!(st, StatusCode::OK, "{chained_after}");

    // Stateless baseline matching chained_after must produce identical prompt tokens.
    let (st, stateless_after) = send_http(
        addr,
        "POST",
        "/v1/responses",
        Some(json!({
            "model": "qwen-worker-phases",
            "store": false,
            "instructions": "Be concise and accurate.",
            "tools": tools,
            "parallel_tool_calls": true,
            "reasoning": {"effort": "high"},
            "text": text_ctrl,
            "input": [
                stored_compact_item,
                {"type": "message", "role": "user", "content": "Next step."}
            ]
        })),
        None,
    )
    .await;
    assert_eq!(st, StatusCode::OK, "{stateless_after}");

    worker.join().unwrap();
    let recorded = captured.lock().unwrap();
    assert_eq!(recorded.len(), 7);
    // Normal turns with strict tools + json_schema compile a grammar; compaction passes do not.
    assert!(recorded[0].1, "Turn 1 should enforce grammar");
    assert!(!recorded[1].1, "Stateless compaction pass must not enforce task grammar");
    assert!(!recorded[4].1, "Stateful compaction pass must not enforce task grammar");
    // Stateless and stateful compaction passes must tokenize identically, and both must
    // preserve the exact Turn 1 prompt prefix before the assistant reply + summarization prompt.
    assert_eq!(recorded[1].0, recorded[4].0);
    let turn1_prefix_len = recorded[0].0.len().saturating_sub(1);
    assert!(recorded[1].0.len() > turn1_prefix_len);
    assert_eq!(
        &recorded[1].0[..turn1_prefix_len],
        &recorded[0].0[..turn1_prefix_len],
        "compaction prompt must preserve the preceding turn's exact rendered prefix"
    );
    // Stateful continuation from stored compaction must match stateless compaction item replay.
    assert_eq!(
        recorded[5].0, recorded[6].0,
        "previous_response_id continuation from compaction must match stateless replay"
    );

    let _ = state.shutdown_tx.send(true);
    server_task.abort();
}

#[tokio::test]
async fn responses_compaction_websocket_local_cache_and_errors() {
    let (sender, receiver) = mpsc::sync_channel::<WorkerMessage>(8);
    let state = ws_test_state(sender, None);
    let frontend = state.frontend.clone();
    let app = router(state.clone(), &[], state.max_body_bytes);
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let server_task = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });

    let captured_prompts = Arc::new(Mutex::new(Vec::<Vec<u32>>::new()));
    let worker_prompts = captured_prompts.clone();
    let worker_frontend = frontend.clone();
    let worker = thread::spawn(move || {
        let replies: &[(&str, u64)] = &[
            ("Inspected files and found the bug.", 0),
            ("Summary: add() has an off-by-one bug in calculator.py.", 80),
            ("Patched calculator.py.", 0),
            ("Patched calculator.py.", 0),
        ];
        for &(reply, reused) in replies {
            let Ok(message) = receiver.recv() else { break };
            let incoming = message.into_text().remove(0);
            worker_prompts
                .lock()
                .unwrap()
                .push(incoming.prompt.tokens.clone());
            let tokens = worker_frontend.encode(reply, false).unwrap();
            let prompt_tokens = incoming.prompt.tokens.len();
            if let Some(admission) = incoming.admission.lock().unwrap().take() {
                let _ = admission.send(Ok(()));
            }
            for &tok in &tokens {
                let _ = incoming.events.blocking_send(GenerationEvent::Token(tok));
            }
            let _ = incoming.events.blocking_send(GenerationEvent::Finished {
                prompt_tokens,
                generated_tokens: tokens.len() as u32,
                reused_prompt_tokens: reused,
                reason: "stop",
                termination: crate::output::Termination::Eos,
                stop_sequence: None,
            });
        }
    });

    let (mut ws, _) = connect_async(format!("ws://{addr}/v1/responses"))
        .await
        .unwrap();

    // 1. Turn 1 (store: false, connection-local cache).
    ws.send(WsMessage::Text(
        json!({
            "type": "response.create",
            "model": "qwen-worker-phases",
            "store": false,
            "instructions": "Be terse.",
            "input": "Inspect calculator.py."
        })
        .to_string()
        .into(),
    ))
    .await
    .unwrap();
    let turn1_id = loop {
        let ev = read_ws_json(&mut ws).await;
        if ev["type"] == "response.completed" {
            break ev["response"]["id"].as_str().unwrap().to_owned();
        }
    };

    // 2. Invalid triggers and foreign compaction envelopes return WS status 400 without closing socket.
    for (bad_input, expected_code) in [
        (
            json!([{"type": "compaction_trigger"}, {"type": "message", "role": "user", "content": "after"}]),
            "invalid_request_error",
        ),
        (
            json!([{"type": "compaction_trigger"}, {"type": "compaction_trigger"}]),
            "invalid_request_error",
        ),
        (
            json!([{"type": "compaction", "encrypted_content": "gAAAAABforeign"}]),
            "unsupported_feature",
        ),
    ] {
        ws.send(WsMessage::Text(
            json!({
                "type": "response.create",
                "model": "qwen-worker-phases",
                "input": bad_input
            })
            .to_string()
            .into(),
        ))
        .await
        .unwrap();
        let err = read_ws_json(&mut ws).await;
        assert_eq!(err["type"], "error", "{err}");
        assert_eq!(err["status"], 400, "{err}");
        assert_eq!(err["error"]["code"], expected_code, "{err}");
    }

    // 3. Compaction turn chained via connection-local previous_response_id.
    ws.send(WsMessage::Text(
        json!({
            "type": "response.create",
            "model": "qwen-worker-phases",
            "store": false,
            "previous_response_id": turn1_id,
            "instructions": "Be terse.",
            "input": [{"type": "compaction_trigger"}]
        })
        .to_string()
        .into(),
    ))
    .await
    .unwrap();
    let mut compact_events = Vec::new();
    loop {
        let ev = read_ws_json(&mut ws).await;
        let done = ev["type"] == "response.completed";
        compact_events.push(ev);
        if done {
            break;
        }
    }
    let types: Vec<&str> = compact_events
        .iter()
        .map(|ev| ev["type"].as_str().unwrap())
        .collect();
    assert_eq!(
        types,
        vec![
            "response.created",
            "response.in_progress",
            "response.output_item.added",
            "response.output_item.done",
            "response.completed",
        ]
    );
    let compact_resp = &compact_events.last().unwrap()["response"];
    let compact_id = compact_resp["id"].as_str().unwrap().to_owned();
    let compact_item = compact_resp["output"][0].clone();
    assert_eq!(compact_item["type"], "compaction");
    assert_eq!(compact_resp["usage"]["input_tokens_details"]["cached_tokens"], 80);

    // 4. Continue over WebSocket via connection-local previous_response_id -> uses compacted history.
    ws.send(WsMessage::Text(
        json!({
            "type": "response.create",
            "model": "qwen-worker-phases",
            "store": false,
            "previous_response_id": compact_id,
            "instructions": "Be terse.",
            "input": "Apply the fix."
        })
        .to_string()
        .into(),
    ))
    .await
    .unwrap();
    loop {
        let ev = read_ws_json(&mut ws).await;
        if ev["type"] == "response.completed" {
            break;
        }
    }

    // 5. Stateless WebSocket replay of the compaction item produces identical prompt tokens.
    ws.send(WsMessage::Text(
        json!({
            "type": "response.create",
            "model": "qwen-worker-phases",
            "store": false,
            "instructions": "Be terse.",
            "input": [
                compact_item,
                {"type": "message", "role": "user", "content": "Apply the fix."}
            ]
        })
        .to_string()
        .into(),
    ))
    .await
    .unwrap();
    loop {
        let ev = read_ws_json(&mut ws).await;
        if ev["type"] == "response.completed" {
            break;
        }
    }

    worker.join().unwrap();
    let prompts = captured_prompts.lock().unwrap();
    assert_eq!(prompts.len(), 4);
    assert_eq!(
        prompts[2], prompts[3],
        "WebSocket connection-local compaction continuation must match stateless compaction replay"
    );

    drop(ws);
    let _ = state.shutdown_tx.send(true);
    server_task.abort();
}

#[tokio::test]
async fn responses_compaction_real_prefix_cache_reuses_cached_tokens_over_http_sse_and_websocket() {
    use std::collections::VecDeque;

    struct ScriptedPrefixExecutor {
        manifest: crate::execution::ExecutionManifest,
        next_fence: u64,
        pending: VecDeque<FrameCompletion>,
        slots: Vec<(i64, i64, i64, i64)>,
        scripted_replies: VecDeque<Vec<u32>>,
        slot_tokens: Vec<VecDeque<u32>>,
        eos: u32,
    }

    impl RuntimeExecutor for ScriptedPrefixExecutor {
        fn manifest(&self) -> &crate::execution::ExecutionManifest {
            &self.manifest
        }
        fn can_submit_step(&self, _: usize, _: bool, _: bool) -> bool {
            self.pending.is_empty()
        }
        fn next_fence(&self) -> crate::Result<Fence> {
            Ok(Fence(self.next_fence + 1))
        }
        fn submit_step(
            &mut self,
            graph_index: usize,
            uploads: &[crate::execution::Upload<'_>],
            _: bool,
            _: bool,
        ) -> crate::Result<Option<Fence>> {
            self.next_fence += 1;
            let fence = Fence(self.next_fence);
            let kind = self.manifest.graphs[graph_index].kind;
            let read_i32 = |name: &str| -> Vec<i32> {
                uploads
                    .iter()
                    .find(|u| u.buffer == name)
                    .map(|u| {
                        u.bytes
                            .chunks_exact(4)
                            .map(|c| i32::from_le_bytes(c.try_into().unwrap()))
                            .collect()
                    })
                    .unwrap_or_default()
            };
            let read_i64 = |name: &str| -> Vec<i64> {
                uploads
                    .iter()
                    .find(|u| u.buffer == name)
                    .map(|u| {
                        u.bytes
                            .chunks_exact(8)
                            .map(|c| i64::from_le_bytes(c.try_into().unwrap()))
                            .collect()
                    })
                    .unwrap_or_default()
            };

            let mut records = vec![CompletionRecord::default(); self.slots.len()];
            match kind {
                GraphKind::Init | GraphKind::Restore => {
                    let slots = read_i32("admission_slots");
                    let gens = read_i64("admission_generations");
                    let budgets = read_i64("admission_max_new_tokens");
                    let consumed_vals = read_i64("state_expected_consumed");
                    let count = read_i32("admission_count").first().copied().unwrap_or(1) as usize;
                    for row in 0..count.min(slots.len()) {
                        let slot = slots[row] as usize;
                        let generation = gens[row];
                        let budget = budgets[row];
                        let consumed = if kind == GraphKind::Restore {
                            consumed_vals.get(row).copied().unwrap_or(0)
                        } else {
                            0
                        };
                        self.slots[slot] = (generation, consumed, 0, budget);
                        self.slot_tokens[slot] = self
                            .scripted_replies
                            .pop_front()
                            .unwrap_or_else(|| vec![self.eos])
                            .into();
                        records[slot] = CompletionRecord {
                            generation,
                            submission_sequence: fence.0 as i64,
                            consumed_tokens: consumed,
                            generated_tokens: 0,
                            token_id: -1,
                            status: if budget > 0 { 1 } else { 2 },
                            error_code: 0,
                            reserved: 0,
                            vector: None,
                        };
                    }
                }
                GraphKind::Prefill | GraphKind::TerminalPrefill | GraphKind::Resume | GraphKind::Decode => {
                    let slots = read_i32("row_slot_ids");
                    let gens = read_i64("row_generations");
                    let lengths = read_i32("query_lengths");
                    let samples = read_i32("sample_enabled");
                    let live = read_i32("live_rows").first().copied().unwrap_or(1) as usize;
                    for row in 0..live.min(slots.len()) {
                        let slot = slots[row] as usize;
                        let (_, ref mut consumed, ref mut generated, budget) = self.slots[slot];
                        if kind.is_prefill() {
                            *consumed += i64::from(lengths[row]);
                        } else if kind == GraphKind::Decode {
                            *consumed += 1;
                        }
                        let should_sample = budget > 0
                            && *generated < budget
                            && (!kind.is_prefill() || samples.get(row).copied().unwrap_or(0) != 0);
                        let (token_id, status) = if should_sample {
                            *generated += 1;
                            let next = self.slot_tokens[slot].pop_front().unwrap_or(self.eos);
                            let done = next == self.eos || *generated >= budget;
                            (i64::from(next), if done { 2 } else { 1 })
                        } else {
                            (-1, if budget > 0 { 1 } else { 2 })
                        };
                        records[slot] = CompletionRecord {
                            generation: gens[row],
                            submission_sequence: fence.0 as i64,
                            consumed_tokens: *consumed,
                            generated_tokens: *generated,
                            token_id,
                            status,
                            error_code: 0,
                            reserved: 0,
                            vector: None,
                        };
                    }
                }
                GraphKind::Snapshot => {
                    let slots = read_i32("row_slot_ids");
                    let gens = read_i64("row_generations");
                    let slot = slots[0] as usize;
                    let (_, consumed, generated, budget) = self.slots[slot];
                    records[slot] = CompletionRecord {
                        generation: gens[0],
                        submission_sequence: fence.0 as i64,
                        consumed_tokens: consumed,
                        generated_tokens: generated,
                        token_id: -1,
                        status: if budget > 0 && generated < budget { 1 } else { 2 },
                        error_code: 0,
                        reserved: 0,
                        vector: None,
                    };
                }
                _ => {}
            }
            self.pending.push_back(FrameCompletion {
                fence,
                graph_index,
                records: records.into(),
                logprobs: None,
                prompt_logprobs: None,
                proposal_confidence: None,
                speculative_survival: None,
                outputs: Vec::new(),
                video_outputs: Vec::new(),
                timing: Default::default(),
            });
            Ok(Some(fence))
        }
        fn poll(&mut self) -> crate::Result<Option<FrameCompletion>> {
            Ok(self.pending.pop_front())
        }
        fn park(&self) -> bool {
            false
        }
        fn outstanding(&self) -> usize {
            self.pending.len()
        }
        fn has_copy_gate(&self) -> bool {
            false
        }
        fn set_offload_background_urgent(&self, _: bool) {}
        fn close(&mut self) -> Shutdown {
            Shutdown {
                drained: true,
                error: None,
            }
        }
    }

    let mut fixture = responses_tool_fixture();
    let vocabulary = fixture.frontend.tokenizer().get_vocab_size(true);
    fixture.config.contract.vocabulary = vocabulary;
    fixture.config.contract.input_vocabulary = vocabulary;
    fixture.config.sampling_defaults.top_k = -1;
    fixture.config.prepared_sequence_tokens = 4096;
    fixture.config.limits.max_sequence_tokens = 4096;
    fixture.config.limits.prefill_chunk_size = 512;
    fixture.config.limits.pages = 256;
    fixture.config.limits.snapshots = 32;
    fixture.config.max_new_tokens = 128;

    let eos = fixture.config.eos_token_ids[0];
    let frontend = Arc::new(fixture.frontend);
    let encode_reply = |text: &str| {
        let mut tokens = frontend.encode(text, false).unwrap();
        tokens.push(eos);
        tokens
    };
    let scripted = VecDeque::from([
        // HTTP Turn 1 reply
        encode_reply("Inspected calculator.py and located the off-by-one bug."),
        // HTTP SSE Compaction Turn 2 summary
        encode_reply("Summary: fix off-by-one in calculator.py add()."),
        // HTTP SSE Post-compaction replay Turn 3
        encode_reply("Applied fix and verified unittest."),
        // WS Turn 1 reply
        encode_reply("Inspected websocket session context."),
        // WS Compaction Turn 2 summary
        encode_reply("WS Summary: continue calculator.py cleanup."),
        // WS Post-compaction Turn 3 reply
        encode_reply("Completed websocket task."),
    ]);

    if let Some(tools) = fixture.config.contract.frontend.tools.as_mut() {
        tools.open.clear();
        tools.close.clear();
        tools.tag_separator.clear();
    }
    fixture
        .config
        .contract
        .graphs
        .retain(|g| g.kind != crate::model::contract::GraphOperation::Speculative);
    let mut manifest = crate::model::testing::manifest(&fixture.config);
    for (idx, graph) in manifest.graphs.iter_mut().enumerate() {
        graph.handle = idx + 1;
    }
    let slots_count = fixture.config.limits.request_capacity();
    let model = Arc::new(
        ModelRuntime::start_with_executor(
            manifest.clone(),
            fixture.config.clone(),
            8,
            64,
            frontend.clone(),
            crate::scheduler::PolicyConfig::default(),
            crate::scheduler::DiffusionPolicyConfig::default(),
            move |manifest| {
                Ok(ScriptedPrefixExecutor {
                    manifest,
                    next_fence: 0,
                    pending: VecDeque::new(),
                    slots: vec![(0, 0, 0, 0); slots_count],
                    scripted_replies: scripted,
                    slot_tokens: vec![VecDeque::new(); slots_count],
                    eos,
                })
            },
        )
        .unwrap(),
    );
    let grammar = Arc::new(
        crate::grammar::GrammarCompiler::new(
            frontend.tokenizer(),
            vocabulary,
            &fixture.config.eos_token_ids,
            &[],
        )
        .unwrap(),
    );
    let capabilities = Arc::new(
        crate::model::CoreCapabilities::from_contract(&fixture.config.contract, &manifest).unwrap(),
    );
    let (shutdown_tx, _) = tokio::sync::watch::channel(false);
    let state = Arc::new(crate::server::HttpState {
        first_response: Arc::new(crate::server::latency::FirstResponseSamples::default()),
        log_to_stderr: false,
        runtime: crate::server::ServingRuntime::Text {
            model: model.clone(),
            grammar: Some(grammar),
        },
        capabilities,
        frontend: frontend.clone(),
        images: None,
        frontend_slots: Arc::new(tokio::sync::Semaphore::new(2)),
        ingress_slots: Arc::new(tokio::sync::Semaphore::new(4)),
        websockets: Arc::new(crate::server::websocket::WebSocketLimits::default()),
        max_body_bytes: 1024 * 1024,
        frontend_capacity: 2,
        ingress_capacity: 4,
        run: 1,
        ids: std::sync::atomic::AtomicU64::new(1),
        api_key: None,
        allowed_origins: Vec::new(),
        videos: None,
        voice_store: None,
        responses: Arc::new(crate::server::responses::ResponseStore::default()),
        continuations: Arc::new(crate::server::continuations::ContinuationStore::default()),
        request_priority: false,
        served_names: Vec::new(),
        thinking_token_budget: None,
        context_hint: String::new(),
        capacity_hint: String::new(),
        response_model: fixture.config.model_id.clone(),
        started: std::time::Instant::now(),
        generated: Mutex::new(VecDeque::new()),
        accepting: Mutex::new(true),
        sleep_paused_admission: AtomicBool::new(false),
        sleep_draining: AtomicBool::new(false),
        sleep_on_idle: None,
        sleep_on_idle_level: crate::execution::IdleSleepLevel::Auto,
        wake_on_request: false,
        last_activity_ms: std::sync::atomic::AtomicU64::new(0),
        shutdown_tx,
        admin_lock: Arc::new(tokio::sync::Mutex::new(())),
        in_flight_wake: Mutex::new(None),
        chat_prefixes: Mutex::new(crate::server::http::ChatPrefixCache::default()),
        prefill_pool: std::sync::OnceLock::new(),
    });

    let app = router(state.clone(), &[], state.max_body_bytes);
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let server_task = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });

    let long_instructions = "You are a careful software engineering assistant working on a repository. Follow all project conventions and verify tests.";
    let long_user_prompt = "Inspect calculator.py and test_calculator.py across the workspace, check all edge cases, and prepare a clean fix for addition.";
    let tools = json!([{
        "type": "function",
        "name": "read_file",
        "description": "Read a file from disk.",
        "parameters": {
            "type": "object",
            "properties": {"path": {"type": "string"}},
            "required": ["path"]
        }
    }]);

    // 1. HTTP SSE Turn 1 warms the real KV prefix cache.
    let (st, sse1_raw) = send_http_raw(
        addr,
        "POST",
        "/v1/responses",
        Some(json!({
            "model": "qwen-worker-phases",
            "stream": true,
            "store": false,
            "instructions": long_instructions,
            "tools": tools,
            "parallel_tool_calls": true,
            "reasoning": {"effort": "high"},
            "input": [{"type": "message", "role": "user", "content": long_user_prompt}]
        })),
        None,
    )
    .await;
    assert_eq!(st, StatusCode::OK, "{sse1_raw}");
    let sse1_events = parse_sse_data(&sse1_raw);
    let sse1_resp = &sse1_events.last().unwrap()["response"];
    let sse1_output = sse1_resp["output"].as_array().unwrap().clone();
    let sse1_input_tokens = sse1_resp["usage"]["input_tokens"].as_u64().unwrap();
    assert!(sse1_input_tokens > 32, "expected multi-page prompt, got {sse1_input_tokens}");

    // 2. HTTP SSE Compaction Turn 2 hits the real KV prefix cache with cached_tokens > 0.
    let mut sse_compact_input = vec![json!({
        "type": "message",
        "role": "user",
        "content": long_user_prompt
    })];
    sse_compact_input.extend(sse1_output);
    sse_compact_input.push(json!({"type": "compaction_trigger"}));
    let (st, sse2_raw) = send_http_raw(
        addr,
        "POST",
        "/v1/responses",
        Some(json!({
            "model": "qwen-worker-phases",
            "stream": true,
            "store": false,
            "instructions": long_instructions,
            "tools": tools,
            "parallel_tool_calls": true,
            "reasoning": {"effort": "high"},
            "input": sse_compact_input
        })),
        None,
    )
    .await;
    assert_eq!(st, StatusCode::OK, "{sse2_raw}");
    let sse2_events = parse_sse_data(&sse2_raw);
    let sse2_resp = &sse2_events.last().unwrap()["response"];
    assert_eq!(sse2_resp["status"], "completed");
    assert_eq!(sse2_resp["output"].as_array().unwrap().len(), 1);
    let http_compaction_item = sse2_resp["output"][0].clone();
    assert_eq!(http_compaction_item["type"], "compaction");
    let http_cached = sse2_resp["usage"]["input_tokens_details"]["cached_tokens"]
        .as_u64()
        .unwrap();
    assert!(
        http_cached > 0,
        "HTTP SSE compaction must reuse real KV prefix cache (got cached_tokens={http_cached}, usage={})",
        sse2_resp["usage"]
    );

    // 3. HTTP SSE post-compaction replay continues the task cleanly.
    let (st, sse3_raw) = send_http_raw(
        addr,
        "POST",
        "/v1/responses",
        Some(json!({
            "model": "qwen-worker-phases",
            "stream": true,
            "store": false,
            "instructions": long_instructions,
            "tools": tools,
            "parallel_tool_calls": true,
            "reasoning": {"effort": "high"},
            "input": [
                http_compaction_item,
                {"type": "message", "role": "user", "content": "Apply fix."}
            ]
        })),
        None,
    )
    .await;
    assert_eq!(st, StatusCode::OK, "{sse3_raw}");
    let sse3_events = parse_sse_data(&sse3_raw);
    assert_eq!(sse3_events.last().unwrap()["type"], "response.completed");

    // 4. WebSocket Turn 1 -> WebSocket Compaction Turn 2 hits the real KV prefix cache -> Turn 3 continues.
    let (mut ws, _) = connect_async(format!("ws://{addr}/v1/responses"))
        .await
        .unwrap();
    let ws_user_prompt = "WebSocket session task: analyze calculator.py, document edge cases, and keep all tests untouched while fixing addition.";
    ws.send(WsMessage::Text(
        json!({
            "type": "response.create",
            "model": "qwen-worker-phases",
            "store": false,
            "instructions": long_instructions,
            "tools": tools,
            "parallel_tool_calls": true,
            "reasoning": {"effort": "high"},
            "input": ws_user_prompt
        })
        .to_string()
        .into(),
    ))
    .await
    .unwrap();
    let ws_turn1_id = loop {
        let ev = read_ws_json(&mut ws).await;
        if ev["type"] == "response.completed" {
            break ev["response"]["id"].as_str().unwrap().to_owned();
        }
    };

    ws.send(WsMessage::Text(
        json!({
            "type": "response.create",
            "model": "qwen-worker-phases",
            "store": false,
            "previous_response_id": ws_turn1_id,
            "instructions": long_instructions,
            "tools": tools,
            "parallel_tool_calls": true,
            "reasoning": {"effort": "high"},
            "input": [{"type": "compaction_trigger"}]
        })
        .to_string()
        .into(),
    ))
    .await
    .unwrap();
    let ws_compact_resp = loop {
        let ev = read_ws_json(&mut ws).await;
        if ev["type"] == "response.completed" {
            break ev["response"].clone();
        }
    };
    assert_eq!(ws_compact_resp["output"].as_array().unwrap().len(), 1);
    assert_eq!(ws_compact_resp["output"][0]["type"], "compaction");
    let ws_cached = ws_compact_resp["usage"]["input_tokens_details"]["cached_tokens"]
        .as_u64()
        .unwrap();
    assert!(
        ws_cached > 0,
        "WebSocket compaction must reuse real KV prefix cache (got cached_tokens={ws_cached}, usage={})",
        ws_compact_resp["usage"]
    );
    let ws_compact_id = ws_compact_resp["id"].as_str().unwrap().to_owned();

    ws.send(WsMessage::Text(
        json!({
            "type": "response.create",
            "model": "qwen-worker-phases",
            "store": false,
            "previous_response_id": ws_compact_id,
            "instructions": long_instructions,
            "tools": tools,
            "parallel_tool_calls": true,
            "reasoning": {"effort": "high"},
            "input": "Finish up."
        })
        .to_string()
        .into(),
    ))
    .await
    .unwrap();
    let ws_final = loop {
        let ev = read_ws_json(&mut ws).await;
        if ev["type"] == "response.completed" {
            break ev["response"].clone();
        }
    };
    assert_eq!(ws_final["status"], "completed");

    drop(ws);
    let _ = state.shutdown_tx.send(true);
    server_task.abort();
    assert!(model.close().drained);
}

#[tokio::test]
async fn responses_compaction_text_format_reasoning_only_and_unclosed_stray_tool_calls() {
    let (sender, receiver) = mpsc::sync_channel::<WorkerMessage>(8);
    let state = ws_test_state(sender, None);
    let frontend = state.frontend.clone();
    let app = router(state.clone(), &[], state.max_body_bytes);
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let server_task = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });

    let worker_frontend = frontend.clone();
    let worker = thread::spawn(move || {
        let replies: &[&str] = &[
            // 0: Reasoning-only under text.format must fail compaction rather than seal <think>.
            "<think>Only private reasoning with no summary.</think>",
            // 1: Summary followed by an unclosed stray tool call at EOS must succeed with only the summary.
            "<think>Private note.</think>Summary: fix add() in calculator.py.<tool_call><function=lookup>",
        ];
        for &reply in replies {
            let Ok(message) = receiver.recv() else { break };
            let incoming = message.into_text().remove(0);
            let tokens = worker_frontend.encode(reply, false).unwrap();
            let prompt_tokens = incoming.prompt.tokens.len();
            if let Some(admission) = incoming.admission.lock().unwrap().take() {
                let _ = admission.send(Ok(()));
            }
            for &tok in &tokens {
                let _ = incoming.events.blocking_send(GenerationEvent::Token(tok));
            }
            let _ = incoming.events.blocking_send(GenerationEvent::Finished {
                prompt_tokens,
                generated_tokens: tokens.len() as u32,
                reused_prompt_tokens: 0,
                reason: "stop",
                termination: crate::output::Termination::Eos,
                stop_sequence: None,
            });
        }
    });

    let tools = json!([{
        "type": "function",
        "name": "lookup",
        "description": "Look up file content.",
        "parameters": {
            "type": "object",
            "properties": {"path": {"type": "string"}}
        }
    }]);
    let text_ctrl = json!({
        "format": {
            "type": "json_schema",
            "name": "status_reply",
            "schema": {
                "type": "object",
                "additionalProperties": false,
                "required": ["ok"],
                "properties": {"ok": {"type": "boolean"}}
            }
        }
    });

    // 1. Reasoning-only output under text.format: json_schema must fail compaction.
    let (st, failed) = send_http(
        addr,
        "POST",
        "/v1/responses",
        Some(json!({
            "model": "qwen-worker-phases",
            "store": false,
            "tools": tools,
            "text": text_ctrl,
            "input": [
                {"type": "message", "role": "user", "content": "Inspect calculator.py."},
                {"type": "compaction_trigger"}
            ]
        })),
        None,
    )
    .await;
    assert_eq!(st, StatusCode::INTERNAL_SERVER_ERROR, "{failed}");

    // 2. Valid summary followed by an unclosed stray tool call at EOS must seal only the summary.
    let (st, ok_resp) = send_http(
        addr,
        "POST",
        "/v1/responses",
        Some(json!({
            "model": "qwen-worker-phases",
            "store": false,
            "tools": tools,
            "text": text_ctrl,
            "input": [
                {"type": "message", "role": "user", "content": "Inspect calculator.py."},
                {"type": "compaction_trigger"}
            ]
        })),
        None,
    )
    .await;
    assert_eq!(st, StatusCode::OK, "{ok_resp}");
    assert_eq!(ok_resp["status"], "completed");
    let encrypted = ok_resp["output"][0]["encrypted_content"].as_str().unwrap();
    assert_eq!(
        state.responses.compaction().open(encrypted).unwrap(),
        "Summary: fix add() in calculator.py."
    );

    worker.join().unwrap();
    let _ = state.shutdown_tx.send(true);
    server_task.abort();
}

#[tokio::test]
async fn responses_compaction_truncated_empty_summary_retains_pre_compaction_state() {
    let (sender, receiver) = mpsc::sync_channel::<WorkerMessage>(8);
    let state = ws_test_state(sender, None);
    let frontend = state.frontend.clone();
    let app = router(state.clone(), &[], state.max_body_bytes);
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let server_task = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });

    let captured = Arc::new(Mutex::new(Vec::<Vec<u32>>::new()));
    let worker_captured = captured.clone();
    let worker_frontend = frontend.clone();
    let worker = thread::spawn(move || {
        let replies: &[(&str, crate::output::Termination)] = &[
            // 0: HTTP Turn 1 (store: true)
            ("Initial analysis.", crate::output::Termination::Eos),
            // 1: HTTP store: true compaction truncated during reasoning (OutputLimit)
            ("<think>still thinking when cut off", crate::output::Termination::OutputLimit),
            // 2: HTTP follow-up chained from incomplete compaction ID
            ("Continued from pre-compaction history.", crate::output::Termination::Eos),
            // 3: HTTP baseline chained directly from Turn 1 ID
            ("Continued from pre-compaction history.", crate::output::Termination::Eos),
            // 4: WS Turn 1 (store: false)
            ("WS initial analysis.", crate::output::Termination::Eos),
            // 5: WS store: false compaction truncated during reasoning (OutputLimit)
            ("<think>ws cut off", crate::output::Termination::OutputLimit),
            // 6: WS follow-up chained from incomplete store: false compaction ID
            ("WS continued.", crate::output::Termination::Eos),
            // 7: WS store: true compaction truncated during reasoning (OutputLimit)
            ("<think>ws stored cut off", crate::output::Termination::OutputLimit),
        ];
        for &(reply, term) in replies {
            let Ok(message) = receiver.recv() else { break };
            let incoming = message.into_text().remove(0);
            worker_captured
                .lock()
                .unwrap()
                .push(incoming.prompt.tokens.clone());
            let tokens = worker_frontend.encode(reply, false).unwrap();
            let prompt_tokens = incoming.prompt.tokens.len();
            if let Some(admission) = incoming.admission.lock().unwrap().take() {
                let _ = admission.send(Ok(()));
            }
            for &tok in &tokens {
                let _ = incoming.events.blocking_send(GenerationEvent::Token(tok));
            }
            let _ = incoming.events.blocking_send(GenerationEvent::Finished {
                prompt_tokens,
                generated_tokens: tokens.len() as u32,
                reused_prompt_tokens: 0,
                reason: if term == crate::output::Termination::OutputLimit {
                    "length"
                } else {
                    "stop"
                },
                termination: term,
                stop_sequence: None,
            });
        }
    });

    // 1. HTTP Turn 1 (store: true).
    let (st, turn1) = send_http(
        addr,
        "POST",
        "/v1/responses",
        Some(json!({
            "model": "qwen-worker-phases",
            "store": true,
            "instructions": "Be terse.",
            "input": "Inspect calculator.py."
        })),
        None,
    )
    .await;
    assert_eq!(st, StatusCode::OK, "{turn1}");
    let turn1_id = turn1["id"].as_str().unwrap().to_owned();

    // 2. HTTP store: true compaction truncated before emitting summary text.
    let (st, trunc_http) = send_http(
        addr,
        "POST",
        "/v1/responses",
        Some(json!({
            "model": "qwen-worker-phases",
            "store": true,
            "previous_response_id": turn1_id,
            "instructions": "Be terse.",
            "max_output_tokens": 16,
            "input": [{"type": "compaction_trigger"}]
        })),
        None,
    )
    .await;
    assert_eq!(st, StatusCode::OK, "{trunc_http}");
    assert_eq!(trunc_http["status"], "incomplete");
    assert_eq!(trunc_http["incomplete_details"]["reason"], "max_output_tokens");
    assert_eq!(trunc_http["output"], json!([]));
    assert_eq!(trunc_http["store"], true);
    let trunc_http_id = trunc_http["id"].as_str().unwrap().to_owned();

    // GET /v1/responses/{id} must succeed for the stored incomplete compaction response.
    let (st, fetched) = send_http(
        addr,
        "GET",
        &format!("/v1/responses/{trunc_http_id}"),
        None,
        None,
    )
    .await;
    assert_eq!(st, StatusCode::OK, "{fetched}");
    assert_eq!(fetched["id"], trunc_http_id);
    assert_eq!(fetched["status"], "incomplete");
    assert_eq!(fetched["output"], json!([]));

    // Chaining from the incomplete compaction ID must preserve pre-compaction history
    // identically to chaining directly from Turn 1 (without the ephemeral summarization prompt).
    let (st, chained_from_trunc) = send_http(
        addr,
        "POST",
        "/v1/responses",
        Some(json!({
            "model": "qwen-worker-phases",
            "store": false,
            "previous_response_id": trunc_http_id,
            "instructions": "Be terse.",
            "input": "Follow up."
        })),
        None,
    )
    .await;
    assert_eq!(st, StatusCode::OK, "{chained_from_trunc}");

    let (st, chained_from_turn1) = send_http(
        addr,
        "POST",
        "/v1/responses",
        Some(json!({
            "model": "qwen-worker-phases",
            "store": false,
            "previous_response_id": turn1_id,
            "instructions": "Be terse.",
            "input": "Follow up."
        })),
        None,
    )
    .await;
    assert_eq!(st, StatusCode::OK, "{chained_from_turn1}");

    let (st, deleted) = send_http(
        addr,
        "DELETE",
        &format!("/v1/responses/{trunc_http_id}"),
        None,
        None,
    )
    .await;
    assert_eq!(st, StatusCode::OK, "{deleted}");
    assert_eq!(deleted["deleted"], true);

    // 3. WebSocket store: false truncated empty-summary compaction updates local_cache.
    let (mut ws, _) = connect_async(format!("ws://{addr}/v1/responses"))
        .await
        .unwrap();
    ws.send(WsMessage::Text(
        json!({
            "type": "response.create",
            "model": "qwen-worker-phases",
            "store": false,
            "instructions": "Be terse.",
            "input": "WS task."
        })
        .to_string()
        .into(),
    ))
    .await
    .unwrap();
    let ws_turn1_id = loop {
        let ev = read_ws_json(&mut ws).await;
        if ev["type"] == "response.completed" {
            break ev["response"]["id"].as_str().unwrap().to_owned();
        }
    };

    ws.send(WsMessage::Text(
        json!({
            "type": "response.create",
            "model": "qwen-worker-phases",
            "store": false,
            "previous_response_id": ws_turn1_id,
            "instructions": "Be terse.",
            "max_output_tokens": 16,
            "input": [{"type": "compaction_trigger"}]
        })
        .to_string()
        .into(),
    ))
    .await
    .unwrap();
    let ws_trunc_id = loop {
        let ev = read_ws_json(&mut ws).await;
        if ev["type"] == "response.incomplete" {
            assert_eq!(ev["response"]["output"], json!([]));
            break ev["response"]["id"].as_str().unwrap().to_owned();
        }
    };

    // Chaining to ws_trunc_id must succeed via updated local_cache.
    ws.send(WsMessage::Text(
        json!({
            "type": "response.create",
            "model": "qwen-worker-phases",
            "store": false,
            "previous_response_id": ws_trunc_id,
            "instructions": "Be terse.",
            "input": "Continue WS task."
        })
        .to_string()
        .into(),
    ))
    .await
    .unwrap();
    let ws_after_id = loop {
        let ev = read_ws_json(&mut ws).await;
        if ev["type"] == "response.completed" {
            break ev["response"]["id"].as_str().unwrap().to_owned();
        }
    };

    // 4. WebSocket store: true truncated empty-summary compaction inserts into ResponseStore
    //    and clears local_cache so the prior store: false ID is no longer locally addressable.
    ws.send(WsMessage::Text(
        json!({
            "type": "response.create",
            "model": "qwen-worker-phases",
            "store": true,
            "previous_response_id": ws_after_id,
            "instructions": "Be terse.",
            "max_output_tokens": 16,
            "input": [{"type": "compaction_trigger"}]
        })
        .to_string()
        .into(),
    ))
    .await
    .unwrap();
    let ws_stored_trunc_id = loop {
        let ev = read_ws_json(&mut ws).await;
        if ev["type"] == "response.incomplete" {
            assert_eq!(ev["response"]["store"], true);
            break ev["response"]["id"].as_str().unwrap().to_owned();
        }
    };

    let (st, ws_fetched) = send_http(
        addr,
        "GET",
        &format!("/v1/responses/{ws_stored_trunc_id}"),
        None,
        None,
    )
    .await;
    assert_eq!(st, StatusCode::OK, "{ws_fetched}");
    assert_eq!(ws_fetched["status"], "incomplete");

    // Prior store: false local_cache entry must have been cleared by the store: true turn.
    ws.send(WsMessage::Text(
        json!({
            "type": "response.create",
            "model": "qwen-worker-phases",
            "store": false,
            "previous_response_id": ws_after_id,
            "input": "Should fail because local_cache was cleared."
        })
        .to_string()
        .into(),
    ))
    .await
    .unwrap();
    let err = read_ws_json(&mut ws).await;
    assert_eq!(err["type"], "error", "{err}");
    assert_eq!(err["status"], 400, "{err}");
    assert_eq!(err["error"]["code"], "previous_response_not_found", "{err}");

    worker.join().unwrap();
    let prompts = captured.lock().unwrap();
    assert_eq!(prompts.len(), 8);
    assert_eq!(
        prompts[2], prompts[3],
        "chaining from incomplete empty-summary compaction must match pre-compaction history"
    );

    drop(ws);
    let _ = state.shutdown_tx.send(true);
    server_task.abort();
}

#[tokio::test]
async fn responses_compaction_enforces_effective_template_defaults_for_generation_turn() {
    // 1. template_defaults setting add_generation_prompt: false blocks compaction unless
    //    the request explicitly overrides add_generation_prompt: true.
    let (sender, receiver) = mpsc::sync_channel::<WorkerMessage>(4);
    let mut defaults = serde_json::Map::new();
    defaults.insert("add_generation_prompt".into(), Value::Bool(false));
    let state = http_state_for(
        responses_tool_fixture_with_defaults(defaults),
        sender,
        None,
        &[],
    );
    let frontend = state.frontend.clone();
    let app = router(state.clone(), &[], state.max_body_bytes);
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let server_task = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });

    let worker = thread::spawn(move || {
        if let Ok(message) = receiver.recv() {
            let incoming = message.into_text().remove(0);
            let tokens = frontend.encode("Summary with explicit override.", false).unwrap();
            let prompt_tokens = incoming.prompt.tokens.len();
            if let Some(admission) = incoming.admission.lock().unwrap().take() {
                let _ = admission.send(Ok(()));
            }
            for &tok in &tokens {
                let _ = incoming.events.blocking_send(GenerationEvent::Token(tok));
            }
            let _ = incoming.events.blocking_send(GenerationEvent::Finished {
                prompt_tokens,
                generated_tokens: tokens.len() as u32,
                reused_prompt_tokens: 0,
                reason: "stop",
                termination: crate::output::Termination::Eos,
                stop_sequence: None,
            });
        }
    });

    let (st, err) = send_http(
        addr,
        "POST",
        "/v1/responses",
        Some(json!({
            "model": "qwen-worker-phases",
            "input": [
                {"type": "message", "role": "user", "content": "hi"},
                {"type": "compaction_trigger"}
            ]
        })),
        None,
    )
    .await;
    assert_eq!(st, StatusCode::BAD_REQUEST, "{err}");
    assert_eq!(err["error"]["code"], "invalid_request_error", "{err}");

    let (st, ok_resp) = send_http(
        addr,
        "POST",
        "/v1/responses",
        Some(json!({
            "model": "qwen-worker-phases",
            "add_generation_prompt": true,
            "input": [
                {"type": "message", "role": "user", "content": "hi"},
                {"type": "compaction_trigger"}
            ]
        })),
        None,
    )
    .await;
    assert_eq!(st, StatusCode::OK, "{ok_resp}");
    assert_eq!(ok_resp["status"], "completed");

    worker.join().unwrap();
    let _ = state.shutdown_tx.send(true);
    server_task.abort();

    // 2. template_defaults setting continue_final_message: true also blocks compaction.
    let (sender2, _receiver2) = mpsc::sync_channel::<WorkerMessage>(2);
    let mut cont_defaults = serde_json::Map::new();
    cont_defaults.insert("add_generation_prompt".into(), Value::Bool(true));
    cont_defaults.insert("continue_final_message".into(), Value::Bool(true));
    let state2 = http_state_for(
        responses_tool_fixture_with_defaults(cont_defaults),
        sender2,
        None,
        &[],
    );
    let app2 = router(state2.clone(), &[], state2.max_body_bytes);
    let listener2 = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr2 = listener2.local_addr().unwrap();
    let server_task2 = tokio::spawn(async move {
        let _ = axum::serve(listener2, app2).await;
    });

    let (st, err2) = send_http(
        addr2,
        "POST",
        "/v1/responses",
        Some(json!({
            "model": "qwen-worker-phases",
            "input": [
                {"type": "message", "role": "user", "content": "hi"},
                {"type": "compaction_trigger"}
            ]
        })),
        None,
    )
    .await;
    assert_eq!(st, StatusCode::BAD_REQUEST, "{err2}");
    assert_eq!(err2["error"]["code"], "invalid_request_error", "{err2}");

    let _ = state2.shutdown_tx.send(true);
    server_task2.abort();
}

#[tokio::test]
async fn text_http_endpoints_route_and_validate_dynamic_adapters() {
    use crate::execution::{
        AdapterCohort, AdapterController, AdapterDescriptor, AdapterSpec, AdapterSwitchOutcome,
        ResolvedAdapter,
    };
    use std::collections::VecDeque;

    struct SingleTokenExecutor {
        manifest: crate::execution::ExecutionManifest,
        next_fence: u64,
        pending: VecDeque<FrameCompletion>,
        slots: Vec<(i64, i64, i64, i64)>,
        eos: u32,
    }

    impl RuntimeExecutor for SingleTokenExecutor {
        fn manifest(&self) -> &crate::execution::ExecutionManifest {
            &self.manifest
        }
        fn can_submit_step(&self, _: usize, _: bool, _: bool) -> bool {
            self.pending.is_empty()
        }
        fn next_fence(&self) -> crate::Result<Fence> {
            Ok(Fence(self.next_fence + 1))
        }
        fn submit_step(
            &mut self,
            graph_index: usize,
            uploads: &[crate::execution::Upload<'_>],
            _: bool,
            _: bool,
        ) -> crate::Result<Option<Fence>> {
            self.next_fence += 1;
            let fence = Fence(self.next_fence);
            let kind = self.manifest.graphs[graph_index].kind;
            let read_i32 = |name: &str| -> Vec<i32> {
                uploads
                    .iter()
                    .find(|u| u.buffer == name)
                    .map(|u| {
                        u.bytes
                            .chunks_exact(4)
                            .map(|c| i32::from_le_bytes(c.try_into().unwrap()))
                            .collect()
                    })
                    .unwrap_or_default()
            };
            let read_i64 = |name: &str| -> Vec<i64> {
                uploads
                    .iter()
                    .find(|u| u.buffer == name)
                    .map(|u| {
                        u.bytes
                            .chunks_exact(8)
                            .map(|c| i64::from_le_bytes(c.try_into().unwrap()))
                            .collect()
                    })
                    .unwrap_or_default()
            };
            let mut records = vec![CompletionRecord::default(); self.slots.len()];
            match kind {
                GraphKind::Init | GraphKind::Restore => {
                    let slots = read_i32("admission_slots");
                    let gens = read_i64("admission_generations");
                    let budgets = read_i64("admission_max_new_tokens");
                    let consumed_vals = read_i64("state_expected_consumed");
                    let count = read_i32("admission_count").first().copied().unwrap_or(1) as usize;
                    for row in 0..count.min(slots.len()) {
                        let slot = slots[row] as usize;
                        let generation = gens[row];
                        let budget = budgets[row];
                        let consumed = if kind == GraphKind::Restore {
                            consumed_vals.get(row).copied().unwrap_or(0)
                        } else {
                            0
                        };
                        self.slots[slot] = (generation, consumed, 0, budget);
                        records[slot] = CompletionRecord {
                            generation,
                            submission_sequence: fence.0 as i64,
                            consumed_tokens: consumed,
                            generated_tokens: 0,
                            token_id: -1,
                            status: if budget > 0 { 1 } else { 2 },
                            error_code: 0,
                            reserved: 0,
                            vector: None,
                        };
                    }
                }
                GraphKind::Prefill | GraphKind::TerminalPrefill | GraphKind::Resume | GraphKind::Decode => {
                    let slots = read_i32("row_slot_ids");
                    let gens = read_i64("row_generations");
                    let lengths = read_i32("query_lengths");
                    let samples = read_i32("sample_enabled");
                    let live = read_i32("live_rows").first().copied().unwrap_or(1) as usize;
                    for row in 0..live.min(slots.len()) {
                        let slot = slots[row] as usize;
                        let (_, ref mut consumed, ref mut generated, budget) = self.slots[slot];
                        if kind.is_prefill() {
                            *consumed += i64::from(lengths.get(row).copied().unwrap_or(1));
                        } else if kind == GraphKind::Decode {
                            *consumed += 1;
                        }
                        let should_sample = budget > 0
                            && *generated < budget
                            && (!kind.is_prefill() || samples.get(row).copied().unwrap_or(0) != 0);
                        let (token_id, status) = if should_sample {
                            *generated += 1;
                            (i64::from(self.eos), 2)
                        } else {
                            (-1, if budget > 0 { 1 } else { 2 })
                        };
                        records[slot] = CompletionRecord {
                            generation: gens[row],
                            submission_sequence: fence.0 as i64,
                            consumed_tokens: *consumed,
                            generated_tokens: *generated,
                            token_id,
                            status,
                            error_code: 0,
                            reserved: 0,
                            vector: None,
                        };
                    }
                }
                GraphKind::Snapshot => {
                    let slots = read_i32("row_slot_ids");
                    let gens = read_i64("row_generations");
                    let slot = slots[0] as usize;
                    let (_, consumed, generated, budget) = self.slots[slot];
                    records[slot] = CompletionRecord {
                        generation: gens[0],
                        submission_sequence: fence.0 as i64,
                        consumed_tokens: consumed,
                        generated_tokens: generated,
                        token_id: -1,
                        status: if budget > 0 && generated < budget { 1 } else { 2 },
                        error_code: 0,
                        reserved: 0,
                        vector: None,
                    };
                }
                _ => {}
            }
            self.pending.push_back(FrameCompletion {
                fence,
                graph_index,
                records: records.into(),
                logprobs: None,
                prompt_logprobs: None,
                proposal_confidence: None,
                speculative_survival: None,
                outputs: Vec::new(),
                video_outputs: Vec::new(),
                timing: Default::default(),
            });
            Ok(Some(fence))
        }
        fn poll(&mut self) -> crate::Result<Option<FrameCompletion>> {
            Ok(self.pending.pop_front())
        }
        fn park(&self) -> bool {
            false
        }
        fn outstanding(&self) -> usize {
            self.pending.len()
        }
        fn has_copy_gate(&self) -> bool {
            false
        }
        fn set_offload_background_urgent(&self, _: bool) {}
        fn close(&mut self) -> Shutdown {
            Shutdown {
                drained: true,
                error: None,
            }
        }
    }

    struct FakeTextAdapterController {
        active: Mutex<AdapterCohort>,
        switches: Mutex<Vec<AdapterCohort>>,
    }

    impl AdapterController for FakeTextAdapterController {
        fn list_adapters(&self) -> crate::Result<Vec<AdapterDescriptor>> {
            let active = self.active.lock().unwrap().clone();
            let active_scale = active
                .entries()
                .iter()
                .find(|a| a.id == "sql-lora")
                .map(|a| a.scale);
            Ok(vec![AdapterDescriptor {
                id: "sql-lora".into(),
                adapter_name: "sql-lora".into(),
                core_id: "55".repeat(32),
                base_model_identity: "org/test-llm".into(),
                default_scale: 0.9,
                phases: vec!["patch_accumulate".into()],
                touched_bytes: 1024,
                weight_bytes: 256,
                loaded: true,
                active: active_scale.is_some(),
                active_scale,
            }])
        }

        fn active_cohort(&self) -> AdapterCohort {
            self.active.lock().unwrap().clone()
        }

        fn resolve_cohort(&self, specs: &[AdapterSpec]) -> crate::Result<AdapterCohort> {
            let mut entries = Vec::with_capacity(specs.len());
            for spec in specs {
                if spec.id != "sql-lora" {
                    return Err(crate::Error::admission(
                        crate::AdmissionError::Invalid,
                        format!("adapter '{}' not found", spec.id),
                    ));
                }
                entries.push(ResolvedAdapter {
                    id: "sql-lora".into(),
                    adapter_name: "sql-lora".into(),
                    core_id: [0x55; 32],
                    scale: spec.scale.unwrap_or(0.9),
                });
            }
            AdapterCohort::from_resolved(entries)
        }

        fn apply_cohort(&self, cohort: &AdapterCohort) -> crate::Result<AdapterSwitchOutcome> {
            let mut active = self.active.lock().unwrap();
            let switched = *active != *cohort;
            if switched {
                self.switches.lock().unwrap().push(cohort.clone());
                *active = cohort.clone();
            }
            Ok(AdapterSwitchOutcome {
                switched,
                restored_base: switched,
                reloaded_bytes: 0,
                phases_executed: usize::from(switched && !cohort.is_base()),
                elapsed_ms: 0.4,
            })
        }

        fn note_base_weights_restored(&self) {
            *self.active.lock().unwrap() = AdapterCohort::base();
        }
    }

    let mut fixture = responses_tool_fixture();
    let vocabulary = fixture.frontend.tokenizer().get_vocab_size(true);
    fixture.config.contract.vocabulary = vocabulary;
    fixture.config.contract.input_vocabulary = vocabulary;
    fixture.config.sampling_defaults.top_k = -1;
    fixture.config.prepared_sequence_tokens = 4096;
    fixture.config.limits.max_sequence_tokens = 4096;
    fixture.config.limits.prefill_chunk_size = 512;
    fixture.config.limits.pages = 256;
    fixture.config.limits.snapshots = 32;
    fixture.config.max_new_tokens = 128;
    if let Some(tools) = fixture.config.contract.frontend.tools.as_mut() {
        tools.open.clear();
        tools.close.clear();
        tools.tag_separator.clear();
    }
    fixture
        .config
        .contract
        .graphs
        .retain(|g| g.kind != crate::model::contract::GraphOperation::Speculative);
    let eos = fixture.config.eos_token_ids[0];
    let frontend = Arc::new(fixture.frontend);
    let mut manifest = crate::model::testing::manifest(&fixture.config);
    for (idx, graph) in manifest.graphs.iter_mut().enumerate() {
        graph.handle = idx + 1;
    }
    let slots_count = fixture.config.limits.request_capacity();
    let model = Arc::new(
        ModelRuntime::start_with_executor(
            manifest.clone(),
            fixture.config.clone(),
            8,
            64,
            frontend.clone(),
            crate::scheduler::PolicyConfig::default(),
            crate::scheduler::DiffusionPolicyConfig::default(),
            move |manifest| {
                Ok(SingleTokenExecutor {
                    manifest,
                    next_fence: 0,
                    pending: VecDeque::new(),
                    slots: vec![(0, 0, 0, 0); slots_count],
                    eos,
                })
            },
        )
        .unwrap(),
    );
    let controller = Arc::new(FakeTextAdapterController {
        active: Mutex::new(AdapterCohort::base()),
        switches: Mutex::new(Vec::new()),
    });
    model.attach_adapter_controller(controller.clone());

    let grammar = Arc::new(
        crate::grammar::GrammarCompiler::new(
            frontend.tokenizer(),
            vocabulary,
            &fixture.config.eos_token_ids,
            &[],
        )
        .unwrap(),
    );
    let capabilities = Arc::new(
        crate::model::CoreCapabilities::from_contract(&fixture.config.contract, &manifest).unwrap(),
    );
    let (shutdown_tx, _) = tokio::sync::watch::channel(false);
    let state = Arc::new(crate::server::HttpState {
        first_response: Arc::new(crate::server::latency::FirstResponseSamples::default()),
        log_to_stderr: false,
        runtime: crate::server::ServingRuntime::Text {
            model: model.clone(),
            grammar: Some(grammar),
        },
        capabilities,
        frontend,
        images: None,
        frontend_slots: Arc::new(tokio::sync::Semaphore::new(2)),
        ingress_slots: Arc::new(tokio::sync::Semaphore::new(8)),
        websockets: Arc::new(crate::server::websocket::WebSocketLimits::for_http_connections(
            64,
        )),
        max_body_bytes: 32 << 20,
        frontend_capacity: 2,
        ingress_capacity: 8,
        run: 1,
        ids: std::sync::atomic::AtomicU64::new(1),
        api_key: None,
        allowed_origins: vec![],
        videos: None,
        voice_store: None,
        responses: Arc::new(crate::server::responses::ResponseStore::try_default().unwrap()),
        continuations: Arc::new(crate::server::continuations::ContinuationStore::default()),
        served_names: vec![],
        thinking_token_budget: None,
        request_priority: Default::default(),
        context_hint: String::new(),
        capacity_hint: String::new(),
        response_model: fixture.config.model_id.clone(),
        started: std::time::Instant::now(),
        generated: Mutex::new(VecDeque::new()),
        accepting: Mutex::new(true),
        sleep_paused_admission: std::sync::atomic::AtomicBool::new(false),
        sleep_draining: std::sync::atomic::AtomicBool::new(false),
        sleep_on_idle: None,
        sleep_on_idle_level: crate::execution::IdleSleepLevel::Auto,
        wake_on_request: false,
        last_activity_ms: std::sync::atomic::AtomicU64::new(0),
        shutdown_tx,
        admin_lock: Arc::new(tokio::sync::Mutex::new(())),
        in_flight_wake: Mutex::new(None),
        chat_prefixes: Mutex::new(crate::server::http::ChatPrefixCache::default()),
        prefill_pool: std::sync::OnceLock::new(),
    });
    let app = router(state.clone(), &[], state.max_body_bytes);
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let server_task = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });

    // Discovery exposes the attached adapter for text runtimes.
    let (status, listed) = send_http(addr, "GET", "/v1/adapters", None, None).await;
    assert_eq!(status, StatusCode::OK, "{listed}");
    assert_eq!(listed["data"][0]["id"], "sql-lora");
    assert_eq!(listed["data"][0]["active"], false);

    // Unknown and duplicate adapters return HTTP 400 on chat/completions.
    for bad in [
        json!({"model": "qwen-worker-phases", "messages": [{"role": "user", "content": "hi"}], "adapters": [{"id": "missing"}]}),
        json!({"model": "qwen-worker-phases", "messages": [{"role": "user", "content": "hi"}], "adapters": [{"id": "sql-lora"}, {"id": "sql-lora"}]}),
    ] {
        let (status, resp) = send_http(addr, "POST", "/v1/chat/completions", Some(bad), None).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{resp}");
    }

    // Exercise all four text generation routes with adapter transitions.
    let (status, resp) = send_http(
        addr,
        "POST",
        "/v1/chat/completions",
        Some(json!({
            "model": "qwen-worker-phases",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 1,
            "adapters": [{"id": "sql-lora"}]
        })),
        None,
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{resp}");

    let (status, resp) = send_http(
        addr,
        "POST",
        "/v1/completions",
        Some(json!({
            "model": "qwen-worker-phases",
            "prompt": "hi",
            "max_tokens": 1,
            "adapters": [{"id": "sql-lora", "scale": 0.5}]
        })),
        None,
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{resp}");

    let (status, resp) = send_http(
        addr,
        "POST",
        "/v1/responses",
        Some(json!({
            "model": "qwen-worker-phases",
            "input": "hi",
            "max_output_tokens": 1,
            "adapters": [{"id": "sql-lora", "scale": 0.5}]
        })),
        None,
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{resp}");

    let msg_payload = json!({
        "model": "qwen-worker-phases",
        "messages": [{"role": "user", "content": "hi"}],
        "max_tokens": 1,
        "adapters": []
    })
    .to_string();
    let mut stream = tokio::net::TcpStream::connect(addr).await.unwrap();
    let msg_req = format!(
        "POST /v1/messages HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\nanthropic-version: 2023-06-01\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
        msg_payload.len(),
        msg_payload
    );
    stream.write_all(msg_req.as_bytes()).await.unwrap();
    let mut msg_raw = Vec::new();
    stream.read_to_end(&mut msg_raw).await.unwrap();
    let msg_head = std::str::from_utf8(
        &msg_raw[..msg_raw
            .windows(4)
            .position(|w| w == b"\r\n\r\n")
            .unwrap()],
    )
    .unwrap();
    assert!(
        msg_head.starts_with("HTTP/1.1 200"),
        "expected 200 on /v1/messages, got: {msg_head}"
    );

    let switches = controller.switches.lock().unwrap();
    assert_eq!(switches.len(), 3, "expected default->0.5->base switches");
    assert!((switches[0].entries()[0].scale - 0.9).abs() < 1e-5);
    assert!((switches[1].entries()[0].scale - 0.5).abs() < 1e-5);
    assert!(switches[2].is_base());
    drop(switches);

    let _ = state.shutdown_tx.send(true);
    server_task.abort();
    let shutdown = model.close();
    assert!(shutdown.drained);
    assert!(shutdown.error.is_none());
}

#[tokio::test]
async fn unmatched_routes_return_http_404_json_while_preserving_grpc_unimplemented() {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    async fn raw_http1_exchange(addr: std::net::SocketAddr, req: &str) -> String {
        let mut stream = tokio::net::TcpStream::connect(addr).await.unwrap();
        stream.write_all(req.as_bytes()).await.unwrap();
        let mut buf = Vec::new();
        stream.read_to_end(&mut buf).await.unwrap();
        String::from_utf8_lossy(&buf).into_owned()
    }

    let (sender, _receiver) = mpsc::sync_channel::<WorkerMessage>(2);
    let state = ws_test_state(sender, Some("test-key".to_string()));
    let app = router(state.clone(), &[], 1024 * 1024);
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let server_task = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });

    // 1. Unauthenticated unmatched WebSocket/GET route returns HTTP 401 JSON rather than gRPC status 12.
    let raw_unauth = raw_http1_exchange(
        addr,
        "GET /v1/realtime HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n",
    )
    .await;
    assert!(
        raw_unauth.starts_with("HTTP/1.1 401 "),
        "expected HTTP 401, got: {raw_unauth}"
    );
    assert!(!raw_unauth.to_ascii_lowercase().contains("grpc-status:"));

    // 2. Authenticated unmatched WebSocket/GET route returns HTTP 404 JSON (`application/json`).
    let raw_ws_404 = raw_http1_exchange(
        addr,
        "GET /v1/realtime HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer test-key\r\nConnection: close\r\n\r\n",
    )
    .await;
    assert!(
        raw_ws_404.starts_with("HTTP/1.1 404 "),
        "expected HTTP 404, got: {raw_ws_404}"
    );
    assert!(!raw_ws_404.to_ascii_lowercase().contains("grpc-status:"));
    assert!(raw_ws_404.to_ascii_lowercase().contains("content-type: application/json"));
    let (_, body_ws) = raw_ws_404.split_once("\r\n\r\n").unwrap();
    let err_json: Value = serde_json::from_str(body_ws).unwrap();
    assert_eq!(err_json["error"]["type"], "not_found_error");
    assert!(
        err_json["error"]["message"]
            .as_str()
            .is_some_and(|m| m.contains("/v1/realtime")),
        "{err_json}"
    );

    // 3. Authenticated unmatched POST REST route returns HTTP 404 JSON.
    let raw_post_404 = raw_http1_exchange(
        addr,
        "POST /v1/nonexistent HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer test-key\r\nContent-Type: application/json\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{}",
    )
    .await;
    assert!(
        raw_post_404.starts_with("HTTP/1.1 404 "),
        "expected HTTP 404, got: {raw_post_404}"
    );
    assert!(!raw_post_404.to_ascii_lowercase().contains("grpc-status:"));

    // 4. Unauthenticated unmatched gRPC call returns gRPC UNAUTHENTICATED (status 16).
    let raw_grpc_unauth = raw_http1_exchange(
        addr,
        "POST /unknown.v1.UnknownService/Call HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/grpc+proto\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
    )
    .await;
    assert!(
        raw_grpc_unauth.to_ascii_lowercase().contains("grpc-status: 16"),
        "expected grpc-status: 16, got: {raw_grpc_unauth}"
    );

    // 5. Authenticated unmatched gRPC call preserves Tonic UNIMPLEMENTED (HTTP 200, grpc-status 12).
    let raw_grpc_unimpl = raw_http1_exchange(
        addr,
        "POST /unknown.v1.UnknownService/Call HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer test-key\r\nContent-Type: application/grpc\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
    )
    .await;
    assert!(
        raw_grpc_unimpl.starts_with("HTTP/1.1 200 "),
        "expected HTTP 200, got: {raw_grpc_unimpl}"
    );
    assert!(
        raw_grpc_unimpl.to_ascii_lowercase().contains("grpc-status: 12"),
        "expected grpc-status: 12, got: {raw_grpc_unimpl}"
    );

    let _ = state.shutdown_tx.send(true);
    server_task.abort();
}
