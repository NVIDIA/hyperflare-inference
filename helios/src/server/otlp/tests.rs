/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

use super::{
    ActiveRequestTrace, PendingSpan, SpanOutcome, TraceChoiceOutput, TraceOutputBlock,
    TraceOutputSummary, content, context, export, proto, test_support,
};
use crate::{
    output::{Event, Termination},
    server::{
        inference::{
            Input, Message, Options, Part, RawPrompt, Request, Role, Sampling, Tool, ToolChoice,
        },
        observation::ObservationOptions,
        protocol::{Decoded, Protocol},
        runtime::RequestTimings,
    },
};
use bytes::Bytes;
use http::{HeaderMap, HeaderValue, StatusCode};
use http_body_util::{BodyExt, Full};
use hyper::body::Incoming;
use hyper_util::{
    rt::{TokioExecutor, TokioIo},
};
use prost::Message as _;
use serde_json::{Number, Value, json};
use std::{
    net::SocketAddr,
    path::Path,
    sync::{
        Arc, Mutex,
        atomic::{AtomicUsize, Ordering},
    },
    time::Duration,
};
use tokio::io::AsyncReadExt;

fn read_varint(bytes: &[u8], position: &mut usize) -> u64 {
    let mut value = 0u64;
    let mut shift = 0u32;
    loop {
        let byte = bytes[*position];
        *position += 1;
        value |= u64::from(byte & 0x7f) << shift;
        if byte & 0x80 == 0 {
            return value;
        }
        shift += 7;
    }
}

fn wire_fields(bytes: &[u8]) -> Vec<(u32, u32)> {
    let mut position = 0usize;
    let mut fields = Vec::new();
    while position < bytes.len() {
        let key = read_varint(bytes, &mut position);
        let tag = (key >> 3) as u32;
        let wire_type = (key & 0x7) as u32;
        fields.push((tag, wire_type));
        match wire_type {
            0 => {
                let _ = read_varint(bytes, &mut position);
            }
            1 => position += 8,
            2 => {
                let length = read_varint(bytes, &mut position) as usize;
                position += length;
            }
            5 => position += 4,
            other => panic!("unexpected wire type {other}"),
        }
    }
    fields
}

fn sample_span(name: &str, trace_id: u8, span_id: u8) -> proto::Span {
    proto::Span {
        trace_id: vec![trace_id; 16],
        span_id: vec![span_id; 8],
        trace_state: String::new(),
        parent_span_id: Vec::new(),
        name: name.to_owned(),
        kind: proto::SPAN_KIND_SERVER,
        start_time_unix_nano: 10,
        end_time_unix_nano: 20,
        attributes: vec![proto::kv_str("test.name", name)],
        dropped_attributes_count: 0,
        status: Some(proto::Status {
            message: String::new(),
            code: proto::STATUS_CODE_UNSET,
        }),
        flags: 0,
    }
}

fn tracer_with_capture(capture_content: bool) -> Arc<export::OtlpTracer> {
    let resolved = export::ResolvedOtlpConfig {
        endpoint: "http://127.0.0.1:1/v1/traces".into(),
        uri: "http://127.0.0.1:1/v1/traces".parse().unwrap(),
        protocol: export::OtlpProtocol::HttpProtobuf,
        service_name: "flare".into(),
        headers: Vec::new(),
        capture_content,
    };
    let (tracer, task) = export::OtlpTracer::prepare(resolved, false);
    drop(task);
    tracer
}

fn dummy_tracer() -> Arc<export::OtlpTracer> {
    tracer_with_capture(false)
}

fn decoded_request(input: Input, tools: Vec<Tool>, choices: usize) -> Decoded {
    let mut options = Options::default();
    options.output_limit = Some(1024);
    options.sampling = Sampling {
        seed: Some(42),
        temperature: Some(0.7),
        top_p: Some(0.9),
        min_p: None,
        top_k: Some(Number::from(40)),
        repetition_penalty: None,
        presence_penalty: Some(0.2),
        frequency_penalty: Some(0.5),
    };
    options.stops = vec!["END".into()];
    Decoded {
        request: Request {
            input,
            checkpoint_hints: Vec::new(),
            options,
            tools,
            tool_choice: ToolChoice::Auto,
            parallel_tool_calls: true,
            choices,
        },
        requested_model: Some("client-model".into()),
        stream: true,
        echo: false,
        observation: ObservationOptions::default(),
        metadata: json!({}),
        text_format: None,
        previous_response_id: None,
        generate: true,
        compaction: false,
        store: false,
        instructions: None,
    }
}

fn sample_tool() -> Tool {
    Tool {
        name: "lookup".into(),
        namespace: Some("ns".into()),
        namespace_description: None,
        description: "Look up a value.".into(),
        parameters: json!({"type": "object", "properties": {"n": {"type": "string"}}}),
        raw_parameters: None,
        declared_parameters: true,
        defer_loading: false,
        strict: false,
        custom: false,
        grammar: None,
    }
}

fn close_to(actual: Option<f64>, expected: f64) -> bool {
    actual.is_some_and(|value| (value - expected).abs() < 1e-9)
}

#[test]
fn protobuf_wire_tags_round_trip() {
    assert_eq!(proto::SPAN_KIND_SERVER, 2);
    assert_eq!(proto::SpanKind::Server as i32, 2);
    assert_eq!(proto::STATUS_CODE_UNSET, 0);
    assert_eq!(proto::STATUS_CODE_OK, 1);
    assert_eq!(proto::STATUS_CODE_ERROR, 2);
    assert_eq!(proto::StatusCode::Unset as i32, 0);
    assert_eq!(proto::StatusCode::Ok as i32, 1);
    assert_eq!(proto::StatusCode::Error as i32, 2);

    let span = proto::Span {
        trace_id: vec![1; 16],
        span_id: vec![2; 8],
        trace_state: "rojo=abc".into(),
        parent_span_id: vec![3; 8],
        name: "chat model".into(),
        kind: proto::SPAN_KIND_SERVER,
        start_time_unix_nano: 123_456_789,
        end_time_unix_nano: 987_654_321,
        attributes: vec![
            proto::kv_str("s", "text"),
            proto::kv_bool("b", true),
            proto::kv_i64("i", -7),
            proto::kv_f64("d", 1.5),
            proto::kv_str_array("a", &["x", "y"]),
        ],
        dropped_attributes_count: 1,
        status: Some(proto::Status {
            message: "boom".into(),
            code: proto::STATUS_CODE_ERROR,
        }),
        flags: 3,
    };
    let encoded = span.encode_to_vec();
    assert_eq!(
        wire_fields(&encoded),
        vec![
            (1, 2),
            (2, 2),
            (3, 2),
            (4, 2),
            (5, 2),
            (6, 0),
            (7, 1),
            (8, 1),
            (9, 2),
            (9, 2),
            (9, 2),
            (9, 2),
            (9, 2),
            (10, 0),
            (15, 2),
            (16, 5),
        ]
    );
    let decoded = proto::Span::decode(encoded.as_slice()).unwrap();
    assert_eq!(decoded, span);
    assert_eq!(decoded.kind, 2);
    assert_eq!(decoded.status.as_ref().unwrap().code, 2);

    let status = proto::Status {
        message: "failure".into(),
        code: proto::STATUS_CODE_ERROR,
    };
    let status_encoded = status.encode_to_vec();
    assert_eq!(wire_fields(&status_encoded), vec![(2, 2), (3, 0)]);
    assert_eq!(
        proto::Status::decode(status_encoded.as_slice()).unwrap(),
        status
    );

    let request = proto::ExportTraceServiceRequest {
        resource_spans: vec![proto::ResourceSpans {
            resource: Some(proto::Resource {
                attributes: vec![proto::kv_str("service.name", "flare")],
                dropped_attributes_count: 2,
            }),
            scope_spans: vec![proto::ScopeSpans {
                scope: Some(proto::InstrumentationScope {
                    name: "flare".into(),
                    version: "1".into(),
                    attributes: vec![proto::kv_str("scope", "test")],
                    dropped_attributes_count: 2,
                }),
                spans: vec![span.clone()],
                schema_url: "scope-schema".into(),
            }],
            schema_url: "resource-schema".into(),
        }],
    };
    let request_encoded = request.encode_to_vec();
    assert_eq!(wire_fields(&request_encoded), vec![(1, 2)]);
    let request_decoded =
        proto::ExportTraceServiceRequest::decode(request_encoded.as_slice()).unwrap();
    assert_eq!(request_decoded, request);

    assert_eq!(
        wire_fields(&request.resource_spans[0].encode_to_vec()),
        vec![(1, 2), (2, 2), (3, 2)]
    );
    assert_eq!(
        wire_fields(&request.resource_spans[0].resource.as_ref().unwrap().encode_to_vec()),
        vec![(1, 2), (2, 0)]
    );
    assert_eq!(
        wire_fields(&request.resource_spans[0].scope_spans[0].encode_to_vec()),
        vec![(1, 2), (2, 2), (3, 2)]
    );
    assert_eq!(
        wire_fields(
            &request.resource_spans[0].scope_spans[0]
                .scope
                .as_ref()
                .unwrap()
                .encode_to_vec()
        ),
        vec![(1, 2), (2, 2), (3, 2), (4, 0)]
    );

    let any_values = [
        (
            proto::AnyValue {
                value: Some(proto::any_value::Value::StringValue("value".into())),
            },
            (1, 2),
        ),
        (
            proto::AnyValue {
                value: Some(proto::any_value::Value::BoolValue(true)),
            },
            (2, 0),
        ),
        (
            proto::AnyValue {
                value: Some(proto::any_value::Value::IntValue(-3)),
            },
            (3, 0),
        ),
        (
            proto::AnyValue {
                value: Some(proto::any_value::Value::DoubleValue(2.5)),
            },
            (4, 1),
        ),
        (
            proto::AnyValue {
                value: Some(proto::any_value::Value::ArrayValue(proto::ArrayValue {
                    values: vec![proto::AnyValue {
                        value: Some(proto::any_value::Value::StringValue("item".into())),
                    }],
                })),
            },
            (5, 2),
        ),
    ];
    for (value, expected_field) in any_values {
        let encoded = value.encode_to_vec();
        assert_eq!(wire_fields(&encoded), vec![expected_field]);
        assert_eq!(proto::AnyValue::decode(encoded.as_slice()).unwrap(), value);
    }

    let kv = proto::KeyValue {
        key: "key".into(),
        value: Some(proto::AnyValue {
            value: Some(proto::any_value::Value::BoolValue(false)),
        }),
    };
    let encoded = kv.encode_to_vec();
    assert_eq!(wire_fields(&encoded), vec![(1, 2), (2, 2)]);
    assert_eq!(proto::KeyValue::decode(encoded.as_slice()).unwrap(), kv);

    let array = proto::ArrayValue {
        values: vec![proto::AnyValue {
            value: Some(proto::any_value::Value::StringValue("item".into())),
        }],
    };
    assert_eq!(wire_fields(&array.encode_to_vec()), vec![(1, 2)]);
}

#[test]
fn context_extracts_valid_traceparent_and_rejects_malformed() {
    let mut headers = HeaderMap::new();
    headers.insert(
        "traceparent",
        HeaderValue::from_static(
            "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01",
        ),
    );
    headers.insert(
        "tracestate",
        HeaderValue::from_static("rojo=00f067aa0ba902b7,congo=t61rcWkgMzE"),
    );
    let extracted = context::extract_from_headers(&headers).unwrap();
    assert_eq!(
        extracted.trace_id,
        [
            0x4b, 0xf9, 0x2f, 0x35, 0x77, 0xb3, 0x4d, 0xa6, 0xa3, 0xce, 0x92, 0x9d, 0x0e, 0x0e,
            0x47, 0x36,
        ]
    );
    assert_eq!(
        extracted.parent_span_id,
        [0x00, 0xf0, 0x67, 0xaa, 0x0b, 0xa9, 0x02, 0xb7]
    );
    assert_eq!(
        extracted.trace_state.as_deref(),
        Some("rojo=00f067aa0ba902b7,congo=t61rcWkgMzE")
    );
    assert_eq!(extracted.trace_flags, 0x01);

    let mut trimmed = HeaderMap::new();
    trimmed.insert(
        "traceparent",
        HeaderValue::from_static(
            " 00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-00 ",
        ),
    );
    trimmed.insert("tracestate", HeaderValue::from_static("bad\tstate"));
    let extracted = context::extract_from_headers(&trimmed).unwrap();
    assert_eq!(extracted.trace_state, None);
    assert_eq!(extracted.trace_flags, 0x00);

    let malformed = [
        "",
        "00-4BF92F3577B34DA6A3CE929D0E0E4736-00F067AA0BA902B7-01",
        "ff-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01",
        "00-00000000000000000000000000000000-00f067aa0ba902b7-01",
        "00-4bf92f3577b34da6a3ce929d0e0e4736-0000000000000000-01",
        "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-011",
        "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-zz",
    ];
    for value in malformed {
        let mut headers = HeaderMap::new();
        headers.insert("traceparent", HeaderValue::from_str(value).unwrap());
        assert!(context::extract_from_headers(&headers).is_none(), "{value:?}");
    }
    assert!(context::extract_from_headers(&HeaderMap::new()).is_none());

    let long_state = "a".repeat(513);
    let mut headers = HeaderMap::new();
    headers.insert(
        "traceparent",
        HeaderValue::from_static(
            "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01",
        ),
    );
    headers.insert("tracestate", HeaderValue::from_str(&long_state).unwrap());
    assert_eq!(context::extract_from_headers(&headers).unwrap().trace_state, None);
}

#[test]
fn context_handles_traceparent_versions_duplicates_and_multiple_tracestate_headers() {
    let traceparent = "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01";

    let mut duplicate = HeaderMap::new();
    duplicate.append(
        "traceparent",
        HeaderValue::from_static(traceparent),
    );
    duplicate.append(
        "traceparent",
        HeaderValue::from_static(traceparent),
    );
    assert!(context::extract_from_headers(&duplicate).is_none());

    let extended = "01-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01-extra";
    let mut headers = HeaderMap::new();
    headers.insert("traceparent", HeaderValue::from_static(extended));
    let extracted = context::extract_from_headers(&headers).unwrap();
    assert_eq!(extracted.trace_id[0], 0x4b);
    assert_eq!(extracted.parent_span_id[0], 0x00);
    assert_eq!(extracted.trace_flags, 0x01);

    let invalid = "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01-extra";
    let mut headers = HeaderMap::new();
    headers.insert("traceparent", HeaderValue::from_static(invalid));
    assert!(context::extract_from_headers(&headers).is_none());

    for invalid_future in [
        "01-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01-",
        "01-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01x",
    ] {
        let mut headers = HeaderMap::new();
        headers.insert("traceparent", HeaderValue::from_static(invalid_future));
        assert!(context::extract_from_headers(&headers).is_none());
    }

    let mut multiple_state = HeaderMap::new();
    multiple_state.insert("traceparent", HeaderValue::from_static(traceparent));
    multiple_state.append(
        "tracestate",
        HeaderValue::from_static("rojo=00f067aa0ba902b7"),
    );
    multiple_state.append("tracestate", HeaderValue::from_static("congo=t61rcWkgMzE"));
    let extracted = context::extract_from_headers(&multiple_state).unwrap();
    assert_eq!(
        extracted.trace_state.as_deref(),
        Some("rojo=00f067aa0ba902b7,congo=t61rcWkgMzE")
    );
}

#[test]
fn context_ids_are_nonzero_and_unique() {
    let incoming = context::IncomingTraceContext {
        trace_id: [7; 16],
        parent_span_id: [9; 8],
        trace_state: Some("state=1".into()),
        trace_flags: 0x01,
    };
    let (trace_id, first_span, parent, state) =
        context::resolve_trace_ids(Some(&incoming));
    assert_eq!(trace_id, [7; 16]);
    assert_eq!(parent, Some([9; 8]));
    assert_eq!(state, "state=1");
    assert!(first_span.iter().any(|byte| *byte != 0));
    let (_, second_span, _, _) = context::resolve_trace_ids(Some(&incoming));
    assert_ne!(first_span, second_span);

    let (first_trace, third_span, parent, state) = context::resolve_trace_ids(None);
    assert_eq!(parent, None);
    assert_eq!(state, "");
    assert!(first_trace.iter().any(|byte| *byte != 0));
    assert!(third_span.iter().any(|byte| *byte != 0));
    let (second_trace, fourth_span, _, _) = context::resolve_trace_ids(None);
    assert_ne!(first_trace, second_trace);
    assert_ne!(third_span, fourth_span);
}

#[test]
fn content_serializes_conversation_tools_images_and_raw_prompts() {
    let messages = vec![
        Message {
            role: Role::System,
            parts: vec![
                Part::Text("system".into()),
                Part::ToolReference("lookup".into()),
            ],
            phase: None,
        },
        Message {
            role: Role::User,
            parts: vec![
                Part::Text("hello".into()),
                Part::Image("data:image/png;base64,QUJD".into()),
                Part::Image("https://example.test/image.png".into()),
            ],
            phase: None,
        },
        Message {
            role: Role::Assistant,
            parts: vec![
                Part::Reasoning("think".into()),
                Part::ToolCall {
                    id: Some("call_1".into()),
                    name: "lookup".into(),
                    arguments: json!({"n": "value"}),
                    arguments_source: Some("{\"n\":\"value\"}".into()),
                },
            ],
            phase: None,
        },
        Message {
            role: Role::Tool,
            parts: vec![
                Part::ToolResult {
                    id: Some("call_1".into()),
                    name: Some("lookup".into()),
                    content: vec![Part::Text("result".into())],
                    is_error: true,
                },
                Part::ToolResult {
                    id: Some("call_2".into()),
                    name: Some("tool_search".into()),
                    content: vec![Part::ToolReference("lookup".into())],
                    is_error: false,
                },
            ],
            phase: None,
        },
    ];
    let (serialized, truncated) = content::serialize_input_messages(&Input::Conversation(messages));
    assert!(!truncated);
    assert!(!serialized.contains("QUJD"));
    let parsed: Value = serde_json::from_str(&serialized).unwrap();
    let messages = parsed.as_array().unwrap();
    assert_eq!(messages.len(), 4);
    assert_eq!(messages[0]["role"], "system");
    assert_eq!(messages[0]["parts"][0]["type"], "text");
    assert_eq!(messages[0]["parts"][0]["content"], "system");
    assert_eq!(messages[0]["parts"][1]["type"], "tool_reference");
    assert_eq!(messages[0]["parts"][1]["name"], "lookup");
    assert_eq!(messages[1]["role"], "user");
    assert_eq!(messages[1]["parts"][1]["type"], "blob");
    assert_eq!(messages[1]["parts"][1]["modality"], "image");
    assert_eq!(messages[1]["parts"][1]["mime_type"], "image/png");
    assert_eq!(messages[1]["parts"][1]["size_bytes"], 3);
    assert_eq!(messages[1]["parts"][2]["type"], "uri");
    assert_eq!(
        messages[1]["parts"][2]["uri"],
        "https://example.test/image.png"
    );
    assert_eq!(messages[2]["parts"][0]["type"], "reasoning");
    assert_eq!(messages[2]["parts"][1]["type"], "tool_call");
    assert_eq!(messages[2]["parts"][1]["id"], "call_1");
    assert_eq!(messages[2]["parts"][1]["arguments"], json!({"n": "value"}));
    assert_eq!(messages[3]["parts"][0]["type"], "tool_call_response");
    assert_eq!(messages[3]["parts"][0]["response"], "result");
    assert_eq!(messages[3]["parts"][0]["is_error"], true);
    assert_eq!(messages[3]["parts"][1]["type"], "tool_call_response");
    assert_eq!(
        messages[3]["parts"][1]["response"],
        json!([{"type": "tool_reference", "name": "lookup"}])
    );
    assert_eq!(messages[3]["parts"][1]["is_error"], false);

    let raw = Input::Raw(vec![
        RawPrompt::Text("raw prompt".into()),
        RawPrompt::Tokens(vec![1, 2, 3]),
    ]);
    let (serialized, truncated) = content::serialize_input_messages(&raw);
    assert!(!truncated);
    let parsed: Value = serde_json::from_str(&serialized).unwrap();
    assert_eq!(parsed[0]["role"], "user");
    assert_eq!(parsed[0]["parts"][0]["content"], "raw prompt");
    assert_eq!(parsed[1]["parts"][0]["content"], "<3 token_ids>");

    assert_eq!(content::serialize_tool_definitions(&[]), None);
    let tool = Tool {
        name: "custom".into(),
        namespace: Some("ns".into()),
        namespace_description: None,
        description: String::new(),
        parameters: json!({"type": "object"}),
        raw_parameters: None,
        declared_parameters: true,
        defer_loading: false,
        strict: false,
        custom: true,
        grammar: None,
    };
    let (tools, truncated) = content::serialize_tool_definitions(&[sample_tool(), tool]).unwrap();
    assert!(!truncated);
    let parsed: Value = serde_json::from_str(&tools).unwrap();
    assert_eq!(parsed[0]["type"], "function");
    assert_eq!(parsed[0]["name"], "ns__lookup");
    assert_eq!(parsed[0]["description"], "Look up a value.");
    assert!(parsed[1].get("description").is_none());
    assert_eq!(parsed[1]["type"], "custom");
    assert_eq!(parsed[1]["name"], "ns__custom");
    assert_eq!(parsed[1]["parameters"], json!({"type": "object"}));
}

#[test]
fn content_serializes_output_messages_and_truncates_utf8() {
    let choices = vec![TraceChoiceOutput {
        blocks: vec![
            TraceOutputBlock::Text("answer".into()),
            TraceOutputBlock::Reasoning("because".into()),
            TraceOutputBlock::ToolCall {
                id: "call_2".into(),
                name: "lookup".into(),
                arguments: "{\"n\":\"value\"}".into(),
            },
            TraceOutputBlock::ToolCall {
                id: "call_3".into(),
                name: "raw".into(),
                arguments: "not-json".into(),
            },
        ],
        has_output: true,
        finish_reason: Some("tool_calls"),
    }];
    let (serialized, truncated) = content::serialize_output_messages(&choices);
    assert!(!truncated);
    let parsed: Value = serde_json::from_str(&serialized).unwrap();
    assert_eq!(parsed[0]["role"], "assistant");
    assert_eq!(parsed[0]["finish_reason"], "tool_calls");
    assert_eq!(parsed[0]["parts"][0]["content"], "answer");
    assert_eq!(parsed[0]["parts"][1]["type"], "reasoning");
    assert_eq!(parsed[0]["parts"][2]["arguments"], json!({"n": "value"}));
    assert_eq!(parsed[0]["parts"][3]["arguments"], "not-json");

    let utf8_msg = json!([{"role": "assistant", "parts": [{"type": "text", "content": "aé"}]}]);
    let (truncated_utf8, did_truncate) =
        content::truncate_json_with_limit(&utf8_msg, utf8_msg.to_string().len() - 1);
    assert!(did_truncate);
    let parsed_utf8: Value = serde_json::from_str(&truncated_utf8).unwrap();
    assert_eq!(parsed_utf8[0]["role"], "assistant");
    assert_eq!(parsed_utf8[0]["parts"][0]["type"], "text");
    assert_eq!(parsed_utf8[0]["parts"][0]["content"], "a");

    // Multi-part tool_call_response preserves part metadata keys (`type`, `modality`, `mime_type`)
    // when squeezed to a tight byte budget.
    let tool_result = json!([{
        "role": "tool",
        "parts": [{
            "type": "tool_call_response",
            "id": "call_9",
            "response": [
                {"type": "text", "content": "x".repeat(500)},
                {"type": "blob", "modality": "image", "mime_type": "image/png", "size_bytes": 12}
            ]
        }]
    }]);
    let (truncated_tr, did_truncate_tr) = content::truncate_json_with_limit(&tool_result, 260);
    assert!(did_truncate_tr);
    assert!(truncated_tr.len() <= 260);
    let parsed_tr: Value = serde_json::from_str(&truncated_tr).unwrap();
    assert_eq!(parsed_tr[0]["role"], "tool");
    assert_eq!(parsed_tr[0]["parts"][0]["type"], "tool_call_response");
    assert_eq!(parsed_tr[0]["parts"][0]["response"][0]["type"], "text");
    assert_eq!(parsed_tr[0]["parts"][0]["response"][1]["type"], "blob");
    assert_eq!(parsed_tr[0]["parts"][0]["response"][1]["modality"], "image");
    assert_eq!(parsed_tr[0]["parts"][0]["response"][1]["mime_type"], "image/png");
}

#[test]
fn span_attributes_cover_request_usage_timings_and_cancellation() {
    let tools = vec![sample_tool()];
    let input = Input::Conversation(vec![
        Message {
            role: Role::System,
            parts: vec![Part::Text("system".into())],
            phase: None,
        },
        Message {
            role: Role::User,
            parts: vec![
                Part::Text("hello".into()),
                Part::Image("data:image/png;base64,QUJD".into()),
            ],
            phase: None,
        },
        Message {
            role: Role::Assistant,
            parts: vec![Part::ToolCall {
                id: Some("call_1".into()),
                name: "ns__lookup".into(),
                arguments: json!({"n": "value"}),
                arguments_source: None,
            }],
            phase: None,
        },
        Message {
            role: Role::Tool,
            parts: vec![Part::ToolResult {
                id: Some("call_1".into()),
                name: Some("lookup".into()),
                content: vec![Part::Text("ok".into())],
                is_error: false,
            }],
            phase: None,
        },
    ]);
    let decoded = decoded_request(input, tools, 2);
    let incoming = context::IncomingTraceContext {
        trace_id: [7; 16],
        parent_span_id: [9; 8],
        trace_state: Some("rojo=abc".into()),
        trace_flags: 0x01,
    };
    let mut trace = ActiveRequestTrace::new(
        tracer_with_capture(true),
        Protocol::Messages,
        false,
        "/v1/messages",
        "POST",
        Some(false),
        0,
        "served-model".into(),
        Some(&incoming),
    );
    trace.set_request_details("req-123".into(), &decoded);
    trace.set_enqueue_ns(500_000);
    let summary = TraceOutputSummary {
        choices: vec![TraceChoiceOutput {
            blocks: vec![
                TraceOutputBlock::Text("answer".into()),
                TraceOutputBlock::Reasoning("because".into()),
                TraceOutputBlock::ToolCall {
                    id: "call_2".into(),
                    name: "ns__lookup".into(),
                    arguments: "{\"n\":42}".into(),
                },
            ],
            has_output: true,
            finish_reason: Some("tool_calls"),
        }],
        prompt_tokens: 100,
        image_tokens: 5,
        output_tokens: 7,
        cached_tokens: 20,
        reasoning_tokens: 3,
        timings: RequestTimings {
            first_step_ns: Some(1_000_000),
            first_token_ns: Some(3_000_000),
            last_token_ns: Some(5_000_000),
            offered_drafts: 4,
            accepted_drafts: 2,
        },
    };
    let span = export::finalize_pending_span(trace.build_span(
        6_000_000,
        trace.start_unix_ns + 1_000_000_000,
        SpanOutcome {
            status: proto::Status {
                message: String::new(),
                code: proto::STATUS_CODE_UNSET,
            },
            finish_reasons: Some(vec!["tool_calls".into()]),
            summary: Some(summary),
            http_status: 200,
            error_type: None,
            cancelled: false,
            completed: true,
        },
    ));
    assert_eq!(span.name, "chat served-model");
    assert_eq!(span.kind, 2);
    assert_eq!(span.trace_id, vec![7; 16]);
    assert_eq!(span.parent_span_id, vec![9; 8]);
    assert_eq!(span.trace_state, "rojo=abc");
    assert!(span.span_id.iter().any(|byte| *byte != 0));
    assert_eq!(span.status.as_ref().unwrap().code, 0);
    assert_eq!(span.start_time_unix_nano, trace.start_unix_ns);
    assert!(span.end_time_unix_nano > span.start_time_unix_nano);

    use test_support::{
        attr_bool, attr_f64, attr_i64, attr_string, attr_strings,
    };
    assert_eq!(attr_string(&span, "gen_ai.provider.name"), Some("flare"));
    assert_eq!(attr_string(&span, "gen_ai.system"), Some("flare"));
    assert_eq!(attr_string(&span, "gen_ai.operation.name"), Some("chat"));
    assert_eq!(attr_string(&span, "gen_ai.request.model"), Some("client-model"));
    assert_eq!(attr_string(&span, "gen_ai.response.model"), Some("served-model"));
    assert_eq!(attr_string(&span, "gen_ai.response.id"), Some("req-123"));
    assert_eq!(
        attr_strings(&span, "gen_ai.response.finish_reasons"),
        Some(vec!["tool_calls".into()])
    );
    assert_eq!(attr_i64(&span, "gen_ai.usage.input_tokens"), Some(100));
    assert_eq!(attr_i64(&span, "gen_ai.usage.output_tokens"), Some(7));
    assert_eq!(attr_i64(&span, "gen_ai.usage.cache_read.input_tokens"), Some(20));
    assert_eq!(attr_i64(&span, "gen_ai.usage.reasoning_tokens"), Some(3));
    assert_eq!(attr_i64(&span, "flare.cache.reused_prompt_tokens"), Some(20));
    assert_eq!(attr_i64(&span, "flare.usage.image_tokens"), Some(5));
    assert_eq!(attr_i64(&span, "gen_ai.request.max_tokens"), Some(1024));
    assert!(close_to(attr_f64(&span, "gen_ai.request.temperature"), 0.7));
    assert!(close_to(attr_f64(&span, "gen_ai.request.top_p"), 0.9));
    assert_eq!(attr_i64(&span, "gen_ai.request.top_k"), Some(40));
    assert!(close_to(attr_f64(&span, "gen_ai.request.frequency_penalty"), 0.5));
    assert!(close_to(attr_f64(&span, "gen_ai.request.presence_penalty"), 0.2));
    assert_eq!(attr_i64(&span, "gen_ai.request.seed"), Some(42));
    assert_eq!(
        attr_strings(&span, "gen_ai.request.stop_sequences"),
        Some(vec!["END".into()])
    );
    assert_eq!(attr_i64(&span, "gen_ai.request.choice.count"), Some(2));
    assert!(close_to(attr_f64(&span, "gen_ai.server.time_to_first_token"), 0.003));
    assert_eq!(attr_string(&span, "http.request.method"), Some("POST"));
    assert_eq!(attr_string(&span, "url.path"), Some("/v1/messages"));
    assert_eq!(attr_i64(&span, "http.response.status_code"), Some(200));
    assert_eq!(attr_string(&span, "flare.protocol"), Some("messages"));
    assert_eq!(attr_bool(&span, "flare.stream"), Some(true));
    assert!(close_to(attr_f64(&span, "flare.timing.total_ms"), 6.0));
    assert!(close_to(attr_f64(&span, "flare.timing.queue_ms"), 0.5));
    assert!(close_to(attr_f64(&span, "flare.timing.prompt_ms"), 2.0));
    assert!(close_to(attr_f64(&span, "flare.timing.decode_ms"), 2.0));
    assert!(close_to(
        attr_f64(&span, "flare.timing.prompt_tokens_per_second"),
        40_000.0
    ));
    assert!(close_to(
        attr_f64(&span, "flare.timing.decode_tokens_per_second"),
        3_000.0
    ));
    assert_eq!(attr_i64(&span, "flare.speculation.draft_tokens"), Some(4));
    assert_eq!(attr_i64(&span, "flare.speculation.accepted_tokens"), Some(2));
    assert_eq!(attr_bool(&span, "flare.trace.content_truncated"), None);
    assert_eq!(attr_bool(&span, "flare.cancelled"), None);
    assert_eq!(attr_string(&span, "error.type"), None);

    let input_messages = serde_json::from_str::<Value>(
        attr_string(&span, "gen_ai.input.messages").unwrap(),
    )
    .unwrap();
    assert_eq!(input_messages[0]["role"], "system");
    assert_eq!(input_messages[1]["parts"][1]["type"], "blob");
    assert!(!attr_string(&span, "gen_ai.input.messages")
        .unwrap()
        .contains("QUJD"));
    let tool_definitions = serde_json::from_str::<Value>(
        attr_string(&span, "gen_ai.tool.definitions").unwrap(),
    )
    .unwrap();
    assert_eq!(tool_definitions[0]["name"], "ns__lookup");
    let output_messages = serde_json::from_str::<Value>(
        attr_string(&span, "gen_ai.output.messages").unwrap(),
    )
    .unwrap();
    assert_eq!(output_messages[0]["finish_reason"], "tool_calls");
    assert_eq!(output_messages[0]["parts"][2]["arguments"], json!({"n": 42}));
}

#[test]
fn span_content_truncation_error_and_cancellation_attributes() {
    let huge_input = "é".repeat(600_000);
    let decoded = decoded_request(
        Input::Conversation(vec![Message {
            role: Role::User,
            parts: vec![Part::Text(huge_input)],
            phase: None,
        }]),
        Vec::new(),
        1,
    );
    let mut trace = ActiveRequestTrace::new(
        tracer_with_capture(true),
        Protocol::Chat,
        false,
        "/v1/chat/completions",
        "POST",
        Some(true),
        1_000,
        "model".into(),
        None,
    );
    trace.set_request_details("req-large".into(), &decoded);
    assert!(trace.content_truncated);
    let huge_output = TraceOutputSummary {
        choices: vec![TraceChoiceOutput {
            blocks: vec![TraceOutputBlock::Text("x".repeat(content::MAX_CONTENT_ATTR_BYTES + 10))],
            has_output: true,
            finish_reason: Some("stop"),
        }],
        prompt_tokens: 1,
        image_tokens: 0,
        output_tokens: 1,
        cached_tokens: 0,
        reasoning_tokens: 0,
        timings: RequestTimings::default(),
    };
    let span = export::finalize_pending_span(trace.build_span(
        10_000,
        trace.start_unix_ns + 1_000,
        SpanOutcome {
            status: proto::Status {
                message: String::new(),
                code: proto::STATUS_CODE_UNSET,
            },
            finish_reasons: Some(vec!["cancelled".into()]),
            summary: Some(huge_output),
            http_status: 200,
            error_type: None,
            cancelled: true,
            completed: false,
        },
    ));
    let input_attr = test_support::attr_string(&span, "gen_ai.input.messages").unwrap();
    assert!(input_attr.len() <= content::MAX_CONTENT_ATTR_BYTES);
    let parsed_input: serde_json::Value =
        serde_json::from_str(input_attr).expect("truncated input messages must remain valid JSON");
    assert_eq!(parsed_input[0]["role"], "user");
    assert_eq!(parsed_input[0]["parts"][0]["type"], "text");
    assert!(!parsed_input[0]["parts"][0]["content"].as_str().unwrap().is_empty());
    let output_attr = test_support::attr_string(&span, "gen_ai.output.messages").unwrap();
    assert!(output_attr.len() <= content::MAX_CONTENT_ATTR_BYTES);
    let parsed_output: serde_json::Value = serde_json::from_str(output_attr)
        .expect("truncated output messages must remain valid JSON");
    assert_eq!(parsed_output[0]["role"], "assistant");
    assert_eq!(parsed_output[0]["parts"][0]["type"], "text");
    assert!(!parsed_output[0]["parts"][0]["content"].as_str().unwrap().is_empty());
    assert_eq!(
        test_support::attr_bool(&span, "flare.trace.content_truncated"),
        Some(true)
    );
    assert_eq!(test_support::attr_bool(&span, "flare.cancelled"), Some(true));
    assert_eq!(
        test_support::attr_strings(&span, "gen_ai.response.finish_reasons"),
        Some(vec!["cancelled".into()])
    );
    assert_eq!(test_support::attr_i64(&span, "gen_ai.usage.input_tokens"), Some(1));

    let partial = TraceOutputSummary {
        choices: vec![TraceChoiceOutput {
            blocks: vec![TraceOutputBlock::Text("partial".into())],
            has_output: true,
            finish_reason: None,
        }],
        prompt_tokens: 5,
        image_tokens: 0,
        output_tokens: 1,
        cached_tokens: 0,
        reasoning_tokens: 0,
        timings: RequestTimings::default(),
    };
    let mut error_trace = ActiveRequestTrace::new(
        tracer_with_capture(true),
        Protocol::Responses,
        true,
        "/v1/responses",
        "GET",
        Some(true),
        2_000,
        "model".into(),
        None,
    );
    let error_span = export::finalize_pending_span(error_trace.build_span(
        5_000,
        error_trace.start_unix_ns + 1_000,
        SpanOutcome {
            status: proto::Status {
                message: "invalid request".into(),
                code: proto::STATUS_CODE_ERROR,
            },
            finish_reasons: None,
            summary: Some(partial),
            http_status: 400,
            error_type: Some("invalid_request"),
            cancelled: false,
            completed: false,
        },
    ));
    assert_eq!(error_span.status.as_ref().unwrap().code, 2);
    assert_eq!(error_span.status.as_ref().unwrap().message, "invalid request");
    assert_eq!(
        test_support::attr_string(&error_span, "error.type"),
        Some("invalid_request")
    );
    assert_eq!(
        test_support::attr_i64(&error_span, "http.response.status_code"),
        Some(400)
    );
    assert_eq!(
        test_support::attr_string(&error_span, "flare.protocol"),
        Some("responses_websocket")
    );
    assert_eq!(
        test_support::attr_string(&error_span, "http.request.method"),
        Some("GET")
    );
    assert_eq!(
        test_support::attr_string(&error_span, "url.path"),
        Some("/v1/responses")
    );
    assert!(test_support::attr_string(&error_span, "gen_ai.output.messages").is_some());
    assert_eq!(test_support::attr_bool(&error_span, "flare.cancelled"), None);
}

#[test]
fn finish_methods_mark_traces_finished_for_drop() {
    let tracer = dummy_tracer();
    let mut trace = ActiveRequestTrace::new(
        tracer.clone(),
        Protocol::Chat,
        false,
        "/v1/chat/completions",
        "POST",
        Some(false),
        0,
        "model".into(),
        None,
    );
    trace.finish_ok(TraceOutputSummary::default());
    assert!(trace.is_finished());
    assert_eq!(tracer.dropped_spans(), 1);
    drop(trace);
    assert_eq!(tracer.dropped_spans(), 1);

    let mut error_trace = ActiveRequestTrace::new(
        tracer.clone(),
        Protocol::Chat,
        false,
        "/v1/chat/completions",
        "POST",
        Some(false),
        0,
        "model".into(),
        None,
    );
    error_trace.finish_error(400, "invalid_request", "bad", None);
    assert!(error_trace.is_finished());
    assert_eq!(tracer.dropped_spans(), 2);
    drop(error_trace);

    let mut cancelled = ActiveRequestTrace::new(
        tracer.clone(),
        Protocol::Responses,
        false,
        "/v1/responses",
        "POST",
        Some(true),
        0,
        "model".into(),
        None,
    );
    cancelled.finish_cancelled(TraceOutputSummary::default());
    assert!(cancelled.is_finished());
    assert_eq!(tracer.dropped_spans(), 3);
    drop(cancelled);

    let dropped = ActiveRequestTrace::new(
        tracer.clone(),
        Protocol::Chat,
        false,
        "/v1/chat/completions",
        "POST",
        Some(false),
        0,
        "model".into(),
        None,
    );
    drop(dropped);
    assert_eq!(tracer.dropped_spans(), 4);
}

fn otlp_config(
    endpoint: &str,
    protocol: Option<export::OtlpProtocol>,
    service_name: &str,
    headers: Vec<(String, String)>,
) -> export::OtlpTraceConfig {
    export::OtlpTraceConfig {
        endpoint: endpoint.to_owned(),
        protocol,
        service_name: service_name.to_owned(),
        headers,
        capture_content: false,
    }
}

fn pending_span(span: proto::Span) -> PendingSpan {
    PendingSpan {
        span,
        output_choices: None,
        content_truncated: false,
    }
}

#[test]
fn export_validation_resolves_endpoints_protocols_and_headers() {
    assert_eq!("HTTP/Protobuf".parse::<export::OtlpProtocol>().unwrap(), export::OtlpProtocol::HttpProtobuf);
    assert_eq!(" Http ".parse::<export::OtlpProtocol>().unwrap(), export::OtlpProtocol::HttpProtobuf);
    assert_eq!("GRPC".parse::<export::OtlpProtocol>().unwrap(), export::OtlpProtocol::Grpc);
    assert_eq!(export::parse_otlp_protocol("http/protobuf").unwrap(), export::OtlpProtocol::HttpProtobuf);
    assert!(export::parse_otlp_protocol("bogus").is_err());
    assert_eq!(export::OtlpProtocol::HttpProtobuf.to_string(), "http/protobuf");
    assert_eq!(export::OtlpProtocol::Grpc.to_string(), "grpc");

    let resolved = otlp_config("http://collector.test:4318", None, "flare", Vec::new())
        .validate()
        .unwrap();
    assert_eq!(resolved.protocol, export::OtlpProtocol::HttpProtobuf);
    assert_eq!(resolved.uri.path(), "/v1/traces");
    assert_eq!(resolved.endpoint, "http://collector.test:4318/v1/traces");
    assert_eq!(resolved.service_name, "flare");

    let resolved = otlp_config("http://collector.test:4318/custom/path", None, "svc", Vec::new())
        .validate()
        .unwrap();
    assert_eq!(resolved.protocol, export::OtlpProtocol::HttpProtobuf);
    assert_eq!(resolved.uri.path(), "/custom/path");

    let resolved = otlp_config("http://collector.test:4318?token=abc", None, "svc", Vec::new())
        .validate()
        .unwrap();
    assert_eq!(resolved.uri.path(), "/v1/traces");
    assert_eq!(resolved.uri.query(), Some("token=abc"));
    assert!(!resolved.endpoint.is_empty());

    for endpoint in [
        "http://collector.test:4317",
        "https://collector.test:4317",
        "https://collector.test:4317/",
    ] {
        let resolved = otlp_config(endpoint, None, "svc", Vec::new())
            .validate()
            .unwrap();
        assert_eq!(resolved.protocol, export::OtlpProtocol::Grpc, "{endpoint}");
        assert_eq!(
            resolved.uri.path(),
            "/opentelemetry.proto.collector.trace.v1.TraceService/Export"
        );
    }

    let resolved = otlp_config("http://collector.test:4317/v1/traces", None, "svc", Vec::new())
        .validate()
        .unwrap();
    assert_eq!(resolved.protocol, export::OtlpProtocol::HttpProtobuf);
    assert_eq!(resolved.uri.path(), "/v1/traces");

    let resolved = otlp_config(
        "http://collector.test:4317",
        Some(export::OtlpProtocol::HttpProtobuf),
        "svc",
        Vec::new(),
    )
    .validate()
    .unwrap();
    assert_eq!(resolved.protocol, export::OtlpProtocol::HttpProtobuf);
    assert_eq!(resolved.uri.path(), "/v1/traces");

    let resolved = otlp_config(
        "http://collector.test:4318",
        Some(export::OtlpProtocol::Grpc),
        "svc",
        Vec::new(),
    )
    .validate()
    .unwrap();
    assert_eq!(resolved.protocol, export::OtlpProtocol::Grpc);
    assert_eq!(
        resolved.uri.path(),
        "/opentelemetry.proto.collector.trace.v1.TraceService/Export"
    );

    let resolved = otlp_config("grpc://collector.test:4317", None, "svc", Vec::new())
        .validate()
        .unwrap();
    assert_eq!(resolved.protocol, export::OtlpProtocol::Grpc);
    assert_eq!(resolved.uri.scheme_str(), Some("http"));
    assert_eq!(
        resolved.uri.path(),
        "/opentelemetry.proto.collector.trace.v1.TraceService/Export"
    );

    let resolved = otlp_config("grpcs://collector.test:4317", None, "svc", Vec::new())
        .validate()
        .unwrap();
    assert_eq!(resolved.protocol, export::OtlpProtocol::Grpc);
    assert_eq!(resolved.uri.scheme_str(), Some("https"));

    let resolved = otlp_config(
        "grpc://collector.test:4317/opentelemetry.proto.collector.trace.v1.TraceService/Export",
        Some(export::OtlpProtocol::Grpc),
        "svc",
        Vec::new(),
    )
    .validate()
    .unwrap();
    assert_eq!(resolved.protocol, export::OtlpProtocol::Grpc);

    assert!(otlp_config("grpc://collector.test:4317", Some(export::OtlpProtocol::HttpProtobuf), "svc", Vec::new()).validate().is_err());
    assert!(otlp_config("grpcs://collector.test:4317", Some(export::OtlpProtocol::HttpProtobuf), "svc", Vec::new()).validate().is_err());
    assert!(otlp_config("http://collector.test:4318/v1/traces", Some(export::OtlpProtocol::Grpc), "svc", Vec::new()).validate().is_err());
    assert!(otlp_config("ftp://collector.test:4318", None, "svc", Vec::new()).validate().is_err());
    assert!(otlp_config("http://", None, "svc", Vec::new()).validate().is_err());
    assert!(otlp_config("http:///path", None, "svc", Vec::new()).validate().is_err());
    assert!(otlp_config("http://collector.test:abc", None, "svc", Vec::new()).validate().is_err());
    assert!(otlp_config("http://collector.test:99999", None, "svc", Vec::new()).validate().is_err());
    assert!(otlp_config("http://collector.test:", None, "svc", Vec::new()).validate().is_err());
    assert!(otlp_config("http://collector.test:4318 /x", None, "svc", Vec::new()).validate().is_err());
    assert!(otlp_config("http://user@collector.test:4318", None, "svc", Vec::new()).validate().is_err());
    assert!(otlp_config("http://collector.test:4318#frag", None, "svc", Vec::new()).validate().is_err());
    assert!(otlp_config("http://collector.test:4318#", None, "svc", Vec::new()).validate().is_err());
    assert!(otlp_config("   ", None, "svc", Vec::new()).validate().is_err());
    assert!(otlp_config("http://collector.test:4318", None, "   ", Vec::new()).validate().is_err());

    let resolved = otlp_config(
        "http://collector.test:4318",
        None,
        "svc",
        vec![
            ("X-Trace".into(), "one".into()),
            ("x-trace".into(), "two".into()),
            ("Authorization".into(), "Bearer token".into()),
        ],
    )
    .validate()
    .unwrap();
    assert_eq!(resolved.headers.len(), 2);
    assert!(resolved
        .headers
        .iter()
        .any(|(key, value)| key.eq_ignore_ascii_case("x-trace") && value == "two"));
    assert!(resolved
        .headers
        .iter()
        .any(|(key, value)| key == "Authorization" && value == "Bearer token"));
}

#[test]
fn export_header_parsing_file_loading_and_validation() {
    assert_eq!(
        export::parse_otlp_header(" Authorization = Bearer token== ").unwrap(),
        ("Authorization".into(), "Bearer token==".into())
    );
    assert!(export::parse_otlp_header("missing-equals").is_err());
    assert!(export::parse_otlp_header("=value").is_err());
    assert!(export::parse_otlp_header("Connection=keep-alive").is_err());
    assert!(export::parse_otlp_header("Content-Type=application/json").is_err());
    assert!(export::parse_otlp_header("content-length=10").is_err());
    assert!(export::parse_otlp_header("Host=example.test").is_err());
    assert!(export::parse_otlp_header("keep-alive=timeout=5").is_err());
    assert!(export::parse_otlp_header("proxy-connection=keep-alive").is_err());
    assert!(export::parse_otlp_header("te=trailers").is_err());
    assert!(export::parse_otlp_header("transfer-encoding=chunked").is_err());
    assert!(export::parse_otlp_header("Upgrade=h2c").is_err());
    assert!(export::parse_otlp_header("Bad Name=value").is_err());
    assert!(export::parse_otlp_header("Authorization=bad\nvalue").is_err());
    assert_eq!(
        export::parse_otlp_header("X-Empty=").unwrap(),
        ("X-Empty".into(), String::new())
    );

    static SERIAL: AtomicUsize = AtomicUsize::new(0);
    let path = std::env::temp_dir().join(format!(
        "flare-otlp-headers-{}-{}",
        std::process::id(),
        SERIAL.fetch_add(1, Ordering::Relaxed)
    ));
    std::fs::write(
        &path,
        "# comment\n\nAuthorization = Bearer secret-value\nX-Trace=yes\n",
    )
    .unwrap();
    let headers = export::load_otlp_headers_file(&path).unwrap();
    std::fs::remove_file(&path).unwrap();
    assert_eq!(
        headers,
        vec![
            ("Authorization".into(), "Bearer secret-value".into()),
            ("X-Trace".into(), "yes".into()),
        ]
    );

    std::fs::write(&path, "# comment\nAuthorization=Bearer secret-value\nbad-line\n").unwrap();
    let error = export::load_otlp_headers_file(&path).unwrap_err();
    std::fs::remove_file(&path).unwrap();
    assert!(error.contains(":3:"), "{error}");
    assert!(!error.contains("secret-value"), "{error}");
    assert!(export::load_otlp_headers_file(Path::new("/nonexistent/otlp-headers")).is_err());
}

#[tokio::test]
async fn http_protobuf_export_loopback_exports_and_records_failures() {
    let collector = test_support::start_http_collector(200).await;
    let resolved = otlp_config(
        &format!("http://{}", collector.address),
        None,
        "svc-http",
        vec![("X-Test".into(), "yes".into())],
    )
    .validate()
    .unwrap();
    let tracer = export::OtlpTracer::start(resolved, false);
    tracer.record(pending_span(sample_span("one", 11, 21)));
    tracer.record(pending_span(sample_span("two", 31, 41)));
    tracer.flush(Duration::from_secs(5)).await;
    assert_eq!(tracer.exported_spans(), 2);
    assert_eq!(tracer.dropped_spans(), 0);
    assert_eq!(tracer.failed_exports(), 0);
    {
        let collected = collector
            .collected
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        assert_eq!(collected.spans.len(), 2);
        assert_eq!(collected.spans[0].name, "one");
        assert_eq!(collected.spans[1].name, "two");
        assert_eq!(collected.service_names, vec!["svc-http".to_owned()]);
        assert!(collected.headers.iter().any(|(name, value)| {
            name.eq_ignore_ascii_case("content-type") && value == "application/x-protobuf"
        }));
        assert!(collected
            .headers
            .iter()
            .any(|(name, value)| name.eq_ignore_ascii_case("x-test") && value == "yes"));
    }

    let failing = test_support::start_http_collector(500).await;
    let resolved = otlp_config(
        &format!("http://{}", failing.address),
        None,
        "svc-fail",
        Vec::new(),
    )
    .validate()
    .unwrap();
    let tracer = export::OtlpTracer::start(resolved, false);
    tracer.record(pending_span(sample_span("failed", 51, 61)));
    tracer.flush(Duration::from_secs(5)).await;
    assert_eq!(tracer.exported_spans(), 0);
    assert_eq!(tracer.failed_exports(), 1);
    assert_eq!(tracer.dropped_spans(), 0);
}

#[derive(Clone, Default)]
struct GrpcMockData {
    requests: usize,
    spans: Vec<proto::Span>,
    service_names: Vec<String>,
    headers: Vec<(String, String)>,
    frame_valid: bool,
    trailer_status: String,
}

#[derive(Clone)]
struct GrpcMockState {
    data: Arc<Mutex<GrpcMockData>>,
    grpc_status: String,
    http_status: u16,
    status_in_headers: bool,
}

async fn start_grpc_mock(
    grpc_status: &str,
    http_status: u16,
    status_in_headers: bool,
) -> (SocketAddr, Arc<Mutex<GrpcMockData>>) {
    let data = Arc::new(Mutex::new(GrpcMockData::default()));
    let state = GrpcMockState {
        data: data.clone(),
        grpc_status: grpc_status.to_owned(),
        http_status,
        status_in_headers,
    };
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    tokio::spawn(async move {
        while let Ok((stream, _)) = listener.accept().await {
            let state = state.clone();
            tokio::spawn(async move {
                let service = hyper::service::service_fn(
                    move |request: hyper::Request<Incoming>| {
                        let state = state.clone();
                        async move {
                            let (parts, body) = request.into_parts();
                            let collected = body
                                .collect()
                                .await
                                .map_err(|error| std::io::Error::other(error.to_string()))?;
                            let bytes = collected.to_bytes();
                            let mut mock = state
                                .data
                                .lock()
                                .unwrap_or_else(|error| error.into_inner());
                            mock.requests += 1;
                            mock.headers.extend(parts.headers.iter().filter_map(|(name, value)| {
                                value
                                    .to_str()
                                    .ok()
                                    .map(|value| (name.as_str().to_owned(), value.to_owned()))
                            }));
                            mock.trailer_status = state.grpc_status.clone();
                            let frame_valid = bytes.len() >= 5
                                && bytes[0] == 0
                                && u32::from_be_bytes([bytes[1], bytes[2], bytes[3], bytes[4]])
                                    as usize
                                    == bytes.len() - 5;
                            mock.frame_valid = frame_valid;
                            if frame_valid {
                                let payload = &bytes[5..];
                                let decoded = proto::ExportTraceServiceRequest::decode(payload)
                                    .map_err(|error| std::io::Error::other(error.to_string()))?;
                                for resource_spans in decoded.resource_spans {
                                    if let Some(resource) = resource_spans.resource {
                                        for attribute in resource.attributes {
                                            if attribute.key == "service.name"
                                                && let Some(proto::AnyValue {
                                                    value: Some(proto::any_value::Value::StringValue(value)),
                                                }) = attribute.value
                                            {
                                                mock.service_names.push(value);
                                            }
                                        }
                                    }
                                    for scope_spans in resource_spans.scope_spans {
                                        mock.spans.extend(scope_spans.spans);
                                    }
                                }
                            }
                            drop(mock);
                            let mut trailers = HeaderMap::new();
                            trailers.insert(
                                "grpc-status",
                                HeaderValue::from_str(&state.grpc_status).unwrap(),
                            );
                            let mut builder = hyper::Response::builder()
                                .status(StatusCode::from_u16(state.http_status).unwrap())
                                .header("content-type", "application/grpc");
                            if state.status_in_headers {
                                builder = builder.header("grpc-status", state.grpc_status.clone());
                            }
                            let body = Full::new(Bytes::new()).with_trailers(async move {
                                if state.status_in_headers {
                                    None
                                } else {
                                    Some(Ok(trailers))
                                }
                            });
                            builder
                                .body(body)
                                .map_err(|error| std::io::Error::other(error.to_string()))
                        }
                    },
                );
                let builder = hyper::server::conn::http2::Builder::new(TokioExecutor::new());
                let _ = builder
                    .serve_connection(TokioIo::new(stream), service)
                    .await;
            });
        }
    });
    (address, data)
}

#[tokio::test]
async fn grpc_export_loopback_verifies_frame_and_status() {
    let (address, data) = start_grpc_mock("0", 200, false).await;
    let resolved = otlp_config(
        &format!("grpc://{address}"),
        None,
        "svc-grpc",
        vec![("X-Grpc-Auth".into(), "token".into())],
    )
    .validate()
    .unwrap();
    assert_eq!(resolved.protocol, export::OtlpProtocol::Grpc);
    let tracer = export::OtlpTracer::start(resolved, false);
    tracer.record(pending_span(sample_span("grpc-one", 71, 81)));
    tracer.flush(Duration::from_secs(5)).await;
    assert_eq!(tracer.exported_spans(), 1);
    assert_eq!(tracer.failed_exports(), 0);
    {
        let mock = data.lock().unwrap_or_else(|error| error.into_inner());
        assert_eq!(mock.requests, 1);
        assert!(mock.frame_valid);
        assert_eq!(mock.spans.len(), 1);
        assert_eq!(mock.spans[0].name, "grpc-one");
        assert_eq!(mock.service_names, vec!["svc-grpc".to_owned()]);
        assert_eq!(mock.trailer_status, "0");
        assert!(mock.headers.iter().any(|(name, value)| {
            name.eq_ignore_ascii_case("content-type") && value == "application/grpc"
        }));
        assert!(mock
            .headers
            .iter()
            .any(|(name, value)| name.eq_ignore_ascii_case("te") && value == "trailers"));
        assert!(mock.headers.iter().any(|(name, value)| {
            name.eq_ignore_ascii_case("x-grpc-auth") && value == "token"
        }));
    }

    let (address, data) = start_grpc_mock("0", 200, true).await;
    let resolved = otlp_config(
        &format!("http://{address}"),
        Some(export::OtlpProtocol::Grpc),
        "svc-grpc-header",
        Vec::new(),
    )
    .validate()
    .unwrap();
    let tracer = export::OtlpTracer::start(resolved, false);
    tracer.record(pending_span(sample_span("grpc-header", 72, 82)));
    tracer.flush(Duration::from_secs(5)).await;
    assert_eq!(tracer.exported_spans(), 1);
    assert_eq!(tracer.failed_exports(), 0);
    assert_eq!(
        data.lock().unwrap_or_else(|error| error.into_inner()).spans[0].name,
        "grpc-header"
    );

    let (address, data) = start_grpc_mock("3", 200, false).await;
    let resolved = otlp_config(
        &format!("http://{address}"),
        Some(export::OtlpProtocol::Grpc),
        "svc-grpc-fail",
        Vec::new(),
    )
    .validate()
    .unwrap();
    let tracer = export::OtlpTracer::start(resolved, false);
    tracer.record(pending_span(sample_span("grpc-fail", 73, 83)));
    tracer.flush(Duration::from_secs(5)).await;
    assert_eq!(tracer.exported_spans(), 0);
    assert_eq!(tracer.failed_exports(), 1);
    assert_eq!(tracer.dropped_spans(), 0);
    assert_eq!(data.lock().unwrap_or_else(|error| error.into_inner()).requests, 1);
}

#[tokio::test]
async fn tracer_drops_spans_when_bounded_queue_fills() {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    tokio::spawn(async move {
        while let Ok((mut stream, _)) = listener.accept().await {
            tokio::spawn(async move {
                let mut buffer = [0u8; 4096];
                loop {
                    match stream.read(&mut buffer).await {
                        Ok(0) | Err(_) => break,
                        Ok(_) => continue,
                    }
                }
            });
        }
    });
    let resolved = otlp_config(
        &format!("http://{address}"),
        None,
        "svc-drop",
        Vec::new(),
    )
    .validate()
    .unwrap();
    let tracer = export::OtlpTracer::start(resolved, false);
    let span = sample_span("queued", 91, 101);
    for _ in 0..3001 {
        tracer.record(pending_span(span.clone()));
    }
    assert!(tracer.dropped_spans() > 0);
    assert_eq!(tracer.exported_spans(), 0);
}

#[test]
fn tracer_drops_spans_when_queue_byte_budget_exceeds_limit() {
    let resolved = otlp_config("http://collector.test:4318", None, "svc-bytes", Vec::new())
        .validate()
        .unwrap();
    let (tracer, _task) = export::OtlpTracer::prepare(resolved, false);
    let mut span = sample_span("byte-budget", 92, 102);
    let payload_bytes = export::MAX_QUEUE_BYTES / 2 + 1024;
    span.attributes.push(proto::kv_str("payload", "x".repeat(payload_bytes)));
    let span_bytes = span.encoded_len() + 64;
    assert!(span_bytes <= export::MAX_QUEUE_BYTES);
    assert!(2 * span_bytes > export::MAX_QUEUE_BYTES);
    tracer.record(pending_span(span.clone()));
    tracer.record(pending_span(span));
    assert_eq!(tracer.dropped_spans(), 1);
}

#[test]
fn truncate_json_preserves_valid_json_for_large_arrays() {
    let many_messages: Vec<Message> = (0..30_000)
        .map(|i| Message {
            role: Role::User,
            parts: vec![Part::Text(format!("msg-{i}"))],
            phase: None,
        })
        .collect();
    let (json_text, truncated) =
        content::serialize_input_messages(&Input::Conversation(many_messages));
    assert!(truncated);
    assert!(json_text.len() <= content::MAX_CONTENT_ATTR_BYTES);
    let parsed: serde_json::Value =
        serde_json::from_str(&json_text).expect("truncated message array must remain valid JSON");
    let items = parsed.as_array().unwrap();
    assert!(!items.is_empty());
    assert_eq!(items[0]["role"], "user");
    assert_eq!(items[0]["parts"][0]["type"], "text");
    assert_eq!(items[0]["parts"][0]["content"], "msg-0");
    assert_eq!(items[1]["parts"][0]["content"], "msg-1");
}

#[test]
fn truncate_json_limit_sub_two_bytes_empties_structures_but_keeps_literals() {
    let oversized_array = json!([1, 2, 3]);
    let oversized_object = json!({"content": "payload"});
    assert_eq!(
        content::truncate_json_with_limit(&oversized_array, 0),
        (String::new(), true)
    );
    assert_eq!(
        content::truncate_json_with_limit(&oversized_object, 0),
        (String::new(), true)
    );
    assert_eq!(
        content::truncate_json_with_limit(&oversized_array, 1),
        (String::new(), true)
    );
    assert_eq!(
        content::truncate_json_with_limit(&oversized_object, 1),
        (String::new(), true)
    );
    assert_eq!(
        content::truncate_json_with_limit(&json!(0), 1),
        ("0".to_owned(), false)
    );
}

#[test]
fn truncate_json_limit_bounds_multi_element_array_payload_truncation() {
    let value = json!([1, 2, {"content": "x".repeat(256)}]);
    let limit = 80;
    let (json_text, truncated) = content::truncate_json_with_limit(&value, limit);
    assert!(truncated);
    assert!(json_text.len() <= limit);
    let parsed: Value = serde_json::from_str(&json_text).unwrap();
    let items = parsed.as_array().unwrap();
    assert_eq!(items[0], json!(1));
    assert_eq!(items[1], json!(2));
    let content = items[2]["content"].as_str().unwrap();
    assert!(content.starts_with('x'));
    assert!(content.len() < 256);
}

#[test]
fn header_validation_rejects_non_ascii_and_leading_trailing_control_bytes() {
    assert!(export::validate_header_pair("Authorization", "Bearer \u{00e9}").is_err());
    let mut headers = Vec::new();
    assert!(export::upsert_otlp_header(&mut headers, "Authorization", "\tBearer tok").is_err());
    assert!(export::upsert_otlp_header(&mut headers, "Authorization", "Bearer tok\n").is_err());
    assert!(export::upsert_otlp_header(&mut headers, "Authorization", "Bearer tok\r").is_err());
    assert!(export::parse_otlp_header("Authorization=Bearer \u{00e9}").is_err());
    assert!(export::parse_otlp_header("Authorization=\tBearer tok").is_err());
    export::upsert_otlp_header(&mut headers, "Authorization", "  Bearer tok  ").unwrap();
    assert_eq!(headers, vec![("Authorization".into(), "Bearer tok".into())]);
}

#[test]
fn encoder_trace_summary_emits_timings_for_single_choice_and_omits_for_multi_choice() {
    use crate::server::protocol::{Encoder, PromptUsage};
    let make_encoder = |choices: usize| {
        Encoder::new(
            Protocol::Chat,
            "resp-1".into(),
            "model".into(),
            1,
            choices,
            vec![PromptUsage {
                tokens: 8,
                image_tokens: 0,
            }],
            Vec::new(),
            crate::server::inference::ToolChoice::Auto,
            true,
            false,
            serde_json::Value::Null,
        )
    };
    let timings = RequestTimings {
        first_step_ns: Some(1_000),
        first_token_ns: Some(2_000),
        last_token_ns: Some(3_000),
        offered_drafts: 4,
        accepted_drafts: 2,
    };
    let mut single = make_encoder(1);
    single.report_timings(0, timings);
    assert_eq!(single.trace_summary(false).timings, timings);

    let mut multi = make_encoder(2);
    multi.report_timings(0, timings);
    multi.report_timings(1, timings);
    assert_eq!(multi.trace_summary(false).timings, RequestTimings::default());
}

#[test]
fn default_capture_content_false_omits_message_and_tool_attributes() {
    let decoded = decoded_request(
        Input::Conversation(vec![Message {
            role: Role::User,
            parts: vec![Part::Text("secret prompt".into())],
            phase: None,
        }]),
        vec![sample_tool()],
        1,
    );
    let mut trace = ActiveRequestTrace::new(
        dummy_tracer(),
        Protocol::Chat,
        false,
        "/v1/chat/completions",
        "POST",
        Some(false),
        0,
        "served-model".into(),
        None,
    );
    assert!(!trace.capture_content());
    trace.set_request_details("req-redacted".into(), &decoded);
    let summary = TraceOutputSummary {
        choices: vec![TraceChoiceOutput {
            blocks: vec![TraceOutputBlock::Text("secret reply".into())],
            has_output: true,
            finish_reason: Some("stop"),
        }],
        prompt_tokens: 12,
        image_tokens: 0,
        output_tokens: 5,
        cached_tokens: 2,
        reasoning_tokens: 0,
        timings: RequestTimings {
            first_step_ns: Some(1_000_000),
            first_token_ns: Some(2_000_000),
            last_token_ns: Some(4_000_000),
            offered_drafts: 0,
            accepted_drafts: 0,
        },
    };
    let span = export::finalize_pending_span(trace.build_span(
        5_000_000,
        trace.start_unix_ns + 5_000_000,
        SpanOutcome {
            status: proto::Status {
                message: String::new(),
                code: proto::STATUS_CODE_UNSET,
            },
            finish_reasons: Some(vec!["stop".into()]),
            summary: Some(summary),
            http_status: 200,
            error_type: None,
            cancelled: false,
            completed: true,
        },
    ));
    assert_eq!(test_support::attr_string(&span, "gen_ai.input.messages"), None);
    assert_eq!(test_support::attr_string(&span, "gen_ai.output.messages"), None);
    assert_eq!(test_support::attr_string(&span, "gen_ai.tool.definitions"), None);
    assert_eq!(test_support::attr_i64(&span, "gen_ai.usage.input_tokens"), Some(12));
    assert_eq!(test_support::attr_i64(&span, "gen_ai.usage.output_tokens"), Some(5));
    assert!(test_support::attr_f64(&span, "gen_ai.server.time_to_first_token").is_some());
}

#[tokio::test]
async fn truncate_json_preserves_tool_schema_and_offloaded_output_export() {
    let big_tool = Tool {
        name: "huge".into(),
        namespace: None,
        namespace_description: None,
        description: "é🚀\"\\\n".repeat(160_000),
        parameters: json!({"type": "object", "properties": {"blob": {"description": "z".repeat(400_000)}}}),
        raw_parameters: None,
        declared_parameters: true,
        defer_loading: false,
        strict: false,
        custom: false,
        grammar: None,
    };
    let (tools_json, tools_truncated) = content::serialize_tool_definitions(&[big_tool]).unwrap();
    assert!(tools_truncated);
    assert!(tools_json.len() <= content::MAX_CONTENT_ATTR_BYTES);
    let parsed_tools: Value = serde_json::from_str(&tools_json).unwrap();
    assert_eq!(parsed_tools[0]["type"], "function");
    assert_eq!(parsed_tools[0]["name"], "huge");

    let collector = test_support::start_http_collector(200).await;
    let mut cfg = otlp_config(
        &format!("http://{}", collector.address),
        None,
        "svc-offload",
        Vec::new(),
    );
    cfg.capture_content = true;
    let tracer = export::OtlpTracer::start(cfg.validate().unwrap(), false);
    let mut trace = ActiveRequestTrace::new(
        tracer.clone(),
        Protocol::Chat,
        false,
        "/v1/chat/completions",
        "POST",
        Some(false),
        0,
        "served-model".into(),
        None,
    );
    trace.finish_ok(TraceOutputSummary {
        choices: vec![TraceChoiceOutput {
            blocks: vec![TraceOutputBlock::Text("x".repeat(content::MAX_CONTENT_ATTR_BYTES + 32))],
            has_output: true,
            finish_reason: Some("length"),
        }],
        prompt_tokens: 3,
        image_tokens: 0,
        output_tokens: 100,
        cached_tokens: 0,
        reasoning_tokens: 0,
        timings: RequestTimings::default(),
    });
    tracer.flush(Duration::from_secs(5)).await;
    let collected = collector
        .collected
        .lock()
        .unwrap_or_else(|error| error.into_inner());
    assert_eq!(collected.spans.len(), 1);
    let span = &collected.spans[0];
    let output_attr = test_support::attr_string(span, "gen_ai.output.messages").unwrap();
    assert!(output_attr.len() <= content::MAX_CONTENT_ATTR_BYTES);
    let parsed_output: Value = serde_json::from_str(output_attr).unwrap();
    assert_eq!(parsed_output[0]["role"], "assistant");
    assert_eq!(parsed_output[0]["finish_reason"], "length");
    assert_eq!(parsed_output[0]["parts"][0]["type"], "text");
    assert_eq!(
        test_support::attr_bool(span, "flare.trace.content_truncated"),
        Some(true)
    );
}

#[test]
fn encoder_trace_summary_omits_blocks_when_content_capture_disabled() {
    use crate::server::protocol::{Encoder, PromptUsage};
    let mut encoder = Encoder::new(
        Protocol::Chat,
        "resp-1".into(),
        "model".into(),
        1,
        1,
        vec![PromptUsage {
            tokens: 8,
            image_tokens: 0,
        }],
        Vec::new(),
        crate::server::inference::ToolChoice::Auto,
        true,
        false,
        serde_json::Value::Null,
    );
    encoder
        .apply(0, vec![Event::Content("answer".into())])
        .unwrap();
    encoder.finish(0, Termination::Eos, 7, 2, None).unwrap();
    let timings = RequestTimings {
        first_step_ns: Some(1_000),
        first_token_ns: Some(2_000),
        last_token_ns: Some(3_000),
        offered_drafts: 4,
        accepted_drafts: 2,
    };
    encoder.report_timings(0, timings);

    let redacted = encoder.trace_summary(false);
    assert_eq!(redacted.choices.len(), 1);
    assert!(redacted.choices[0].blocks.is_empty());
    assert!(redacted.choices[0].has_output);
    assert_eq!(redacted.choices[0].finish_reason, Some("stop"));
    assert_eq!(redacted.prompt_tokens, 8);
    assert_eq!(redacted.output_tokens, 7);
    assert_eq!(redacted.cached_tokens, 2);
    assert_eq!(redacted.timings, timings);

    let captured = encoder.trace_summary(true);
    assert_eq!(captured.choices.len(), 1);
    assert!(captured.choices[0].has_output);
    assert_eq!(captured.choices[0].blocks.len(), 1);
    assert!(matches!(
        &captured.choices[0].blocks[0],
        TraceOutputBlock::Text(text) if text == "answer"
    ));
}

#[test]
fn encoder_trace_summary_captures_compaction_summary_and_failure_usage() {
    use crate::server::protocol::{Encoder, PromptUsage};
    use crate::server::responses::CompactionCodec;
    let codec = Arc::new(CompactionCodec::from_seed([0x77; 32]));
    let mut encoder = Encoder::new(
        Protocol::Responses,
        "resp-compaction".into(),
        "model".into(),
        1,
        1,
        vec![PromptUsage {
            tokens: 40,
            image_tokens: 0,
        }],
        Vec::new(),
        crate::server::inference::ToolChoice::Auto,
        true,
        false,
        serde_json::Value::Null,
    );
    encoder.set_compaction(codec.clone());
    encoder
        .apply(
            0,
            vec![
                Event::Reasoning("draft".into()),
                Event::Content("  Distilled summary.  ".into()),
            ],
        )
        .unwrap();
    encoder.finish(0, Termination::Eos, 9, 32, None).unwrap();

    let redacted = encoder.trace_summary(false);
    assert!(redacted.choices[0].has_output);
    assert!(redacted.choices[0].blocks.is_empty());
    assert_eq!(redacted.choices[0].finish_reason, Some("stop"));
    assert_eq!(redacted.prompt_tokens, 40);
    assert_eq!(redacted.output_tokens, 9);
    assert_eq!(redacted.cached_tokens, 32);

    let captured = encoder.trace_summary(true);
    assert!(captured.choices[0].has_output);
    assert_eq!(captured.choices[0].blocks.len(), 1);
    assert!(matches!(
        &captured.choices[0].blocks[0],
        TraceOutputBlock::Text(text) if text == "Distilled summary."
    ));

    let mut failed = Encoder::new(
        Protocol::Responses,
        "resp-compaction-empty".into(),
        "model".into(),
        1,
        1,
        vec![PromptUsage {
            tokens: 40,
            image_tokens: 0,
        }],
        Vec::new(),
        crate::server::inference::ToolChoice::Auto,
        true,
        false,
        serde_json::Value::Null,
    );
    failed.set_compaction(codec);
    assert!(failed.finish(0, Termination::Eos, 5, 16, None).is_err());
    let summary = failed.trace_summary(true);
    assert!(!summary.choices[0].has_output);
    assert!(summary.choices[0].blocks.is_empty());
    assert_eq!(summary.output_tokens, 5);
    assert_eq!(summary.cached_tokens, 16);
}

#[test]
fn cancelled_partial_span_with_empty_blocks_emits_usage_without_output_content() {
    let mut trace = ActiveRequestTrace::new(
        dummy_tracer(),
        Protocol::Chat,
        false,
        "/v1/chat/completions",
        "POST",
        Some(false),
        0,
        "model".into(),
        None,
    );
    let partial = TraceOutputSummary {
        choices: vec![TraceChoiceOutput {
            blocks: Vec::new(),
            has_output: true,
            finish_reason: None,
        }],
        prompt_tokens: 5,
        image_tokens: 0,
        output_tokens: 1,
        cached_tokens: 0,
        reasoning_tokens: 0,
        timings: RequestTimings::default(),
    };
    let span = export::finalize_pending_span(trace.build_span(
        10_000,
        trace.start_unix_ns + 10_000,
        SpanOutcome {
            status: proto::Status {
                message: String::new(),
                code: proto::STATUS_CODE_UNSET,
            },
            finish_reasons: Some(vec!["cancelled".into()]),
            summary: Some(partial),
            http_status: 200,
            error_type: None,
            cancelled: true,
            completed: false,
        },
    ));
    assert_eq!(
        test_support::attr_i64(&span, "gen_ai.usage.input_tokens"),
        Some(5)
    );
    assert_eq!(
        test_support::attr_i64(&span, "gen_ai.usage.output_tokens"),
        Some(1)
    );
    assert_eq!(test_support::attr_string(&span, "gen_ai.output.messages"), None);

    // Zero token counters with `has_output = true` and empty `blocks` still emit usage via `has_output`.
    let mut zero_token_trace = ActiveRequestTrace::new(
        dummy_tracer(),
        Protocol::Chat,
        false,
        "/v1/chat/completions",
        "POST",
        Some(false),
        0,
        "model".into(),
        None,
    );
    let zero_token_partial = TraceOutputSummary {
        choices: vec![TraceChoiceOutput {
            blocks: Vec::new(),
            has_output: true,
            finish_reason: None,
        }],
        prompt_tokens: 0,
        image_tokens: 0,
        output_tokens: 0,
        cached_tokens: 0,
        reasoning_tokens: 0,
        timings: RequestTimings::default(),
    };
    let zero_token_span = export::finalize_pending_span(zero_token_trace.build_span(
        10_000,
        zero_token_trace.start_unix_ns + 10_000,
        SpanOutcome {
            status: proto::Status {
                message: String::new(),
                code: proto::STATUS_CODE_UNSET,
            },
            finish_reasons: Some(vec!["cancelled".into()]),
            summary: Some(zero_token_partial),
            http_status: 200,
            error_type: None,
            cancelled: true,
            completed: false,
        },
    ));
    assert_eq!(
        test_support::attr_i64(&zero_token_span, "gen_ai.usage.input_tokens"),
        Some(0)
    );
    assert_eq!(
        test_support::attr_i64(&zero_token_span, "gen_ai.usage.output_tokens"),
        Some(0)
    );
    assert_eq!(
        test_support::attr_string(&zero_token_span, "gen_ai.output.messages"),
        None
    );
}

#[test]
fn predecode_error_spans_omit_stream_attribute_while_decoded_spans_record_it() {
    let mut predecode = ActiveRequestTrace::new(
        dummy_tracer(),
        Protocol::Chat,
        false,
        "/v1/chat/completions",
        "POST",
        None,
        0,
        "model".into(),
        None,
    );
    let predecode_span = export::finalize_pending_span(predecode.build_span(
        10_000,
        predecode.start_unix_ns + 10_000,
        SpanOutcome {
            status: proto::Status {
                message: "malformed".into(),
                code: proto::STATUS_CODE_ERROR,
            },
            finish_reasons: None,
            summary: None,
            http_status: 400,
            error_type: Some("invalid_request"),
            cancelled: false,
            completed: false,
        },
    ));
    assert_eq!(test_support::attr_bool(&predecode_span, "flare.stream"), None);

    let mut decoded = decoded_request(
        Input::Conversation(vec![Message {
            role: Role::User,
            parts: vec![Part::Text("hello".into())],
            phase: None,
        }]),
        Vec::new(),
        1,
    );
    decoded.stream = false;
    let mut trace = ActiveRequestTrace::new(
        dummy_tracer(),
        Protocol::Chat,
        false,
        "/v1/chat/completions",
        "POST",
        Some(true),
        0,
        "model".into(),
        None,
    );
    trace.set_request_details("req-stream".into(), &decoded);
    let span = export::finalize_pending_span(trace.build_span(
        10_000,
        trace.start_unix_ns + 10_000,
        SpanOutcome {
            status: proto::Status {
                message: String::new(),
                code: proto::STATUS_CODE_UNSET,
            },
            finish_reasons: Some(vec!["stop".into()]),
            summary: Some(TraceOutputSummary::default()),
            http_status: 200,
            error_type: None,
            cancelled: false,
            completed: true,
        },
    ));
    assert_eq!(test_support::attr_bool(&span, "flare.stream"), Some(false));
}

#[test]
fn span_flags_propagate_sampling_and_remote_parent_context() {
    let mut headers = HeaderMap::new();
    headers.insert(
        "traceparent",
        HeaderValue::from_static(
            "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-03",
        ),
    );
    assert_eq!(context::extract_from_headers(&headers).unwrap().trace_flags, 0x03);

    let mut root = ActiveRequestTrace::new(
        dummy_tracer(),
        Protocol::Chat,
        false,
        "/v1/chat/completions",
        "POST",
        Some(false),
        0,
        "model".into(),
        None,
    );
    let root_span = export::finalize_pending_span(root.build_span(
        10_000,
        root.start_unix_ns + 10_000,
        SpanOutcome {
            status: proto::Status {
                message: String::new(),
                code: proto::STATUS_CODE_UNSET,
            },
            finish_reasons: Some(vec!["stop".into()]),
            summary: Some(TraceOutputSummary::default()),
            http_status: 200,
            error_type: None,
            cancelled: false,
            completed: true,
        },
    ));
    assert_eq!(root_span.flags, 0x101);

    for trace_flags in [0x00u8, 0x01, 0x03] {
        let incoming = context::IncomingTraceContext {
            trace_id: [7; 16],
            parent_span_id: [9; 8],
            trace_state: None,
            trace_flags,
        };
        let mut remote = ActiveRequestTrace::new(
            dummy_tracer(),
            Protocol::Chat,
            false,
            "/v1/chat/completions",
            "POST",
            Some(false),
            0,
            "model".into(),
            Some(&incoming),
        );
        let remote_span = export::finalize_pending_span(remote.build_span(
            10_000,
            remote.start_unix_ns + 10_000,
            SpanOutcome {
                status: proto::Status {
                    message: String::new(),
                    code: proto::STATUS_CODE_UNSET,
                },
                finish_reasons: Some(vec!["stop".into()]),
                summary: Some(TraceOutputSummary::default()),
                http_status: 200,
                error_type: None,
                cancelled: false,
                completed: true,
            },
        ));
        assert_eq!(
            remote_span.flags,
            0x300 | u32::from(trace_flags) | 0x01,
            "trace_flags {trace_flags:#04x}"
        );
    }
}

#[test]
fn otlp_trace_config_applies_server_json_fields_and_omits_unset_options() {
    let mut full = json!({});
    let config = export::OtlpTraceConfig {
        endpoint: "http://collector.test:4318".into(),
        protocol: Some(export::OtlpProtocol::HttpProtobuf),
        service_name: "svc".into(),
        headers: vec![("X-Test".into(), "yes".into())],
        capture_content: true,
    };
    config.apply_to_server_config(&mut full);
    assert_eq!(
        full["otlp_traces_endpoint"],
        json!("http://collector.test:4318")
    );
    assert_eq!(full["otlp_traces_protocol"], json!("http/protobuf"));
    assert_eq!(full["otlp_service_name"], json!("svc"));
    assert_eq!(full["otlp_traces_capture_content"], json!(true));
    assert_eq!(full["otlp_traces_headers"], json!({"X-Test": "yes"}));

    let mut minimal = json!({"preserved": "value"});
    otlp_config("http://collector.test:4318", None, "svc", Vec::new())
        .apply_to_server_config(&mut minimal);
    assert_eq!(
        minimal["otlp_traces_endpoint"],
        json!("http://collector.test:4318")
    );
    assert_eq!(minimal["otlp_service_name"], json!("svc"));
    assert_eq!(minimal["otlp_traces_capture_content"], json!(false));
    assert!(minimal.get("otlp_traces_protocol").is_none());
    assert!(minimal.get("otlp_traces_headers").is_none());
    assert_eq!(minimal["preserved"], json!("value"));
}

#[test]
fn data_uri_redaction_matches_scheme_case_insensitively() {
    let messages = vec![Message {
        role: Role::User,
        parts: vec![
            Part::Image("DATA:image/png;base64,QUJD".into()),
            Part::Image("Data:image/jpeg;base64,QUJDRA==".into()),
            Part::Image("dAtA:image/webp;base64,QUJD".into()),
            Part::Image("data".into()),
            Part::Image("é".into()),
            Part::Image("https://example.test/data:image.png".into()),
            Part::Video("DATA:video/mp4;base64,QUJDRA==".into()),
            Part::Video("https://example.test/clip.mp4".into()),
        ],
        phase: None,
    }];
    let (serialized, truncated) = content::serialize_input_messages(&Input::Conversation(messages));
    assert!(!truncated);
    assert!(!serialized.contains("QUJD"));
    let parsed: Value = serde_json::from_str(&serialized).unwrap();
    let parts = parsed[0]["parts"].as_array().unwrap();
    assert_eq!(parts[0]["type"], "blob");
    assert_eq!(parts[0]["modality"], "image");
    assert_eq!(parts[0]["mime_type"], "image/png");
    assert_eq!(parts[0]["size_bytes"], 3);
    assert_eq!(parts[1]["type"], "blob");
    assert_eq!(parts[1]["modality"], "image");
    assert_eq!(parts[1]["mime_type"], "image/jpeg");
    assert_eq!(parts[1]["size_bytes"], 4);
    assert_eq!(parts[2]["type"], "blob");
    assert_eq!(parts[2]["modality"], "image");
    assert_eq!(parts[2]["mime_type"], "image/webp");
    assert_eq!(parts[2]["size_bytes"], 3);
    assert_eq!(parts[3]["type"], "uri");
    assert_eq!(parts[3]["modality"], "image");
    assert_eq!(parts[3]["uri"], "data");
    assert_eq!(parts[4]["type"], "uri");
    assert_eq!(parts[4]["modality"], "image");
    assert_eq!(parts[4]["uri"], "é");
    assert_eq!(parts[5]["type"], "uri");
    assert_eq!(parts[5]["modality"], "image");
    assert_eq!(parts[5]["uri"], "https://example.test/data:image.png");
    assert_eq!(parts[6]["type"], "blob");
    assert_eq!(parts[6]["modality"], "video");
    assert_eq!(parts[6]["mime_type"], "video/mp4");
    assert_eq!(parts[6]["size_bytes"], 4);
    assert_eq!(parts[7]["type"], "uri");
    assert_eq!(parts[7]["modality"], "video");
    assert_eq!(parts[7]["uri"], "https://example.test/clip.mp4");
}

#[cfg(unix)]
mod tls_loopback_tests {
    use super::*;

    #[derive(Default)]
    struct TlsCollected {
        requests: usize,
        spans: Vec<proto::Span>,
        service_names: Vec<String>,
        headers: Vec<(String, String)>,
        alpn_protocols: Vec<Option<Vec<u8>>>,
        frame_valid: bool,
    }

    fn tls_server_and_roots(alpn: &[&[u8]]) -> (tokio_rustls::TlsAcceptor, rustls::RootCertStore) {
        let generated = selene_manager::testing::certificate();
        let cert = rustls_pki_types::CertificateDer::from(generated.cert.der().to_vec());
        let key = rustls_pki_types::PrivateKeyDer::try_from(
            generated.signing_key.serialize_der(),
        )
        .unwrap();
        let mut roots = rustls::RootCertStore::empty();
        roots.add(cert.clone()).unwrap();
        let provider = Arc::new(rustls::crypto::ring::default_provider());
        let mut server_config = rustls::ServerConfig::builder_with_provider(provider)
            .with_safe_default_protocol_versions()
            .unwrap()
            .with_no_client_auth()
            .with_single_cert(vec![cert], key)
            .unwrap();
        server_config.alpn_protocols = alpn.iter().map(|proto| proto.to_vec()).collect();
        (
            tokio_rustls::TlsAcceptor::from(Arc::new(server_config)),
            roots,
        )
    }

    fn record_decoded_request(
        state: &mut TlsCollected,
        payload: &[u8],
    ) -> std::io::Result<()> {
        let decoded = proto::ExportTraceServiceRequest::decode(payload)
            .map_err(|error| std::io::Error::other(error.to_string()))?;
        for resource_spans in decoded.resource_spans {
            if let Some(resource) = resource_spans.resource {
                for attribute in resource.attributes {
                    if attribute.key == "service.name"
                        && let Some(proto::AnyValue {
                            value: Some(proto::any_value::Value::StringValue(value)),
                        }) = attribute.value
                    {
                        state.service_names.push(value);
                    }
                }
            }
            for scope_spans in resource_spans.scope_spans {
                state.spans.extend(scope_spans.spans);
            }
        }
        Ok(())
    }

    async fn start_tls_collector(
        alpn: &[&[u8]],
        grpc: bool,
    ) -> (u16, rustls::RootCertStore, Arc<Mutex<TlsCollected>>) {
        let (acceptor, roots) = tls_server_and_roots(alpn);
        let collected = Arc::new(Mutex::new(TlsCollected::default()));
        let listener = tokio::net::TcpListener::bind("localhost:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        let collected_task = collected.clone();
        tokio::spawn(async move {
            while let Ok((stream, _)) = listener.accept().await {
                let acceptor = acceptor.clone();
                let collected = collected_task.clone();
                tokio::spawn(async move {
                    let Ok(tls_stream) = acceptor.accept(stream).await else {
                        return;
                    };
                    let negotiated = tls_stream
                        .get_ref()
                        .1
                        .alpn_protocol()
                        .map(|proto| proto.to_vec());
                    let use_h2 = grpc || negotiated.as_deref() == Some(b"h2");
                    let service = hyper::service::service_fn(
                        move |request: hyper::Request<Incoming>| {
                            let collected = collected.clone();
                            let negotiated = negotiated.clone();
                            async move {
                                let (parts, body) = request.into_parts();
                                let bytes = body
                                    .collect()
                                    .await
                                    .map_err(|error| std::io::Error::other(error.to_string()))?
                                    .to_bytes();
                                let mut state = collected
                                    .lock()
                                    .unwrap_or_else(|error| error.into_inner());
                                state.requests += 1;
                                state.alpn_protocols.push(negotiated);
                                state.headers.extend(parts.headers.iter().filter_map(
                                    |(name, value)| {
                                        value.to_str().ok().map(|value| {
                                            (name.as_str().to_owned(), value.to_owned())
                                        })
                                    },
                                ));
                                if grpc {
                                    let frame_valid = bytes.len() >= 5
                                        && bytes[0] == 0
                                        && u32::from_be_bytes([
                                            bytes[1], bytes[2], bytes[3], bytes[4],
                                        ]) as usize
                                            == bytes.len() - 5;
                                    state.frame_valid = frame_valid;
                                    if frame_valid {
                                        record_decoded_request(&mut state, &bytes[5..])?;
                                    }
                                } else {
                                    record_decoded_request(&mut state, bytes.as_ref())?;
                                }
                                drop(state);
                                let mut builder = hyper::Response::builder().status(StatusCode::OK);
                                if grpc {
                                    builder = builder.header("content-type", "application/grpc");
                                }
                                let body = Full::new(Bytes::new()).with_trailers(async move {
                                    if grpc {
                                        let mut trailers = HeaderMap::new();
                                        trailers.insert(
                                            "grpc-status",
                                            HeaderValue::from_static("0"),
                                        );
                                        Some(Ok(trailers))
                                    } else {
                                        None
                                    }
                                });
                                builder
                                    .body(body)
                                    .map_err(|error| std::io::Error::other(error.to_string()))
                            }
                        },
                    );
                    if use_h2 {
                        let _ = hyper::server::conn::http2::Builder::new(TokioExecutor::new())
                            .serve_connection(TokioIo::new(tls_stream), service)
                            .await;
                    } else {
                        let _ = hyper::server::conn::http1::Builder::new()
                            .serve_connection(TokioIo::new(tls_stream), service)
                            .await;
                    }
                });
            }
        });
        (port, roots, collected)
    }

    #[tokio::test]
    async fn https_http_protobuf_export_over_tls_supports_http1_and_http2() {
        for (alpn, expected_alpn, span_name) in [
            (&[&b"http/1.1"[..]][..], b"http/1.1".to_vec(), "https-h1"),
            (
                &[&b"h2"[..], &b"http/1.1"[..]][..],
                b"h2".to_vec(),
                "https-h2",
            ),
        ] {
            let (port, roots, collected) = start_tls_collector(alpn, false).await;
            let resolved = otlp_config(
                &format!("https://localhost:{port}/v1/traces"),
                None,
                "svc-https",
                vec![("Authorization".into(), "Bearer tls-token".into())],
            )
            .validate()
            .unwrap();
            assert_eq!(resolved.protocol, export::OtlpProtocol::HttpProtobuf);
            let tracer = export::OtlpTracer::start_with_root_certs(resolved, roots, false);
            tracer.record(pending_span(sample_span(span_name, 81, 91)));
            tracer.flush(Duration::from_secs(5)).await;
            assert_eq!(tracer.exported_spans(), 1);
            assert_eq!(tracer.failed_exports(), 0);
            let state = collected.lock().unwrap_or_else(|error| error.into_inner());
            assert_eq!(state.requests, 1);
            assert_eq!(state.alpn_protocols, vec![Some(expected_alpn)]);
            assert_eq!(state.spans.len(), 1);
            assert_eq!(state.spans[0].name, span_name);
            assert_eq!(state.service_names, vec!["svc-https".to_owned()]);
            assert!(state
                .headers
                .iter()
                .any(|(k, v)| k == "authorization" && v == "Bearer tls-token"));
        }
    }

    #[tokio::test]
    async fn grpcs_export_over_tls_enforces_h2_alpn_and_verifies_frame_and_status() {
        let (port, roots, collected) =
            start_tls_collector(&[b"h2", b"http/1.1"], true).await;
        let resolved = otlp_config(
            &format!("grpcs://localhost:{port}"),
            None,
            "svc-grpcs",
            vec![("X-Grpc-Tls".into(), "ok".into())],
        )
        .validate()
        .unwrap();
        assert_eq!(resolved.protocol, export::OtlpProtocol::Grpc);
        assert_eq!(resolved.uri.scheme_str(), Some("https"));
        let tracer = export::OtlpTracer::start_with_root_certs(resolved, roots, false);
        tracer.record(pending_span(sample_span("grpcs-one", 82, 92)));
        tracer.flush(Duration::from_secs(5)).await;
        assert_eq!(tracer.exported_spans(), 1);
        assert_eq!(tracer.failed_exports(), 0);
        {
            let state = collected.lock().unwrap_or_else(|error| error.into_inner());
            assert_eq!(state.requests, 1);
            assert_eq!(state.alpn_protocols, vec![Some(b"h2".to_vec())]);
            assert!(state.frame_valid);
            assert_eq!(state.spans.len(), 1);
            assert_eq!(state.spans[0].name, "grpcs-one");
            assert_eq!(state.service_names, vec!["svc-grpcs".to_owned()]);
            assert!(state
                .headers
                .iter()
                .any(|(k, v)| k == "x-grpc-tls" && v == "ok"));
        }

        // `grpcs://` advertises ALPN `h2` only and must fail when the peer offers only `http/1.1`.
        let (h1_port, h1_roots, h1_collected) = start_tls_collector(&[b"http/1.1"], true).await;
        let h1_resolved = otlp_config(
            &format!("grpcs://localhost:{h1_port}"),
            None,
            "svc-grpcs-h1",
            Vec::new(),
        )
        .validate()
        .unwrap();
        let h1_tracer = export::OtlpTracer::start_with_root_certs(h1_resolved, h1_roots, false);
        h1_tracer.record(pending_span(sample_span("grpcs-reject-h1", 83, 93)));
        h1_tracer.flush(Duration::from_secs(5)).await;
        assert_eq!(h1_tracer.exported_spans(), 0);
        assert_eq!(h1_tracer.failed_exports(), 1);
        assert_eq!(
            h1_collected
                .lock()
                .unwrap_or_else(|error| error.into_inner())
                .requests,
            0
        );

        // Untrusted TLS server certificates must fail verification instead of delivering spans.
        let (untrusted_port, _server_roots, untrusted_collected) =
            start_tls_collector(&[b"h2", b"http/1.1"], false).await;
        let (_other_acceptor, wrong_roots) = tls_server_and_roots(&[b"h2"]);
        let untrusted_resolved = otlp_config(
            &format!("https://localhost:{untrusted_port}/v1/traces"),
            None,
            "svc-untrusted",
            Vec::new(),
        )
        .validate()
        .unwrap();
        let untrusted_tracer =
            export::OtlpTracer::start_with_root_certs(untrusted_resolved, wrong_roots, false);
        untrusted_tracer.record(pending_span(sample_span("https-untrusted", 84, 94)));
        untrusted_tracer.flush(Duration::from_secs(5)).await;
        assert_eq!(untrusted_tracer.exported_spans(), 0);
        assert_eq!(untrusted_tracer.failed_exports(), 1);
        assert_eq!(
            untrusted_collected
                .lock()
                .unwrap_or_else(|error| error.into_inner())
                .requests,
            0
        );
    }
}
