/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

use super::proto;
use prost::Message;
use std::{
    net::SocketAddr,
    sync::{Arc, Mutex},
};

#[derive(Clone, Default)]
pub(crate) struct CollectedHttp {
    pub spans: Vec<proto::Span>,
    pub service_names: Vec<String>,
    pub headers: Vec<(String, String)>,
    pub requests: usize,
}

#[derive(Clone)]
struct CollectorState {
    collected: Arc<Mutex<CollectedHttp>>,
    status: u16,
}

pub(crate) struct HttpCollector {
    pub address: SocketAddr,
    pub collected: Arc<Mutex<CollectedHttp>>,
}

async fn collect_http(
    axum::extract::State(state): axum::extract::State<CollectorState>,
    request: axum::extract::Request,
) -> axum::http::StatusCode {
    let request_headers: Vec<(String, String)> = request
        .headers()
        .iter()
        .filter_map(|(name, value)| {
            value
                .to_str()
                .ok()
                .map(|value| (name.as_str().to_owned(), value.to_owned()))
        })
        .collect();
    let body = axum::body::to_bytes(request.into_body(), usize::MAX)
        .await
        .expect("mock collector failed to read request body");
    let decoded = proto::ExportTraceServiceRequest::decode(body.as_ref())
        .expect("mock collector received invalid protobuf");
    let mut collected = state
        .collected
        .lock()
        .unwrap_or_else(|error| error.into_inner());
    collected.requests += 1;
    collected.headers.extend(request_headers);
    for resource_spans in decoded.resource_spans {
        if let Some(resource) = resource_spans.resource {
            for attribute in resource.attributes {
                if attribute.key == "service.name"
                    && let Some(proto::AnyValue {
                        value: Some(proto::any_value::Value::StringValue(value)),
                    }) = attribute.value
                {
                    collected.service_names.push(value);
                }
            }
        }
        for scope_spans in resource_spans.scope_spans {
            collected.spans.extend(scope_spans.spans);
        }
    }
    axum::http::StatusCode::from_u16(state.status).unwrap_or(axum::http::StatusCode::OK)
}

pub(crate) async fn start_http_collector(status: u16) -> HttpCollector {
    let collected = Arc::new(Mutex::new(CollectedHttp::default()));
    let state = CollectorState {
        collected: collected.clone(),
        status,
    };
    let app = axum::Router::new()
        .route(
            "/v1/traces",
            axum::routing::post(collect_http),
        )
        .with_state(state);
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind mock HTTP collector");
    let address = listener.local_addr().expect("mock collector address");
    tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    HttpCollector { address, collected }
}

pub(crate) fn attr_value<'a>(
    span: &'a proto::Span,
    key: &str,
) -> Option<&'a proto::any_value::Value> {
    span.attributes
        .iter()
        .find(|attribute| attribute.key == key)?
        .value
        .as_ref()?
        .value
        .as_ref()
}

pub(crate) fn span_name(span: &proto::Span) -> &str {
    span.name.as_str()
}

pub(crate) fn span_trace_id(span: &proto::Span) -> Vec<u8> {
    span.trace_id.clone()
}

pub(crate) fn span_parent_span_id(span: &proto::Span) -> Vec<u8> {
    span.parent_span_id.clone()
}

pub(crate) fn span_trace_state(span: &proto::Span) -> &str {
    span.trace_state.as_str()
}

pub(crate) fn span_status_code(span: &proto::Span) -> Option<i32> {
    span.status.as_ref().map(|status| status.code)
}

pub(crate) fn span_status_message<'a>(span: &'a proto::Span) -> Option<&'a str> {
    span.status.as_ref().map(|status| status.message.as_str())
}

pub(crate) fn attr_string<'a>(span: &'a proto::Span, key: &str) -> Option<&'a str> {
    match attr_value(span, key) {
        Some(proto::any_value::Value::StringValue(value)) => Some(value.as_str()),
        _ => None,
    }
}

pub(crate) fn attr_bool(span: &proto::Span, key: &str) -> Option<bool> {
    match attr_value(span, key) {
        Some(proto::any_value::Value::BoolValue(value)) => Some(*value),
        _ => None,
    }
}

pub(crate) fn attr_i64(span: &proto::Span, key: &str) -> Option<i64> {
    match attr_value(span, key) {
        Some(proto::any_value::Value::IntValue(value)) => Some(*value),
        _ => None,
    }
}

pub(crate) fn attr_f64(span: &proto::Span, key: &str) -> Option<f64> {
    match attr_value(span, key) {
        Some(proto::any_value::Value::DoubleValue(value)) => Some(*value),
        _ => None,
    }
}

pub(crate) fn attr_strings(span: &proto::Span, key: &str) -> Option<Vec<String>> {
    match attr_value(span, key) {
        Some(proto::any_value::Value::ArrayValue(array)) => Some(
            array
                .values
                .iter()
                .filter_map(|value| match value.value.as_ref() {
                    Some(proto::any_value::Value::StringValue(item)) => Some(item.clone()),
                    _ => None,
                })
                .collect(),
        ),
        _ => None,
    }
}
