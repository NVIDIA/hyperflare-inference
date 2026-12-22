/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Request-lifecycle OTLP spans, W3C context propagation, and cancellation capture.

mod content;
mod context;
mod export;
mod proto;

pub(crate) use context::{IncomingTraceContext, extract_from_headers, resolve_trace_ids};
pub(crate) use export::{OtlpTracer, PendingSpan};
pub use export::{
    DEFAULT_OTLP_SERVICE_NAME, OtlpProtocol, OtlpTraceConfig, ResolvedOtlpConfig,
    load_otlp_headers_file, parse_otlp_protocol, upsert_otlp_header,
};

use super::observation;
use super::protocol::{Decoded, Protocol};
use super::runtime::RequestTimings;
use std::{
    sync::Arc,
    time::{SystemTime, UNIX_EPOCH},
};

#[derive(Clone, Debug)]
pub enum TraceOutputBlock {
    Text(String),
    Reasoning(String),
    ToolCall {
        id: String,
        name: String,
        arguments: String,
    },
}

#[derive(Clone, Debug)]
pub struct TraceChoiceOutput {
    pub blocks: Vec<TraceOutputBlock>,
    pub has_output: bool,
    pub finish_reason: Option<&'static str>,
}

#[derive(Clone, Debug, Default)]
pub struct TraceOutputSummary {
    pub choices: Vec<TraceChoiceOutput>,
    pub prompt_tokens: u64,
    pub image_tokens: u64,
    pub output_tokens: u64,
    pub cached_tokens: u64,
    pub reasoning_tokens: u64,
    pub timings: RequestTimings,
}

pub(crate) fn estimate_output_bytes(choices: &[TraceChoiceOutput]) -> usize {
    choices.iter().fold(0usize, |total, choice| {
        let blocks_bytes = choice.blocks.iter().fold(0usize, |bytes, block| {
            bytes.saturating_add(match block {
                TraceOutputBlock::Text(text) | TraceOutputBlock::Reasoning(text) => text.len(),
                TraceOutputBlock::ToolCall { id, name, arguments } => {
                    id.len().saturating_add(name.len()).saturating_add(arguments.len())
                }
            })
        });
        total
            .saturating_add(std::mem::size_of::<TraceChoiceOutput>())
            .saturating_add(
                choice
                    .blocks
                    .len()
                    .saturating_mul(std::mem::size_of::<TraceOutputBlock>()),
            )
            .saturating_add(blocks_bytes)
    })
}

pub struct SerializedTraceInput {
    pub input_messages: (String, bool),
    pub tool_definitions: Option<(String, bool)>,
}

pub fn serialize_request_input(decoded: &Decoded) -> SerializedTraceInput {
    SerializedTraceInput {
        input_messages: content::serialize_input_messages(&decoded.request.input),
        tool_definitions: content::serialize_tool_definitions(&decoded.request.tools),
    }
}

fn unix_now_ns() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos()
        .min(u64::MAX as u128) as u64
}

fn saturating_i64(value: u64) -> i64 {
    value.min(i64::MAX as u64) as i64
}

pub struct ActiveRequestTrace {
    tracer: Arc<export::OtlpTracer>,
    trace_id: [u8; 16],
    span_id: [u8; 8],
    parent_span_id: Option<[u8; 8]>,
    span_flags: u32,
    trace_state: String,
    start_unix_ns: u64,
    ingress_ns: u64,
    enqueue_ns: Option<u64>,
    protocol: Protocol,
    websocket: bool,
    route: String,
    method: String,
    stream: Option<bool>,
    request_id: Option<String>,
    requested_model: Option<String>,
    response_model: String,
    input_messages: Option<(String, bool)>,
    tool_definitions: Option<(String, bool)>,
    max_tokens: Option<u64>,
    temperature: Option<f64>,
    top_p: Option<f64>,
    top_k: Option<serde_json::Number>,
    frequency_penalty: Option<f64>,
    presence_penalty: Option<f64>,
    seed: Option<u64>,
    stop_sequences: Vec<String>,
    choice_count: usize,
    content_truncated: bool,
    finished: bool,
}

struct SpanOutcome<'a> {
    status: proto::Status,
    finish_reasons: Option<Vec<String>>,
    summary: Option<TraceOutputSummary>,
    http_status: u16,
    error_type: Option<&'a str>,
    cancelled: bool,
    completed: bool,
}

impl ActiveRequestTrace {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        tracer: Arc<export::OtlpTracer>,
        protocol: Protocol,
        websocket: bool,
        route: &str,
        method: &str,
        stream: Option<bool>,
        ingress_ns: u64,
        response_model: String,
        incoming: Option<&IncomingTraceContext>,
    ) -> Self {
        let (trace_id, span_id, parent_span_id, trace_state) = resolve_trace_ids(incoming);
        let span_flags = context::span_flags(incoming);
        Self {
            tracer,
            trace_id,
            span_id,
            parent_span_id,
            span_flags,
            trace_state,
            start_unix_ns: unix_now_ns(),
            ingress_ns,
            enqueue_ns: None,
            protocol,
            websocket,
            route: route.to_owned(),
            method: method.to_owned(),
            stream,
            request_id: None,
            requested_model: None,
            response_model,
            input_messages: None,
            tool_definitions: None,
            max_tokens: None,
            temperature: None,
            top_p: None,
            top_k: None,
            frequency_penalty: None,
            presence_penalty: None,
            seed: None,
            stop_sequences: Vec::new(),
            choice_count: 0,
            content_truncated: false,
            finished: false,
        }
    }

    #[cfg(test)]
    pub fn set_request_details(&mut self, request_id: String, decoded: &Decoded) {
        let serialized = self
            .tracer
            .capture_content()
            .then(|| serialize_request_input(decoded));
        self.set_request_details_with_serialized(request_id, decoded, serialized);
    }

    pub fn capture_content(&self) -> bool {
        self.tracer.capture_content()
    }

    pub fn set_request_details_with_serialized(
        &mut self,
        request_id: String,
        decoded: &Decoded,
        serialized: Option<SerializedTraceInput>,
    ) {
        self.request_id = Some(request_id);
        self.stream = Some(decoded.stream);
        self.requested_model = decoded.requested_model.clone();
        if let Some(serialized) = serialized {
            let (input_json, input_truncated) = serialized.input_messages;
            self.input_messages = Some((input_json, input_truncated));
            self.content_truncated |= input_truncated;
            if let Some((tools_json, tools_truncated)) = serialized.tool_definitions {
                self.tool_definitions = Some((tools_json, tools_truncated));
                self.content_truncated |= tools_truncated;
            }
        }
        let options = &decoded.request.options;
        self.max_tokens = options.output_limit;
        self.temperature = options.sampling.temperature;
        self.top_p = options.sampling.top_p;
        self.top_k = options.sampling.top_k.clone();
        self.frequency_penalty = options.sampling.frequency_penalty;
        self.presence_penalty = options.sampling.presence_penalty;
        self.seed = options.sampling.seed;
        self.stop_sequences = options.stops.clone();
        self.choice_count = decoded.request.choices;
    }

    pub fn set_enqueue_ns(&mut self, enqueue_ns: u64) {
        self.enqueue_ns = Some(enqueue_ns);
    }

    pub fn is_finished(&self) -> bool {
        self.finished
    }

    pub fn finish_ok(&mut self, summary: TraceOutputSummary) {
        if self.finished {
            return;
        }
        let end_ns = observation::monotonic_ns();
        let end_unix_ns = self
            .start_unix_ns
            .saturating_add(end_ns.saturating_sub(self.ingress_ns));
        let mut finish_reasons: Vec<String> = summary
            .choices
            .iter()
            .filter_map(|choice| choice.finish_reason.map(str::to_owned))
            .collect();
        if finish_reasons.is_empty() {
            finish_reasons.push("stop".into());
        }
        let outcome = SpanOutcome {
            status: proto::Status {
                message: String::new(),
                code: proto::STATUS_CODE_UNSET,
            },
            finish_reasons: Some(finish_reasons),
            summary: Some(summary),
            http_status: self.response_status(),
            error_type: None,
            cancelled: false,
            completed: true,
        };
        let span = self.build_span(end_ns, end_unix_ns, outcome);
        self.tracer.record(span);
        self.finished = true;
    }

    pub fn finish_error(
        &mut self,
        http_status: u16,
        error_type: &str,
        message: &str,
        partial: Option<TraceOutputSummary>,
    ) {
        if self.finished {
            return;
        }
        let end_ns = observation::monotonic_ns();
        let end_unix_ns = self
            .start_unix_ns
            .saturating_add(end_ns.saturating_sub(self.ingress_ns));
        let finish_reasons = partial.as_ref().and_then(|summary| {
            let reasons: Vec<String> = summary
                .choices
                .iter()
                .filter_map(|choice| choice.finish_reason.map(str::to_owned))
                .collect();
            (!reasons.is_empty()).then_some(reasons)
        });
        let outcome = SpanOutcome {
            status: proto::Status {
                message: message.to_owned(),
                code: proto::STATUS_CODE_ERROR,
            },
            finish_reasons,
            summary: partial,
            http_status,
            error_type: Some(error_type),
            cancelled: false,
            completed: false,
        };
        let span = self.build_span(end_ns, end_unix_ns, outcome);
        self.tracer.record(span);
        self.finished = true;
    }

    pub fn finish_cancelled(&mut self, partial: TraceOutputSummary) {
        if self.finished {
            return;
        }
        let end_ns = observation::monotonic_ns();
        let end_unix_ns = self
            .start_unix_ns
            .saturating_add(end_ns.saturating_sub(self.ingress_ns));
        let outcome = SpanOutcome {
            status: proto::Status {
                message: String::new(),
                code: proto::STATUS_CODE_UNSET,
            },
            finish_reasons: Some(vec!["cancelled".into()]),
            summary: Some(partial),
            http_status: self.response_status(),
            error_type: None,
            cancelled: true,
            completed: false,
        };
        let span = self.build_span(end_ns, end_unix_ns, outcome);
        self.tracer.record(span);
        self.finished = true;
    }

    fn response_status(&self) -> u16 {
        if self.websocket { 101 } else { 200 }
    }

    fn protocol_name(&self) -> &'static str {
        match self.protocol {
            Protocol::Chat => "chat",
            Protocol::Completions => "completions",
            Protocol::Messages => "messages",
            Protocol::Responses if self.websocket => "responses_websocket",
            Protocol::Responses => "responses",
        }
    }

    fn build_span(
        &mut self,
        end_ns: u64,
        end_unix_ns: u64,
        outcome: SpanOutcome<'_>,
    ) -> PendingSpan {
        let operation = if self.protocol == Protocol::Completions {
            "text_completion"
        } else {
            "chat"
        };
        let span_name = format!("{operation} {}", self.response_model);
        let mut attributes = Vec::new();
        attributes.push(proto::kv_str("gen_ai.provider.name", "flare"));
        attributes.push(proto::kv_str("gen_ai.system", "flare"));
        attributes.push(proto::kv_str("gen_ai.operation.name", operation));
        attributes.push(proto::kv_str(
            "gen_ai.request.model",
            self.requested_model
                .as_deref()
                .unwrap_or(self.response_model.as_str()),
        ));
        attributes.push(proto::kv_str(
            "gen_ai.response.model",
            self.response_model.as_str(),
        ));
        if let Some(request_id) = &self.request_id {
            attributes.push(proto::kv_str("gen_ai.response.id", request_id.as_str()));
        }
        if let Some(reasons) = &outcome.finish_reasons {
            if !reasons.is_empty() {
                attributes.push(proto::kv_str_array("gen_ai.response.finish_reasons", reasons));
            }
        }
        let mut content_truncated = self.content_truncated;
        let mut output_choices = None;
        if let Some(summary) = outcome.summary {
            let prompt_tokens = summary.prompt_tokens;
            let image_tokens = summary.image_tokens;
            let output_tokens = summary.output_tokens;
            let cached_tokens = summary.cached_tokens;
            let reasoning_tokens = summary.reasoning_tokens;
            let timings = summary.timings;
            let has_choice_output = summary
                .choices
                .iter()
                .any(|choice| choice.has_output || !choice.blocks.is_empty());
            let has_usage = outcome.completed
                || prompt_tokens > 0
                || output_tokens > 0
                || image_tokens > 0
                || cached_tokens > 0
                || reasoning_tokens > 0
                || has_choice_output;
            if has_usage {
                attributes.push(proto::kv_i64(
                    "gen_ai.usage.input_tokens",
                    saturating_i64(prompt_tokens),
                ));
                attributes.push(proto::kv_i64(
                    "gen_ai.usage.output_tokens",
                    saturating_i64(output_tokens),
                ));
                if cached_tokens > 0 {
                    attributes.push(proto::kv_i64(
                        "gen_ai.usage.cache_read.input_tokens",
                        saturating_i64(cached_tokens),
                    ));
                    attributes.push(proto::kv_i64(
                        "flare.cache.reused_prompt_tokens",
                        saturating_i64(cached_tokens),
                    ));
                }
                if reasoning_tokens > 0 {
                    attributes.push(proto::kv_i64(
                        "gen_ai.usage.reasoning_tokens",
                        saturating_i64(reasoning_tokens),
                    ));
                }
                if image_tokens > 0 {
                    attributes.push(proto::kv_i64(
                        "flare.usage.image_tokens",
                        saturating_i64(image_tokens),
                    ));
                }
            }
            let include_output = outcome.completed || has_choice_output;
            if include_output && self.tracer.capture_content() {
                output_choices = Some(summary.choices);
            }
            if let Some(first_token_ns) = timings.first_token_ns {
                if first_token_ns >= self.ingress_ns {
                    let seconds = (first_token_ns - self.ingress_ns) as f64 / 1_000_000_000.0;
                    attributes.push(proto::kv_f64(
                        "gen_ai.server.time_to_first_token",
                        seconds,
                    ));
                }
            }
            if let (Some(first_step_ns), Some(enqueue_ns)) =
                (timings.first_step_ns, self.enqueue_ns)
            {
                if first_step_ns >= enqueue_ns {
                    attributes.push(proto::kv_f64(
                        "flare.timing.queue_ms",
                        (first_step_ns - enqueue_ns) as f64 / 1_000_000.0,
                    ));
                }
            }
            let prompt_ms = match (timings.first_token_ns, timings.first_step_ns) {
                (Some(first_token_ns), Some(first_step_ns)) if first_token_ns >= first_step_ns => {
                    let milliseconds = (first_token_ns - first_step_ns) as f64 / 1_000_000.0;
                    attributes.push(proto::kv_f64("flare.timing.prompt_ms", milliseconds));
                    Some(milliseconds)
                }
                _ => None,
            };
            let decode_ms = match (timings.last_token_ns, timings.first_token_ns) {
                (Some(last_token_ns), Some(first_token_ns)) if last_token_ns >= first_token_ns => {
                    let milliseconds = (last_token_ns - first_token_ns) as f64 / 1_000_000.0;
                    attributes.push(proto::kv_f64("flare.timing.decode_ms", milliseconds));
                    Some(milliseconds)
                }
                _ => None,
            };
            if let Some(prompt_ms) = prompt_ms {
                let uncached = prompt_tokens.saturating_sub(cached_tokens);
                if prompt_ms > 0.0 && uncached > 0 {
                    let rate = uncached as f64 * 1000.0 / prompt_ms;
                    if rate.is_finite() {
                        attributes.push(proto::kv_f64(
                            "flare.timing.prompt_tokens_per_second",
                            rate,
                        ));
                    }
                }
            }
            if let Some(decode_ms) = decode_ms {
                let intervals = output_tokens.saturating_sub(1);
                if decode_ms > 0.0 && intervals > 0 {
                    let rate = intervals as f64 * 1000.0 / decode_ms;
                    if rate.is_finite() {
                        attributes.push(proto::kv_f64(
                            "flare.timing.decode_tokens_per_second",
                            rate,
                        ));
                    }
                }
            }
            if timings.offered_drafts > 0 {
                attributes.push(proto::kv_i64(
                    "flare.speculation.draft_tokens",
                    saturating_i64(timings.offered_drafts),
                ));
                attributes.push(proto::kv_i64(
                    "flare.speculation.accepted_tokens",
                    saturating_i64(timings.accepted_drafts),
                ));
            }
        }
        attributes.push(proto::kv_f64(
            "flare.timing.total_ms",
            end_ns.saturating_sub(self.ingress_ns) as f64 / 1_000_000.0,
        ));
        if let Some(max_tokens) = self.max_tokens {
            attributes.push(proto::kv_i64(
                "gen_ai.request.max_tokens",
                saturating_i64(max_tokens),
            ));
        }
        if let Some(temperature) = self.temperature {
            attributes.push(proto::kv_f64("gen_ai.request.temperature", temperature));
        }
        if let Some(top_p) = self.top_p {
            attributes.push(proto::kv_f64("gen_ai.request.top_p", top_p));
        }
        if let Some(top_k) = &self.top_k {
            if let Some(value) = top_k.as_i64() {
                attributes.push(proto::kv_i64("gen_ai.request.top_k", value));
            }
        }
        if let Some(frequency_penalty) = self.frequency_penalty {
            attributes.push(proto::kv_f64(
                "gen_ai.request.frequency_penalty",
                frequency_penalty,
            ));
        }
        if let Some(presence_penalty) = self.presence_penalty {
            attributes.push(proto::kv_f64(
                "gen_ai.request.presence_penalty",
                presence_penalty,
            ));
        }
        if let Some(seed) = self.seed {
            attributes.push(proto::kv_i64(
                "gen_ai.request.seed",
                i64::try_from(seed).unwrap_or(i64::MAX),
            ));
        }
        if !self.stop_sequences.is_empty() {
            attributes.push(proto::kv_str_array(
                "gen_ai.request.stop_sequences",
                &self.stop_sequences,
            ));
        }
        if self.choice_count > 1 {
            attributes.push(proto::kv_i64(
                "gen_ai.request.choice.count",
                i64::try_from(self.choice_count).unwrap_or(i64::MAX),
            ));
        }
        if let Some((input_json, truncated)) = self.input_messages.take() {
            attributes.push(proto::kv_str("gen_ai.input.messages", input_json));
            content_truncated |= truncated;
        }
        if let Some((tools_json, truncated)) = self.tool_definitions.take() {
            attributes.push(proto::kv_str("gen_ai.tool.definitions", tools_json));
            content_truncated |= truncated;
        }
        attributes.push(proto::kv_str("http.request.method", self.method.as_str()));
        attributes.push(proto::kv_str("url.path", self.route.as_str()));
        attributes.push(proto::kv_i64(
            "http.response.status_code",
            i64::from(outcome.http_status),
        ));
        attributes.push(proto::kv_str("flare.protocol", self.protocol_name()));
        if let Some(stream) = self.stream {
            attributes.push(proto::kv_bool("flare.stream", stream));
        }
        if content_truncated {
            attributes.push(proto::kv_bool("flare.trace.content_truncated", true));
        }
        if outcome.cancelled {
            attributes.push(proto::kv_bool("flare.cancelled", true));
        }
        if let Some(error_type) = outcome.error_type {
            attributes.push(proto::kv_str("error.type", error_type));
        }
        let span = proto::Span {
            trace_id: self.trace_id.to_vec(),
            span_id: self.span_id.to_vec(),
            trace_state: self.trace_state.clone(),
            parent_span_id: self
                .parent_span_id
                .map(|parent| parent.to_vec())
                .unwrap_or_default(),
            name: span_name,
            kind: proto::SPAN_KIND_SERVER,
            start_time_unix_nano: self.start_unix_ns,
            end_time_unix_nano: end_unix_ns,
            attributes,
            dropped_attributes_count: 0,
            status: Some(outcome.status),
            flags: self.span_flags,
        };
        PendingSpan {
            span,
            output_choices,
            content_truncated,
        }
    }
}

impl Drop for ActiveRequestTrace {
    fn drop(&mut self) {
        if self.finished {
            return;
        }
        let end_ns = observation::monotonic_ns();
        let end_unix_ns = self
            .start_unix_ns
            .saturating_add(end_ns.saturating_sub(self.ingress_ns));
        let outcome = SpanOutcome {
            status: proto::Status {
                message: String::new(),
                code: proto::STATUS_CODE_UNSET,
            },
            finish_reasons: Some(vec!["cancelled".into()]),
            summary: None,
            http_status: self.response_status(),
            error_type: None,
            cancelled: true,
            completed: false,
        };
        let span = self.build_span(end_ns, end_unix_ns, outcome);
        self.tracer.record(span);
        self.finished = true;
    }
}

#[cfg(test)]
mod tests;

#[cfg(test)]
pub(crate) mod test_support;
