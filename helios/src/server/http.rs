/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

use super::protocol::{Encoder, Frame, PromptUsage, Protocol};
use super::responses::CachedResponse;
use super::*;
use futures_util::{Stream, StreamExt};
use std::{borrow::Cow, io::Read, pin::Pin, task::Poll};

pub(super) fn error(
    protocol: Protocol,
    status: StatusCode,
    message: impl std::fmt::Display,
) -> Response {
    (status, Json(protocol.error(status, message))).into_response()
}
pub(super) fn previous_response_not_found_body(id: &str) -> Value {
    json!({
        "error": {
            "type": "invalid_request_error",
            "message": format!("Previous response with id '{id}' not found."),
            "param": "previous_response_id",
            "code": "previous_response_not_found",
        }
    })
}
pub(super) fn failure_body(state: &HttpState, protocol: Protocol, failure: Error) -> (StatusCode, Value) {
    let mut body = protocol.failure(&failure);
    let (status, message) = rejection_details(state, failure);
    body["error"]["message"] = message.into();
    (status, body)
}
fn failure_response(state: &HttpState, protocol: Protocol, failure: Error) -> Response {
    let (status, body) = failure_body(state, protocol, failure);
    (status, Json(body)).into_response()
}
fn rejection(
    state: &HttpState,
    protocol: Protocol,
    id: &str,
    stage: &str,
    failure: Error,
) -> Response {
    if state.log_to_stderr { log_failure(id, stage, &failure); }
    with_request_id(failure_response(state, protocol, failure), id)
}
fn with_request_id(mut response: Response, id: &str) -> Response {
    response
        .headers_mut()
        .insert("x-request-id", id.parse().unwrap());
    response
}
pub(super) fn log_failure(id: &str, stage: &str, failure: &Error) {
    if super::dashboard::is_visible() {
        return;
    }
    eprintln!("{}", failure_log(SystemTime::now(), id, stage, failure));
}
fn failure_log(at: SystemTime, id: &str, stage: &str, failure: &Error) -> String {
    format!(
        "[{}] request_id={id} stage={stage} code={} message={:?}",
        httpdate::fmt_http_date(at),
        error_code(failure),
        failure.to_string(),
    )
}

fn rejection_details(state: &HttpState, failure: Error) -> (StatusCode, String) {
    let hint = match &failure {
        Error::Admission(AdmissionError::Context(_)) => &state.context_hint,
        Error::Admission(AdmissionError::Capacity(_)) => &state.capacity_hint,
        _ => "",
    };
    let message = if hint.is_empty() {
        failure.to_string()
    } else {
        format!("{failure}; {hint}")
    };
    (status(&failure), message)
}
pub(super) type DecodedJsonBody<'a> = std::result::Result<(Value, Cow<'a, [u8]>), (StatusCode, String)>;

pub(super) fn decode_json_body<'a>(bytes: &'a [u8], encoding: &str, limit: usize) -> DecodedJsonBody<'a> {
    let invalid = |e: std::io::Error| {
        (
            StatusCode::BAD_REQUEST,
            format!("invalid compressed request: {e}"),
        )
    };
    let too_large = || {
        (
            StatusCode::PAYLOAD_TOO_LARGE,
            "decoded request exceeds body limit".into(),
        )
    };
    let reader: Option<Box<dyn Read + '_>> = match encoding {
        name if name.is_empty() || name.eq_ignore_ascii_case("identity") => None,
        name if name.eq_ignore_ascii_case("gzip") => {
            Some(Box::new(flate2::read::MultiGzDecoder::new(bytes)))
        }
        name if name.eq_ignore_ascii_case("deflate") => {
            Some(Box::new(flate2::read::ZlibDecoder::new(bytes)))
        }
        name if name.eq_ignore_ascii_case("br") => {
            Some(Box::new(brotli::Decompressor::new(bytes, 4096)))
        }
        name if name.eq_ignore_ascii_case("zstd") => {
            let mut reader = zstd::stream::read::Decoder::new(bytes).map_err(invalid)?;
            reader.window_log_max(25).map_err(invalid)?;
            Some(Box::new(reader))
        }
        _ => {
            return Err((
                StatusCode::UNSUPPORTED_MEDIA_TYPE,
                "unsupported Content-Encoding".into(),
            ));
        }
    };
    let decoded = match reader {
        None => {
            if bytes.len() > limit {
                return Err(too_large());
            }
            Cow::Borrowed(bytes)
        }
        Some(reader) => {
            let mut buf = Vec::with_capacity(bytes.len().min(limit));
            reader
                .take((limit as u64).saturating_add(1))
                .read_to_end(&mut buf)
                .map_err(invalid)?;
            if buf.len() > limit {
                return Err(too_large());
            }
            Cow::Owned(buf)
        }
    };
    let body = serde_json::from_slice(&decoded).map_err(|e| {
        (
            StatusCode::BAD_REQUEST,
            format!("invalid JSON request: {e}"),
        )
    })?;
    Ok((body, decoded))
}

pub(super) fn decode_body(
    bytes: &[u8],
    encoding: &str,
    limit: usize,
) -> std::result::Result<Value, (StatusCode, String)> {
    decode_json_body(bytes, encoding, limit).map(|(body, _)| body)
}

fn decode_and_splice_request(
    protocol: Protocol,
    bytes: &[u8],
    encoding: &str,
    limit: usize,
    count: bool,
    decode_options: protocol::DecodeOptions,
    is_websocket: bool,
    ws_local_cache: Option<Arc<CachedResponse>>,
    responses: &super::responses::ResponseStore,
) -> std::result::Result<
    (
        protocol::Decoded,
        Vec<inference::Message>,
        Vec<inference::Tool>,
        Option<Arc<crate::frontend::RenderedPrefix>>,
    ),
    PreparationError,
> {
    let (body, decoded_bytes) = decode_json_body(bytes, encoding, limit)
        .map_err(|(status, message)| PreparationError::Http(status, message))?;
    let mut previous_cache = None;
    if protocol == Protocol::Responses {
        if let Some(Value::String(prev_id)) = body.get("previous_response_id") {
            if !prev_id.is_empty() {
                let found = ws_local_cache
                    .as_ref()
                    .filter(|entry| entry.id == prev_id.as_str())
                    .cloned()
                    .or_else(|| responses.get(prev_id.as_str()))
                    .ok_or_else(|| PreparationError::PreviousResponseNotFound(prev_id.clone()))?;
                previous_cache = Some(found);
            }
        }
    }
    let prior_tools = previous_cache
        .as_deref()
        .map_or(&[][..], |found| found.discovered_tools.as_slice());
    let mut decoded = protocol::decode_with_options_and_prior(
        protocol,
        body,
        count,
        decode_options,
        prior_tools,
        Some(responses.compaction().as_ref()),
    )
    .map_err(preparation_error)?;
    let own_tools = &mut decoded.request.tools[..decoded.own_tool_count];
    if own_tools.iter().any(|tool| tool.strict) {
        protocol::attach_raw_strict_tool_parameters(
            protocol,
            &decoded_bytes,
            own_tools,
            decode_options,
        )
        .map_err(preparation_error)?;
    }
    let mut canonical_conversation = Vec::new();
    let mut canonical_discovered_tools = Vec::new();
    let mut previous_prefix = None;
    let capture_state = protocol == Protocol::Responses && (is_websocket || decoded.store);
    if capture_state && !decoded.discovered_tool_names.is_empty() {
        let by_name: std::collections::HashMap<String, &inference::Tool> = decoded
            .request
            .tools
            .iter()
            .map(|tool| (tool.native_name(), tool))
            .collect();
        for name in &decoded.discovered_tool_names {
            if let Some(tool) = by_name.get(name) {
                canonical_discovered_tools.push((*tool).clone());
            }
        }
    }
    if let Some(found) = previous_cache {
        let delta = match std::mem::replace(
            &mut decoded.request.input,
            inference::Input::Conversation(Vec::new()),
        ) {
            inference::Input::Conversation(messages) => messages,
            inference::Input::Raw(_) => unreachable!(),
        };
        let (canonical, full) = splice_responses_conversation(
            decoded.instructions.as_deref(),
            &found.conversation,
            delta,
        );
        canonical_conversation = canonical;
        decoded.request.input = inference::Input::Conversation(full);
        previous_prefix = found.prefix.clone();
        decoded.request.validate().map_err(preparation_error)?;
    } else if capture_state {
        if let inference::Input::Conversation(messages) = &decoded.request.input {
            let skip = usize::from(decoded.instructions.is_some());
            canonical_conversation = messages.get(skip..).unwrap_or(&[]).to_vec();
        }
    }
    if protocol == Protocol::Responses
        && decoded.compaction
        && let inference::Input::Conversation(messages) = &mut decoded.request.input
    {
        messages.push(responses::compaction_summarization_message());
    }
    Ok((
        decoded,
        canonical_conversation,
        canonical_discovered_tools,
        previous_prefix,
    ))
}

#[cfg(test)]
fn decode_request(
    protocol: Protocol,
    bytes: &[u8],
    encoding: &str,
    limit: usize,
    count: bool,
    decode_options: protocol::DecodeOptions,
) -> std::result::Result<protocol::Decoded, PreparationError> {
    let responses = super::responses::ResponseStore::default();
    decode_and_splice_request(
        protocol,
        bytes,
        encoding,
        limit,
        count,
        decode_options,
        false,
        None,
        &responses,
    )
    .map(|(decoded, _, _, _)| decoded)
}
pub(super) enum PreparationError {
    Http(StatusCode, String),
    Failure(Error),
    PreviousResponseNotFound(String),
}

impl PreparationError {
    pub(super) fn into_http_parts(self, state: &HttpState, protocol: Protocol) -> (StatusCode, Value) {
        match self {
            Self::Http(status, message) => (status, protocol.error(status, message)),
            Self::Failure(failure) => failure_body(state, protocol, failure),
            Self::PreviousResponseNotFound(id) => {
                (StatusCode::BAD_REQUEST, previous_response_not_found_body(&id))
            }
        }
    }
}

pub(super) fn preparation_error(error: Error) -> PreparationError {
    match error {
        Error::Admission(AdmissionError::Invalid(_)) => {
            PreparationError::Http(StatusCode::BAD_REQUEST, error.to_string())
        }
        Error::Admission(_) => PreparationError::Failure(error),
        other => PreparationError::Http(StatusCode::BAD_REQUEST, other.to_string()),
    }
}

pub(super) enum Delivery {
    Frame(Frame),
    Cached(Arc<CachedResponse>),
    Complete(Value),
    Failed(Error, Frame),
}

pub(super) enum StartGenerationResult {
    Count(usize),
    Started(StartedGeneration),
    Error {
        status: StatusCode,
        body: Value,
        request_id: Option<String>,
    },
}

pub(super) struct StartedGeneration {
    pub id: String,
    pub streaming: bool,
    pub delivery: Pin<Box<dyn Stream<Item = Delivery> + Send>>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum StartMode {
    Http,
    CountTokens,
    WebSocket,
}

impl StartMode {
    fn is_count(self) -> bool {
        self == Self::CountTokens
    }

    fn is_websocket(self) -> bool {
        self == Self::WebSocket
    }
}

fn push_or_merge_message(messages: &mut Vec<inference::Message>, message: inference::Message) {
    if message.role == inference::Role::Assistant
        && messages
            .last()
            .is_some_and(|m| m.role == inference::Role::Assistant)
    {
        messages.last_mut().unwrap().parts.extend(message.parts);
    } else {
        messages.push(message);
    }
}

fn splice_responses_conversation(
    instructions: Option<&str>,
    previous: &[inference::Message],
    delta: Vec<inference::Message>,
) -> (Vec<inference::Message>, Vec<inference::Message>) {
    let mut canonical = previous.to_vec();
    for message in delta {
        push_or_merge_message(&mut canonical, message);
    }
    let mut with_instructions =
        Vec::with_capacity(canonical.len() + usize::from(instructions.is_some()));
    if let Some(text) = instructions {
        with_instructions.push(inference::Message {
            role: inference::Role::System,
            parts: vec![inference::Part::Text(text.to_owned())],
            phase: None,
        });
    }
    with_instructions.extend(canonical.iter().cloned());
    (canonical, with_instructions)
}

fn finalize_cached_response(
    id: &str,
    capture_state: bool,
    store_response: bool,
    is_compaction: bool,
    encoder: &Encoder,
    canonical_conversation: &mut Vec<inference::Message>,
    canonical_discovered_tools: &mut Vec<inference::Tool>,
    prefix: Option<Arc<crate::frontend::RenderedPrefix>>,
) -> Option<Arc<CachedResponse>> {
    if !capture_state {
        return None;
    }
    let (conversation, discovered_tools, prefix) = if is_compaction {
        match encoder.compaction_summary() {
            Some(summary) => (
                vec![responses::compacted_context_message(summary.to_owned())],
                Vec::new(),
                None,
            ),
            // An incomplete compaction turn that hit max_output_tokens before emitting
            // summary text still updates store/WebSocket state so the returned ID stays
            // addressable, preserving pre-compaction history without the ephemeral prompt.
            None => (
                std::mem::take(canonical_conversation),
                std::mem::take(canonical_discovered_tools),
                None,
            ),
        }
    } else {
        if let Some(assistant) = encoder.assistant_message() {
            push_or_merge_message(canonical_conversation, assistant);
        }
        (
            std::mem::take(canonical_conversation),
            std::mem::take(canonical_discovered_tools),
            prefix,
        )
    };
    let response = store_response.then(|| encoder.response());
    Some(Arc::new(CachedResponse::new(
        id.to_owned(),
        conversation,
        discovered_tools,
        prefix,
        response,
    )))
}

fn abort_choices(
    decoders: &mut [output::Decoder<'_, crate::output::OutputPipeline>],
    generations: &[Option<Generation>],
    failed_index: usize,
) {
    for (i, decoder) in decoders.iter_mut().enumerate() {
        decoder.abort(crate::output::Termination::ExecutionError);
        if let Some(generation) = &generations[i] {
            if i == failed_index {
                generation.fail_output();
            } else {
                generation.cancel();
            }
        }
    }
}

/// Parse RFC 9111 `Cache-Control` request headers (§5.2.1 / §5.2.3) into a
/// per-request prefix-cache write policy.
///
/// Recognizes the standard argument-less `no-store` directive (case-insensitive,
/// quote/escape-aware over raw header bytes, combining multiple header values).
/// Non-ASCII `obs-text` bytes and other directives (including `no-cache`,
/// `max-age`, argument-bearing forms such as `no-store=false`, and unknown
/// extension tokens) are ignored so reverse proxies do not reject requests or
/// disable prefix-cache reads. If a header contains an unterminated quoted
/// string, the trailing slice after the opening quote is re-scanned for comma-
/// separated `no-store` tokens so malformed quoting cannot silently suppress
/// `no-store`.
pub(super) fn parse_cache_control_write_policy(
    headers: &axum::http::HeaderMap,
) -> crate::cache::PrefixCacheWritePolicy {
    use crate::cache::PrefixCacheWritePolicy;
    for value in headers.get_all(axum::http::header::CACHE_CONTROL) {
        let bytes = value.as_bytes();
        let mut start = 0usize;
        let mut in_quotes = false;
        let mut quote_open = 0usize;
        let mut escaped = false;
        for i in 0..=bytes.len() {
            let at_end = i == bytes.len();
            if !at_end {
                let b = bytes[i];
                if in_quotes {
                    if escaped {
                        escaped = false;
                    } else if b == b'\\' {
                        escaped = true;
                    } else if b == b'"' {
                        in_quotes = false;
                    }
                    continue;
                }
                if b == b'"' {
                    in_quotes = true;
                    quote_open = i;
                    continue;
                }
                if b != b',' {
                    continue;
                }
            }
            let part = bytes[start..i].trim_ascii();
            start = i + 1;
            if part.eq_ignore_ascii_case(b"no-store") {
                return PrefixCacheWritePolicy::NoStore;
            }
        }
        // Fail-safe on unterminated quoted-string: scan trailing comma-separated
        // tokens after the unmatched quote so a malformed quote cannot hide `no-store`.
        if in_quotes {
            for part in bytes[quote_open + 1..].split(|&b| b == b',') {
                if part.trim_ascii().eq_ignore_ascii_case(b"no-store") {
                    return PrefixCacheWritePolicy::NoStore;
                }
            }
        }
    }
    PrefixCacheWritePolicy::Default
}

pub(super) struct GenerationIngress {
    pub(super) bytes: axum::body::Bytes,
    pub(super) encoding: String,
    pub(super) cache_write_policy: crate::cache::PrefixCacheWritePolicy,
    pub(super) ingress: Arc<OwnedSemaphorePermit>,
    pub(super) ws_local_cache: Option<Arc<CachedResponse>>,
    pub(super) admitted_at: Instant,
    pub(super) ingress_ns: u64,
}

pub(super) async fn start_generation(
    state: Arc<HttpState>,
    protocol: Protocol,
    mode: StartMode,
    request_ingress: GenerationIngress,
) -> StartGenerationResult {
    let GenerationIngress {
        bytes,
        encoding,
        cache_write_policy,
        ingress,
        ws_local_cache,
        admitted_at,
        ingress_ns,
    } = request_ingress;
    let count = mode.is_count();
    let is_websocket = mode.is_websocket();
    let permit = match state.frontend_slots.clone().acquire_owned().await {
        Ok(p) => p,
        Err(_) => {
            return StartGenerationResult::Error {
                status: StatusCode::SERVICE_UNAVAILABLE,
                body: protocol.error(
                    StatusCode::SERVICE_UNAVAILABLE,
                    "native frontend is shutting down",
                ),
                request_id: None,
            };
        }
    };
    let prepare_state = state.clone();
    let preparation_ingress = ingress.clone();
    let preparation = tokio::task::spawn_blocking(move || {
        let _permit = permit;
        let _ingress = preparation_ingress;
        let decode_options = protocol::DecodeOptions {
            drop_hosted_tools: prepare_state.drop_hosted_tools,
        };
        let (
            mut decoded,
            canonical_conversation,
            canonical_discovered_tools,
            mut previous_prefix,
        ) = decode_and_splice_request(
            protocol,
            &bytes,
            &encoding,
            prepare_state.max_body_bytes,
            count,
            decode_options,
            is_websocket,
            ws_local_cache,
            &prepare_state.responses,
        )?;
        decoded.request.options.cache_write_policy = cache_write_policy;
        if prepare_state.log_to_stderr
            && decoded.dropped_hosted_tools > 0
            && !super::dashboard::is_visible()
        {
            eprintln!(
                "[{}] stage=decode protocol={:?} dropped_hosted_tools={}",
                httpdate::fmt_http_date(SystemTime::now()),
                protocol,
                decoded.dropped_hosted_tools,
            );
        }
        if is_websocket {
            decoded.stream = true;
        }
        let capture_state = protocol == Protocol::Responses && (is_websocket || decoded.store);
        if protocol != Protocol::Completions {
            decoded.request.options.thinking_budget =
                decoded.request.options.thinking_budget.or(prepare_state
                    .thinking_token_budget
                    .map(|tokens| super::inference::ThinkingBudget::Required(u64::from(tokens))));
        }
        let (model, grammar) = prepare_state.text_runtime().map_err(PreparationError::Failure)?;
        let tool_grammars = decoded
            .request
            .tools
            .iter()
            .filter_map(|tool| {
                tool.grammar.as_ref().map(|tool_grammar| {
                    grammar
                        .compile_text(&tool_grammar.syntax, &tool_grammar.source)
                        .map(|compiled| (tool.native_name(), compiled))
                        .map_err(preparation_error)
                })
            })
            .collect::<std::result::Result<std::collections::HashMap<_, _>, _>>()?;
        let size = decoded
            .request
            .generation_count()
            .map_err(preparation_error)?;
        if size > prepare_state.ingress_capacity {
            return Err(PreparationError::Http(
                StatusCode::BAD_REQUEST,
                format!(
                    "generation group of {size} exceeds capacity {}",
                    prepare_state.ingress_capacity
                ),
            ));
        }
        let extra = if size > 1 {
            Some(
                prepare_state
                    .ingress_slots
                    .clone()
                    .try_acquire_many_owned((size - 1) as u32)
                    .map_err(|_| {
                        prepare_state
                            .runtime
                            .metrics()
                            .admission_rejected(super::metrics::AdmissionLimit::HttpSlots);
                        PreparationError::Http(
                            StatusCode::TOO_MANY_REQUESTS,
                            "native generation admission is full".into(),
                        )
                    })?,
            )
        } else {
            None
        };
        let strict_validators = request::compile_strict_validators_requiring_raw(
            grammar,
            &decoded.request,
        )
        .map_err(preparation_error)?;
        let capture_prefix = capture_state && !decoded.compaction;
        let chat_prefix_keys = (protocol == Protocol::Chat && !count)
            .then(|| chat_prefix_cache_keys(&decoded.request))
            .flatten();
        if previous_prefix.is_none()
            && let Some((full_key, head_key)) = chat_prefix_keys
            && let Ok(mut cache) = prepare_state.chat_prefixes.lock()
        {
            previous_prefix = cache.lookup(full_key, head_key);
        }
        let adapter_controller = prepare_state.runtime.adapter_controller();
        let cohort = super::models::resolve_request_cohort_sync(
            adapter_controller.as_ref(),
            &decoded.request.options.adapters,
        )
        .map_err(preparation_error)?;
        let warmup_only = protocol == Protocol::Responses && !decoded.generate;
        let choices = decoded.request.choices;
        let prompt_count = size / choices;
        let mut prepared = Vec::with_capacity(size);
        for prompt_index in 0..prompt_count {
            let base_index = prompt_index * choices;
            let mut first = request::prepare_validated_inference_with_prefix(
                &prepare_state.frontend,
                prepare_state.images.as_deref(),
                grammar,
                model.config(),
                &decoded.request,
                base_index,
                count || warmup_only,
                model.input_store(),
                if base_index == 0 {
                    previous_prefix.as_deref()
                } else {
                    None
                },
                (capture_prefix
                    || (chat_prefix_keys.is_some()
                        && cache_write_policy.allows_gpu_checkpoints()))
                    && base_index == 0,
            )
            .map_err(preparation_error)?;
            first.prompt.cohort = cohort.clone();
            if !capture_prefix
                && cache_write_policy.allows_gpu_checkpoints()
                && base_index == 0
                && let Some((full_key, head_key)) = chat_prefix_keys
                && let Some(prefix) = first.prefix.take()
                && let Ok(mut cache) = prepare_state.chat_prefixes.lock()
            {
                cache.store(full_key, head_key, Arc::new(prefix));
            }
            let base_seed = first.prompt.sampling.seed;
            let clones: Vec<_> = (1..choices)
                .map(|choice_offset| {
                    first.clone_for_choice(
                        base_seed.wrapping_add(choice_offset as u64),
                        protocol == Protocol::Chat,
                    )
                })
                .collect();
            prepared.push(first);
            prepared.extend(clones);
        }
        Ok((
            decoded,
            prepared,
            extra,
            tool_grammars,
            strict_validators,
            canonical_conversation,
            canonical_discovered_tools,
            capture_state,
        ))
    })
    .await;
    let (
        decoded,
        mut prepared,
        extra,
        tool_grammars,
        strict_validators,
        mut canonical_conversation,
        mut canonical_discovered_tools,
        capture_state,
    ) = match preparation {
        Ok(Ok(v)) => v,
        Ok(Err(err)) => {
            let (status, body) = err.into_http_parts(&state, protocol);
            return StartGenerationResult::Error {
                status,
                body,
                request_id: None,
            };
        }
        Err(e) => {
            return StartGenerationResult::Error {
                status: StatusCode::INTERNAL_SERVER_ERROR,
                body: protocol.error(StatusCode::INTERNAL_SERVER_ERROR, e),
                request_id: None,
            };
        }
    };
    if count {
        return StartGenerationResult::Count(prepared[0].prompt.tokens.len());
    }
    let captured_prefix = prepared
        .first_mut()
        .and_then(|p| p.prefix.take())
        .map(Arc::new);
    let prompt_usage = prepared
        .iter()
        .step_by(decoded.request.choices)
        .map(|p| PromptUsage {
            tokens: p.prompt.tokens.len(),
            image_tokens: p
                .prompt
                .conditioned_inputs
                .iter()
                .map(|input| input.geometry.tokens)
                .sum(),
        })
        .collect();
    let observation = decoded.observation;
    let continuous_usage = decoded.stream
        && observation.continuous_usage
        && matches!(protocol, Protocol::Chat | Protocol::Completions);
    let ingress_ns = observation.timestamps.then_some(ingress_ns);
    let prompt_ids = observation
        .token_ids
        .then(|| prepared[0].prompt.tokens.clone());
    let size = prepared.len();
    let mut configs = vec![];
    let mut echoes = vec![];
    let mut prompts = vec![];
    let mut zero = vec![];
    let mut echo_chars = vec![];
    let warmup_only = protocol == Protocol::Responses && !decoded.generate;
    let sampling_clamps = prepared
        .first()
        .map(|p| p.sampling_clamps)
        .unwrap_or_default();
    for (i, p) in prepared.into_iter().enumerate() {
        configs.push(p.output);
        if decoded.request.options.prompt_logprobs.is_some() {
            echo_chars.push(if decoded.echo {
                p.echo.chars().count()
            } else {
                0
            });
        }
        echoes.push(p.echo);
        if warmup_only || (p.prompt.max_new_tokens == 0 && !p.prompt.prompt_logprobs) {
            zero.push(i);
        } else {
            prompts.push(p.prompt);
        }
    }
    let prefix = match protocol {
        Protocol::Chat => "chatcmpl",
        Protocol::Completions => "cmpl",
        Protocol::Messages => "msg",
        Protocol::Responses => "resp",
    };
    let id = match protocol {
        Protocol::Responses => match random_id_hex() {
            Ok(hex) => format!("resp-{hex}"),
            Err(message) => {
                return StartGenerationResult::Error {
                    status: StatusCode::INTERNAL_SERVER_ERROR,
                    body: protocol.error(StatusCode::INTERNAL_SERVER_ERROR, message),
                    request_id: None,
                };
            }
        },
        _ => format!(
            "{prefix}-{:016x}-{}",
            state.run,
            state.ids.fetch_add(1, Ordering::Relaxed)
        ),
    };
    let (model, _) = match state.text_runtime() {
        Ok(pair) => pair,
        Err(e) => {
            if state.log_to_stderr {
                log_failure(&id, "admission", &e);
            }
            let (status, body) = failure_body(&state, protocol, e);
            return StartGenerationResult::Error {
                status,
                body,
                request_id: Some(id),
            };
        }
    };
    let handoff_pipeline = if !prompts.is_empty()
        && let Some(pool) = state.prefill_pool.get()
    {
        match pool
            .delegate_prompts(model, &mut prompts, state.runtime.metrics())
            .await
        {
            Ok(permit) => Some(permit),
            Err(e) => {
                if state.log_to_stderr {
                    log_failure(&id, "prefill_handoff", &e);
                }
                let (status, body) = failure_body(&state, protocol, e);
                return StartGenerationResult::Error {
                    status,
                    body,
                    request_id: Some(id),
                };
            }
        }
    } else {
        None
    };
    let submitted = if prompts.is_empty() {
        Ok(vec![])
    } else {
        let observation = (continuous_usage || (observation.token_ids && protocol == Protocol::Chat))
            .then_some(observation.timestamps);
        model.generate_for_output(prompts, observation)
    };
    let mut generation = match submitted {
        Ok(mut g) => {
            if let Some(permit) = handoff_pipeline {
                for item in &mut g {
                    item.attach_handoff_pipeline(Arc::clone(&permit));
                }
            }
            g
        }
        Err(e) => {
            if state.log_to_stderr {
                log_failure(&id, "admission", &e);
            }
            let (status, body) = failure_body(&state, protocol, e);
            return StartGenerationResult::Error {
                status,
                body,
                request_id: Some(id),
            };
        }
    };
    let mut pending_clamps = if !decoded.stream {
        if let Err(e) = runtime::await_admission(&mut generation).await {
            if state.log_to_stderr {
                log_failure(&id, "admission", &e);
            }
            let (status, body) = failure_body(&state, protocol, e);
            return StartGenerationResult::Error {
                status,
                body,
                request_id: Some(id),
            };
        }
        if !sampling_clamps.is_empty() {
            model.metrics().sampling_clamps.record(sampling_clamps);
        }
        request::clamps::SamplingClamps::default()
    } else {
        sampling_clamps
    };
    let enqueue_ns = generation.first().and_then(|g| g.enqueue_ns);
    let mut iter = generation.into_iter();
    let mut generations: Vec<Option<Generation>> = (0..size)
        .map(|i| if zero.contains(&i) { None } else { iter.next() })
        .collect();
    let created = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs();
    let mut encoder = Encoder::new(
        protocol,
        id.clone(),
        state.response_model.clone(),
        created,
        decoded.request.choices,
        prompt_usage,
        decoded.request.tools,
        decoded.request.tool_choice,
        decoded.request.parallel_tool_calls,
        observation.include_usage,
        decoded.metadata,
    );
    let store_response = protocol == Protocol::Responses && decoded.store;
    let is_compaction = protocol == Protocol::Responses && decoded.compaction;
    encoder.set_previous_response_id(decoded.previous_response_id);
    encoder.set_store(store_response);
    if is_compaction {
        encoder.set_compaction(state.responses.compaction().clone());
    }
    encoder.set_client_tool_search(decoded.request.client_tool_search);
    encoder.set_text_format(decoded.text_format);
    encoder.set_logprobs(
        decoded.request.options.logprobs.clone(),
        state.frontend.clone(),
        decoded.stream,
    );
    if decoded.request.options.prompt_logprobs.is_some() {
        encoder.set_prompt_logprobs(
            decoded.request.options.prompt_logprobs,
            state.frontend.clone(),
            decoded.echo && decoded.request.options.logprobs.is_some(),
            echo_chars,
        );
    }
    encoder.set_tool_grammars(tool_grammars);
    encoder.set_strict_validators(strict_validators);
    encoder.set_continuous_usage(continuous_usage);
    let streaming = decoded.stream;
    let stream_state = state.clone();
    let stream_id = id.clone();
    let delivery = async_stream::stream! {
        let id = stream_id;
        let state = stream_state;
        let _ingress = ingress;
        let _extra = extra;
        let mut captured_prefix = captured_prefix;
        let mut decoders: Vec<_> = configs
            .into_iter()
            .map(|config| {
                let mut decoder = output::Decoder::<crate::output::OutputPipeline>::new(
                    &state.frontend, &state.runtime.config().eos_token_ids, config);
                if decoded.request.options.logprobs.is_some() { decoder.track_logprobs(&state.frontend, protocol == Protocol::Responses); }
                decoder
            })
            .collect();
        let mut raw_tokens = vec![Vec::new(); size];
        let mut timestamps = vec![Vec::new(); size];
        let mut role_emitted = vec![false; size];
        // Prompt cached usage reads each prompt's first choice (`step_by(choices)`).
        // Track only representative first choices whose `first_token` is still pending.
        let mut pending_cached: Vec<usize> = if continuous_usage {
            (0..size)
                .step_by(decoded.request.choices)
                .filter(|&i| generations[i].is_some())
                .collect()
        } else {
            Vec::new()
        };
        if streaming && protocol == Protocol::Chat {
            // Chat rejects streamed prompt logprobs, so no output queue needs
            // draining before choice 0's first raw token is ready.
            if let Some(generation) = generations[0].as_mut() {
                let first_token = generation
                    .wait_for_first_token_with_admission(|| {
                        if !pending_clamps.is_empty() {
                            state.runtime.metrics().sampling_clamps.record(pending_clamps);
                            pending_clamps = request::clamps::SamplingClamps::default();
                        }
                    })
                    .await;
                match first_token {
                    Ok(reused_prompt_tokens) => {
                        encoder.report_cached_tokens(0, reused_prompt_tokens);
                        pending_cached.clear();
                    }
                    Err(error) => {
                        abort_choices(&mut decoders, &generations, 0);
                        let frame = encoder.failure(&error);
                        yield Delivery::Failed(error, frame);
                        return;
                    }
                }
            }
        }
        for mut frame in encoder.start() {
            if let Some(ids) = &prompt_ids {
                frame.data["prompt_token_ids"] = json!(ids);
            }
            yield Delivery::Frame(frame);
        }
        if streaming && protocol == Protocol::Chat && !role_emitted.is_empty() {
            role_emitted[0] = true;
        }
        for (i, echo) in echoes.into_iter().enumerate() {
            if decoded.echo && !echo.is_empty() {
                match encoder.apply(i, vec![crate::output::Event::Content(echo)]) {
                    Ok(frames) => {
                        for frame in frames {
                            yield Delivery::Frame(frame)
                        }
                    }
                    Err(e) => {
                        abort_choices(&mut decoders, &generations, i);
                        let frame = encoder.failure(&e);
                        yield Delivery::Failed(e, frame);
                        return;
                    }
                }
            }
        }
        for i in zero {
            if streaming && protocol == Protocol::Chat && !role_emitted[i] {
                role_emitted[i] = true;
                yield Delivery::Frame(encoder.start_choice(i));
            }
            let frames = if warmup_only {
                Ok(encoder.finish_warmup())
            } else {
                encoder.finish(i, crate::output::Termination::OutputLimit, 0, 0, None)
            };
            match frames {
                Ok(frames) => {
                    if protocol == Protocol::Responses
                        && let Some(cached) = finalize_cached_response(
                            &id,
                            capture_state,
                            store_response,
                            is_compaction,
                            &encoder,
                            &mut canonical_conversation,
                            &mut canonical_discovered_tools,
                            captured_prefix.take(),
                        )
                    {
                        yield Delivery::Cached(cached);
                    }
                    for frame in frames {
                        yield Delivery::Frame(frame)
                    }
                }
                Err(e) => {
                    decoders[i].abort(crate::output::Termination::ExecutionError);
                    let frame = encoder.failure(&e);
                    yield Delivery::Failed(e, frame);
                    return;
                }
            }
        }
        let mut cursor = 0;
        while generations.iter().any(Option::is_some) {
            let (index, event) = std::future::poll_fn(|cx| {
                if !pending_clamps.is_empty() {
                    for generation in generations.iter_mut().flatten() {
                        if matches!(generation.poll_admitted(cx), Poll::Ready(true)) {
                            state.runtime.metrics().sampling_clamps.record(pending_clamps);
                            pending_clamps = request::clamps::SamplingClamps::default();
                            break;
                        }
                    }
                }
                for offset in 0..size {
                    let i = (cursor + offset) % size;
                    if let Some(generation) = &mut generations[i] {
                        match generation.events.poll_recv(cx) {
                            Poll::Ready(Some(event)) => {
                                if !pending_clamps.is_empty()
                                    && matches!(generation.poll_admitted(cx), Poll::Ready(true))
                                {
                                    state.runtime.metrics().sampling_clamps.record(pending_clamps);
                                    pending_clamps = request::clamps::SamplingClamps::default();
                                }
                                cursor = (i + 1) % size;
                                return Poll::Ready((i, event));
                            }
                            Poll::Ready(None) => {
                                return Poll::Ready((i, GenerationEvent::Error(generation.failure())));
                            }
                            Poll::Pending => {}
                        }
                    }
                }
                Poll::Pending
            })
            .await;
            if encoder.tool_limit_reached(index)
                && !matches!(&event, GenerationEvent::Finished { .. }
                    | GenerationEvent::AdmissionRejected(_) | GenerationEvent::Error(_))
            {
                continue;
            }
            let mut cached_ready = None;
            let result = match event {
                GenerationEvent::PromptLogprobs { start, tokens, values } => encoder.prompt_logprobs(index, start, &tokens, &values),
                GenerationEvent::LogprobToken(value) => decoders[index]
                    .push_logprob(value)
                    .and_then(|events| encoder.apply(index, events)),
                GenerationEvent::Token(token) => decoders[index]
                    .push(token)
                    .and_then(|events| encoder.apply(index, events)),
                GenerationEvent::Protocol(pieces) => decoders[index]
                    .push_protocol(pieces)
                    .and_then(|events| encoder.apply(index, events)),
                GenerationEvent::ObservedToken {
                    token,
                    timestamp_ns,
                } => {
                    if continuous_usage {
                        if !pending_cached.is_empty() {
                            pending_cached.retain(|&i| {
                                let Some(generation) = generations[i].as_mut() else {
                                    return false;
                                };
                                match generation.take_reused_prompt_tokens() {
                                    Some(reused) => {
                                        encoder.report_cached_tokens(i, reused);
                                        false
                                    }
                                    None => generation.has_pending_first_token(),
                                }
                            });
                        }
                        encoder.observe_generated_token(index);
                        encoder.report_reasoning_tokens(index, decoders[index].reasoning_tokens());
                    }
                    if observation.token_ids {
                        raw_tokens[index].push(token);
                        if let Some(timestamp) = timestamp_ns {
                            timestamps[index].push(timestamp);
                        }
                    }
                    if protocol == Protocol::Chat && observation.token_ids {
                        if streaming && !role_emitted[index] {
                            role_emitted[index] = true;
                            yield Delivery::Frame(encoder.start_choice(index));
                        }
                        let mut data = super::observed_chunk(
                            &id, created, &state.response_model,
                            index, token, timestamp_ns, observation.include_usage);
                        if continuous_usage {
                            data["usage"] = encoder.usage_value();
                        }
                        yield Delivery::Frame(Frame {
                            event: None,
                            data,
                            done: false,
                        });
                    }
                    Ok(vec![])
                }
                GenerationEvent::Finished {
                    generated_tokens,
                    reused_prompt_tokens,
                    termination,
                    stop_sequence,
                    ..
                } => {
                    let decoder_termination = if encoder.tool_limit_reached(index) {
                        crate::output::Termination::Cancelled
                    } else if is_compaction && termination == crate::output::Termination::Eos {
                        // Compaction discards stray tool calls; treat EOS like a non-EOS
                        // boundary for the output parser so an unclosed stray tool call
                        // does not fail a turn that already produced summary text.
                        crate::output::Termination::UserStop
                    } else {
                        termination
                    };
                    let result = decoders[index]
                        .finish(decoder_termination)
                        .and_then(|events| encoder.apply(index, events))
                        .and_then(|mut frames| {
                            if let Some(generation) = &generations[index] {
                                encoder.report_timings(index, generation.request_timings());
                            }
                            encoder.report_reasoning_tokens(
                                index,
                                decoders[index].reasoning_tokens(),
                            );
                            let mut final_frames = encoder.finish(
                                index,
                                termination,
                                generated_tokens,
                                reused_prompt_tokens,
                                stop_sequence,
                            )?;
                            if protocol == Protocol::Chat
                                && final_frames.iter().any(|frame| frame.done)
                            {
                                let cached = encoder.cached_tokens();
                                for frame in &mut final_frames {
                                    if !frame.done
                                        && frame.data["choices"][0]["finish_reason"].is_string()
                                    {
                                        observation.finish(
                                            &mut frame.data,
                                            &encoder.usage_value(),
                                            cached,
                                            (ingress_ns, enqueue_ns),
                                            true,
                                        );
                                    }
                                }
                            }
                            frames.extend(final_frames);
                            Ok(frames)
                        });
                    if let Some(generation) = generations[index].take() {
                        match &result {
                            Ok(_) => generation.complete_response(
                                termination,
                                encoder.finished_with_tool_calls(index),
                            ),
                            Err(_) => generation.fail_output(),
                        }
                    }
                    if result.is_ok() && protocol == Protocol::Responses {
                        cached_ready = finalize_cached_response(
                            &id,
                            capture_state,
                            store_response,
                            is_compaction,
                            &encoder,
                            &mut canonical_conversation,
                            &mut canonical_discovered_tools,
                            captured_prefix.take(),
                        );
                    }
                    result
                }
                GenerationEvent::AudioChunk { .. } => Ok(Vec::new()),
                GenerationEvent::AdmissionRejected(e) | GenerationEvent::Error(e) => Err(e),
            };
            if encoder.tool_limit_reached(index) {
                if let Some(generation) = &generations[index] {
                    generation.cancel();
                }
            }
            match result {
                Ok(frames) => {
                    if let Some(cached) = cached_ready {
                        yield Delivery::Cached(cached);
                    }
                    if streaming
                        && protocol == Protocol::Chat
                        && !frames.is_empty()
                        && !role_emitted[index]
                    {
                        role_emitted[index] = true;
                        yield Delivery::Frame(encoder.start_choice(index));
                    }
                    for frame in frames {
                        yield Delivery::Frame(frame)
                    }
                }
                Err(e) => {
                    abort_choices(&mut decoders, &generations, index);
                    let frame = encoder.failure(&e);
                    yield Delivery::Failed(e, frame);
                    return;
                }
            }
        }
        let mut response = encoder.complete_response();
        if protocol == Protocol::Chat {
            if let Some(ids) = prompt_ids {
                response["prompt_token_ids"] = json!(ids);
                for (i, tokens) in raw_tokens.into_iter().enumerate() {
                    response["choices"][i]["token_ids"] = json!(tokens);
                }
            }
            if observation.timestamps {
                for (i, stamps) in timestamps.into_iter().enumerate() {
                    response["choices"][i]["token_timestamps_ns"] = json!(stamps);
                }
            }
            observation.finish(
                &mut response,
                &encoder.usage_value(),
                encoder.cached_tokens(),
                (ingress_ns, enqueue_ns),
                false,
            );
        }
        // Choices the runtime cancelled when a choice reaches the parallel-tool-call
        // limit are counted as cancelled there, so they enter no response histogram.
        // Warmup requests (`generate: false`) run no generation.
        if !warmup_only {
            state.runtime.metrics().response_completed(
                admitted_at.elapsed().as_nanos() as u64,
                decoded.request.choices,
                &encoder.choice_generated_tokens(),
            );
        }
        yield Delivery::Complete(response);
    };
    StartGenerationResult::Started(StartedGeneration {
        id,
        streaming,
        delivery: Box::pin(delivery),
    })
}

pub(super) async fn generate(
    State(state): State<Arc<HttpState>>,
    Extension(ingress): Extension<Arc<OwnedSemaphorePermit>>,
    request: Request,
) -> Response {
    let admitted_at = request.extensions().get::<super::AdmittedAt>().map(|at| at.0).unwrap_or_else(Instant::now);
    let mut first_response = state.first_response.observe(admitted_at, state.runtime.metrics_handle());
    let ingress_ns = observation::monotonic_ns();
    let protocol = Protocol::from_path(request.uri().path());
    let count = request.uri().path() == "/v1/messages/count_tokens";
    state.runtime.metrics().http_requests[protocol.request_metric(count)]
        .fetch_add(1, Ordering::Relaxed);
    if let Err(failure) = state.text_runtime() {
        let id = format!(
            "err-{:016x}-{}",
            state.run,
            state.ids.fetch_add(1, Ordering::Relaxed)
        );
        return rejection(&state, protocol, &id, "admission", failure);
    }

    if protocol == Protocol::Messages
        && request
            .headers()
            .get("anthropic-version")
            .and_then(|v| v.to_str().ok())
            != Some("2023-06-01")
    {
        return error(
            protocol,
            StatusCode::BAD_REQUEST,
            "anthropic-version must be 2023-06-01",
        );
    }
    let encoding = request
        .headers()
        .get("content-encoding")
        .and_then(|v| v.to_str().ok())
        .unwrap_or("identity")
        .to_owned();
    let cache_write_policy = if count {
        crate::cache::PrefixCacheWritePolicy::Default
    } else {
        parse_cache_control_write_policy(request.headers())
    };
    let bytes = match tokio::time::timeout(
        std::time::Duration::from_secs(60),
        axum::body::to_bytes(request.into_body(), state.max_body_bytes),
    )
    .await
    {
        Ok(Ok(bytes)) => bytes,
        Ok(Err(e)) => return error(protocol, StatusCode::PAYLOAD_TOO_LARGE, e),
        Err(_) => {
            return error(
                protocol,
                StatusCode::REQUEST_TIMEOUT,
                "request body read timed out",
            );
        }
    };
    let StartedGeneration {
        id,
        streaming,
        mut delivery,
    } = match start_generation(
        state.clone(),
        protocol,
        if count {
            StartMode::CountTokens
        } else {
            StartMode::Http
        },
        GenerationIngress {
            bytes,
            encoding,
            cache_write_policy,
            ingress,
            ws_local_cache: None,
            admitted_at,
            ingress_ns,
        },
    )
    .await
    {
        StartGenerationResult::Count(tokens) => {
            return Json(json!({"input_tokens": tokens})).into_response();
        }
        StartGenerationResult::Error {
            status,
            body,
            request_id,
        } => {
            let response = (status, Json(body)).into_response();
            return match request_id {
                Some(id) => with_request_id(response, &id),
                None => response,
            };
        }
        StartGenerationResult::Started(started) => started,
    };
    if streaming {
        let request_id = id.clone();
        let log_to_stderr = state.log_to_stderr;
        let responses = state.responses.clone();
        let mut pending_cache: Option<Arc<CachedResponse>> = None;
        let events = delivery.filter_map(move |event| {
            let event = match event {
                Delivery::Cached(cached) => {
                    pending_cache = Some(cached);
                    None
                }
                Delivery::Frame(frame) => {
                    if super::latency::stream_text(&frame.data) { first_response.output(); }
                    if matches!(
                        frame.data.get("type").and_then(Value::as_str),
                        Some("response.completed" | "response.incomplete")
                    ) && let Some(cached) = pending_cache.take()
                        && cached.response.is_some()
                    {
                        responses.insert(cached);
                    }
                    Some(Ok::<_, Infallible>(frame.sse()))
                }
                Delivery::Failed(error, frame) => {
                    pending_cache = None;
                    if log_to_stderr { log_failure(&request_id, "stream", &error); }
                    Some(Ok::<_, Infallible>(frame.sse()))
                }
                Delivery::Complete(_) => None,
            };
            std::future::ready(event)
        });
        with_request_id(
            Sse::new(events)
                .keep_alive(KeepAlive::new().interval(Duration::from_secs(15)))
                .into_response(),
            &id,
        )
    } else {
        let mut pending_cache: Option<Arc<CachedResponse>> = None;
        while let Some(event) = delivery.next().await {
            match event {
                Delivery::Cached(cached) => {
                    pending_cache = Some(cached);
                }
                Delivery::Complete(body) => {
                    if let Some(cached) = pending_cache.take()
                        && cached.response.is_some()
                    {
                        state.responses.insert(cached);
                    }
                    let visible = super::latency::response_text(&body);
                    let response = with_request_id(Json(body).into_response(), &id);
                    if !visible { return response; }
                    let (parts, body) = response.into_parts();
                    let body = body.into_data_stream().map(move |chunk| {
                        if chunk.as_ref().is_ok_and(|bytes| !bytes.is_empty()) { first_response.output(); }
                        chunk
                    });
                    return Response::from_parts(parts, axum::body::Body::from_stream(body));
                }
                Delivery::Failed(e, _) => return rejection(&state, protocol, &id, "generation", e),
                Delivery::Frame(_) => {}
            }
        }
        error(
            protocol,
            StatusCode::INTERNAL_SERVER_ERROR,
            "generation ended without a response",
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::output::{Event, Termination};
    use crate::server::inference::ToolChoice;
    use std::io::Write;
    #[test]
    fn failure_logs_include_utc_time_request_stage_and_typed_code() {
        let error = Error::admission(AdmissionError::Capacity, "full\nretry");
        assert_eq!(
            failure_log(UNIX_EPOCH, "chatcmpl-1-2", "admission", &error),
            "[Thu, 01 Jan 1970 00:00:00 GMT] request_id=chatcmpl-1-2 stage=admission code=capacity_exhausted message=\"full\\nretry\"",
        );
    }
    #[test]
    fn compressed_bodies_share_json_and_decoded_size_limits() {
        let body = br#"{"input":"xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx"}"#;
        let mut gzip = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::default());
        gzip.write_all(body).unwrap();
        let mut deflate =
            flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::default());
        deflate.write_all(body).unwrap();
        let mut brotli = Vec::new();
        {
            let mut writer = brotli::CompressorWriter::new(&mut brotli, 4096, 5, 22);
            writer.write_all(body).unwrap();
        }
        for (encodings, data) in [
            (["gzip", "GZip"], gzip.finish().unwrap()),
            (["deflate", "Deflate"], deflate.finish().unwrap()),
            (["br", "BR"], brotli),
            (
                ["zstd", "Zstd"],
                zstd::stream::encode_all(&body[..], 1).unwrap(),
            ),
            (["identity", "Identity"], body.to_vec()),
        ] {
            for encoding in encodings {
                assert_eq!(
                    decode_body(&data, encoding, 100),
                    Ok(json!({"input":"xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx"})),
                    "Content-Encoding: {encoding}"
                );
                assert_eq!(
                    decode_body(&data, encoding, 10).unwrap_err().0,
                    StatusCode::PAYLOAD_TOO_LARGE
                );
            }
        }
        assert_eq!(
            decode_body(b"{}", "unknown", 100).unwrap_err().0,
            StatusCode::UNSUPPORTED_MEDIA_TYPE
        );
        assert_eq!(
            decode_body(b"not gzip", "gzip", 100).unwrap_err().0,
            StatusCode::BAD_REQUEST
        );
        assert_eq!(
            decode_body(b"{", "identity", 100).unwrap_err().0,
            StatusCode::BAD_REQUEST
        );
    }

    #[test]
    fn identity_decode_json_body_is_zero_copy_and_preserves_limits() {
        let body = br#"{"input":"zero-copy-payload"}"#;
        for encoding in ["", "identity", "Identity"] {
            let (parsed, decoded) = decode_json_body(body, encoding, body.len()).unwrap();
            assert_eq!(parsed, json!({"input":"zero-copy-payload"}));
            assert!(matches!(decoded, Cow::Borrowed(_)));
            assert_eq!(decoded.as_ptr(), body.as_ptr());
            assert_eq!(
                decode_json_body(body, encoding, body.len() - 1)
                    .unwrap_err()
                    .0,
                StatusCode::PAYLOAD_TOO_LARGE
            );
        }

        let mut gzip = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::default());
        gzip.write_all(body).unwrap();
        let gzipped = gzip.finish().unwrap();
        let (parsed, decoded) = decode_json_body(&gzipped, "gzip", body.len()).unwrap();
        assert_eq!(parsed, json!({"input":"zero-copy-payload"}));
        assert!(matches!(decoded, Cow::Owned(_)));
        assert_eq!(
            decode_json_body(&gzipped, "gzip", body.len() - 1)
                .unwrap_err()
                .0,
            StatusCode::PAYLOAD_TOO_LARGE
        );
    }

    #[tokio::test]
    async fn non_websocket_get_responses_returns_bad_request_with_guidance() {
        let response = super::websocket::non_websocket_error();
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        let bytes = axum::body::to_bytes(response.into_body(), 4096).await.unwrap();
        let body: Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(
            body,
            json!({
                "error": {
                    "type": "invalid_request_error",
                    "message": "GET /v1/responses requires a WebSocket upgrade; use POST /v1/responses for HTTP JSON or SSE",
                    "param": null,
                    "code": "invalid_request_error"
                }
            })
        );
    }

    #[test]
    fn preparation_error_preserves_typed_admission_errors_and_keeps_untyped_bad_requests() {
        for (input, expected_code, expected_status) in [
            (
                Error::admission(AdmissionError::Context, "prompt too long"),
                "context_length_exceeded",
                StatusCode::BAD_REQUEST,
            ),
            (
                Error::admission(AdmissionError::Feature, "unsupported"),
                "unsupported_feature",
                StatusCode::BAD_REQUEST,
            ),
            (
                Error::admission(AdmissionError::Grammar, "bad grammar"),
                "invalid_grammar",
                StatusCode::BAD_REQUEST,
            ),
            (
                Error::admission(AdmissionError::Image, "bad image"),
                "invalid_image",
                StatusCode::BAD_REQUEST,
            ),
            (
                Error::admission(AdmissionError::Capacity, "capacity full"),
                "capacity_exhausted",
                StatusCode::SERVICE_UNAVAILABLE,
            ),
            (
                Error::admission(AdmissionError::Unavailable, "runtime paused"),
                "server_unavailable",
                StatusCode::SERVICE_UNAVAILABLE,
            ),
        ] {
            match preparation_error(input) {
                PreparationError::Failure(failure) => {
                    assert_eq!(error_code(&failure), expected_code);
                    assert_eq!(status(&failure), expected_status);
                }
                PreparationError::Http(status, message) => {
                    panic!(
                        "expected typed failure for {expected_code}, got HTTP {status}: {message}"
                    );
                }
                PreparationError::PreviousResponseNotFound(id) => {
                    panic!("unexpected previous_response_not_found: {id}");
                }
            }
        }
        for (input, expected_message) in [
            (
                Error::admission(AdmissionError::Invalid, "bad stop"),
                "bad stop",
            ),
            (
                Error::from("messages must be an array"),
                "messages must be an array",
            ),
        ] {
            match preparation_error(input) {
                PreparationError::Http(status, message) => {
                    assert_eq!(status, StatusCode::BAD_REQUEST);
                    assert_eq!(message, expected_message);
                    let body = Protocol::Chat.error(status, &message);
                    assert_eq!(body["error"]["code"], "invalid_request_error");
                }
                PreparationError::Failure(failure) => {
                    panic!("expected HTTP 400 invalid_request_error, got typed failure: {failure}");
                }
                PreparationError::PreviousResponseNotFound(id) => {
                    panic!("unexpected previous_response_not_found: {id}");
                }
            }
        }
    }
    #[test]
    fn strict_raw_decimal_bounds_fail_with_http_400_on_chat_and_responses() {
        let compiler = crate::grammar::GrammarCompiler::new(
            &crate::grammar::tests::byte_tokenizer(),
            320,
            &[256, 257],
            &[],
        )
        .unwrap();

        let admit = |protocol: Protocol,
                     raw_body: &str|
         -> std::result::Result<_, PreparationError> {
            let decoded = decode_request(
                protocol,
                raw_body.as_bytes(),
                "identity",
                65_536,
                false,
                protocol::DecodeOptions::default(),
            )?;
            request::compile_strict_validators_requiring_raw(&compiler, &decoded.request)
                .map_err(preparation_error)
        };

        let chat_bad = r#"{
            "messages": [{"role": "user", "content": "hi"}],
            "tools": [
                {"type": "function", "function": {"name": "ping"}},
                {
                    "type": "function",
                    "function": {
                        "name": "quote",
                        "strict": true,
                        "parameters": {
                            "type": "object",
                            "additionalProperties": false,
                            "required": ["price"],
                            "properties": {"price": {"type": "number", "minimum": 0.30000000000000001}}
                        }
                    }
                }
            ]
        }"#;
        let responses_bad = r#"{
            "input": "hi",
            "tools": [
                {"type": "custom", "name": "notes", "format": {"type": "text"}},
                {
                    "type": "function",
                    "name": "quote",
                    "strict": true,
                    "parameters": {
                        "type": "object",
                        "additionalProperties": false,
                        "required": ["count"],
                        "properties": {"count": {"type": "integer", "minimum": 9007199254740992.5}}
                    }
                }
            ]
        }"#;
        let responses_ns_bad = r#"{
            "input": "hi",
            "tools": [{
                "type": "namespace",
                "name": "math",
                "tools": [
                    {"type": "function", "name": "noop"},
                    {
                        "type": "function",
                        "name": "quote",
                        "strict": true,
                        "parameters": {
                            "type": "object",
                            "additionalProperties": false,
                            "required": ["price"],
                            "properties": {"price": {"type": "number", "maximum": -0.30000000000000001}}
                        }
                    }
                ]
            }]
        }"#;

        for (protocol, raw_body) in [
            (Protocol::Chat, chat_bad),
            (Protocol::Responses, responses_bad),
            (Protocol::Responses, responses_ns_bad),
        ] {
            match admit(protocol, raw_body) {
                Err(PreparationError::Failure(failure)) => {
                    assert_eq!(status(&failure), StatusCode::BAD_REQUEST);
                    assert_eq!(error_code(&failure), "invalid_grammar");
                }
                Err(PreparationError::Http(code, msg)) => {
                    panic!("expected typed invalid_grammar failure, got HTTP {code}: {msg}");
                }
                Err(PreparationError::PreviousResponseNotFound(id)) => {
                    panic!("unexpected previous_response_not_found: {id}");
                }
                Ok(_) => panic!("unrepresentable raw decimal bound must be rejected"),
            }
        }

        // Mixed strict + non-strict + custom tools with exact bounds succeed.
        let chat_ok = r#"{
            "messages": [{"role": "user", "content": "hi"}],
            "tools": [
                {"type": "function", "function": {"name": "ping"}},
                {
                    "type": "function",
                    "function": {
                        "name": "quote",
                        "strict": true,
                        "parameters": {
                            "type": "object",
                            "additionalProperties": false,
                            "required": ["price"],
                            "properties": {"price": {"type": "number", "minimum": 0.30}}
                        }
                    }
                }
            ]
        }"#;
        let validators = admit(Protocol::Chat, chat_ok)
            .ok()
            .expect("exact raw decimal bound must admit");
        let grammar = validators.get("quote").unwrap();
        grammar.validate(r#"{"price":0.3}"#).unwrap();
        assert!(
            grammar
                .validate(r#"{"price":0.29999999999999999}"#)
                .is_err()
        );

        // Missing raw_parameters on the HTTP compilation path fails closed with HTTP 400.
        let mut missing_raw = decode_request(
            Protocol::Chat,
            chat_ok.as_bytes(),
            "identity",
            65_536,
            false,
            protocol::DecodeOptions::default(),
        )
        .ok()
        .expect("valid chat request must decode");
        missing_raw.request.tools[1].raw_parameters = None;
        let err = request::compile_strict_validators_requiring_raw(&compiler, &missing_raw.request)
            .err()
            .expect("missing raw_parameters must fail closed");
        match preparation_error(err) {
            PreparationError::Failure(failure) => {
                assert_eq!(status(&failure), StatusCode::BAD_REQUEST);
                assert_eq!(error_code(&failure), "invalid_grammar");
            }
            PreparationError::Http(code, msg) => {
                panic!("expected typed invalid_grammar failure, got HTTP {code}: {msg}");
            }
            PreparationError::PreviousResponseNotFound(id) => {
                panic!("unexpected previous_response_not_found: {id}");
            }
        }
    }
    #[test]
    fn parse_cache_control_write_policy_handles_rfc9111_directives_and_precedence() {
        use crate::cache::PrefixCacheWritePolicy;
        use axum::http::{HeaderMap, HeaderValue, header::CACHE_CONTROL};

        let parse = |values: &[&[u8]]| {
            let mut headers = HeaderMap::new();
            for value in values {
                headers.append(CACHE_CONTROL, HeaderValue::from_bytes(value).unwrap());
            }
            parse_cache_control_write_policy(&headers)
        };

        assert_eq!(parse(&[]), PrefixCacheWritePolicy::Default);
        assert_eq!(
            parse(&[b"no-cache, max-age=0, private, must-revalidate"]),
            PrefixCacheWritePolicy::Default
        );
        assert_eq!(
            parse(&[b"extension=\"no-store\", foo=\"a\\\"b, no-store\""]),
            PrefixCacheWritePolicy::Default
        );
        // Non-standard extension directives and argument-bearing `no-store=...` are ignored.
        assert_eq!(parse(&[b"vram-only"]), PrefixCacheWritePolicy::Default);
        assert_eq!(parse(&[b"no-store=false"]), PrefixCacheWritePolicy::Default);
        assert_eq!(parse(&[b"no-store=0"]), PrefixCacheWritePolicy::Default);
        assert_eq!(parse(&[b"no-store"]), PrefixCacheWritePolicy::NoStore);
        assert_eq!(
            parse(&[b"no-cache, NO-STORE, max-age=60"]),
            PrefixCacheWritePolicy::NoStore
        );
        assert_eq!(
            parse(&[b"no-cache", b"no-store"]),
            PrefixCacheWritePolicy::NoStore
        );
        assert_eq!(
            parse(&[b"no-store", b"no-cache"]),
            PrefixCacheWritePolicy::NoStore
        );
        // Unterminated quoted string fails safe instead of swallowing `, no-store`.
        assert_eq!(
            parse(&[b"x=\"foo, no-store"]),
            PrefixCacheWritePolicy::NoStore
        );
        assert_eq!(parse(&[b"x=\"foo, bar"]), PrefixCacheWritePolicy::Default);
        // RFC 9110 obs-text in unrelated extension values must not fail the request.
        assert_eq!(
            parse(&[b"no-cache, note=\"caf\xc3\xa9\", no-store"]),
            PrefixCacheWritePolicy::NoStore
        );
        assert_eq!(parse(&[b"\xff"]), PrefixCacheWritePolicy::Default);
    }

    #[test]
    fn decode_request_passes_drop_hosted_tools_options_and_raw_alignment() {
        let raw = r#"{
            "max_tokens": 4,
            "messages": [{"role": "user", "content": "hi"}],
            "tools": [
                {"type": "web_search_20250305", "name": "web_search"},
                {"name": "lookup", "input_schema": {"type": "object"}}
            ]
        }"#;
        assert!(decode_request(
            Protocol::Messages,
            raw.as_bytes(),
            "identity",
            65_536,
            false,
            protocol::DecodeOptions::default(),
        )
        .is_err());
        let decoded = decode_request(
            Protocol::Messages,
            raw.as_bytes(),
            "identity",
            65_536,
            false,
            protocol::DecodeOptions {
                drop_hosted_tools: true,
            },
        )
        .ok()
        .expect("dropped hosted declaration must decode");
        assert_eq!(decoded.request.tools.len(), 1);
        assert_eq!(decoded.request.tools[0].name, "lookup");
    }

    #[test]
    fn decode_request_aligns_discovered_strict_tools_with_omitted_or_dropped_top_level_tools() {
        let compiler = crate::grammar::GrammarCompiler::new(
            &crate::grammar::tests::byte_tokenizer(),
            320,
            &[256, 257],
            &[],
        )
        .unwrap();
        let discovered_raw = r#"{
            "input": [
                {"role": "user", "content": "find"},
                {"type": "tool_search_call", "call_id": "c1", "arguments": "{}"},
                {"type": "tool_search_output", "call_id": "c1", "tools": [
                    {"type": "function", "name": "bounded", "strict": true, "parameters": {
                        "type": "object",
                        "additionalProperties": false,
                        "required": ["price"],
                        "properties": {"price": {"type": "number", "minimum": 0.30}}
                    }}
                ]}
            ]
        }"#;
        let check = |drop_hosted_tools: bool| {
            let decoded = decode_request(
                Protocol::Responses,
                discovered_raw.as_bytes(),
                "identity",
                65_536,
                false,
                protocol::DecodeOptions { drop_hosted_tools },
            )
            .ok()
            .expect("discovered strict tool must decode");
            assert_eq!(decoded.request.tools.len(), 1);
            let tool = &decoded.request.tools[0];
            assert_eq!(tool.name, "bounded");
            assert!(tool.defer_loading);
            assert!(tool.strict);
            let raw = tool.raw_parameters.as_deref().unwrap();
            assert!(raw.contains("0.30"), "{raw}");
            assert!(decoded.request.activated_deferred_tools().contains("bounded"));
            request::compile_strict_validators_requiring_raw(&compiler, &decoded.request)
                .unwrap();
            decoded
        };
        let decoded = check(false);
        assert_eq!(decoded.dropped_hosted_tools, 0);

        let hosted_raw = r#"{
            "input": [
                {"role": "user", "content": "find"},
                {"type": "tool_search_call", "call_id": "c1", "arguments": "{}"},
                {"type": "tool_search_output", "call_id": "c1", "tools": [
                    {"type": "function", "name": "bounded", "strict": true, "parameters": {
                        "type": "object",
                        "additionalProperties": false,
                        "required": ["price"],
                        "properties": {"price": {"type": "number", "minimum": 0.30}}
                    }}
                ]}
            ],
            "tools": [{"type": "web_search"}]
        }"#;
        let decoded = decode_request(
            Protocol::Responses,
            hosted_raw.as_bytes(),
            "identity",
            65_536,
            false,
            protocol::DecodeOptions {
                drop_hosted_tools: true,
            },
        )
        .ok()
        .expect("dropped hosted declaration must decode");
        assert_eq!(decoded.dropped_hosted_tools, 1);
        assert_eq!(decoded.request.tools.len(), 1);
        assert_eq!(decoded.request.tools[0].name, "bounded");
        assert!(decoded.request.tools[0].raw_parameters.as_deref().unwrap().contains("0.30"));
        assert!(decoded.request.activated_deferred_tools().contains("bounded"));
        request::compile_strict_validators_requiring_raw(&compiler, &decoded.request).unwrap();
    }

    const BOUNDED_RAW_PARAMETERS: &str = r#"{"type":"object","additionalProperties":false,"required":["price"],"properties":{"price":{"type":"number","minimum":0.30}}}"#;

    fn turn_one_state() -> (Vec<inference::Message>, Vec<inference::Tool>) {
        let strict_tool = inference::Tool {
            name: "bounded".into(),
            namespace: None,
            namespace_description: None,
            description: "Bounded lookup".into(),
            parameters: serde_json::from_str(BOUNDED_RAW_PARAMETERS).unwrap(),
            raw_parameters: Some(BOUNDED_RAW_PARAMETERS.into()),
            declared_parameters: true,
            strict: true,
            custom: false,
            defer_loading: false,
            grammar: None,
        };
        let custom_tool = inference::Tool {
            name: "notes".into(),
            namespace: None,
            namespace_description: None,
            description: "Update notes".into(),
            parameters: json!({
                "type": "object",
                "properties": {"input": {"type": "string"}},
                "required": ["input"]
            }),
            raw_parameters: None,
            declared_parameters: true,
            strict: false,
            custom: true,
            defer_loading: false,
            grammar: Some(inference::ToolGrammar {
                syntax: "regex".into(),
                source: "^[a-z]+$".into(),
            }),
        };
        let namespaced_tool = inference::Tool {
            name: "query".into(),
            namespace: Some("db".into()),
            namespace_description: Some("Database helpers".into()),
            description: "Run SQL".into(),
            parameters: json!({
                "type": "object",
                "properties": {"sql": {"type": "string"}}
            }),
            raw_parameters: None,
            declared_parameters: true,
            strict: false,
            custom: false,
            defer_loading: false,
            grammar: None,
        };
        (
            vec![
                inference::Message {
                    role: inference::Role::System,
                    parts: vec![
                        inference::Part::ToolReference(strict_tool.native_name()),
                        inference::Part::ToolReference(custom_tool.native_name()),
                        inference::Part::ToolReference(namespaced_tool.native_name()),
                    ],
                    phase: None,
                },
                inference::Message {
                    role: inference::Role::User,
                    parts: vec![inference::Part::Text("Turn one".into())],
                    phase: None,
                },
            ],
            vec![strict_tool, custom_tool, namespaced_tool],
        )
    }

    fn turn_one_cache() -> Option<std::sync::Arc<CachedResponse>> {
        let (conversation, discovered_tools) = turn_one_state();
        Some(std::sync::Arc::new(CachedResponse::new(
            "resp_prev".into(),
            conversation,
            discovered_tools,
            None,
            None,
        )))
    }

    #[test]
    fn decode_and_splice_request_supports_turn_two_strict_custom_and_required_tool_choice() {
        let empty_store = super::responses::ResponseStore::default();
        let compiler = crate::grammar::GrammarCompiler::new(
            &crate::grammar::tests::byte_tokenizer(),
            320,
            &[256, 257],
            &[],
        )
        .unwrap();
        let strict_raw = r#"{
            "previous_response_id": "resp_prev",
            "input": "Continue",
            "tool_choice": {"type": "function", "name": "bounded"}
        }"#;
        let (decoded, canonical_conversation, canonical_discovered, prefix) =
            decode_and_splice_request(
                Protocol::Responses,
                strict_raw.as_bytes(),
                "identity",
                65_536,
                false,
                protocol::DecodeOptions::default(),
                true,
                turn_one_cache(),
                &empty_store,
            )
            .ok()
            .expect("strict discovered tool continuation must decode");
        assert!(prefix.is_none());
        assert_eq!(canonical_conversation.len(), 3);
        assert_eq!(canonical_discovered.len(), 3);
        assert_eq!(
            decoded.request.tool_choice,
            ToolChoice::Named("bounded".into())
        );
        assert_eq!(decoded.own_tool_count, 0);
        decoded.request.validate().unwrap();
        let bounded = decoded
            .request
            .tools
            .iter()
            .find(|tool| tool.native_name() == "bounded")
            .expect("Turn-one strict tool must be merged");
        assert!(bounded.defer_loading);
        assert!(bounded.strict);
        assert_eq!(bounded.raw_parameters.as_deref(), Some(BOUNDED_RAW_PARAMETERS));
        let validators = request::compile_strict_validators_requiring_raw(
            &compiler,
            &decoded.request,
        )
        .unwrap();
        let validator = validators.get("bounded").unwrap();
        validator.validate(r#"{"price":0.3}"#).unwrap();
        assert!(validator.validate(r#"{"price":0.29}"#).is_err());
        let notes_grammar = compiler.compile_text("regex", "^[a-z]+$").unwrap();
        let mut tool_grammars = std::collections::HashMap::new();
        tool_grammars.insert("notes".into(), notes_grammar);
        let mut encoder = Encoder::new(
            Protocol::Responses,
            "resp_turn_two".into(),
            "model".into(),
            1,
            1,
            vec![PromptUsage::default()],
            decoded.request.tools.clone(),
            decoded.request.tool_choice.clone(),
            decoded.request.parallel_tool_calls,
            false,
            json!({}),
        );
        encoder.set_client_tool_search(decoded.request.client_tool_search);
        encoder.set_strict_validators(validators);
        encoder.set_tool_grammars(tool_grammars);
        encoder.start();
        encoder
            .apply(
                0,
                vec![
                    Event::ToolBegin {
                        index: 0,
                        name: "bounded".into(),
                        id: Some("call_strict".into()),
                    },
                    Event::ToolArguments {
                        index: 0,
                        text: r#"{"price":0.3}"#.into(),
                    },
                    Event::ToolEnd { index: 0 },
                ],
            )
            .unwrap();
        encoder.finish(0, Termination::Eos, 20, 0, None).unwrap();
        let response = encoder.response();
        assert!(response["output"].as_array().unwrap().iter().any(|item| {
            item["type"] == "function_call"
                && item["name"] == "bounded"
                && item["arguments"] == r#"{"price":0.3}"#
        }));

        let custom_raw = r#"{
            "previous_response_id": "resp_prev",
            "input": "Continue",
            "tool_choice": {"type": "custom", "name": "notes"}
        }"#;
        let (custom_decoded, _, _, _) = decode_and_splice_request(
            Protocol::Responses,
            custom_raw.as_bytes(),
            "identity",
            65_536,
            false,
            protocol::DecodeOptions::default(),
            true,
            turn_one_cache(),
            &empty_store,
        )
        .ok()
        .expect("custom discovered tool continuation must decode");
        assert_eq!(
            custom_decoded.request.tool_choice,
            ToolChoice::Named("notes".into())
        );
        let notes = custom_decoded
            .request
            .tools
            .iter()
            .find(|tool| tool.native_name() == "notes")
            .expect("Turn-one custom tool must be merged");
        assert!(notes.custom);
        assert_eq!(
            notes.grammar.as_ref().map(|grammar| grammar.syntax.as_str()),
            Some("regex")
        );

        let wrong_type_raw = r#"{
            "previous_response_id": "resp_prev",
            "input": "Continue",
            "tool_choice": {"type": "function", "name": "notes"}
        }"#;
        match decode_and_splice_request(
            Protocol::Responses,
            wrong_type_raw.as_bytes(),
            "identity",
            65_536,
            false,
            protocol::DecodeOptions::default(),
            true,
            turn_one_cache(),
            &empty_store,
        ) {
            Err(PreparationError::Http(status, message)) => {
                assert_eq!(status, StatusCode::BAD_REQUEST);
                assert_eq!(
                    message,
                    "tool_choice type must match the selected tool definition"
                );
            }
            Ok(_) => panic!("function tool_choice for a custom tool must fail"),
            Err(PreparationError::Failure(_)) => {
                panic!("custom tool type mismatch must be an HTTP 400 error")
            }
            Err(PreparationError::PreviousResponseNotFound(_)) => {
                panic!("unexpected previous_response_not_found")
            }
        }

        let required_raw = r#"{
            "previous_response_id": "resp_prev",
            "input": "Continue",
            "tool_choice": "required"
        }"#;
        let (required_decoded, _, _, _) = decode_and_splice_request(
            Protocol::Responses,
            required_raw.as_bytes(),
            "identity",
            65_536,
            false,
            protocol::DecodeOptions::default(),
            true,
            turn_one_cache(),
            &empty_store,
        )
        .ok()
        .expect("required tool_choice continuation must decode");
        assert_eq!(required_decoded.request.tool_choice, ToolChoice::Required);
        assert_eq!(
            required_decoded
                .request
                .tools
                .iter()
                .map(|tool| tool.native_name())
                .collect::<Vec<_>>(),
            vec!["bounded", "notes", "db__query"]
        );
        assert!(
            required_decoded
                .request
                .tools
                .iter()
                .all(|tool| tool.defer_loading)
        );
    }

    #[test]
    fn decode_and_splice_request_handles_discovered_redefinitions_and_dropped_hosted_tools() {
        let empty_store = super::responses::ResponseStore::default();
        let compiler = crate::grammar::GrammarCompiler::new(
            &crate::grammar::tests::byte_tokenizer(),
            320,
            &[256, 257],
            &[],
        )
        .unwrap();
        let rediscovery_raw = r#"{
            "previous_response_id": "resp_prev",
            "input": [
                {"role": "user", "content": "Find"},
                {"type": "tool_search_call", "call_id": "c2", "arguments": "{}"},
                {"type": "tool_search_output", "call_id": "c2", "tools": [
                    {"type": "function", "name": "bounded", "description": "Bounded lookup", "strict": true, "parameters": {"type": "object", "additionalProperties": false, "required": ["price"], "properties": {"price": {"type": "number", "minimum": 0.30}}}},
                    {"type": "function", "name": "fresh", "description": "Fresh lookup", "strict": true, "parameters": {"type": "object", "additionalProperties": false, "required": ["q"], "properties": {"q": {"type": "number", "minimum": 1.25}}}}
                ]}
            ]
        }"#;
        let (decoded, _, canonical_discovered, _) = decode_and_splice_request(
            Protocol::Responses,
            rediscovery_raw.as_bytes(),
            "identity",
            65_536,
            false,
            protocol::DecodeOptions::default(),
            true,
            turn_one_cache(),
            &empty_store,
        )
        .ok()
        .expect("identical rediscovery with a new strict tool must decode");
        assert_eq!(decoded.own_tool_count, 1);
        assert_eq!(canonical_discovered.len(), 4);
        assert_eq!(
            decoded
                .request
                .tools
                .iter()
                .map(|tool| tool.native_name())
                .collect::<Vec<_>>(),
            vec!["fresh", "bounded", "notes", "db__query"]
        );
        let fresh = decoded
            .request
            .tools
            .iter()
            .find(|tool| tool.native_name() == "fresh")
            .expect("new Turn-two strict tool must be declared");
        let fresh_raw = fresh.raw_parameters.as_deref().unwrap();
        assert!(fresh_raw.contains(r#""minimum": 1.25"#), "{fresh_raw}");
        let bounded = decoded
            .request
            .tools
            .iter()
            .find(|tool| tool.native_name() == "bounded")
            .expect("Turn-one strict tool must remain declared");
        assert_eq!(bounded.raw_parameters.as_deref(), Some(BOUNDED_RAW_PARAMETERS));
        let inference::Input::Conversation(full) = &decoded.request.input else {
            panic!("expected conversation input");
        };
        let added_count = |name: &str| {
            full.iter()
                .flat_map(|message| message.parts.iter())
                .filter(|part| matches!(part, inference::Part::ToolReference(n) if n == name))
                .count()
        };
        assert_eq!(added_count("bounded"), 1);
        assert_eq!(added_count("fresh"), 1);
        assert_eq!(added_count("notes"), 1);
        assert_eq!(added_count("db__query"), 1);
        let validators = request::compile_strict_validators_requiring_raw(
            &compiler,
            &decoded.request,
        )
        .unwrap();
        assert!(validators.contains_key("bounded"));
        assert!(validators.contains_key("fresh"));

        let conflicting_raw = r#"{
            "previous_response_id": "resp_prev",
            "input": [
                {"role": "user", "content": "Find"},
                {"type": "tool_search_call", "call_id": "c3", "arguments": "{}"},
                {"type": "tool_search_output", "call_id": "c3", "tools": [
                    {"type": "function", "name": "bounded", "description": "Conflicting lookup", "strict": true, "parameters": {"type": "object", "additionalProperties": false, "required": ["price"], "properties": {"price": {"type": "number", "minimum": 0.29}}}}
                ]}
            ]
        }"#;
        match decode_and_splice_request(
            Protocol::Responses,
            conflicting_raw.as_bytes(),
            "identity",
            65_536,
            false,
            protocol::DecodeOptions::default(),
            true,
            turn_one_cache(),
            &empty_store,
        ) {
            Err(PreparationError::Http(status, message)) => {
                assert_eq!(status, StatusCode::BAD_REQUEST);
                assert!(message.contains("redefines tool"), "{message}");
            }
            Ok(_) => panic!("conflicting rediscovery must fail"),
            Err(PreparationError::Failure(_)) => {
                panic!("conflicting rediscovery must be an HTTP 400 error")
            }
            Err(PreparationError::PreviousResponseNotFound(_)) => {
                panic!("unexpected previous_response_not_found")
            }
        }

        let hosted_raw = r#"{
            "previous_response_id": "resp_prev",
            "input": "Continue",
            "tools": [{"type": "web_search", "name": "bounded"}],
            "tool_choice": {"type": "function", "name": "bounded"}
        }"#;
        let (hosted_decoded, _, _, _) = decode_and_splice_request(
            Protocol::Responses,
            hosted_raw.as_bytes(),
            "identity",
            65_536,
            false,
            protocol::DecodeOptions {
                drop_hosted_tools: true,
            },
            true,
            turn_one_cache(),
            &empty_store,
        )
        .ok()
        .expect("dropped hosted declaration must preserve the Turn-one client tool");
        assert_eq!(hosted_decoded.dropped_hosted_tools, 1);
        assert_eq!(
            hosted_decoded.request.tool_choice,
            ToolChoice::Named("bounded".into())
        );
        let bounded = hosted_decoded
            .request
            .tools
            .iter()
            .find(|tool| tool.native_name() == "bounded")
            .expect("Turn-one strict tool must remain declared");
        assert_eq!(bounded.raw_parameters.as_deref(), Some(BOUNDED_RAW_PARAMETERS));

        // Turn-two top-level tools matching prior discovered names deduplicate cleanly
        // without mutating cached Turn-one prefixes, echo in response.tools (omitting
        // merged deferred tools), and encode strict, custom, and namespaced calls;
        // conflicting top-level redefinitions return HTTP 400 on both WebSocket and
        // stateful HTTP continuations.
        let (mut turn1_conv, mut turn1_tools) = turn_one_state();
        turn1_conv[0]
            .parts
            .push(inference::Part::ToolReference("already".into()));
        turn1_tools.push(inference::Tool {
            name: "already".into(),
            namespace: None,
            namespace_description: None,
            description: "Previously seen".into(),
            parameters: json!({"type": "object"}),
            raw_parameters: None,
            declared_parameters: true,
            strict: false,
            custom: false,
            defer_loading: false,
            grammar: None,
        });
        let cached_already = std::sync::Arc::new(CachedResponse::new(
            "resp_prev".into(),
            turn1_conv,
            turn1_tools,
            None,
            None,
        ));
        let store_with_already = super::responses::ResponseStore::default();
        assert!(store_with_already.insert(cached_already.clone()));
        let conflicting_top_level_raw = r#"{
            "previous_response_id": "resp_prev",
            "input": "Continue",
            "tools": [
                {"type": "function", "name": "already", "description": "Conflicting turn-two declaration", "parameters": {"type": "object"}}
            ]
        }"#;
        for (is_websocket, ws_cache, store) in [
            (true, Some(cached_already.clone()), &empty_store),
            (false, None, &store_with_already),
        ] {
            match decode_and_splice_request(
                Protocol::Responses,
                conflicting_top_level_raw.as_bytes(),
                "identity",
                65_536,
                false,
                protocol::DecodeOptions::default(),
                is_websocket,
                ws_cache,
                store,
            ) {
                Err(PreparationError::Http(status, message)) => {
                    assert_eq!(status, StatusCode::BAD_REQUEST);
                    assert!(
                        message.contains("redefines previously discovered tool"),
                        "{message}"
                    );
                }
                Ok(_) => panic!("conflicting top-level redefinition must fail"),
                Err(PreparationError::Failure(_)) => {
                    panic!("conflicting top-level redefinition must be an HTTP 400 error")
                }
                Err(PreparationError::PreviousResponseNotFound(_)) => {
                    panic!("unexpected previous_response_not_found")
                }
            }
        }
        let multi_raw = r#"{
            "previous_response_id": "resp_prev",
            "input": "Continue",
            "tool_choice": "required",
            "tools": [
                {"type": "tool_search", "execution": "client", "description": "Find tools", "parameters": {"type": "object", "properties": {"query": {"type": "string"}}}},
                {"type": "function", "name": "already", "description": "Previously seen", "parameters": {"type": "object"}}
            ]
        }"#;
        let (multi_decoded, _, _, _) = decode_and_splice_request(
            Protocol::Responses,
            multi_raw.as_bytes(),
            "identity",
            65_536,
            false,
            protocol::DecodeOptions::default(),
            true,
            Some(cached_already.clone()),
            &empty_store,
        )
        .ok()
        .expect("Turn-two identical top-level + merged prior tools must decode");
        assert_eq!(multi_decoded.own_tool_count, 2);
        assert_eq!(
            multi_decoded
                .request
                .tools
                .iter()
                .map(|tool| (tool.native_name(), tool.defer_loading))
                .collect::<Vec<_>>(),
            vec![
                ("tool_search".into(), false),
                ("already".into(), false),
                ("bounded".into(), true),
                ("notes".into(), true),
                ("db__query".into(), true),
            ]
        );
        assert_eq!(multi_decoded.request.tools[1].description, "Previously seen");
        assert_eq!(
            cached_already
                .discovered_tools
                .last()
                .map(|tool| tool.description.as_str()),
            Some("Previously seen")
        );
        assert_eq!(
            multi_decoded.request.tools[4].namespace_description.as_deref(),
            Some("Database helpers")
        );
        let multi_validators = request::compile_strict_validators_requiring_raw(
            &compiler,
            &multi_decoded.request,
        )
        .unwrap();
        let mut multi_grammars = std::collections::HashMap::new();
        multi_grammars.insert(
            "notes".into(),
            compiler.compile_text("regex", "^[a-z]+$").unwrap(),
        );
        let mut multi_encoder = Encoder::new(
            Protocol::Responses,
            "resp_merge".into(),
            "model".into(),
            1,
            1,
            vec![PromptUsage::default()],
            multi_decoded.request.tools.clone(),
            multi_decoded.request.tool_choice.clone(),
            multi_decoded.request.parallel_tool_calls,
            false,
            json!({}),
        );
        multi_encoder.set_client_tool_search(multi_decoded.request.client_tool_search);
        multi_encoder.set_strict_validators(multi_validators);
        multi_encoder.set_tool_grammars(multi_grammars);
        multi_encoder.start();
        multi_encoder
            .apply(
                0,
                vec![
                    Event::ToolBegin {
                        index: 0,
                        name: "bounded".into(),
                        id: Some("call_strict".into()),
                    },
                    Event::ToolArguments {
                        index: 0,
                        text: r#"{"price":0.3}"#.into(),
                    },
                    Event::ToolEnd { index: 0 },
                    Event::ToolBegin {
                        index: 1,
                        name: "notes".into(),
                        id: Some("call_custom".into()),
                    },
                    Event::ToolArguments {
                        index: 1,
                        text: r#"{"input":"ok"}"#.into(),
                    },
                    Event::ToolEnd { index: 1 },
                    Event::ToolBegin {
                        index: 2,
                        name: "db__query".into(),
                        id: Some("call_ns".into()),
                    },
                    Event::ToolArguments {
                        index: 2,
                        text: r#"{"sql":"select 1"}"#.into(),
                    },
                    Event::ToolEnd { index: 2 },
                ],
            )
            .unwrap();
        multi_encoder.finish(0, Termination::Eos, 20, 0, None).unwrap();
        let multi_response = multi_encoder.response();
        assert_eq!(multi_response["tool_choice"], "required");
        let output = multi_response["output"].as_array().unwrap();
        assert!(output.iter().any(|item| {
            item["type"] == "function_call"
                && item["name"] == "bounded"
                && item["arguments"] == r#"{"price":0.3}"#
        }));
        assert!(output.iter().any(|item| {
            item["type"] == "custom_tool_call" && item["name"] == "notes" && item["input"] == "ok"
        }));
        assert!(output.iter().any(|item| {
            item["type"] == "function_call"
                && item["name"] == "query"
                && item["namespace"] == "db"
        }));
        assert_eq!(
            multi_response["tools"],
            json!([
                {
                    "type": "tool_search",
                    "execution": "client",
                    "description": "Find tools",
                    "parameters": {"type":"object","properties":{"query":{"type":"string"}}}
                },
                {
                    "type": "function",
                    "name": "already",
                    "description": "Previously seen",
                    "parameters": {"type":"object"},
                    "strict": false
                }
            ])
        );
    }

    #[test]
    fn responses_upfront_tool_echoed_in_tool_search_output_keeps_turn_two_continuation_valid() {
        let empty_store = super::responses::ResponseStore::default();
        let (frontend, compiler, config) =
            protocol::test_native(crate::frontend::PromptEncoder::DeepseekV41);

        // Case 1: Turn 1 declares `upfront` at top level and `tool_search_output` echoes only
        // `upfront`. `upfront` must not be cached in `discovered_tools` without a ToolReference,
        // so Turn 2 with omitted `tools` or only `tool_search` neither fails with HTTP 400 nor
        // carries a ghosted deferred `upfront`.
        let turn1_upfront_only_raw = r#"{
            "store": true,
            "tools": [
                {"type": "function", "name": "upfront", "description": "Upfront tool", "strict": true, "parameters": {
                    "type": "object",
                    "additionalProperties": false,
                    "required": ["x"],
                    "properties": {"x": {"type": "integer", "minimum": 1}}
                }}
            ],
            "input": [
                {"role": "user", "content": "Find tools"},
                {"type": "tool_search_call", "call_id": "c1", "arguments": "{}"},
                {"type": "tool_search_output", "call_id": "c1", "tools": [
                    {"type": "function", "name": "upfront", "description": "Upfront tool", "strict": true, "parameters": {
                        "type": "object",
                        "additionalProperties": false,
                        "required": ["x"],
                        "properties": {"x": {"type": "integer", "minimum": 1}}
                    }}
                ]}
            ]
        }"#;
        let (turn1_decoded, turn1_conv, turn1_discovered, _) = decode_and_splice_request(
            Protocol::Responses,
            turn1_upfront_only_raw.as_bytes(),
            "identity",
            65_536,
            false,
            protocol::DecodeOptions::default(),
            false,
            None,
            &empty_store,
        )
        .ok()
        .expect("Turn 1 upfront-only echo must decode");
        assert!(turn1_decoded.discovered_tool_names.is_empty());
        assert!(turn1_discovered.is_empty());
        assert!(
            !turn1_conv
                .iter()
                .flat_map(|message| message.parts.iter())
                .any(|part| matches!(part, inference::Part::ToolReference(_)))
        );
        let turn1_cache = std::sync::Arc::new(CachedResponse::new(
            "resp_upfront_only".into(),
            turn1_conv,
            turn1_discovered,
            None,
            None,
        ));
        let store = super::responses::ResponseStore::default();
        assert!(store.insert(turn1_cache.clone()));

        let turn2_no_tools_raw = r#"{
            "previous_response_id": "resp_upfront_only",
            "input": "Follow up without repeating tools"
        }"#;
        let (turn2_no_tools, _, _, _) = decode_and_splice_request(
            Protocol::Responses,
            turn2_no_tools_raw.as_bytes(),
            "identity",
            65_536,
            false,
            protocol::DecodeOptions::default(),
            false,
            None,
            &store,
        )
        .ok()
        .expect("Turn 2 without top-level tools must not fail validation");
        assert!(turn2_no_tools.request.tools.is_empty());
        let prepared_no_tools = request::prepare_inference(
            &frontend,
            None,
            &compiler,
            &config,
            &turn2_no_tools.request,
            0,
            false,
        )
        .unwrap();
        assert!(prepared_no_tools.output.unwrap().content.tools.is_empty());

        let turn2_search_only_raw = r#"{
            "previous_response_id": "resp_upfront_only",
            "input": "Search again",
            "tools": [{"type": "tool_search", "execution": "client"}]
        }"#;
        let (turn2_search_only, _, _, _) = decode_and_splice_request(
            Protocol::Responses,
            turn2_search_only_raw.as_bytes(),
            "identity",
            65_536,
            false,
            protocol::DecodeOptions::default(),
            false,
            None,
            &store,
        )
        .ok()
        .expect("Turn 2 with tool_search must decode cleanly");
        assert_eq!(
            turn2_search_only
                .request
                .tools
                .iter()
                .map(inference::Tool::native_name)
                .collect::<Vec<_>>(),
            vec!["tool_search"]
        );

        // Case 2: Turn 1 declares `upfront` at top level and `tool_search_output` returns both
        // `upfront` and a newly discovered strict tool `later`. Only `later` is cached in
        // `discovered_tools` (matching its single `Part::ToolReference`), so Turn 2 keeps `later`
        // active with its strict grammar and avoids ghosting `upfront`.
        let turn1_mixed_raw = r#"{
            "store": true,
            "tools": [
                {"type": "function", "name": "upfront", "description": "Upfront tool", "strict": true, "parameters": {
                    "type": "object",
                    "additionalProperties": false,
                    "required": ["x"],
                    "properties": {"x": {"type": "integer", "minimum": 1}}
                }}
            ],
            "input": [
                {"role": "user", "content": "Find tools"},
                {"type": "tool_search_call", "call_id": "c1", "arguments": "{}"},
                {"type": "tool_search_output", "call_id": "c1", "tools": [
                    {"type": "function", "name": "upfront", "description": "Upfront tool", "strict": true, "parameters": {
                        "type": "object",
                        "additionalProperties": false,
                        "required": ["x"],
                        "properties": {"x": {"type": "integer", "minimum": 1}}
                    }},
                    {"type": "function", "name": "later", "description": "Discovered strict tool", "strict": true, "parameters": {
                        "type": "object",
                        "additionalProperties": false,
                        "required": ["price"],
                        "properties": {"price": {"type": "number", "minimum": 0.30}}
                    }}
                ]}
            ]
        }"#;
        let (turn1_mixed, mixed_conv, mixed_discovered, _) = decode_and_splice_request(
            Protocol::Responses,
            turn1_mixed_raw.as_bytes(),
            "identity",
            65_536,
            false,
            protocol::DecodeOptions::default(),
            true,
            None,
            &empty_store,
        )
        .ok()
        .expect("Turn 1 mixed upfront + discovered echo must decode");
        assert_eq!(turn1_mixed.discovered_tool_names, vec!["later"]);
        assert_eq!(
            mixed_discovered
                .iter()
                .map(inference::Tool::native_name)
                .collect::<Vec<_>>(),
            vec!["later"]
        );
        let mixed_cache = std::sync::Arc::new(CachedResponse::new(
            "resp_mixed".into(),
            mixed_conv,
            mixed_discovered,
            None,
            None,
        ));

        let turn2_mixed_omitted_raw = r#"{
            "previous_response_id": "resp_mixed",
            "input": "Use the discovered tool"
        }"#;
        let (turn2_omitted, _, _, _) = decode_and_splice_request(
            Protocol::Responses,
            turn2_mixed_omitted_raw.as_bytes(),
            "identity",
            65_536,
            false,
            protocol::DecodeOptions::default(),
            true,
            Some(mixed_cache.clone()),
            &empty_store,
        )
        .ok()
        .expect("Turn 2 continuation with omitted top-level tools must keep later active");
        assert_eq!(
            turn2_omitted
                .request
                .tools
                .iter()
                .map(inference::Tool::native_name)
                .collect::<Vec<_>>(),
            vec!["later"]
        );
        let prepared_omitted = request::prepare_inference(
            &frontend,
            None,
            &compiler,
            &config,
            &turn2_omitted.request,
            0,
            false,
        )
        .unwrap();
        let omitted_tools = prepared_omitted.output.unwrap().content.tools;
        assert_eq!(omitted_tools.len(), 1);
        assert_eq!(omitted_tools[0]["function"]["name"], "later");
        assert!(prepared_omitted.prompt.grammar.is_some());

        let turn2_mixed_repeated_raw = r#"{
            "previous_response_id": "resp_mixed",
            "input": "Use either tool",
            "tools": [
                {"type": "function", "name": "upfront", "description": "Upfront tool", "strict": true, "parameters": {
                    "type": "object",
                    "additionalProperties": false,
                    "required": ["x"],
                    "properties": {"x": {"type": "integer", "minimum": 1}}
                }}
            ]
        }"#;
        let (turn2_repeated, _, _, _) = decode_and_splice_request(
            Protocol::Responses,
            turn2_mixed_repeated_raw.as_bytes(),
            "identity",
            65_536,
            false,
            protocol::DecodeOptions::default(),
            true,
            Some(mixed_cache),
            &empty_store,
        )
        .ok()
        .expect("Turn 2 continuation repeating upfront must keep both tools active");
        let prepared_repeated = request::prepare_inference(
            &frontend,
            None,
            &compiler,
            &config,
            &turn2_repeated.request,
            0,
            false,
        )
        .unwrap();
        let repeated_tools = prepared_repeated.output.unwrap().content.tools;
        let repeated_names: Vec<&str> = repeated_tools
            .iter()
            .filter_map(|tool| tool["function"]["name"].as_str())
            .collect();
        assert_eq!(repeated_names, vec!["upfront", "later"]);
        assert!(prepared_repeated.prompt.grammar.is_some());
    }
}

/// Bounded LRU cache of verified [`RenderedPrefix`] handles for multi-turn HTTP
/// `/v1/chat/completions` tokenization reuse.
#[derive(Default)]
pub(super) struct ChatPrefixCache {
    entries: std::collections::VecDeque<ChatPrefixEntry>,
    total_bytes: usize,
}

struct ChatPrefixEntry {
    full_key: u64,
    head_key: u64,
    bytes: usize,
    prefix: Arc<crate::frontend::RenderedPrefix>,
}

const CHAT_PREFIX_CACHE_CAPACITY: usize = 16;
const CHAT_PREFIX_CACHE_MAX_BYTES: usize = 32 * 1024 * 1024;

impl ChatPrefixCache {
    pub(super) fn lookup(&mut self, full_key: u64, head_key: u64) -> Option<Arc<crate::frontend::RenderedPrefix>> {
        let pos = self
            .entries
            .iter()
            .rposition(|e| e.full_key == full_key)
            .or_else(|| self.entries.iter().rposition(|e| e.head_key == head_key))?;
        let entry = self.entries.remove(pos)?;
        let prefix = Arc::clone(&entry.prefix);
        self.entries.push_back(entry);
        Some(prefix)
    }

    pub(super) fn store(&mut self, full_key: u64, head_key: u64, prefix: Arc<crate::frontend::RenderedPrefix>) {
        let bytes = prefix.estimated_bytes();
        if bytes > CHAT_PREFIX_CACHE_MAX_BYTES {
            return;
        }
        if let Some(pos) = self.entries.iter().position(|e| e.full_key == full_key)
            && let Some(old) = self.entries.remove(pos)
        {
            self.total_bytes = self.total_bytes.saturating_sub(old.bytes);
        }
        while self.entries.len() >= CHAT_PREFIX_CACHE_CAPACITY
            || self.total_bytes.saturating_add(bytes) > CHAT_PREFIX_CACHE_MAX_BYTES
        {
            let Some(evicted) = self.entries.pop_front() else {
                break;
            };
            self.total_bytes = self.total_bytes.saturating_sub(evicted.bytes);
        }
        self.total_bytes = self.total_bytes.saturating_add(bytes);
        self.entries.push_back(ChatPrefixEntry {
            full_key,
            head_key,
            bytes,
            prefix,
        });
    }
}

fn hash_part_for_prefix(hasher: &mut impl std::hash::Hasher, part: &inference::Part) {
    use std::hash::Hash;
    match part {
        inference::Part::Text(t) => {
            0u8.hash(hasher);
            t.hash(hasher);
        }
        inference::Part::Image(u) => {
            1u8.hash(hasher);
            u.hash(hasher);
        }
        inference::Part::Video(u) => {
            6u8.hash(hasher);
            u.hash(hasher);
        }
        inference::Part::Audio(u) => {
            8u8.hash(hasher);
            u.hash(hasher);
        }
        inference::Part::Reasoning(r) => {
            2u8.hash(hasher);
            r.hash(hasher);
        }
        inference::Part::ToolCall {
            id,
            name,
            arguments,
            arguments_source,
        } => {
            3u8.hash(hasher);
            id.hash(hasher);
            name.hash(hasher);
            match arguments_source {
                Some(raw) => {
                    1u8.hash(hasher);
                    raw.hash(hasher);
                }
                None => {
                    0u8.hash(hasher);
                    arguments.to_string().hash(hasher);
                }
            }
        }
        inference::Part::ToolResult {
            id,
            name,
            is_error,
            content,
        } => {
            4u8.hash(hasher);
            id.hash(hasher);
            name.hash(hasher);
            is_error.hash(hasher);
            content.len().hash(hasher);
            for nested in content {
                hash_part_for_prefix(hasher, nested);
            }
        }
        inference::Part::ToolReference(name) => {
            7u8.hash(hasher);
            name.hash(hasher);
        }
    }
}

fn hash_message_for_prefix(hasher: &mut impl std::hash::Hasher, message: &inference::Message) {
    use std::hash::Hash;
    (message.role as u8).hash(hasher);
    message.phase.hash(hasher);
    message.parts.len().hash(hasher);
    for part in &message.parts {
        hash_part_for_prefix(hasher, part);
    }
}

fn hash_json_for_prefix(hasher: &mut impl std::hash::Hasher, value: &serde_json::Value) {
    use std::hash::Hash;
    match value {
        serde_json::Value::Null => 0u8.hash(hasher),
        serde_json::Value::Bool(b) => {
            1u8.hash(hasher);
            b.hash(hasher);
        }
        serde_json::Value::Number(n) => {
            2u8.hash(hasher);
            n.hash(hasher);
        }
        serde_json::Value::String(s) => {
            3u8.hash(hasher);
            s.hash(hasher);
        }
        serde_json::Value::Array(items) => {
            4u8.hash(hasher);
            items.len().hash(hasher);
            for item in items {
                hash_json_for_prefix(hasher, item);
            }
        }
        serde_json::Value::Object(map) => {
            5u8.hash(hasher);
            map.len().hash(hasher);
            for (k, v) in map {
                k.hash(hasher);
                hash_json_for_prefix(hasher, v);
            }
        }
    }
}

fn chat_prefix_cache_keys(request: &inference::Request) -> Option<(u64, u64)> {
    use std::hash::{Hash, Hasher};
    let inference::Input::Conversation(messages) = &request.input else {
        return None;
    };
    let first = messages.first()?;
    let mut head = std::collections::hash_map::DefaultHasher::new();
    request.options.cache_salt.hash(&mut head);
    request.options.template.len().hash(&mut head);
    if !request.options.template.is_empty() {
        let mut entries: Vec<_> = request.options.template.iter().collect();
        entries.sort_unstable_by_key(|(k, _)| k.as_str());
        for (k, v) in entries {
            k.hash(&mut head);
            hash_json_for_prefix(&mut head, v);
        }
    }
    match &request.tool_choice {
        inference::ToolChoice::Auto => 0u8.hash(&mut head),
        inference::ToolChoice::None => 1u8.hash(&mut head),
        inference::ToolChoice::Required => 2u8.hash(&mut head),
        inference::ToolChoice::Named(name) => {
            3u8.hash(&mut head);
            name.hash(&mut head);
        }
        inference::ToolChoice::Allowed { .. } => 0u8.hash(&mut head),
    }
    request.tools.len().hash(&mut head);
    for tool in &request.tools {
        tool.name.hash(&mut head);
        tool.namespace.hash(&mut head);
        tool.description.hash(&mut head);
        tool.defer_loading.hash(&mut head);
        tool.strict.hash(&mut head);
        match &tool.raw_parameters {
            Some(raw) => {
                1u8.hash(&mut head);
                raw.hash(&mut head);
            }
            None => {
                0u8.hash(&mut head);
                hash_json_for_prefix(&mut head, &tool.parameters);
            }
        }
    }
    hash_message_for_prefix(&mut head, first);
    let head_key = head.finish();
    let mut full = head;
    if let Some(second) = messages.get(1) {
        hash_message_for_prefix(&mut full, second);
    }
    Some((full.finish(), head_key))
}

#[cfg(test)]
mod chat_prefix_cache_tests {
    use super::*;

    fn sample_request(salt: Option<&str>, message: inference::Message) -> inference::Request {
        inference::Request {
            input: inference::Input::Conversation(vec![message]),
            checkpoint_hints: Vec::new(),
            options: inference::Options {
                cache_salt: salt.map(str::to_owned),
                ..Default::default()
            },
            tools: Vec::new(),
            tool_choice: inference::ToolChoice::Auto,
            parallel_tool_calls: true,
            client_tool_search: false,
            choices: 1,
        }
    }

    #[test]
    fn chat_prefix_cache_keys_isolate_cache_salt_and_hash_tool_payloads() {
        let user_msg = inference::Message {
            role: inference::Role::User,
            parts: vec![inference::Part::Text("hello".into())],
            phase: None,
        };
        let k_none = chat_prefix_cache_keys(&sample_request(None, user_msg.clone())).unwrap();
        let k_a = chat_prefix_cache_keys(&sample_request(Some("a"), user_msg.clone())).unwrap();
        let k_b = chat_prefix_cache_keys(&sample_request(Some("b"), user_msg)).unwrap();
        assert_ne!(k_none.1, k_a.1);
        assert_ne!(k_a.1, k_b.1);
        assert_ne!(k_a.0, k_b.0);

        let tr1 = inference::Message {
            role: inference::Role::Tool,
            parts: vec![inference::Part::ToolResult {
                id: Some("1".into()),
                name: Some("f".into()),
                is_error: false,
                content: vec![inference::Part::Text("alpha".into())],
            }],
            phase: None,
        };
        let tr2 = inference::Message {
            role: inference::Role::Tool,
            parts: vec![inference::Part::ToolResult {
                id: Some("1".into()),
                name: Some("f".into()),
                is_error: false,
                content: vec![inference::Part::Text("beta".into())],
            }],
            phase: None,
        };
        assert_ne!(
            chat_prefix_cache_keys(&sample_request(None, tr1)).unwrap(),
            chat_prefix_cache_keys(&sample_request(None, tr2)).unwrap()
        );

        let tc1 = inference::Message {
            role: inference::Role::Assistant,
            parts: vec![inference::Part::ToolCall {
                id: Some("1".into()),
                name: "f".into(),
                arguments: serde_json::json!({"x": 1}),
                arguments_source: None,
            }],
            phase: None,
        };
        let tc2 = inference::Message {
            role: inference::Role::Assistant,
            parts: vec![inference::Part::ToolCall {
                id: Some("1".into()),
                name: "f".into(),
                arguments: serde_json::json!({"x": 2}),
                arguments_source: None,
            }],
            phase: None,
        };
        assert_ne!(
            chat_prefix_cache_keys(&sample_request(None, tc1)).unwrap(),
            chat_prefix_cache_keys(&sample_request(None, tc2)).unwrap()
        );

        let base_msg = inference::Message {
            role: inference::Role::User,
            parts: vec![inference::Part::Text("hello".into())],
            phase: None,
        };
        let mut tool_a = sample_request(None, base_msg.clone());
        tool_a.tools.push(inference::Tool {
            name: "f".into(),
            namespace: None,
            namespace_description: None,
            description: "desc".into(),
            parameters: serde_json::json!({"type": "object", "properties": {"a": {"type": "string"}}}),
            raw_parameters: None,
            declared_parameters: true,
            defer_loading: false,
            strict: false,
            custom: false,
            grammar: None,
        });
        let mut tool_b = tool_a.clone();
        tool_b.tools[0].parameters =
            serde_json::json!({"type": "object", "properties": {"b": {"type": "integer"}}});
        assert_ne!(
            chat_prefix_cache_keys(&tool_a).unwrap(),
            chat_prefix_cache_keys(&tool_b).unwrap()
        );
        let mut tool_strict = tool_a.clone();
        tool_strict.tools[0].strict = true;
        assert_ne!(
            chat_prefix_cache_keys(&tool_a).unwrap(),
            chat_prefix_cache_keys(&tool_strict).unwrap()
        );
        let mut choice_req = tool_a.clone();
        choice_req.tool_choice = inference::ToolChoice::Required;
        assert_ne!(
            chat_prefix_cache_keys(&tool_a).unwrap(),
            chat_prefix_cache_keys(&choice_req).unwrap()
        );
        let mut tmpl_a = sample_request(None, base_msg.clone());
        tmpl_a
            .options
            .template
            .insert("reasoning_effort".into(), serde_json::json!("high"));
        tmpl_a
            .options
            .template
            .insert("clear_thinking".into(), serde_json::json!(true));
        let mut tmpl_reordered = sample_request(None, base_msg.clone());
        tmpl_reordered
            .options
            .template
            .insert("clear_thinking".into(), serde_json::json!(true));
        tmpl_reordered
            .options
            .template
            .insert("reasoning_effort".into(), serde_json::json!("high"));
        assert_eq!(
            chat_prefix_cache_keys(&tmpl_a).unwrap(),
            chat_prefix_cache_keys(&tmpl_reordered).unwrap()
        );
        let mut tmpl_diff = sample_request(None, base_msg);
        tmpl_diff
            .options
            .template
            .insert("reasoning_effort".into(), serde_json::json!("low"));
        assert_ne!(
            chat_prefix_cache_keys(&tmpl_a).unwrap(),
            chat_prefix_cache_keys(&tmpl_diff).unwrap()
        );
    }

    #[test]
    fn finalize_cached_response_clears_discovered_tools_on_completed_compaction_only() {
        use crate::output::{Event, Termination};

        let store = super::responses::ResponseStore::default();
        let turn_one = serde_json::json!({
            "store": true,
            "tools": [{"type": "tool_search", "execution": "client"}],
            "input": [
                {"role": "user", "content": "Find tools"},
                {"type": "tool_search_call", "call_id": "call_1", "arguments": "{}"},
                {
                    "type": "tool_search_output",
                    "call_id": "call_1",
                    "tools": [{
                        "type": "function",
                        "name": "lookup",
                        "description": "Look up value",
                        "parameters": {"type": "object", "properties": {}}
                    }]
                }
            ]
        });
        let (decoded_1, mut conv_1, mut discovered_1, _) = decode_and_splice_request(
            Protocol::Responses,
            turn_one.to_string().as_bytes(),
            "identity",
            65_536,
            false,
            protocol::DecodeOptions::default(),
            false,
            None,
            &store,
        )
        .ok()
        .expect("Turn-1 decode with discovered tool must succeed");
        assert_eq!(discovered_1.len(), 1);
        assert_eq!(discovered_1[0].native_name(), "lookup");

        // Incomplete compaction (OutputLimit before summary text) preserves both conversation
        // and discovered_tools so pre-compaction ToolReference entries stay matched.
        let mut trunc_conv = conv_1.clone();
        let mut trunc_discovered = discovered_1.clone();
        let mut trunc_encoder = Encoder::new(
            Protocol::Responses,
            "resp_compaction_trunc".into(),
            "model".into(),
            1,
            1,
            vec![PromptUsage::default()],
            decoded_1.request.tools.clone(),
            decoded_1.request.tool_choice.clone(),
            decoded_1.request.parallel_tool_calls,
            false,
            serde_json::json!({}),
        );
        trunc_encoder.set_store(true);
        trunc_encoder.set_compaction(store.compaction().clone());
        trunc_encoder.start();
        trunc_encoder
            .finish(0, Termination::OutputLimit, 4, 0, None)
            .unwrap();
        let trunc_cached = finalize_cached_response(
            "resp_compaction_trunc",
            true,
            true,
            true,
            &trunc_encoder,
            &mut trunc_conv,
            &mut trunc_discovered,
            None,
        )
        .expect("incomplete compaction must still produce a cached response");
        assert_eq!(trunc_cached.conversation, conv_1);
        assert_eq!(trunc_cached.discovered_tools.len(), 1);
        assert_eq!(trunc_cached.discovered_tools[0].native_name(), "lookup");

        // Completed compaction replaces conversation with [compacted_context_message] and clears
        // discovered_tools so subsequent previous_response_id turns have no orphaned deferred tools.
        let mut comp_encoder = Encoder::new(
            Protocol::Responses,
            "resp_compaction_done".into(),
            "model".into(),
            1,
            1,
            vec![PromptUsage::default()],
            decoded_1.request.tools.clone(),
            decoded_1.request.tool_choice.clone(),
            decoded_1.request.parallel_tool_calls,
            false,
            serde_json::json!({}),
        );
        comp_encoder.set_store(true);
        comp_encoder.set_compaction(store.compaction().clone());
        comp_encoder.start();
        comp_encoder
            .apply(0, vec![Event::Content("Summary of prior work.".into())])
            .unwrap();
        comp_encoder
            .finish(0, Termination::Eos, 8, 0, None)
            .unwrap();
        let comp_cached = finalize_cached_response(
            "resp_compaction_done",
            true,
            true,
            true,
            &comp_encoder,
            &mut conv_1,
            &mut discovered_1,
            None,
        )
        .expect("completed compaction must produce a cached response");
        assert_eq!(
            comp_cached.conversation,
            vec![super::responses::compacted_context_message(
                "Summary of prior work.".into()
            )]
        );
        assert!(comp_cached.discovered_tools.is_empty());
        assert!(store.insert(comp_cached));

        // Follow-up turn chained off the compacted response validates cleanly without any
        // orphaned defer_loading=true tool lacking a Part::ToolReference.
        let turn_after = serde_json::json!({
            "previous_response_id": "resp_compaction_done",
            "input": [{"role": "user", "content": "Continue"}]
        });
        let (decoded_after, _, discovered_after, _) = decode_and_splice_request(
            Protocol::Responses,
            turn_after.to_string().as_bytes(),
            "identity",
            65_536,
            false,
            protocol::DecodeOptions::default(),
            false,
            None,
            &store,
        )
        .ok()
        .expect("Turn after compaction must decode and validate cleanly");
        assert!(decoded_after.request.tools.is_empty());
        assert!(discovered_after.is_empty());
    }
}
