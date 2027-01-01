/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Bidirectional audio and omni-modal WebSocket transport for `GET /v1/realtime`.
//!
//! Step-paced full-duplex cores (`step_audio_input` + streaming `AUDIO_PCM_F32`) accumulate
//! inbound client audio chunks (`pcm16` or `pcm_f32`) in a connection-local planar staging buffer
//! until `samples_per_step` samples per channel are available (or `input_audio_buffer.commit`
//! flushes a zero-padded partial tail), then push frames into a bounded 64-frame
//! [`StepAudioQueue`] that paces one autoregressive `DECODE` step per frame on a continuous
//! `ignore_eos: true` + `PrefixCacheWritePolicy::NoStore` generation.
//!
//! Chat-capable omni cores with `AUDIO_ENCODE` soft-token injection (`?mode=omni` or `?mode=audio`)
//! accept both `map.realtime` (`session.init`, `input.append`, `input.tool_result`, `input.break`,
//! `session.close`) and OpenAI Realtime (`session.update`, `input_audio_buffer.*`,
//! `conversation.item.create`, `response.create`, `response.cancel`) events without requiring
//! `step_audio_input` or `AUDIO_PCM_F32`.

use super::{
    Generation, GenerationEvent, HttpState, ModelRuntime, Prompt, ServingRuntime,
    StepAudioPushError, StepAudioQueue, StepAudioSender, admit_generation_with_wake,
    check_browser_origin_headers, http, output,
    protocol::{self, Protocol},
    request,
    websocket::{WEBSOCKET_DRAIN_TIMEOUT, WebSocketTimeouts},
};
use crate::{
    AdmissionError, Error,
    cache::PrefixCacheWritePolicy,
    grammar::GrammarCompiler,
    model::{
        AudioOutputVariant, CoreParameters, Modality, PreparedAudioInput, PromptData,
        SamplingRange, SpeechCapabilities, StepAudioCapabilities, StepAudioFrame,
        contract::narrow_core_parameter,
    },
    output::{Event as OutputEvent, OutputPipeline, Termination},
};
use axum::{
    extract::{
        State,
        ws::{Message, WebSocket, WebSocketUpgrade, rejection::WebSocketUpgradeRejection},
    },
    http::{HeaderMap, StatusCode, Uri, header},
    response::{IntoResponse, Response},
};
use base64::Engine as _;
use futures_util::StreamExt;
use serde_json::{Value, json};
use std::{
    collections::VecDeque,
    sync::{Arc, atomic::Ordering},
    time::Instant,
};
use tokio::sync::OwnedSemaphorePermit;

/// Bounded per-session queue capacity in `StepAudioFrame`s (~2.5–5 s at 12.5–25 Hz frame rates).
pub(super) const REALTIME_STEP_AUDIO_QUEUE_CAPACITY: usize = 64;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RealtimeAudioFormat {
    Pcm16,
    PcmF32,
}

impl RealtimeAudioFormat {
    const fn as_str(self) -> &'static str {
        match self {
            Self::Pcm16 => "pcm16",
            Self::PcmF32 => "pcm_f32",
        }
    }

    fn parse(raw: &str) -> Option<Self> {
        match raw {
            "pcm16" => Some(Self::Pcm16),
            "pcm_f32" => Some(Self::PcmF32),
            _ => None,
        }
    }

    const fn bytes_per_sample(self) -> usize {
        match self {
            Self::Pcm16 => 2,
            Self::PcmF32 => 4,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum MaxOutputTokens {
    Infinite,
    Bounded(u32),
}

impl MaxOutputTokens {
    fn to_json(self) -> Value {
        match self {
            Self::Infinite => json!("inf"),
            Self::Bounded(n) => json!(n),
        }
    }
}

#[derive(Clone, Debug)]
struct RealtimeSessionConfig {
    id: String,
    model: String,
    produces_text: bool,
    include_transcript: bool,
    instructions: String,
    voice: Option<String>,
    language: Option<String>,
    input_audio_format: RealtimeAudioFormat,
    output_audio_format: RealtimeAudioFormat,
    temperature: f32,
    max_response_output_tokens: MaxOutputTokens,
    core_parameters: CoreParameters,
    step_audio: StepAudioCapabilities,
    audio_output: AudioOutputVariant,
}

impl RealtimeSessionConfig {
    fn modalities_json(&self) -> Value {
        if self.include_transcript {
            json!(["text", "audio"])
        } else {
            json!(["audio"])
        }
    }

    fn to_json(&self) -> Value {
        let mut map = serde_json::Map::new();
        map.insert("id".into(), json!(self.id));
        map.insert("object".into(), json!("realtime.session"));
        map.insert("model".into(), json!(self.model));
        map.insert("modalities".into(), self.modalities_json());
        map.insert("instructions".into(), json!(self.instructions));
        map.insert("voice".into(), json!(self.voice));
        if let Some(lang) = &self.language {
            map.insert("language".into(), json!(lang));
        }
        map.insert(
            "input_audio_format".into(),
            json!(self.input_audio_format.as_str()),
        );
        map.insert(
            "output_audio_format".into(),
            json!(self.output_audio_format.as_str()),
        );
        map.insert(
            "input_audio_sample_rate".into(),
            json!(self.step_audio.sample_rate),
        );
        map.insert(
            "input_audio_channels".into(),
            json!(self.step_audio.channels),
        );
        map.insert(
            "samples_per_step".into(),
            json!(self.step_audio.samples_per_step),
        );
        map.insert(
            "output_audio_sample_rate".into(),
            json!(self.audio_output.sample_rate),
        );
        map.insert(
            "output_audio_channels".into(),
            json!(self.audio_output.channels),
        );
        map.insert("turn_detection".into(), json!({ "type": "full_duplex" }));
        map.insert("temperature".into(), json!(self.temperature));
        map.insert(
            "max_response_output_tokens".into(),
            self.max_response_output_tokens.to_json(),
        );
        if !self.core_parameters.is_empty() {
            map.insert("core_parameters".into(), json!(self.core_parameters));
        }
        Value::Object(map)
    }
}

/// Connection-local planar sample accumulator holding `< samples_per_step` unframed samples per
/// channel between `input_audio_buffer.append` frames.
struct StagingAudioBuffer {
    channels: u8,
    samples_per_step: usize,
    planar: Vec<VecDeque<f32>>,
}

impl StagingAudioBuffer {
    fn new(cap: StepAudioCapabilities) -> Self {
        let ch = usize::from(cap.channels);
        Self {
            channels: cap.channels,
            samples_per_step: cap.samples_per_step,
            planar: (0..ch)
                .map(|_| VecDeque::with_capacity(cap.samples_per_step * 2))
                .collect(),
        }
    }

    fn staged_samples(&self) -> usize {
        self.planar.first().map_or(0, VecDeque::len)
    }

    fn clear(&mut self) {
        for ch in &mut self.planar {
            ch.clear();
        }
    }

    /// Build `full_frames = (staged + incoming) / samples_per_step` without mutating `self`,
    /// returning `(frames, remainder_planar)` so callers can push to `StepAudioQueue` first and
    /// commit the remainder only when queue admission succeeds.
    fn plan_append(
        &self,
        incoming_planar: &[Vec<f32>],
        incoming_samples: usize,
    ) -> (Vec<StepAudioFrame>, Vec<VecDeque<f32>>) {
        let ch_count = usize::from(self.channels);
        debug_assert_eq!(incoming_planar.len(), ch_count);
        let staged = self.staged_samples();
        let total = staged + incoming_samples;
        let full_frames = total / self.samples_per_step;
        let remainder_len = total % self.samples_per_step;

        let mut combined: Vec<VecDeque<f32>> = (0..ch_count)
            .map(|ch| {
                let mut q = VecDeque::with_capacity(total);
                q.extend(self.planar[ch].iter().copied());
                q.extend(incoming_planar[ch].iter().copied());
                q
            })
            .collect();

        let mut frames = Vec::with_capacity(full_frames);
        for _ in 0..full_frames {
            let mut planar = Vec::with_capacity(ch_count * self.samples_per_step);
            for q in &mut combined {
                for _ in 0..self.samples_per_step {
                    planar.push(q.pop_front().expect("checked frame sample count"));
                }
            }
            frames.push(StepAudioFrame {
                channels: self.channels,
                samples_per_channel: self.samples_per_step,
                planar,
            });
        }
        for q in &combined {
            debug_assert_eq!(q.len(), remainder_len);
        }
        (frames, combined)
    }

    fn commit_planned(&mut self, remainder: Vec<VecDeque<f32>>) {
        self.planar = remainder;
    }

    /// Snapshot the `< samples_per_step` partial tail without clearing it yet so queue-full
    /// rejection preserves buffered samples.
    fn peek_partial_tail(&self) -> Option<StepAudioFrame> {
        let count = self.staged_samples();
        if count == 0 {
            return None;
        }
        let ch_count = usize::from(self.channels);
        let mut planar = Vec::with_capacity(ch_count * count);
        for q in &self.planar {
            planar.extend(q.iter().copied());
        }
        Some(StepAudioFrame {
            channels: self.channels,
            samples_per_channel: count,
            planar,
        })
    }
}

struct ActiveRealtimeResponse {
    response_id: String,
    item_id: String,
    generation: Generation,
    sender: StepAudioSender,
    _ingress_permit: Arc<OwnedSemaphorePermit>,
    metrics_guard: super::metrics::RealtimeResponseGuard,
    prompt_tokens: usize,
    output_tokens: u32,
    utf8_pending: Vec<u8>,
}

impl ActiveRealtimeResponse {
    fn decode_token_utf8(
        &mut self,
        state: &HttpState,
        model: &ModelRuntime,
        token_id: u32,
    ) -> Option<String> {
        if model.config().eos_token_ids.contains(&token_id)
            || model
                .config()
                .contract
                .frontend
                .rejected_tokens
                .contains(&token_id)
        {
            return None;
        }
        let Ok(bytes) = state.frontend.token_bytes(token_id) else {
            return None;
        };
        if bytes.is_empty() {
            return None;
        }
        self.utf8_pending.extend_from_slice(bytes);
        let mut emitted = String::new();
        loop {
            match std::str::from_utf8(&self.utf8_pending) {
                Ok(valid) => {
                    emitted.push_str(valid);
                    self.utf8_pending.clear();
                    break;
                }
                Err(err) => {
                    let valid_up_to = err.valid_up_to();
                    if valid_up_to > 0 {
                        let valid =
                            std::str::from_utf8(&self.utf8_pending[..valid_up_to]).unwrap();
                        emitted.push_str(valid);
                        self.utf8_pending.drain(..valid_up_to);
                    }
                    match err.error_len() {
                        Some(bad_len) => {
                            emitted.push('\u{FFFD}');
                            self.utf8_pending.drain(..bad_len);
                        }
                        None => break,
                    }
                }
            }
        }
        (!emitted.is_empty()).then_some(emitted)
    }

    fn flush_trailing_utf8(&mut self) -> Option<String> {
        if self.utf8_pending.is_empty() {
            return None;
        }
        let text = String::from_utf8_lossy(&self.utf8_pending).into_owned();
        self.utf8_pending.clear();
        (!text.is_empty()).then_some(text)
    }

    async fn cancel_and_drain_quiet(mut self) {
        self.generation.cancel();
        self.sender.close();
        let _ = tokio::time::timeout(WEBSOCKET_DRAIN_TIMEOUT, async {
            while let Some(event) = self.generation.events.recv().await {
                if matches!(
                    event,
                    GenerationEvent::Finished { .. }
                        | GenerationEvent::AdmissionRejected(_)
                        | GenerationEvent::Error(_)
                ) {
                    self.generation.complete_output();
                    break;
                }
            }
        })
        .await;
    }
}

fn next_prefixed_id(state: &HttpState, prefix: &str) -> String {
    let seq = state.ids.fetch_add(1, Ordering::Relaxed);
    format!("{prefix}_{:016x}{:016x}", state.run, seq)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RealtimeQueryMode {
    Omni,
    Audio,
    Duplex,
}

impl RealtimeQueryMode {
    const fn as_omni_mode_str(self) -> &'static str {
        match self {
            Self::Audio => "audio",
            Self::Omni | Self::Duplex => "omni",
        }
    }
}

#[derive(Clone, Debug, Default)]
struct RealtimeConnectQuery {
    model: Option<String>,
    mode: Option<RealtimeQueryMode>,
}

fn percent_decode_query_component(raw: &str) -> String {
    let bytes = raw.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        match bytes[i] {
            b'+' => {
                out.push(b' ');
                i += 1;
            }
            b'%' if i + 2 < bytes.len() => {
                let hi = (bytes[i + 1] as char).to_digit(16);
                let lo = (bytes[i + 2] as char).to_digit(16);
                if let (Some(h), Some(l)) = (hi, lo) {
                    out.push(((h << 4) | l) as u8);
                    i += 3;
                } else {
                    out.push(bytes[i]);
                    i += 1;
                }
            }
            b => {
                out.push(b);
                i += 1;
            }
        }
    }
    String::from_utf8_lossy(&out).into_owned()
}

#[allow(clippy::result_large_err)]
fn parse_realtime_connect_query(
    raw_query: Option<&str>,
) -> std::result::Result<RealtimeConnectQuery, Response> {
    let mut parsed = RealtimeConnectQuery::default();
    let Some(query) = raw_query.filter(|q| !q.is_empty()) else {
        return Ok(parsed);
    };
    for pair in query.split('&').filter(|p| !p.is_empty()) {
        let (k_raw, v_raw) = pair.split_once('=').unwrap_or((pair, ""));
        let key = percent_decode_query_component(k_raw);
        let val = percent_decode_query_component(v_raw);
        let trimmed = val.trim();
        match key.as_str() {
            "model" => {
                if !trimmed.is_empty() {
                    parsed.model = Some(trimmed.to_owned());
                }
            }
            "mode" => {
                if trimmed.is_empty() {
                    continue;
                }
                let mode = match trimmed.to_ascii_lowercase().as_str() {
                    "omni" => RealtimeQueryMode::Omni,
                    "audio" => RealtimeQueryMode::Audio,
                    "duplex" | "full_duplex" => RealtimeQueryMode::Duplex,
                    other => {
                        return Err(http::error(
                            Protocol::Chat,
                            StatusCode::BAD_REQUEST,
                            format!(
                                "unsupported realtime mode {other:?}; expected \"omni\", \"audio\", or \"duplex\""
                            ),
                        ));
                    }
                };
                parsed.mode = Some(mode);
            }
            "ref_audio_lang" => {
                if !trimmed.is_empty()
                    && !trimmed.eq_ignore_ascii_case("zh")
                    && !trimmed.eq_ignore_ascii_case("en")
                {
                    return Err(http::error(
                        Protocol::Chat,
                        StatusCode::BAD_REQUEST,
                        format!("unsupported ref_audio_lang {trimmed:?}; expected \"zh\" or \"en\""),
                    ));
                }
            }
            _ => {}
        }
    }
    Ok(parsed)
}

fn canonical_realtime_model_key(raw: &str) -> String {
    let trimmed = raw.trim();
    let lowered = trimmed.to_ascii_lowercase();
    let without_suffix = lowered
        .strip_suffix("-realtime")
        .or_else(|| lowered.strip_suffix("_realtime"))
        .unwrap_or(&lowered);
    without_suffix
        .chars()
        .filter(char::is_ascii_alphanumeric)
        .collect()
}

fn matches_served_realtime_model(
    state: &HttpState,
    model: &ModelRuntime,
    requested: &str,
) -> bool {
    let req = requested.trim();
    if req.is_empty() {
        return true;
    }
    let candidates = std::iter::once(model.config().model_id.as_str())
        .chain(std::iter::once(state.response_model.as_str()))
        .chain(state.served_names.iter().map(String::as_str));
    let req_key = canonical_realtime_model_key(req);
    let req_base_key = req
        .rsplit_once('/')
        .map(|(_, base)| canonical_realtime_model_key(base));
    for candidate in candidates {
        if candidate == req {
            return true;
        }
        if !req_key.is_empty() {
            let cand_full = canonical_realtime_model_key(candidate);
            if cand_full == req_key {
                return true;
            }
            if let Some((_, base)) = candidate.rsplit_once('/') {
                let cand_base = canonical_realtime_model_key(base);
                if !cand_base.is_empty()
                    && (cand_base == req_key || req_base_key.as_deref() == Some(cand_base.as_str()))
                {
                    return true;
                }
            } else if req_base_key.as_deref() == Some(cand_full.as_str()) {
                return true;
            }
        }
    }
    false
}

#[allow(clippy::result_large_err)]
fn negotiate_realtime_subprotocol(
    headers: &HeaderMap,
) -> std::result::Result<Option<&'static str>, Response> {
    let mut offered_any = false;
    let mut offered_realtime = false;
    let mut offered_map_realtime = false;
    for value in headers.get_all(header::SEC_WEBSOCKET_PROTOCOL) {
        let Ok(raw) = value.to_str() else {
            return Err(http::error(
                Protocol::Chat,
                StatusCode::BAD_REQUEST,
                "invalid Sec-WebSocket-Protocol header",
            ));
        };
        for token in raw.split(',').map(str::trim).filter(|s| !s.is_empty()) {
            offered_any = true;
            if token == "realtime" {
                offered_realtime = true;
            } else if token == "map.realtime" {
                offered_map_realtime = true;
            }
        }
    }
    if offered_any && !offered_realtime && !offered_map_realtime {
        return Err(http::error(
            Protocol::Chat,
            StatusCode::BAD_REQUEST,
            "Sec-WebSocket-Protocol on GET /v1/realtime must include 'realtime' or 'map.realtime'",
        ));
    }
    if offered_map_realtime {
        Ok(Some("map.realtime"))
    } else if offered_realtime {
        Ok(Some("realtime"))
    } else {
        Ok(None)
    }
}

pub(super) async fn realtime_websocket(
    State(state): State<Arc<HttpState>>,
    headers: HeaderMap,
    uri: Uri,
    upgrade: std::result::Result<WebSocketUpgrade, WebSocketUpgradeRejection>,
) -> Response {
    realtime_websocket_with_query_and_timeouts(
        state,
        &headers,
        uri.authority().map(axum::http::uri::Authority::as_str),
        uri.query(),
        upgrade,
        WebSocketTimeouts::default(),
    )
    .await
}

pub(super) async fn realtime_websocket_with_query_and_timeouts(
    state: Arc<HttpState>,
    headers: &HeaderMap,
    uri_authority: Option<&str>,
    uri_query: Option<&str>,
    upgrade: std::result::Result<WebSocketUpgrade, WebSocketUpgradeRejection>,
    timeouts: WebSocketTimeouts,
) -> Response {
    if check_browser_origin_headers(headers, uri_authority, &state.allowed_origins).is_err() {
        return http::error(
            Protocol::Chat,
            StatusCode::FORBIDDEN,
            "cross-origin WebSocket upgrade rejected; configure --allow-origin",
        );
    }
    let query = match parse_realtime_connect_query(uri_query) {
        Ok(q) => q,
        Err(resp) => return resp,
    };
    let Ok(mut ws) = upgrade else {
        return http::error(
            Protocol::Chat,
            StatusCode::BAD_REQUEST,
            "GET /v1/realtime requires a WebSocket upgrade",
        );
    };
    let negotiated_proto = match negotiate_realtime_subprotocol(headers) {
        Ok(proto) => proto,
        Err(resp) => return resp,
    };

    let ServingRuntime::Text { model, grammar } = &state.runtime else {
        let failure = Error::admission(
            AdmissionError::Feature,
            "full-duplex realtime audio is not supported by this model core",
        );
        let (status, body) = http::failure_body(&state, Protocol::Chat, failure);
        return (status, axum::Json(body)).into_response();
    };
    if let Some(requested_model) = query.model.as_deref()
        && !matches_served_realtime_model(&state, model, requested_model)
    {
        return (
            StatusCode::NOT_FOUND,
            axum::Json(json!({
                "error": {
                    "message": format!("unknown model {requested_model:?}"),
                    "type": "invalid_request_error",
                    "param": "model",
                    "code": "model_not_found",
                }
            })),
        )
            .into_response();
    }

    let duplex_caps = state
        .capabilities
        .step_audio_input
        .zip(state.capabilities.default_streaming_audio_output().cloned());
    let omni_supported =
        grammar.is_some() && request::supports_chat_audio(model.config(), &state.frontend);
    let wants_omni_only = query.mode == Some(RealtimeQueryMode::Omni)
        || (negotiated_proto == Some("map.realtime") && duplex_caps.is_none());

    enum RealtimeDispatch {
        StepDuplex(StepAudioCapabilities, AudioOutputVariant),
        OmniChat(Arc<GrammarCompiler>),
    }

    let dispatch = if !wants_omni_only && let Some((step_audio, audio_output)) = duplex_caps {
        RealtimeDispatch::StepDuplex(step_audio, audio_output)
    } else if omni_supported && query.mode != Some(RealtimeQueryMode::Duplex) {
        RealtimeDispatch::OmniChat(Arc::clone(grammar.as_ref().expect("checked omni grammar")))
    } else {
        let failure = Error::admission(
            AdmissionError::Feature,
            "full-duplex realtime audio is not supported by this model core",
        );
        let (status, body) = http::failure_body(&state, Protocol::Chat, failure);
        return (status, axum::Json(body)).into_response();
    };

    let model = Arc::clone(model);
    if !state.runtime.healthy() {
        return http::error(
            Protocol::Chat,
            StatusCode::SERVICE_UNAVAILABLE,
            "prepared model runtime is unavailable",
        );
    }
    let Ok(ws_permit) = state.websockets.try_acquire() else {
        return http::error(
            Protocol::Chat,
            StatusCode::TOO_MANY_REQUESTS,
            "maximum concurrent WebSocket connections reached",
        );
    };
    let session_guard = state.runtime.metrics_handle().enter_realtime_session();
    if let Some(proto) = negotiated_proto {
        ws = ws.protocols([proto]);
    }
    let limit = state.max_body_bytes;
    match dispatch {
        RealtimeDispatch::StepDuplex(step_audio, audio_output) => ws
            .max_message_size(limit)
            .max_frame_size(limit)
            .on_upgrade(move |socket| {
                serve_realtime_socket(
                    state,
                    model,
                    step_audio,
                    audio_output,
                    socket,
                    ws_permit,
                    session_guard,
                    timeouts,
                )
            }),
        RealtimeDispatch::OmniChat(grammar) => {
            let map_dialect_greeting = negotiated_proto == Some("map.realtime")
                || matches!(
                    query.mode,
                    Some(RealtimeQueryMode::Omni | RealtimeQueryMode::Audio)
                );
            let initial_mode = match query.mode {
                Some(m) => m.as_omni_mode_str(),
                None if state.images.is_some() => "omni",
                None => "audio",
            };
            let served_model_label = query
                .model
                .unwrap_or_else(|| state.response_model.clone());
            ws.max_message_size(limit)
                .max_frame_size(limit)
                .on_upgrade(move |socket| {
                    serve_omni_realtime_socket(
                        state,
                        model,
                        grammar,
                        OmniConnectInit {
                            initial_mode: initial_mode.to_owned(),
                            served_model_label,
                            map_dialect_greeting,
                        },
                        socket,
                        ws_permit,
                        session_guard,
                        timeouts,
                    )
                })
        }
    }
}

fn realtime_error_event(
    state: &HttpState,
    status: StatusCode,
    error_type: &str,
    code: &str,
    message: impl std::fmt::Display,
    param: Option<&str>,
    client_event_id: Option<&str>,
) -> Value {
    json!({
        "type": "error",
        "event_id": next_prefixed_id(state, "evt"),
        "status": status.as_u16(),
        "error": {
            "type": error_type,
            "code": code,
            "message": message.to_string(),
            "param": param,
            "event_id": client_event_id,
        }
    })
}

fn bad_req_event(
    state: &HttpState,
    message: impl std::fmt::Display,
    param: Option<&str>,
    client_event_id: Option<&str>,
) -> Value {
    realtime_error_event(
        state,
        StatusCode::BAD_REQUEST,
        "invalid_request_error",
        "invalid_request",
        message,
        param,
        client_event_id,
    )
}

fn unsupported_req_event(
    state: &HttpState,
    message: impl std::fmt::Display,
    param: Option<&str>,
    client_event_id: Option<&str>,
) -> Value {
    realtime_error_event(
        state,
        StatusCode::BAD_REQUEST,
        "invalid_request_error",
        "unsupported_feature",
        message,
        param,
        client_event_id,
    )
}

async fn send_json(socket: &mut WebSocket, payload: Value) -> bool {
    socket
        .send(Message::Text(payload.to_string().into()))
        .await
        .is_ok()
}

fn decode_base64_audio_chunk(raw: &str) -> std::result::Result<Vec<u8>, &'static str> {
    base64::engine::general_purpose::STANDARD
        .decode(raw)
        .or_else(|_| base64::engine::general_purpose::STANDARD_NO_PAD.decode(raw))
        .map_err(|_| "input_audio_buffer.append audio must be valid base64")
}

fn decode_interleaved_to_planar(
    bytes: &[u8],
    format: RealtimeAudioFormat,
    channels: u8,
) -> std::result::Result<(Vec<Vec<f32>>, usize), &'static str> {
    let ch = usize::from(channels);
    let frame_bytes = format.bytes_per_sample() * ch;
    if ch == 0 || frame_bytes == 0 || !bytes.len().is_multiple_of(frame_bytes) {
        return Err("audio byte length is not aligned to input_audio_format and channel count");
    }
    let samples = bytes.len() / frame_bytes;
    let mut planar: Vec<Vec<f32>> = (0..ch).map(|_| Vec::with_capacity(samples)).collect();
    match format {
        RealtimeAudioFormat::Pcm16 => {
            for frame in bytes.chunks_exact(frame_bytes) {
                for (c, sample_bytes) in frame.chunks_exact(2).enumerate() {
                    let s = i16::from_le_bytes([sample_bytes[0], sample_bytes[1]]);
                    planar[c].push(f32::from(s) / 32768.0);
                }
            }
        }
        RealtimeAudioFormat::PcmF32 => {
            for frame in bytes.chunks_exact(frame_bytes) {
                for (c, sample_bytes) in frame.chunks_exact(4).enumerate() {
                    let s = f32::from_le_bytes([
                        sample_bytes[0],
                        sample_bytes[1],
                        sample_bytes[2],
                        sample_bytes[3],
                    ]);
                    if !s.is_finite() {
                        return Err("pcm_f32 input audio contains non-finite NaN or Inf samples");
                    }
                    planar[c].push(s);
                }
            }
        }
    }
    Ok((planar, samples))
}

fn encode_planar_to_base64(
    planar: &[f32],
    channels: u8,
    format: RealtimeAudioFormat,
) -> Option<String> {
    let ch = usize::from(channels);
    if ch == 0 || planar.is_empty() || !planar.len().is_multiple_of(ch) {
        return None;
    }
    let samples = planar.len() / ch;
    let mut bytes = Vec::with_capacity(samples * ch * format.bytes_per_sample());
    match format {
        RealtimeAudioFormat::Pcm16 => {
            for i in 0..samples {
                for c in 0..ch {
                    let sample = planar[c * samples + i];
                    let quantized = if sample.is_finite() {
                        (sample.clamp(-1.0, 1.0) * 32767.0).round() as i16
                    } else {
                        0
                    };
                    bytes.extend_from_slice(&quantized.to_le_bytes());
                }
            }
        }
        RealtimeAudioFormat::PcmF32 => {
            for i in 0..samples {
                for c in 0..ch {
                    let sample = planar[c * samples + i];
                    let clean = if sample.is_finite() { sample } else { 0.0 };
                    bytes.extend_from_slice(&clean.to_le_bytes());
                }
            }
        }
    }
    Some(base64::engine::general_purpose::STANDARD.encode(&bytes))
}

fn fallback_seed_tokens(state: &HttpState, model: &ModelRuntime) -> std::result::Result<Vec<u32>, Error> {
    let input_vocab = model.config().contract.input_vocabulary;
    let rejected = &model.config().contract.frontend.rejected_tokens;
    if let Some(bos) = state
        .frontend
        .bos_token_id()
        .filter(|&id| (id as usize) < input_vocab && !rejected.contains(&id))
    {
        return Ok(vec![bos]);
    }
    if let Ok(encoded) = state.frontend.encode(" ", true)
        && let Some(&first) = encoded
            .first()
            .filter(|&&id| (id as usize) < input_vocab && !rejected.contains(&id))
    {
        return Ok(vec![first]);
    }
    for candidate in 0..(input_vocab.min(u32::MAX as usize) as u32) {
        if !rejected.contains(&candidate) && !model.config().eos_token_ids.contains(&candidate) {
            return Ok(vec![candidate]);
        }
    }
    if let Some(&eos) = model
        .config()
        .eos_token_ids
        .first()
        .filter(|&&id| (id as usize) < input_vocab)
    {
        return Ok(vec![eos]);
    }
    Err(Error::admission(
        AdmissionError::Invalid,
        "unable to construct a valid initial token for realtime generation",
    ))
}

async fn resolve_realtime_voice_reference(
    state: &HttpState,
    speech: Option<&SpeechCapabilities>,
    voice_key: &str,
) -> crate::Result<(Option<String>, PreparedAudioInput)> {
    let speech = speech.filter(|s| s.voice_cloning).cloned().ok_or_else(|| {
        Error::admission(
            AdmissionError::Feature,
            "voice cloning is not supported by this model core",
        )
    })?;
    let store = state.voice_store.clone().ok_or_else(|| {
        Error::admission(
            AdmissionError::Feature,
            "custom voice storage is not configured",
        )
    })?;
    let id_owned = voice_key.to_owned();
    tokio::task::spawn_blocking(move || {
        let Some((record, raw_audio)) = store.resolve(&id_owned)? else {
            return Err(Error::admission(
                AdmissionError::Invalid,
                format!("voice {id_owned:?} not found"),
            ));
        };
        let in_ch = usize::from(raw_audio.channels);
        let target_ch = usize::from(speech.audio_input_channels);
        if in_ch == 0
            || target_ch == 0
            || raw_audio.sample_rate == 0
            || !raw_audio.planar.len().is_multiple_of(in_ch)
        {
            return Err(Error::admission(
                AdmissionError::Invalid,
                "invalid stored reference audio geometry",
            ));
        }
        let planar = if raw_audio.channels == speech.audio_input_channels
            && raw_audio.sample_rate == speech.audio_input_sample_rate
        {
            raw_audio.planar
        } else {
            tinymp4::resample_planar_f32(
                &raw_audio.planar,
                raw_audio.channels,
                raw_audio.sample_rate,
                speech.audio_input_channels,
                speech.audio_input_sample_rate,
            )
            .map_err(|e| {
                Error::admission(
                    AdmissionError::Invalid,
                    format!("failed to resample reference audio: {e}"),
                )
            })?
        };
        if !planar.len().is_multiple_of(target_ch) {
            return Err(Error::admission(
                AdmissionError::Invalid,
                "resampled reference audio geometry is invalid",
            ));
        }
        let samples = planar.len() / target_ch;
        if samples < 16 || samples > speech.audio_input_max_samples {
            return Err(Error::admission(
                AdmissionError::Invalid,
                format!(
                    "reference audio length ({samples} samples at {} Hz) must be between 16 and {} samples",
                    speech.audio_input_sample_rate, speech.audio_input_max_samples
                ),
            ));
        }
        Ok((
            record.ref_text,
            PreparedAudioInput {
                sample_rate: speech.audio_input_sample_rate,
                channels: speech.audio_input_channels,
                samples_per_channel: samples,
                planar,
            },
        ))
    })
    .await
    .map_err(|e| Error::from(format!("voice lookup task failed: {e}")))?
}

async fn start_active_response(
    state: &Arc<HttpState>,
    model: &Arc<ModelRuntime>,
    session: &RealtimeSessionConfig,
    socket: &mut WebSocket,
    client_event_id: Option<&str>,
) -> std::result::Result<Option<ActiveRealtimeResponse>, ()> {
    let ingress_permit = match admit_generation_with_wake(state).await {
        Ok(permit) => permit,
        Err((status, msg)) => {
            let kind = if status == StatusCode::TOO_MANY_REQUESTS {
                "rate_limit_error"
            } else {
                "server_error"
            };
            let code = if status == StatusCode::TOO_MANY_REQUESTS {
                "capacity_exhausted"
            } else {
                "server_unavailable"
            };
            let evt =
                realtime_error_event(state, status, kind, code, msg, None, client_event_id);
            if !send_json(socket, evt).await {
                return Err(());
            }
            return Ok(None);
        }
    };

    let speech = state.capabilities.speech.as_ref();
    let voice_cloning = speech.is_some_and(|s| s.voice_cloning);
    let mut audio_reference = None;
    let mut resolved_ref_text = None;
    if let Some(voice_key) = session.voice.as_deref().filter(|s| !s.is_empty()) {
        if voice_cloning {
            match resolve_realtime_voice_reference(state, speech, voice_key).await {
                Ok((ref_text, prepared)) => {
                    audio_reference = Some(prepared);
                    resolved_ref_text = ref_text;
                }
                Err(err) => {
                    let status = super::status(&err);
                    let code = super::error_code(&err);
                    let evt = realtime_error_event(
                        state,
                        status,
                        "invalid_request_error",
                        code,
                        err,
                        Some("session.voice"),
                        client_event_id,
                    );
                    if !send_json(socket, evt).await {
                        return Err(());
                    }
                    return Ok(None);
                }
            }
        }
    } else if voice_cloning {
        let evt = realtime_error_event(
            state,
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "invalid_request",
            "reference voice is required by this voice-cloning model core: set session.voice via session.update",
            Some("session.voice"),
            client_event_id,
        );
        if !send_json(socket, evt).await {
            return Err(());
        }
        return Ok(None);
    }

    let mut language_index: Option<i32> = None;
    if let Some(s) = speech.filter(|s| !s.languages.is_empty()) {
        let lang = session
            .language
            .as_deref()
            .filter(|l| !l.is_empty())
            .unwrap_or(s.default_language.as_str());
        if !lang.is_empty()
            && let Some(idx) = s.languages.iter().position(|l| l.eq_ignore_ascii_case(lang))
        {
            language_index = Some(idx as i32);
        }
    }

    let instructions = (!session.instructions.is_empty()).then_some(session.instructions.as_str());
    let ref_text = resolved_ref_text.as_deref().filter(|s| !s.is_empty());
    let conditioned_text = match (instructions, ref_text) {
        (Some(inst), Some(rt)) => Some(format!("{inst}\n{rt}")),
        (Some(inst), None) => Some(inst.to_owned()),
        (None, Some(rt)) => Some(rt.to_owned()),
        (None, None) => None,
    };
    let mut tokens = match conditioned_text.as_deref() {
        Some(text) => match state.frontend.encode(text, true) {
            Ok(ids) => ids,
            Err(err) => {
                let evt = realtime_error_event(
                    state,
                    StatusCode::BAD_REQUEST,
                    "invalid_request_error",
                    "invalid_request",
                    format!("instruction tokenization failed: {err}"),
                    Some("session.instructions"),
                    client_event_id,
                );
                if !send_json(socket, evt).await {
                    return Err(());
                }
                return Ok(None);
            }
        },
        None => Vec::new(),
    };
    if tokens.is_empty() {
        match fallback_seed_tokens(state, model) {
            Ok(seed) => tokens = seed,
            Err(err) => {
                let evt = realtime_error_event(
                    state,
                    StatusCode::BAD_REQUEST,
                    "invalid_request_error",
                    "invalid_request",
                    err,
                    None,
                    client_event_id,
                );
                if !send_json(socket, evt).await {
                    return Err(());
                }
                return Ok(None);
            }
        }
    }
    // Populate monotone 3-axis prompt positions when the core declares 3D RoPE positions.
    let positions = if model.config().contract.frontend.position_dimensions == 3 {
        (0..tokens.len())
            .map(|i| [i as i64; 3])
            .collect::<Vec<_>>()
    } else {
        Vec::new()
    };

    let max_seq = model.config().limits.max_sequence_tokens;
    if tokens.len() >= max_seq {
        let evt = realtime_error_event(
            state,
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "context_length_exceeded",
            format!(
                "realtime session instructions ({} tokens) leave no room in server context ({max_seq} tokens)",
                tokens.len()
            ),
            Some("session.instructions"),
            client_event_id,
        );
        if !send_json(socket, evt).await {
            return Err(());
        }
        return Ok(None);
    }
    let remaining_context = (max_seq - tokens.len()).min(i32::MAX as usize) as u32;
    let max_new_tokens = match session.max_response_output_tokens {
        MaxOutputTokens::Infinite => remaining_context,
        MaxOutputTokens::Bounded(limit) => limit.min(remaining_context),
    };

    let mut sampling = model.config().sampling_defaults.clone();
    sampling.temperature = session.temperature;
    let (sender, stream) =
        match StepAudioQueue::channel(session.step_audio, REALTIME_STEP_AUDIO_QUEUE_CAPACITY) {
            Ok(pair) => pair,
            Err(err) => {
                let evt = realtime_error_event(
                    state,
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "server_error",
                    "server_error",
                    err,
                    None,
                    client_event_id,
                );
                if !send_json(socket, evt).await {
                    return Err(());
                }
                return Ok(None);
            }
        };

    let prompt_tokens = tokens.len();
    let prompt = Prompt {
        tokens,
        message_boundaries: Vec::new(),
        data: PromptData {
            positions,
            language_index,
            audio_reference,
            ..PromptData::default()
        },
        conditioned_inputs: Vec::new(),
        conditioning: Vec::new(),
        sampling,
        core_parameters: session.core_parameters.clone(),
        max_new_tokens,
        reasoning_cut: None,
        stop_sequences: Vec::new(),
        stop_strings: Vec::new(),
        grammar: None,
        tml_guard: None,
        ignore_eos: true,
        cache_salt: None,
        cache_write_policy: PrefixCacheWritePolicy::NoStore,
        logprobs: false,
        logprob_token_ids: Vec::new(),
        prompt_logprobs: false,
        prefill_only: false,
        preserve_message_anchor: false,
        defer_uneconomical_anchor: false,
        handoff_put: None,
        prefix_handoff: None,
        prederived_cache_salt: None,
        step_audio: Some(stream),
    };

    let generation = match model.generate(prompt) {
        Ok(generation) => generation,
        Err(err) => {
            let status = super::status(&err);
            let code = super::error_code(&err);
            let kind = if status == StatusCode::SERVICE_UNAVAILABLE {
                "server_error"
            } else {
                "invalid_request_error"
            };
            let evt = realtime_error_event(state, status, kind, code, err, None, client_event_id);
            if !send_json(socket, evt).await {
                return Err(());
            }
            return Ok(None);
        }
    };

    let response_id = next_prefixed_id(state, "resp");
    let item_id = next_prefixed_id(state, "item");
    let created = json!({
        "type": "response.created",
        "event_id": next_prefixed_id(state, "evt"),
        "response": {
            "id": response_id,
            "object": "realtime.response",
            "status": "in_progress",
            "output": [{
                "id": item_id,
                "object": "realtime.item",
                "type": "message",
                "role": "assistant",
                "status": "in_progress",
            }],
        }
    });
    if !send_json(socket, created).await {
        return Err(());
    }

    Ok(Some(ActiveRealtimeResponse {
        response_id,
        item_id,
        generation,
        sender,
        _ingress_permit: ingress_permit,
        metrics_guard: model.metrics_handle().enter_realtime_response(),
        prompt_tokens,
        output_tokens: 0,
        utf8_pending: Vec::new(),
    }))
}

#[allow(clippy::too_many_arguments)]
fn apply_session_update(
    state: &HttpState,
    model: &ModelRuntime,
    current: &RealtimeSessionConfig,
    has_active_response: bool,
    patch: &serde_json::Map<String, Value>,
    client_event_id: Option<&str>,
) -> std::result::Result<RealtimeSessionConfig, Value> {
    let mut updated = current.clone();
    let mut mutates_active_generation = false;

    for (key, value) in patch {
        match key.as_str() {
            "turn_detection" => {
                if value.is_null() {
                    continue;
                }
                let Some(td_obj) = value.as_object() else {
                    return Err(bad_req_event(
                        state,
                        "session.turn_detection must be an object or null",
                        Some("session.turn_detection"),
                        client_event_id,
                    ));
                };
                let Some(td_type) = td_obj.get("type").and_then(Value::as_str) else {
                    return Err(bad_req_event(
                        state,
                        "session.turn_detection.type must be a string",
                        Some("session.turn_detection"),
                        client_event_id,
                    ));
                };
                match td_type {
                    "full_duplex" => {}
                    "server_vad" | "semantic_vad" => {
                        return Err(unsupported_req_event(
                            state,
                            format!(
                                "turn_detection type {td_type:?} is unsupported on GET /v1/realtime; use {{\"type\": \"full_duplex\"}} for continuous step-paced duplex audio"
                            ),
                            Some("session.turn_detection"),
                            client_event_id,
                        ));
                    }
                    other => {
                        return Err(bad_req_event(
                            state,
                            format!(
                                "unknown session.turn_detection.type {other:?}; expected \"full_duplex\""
                            ),
                            Some("session.turn_detection"),
                            client_event_id,
                        ));
                    }
                }
            }
            "input_audio_format" => {
                let Some(fmt) = value.as_str().and_then(RealtimeAudioFormat::parse) else {
                    return Err(bad_req_event(
                        state,
                        "session.input_audio_format must be \"pcm16\" or \"pcm_f32\"",
                        Some("session.input_audio_format"),
                        client_event_id,
                    ));
                };
                updated.input_audio_format = fmt;
            }
            "output_audio_format" => {
                let Some(fmt) = value.as_str().and_then(RealtimeAudioFormat::parse) else {
                    return Err(bad_req_event(
                        state,
                        "session.output_audio_format must be \"pcm16\" or \"pcm_f32\"",
                        Some("session.output_audio_format"),
                        client_event_id,
                    ));
                };
                updated.output_audio_format = fmt;
            }
            "modalities" => {
                let Some(arr) = value.as_array() else {
                    return Err(bad_req_event(
                        state,
                        "session.modalities must be an array",
                        Some("session.modalities"),
                        client_event_id,
                    ));
                };
                let mut wants_audio = false;
                let mut wants_text = false;
                for entry in arr {
                    match entry.as_str() {
                        Some("audio") => wants_audio = true,
                        Some("text") => wants_text = true,
                        _ => {
                            return Err(bad_req_event(
                                state,
                                "session.modalities entries must be \"audio\" or \"text\"",
                                Some("session.modalities"),
                                client_event_id,
                            ));
                        }
                    }
                }
                if !wants_audio {
                    return Err(bad_req_event(
                        state,
                        "session.modalities on GET /v1/realtime must include \"audio\"",
                        Some("session.modalities"),
                        client_event_id,
                    ));
                }
                if wants_text && !updated.produces_text {
                    return Err(unsupported_req_event(
                        state,
                        "text transcript modality is not supported by this audio-only model core",
                        Some("session.modalities"),
                        client_event_id,
                    ));
                }
                updated.include_transcript = wants_text;
            }
            "instructions" => {
                let next_inst = if value.is_null() {
                    String::new()
                } else if let Some(s) = value.as_str() {
                    s.to_owned()
                } else {
                    return Err(bad_req_event(
                        state,
                        "session.instructions must be a string or null",
                        Some("session.instructions"),
                        client_event_id,
                    ));
                };
                if next_inst != updated.instructions {
                    mutates_active_generation = true;
                    updated.instructions = next_inst;
                }
            }
            "voice" => {
                let next_voice = if value.is_null() {
                    None
                } else if let Some(s) = value.as_str() {
                    let trimmed = s.trim();
                    (!trimmed.is_empty()).then(|| trimmed.to_owned())
                } else {
                    return Err(bad_req_event(
                        state,
                        "session.voice must be a string or null",
                        Some("session.voice"),
                        client_event_id,
                    ));
                };
                if next_voice != updated.voice {
                    mutates_active_generation = true;
                    updated.voice = next_voice;
                }
            }
            "language" => {
                let next_lang = if value.is_null() {
                    None
                } else if let Some(s) = value.as_str() {
                    let trimmed = s.trim();
                    (!trimmed.is_empty()).then(|| trimmed.to_owned())
                } else {
                    return Err(bad_req_event(
                        state,
                        "session.language must be a string or null",
                        Some("session.language"),
                        client_event_id,
                    ));
                };
                if let Some(lang) = next_lang.as_deref() {
                    let Some(speech) = state
                        .capabilities
                        .speech
                        .as_ref()
                        .filter(|s| !s.languages.is_empty())
                    else {
                        return Err(unsupported_req_event(
                            state,
                            "language selection is not supported by this model core",
                            Some("session.language"),
                            client_event_id,
                        ));
                    };
                    if !speech.languages.iter().any(|l| l.eq_ignore_ascii_case(lang)) {
                        return Err(bad_req_event(
                            state,
                            format!("unsupported language {lang:?}"),
                            Some("session.language"),
                            client_event_id,
                        ));
                    }
                }
                if next_lang != updated.language {
                    mutates_active_generation = true;
                    updated.language = next_lang;
                }
            }
            "temperature" => {
                let Some(raw) = value.as_f64() else {
                    return Err(bad_req_event(
                        state,
                        "session.temperature must be a finite number",
                        Some("session.temperature"),
                        client_event_id,
                    ));
                };
                let temp = raw as f32;
                if !temp.is_finite() {
                    return Err(bad_req_event(
                        state,
                        "session.temperature must be a finite FP32 number",
                        Some("session.temperature"),
                        client_event_id,
                    ));
                }
                let defaults = &model.config().sampling_defaults;
                let range = model
                    .config()
                    .sampling_ranges
                    .temperature
                    .unwrap_or_else(|| SamplingRange::fixed(defaults.temperature));
                let clamped = temp.clamp(range.min, range.max);
                let mut probe = defaults.clone();
                probe.temperature = if temp == 0.0 { 0.0 } else { clamped };
                if let Err(err) = probe.validate() {
                    return Err(bad_req_event(
                        state,
                        err,
                        Some("session.temperature"),
                        client_event_id,
                    ));
                }
                if clamped.to_bits() != updated.temperature.to_bits() {
                    mutates_active_generation = true;
                    updated.temperature = clamped;
                }
            }
            "max_response_output_tokens" => {
                let next_max = if value.as_str() == Some("inf") || value.is_null() {
                    MaxOutputTokens::Infinite
                } else if let Some(n) = value.as_u64()
                    && let Ok(n32) = u32::try_from(n)
                    && n32 > 0
                    && n32 <= i32::MAX as u32
                {
                    MaxOutputTokens::Bounded(n32)
                } else {
                    return Err(bad_req_event(
                        state,
                        "session.max_response_output_tokens must be \"inf\" or a positive integer",
                        Some("session.max_response_output_tokens"),
                        client_event_id,
                    ));
                };
                if next_max != updated.max_response_output_tokens {
                    mutates_active_generation = true;
                    updated.max_response_output_tokens = next_max;
                }
            }
            "core_parameters" => {
                let Some(obj) = value.as_object() else {
                    return Err(bad_req_event(
                        state,
                        "session.core_parameters must be an object",
                        Some("session.core_parameters"),
                        client_event_id,
                    ));
                };
                let mut requested = CoreParameters::new();
                for (param_name, param_val) in obj {
                    let Some(narrowed) = param_val.as_f64().and_then(narrow_core_parameter) else {
                        return Err(bad_req_event(
                            state,
                            format!("core_parameters.{param_name} must be a finite FP32 number"),
                            Some("session.core_parameters"),
                            client_event_id,
                        ));
                    };
                    requested.insert(param_name.clone(), narrowed);
                }
                let resolved = model
                    .config()
                    .contract
                    .resolve_core_parameters(&requested)
                    .map_err(|err| {
                        bad_req_event(
                            state,
                            err,
                            Some("session.core_parameters"),
                            client_event_id,
                        )
                    })?;
                if resolved != updated.core_parameters {
                    mutates_active_generation = true;
                    updated.core_parameters = resolved;
                }
            }
            "model" => {
                let Some(requested_model) = value.as_str() else {
                    return Err(bad_req_event(
                        state,
                        "session.model must be a string",
                        Some("session.model"),
                        client_event_id,
                    ));
                };
                let matches_served = requested_model == model.config().model_id
                    || requested_model == state.response_model
                    || state.served_names.iter().any(|n| n == requested_model);
                if !matches_served {
                    return Err(realtime_error_event(
                        state,
                        StatusCode::NOT_FOUND,
                        "invalid_request_error",
                        "model_not_found",
                        format!("unknown model {requested_model:?}"),
                        Some("session.model"),
                        client_event_id,
                    ));
                }
            }
            other => {
                return Err(bad_req_event(
                    state,
                    format!("unsupported realtime session field {other:?}"),
                    Some("session"),
                    client_event_id,
                ));
            }
        }
    }

    if has_active_response && mutates_active_generation {
        return Err(bad_req_event(
            state,
            "cannot modify prompt or sampling session settings while a realtime response is active; send response.cancel first",
            Some("session"),
            client_event_id,
        ));
    }

    Ok(updated)
}

async fn recv_active_event(
    active: &mut Option<ActiveRealtimeResponse>,
) -> Option<GenerationEvent> {
    match active.as_mut() {
        Some(resp) => resp.generation.events.recv().await,
        None => std::future::pending().await,
    }
}

async fn handle_generation_event(
    state: &HttpState,
    model: &ModelRuntime,
    session: &RealtimeSessionConfig,
    active_slot: &mut Option<ActiveRealtimeResponse>,
    socket: &mut WebSocket,
    maybe_event: Option<GenerationEvent>,
) -> bool {
    let Some(active) = active_slot.as_mut() else {
        return true;
    };
    match maybe_event {
        Some(GenerationEvent::AudioChunk {
            sample_rate,
            channels,
            planar,
        }) => {
            if sample_rate == session.audio_output.sample_rate
                && channels == session.audio_output.channels
                && let Some(delta_b64) =
                    encode_planar_to_base64(&planar, channels, session.output_audio_format)
            {
                let samples_per_channel = planar.len() / usize::from(channels).max(1);
                model
                    .metrics()
                    .record_realtime_output_frame(samples_per_channel, sample_rate);
                let evt = json!({
                    "type": "response.audio.delta",
                    "event_id": next_prefixed_id(state, "evt"),
                    "response_id": active.response_id,
                    "item_id": active.item_id,
                    "output_index": 0,
                    "content_index": 0,
                    "delta": delta_b64,
                });
                state.touch_activity();
                if !send_json(socket, evt).await {
                    return false;
                }
            }
            true
        }
        Some(GenerationEvent::Token(token_id)) => {
            active.output_tokens = active.output_tokens.saturating_add(1);
            if session.include_transcript
                && let Some(delta_text) = active.decode_token_utf8(state, model, token_id)
            {
                let evt = json!({
                    "type": "response.audio_transcript.delta",
                    "event_id": next_prefixed_id(state, "evt"),
                    "response_id": active.response_id,
                    "item_id": active.item_id,
                    "output_index": 0,
                    "content_index": 0,
                    "delta": delta_text,
                });
                state.touch_activity();
                if !send_json(socket, evt).await {
                    return false;
                }
            }
            true
        }
        Some(GenerationEvent::LogprobToken(lp)) => {
            active.output_tokens = active.output_tokens.saturating_add(1);
            if session.include_transcript
                && let Some(delta_text) = active.decode_token_utf8(state, model, lp.token)
            {
                let evt = json!({
                    "type": "response.audio_transcript.delta",
                    "event_id": next_prefixed_id(state, "evt"),
                    "response_id": active.response_id,
                    "item_id": active.item_id,
                    "output_index": 0,
                    "content_index": 0,
                    "delta": delta_text,
                });
                state.touch_activity();
                if !send_json(socket, evt).await {
                    return false;
                }
            }
            true
        }
        Some(GenerationEvent::Finished {
            prompt_tokens,
            generated_tokens,
            ..
        }) => {
            let mut finished_resp = active_slot.take().unwrap();
            if session.include_transcript
                && let Some(tail_text) = finished_resp.flush_trailing_utf8()
            {
                let evt = json!({
                    "type": "response.audio_transcript.delta",
                    "event_id": next_prefixed_id(state, "evt"),
                    "response_id": finished_resp.response_id,
                    "item_id": finished_resp.item_id,
                    "output_index": 0,
                    "content_index": 0,
                    "delta": tail_text,
                });
                if !send_json(socket, evt).await {
                    return false;
                }
            }
            finished_resp.generation.complete_output();
            finished_resp
                .metrics_guard
                .finish(super::metrics::RealtimeResponseStatus::Completed);
            let done = json!({
                "type": "response.done",
                "event_id": next_prefixed_id(state, "evt"),
                "response": {
                    "id": finished_resp.response_id,
                    "object": "realtime.response",
                    "status": "completed",
                    "usage": {
                        "input_tokens": prompt_tokens,
                        "output_tokens": generated_tokens,
                        "total_tokens": prompt_tokens + generated_tokens as usize,
                    }
                }
            });
            state.touch_activity();
            send_json(socket, done).await
        }
        Some(GenerationEvent::AdmissionRejected(err) | GenerationEvent::Error(err)) => {
            let mut failed_resp = active_slot.take().unwrap();
            failed_resp
                .metrics_guard
                .finish(super::metrics::RealtimeResponseStatus::Failed);
            let status = super::status(&err);
            let code = super::error_code(&err);
            let err_evt = realtime_error_event(
                state,
                status,
                "server_error",
                code,
                &err,
                None,
                None,
            );
            if !send_json(socket, err_evt).await {
                return false;
            }
            let done = json!({
                "type": "response.done",
                "event_id": next_prefixed_id(state, "evt"),
                "response": {
                    "id": failed_resp.response_id,
                    "object": "realtime.response",
                    "status": "failed",
                    "usage": {
                        "input_tokens": failed_resp.prompt_tokens,
                        "output_tokens": failed_resp.output_tokens,
                        "total_tokens": failed_resp.prompt_tokens + failed_resp.output_tokens as usize,
                    }
                }
            });
            send_json(socket, done).await
        }
        None => {
            let mut failed_resp = active_slot.take().unwrap();
            failed_resp
                .metrics_guard
                .finish(super::metrics::RealtimeResponseStatus::Failed);
            let done = json!({
                "type": "response.done",
                "event_id": next_prefixed_id(state, "evt"),
                "response": {
                    "id": failed_resp.response_id,
                    "object": "realtime.response",
                    "status": "failed",
                }
            });
            send_json(socket, done).await
        }
        Some(
            GenerationEvent::Protocol(_)
            | GenerationEvent::PromptLogprobs { .. }
            | GenerationEvent::ObservedToken { .. },
        ) => true,
    }
}

#[allow(clippy::too_many_arguments)]
async fn serve_realtime_socket(
    state: Arc<HttpState>,
    model: Arc<ModelRuntime>,
    step_audio: StepAudioCapabilities,
    audio_output: AudioOutputVariant,
    mut socket: WebSocket,
    _ws_permit: OwnedSemaphorePermit,
    _session_guard: super::metrics::RealtimeSessionGuard,
    timeouts: WebSocketTimeouts,
) {
    let produces_text = state.capabilities.produces(Modality::Text);
    let default_core_params = model
        .config()
        .contract
        .resolve_core_parameters(&CoreParameters::new())
        .unwrap_or_default();
    let default_language = state
        .capabilities
        .speech
        .as_ref()
        .and_then(|s| (!s.default_language.is_empty()).then(|| s.default_language.clone()));
    let mut session = RealtimeSessionConfig {
        id: next_prefixed_id(&state, "sess"),
        model: state.response_model.clone(),
        produces_text,
        include_transcript: produces_text,
        instructions: String::new(),
        voice: None,
        language: default_language,
        input_audio_format: RealtimeAudioFormat::Pcm16,
        output_audio_format: RealtimeAudioFormat::Pcm16,
        temperature: model.config().sampling_defaults.temperature,
        max_response_output_tokens: MaxOutputTokens::Infinite,
        core_parameters: default_core_params,
        step_audio,
        audio_output,
    };

    let created = json!({
        "type": "session.created",
        "event_id": next_prefixed_id(&state, "evt"),
        "session": session.to_json(),
    });
    if !send_json(&mut socket, created).await {
        return;
    }

    let mut staging = StagingAudioBuffer::new(step_audio);
    let mut active: Option<ActiveRealtimeResponse> = None;
    let mut shutdown_rx = state.shutdown_tx.subscribe();
    let mut awaiting_pong = false;
    let mut deadline = tokio::time::Instant::now() + timeouts.idle_timeout;

    loop {
        if *shutdown_rx.borrow() {
            if let Some(resp) = active.take() {
                resp.cancel_and_drain_quiet().await;
            }
            let _ = socket.send(Message::Close(None)).await;
            return;
        }

        tokio::select! {
            biased;
            _ = shutdown_rx.changed() => {
                if *shutdown_rx.borrow() {
                    if let Some(resp) = active.take() {
                        resp.cancel_and_drain_quiet().await;
                    }
                    let _ = socket.send(Message::Close(None)).await;
                    return;
                }
            }
            gen_event = recv_active_event(&mut active) => {
                awaiting_pong = false;
                deadline = tokio::time::Instant::now() + timeouts.idle_timeout;
                if !handle_generation_event(
                    &state,
                    &model,
                    &session,
                    &mut active,
                    &mut socket,
                    gen_event,
                )
                .await
                {
                    if let Some(resp) = active.take() {
                        resp.cancel_and_drain_quiet().await;
                    }
                    return;
                }
            }
            incoming = socket.next() => {
                let Some(Ok(frame)) = incoming else {
                    break;
                };
                awaiting_pong = false;
                deadline = tokio::time::Instant::now() + timeouts.idle_timeout;
                match frame {
                    Message::Close(_) => {
                        if let Some(resp) = active.take() {
                            resp.cancel_and_drain_quiet().await;
                        }
                        let _ = socket.send(Message::Close(None)).await;
                        return;
                    }
                    Message::Ping(payload) => {
                        if socket.send(Message::Pong(payload)).await.is_err() {
                            break;
                        }
                    }
                    Message::Pong(_) => {}
                    Message::Binary(_) => {
                        let evt = realtime_error_event(
                            &state,
                            StatusCode::BAD_REQUEST,
                            "invalid_request_error",
                            "invalid_request",
                            "GET /v1/realtime expects UTF-8 JSON text events with base64 audio payloads",
                            None,
                            None,
                        );
                        if !send_json(&mut socket, evt).await {
                            break;
                        }
                    }
                    Message::Text(text) => {
                        state.touch_activity();
                        if !handle_client_text_event(
                            &state,
                            &model,
                            &mut session,
                            &mut staging,
                            &mut active,
                            &mut socket,
                            &text,
                        )
                        .await
                        {
                            break;
                        }
                    }
                }
            }
            _ = tokio::time::sleep_until(deadline) => {
                if awaiting_pong {
                    break;
                }
                if socket.send(Message::Ping(Vec::new().into())).await.is_err() {
                    break;
                }
                awaiting_pong = true;
                deadline = tokio::time::Instant::now() + timeouts.ping_timeout;
            }
        }
    }

    if let Some(resp) = active.take() {
        resp.cancel_and_drain_quiet().await;
    }
    let _ = Instant::now();
}

async fn drain_if_closed(
    state: &HttpState,
    model: &ModelRuntime,
    session: &RealtimeSessionConfig,
    active: &mut Option<ActiveRealtimeResponse>,
    socket: &mut WebSocket,
) -> bool {
    if active.as_ref().is_some_and(|a| a.sender.is_closed()) {
        while active.is_some() {
            let evt = active.as_mut().unwrap().generation.events.recv().await;
            if !handle_generation_event(state, model, session, active, socket, evt).await {
                return false;
            }
        }
    }
    true
}

#[allow(clippy::too_many_arguments)]
async fn handle_client_text_event(
    state: &Arc<HttpState>,
    model: &Arc<ModelRuntime>,
    session: &mut RealtimeSessionConfig,
    staging: &mut StagingAudioBuffer,
    active: &mut Option<ActiveRealtimeResponse>,
    socket: &mut WebSocket,
    raw_text: &str,
) -> bool {
    let parsed: Value = match serde_json::from_str(raw_text) {
        Ok(v) => v,
        Err(err) => {
            return send_json(
                socket,
                bad_req_event(state, format!("malformed JSON client event: {err}"), None, None),
            )
            .await;
        }
    };
    let Some(obj) = parsed.as_object() else {
        return send_json(
            socket,
            bad_req_event(state, "realtime client event must be a JSON object", None, None),
        )
        .await;
    };
    let client_event_id = obj.get("event_id").and_then(Value::as_str);
    let Some(event_type) = obj.get("type").and_then(Value::as_str) else {
        return send_json(
            socket,
            bad_req_event(
                state,
                "realtime client event requires a string \"type\" field",
                Some("type"),
                client_event_id,
            ),
        )
        .await;
    };

    match event_type {
        "session.update" => {
            if !drain_if_closed(state, model, session, active, socket).await {
                return false;
            }
            let Some(patch) = obj.get("session").and_then(Value::as_object) else {
                return send_json(
                    socket,
                    bad_req_event(
                        state,
                        "session.update requires a \"session\" object",
                        Some("session"),
                        client_event_id,
                    ),
                )
                .await;
            };
            match apply_session_update(
                state,
                model,
                session,
                active.is_some(),
                patch,
                client_event_id,
            ) {
                Ok(next_session) => {
                    *session = next_session;
                    let evt = json!({
                        "type": "session.updated",
                        "event_id": next_prefixed_id(state, "evt"),
                        "session": session.to_json(),
                    });
                    send_json(socket, evt).await
                }
                Err(err_evt) => send_json(socket, err_evt).await,
            }
        }
        "input_audio_buffer.append" => {
            let Some(audio_b64) = obj.get("audio").and_then(Value::as_str) else {
                return send_json(
                    socket,
                    bad_req_event(
                        state,
                        "input_audio_buffer.append requires a base64 string \"audio\" field",
                        Some("audio"),
                        client_event_id,
                    ),
                )
                .await;
            };
            if audio_b64.is_empty() {
                return true;
            }
            let raw_bytes = match decode_base64_audio_chunk(audio_b64) {
                Ok(bytes) => bytes,
                Err(msg) => {
                    return send_json(
                        socket,
                        bad_req_event(state, msg, Some("audio"), client_event_id),
                    )
                    .await;
                }
            };
            let (incoming_planar, incoming_samples) = match decode_interleaved_to_planar(
                &raw_bytes,
                session.input_audio_format,
                session.step_audio.channels,
            ) {
                Ok(decoded) => decoded,
                Err(msg) => {
                    return send_json(
                        socket,
                        bad_req_event(state, msg, Some("audio"), client_event_id),
                    )
                    .await;
                }
            };
            if incoming_samples == 0 {
                return true;
            }

            if !drain_if_closed(state, model, session, active, socket).await {
                return false;
            }

            let full_frames =
                (staging.staged_samples() + incoming_samples) / session.step_audio.samples_per_step;
            if full_frames > REALTIME_STEP_AUDIO_QUEUE_CAPACITY {
                model.metrics().realtime_buffer_overflow();
                let evt = realtime_error_event(
                    state,
                    StatusCode::TOO_MANY_REQUESTS,
                    "rate_limit_error",
                    "input_audio_buffer_overflow",
                    format!(
                        "input_audio_buffer.append produces {full_frames} step frames, exceeding the {REALTIME_STEP_AUDIO_QUEUE_CAPACITY}-frame queue capacity"
                    ),
                    Some("audio"),
                    client_event_id,
                );
                return send_json(socket, evt).await;
            }

            if full_frames > 0 && active.is_none() {
                match start_active_response(state, model, session, socket, client_event_id).await {
                    Ok(Some(started)) => *active = Some(started),
                    Ok(None) => return true,
                    Err(()) => return false,
                }
            }

            let (frames, remainder) = staging.plan_append(&incoming_planar, incoming_samples);
            if !frames.is_empty() {
                let frame_count = frames.len() as u64;
                let total_samples = frames.len() * session.step_audio.samples_per_step;
                let push_res = active
                    .as_ref()
                    .expect("active response started for frames")
                    .sender
                    .try_push_many(frames);
                if let Err(err) = push_res {
                    return send_step_push_error(
                        state,
                        model,
                        session,
                        active,
                        socket,
                        err,
                        Some("audio"),
                        "active realtime generation closed while appending audio; retry append",
                        client_event_id,
                    )
                    .await;
                }
                model.metrics().record_realtime_input_frames(
                    frame_count,
                    total_samples,
                    session.step_audio.sample_rate,
                );
            }
            staging.commit_planned(remainder);
            true
        }
        "input_audio_buffer.commit" => {
            if !drain_if_closed(state, model, session, active, socket).await {
                return false;
            }
            if let Some(tail_frame) = staging.peek_partial_tail() {
                if active.is_none() {
                    match start_active_response(state, model, session, socket, client_event_id)
                        .await
                    {
                        Ok(Some(started)) => *active = Some(started),
                        Ok(None) => return true,
                        Err(()) => return false,
                    }
                }
                let tail_samples = tail_frame.samples_per_channel;
                let push_res = active
                    .as_ref()
                    .expect("active response started for commit")
                    .sender
                    .try_push(tail_frame);
                match push_res {
                    Ok(()) => {
                        staging.clear();
                        model.metrics().record_realtime_input_frames(
                            1,
                            tail_samples,
                            session.step_audio.sample_rate,
                        );
                    }
                    Err(err) => {
                        return send_step_push_error(
                            state,
                            model,
                            session,
                            active,
                            socket,
                            err,
                            None,
                            "active realtime generation closed before commit could flush",
                            client_event_id,
                        )
                        .await;
                    }
                }
            }
            let committed = json!({
                "type": "input_audio_buffer.committed",
                "event_id": next_prefixed_id(state, "evt"),
            });
            send_json(socket, committed).await
        }
        "input_audio_buffer.clear" => {
            staging.clear();
            if let Some(resp) = active.as_ref() {
                let _ = resp.sender.clear();
            }
            model.metrics().realtime_buffer_cleared();
            let cleared = json!({
                "type": "input_audio_buffer.cleared",
                "event_id": next_prefixed_id(state, "evt"),
            });
            send_json(socket, cleared).await
        }
        "response.create" => {
            if !drain_if_closed(state, model, session, active, socket).await {
                return false;
            }
            if active.is_some() {
                return send_json(
                    socket,
                    bad_req_event(
                        state,
                        "a full-duplex realtime response is already active on this session",
                        None,
                        client_event_id,
                    ),
                )
                .await;
            }
            match start_active_response(state, model, session, socket, client_event_id).await {
                Ok(Some(started)) => {
                    *active = Some(started);
                    true
                }
                Ok(None) => true,
                Err(()) => false,
            }
        }
        "response.cancel" => {
            if !drain_if_closed(state, model, session, active, socket).await {
                return false;
            }
            let Some(mut cancelled_resp) = active.take() else {
                return send_json(
                    socket,
                    bad_req_event(state, "no active realtime response to cancel", None, client_event_id),
                )
                .await;
            };
            let response_id = cancelled_resp.response_id.clone();
            let prompt_tokens = cancelled_resp.prompt_tokens;
            let output_tokens = cancelled_resp.output_tokens;
            cancelled_resp.generation.cancel();
            cancelled_resp.sender.close();
            let _ = tokio::time::timeout(WEBSOCKET_DRAIN_TIMEOUT, async {
                while let Some(event) = cancelled_resp.generation.events.recv().await {
                    if matches!(
                        event,
                        GenerationEvent::Finished { .. }
                            | GenerationEvent::AdmissionRejected(_)
                            | GenerationEvent::Error(_)
                    ) {
                        cancelled_resp.generation.complete_output();
                        break;
                    }
                }
            })
            .await;
            drop(cancelled_resp);
            let done = json!({
                "type": "response.done",
                "event_id": next_prefixed_id(state, "evt"),
                "response": {
                    "id": response_id,
                    "object": "realtime.response",
                    "status": "cancelled",
                    "usage": {
                        "input_tokens": prompt_tokens,
                        "output_tokens": output_tokens,
                        "total_tokens": prompt_tokens + output_tokens as usize,
                    }
                }
            });
            send_json(socket, done).await
        }
        other => {
            send_json(
                socket,
                bad_req_event(
                    state,
                    format!("unsupported realtime client event type {other:?}"),
                    Some("type"),
                    client_event_id,
                ),
            )
            .await
        }
    }
}

#[allow(clippy::too_many_arguments)]
async fn send_step_push_error(
    state: &Arc<HttpState>,
    model: &Arc<ModelRuntime>,
    session: &RealtimeSessionConfig,
    active: &mut Option<ActiveRealtimeResponse>,
    socket: &mut WebSocket,
    err: StepAudioPushError,
    param: Option<&str>,
    closed_msg: &str,
    client_event_id: Option<&str>,
) -> bool {
    let evt = match err {
        StepAudioPushError::Full => {
            model.metrics().realtime_buffer_overflow();
            realtime_error_event(
                state,
                StatusCode::TOO_MANY_REQUESTS,
                "rate_limit_error",
                "input_audio_buffer_overflow",
                format!(
                    "step audio input queue ({REALTIME_STEP_AUDIO_QUEUE_CAPACITY} frames) is full; await model consumption or clear the buffer"
                ),
                param,
                client_event_id,
            )
        }
        StepAudioPushError::Closed => {
            if !drain_if_closed(state, model, session, active, socket).await {
                return false;
            }
            realtime_error_event(
                state,
                StatusCode::CONFLICT,
                "invalid_request_error",
                "conflict",
                closed_msg,
                param,
                client_event_id,
            )
        }
        StepAudioPushError::Invalid(msg) => bad_req_event(state, msg, param, client_event_id),
    };
    send_json(socket, evt).await
}

struct OmniConnectInit {
    initial_mode: String,
    served_model_label: String,
    map_dialect_greeting: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum OmniWireDialect {
    MapRealtime,
    OpenAiRealtime,
}

struct OmniSessionState {
    id: String,
    model_label: String,
    mode: String,
    initialized: bool,
    fc_duplex: bool,
    system_prompt: String,
    tools: Vec<Value>,
    enable_thinking: Option<bool>,
    max_spoken_tokens: u32,
    max_buffered_audio_units: usize,
    input_audio_format: RealtimeAudioFormat,
    temperature: f32,
    messages: Vec<Value>,
    rolling_audio_samples: Vec<f32>,
    utterance_peak_rms: f32,
    latest_frame_uri: Option<String>,
    pending_tool_results: Vec<(String, String)>,
    streaming_tool_deltas: std::collections::HashMap<String, String>,
    pending_events: Vec<(String, String)>,
    seen_input_ids: std::collections::HashSet<String>,
    unit_index: u64,
    tool_seq: u64,
}

impl OmniSessionState {
    fn new(state: &HttpState, model: &ModelRuntime, init: &OmniConnectInit) -> Self {
        Self {
            id: next_prefixed_id(state, "sess"),
            model_label: init.served_model_label.clone(),
            mode: init.initial_mode.clone(),
            initialized: !init.map_dialect_greeting,
            fc_duplex: false,
            messages: Vec::new(),
            system_prompt: String::new(),
            tools: Vec::new(),
            enable_thinking: None,
            max_spoken_tokens: 512,
            max_buffered_audio_units: 28,
            input_audio_format: RealtimeAudioFormat::Pcm16,
            temperature: model.config().sampling_defaults.temperature,
            rolling_audio_samples: Vec::new(),
            utterance_peak_rms: 0.0,
            latest_frame_uri: None,
            pending_tool_results: Vec::new(),
            streaming_tool_deltas: std::collections::HashMap::new(),
            pending_events: Vec::new(),
            seen_input_ids: std::collections::HashSet::new(),
            unit_index: 0,
            tool_seq: 0,
        }
    }

    fn openai_session_json(&self, model: &ModelRuntime) -> Value {
        let sr = model.config().contract.audio_input.sample_rate;
        let ch = model.config().contract.audio_input.channels;
        json!({
            "id": self.id,
            "object": "realtime.session",
            "model": self.model_label,
            "mode": self.mode,
            "modalities": ["text"],
            "instructions": self.system_prompt,
            "input_audio_format": self.input_audio_format.as_str(),
            "input_audio_sample_rate": sr,
            "input_audio_channels": ch,
            "turn_detection": Value::Null,
            "temperature": self.temperature,
            "max_response_output_tokens": self.max_spoken_tokens,
        })
    }

    fn next_tool_id(&mut self) -> String {
        self.tool_seq = self.tool_seq.saturating_add(1);
        let suffix_start = self.id.len().saturating_sub(6);
        format!("call_{}_{:03}", &self.id[suffix_start..], self.tool_seq)
    }

    fn set_system_prompt(&mut self, prompt: String) {
        self.system_prompt = prompt.clone();
        if prompt.is_empty() {
            if self
                .messages
                .first()
                .is_some_and(|m| m.get("role").and_then(Value::as_str) == Some("system"))
            {
                self.messages.remove(0);
            }
        } else if let Some(first) = self
            .messages
            .first_mut()
            .filter(|m| m.get("role").and_then(Value::as_str) == Some("system"))
        {
            first["content"] = Value::String(prompt);
        } else {
            self.messages
                .insert(0, json!({"role": "system", "content": prompt}));
        }
    }

    fn retire_prior_input_audio_messages(&mut self) {
        for msg in &mut self.messages {
            if msg.get("role").and_then(Value::as_str) != Some("user") {
                continue;
            }
            let Some(parts) = msg.get("content").and_then(Value::as_array) else {
                continue;
            };
            if !parts
                .iter()
                .any(|p| p.get("type").and_then(Value::as_str) == Some("input_audio"))
            {
                continue;
            }
            let mut next_parts = Vec::with_capacity(parts.len());
            for part in parts {
                if part.get("type").and_then(Value::as_str) == Some("input_audio") {
                    next_parts.push(json!({"type": "text", "text": "[Prior spoken user audio]"}));
                } else {
                    next_parts.push(part.clone());
                }
            }
            if next_parts.len() == 1
                && next_parts[0].get("type").and_then(Value::as_str) == Some("text")
            {
                let txt = next_parts[0]
                    .get("text")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_owned();
                *msg = json!({"role": "user", "content": txt});
            } else {
                msg["content"] = Value::Array(next_parts);
            }
        }
    }

    fn prune_old_message_images(&mut self, max_retained: usize) {
        let mut image_indices = Vec::new();
        for (idx, msg) in self.messages.iter().enumerate() {
            if msg.get("role").and_then(Value::as_str) == Some("user")
                && msg
                    .get("content")
                    .and_then(Value::as_array)
                    .is_some_and(|parts| {
                        parts
                            .iter()
                            .any(|p| p.get("type").and_then(Value::as_str) == Some("image_url"))
                    })
            {
                image_indices.push(idx);
            }
        }
        let drop_count = image_indices.len().saturating_sub(max_retained.max(1));
        for &idx in &image_indices[..drop_count] {
            let Some(parts) = self.messages[idx]
                .get("content")
                .and_then(Value::as_array)
                .cloned()
            else {
                continue;
            };
            let retained: Vec<Value> = parts
                .into_iter()
                .filter(|p| p.get("type").and_then(Value::as_str) != Some("image_url"))
                .collect();
            if retained
                .iter()
                .any(|p| p.get("type").and_then(Value::as_str) == Some("input_audio"))
            {
                self.messages[idx] = json!({"role": "user", "content": retained});
            } else {
                let joined: Vec<&str> = retained
                    .iter()
                    .filter(|p| p.get("type").and_then(Value::as_str) == Some("text"))
                    .filter_map(|p| p.get("text").and_then(Value::as_str))
                    .filter(|s| !s.is_empty())
                    .collect();
                let summary = if joined.is_empty() {
                    "[Prior video frame]".to_owned()
                } else {
                    joined.join("\n")
                };
                self.messages[idx] = json!({"role": "user", "content": summary});
            }
        }
    }
}

struct ActiveOmniToolCall {
    id: String,
    name: String,
    arguments: String,
}

struct ActiveOmniResponse<'a> {
    dialect: OmniWireDialect,
    fc_duplex: bool,
    unit_index: u64,
    input_id: String,
    response_id: String,
    item_id: String,
    generation: Generation,
    decoder: output::Decoder<'a, OutputPipeline>,
    _ingress_permit: Arc<OwnedSemaphorePermit>,
    metrics_guard: super::metrics::RealtimeResponseGuard,
    prompt_tokens: usize,
    output_tokens: u32,
    think_opened: bool,
    think_full: String,
    spoken_full: String,
    tool_calls: Vec<ActiveOmniToolCall>,
    committed_tool_calls: Vec<Value>,
}

impl ActiveOmniResponse<'_> {
    async fn cancel_and_drain_quiet(mut self) {
        self.decoder.abort(Termination::Cancelled);
        self.generation.cancel();
        let _ = tokio::time::timeout(WEBSOCKET_DRAIN_TIMEOUT, async {
            while let Some(event) = self.generation.events.recv().await {
                if matches!(
                    event,
                    GenerationEvent::Finished { .. }
                        | GenerationEvent::AdmissionRejected(_)
                        | GenerationEvent::Error(_)
                ) {
                    self.generation.complete_output();
                    break;
                }
            }
        })
        .await;
    }
}

async fn recv_active_omni_event(
    active: &mut Option<ActiveOmniResponse<'_>>,
) -> Option<GenerationEvent> {
    match active.as_mut() {
        Some(resp) => resp.generation.events.recv().await,
        None => std::future::pending().await,
    }
}

fn omni_as_bool(value: Option<&Value>, default: bool) -> bool {
    let Some(v) = value else {
        return default;
    };
    match v {
        Value::Null => default,
        Value::Bool(b) => *b,
        Value::Number(n) => n.as_f64().is_some_and(|f| f != 0.0),
        Value::String(s) => match s.trim().to_ascii_lowercase().as_str() {
            "" | "0" | "false" | "no" | "off" | "none" | "null" => false,
            "fc" | "fc_duplex" | "true" | "1" | "yes" | "on" => true,
            _ => true,
        },
        Value::Array(a) => !a.is_empty(),
        Value::Object(o) => !o.is_empty(),
    }
}

fn strip_data_uri_base64(raw: &str) -> &str {
    let trimmed = raw.trim();
    if let Some(rest) = trimmed.strip_prefix("data:")
        && let Some((_, b64)) = rest.split_once(";base64,")
    {
        return b64.trim();
    }
    trimmed
}

fn decode_omni_audio_samples(
    raw_value: &Value,
    target_sample_rate: u32,
    fallback_format: RealtimeAudioFormat,
) -> std::result::Result<Vec<f32>, String> {
    let raw_str = match raw_value {
        Value::String(s) => s.as_str(),
        Value::Object(obj) => obj
            .get("data")
            .or_else(|| obj.get("audio"))
            .or_else(|| obj.get("audio_base64"))
            .and_then(Value::as_str)
            .ok_or_else(|| "audio object requires a base64 string \"data\" field".to_owned())?,
        _ => return Err("audio field must be a base64 string".to_owned()),
    };
    let clean_b64: String = strip_data_uri_base64(raw_str)
        .chars()
        .filter(|c| !c.is_ascii_whitespace())
        .collect();
    if clean_b64.is_empty() {
        return Ok(Vec::new());
    }
    let bytes = base64::engine::general_purpose::STANDARD
        .decode(&clean_b64)
        .or_else(|_| base64::engine::general_purpose::STANDARD_NO_PAD.decode(&clean_b64))
        .map_err(|e| format!("invalid base64 audio payload: {e}"))?;
    if bytes.is_empty() {
        return Ok(Vec::new());
    }
    if bytes.len() >= 12 && &bytes[0..4] == b"RIFF" && &bytes[8..12] == b"WAVE" {
        let decoded =
            tinymp4::decode_wav(&bytes).map_err(|e| format!("invalid WAV audio: {e}"))?;
        let ch = usize::from(decoded.channels);
        if ch == 0 || decoded.sample_rate == 0 || !decoded.planar.len().is_multiple_of(ch) {
            return Err("invalid WAV audio geometry".to_owned());
        }
        let samples = decoded.planar.len() / ch;
        let mono = if ch == 1 {
            decoded.planar
        } else {
            let mut mixed = vec![0.0f32; samples];
            let scale = 1.0 / (ch as f32);
            for c in 0..ch {
                for (i, dst) in mixed.iter_mut().enumerate() {
                    *dst += decoded.planar[c * samples + i] * scale;
                }
            }
            mixed
        };
        if decoded.sample_rate == target_sample_rate {
            return Ok(mono);
        }
        return tinymp4::resample_planar_f32(&mono, 1, decoded.sample_rate, 1, target_sample_rate)
            .map_err(|e| format!("failed to resample WAV audio: {e}"));
    }

    match fallback_format {
        RealtimeAudioFormat::PcmF32 => {
            if !bytes.len().is_multiple_of(4) {
                return Err("float32 PCM audio byte length must be a multiple of 4".to_owned());
            }
            let mut out = Vec::with_capacity(bytes.len() / 4);
            for chunk in bytes.chunks_exact(4) {
                let s = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                if !s.is_finite() {
                    return Err("float32 PCM audio contains non-finite samples".to_owned());
                }
                out.push(s.clamp(-1.0, 1.0));
            }
            Ok(out)
        }
        RealtimeAudioFormat::Pcm16 => {
            if !bytes.len().is_multiple_of(2) {
                return Err("pcm16 audio byte length must be a multiple of 2".to_owned());
            }
            let mut out = Vec::with_capacity(bytes.len() / 2);
            for chunk in bytes.chunks_exact(2) {
                let s = i16::from_le_bytes([chunk[0], chunk[1]]);
                out.push(f32::from(s) / 32768.0);
            }
            Ok(out)
        }
    }
}

fn normalize_omni_frame_data_uri(frame_val: &Value) -> std::result::Result<String, String> {
    let raw = match frame_val {
        Value::String(s) => s.trim(),
        Value::Object(obj) => obj
            .get("data")
            .or_else(|| obj.get("image_url"))
            .or_else(|| obj.get("url"))
            .and_then(Value::as_str)
            .map(str::trim)
            .ok_or_else(|| "video frame object requires a string data/url field".to_owned())?,
        _ => return Err("video frame entry must be a base64 string or data URI".to_owned()),
    };
    if raw.starts_with("data:image/") && raw.contains(";base64,") {
        return Ok(raw.to_owned());
    }
    let clean_b64: String = strip_data_uri_base64(raw)
        .chars()
        .filter(|c| !c.is_ascii_whitespace())
        .collect();
    let decoded = base64::engine::general_purpose::STANDARD
        .decode(&clean_b64)
        .or_else(|_| base64::engine::general_purpose::STANDARD_NO_PAD.decode(&clean_b64))
        .map_err(|e| format!("invalid base64 video frame: {e}"))?;
    let mime = if decoded.starts_with(b"\x89PNG\r\n\x1a\n") {
        "image/png"
    } else if decoded.starts_with(b"\xff\xd8\xff") {
        "image/jpeg"
    } else if decoded.len() >= 12 && &decoded[0..4] == b"RIFF" && &decoded[8..12] == b"WEBP" {
        "image/webp"
    } else {
        return Err("unsupported video frame format; expected PNG, JPEG, or WebP".to_owned());
    };
    let canonical = base64::engine::general_purpose::STANDARD.encode(&decoded);
    Ok(format!("data:{mime};base64,{canonical}"))
}

fn pcm_rms(samples: &[f32]) -> f32 {
    if samples.is_empty() {
        return 0.0;
    }
    let sum_sq: f64 = samples
        .iter()
        .map(|&s| {
            let d = f64::from(s);
            d * d
        })
        .sum();
    (sum_sq / (samples.len() as f64)).sqrt() as f32
}

#[allow(clippy::too_many_arguments)]
async fn interrupt_active_omni_response(
    state: &HttpState,
    session: &mut OmniSessionState,
    active_slot: &mut Option<ActiveOmniResponse<'_>>,
    socket: &mut WebSocket,
    reason: &str,
) -> bool {
    let Some(active) = active_slot.take() else {
        return true;
    };
    let dialect = active.dialect;
    let fc_duplex = active.fc_duplex;
    let unit_index = active.unit_index;
    let response_id = active.response_id.clone();
    let prompt_tokens = active.prompt_tokens;
    let output_tokens = active.output_tokens;
    let partial = active.spoken_full.trim().to_owned();
    active
        .metrics_guard
        .clone_cancelled_or_noop();
    active.cancel_and_drain_quiet().await;
    if !partial.is_empty() {
        session.messages.push(json!({
            "role": "assistant",
            "content": format!("{partial} [interrupted]"),
        }));
    }
    match dialect {
        OmniWireDialect::MapRealtime => {
            if fc_duplex {
                send_json(
                    socket,
                    json!({
                        "type": "response.spoken.end",
                        "unit_index": unit_index,
                        "reason": "turn_eos",
                        "interrupted": true,
                    }),
                )
                .await
            } else {
                if !send_json(
                    socket,
                    json!({"type": "response.output.delta", "kind": "listen"}),
                )
                .await
                {
                    return false;
                }
                send_json(
                    socket,
                    json!({
                        "type": "response.done",
                        "reason": reason,
                        "response_id": response_id,
                    }),
                )
                .await
            }
        }
        OmniWireDialect::OpenAiRealtime => {
            send_json(
                socket,
                json!({
                    "type": "response.done",
                    "event_id": next_prefixed_id(state, "evt"),
                    "response": {
                        "id": response_id,
                        "object": "realtime.response",
                        "status": "cancelled",
                        "usage": {
                            "input_tokens": prompt_tokens,
                            "output_tokens": output_tokens,
                            "total_tokens": prompt_tokens + output_tokens as usize,
                        }
                    }
                }),
            )
            .await
        }
    }
}

trait RealtimeGuardCancelExt {
    fn clone_cancelled_or_noop(&self) {}
}
impl RealtimeGuardCancelExt for super::metrics::RealtimeResponseGuard {}

#[allow(clippy::too_many_arguments)]
async fn start_omni_turn_response<'a>(
    state: &'a Arc<HttpState>,
    model: &'a Arc<ModelRuntime>,
    grammar: &Arc<GrammarCompiler>,
    session: &mut OmniSessionState,
    dialect: OmniWireDialect,
    input_id: String,
    unit_index: u64,
    socket: &mut WebSocket,
    client_event_id: Option<&str>,
) -> std::result::Result<Option<ActiveOmniResponse<'a>>, ()> {
    let ingress_permit = match admit_generation_with_wake(state).await {
        Ok(permit) => permit,
        Err((status, msg)) => {
            let err_evt = match dialect {
                OmniWireDialect::MapRealtime => {
                    json!({"type": "error", "error": {"code": "worker_busy", "message": msg}})
                }
                OmniWireDialect::OpenAiRealtime => realtime_error_event(
                    state,
                    status,
                    if status == StatusCode::TOO_MANY_REQUESTS {
                        "rate_limit_error"
                    } else {
                        "server_error"
                    },
                    if status == StatusCode::TOO_MANY_REQUESTS {
                        "capacity_exhausted"
                    } else {
                        "server_unavailable"
                    },
                    msg,
                    None,
                    client_event_id,
                ),
            };
            if !send_json(socket, err_evt).await {
                return Err(());
            }
            return Ok(None);
        }
    };

    session.prune_old_message_images(8);
    let mut chat_obj = serde_json::Map::new();
    chat_obj.insert("model".into(), json!(model.config().model_id));
    chat_obj.insert("messages".into(), json!(session.messages));
    chat_obj.insert("max_tokens".into(), json!(session.max_spoken_tokens));
    chat_obj.insert("temperature".into(), json!(session.temperature));
    if let Some(enable_thinking) = session.enable_thinking {
        chat_obj.insert(
            "chat_template_kwargs".into(),
            json!({"enable_thinking": enable_thinking}),
        );
    }
    if !session.tools.is_empty() {
        chat_obj.insert("tools".into(), json!(session.tools));
    }
    let chat_body = Value::Object(chat_obj);

    let Ok(frontend_permit) = state.frontend_slots.clone().acquire_owned().await else {
        return Err(());
    };
    let prep_state = Arc::clone(state);
    let prep_model = Arc::clone(model);
    let prep_grammar = Arc::clone(grammar);
    let prep_res = tokio::task::spawn_blocking(move || {
        let _permit = frontend_permit;
        let decoded = protocol::decode(Protocol::Chat, chat_body, false)?;
        request::prepare_inference_cached(
            &prep_state.frontend,
            prep_state.images.as_deref(),
            &prep_grammar,
            prep_model.config(),
            &decoded.request,
            0,
            false,
            prep_model.input_store(),
        )
    })
    .await;

    let prepared = match prep_res {
        Ok(Ok(p)) => p,
        Ok(Err(err)) => {
            let evt = match dialect {
                OmniWireDialect::MapRealtime => json!({
                    "type": "error",
                    "error": {
                        "code": super::error_code(&err),
                        "message": err.to_string(),
                    }
                }),
                OmniWireDialect::OpenAiRealtime => realtime_error_event(
                    state,
                    super::status(&err),
                    "invalid_request_error",
                    super::error_code(&err),
                    err,
                    None,
                    client_event_id,
                ),
            };
            if !send_json(socket, evt).await {
                return Err(());
            }
            return Ok(None);
        }
        Err(join_err) => {
            let evt = json!({
                "type": "error",
                "error": {
                    "code": "server_error",
                    "message": format!("omni prompt preparation task failed: {join_err}"),
                }
            });
            if !send_json(socket, evt).await {
                return Err(());
            }
            return Ok(None);
        }
    };

    let prompt_tokens = prepared.prompt.tokens.len();
    let decoder = output::Decoder::<OutputPipeline>::new(
        &state.frontend,
        &model.config().eos_token_ids,
        prepared.output,
    );

    let generation = match model.generate(prepared.prompt) {
        Ok(gen_handle) => gen_handle,
        Err(err) => {
            let evt = match dialect {
                OmniWireDialect::MapRealtime => json!({
                    "type": "error",
                    "error": {
                        "code": super::error_code(&err),
                        "message": err.to_string(),
                    }
                }),
                OmniWireDialect::OpenAiRealtime => realtime_error_event(
                    state,
                    super::status(&err),
                    "server_error",
                    super::error_code(&err),
                    err,
                    None,
                    client_event_id,
                ),
            };
            if !send_json(socket, evt).await {
                return Err(());
            }
            return Ok(None);
        }
    };

    let response_id = next_prefixed_id(state, "resp");
    let item_id = next_prefixed_id(state, "item");
    if dialect == OmniWireDialect::OpenAiRealtime {
        let created = json!({
            "type": "response.created",
            "event_id": next_prefixed_id(state, "evt"),
            "response": {
                "id": response_id,
                "object": "realtime.response",
                "status": "in_progress",
                "output": [{
                    "id": item_id,
                    "object": "realtime.item",
                    "type": "message",
                    "role": "assistant",
                    "status": "in_progress",
                }],
            }
        });
        if !send_json(socket, created).await {
            return Err(());
        }
    }

    Ok(Some(ActiveOmniResponse {
        dialect,
        fc_duplex: session.fc_duplex,
        unit_index,
        input_id,
        response_id,
        item_id,
        generation,
        decoder,
        _ingress_permit: ingress_permit,
        metrics_guard: model.metrics_handle().enter_realtime_response(),
        prompt_tokens,
        output_tokens: 0,
        think_opened: false,
        think_full: String::new(),
        spoken_full: String::new(),
        tool_calls: Vec::new(),
        committed_tool_calls: Vec::new(),
    }))
}

async fn emit_omni_parsed_events(
    state: &HttpState,
    session: &mut OmniSessionState,
    active: &mut ActiveOmniResponse<'_>,
    socket: &mut WebSocket,
    events: Vec<OutputEvent>,
) -> bool {
    for ev in events {
        match ev {
            OutputEvent::TokenLogprobs(_) | OutputEvent::ContentLogprobs(_) => {}
            OutputEvent::Reasoning(text) => {
                if text.is_empty() {
                    continue;
                }
                active.think_full.push_str(&text);
                if active.dialect == OmniWireDialect::MapRealtime && active.fc_duplex {
                    if !active.think_opened {
                        active.think_opened = true;
                        if !send_json(
                            socket,
                            json!({
                                "type": "response.think.begin",
                                "unit_index": active.unit_index,
                            }),
                        )
                        .await
                        {
                            return false;
                        }
                    }
                    if !send_json(
                        socket,
                        json!({
                            "type": "response.think.delta",
                            "unit_index": active.unit_index,
                            "steps": [{"kind": "text", "text": text}],
                        }),
                    )
                    .await
                    {
                        return false;
                    }
                }
            }
            OutputEvent::Content(text) => {
                if text.is_empty() {
                    continue;
                }
                if active.think_opened {
                    active.think_opened = false;
                    if active.dialect == OmniWireDialect::MapRealtime
                        && active.fc_duplex
                        && !send_json(
                            socket,
                            json!({
                                "type": "response.think.end",
                                "unit_index": active.unit_index,
                                "full_text": active.think_full,
                            }),
                        )
                        .await
                    {
                        return false;
                    }
                }
                active.spoken_full.push_str(&text);
                state.touch_activity();
                match active.dialect {
                    OmniWireDialect::MapRealtime => {
                        if active.fc_duplex {
                            if text.trim() != "<silent>"
                                && !send_json(
                                    socket,
                                    json!({
                                        "type": "response.spoken.delta",
                                        "unit_index": active.unit_index,
                                        "steps": [{"kind": "text", "text": text}],
                                    }),
                                )
                                .await
                            {
                                return false;
                            }
                        } else if !send_json(
                            socket,
                            json!({
                                "type": "response.output.delta",
                                "kind": "text",
                                "text": text,
                            }),
                        )
                        .await
                        {
                            return false;
                        }
                    }
                    OmniWireDialect::OpenAiRealtime => {
                        for evt_type in ["response.text.delta", "response.audio_transcript.delta"] {
                            let evt = json!({
                                "type": evt_type,
                                "event_id": next_prefixed_id(state, "evt"),
                                "response_id": active.response_id,
                                "item_id": active.item_id,
                                "output_index": 0,
                                "content_index": 0,
                                "delta": text,
                            });
                            if !send_json(socket, evt).await {
                                return false;
                            }
                        }
                    }
                }
            }
            OutputEvent::ToolBegin { index, name, id } => {
                if active.think_opened {
                    active.think_opened = false;
                    if active.dialect == OmniWireDialect::MapRealtime
                        && active.fc_duplex
                        && !send_json(
                            socket,
                            json!({
                                "type": "response.think.end",
                                "unit_index": active.unit_index,
                                "full_text": active.think_full,
                            }),
                        )
                        .await
                    {
                        return false;
                    }
                }
                let cid = id.unwrap_or_else(|| session.next_tool_id());
                while active.tool_calls.len() <= index {
                    active.tool_calls.push(ActiveOmniToolCall {
                        id: String::new(),
                        name: String::new(),
                        arguments: String::new(),
                    });
                }
                active.tool_calls[index] = ActiveOmniToolCall {
                    id: cid,
                    name,
                    arguments: String::new(),
                };
            }
            OutputEvent::ToolArguments { index, text } => {
                if let Some(tc) = active.tool_calls.get_mut(index) {
                    tc.arguments.push_str(&text);
                }
            }
            OutputEvent::ToolEnd { index } => {
                let Some(tc) = active.tool_calls.get(index) else {
                    continue;
                };
                let parsed_args: Value = serde_json::from_str(&tc.arguments)
                    .unwrap_or_else(|_| json!({"raw": tc.arguments}));
                let wire = json!({"name": tc.name, "arguments": parsed_args}).to_string();
                let cid = tc.id.clone();
                let tname = tc.name.clone();
                active.committed_tool_calls.push(json!({
                    "id": cid,
                    "type": "function",
                    "function": {
                        "name": tname,
                        "arguments": parsed_args.to_string(),
                    }
                }));
                if active.dialect == OmniWireDialect::MapRealtime {
                    if active.fc_duplex {
                        for evt in [
                            json!({
                                "type": "response.tool_call.begin",
                                "tool_call_id": cid,
                                "unit_index": active.unit_index,
                            }),
                            json!({
                                "type": "response.tool_call.delta",
                                "tool_call_id": cid,
                                "unit_index": active.unit_index,
                                "steps": [{"kind": "text", "text": wire}],
                            }),
                            json!({
                                "type": "response.tool_call.done",
                                "tool_call_id": cid,
                                "unit_index": active.unit_index,
                                "full_text": wire,
                                "call": {"name": tname, "arguments": parsed_args},
                            }),
                        ] {
                            if !send_json(socket, evt).await {
                                return false;
                            }
                        }
                    } else if !send_json(
                        socket,
                        json!({
                            "type": "response.output.delta",
                            "kind": "tool_call",
                            "tool_call_id": cid,
                            "call": {"name": tname, "arguments": parsed_args},
                        }),
                    )
                    .await
                    {
                        return false;
                    }
                }
            }
        }
    }
    true
}

async fn handle_omni_generation_event(
    state: &HttpState,
    session: &mut OmniSessionState,
    active_slot: &mut Option<ActiveOmniResponse<'_>>,
    socket: &mut WebSocket,
    maybe_event: Option<GenerationEvent>,
) -> bool {
    let Some(active) = active_slot.as_mut() else {
        return true;
    };
    match maybe_event {
        Some(GenerationEvent::Token(token_id)) => {
            active.output_tokens = active.output_tokens.saturating_add(1);
            if let Ok(events) = active.decoder.push(token_id)
                && !events.is_empty()
            {
                return emit_omni_parsed_events(state, session, active, socket, events).await;
            }
            true
        }
        Some(GenerationEvent::LogprobToken(lp)) => {
            active.output_tokens = active.output_tokens.saturating_add(1);
            if let Ok(events) = active.decoder.push(lp.token)
                && !events.is_empty()
            {
                return emit_omni_parsed_events(state, session, active, socket, events).await;
            }
            true
        }
        Some(GenerationEvent::Protocol(pieces)) => {
            if let Ok(events) = active.decoder.push_protocol(pieces)
                && !events.is_empty()
            {
                return emit_omni_parsed_events(state, session, active, socket, events).await;
            }
            true
        }
        Some(GenerationEvent::Finished {
            prompt_tokens,
            generated_tokens,
            ..
        }) => {
            let mut finished = active_slot.take().unwrap();
            if let Ok(tail_events) = finished.decoder.finish(Termination::Eos)
                && !tail_events.is_empty()
                && !emit_omni_parsed_events(state, session, &mut finished, socket, tail_events)
                    .await
            {
                return false;
            }
            if finished.think_opened {
                finished.think_opened = false;
                if finished.dialect == OmniWireDialect::MapRealtime
                    && finished.fc_duplex
                    && !send_json(
                        socket,
                        json!({
                            "type": "response.think.end",
                            "unit_index": finished.unit_index,
                            "full_text": finished.think_full,
                        }),
                    )
                    .await
                {
                    return false;
                }
            }
            finished.generation.complete_output();
            finished
                .metrics_guard
                .finish(super::metrics::RealtimeResponseStatus::Completed);

            let cleaned_spoken = finished.spoken_full.replace("<silent>", "").trim().to_owned();
            if !cleaned_spoken.is_empty() || !finished.committed_tool_calls.is_empty() {
                let mut assistant_msg = serde_json::Map::new();
                assistant_msg.insert("role".into(), json!("assistant"));
                assistant_msg.insert(
                    "content".into(),
                    if cleaned_spoken.is_empty() {
                        Value::Null
                    } else {
                        Value::String(cleaned_spoken.clone())
                    },
                );
                if !finished.committed_tool_calls.is_empty() {
                    assistant_msg.insert(
                        "tool_calls".into(),
                        Value::Array(finished.committed_tool_calls.clone()),
                    );
                }
                session.messages.push(Value::Object(assistant_msg));
            }

            state.touch_activity();
            match finished.dialect {
                OmniWireDialect::MapRealtime => {
                    if finished.fc_duplex {
                        let spoken_end = if !cleaned_spoken.is_empty() {
                            json!({
                                "type": "response.spoken.end",
                                "unit_index": finished.unit_index,
                                "reason": "turn_eos",
                                "full_text": cleaned_spoken,
                            })
                        } else {
                            json!({
                                "type": "response.spoken.end",
                                "unit_index": finished.unit_index,
                                "reason": "listen",
                            })
                        };
                        if !send_json(socket, spoken_end).await {
                            return false;
                        }
                        let ns_reason = if !finished.think_full.is_empty()
                            || !finished.committed_tool_calls.is_empty()
                        {
                            "eos"
                        } else {
                            "no_action"
                        };
                        if !send_json(
                            socket,
                            json!({
                                "type": "response.non_spoken.end",
                                "unit_index": finished.unit_index,
                                "reason": ns_reason,
                            }),
                        )
                        .await
                        {
                            return false;
                        }
                        send_json(
                            socket,
                            json!({
                                "type": "response.unit.committed",
                                "unit_index": finished.unit_index,
                            }),
                        )
                        .await
                    } else {
                        if !send_json(
                            socket,
                            json!({"type": "response.output.delta", "kind": "listen"}),
                        )
                        .await
                        {
                            return false;
                        }
                        send_json(
                            socket,
                            json!({
                                "type": "response.done",
                                "reason": "end_of_turn",
                                "response_id": finished.response_id,
                                "input_id": finished.input_id,
                            }),
                        )
                        .await
                    }
                }
                OmniWireDialect::OpenAiRealtime => {
                    send_json(
                        socket,
                        json!({
                            "type": "response.done",
                            "event_id": next_prefixed_id(state, "evt"),
                            "response": {
                                "id": finished.response_id,
                                "object": "realtime.response",
                                "status": "completed",
                                "usage": {
                                    "input_tokens": prompt_tokens,
                                    "output_tokens": generated_tokens,
                                    "total_tokens": prompt_tokens + generated_tokens as usize,
                                }
                            }
                        }),
                    )
                    .await
                }
            }
        }
        Some(GenerationEvent::AdmissionRejected(err) | GenerationEvent::Error(err)) => {
            let mut failed = active_slot.take().unwrap();
            failed.decoder.abort(Termination::ExecutionError);
            failed
                .metrics_guard
                .finish(super::metrics::RealtimeResponseStatus::Failed);
            match failed.dialect {
                OmniWireDialect::MapRealtime => {
                    send_json(
                        socket,
                        json!({
                            "type": "error",
                            "error": {
                                "code": super::error_code(&err),
                                "message": err.to_string(),
                            }
                        }),
                    )
                    .await
                }
                OmniWireDialect::OpenAiRealtime => {
                    let err_evt = realtime_error_event(
                        state,
                        super::status(&err),
                        "server_error",
                        super::error_code(&err),
                        &err,
                        None,
                        None,
                    );
                    if !send_json(socket, err_evt).await {
                        return false;
                    }
                    send_json(
                        socket,
                        json!({
                            "type": "response.done",
                            "event_id": next_prefixed_id(state, "evt"),
                            "response": {
                                "id": failed.response_id,
                                "object": "realtime.response",
                                "status": "failed",
                            }
                        }),
                    )
                    .await
                }
            }
        }
        None => {
            let mut failed = active_slot.take().unwrap();
            failed.decoder.abort(Termination::ExecutionError);
            failed
                .metrics_guard
                .finish(super::metrics::RealtimeResponseStatus::Failed);
            send_json(
                socket,
                json!({
                    "type": "response.done",
                    "response_id": failed.response_id,
                    "response": {
                        "id": failed.response_id,
                        "object": "realtime.response",
                        "status": "failed",
                    }
                }),
            )
            .await
        }
        Some(
            GenerationEvent::AudioChunk { .. }
            | GenerationEvent::PromptLogprobs { .. }
            | GenerationEvent::ObservedToken { .. },
        ) => true,
    }
}

enum OmniClientOutcome {
    Continue,
    CloseSocket,
}

#[allow(clippy::too_many_arguments)]
async fn handle_omni_client_text_event<'a>(
    state: &'a Arc<HttpState>,
    model: &'a Arc<ModelRuntime>,
    grammar: &Arc<GrammarCompiler>,
    session: &mut OmniSessionState,
    active: &mut Option<ActiveOmniResponse<'a>>,
    socket: &mut WebSocket,
    raw_text: &str,
) -> OmniClientOutcome {
    let parsed: Value = match serde_json::from_str(raw_text) {
        Ok(v) => v,
        Err(err) => {
            let _ = send_json(
                socket,
                bad_req_event(state, format!("malformed JSON client event: {err}"), None, None),
            )
            .await;
            return OmniClientOutcome::Continue;
        }
    };
    let Some(obj) = parsed.as_object() else {
        let _ = send_json(
            socket,
            bad_req_event(state, "realtime client event must be a JSON object", None, None),
        )
        .await;
        return OmniClientOutcome::Continue;
    };
    let client_event_id = obj.get("event_id").and_then(Value::as_str);
    let Some(raw_type) = obj.get("type").and_then(Value::as_str) else {
        let _ = send_json(
            socket,
            bad_req_event(
                state,
                "realtime client event requires a string \"type\" field",
                Some("type"),
                client_event_id,
            ),
        )
        .await;
        return OmniClientOutcome::Continue;
    };

    let inner_input = obj.get("input").and_then(Value::as_object);
    let mut effective_type = raw_type.to_owned();
    if raw_type == "input.append"
        && let Some(inner) = inner_input
        && let Some(inner_t) = inner.get("type").and_then(Value::as_str)
        && matches!(
            inner_t,
            "tool_result"
                | "input.tool_result"
                | "tool_result.delta"
                | "input.tool_result.delta"
                | "tool_result.done"
                | "input.tool_result.done"
                | "standalone_event"
                | "input.standalone_event"
        )
    {
        effective_type = if inner_t.starts_with("input.") {
            inner_t.to_owned()
        } else {
            format!("input.{inner_t}")
        };
    }

    match effective_type.as_str() {
        "session.queue_done" | "client.telemetry" | "session.telemetry" | "input.telemetry" => {
            OmniClientOutcome::Continue
        }
        "session.close" => {
            let _ = interrupt_active_omni_response(state, session, active, socket, "session_closed")
                .await;
            let _ = send_json(
                socket,
                json!({
                    "type": "session.closed",
                    "reason": "client_closed",
                }),
            )
            .await;
            OmniClientOutcome::CloseSocket
        }
        "input.break" | "session.break" | "break" => {
            if !interrupt_active_omni_response(state, session, active, socket, "break").await {
                return OmniClientOutcome::CloseSocket;
            }
            OmniClientOutcome::Continue
        }
        "session.init" => {
            let payload_empty = serde_json::Map::new();
            let payload = match obj.get("payload") {
                None | Some(Value::Null) => &payload_empty,
                Some(Value::Object(m)) => m,
                Some(_) => {
                    let _ = send_json(
                        socket,
                        json!({
                            "type": "error",
                            "error": {
                                "code": "invalid_request",
                                "message": "session.init payload must be an object",
                            }
                        }),
                    )
                    .await;
                    return OmniClientOutcome::Continue;
                }
            };
            if let Some(m) = payload.get("mode").and_then(Value::as_str) {
                match m.trim().to_ascii_lowercase().as_str() {
                    "omni" => session.mode = "omni".to_owned(),
                    "audio" => session.mode = "audio".to_owned(),
                    _ => {}
                }
            }
            if let Some(fc_val) = payload.get("fc_duplex") {
                session.fc_duplex = match fc_val {
                    Value::Object(o) => {
                        omni_as_bool(o.get("enabled").or_else(|| o.get("fc_duplex")), true)
                    }
                    other => omni_as_bool(Some(other), false),
                };
            }
            if let Some(et_val) = payload.get("enable_thinking")
                && !et_val.is_null()
            {
                session.enable_thinking = Some(omni_as_bool(Some(et_val), session.fc_duplex));
            }
            if let Some(max_tok) = payload.get("max_spoken_tokens").and_then(Value::as_u64) {
                session.max_spoken_tokens = (max_tok.clamp(1, 32_768)) as u32;
            }
            if let Some(max_buf) = payload
                .get("max_buffered_audio_units")
                .and_then(Value::as_u64)
            {
                session.max_buffered_audio_units = (max_buf.clamp(1, 60)) as usize;
            }
            let sys_obj = payload.get("system").and_then(Value::as_object);
            if let Some(prompt_str) = payload
                .get("system_prompt")
                .or_else(|| payload.get("instructions"))
                .and_then(Value::as_str)
            {
                session.set_system_prompt(prompt_str.to_owned());
            } else if let Some(segments) = sys_obj
                .and_then(|s| s.get("segments"))
                .and_then(Value::as_array)
            {
                let mut texts = Vec::new();
                for seg in segments {
                    if seg.get("kind").and_then(Value::as_str).unwrap_or("text") == "text"
                        && let Some(t) = seg.get("text").and_then(Value::as_str)
                        && !t.is_empty()
                    {
                        texts.push(t);
                    }
                }
                if !texts.is_empty() {
                    session.set_system_prompt(texts.join("\n"));
                }
            }
            if let Some(raw_tools) = payload
                .get("tools")
                .or_else(|| sys_obj.and_then(|s| s.get("tools")))
                .and_then(Value::as_array)
            {
                session.tools = raw_tools
                    .iter()
                    .filter(|v| v.is_object())
                    .cloned()
                    .collect();
            }
            session.initialized = true;
            let created = json!({
                "type": "session.created",
                "session_id": session.id,
                "mode": session.mode,
                "model": session.model_label,
                "audio_generation": false,
                "session_config": {
                    "fc_duplex": session.fc_duplex,
                    "mode": session.mode,
                    "audio_input_mode": "soft_tokens",
                    "generate_audio": false,
                    "enable_thinking": session.enable_thinking.unwrap_or(false),
                    "max_spoken_tokens": session.max_spoken_tokens,
                    "max_buffered_audio_units": session.max_buffered_audio_units,
                },
                "resume": false,
                "system_prefill": {},
                "metrics": {},
            });
            if !send_json(socket, created).await {
                return OmniClientOutcome::CloseSocket;
            }
            OmniClientOutcome::Continue
        }
        "input.tool_result" => {
            let src = inner_input.unwrap_or(obj);
            let cid = obj
                .get("tool_call_id")
                .or_else(|| obj.get("call_id"))
                .or_else(|| src.get("tool_call_id"))
                .or_else(|| src.get("call_id"))
                .and_then(Value::as_str)
                .unwrap_or("")
                .trim()
                .to_owned();
            if cid.is_empty() {
                let _ = send_json(
                    socket,
                    json!({
                        "type": "error",
                        "error": {"code": "invalid_request", "message": "input.tool_result requires tool_call_id"}
                    }),
                )
                .await;
                return OmniClientOutcome::Continue;
            }
            let content_val = obj
                .get("content")
                .or_else(|| src.get("content"))
                .cloned()
                .unwrap_or(Value::String(String::new()));
            let content_str = match content_val {
                Value::String(s) => s,
                other => other.to_string(),
            };
            session.pending_tool_results.push((cid, content_str));
            OmniClientOutcome::Continue
        }
        "input.tool_result.delta" => {
            let src = inner_input.unwrap_or(obj);
            let cid = obj
                .get("tool_call_id")
                .or_else(|| obj.get("call_id"))
                .or_else(|| src.get("tool_call_id"))
                .or_else(|| src.get("call_id"))
                .and_then(Value::as_str)
                .unwrap_or("")
                .trim()
                .to_owned();
            if cid.is_empty() {
                let _ = send_json(
                    socket,
                    json!({
                        "type": "error",
                        "error": {"code": "invalid_request", "message": "input.tool_result.delta requires tool_call_id"}
                    }),
                )
                .await;
                return OmniClientOutcome::Continue;
            }
            let delta = match obj.get("content").or_else(|| src.get("content")) {
                Some(Value::String(s)) => s.clone(),
                Some(other) => other.to_string(),
                None => String::new(),
            };
            session
                .streaming_tool_deltas
                .entry(cid)
                .or_default()
                .push_str(&delta);
            OmniClientOutcome::Continue
        }
        "input.tool_result.done" => {
            let src = inner_input.unwrap_or(obj);
            let cid = obj
                .get("tool_call_id")
                .or_else(|| obj.get("call_id"))
                .or_else(|| src.get("tool_call_id"))
                .or_else(|| src.get("call_id"))
                .and_then(Value::as_str)
                .unwrap_or("")
                .trim()
                .to_owned();
            if let Some(full) = session.streaming_tool_deltas.remove(&cid) {
                session.pending_tool_results.push((cid, full));
            } else {
                let _ = send_json(
                    socket,
                    json!({
                        "type": "error",
                        "error": {"code": "invalid_request", "message": "input.tool_result.done requires a prior input.tool_result.delta"}
                    }),
                )
                .await;
            }
            OmniClientOutcome::Continue
        }
        "input.standalone_event" => {
            let src = inner_input.unwrap_or(obj);
            let eid = obj
                .get("event_id")
                .or_else(|| src.get("event_id"))
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .map(str::to_owned)
                .unwrap_or_else(|| next_prefixed_id(state, "ev"));
            let content = match obj.get("content").or_else(|| src.get("content")) {
                Some(Value::String(s)) => s.clone(),
                Some(other) => other.to_string(),
                None => String::new(),
            };
            session.pending_events.push((eid, content));
            OmniClientOutcome::Continue
        }
        "input.append" | "append" => {
            let src = inner_input.unwrap_or(obj);
            let input_id = src
                .get("input_id")
                .or_else(|| obj.get("input_id"))
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_owned)
                .unwrap_or_else(|| format!("u_{}", session.unit_index));
            if !session.seen_input_ids.insert(input_id.clone()) {
                let _ = send_json(
                    socket,
                    json!({
                        "type": "error",
                        "error": {
                            "code": "duplicate_input_id",
                            "message": format!("duplicate input_id: {input_id}"),
                            "details": {"input_id": input_id},
                        }
                    }),
                )
                .await;
                return OmniClientOutcome::Continue;
            }

            let force_listen =
                omni_as_bool(src.get("force_listen").or_else(|| obj.get("force_listen")), false);
            let force_respond =
                omni_as_bool(src.get("force_respond").or_else(|| obj.get("force_respond")), false);
            if force_listen && force_respond {
                let _ = send_json(
                    socket,
                    json!({
                        "type": "error",
                        "error": {
                            "code": "invalid_request",
                            "message": "force_listen and force_respond cannot both be true",
                        }
                    }),
                )
                .await;
                return OmniClientOutcome::Continue;
            }

            let raw_frames = ["video_frames", "frame_base64_list", "frames"]
                .into_iter()
                .find_map(|k| obj.get(k).or_else(|| src.get(k)))
                .filter(|v| !v.is_null());
            let mut decoded_frame_uris = Vec::new();
            if let Some(frames_val) = raw_frames {
                match frames_val {
                    Value::Array(items) => {
                        for item in items.iter().filter(|v| !v.is_null()) {
                            match normalize_omni_frame_data_uri(item) {
                                Ok(uri) => decoded_frame_uris.push(uri),
                                Err(msg) => {
                                    let _ = send_json(
                                        socket,
                                        json!({
                                            "type": "error",
                                            "error": {"code": "invalid_media", "message": msg},
                                        }),
                                    )
                                    .await;
                                    return OmniClientOutcome::Continue;
                                }
                            }
                        }
                    }
                    single => match normalize_omni_frame_data_uri(single) {
                        Ok(uri) => decoded_frame_uris.push(uri),
                        Err(msg) => {
                            let _ = send_json(
                                socket,
                                json!({
                                    "type": "error",
                                    "error": {"code": "invalid_media", "message": msg},
                                }),
                            )
                            .await;
                            return OmniClientOutcome::Continue;
                        }
                    },
                }
            }
            if !decoded_frame_uris.is_empty() {
                if session.mode == "audio" {
                    let _ = send_json(
                        socket,
                        json!({
                            "type": "session.closed",
                            "reason": "input_mode_error",
                            "message": "video_frames are not allowed when session mode is 'audio'",
                        }),
                    )
                    .await;
                    return OmniClientOutcome::CloseSocket;
                }
                if state.images.is_none() {
                    let _ = send_json(
                        socket,
                        json!({
                            "type": "error",
                            "error": {
                                "code": "unsupported_feature",
                                "message": "image and video frame inputs are not supported by this model core",
                            }
                        }),
                    )
                    .await;
                    return OmniClientOutcome::Continue;
                }
                session.latest_frame_uri = decoded_frame_uris.pop();
            }

            let target_sr = model.config().contract.audio_input.sample_rate.max(1);
            let max_core_samples = model.config().contract.audio_input.max_samples.max(16);
            let raw_audio = ["audio_base64", "audio", "audio_data", "audio_waveform"]
                .into_iter()
                .find_map(|k| obj.get(k).or_else(|| src.get(k)))
                .filter(|v| !v.is_null());
            let mut unit_samples = Vec::new();
            let mut audio_was_wav_container = false;
            if let Some(audio_val) = raw_audio {
                if let Some(s) = audio_val.as_str() {
                    let clean_head: String = strip_data_uri_base64(s)
                        .chars()
                        .filter(|c| !c.is_ascii_whitespace())
                        .take(16)
                        .collect();
                    if let Ok(head_bytes) = base64::engine::general_purpose::STANDARD
                        .decode(&clean_head)
                        .or_else(|_| base64::engine::general_purpose::STANDARD_NO_PAD.decode(&clean_head))
                    {
                        audio_was_wav_container =
                            head_bytes.len() >= 12 && &head_bytes[0..4] == b"RIFF";
                    }
                }
                match decode_omni_audio_samples(
                    audio_val,
                    target_sr,
                    RealtimeAudioFormat::PcmF32,
                ) {
                    Ok(samples) => unit_samples = samples,
                    Err(msg) => {
                        let _ = send_json(
                            socket,
                            json!({
                                "type": "error",
                                "error": {"code": "invalid_media", "message": msg},
                            }),
                        )
                        .await;
                        return OmniClientOutcome::Continue;
                    }
                }
            }

            let unit_text: Option<String> = match src.get("text").or_else(|| obj.get("text")) {
                Some(Value::String(s)) if !s.is_empty() => Some(s.clone()),
                Some(Value::Array(arr)) => {
                    let joined: String = arr
                        .iter()
                        .filter_map(Value::as_str)
                        .collect::<Vec<_>>()
                        .join("");
                    (!joined.is_empty()).then_some(joined)
                }
                _ => None,
            };

            let cur_unit_idx = session.unit_index;
            let drained_tools: Vec<Value> = session
                .pending_tool_results
                .drain(..)
                .map(|(cid, content)| {
                    session.messages.push(json!({
                        "role": "tool",
                        "tool_call_id": cid,
                        "content": content,
                    }));
                    json!({"tool_call_id": cid, "content": content})
                })
                .collect();
            let drained_events: Vec<Value> = session
                .pending_events
                .drain(..)
                .map(|(eid, content)| {
                    session.messages.push(json!({
                        "role": "user",
                        "content": format!("[Event {eid}]: {content}"),
                    }));
                    json!({"event_id": eid, "content": content})
                })
                .collect();

            if session.fc_duplex
                && !send_json(
                    socket,
                    json!({
                        "type": "response.unit.started",
                        "unit_index": cur_unit_idx,
                        "input_id": input_id,
                        "tool_events": drained_tools,
                        "standalone_events": drained_events,
                    }),
                )
                .await
            {
                return OmniClientOutcome::CloseSocket;
            }

            let rms = pcm_rms(&unit_samples);
            let speech_threshold = if session.utterance_peak_rms > 0.0 {
                (0.28 * session.utterance_peak_rms).max(0.005)
            } else if session.mode == "omni" {
                0.020
            } else {
                0.005
            };
            let has_voice_energy = !unit_samples.is_empty() && rms >= speech_threshold;

            if active.is_some() && (unit_text.is_some() || force_respond || rms >= 0.012) {
                if !interrupt_active_omni_response(state, session, active, socket, "barge_in").await
                {
                    return OmniClientOutcome::CloseSocket;
                }
            }

            let max_buf_samples = max_core_samples
                .min(session.max_buffered_audio_units.saturating_mul(target_sr as usize))
                .max(16);
            if !unit_samples.is_empty() && (has_voice_energy || force_listen || force_respond) {
                model.metrics().record_realtime_input_frames(
                    1,
                    unit_samples.len(),
                    target_sr,
                );
                session.rolling_audio_samples.extend_from_slice(&unit_samples);
                if session.rolling_audio_samples.len() > max_buf_samples {
                    let drop_n = session.rolling_audio_samples.len() - max_buf_samples;
                    session.rolling_audio_samples.drain(..drop_n);
                }
                if has_voice_energy {
                    session.utterance_peak_rms = session.utterance_peak_rms.max(rms);
                }
            }

            let user_actively_speaking = has_voice_energy
                && !audio_was_wav_container
                && session.rolling_audio_samples.len() < max_buf_samples;
            let has_buffered_speech = !session.rolling_audio_samples.is_empty();
            let has_feedback = !drained_tools.is_empty() || !drained_events.is_empty();

            let should_respond = if force_listen {
                false
            } else if force_respond || unit_text.is_some() || has_feedback {
                true
            } else if active.is_some() {
                false
            } else if user_actively_speaking {
                false
            } else {
                has_buffered_speech
            };

            session.unit_index = session.unit_index.saturating_add(1);
            if !should_respond {
                if session.fc_duplex {
                    for evt in [
                        json!({"type": "response.spoken.end", "unit_index": cur_unit_idx, "reason": "listen"}),
                        json!({"type": "response.non_spoken.end", "unit_index": cur_unit_idx, "reason": "no_action"}),
                        json!({"type": "response.unit.committed", "unit_index": cur_unit_idx}),
                    ] {
                        if !send_json(socket, evt).await {
                            return OmniClientOutcome::CloseSocket;
                        }
                    }
                } else if !send_json(
                    socket,
                    json!({
                        "type": "response.output.delta",
                        "kind": "listen",
                        "metrics": {"cost_prefill": 0.0, "cost_p_speak": 0.0},
                    }),
                )
                .await
                {
                    return OmniClientOutcome::CloseSocket;
                }
                return OmniClientOutcome::Continue;
            }

            let mut parts = Vec::new();
            if let Some(frame_uri) = &session.latest_frame_uri {
                parts.push(json!({"type": "image_url", "image_url": {"url": frame_uri}}));
            }
            if !session.rolling_audio_samples.is_empty() {
                let mut pcm = std::mem::take(&mut session.rolling_audio_samples);
                session.utterance_peak_rms = 0.0;
                if pcm.len() < 16 {
                    pcm.resize(16, 0.0);
                }
                if pcm.len() > max_core_samples {
                    let drop_n = pcm.len() - max_core_samples;
                    pcm.drain(..drop_n);
                }
                let wav_bytes = match tinymp4::encode_wav(tinymp4::AudioPcmF32 {
                    sample_rate: target_sr,
                    channels: 1,
                    planar: &pcm,
                }) {
                    Ok(w) => w,
                    Err(err) => {
                        let _ = send_json(
                            socket,
                            json!({
                                "type": "error",
                                "error": {"code": "invalid_media", "message": format!("WAV encode failed: {err}")},
                            }),
                        )
                        .await;
                        return OmniClientOutcome::Continue;
                    }
                };
                session.retire_prior_input_audio_messages();
                let wav_b64 = base64::engine::general_purpose::STANDARD.encode(wav_bytes);
                parts.push(json!({
                    "type": "input_audio",
                    "input_audio": {"data": wav_b64, "format": "wav"},
                }));
            }
            if let Some(txt) = unit_text {
                parts.push(json!({"type": "text", "text": txt}));
            }
            if !parts.is_empty() {
                if parts.len() == 1
                    && parts[0].get("type").and_then(Value::as_str) == Some("text")
                {
                    let txt = parts[0]["text"].as_str().unwrap_or("").to_owned();
                    session.messages.push(json!({"role": "user", "content": txt}));
                } else {
                    session
                        .messages
                        .push(json!({"role": "user", "content": parts}));
                }
            }

            match start_omni_turn_response(
                state,
                model,
                grammar,
                session,
                OmniWireDialect::MapRealtime,
                input_id,
                cur_unit_idx,
                socket,
                client_event_id,
            )
            .await
            {
                Ok(Some(started)) => {
                    *active = Some(started);
                    OmniClientOutcome::Continue
                }
                Ok(None) => OmniClientOutcome::Continue,
                Err(()) => OmniClientOutcome::CloseSocket,
            }
        }
        "session.update" => {
            let Some(patch) = obj.get("session").and_then(Value::as_object) else {
                let _ = send_json(
                    socket,
                    bad_req_event(
                        state,
                        "session.update requires a \"session\" object",
                        Some("session"),
                        client_event_id,
                    ),
                )
                .await;
                return OmniClientOutcome::Continue;
            };
            if let Some(inst) = patch.get("instructions") {
                if inst.is_null() {
                    session.set_system_prompt(String::new());
                } else if let Some(s) = inst.as_str() {
                    session.set_system_prompt(s.to_owned());
                } else {
                    let _ = send_json(
                        socket,
                        bad_req_event(
                            state,
                            "session.instructions must be a string or null",
                            Some("session.instructions"),
                            client_event_id,
                        ),
                    )
                    .await;
                    return OmniClientOutcome::Continue;
                }
            }
            if let Some(fmt_val) = patch.get("input_audio_format") {
                let Some(fmt) = fmt_val.as_str().and_then(RealtimeAudioFormat::parse) else {
                    let _ = send_json(
                        socket,
                        bad_req_event(
                            state,
                            "session.input_audio_format must be \"pcm16\" or \"pcm_f32\"",
                            Some("session.input_audio_format"),
                            client_event_id,
                        ),
                    )
                    .await;
                    return OmniClientOutcome::Continue;
                };
                session.input_audio_format = fmt;
            }
            if let Some(temp_val) = patch.get("temperature") {
                let Some(raw_t) = temp_val.as_f64() else {
                    let _ = send_json(
                        socket,
                        bad_req_event(
                            state,
                            "session.temperature must be a finite number",
                            Some("session.temperature"),
                            client_event_id,
                        ),
                    )
                    .await;
                    return OmniClientOutcome::Continue;
                };
                let t = raw_t as f32;
                if !t.is_finite() {
                    let _ = send_json(
                        socket,
                        bad_req_event(
                            state,
                            "session.temperature must be a finite FP32 number",
                            Some("session.temperature"),
                            client_event_id,
                        ),
                    )
                    .await;
                    return OmniClientOutcome::Continue;
                }
                let defaults = &model.config().sampling_defaults;
                let range = model
                    .config()
                    .sampling_ranges
                    .temperature
                    .unwrap_or_else(|| SamplingRange::fixed(defaults.temperature));
                let clamped = t.clamp(range.min, range.max);
                let mut probe = defaults.clone();
                probe.temperature = if t == 0.0 { 0.0 } else { clamped };
                if let Err(err) = probe.validate() {
                    let _ = send_json(
                        socket,
                        bad_req_event(
                            state,
                            err,
                            Some("session.temperature"),
                            client_event_id,
                        ),
                    )
                    .await;
                    return OmniClientOutcome::Continue;
                }
                session.temperature = clamped;
            }
            if let Some(max_tok) = patch
                .get("max_response_output_tokens")
                .and_then(Value::as_u64)
            {
                session.max_spoken_tokens = (max_tok.clamp(1, 32_768)) as u32;
            }
            if let Some(raw_tools) = patch.get("tools").and_then(Value::as_array) {
                session.tools = raw_tools
                    .iter()
                    .filter(|v| v.is_object())
                    .cloned()
                    .collect();
            }
            session.initialized = true;
            let updated = json!({
                "type": "session.updated",
                "event_id": next_prefixed_id(state, "evt"),
                "session": session.openai_session_json(model),
            });
            if !send_json(socket, updated).await {
                return OmniClientOutcome::CloseSocket;
            }
            OmniClientOutcome::Continue
        }
        "input_audio_buffer.append" => {
            let Some(audio_val) = obj.get("audio") else {
                let _ = send_json(
                    socket,
                    bad_req_event(
                        state,
                        "input_audio_buffer.append requires a base64 string \"audio\" field",
                        Some("audio"),
                        client_event_id,
                    ),
                )
                .await;
                return OmniClientOutcome::Continue;
            };
            let target_sr = model.config().contract.audio_input.sample_rate.max(1);
            let max_core_samples = model.config().contract.audio_input.max_samples.max(16);
            match decode_omni_audio_samples(audio_val, target_sr, session.input_audio_format) {
                Ok(samples) => {
                    if !samples.is_empty() {
                        model.metrics().record_realtime_input_frames(
                            1,
                            samples.len(),
                            target_sr,
                        );
                        session.rolling_audio_samples.extend_from_slice(&samples);
                        if session.rolling_audio_samples.len() > max_core_samples {
                            let drop_n = session.rolling_audio_samples.len() - max_core_samples;
                            session.rolling_audio_samples.drain(..drop_n);
                        }
                    }
                }
                Err(msg) => {
                    let _ = send_json(
                        socket,
                        bad_req_event(state, msg, Some("audio"), client_event_id),
                    )
                    .await;
                }
            }
            OmniClientOutcome::Continue
        }
        "input_audio_buffer.commit" => {
            let target_sr = model.config().contract.audio_input.sample_rate.max(1);
            let max_core_samples = model.config().contract.audio_input.max_samples.max(16);
            if !session.rolling_audio_samples.is_empty() {
                let mut pcm = std::mem::take(&mut session.rolling_audio_samples);
                session.utterance_peak_rms = 0.0;
                if pcm.len() < 16 {
                    pcm.resize(16, 0.0);
                }
                if pcm.len() > max_core_samples {
                    let drop_n = pcm.len() - max_core_samples;
                    pcm.drain(..drop_n);
                }
                if let Ok(wav_bytes) = tinymp4::encode_wav(tinymp4::AudioPcmF32 {
                    sample_rate: target_sr,
                    channels: 1,
                    planar: &pcm,
                }) {
                    session.retire_prior_input_audio_messages();
                    let wav_b64 = base64::engine::general_purpose::STANDARD.encode(wav_bytes);
                    let mut parts = Vec::new();
                    if let Some(frame_uri) = &session.latest_frame_uri {
                        parts.push(json!({"type": "image_url", "image_url": {"url": frame_uri}}));
                    }
                    parts.push(json!({
                        "type": "input_audio",
                        "input_audio": {"data": wav_b64, "format": "wav"},
                    }));
                    session
                        .messages
                        .push(json!({"role": "user", "content": parts}));
                }
            }
            let committed = json!({
                "type": "input_audio_buffer.committed",
                "event_id": next_prefixed_id(state, "evt"),
            });
            if !send_json(socket, committed).await {
                return OmniClientOutcome::CloseSocket;
            }
            OmniClientOutcome::Continue
        }
        "input_audio_buffer.clear" => {
            session.rolling_audio_samples.clear();
            session.utterance_peak_rms = 0.0;
            model.metrics().realtime_buffer_cleared();
            let cleared = json!({
                "type": "input_audio_buffer.cleared",
                "event_id": next_prefixed_id(state, "evt"),
            });
            if !send_json(socket, cleared).await {
                return OmniClientOutcome::CloseSocket;
            }
            OmniClientOutcome::Continue
        }
        "conversation.item.create" => {
            let Some(item) = obj.get("item").and_then(Value::as_object) else {
                let _ = send_json(
                    socket,
                    bad_req_event(
                        state,
                        "conversation.item.create requires an \"item\" object",
                        Some("item"),
                        client_event_id,
                    ),
                )
                .await;
                return OmniClientOutcome::Continue;
            };
            let role = item
                .get("role")
                .and_then(Value::as_str)
                .unwrap_or("user");
            if let Some(content_arr) = item.get("content").and_then(Value::as_array) {
                let mut parts = Vec::new();
                for c in content_arr {
                    match c.get("type").and_then(Value::as_str) {
                        Some("input_text" | "text") => {
                            if let Some(t) = c.get("text").and_then(Value::as_str) {
                                parts.push(json!({"type": "text", "text": t}));
                            }
                        }
                        Some("input_image" | "image_url") => {
                            if let Ok(uri) = normalize_omni_frame_data_uri(c) {
                                parts.push(json!({"type": "image_url", "image_url": {"url": uri}}));
                            }
                        }
                        Some("input_audio") => {
                            let target_sr =
                                model.config().contract.audio_input.sample_rate.max(1);
                            if let Ok(mut pcm) = decode_omni_audio_samples(
                                c,
                                target_sr,
                                session.input_audio_format,
                            ) && !pcm.is_empty()
                            {
                                if pcm.len() < 16 {
                                    pcm.resize(16, 0.0);
                                }
                                if let Ok(wav_bytes) = tinymp4::encode_wav(tinymp4::AudioPcmF32 {
                                    sample_rate: target_sr,
                                    channels: 1,
                                    planar: &pcm,
                                }) {
                                    session.retire_prior_input_audio_messages();
                                    let wav_b64 =
                                        base64::engine::general_purpose::STANDARD.encode(wav_bytes);
                                    parts.push(json!({
                                        "type": "input_audio",
                                        "input_audio": {"data": wav_b64, "format": "wav"},
                                    }));
                                }
                            }
                        }
                        _ => {}
                    }
                }
                if !parts.is_empty() {
                    session
                        .messages
                        .push(json!({"role": role, "content": parts}));
                }
            } else if let Some(text) = item.get("content").and_then(Value::as_str) {
                session
                    .messages
                    .push(json!({"role": role, "content": text}));
            }
            let item_id = item
                .get("id")
                .and_then(Value::as_str)
                .map(str::to_owned)
                .unwrap_or_else(|| next_prefixed_id(state, "item"));
            let created = json!({
                "type": "conversation.item.created",
                "event_id": next_prefixed_id(state, "evt"),
                "item": {
                    "id": item_id,
                    "object": "realtime.item",
                    "type": "message",
                    "role": role,
                }
            });
            if !send_json(socket, created).await {
                return OmniClientOutcome::CloseSocket;
            }
            OmniClientOutcome::Continue
        }
        "response.create" => {
            if active.is_some() {
                let _ = send_json(
                    socket,
                    bad_req_event(
                        state,
                        "a realtime response is already active on this session",
                        None,
                        client_event_id,
                    ),
                )
                .await;
                return OmniClientOutcome::Continue;
            }
            let target_sr = model.config().contract.audio_input.sample_rate.max(1);
            let max_core_samples = model.config().contract.audio_input.max_samples.max(16);
            if !session.rolling_audio_samples.is_empty() {
                let mut pcm = std::mem::take(&mut session.rolling_audio_samples);
                session.utterance_peak_rms = 0.0;
                if pcm.len() < 16 {
                    pcm.resize(16, 0.0);
                }
                if pcm.len() > max_core_samples {
                    let drop_n = pcm.len() - max_core_samples;
                    pcm.drain(..drop_n);
                }
                if let Ok(wav_bytes) = tinymp4::encode_wav(tinymp4::AudioPcmF32 {
                    sample_rate: target_sr,
                    channels: 1,
                    planar: &pcm,
                }) {
                    session.retire_prior_input_audio_messages();
                    let wav_b64 = base64::engine::general_purpose::STANDARD.encode(wav_bytes);
                    session.messages.push(json!({
                        "role": "user",
                        "content": [{
                            "type": "input_audio",
                            "input_audio": {"data": wav_b64, "format": "wav"},
                        }]
                    }));
                }
            }
            let cur_unit = session.unit_index;
            session.unit_index = session.unit_index.saturating_add(1);
            match start_omni_turn_response(
                state,
                model,
                grammar,
                session,
                OmniWireDialect::OpenAiRealtime,
                format!("u_{cur_unit}"),
                cur_unit,
                socket,
                client_event_id,
            )
            .await
            {
                Ok(Some(started)) => {
                    *active = Some(started);
                    OmniClientOutcome::Continue
                }
                Ok(None) => OmniClientOutcome::Continue,
                Err(()) => OmniClientOutcome::CloseSocket,
            }
        }
        "response.cancel" => {
            if active.is_none() {
                let _ = send_json(
                    socket,
                    bad_req_event(
                        state,
                        "no active realtime response to cancel",
                        None,
                        client_event_id,
                    ),
                )
                .await;
                return OmniClientOutcome::Continue;
            }
            if !interrupt_active_omni_response(state, session, active, socket, "cancelled").await {
                return OmniClientOutcome::CloseSocket;
            }
            OmniClientOutcome::Continue
        }
        other => {
            let _ = send_json(
                socket,
                bad_req_event(
                    state,
                    format!("unsupported realtime client event type {other:?}"),
                    Some("type"),
                    client_event_id,
                ),
            )
            .await;
            OmniClientOutcome::Continue
        }
    }
}

#[allow(clippy::too_many_arguments)]
async fn serve_omni_realtime_socket(
    state: Arc<HttpState>,
    model: Arc<ModelRuntime>,
    grammar: Arc<GrammarCompiler>,
    init: OmniConnectInit,
    mut socket: WebSocket,
    _ws_permit: OwnedSemaphorePermit,
    _session_guard: super::metrics::RealtimeSessionGuard,
    timeouts: WebSocketTimeouts,
) {
    let mut session = OmniSessionState::new(&state, &model, &init);
    let initial_greeting = if init.map_dialect_greeting {
        json!({"type": "session.queue_done"})
    } else {
        json!({
            "type": "session.created",
            "event_id": next_prefixed_id(&state, "evt"),
            "session": session.openai_session_json(&model),
        })
    };
    if !send_json(&mut socket, initial_greeting).await {
        return;
    }

    let mut active: Option<ActiveOmniResponse> = None;
    let mut shutdown_rx = state.shutdown_tx.subscribe();
    let mut awaiting_pong = false;
    let mut deadline = tokio::time::Instant::now() + timeouts.idle_timeout;

    loop {
        if *shutdown_rx.borrow() {
            if let Some(resp) = active.take() {
                resp.cancel_and_drain_quiet().await;
            }
            let _ = socket.send(Message::Close(None)).await;
            return;
        }

        tokio::select! {
            biased;
            _ = shutdown_rx.changed() => {
                if *shutdown_rx.borrow() {
                    if let Some(resp) = active.take() {
                        resp.cancel_and_drain_quiet().await;
                    }
                    let _ = socket.send(Message::Close(None)).await;
                    return;
                }
            }
            gen_event = recv_active_omni_event(&mut active) => {
                awaiting_pong = false;
                deadline = tokio::time::Instant::now() + timeouts.idle_timeout;
                if !handle_omni_generation_event(
                    &state,
                    &mut session,
                    &mut active,
                    &mut socket,
                    gen_event,
                )
                .await
                {
                    if let Some(resp) = active.take() {
                        resp.cancel_and_drain_quiet().await;
                    }
                    return;
                }
            }
            incoming = socket.next() => {
                let Some(Ok(frame)) = incoming else {
                    break;
                };
                awaiting_pong = false;
                deadline = tokio::time::Instant::now() + timeouts.idle_timeout;
                match frame {
                    Message::Close(_) => {
                        if let Some(resp) = active.take() {
                            resp.cancel_and_drain_quiet().await;
                        }
                        let _ = socket.send(Message::Close(None)).await;
                        return;
                    }
                    Message::Ping(payload) => {
                        if socket.send(Message::Pong(payload)).await.is_err() {
                            break;
                        }
                    }
                    Message::Pong(_) => {}
                    Message::Binary(_) => {
                        let evt = realtime_error_event(
                            &state,
                            StatusCode::BAD_REQUEST,
                            "invalid_request_error",
                            "invalid_request",
                            "GET /v1/realtime expects UTF-8 JSON text events with base64 audio payloads",
                            None,
                            None,
                        );
                        if !send_json(&mut socket, evt).await {
                            break;
                        }
                    }
                    Message::Text(text) => {
                        state.touch_activity();
                        if matches!(
                            handle_omni_client_text_event(
                                &state,
                                &model,
                                &grammar,
                                &mut session,
                                &mut active,
                                &mut socket,
                                &text,
                            )
                            .await,
                            OmniClientOutcome::CloseSocket
                        ) {
                            let _ = socket.send(Message::Close(None)).await;
                            break;
                        }
                    }
                }
            }
            _ = tokio::time::sleep_until(deadline) => {
                if awaiting_pong {
                    break;
                }
                if socket.send(Message::Ping(Vec::new().into())).await.is_err() {
                    break;
                }
                awaiting_pong = true;
                deadline = tokio::time::Instant::now() + timeouts.ping_timeout;
            }
        }
    }

    if let Some(resp) = active.take() {
        resp.cancel_and_drain_quiet().await;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        cache::Fence,
        execution::{
            BufferDescriptor, BufferReadback, CompletionRecord, Dtype, ExecutionManifest,
            ExecutionTiming, FrameCompletion, GraphKind, OutputReadback, TokenVector, Upload,
        },
        frontend::{Asset, Frontend, FrontendAssets, FrontendSettings, PromptEncoder},
        model::{
            CoreCapabilities, ModelConfig, SamplingParameters, SamplingRanges,
            contract::{
                GraphOperation, InputIndexing, OutputBinding, OutputKind, SpeechFrontendContract,
                ValueSource,
            },
        },
        server::{
            audio::VoiceStore, models, runtime::RuntimeExecutor, websocket::WebSocketLimits,
        },
    };
    use futures_util::SinkExt;
    use sha2::{Digest, Sha256};
    use std::{
        collections::HashMap,
        net::SocketAddr,
        path::PathBuf,
        sync::{
            Mutex,
            atomic::{AtomicBool, AtomicU64, AtomicUsize},
        },
        time::Duration,
    };
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio_tungstenite::{
        connect_async,
        tungstenite::{Message as WsMessage, client::IntoClientRequest},
    };

    const STEP_CHANNELS: u8 = 2;
    const SAMPLES_PER_STEP: usize = 16;

    #[derive(Clone, Debug)]
    struct RecordedDecodeStep {
        valid_length: i32,
        planar_row0: Vec<f32>,
    }

    #[derive(Default)]
    struct RealtimeMockControl {
        hold_poll: Arc<AtomicBool>,
        scripted_tokens: VecDeque<i64>,
        script_prefill: bool,
        recorded_audio_encode_lengths: Vec<i32>,
    }

    #[derive(Clone, Copy, Default)]
    struct SlotState {
        generation: i64,
        consumed: i64,
        generated: i64,
    }

    struct RealtimeMockExecutor {
        manifest: ExecutionManifest,
        eos_token: i64,
        next_fence: u64,
        pending: VecDeque<FrameCompletion>,
        slots: Vec<SlotState>,
        recorded_decode: Arc<Mutex<Vec<RecordedDecodeStep>>>,
        control: Arc<Mutex<RealtimeMockControl>>,
    }

    impl RealtimeMockExecutor {
        fn new(
            manifest: ExecutionManifest,
            eos_token: i64,
            recorded_decode: Arc<Mutex<Vec<RecordedDecodeStep>>>,
            control: Arc<Mutex<RealtimeMockControl>>,
        ) -> Self {
            let cap = manifest.request_capacity();
            Self {
                manifest,
                eos_token,
                next_fence: 1,
                pending: VecDeque::new(),
                slots: vec![SlotState::default(); cap],
                recorded_decode,
                control,
            }
        }
    }

    impl RuntimeExecutor for RealtimeMockExecutor {
        fn manifest(&self) -> &ExecutionManifest {
            &self.manifest
        }

        fn can_submit_step(&self, _graph: usize, _empty: bool, _feedback: bool) -> bool {
            self.pending.is_empty()
        }

        fn next_fence(&self) -> crate::Result<Fence> {
            Ok(Fence(self.next_fence))
        }

        fn submit_step(
            &mut self,
            graph_index: usize,
            uploads: &[Upload<'_>],
            _empty: bool,
            _feedback: bool,
        ) -> crate::Result<Option<Fence>> {
            let fence = Fence(self.next_fence);
            self.next_fence += 1;
            let graph = &self.manifest.graphs[graph_index];
            let mut upload_map: HashMap<String, Vec<u8>> = HashMap::new();
            for u in uploads {
                let entry = upload_map.entry(u.buffer.to_owned()).or_default();
                let end = u.offset + u.bytes.len();
                if entry.len() < end {
                    entry.resize(end, 0);
                }
                entry[u.offset..end].copy_from_slice(u.bytes);
            }

            let read_i32 = |name: &str| -> Vec<i32> {
                upload_map
                    .get(name)
                    .map(|b| {
                        b.chunks_exact(4)
                            .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                            .collect()
                    })
                    .unwrap_or_default()
            };
            let read_i64 = |name: &str| -> Vec<i64> {
                upload_map
                    .get(name)
                    .map(|b| {
                        b.chunks_exact(8)
                            .map(|c| {
                                i64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]])
                            })
                            .collect()
                    })
                    .unwrap_or_default()
            };
            let read_f32 = |name: &str| -> Vec<f32> {
                upload_map
                    .get(name)
                    .map(|b| {
                        b.chunks_exact(4)
                            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                            .collect()
                    })
                    .unwrap_or_default()
            };

            let cap = self.manifest.request_capacity();
            let mut records = vec![CompletionRecord::default(); cap];
            for rec in &mut records {
                rec.vector = Some(TokenVector {
                    emitted_count: 0,
                    offered_drafts: 0,
                    accepted_drafts: 0,
                    copy_offered_mask: 0,
                    model_reserved: -1,
                    draft_cache_consumed: -1,
                    verification_width: 1,
                    tokens: vec![-1; self.manifest.completion_token_capacity],
                });
            }

            if graph.kind == GraphKind::AudioEncode {
                let slot = read_i32("ae_slot").first().copied().unwrap_or(0) as usize;
                let generation = read_i64("ae_gen").first().copied().unwrap_or(0);
                let ae_len = read_i32("ae_length").first().copied().unwrap_or(0);
                self.control
                    .lock()
                    .unwrap()
                    .recorded_audio_encode_lengths
                    .push(ae_len);
                let st = &mut self.slots[slot];
                st.generation = generation;
                records[slot] = CompletionRecord {
                    generation,
                    submission_sequence: fence.0 as i64,
                    consumed_tokens: st.consumed,
                    generated_tokens: st.generated,
                    token_id: -1,
                    status: 1,
                    error_code: 0,
                    reserved: 0,
                    vector: Some(TokenVector {
                        emitted_count: 0,
                        offered_drafts: 0,
                        accepted_drafts: 0,
                        copy_offered_mask: 0,
                        model_reserved: -1,
                        draft_cache_consumed: -1,
                        verification_width: 1,
                        tokens: vec![-1; self.manifest.completion_token_capacity],
                    }),
                };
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
                    timing: ExecutionTiming {
                        wall_ns: 50_000,
                        ..Default::default()
                    },
                });
                return Ok(Some(fence));
            }

            let (live_rows, slots_row, gens_row) =
                if matches!(graph.kind, GraphKind::Init | GraphKind::Restore) {
                    (
                        read_i32("admission_count").first().copied().unwrap_or(0) as usize,
                        read_i32("admission_slots"),
                        read_i64("admission_generations"),
                    )
                } else {
                    (
                        read_i32("live_rows").first().copied().unwrap_or(0) as usize,
                        read_i32("row_slot_ids"),
                        read_i64("row_generations"),
                    )
                };
            let q_lens = read_i32("query_lengths");
            let expected_consumed = read_i32("state_expected_consumed");
            let sample_flags = read_i32("sample_enabled");
            let step_pcm = read_f32("step_audio_pcm");
            let step_lens = read_i32("step_audio_lengths");

            let audio_out_buf = graph
                .output_bindings
                .first()
                .map(|o| o.buffer_name.as_str());
            let lane_width = usize::from(STEP_CHANNELS) * SAMPLES_PER_STEP;
            let mut audio_out = if audio_out_buf.is_some() {
                vec![0.0f32; graph.batch_capacity * lane_width]
            } else {
                Vec::new()
            };

            for row in 0..live_rows {
                let slot = slots_row[row] as usize;
                let generation = gens_row[row];
                let st = &mut self.slots[slot];
                if st.generation != generation {
                    *st = SlotState {
                        generation,
                        consumed: 0,
                        generated: 0,
                    };
                }
                let mut emitted_token: i64 = -1;
                let mut emitted_count: i64 = 0;
                let mut record_status: i64 = 1;
                let mut audio_samples: i64 = 0;
                let script_prefill = self.control.lock().unwrap().script_prefill;

                match graph.kind {
                    GraphKind::Restore => {
                        st.consumed =
                            i64::from(expected_consumed.get(row).copied().unwrap_or(0));
                    }
                    GraphKind::Prefill | GraphKind::TerminalPrefill => {
                        let q = i64::from(q_lens.get(row).copied().unwrap_or(0));
                        st.consumed += q;
                        if sample_flags.get(row).copied().unwrap_or(0) != 0 {
                            st.generated += 1;
                            let mut ctrl = self.control.lock().unwrap();
                            emitted_token = if script_prefill {
                                ctrl.scripted_tokens.pop_front().unwrap_or(self.eos_token)
                            } else {
                                // Emit the silent EOS marker on terminal prefill so step-paced
                                // full-duplex enters Decode without producing a spurious initial
                                // transcript character.
                                self.eos_token
                            };
                            emitted_count = 1;
                            if script_prefill && emitted_token == self.eos_token {
                                record_status = 2;
                            }
                        }
                    }
                    GraphKind::Resume | GraphKind::Decode => {
                        let valid_len = step_lens.get(row).copied().unwrap_or(0);
                        let start = row * lane_width;
                        let end = (start + lane_width).min(step_pcm.len());
                        let row_planar = step_pcm[start..end].to_vec();
                        if row == 0 {
                            self.recorded_decode
                                .lock()
                                .unwrap()
                                .push(RecordedDecodeStep {
                                    valid_length: valid_len,
                                    planar_row0: row_planar.clone(),
                                });
                        }
                        if graph.kind == GraphKind::Decode {
                            st.consumed += 1;
                        }
                        st.generated += 1;
                        emitted_token = self
                            .control
                            .lock()
                            .unwrap()
                            .scripted_tokens
                            .pop_front()
                            .unwrap_or(self.eos_token);
                        emitted_count = 1;
                        if script_prefill && emitted_token == self.eos_token {
                            record_status = 2;
                        }
                        if audio_out_buf.is_some() {
                            let emit_count = (valid_len.max(0) as usize).min(SAMPLES_PER_STEP);
                            audio_samples = emit_count as i64;
                            for (i, &sample) in row_planar.iter().enumerate() {
                                audio_out[start + i] = (sample * 0.5).clamp(-1.0, 1.0);
                            }
                        }
                    }
                    _ => {}
                }

                let mut tokens = vec![-1; self.manifest.completion_token_capacity];
                if emitted_count > 0 {
                    tokens[0] = emitted_token;
                }
                records[slot] = CompletionRecord {
                    generation,
                    submission_sequence: fence.0 as i64,
                    consumed_tokens: st.consumed,
                    generated_tokens: st.generated,
                    token_id: emitted_token,
                    status: record_status,
                    error_code: 0,
                    reserved: audio_samples,
                    vector: Some(TokenVector {
                        emitted_count,
                        offered_drafts: 0,
                        accepted_drafts: 0,
                        copy_offered_mask: 0,
                        model_reserved: -1,
                        draft_cache_consumed: -1,
                        verification_width: 1,
                        tokens,
                    }),
                };
            }

            let mut outputs = Vec::new();
            if let Some(buf_name) = audio_out_buf {
                let bytes: Vec<u8> = audio_out.iter().flat_map(|s| s.to_le_bytes()).collect();
                outputs.push(BufferReadback {
                    buffer_name: buf_name.to_owned(),
                    dtype: Dtype::Float32,
                    shape: vec![
                        graph.batch_capacity,
                        usize::from(STEP_CHANNELS),
                        SAMPLES_PER_STEP,
                    ],
                    bytes,
                });
            }

            self.pending.push_back(FrameCompletion {
                fence,
                graph_index,
                records: records.into(),
                logprobs: None,
                prompt_logprobs: None,
                proposal_confidence: None,
                speculative_survival: None,
                outputs,
                video_outputs: Vec::new(),
                timing: ExecutionTiming {
                    wall_ns: 50_000,
                    ..Default::default()
                },
            });
            Ok(Some(fence))
        }

        fn poll(&mut self) -> crate::Result<Option<FrameCompletion>> {
            let hold = self
                .control
                .lock()
                .unwrap()
                .hold_poll
                .load(Ordering::Acquire);
            if hold {
                return Ok(None);
            }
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

        fn set_offload_background_urgent(&self, _urgent: bool) {}

        fn close(&mut self) -> crate::Shutdown {
            crate::Shutdown {
                drained: true,
                error: None,
            }
        }
    }

    fn byte_level_duplex_frontend() -> (Frontend, u32) {
        static SERIAL: AtomicUsize = AtomicUsize::new(0);
        let dir = std::env::temp_dir().join(format!(
            "flare-realtime-ws-tok-{}-{}",
            std::process::id(),
            SERIAL.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir_all(&dir).unwrap();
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
            .add_special_tokens([tokenizers::AddedToken::from("<|eos|>", true)])
            .unwrap();
        let eos = tokenizer.token_to_id("<|eos|>").unwrap();
        let tok_bytes = tokenizer.to_string(false).unwrap();
        let tok_path = dir.join("tokenizer.json");
        std::fs::write(&tok_path, &tok_bytes).unwrap();
        let settings = FrontendSettings {
            prompt_encoder: PromptEncoder::RawText,
            image_placeholder_token_id: None,
            tokenizer: crate::frontend::TokenizerSettings::default(),
            eos_token_ids: vec![eos],
            template_encoding: crate::frontend::TemplateEncoding::default(),
            image: None,
            video: None,
        };
        let frontend = Frontend::load_with_settings(
            FrontendAssets {
                tokenizer: Asset {
                    path: tok_path,
                    sha256: format!("{:x}", Sha256::digest(tok_bytes.as_bytes())),
                    range: None,
                },
                tokens: crate::frontend::TokenizerSettings::default(),
                chat_template: None,
            },
            serde_json::Map::new(),
            &settings,
        )
        .unwrap();
        frontend.prepare_token_bytes().unwrap();
        let _ = std::fs::remove_dir_all(&dir);
        (frontend, eos)
    }

    fn token_for_raw_byte(frontend: &Frontend, target: u8, vocab_limit: u32) -> i64 {
        for id in 0..vocab_limit {
            if let Ok(bytes) = frontend.token_bytes(id)
                && bytes == [target]
            {
                return i64::from(id);
            }
        }
        panic!("missing byte-level token for 0x{target:02x}");
    }

    fn duplex_manifest_and_config(eos_token: u32) -> (ExecutionManifest, ModelConfig) {
        let vocab_size = (eos_token as usize) + 1;
        let mut cfg = ModelConfig {
            completion_token_capacity: 8,
            max_top_logprobs: 0,
            logprob_token_id_capacity: 0,
            prepared_sequence_tokens: 1024,
            contract: crate::model::testing::metadata(),
            identity: [9; 32],
            model_id: "duplex-speech-test".into(),
            limits: crate::scheduler::SchedulerLimits {
                request_slots: 4,
                max_active: 4,
                max_sequence_tokens: 1024,
                prefill_chunk_size: 256,
                pages: 64,
                snapshots: 32,
            },
            eos_token_ids: vec![eos_token],
            sampling_ranges: SamplingRanges {
                temperature: Some(SamplingRange { min: 0.2, max: 1.5 }),
                ..Default::default()
            },
            sampling_defaults: SamplingParameters::default(),
            max_new_tokens: 512,
            speculative_widths: Vec::new(),
            speculative_fixed_width: None,
            speculative_token_capacity: 256,
            decode_weight_bytes: 0,
            device_pages: None,
        };
        cfg.contract.vocabulary = vocab_size;
        cfg.contract.input_vocabulary = vocab_size;
        cfg.contract.frontend.position_dimensions = 0;
        cfg.contract.frontend.assistant_marker.clear();
        cfg.contract.frontend.speech = Some(SpeechFrontendContract {
            languages: vec!["en".into(), "fr".into()],
            default_language: "en".into(),
            supports_instructions: true,
            ..Default::default()
        });
        cfg.contract.step_audio_input = StepAudioCapabilities {
            sample_rate: 24_000,
            channels: STEP_CHANNELS,
            samples_per_step: SAMPLES_PER_STEP,
        };
        cfg.contract
            .graphs
            .retain(|g| g.kind != GraphOperation::Speculative);

        let mut marked_default_audio = false;
        for g in &mut cfg.contract.graphs {
            g.inputs.retain(|b| {
                !matches!(
                    b.source,
                    ValueSource::PromptPosition
                        | ValueSource::ImageFeatureIndex
                        | ValueSource::ImageFeatureSlot
                )
            });
            let batch: usize = g
                .graph
                .split('-')
                .nth(1)
                .and_then(|s| s.parse().ok())
                .unwrap_or(1);
            if g.kind == GraphOperation::Prefill {
                g.inputs.push(crate::model::testing::binding(
                    "language_indices",
                    ValueSource::LanguageIndex,
                    InputIndexing::SubmissionRow,
                    0,
                    -1,
                ));
                g.outputs = vec![OutputBinding {
                    buffer: "completion_records".into(),
                    kind: OutputKind::TextTokens,
                    rate_hz: 0,
                    default_variant: false,
                }];
            } else if g.kind == GraphOperation::Decode {
                g.inputs.push(crate::model::testing::binding(
                    "step_audio_pcm",
                    ValueSource::StepAudioPcm,
                    InputIndexing::SubmissionRow,
                    0,
                    0,
                ));
                g.inputs.push(crate::model::testing::binding(
                    "step_audio_lengths",
                    ValueSource::StepAudioLength,
                    InputIndexing::SubmissionRow,
                    0,
                    0,
                ));
                let is_default = !marked_default_audio && batch == 1;
                if is_default {
                    marked_default_audio = true;
                }
                g.outputs = vec![
                    OutputBinding {
                        buffer: "completion_records".into(),
                        kind: OutputKind::TextTokens,
                        rate_hz: 0,
                        default_variant: false,
                    },
                    OutputBinding {
                        buffer: format!("audio_pcm_b{batch}"),
                        kind: OutputKind::AudioPcmF32,
                        rate_hz: 24_000,
                        default_variant: is_default,
                    },
                ];
            } else if g.kind.is_text_forward() {
                g.outputs = vec![OutputBinding {
                    buffer: "completion_records".into(),
                    kind: OutputKind::TextTokens,
                    rate_hz: 0,
                    default_variant: false,
                }];
            }
        }

        let mut manifest = crate::model::testing::manifest(&cfg);
        let mut next_addr = 0x3000_0000usize;
        let decode_batches: std::collections::BTreeSet<usize> = manifest
            .graphs
            .iter()
            .filter(|g| g.kind == GraphKind::Decode)
            .map(|g| g.batch_capacity)
            .collect();
        for batch in decode_batches {
            let shape = vec![batch, usize::from(STEP_CHANNELS), SAMPLES_PER_STEP];
            let nbytes = shape.iter().product::<usize>() * Dtype::Float32.size();
            let strides = vec![
                usize::from(STEP_CHANNELS) * SAMPLES_PER_STEP,
                SAMPLES_PER_STEP,
                1,
            ];
            let addr = next_addr;
            next_addr += (nbytes + 255) & !255;
            manifest.buffers.push(BufferDescriptor {
                name: format!("audio_pcm_b{batch}"),
                dtype: Dtype::Float32,
                shape,
                strides,
                nbytes,
                address: addr,
            });
        }
        for g in &mut manifest.graphs {
            if g.kind == GraphKind::Decode {
                g.output_bindings.push(OutputReadback {
                    buffer_name: format!("audio_pcm_b{}", g.batch_capacity),
                    rank_zero_only: true,
                });
            }
        }
        for (i, g) in manifest.graphs.iter_mut().enumerate() {
            g.handle = i + 1;
        }
        manifest.bind_audio_outputs(&cfg.contract);
        manifest.validate().unwrap();
        crate::model::catalog::validate(&cfg, &manifest).unwrap();
        (manifest, cfg)
    }

    struct RealtimeTestServer {
        addr: SocketAddr,
        serving: tokio::task::JoinHandle<()>,
        state: Arc<HttpState>,
        frontend: Arc<Frontend>,
        eos_token: u32,
        recorded_decode: Arc<Mutex<Vec<RecordedDecodeStep>>>,
        control: Arc<Mutex<RealtimeMockControl>>,
        dir: PathBuf,
    }

    impl RealtimeTestServer {
        async fn start(api_key: Option<&str>, ingress_capacity: usize) -> Self {
            static SERIAL: AtomicUsize = AtomicUsize::new(0);
            let (frontend, eos_token) = byte_level_duplex_frontend();
            let frontend = Arc::new(frontend);
            let (manifest, config) = duplex_manifest_and_config(eos_token);
            let capabilities =
                Arc::new(CoreCapabilities::from_contract(&config.contract, &manifest).unwrap());
            assert!(capabilities.serves_realtime());
            assert!(capabilities.is_dedicated_non_chat());

            let recorded_decode = Arc::new(Mutex::new(Vec::new()));
            let control = Arc::new(Mutex::new(RealtimeMockControl {
                hold_poll: Arc::new(AtomicBool::new(false)),
                scripted_tokens: VecDeque::new(),
                script_prefill: false,
                recorded_audio_encode_lengths: Vec::new(),
            }));
            let rec_exec = recorded_decode.clone();
            let ctrl_exec = control.clone();
            let runtime = Arc::new(
                ModelRuntime::start_with_executor(
                    manifest,
                    config,
                    8,
                    256,
                    frontend.clone(),
                    crate::scheduler::PolicyConfig::default(),
                    crate::scheduler::DiffusionPolicyConfig::default(),
                    move |m| {
                        Ok(RealtimeMockExecutor::new(
                            m,
                            i64::from(eos_token),
                            rec_exec,
                            ctrl_exec,
                        ))
                    },
                )
                .unwrap(),
            );
            let dir = std::env::temp_dir().join(format!(
                "flare-realtime-voices-{}-{}",
                std::process::id(),
                SERIAL.fetch_add(1, Ordering::Relaxed)
            ));
            let store = Arc::new(VoiceStore::new(dir.clone()).unwrap());
            let served_names = vec!["duplex-alias".to_owned()];
            let response_model =
                models::response_name(runtime.config(), &served_names).to_owned();
            let max_body_bytes = 4 * 1024 * 1024;
            let state = Arc::new(HttpState {
                first_response: Arc::new(super::super::latency::FirstResponseSamples::default()),
                log_to_stderr: false,
                runtime: ServingRuntime::Text {
                    model: runtime,
                    grammar: None,
                },
                capabilities,
                frontend: frontend.clone(),
                images: None,
                frontend_slots: Arc::new(tokio::sync::Semaphore::new(2)),
                ingress_slots: Arc::new(tokio::sync::Semaphore::new(ingress_capacity)),
                websockets: Arc::new(WebSocketLimits::new(8, 16 * 1024 * 1024)),
                max_body_bytes,
                frontend_capacity: 2,
                ingress_capacity,
                run: super::super::run_id(),
                ids: AtomicU64::new(1),
                api_key: api_key.map(str::to_owned),
                allowed_origins: Vec::new(),
                videos: None,
                voice_store: Some(store),
                responses: Arc::new(crate::server::responses::ResponseStore::default()),
                continuations: Arc::new(crate::server::continuations::ContinuationStore::default()),
                served_names: served_names.clone(),
                thinking_token_budget: None,
                context_hint: String::new(),
                capacity_hint: String::new(),
                response_model,
                started: Instant::now(),
                generated: Mutex::new(VecDeque::new()),
                accepting: Mutex::new(true),
                sleep_paused_admission: AtomicBool::new(false),
                sleep_on_idle: None,
                sleep_on_idle_level: crate::execution::IdleSleepLevel::Auto,
                wake_on_request: false,
                last_activity_ms: AtomicU64::new(0),
                shutdown_tx: tokio::sync::watch::channel(false).0,
                admin_lock: Arc::new(tokio::sync::Mutex::new(())),
                in_flight_wake: Mutex::new(None),
                chat_prefixes: Mutex::new(crate::server::http::ChatPrefixCache::default()),
                prefill_pool: std::sync::OnceLock::new(),
            });
            let app = super::super::router(state.clone(), &served_names, max_body_bytes);
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let addr = listener.local_addr().unwrap();
            let serving = tokio::spawn(async move {
                let _ = axum::serve(listener, app).await;
            });
            Self {
                addr,
                serving,
                state,
                frontend,
                eos_token,
                recorded_decode,
                control,
                dir,
            }
        }
    }

    impl Drop for RealtimeTestServer {
        fn drop(&mut self) {
            let _ = self.state.shutdown_tx.send(true);
            self.serving.abort();
            let _ = std::fs::remove_dir_all(&self.dir);
        }
    }

    type ClientWs =
        tokio_tungstenite::WebSocketStream<tokio_tungstenite::MaybeTlsStream<tokio::net::TcpStream>>;

    async fn recv_ws_json(ws: &mut ClientWs) -> Value {
        loop {
            let msg = tokio::time::timeout(Duration::from_secs(5), ws.next())
                .await
                .expect("timed out waiting for realtime WebSocket event")
                .expect("realtime WebSocket closed unexpectedly")
                .expect("realtime WebSocket read error");
            match msg {
                WsMessage::Text(text) => return serde_json::from_str(text.as_str()).unwrap(),
                WsMessage::Ping(_) | WsMessage::Pong(_) => continue,
                other => panic!("unexpected WebSocket frame: {other:?}"),
            }
        }
    }

    async fn send_ws_json(ws: &mut ClientWs, event: Value) {
        ws.send(WsMessage::Text(event.to_string().into()))
            .await
            .unwrap();
    }

    fn encode_interleaved_pcm16_b64(stereo_pairs: &[(i16, i16)]) -> String {
        let mut bytes = Vec::with_capacity(stereo_pairs.len() * 4);
        for &(l, r) in stereo_pairs {
            bytes.extend_from_slice(&l.to_le_bytes());
            bytes.extend_from_slice(&r.to_le_bytes());
        }
        base64::engine::general_purpose::STANDARD.encode(bytes)
    }

    fn encode_interleaved_pcm_f32_b64(stereo_pairs: &[(f32, f32)]) -> String {
        let mut bytes = Vec::with_capacity(stereo_pairs.len() * 8);
        for &(l, r) in stereo_pairs {
            bytes.extend_from_slice(&l.to_le_bytes());
            bytes.extend_from_slice(&r.to_le_bytes());
        }
        base64::engine::general_purpose::STANDARD.encode(bytes)
    }

    async fn raw_http_json(
        addr: SocketAddr,
        method: &str,
        uri: &str,
        headers: &[(&str, &str)],
        body: Option<Value>,
    ) -> (StatusCode, Value) {
        let mut stream = tokio::net::TcpStream::connect(addr).await.unwrap();
        let payload = body.as_ref().map(Value::to_string).unwrap_or_default();
        let mut req =
            format!("{method} {uri} HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n");
        for &(k, v) in headers {
            req.push_str(&format!("{k}: {v}\r\n"));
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
        let split = raw.windows(4).position(|w| w == b"\r\n\r\n").unwrap();
        let head = std::str::from_utf8(&raw[..split]).unwrap();
        let code: u16 = head
            .lines()
            .next()
            .unwrap()
            .split_whitespace()
            .nth(1)
            .unwrap()
            .parse()
            .unwrap();
        let body_slice = &raw[split + 4..];
        let parsed: Value = serde_json::from_slice(body_slice).unwrap();
        (StatusCode::from_u16(code).unwrap(), parsed)
    }

    #[tokio::test]
    async fn realtime_full_duplex_reassembles_chunks_streams_audio_and_utf8_transcript_and_flushes_commit_without_turn_reset()
    {
        let srv = RealtimeTestServer::start(None, 2).await;
        let vocab_limit = srv.eos_token;
        // Script four Decode steps:
        //   Step 1 + Step 2: two-byte UTF-8 sequence "é" ([0xC3, 0xA9]) split across steps.
        //   Step 3 (commit partial tail): EOS token (suppressed from transcript while keeping the
        //     response alive under ignore_eos: true).
        //   Step 4 (subsequent append in pcm_f32): ASCII '!' (0x21) under the same response_id.
        let tok_c3 = token_for_raw_byte(&srv.frontend, 0xC3, vocab_limit);
        let tok_a9 = token_for_raw_byte(&srv.frontend, 0xA9, vocab_limit);
        let tok_bang = token_for_raw_byte(&srv.frontend, b'!', vocab_limit);
        {
            let mut ctrl = srv.control.lock().unwrap();
            ctrl.scripted_tokens.extend([
                tok_c3,
                tok_a9,
                i64::from(srv.eos_token),
                tok_bang,
            ]);
        }

        let mut req = format!("ws://{}/v1/realtime", srv.addr)
            .into_client_request()
            .unwrap();
        req.headers_mut()
            .insert("sec-websocket-protocol", "realtime".parse().unwrap());
        let (mut ws, handshake) = connect_async(req).await.unwrap();
        assert_eq!(
            handshake
                .headers()
                .get("sec-websocket-protocol")
                .and_then(|v| v.to_str().ok()),
            Some("realtime")
        );

        let created = recv_ws_json(&mut ws).await;
        assert_eq!(created["type"], "session.created", "{created}");
        assert_eq!(
            created["session"]["turn_detection"],
            json!({"type": "full_duplex"})
        );
        assert_eq!(created["session"]["input_audio_sample_rate"], 24_000);
        assert_eq!(created["session"]["input_audio_channels"], 2);
        assert_eq!(created["session"]["samples_per_step"], 16);
        assert_eq!(created["session"]["output_audio_sample_rate"], 24_000);
        assert_eq!(created["session"]["output_audio_channels"], 2);
        assert_eq!(created["session"]["modalities"], json!(["text", "audio"]));

        send_ws_json(
            &mut ws,
            json!({
                "type": "session.update",
                "event_id": "evt-cfg-1",
                "session": {
                    "instructions": "Respond naturally.",
                    "language": "en",
                }
            }),
        )
        .await;
        let updated = recv_ws_json(&mut ws).await;
        assert_eq!(updated["type"], "session.updated", "{updated}");
        assert_eq!(updated["session"]["instructions"], "Respond naturally.");

        // Build 38 stereo samples = 2 full 16-sample steps + 6-sample partial tail, split across
        // arbitrary unaligned chunks of 7, 20, and 11 samples.
        let all_pcm16: Vec<(i16, i16)> = (0..38i16)
            .map(|i| ((i + 1) * 256, -((i + 1) * 512)))
            .collect();
        for chunk in [&all_pcm16[0..7], &all_pcm16[7..27], &all_pcm16[27..38]] {
            send_ws_json(
                &mut ws,
                json!({
                    "type": "input_audio_buffer.append",
                    "audio": encode_interleaved_pcm16_b64(chunk),
                }),
            )
            .await;
        }

        // Collect response.created, two response.audio.delta events, and one reassembled
        // response.audio_transcript.delta ("é") from Decode steps 1 and 2.
        let mut response_id = String::new();
        let mut audio_deltas = Vec::new();
        let mut transcript_deltas = Vec::new();
        while audio_deltas.len() < 2 || transcript_deltas.is_empty() {
            let evt = recv_ws_json(&mut ws).await;
            match evt["type"].as_str().unwrap() {
                "response.created" => {
                    response_id = evt["response"]["id"].as_str().unwrap().to_owned();
                }
                "response.audio.delta" => {
                    assert_eq!(evt["response_id"], response_id);
                    audio_deltas.push(evt["delta"].as_str().unwrap().to_owned());
                }
                "response.audio_transcript.delta" => {
                    assert_eq!(evt["response_id"], response_id);
                    transcript_deltas.push(evt["delta"].as_str().unwrap().to_owned());
                }
                other => panic!("unexpected event during initial duplex steps: {other}: {evt}"),
            }
        }
        assert!(!response_id.is_empty());
        assert_eq!(transcript_deltas, vec!["é".to_owned()]);
        assert_eq!(srv.recorded_decode.lock().unwrap().len(), 2);

        // Flush the remaining 6-sample partial tail via input_audio_buffer.commit.
        send_ws_json(&mut ws, json!({"type": "input_audio_buffer.commit"})).await;
        let mut saw_committed = false;
        let mut commit_audio_b64 = None;
        while !saw_committed || commit_audio_b64.is_none() {
            let evt = recv_ws_json(&mut ws).await;
            match evt["type"].as_str().unwrap() {
                "input_audio_buffer.committed" => saw_committed = true,
                "response.audio.delta" => {
                    assert_eq!(evt["response_id"], response_id);
                    commit_audio_b64 = Some(evt["delta"].as_str().unwrap().to_owned());
                }
                other => panic!("unexpected event on commit flush (EOS transcript must be suppressed): {other}: {evt}"),
            }
        }
        let commit_bytes = base64::engine::general_purpose::STANDARD
            .decode(commit_audio_b64.unwrap())
            .unwrap();
        // 6 valid stereo pcm16 samples = 6 * 2 * 2 = 24 bytes.
        assert_eq!(commit_bytes.len(), 24);

        // Switch wire encoding to pcm_f32 mid-response and append another 16-sample stereo frame;
        // verify generation continues under the exact same response_id without turn reset.
        send_ws_json(
            &mut ws,
            json!({
                "type": "session.update",
                "session": {
                    "input_audio_format": "pcm_f32",
                    "output_audio_format": "pcm_f32",
                }
            }),
        )
        .await;
        let fmt_updated = recv_ws_json(&mut ws).await;
        assert_eq!(fmt_updated["type"], "session.updated", "{fmt_updated}");

        let f32_pairs: Vec<(f32, f32)> = (0..16)
            .map(|i| (0.2 + (i as f32) * 0.01, -0.4 + (i as f32) * 0.01))
            .collect();
        send_ws_json(
            &mut ws,
            json!({
                "type": "input_audio_buffer.append",
                "audio": encode_interleaved_pcm_f32_b64(&f32_pairs),
            }),
        )
        .await;

        let mut f32_audio_bytes = None;
        let mut bang_transcript = None;
        while f32_audio_bytes.is_none() || bang_transcript.is_none() {
            let evt = recv_ws_json(&mut ws).await;
            match evt["type"].as_str().unwrap() {
                "response.audio.delta" => {
                    assert_eq!(evt["response_id"], response_id);
                    f32_audio_bytes = Some(
                        base64::engine::general_purpose::STANDARD
                            .decode(evt["delta"].as_str().unwrap())
                            .unwrap(),
                    );
                }
                "response.audio_transcript.delta" => {
                    assert_eq!(evt["response_id"], response_id);
                    bang_transcript = Some(evt["delta"].as_str().unwrap().to_owned());
                }
                other => panic!("unexpected event after commit continuation: {other}: {evt}"),
            }
        }
        assert_eq!(bang_transcript.as_deref(), Some("!"));
        let f32_raw = f32_audio_bytes.unwrap();
        assert_eq!(f32_raw.len(), 16 * 2 * 4);
        let first_left = f32::from_le_bytes(f32_raw[0..4].try_into().unwrap());
        let first_right = f32::from_le_bytes(f32_raw[4..8].try_into().unwrap());
        assert!((first_left - f32_pairs[0].0 * 0.5).abs() < 1e-6);
        assert!((first_right - f32_pairs[0].1 * 0.5).abs() < 1e-6);

        // Inspect all 4 recorded Decode host uploads for exact planar samples, valid lengths, and
        // zero-padded partial-tail remainder on step 3.
        {
            let steps = srv.recorded_decode.lock().unwrap();
            assert_eq!(steps.len(), 4);
            assert_eq!(steps[0].valid_length, 16);
            assert_eq!(steps[1].valid_length, 16);
            assert_eq!(steps[2].valid_length, 6);
            assert_eq!(steps[3].valid_length, 16);
            for i in 0..16 {
                assert!((steps[0].planar_row0[i] - f32::from(all_pcm16[i].0) / 32768.0).abs() < 1e-6);
                assert!(
                    (steps[0].planar_row0[16 + i] - f32::from(all_pcm16[i].1) / 32768.0).abs()
                        < 1e-6
                );
                assert!(
                    (steps[1].planar_row0[i] - f32::from(all_pcm16[16 + i].0) / 32768.0).abs()
                        < 1e-6
                );
                assert!(
                    (steps[1].planar_row0[16 + i] - f32::from(all_pcm16[16 + i].1) / 32768.0).abs()
                        < 1e-6
                );
            }
            for i in 0..6 {
                assert!(
                    (steps[2].planar_row0[i] - f32::from(all_pcm16[32 + i].0) / 32768.0).abs()
                        < 1e-6
                );
                assert!(
                    (steps[2].planar_row0[16 + i] - f32::from(all_pcm16[32 + i].1) / 32768.0).abs()
                        < 1e-6
                );
            }
            for i in 6..16 {
                assert_eq!(steps[2].planar_row0[i], 0.0);
                assert_eq!(steps[2].planar_row0[16 + i], 0.0);
            }
        }

        // Verify input_audio_buffer.clear drops staged partial samples so a subsequent commit does
        // not dispatch a Decode step.
        send_ws_json(
            &mut ws,
            json!({
                "type": "input_audio_buffer.append",
                "audio": encode_interleaved_pcm_f32_b64(&f32_pairs[..5]),
            }),
        )
        .await;
        send_ws_json(&mut ws, json!({"type": "input_audio_buffer.clear"})).await;
        let cleared = recv_ws_json(&mut ws).await;
        assert_eq!(cleared["type"], "input_audio_buffer.cleared", "{cleared}");
        send_ws_json(&mut ws, json!({"type": "input_audio_buffer.commit"})).await;
        let empty_commit = recv_ws_json(&mut ws).await;
        assert_eq!(
            empty_commit["type"], "input_audio_buffer.committed",
            "{empty_commit}"
        );
        assert_eq!(srv.recorded_decode.lock().unwrap().len(), 4);

        // Cancel the continuous duplex response cleanly.
        send_ws_json(&mut ws, json!({"type": "response.cancel"})).await;
        let done = recv_ws_json(&mut ws).await;
        assert_eq!(done["type"], "response.done", "{done}");
        assert_eq!(done["response"]["id"], response_id);
        assert_eq!(done["response"]["status"], "cancelled");

        let (m_status, m_json) =
            raw_http_json(srv.addr, "GET", "/metrics?format=json", &[], None).await;
        assert_eq!(m_status, 200, "{m_json}");
        assert_eq!(m_json["realtime_active_sessions"], 1);
        assert_eq!(m_json["realtime_sessions"], 1);
        assert_eq!(m_json["realtime_active_responses"], 0);
        assert_eq!(m_json["realtime_input_frames"], 4);
        assert_eq!(m_json["realtime_output_frames"], 4);
        assert_eq!(m_json["realtime_buffer_clears"], 1);
        assert!(m_json["realtime_input_audio_ns"].as_u64().unwrap() > 0);
        assert!(m_json["realtime_output_audio_ns"].as_u64().unwrap() > 0);
    }

    #[tokio::test]
    async fn realtime_rejects_vad_modes_and_disables_chat_routes_while_advertising_discovery() {
        let srv = RealtimeTestServer::start(None, 2).await;
        let (mut ws, _) = connect_async(format!("ws://{}/v1/realtime", srv.addr))
            .await
            .unwrap();
        let created = recv_ws_json(&mut ws).await;
        assert_eq!(created["type"], "session.created");

        for vad_mode in ["server_vad", "semantic_vad"] {
            send_ws_json(
                &mut ws,
                json!({
                    "type": "session.update",
                    "event_id": format!("evt-{vad_mode}"),
                    "session": {
                        "turn_detection": { "type": vad_mode }
                    }
                }),
            )
            .await;
            let err = recv_ws_json(&mut ws).await;
            assert_eq!(err["type"], "error", "{err}");
            assert_eq!(err["status"], 400, "{err}");
            assert_eq!(err["error"]["code"], "unsupported_feature", "{err}");
            assert_eq!(err["error"]["param"], "session.turn_detection", "{err}");
        }

        // Dedicated non-chat duplex core (empty assistant_marker) rejects /v1/chat/completions
        // while advertising /v1/realtime and flare.step_audio_input on discovery endpoints.
        let (chat_status, chat_body) = raw_http_json(
            srv.addr,
            "POST",
            "/v1/chat/completions",
            &[],
            Some(json!({
                "model": "duplex-speech-test",
                "messages": [{"role": "user", "content": "hi"}]
            })),
        )
        .await;
        assert_eq!(chat_status, StatusCode::BAD_REQUEST, "{chat_body}");
        assert_eq!(chat_body["error"]["code"], "unsupported_feature", "{chat_body}");

        let (models_status, models_body) =
            raw_http_json(srv.addr, "GET", "/v1/models", &[], None).await;
        assert_eq!(models_status, StatusCode::OK, "{models_body}");
        let entry = &models_body["data"][0];
        assert_eq!(
            entry["flare"]["step_audio_input"],
            json!({
                "sample_rate": 24_000,
                "channels": 2,
                "samples_per_step": 16,
            })
        );

        let (info_status, info_body) =
            raw_http_json(srv.addr, "GET", "/v1/model/info", &[], None).await;
        assert_eq!(info_status, StatusCode::OK, "{info_body}");
        let model_info = &info_body["data"][0]["model_info"];
        assert_eq!(model_info["mode"], "realtime", "{info_body}");
        let endpoints: Vec<&str> = model_info["supported_endpoints"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_str().unwrap())
            .collect();
        assert!(endpoints.contains(&"/v1/realtime"), "{endpoints:?}");
        assert!(!endpoints.contains(&"/v1/chat/completions"), "{endpoints:?}");
        assert_eq!(
            model_info["step_audio_input"],
            json!({
                "sample_rate": 24_000,
                "channels": 2,
                "samples_per_step": 16,
            })
        );
    }

    #[tokio::test]
    async fn realtime_queue_overflow_returns_429_and_preserves_staged_channel_alignment() {
        let srv = RealtimeTestServer::start(None, 2).await;
        let (mut ws, _) = connect_async(format!("ws://{}/v1/realtime", srv.addr))
            .await
            .unwrap();
        let _ = recv_ws_json(&mut ws).await;

        // Hold executor completions so Prefill stays in flight while the 64-frame StepAudioQueue
        // fills to capacity.
        srv.control
            .lock()
            .unwrap()
            .hold_poll
            .store(true, Ordering::Release);

        let one_frame: Vec<(i16, i16)> = (0..16).map(|i| (100 + i, -100 - i)).collect();
        let one_frame_b64 = encode_interleaved_pcm16_b64(&one_frame);
        send_ws_json(
            &mut ws,
            json!({"type": "input_audio_buffer.append", "audio": one_frame_b64}),
        )
        .await;
        let resp_created = recv_ws_json(&mut ws).await;
        assert_eq!(resp_created["type"], "response.created", "{resp_created}");

        // Push 63 additional full frames so the 64-frame queue reaches capacity, then stage
        // 5 partial stereo samples (which produce 0 full frames and stay in the connection-local
        // staging buffer).
        for _ in 0..63 {
            send_ws_json(
                &mut ws,
                json!({"type": "input_audio_buffer.append", "audio": one_frame_b64}),
            )
            .await;
        }
        let staged_head: Vec<(i16, i16)> = (0..5).map(|i| (4000 + i * 10, -4000 - i * 10)).collect();
        send_ws_json(
            &mut ws,
            json!({
                "type": "input_audio_buffer.append",
                "audio": encode_interleaved_pcm16_b64(&staged_head),
            }),
        )
        .await;

        // Next 16-sample append overflows the full 64-frame queue with status 429 without mutating
        // the 5 staged partial stereo samples.
        send_ws_json(
            &mut ws,
            json!({
                "type": "input_audio_buffer.append",
                "event_id": "evt-overflow",
                "audio": one_frame_b64,
            }),
        )
        .await;
        let overflow_evt = recv_ws_json(&mut ws).await;
        assert_eq!(overflow_evt["type"], "error", "{overflow_evt}");
        assert_eq!(overflow_evt["status"], 429, "{overflow_evt}");
        assert_eq!(overflow_evt["error"]["type"], "rate_limit_error");
        assert_eq!(overflow_evt["error"]["code"], "input_audio_buffer_overflow");
        assert_eq!(overflow_evt["error"]["event_id"], "evt-overflow");

        // Release executor completions and drain all 64 queued audio deltas.
        srv.control
            .lock()
            .unwrap()
            .hold_poll
            .store(false, Ordering::Release);
        let mut drained_audio = 0usize;
        while drained_audio < 64 {
            let evt = recv_ws_json(&mut ws).await;
            if evt["type"] == "response.audio.delta" {
                drained_audio += 1;
            }
        }

        // Append the complementary 11 stereo samples (5 staged + 11 incoming = 16) and verify the
        // 65th Decode step has exact stereo channel alignment across the overflow boundary.
        let staged_tail: Vec<(i16, i16)> =
            (0..11).map(|i| (8000 + i * 10, -8000 - i * 10)).collect();
        send_ws_json(
            &mut ws,
            json!({
                "type": "input_audio_buffer.append",
                "audio": encode_interleaved_pcm16_b64(&staged_tail),
            }),
        )
        .await;
        let post_overflow_delta = recv_ws_json(&mut ws).await;
        assert_eq!(post_overflow_delta["type"], "response.audio.delta");

        let steps = srv.recorded_decode.lock().unwrap();
        assert_eq!(steps.len(), 65);
        let last = &steps[64];
        assert_eq!(last.valid_length, 16);
        let expected: Vec<(i16, i16)> = staged_head
            .iter()
            .chain(staged_tail.iter())
            .copied()
            .collect();
        for i in 0..16 {
            assert!(
                (last.planar_row0[i] - f32::from(expected[i].0) / 32768.0).abs() < 1e-6,
                "left channel mismatch at sample {i}"
            );
            assert!(
                (last.planar_row0[16 + i] - f32::from(expected[i].1) / 32768.0).abs() < 1e-6,
                "right channel mismatch at sample {i}"
            );
        }
    }

    #[tokio::test]
    async fn realtime_enforces_subprotocol_auth_origin_headers_and_drains_on_abrupt_disconnect() {
        let srv = RealtimeTestServer::start(Some("secret-rt-key"), 1).await;

        // Unauthenticated WebSocket upgrade returns 401.
        let unauth_err = connect_async(format!("ws://{}/v1/realtime", srv.addr))
            .await
            .expect_err("unauthenticated upgrade must fail");
        assert!(unauth_err.to_string().contains("401"), "{unauth_err}");

        // Wrong subprotocol key returns 401.
        let mut wrong_req = format!("ws://{}/v1/realtime", srv.addr)
            .into_client_request()
            .unwrap();
        wrong_req.headers_mut().insert(
            "sec-websocket-protocol",
            "realtime, openai-insecure-api-key.wrong".parse().unwrap(),
        );
        let wrong_err = connect_async(wrong_req)
            .await
            .expect_err("wrong subprotocol API key must fail");
        assert!(wrong_err.to_string().contains("401"), "{wrong_err}");

        // Subprotocol API key is rejected on non-/v1/realtime routes.
        let (non_rt_status, _) = raw_http_json(
            srv.addr,
            "GET",
            "/v1/models",
            &[(
                "Sec-WebSocket-Protocol",
                "realtime, openai-insecure-api-key.secret-rt-key",
            )],
            None,
        )
        .await;
        assert_eq!(non_rt_status, StatusCode::UNAUTHORIZED);

        // Cross-origin browser upgrade is rejected with 403 even with valid Bearer auth.
        let mut cross_origin = format!("ws://{}/v1/realtime", srv.addr)
            .into_client_request()
            .unwrap();
        cross_origin
            .headers_mut()
            .insert("authorization", "Bearer secret-rt-key".parse().unwrap());
        cross_origin
            .headers_mut()
            .insert("origin", "https://evil.example".parse().unwrap());
        let origin_err = connect_async(cross_origin)
            .await
            .expect_err("cross-origin upgrade must fail");
        assert!(origin_err.to_string().contains("403"), "{origin_err}");

        // Valid Sec-WebSocket-Protocol credential upgrades with negotiated protocol "realtime"
        // (never echoing the secret key back in response headers).
        let connect_authed = || async {
            let mut req = format!("ws://{}/v1/realtime", srv.addr)
                .into_client_request()
                .unwrap();
            req.headers_mut().insert(
                "sec-websocket-protocol",
                "realtime, openai-insecure-api-key.secret-rt-key"
                    .parse()
                    .unwrap(),
            );
            connect_async(req).await.unwrap()
        };

        let (mut ws, handshake) = connect_authed().await;
        assert_eq!(
            handshake
                .headers()
                .get("sec-websocket-protocol")
                .and_then(|v| v.to_str().ok()),
            Some("realtime")
        );
        let _ = recv_ws_json(&mut ws).await;

        let frame: Vec<(i16, i16)> = (0..16).map(|i| (500 + i, -500 - i)).collect();
        send_ws_json(
            &mut ws,
            json!({
                "type": "input_audio_buffer.append",
                "audio": encode_interleaved_pcm16_b64(&frame),
            }),
        )
        .await;
        let created = recv_ws_json(&mut ws).await;
        assert_eq!(created["type"], "response.created");
        let delta = recv_ws_json(&mut ws).await;
        assert_eq!(delta["type"], "response.audio.delta");
        assert_eq!(srv.state.ingress_slots.available_permits(), 0);
        assert_eq!(srv.state.websockets.active_connections(), 1);

        // Abruptly drop the client socket while the continuous response is active and verify
        // server-side fence drain releases both the ingress slot and WebSocket connection permit.
        drop(ws);
        let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
        loop {
            if srv.state.ingress_slots.available_permits() == 1
                && srv.state.websockets.active_connections() == 0
            {
                break;
            }
            assert!(
                tokio::time::Instant::now() < deadline,
                "timed out waiting for abrupt disconnect drain (ingress={}, ws={})",
                srv.state.ingress_slots.available_permits(),
                srv.state.websockets.active_connections()
            );
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    }

    fn omni_chat_audio_frontend() -> (Frontend, tokenizers::Tokenizer, u32) {
        static SERIAL: AtomicUsize = AtomicUsize::new(0);
        let dir = std::env::temp_dir().join(format!(
            "flare-omni-realtime-tok-{}-{}",
            std::process::id(),
            SERIAL.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir_all(&dir).unwrap();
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
            .add_special_tokens([
                tokenizers::AddedToken::from("<|im_start|>", true),
                tokenizers::AddedToken::from("<|im_end|>", true),
                tokenizers::AddedToken::from("<|audio_start|>", true),
                tokenizers::AddedToken::from("<|audio_pad|>", true),
                tokenizers::AddedToken::from("<|audio_end|>", true),
            ])
            .unwrap();
        let eos = tokenizer.token_to_id("<|im_end|>").unwrap();
        let tok_bytes = tokenizer.to_string(false).unwrap();
        let tok_path = dir.join("tokenizer.json");
        std::fs::write(&tok_path, &tok_bytes).unwrap();

        let chat_tpl = concat!(
            "{%- for m in messages -%}<|im_start|>{{ m.role + '\\n' }}",
            "{%- if m.content is string -%}{{ m.content }}",
            "{%- elif m.content is iterable -%}",
            "{%- for p in m.content -%}",
            "{%- if p.type == 'audio' -%}<audio>./</audio>",
            "{%- elif p.text is defined -%}{{ p.text }}",
            "{%- endif -%}",
            "{%- endfor -%}",
            "{%- endif -%}<|im_end|>{{ '\\n' }}{%- mark -%}{%- endfor -%}",
            "{%- if add_generation_prompt -%}<|im_start|>assistant{{ '\\n' }}{%- endif -%}"
        );
        let tpl_path = dir.join("chat_template.jinja");
        std::fs::write(&tpl_path, chat_tpl.as_bytes()).unwrap();

        let asr_tpl = concat!(
            "{%- set n = ((audio_samples + 1599) // 1600) if audio_samples > 0 else 0 -%}",
            "<|im_start|>user\nTranscribe:\n",
            "{% if audio_samples > 0 %}<|audio_start|>{{ '<|audio_pad|>' * n }}<|audio_end|>{% endif %}",
            "<|im_end|>\n<|im_start|>assistant\n"
        );
        let settings = FrontendSettings {
            prompt_encoder: PromptEncoder::Jinja,
            image_placeholder_token_id: None,
            tokenizer: crate::frontend::TokenizerSettings::default(),
            eos_token_ids: vec![eos],
            template_encoding: crate::frontend::TemplateEncoding::default(),
            image: None,
            video: None,
        };
        let frontend = Frontend::load_with_settings(
            FrontendAssets {
                tokenizer: Asset {
                    path: tok_path,
                    sha256: format!("{:x}", Sha256::digest(tok_bytes.as_bytes())),
                    range: None,
                },
                tokens: crate::frontend::TokenizerSettings::default(),
                chat_template: Some(Asset {
                    path: tpl_path,
                    sha256: format!("{:x}", Sha256::digest(chat_tpl.as_bytes())),
                    range: None,
                }),
            },
            serde_json::Map::new(),
            &settings,
        )
        .unwrap()
        .with_transcription_templates(Some(asr_tpl), None)
        .unwrap();
        frontend.prepare_token_bytes().unwrap();
        let _ = std::fs::remove_dir_all(&dir);
        (frontend, tokenizer, eos)
    }

    fn omni_chat_audio_manifest_and_config(
        eos_token: u32,
        vocab_size: usize,
    ) -> (ExecutionManifest, ModelConfig) {
        use crate::execution::InputBinding;
        use crate::model::contract::{
            AudioInputCapabilities, GraphContract, TranscriptionFrontendContract,
        };

        let mut cfg = ModelConfig {
            completion_token_capacity: 8,
            max_top_logprobs: 0,
            logprob_token_id_capacity: 0,
            prepared_sequence_tokens: 1024,
            contract: crate::model::testing::metadata(),
            identity: [7; 32],
            model_id: "openbmb/MiniCPM-o-5_5".into(),
            limits: crate::scheduler::SchedulerLimits {
                request_slots: 4,
                max_active: 4,
                max_sequence_tokens: 1024,
                prefill_chunk_size: 256,
                pages: 64,
                snapshots: 32,
            },
            eos_token_ids: vec![eos_token],
            sampling_ranges: SamplingRanges {
                temperature: Some(SamplingRange { min: 0.2, max: 1.5 }),
                ..Default::default()
            },
            sampling_defaults: SamplingParameters::default(),
            max_new_tokens: 512,
            speculative_widths: Vec::new(),
            speculative_fixed_width: None,
            speculative_token_capacity: 256,
            decode_weight_bytes: 0,
            device_pages: None,
        };
        cfg.contract.vocabulary = vocab_size;
        cfg.contract.input_vocabulary = vocab_size;
        cfg.contract.frontend.position_dimensions = 0;
        cfg.contract.frontend.assistant_marker = "<|im_start|>assistant\n".into();
        cfg.contract.frontend.rejected_tokens.clear();
        cfg.contract.audio_input = AudioInputCapabilities {
            sample_rate: 16_000,
            channels: 1,
            max_samples: 64_000,
            feature_slots: 4,
            supports_ref_text: false,
        };
        cfg.contract.frontend.transcription = Some(TranscriptionFrontendContract {
            prompt_template: concat!(
                "{%- set n = ((audio_samples + 1599) // 1600) if audio_samples > 0 else 0 -%}",
                "<|im_start|>user\nTranscribe:\n",
                "{% if audio_samples > 0 %}<|audio_start|>{{ '<|audio_pad|>' * n }}<|audio_end|>{% endif %}",
                "<|im_end|>\n<|im_start|>assistant\n"
            )
            .into(),
            translation_prompt_template: String::new(),
            languages: vec![],
            default_language: String::new(),
            default_max_tokens_per_second: 8,
            default_max_tokens_offset: 32,
        });
        cfg.contract
            .graphs
            .retain(|g| g.kind != GraphOperation::Speculative);
        for g in &mut cfg.contract.graphs {
            g.inputs.retain(|b| {
                !matches!(
                    b.source,
                    ValueSource::PromptPosition
                        | ValueSource::ImageFeatureIndex
                        | ValueSource::ImageFeatureSlot
                )
            });
            if g.kind == GraphOperation::Prefill {
                g.inputs.push(crate::model::testing::binding(
                    "audio_feature_slots",
                    ValueSource::AudioFeatureSlot,
                    InputIndexing::SubmissionRow,
                    0,
                    -1,
                ));
            }
            if g.kind.is_text_forward() {
                g.outputs = vec![OutputBinding {
                    buffer: "completion_records".into(),
                    kind: OutputKind::TextTokens,
                    rate_hz: 0,
                    default_variant: false,
                }];
            }
        }
        let mut manifest = crate::model::testing::manifest(&cfg);
        cfg.contract.graphs.push(GraphContract {
            graph: "audio_encode".into(),
            kind: GraphOperation::AudioEncode,
            state_rows_per_request: 1,
            inputs: vec![
                crate::model::testing::binding(
                    "ae_slot",
                    ValueSource::RequestSlot,
                    InputIndexing::Scalar,
                    0,
                    0,
                ),
                crate::model::testing::binding(
                    "ae_gen",
                    ValueSource::RequestGeneration,
                    InputIndexing::Scalar,
                    0,
                    0,
                ),
                crate::model::testing::binding(
                    "ae_feature_slot",
                    ValueSource::AudioFeatureSlot,
                    InputIndexing::Scalar,
                    0,
                    0,
                ),
                crate::model::testing::binding(
                    "ae_length",
                    ValueSource::AudioLength,
                    InputIndexing::Scalar,
                    0,
                    0,
                ),
                crate::model::testing::binding(
                    "ae_tensor",
                    ValueSource::AudioTensor,
                    InputIndexing::Scalar,
                    0,
                    0,
                ),
            ],
            outputs: vec![],
            state: vec![],
            draft_cursor: None,
            embedding_tables: vec![],
            pending_token: None,
            tuned_bindings: vec![],
        });

        let align = |off: usize, a: usize| (off + a - 1) & !(a - 1);
        let mut cursor = align(manifest.input_frame_bytes, 8);
        let mut next_addr = 0x3500_0000usize;
        let mut add_input_buf = |name: &str, dtype: Dtype, shape: Vec<usize>| -> InputBinding {
            let elems: usize = shape.iter().product();
            let nbytes = elems * dtype.size();
            let mut strides = vec![1usize; shape.len()];
            for i in (0..shape.len().saturating_sub(1)).rev() {
                strides[i] = strides[i + 1] * shape[i + 1];
            }
            let addr = next_addr;
            next_addr += (nbytes + 255) & !255;
            manifest.buffers.push(BufferDescriptor {
                name: name.into(),
                dtype,
                shape,
                strides,
                nbytes,
                address: addr,
            });
            cursor = align(cursor, dtype.size());
            let off = cursor;
            cursor += nbytes;
            InputBinding {
                buffer_name: name.into(),
                host_offset: off,
                nbytes,
            }
        };
        let reserved = manifest.graphs[0].input_bindings[..2].to_vec();
        let ae_bindings = vec![
            reserved[0].clone(),
            reserved[1].clone(),
            add_input_buf("ae_slot", Dtype::Int32, vec![1]),
            add_input_buf("ae_gen", Dtype::Int64, vec![1]),
            add_input_buf("ae_feature_slot", Dtype::Int32, vec![1]),
            add_input_buf("ae_length", Dtype::Int32, vec![1]),
            add_input_buf("ae_tensor", Dtype::Float32, vec![1, 64_000]),
        ];
        manifest.graphs.push(crate::execution::GraphDescriptor {
            name: "audio_encode".into(),
            kind: GraphKind::AudioEncode,
            handle: manifest.graphs.len() + 1,
            batch_capacity: 1,
            token_capacity: 1,
            packed_token_capacity: 0,
            prefill_capacity: 0,
            input_bindings: ae_bindings,
            output_bindings: vec![],
            ..manifest.graphs[0].clone()
        });
        manifest.input_frame_bytes = align(cursor, 8);
        for (i, g) in manifest.graphs.iter_mut().enumerate() {
            g.handle = i + 1;
        }
        manifest.validate().unwrap();
        crate::model::catalog::validate(&cfg, &manifest).unwrap();
        (manifest, cfg)
    }

    struct OmniRealtimeTestServer {
        addr: SocketAddr,
        serving: tokio::task::JoinHandle<()>,
        state: Arc<HttpState>,
        frontend: Arc<Frontend>,
        eos_token: u32,
        control: Arc<Mutex<RealtimeMockControl>>,
    }

    impl OmniRealtimeTestServer {
        async fn start(api_key: Option<&str>) -> Self {
            let (frontend, tokenizer, eos_token) = omni_chat_audio_frontend();
            let vocab_size = tokenizer.get_vocab_size(true);
            let frontend = Arc::new(frontend);
            let (manifest, config) = omni_chat_audio_manifest_and_config(eos_token, vocab_size);
            let capabilities =
                Arc::new(CoreCapabilities::from_contract(&config.contract, &manifest).unwrap());
            assert!(!capabilities.serves_realtime());
            assert!(request::supports_chat_audio(&config, &frontend));
            let grammar = Arc::new(
                GrammarCompiler::new(&tokenizer, config.contract.vocabulary, &[eos_token], &[])
                    .unwrap(),
            );

            let recorded_decode = Arc::new(Mutex::new(Vec::new()));
            let control = Arc::new(Mutex::new(RealtimeMockControl {
                hold_poll: Arc::new(AtomicBool::new(false)),
                scripted_tokens: VecDeque::new(),
                script_prefill: true,
                recorded_audio_encode_lengths: Vec::new(),
            }));
            let rec_exec = recorded_decode.clone();
            let ctrl_exec = control.clone();
            let runtime = Arc::new(
                ModelRuntime::start_with_executor(
                    manifest,
                    config,
                    8,
                    256,
                    frontend.clone(),
                    crate::scheduler::PolicyConfig::default(),
                    crate::scheduler::DiffusionPolicyConfig::default(),
                    move |m| {
                        Ok(RealtimeMockExecutor::new(
                            m,
                            i64::from(eos_token),
                            rec_exec,
                            ctrl_exec,
                        ))
                    },
                )
                .unwrap(),
            );
            let served_names = vec!["MiniCPM-o-5_5".to_owned()];
            let response_model =
                models::response_name(runtime.config(), &served_names).to_owned();
            let max_body_bytes = 4 * 1024 * 1024;
            let state = Arc::new(HttpState {
                first_response: Arc::new(super::super::latency::FirstResponseSamples::default()),
                log_to_stderr: false,
                runtime: ServingRuntime::Text {
                    model: runtime,
                    grammar: Some(grammar),
                },
                capabilities,
                frontend: frontend.clone(),
                images: None,
                frontend_slots: Arc::new(tokio::sync::Semaphore::new(2)),
                ingress_slots: Arc::new(tokio::sync::Semaphore::new(2)),
                websockets: Arc::new(WebSocketLimits::new(8, 16 * 1024 * 1024)),
                max_body_bytes,
                frontend_capacity: 2,
                ingress_capacity: 2,
                run: super::super::run_id(),
                ids: AtomicU64::new(1),
                api_key: api_key.map(str::to_owned),
                allowed_origins: Vec::new(),
                videos: None,
                voice_store: None,
                responses: Arc::new(crate::server::responses::ResponseStore::default()),
                continuations: Arc::new(crate::server::continuations::ContinuationStore::default()),
                served_names: served_names.clone(),
                thinking_token_budget: None,
                context_hint: String::new(),
                capacity_hint: String::new(),
                response_model,
                started: Instant::now(),
                generated: Mutex::new(VecDeque::new()),
                accepting: Mutex::new(true),
                sleep_paused_admission: AtomicBool::new(false),
                sleep_on_idle: None,
                sleep_on_idle_level: crate::execution::IdleSleepLevel::Auto,
                wake_on_request: false,
                last_activity_ms: AtomicU64::new(0),
                shutdown_tx: tokio::sync::watch::channel(false).0,
                admin_lock: Arc::new(tokio::sync::Mutex::new(())),
                in_flight_wake: Mutex::new(None),
                chat_prefixes: Mutex::new(crate::server::http::ChatPrefixCache::default()),
                prefill_pool: std::sync::OnceLock::new(),
            });
            let app = super::super::router(state.clone(), &served_names, max_body_bytes);
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let addr = listener.local_addr().unwrap();
            let serving = tokio::spawn(async move {
                let _ = axum::serve(listener, app).await;
            });
            Self {
                addr,
                serving,
                state,
                frontend,
                eos_token,
                control,
            }
        }
    }

    impl Drop for OmniRealtimeTestServer {
        fn drop(&mut self) {
            let _ = self.state.shutdown_tx.send(true);
            self.serving.abort();
        }
    }

    #[tokio::test]
    async fn omni_realtime_upgrades_minicpm_alias_streams_map_realtime_audio_and_text_turns_and_rejects_unknown_model()
    {
        let srv = OmniRealtimeTestServer::start(Some("secret-omni-key")).await;
        let vocab_limit = srv.eos_token.min(256);
        let tok_h = token_for_raw_byte(&srv.frontend, b'H', vocab_limit);
        let tok_i = token_for_raw_byte(&srv.frontend, b'i', vocab_limit);
        let tok_o = token_for_raw_byte(&srv.frontend, b'O', vocab_limit);
        let tok_k = token_for_raw_byte(&srv.frontend, b'K', vocab_limit);
        {
            let mut ctrl = srv.control.lock().unwrap();
            ctrl.scripted_tokens.extend([
                tok_h,
                tok_i,
                i64::from(srv.eos_token),
                tok_o,
                tok_k,
                i64::from(srv.eos_token),
            ]);
        }

        // Unknown ?model= query parameter returns HTTP 404 model_not_found.
        let mut bad_model_req = format!(
            "ws://{}/v1/realtime?model=unknown-other-model&mode=omni",
            srv.addr
        )
        .into_client_request()
        .unwrap();
        bad_model_req.headers_mut().insert(
            "sec-websocket-protocol",
            "map.realtime, map-api-key.secret-omni-key".parse().unwrap(),
        );
        let bad_err = connect_async(bad_model_req)
            .await
            .expect_err("unknown model must return 404");
        assert!(bad_err.to_string().contains("404"), "{bad_err}");

        // Connect using the dogfood URL ?model=minicpm-o-5.5&mode=omni and map.realtime + map-api-key.<key>.
        let mut req = format!(
            "ws://{}/v1/realtime?model=minicpm-o-5.5&mode=omni",
            srv.addr
        )
        .into_client_request()
        .unwrap();
        req.headers_mut().insert(
            "sec-websocket-protocol",
            "map.realtime, map-api-key.secret-omni-key".parse().unwrap(),
        );
        let (mut ws, handshake) = connect_async(req).await.unwrap();
        assert_eq!(
            handshake
                .headers()
                .get("sec-websocket-protocol")
                .and_then(|v| v.to_str().ok()),
            Some("map.realtime")
        );

        let q_done = recv_ws_json(&mut ws).await;
        assert_eq!(q_done["type"], "session.queue_done", "{q_done}");

        send_ws_json(
            &mut ws,
            json!({
                "type": "session.init",
                "payload": {
                    "fc_duplex": false,
                    "generate_audio": false,
                    "system_prompt": "You are a concise assistant.",
                }
            }),
        )
        .await;
        let created = recv_ws_json(&mut ws).await;
        assert_eq!(created["type"], "session.created", "{created}");
        assert_eq!(created["mode"], "omni");
        assert_eq!(created["audio_generation"], false);

        // Buffer 3,200 float32le 16 kHz audio samples with force_listen: true -> immediate listen delta.
        let speech_chunk: Vec<u8> = (0..3200)
            .flat_map(|i| (((i as f32) * 0.1).sin() * 0.25).to_le_bytes())
            .collect();
        let speech_b64 = base64::engine::general_purpose::STANDARD.encode(&speech_chunk);
        send_ws_json(
            &mut ws,
            json!({
                "type": "input.append",
                "input": {
                    "input_id": "u_audio_1",
                    "audio_base64": speech_b64,
                    "force_listen": true,
                }
            }),
        )
        .await;
        let listen_evt = recv_ws_json(&mut ws).await;
        assert_eq!(listen_evt["type"], "response.output.delta", "{listen_evt}");
        assert_eq!(listen_evt["kind"], "listen", "{listen_evt}");

        // Silent end-of-speech unit commits the buffered 3,200-sample audio through AUDIO_ENCODE
        // and streams "Hi" followed by response.done.
        let silent_chunk: Vec<u8> = vec![0u8; 1600 * 4];
        let silent_b64 = base64::engine::general_purpose::STANDARD.encode(&silent_chunk);
        send_ws_json(
            &mut ws,
            json!({
                "type": "input.append",
                "input": {
                    "input_id": "u_audio_2",
                    "audio_base64": silent_b64,
                }
            }),
        )
        .await;
        let mut streamed_audio_reply = String::new();
        loop {
            let evt = recv_ws_json(&mut ws).await;
            match evt["type"].as_str().unwrap() {
                "response.output.delta" if evt["kind"] == "text" => {
                    streamed_audio_reply.push_str(evt["text"].as_str().unwrap());
                }
                "response.output.delta" if evt["kind"] == "listen" => {}
                "response.done" => {
                    assert_eq!(evt["input_id"], "u_audio_2");
                    break;
                }
                other => panic!("unexpected omni audio turn event {other}: {evt}"),
            }
        }
        assert_eq!(streamed_audio_reply, "Hi");
        assert_eq!(
            srv.control.lock().unwrap().recorded_audio_encode_lengths,
            vec![3200]
        );

        // Subsequent text turn retires the prior input_audio message cleanly and streams "OK".
        send_ws_json(
            &mut ws,
            json!({
                "type": "input.append",
                "input": {
                    "input_id": "u_text_3",
                    "text": "Confirm.",
                }
            }),
        )
        .await;
        let mut streamed_text_reply = String::new();
        loop {
            let evt = recv_ws_json(&mut ws).await;
            match evt["type"].as_str().unwrap() {
                "response.output.delta" if evt["kind"] == "text" => {
                    streamed_text_reply.push_str(evt["text"].as_str().unwrap());
                }
                "response.output.delta" if evt["kind"] == "listen" => {}
                "response.done" => {
                    assert_eq!(evt["input_id"], "u_text_3");
                    break;
                }
                other => panic!("unexpected omni text turn event {other}: {evt}"),
            }
        }
        assert_eq!(streamed_text_reply, "OK");

        // Graceful session.close handshake emits session.closed with reason client_closed.
        send_ws_json(&mut ws, json!({"type": "session.close"})).await;
        let closed = recv_ws_json(&mut ws).await;
        assert_eq!(closed["type"], "session.closed", "{closed}");
        assert_eq!(closed["reason"], "client_closed", "{closed}");
    }
}
