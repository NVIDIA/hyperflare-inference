/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Bounded in-memory response retention (`store: true`) and `GET`/`DELETE`
//! handlers for `/v1/responses/{id}`.

use super::{HttpState, http, inference, protocol::Protocol};
use crate::frontend::RenderedPrefix;
use axum::{
    Json,
    extract::{Path, State},
    http::StatusCode,
    response::{IntoResponse, Response},
};
use base64::{Engine as _, engine::general_purpose::URL_SAFE_NO_PAD};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{
    borrow::Cow,
    collections::HashMap,
    sync::{Arc, Mutex},
    time::{Duration, Instant},
};

/// Prefix identifying local Flare Responses compaction envelopes carried in `encrypted_content`.
pub(super) const COMPACTION_ENVELOPE_PREFIX: &str = "flare-compaction-v1:";
const COMPACTION_HMAC_DOMAIN: &[u8] = b"flare-compaction-v1\0";

/// Server-owned summarization instruction appended as the final user message on a
/// `compaction_trigger` pass so the preceding prompt prefix remains cache-compatible.
const COMPACTION_SUMMARIZATION_PROMPT: &str = "\
You are performing a context checkpoint compaction. Write a concise, self-contained handoff \
summary of the conversation so far so another assistant instance can seamlessly continue the \
task without seeing the earlier turns.\n\
\n\
Preserve:\n\
- The user's goal, explicit requirements, and constraints.\n\
- Concrete facts, file paths, symbol names, commands, test results, and error messages.\n\
- Decisions made, work already completed, and changes already applied.\n\
- Remaining work, open questions, and exact next steps.\n\
\n\
Do not call any tools. Respond only with the handoff summary.";

/// Builds the model-visible user message representing a decoded compaction summary.
///
/// Used identically for stateless `compaction` input replay and stateful
/// `previous_response_id` continuations so both paths tokenize identically.
pub(super) fn compacted_context_message(summary: String) -> inference::Message {
    inference::Message {
        role: inference::Role::User,
        parts: vec![inference::Part::Text(format!(
            "Compacted conversation summary from earlier turns. Use this context to continue \
             the task without repeating completed work:\n\n{summary}"
        ))],
        phase: None,
    }
}

/// Builds the user turn appended exclusively to a `compaction_trigger` inference pass.
pub(super) fn compaction_summarization_message() -> inference::Message {
    inference::Message {
        role: inference::Role::User,
        parts: vec![inference::Part::Text(
            COMPACTION_SUMMARIZATION_PROMPT.to_owned(),
        )],
        phase: None,
    }
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct CompactionPayload<'a> {
    v: u8,
    summary: Cow<'a, str>,
}

/// Process-local HMAC-SHA256 authenticator for `flare-compaction-v1:` envelopes.
pub(crate) struct CompactionCodec {
    key: ring::hmac::Key,
}

impl CompactionCodec {
    pub(super) fn generate() -> std::result::Result<Self, &'static str> {
        use ring::rand::{SecureRandom, SystemRandom};
        let mut secret = [0u8; 32];
        SystemRandom::new()
            .fill(&mut secret)
            .map_err(|_| "operating system random number generator failed")?;
        Ok(Self {
            key: ring::hmac::Key::new(ring::hmac::HMAC_SHA256, &secret),
        })
    }

    #[cfg(test)]
    pub(crate) fn from_seed(seed: [u8; 32]) -> Self {
        Self {
            key: ring::hmac::Key::new(ring::hmac::HMAC_SHA256, &seed),
        }
    }

    pub(crate) fn seal(&self, summary: &str) -> String {
        let payload = serde_json::to_vec(&CompactionPayload {
            v: 1,
            summary: Cow::Borrowed(summary),
        })
        .expect("compaction payload serialization cannot fail");
        let mut ctx = ring::hmac::Context::with_key(&self.key);
        ctx.update(COMPACTION_HMAC_DOMAIN);
        ctx.update(&payload);
        let tag = ctx.sign();
        format!(
            "{COMPACTION_ENVELOPE_PREFIX}{}.{}",
            URL_SAFE_NO_PAD.encode(&payload),
            URL_SAFE_NO_PAD.encode(tag.as_ref()),
        )
    }

    pub(crate) fn open(&self, encrypted_content: &str) -> crate::Result<String> {
        let Some(rest) = encrypted_content.strip_prefix(COMPACTION_ENVELOPE_PREFIX) else {
            return Err(inference::unsupported(
                "compaction encrypted_content is not a recognized local Flare compaction envelope",
            ));
        };
        let Some((payload_b64, tag_b64)) = rest.split_once('.') else {
            return Err("malformed compaction encrypted_content envelope".into());
        };
        if payload_b64.is_empty() || tag_b64.is_empty() || tag_b64.contains('.') {
            return Err("malformed compaction encrypted_content envelope".into());
        }
        let mut signed = Vec::with_capacity(
            COMPACTION_HMAC_DOMAIN.len() + base64::decoded_len_estimate(payload_b64.len()),
        );
        signed.extend_from_slice(COMPACTION_HMAC_DOMAIN);
        URL_SAFE_NO_PAD
            .decode_vec(payload_b64, &mut signed)
            .map_err(|_| "malformed compaction encrypted_content payload")?;
        let tag = URL_SAFE_NO_PAD
            .decode(tag_b64)
            .map_err(|_| "malformed compaction encrypted_content signature")?;
        ring::hmac::verify(&self.key, &signed, &tag)
            .map_err(|_| "compaction encrypted_content failed server authentication")?;
        let payload = &signed[COMPACTION_HMAC_DOMAIN.len()..];
        let parsed: CompactionPayload<'_> = serde_json::from_slice(payload)
            .map_err(|_| "invalid compaction encrypted_content payload")?;
        if parsed.v != 1 {
            return Err(inference::unsupported(
                "unsupported compaction envelope version",
            ));
        }
        if parsed.summary.trim().is_empty() {
            return Err("compaction encrypted_content summary must be nonempty".into());
        }
        Ok(parsed.summary.into_owned())
    }
}

/// Default maximum number of responses retained in the server-wide store.
pub(super) const DEFAULT_MAX_ENTRIES: usize = 1024;
/// Default maximum estimated bytes retained in the server-wide store (256 MiB).
pub(super) const DEFAULT_MAX_BYTES: usize = 256 * 1024 * 1024;
/// Default idle time-to-live for entries in the server-wide store.
pub(super) const DEFAULT_TTL: Duration = Duration::from_secs(3600);

/// Retained continuation state for a completed or incomplete Responses turn.
///
/// Used both for connection-local `GET /v1/responses` WebSocket state
/// (`response == None`) and for `store: true` entries in [`ResponseStore`]
/// (`response == Some(_)`).
#[derive(Clone, Debug)]
pub(super) struct CachedResponse {
    pub id: String,
    /// Canonical conversation items through this response's output, excluding
    /// top-level `instructions` (which remain per-request).
    pub conversation: Vec<inference::Message>,
    /// Client tools discovered via `tool_search_output` through this response,
    /// retained so `previous_response_id` continuations preserve schemas,
    /// strict raw parameters, and conflict checks without re-declaring them.
    pub discovered_tools: Vec<inference::Tool>,
    /// Verified rendered prompt prefix handle for incremental delta tokenization.
    pub prefix: Option<Arc<RenderedPrefix>>,
    /// Serialized Responses object returned by `GET /v1/responses/{id}` when
    /// `store: true`.
    pub response: Option<Value>,
    pub estimated_bytes: usize,
}

impl CachedResponse {
    pub fn new(
        id: String,
        conversation: Vec<inference::Message>,
        discovered_tools: Vec<inference::Tool>,
        prefix: Option<Arc<RenderedPrefix>>,
        response: Option<Value>,
    ) -> Self {
        let estimated_bytes = std::mem::size_of::<Self>()
            + id.len()
            + estimate_messages_bytes(&conversation)
            + discovered_tools.iter().map(estimate_tool_bytes).sum::<usize>()
            + prefix.as_ref().map_or(0, |p| p.estimated_bytes())
            + response.as_ref().map_or(0, estimate_json_bytes);
        Self {
            id,
            conversation,
            discovered_tools,
            prefix,
            response,
            estimated_bytes,
        }
    }
}

fn estimate_messages_bytes(messages: &[inference::Message]) -> usize {
    messages
        .iter()
        .map(|message| {
            std::mem::size_of::<inference::Message>()
                + message.phase.as_ref().map_or(0, String::len)
                + message.parts.iter().map(estimate_part_bytes).sum::<usize>()
        })
        .sum()
}

fn estimate_tool_bytes(tool: &inference::Tool) -> usize {
    std::mem::size_of::<inference::Tool>()
        + tool.name.len()
        + tool.namespace.as_ref().map_or(0, String::len)
        + tool.namespace_description.as_ref().map_or(0, String::len)
        + tool.description.len()
        + estimate_json_bytes(&tool.parameters)
        + tool.raw_parameters.as_ref().map_or(0, String::len)
        + tool.grammar.as_ref().map_or(0, |g| g.syntax.len() + g.source.len())
}

fn estimate_part_bytes(part: &inference::Part) -> usize {
    let base = std::mem::size_of::<inference::Part>();
    match part {
        inference::Part::Text(s)
        | inference::Part::Image(s)
        | inference::Part::Video(s)
        | inference::Part::Audio(s)
        | inference::Part::Reasoning(s)
        | inference::Part::ToolReference(s) => base + s.len(),
        inference::Part::ToolCall {
            id,
            name,
            arguments,
            arguments_source,
        } => {
            base + id.as_ref().map_or(0, String::len)
                + name.len()
                + estimate_json_bytes(arguments)
                + arguments_source.as_ref().map_or(0, String::len)
        }
        inference::Part::ToolResult {
            id,
            name,
            content,
            ..
        } => {
            base + id.as_ref().map_or(0, String::len)
                + name.as_ref().map_or(0, String::len)
                + content.iter().map(estimate_part_bytes).sum::<usize>()
        }
    }
}

fn estimate_json_bytes(value: &Value) -> usize {
    match value {
        Value::Null | Value::Bool(_) => 8,
        Value::Number(_) => 16,
        Value::String(s) => std::mem::size_of::<String>() + s.len(),
        Value::Array(items) => {
            std::mem::size_of::<Vec<Value>>()
                + items.iter().map(estimate_json_bytes).sum::<usize>()
        }
        Value::Object(map) => {
            std::mem::size_of::<serde_json::Map<String, Value>>()
                + map
                    .iter()
                    .map(|(k, v)| std::mem::size_of::<String>() + k.len() + estimate_json_bytes(v))
                    .sum::<usize>()
        }
    }
}

struct Slot {
    value: Arc<CachedResponse>,
    last_accessed: Instant,
    access_tick: u64,
}

struct ResponseStoreInner {
    entries: HashMap<String, Slot>,
    total_bytes: usize,
    max_entries: usize,
    max_bytes: usize,
    ttl: Duration,
    next_tick: u64,
}

impl ResponseStoreInner {
    fn alloc_tick(&mut self) -> u64 {
        let tick = self.next_tick;
        self.next_tick = self.next_tick.wrapping_add(1);
        tick
    }

    fn is_expired(&self, last_accessed: Instant, now: Instant) -> bool {
        now.saturating_duration_since(last_accessed) >= self.ttl
    }

    fn remove_entry(&mut self, id: &str) -> Option<Slot> {
        let removed = self.entries.remove(id)?;
        self.total_bytes = self
            .total_bytes
            .saturating_sub(removed.value.estimated_bytes);
        Some(removed)
    }

    fn evict_expired(&mut self, now: Instant) {
        let ttl = self.ttl;
        let total_bytes = &mut self.total_bytes;
        self.entries.retain(|_, slot| {
            if now.saturating_duration_since(slot.last_accessed) >= ttl {
                *total_bytes = total_bytes.saturating_sub(slot.value.estimated_bytes);
                false
            } else {
                true
            }
        });
    }

    fn evict_oldest_live(&mut self) -> bool {
        let Some(oldest_id) = self
            .entries
            .iter()
            .min_by_key(|(_, slot)| (slot.last_accessed, slot.access_tick))
            .map(|(id, _)| id.clone())
        else {
            return false;
        };
        self.remove_entry(&oldest_id).is_some()
    }
}

/// Bounded thread-safe server-wide LRU and idle-TTL store for `store: true`
/// Responses entries, plus the process-local compaction envelope authenticator.
pub(super) struct ResponseStore {
    inner: Mutex<ResponseStoreInner>,
    compaction: Arc<CompactionCodec>,
}

impl Default for ResponseStore {
    fn default() -> Self {
        Self::try_default().expect("operating system random number generator failed")
    }
}

impl ResponseStore {
    pub fn try_default() -> std::result::Result<Self, &'static str> {
        Self::try_with_limits(DEFAULT_MAX_ENTRIES, DEFAULT_MAX_BYTES, DEFAULT_TTL)
    }

    fn try_with_limits(
        max_entries: usize,
        max_bytes: usize,
        ttl: Duration,
    ) -> std::result::Result<Self, &'static str> {
        let compaction = Arc::new(CompactionCodec::generate()?);
        Ok(Self {
            inner: Mutex::new(ResponseStoreInner {
                entries: HashMap::new(),
                total_bytes: 0,
                max_entries,
                max_bytes,
                ttl,
                next_tick: 1,
            }),
            compaction,
        })
    }

    #[cfg(test)]
    pub fn with_limits(max_entries: usize, max_bytes: usize, ttl: Duration) -> Self {
        Self::try_with_limits(max_entries, max_bytes, ttl)
            .expect("operating system random number generator failed")
    }

    pub fn compaction(&self) -> &Arc<CompactionCodec> {
        &self.compaction
    }

    pub fn insert(&self, entry: Arc<CachedResponse>) -> bool {
        self.insert_at(entry, Instant::now())
    }

    pub fn get(&self, id: &str) -> Option<Arc<CachedResponse>> {
        self.get_at(id, Instant::now())
    }

    pub fn delete(&self, id: &str) -> bool {
        self.delete_at(id, Instant::now())
    }

    pub(crate) fn insert_at(&self, entry: Arc<CachedResponse>, now: Instant) -> bool {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        inner.evict_expired(now);
        if inner.max_entries == 0 || entry.estimated_bytes > inner.max_bytes {
            inner.remove_entry(&entry.id);
            return false;
        }
        inner.remove_entry(&entry.id);
        while inner.entries.len() >= inner.max_entries
            || inner.total_bytes.saturating_add(entry.estimated_bytes) > inner.max_bytes
        {
            if !inner.evict_oldest_live() {
                break;
            }
        }
        let access_tick = inner.alloc_tick();
        inner.total_bytes = inner.total_bytes.saturating_add(entry.estimated_bytes);
        inner.entries.insert(
            entry.id.clone(),
            Slot {
                value: entry,
                last_accessed: now,
                access_tick,
            },
        );
        true
    }

    pub(crate) fn get_at(&self, id: &str, now: Instant) -> Option<Arc<CachedResponse>> {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let ttl = inner.ttl;
        let access_tick = inner.next_tick;
        match inner.entries.get_mut(id) {
            None => None,
            Some(slot) if now.saturating_duration_since(slot.last_accessed) >= ttl => {
                inner.remove_entry(id);
                None
            }
            Some(slot) => {
                slot.last_accessed = now;
                slot.access_tick = access_tick;
                let value = slot.value.clone();
                inner.next_tick = access_tick.wrapping_add(1);
                Some(value)
            }
        }
    }

    pub(crate) fn delete_at(&self, id: &str, now: Instant) -> bool {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let Some(removed) = inner.remove_entry(id) else {
            return false;
        };
        !inner.is_expired(removed.last_accessed, now)
    }

    #[cfg(test)]
    pub(in crate::server) fn stats(&self) -> (usize, usize) {
        let inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        (inner.entries.len(), inner.total_bytes)
    }
}

fn not_found(id: &str) -> Response {
    http::error(
        Protocol::Responses,
        StatusCode::NOT_FOUND,
        format!("Response with id '{id}' not found."),
    )
}

/// Handler for `GET /v1/responses/{id}`.
pub(super) async fn retrieve(
    State(state): State<Arc<HttpState>>,
    Path(id): Path<String>,
) -> Response {
    if let Err(failure) = state.text_runtime() {
        let (status, body) = http::failure_body(&state, Protocol::Responses, failure);
        return (status, Json(body)).into_response();
    }
    if let Some(cached) = state.responses.get(&id)
        && let Some(response) = cached.response.as_ref()
    {
        return Json(response).into_response();
    }
    not_found(&id)
}

/// Handler for `DELETE /v1/responses/{id}`.
pub(super) async fn delete(
    State(state): State<Arc<HttpState>>,
    Path(id): Path<String>,
) -> Response {
    if let Err(failure) = state.text_runtime() {
        let (status, body) = http::failure_body(&state, Protocol::Responses, failure);
        return (status, Json(body)).into_response();
    }
    if !state.responses.delete(&id) {
        return not_found(&id);
    }
    Json(json!({
        "id": id,
        "object": "response.deleted",
        "deleted": true,
    }))
    .into_response()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_entry(id: &str, text: &str) -> Arc<CachedResponse> {
        Arc::new(CachedResponse::new(
            id.to_owned(),
            vec![inference::Message {
                role: inference::Role::User,
                parts: vec![inference::Part::Text(text.to_owned())],
                phase: None,
            }],
            Vec::new(),
            None,
            Some(json!({"id": id, "object": "response", "text": text})),
        ))
    }

    #[test]
    fn insert_get_delete_and_estimated_bytes_include_response_json() {
        let with_resp = sample_entry("r1", "hello");
        let without_resp = Arc::new(CachedResponse::new(
            "r1".to_owned(),
            with_resp.conversation.clone(),
            Vec::new(),
            None,
            None,
        ));
        assert!(with_resp.estimated_bytes > without_resp.estimated_bytes);

        let store = ResponseStore::with_limits(8, 1024 * 1024, Duration::from_secs(60));
        let t0 = Instant::now();
        assert!(store.get_at("r1", t0).is_none());
        assert!(!store.delete_at("r1", t0));

        assert!(store.insert_at(with_resp.clone(), t0));
        assert_eq!(store.stats().0, 1);
        assert_eq!(store.stats().1, with_resp.estimated_bytes);
        assert_eq!(store.get_at("r1", t0).unwrap().id, "r1");

        assert!(store.delete_at("r1", t0));
        assert!(!store.delete_at("r1", t0));
        assert!(store.get_at("r1", t0).is_none());
        assert_eq!(store.stats(), (0, 0));
    }

    #[test]
    fn lru_evicts_least_recently_used_by_entry_count() {
        let store = ResponseStore::with_limits(2, 1024 * 1024, Duration::from_secs(60));
        let t0 = Instant::now();
        let e1 = sample_entry("r1", "a");
        let e2 = sample_entry("r2", "b");
        let e3 = sample_entry("r3", "c");
        assert!(store.insert_at(e1, t0));
        assert!(store.insert_at(e2.clone(), t0 + Duration::from_secs(1)));
        // Touch r1 so r2 becomes the least recently used entry.
        assert!(store.get_at("r1", t0 + Duration::from_secs(2)).is_some());
        assert!(store.insert_at(e3, t0 + Duration::from_secs(3)));

        assert!(store.get_at("r1", t0 + Duration::from_secs(4)).is_some());
        assert!(store.get_at("r2", t0 + Duration::from_secs(4)).is_none());
        assert!(store.get_at("r3", t0 + Duration::from_secs(4)).is_some());
        assert_eq!(store.stats().0, 2);
        assert_ne!(e2.id, "r1");
    }

    #[test]
    fn byte_limit_evicts_oldest_and_rejects_oversized_without_evicting_existing() {
        let e1 = sample_entry("r1", "1111");
        let e2 = sample_entry("r2", "2222");
        let e3 = sample_entry("r3", "3333");
        let oversized = sample_entry("big", &"x".repeat(4096));
        let max_bytes = e1.estimated_bytes + e2.estimated_bytes;
        let store = ResponseStore::with_limits(16, max_bytes, Duration::from_secs(60));
        let t0 = Instant::now();

        assert!(store.insert_at(e1.clone(), t0));
        assert!(store.insert_at(e2.clone(), t0));
        // Inserting an oversized entry must fail and leave existing entries intact.
        assert!(!store.insert_at(oversized, t0));
        assert!(store.get_at("r1", t0).is_some());
        assert!(store.get_at("r2", t0).is_some());

        // Inserting e3 evicts r1 (now oldest after touching r1 then r2 above).
        assert!(store.insert_at(e3.clone(), t0));
        assert!(store.get_at("r1", t0).is_none());
        assert!(store.get_at("r2", t0).is_some());
        assert!(store.get_at("r3", t0).is_some());
        assert_eq!(store.stats().1, e2.estimated_bytes + e3.estimated_bytes);
    }

    #[test]
    fn ttl_expires_idle_entries_and_refreshes_on_get() {
        let store = ResponseStore::with_limits(8, 1024 * 1024, Duration::from_secs(10));
        let t0 = Instant::now();
        assert!(store.insert_at(sample_entry("r1", "a"), t0));
        assert!(store.insert_at(sample_entry("r2", "b"), t0));
        // Refresh r1 at t=6s; leave r2 untouched.
        assert!(store.get_at("r1", t0 + Duration::from_secs(6)).is_some());
        // At t=11s, r2 has expired while r1 remains live.
        assert!(store.get_at("r2", t0 + Duration::from_secs(11)).is_none());
        assert!(store.get_at("r1", t0 + Duration::from_secs(11)).is_some());
        // Delete on an expired entry reports false.
        assert!(store.insert_at(sample_entry("r3", "c"), t0 + Duration::from_secs(11)));
        assert!(!store.delete_at("r3", t0 + Duration::from_secs(21)));
    }

    #[test]
    fn compaction_codec_round_trips_and_fails_closed_on_foreign_or_corrupt_envelopes() {
        let codec_a = CompactionCodec::from_seed([0x11; 32]);
        let codec_b = CompactionCodec::from_seed([0x22; 32]);
        let summary = "Goal: fix calculator.py.\nStatus: test_add passes with café ✓.";
        let sealed = codec_a.seal(summary);
        assert!(sealed.starts_with(COMPACTION_ENVELOPE_PREFIX));
        assert_eq!(codec_a.open(&sealed).unwrap(), summary);

        // Cross-server replay with a different key must fail authentication.
        assert!(codec_b.open(&sealed).is_err());

        // Foreign opaque tokens and unknown versions fail closed as unsupported_feature.
        for foreign in [
            "",
            "gAAAAABoForeignOpaqueTokenPayload",
            "plain text summary",
            "flare-compaction-v2:abc.def",
        ] {
            let err = codec_a.open(foreign).unwrap_err();
            assert!(
                matches!(err, crate::Error::Admission(crate::AdmissionError::Feature(_))),
                "expected unsupported_feature for {foreign:?}, got {err:?}"
            );
        }

        // Tampered payload, tampered signature, malformed framing, and empty summary fail closed.
        let (payload_b64, tag_b64) = sealed
            .strip_prefix(COMPACTION_ENVELOPE_PREFIX)
            .unwrap()
            .split_once('.')
            .unwrap();
        let mut flipped_payload = payload_b64.as_bytes().to_vec();
        flipped_payload[0] = if flipped_payload[0] == b'A' { b'B' } else { b'A' };
        let mut flipped_tag = tag_b64.as_bytes().to_vec();
        flipped_tag[0] = if flipped_tag[0] == b'A' { b'B' } else { b'A' };
        for bad in [
            format!("{COMPACTION_ENVELOPE_PREFIX}{}", String::from_utf8(flipped_payload).unwrap() + "." + tag_b64),
            format!("{COMPACTION_ENVELOPE_PREFIX}{payload_b64}.{}", String::from_utf8(flipped_tag).unwrap()),
            format!("{COMPACTION_ENVELOPE_PREFIX}{payload_b64}"),
            format!("{COMPACTION_ENVELOPE_PREFIX}.{tag_b64}"),
            format!("{COMPACTION_ENVELOPE_PREFIX}{payload_b64}.{tag_b64}.extra"),
            format!("{COMPACTION_ENVELOPE_PREFIX}***invalid***! .{tag_b64}"),
            codec_a.seal("   "),
        ] {
            assert!(codec_a.open(&bad).is_err(), "expected failure for {bad:?}");
        }
    }

    #[test]
    fn cached_response_byte_estimate_includes_discovered_tools() {
        let tool = inference::Tool {
            name: "discovered".into(),
            namespace: Some("db".into()),
            namespace_description: Some("Database helpers".into()),
            description: "Look up rows".into(),
            parameters: json!({"type":"object","properties":{"q":{"type":"string"}}}),
            raw_parameters: Some(r#"{"type":"object"}"#.into()),
            declared_parameters: true,
            strict: true,
            custom: true,
            defer_loading: false,
            grammar: Some(inference::ToolGrammar {
                syntax: "regex".into(),
                source: "[a-z]+".into(),
            }),
        };
        let message = inference::Message {
            role: inference::Role::System,
            parts: vec![inference::Part::ToolReference(tool.native_name())],
            phase: None,
        };
        assert!(estimate_tool_bytes(&tool) > 0);

        let cached_with = CachedResponse::new(
            "resp_1".into(),
            vec![message.clone()],
            vec![tool.clone()],
            None,
            None,
        );
        let cached_without =
            CachedResponse::new("resp_1".into(), vec![message], Vec::new(), None, None);
        assert_eq!(
            cached_with.estimated_bytes - cached_without.estimated_bytes,
            estimate_tool_bytes(&tool)
        );
        assert!(cached_with.estimated_bytes > cached_without.estimated_bytes);
    }
}
