/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! W3C Trace Context Level 1 extraction and identifier generation.

use super::proto;
use std::{
    collections::hash_map::RandomState,
    hash::{BuildHasher, Hasher},
    sync::atomic::{AtomicU64, Ordering},
    time::{SystemTime, UNIX_EPOCH},
};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IncomingTraceContext {
    pub trace_id: [u8; 16],
    pub parent_span_id: [u8; 8],
    pub trace_state: Option<String>,
    pub trace_flags: u8,
}

fn trim_ascii_whitespace(value: &str) -> &str {
    value.trim_matches(|character: char| character.is_ascii_whitespace())
}

fn lowercase_hex(value: &str) -> bool {
    value
        .bytes()
        .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
}

fn decode_hex(value: &str) -> Option<Vec<u8>> {
    if !lowercase_hex(value) || value.len() % 2 != 0 {
        return None;
    }
    let mut decoded = Vec::with_capacity(value.len() / 2);
    for pair in value.as_bytes().chunks_exact(2) {
        let high = (pair[0] as char).to_digit(16)?;
        let low = (pair[1] as char).to_digit(16)?;
        decoded.push((high * 16 + low) as u8);
    }
    Some(decoded)
}

pub fn extract_from_headers(headers: &axum::http::HeaderMap) -> Option<IncomingTraceContext> {
    let mut traceparents = headers.get_all("traceparent").iter();
    let raw = traceparents.next()?.to_str().ok()?;
    if traceparents.next().is_some() {
        return None;
    }
    let raw = trim_ascii_whitespace(raw);
    if raw.len() < 55 {
        return None;
    }
    let bytes = raw.as_bytes();
    if bytes[2] != b'-' || bytes[35] != b'-' || bytes[52] != b'-' {
        return None;
    }
    let version = &raw[0..2];
    let trace_id_hex = &raw[3..35];
    let parent_span_id_hex = &raw[36..52];
    let flags_hex = &raw[53..55];
    if version == "ff"
        || !lowercase_hex(version)
        || !lowercase_hex(trace_id_hex)
        || !lowercase_hex(parent_span_id_hex)
        || !lowercase_hex(flags_hex)
    {
        return None;
    }
    let trace_flags = u8::from_str_radix(flags_hex, 16).ok()?;
    if version == "00" {
        if raw.len() != 55 {
            return None;
        }
    } else if raw.len() > 55 && (raw.len() == 56 || bytes[55] != b'-') {
        return None;
    }
    let trace_id_bytes = decode_hex(trace_id_hex)?;
    let parent_bytes = decode_hex(parent_span_id_hex)?;
    let trace_id: [u8; 16] = trace_id_bytes.as_slice().try_into().ok()?;
    let parent_span_id: [u8; 8] = parent_bytes.as_slice().try_into().ok()?;
    if trace_id.iter().all(|byte| *byte == 0)
        || parent_span_id.iter().all(|byte| *byte == 0)
    {
        return None;
    }
    let mut trace_state_parts = Vec::new();
    for value in headers.get_all("tracestate") {
        if let Ok(value) = value.to_str() {
            let trimmed = trim_ascii_whitespace(value);
            if !trimmed.is_empty() {
                trace_state_parts.push(trimmed);
            }
        }
    }
    let trace_state = if trace_state_parts.is_empty() {
        None
    } else {
        let joined = trace_state_parts.join(",");
        if joined.len() > 512
            || !joined
                .bytes()
                .all(|byte| byte == b' ' || (0x21..=0x7e).contains(&byte))
        {
            None
        } else {
            Some(joined)
        }
    };
    Some(IncomingTraceContext {
        trace_id,
        parent_span_id,
        trace_state,
        trace_flags,
    })
}

static ID_COUNTER: AtomicU64 = AtomicU64::new(1);

fn fresh_id<const N: usize>() -> [u8; N] {
    let sequence = ID_COUNTER.fetch_add(1, Ordering::Relaxed);
    let wall_ns = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_nanos() as u64)
        .unwrap_or(0);
    let monotonic_ns = crate::server::observation::monotonic_ns();
    let hasher_state = RandomState::new();
    let mut output = [0u8; N];
    let mut offset = 0;
    let mut chunk = 0u64;
    while offset < N {
        let mut hasher = hasher_state.build_hasher();
        hasher.write_u64(wall_ns);
        hasher.write_u64(monotonic_ns);
        hasher.write_u64(sequence);
        hasher.write_u64(chunk);
        let word = hasher.finish().to_le_bytes();
        let take = (N - offset).min(word.len());
        output[offset..offset + take].copy_from_slice(&word[..take]);
        offset += take;
        chunk += 1;
    }
    if output.iter().all(|byte| *byte == 0) {
        output[N - 1] = 1;
    }
    output
}

pub fn resolve_trace_ids(
    incoming: Option<&IncomingTraceContext>,
) -> ([u8; 16], [u8; 8], Option<[u8; 8]>, String) {
    let span_id = fresh_id::<8>();
    match incoming {
        Some(context) => (
            context.trace_id,
            span_id,
            Some(context.parent_span_id),
            context.trace_state.clone().unwrap_or_default(),
        ),
        None => (fresh_id::<16>(), span_id, None, String::new()),
    }
}

pub(crate) fn span_flags(incoming: Option<&IncomingTraceContext>) -> u32 {
    match incoming {
        Some(context) => {
            proto::SPAN_FLAGS_CONTEXT_HAS_IS_REMOTE_MASK
                | proto::SPAN_FLAGS_CONTEXT_IS_REMOTE_MASK
                | u32::from(context.trace_flags)
                | proto::SPAN_FLAGS_SAMPLED
        }
        None => proto::SPAN_FLAGS_CONTEXT_HAS_IS_REMOTE_MASK | proto::SPAN_FLAGS_SAMPLED,
    }
}
