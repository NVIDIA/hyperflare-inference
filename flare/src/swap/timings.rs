// SPDX-License-Identifier: Apache-2.0
//! Extraction and optional synthesis of llama.cpp-compatible per-request `timings` objects
//! (`NVIDIA/hyperflare-inference#551` / `#1002`) across buffered JSON and streaming SSE responses.

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::time::Duration;

/// Per-request prompt and generation timing payload emitted on terminal Helios responses.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct ResponseTimings {
    #[serde(default)]
    pub cache_n: u64,
    #[serde(default)]
    pub prompt_n: u64,
    #[serde(default)]
    pub prompt_ms: f64,
    #[serde(default)]
    pub prompt_per_token_ms: f64,
    #[serde(default)]
    pub prompt_per_second: f64,
    #[serde(default)]
    pub predicted_n: u64,
    #[serde(default)]
    pub predicted_ms: f64,
    #[serde(default)]
    pub predicted_per_token_ms: f64,
    #[serde(default)]
    pub predicted_per_second: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub draft_n: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub draft_n_accepted: Option<u64>,
}

/// Extract a top-level `timings` object from a parsed JSON response or SSE event payload.
pub fn extract_timings_value(value: &Value) -> Option<ResponseTimings> {
    let timings_obj = value.get("timings")?;
    if !timings_obj.is_object() {
        return None;
    }
    serde_json::from_value(timings_obj.clone()).ok()
}

/// Extract `timings` from raw JSON response bytes.
pub fn extract_timings_from_json_bytes(bytes: &[u8]) -> Option<ResponseTimings> {
    let value: Value = serde_json::from_slice(bytes).ok()?;
    extract_timings_value(&value)
}

/// Synthesize a llama.cpp-compatible `timings` JSON object from a response's `usage` block and
/// proxy-observed timestamps when `synthesize_missing_timings` is explicitly enabled for an
/// external backend that omits `timings`.
pub fn maybe_inject_synthesized_timings(
    body: &[u8],
    forward_to_first_byte: Duration,
    first_to_last_byte: Duration,
) -> Option<(Vec<u8>, ResponseTimings)> {
    let mut root: Value = serde_json::from_slice(body).ok()?;
    if root.get("timings").is_some() {
        let existing = extract_timings_value(&root)?;
        return Some((body.to_vec(), existing));
    }
    let usage = root.get("usage")?;
    let (total_prompt, cache_n, predicted_n) = extract_usage_counts(usage)?;
    let prompt_n = total_prompt.saturating_sub(cache_n);
    let intervals = predicted_n.saturating_sub(1);
    let prompt_ms = forward_to_first_byte.as_secs_f64() * 1000.0;
    let predicted_ms = first_to_last_byte.as_secs_f64() * 1000.0;
    let timings = ResponseTimings {
        cache_n,
        prompt_n,
        prompt_ms,
        prompt_per_token_ms: finite_ratio(prompt_ms, prompt_n as f64),
        prompt_per_second: finite_ratio(prompt_n as f64 * 1000.0, prompt_ms),
        predicted_n,
        predicted_ms,
        predicted_per_token_ms: finite_ratio(predicted_ms, intervals as f64),
        predicted_per_second: finite_ratio(intervals as f64 * 1000.0, predicted_ms),
        draft_n: None,
        draft_n_accepted: None,
    };
    root["timings"] = json!(timings);
    let encoded = serde_json::to_vec(&root).ok()?;
    Some((encoded, timings))
}

fn extract_usage_counts(usage: &Value) -> Option<(u64, u64, u64)> {
    if let Some(prompt_tokens) = usage.get("prompt_tokens").and_then(Value::as_u64) {
        let cached = usage
            .get("prompt_tokens_details")
            .and_then(|d| d.get("cached_tokens"))
            .and_then(Value::as_u64)
            .unwrap_or(0);
        let completion = usage
            .get("completion_tokens")
            .and_then(Value::as_u64)
            .unwrap_or(0);
        return Some((prompt_tokens, cached, completion));
    }
    if let Some(input_tokens) = usage.get("input_tokens").and_then(Value::as_u64) {
        // Responses reports total input_tokens + input_tokens_details.cached_tokens;
        // Anthropic Messages splits uncached input_tokens + cache_read_input_tokens.
        if let Some(cache_read) = usage.get("cache_read_input_tokens").and_then(Value::as_u64) {
            let output = usage
                .get("output_tokens")
                .and_then(Value::as_u64)
                .unwrap_or(0);
            return Some((input_tokens.saturating_add(cache_read), cache_read, output));
        }
        let cached = usage
            .get("input_tokens_details")
            .and_then(|d| d.get("cached_tokens"))
            .and_then(Value::as_u64)
            .unwrap_or(0);
        let output = usage
            .get("output_tokens")
            .and_then(Value::as_u64)
            .unwrap_or(0);
        return Some((input_tokens, cached, output));
    }
    None
}

fn finite_ratio(numerator: f64, denominator: f64) -> f64 {
    if denominator <= 0.0 || !numerator.is_finite() || !denominator.is_finite() {
        return 0.0;
    }
    let ratio = numerator / denominator;
    if ratio.is_finite() { ratio } else { 0.0 }
}

/// Bounded incremental scanner for `text/event-stream` responses that extracts terminal `timings`
/// and detects the first non-empty answer/reasoning/tool delta across arbitrary chunk boundaries
/// without delaying or buffering the forwarded SSE stream.
#[derive(Debug, Default)]
pub struct SseTimingsScanner {
    line_buf: Vec<u8>,
    line_overflowed: bool,
    saw_first_piece: bool,
    timings: Option<ResponseTimings>,
}

const MAX_SSE_SCAN_LINE_BYTES: usize = 256 * 1024;

impl SseTimingsScanner {
    pub fn new() -> Self {
        Self::default()
    }

    /// Feed a streamed response chunk; returns `true` on the chunk that first delivers non-empty
    /// output content, reasoning, or tool call fields.
    pub fn push_chunk(&mut self, chunk: &[u8]) -> bool {
        let mut first_piece_now = false;
        for &byte in chunk {
            if byte == b'\n' {
                if !self.line_overflowed {
                    if self.line_buf.last() == Some(&b'\r') {
                        self.line_buf.pop();
                    }
                    if Self::inspect_line(&self.line_buf, self.saw_first_piece, &mut self.timings)
                        && !self.saw_first_piece
                    {
                        self.saw_first_piece = true;
                        first_piece_now = true;
                    }
                }
                self.line_buf.clear();
                self.line_overflowed = false;
            } else if !self.line_overflowed {
                if self.line_buf.len() < MAX_SSE_SCAN_LINE_BYTES {
                    self.line_buf.push(byte);
                } else {
                    self.line_buf.clear();
                    self.line_overflowed = true;
                }
            }
        }
        first_piece_now
    }

    /// Flush any trailing unterminated SSE line on stream EOF and return extracted `timings`.
    pub fn finish(mut self) -> Option<ResponseTimings> {
        if !self.line_overflowed && !self.line_buf.is_empty() {
            if self.line_buf.last() == Some(&b'\r') {
                self.line_buf.pop();
            }
            let _ = Self::inspect_line(&self.line_buf, self.saw_first_piece, &mut self.timings);
        }
        self.timings
    }

    pub fn timings(&self) -> Option<ResponseTimings> {
        self.timings
    }

    pub fn saw_first_piece(&self) -> bool {
        self.saw_first_piece
    }

    fn inspect_line(
        line: &[u8],
        saw_first_piece: bool,
        timings: &mut Option<ResponseTimings>,
    ) -> bool {
        let Some(rest) = line.strip_prefix(b"data:") else {
            return false;
        };
        let payload = trim_ascii(rest);
        if payload.is_empty() || payload == b"[DONE]" {
            return false;
        }
        let mut has_piece = false;
        if !saw_first_piece && payload.starts_with(b"{") {
            if let Ok(val) = serde_json::from_slice::<Value>(payload) {
                has_piece = json_carries_first_piece(&val);
                if let Some(t) = extract_timings_value(&val) {
                    *timings = Some(t);
                }
                return has_piece;
            }
        }
        if memchr_timings_key(payload)
            && let Ok(val) = serde_json::from_slice::<Value>(payload)
            && let Some(t) = extract_timings_value(&val)
        {
            *timings = Some(t);
        }
        has_piece
    }
}

/// Report whether an HTTP chunk consists solely of SSE comment lines (`: ...`) and blank lines,
/// allowing pre-first-token keepalive comments to remain preemptible before committing headers.
pub fn is_sse_comments_only(chunk: &[u8]) -> bool {
    if chunk.is_empty() {
        return true;
    }
    let mut saw_comment = false;
    for raw_line in chunk.split(|&b| b == b'\n') {
        let line = raw_line.strip_suffix(b"\r").unwrap_or(raw_line);
        if line.is_empty() {
            continue;
        }
        if line[0] != b':' {
            return false;
        }
        saw_comment = true;
    }
    saw_comment
}

fn trim_ascii(mut bytes: &[u8]) -> &[u8] {
    while let Some((&first, rest)) = bytes.split_first() {
        if first.is_ascii_whitespace() {
            bytes = rest;
        } else {
            break;
        }
    }
    while let Some((&last, rest)) = bytes.split_last() {
        if last.is_ascii_whitespace() {
            bytes = rest;
        } else {
            break;
        }
    }
    bytes
}

fn memchr_timings_key(payload: &[u8]) -> bool {
    payload
        .windows(b"\"timings\"".len())
        .any(|w| w == b"\"timings\"")
}

fn json_carries_first_piece(value: &Value) -> bool {
    // OpenAI Chat / Completions: `choices[0].delta.{content,reasoning_content,reasoning,tool_calls}`
    // or `choices[0].text` (skipping the initial role-only `{"role":"assistant","content":""}` frame).
    if let Some(choices) = value.get("choices").and_then(Value::as_array) {
        for choice in choices {
            if choice
                .get("text")
                .and_then(Value::as_str)
                .is_some_and(|s| !s.is_empty())
            {
                return true;
            }
            if let Some(delta) = choice.get("delta") {
                for key in ["content", "reasoning_content", "reasoning"] {
                    if delta
                        .get(key)
                        .and_then(Value::as_str)
                        .is_some_and(|s| !s.is_empty())
                    {
                        return true;
                    }
                }
                if delta
                    .get("tool_calls")
                    .and_then(Value::as_array)
                    .is_some_and(|arr| !arr.is_empty())
                {
                    return true;
                }
            }
        }
    }
    // Anthropic Messages (`content_block_delta`) and OpenAI Responses (`response.*.delta`).
    if let Some(delta) = value.get("delta") {
        if delta.as_str().is_some_and(|s| !s.is_empty()) {
            return true;
        }
        for key in ["text", "thinking", "partial_json"] {
            if delta
                .get(key)
                .and_then(Value::as_str)
                .is_some_and(|s| !s.is_empty())
            {
                return true;
            }
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extracts_helios_timings_from_json_and_split_sse_frames() {
        let body = br#"{
            "id": "chatcmpl-1",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 120, "completion_tokens": 21, "total_tokens": 141, "prompt_tokens_details": {"cached_tokens": 100}},
            "timings": {
                "cache_n": 100,
                "prompt_n": 20,
                "prompt_ms": 10.0,
                "prompt_per_token_ms": 0.5,
                "prompt_per_second": 2000.0,
                "predicted_n": 21,
                "predicted_ms": 200.0,
                "predicted_per_token_ms": 10.0,
                "predicted_per_second": 100.0,
                "draft_n": 18,
                "draft_n_accepted": 15
            }
        }"#;
        let parsed = extract_timings_from_json_bytes(body).unwrap();
        assert_eq!(parsed.cache_n, 100);
        assert_eq!(parsed.prompt_n, 20);
        assert_eq!(parsed.prompt_per_second, 2000.0);
        assert_eq!(parsed.predicted_n, 21);
        assert_eq!(parsed.predicted_per_second, 100.0);
        assert_eq!(parsed.draft_n, Some(18));
        assert_eq!(parsed.draft_n_accepted, Some(15));

        let sse = concat!(
            ": keep-alive\n\n",
            "data: {\"id\":\"1\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"\"},\"finish_reason\":null}]}\n\n",
            "data: {\"id\":\"1\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"Hello\"},\"finish_reason\":null}]}\n\n",
            "data: {\"id\":\"1\",\"choices\":[],\"usage\":{\"prompt_tokens\":10,\"completion_tokens\":5},\"timings\":{\"cache_n\":4,\"prompt_n\":6,\"prompt_ms\":12.0,\"prompt_per_token_ms\":2.0,\"prompt_per_second\":500.0,\"predicted_n\":5,\"predicted_ms\":40.0,\"predicted_per_token_ms\":10.0,\"predicted_per_second\":100.0}}\n\n",
            "data: [DONE]\n\n"
        );
        let mut scanner = SseTimingsScanner::new();
        let bytes = sse.as_bytes();
        // Feed 7 bytes at a time to exercise split-line framing.
        let mut first_piece_hits = 0;
        for part in bytes.chunks(7) {
            if scanner.push_chunk(part) {
                first_piece_hits += 1;
            }
        }
        assert_eq!(first_piece_hits, 1);
        let t = scanner.finish().unwrap();
        assert_eq!(t.cache_n, 4);
        assert_eq!(t.prompt_n, 6);
        assert_eq!(t.predicted_n, 5);
        assert_eq!(t.predicted_per_second, 100.0);
    }

    #[test]
    fn sse_comments_only_recognizes_keepalives_and_rejects_data() {
        assert!(is_sse_comments_only(b": keep-alive\n\n: ping\r\n"));
        assert!(!is_sse_comments_only(b": keep-alive\ndata: {}\n"));
        assert!(!is_sse_comments_only(b"{\"ok\":true}"));
    }

    #[test]
    fn synthesizes_timings_from_usage_only_when_absent() {
        let raw = br#"{"id":"1","usage":{"prompt_tokens":50,"completion_tokens":11,"prompt_tokens_details":{"cached_tokens":30}}}"#;
        let (out, t) = maybe_inject_synthesized_timings(
            raw,
            Duration::from_millis(20),
            Duration::from_millis(100),
        )
        .unwrap();
        assert_eq!(t.cache_n, 30);
        assert_eq!(t.prompt_n, 20);
        assert_eq!(t.prompt_per_second, 1000.0);
        assert_eq!(t.predicted_n, 11);
        assert_eq!(t.predicted_per_second, 100.0);
        assert!(extract_timings_from_json_bytes(&out).is_some());
    }
}
