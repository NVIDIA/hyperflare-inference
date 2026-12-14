/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Reusable output syntax and transport-neutral incremental events.

#[cfg(feature = "server")]
mod argument_tags;
#[cfg(feature = "server")]
pub mod chatml;
#[cfg(feature = "server")]
mod gemma_call;
#[cfg(feature = "server")]
mod minimax_xml;
#[cfg(feature = "server")]
mod pipeline;
#[cfg(feature = "server")]
mod recipient;
pub mod tagged;
#[cfg(feature = "server")]
mod tagged_json;
#[cfg(feature = "server")]
pub(crate) mod tml;
#[cfg(feature = "server")]
mod xtml;
#[cfg(feature = "server")]
pub use pipeline::{OutputConfig, OutputPipeline};

use crate::Result;

/// Presented token IDs and stable decoded deltas are independent ordered
/// inputs. A token may produce no text or complete UTF-8 bytes emitted by
/// preceding tokens. Runtime stop filtering precedes this interface; raw
/// generation observations retain IDs suppressed by that filtering.
#[derive(Clone, Copy, Debug)]
pub enum Input<'a> {
    Token(u32),
    Text(&'a str),
}

/// Ordered presentation input after worker-owned string-stop filtering.
/// Token IDs accompany only fully visible spans; clipped spans carry text.
#[derive(Clone, Debug, PartialEq)]
pub enum Piece {
    #[cfg(feature = "server")]
    Logprob(crate::server::token_spans::ReturnedLogprob),
    Token(u32),
    Text(String),
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Termination {
    Eos,
    OutputLimit,
    UserStop,
    ProtocolStop,
    Cancelled,
    ExecutionError,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Event {
    #[cfg(feature = "server")]
    TokenLogprobs(Vec<crate::server::token_spans::ReturnedLogprob>),
    #[cfg(feature = "server")]
    ContentLogprobs(Vec<crate::server::token_spans::ReturnedLogprob>),
    Content(String),
    Reasoning(String),
    ToolBegin {
        index: usize,
        name: String,
        id: Option<String>,
    },
    ToolArguments {
        index: usize,
        text: String,
    },
    ToolEnd {
        index: usize,
    },
}

/// An active protocol frame may end within a decoded span. Its composer owns
/// the remainder and decides which parser receives it.
#[derive(Default)]
pub struct Progress {
    pub events: Vec<Event>,
    pub remainder: Option<String>,
}

pub trait ReasoningParser {
    fn push(&mut self, input: Input<'_>) -> Result<Progress>;
    fn finish(&mut self, cause: Termination) -> Result<Vec<Event>>;
}

pub trait ToolCallParser {
    fn push(&mut self, input: Input<'_>) -> Result<Progress>;
    fn finish(&mut self, cause: Termination) -> Result<Vec<Event>>;
}

/// Concrete associated types keep model selection outside the token loop.
pub trait ModelOutput {
    /// One span per Content event from the latest push/finish, in event order.
    /// Ranges use absolute byte offsets in concatenated Input::Text strings;
    /// token inputs add no bytes. None marks synthetic content without source bytes.
    fn content_spans(&self) -> Vec<Option<std::ops::Range<usize>>>;
    /// Monotonic byte watermark in the same coordinates: future content cannot
    /// refer to earlier bytes. Attribution entries starting below this watermark
    /// may be discarded after processing the latest events and their spans.
    fn consumed_bytes(&self) -> usize;
    type Config;
    fn new(config: Self::Config) -> Self;
    #[cfg(feature = "server")]
    fn grammar_envelope(_: &Self::Config) -> Option<crate::grammar::OutputEnvelope> {
        None
    }
    fn push(&mut self, input: Input<'_>) -> Result<Vec<Event>>;
    fn finish(&mut self, cause: Termination) -> Result<Vec<Event>>;
}

#[cfg(feature = "server")]
pub(crate) mod dsml;

/// Zero-`unsafe` 8-byte SWAR scanner for a single byte.
#[cfg(feature = "server")]
#[inline]
pub(super) fn find_byte(bytes: &[u8], needle: u8) -> Option<usize> {
    let mask = u64::from_le_bytes([needle; 8]);
    let mut i = 0usize;
    while i + 8 <= bytes.len() {
        let word = u64::from_le_bytes([
            bytes[i],
            bytes[i + 1],
            bytes[i + 2],
            bytes[i + 3],
            bytes[i + 4],
            bytes[i + 5],
            bytes[i + 6],
            bytes[i + 7],
        ]);
        let x = word ^ mask;
        let has_zero = x.wrapping_sub(0x0101_0101_0101_0101) & !x & 0x8080_8080_8080_8080;
        if has_zero != 0 {
            return Some(i + (has_zero.trailing_zeros() >> 3) as usize);
        }
        i += 8;
    }
    while i < bytes.len() {
        if bytes[i] == needle {
            return Some(i);
        }
        i += 1;
    }
    None
}

#[cfg(feature = "server")]
pub(super) use crate::frontend::tml::{find_json_escape_byte, push_json_quoted};

/// Emit `text` as a JSON-quoted UTF-8 byte string directly into `out`.
#[cfg(feature = "server")]
#[inline]
pub(super) fn push_json_quoted_bytes(out: &mut Vec<u8>, text: &str) {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    out.reserve(text.len() + 2 + (text.len() >> 5));
    out.push(b'"');
    let bytes = text.as_bytes();
    let mut start = 0usize;
    while let Some(rel) = find_json_escape_byte(&bytes[start..]) {
        let idx = start + rel;
        if idx > start {
            out.extend_from_slice(&bytes[start..idx]);
        }
        match bytes[idx] {
            b'"' => out.extend_from_slice(b"\\\""),
            b'\\' => out.extend_from_slice(b"\\\\"),
            0x08 => out.extend_from_slice(b"\\b"),
            0x0c => out.extend_from_slice(b"\\f"),
            b'\n' => out.extend_from_slice(b"\\n"),
            b'\r' => out.extend_from_slice(b"\\r"),
            b'\t' => out.extend_from_slice(b"\\t"),
            b => {
                out.extend_from_slice(&[
                    b'\\',
                    b'u',
                    b'0',
                    b'0',
                    HEX[(b >> 4) as usize],
                    HEX[(b & 0x0f) as usize],
                ]);
            }
        }
        start = idx + 1;
    }
    if start < bytes.len() {
        out.extend_from_slice(&bytes[start..]);
    }
    out.push(b'"');
}

/// ASCII-fast equivalent of `str::trim_start`, preserving full `char::is_whitespace` parity
/// (including ASCII `0x0b` VT and `0x0c` FF) by falling back to `str::trim_start` on non-ASCII.
#[cfg(feature = "server")]
#[inline]
pub(super) fn trim_start_fast(s: &str) -> &str {
    let b = s.as_bytes();
    let mut i = 0usize;
    while i < b.len() {
        match b[i] {
            b' ' | b'\t' | b'\n' | b'\r' | 0x0b | 0x0c => i += 1,
            c if c < 0x80 => return &s[i..],
            _ => return s[i..].trim_start(),
        }
    }
    ""
}

/// ASCII-fast equivalent of `str::trim`, preserving full `char::is_whitespace` parity.
#[cfg(feature = "server")]
#[inline]
pub(super) fn trim_fast(s: &str) -> &str {
    let s = trim_start_fast(s);
    let b = s.as_bytes();
    let mut end = b.len();
    while end > 0 {
        match b[end - 1] {
            b' ' | b'\t' | b'\n' | b'\r' | 0x0b | 0x0c => end -= 1,
            c if c < 0x80 => return &s[..end],
            _ => return s[..end].trim_end(),
        }
    }
    ""
}

/// Returns `true` iff `raw` is a canonical JSON integer literal fitting within 19 bytes
/// (matching `serde_json` formatting without re-parsing).
#[cfg(feature = "server")]
#[inline]
pub(super) fn is_canonical_json_int(raw: &str) -> bool {
    let b = raw.as_bytes();
    if b.is_empty() || b.len() > 19 {
        return false;
    }
    if b == b"0" {
        return true;
    }
    let digits = if b[0] == b'-' { &b[1..] } else { b };
    !digits.is_empty()
        && matches!(digits[0], b'1'..=b'9')
        && digits[1..].iter().all(u8::is_ascii_digit)
}

/// Serialize `value` in compact JSON into `out` via reusable `scratch`, validating UTF-8 only over
/// the newly serialized value bytes (`Θ(|value|)`) instead of re-validating all prior bytes in `out`.
#[cfg(feature = "server")]
#[inline]
pub(super) fn push_json_value_compact(
    out: &mut String,
    scratch: &mut Vec<u8>,
    value: &serde_json::Value,
) -> serde_json::Result<()> {
    scratch.clear();
    serde_json::to_writer(&mut *scratch, value)?;
    out.push_str(std::str::from_utf8(scratch).expect("serde_json writes valid UTF-8"));
    Ok(())
}
