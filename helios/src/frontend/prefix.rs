/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Reusable rendered-prompt prefix handles for incremental multi-turn tokenization.

use serde_json::Value as Json;
use std::ops::Range;

/// Cached decoded audio payload, token span, source-URL SHA-256 digest, and derived
/// speech prefix-cache salt retained across chained turns after chat audio soft-token splicing.
#[cfg(feature = "server")]
#[derive(Clone, Debug)]
pub(crate) struct CachedChatAudio {
    pub source_url_sha256: [u8; 32],
    /// Post-audio-splice, pre-image-expansion audio soft-token span in `token_ids`.
    pub token_span: Range<usize>,
    pub audio: std::sync::Arc<crate::model::PreparedAudioInput>,
    pub raw_cache_salt: Option<String>,
    pub derived_cache_salt: String,
}

#[cfg(feature = "server")]
impl CachedChatAudio {
    pub fn estimated_bytes(&self) -> usize {
        std::mem::size_of::<Self>()
            + self.raw_cache_salt.as_ref().map_or(0, String::len)
            + self.derived_cache_salt.len()
            + std::mem::size_of::<crate::model::PreparedAudioInput>()
            + self.audio.planar.len() * std::mem::size_of::<f32>()
    }
}

/// Cached rendered prompt prefix enabling delta-only tokenization on chained turns.
#[derive(Clone, Debug)]
pub struct RenderedPrefix {
    pub(super) kind: PrefixKind,
}

#[derive(Clone, Debug)]
pub(super) struct TextCut {
    pub byte_end: usize,
    pub token_end: usize,
    pub last_token_id: u32,
    pub last_token_span: (usize, usize),
    pub after_closing_token: bool,
}

#[derive(Clone, Debug)]
pub(super) enum PrefixKind {
    JinjaText {
        text: String,
        token_ids: Vec<u32>,
        ordinary: Vec<Range<usize>>,
        cuts: Vec<TextCut>,
        /// Sorted `(byte_pos, Option<token_end>)` for every template mark in `text`.
        mark_ends: Vec<(usize, Option<usize>)>,
        has_images: bool,
        #[cfg(feature = "server")]
        prior_audio: Option<std::sync::Arc<CachedChatAudio>>,
    },
    JinjaSegments {
        text: String,
        token_ids: Vec<u32>,
        /// Per-segment `(byte_end, token_end, allow_special)`.
        segments: Vec<(usize, usize, bool)>,
        mark_ends: Vec<(usize, Option<usize>)>,
    },
    Deepseek {
        text: String,
        token_ids: Vec<u32>,
        /// Per-special-token `(byte_start, byte_end, token_end_after_special, is_image)`.
        special_cuts: Vec<(usize, usize, usize, bool)>,
        mark_ends: Vec<(usize, Option<usize>)>,
    },
    Tml {
        preamble_key: String,
        messages: Vec<Json>,
        /// Cumulative `(text_byte_end, token_end, image_count, boundary_count)` after each message.
        message_ends: Vec<(usize, usize, usize, usize)>,
        /// `(message_index, call_id, tool_name)` bindings accumulated while rendering.
        call_bindings: Vec<(usize, String, String)>,
        text: String,
        token_ids: Vec<u32>,
        boundaries: Vec<usize>,
        image_sources: Vec<String>,
        first_turn: usize,
    },
}

impl RenderedPrefix {
    /// Approximate heap bytes retained by this prefix handle.
    pub fn estimated_bytes(&self) -> usize {
        let base = std::mem::size_of::<Self>();
        match &self.kind {
            PrefixKind::JinjaText {
                text,
                token_ids,
                ordinary,
                cuts,
                mark_ends,
                #[cfg(feature = "server")]
                prior_audio,
                ..
            } => {
                #[cfg(feature = "server")]
                let audio_bytes = prior_audio
                    .as_ref()
                    .map_or(0, |audio| audio.estimated_bytes());
                #[cfg(not(feature = "server"))]
                let audio_bytes = 0usize;
                base + text.len()
                    + token_ids.len() * std::mem::size_of::<u32>()
                    + ordinary.len() * std::mem::size_of::<Range<usize>>()
                    + cuts.len() * std::mem::size_of::<TextCut>()
                    + mark_ends.len() * std::mem::size_of::<(usize, Option<usize>)>()
                    + audio_bytes
            }
            PrefixKind::JinjaSegments {
                text,
                token_ids,
                segments,
                mark_ends,
            } => {
                base + text.len()
                    + token_ids.len() * std::mem::size_of::<u32>()
                    + segments.len() * std::mem::size_of::<(usize, usize, bool)>()
                    + mark_ends.len() * std::mem::size_of::<(usize, Option<usize>)>()
            }
            PrefixKind::Deepseek {
                text,
                token_ids,
                special_cuts,
                mark_ends,
            } => {
                base + text.len()
                    + token_ids.len() * std::mem::size_of::<u32>()
                    + special_cuts.len() * std::mem::size_of::<(usize, usize, usize, bool)>()
                    + mark_ends.len() * std::mem::size_of::<(usize, Option<usize>)>()
            }
            PrefixKind::Tml {
                preamble_key,
                messages,
                message_ends,
                call_bindings,
                text,
                token_ids,
                boundaries,
                image_sources,
                ..
            } => {
                let messages_bytes: usize = messages.iter().map(estimate_json_bytes).sum();
                let bindings_bytes: usize = call_bindings
                    .iter()
                    .map(|(_, id, name)| {
                        std::mem::size_of::<(usize, String, String)>() + id.len() + name.len()
                    })
                    .sum();
                let image_bytes: usize = image_sources
                    .iter()
                    .map(|s| std::mem::size_of::<String>() + s.len())
                    .sum();
                base + preamble_key.len()
                    + messages_bytes
                    + message_ends.len() * std::mem::size_of::<(usize, usize, usize, usize)>()
                    + bindings_bytes
                    + text.len()
                    + token_ids.len() * std::mem::size_of::<u32>()
                    + boundaries.len() * std::mem::size_of::<usize>()
                    + image_bytes
            }
        }
    }

    /// Returns the exclusive token end of the final rendered message prior to any
    /// image-placeholder expansion, when that boundary aligns to a token end.
    pub(crate) fn last_message_token_end(&self) -> Option<usize> {
        match &self.kind {
            PrefixKind::JinjaText { mark_ends, .. }
            | PrefixKind::JinjaSegments { mark_ends, .. }
            | PrefixKind::Deepseek { mark_ends, .. } => mark_ends.last().and_then(|&(_, tok)| tok),
            PrefixKind::Tml { message_ends, .. } => message_ends.last().map(|&(_, tok, _, _)| tok),
        }
    }

    #[cfg(feature = "server")]
    pub(crate) fn prior_chat_audio(&self) -> Option<&std::sync::Arc<CachedChatAudio>> {
        match &self.kind {
            PrefixKind::JinjaText { prior_audio, .. } => prior_audio.as_ref(),
            _ => None,
        }
    }

    #[cfg(feature = "server")]
    pub(crate) fn set_prior_chat_audio(&mut self, audio: std::sync::Arc<CachedChatAudio>) {
        if let PrefixKind::JinjaText { prior_audio, .. } = &mut self.kind {
            *prior_audio = Some(audio);
        }
    }

    #[cfg(all(test, feature = "server"))]
    pub(crate) fn token_ids(&self) -> &[u32] {
        match &self.kind {
            PrefixKind::JinjaText { token_ids, .. }
            | PrefixKind::JinjaSegments { token_ids, .. }
            | PrefixKind::Deepseek { token_ids, .. }
            | PrefixKind::Tml { token_ids, .. } => token_ids,
        }
    }

    /// Updates this rendered prefix in place after `Frontend::splice_chat_audio` replaces
    /// the placeholder byte span `byte_start..byte_end` (`token_at..token_at + placeholder_tokens`)
    /// with `expanded_tokens` post-splice tokens, recording `audio` for incremental multi-turn reuse.
    #[cfg(feature = "server")]
    pub(crate) fn apply_chat_audio_splice(
        &mut self,
        splice: super::ChatAudioSplice,
        post_splice_tokens: &[u32],
        audio: std::sync::Arc<CachedChatAudio>,
    ) {
        let PrefixKind::JinjaText {
            token_ids,
            cuts,
            mark_ends,
            prior_audio,
            ..
        } = &mut self.kind
        else {
            return;
        };
        let at = splice.token_at;
        let plen = splice.placeholder_tokens;
        let elen = splice.expanded_tokens;
        let b_start = splice.byte_start;
        let b_end = splice.byte_end;

        token_ids.clear();
        token_ids.extend_from_slice(post_splice_tokens);

        cuts.retain_mut(|cut| {
            if cut.byte_end <= b_start && cut.token_end <= at {
                true
            } else if cut.byte_end >= b_end
                && cut.last_token_span.0 >= b_end
                && cut.token_end > at + plen
            {
                cut.token_end = (cut.token_end + elen) - plen;
                true
            } else {
                false
            }
        });

        for (byte, tok_opt) in mark_ends.iter_mut() {
            if let Some(tok) = *tok_opt {
                if *byte == b_start {
                    *tok_opt = Some(splice.audio_span_start);
                } else if *byte == b_end {
                    *tok_opt = Some(splice.audio_span_end);
                } else if *byte < b_start && tok <= at {
                    // Unchanged strictly before the audio placeholder.
                } else if *byte > b_end && tok >= at + plen {
                    *tok_opt = Some((tok + elen) - plen);
                } else {
                    *tok_opt = None;
                }
            }
        }

        *prior_audio = Some(audio);
    }

    /// Returns whether `next` extends this conversation with strictly more message
    /// boundaries while diverging inside this prefix's final message (between its
    /// penultimate and last message boundaries). `min_prev_boundaries` prevents
    /// two-message system-prompt-only overlaps from matching.
    pub(crate) fn trailing_message_mutated(
        &self,
        next: &Self,
        min_prev_boundaries: usize,
    ) -> bool {
        let min_prev = min_prev_boundaries.max(2);
        match (&self.kind, &next.kind) {
            (
                PrefixKind::JinjaText {
                    text: prev_text,
                    mark_ends: prev_marks,
                    ..
                },
                PrefixKind::JinjaText {
                    text: next_text,
                    mark_ends: next_marks,
                    ..
                },
            )
            | (
                PrefixKind::JinjaSegments {
                    text: prev_text,
                    mark_ends: prev_marks,
                    ..
                },
                PrefixKind::JinjaSegments {
                    text: next_text,
                    mark_ends: next_marks,
                    ..
                },
            )
            | (
                PrefixKind::Deepseek {
                    text: prev_text,
                    mark_ends: prev_marks,
                    ..
                },
                PrefixKind::Deepseek {
                    text: next_text,
                    mark_ends: next_marks,
                    ..
                },
            ) => {
                if prev_marks.len() < min_prev || next_marks.len() <= prev_marks.len() {
                    return false;
                }
                let penultimate = prev_marks[prev_marks.len() - 2].0;
                let last = prev_marks[prev_marks.len() - 1].0;
                if penultimate >= last {
                    return false;
                }
                let lcp = longest_common_prefix(next_text.as_bytes(), prev_text.as_bytes());
                lcp >= penultimate && lcp < last
            }
            (
                PrefixKind::Tml {
                    text: prev_text,
                    message_ends: prev_ends,
                    ..
                },
                PrefixKind::Tml {
                    text: next_text,
                    message_ends: next_ends,
                    ..
                },
            ) => {
                if prev_ends.len() < min_prev || next_ends.len() <= prev_ends.len() {
                    return false;
                }
                let penultimate = prev_ends[prev_ends.len() - 2].0;
                let last = prev_ends[prev_ends.len() - 1].0;
                if penultimate >= last {
                    return false;
                }
                let lcp = longest_common_prefix(next_text.as_bytes(), prev_text.as_bytes());
                lcp >= penultimate && lcp < last
            }
            _ => false,
        }
    }
}

pub(super) fn estimate_json_bytes(value: &Json) -> usize {
    match value {
        Json::Null | Json::Bool(_) => 8,
        Json::Number(_) => 16,
        Json::String(s) => std::mem::size_of::<String>() + s.len(),
        Json::Array(items) => {
            std::mem::size_of::<Vec<Json>>() + items.iter().map(estimate_json_bytes).sum::<usize>()
        }
        Json::Object(map) => {
            std::mem::size_of::<serde_json::Map<String, Json>>()
                + map
                    .iter()
                    .map(|(k, v)| std::mem::size_of::<String>() + k.len() + estimate_json_bytes(v))
                    .sum::<usize>()
        }
    }
}

/// Computes `(byte, Option<token_end>)` for every byte mark in `bytes`, including
/// marks at `text_len` that can become interior boundaries when a later turn appends text.
pub(super) fn record_mark_ends(
    bytes: &[usize],
    offsets: &[(usize, usize)],
    text_len: usize,
) -> Vec<(usize, Option<usize>)> {
    if bytes.is_empty() {
        return Vec::new();
    }
    let mut suffix_start = vec![text_len; offsets.len() + 1];
    for i in (0..offsets.len()).rev() {
        suffix_start[i] = suffix_start[i + 1].min(offsets[i].0);
    }
    let mut out = Vec::with_capacity(bytes.len());
    let mut tokens = 0;
    let mut prefix_end = 0;
    for &raw_byte in bytes {
        let byte = raw_byte.min(text_len);
        while tokens < offsets.len() && prefix_end.max(offsets[tokens].1) <= byte {
            prefix_end = prefix_end.max(offsets[tokens].1);
            tokens += 1;
        }
        let end = (tokens > 0 && suffix_start[tokens] >= byte).then_some(tokens);
        if out.last().is_none_or(|(prev, _)| *prev != byte) {
            out.push((byte, end));
        }
    }
    out
}

/// Checks whether `left` and `right` (both sorted, disjoint byte ranges) match identically
/// when clipped to `0..limit`.
pub(super) fn ordinary_prefix_matches(
    left: &[Range<usize>],
    right: &[Range<usize>],
    limit: usize,
) -> bool {
    let left_iter = left
        .iter()
        .take_while(|r| r.start < limit)
        .map(|r| r.start..r.end.min(limit));
    let right_iter = right
        .iter()
        .take_while(|r| r.start < limit)
        .map(|r| r.start..r.end.min(limit));
    left_iter.eq(right_iter)
}

/// Clips and shifts `ordinary` to the suffix starting at `offset`.
pub(super) fn shift_ordinary_suffix(ordinary: &[Range<usize>], offset: usize) -> Vec<Range<usize>> {
    let first = ordinary.partition_point(|r| r.end <= offset);
    ordinary[first..]
        .iter()
        .map(|r| r.start.saturating_sub(offset)..r.end.saturating_sub(offset))
        .collect()
}

/// Returns the length of the longest common byte prefix of `left` and `right`.
pub(super) fn longest_common_prefix(left: &[u8], right: &[u8]) -> usize {
    left.iter()
        .zip(right.iter())
        .position(|(a, b)| a != b)
        .unwrap_or(left.len().min(right.len()))
}

/// Compares two JSON values while requiring identical object key insertion order
/// (relevant when encoders serialize nested tool-call arguments in input key order).
pub(super) fn json_eq_ordered(left: &Json, right: &Json) -> bool {
    match (left, right) {
        (Json::Null, Json::Null) => true,
        (Json::Bool(a), Json::Bool(b)) => a == b,
        (Json::Number(a), Json::Number(b)) => a == b,
        (Json::String(a), Json::String(b)) => a == b,
        (Json::Array(a), Json::Array(b)) => {
            a.len() == b.len() && a.iter().zip(b.iter()).all(|(x, y)| json_eq_ordered(x, y))
        }
        (Json::Object(a), Json::Object(b)) => {
            a.len() == b.len()
                && a.iter()
                    .zip(b.iter())
                    .all(|((ak, av), (bk, bv))| ak == bk && json_eq_ordered(av, bv))
        }
        _ => false,
    }
}

/// Appends non-closing template mark boundaries whose containing region had no spelled controls.
pub(super) fn add_clean_mark_cuts(
    cuts: &mut Vec<TextCut>,
    mark_ends: &[(usize, Option<usize>)],
    token_ids: &[u32],
    offsets: &[(usize, usize)],
    dirty_ranges: &[Range<usize>],
) {
    let mut added = false;
    for &(byte, tok) in mark_ends {
        let Some(tok) = tok else { continue };
        if byte == 0 || tok == 0 || tok > token_ids.len() {
            continue;
        }
        if dirty_ranges.iter().any(|r| r.contains(&(tok - 1))) {
            continue;
        }
        if cuts.iter().any(|c| c.byte_end == byte) {
            continue;
        }
        cuts.push(TextCut {
            byte_end: byte,
            token_end: tok,
            last_token_id: token_ids[tok - 1],
            last_token_span: offsets[tok - 1],
            after_closing_token: false,
        });
        added = true;
    }
    if added {
        cuts.sort_by_key(|c| c.byte_end);
    }
}

/// Resolves prefix `byte_boundaries` (`< cut_byte`) from `mark_ends`. Returns `None` if a
/// requested byte mark inside the prefix was not recorded in `mark_ends`.
pub(super) fn resolve_prefix_marks(
    byte_boundaries: &[usize],
    cut_byte: usize,
    cut_tok: usize,
    total_tokens: usize,
    mark_ends: &[(usize, Option<usize>)],
) -> Option<(Vec<usize>, Vec<usize>)> {
    let mut prefix_tokens = Vec::new();
    let mut suffix_bytes = Vec::new();
    for &byte in byte_boundaries {
        if byte < cut_byte {
            let idx = mark_ends.binary_search_by_key(&byte, |(b, _)| *b).ok()?;
            if let Some(tok) = mark_ends[idx].1
                && tok > 0
                && tok < total_tokens
                && prefix_tokens.last() != Some(&tok)
            {
                prefix_tokens.push(tok);
            }
        } else if byte == cut_byte {
            if cut_tok > 0 && cut_tok < total_tokens && prefix_tokens.last() != Some(&cut_tok) {
                prefix_tokens.push(cut_tok);
            }
        } else {
            suffix_bytes.push(byte - cut_byte);
        }
    }
    Some((prefix_tokens, suffix_bytes))
}

#[cfg(all(test, feature = "server"))]
mod splice_mark_tests {
    use super::*;

    #[test]
    fn apply_chat_audio_splice_maps_exact_placeholder_marks_with_nonempty_tails() {
        // Placeholder occupies bytes 10..19 (`token_at = 2`, `placeholder_tokens = 2`), and
        // re-tokenizing `left_text` / `right_text` inserts `left_tail = 1` token and
        // `right_head = 3` tokens around a 2-token `audio_span` (`3..5`), so `elen = 6`.
        let mut prefix = RenderedPrefix {
            kind: PrefixKind::JinjaText {
                text: "0123456789(<audio>)abcdef".to_owned(),
                token_ids: vec![1, 2, 3, 4, 5, 6],
                ordinary: vec![],
                cuts: vec![
                    TextCut {
                        byte_end: 5,
                        token_end: 1,
                        last_token_id: 1,
                        last_token_span: (0, 5),
                        after_closing_token: false,
                    },
                    TextCut {
                        byte_end: 25,
                        token_end: 6,
                        last_token_id: 6,
                        last_token_span: (22, 25),
                        after_closing_token: false,
                    },
                ],
                mark_ends: vec![
                    (5, Some(1)),
                    (10, Some(2)),
                    (15, Some(3)),
                    (19, Some(3)), // `tok < at + plen` (3 < 4) when placeholder merged right
                    (25, Some(6)),
                ],
                has_images: false,
                prior_audio: None,
            },
        };
        let audio = std::sync::Arc::new(CachedChatAudio {
            source_url_sha256: [0x42; 32],
            token_span: 3..5,
            audio: std::sync::Arc::new(crate::model::PreparedAudioInput {
                sample_rate: 16_000,
                channels: 1,
                planar: vec![0.0; 16],
                samples_per_channel: 16,
            }),
            raw_cache_salt: None,
            derived_cache_salt: "flare-speech-v1:test".to_owned(),
        });
        prefix.apply_chat_audio_splice(
            super::super::ChatAudioSplice {
                byte_start: 10,
                byte_end: 19,
                token_at: 2,
                placeholder_tokens: 2,
                expanded_tokens: 6,
                audio_span_start: 3,
                audio_span_end: 5,
            },
            &[1, 2, 20, 90, 90, 30, 31, 32, 5, 6],
            audio,
        );
        let PrefixKind::JinjaText {
            ref mark_ends,
            ref cuts,
            ..
        } = prefix.kind
        else {
            panic!("expected JinjaText");
        };
        assert_eq!(
            mark_ends,
            &[
                (5, Some(1)),
                (10, Some(3)),  // exact `audio_span_start`
                (15, None),     // interior mark cleared
                (19, Some(5)),  // exact `audio_span_end` (not shifted past `right_head` to 8, nor cleared)
                (25, Some(10)), // shifted by `elen - plen = +4`
            ]
        );
        assert_eq!(cuts.len(), 2);
        assert_eq!(cuts[0].token_end, 1);
        assert_eq!(cuts[1].token_end, 10);
    }
}
