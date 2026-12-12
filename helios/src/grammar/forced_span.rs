/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Deterministic forced-span lookahead and lossless target verification for grammar-constrained
//! speculative decoding.
//!
//! When an `llguidance` parser enters a deterministic byte span (for example, JSON object keys,
//! punctuation, or fixed delimiters), extracting those forced tokens on a cloned parser lets a
//! speculative verify round test multiple grammar-valid tokens in one target forward pass without
//! modifying captured graph contracts.
//!
//! Exact sampling-distribution invariance requires the caller to pair these primitives with
//! unmasked target verification (no stale position-0 device mask applied to positions `> 0`) and
//! exact-prefix state rollback when a speculative burst diverges from the grammar.

use std::sync::Arc;

use llguidance::Matcher;
use llguidance::toktrie::{TokEnv, TokTrie};

use super::RequestGrammar;
use crate::{AdmissionError, Error, Failure, Result};

/// Sampling parameters used to decide whether unmasked speculative verification against a
/// grammar mask preserves the exact masked target distribution.
///
/// Helios sampling supports `temperature`, `top_k`, `top_p`, `min_p`, and elementwise logit
/// penalties (`repetition_penalty`, `presence_penalty`, `frequency_penalty`). Elementwise
/// transforms commute with vocabulary masking under greedy decoding and untruncated softmax;
/// truncation filters (`top_k > 0`, `top_p < 1.0`, `min_p > 0.0`) require singleton masks
/// (exact cardinality 1) to guarantee zero distribution shift.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SamplingInvariance {
    pub temperature: f32,
    pub top_k: i32,
    pub top_p: f32,
    pub min_p: f32,
}

impl SamplingInvariance {
    pub const fn new(temperature: f32, top_k: i32, top_p: f32, min_p: f32) -> Self {
        Self {
            temperature,
            top_k,
            top_p,
            min_p,
        }
    }

    pub const fn greedy() -> Self {
        Self {
            temperature: 0.0,
            top_k: 0,
            top_p: 1.0,
            min_p: 0.0,
        }
    }

    pub const fn pure_softmax(temperature: f32) -> Self {
        Self {
            temperature,
            top_k: 0,
            top_p: 1.0,
            min_p: 0.0,
        }
    }

    /// Derives the invariance contract from live request sampling parameters.
    pub const fn from_parameters(params: &crate::model::SamplingParameters) -> Self {
        Self::new(params.temperature, params.top_k, params.top_p, params.min_p)
    }

    /// True when all floating-point parameters are finite and in valid ranges.
    pub fn is_finite_valid(&self) -> bool {
        self.temperature.is_finite()
            && self.temperature >= 0.0
            && self.top_p.is_finite()
            && self.top_p > 0.0
            && self.min_p.is_finite()
            && self.min_p >= 0.0
    }

    /// True when decoding selects the exact argmax token (`temperature == 0.0` or Helios
    /// positive-temperature greedy mode `top_k == 1` with `min_p <= 1.0`, where ties share
    /// identical probability mass and survive `top_p > 0` and `min_p <= 1.0` symmetrically).
    pub fn is_greedy(&self) -> bool {
        self.is_finite_valid() && (self.temperature == 0.0 || (self.top_k == 1 && self.min_p <= 1.0))
    }

    /// True when sampling draws from the full softmax without top-k, top-p, or min-p truncation.
    pub fn is_untruncated_softmax(&self) -> bool {
        self.is_finite_valid()
            && self.temperature > 0.0
            && self.top_k <= 0
            && self.top_p >= 1.0
            && self.min_p == 0.0
    }

    /// True when single-attempt unmasked target verification with masked width-1 fallback on
    /// rejection preserves the exact masked distribution at a grammar position.
    ///
    /// Proof for `singleton_allowed` under truncation filters (`top_k`, `top_p`, `min_p`):
    /// when the grammar permits only one token `t*`, unmasked sampling accepts `t*` with
    /// probability `q` (possibly `q == 0` if truncation removes `t*`) and rejects any `u != t*`
    /// with probability `1 - q`, triggering masked width-1 fallback which emits `t*` with
    /// probability `1`. Total probability of emitting `t*` is `q + (1 - q) * 1 = 1.0`, matching
    /// the masked distribution exactly. Callers MUST NOT use unbounded unmasked retries without
    /// masked fallback when truncation filters are active.
    pub fn is_exact_for_position(&self, singleton_allowed: bool) -> bool {
        if !self.is_finite_valid() {
            return false;
        }
        singleton_allowed || self.is_greedy() || self.is_untruncated_softmax()
    }

    /// True when a trailing bonus token sampled after the forced span is also distribution-exact
    /// under unmasked rejection sampling.
    pub fn allows_unmasked_bonus_token(&self) -> bool {
        self.is_greedy() || self.is_untruncated_softmax()
    }
}

/// Validated forced-span speculative proposal derived without mutating parser state.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ForcedSpanProposal {
    /// Proposed tokens covering deterministic forced syntax, truncated to the distribution-exact
    /// prefix for the active `SamplingInvariance` contract.
    pub tokens: Vec<u32>,
    /// Ordinary UTF-8 bytes covered by non-special tokens in `tokens`.
    pub covered_bytes: usize,
    /// Total ordinary forced bytes reported by the grammar matcher across inspected spans.
    pub total_forced_bytes: usize,
    /// Per-position indicator that the grammar mask allowed only `tokens[i]` (cardinality 1).
    pub singleton_positions: Vec<bool>,
    /// Maximum speculative verify width (including an optional trailing bonus token when exact)
    /// that preserves the target sampling distribution.
    pub exact_verify_width: usize,
}

impl ForcedSpanProposal {
    /// Number of forced draft tokens in the proposal.
    pub fn len(&self) -> usize {
        self.tokens.len()
    }

    pub fn is_empty(&self) -> bool {
        self.tokens.is_empty()
    }

    /// True when every proposed position has exact grammar-mask cardinality 1.
    pub fn all_singleton(&self) -> bool {
        !self.singleton_positions.is_empty() && self.singleton_positions.iter().all(|&s| s)
    }
}

/// Cause of early termination when verifying an unmasked speculative burst against a grammar.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DivergenceReason {
    /// Target emitted a token outside the grammar's legal set at this position.
    GrammarForbidden,
    /// Sampling truncation filters require a singleton grammar mask at this position to preserve
    /// exact distribution invariance, so an unmasked non-singleton token cannot be accepted.
    DistributionGuard,
    /// Target emitted a grammar-valid replacement token that differed from the proposed draft
    /// token at index `matched_prefix`. Subsequent parallel-verified target positions were
    /// conditioned on the proposed prefix rather than the replacement token and must roll back.
    ProposalMismatch,
    /// Grammar already consumed a permitted EOS token earlier in the burst; trailing tokens
    /// cannot be consumed and must be rolled back.
    StoppedBeforeTail,
}

/// Result of verifying a burst of emitted target tokens against `RequestGrammar`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ForcedSpanOutcome {
    /// Every emitted token was accepted cleanly by the grammar.
    Accepted {
        accepted: usize,
        matched_prefix: usize,
        stopped: bool,
    },
    /// Verification stopped with `accepted` consumed tokens and `rollback_tokens` trailing
    /// positions requiring device/scheduler rollback. The grammar state sits at the exact
    /// accepted prefix with its vocabulary mask synced (unless stopped on EOS).
    Diverged {
        accepted: usize,
        matched_prefix: usize,
        rejected_token: u32,
        rollback_tokens: usize,
        reason: DivergenceReason,
    },
}

impl ForcedSpanOutcome {
    pub fn accepted_count(&self) -> usize {
        match *self {
            Self::Accepted { accepted, .. } | Self::Diverged { accepted, .. } => accepted,
        }
    }

    pub fn matched_prefix_count(&self) -> usize {
        match *self {
            Self::Accepted { matched_prefix, .. } | Self::Diverged { matched_prefix, .. } => {
                matched_prefix
            }
        }
    }

    pub fn is_diverged(&self) -> bool {
        matches!(self, Self::Diverged { .. })
    }

    pub fn rollback_tokens(&self) -> usize {
        match *self {
            Self::Accepted { .. } => 0,
            Self::Diverged {
                rollback_tokens, ..
            } => rollback_tokens,
        }
    }
}

/// Rollback snapshot bound to the originating `RequestGrammar` instance.
pub struct GrammarCheckpoint {
    owner_id: u64,
    matcher: Matcher,
    mask: Vec<i32>,
    accepting: bool,
    stopped: bool,
    mask_dirty: bool,
    error: Option<Error>,
}

pub(super) fn checkpoint_grammar(grammar: &RequestGrammar) -> GrammarCheckpoint {
    GrammarCheckpoint {
        owner_id: grammar.owner_id,
        matcher: grammar.matcher.deep_clone(),
        mask: grammar.mask.clone(),
        accepting: grammar.accepting,
        stopped: grammar.stopped,
        mask_dirty: grammar.mask_dirty,
        error: grammar.error.clone(),
    }
}

pub(super) fn restore_grammar(
    grammar: &mut RequestGrammar,
    checkpoint: GrammarCheckpoint,
) -> Result<()> {
    if checkpoint.owner_id != grammar.owner_id || checkpoint.mask.len() != grammar.mask.len() {
        return Err(Error::admission(
            AdmissionError::Grammar,
            "grammar checkpoint belongs to a different RequestGrammar instance",
        ));
    }
    grammar.matcher = checkpoint.matcher;
    grammar.mask = checkpoint.mask;
    grammar.accepting = checkpoint.accepting;
    grammar.stopped = checkpoint.stopped;
    grammar.mask_dirty = checkpoint.mask_dirty;
    grammar.error = checkpoint.error;
    Ok(())
}

/// Counts allowed checkpoint tokens in `mask_words` within `0..tokenizer_vocab` and returns
/// `(count, unique_token)` when `count == 1`.
fn mask_cardinality_and_unique_iter(
    mask_words: impl Iterator<Item = u32>,
    tokenizer_vocab: usize,
) -> (usize, Option<u32>) {
    let full_words = tokenizer_vocab / 32;
    let tail_bits = tokenizer_vocab % 32;
    let word_limit = tokenizer_vocab.div_ceil(32);
    let mut count = 0usize;
    let mut single_token = None;
    for (word_idx, raw_word) in mask_words.take(word_limit).enumerate() {
        let word = if word_idx == full_words && tail_bits != 0 {
            raw_word & ((1_u32 << tail_bits) - 1)
        } else {
            raw_word
        };
        if word == 0 {
            continue;
        }
        let ones = word.count_ones() as usize;
        if count == 0 && ones == 1 {
            single_token = Some((word_idx * 32) as u32 + word.trailing_zeros());
        } else {
            single_token = None;
        }
        count += ones;
    }
    (count, if count == 1 { single_token } else { None })
}

fn mask_cardinality_and_unique(mask_words: &[u32], tokenizer_vocab: usize) -> (usize, Option<u32>) {
    mask_cardinality_and_unique_iter(mask_words.iter().copied(), tokenizer_vocab)
}

fn mask_allows_token(mask_words: &[u32], tokenizer_vocab: usize, token: u32) -> bool {
    let idx = token as usize;
    if idx >= tokenizer_vocab {
        return false;
    }
    let word_idx = idx / 32;
    mask_words
        .get(word_idx)
        .is_some_and(|&w| (w & (1_u32 << (idx % 32))) != 0)
}

fn validate_candidate_tokens(
    tokens: &[u32],
    expected_bytes: &[u8],
    trie: &TokTrie,
    tokenizer_vocab: usize,
    eos_ids: &[u32],
) -> bool {
    if tokens.is_empty() {
        return false;
    }
    if tokens.iter().any(|&t| {
        (t as usize) >= tokenizer_vocab || eos_ids.contains(&t) || trie.is_special_token(t)
    }) {
        return false;
    }
    trie.decode_raw(tokens) == expected_bytes
}

/// Tokenizes deterministic ordinary forced bytes while guaranteeing exact raw-byte round-trip
/// and forbidding EOS or special tokens.
fn tokenize_forced_bytes_safe(
    tok_env: &TokEnv,
    trie: &TokTrie,
    ff_bytes: &[u8],
    tokenizer_vocab: usize,
    eos_ids: &[u32],
) -> Option<Vec<u32>> {
    if ff_bytes.is_empty() {
        return None;
    }
    let checkpoint_tokens = tok_env.tokenize_bytes(ff_bytes);
    if validate_candidate_tokens(
        &checkpoint_tokens,
        ff_bytes,
        trie,
        tokenizer_vocab,
        eos_ids,
    ) {
        return Some(checkpoint_tokens);
    }
    let greedy_tokens = trie.greedy_tokenize(ff_bytes);
    if validate_candidate_tokens(&greedy_tokens, ff_bytes, trie, tokenizer_vocab, eos_ids) {
        return Some(greedy_tokens);
    }
    None
}

/// Computes a non-mutating forced-span proposal from `&RequestGrammar` up to `max_tokens`.
pub(super) fn extract_forced_span_proposal(
    grammar: &RequestGrammar,
    max_tokens: usize,
    sampling: SamplingInvariance,
) -> Result<Option<ForcedSpanProposal>> {
    if let Some(error) = &grammar.error {
        return Err(error.clone());
    }
    if grammar.stopped || max_tokens == 0 || !sampling.is_finite_valid() {
        return Ok(None);
    }
    if !grammar.matcher.stop_reason().is_ok() {
        return Ok(None);
    }

    // Clone first so every probe operation, including tok_env() and compute_ff_bytes(),
    // leaves `grammar` immutable by construction.
    let mut probe = grammar.matcher.deep_clone();
    let tok_env = match probe.tok_env() {
        Ok(env) => env,
        Err(error) => {
            return Err(Error::Admission(AdmissionError::Grammar(Failure::boxed(
                format!("grammar tokenizer environment unavailable: {error:#}"),
                error.into_boxed_dyn_error(),
            ))));
        }
    };
    let trie = tok_env.tok_trie();
    let tokenizer_vocab = grammar.tokenizer_vocab;
    let eos_ids: Arc<[u32]> = grammar.eos_ids.clone();

    let mut tokens = Vec::with_capacity(max_tokens.min(32));
    let mut singleton_positions = Vec::with_capacity(max_tokens.min(32));
    let mut covered_bytes = 0usize;
    let mut total_forced_bytes = 0usize;

    while tokens.len() < max_tokens {
        if !probe.stop_reason().is_ok() {
            break;
        }
        let Ok(allowed) = probe.compute_mask_or_eos() else {
            break;
        };
        let (cardinality, unique_token) =
            mask_cardinality_and_unique(allowed.as_slice(), tokenizer_vocab);
        if cardinality == 0 {
            break;
        }

        // Case 1: Only a single token is legal (covers forced special delimiters and singleton
        // ordinary tokens under any valid sampling filter).
        if let Some(tok) = unique_token {
            if eos_ids.contains(&tok) || !sampling.is_exact_for_position(true) {
                break;
            }
            let Ok(consumed) = probe.try_consume_tokens(&[tok]) else {
                break;
            };
            if consumed != 1 || !probe.stop_reason().is_ok() {
                break;
            }
            let token_bytes = if trie.is_special_token(tok) {
                0
            } else {
                trie.token(tok).len()
            };
            tokens.push(tok);
            singleton_positions.push(true);
            covered_bytes += token_bytes;
            total_forced_bytes += token_bytes;
            continue;
        }

        // Case 2: Multiple BPE splits are allowed at this position. Only proceed if the caller's
        // sampling contract preserves exact distribution invariance on non-singleton masks.
        if !sampling.is_exact_for_position(false) {
            break;
        }

        let raw_ff = probe.compute_ff_bytes();
        if raw_ff.is_empty() {
            break;
        }
        let ordinary_end = raw_ff
            .iter()
            .position(|&b| b == TokTrie::SPECIAL_TOKEN_MARKER)
            .unwrap_or(raw_ff.len());
        let ordinary_ff = &raw_ff[..ordinary_end];
        if ordinary_ff.is_empty() {
            break;
        }
        total_forced_bytes += ordinary_ff.len();

        let Some(span_tokens) =
            tokenize_forced_bytes_safe(&tok_env, trie, ordinary_ff, tokenizer_vocab, &eos_ids)
        else {
            break;
        };

        let mut consumed_all_span_tokens = true;
        let mut advanced_any = false;
        for &tok in &span_tokens {
            if tokens.len() >= max_tokens {
                consumed_all_span_tokens = false;
                break;
            }
            let Ok(step_mask) = probe.compute_mask_or_eos() else {
                consumed_all_span_tokens = false;
                break;
            };
            if !mask_allows_token(step_mask.as_slice(), tokenizer_vocab, tok) {
                consumed_all_span_tokens = false;
                break;
            }
            let (step_card, _) =
                mask_cardinality_and_unique(step_mask.as_slice(), tokenizer_vocab);
            let is_singleton = step_card == 1;
            if !sampling.is_exact_for_position(is_singleton) {
                consumed_all_span_tokens = false;
                break;
            }
            let Ok(consumed) = probe.try_consume_tokens(&[tok]) else {
                consumed_all_span_tokens = false;
                break;
            };
            if consumed != 1 || !probe.stop_reason().is_ok() {
                consumed_all_span_tokens = false;
                break;
            }
            tokens.push(tok);
            singleton_positions.push(is_singleton);
            covered_bytes += trie.token(tok).len();
            advanced_any = true;
        }

        // Loop only if the entire ordinary forced span was consumed (a forced special delimiter
        // may immediately follow); otherwise we reached max_tokens or a boundary.
        if !consumed_all_span_tokens || !advanced_any {
            break;
        }
    }

    if tokens.is_empty() {
        return Ok(None);
    }

    let exact_verify_width = if sampling.allows_unmasked_bonus_token() {
        tokens.len() + 1
    } else {
        tokens.len()
    };

    Ok(Some(ForcedSpanProposal {
        tokens,
        covered_bytes,
        total_forced_bytes,
        singleton_positions,
        exact_verify_width,
    }))
}

fn current_singleton_token(grammar: &mut RequestGrammar) -> Result<Option<u32>> {
    grammar.sync_mask()?;
    let (_, unique) = mask_cardinality_and_unique_iter(
        grammar.mask.iter().map(|&w| w as u32),
        grammar.tokenizer_vocab,
    );
    Ok(unique)
}

fn verify_burst_impl(
    grammar: &mut RequestGrammar,
    proposed: Option<&[u32]>,
    emitted: &[u32],
    sampling: SamplingInvariance,
) -> Result<ForcedSpanOutcome> {
    if let Some(error) = &grammar.error {
        return Err(error.clone());
    }
    if emitted.is_empty() {
        if !grammar.stopped {
            grammar.sync_mask()?;
        }
        return Ok(ForcedSpanOutcome::Accepted {
            accepted: 0,
            matched_prefix: 0,
            stopped: grammar.stopped,
        });
    }
    if !sampling.is_finite_valid() {
        if !grammar.stopped {
            grammar.sync_mask()?;
        }
        return Ok(ForcedSpanOutcome::Diverged {
            accepted: 0,
            matched_prefix: 0,
            rejected_token: emitted[0],
            rollback_tokens: emitted.len(),
            reason: DivergenceReason::DistributionGuard,
        });
    }

    let require_singleton = !sampling.allows_unmasked_bonus_token();
    let mut accepted = 0usize;
    let mut matched_prefix = 0usize;

    for (idx, &token) in emitted.iter().enumerate() {
        if grammar.stopped {
            return Ok(ForcedSpanOutcome::Diverged {
                accepted,
                matched_prefix,
                rejected_token: token,
                rollback_tokens: emitted.len() - idx,
                reason: DivergenceReason::StoppedBeforeTail,
            });
        }

        if require_singleton {
            let singleton = current_singleton_token(grammar)?;
            if singleton != Some(token) {
                let reason = if grammar.allows(token) {
                    DivergenceReason::DistributionGuard
                } else {
                    DivergenceReason::GrammarForbidden
                };
                return Ok(ForcedSpanOutcome::Diverged {
                    accepted,
                    matched_prefix,
                    rejected_token: token,
                    rollback_tokens: emitted.len() - idx,
                    reason,
                });
            }
        }

        let allowed = grammar.try_advance_unmasked(token)?;
        if !allowed {
            grammar.sync_mask()?;
            return Ok(ForcedSpanOutcome::Diverged {
                accepted,
                matched_prefix,
                rejected_token: token,
                rollback_tokens: emitted.len() - idx,
                reason: DivergenceReason::GrammarForbidden,
            });
        }

        accepted += 1;

        if grammar.stopped && accepted < emitted.len() {
            return Ok(ForcedSpanOutcome::Diverged {
                accepted,
                matched_prefix,
                rejected_token: emitted[accepted],
                rollback_tokens: emitted.len() - accepted,
                reason: DivergenceReason::StoppedBeforeTail,
            });
        }

        if let Some(drafts) = proposed {
            if let Some(&draft_tok) = drafts.get(idx) {
                if draft_tok == token {
                    matched_prefix += 1;
                } else {
                    // `emitted[idx]` was conditioned on `drafts[..idx]` (which matched), so this
                    // replacement token is distribution-exact, but any subsequent parallel
                    // position `idx + 1..` was conditioned on `draft_tok` rather than `token` and
                    // MUST be rolled back.
                    if !grammar.stopped {
                        grammar.sync_mask()?;
                    }
                    let rollback_tokens = emitted.len() - accepted;
                    if rollback_tokens > 0 {
                        return Ok(ForcedSpanOutcome::Diverged {
                            accepted,
                            matched_prefix,
                            rejected_token: emitted[idx + 1],
                            rollback_tokens,
                            reason: DivergenceReason::ProposalMismatch,
                        });
                    }
                }
            } else {
                // Position `idx == drafts.len()` is the trailing bonus token conditioned on the
                // fully matched `drafts[..drafts.len()]`. Any further token has no verified draft.
                let rollback_tokens = emitted.len() - accepted;
                if rollback_tokens > 0 {
                    if !grammar.stopped {
                        grammar.sync_mask()?;
                    }
                    return Ok(ForcedSpanOutcome::Diverged {
                        accepted,
                        matched_prefix,
                        rejected_token: emitted[idx + 1],
                        rollback_tokens,
                        reason: DivergenceReason::ProposalMismatch,
                    });
                }
            }
        }
    }

    if !grammar.stopped {
        grammar.sync_mask()?;
    }

    Ok(ForcedSpanOutcome::Accepted {
        accepted,
        matched_prefix,
        stopped: grammar.stopped,
    })
}

/// Verifies an autoregressively exact burst (where each `emitted[i]` was sampled from
/// `P_target(. | emitted[..i])`, such as a GPU speculative rejection-sampled output stream).
pub(super) fn verify_autoregressive_burst(
    grammar: &mut RequestGrammar,
    emitted: &[u32],
    sampling: SamplingInvariance,
) -> Result<ForcedSpanOutcome> {
    verify_burst_impl(grammar, None, emitted, sampling)
}

/// Verifies a parallel-scored burst conditioned on `proposed` (where each `target_tokens[i]`
/// was sampled from `P_target(. | proposed[..i])`). Stops at the first proposal mismatch so
/// no token conditioned on a rejected draft prefix is ever accepted.
pub(super) fn verify_proposed_prefix_burst(
    grammar: &mut RequestGrammar,
    proposed: &[u32],
    target_tokens: &[u32],
    sampling: SamplingInvariance,
) -> Result<ForcedSpanOutcome> {
    verify_burst_impl(grammar, Some(proposed), target_tokens, sampling)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::grammar::GrammarCompiler;
    use serde_json::json;
    use std::collections::HashMap;
    use tokenizers::Tokenizer;

    /// Byte-level BPE tokenizer with explicit multi-byte JSON merges so tests exercise both
    /// canonical merged BPE tokens and alternative byte-by-byte splits.
    fn json_bpe_tokenizer() -> (Tokenizer, HashMap<String, u32>) {
        let byte_to_char: Vec<char> = (0u8..=255).map(gpt2_byte_char).collect();
        let mut vocab = serde_json::Map::new();
        for b in 0u8..=255 {
            vocab.insert(byte_to_char[b as usize].to_string(), json!(b));
        }
        let mut next_id = 256u32;
        let mut merges: Vec<serde_json::Value> = Vec::new();
        let mut add_merge = |left: &str, right: &str| {
            let l = encode_byte_level(left, &byte_to_char);
            let r = encode_byte_level(right, &byte_to_char);
            let merged = format!("{l}{r}");
            if !vocab.contains_key(&merged) {
                merges.push(json!(format!("{l} {r}")));
                vocab.insert(merged, json!(next_id));
                next_id += 1;
            }
        };

        // Multi-byte JSON tokens with explicit BPE merge chain.
        add_merge("{", "\"");
        add_merge("\"", ":");
        add_merge("\":", "\"");
        add_merge("\"", ",");
        add_merge("\",", "\"");
        add_merge("t", "o");
        add_merge("to", "o");
        add_merge("too", "l");
        add_merge("a", "r");
        add_merge("ar", "g");
        add_merge("arg", "s");
        add_merge("p", "a");
        add_merge("pa", "t");
        add_merge("pat", "h");
        add_merge("r", "e");
        add_merge("re", "a");
        add_merge("rea", "d");
        add_merge("}", "\n");

        let eos_id = next_id;
        let tc_open_id = next_id + 1;
        let tc_close_id = next_id + 2;
        let tokenizer_json = json!({
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": [
                {"id": eos_id, "content": "<|eos|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
                {"id": tc_open_id, "content": "<tool_call>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
                {"id": tc_close_id, "content": "</tool_call>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}
            ],
            "normalizer": null,
            "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false, "use_regex": false},
            "post_processor": null,
            "decoder": {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false, "use_regex": false},
            "model": {
                "type": "BPE",
                "dropout": null,
                "unk_token": null,
                "continuing_subword_prefix": "",
                "end_of_word_suffix": "",
                "fuse_unk": false,
                "vocab": vocab,
                "merges": merges
            }
        });
        let tokenizer = Tokenizer::from_bytes(tokenizer_json.to_string()).unwrap();
        let lookup: HashMap<String, u32> = tokenizer.get_vocab(true).into_iter().collect();
        (tokenizer, lookup)
    }

    fn gpt2_byte_char(b: u8) -> char {
        let mut bs: Vec<u8> = (b'!'..=b'~')
            .chain(0xA1..=0xAC)
            .chain(0xAE..=0xFF)
            .collect();
        let mut cs: Vec<u32> = bs.iter().map(|&x| u32::from(x)).collect();
        let mut n = 0u32;
        for byte in 0u8..=255 {
            if !bs.contains(&byte) {
                bs.push(byte);
                cs.push(256 + n);
                n += 1;
            }
        }
        let pos = bs.iter().position(|&x| x == b).unwrap();
        char::from_u32(cs[pos]).unwrap()
    }

    fn encode_byte_level(s: &str, map: &[char]) -> String {
        s.bytes().map(|b| map[b as usize]).collect()
    }

    #[test]
    fn sampling_invariance_enforces_exact_distribution_conditions() {
        let greedy = SamplingInvariance::greedy();
        assert!(greedy.is_greedy());
        assert!(!greedy.is_untruncated_softmax());
        assert!(greedy.is_exact_for_position(false));
        assert!(greedy.is_exact_for_position(true));
        assert!(greedy.allows_unmasked_bonus_token());

        let top_k_one = SamplingInvariance::new(1.0, 1, 0.95, 0.0);
        assert!(top_k_one.is_greedy());
        assert!(!top_k_one.is_untruncated_softmax());
        assert!(top_k_one.is_exact_for_position(false));
        assert!(top_k_one.is_exact_for_position(true));
        assert!(top_k_one.allows_unmasked_bonus_token());

        let softmax = SamplingInvariance::pure_softmax(0.8);
        assert!(!softmax.is_greedy());
        assert!(softmax.is_untruncated_softmax());
        assert!(softmax.is_exact_for_position(false));
        assert!(softmax.is_exact_for_position(true));
        assert!(softmax.allows_unmasked_bonus_token());

        for filtered in [
            SamplingInvariance::new(0.8, 40, 1.0, 0.0),
            SamplingInvariance::new(0.8, 0, 0.95, 0.0),
            SamplingInvariance::new(0.8, 0, 1.0, 0.05),
        ] {
            assert!(!filtered.is_exact_for_position(false));
            assert!(filtered.is_exact_for_position(true));
            assert!(!filtered.allows_unmasked_bonus_token());
        }

        for invalid in [
            SamplingInvariance::new(f32::NAN, 0, 1.0, 0.0),
            SamplingInvariance::new(-0.1, 0, 1.0, 0.0),
            SamplingInvariance::new(0.5, 0, 0.0, 0.0),
            SamplingInvariance::new(0.5, 0, f32::INFINITY, 0.0),
            SamplingInvariance::new(0.5, 0, 1.0, -0.01),
        ] {
            assert!(!invalid.is_finite_valid());
            assert!(!invalid.is_exact_for_position(true));
            assert!(!invalid.is_exact_for_position(false));
        }
    }

    #[test]
    fn extracts_multi_token_forced_span_on_json_tool_schema_without_mutating_grammar() {
        let (tokenizer, vocab) = json_bpe_tokenizer();
        let eos = vocab["<|eos|>"];
        let compiler =
            GrammarCompiler::new(&tokenizer, vocab.len() + 16, &[eos], &[]).unwrap();

        // Standard JSON schema permits optional whitespace after `{`, so only `{` is forced
        // initially; once `"` opens a property key, the full key literal (`tool_arguments"`)
        // is forced with zero optional whitespace.
        let schema = json!({
            "type": "object",
            "properties": {
                "tool_arguments": {"type": "string"}
            },
            "required": ["tool_arguments"],
            "additionalProperties": false
        });
        let mut json_grammar = compiler.compile_json_schema(&schema).unwrap();
        let open_prop = json_grammar
            .forced_span_proposal(16, SamplingInvariance::greedy())
            .unwrap()
            .expect("JSON object starts with forced `{`");
        assert_eq!(open_prop.tokens, vec![u32::from(b'{')]);
        json_grammar.advance(u32::from(b'{')).unwrap();
        json_grammar.advance(u32::from(b'"')).unwrap();

        let mask_before = json_grammar.mask().to_vec();
        let accepting_before = json_grammar.is_accepting();
        let stopped_before = json_grammar.is_stopped();
        let key_proposal = json_grammar
            .forced_span_proposal(16, SamplingInvariance::greedy())
            .unwrap()
            .expect("JSON key literal must produce a multi-token forced span");

        // Lookahead takes `&self` and must never mutate live state or mask.
        assert_eq!(json_grammar.mask(), mask_before.as_slice());
        assert_eq!(json_grammar.is_accepting(), accepting_before);
        assert_eq!(json_grammar.is_stopped(), stopped_before);
        assert!(key_proposal.len() >= 4, "expected multi-token key span, got {key_proposal:?}");
        assert!(key_proposal.covered_bytes >= "tool_arguments\"".len());
        assert_eq!(key_proposal.exact_verify_width, key_proposal.len() + 1);
        assert!(!key_proposal.tokens.contains(&eos));

        // Fixed-format strict tool-call envelope forces the entire structural prefix from token 0.
        let lark = r#"start: "{\"tool\":\"read\",\"args\":{\"path\":\"" /[^"]+/ "\"}}""#;
        let mut grammar = compiler.compile_lark(lark).unwrap();
        let proposal = grammar
            .forced_span_proposal(16, SamplingInvariance::greedy())
            .unwrap()
            .expect("strict tool envelope starts with a multi-token forced span");
        assert!(proposal.len() >= 6, "expected multi-token forced span, got {proposal:?}");
        assert_eq!(proposal.covered_bytes, r#"{"tool":"read","args":{"path":""#.len());
        assert_eq!(proposal.exact_verify_width, proposal.len() + 1);

        // Verify full multi-token acceptance in a single burst plus one free string value token.
        let mut burst = proposal.tokens.clone();
        burst.push(u32::from(b'a'));
        let outcome = grammar
            .verify_proposed_prefix_burst(&proposal.tokens, &burst, SamplingInvariance::greedy())
            .unwrap();
        assert_eq!(
            outcome,
            ForcedSpanOutcome::Accepted {
                accepted: burst.len(),
                matched_prefix: proposal.len(),
                stopped: false,
            }
        );
        // After entering the string value, closing quote must now be allowed.
        assert!(grammar.allows(u32::from(b'"')));
    }

    #[test]
    fn proposed_prefix_verify_stops_at_first_alternative_bpe_split_and_rolls_back_suffix() {
        let (tokenizer, vocab) = json_bpe_tokenizer();
        let eos = vocab["<|eos|>"];
        let compiler =
            GrammarCompiler::new(&tokenizer, vocab.len() + 16, &[eos], &[]).unwrap();
        let lark = r#"start: "{\"tool\":\"read\"}""#;
        let mut grammar = compiler.compile_lark(lark).unwrap();
        let proposal = grammar
            .forced_span_proposal(16, SamplingInvariance::pure_softmax(1.0))
            .unwrap()
            .unwrap();
        assert!(proposal.len() >= 4);

        // Position 0 in proposal is merged `{"` (>255). Suppose target instead picks single-byte
        // `{` at position 0 (conditioned on the empty prefix, so valid and distribution-exact),
        // while positions 1.. were scored in parallel against `{"` (wrong prefix!).
        let alt_tok0 = u32::from(b'{');
        assert_ne!(proposal.tokens[0], alt_tok0);
        let parallel_target = vec![alt_tok0, u32::from(b'"'), proposal.tokens[1]];

        let outcome = grammar
            .verify_proposed_prefix_burst(
                &proposal.tokens,
                &parallel_target,
                SamplingInvariance::pure_softmax(1.0),
            )
            .unwrap();
        assert_eq!(
            outcome,
            ForcedSpanOutcome::Diverged {
                accepted: 1,
                matched_prefix: 0,
                rejected_token: u32::from(b'"'),
                rollback_tokens: 2,
                reason: DivergenceReason::ProposalMismatch,
            }
        );
        // Parser advanced strictly through `{` and now expects `"` (not `t` from merged `{"`).
        assert!(grammar.allows(u32::from(b'"')));
        assert!(!grammar.allows(u32::from(b't')));
    }

    #[test]
    fn autoregressive_burst_accepts_alternative_bpe_split_losslessly() {
        let (tokenizer, vocab) = json_bpe_tokenizer();
        let eos = vocab["<|eos|>"];
        let compiler =
            GrammarCompiler::new(&tokenizer, vocab.len() + 16, &[eos], &[]).unwrap();
        let lark = r#"start: "{\"tool\":\"read\"}""#;
        let mut grammar = compiler.compile_lark(lark).unwrap();

        // When the target stream is already autoregressively exact (each token conditioned on
        // the prior emitted tokens, e.g. from GPU rejection sampling), an alternative byte split
        // of the forced bytes is accepted losslessly.
        let alt_tokens: Vec<u32> = b"{\"tool\":\"read\"".iter().map(|&b| u32::from(b)).collect();
        let outcome = grammar
            .verify_autoregressive_burst(&alt_tokens, SamplingInvariance::pure_softmax(1.0))
            .unwrap();
        assert_eq!(
            outcome,
            ForcedSpanOutcome::Accepted {
                accepted: alt_tokens.len(),
                matched_prefix: 0,
                stopped: false,
            }
        );
        assert!(grammar.allows(u32::from(b'}')));
        assert!(!grammar.allows(u32::from(b'x')));
    }

    #[test]
    fn mid_span_divergence_rolls_back_to_exact_prefix_and_syncs_mask() {
        let (tokenizer, vocab) = json_bpe_tokenizer();
        let eos = vocab["<|eos|>"];
        let compiler =
            GrammarCompiler::new(&tokenizer, vocab.len() + 16, &[eos], &[]).unwrap();
        let lark = r#"start: "{\"tool\":\"read\"}""#;
        let mut grammar = compiler.compile_lark(lark).unwrap();
        let proposal = grammar
            .forced_span_proposal(8, SamplingInvariance::greedy())
            .unwrap()
            .unwrap();
        assert!(proposal.len() >= 3);

        // Target agrees on tokens 0 and 1, then emits a forbidden token `X` at index 2.
        let forbidden = u32::from(b'X');
        let emitted = vec![proposal.tokens[0], proposal.tokens[1], forbidden, u32::from(b'Y')];
        let outcome = grammar
            .verify_proposed_prefix_burst(&proposal.tokens, &emitted, SamplingInvariance::greedy())
            .unwrap();

        assert_eq!(
            outcome,
            ForcedSpanOutcome::Diverged {
                accepted: 2,
                matched_prefix: 2,
                rejected_token: forbidden,
                rollback_tokens: 2,
                reason: DivergenceReason::GrammarForbidden,
            }
        );
        // Mask must be synced and allow the true token at index 2, rejecting `X`.
        assert!(grammar.allows(proposal.tokens[2]));
        assert!(!grammar.allows(forbidden));
        grammar.advance(proposal.tokens[2]).unwrap();
    }

    #[test]
    fn truncation_filters_enforce_singleton_only_and_reject_unmasked_branch_bonus() {
        let (tokenizer, vocab) = json_bpe_tokenizer();
        let eos = vocab["<|eos|>"];
        let tc_open = vocab["<tool_call>"];
        let tc_close = vocab["</tool_call>"];
        let compiler = GrammarCompiler::new(
            &tokenizer,
            vocab.len() + 16,
            &[eos],
            &[
                (tc_open, "<tool_call>".into()),
                (tc_close, "</tool_call>".into()),
            ],
        )
        .unwrap();

        let lark = format!("start: <[{tc_open}]> <[{tc_close}]> (\"a\" | \"b\")");
        let mut grammar = compiler.compile_lark(&lark).unwrap();
        let nucleus = SamplingInvariance::new(0.7, 0, 0.9, 0.0);

        let proposal = grammar
            .forced_span_proposal(8, nucleus)
            .unwrap()
            .expect("consecutive forced special tokens are singleton-exact under top-p");
        assert_eq!(proposal.tokens, vec![tc_open, tc_close]);
        assert!(proposal.all_singleton());
        assert_eq!(proposal.exact_verify_width, 2);

        let outcome = grammar
            .verify_proposed_prefix_burst(
                &proposal.tokens,
                &[tc_open, tc_close, u32::from(b'a')],
                nucleus,
            )
            .unwrap();
        assert_eq!(
            outcome,
            ForcedSpanOutcome::Diverged {
                accepted: 2,
                matched_prefix: 2,
                rejected_token: u32::from(b'a'),
                rollback_tokens: 1,
                reason: DivergenceReason::DistributionGuard,
            }
        );
        assert!(grammar.allows(u32::from(b'a')));
        assert!(grammar.allows(u32::from(b'b')));
    }

    #[test]
    fn checkpoint_restore_enforces_owner_identity_and_recovers_exact_state() {
        let (tokenizer, vocab) = json_bpe_tokenizer();
        let eos = vocab["<|eos|>"];
        let compiler =
            GrammarCompiler::new(&tokenizer, vocab.len() + 16, &[eos], &[]).unwrap();
        let mut grammar_a = compiler.compile_json_schema(&json!({"const": "read"})).unwrap();
        let mut grammar_b = compiler.compile_json_schema(&json!({"const": "write"})).unwrap();

        let saved_a = grammar_a.checkpoint();
        let saved_a_mask = grammar_a.mask().to_vec();
        let saved_b_mask = grammar_b.mask().to_vec();

        // Cross-grammar restore must fail closed without mutating grammar_b.
        assert!(grammar_b.restore(saved_a).is_err());
        assert_eq!(grammar_b.mask(), saved_b_mask.as_slice());

        let saved_a = grammar_a.checkpoint();
        let proposal = grammar_a
            .forced_span_proposal(8, SamplingInvariance::greedy())
            .unwrap()
            .unwrap();
        let outcome = grammar_a
            .verify_proposed_prefix_burst(
                &proposal.tokens,
                &proposal.tokens,
                SamplingInvariance::greedy(),
            )
            .unwrap();
        assert!(!outcome.is_diverged());
        assert!(grammar_a.is_accepting());

        // Restoring into originating grammar rewinds parser + mask completely.
        grammar_a.restore(saved_a).unwrap();
        assert!(!grammar_a.is_accepting());
        assert_eq!(grammar_a.mask(), saved_a_mask.as_slice());
        assert!(grammar_a.allows(u32::from(b'"')));
    }

    #[test]
    fn trailing_tokens_after_eos_trigger_stopped_before_tail_rollback() {
        let (tokenizer, vocab) = json_bpe_tokenizer();
        let eos = vocab["<|eos|>"];
        let compiler =
            GrammarCompiler::new(&tokenizer, vocab.len() + 16, &[eos], &[]).unwrap();
        let mut grammar = compiler.compile_lark("start: \"a\"").unwrap();

        let proposal = grammar
            .forced_span_proposal(4, SamplingInvariance::greedy())
            .unwrap()
            .unwrap();
        assert_eq!(proposal.tokens, vec![u32::from(b'a')]);
        assert!(!proposal.tokens.contains(&eos));

        let outcome = grammar
            .verify_proposed_prefix_burst(
                &proposal.tokens,
                &[u32::from(b'a'), eos, u32::from(b'b')],
                SamplingInvariance::greedy(),
            )
            .unwrap();
        assert_eq!(
            outcome,
            ForcedSpanOutcome::Diverged {
                accepted: 2,
                matched_prefix: 1,
                rejected_token: u32::from(b'b'),
                rollback_tokens: 1,
                reason: DivergenceReason::StoppedBeforeTail,
            }
        );
        assert!(grammar.is_stopped());
    }

    #[test]
    fn pure_softmax_rejection_matches_masked_distribution_analytically() {
        let logits = [2.4_f64, -0.5, 1.7, 3.1, 0.2, -1.3];
        let allowed = [true, false, true, false, true, false];
        for temp in [0.5_f64, 1.0, 1.7] {
            let sampling = SamplingInvariance::pure_softmax(temp as f32);
            assert!(sampling.is_exact_for_position(false));

            let max_all = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let unmasked_exp: Vec<f64> = logits.iter().map(|&z| ((z - max_all) / temp).exp()).collect();
            let sum_all: f64 = unmasked_exp.iter().sum();
            let p_unmasked: Vec<f64> = unmasked_exp.iter().map(|&e| e / sum_all).collect();
            let accept_mass: f64 = p_unmasked
                .iter()
                .zip(allowed)
                .filter_map(|(&p, ok)| ok.then_some(p))
                .sum();

            let max_allowed = logits
                .iter()
                .zip(allowed)
                .filter_map(|(&z, ok)| ok.then_some(z))
                .fold(f64::NEG_INFINITY, f64::max);
            let masked_exp: Vec<f64> = logits
                .iter()
                .zip(allowed)
                .map(|(&z, ok)| if ok { ((z - max_allowed) / temp).exp() } else { 0.0 })
                .collect();
            let sum_masked: f64 = masked_exp.iter().sum();

            for i in 0..logits.len() {
                let p_cond = if allowed[i] { p_unmasked[i] / accept_mass } else { 0.0 };
                let p_masked = masked_exp[i] / sum_masked;
                assert!(
                    (p_cond - p_masked).abs() < 1e-12,
                    "token {i} temp {temp}: cond={p_cond} vs masked={p_masked}"
                );
            }
        }
    }
}
