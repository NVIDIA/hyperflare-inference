/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Native Rust byte-level BPE pre-tokenizer and lock-free encoder.
//!
//! At tokenizer load time, [`FastByteLevelBpe::try_from_json_bytes`] inspects both the parsed
//! `tokenizer.json` document and the live [`Tokenizer`] state. Activation is purely structural:
//! it succeeds when the tokenizer uses a no-op normalizer, the 3-stage `Split(Isolated)` +
//! `ByteLevel(add_prefix_space=false, use_regex=false)` pre-tokenizer sequence, a no-op or
//! `ByteLevel(trim_offsets=false)` post-processor, a standard `BPE` model (supporting both
//! `ignore_merges=false` and `ignore_merges=true`, without dropout, `unk_token`, affixes,
//! `fuse_unk`, or `byte_fallback`), and plain exact-match added tokens (`lstrip=false`,
//! `rstrip=false`, `single_word=false`). Any other tokenizer structure returns `None` and falls
//! back to the reference `tokenizers` crate.
//!
//! When active, encoding runs:
//! 1. Exact `LeftmostLongest` non-normalized and normalized added-token byte-trie scanning.
//! 2. A single-pass zero-allocation ASCII-fast-path UTF-8 state machine matching the 3-stage
//!    `Split(Isolated)` + `ByteLevel` mapping using Oniguruma 69.9.3 Unicode property tables in
//!    [`super::fast_bpe_unicode`].
//! 3. A read-only flat open-addressed BPE merge table (plus an optional whole-word raw-byte table
//!    when `ignore_merges=true`) paired with a lock-free `thread_local!` direct-mapped piece
//!    cache and hybrid stack/heap BPE merge loops.

use std::cell::RefCell;
use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap, HashSet};
use std::sync::atomic::{AtomicU64, Ordering};

use serde_json::Value as Json;
use tokenizers::{
    ModelWrapper, NormalizerWrapper, PreTokenizerWrapper, SplitDelimiterBehavior, Tokenizer,
    pre_tokenizers::split::SplitPattern,
    processors::PostProcessorWrapper,
};

use super::fast_bpe_unicode::{
    ASCII_CLASS, CLS_LETTER, CLS_MARK, CLS_NUM, CLS_PUNCT_SYM, CLS_SPACE, classify_non_ascii,
    is_cjk_kana,
};

const REGEX_NUM_1_TO_3: &str = r"\p{N}{1,3}";
const REGEX_CJK_KANA: &str = "[\u{4e00}-\u{9fa5}\u{3040}-\u{309f}\u{30a0}-\u{30ff}]+";
const REGEX_WORD_PUNCT_WS: &str = concat!(
    r##"[!"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~][A-Za-z]+|"##,
    "[^\r\n\\p{L}\\p{P}\\p{S}]?[\\p{L}\\p{M}]+|",
    " ?[\\p{P}\\p{S}]+[\r\n]*|",
    "\\s*[\r\n]+|\\s+(?!\\S)|\\s+"
);

static NEXT_INSTANCE_ID: AtomicU64 = AtomicU64::new(1);

const PAIR_EMPTY_KEY: u64 = u64::MAX;

#[repr(C)]
#[derive(Clone, Copy)]
struct PairSlot {
    key: u64,
    rank: u32,
    merged_id: u32,
}

struct FlatPairTable {
    slots: Box<[PairSlot]>,
    mask: usize,
    shift: u32,
}

impl FlatPairTable {
    fn build(entries: &[(u32, u32, u32, u32)]) -> Self {
        // Target <= 25% load factor for low average probe counts in L2/L3 cache.
        let min_cap = entries.len().saturating_mul(4).max(16);
        let cap = min_cap.next_power_of_two();
        let mask = cap - 1;
        let shift = 64 - cap.trailing_zeros();
        let mut slots = vec![
            PairSlot {
                key: PAIR_EMPTY_KEY,
                rank: 0,
                merged_id: 0,
            };
            cap
        ]
        .into_boxed_slice();
        for &(a, b, rank, merged_id) in entries {
            let key = ((a as u64) << 32) | (b as u64);
            debug_assert_ne!(key, PAIR_EMPTY_KEY);
            let mut idx = Self::hash_idx(key, shift, mask);
            loop {
                if slots[idx].key == PAIR_EMPTY_KEY || slots[idx].key == key {
                    slots[idx] = PairSlot {
                        key,
                        rank,
                        merged_id,
                    };
                    break;
                }
                idx = (idx + 1) & mask;
            }
        }
        Self { slots, mask, shift }
    }

    #[inline(always)]
    fn hash_idx(key: u64, shift: u32, mask: usize) -> usize {
        (key.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> shift) as usize & mask
    }

    #[inline(always)]
    fn get(&self, a: u32, b: u32) -> Option<(u32, u32)> {
        let key = ((a as u64) << 32) | (b as u64);
        let mut idx = Self::hash_idx(key, self.shift, self.mask);
        loop {
            // SAFETY: `idx` is masked by `self.mask == self.slots.len() - 1`.
            let slot = unsafe { *self.slots.get_unchecked(idx) };
            if slot.key == key {
                return Some((slot.rank, slot.merged_id));
            }
            if slot.key == PAIR_EMPTY_KEY {
                return None;
            }
            idx = (idx + 1) & self.mask;
        }
    }
}

/// Direct whole-piece raw-byte lookup table built only when `BPE.ignore_merges == true`.
struct WholeWordVocab {
    entries: HashMap<Box<[u8]>, u32>,
    max_len: usize,
}

impl WholeWordVocab {
    #[inline]
    fn get(&self, bytes: &[u8]) -> Option<u32> {
        if bytes.len() > self.max_len {
            return None;
        }
        self.entries.get(bytes).copied()
    }
}

struct TrieNode {
    value: Option<u32>,
    edges: Vec<(u8, u32)>,
}

/// Exact `LeftmostLongest` byte-trie matcher mirroring `tokenizers`'s `DoubleArrayAhoCorasick`.
struct AddedTokenMatcher {
    first_byte: [bool; 256],
    first_byte_list: Vec<u8>,
    root_edges: [u32; 256],
    nodes: Vec<TrieNode>,
    has_newline: bool,
    has_space: bool,
    has_ascii_whitespace: bool,
    max_len: usize,
}

impl AddedTokenMatcher {
    /// Builds a matcher from `(content, id)` pairs.
    ///
    /// Returns `Ok(None)` when `tokens` is empty, `Err(())` if any token is empty or two entries
    /// share the same `content` with conflicting IDs.
    fn build(tokens: &[(&str, u32)]) -> Result<Option<Self>, ()> {
        if tokens.is_empty() {
            return Ok(None);
        }
        let mut seen: HashMap<&str, u32> = HashMap::with_capacity(tokens.len());
        let mut first_byte = [false; 256];
        let mut root_edges = [0u32; 256];
        let mut nodes = vec![TrieNode {
            value: None,
            edges: Vec::new(),
        }];
        let mut has_newline = false;
        let mut has_space = false;
        let mut has_ascii_whitespace = false;
        let mut max_len = 0usize;
        for &(content, id) in tokens {
            let bytes = content.as_bytes();
            if bytes.is_empty() {
                return Err(());
            }
            if let Some(prev) = seen.insert(content, id)
                && prev != id
            {
                return Err(());
            }
            max_len = max_len.max(bytes.len());
            if bytes.contains(&b'\n') || bytes.contains(&b'\r') {
                has_newline = true;
            }
            if bytes.contains(&b' ') {
                has_space = true;
            }
            if bytes.iter().any(u8::is_ascii_whitespace) {
                has_ascii_whitespace = true;
            }
            let b0 = bytes[0];
            first_byte[b0 as usize] = true;
            let mut cur = if root_edges[b0 as usize] != 0 {
                root_edges[b0 as usize] as usize
            } else {
                let next_idx = u32::try_from(nodes.len()).map_err(|_| ())?;
                nodes.push(TrieNode {
                    value: None,
                    edges: Vec::new(),
                });
                root_edges[b0 as usize] = next_idx;
                next_idx as usize
            };
            for &b in &bytes[1..] {
                let next = match nodes[cur].edges.binary_search_by_key(&b, |&(eb, _)| eb) {
                    Ok(pos) => nodes[cur].edges[pos].1 as usize,
                    Err(pos) => {
                        let next_idx = u32::try_from(nodes.len()).map_err(|_| ())?;
                        nodes.push(TrieNode {
                            value: None,
                            edges: Vec::new(),
                        });
                        nodes[cur].edges.insert(pos, (b, next_idx));
                        next_idx as usize
                    }
                };
                cur = next;
            }
            nodes[cur].value = Some(id);
        }
        let first_byte_list: Vec<u8> = (0u8..=255)
            .filter(|&b| first_byte[b as usize])
            .collect();
        if first_byte_list.is_empty() {
            return Ok(None);
        }
        Ok(Some(Self {
            first_byte,
            first_byte_list,
            root_edges,
            nodes,
            has_newline,
            has_space,
            has_ascii_whitespace,
            max_len,
        }))
    }

    #[inline]
    fn find_next(&self, bytes: &[u8], mut pos: usize) -> Option<(usize, usize, u32)> {
        let len = bytes.len();
        while pos < len {
            // Fast skip to the next possible lead byte (added vocabularies typically use 1-2).
            match self.first_byte_list.as_slice() {
                [b0] => {
                    let b0 = *b0;
                    while pos < len && bytes[pos] != b0 {
                        pos += 1;
                    }
                }
                [b0, b1] => {
                    let (b0, b1) = (*b0, *b1);
                    while pos < len && bytes[pos] != b0 && bytes[pos] != b1 {
                        pos += 1;
                    }
                }
                _ => {
                    while pos < len && !self.first_byte[bytes[pos] as usize] {
                        pos += 1;
                    }
                }
            }
            if pos >= len {
                return None;
            }
            let mut cur = self.root_edges[bytes[pos] as usize] as usize;
            let mut best: Option<(usize, u32)> = self.nodes[cur].value.map(|id| (pos + 1, id));
            let mut k = pos + 1;
            while k < len {
                let b = bytes[k];
                let edges = &self.nodes[cur].edges;
                let found = if edges.len() <= 8 {
                    edges.iter().find(|&&(eb, _)| eb == b).map(|&(_, next)| next)
                } else {
                    edges
                        .binary_search_by_key(&b, |&(eb, _)| eb)
                        .ok()
                        .map(|idx| edges[idx].1)
                };
                let Some(next) = found else {
                    break;
                };
                cur = next as usize;
                k += 1;
                if let Some(id) = self.nodes[cur].value {
                    best = Some((k, id));
                }
            }
            if let Some((end, id)) = best {
                return Some((pos, end, id));
            }
            pos += 1;
        }
        None
    }
}

const PIECE_CACHE_BITS: usize = 10; // 1024 direct-mapped 64-byte slots per thread (64 KiB, L2-resident, below mmap threshold)
const PIECE_CACHE_SIZE: usize = 1 << PIECE_CACHE_BITS;
const PIECE_CACHE_MASK: usize = PIECE_CACHE_SIZE - 1;
const PIECE_CACHE_MAX_KEY_LEN: usize = 22;
const PIECE_CACHE_MAX_OUT_LEN: usize = 8;

#[repr(C, align(64))]
#[derive(Clone, Copy)]
struct PieceCacheSlot {
    tok_id: u64,
    out: [u32; PIECE_CACHE_MAX_OUT_LEN],
    key: [u8; PIECE_CACHE_MAX_KEY_LEN],
    key_len: u8,
    out_len: u8,
}

const _: () = assert!(std::mem::size_of::<PieceCacheSlot>() == 64);

impl Default for PieceCacheSlot {
    fn default() -> Self {
        Self {
            tok_id: 0,
            out: [0; PIECE_CACHE_MAX_OUT_LEN],
            key: [0; PIECE_CACHE_MAX_KEY_LEN],
            key_len: 0,
            out_len: 0,
        }
    }
}

struct ThreadPieceCache {
    slots: Box<[PieceCacheSlot]>,
}

impl ThreadPieceCache {
    fn new() -> Self {
        Self {
            slots: vec![PieceCacheSlot::default(); PIECE_CACHE_SIZE].into_boxed_slice(),
        }
    }
}

thread_local! {
    static PIECE_CACHE: RefCell<ThreadPieceCache> = RefCell::new(ThreadPieceCache::new());
}

#[inline(always)]
fn hash_short_piece(bytes: &[u8]) -> usize {
    // Fast word-granularity mixer for 2..=22 byte pieces.
    let mut h: u64 = (bytes.len() as u64).wrapping_mul(0x517C_C1B7_2722_0A95);
    let mut i = 0usize;
    let len = bytes.len();
    while i + 8 <= len {
        let word = u64::from_ne_bytes(bytes[i..i + 8].try_into().unwrap());
        h = (h.rotate_left(5) ^ word).wrapping_mul(0x517C_C1B7_2722_0A95);
        i += 8;
    }
    if i + 4 <= len {
        let word = u32::from_ne_bytes(bytes[i..i + 4].try_into().unwrap()) as u64;
        h = (h.rotate_left(5) ^ word).wrapping_mul(0x517C_C1B7_2722_0A95);
        i += 4;
    }
    while i < len {
        h = (h.rotate_left(5) ^ bytes[i] as u64).wrapping_mul(0x517C_C1B7_2722_0A95);
        i += 1;
    }
    ((h ^ (h >> 32)) as usize) & PIECE_CACHE_MASK
}

fn gpt2_byte_to_char() -> [char; 256] {
    let mut map = ['\0'; 256];
    let mut mapped = [false; 256];
    for b in b'!'..=b'~' {
        map[b as usize] = b as char;
        mapped[b as usize] = true;
    }
    for b in 0xA1u8..=0xACu8 {
        map[b as usize] = b as char;
        mapped[b as usize] = true;
    }
    for b in 0xAEu8..=0xFFu8 {
        map[b as usize] = b as char;
        mapped[b as usize] = true;
    }
    let mut extra = 0u32;
    for b in 0..256usize {
        if !mapped[b] {
            map[b] = char::from_u32(256 + extra).unwrap();
            extra += 1;
        }
    }
    map
}

/// Decodes one UTF-8 scalar value and its byte length starting at `bytes[i]`.
///
/// # Safety
/// `bytes` must be valid UTF-8 and `i < bytes.len()` must lie on a UTF-8 character boundary.
#[inline(always)]
unsafe fn decode_utf8_char(bytes: &[u8], i: usize) -> (u32, usize) {
    // SAFETY: caller guarantees `i < bytes.len()` on a valid UTF-8 character boundary.
    let b0 = unsafe { *bytes.get_unchecked(i) };
    if b0 < 0x80 {
        return (b0 as u32, 1);
    }
    if b0 < 0xE0 {
        // SAFETY: valid UTF-8 2-byte lead byte (`0xC2..=0xDF`) guarantees `i + 1 < bytes.len()`.
        let b1 = unsafe { *bytes.get_unchecked(i + 1) };
        let cp = (((b0 & 0x1F) as u32) << 6) | ((b1 & 0x3F) as u32);
        return (cp, 2);
    }
    if b0 < 0xF0 {
        // SAFETY: valid UTF-8 3-byte lead byte (`0xE0..=0xEF`) guarantees `i + 2 < bytes.len()`.
        let (b1, b2) = unsafe { (*bytes.get_unchecked(i + 1), *bytes.get_unchecked(i + 2)) };
        let cp =
            (((b0 & 0x0F) as u32) << 12) | (((b1 & 0x3F) as u32) << 6) | ((b2 & 0x3F) as u32);
        return (cp, 3);
    }
    // SAFETY: valid UTF-8 4-byte lead byte (`0xF0..=0xF4`) guarantees `i + 3 < bytes.len()`.
    let (b1, b2, b3) = unsafe {
        (
            *bytes.get_unchecked(i + 1),
            *bytes.get_unchecked(i + 2),
            *bytes.get_unchecked(i + 3),
        )
    };
    let cp = (((b0 & 0x07) as u32) << 18)
        | (((b1 & 0x3F) as u32) << 12)
        | (((b2 & 0x3F) as u32) << 6)
        | ((b3 & 0x3F) as u32);
    (cp, 4)
}

/// Decodes and classifies one UTF-8 scalar value starting at `bytes[i]`.
///
/// # Safety
/// `bytes` must be valid UTF-8 and `i < bytes.len()` must lie on a UTF-8 character boundary.
#[inline(always)]
unsafe fn classify_at(bytes: &[u8], i: usize) -> (u32, usize, u8) {
    // SAFETY: caller guarantees `i < bytes.len()` on a valid UTF-8 character boundary.
    let b0 = unsafe { *bytes.get_unchecked(i) };
    if b0 < 0x80 {
        return (b0 as u32, 1, ASCII_CLASS[b0 as usize]);
    }
    // SAFETY: same precondition as `classify_at`.
    let (cp, len) = unsafe { decode_utf8_char(bytes, i) };
    (cp, len, classify_non_ascii(cp))
}

/// Returns whether `i` lies at end-of-input or at a Stage 1/2 subspan boundary.
///
/// # Safety
/// `bytes` must be valid UTF-8 and `i` must either equal `bytes.len()` or lie on a UTF-8
/// character boundary (`i < bytes.len()`).
#[inline(always)]
unsafe fn is_subspan_boundary(bytes: &[u8], i: usize) -> bool {
    if i >= bytes.len() {
        return true;
    }
    let b0 = bytes[i];
    if b0 < 0x80 {
        return ASCII_CLASS[b0 as usize] == CLS_NUM;
    }
    // SAFETY: `i < bytes.len()` and caller guarantees `i` is a valid UTF-8 character boundary.
    let (cp, _) = unsafe { decode_utf8_char(bytes, i) };
    is_cjk_kana(cp) || classify_non_ascii(cp) == CLS_NUM
}

/// Native byte-level BPE encoder supporting full (with added tokens) and ordinary (without added
/// tokens) encoding with bit-exact ID and byte-offset parity against `tokenizers`.
pub(super) struct FastByteLevelBpe {
    instance_id: u64,
    byte_to_id: [u32; 256],
    merges: FlatPairTable,
    whole_word_vocab: Option<WholeWordVocab>,
    token_byte_len: Box<[u16]>,
    non_normalized_added: Option<AddedTokenMatcher>,
    normalized_added: Option<AddedTokenMatcher>,
    added_has_newline: bool,
    added_has_space: bool,
    added_has_ascii_whitespace: bool,
    max_added_len: usize,
}

impl FastByteLevelBpe {
    /// Inspects `json_bytes` and the live `tokenizer` (after truncation/padding are cleared and
    /// offset preservation is applied). Returns `Some` only when the tokenizer structure matches
    /// every invariant required for exact parity; returns `None` to fall back to `tokenizers`.
    pub(super) fn try_from_json_bytes(json_bytes: &[u8], tokenizer: &Tokenizer) -> Option<Self> {
        if tokenizer.get_encode_special_tokens()
            || tokenizer.get_truncation().is_some()
            || tokenizer.get_padding().is_some()
        {
            return None;
        }
        // Live normalizer must be a no-op.
        match tokenizer.get_normalizer() {
            None => {}
            Some(NormalizerWrapper::Sequence(seq)) if seq.as_ref().is_empty() => {}
            _ => return None,
        }
        // Live post-processor must be absent or ByteLevel with trim_offsets == false.
        if let Some(pp) = tokenizer.get_post_processor() {
            match pp {
                PostProcessorWrapper::ByteLevel(bl) if !bl.trim_offsets => {}
                _ => return None,
            }
        }
        // Live pre-tokenizer must be a 4-stage Sequence: 3 exact Split(Isolated, invert=false)
        // regex stages + ByteLevel(add_prefix_space=false, use_regex=false).
        match tokenizer.get_pre_tokenizer() {
            Some(PreTokenizerWrapper::Sequence(seq)) => {
                let stages = seq.as_ref();
                let check_live_split = |stage: &PreTokenizerWrapper, expected: &str| -> bool {
                    matches!(
                        stage,
                        PreTokenizerWrapper::Split(s)
                            if s.behavior == SplitDelimiterBehavior::Isolated
                                && !s.invert
                                && matches!(&s.pattern, SplitPattern::Regex(pat) if pat == expected)
                    )
                };
                if stages.len() != 4
                    || !check_live_split(&stages[0], REGEX_NUM_1_TO_3)
                    || !check_live_split(&stages[1], REGEX_CJK_KANA)
                    || !check_live_split(&stages[2], REGEX_WORD_PUNCT_WS)
                    || !matches!(
                        &stages[3],
                        PreTokenizerWrapper::ByteLevel(bl)
                            if !bl.add_prefix_space && !bl.use_regex
                    )
                {
                    return None;
                }
            }
            _ => return None,
        }
        // Live model must be standard BPE without dropout, unk, affixes, fuse_unk, or byte_fallback.
        let ModelWrapper::BPE(live_bpe) = tokenizer.get_model() else {
            return None;
        };
        if live_bpe.dropout.is_some()
            || live_bpe.unk_token.is_some()
            || live_bpe.continuing_subword_prefix.is_some()
            || live_bpe.end_of_word_suffix.is_some()
            || live_bpe.fuse_unk
            || live_bpe.byte_fallback
        {
            return None;
        }

        let root: Json = serde_json::from_slice(json_bytes).ok()?;
        let obj = root.as_object()?;

        // 1. JSON normalizer must be absent/null or empty Sequence, and JSON post_processor must
        //    be absent/null or ByteLevel (trim_offsets is verified on the live tokenizer above).
        match obj.get("normalizer") {
            None | Some(Json::Null) => {}
            Some(Json::Object(norm)) => {
                if norm.get("type").and_then(Json::as_str) != Some("Sequence") {
                    return None;
                }
                let list = norm.get("normalizers").and_then(Json::as_array)?;
                if !list.is_empty() {
                    return None;
                }
            }
            _ => return None,
        }
        match obj.get("post_processor") {
            None | Some(Json::Null) => {}
            Some(Json::Object(pp)) => {
                if pp.get("type").and_then(Json::as_str) != Some("ByteLevel") {
                    return None;
                }
            }
            _ => return None,
        }

        // 2. JSON pre-tokenizer must match the supported 3-stage Split(Isolated) + ByteLevel pipeline.
        let pre = obj.get("pre_tokenizer")?.as_object()?;
        if pre.get("type").and_then(Json::as_str) != Some("Sequence") {
            return None;
        }
        let stages = pre.get("pretokenizers")?.as_array()?;
        if stages.len() != 4 {
            return None;
        }
        let check_split = |stage: &Json, expected_regex: &str| -> Option<()> {
            let s = stage.as_object()?;
            if s.get("type").and_then(Json::as_str) != Some("Split")
                || s.get("behavior").and_then(Json::as_str) != Some("Isolated")
                || s.get("invert").and_then(Json::as_bool) != Some(false)
            {
                return None;
            }
            let pat = s.get("pattern")?.as_object()?;
            if pat.get("Regex").and_then(Json::as_str) != Some(expected_regex) {
                return None;
            }
            Some(())
        };
        check_split(&stages[0], REGEX_NUM_1_TO_3)?;
        check_split(&stages[1], REGEX_CJK_KANA)?;
        check_split(&stages[2], REGEX_WORD_PUNCT_WS)?;

        let bl = stages[3].as_object()?;
        if bl.get("type").and_then(Json::as_str) != Some("ByteLevel")
            || bl.get("add_prefix_space").and_then(Json::as_bool) != Some(false)
            || bl.get("use_regex").and_then(Json::as_bool) != Some(false)
        {
            return None;
        }

        // 3. JSON model must be plain ByteLevel BPE and agree with the live BPE flags.
        let model = obj.get("model")?.as_object()?;
        if model.get("type").and_then(Json::as_str) != Some("BPE") {
            return None;
        }
        let opt_bool = |key: &str| -> Option<bool> {
            match model.get(key) {
                None | Some(Json::Null) => Some(false),
                Some(Json::Bool(v)) => Some(*v),
                _ => None,
            }
        };
        if !matches!(model.get("dropout"), None | Some(Json::Null))
            || !matches!(model.get("unk_token"), None | Some(Json::Null))
            || !matches!(model.get("continuing_subword_prefix"), None | Some(Json::Null))
            || !matches!(model.get("end_of_word_suffix"), None | Some(Json::Null))
            || opt_bool("fuse_unk")?
            || opt_bool("byte_fallback")?
        {
            return None;
        }
        let ignore_merges = opt_bool("ignore_merges")?;
        if ignore_merges != live_bpe.ignore_merges {
            return None;
        }

        let vocab_obj = model.get("vocab")?.as_object()?;
        if vocab_obj.len() < 256 {
            return None;
        }
        let mut vocab: HashMap<&str, u32> = HashMap::with_capacity(vocab_obj.len());
        let mut max_vocab_id = 0u32;
        for (tok, val) in vocab_obj {
            let id = u32::try_from(val.as_u64()?).ok()?;
            if id == u32::MAX {
                return None;
            }
            max_vocab_id = max_vocab_id.max(id);
            vocab.insert(tok.as_str(), id);
        }
        // Reject sparse/hostile vocab IDs so the flat length table stays proportional to vocab size.
        let max_allowed_id = vocab_obj.len().saturating_mul(4).max(65_536);
        if (max_vocab_id as usize) > max_allowed_id {
            return None;
        }
        let mut seen_ids = HashSet::with_capacity(vocab.len());
        let mut token_byte_len = vec![0u16; max_vocab_id as usize + 1].into_boxed_slice();
        for (&tok, &id) in &vocab {
            if !seen_ids.insert(id) {
                return None;
            }
            let byte_len = u16::try_from(tok.chars().count()).ok()?;
            token_byte_len[id as usize] = byte_len;
        }

        // Verify all 256 GPT-2 ByteLevel single-byte symbols exist in vocab.
        let b2c = gpt2_byte_to_char();
        let mut byte_to_id = [0u32; 256];
        let mut char_buf = [0u8; 4];
        for b in 0..256usize {
            let s = b2c[b].encode_utf8(&mut char_buf);
            byte_to_id[b] = *vocab.get(s)?;
        }

        // When `ignore_merges == true`, build an exact raw-byte lookup for multi-byte vocab words.
        let whole_word_vocab = if ignore_merges {
            let mut char_to_byte: HashMap<char, u8> = HashMap::with_capacity(256);
            for (b, &ch) in b2c.iter().enumerate() {
                char_to_byte.insert(ch, b as u8);
            }
            let mut entries: HashMap<Box<[u8]>, u32> = HashMap::with_capacity(vocab.len());
            let mut max_len = 0usize;
            let mut raw_buf = Vec::with_capacity(64);
            for (&tok, &id) in &vocab {
                raw_buf.clear();
                let mut all_byte_level = true;
                for ch in tok.chars() {
                    if let Some(&byte) = char_to_byte.get(&ch) {
                        raw_buf.push(byte);
                    } else {
                        all_byte_level = false;
                        break;
                    }
                }
                if all_byte_level && raw_buf.len() >= 2 {
                    max_len = max_len.max(raw_buf.len());
                    entries.insert(raw_buf.as_slice().into(), id);
                }
            }
            Some(WholeWordVocab { entries, max_len })
        } else {
            None
        };

        // Parse merges (supports both legacy `"a b"` strings and `["a", "b"]` arrays).
        // Mirror `tokenizers::models::bpe::convert_merges_to_hashmap`: legacy string entries
        // starting with `"#version"` are filtered out before rank assignment, while tuple-array
        // entries are preserved verbatim.
        let merges_arr = model.get("merges")?.as_array()?;
        let mut merge_entries = Vec::with_capacity(merges_arr.len());
        let mut merged_buf = String::with_capacity(64);
        let mut rank = 0u32;
        for entry in merges_arr {
            let (left, right) = match entry {
                Json::String(s) => {
                    if s.starts_with("#version") {
                        continue;
                    }
                    let (a, b) = s.split_once(' ')?;
                    if b.contains(' ') {
                        return None;
                    }
                    (a, b)
                }
                Json::Array(pair) if pair.len() == 2 => (pair[0].as_str()?, pair[1].as_str()?),
                _ => return None,
            };
            if rank == u32::MAX {
                return None;
            }
            let id_a = *vocab.get(left)?;
            let id_b = *vocab.get(right)?;
            merged_buf.clear();
            merged_buf.push_str(left);
            merged_buf.push_str(right);
            let merged_id = *vocab.get(merged_buf.as_str())?;
            merge_entries.push((id_a, id_b, rank, merged_id));
            rank += 1;
        }
        let merges = FlatPairTable::build(&merge_entries);

        // 4. Reject unsupported added-token flags in JSON and build exact matchers from the
        //    authoritative live `Tokenizer` added vocabulary.
        if let Some(added) = obj.get("added_tokens") {
            let added_arr = added.as_array()?;
            for item in added_arr {
                let t = item.as_object()?;
                if t.get("lstrip").and_then(Json::as_bool).unwrap_or(false)
                    || t.get("rstrip").and_then(Json::as_bool).unwrap_or(false)
                    || t.get("single_word").and_then(Json::as_bool).unwrap_or(false)
                {
                    return None;
                }
            }
        }
        let live_added = tokenizer.get_added_vocabulary().get_added_tokens_decoder();
        let mut non_norm_pairs: Vec<(&str, u32)> = Vec::new();
        let mut norm_pairs: Vec<(&str, u32)> = Vec::new();
        for (&id, token) in live_added {
            if token.lstrip || token.rstrip || token.single_word {
                return None;
            }
            if token.normalized {
                norm_pairs.push((token.content.as_str(), id));
            } else {
                non_norm_pairs.push((token.content.as_str(), id));
            }
        }
        let non_normalized_added = AddedTokenMatcher::build(&non_norm_pairs).ok()?;
        let normalized_added = AddedTokenMatcher::build(&norm_pairs).ok()?;
        let added_has_newline = non_normalized_added
            .as_ref()
            .is_some_and(|m| m.has_newline)
            || normalized_added.as_ref().is_some_and(|m| m.has_newline);
        let added_has_space = non_normalized_added.as_ref().is_some_and(|m| m.has_space)
            || normalized_added.as_ref().is_some_and(|m| m.has_space);
        let added_has_ascii_whitespace = non_normalized_added
            .as_ref()
            .is_some_and(|m| m.has_ascii_whitespace)
            || normalized_added
                .as_ref()
                .is_some_and(|m| m.has_ascii_whitespace);
        let max_added_len = non_normalized_added
            .as_ref()
            .map_or(0, |m| m.max_len)
            .max(normalized_added.as_ref().map_or(0, |m| m.max_len));

        Some(Self {
            instance_id: NEXT_INSTANCE_ID.fetch_add(1, Ordering::Relaxed),
            byte_to_id,
            merges,
            whole_word_vocab,
            token_byte_len,
            non_normalized_added,
            normalized_added,
            added_has_newline,
            added_has_space,
            added_has_ascii_whitespace,
            max_added_len,
        })
    }

    /// Returns whether splitting `text` at `cut` is provably zero-straddle without verification.
    #[inline]
    pub(super) fn is_provably_safe_cut(
        &self,
        text: &str,
        cut: usize,
        allow_added: bool,
    ) -> bool {
        let bytes = text.as_bytes();
        if cut == 0 || cut >= bytes.len() || !text.is_char_boundary(cut) {
            return false;
        }
        // Proof 1: Right after `\n` followed by non-whitespace (`CLS_SPACE` covers `\r`, `\n`,
        // ASCII whitespace, and Unicode `\s` so `\s*[\r\n]+` cannot bridge across `cut` into a
        // whitespace-only line such as `\n    \n`, `\n\t\n`, or `\n \r\n`); safe for added tokens
        // when none contain `\r` or `\n`.
        if bytes[cut - 1] == b'\n'
            // SAFETY: `cut < bytes.len()` and `text.is_char_boundary(cut)` checked above.
            && unsafe { classify_at(bytes, cut) }.2 != CLS_SPACE
            && (!allow_added || !self.added_has_newline)
        {
            return true;
        }
        // Proof 2 (single-line fallback): Between an ASCII letter and an ASCII space: Stage 3
        // Alt 1/2 always terminates before `' '`, and `' '` cannot merge backwards; safe for
        // added tokens when none contain `' '`.
        if bytes[cut - 1].is_ascii_alphabetic()
            && bytes[cut] == b' '
            && (!allow_added || !self.added_has_space)
        {
            return true;
        }
        false
    }

    #[inline]
    pub(super) fn added_has_ascii_whitespace(&self) -> bool {
        self.added_has_ascii_whitespace
    }

    pub(super) fn max_added_len(&self) -> usize {
        self.max_added_len
    }

    /// Encodes `text` (shifting byte offsets by `base_offset` when `need_offsets` is true).
    /// When `allow_added` is `false`, mirrors encoding with an empty added vocabulary.
    pub(super) fn encode_into(
        &self,
        text: &str,
        base_offset: usize,
        allow_added: bool,
        need_offsets: bool,
        ids_out: &mut Vec<u32>,
        offsets_out: &mut Vec<(usize, usize)>,
    ) {
        if text.is_empty() {
            return;
        }
        let est = (text.len() / 3).max(8);
        ids_out.reserve(est);
        if need_offsets {
            offsets_out.reserve(est);
        }
        PIECE_CACHE.with(|cell| {
            let mut cache = cell.borrow_mut();
            if !allow_added {
                self.pretokenize_and_encode(
                    text,
                    base_offset,
                    need_offsets,
                    &mut cache,
                    ids_out,
                    offsets_out,
                );
            } else {
                self.encode_with_added(
                    text,
                    base_offset,
                    need_offsets,
                    &mut cache,
                    ids_out,
                    offsets_out,
                );
            }
        });
    }

    pub(super) fn encode(
        &self,
        text: &str,
        allow_added: bool,
        need_offsets: bool,
    ) -> (Vec<u32>, Vec<(usize, usize)>) {
        let mut ids = Vec::new();
        let mut offsets = Vec::new();
        self.encode_into(text, 0, allow_added, need_offsets, &mut ids, &mut offsets);
        (ids, offsets)
    }

    fn encode_with_added(
        &self,
        text: &str,
        base_offset: usize,
        need_offsets: bool,
        cache: &mut ThreadPieceCache,
        ids_out: &mut Vec<u32>,
        offsets_out: &mut Vec<(usize, usize)>,
    ) {
        let Some(non_norm) = self.non_normalized_added.as_ref() else {
            self.encode_with_normalized_added(
                text,
                base_offset,
                need_offsets,
                cache,
                ids_out,
                offsets_out,
            );
            return;
        };
        let bytes = text.as_bytes();
        let mut cursor = 0usize;
        while cursor < bytes.len() {
            if let Some((start, end, id)) = non_norm.find_next(bytes, cursor) {
                if start > cursor {
                    self.encode_with_normalized_added(
                        &text[cursor..start],
                        base_offset + cursor,
                        need_offsets,
                        cache,
                        ids_out,
                        offsets_out,
                    );
                }
                ids_out.push(id);
                if need_offsets {
                    offsets_out.push((base_offset + start, base_offset + end));
                }
                cursor = end;
            } else {
                self.encode_with_normalized_added(
                    &text[cursor..],
                    base_offset + cursor,
                    need_offsets,
                    cache,
                    ids_out,
                    offsets_out,
                );
                break;
            }
        }
    }

    fn encode_with_normalized_added(
        &self,
        text: &str,
        base_offset: usize,
        need_offsets: bool,
        cache: &mut ThreadPieceCache,
        ids_out: &mut Vec<u32>,
        offsets_out: &mut Vec<(usize, usize)>,
    ) {
        let Some(norm) = self.normalized_added.as_ref() else {
            self.pretokenize_and_encode(
                text,
                base_offset,
                need_offsets,
                cache,
                ids_out,
                offsets_out,
            );
            return;
        };
        let bytes = text.as_bytes();
        let mut cursor = 0usize;
        while cursor < bytes.len() {
            if let Some((start, end, id)) = norm.find_next(bytes, cursor) {
                if start > cursor {
                    self.pretokenize_and_encode(
                        &text[cursor..start],
                        base_offset + cursor,
                        need_offsets,
                        cache,
                        ids_out,
                        offsets_out,
                    );
                }
                ids_out.push(id);
                if need_offsets {
                    offsets_out.push((base_offset + start, base_offset + end));
                }
                cursor = end;
            } else {
                self.pretokenize_and_encode(
                    &text[cursor..],
                    base_offset + cursor,
                    need_offsets,
                    cache,
                    ids_out,
                    offsets_out,
                );
                break;
            }
        }
    }

    /// Single-pass zero-allocation state machine reproducing the 3 sequential `Split(Isolated)`
    /// regex stages feeding directly into ByteLevel BPE.
    fn pretokenize_and_encode(
        &self,
        text: &str,
        base_offset: usize,
        need_offsets: bool,
        cache: &mut ThreadPieceCache,
        ids_out: &mut Vec<u32>,
        offsets_out: &mut Vec<(usize, usize)>,
    ) {
        let bytes = text.as_bytes();
        let len = bytes.len();
        let mut i = 0usize;
        let mut gap_start = usize::MAX;

        macro_rules! flush_gap {
            ($end:expr) => {
                if gap_start != usize::MAX {
                    self.encode_piece(
                        &text[gap_start..$end],
                        base_offset + gap_start,
                        need_offsets,
                        cache,
                        ids_out,
                        offsets_out,
                    );
                    gap_start = usize::MAX;
                }
            };
        }

        while i < len {
            let b0 = bytes[i];

            // === Fast ASCII path ===
            if b0 < 0x80 {
                let cls0 = ASCII_CLASS[b0 as usize];
                match cls0 {
                    // Stage 1: `\p{N}{1,3}`
                    CLS_NUM => {
                        flush_gap!(i);
                        let start = i;
                        let mut count = 1usize;
                        i += 1;
                        while count < 3 && i < len {
                            let nb = bytes[i];
                            if nb < 0x80 {
                                if ASCII_CLASS[nb as usize] != CLS_NUM {
                                    break;
                                }
                                i += 1;
                                count += 1;
                            } else {
                                // SAFETY: `bytes` is valid UTF-8, `i < len`, on a char boundary.
                                let (ncp, nlen) = unsafe { decode_utf8_char(bytes, i) };
                                if classify_non_ascii(ncp) != CLS_NUM {
                                    break;
                                }
                                i += nlen;
                                count += 1;
                            }
                        }
                        self.encode_piece(
                            &text[start..i],
                            base_offset + start,
                            need_offsets,
                            cache,
                            ids_out,
                            offsets_out,
                        );
                        continue;
                    }
                    // Stage 3 Alt 2a: `[\p{L}\p{M}]+` starting with ASCII letter
                    CLS_LETTER => {
                        flush_gap!(i);
                        let start = i;
                        i += 1;
                        i = Self::consume_letters_and_marks(bytes, i, true);
                        self.encode_piece(
                            &text[start..i],
                            base_offset + start,
                            need_offsets,
                            cache,
                            ids_out,
                            offsets_out,
                        );
                        continue;
                    }
                    // Stage 3 Alt 1 (`[ASCII_PUNCT][A-Za-z]+`) or Alt 3a (`[\p{P}\p{S}]+[\r\n]*`)
                    CLS_PUNCT_SYM => {
                        flush_gap!(i);
                        let start = i;
                        if i + 1 < len && bytes[i + 1].is_ascii_alphabetic() {
                            i += 2;
                            while i < len && bytes[i].is_ascii_alphabetic() {
                                i += 1;
                            }
                        } else {
                            i += 1;
                            i = Self::consume_punct_sym_and_crlf(bytes, i, true);
                        }
                        self.encode_piece(
                            &text[start..i],
                            base_offset + start,
                            need_offsets,
                            cache,
                            ids_out,
                            offsets_out,
                        );
                        continue;
                    }
                    // Stage 3 Alt 2b (`[^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+`),
                    // Alt 3b (` [\p{P}\p{S}]+[\r\n]*`), or Alt 4/5/6 (`\s*[\r\n]+|\s+(?!\S)|\s+`)
                    CLS_SPACE => {
                        flush_gap!(i);
                        let start = i;
                        if b0 != b'\r' && b0 != b'\n' && i + 1 < len {
                            let b1 = bytes[i + 1];
                            if b1 < 0x80 {
                                let cls1 = ASCII_CLASS[b1 as usize];
                                if cls1 == CLS_LETTER {
                                    i = Self::consume_letters_and_marks(bytes, i + 2, true);
                                    self.encode_piece(
                                        &text[start..i],
                                        base_offset + start,
                                        need_offsets,
                                        cache,
                                        ids_out,
                                        offsets_out,
                                    );
                                    continue;
                                }
                                if b0 == b' ' && cls1 == CLS_PUNCT_SYM {
                                    i = Self::consume_punct_sym_and_crlf(bytes, i + 2, true);
                                    self.encode_piece(
                                        &text[start..i],
                                        base_offset + start,
                                        need_offsets,
                                        cache,
                                        ids_out,
                                        offsets_out,
                                    );
                                    continue;
                                }
                            } else {
                                // SAFETY: `b0 < 0x80` and `i + 1 < len`, so `i + 1` is a UTF-8 char boundary.
                                let (cp1, len1) = unsafe { decode_utf8_char(bytes, i + 1) };
                                if !is_cjk_kana(cp1) {
                                    let cls1 = classify_non_ascii(cp1);
                                    if cls1 == CLS_LETTER || cls1 == CLS_MARK {
                                        i = Self::consume_letters_and_marks(
                                            bytes,
                                            i + 1 + len1,
                                            true,
                                        );
                                        self.encode_piece(
                                            &text[start..i],
                                            base_offset + start,
                                            need_offsets,
                                            cache,
                                            ids_out,
                                            offsets_out,
                                        );
                                        continue;
                                    }
                                    if b0 == b' ' && cls1 == CLS_PUNCT_SYM {
                                        i = Self::consume_punct_sym_and_crlf(
                                            bytes,
                                            i + 1 + len1,
                                            true,
                                        );
                                        self.encode_piece(
                                            &text[start..i],
                                            base_offset + start,
                                            need_offsets,
                                            cache,
                                            ids_out,
                                            offsets_out,
                                        );
                                        continue;
                                    }
                                }
                            }
                        }
                        // Alt 4/5/6: scan contiguous whitespace run
                        i = Self::consume_whitespace_piece(bytes, start, 1, b0, true);
                        self.encode_piece(
                            &text[start..i],
                            base_offset + start,
                            need_offsets,
                            cache,
                            ids_out,
                            offsets_out,
                        );
                        continue;
                    }
                    // CLS_OTHER (ASCII control char): matches Alt 2b iff next char is `L|M` (non-CJK)
                    _ => {
                        if i + 1 < len {
                            let b1 = bytes[i + 1];
                            if b1 < 0x80 {
                                if ASCII_CLASS[b1 as usize] == CLS_LETTER {
                                    flush_gap!(i);
                                    let start = i;
                                    i = Self::consume_letters_and_marks(bytes, i + 2, true);
                                    self.encode_piece(
                                        &text[start..i],
                                        base_offset + start,
                                        need_offsets,
                                        cache,
                                        ids_out,
                                        offsets_out,
                                    );
                                    continue;
                                }
                            } else {
                                // SAFETY: `b0 < 0x80` and `i + 1 < len`, so `i + 1` is a UTF-8 char boundary.
                                let (cp1, len1) = unsafe { decode_utf8_char(bytes, i + 1) };
                                if !is_cjk_kana(cp1) {
                                    let cls1 = classify_non_ascii(cp1);
                                    if cls1 == CLS_LETTER || cls1 == CLS_MARK {
                                        flush_gap!(i);
                                        let start = i;
                                        i = Self::consume_letters_and_marks(
                                            bytes,
                                            i + 1 + len1,
                                            true,
                                        );
                                        self.encode_piece(
                                            &text[start..i],
                                            base_offset + start,
                                            need_offsets,
                                            cache,
                                            ids_out,
                                            offsets_out,
                                        );
                                        continue;
                                    }
                                }
                            }
                        }
                        if gap_start == usize::MAX {
                            gap_start = i;
                        }
                        i += 1;
                        continue;
                    }
                }
            }

            // === Non-ASCII path ===
            // SAFETY: `bytes` is valid UTF-8 and `i < len` is on a char boundary.
            let (cp0, len0) = unsafe { decode_utf8_char(bytes, i) };
            let cls0 = classify_non_ascii(cp0);

            // Stage 1: `\p{N}{1,3}`
            if cls0 == CLS_NUM {
                flush_gap!(i);
                let start = i;
                let mut count = 1usize;
                i += len0;
                while count < 3 && i < len {
                    // SAFETY: `i < len` advances by whole UTF-8 char lengths.
                    let (_, nlen, ncls) = unsafe { classify_at(bytes, i) };
                    if ncls != CLS_NUM {
                        break;
                    }
                    i += nlen;
                    count += 1;
                }
                self.encode_piece(
                    &text[start..i],
                    base_offset + start,
                    need_offsets,
                    cache,
                    ids_out,
                    offsets_out,
                );
                continue;
            }

            // Stage 2: `[\u4e00-\u9fa5\u3040-\u309f\u30a0-\u30ff]+`
            if is_cjk_kana(cp0) {
                flush_gap!(i);
                let start = i;
                let mut all_lm = cls0 == CLS_LETTER || cls0 == CLS_MARK;
                i += len0;
                while i < len {
                    let nb = bytes[i];
                    if nb < 0x80 {
                        break;
                    }
                    // SAFETY: `i < len` advances by whole UTF-8 char lengths.
                    let (ncp, nlen) = unsafe { decode_utf8_char(bytes, i) };
                    if !is_cjk_kana(ncp) {
                        break;
                    }
                    if all_lm {
                        let ncls = classify_non_ascii(ncp);
                        all_lm = ncls == CLS_LETTER || ncls == CLS_MARK;
                    }
                    i += nlen;
                }
                if all_lm {
                    self.encode_piece(
                        &text[start..i],
                        base_offset + start,
                        need_offsets,
                        cache,
                        ids_out,
                        offsets_out,
                    );
                } else {
                    // Rare Kana non-letter chars (e.g. U+30FB `・`, U+30A0, U+309B..C): run Stage 3
                    // inside the isolated Stage-2 slice without re-splitting on `is_cjk_kana`.
                    self.split_stage3_isolated(
                        &text[start..i],
                        base_offset + start,
                        need_offsets,
                        cache,
                        ids_out,
                        offsets_out,
                    );
                }
                continue;
            }

            // Stage 3 on non-ASCII char outside Stage 1/2
            match cls0 {
                CLS_LETTER | CLS_MARK => {
                    flush_gap!(i);
                    let start = i;
                    i = Self::consume_letters_and_marks(bytes, i + len0, true);
                    self.encode_piece(
                        &text[start..i],
                        base_offset + start,
                        need_offsets,
                        cache,
                        ids_out,
                        offsets_out,
                    );
                }
                CLS_PUNCT_SYM => {
                    flush_gap!(i);
                    let start = i;
                    i = Self::consume_punct_sym_and_crlf(bytes, i + len0, true);
                    self.encode_piece(
                        &text[start..i],
                        base_offset + start,
                        need_offsets,
                        cache,
                        ids_out,
                        offsets_out,
                    );
                }
                CLS_SPACE => {
                    flush_gap!(i);
                    let start = i;
                    let next_i = i + len0;
                    if next_i < len {
                        // SAFETY: `next_i = i + len0 < len` lies on a UTF-8 char boundary.
                        let (cp1, len1, cls1) = unsafe { classify_at(bytes, next_i) };
                        if !is_cjk_kana(cp1) && (cls1 == CLS_LETTER || cls1 == CLS_MARK) {
                            i = Self::consume_letters_and_marks(bytes, next_i + len1, true);
                            self.encode_piece(
                                &text[start..i],
                                base_offset + start,
                                need_offsets,
                                cache,
                                ids_out,
                                offsets_out,
                            );
                            continue;
                        }
                    }
                    i = Self::consume_whitespace_piece(bytes, start, len0, 0, true);
                    self.encode_piece(
                        &text[start..i],
                        base_offset + start,
                        need_offsets,
                        cache,
                        ids_out,
                        offsets_out,
                    );
                }
                _ => {
                    // CLS_OTHER (e.g. Cf, Cn): matches Alt 2b iff followed by non-CJK `L|M`
                    let next_i = i + len0;
                    if next_i < len {
                        // SAFETY: `next_i = i + len0 < len` lies on a UTF-8 char boundary.
                        let (cp1, len1, cls1) = unsafe { classify_at(bytes, next_i) };
                        if !is_cjk_kana(cp1) && (cls1 == CLS_LETTER || cls1 == CLS_MARK) {
                            flush_gap!(i);
                            let start = i;
                            i = Self::consume_letters_and_marks(bytes, next_i + len1, true);
                            self.encode_piece(
                                &text[start..i],
                                base_offset + start,
                                need_offsets,
                                cache,
                                ids_out,
                                offsets_out,
                            );
                            continue;
                        }
                    }
                    if gap_start == usize::MAX {
                        gap_start = i;
                    }
                    i = next_i;
                }
            }
        }
        if gap_start != usize::MAX {
            self.encode_piece(
                &text[gap_start..len],
                base_offset + gap_start,
                need_offsets,
                cache,
                ids_out,
                offsets_out,
            );
        }
    }

    /// Runs Stage 3 only on an already-isolated Stage-2 slice (containing rare non-letter Kana
    /// code points such as `U+30FB` or `U+309B`), where `is_cjk_kana` is not a boundary.
    fn split_stage3_isolated(
        &self,
        text: &str,
        base_offset: usize,
        need_offsets: bool,
        cache: &mut ThreadPieceCache,
        ids_out: &mut Vec<u32>,
        offsets_out: &mut Vec<(usize, usize)>,
    ) {
        let bytes = text.as_bytes();
        let len = bytes.len();
        let mut i = 0usize;
        let mut gap_start = usize::MAX;

        macro_rules! flush_gap {
            ($end:expr) => {
                if gap_start != usize::MAX {
                    self.encode_piece(
                        &text[gap_start..$end],
                        base_offset + gap_start,
                        need_offsets,
                        cache,
                        ids_out,
                        offsets_out,
                    );
                    gap_start = usize::MAX;
                }
            };
        }

        while i < len {
            // SAFETY: `bytes` is valid UTF-8 and `i < len` advances by whole char lengths.
            let (cp0, len0, cls0) = unsafe { classify_at(bytes, i) };
            match cls0 {
                CLS_LETTER | CLS_MARK => {
                    flush_gap!(i);
                    let start = i;
                    i = Self::consume_letters_and_marks(bytes, i + len0, false);
                    self.encode_piece(
                        &text[start..i],
                        base_offset + start,
                        need_offsets,
                        cache,
                        ids_out,
                        offsets_out,
                    );
                }
                CLS_PUNCT_SYM => {
                    flush_gap!(i);
                    let start = i;
                    i = Self::consume_punct_sym_and_crlf(bytes, i + len0, false);
                    self.encode_piece(
                        &text[start..i],
                        base_offset + start,
                        need_offsets,
                        cache,
                        ids_out,
                        offsets_out,
                    );
                }
                CLS_SPACE => {
                    flush_gap!(i);
                    let start = i;
                    let next_i = i + len0;
                    if cp0 != b'\r' as u32 && cp0 != b'\n' as u32 && next_i < len {
                        // SAFETY: `next_i = i + len0 < len` lies on a UTF-8 char boundary.
                        let (_, len1, cls1) = unsafe { classify_at(bytes, next_i) };
                        if cls1 == CLS_LETTER || cls1 == CLS_MARK {
                            i = Self::consume_letters_and_marks(bytes, next_i + len1, false);
                            self.encode_piece(
                                &text[start..i],
                                base_offset + start,
                                need_offsets,
                                cache,
                                ids_out,
                                offsets_out,
                            );
                            continue;
                        }
                        if cp0 == b' ' as u32 && cls1 == CLS_PUNCT_SYM {
                            i = Self::consume_punct_sym_and_crlf(bytes, next_i + len1, false);
                            self.encode_piece(
                                &text[start..i],
                                base_offset + start,
                                need_offsets,
                                cache,
                                ids_out,
                                offsets_out,
                            );
                            continue;
                        }
                    }
                    let first_ascii = if cp0 < 0x80 { cp0 as u8 } else { 0 };
                    i = Self::consume_whitespace_piece(bytes, start, len0, first_ascii, false);
                    self.encode_piece(
                        &text[start..i],
                        base_offset + start,
                        need_offsets,
                        cache,
                        ids_out,
                        offsets_out,
                    );
                }
                _ => {
                    let next_i = i + len0;
                    if next_i < len {
                        // SAFETY: `next_i = i + len0 < len` lies on a UTF-8 char boundary.
                        let (_, len1, cls1) = unsafe { classify_at(bytes, next_i) };
                        if cls1 == CLS_LETTER || cls1 == CLS_MARK {
                            flush_gap!(i);
                            let start = i;
                            i = Self::consume_letters_and_marks(bytes, next_i + len1, false);
                            self.encode_piece(
                                &text[start..i],
                                base_offset + start,
                                need_offsets,
                                cache,
                                ids_out,
                                offsets_out,
                            );
                            continue;
                        }
                    }
                    if gap_start == usize::MAX {
                        gap_start = i;
                    }
                    i = next_i;
                }
            }
        }
        if gap_start != usize::MAX {
            self.encode_piece(
                &text[gap_start..len],
                base_offset + gap_start,
                need_offsets,
                cache,
                ids_out,
                offsets_out,
            );
        }
    }

    #[inline(always)]
    fn consume_letters_and_marks(bytes: &[u8], mut i: usize, stop_cjk: bool) -> usize {
        let len = bytes.len();
        while i < len {
            let b = bytes[i];
            if b < 0x80 {
                if ASCII_CLASS[b as usize] != CLS_LETTER {
                    break;
                }
                i += 1;
            } else {
                // SAFETY: `bytes` is valid UTF-8 and `i < len` advances by whole char lengths.
                let (cp, clen) = unsafe { decode_utf8_char(bytes, i) };
                if stop_cjk && is_cjk_kana(cp) {
                    break;
                }
                let cls = classify_non_ascii(cp);
                if cls != CLS_LETTER && cls != CLS_MARK {
                    break;
                }
                i += clen;
            }
        }
        i
    }

    #[inline(always)]
    fn consume_punct_sym_and_crlf(bytes: &[u8], mut i: usize, stop_cjk: bool) -> usize {
        let len = bytes.len();
        while i < len {
            let b = bytes[i];
            if b < 0x80 {
                if ASCII_CLASS[b as usize] != CLS_PUNCT_SYM {
                    break;
                }
                i += 1;
            } else {
                // SAFETY: `bytes` is valid UTF-8 and `i < len` advances by whole char lengths.
                let (cp, clen) = unsafe { decode_utf8_char(bytes, i) };
                if stop_cjk && is_cjk_kana(cp) {
                    break;
                }
                if classify_non_ascii(cp) != CLS_PUNCT_SYM {
                    break;
                }
                i += clen;
            }
        }
        while i < len {
            let b = bytes[i];
            if b != b'\r' && b != b'\n' {
                break;
            }
            i += 1;
        }
        i
    }

    #[inline(always)]
    fn consume_whitespace_piece(
        bytes: &[u8],
        start: usize,
        first_len: usize,
        first_ascii: u8,
        stop_subspan: bool,
    ) -> usize {
        let len = bytes.len();
        let mut last_nl_end = if first_ascii == b'\r' || first_ascii == b'\n' {
            start + first_len
        } else {
            0
        };
        let mut last_ws_start = start;
        let mut ws_end = start + first_len;
        while ws_end < len {
            let b = bytes[ws_end];
            if b < 0x80 {
                if ASCII_CLASS[b as usize] != CLS_SPACE {
                    break;
                }
                last_ws_start = ws_end;
                ws_end += 1;
                if b == b'\r' || b == b'\n' {
                    last_nl_end = ws_end;
                }
            } else {
                // SAFETY: `bytes` is valid UTF-8 and `ws_end < len` advances by whole char lengths.
                let (cp, clen) = unsafe { decode_utf8_char(bytes, ws_end) };
                if classify_non_ascii(cp) != CLS_SPACE {
                    break;
                }
                last_ws_start = ws_end;
                ws_end += clen;
            }
        }
        // Alt 4: `\s*[\r\n]+`
        if last_nl_end != 0 {
            return last_nl_end;
        }
        // Alt 5: `\s+(?!\S)`
        let at_end = if stop_subspan {
            // SAFETY: `ws_end <= len` lies on a UTF-8 char boundary.
            unsafe { is_subspan_boundary(bytes, ws_end) }
        } else {
            ws_end == len
        };
        if at_end {
            return ws_end;
        }
        if last_ws_start > start {
            return last_ws_start;
        }
        // Alt 6: `\s+` (single whitespace char before `\S`)
        ws_end
    }

    #[inline(always)]
    fn lookup_whole_word(&self, bytes: &[u8]) -> Option<u32> {
        self.whole_word_vocab
            .as_ref()
            .and_then(|vocab| vocab.get(bytes))
    }

    #[inline(always)]
    fn encode_piece(
        &self,
        piece: &str,
        piece_offset: usize,
        need_offsets: bool,
        cache: &mut ThreadPieceCache,
        ids_out: &mut Vec<u32>,
        offsets_out: &mut Vec<(usize, usize)>,
    ) {
        let bytes = piece.as_bytes();
        let n = bytes.len();
        if n == 0 {
            return;
        }
        if n == 1 {
            ids_out.push(self.byte_to_id[bytes[0] as usize]);
            if need_offsets {
                offsets_out.push((piece_offset, piece_offset + 1));
            }
            return;
        }
        // Bounded 64 KiB thread-local direct-mapped cache for 2..=22 byte pieces (zero lock, zero
        // allocation). Entries persist across encode calls on the same worker thread and are
        // tagged with `self.instance_id` so distinct `Frontend` instances remain isolated.
        if n <= PIECE_CACHE_MAX_KEY_LEN {
            let slot_idx = hash_short_piece(bytes);
            // SAFETY: `slot_idx = hash_short_piece(bytes) & PIECE_CACHE_MASK < PIECE_CACHE_SIZE`.
            let slot = unsafe { cache.slots.get_unchecked_mut(slot_idx) };
            if slot.tok_id == self.instance_id
                && slot.key_len as usize == n
                && &slot.key[..n] == bytes
            {
                let emitted = &slot.out[..slot.out_len as usize];
                ids_out.extend_from_slice(emitted);
                if need_offsets {
                    self.emit_piece_offsets(piece, piece_offset, emitted, offsets_out);
                }
                return;
            }
            if let Some(whole_id) = self.lookup_whole_word(bytes) {
                slot.tok_id = self.instance_id;
                slot.key_len = n as u8;
                slot.out_len = 1;
                slot.key[..n].copy_from_slice(bytes);
                slot.out[0] = whole_id;
                ids_out.push(whole_id);
                if need_offsets {
                    offsets_out.push((piece_offset, piece_offset + n));
                }
                return;
            }
            let mut syms = [0u32; PIECE_CACHE_MAX_KEY_LEN];
            for k in 0..n {
                syms[k] = self.byte_to_id[bytes[k] as usize];
            }
            let out_len = self.bpe_merge_small(&mut syms, n);
            let emitted = &syms[..out_len];
            if out_len <= PIECE_CACHE_MAX_OUT_LEN {
                slot.tok_id = self.instance_id;
                slot.key_len = n as u8;
                slot.out_len = out_len as u8;
                slot.key[..n].copy_from_slice(bytes);
                slot.out[..out_len].copy_from_slice(emitted);
            }
            ids_out.extend_from_slice(emitted);
            if need_offsets {
                self.emit_piece_offsets(piece, piece_offset, emitted, offsets_out);
            }
            return;
        }
        if let Some(whole_id) = self.lookup_whole_word(bytes) {
            ids_out.push(whole_id);
            if need_offsets {
                offsets_out.push((piece_offset, piece_offset + n));
            }
            return;
        }
        if n <= 64 {
            let mut syms = [0u32; 64];
            for k in 0..n {
                syms[k] = self.byte_to_id[bytes[k] as usize];
            }
            let out_len = self.bpe_merge_small(&mut syms, n);
            let emitted = &syms[..out_len];
            ids_out.extend_from_slice(emitted);
            if need_offsets {
                self.emit_piece_offsets(piece, piece_offset, emitted, offsets_out);
            }
            return;
        }
        // O(L log L) heap BPE for rare >64-byte pieces.
        let start_out = ids_out.len();
        self.bpe_merge_large(bytes, ids_out);
        if need_offsets {
            self.emit_piece_offsets(piece, piece_offset, &ids_out[start_out..], offsets_out);
        }
    }

    #[inline(always)]
    fn emit_piece_offsets(
        &self,
        piece: &str,
        piece_offset: usize,
        emitted: &[u32],
        offsets_out: &mut Vec<(usize, usize)>,
    ) {
        if piece.is_ascii() {
            let mut bpos = piece_offset;
            for &id in emitted {
                let blen = self.token_byte_len[id as usize] as usize;
                offsets_out.push((bpos, bpos + blen));
                bpos += blen;
            }
            return;
        }
        // Non-ASCII ByteLevel offset rule: a token covering raw UTF-8 bytes `[b_start, b_end)`
        // maps to `[floor_char_boundary(b_start), ceil_char_boundary(b_end))` (matching
        // `tokenizers::pre_tokenizers::byte_level::ByteLevel` with `trim_offsets = false`).
        let mut bpos = 0usize;
        let plen = piece.len();
        for &id in emitted {
            let blen = self.token_byte_len[id as usize] as usize;
            let b_end = bpos + blen;
            let mut s = bpos;
            while s > 0 && !piece.is_char_boundary(s) {
                s -= 1;
            }
            let mut e = b_end;
            while e < plen && !piece.is_char_boundary(e) {
                e += 1;
            }
            offsets_out.push((piece_offset + s, piece_offset + e));
            bpos = b_end;
        }
    }

    /// Exact in-place BPE merge for short pieces (`n <= 64`): leftmost lowest-rank merge wins,
    /// mathematically identical to `tokenizers::models::bpe::Word::merge_all`.
    #[inline]
    fn bpe_merge_small(&self, syms: &mut [u32], mut len: usize) -> usize {
        while len >= 2 {
            let mut best_rank = u32::MAX;
            let mut best_pos = 0usize;
            let mut best_id = 0u32;
            for i in 0..(len - 1) {
                if let Some((rank, merged_id)) = self.merges.get(syms[i], syms[i + 1])
                    && rank < best_rank
                {
                    best_rank = rank;
                    best_pos = i;
                    best_id = merged_id;
                }
            }
            if best_rank == u32::MAX {
                break;
            }
            syms[best_pos] = best_id;
            syms.copy_within((best_pos + 2)..len, best_pos + 1);
            len -= 1;
        }
        len
    }

    /// Exact O(L log L) linked-list + min-heap BPE merge for long pieces (`n > 64`).
    #[cold]
    fn bpe_merge_large(&self, bytes: &[u8], ids_out: &mut Vec<u32>) {
        const NONE: usize = usize::MAX;
        #[derive(Clone, Copy)]
        struct Sym {
            id: u32,
            prev: usize,
            next: usize,
            alive: bool,
        }
        let n = bytes.len();
        let mut syms: Vec<Sym> = (0..n)
            .map(|i| Sym {
                id: self.byte_to_id[bytes[i] as usize],
                prev: if i == 0 { NONE } else { i - 1 },
                next: if i + 1 == n { NONE } else { i + 1 },
                alive: true,
            })
            .collect();
        let mut heap: BinaryHeap<Reverse<(u32, usize, u32)>> = BinaryHeap::with_capacity(n);
        for i in 0..(n - 1) {
            if let Some((rank, merged_id)) = self.merges.get(syms[i].id, syms[i + 1].id) {
                heap.push(Reverse((rank, i, merged_id)));
            }
        }
        while let Some(Reverse((rank, pos, new_id))) = heap.pop() {
            if !syms[pos].alive || syms[pos].next == NONE {
                continue;
            }
            let next_pos = syms[pos].next;
            if !syms[next_pos].alive {
                continue;
            }
            let Some((cur_rank, cur_merged)) = self.merges.get(syms[pos].id, syms[next_pos].id)
            else {
                continue;
            };
            if cur_rank != rank || cur_merged != new_id {
                continue;
            }
            let after = syms[next_pos].next;
            syms[pos].id = new_id;
            syms[pos].next = after;
            syms[next_pos].alive = false;
            if after != NONE {
                syms[after].prev = pos;
            }
            let prev = syms[pos].prev;
            if prev != NONE
                && let Some((r, mid)) = self.merges.get(syms[prev].id, syms[pos].id)
            {
                heap.push(Reverse((r, prev, mid)));
            }
            if after != NONE
                && let Some((r, mid)) = self.merges.get(syms[pos].id, syms[after].id)
            {
                heap.push(Reverse((r, pos, mid)));
            }
        }
        for sym in syms {
            if sym.alive {
                ids_out.push(sym.id);
            }
        }
    }
}

#[cfg(test)]
pub(super) fn synthetic_tokenizer_json(
    ignore_merges: bool,
    extra_unmerged_words: &[&[u8]],
) -> Vec<u8> {
    tests::build_synthetic_bpe(ignore_merges, extra_unmerged_words, &[]).3
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::frontend::{
        EncodeThreadBudget, FAST_BPE_PARALLEL_MIN_BYTES,
        PARALLEL_ENCODE_MAX_VERIFY_WHITESPACE_BYTES, PARALLEL_ENCODE_SEARCH_WINDOW_BYTES,
        boundaries, encode_with_budget_fast, find_parallel_chunks_fast_bpe,
        verify_split_boundary_fast_bpe,
    };

    pub(super) fn build_synthetic_bpe(
        ignore_merges: bool,
        extra_unmerged_words: &[&[u8]],
        extra_added: &[(&str, bool, bool)],
    ) -> (Tokenizer, Tokenizer, FastByteLevelBpe, Vec<u8>) {
        let b2c = gpt2_byte_to_char();
        let encode_bytes = |raw: &[u8]| -> String {
            raw.iter().map(|&b| b2c[b as usize]).collect()
        };

        let mut vocab = serde_json::Map::new();
        let mut next_id = 0u32;
        for &ch in &b2c {
            vocab.insert(ch.to_string(), serde_json::json!(next_id));
            next_id += 1;
        }

        // Deterministic BPE merges covering whitespace-only lines (`\n    \n`, `\n\t\n`,
        // `\n \r\n`, `\n\u{00A0}\n`), ASCII prose, contractions, code, digits, punctuation,
        // and multi-byte UTF-8 bytes.
        let raw_merges: &[(&[u8], &[u8])] = &[
            (b" ", b" "),
            (b"  ", b"  "),
            (b"\n", b" "),
            (b"\n", b"    "),
            (b"\n    ", b"\n"),
            (b"\n", b"\t"),
            (b"\n\t", b"\n"),
            (b"\n ", b"\r"),
            (b"\n \r", b"\n"),
            (b"\r", b"\n"),
            (b"\n", b"\n"),
            (&"\u{00A0}".as_bytes()[..1], &"\u{00A0}".as_bytes()[1..2]),
            (b"\n", "\u{00A0}".as_bytes()),
            ("\n\u{00A0}".as_bytes(), b"\n"),
            (b"t", b"h"),
            (b"th", b"e"),
            (b" ", b"t"),
            (b" t", b"h"),
            (b" th", b"e"),
            (b"'", b"t"),
            (b"'", b"r"),
            (b"'r", b"e"),
            (b"i", b"n"),
            (b"in", b"g"),
            (b"e", b"r"),
            (b"a", b"n"),
            (b"o", b"n"),
            (b"s", b"t"),
            (b"f", b"n"),
            (b"1", b"2"),
            (b"12", b"3"),
            (b".", b"."),
            (b"..", b"."),
            (b"a", b"a"),
            (b"aa", b"aa"),
            (b"aaaa", b"aaaa"),
            (&"中".as_bytes()[..1], &"中".as_bytes()[1..2]),
            (&"中".as_bytes()[..2], &"中".as_bytes()[2..3]),
            (&"é".as_bytes()[..1], &"é".as_bytes()[1..2]),
        ];

        let mut merges = Vec::with_capacity(raw_merges.len());
        for &(left_bytes, right_bytes) in raw_merges {
            let left = encode_bytes(left_bytes);
            let right = encode_bytes(right_bytes);
            assert!(vocab.contains_key(&left), "missing left merge symbol");
            assert!(vocab.contains_key(&right), "missing right merge symbol");
            let merged = format!("{left}{right}");
            if !vocab.contains_key(&merged) {
                vocab.insert(merged, serde_json::json!(next_id));
                next_id += 1;
            }
            merges.push(serde_json::json!(format!("{left} {right}")));
        }

        // Optional vocabulary words without corresponding merge chains (exercised by ignore_merges).
        for &raw in extra_unmerged_words {
            let encoded = encode_bytes(raw);
            if !vocab.contains_key(&encoded) {
                vocab.insert(encoded, serde_json::json!(next_id));
                next_id += 1;
            }
        }

        let mut added_specs: Vec<(&str, bool, bool)> = vec![
            ("<|bos|>", true, false),
            ("<|system|>", true, false),
            ("<|user|>", true, false),
            ("<|assistant|>", true, false),
            ("<think>", true, false),
            ("</think>", true, false),
            ("<|tool|>", false, false),
            ("<|eot|>", true, false),
            ("<|image|>", true, false),
            ("<<NORM_TOKEN>>", false, true),
        ];
        added_specs.extend_from_slice(extra_added);
        let mut added_tokens = Vec::with_capacity(added_specs.len());
        for &(content, special, normalized) in &added_specs {
            let id = next_id;
            next_id += 1;
            added_tokens.push(serde_json::json!({
                "id": id,
                "content": content,
                "single_word": false,
                "lstrip": false,
                "rstrip": false,
                "normalized": normalized,
                "special": special,
            }));
        }

        let root = serde_json::json!({
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": added_tokens,
            "normalizer": null,
            "pre_tokenizer": {
                "type": "Sequence",
                "pretokenizers": [
                    {
                        "type": "Split",
                        "pattern": { "Regex": REGEX_NUM_1_TO_3 },
                        "behavior": "Isolated",
                        "invert": false
                    },
                    {
                        "type": "Split",
                        "pattern": { "Regex": REGEX_CJK_KANA },
                        "behavior": "Isolated",
                        "invert": false
                    },
                    {
                        "type": "Split",
                        "pattern": { "Regex": REGEX_WORD_PUNCT_WS },
                        "behavior": "Isolated",
                        "invert": false
                    },
                    {
                        "type": "ByteLevel",
                        "add_prefix_space": false,
                        "trim_offsets": false,
                        "use_regex": false
                    }
                ]
            },
            "post_processor": {
                "type": "ByteLevel",
                "add_prefix_space": false,
                "trim_offsets": false,
                "use_regex": false
            },
            "decoder": {
                "type": "ByteLevel",
                "add_prefix_space": false,
                "trim_offsets": false,
                "use_regex": false
            },
            "model": {
                "type": "BPE",
                "dropout": null,
                "unk_token": null,
                "continuing_subword_prefix": null,
                "end_of_word_suffix": null,
                "fuse_unk": false,
                "byte_fallback": false,
                "ignore_merges": ignore_merges,
                "vocab": vocab,
                "merges": merges
            }
        });

        let bytes = serde_json::to_vec(&root).unwrap();
        let mut tok = Tokenizer::from_bytes(&bytes).unwrap();
        tok.with_truncation(None).unwrap();
        tok.with_padding(None);
        boundaries::preserve_offsets(&mut tok);
        let fast = FastByteLevelBpe::try_from_json_bytes(&bytes, &tok)
            .expect("synthetic byte-level BPE tokenizer.json must match FastByteLevelBpe");
        let mut ord = tok.clone();
        ord.with_added_vocabulary(tokenizers::AddedVocabulary::new());
        (tok, ord, fast, bytes)
    }

    fn build_default_synthetic_bpe() -> (Tokenizer, Tokenizer, FastByteLevelBpe, Vec<u8>) {
        build_synthetic_bpe(false, &[], &[])
    }

    fn assert_parity_case(
        tok: &Tokenizer,
        ord: &Tokenizer,
        fast: &FastByteLevelBpe,
        text: &str,
        label: &str,
    ) {
        // 1. Ordinary (no added tokens)
        let ref_ord = ord.encode(text, false).unwrap();
        let (fast_ord_ids, fast_ord_offs) = fast.encode(text, false, true);
        assert_eq!(
            fast_ord_ids.as_slice(),
            ref_ord.get_ids(),
            "[{label}] ordinary IDs mismatch on {:?}",
            &text[..text.len().min(120)]
        );
        assert_eq!(
            fast_ord_offs.as_slice(),
            ref_ord.get_offsets(),
            "[{label}] ordinary offsets mismatch on {:?}",
            &text[..text.len().min(120)]
        );
        let (fast_ord_ids_only, fast_ord_offs_only) = fast.encode(text, false, false);
        assert_eq!(fast_ord_ids_only, fast_ord_ids);
        assert!(fast_ord_offs_only.is_empty());

        // 2. Full (with added tokens), both add_special_tokens=false and true
        let ref_full = tok.encode(text, false).unwrap();
        let ref_full_spec = tok.encode(text, true).unwrap();
        assert_eq!(ref_full.get_ids(), ref_full_spec.get_ids());
        assert_eq!(ref_full.get_offsets(), ref_full_spec.get_offsets());
        let (fast_full_ids, fast_full_offs) = fast.encode(text, true, true);
        assert_eq!(
            fast_full_ids.as_slice(),
            ref_full.get_ids(),
            "[{label}] full IDs mismatch on {:?}",
            &text[..text.len().min(120)]
        );
        assert_eq!(
            fast_full_offs.as_slice(),
            ref_full.get_offsets(),
            "[{label}] full offsets mismatch on {:?}",
            &text[..text.len().min(120)]
        );
    }

    #[test]
    fn fast_bpe_fingerprint_rejects_unsupported_and_malformed_configs() {
        let (tok, _, _, bytes) = build_default_synthetic_bpe();
        let root: Json = serde_json::from_slice(&bytes).unwrap();

        // Malformed / incomplete JSON must return None without panicking.
        for bad in [&b""[..], b"{not json", b"null", b"{}", b"[]"] {
            assert!(FastByteLevelBpe::try_from_json_bytes(bad, &tok).is_none());
        }

        // Helper rebuilding a live `Tokenizer` from mutated JSON when valid.
        let check_rejected_mutation = |label: &str, mutator: &dyn Fn(&mut Json)| {
            let mut mutated = root.clone();
            mutator(&mut mutated);
            let mbytes = serde_json::to_vec(&mutated).unwrap();
            assert!(
                FastByteLevelBpe::try_from_json_bytes(&mbytes, &tok).is_none(),
                "expected None against base tokenizer for {label}"
            );
            if let Ok(mut live) = Tokenizer::from_bytes(&mbytes) {
                let _ = live.with_truncation(None);
                live.with_padding(None);
                boundaries::preserve_offsets(&mut live);
                assert!(
                    FastByteLevelBpe::try_from_json_bytes(&mbytes, &live).is_none(),
                    "expected None against live mutated tokenizer for {label}"
                );
            }
        };

        check_rejected_mutation("non-empty normalizer", &|r| {
            r["normalizer"] = serde_json::json!({"type": "NFC"});
        });
        check_rejected_mutation("non-empty Sequence normalizer", &|r| {
            r["normalizer"] = serde_json::json!({
                "type": "Sequence",
                "normalizers": [{"type": "NFC"}]
            });
        });
        check_rejected_mutation("altered pre-tokenizer regex", &|r| {
            r["pre_tokenizer"]["pretokenizers"][0]["pattern"]["Regex"] =
                Json::String(r"\p{N}{1,4}".into());
        });
        check_rejected_mutation("Split behavior Removed", &|r| {
            r["pre_tokenizer"]["pretokenizers"][0]["behavior"] = Json::String("Removed".into());
        });
        check_rejected_mutation("Split invert=true", &|r| {
            r["pre_tokenizer"]["pretokenizers"][0]["invert"] = Json::Bool(true);
        });
        check_rejected_mutation("ByteLevel add_prefix_space=true", &|r| {
            r["pre_tokenizer"]["pretokenizers"][3]["add_prefix_space"] = Json::Bool(true);
        });
        check_rejected_mutation("ByteLevel use_regex=true", &|r| {
            r["pre_tokenizer"]["pretokenizers"][3]["use_regex"] = Json::Bool(true);
        });
        check_rejected_mutation("added_tokens lstrip=true", &|r| {
            r["added_tokens"][0]["lstrip"] = Json::Bool(true);
        });
        check_rejected_mutation("added_tokens rstrip=true", &|r| {
            r["added_tokens"][0]["rstrip"] = Json::Bool(true);
        });
        check_rejected_mutation("added_tokens single_word=true", &|r| {
            r["added_tokens"][0]["single_word"] = Json::Bool(true);
        });
        check_rejected_mutation("byte_fallback=true", &|r| {
            r["model"]["byte_fallback"] = Json::Bool(true);
        });
        check_rejected_mutation("fuse_unk=true", &|r| {
            r["model"]["fuse_unk"] = Json::Bool(true);
        });
        check_rejected_mutation("non-null unk_token", &|r| {
            r["model"]["unk_token"] = Json::String("<unk>".into());
        });
        check_rejected_mutation("non-null dropout", &|r| {
            r["model"]["dropout"] = serde_json::json!(0.1);
        });
        check_rejected_mutation("non-null continuing_subword_prefix", &|r| {
            r["model"]["continuing_subword_prefix"] = Json::String("##".into());
        });
        check_rejected_mutation("non-null end_of_word_suffix", &|r| {
            r["model"]["end_of_word_suffix"] = Json::String("</w>".into());
        });
        check_rejected_mutation("vocab ID u32::MAX", &|r| {
            r["model"]["vocab"]["u32_max_id"] = serde_json::json!(u32::MAX);
        });
        check_rejected_mutation("sparse hostile vocab ID above cap", &|r| {
            r["model"]["vocab"]["sparse_hostile"] = serde_json::json!(65_537u32);
        });
        check_rejected_mutation("duplicate vocab ID", &|r| {
            r["model"]["vocab"]["dup_vocab_entry"] = serde_json::json!(0u32);
        });
        check_rejected_mutation("3-element merge array", &|r| {
            // `"t"`, `"h"`, and `"th"` are all in vocab so only `pair.len() == 2` rejects this.
            r["model"]["merges"] = serde_json::json!([["t", "h", "e"]]);
        });
        check_rejected_mutation("missing single-byte GPT-2 symbol", &|r| {
            r["model"]["vocab"].as_object_mut().unwrap().remove("a");
        });
        check_rejected_mutation("TemplateProcessing post_processor", &|r| {
            r["post_processor"] = serde_json::json!({
                "type": "TemplateProcessing",
                "single": [
                    { "SpecialToken": { "id": "<|bos|>", "type_id": 0 } },
                    { "Sequence": { "id": "A", "type_id": 0 } }
                ],
                "pair": [
                    { "SpecialToken": { "id": "<|bos|>", "type_id": 0 } },
                    { "Sequence": { "id": "A", "type_id": 0 } },
                    { "Sequence": { "id": "B", "type_id": 1 } }
                ],
                "special_tokens": {
                    "<|bos|>": { "id": "<|bos|>", "ids": [295], "tokens": ["<|bos|>"] }
                }
            });
        });

        // Live tokenizer state mutations must also reject activation cleanly even when `bytes` matches.
        let mut with_enc_special = tok.clone();
        with_enc_special.set_encode_special_tokens(true);
        assert!(FastByteLevelBpe::try_from_json_bytes(&bytes, &with_enc_special).is_none());

        let mut with_trunc = tok.clone();
        with_trunc
            .with_truncation(Some(tokenizers::TruncationParams::default()))
            .unwrap();
        assert!(FastByteLevelBpe::try_from_json_bytes(&bytes, &with_trunc).is_none());

        let mut with_pad = tok.clone();
        with_pad.with_padding(Some(tokenizers::PaddingParams::default()));
        assert!(FastByteLevelBpe::try_from_json_bytes(&bytes, &with_pad).is_none());

        // Valid sparse vocab ID right at `max_allowed_id` (65_536), exact 256-entry vocab, and
        // omitted/null optional BPE boolean fields must all activate cleanly.
        let mut at_cap_root = root.clone();
        at_cap_root["model"]["vocab"]["at_cap_entry"] = serde_json::json!(65_536u32);
        at_cap_root["model"]["fuse_unk"] = Json::Null;
        at_cap_root["model"].as_object_mut().unwrap().remove("byte_fallback");
        at_cap_root["model"]["ignore_merges"] = Json::Null;
        let at_cap_bytes = serde_json::to_vec(&at_cap_root).unwrap();
        let mut at_cap_tok = Tokenizer::from_bytes(&at_cap_bytes).unwrap();
        boundaries::preserve_offsets(&mut at_cap_tok);
        assert!(
            FastByteLevelBpe::try_from_json_bytes(&at_cap_bytes, &at_cap_tok).is_some(),
            "vocab ID == max_allowed_id (65_536) and null/omitted BPE booleans must activate"
        );

        let b2c = gpt2_byte_to_char();
        let mut min_vocab = serde_json::Map::new();
        for (b, ch) in b2c.iter().enumerate() {
            min_vocab.insert(ch.to_string(), serde_json::json!(b as u32));
        }
        let mut min_root = root.clone();
        min_root["added_tokens"] = serde_json::json!([]);
        min_root["model"]["vocab"] = Json::Object(min_vocab);
        min_root["model"]["merges"] = serde_json::json!([]);
        let min_bytes = serde_json::to_vec(&min_root).unwrap();
        let mut min_tok = Tokenizer::from_bytes(&min_bytes).unwrap();
        boundaries::preserve_offsets(&mut min_tok);
        assert!(
            FastByteLevelBpe::try_from_json_bytes(&min_bytes, &min_tok).is_some(),
            "exact 256-entry single-byte vocab must activate"
        );

        // Live ByteLevel post_processor with trim_offsets=true must reject before preserve_offsets
        // and activate with exact ID and offset parity after preserve_offsets.
        let mut trim_root = root.clone();
        trim_root["normalizer"] = serde_json::json!({"type": "Sequence", "normalizers": []});
        trim_root["post_processor"]["trim_offsets"] = Json::Bool(true);
        let trim_bytes = serde_json::to_vec(&trim_root).unwrap();
        let mut trim_tok = Tokenizer::from_bytes(&trim_bytes).unwrap();
        assert!(FastByteLevelBpe::try_from_json_bytes(&trim_bytes, &trim_tok).is_none());
        boundaries::preserve_offsets(&mut trim_tok);
        let trim_fast = FastByteLevelBpe::try_from_json_bytes(&trim_bytes, &trim_tok)
            .expect("empty Sequence normalizer + preserved ByteLevel post_processor must activate");
        let mut trim_ord = trim_tok.clone();
        trim_ord.with_added_vocabulary(tokenizers::AddedVocabulary::new());
        assert_parity_case(
            &trim_tok,
            &trim_ord,
            &trim_fast,
            "  hello   don't  12345 中文 café 😀\n",
            "preserved_trim_offsets_and_empty_seq_normalizer",
        );

        // Live-only mutations (normalizer, pre-tokenizer, BPE flags, added-token flags) must
        // reject activation even when the raw `tokenizer.json` bytes still match.
        let check_live_only_mutation = |label: &str, mutator: &dyn Fn(&mut Json)| {
            let mut mutated = root.clone();
            mutator(&mut mutated);
            let mut live_mut =
                Tokenizer::from_bytes(serde_json::to_vec(&mutated).unwrap()).unwrap();
            let _ = live_mut.with_truncation(None);
            live_mut.with_padding(None);
            boundaries::preserve_offsets(&mut live_mut);
            assert!(
                FastByteLevelBpe::try_from_json_bytes(&bytes, &live_mut).is_none(),
                "expected None on live-only tokenizer mutation for {label}"
            );
        };
        check_live_only_mutation("live non-empty Sequence normalizer", &|r| {
            r["normalizer"] = serde_json::json!({
                "type": "Sequence",
                "normalizers": [{"type": "NFC"}]
            });
        });
        check_live_only_mutation("live 5-stage pre_tokenizer Sequence", &|r| {
            r["pre_tokenizer"]["pretokenizers"]
                .as_array_mut()
                .unwrap()
                .push(serde_json::json!({
                    "type": "ByteLevel",
                    "add_prefix_space": false,
                    "trim_offsets": false,
                    "use_regex": false
                }));
        });
        check_live_only_mutation("live ByteLevel add_prefix_space=true", &|r| {
            r["pre_tokenizer"]["pretokenizers"][3]["add_prefix_space"] = Json::Bool(true);
        });
        check_live_only_mutation("live ByteLevel use_regex=true", &|r| {
            r["pre_tokenizer"]["pretokenizers"][3]["use_regex"] = Json::Bool(true);
        });
        check_live_only_mutation("live Split[0] altered regex", &|r| {
            r["pre_tokenizer"]["pretokenizers"][0]["pattern"]["Regex"] =
                Json::String(r"\p{N}{1,4}".into());
        });
        check_live_only_mutation("live Split[1] behavior Removed", &|r| {
            r["pre_tokenizer"]["pretokenizers"][1]["behavior"] = Json::String("Removed".into());
        });
        check_live_only_mutation("live Split[2] invert=true", &|r| {
            r["pre_tokenizer"]["pretokenizers"][2]["invert"] = Json::Bool(true);
        });
        check_live_only_mutation("live BPE dropout", &|r| {
            r["model"]["dropout"] = serde_json::json!(0.1);
        });
        check_live_only_mutation("live BPE unk_token", &|r| {
            r["model"]["unk_token"] = Json::String("<unk>".into());
        });
        check_live_only_mutation("live BPE continuing_subword_prefix", &|r| {
            r["model"]["continuing_subword_prefix"] = Json::String("##".into());
            r["model"]["merges"] = serde_json::json!([]);
        });
        check_live_only_mutation("live BPE end_of_word_suffix", &|r| {
            r["model"]["end_of_word_suffix"] = Json::String("</w>".into());
            r["model"]["merges"] = serde_json::json!([]);
        });
        check_live_only_mutation("live BPE fuse_unk=true", &|r| {
            r["model"]["fuse_unk"] = Json::Bool(true);
        });
        check_live_only_mutation("live BPE byte_fallback=true", &|r| {
            r["model"]["byte_fallback"] = Json::Bool(true);
        });
        check_live_only_mutation("live BPE ignore_merges mismatch", &|r| {
            r["model"]["ignore_merges"] = Json::Bool(true);
        });
        check_live_only_mutation("live added_token lstrip=true", &|r| {
            r["added_tokens"][0]["lstrip"] = Json::Bool(true);
        });
        check_live_only_mutation("live added_token rstrip=true", &|r| {
            r["added_tokens"][0]["rstrip"] = Json::Bool(true);
        });
        check_live_only_mutation("live added_token single_word=true", &|r| {
            r["added_tokens"][0]["single_word"] = Json::Bool(true);
        });
    }

    #[test]
    fn fast_bpe_added_token_precedence_backtracking_and_multibyte_parity() {
        // Exercise 3+ distinct lead bytes, LeftmostLongest overlapping prefixes, prefix-failure
        // backtracking, non-normalized vs normalized overlap precedence, and multi-byte UTF-8
        // added tokens.
        let extra_added: &[(&str, bool, bool)] = &[
            ("<|a|>", true, false),
            ("<|a|>b", true, false),
            ("<|a|>c", false, true),
            ("ab", false, false),
            ("bc", false, false),
            ("abcd", false, false),
            ("[END]", true, false),
            ("「特殊」", true, false),
            ("🔥end", false, false),
            ("foo", false, true),
            ("foobar", false, true),
            ("§sec", false, true),
        ];
        let (tok, ord, fast, _) = build_synthetic_bpe(false, &[], extra_added);
        let samples: &[(&str, &str)] = &[
            ("leftmost_longest", "<|a|> <|a|>b <|a|>bb <|a|>c"),
            ("overlap_backtrack", "abc abce abcd abcde abbc aabcd"),
            ("norm_longest", "foo foob foobar foobarbaz §sec [END]"),
            ("multibyte_added", "前「特殊」後 🔥 🔥end 🔥ending 「特"),
            (
                "mixed_all",
                "<|bos|>abce<|a|>b<|a|>c「特殊」foobar🔥end[END]<<NORM_TOKEN>>12345\n",
            ),
        ];
        for &(label, text) in samples {
            assert_parity_case(&tok, &ord, &fast, text, label);
        }

        // Duplicate conflicting added-token definitions must reject cleanly.
        assert!(AddedTokenMatcher::build(&[("dup", 1), ("dup", 2)]).is_err());
        assert!(AddedTokenMatcher::build(&[("", 1)]).is_err());
        assert!(AddedTokenMatcher::build(&[]).unwrap().is_none());

        // Single-line CJK + digits + spaces (>= 256 KiB, no `\n` and no `[A-Za-z] `) forces
        // step 3 (`verify_split_boundary_fast_bpe`) in `find_parallel_chunks_fast_bpe`.
        let cjk_single_line = "中文测试 123456 日本語・テスト 😀 987654 ".repeat(5500);
        assert!(cjk_single_line.len() >= 256 * 1024);
        let chunks = find_parallel_chunks_fast_bpe(&fast, &cjk_single_line, true, 8)
            .expect("single-line CJK/digit prompt must split via verify_split_boundary_fast_bpe");
        assert!(chunks.len() >= 2);
        // Direct negative/positive unit checks on `verify_split_boundary_fast_bpe` guards:
        // must reject cuts inside an added token, inside a merged word, inside a whitespace-only
        // line (`\n    \n`), or when `prev_cut` violates straddle margin, and accept a valid cut.
        let bad_added = format!("{}<|a|>b{}", "alpha beta ".repeat(40), " gamma delta".repeat(40));
        let mid_added = bad_added.find("<|a|>b").unwrap() + 3;
        assert!(
            !verify_split_boundary_fast_bpe(&fast, &bad_added, mid_added, 0, true, 256),
            "must reject cut straddling an added token"
        );
        let bad_merge = format!("{}the{}", "alpha beta ".repeat(40), " gamma delta".repeat(40));
        let mid_the = bad_merge.find("the").unwrap() + 1;
        assert!(
            !verify_split_boundary_fast_bpe(&fast, &bad_merge, mid_the, 0, false, 256),
            "must reject cut straddling a merged BPE token"
        );
        let bad_blank = format!("{}alpha\n    \nbeta{}", "word ".repeat(80), " word".repeat(80));
        let mid_blank = bad_blank.find("alpha\n").unwrap() + 6;
        assert!(
            !verify_split_boundary_fast_bpe(&fast, &bad_blank, mid_blank, 0, false, 256),
            "must reject cut straddling \\n    \\n"
        );
        let good_space = chunks[0].end;
        assert!(
            verify_split_boundary_fast_bpe(&fast, &cjk_single_line, good_space, 0, true, 256),
            "must accept safe single-line space cut"
        );
        let near_prev_cut = crate::floor_char_boundary(&cjk_single_line, good_space.saturating_sub(32));
        assert!(
            !verify_split_boundary_fast_bpe(
                &fast,
                &cjk_single_line,
                good_space,
                near_prev_cut,
                true,
                256
            ),
            "must reject cut whose straddle window crosses prev_cut"
        );
        let budget = EncodeThreadBudget::new(8);
        for allow_added in [false, true] {
            let ref_tok = if allow_added { &tok } else { &ord };
            let expected = ref_tok.encode(cjk_single_line.as_str(), false).unwrap();
            let (got_ids, got_offs) = encode_with_budget_fast(
                ref_tok,
                Some((&fast, allow_added)),
                &cjk_single_line,
                false,
                true,
                &budget,
            )
            .unwrap();
            assert_eq!(got_ids.as_slice(), expected.get_ids());
            assert_eq!(got_offs.as_slice(), expected.get_offsets());
        }
    }

    #[test]
    fn fast_bpe_bit_exact_across_diverse_corpora_and_edge_cases() {
        let (tok, ord, fast, _) = build_default_synthetic_bpe();

        let cases: &[(&str, &str)] = &[
            ("empty", ""),
            ("single_ascii", "a"),
            ("single_space", " "),
            ("single_newline", "\n"),
            ("single_digit", "7"),
            (
                "ascii_prose",
                "The quick brown fox jumps over the lazy dog. Twice, in fact!\nNew paragraph with   multiple spaces.",
            ),
            (
                "contractions",
                "don't we're I'll can't they've O'Brien isn't shouldn't've 'tis 'Twas rock'n'roll it's won't you'd",
            ),
            (
                "numbers_1_to_10",
                "0 1 12 123 1234 12345 123456 1234567 12345678 123456789 1234567890 a1234b 123abc abc123 123.456 .123 123.",
            ),
            (
                "unicode_numbers",
                "²³¹¼½¾ ٠١٢٣٤٥٦٧٨٩ ０１２３４５６７８９ ⅠⅡⅢⅣ 12٣45",
            ),
            (
                "punct_letters",
                "!foo _bar $var .foo ..foo ...foo  .foo \t.foo a+b=c <tag> @user #hash ^caret ~tilde `tick |pipe \\slash /path",
            ),
            ("punct_crlf", "...---!!!\r\n\r\n ???\n\n  ...\r\nnext .é .É _é"),
            (
                "whitespace_edge",
                "   \n  \r\n \n   foo   \t\tbar\t.baz  \n  \r  \u{00A0}word \u{00A0}. \u{3000}test   ",
            ),
            ("trailing_ws", "hello   \t  \u{00A0}  "),
            ("ws_before_digits", "   123   4567   \t 89"),
            ("ws_before_cjk", "   中文   日本語   カタカナ・テスト"),
            (
                "control_chars",
                "\x00\x01\x02\x00abc\x00123\x00.\x00 \x00中\x7f\x7fxyz",
            ),
            (
                "cjk_zh_ja_ko",
                "你好世界！测试123456。\n日本語のテスト：ひらがな・カタカナ゠゛゜ゟ。\n한국어 테스트입니다! 1234",
            ),
            (
                "rare_kana_boundaries",
                "abc\u{3099}def \u{3040}\u{3097}\u{3098}\u{3099}\u{309a}\u{309b}\u{309c}\u{30a0}\u{30fb} カタカナ・テスト・123",
            ),
            (
                "combining_marks",
                "e\u{0301} a\u{0300}\u{0301} \u{0301}abc  \u{0301} .\u{0301} 1\u{0301}",
            ),
            (
                "emojis_multibyte",
                "Hello 😀🌍🚀🔥👩\u{200d}🔬👍🏽 café naïve résumé — “quotes” ©™€£¥",
            ),
            (
                "rust_code",
                "pub fn fib(n: usize) -> u64 {\n    match n {\n        0 | 1 => n as u64,\n        _ => fib(n - 1) + fib(n - 2),\n    }\n}\n",
            ),
            (
                "python_code",
                "def parse_kv(s: str) -> dict[str, int]:\n    return {k.strip(): int(v) for line in s.splitlines() if '=' in line for k, v in [line.split('=', 1)]}\n",
            ),
            (
                "cpp_code",
                "#include <vector>\ntemplate<typename T>\nconstexpr auto sum(const std::vector<T>& v) noexcept { T acc{}; for (auto& x : v) acc += x; return acc; }\n",
            ),
            (
                "added_tokens",
                "<|bos|><|system|>You are helpful.<|user|>Hi<|assistant|><think>hmm</think><|tool|><call></call><|eot|><|image|>",
            ),
            (
                "added_partials_and_adjacent",
                "<| <|sys <thin </thin <|too <|tool|><|tool|> <think><think></think><|user|>123<|assistant|><<NORM_TOKEN>>",
            ),
            ("long_pieces_gt64_ascii", &"a".repeat(250)),
            ("long_pieces_gt64_spaces", &" ".repeat(250)),
            ("long_pieces_gt64_punct", &"!".repeat(250)),
            ("long_pieces_gt64_cjk", &"中".repeat(120)),
            ("long_pieces_gt64_emoji", &"😀".repeat(80)),
        ];

        for &(label, text) in cases {
            assert_parity_case(&tok, &ord, &fast, text, label);
        }

        // Verify parity across this module's own Rust source code.
        let self_src = include_str!("fast_bpe.rs");
        assert_parity_case(&tok, &ord, &fast, self_src, "self_fast_bpe_rs");
    }

    #[test]
    fn fast_bpe_bit_exact_with_ignore_merges_true_and_false() {
        // Vocabulary words with no complete merge chain so `ignore_merges=true` MUST produce
        // single-token hits that differ from `ignore_merges=false`.
        let long_word = "supercalifragilisticexpialidocious"; // > 22 bytes (bypasses short piece cache)
        let unmerged: &[&[u8]] = &[
            b".:.:",
            b" belirtilen",
            b"'ve",
            b"testing",
            "中文".as_bytes(),
            " café".as_bytes(),
            long_word.as_bytes(),
        ];

        let (tok_im, ord_im, fast_im, _) = build_synthetic_bpe(true, unmerged, &[]);
        let (tok_no, ord_no, fast_no, _) = build_synthetic_bpe(false, unmerged, &[]);

        let sample = format!(
            "<|bos|>.:.: belirtilen we've testing 中文 café {long_word} don't 123456 normal words fallback_piece\n"
        );

        // Confirm the test fixture genuinely distinguishes `ignore_merges=true` from `false`.
        let ref_im_ids = ord_im.encode(sample.as_str(), false).unwrap();
        let ref_no_ids = ord_no.encode(sample.as_str(), false).unwrap();
        assert_ne!(
            ref_im_ids.get_ids(),
            ref_no_ids.get_ids(),
            "ignore_merges=true must produce fewer tokens on unmerged whole-word vocab entries"
        );
        assert!(ref_im_ids.get_ids().len() < ref_no_ids.get_ids().len());

        // Verify exact parity for both modes across repeated calls (exercising thread-local piece cache).
        for pass in 0..3 {
            assert_parity_case(&tok_im, &ord_im, &fast_im, &sample, &format!("ignore_merges_true_p{pass}"));
            assert_parity_case(&tok_no, &ord_no, &fast_no, &sample, &format!("ignore_merges_false_p{pass}"));
        }

        // Non-byte-level multi-char vocab entries (containing characters outside the GPT-2 256
        // byte alphabet after a valid prefix such as `"ab"`) must never pollute `WholeWordVocab`.
        let (_, _, _, im_bytes) = build_synthetic_bpe(true, unmerged, &[]);
        let mut non_bl_root: Json = serde_json::from_slice(&im_bytes).unwrap();
        let next_vocab_id = non_bl_root["model"]["vocab"].as_object().unwrap().len() as u32 + 100;
        non_bl_root["model"]["vocab"]["ab中"] = serde_json::json!(next_vocab_id);
        let non_bl_bytes = serde_json::to_vec(&non_bl_root).unwrap();
        let mut non_bl_tok = Tokenizer::from_bytes(&non_bl_bytes).unwrap();
        boundaries::preserve_offsets(&mut non_bl_tok);
        let non_bl_fast = FastByteLevelBpe::try_from_json_bytes(&non_bl_bytes, &non_bl_tok)
            .expect("non-byte-level extra vocab entry must still activate");
        let mut non_bl_ord = non_bl_tok.clone();
        non_bl_ord.with_added_vocabulary(tokenizers::AddedVocabulary::new());
        assert_parity_case(
            &non_bl_tok,
            &non_bl_ord,
            &non_bl_fast,
            "ab ab ab",
            "ignore_merges_skips_non_byte_level_vocab_entry",
        );

        // Verify exact parallel multi-chunk parity with `ignore_merges=true` (>= 256 KiB).
        let long_prompt = sample.repeat(2400);
        let budget = EncodeThreadBudget::new(8);
        for allow_added in [false, true] {
            let ref_tok = if allow_added { &tok_im } else { &ord_im };
            let expected = ref_tok.encode(long_prompt.as_str(), false).unwrap();
            let (ids, offs) = encode_with_budget_fast(
                ref_tok,
                Some((&fast_im, allow_added)),
                &long_prompt,
                false,
                true,
                &budget,
            )
            .unwrap();
            assert_eq!(ids.as_slice(), expected.get_ids());
            assert_eq!(offs.as_slice(), expected.get_offsets());
        }
    }

    #[test]
    fn fast_bpe_non_monotonic_merge_ranks_match_reference_short_and_large() {
        let b2c = gpt2_byte_to_char();
        let mut vocab = serde_json::Map::new();
        let mut next_id = 0u32;
        for &ch in &b2c {
            vocab.insert(ch.to_string(), serde_json::json!(next_id));
            next_id += 1;
        }
        // Intentionally non-monotonic rank order: `("aa", "a")` at rank 0 precedes `("a", "a")` at rank 1.
        for tok_str in ["aa", "aaa", "aaaa"] {
            vocab.insert(tok_str.to_owned(), serde_json::json!(next_id));
            next_id += 1;
        }
        let merges = serde_json::json!([["aa", "a"], ["a", "a"], ["aa", "aa"]]);
        let root = serde_json::json!({
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": [],
            "normalizer": null,
            "pre_tokenizer": {
                "type": "Sequence",
                "pretokenizers": [
                    { "type": "Split", "pattern": { "Regex": REGEX_NUM_1_TO_3 }, "behavior": "Isolated", "invert": false },
                    { "type": "Split", "pattern": { "Regex": REGEX_CJK_KANA }, "behavior": "Isolated", "invert": false },
                    { "type": "Split", "pattern": { "Regex": REGEX_WORD_PUNCT_WS }, "behavior": "Isolated", "invert": false },
                    { "type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false, "use_regex": false }
                ]
            },
            "post_processor": null,
            "decoder": null,
            "model": {
                "type": "BPE",
                "dropout": null,
                "unk_token": null,
                "continuing_subword_prefix": null,
                "end_of_word_suffix": null,
                "fuse_unk": false,
                "byte_fallback": false,
                "ignore_merges": false,
                "vocab": vocab,
                "merges": merges
            }
        });
        let bytes = serde_json::to_vec(&root).unwrap();
        let tok = Tokenizer::from_bytes(&bytes).unwrap();
        let fast = FastByteLevelBpe::try_from_json_bytes(&bytes, &tok).unwrap();

        for n in [2usize, 3, 4, 5, 7, 16, 64, 65, 130, 257] {
            let s = "a".repeat(n);
            assert_parity_case(&tok, &tok, &fast, &s, &format!("non_monotonic_a_{n}"));
        }
    }

    #[test]
    fn fast_bpe_bit_exact_all_unicode_scalars() {
        let (tok, ord, fast, _) = build_default_synthetic_bpe();
        // Exhaustively verify all 1,112,064 valid Unicode scalar values in multiple contexts
        // (isolated, after space, before ASCII letter, after punctuation).
        let mut buf = String::with_capacity(4096);
        let mut batch_idx = 0usize;
        for cp in 0u32..=0x10FFFF {
            let Some(ch) = char::from_u32(cp) else {
                continue;
            };
            buf.push(ch);
            buf.push(' ');
            buf.push(ch);
            buf.push('a');
            buf.push('.');
            buf.push(ch);
            buf.push('\n');
            if buf.len() >= 3072 {
                assert_parity_case(
                    &tok,
                    &ord,
                    &fast,
                    &buf,
                    &format!("unicode_batch_{batch_idx}_up_to_U+{cp:04X}"),
                );
                buf.clear();
                batch_idx += 1;
            }
        }
        if !buf.is_empty() {
            assert_parity_case(&tok, &ord, &fast, &buf, "unicode_batch_final");
        }
    }

    #[test]
    fn fast_bpe_bit_exact_prng_fuzz_and_parallel_chunks() {
        let (tok, ord, fast, _) = build_default_synthetic_bpe();
        // Deterministic xorshift64 PRNG fuzzing 1,500 mixed strings.
        let alphabet: &[&str] = &[
            "a", "Z", "e", "0", "9", " ", "  ", "\t", "\r", "\n", "\r\n", ".", "!", "_", "$", "+",
            "'", "'t", "'re", "<", ">", "|", "é", "\u{0301}", "\u{00A0}", "\u{3000}", "中", "あ",
            "カ", "・", "\u{3099}", "\u{309B}", "\u{30A0}", "한", "😀", "²", "٠", "\x00", "\x07",
            "<think>", "</think>", "<|tool|>", "<|user|>", "<|eot|>", "<<NORM_TOKEN>>",
        ];
        let mut rng: u64 = 0x5EED_3610_CAFE_BABEu64;
        let mut next = || -> usize {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng as usize
        };
        for case_idx in 0..1500 {
            let pieces = 1 + (next() % 28);
            let mut s = String::with_capacity(128);
            for _ in 0..pieces {
                s.push_str(alphabet[next() % alphabet.len()]);
            }
            assert_parity_case(&tok, &ord, &fast, &s, &format!("fuzz_{case_idx}"));
        }

        // Parallel multi-chunk parity across multi-line, single-line, and added-token prompts.
        let budget = EncodeThreadBudget::new(16);
        let padding_unit =
            "The quick brown fox jumps over the lazy dog 1234567890! don't Café 日本語・テスト 😀\n";
        let multiline_128k = padding_unit.repeat(7500);
        let singleline_64k =
            "alpha beta gamma delta epsilon 12345 _ident .field foo+bar we're ".repeat(5000);
        let with_added_64k =
            "<|user|>Analyze <think>step 12345</think> <|tool|> result_ok!\n".repeat(5000);

        for (label, text, allow_added) in [
            ("parallel_multiline_128k_ord", multiline_128k.as_str(), false),
            ("parallel_multiline_128k_full", multiline_128k.as_str(), true),
            ("parallel_singleline_64k_ord", singleline_64k.as_str(), false),
            ("parallel_with_added_64k_full", with_added_64k.as_str(), true),
        ] {
            let ref_tok = if allow_added { &tok } else { &ord };
            let expected = ref_tok.encode(text, false).unwrap();
            let (par_ids, par_offs) = encode_with_budget_fast(
                ref_tok,
                Some((&fast, allow_added)),
                text,
                false,
                true,
                &budget,
            )
            .unwrap();
            assert_eq!(par_ids.as_slice(), expected.get_ids(), "{label} IDs mismatch");
            assert_eq!(
                par_offs.as_slice(),
                expected.get_offsets(),
                "{label} offsets mismatch"
            );
            let (par_ids_only, par_offs_empty) = encode_with_budget_fast(
                ref_tok,
                Some((&fast, allow_added)),
                text,
                false,
                false,
                &budget,
            )
            .unwrap();
            assert_eq!(par_ids_only, par_ids, "{label} ids-only mismatch");
            assert!(par_offs_empty.is_empty());
        }
    }

    #[test]
    fn fast_bpe_parallel_chunks_guard_blank_lines_and_whitespace_added_tokens() {
        let (tok, ord, fast, _) = build_default_synthetic_bpe();

        // Direct unit check on `is_provably_safe_cut` for whitespace-only lines.
        for (sample, label) in [
            ("alpha\n    \nbeta", "spaces_blank_line"),
            ("alpha\n\t\nbeta", "tab_blank_line"),
            ("alpha\n \r\nbeta", "space_crlf_blank_line"),
            ("alpha\n\x0b\nbeta", "vtab_blank_line"),
            ("alpha\n\u{00A0}\nbeta", "nbsp_blank_line"),
        ] {
            let cut = sample.find('\n').unwrap() + 1;
            assert!(
                !fast.is_provably_safe_cut(sample, cut, false),
                "must reject cut after \\n before whitespace for {label}"
            );
            assert!(
                !fast.is_provably_safe_cut(sample, cut, true),
                "must reject cut after \\n before whitespace (allow_added) for {label}"
            );
        }
        assert!(fast.is_provably_safe_cut("alpha\nbeta", 6, false));
        assert!(fast.is_provably_safe_cut("alpha\n中文", 6, false));
        assert!(fast.is_provably_safe_cut("alpha beta", 5, false));

        // Added tokens containing `\n` or `' '` must disable the corresponding cut proof when
        // `allow_added == true`, while leaving ordinary (`allow_added == false`) proofs intact.
        let (tok_ws, _, fast_ws, _) =
            build_synthetic_bpe(false, &[], &[("<|nl\nsep|>", true, false), ("<|sp sep|>", true, false)]);
        assert!(!fast_ws.is_provably_safe_cut("alpha\nbeta", 6, true));
        assert!(!fast_ws.is_provably_safe_cut("alpha beta", 5, true));
        assert!(fast_ws.is_provably_safe_cut("alpha\nbeta", 6, false));
        assert!(fast_ws.is_provably_safe_cut("alpha beta", 5, false));
        let ws_added_prompt = "line_one <|nl\nsep|> line_two <|sp sep|> end\n".repeat(7000);
        let budget = EncodeThreadBudget::new(8);
        let expected_ws = tok_ws.encode(ws_added_prompt.as_str(), false).unwrap();
        let (got_ws_ids, got_ws_offs) = encode_with_budget_fast(
            &tok_ws,
            Some((&fast_ws, true)),
            &ws_added_prompt,
            false,
            true,
            &budget,
        )
        .unwrap();
        assert_eq!(got_ws_ids.as_slice(), expected_ws.get_ids());
        assert_eq!(got_ws_offs.as_slice(), expected_ws.get_offsets());

        // Construct >= 256 KiB prompts placing `\n    \n`, `\n\t\n`, `\n \r\n`, and `\n\u{00A0}\n`
        // directly across parallel chunk boundaries.
        let mut mixed_blank_lines = String::with_capacity(300 * 1024);
        let patterns = [
            "line_alpha 123\n    \n",
            "line_beta 456\n\t\n",
            "line_gamma 789\n \r\n",
            "line_delta 012\n\u{00A0}\n",
        ];
        for i in 0..15_000 {
            mixed_blank_lines.push_str(patterns[i % patterns.len()]);
        }
        assert!(mixed_blank_lines.len() >= 256 * 1024);

        let filler = "The quick brown fox jumps over the lazy dog 12345!\n";
        let mut boundary_targeted = String::with_capacity(300 * 1024);
        for block in 0..8 {
            while boundary_targeted.len() < block * 36_864 + 36_400 {
                boundary_targeted.push_str(filler);
            }
            boundary_targeted.push_str("boundary_anchor");
            boundary_targeted.push_str("\n    \n\t\n \r\n\u{00A0}\n    \n\t\n \r\n");
            boundary_targeted.push_str("after_blank_lines\n");
        }
        assert!(boundary_targeted.len() >= 256 * 1024);

        for (label, text) in [
            ("dense_indented_blank_lines", mixed_blank_lines.as_str()),
            ("boundary_targeted_blank_lines", boundary_targeted.as_str()),
        ] {
            for allow_added in [false, true] {
                let chunks = find_parallel_chunks_fast_bpe(&fast, text, allow_added, 8)
                    .expect("prompt >= 256 KiB must engage parallel fast-BPE chunking");
                assert!(chunks.len() >= 2, "{label} must split into >= 2 chunks");
                for range in &chunks[..chunks.len() - 1] {
                    let cut = range.end;
                    if text.as_bytes()[cut - 1] == b'\n' {
                        // SAFETY: `cut < text.len()` is a valid UTF-8 chunk boundary.
                        let cls = unsafe { classify_at(text.as_bytes(), cut) }.2;
                        assert_ne!(
                            cls,
                            CLS_SPACE,
                            "{label}: cut {cut} must never land between \\n and whitespace"
                        );
                    }
                }
                let ref_tok = if allow_added { &tok } else { &ord };
                let expected = ref_tok.encode(text, false).unwrap();
                let (par_ids, par_offs) = encode_with_budget_fast(
                    ref_tok,
                    Some((&fast, allow_added)),
                    text,
                    false,
                    true,
                    &budget,
                )
                .unwrap();
                assert_eq!(
                    par_ids.as_slice(),
                    expected.get_ids(),
                    "{label} (allow_added={allow_added}) parallel IDs mismatch"
                );
                assert_eq!(
                    par_offs.as_slice(),
                    expected.get_offsets(),
                    "{label} (allow_added={allow_added}) parallel offsets mismatch"
                );
            }
        }
    }

    #[test]
    fn fast_bpe_split_boundary_and_parallel_chunk_invariants() {
        let (tok, _, fast, _) = build_default_synthetic_bpe();
        let (tok_ws, _, fast_ws, _) = build_synthetic_bpe(
            false,
            &[],
            &[("<|nl\nsep|>", false, true), ("<|sp sep|>", false, true)],
        );

        // 1. `is_provably_safe_cut` boundary, char-boundary, Proof 1, Proof 2, and added-token
        //    guards (including normalized added tokens containing `\n` or `' '`).
        assert!(!fast.is_provably_safe_cut("alpha\nbeta", 0, false));
        assert!(!fast.is_provably_safe_cut("alpha\nbeta", 10, false));
        assert!(!fast.is_provably_safe_cut("alpha\nbeta", 11, false));
        assert!(!fast.is_provably_safe_cut("中 ", 1, false));
        assert!(fast.is_provably_safe_cut("alpha\nbeta", 6, true));
        assert!(fast.is_provably_safe_cut("alpha beta", 5, true));
        // Next byte after space is non-alphabetic `'1'` so `cut + 1` cannot spoof `cut - 1`.
        assert!(fast.is_provably_safe_cut("alpha 123", 5, false));
        assert!(!fast.is_provably_safe_cut("12345 67890", 5, false));
        assert!(!fast.is_provably_safe_cut("alpha_beta", 5, false));
        assert!(!fast_ws.is_provably_safe_cut("alpha\nbeta", 6, true));
        assert!(!fast_ws.is_provably_safe_cut("alpha beta", 5, true));
        assert!(fast_ws.is_provably_safe_cut("alpha\nbeta", 6, false));
        assert!(fast_ws.is_provably_safe_cut("alpha beta", 5, false));

        // 2. `verify_split_boundary_fast_bpe` bounds, whitespace caps, straddle margin, and
        //    minimum 2-token flank checks.
        let sample = "alpha beta gamma delta epsilon 中 zeta eta theta";
        let mid_utf8 = sample.find('中').unwrap() + 1;
        assert!(!verify_split_boundary_fast_bpe(&fast, sample, 5, 5, false, 16));
        assert!(!verify_split_boundary_fast_bpe(&fast, sample, 4, 5, false, 16));
        assert!(!verify_split_boundary_fast_bpe(&fast, sample, sample.len(), 0, false, 16));
        assert!(!verify_split_boundary_fast_bpe(&fast, sample, mid_utf8, 0, false, 16));
        assert!(!verify_split_boundary_fast_bpe(&fast, sample, sample.len() - 6, mid_utf8, false, 4));

        // Exact left-whitespace cap (`PARALLEL_ENCODE_MAX_VERIFY_WHITESPACE_BYTES` allowed, +1 rejected).
        let max_ws = PARALLEL_ENCODE_MAX_VERIFY_WHITESPACE_BYTES;
        let left_ws_ok = format!("alpha beta{} gamma delta", " ".repeat(max_ws));
        assert!(verify_split_boundary_fast_bpe(
            &fast,
            &left_ws_ok,
            10 + max_ws,
            0,
            false,
            64
        ));
        let left_ws_over = format!("alpha beta{} gamma delta", " ".repeat(max_ws + 1));
        assert!(!verify_split_boundary_fast_bpe(
            &fast,
            &left_ws_over,
            10 + max_ws + 1,
            0,
            false,
            64
        ));

        // Exact right-whitespace cap (`max_ws` allowed, +1 rejected).
        let right_ws_ok = format!("alpha beta{}gamma delta", " ".repeat(max_ws));
        assert!(verify_split_boundary_fast_bpe(&fast, &right_ws_ok, 10, 0, false, 64));
        let right_ws_over = format!("alpha beta{}gamma delta", " ".repeat(max_ws + 1));
        assert!(!verify_split_boundary_fast_bpe(&fast, &right_ws_over, 10, 0, false, 64));

        // Exact `prev_cut` straddle margin (`left_ws_start - straddle_half == prev_cut` allowed,
        // `prev_cut + 1` rejected) and non-zero `win_start` offset-shift check.
        let margin_text = "alpha beta gamma delta ".repeat(40);
        let margin_cut = 23 * 20 - 1; // right after `"delta"` before `' '`
        let margin_prev = 23 * 14; // immediately after `' '` so `expand_verify_window_edges` accepts
        let margin_half = margin_cut - margin_prev;
        assert_eq!(margin_text.as_bytes()[margin_cut], b' ');
        assert!(verify_split_boundary_fast_bpe(
            &fast,
            &margin_text,
            margin_cut,
            margin_prev,
            false,
            margin_half
        ));
        assert!(!verify_split_boundary_fast_bpe(
            &fast,
            &margin_text,
            margin_cut,
            margin_prev + 1,
            false,
            margin_half
        ));

        // Minimum 2-token left and right flank guards (`l_ids.len() >= 2`, `r_ids.len() >= 2`).
        assert_eq!(fast.encode("xy", false, false).0.len(), 2);
        assert_eq!(fast.encode(" a", false, false).0.len(), 2);
        assert!(!verify_split_boundary_fast_bpe(&fast, "a beta gamma delta", 1, 0, false, 64));
        assert!(verify_split_boundary_fast_bpe(&fast, "xy beta gamma delta", 2, 0, false, 64));
        assert!(!verify_split_boundary_fast_bpe(&fast, "alpha beta gamma ", 16, 0, false, 64));
        assert!(verify_split_boundary_fast_bpe(&fast, "alpha beta gamma a", 16, 0, false, 64));

        // 3. `find_parallel_chunks_fast_bpe` length thresholds, thread counts, target spacing,
        //    search-window cap, Step 1 / Step 2 / Step 3 isolation, and Step 3 probe cap.
        let line_unit = "alpha beta gamma\n";
        let mut exact_256k = line_unit.repeat(FAST_BPE_PARALLEL_MIN_BYTES / line_unit.len() + 1);
        exact_256k.truncate(FAST_BPE_PARALLEL_MIN_BYTES);
        assert!(find_parallel_chunks_fast_bpe(&fast, &exact_256k[..exact_256k.len() - 1], false, 8).is_none());
        assert!(find_parallel_chunks_fast_bpe(&fast, &exact_256k, false, 1).is_none());
        let chunks_256k = find_parallel_chunks_fast_bpe(&fast, &exact_256k, false, 8)
            .expect("exact 256 KiB prompt must split");
        assert_eq!(chunks_256k.len(), 2);
        assert_eq!(exact_256k.as_bytes()[chunks_256k[0].end - 1], b'\n');
        let chunks_t2 = find_parallel_chunks_fast_bpe(&fast, &exact_256k, false, 2)
            .expect("max_threads=2 at 256 KiB must split");
        assert_eq!(chunks_t2.len(), 2);

        // 512 KiB prompt with max_threads=8 -> 4 chunks (128 KiB target spacing), each cut in
        // `[target, target + PARALLEL_ENCODE_SEARCH_WINDOW_BYTES)` and after `\n` (not `' '`).
        let mut exact_512k = line_unit.repeat((512 * 1024) / line_unit.len() + 1);
        exact_512k.truncate(512 * 1024);
        let chunks_512k = find_parallel_chunks_fast_bpe(&fast, &exact_512k, false, 8)
            .expect("512 KiB prompt must split into 4 chunks");
        assert_eq!(chunks_512k.len(), 4);
        for (idx, range) in chunks_512k[..3].iter().enumerate() {
            let target = (exact_512k.len() * (idx + 1)) / 4;
            assert!(
                range.end >= target && range.end < target + PARALLEL_ENCODE_SEARCH_WINDOW_BYTES,
                "chunk {idx} cut {} outside [{target}, {})",
                range.end,
                target + PARALLEL_ENCODE_SEARCH_WINDOW_BYTES
            );
            assert_eq!(exact_512k.as_bytes()[range.end - 1], b'\n');
        }

        // Search-window cap: no cut inside `[128 KiB .. 136 KiB)` must return `None` even when
        // lines exist immediately after the 8 KiB search window.
        let mut blocked_window = String::with_capacity(256 * 1024 + 1024);
        blocked_window
            .push_str(&"x".repeat(128 * 1024 + PARALLEL_ENCODE_SEARCH_WINDOW_BYTES + 1024));
        while blocked_window.len() < 256 * 1024 + 512 {
            blocked_window.push_str(line_unit);
        }
        assert!(
            find_parallel_chunks_fast_bpe(&fast, &blocked_window, false, 8).is_none(),
            "must not search past PARALLEL_ENCODE_SEARCH_WINDOW_BYTES"
        );

        // Step 1 isolated: no spaces anywhere; 5,000-byte run around `\n` defeats Step 3.
        let mut step1_only = String::with_capacity(256 * 1024 + 1024);
        step1_only.push_str(&"a".repeat(128 * 1024 + 512));
        step1_only.push('\n');
        step1_only.push_str(&"b".repeat(128 * 1024 + 512));
        let chunks_s1 = find_parallel_chunks_fast_bpe(&fast, &step1_only, false, 8)
            .expect("Step 1 must split after \\n even with 5000+ byte runs and no spaces");
        assert_eq!(chunks_s1.len(), 2);
        assert_eq!(step1_only.as_bytes()[chunks_s1[0].end - 1], b'\n');

        // Step 2 isolated: no `\n` anywhere; 5,000-byte run around `[A-Za-z] ` defeats Step 3's
        // `expand_verify_window_edges` (> 4096 non-ws bytes), so ONLY Step 2 can succeed.
        let mut step2_only = String::with_capacity(256 * 1024 + 1024);
        step2_only.push_str(&"a".repeat(128 * 1024 + 512));
        step2_only.push(' ');
        step2_only.push_str(&"b".repeat(128 * 1024 + 512));
        let chunks_s2 = find_parallel_chunks_fast_bpe(&fast, &step2_only, false, 8)
            .expect("Step 2 must split [A-Za-z] ' ' even when Step 3 cannot verify 5000+ byte runs");
        assert_eq!(chunks_s2.len(), 2);
        assert_eq!(step2_only.as_bytes()[chunks_s2[0].end], b' ');

        // Step 2/3 added-token guard: when enabled added tokens contain ASCII whitespace,
        // heuristic space cuts and finite-window straddle verification are disabled so global
        // added-token match alignment can never be bisected.
        let single_added = "12345<|sp sep|>67890 ".repeat(14_000);
        assert!(
            find_parallel_chunks_fast_bpe(&fast_ws, &single_added, true, 8).is_none(),
            "single-line prompt with space-containing added token must fall back to sequential"
        );
        assert!(!verify_split_boundary_fast_bpe(
            &fast_ws,
            "alpha beta gamma delta",
            5,
            0,
            true,
            64
        ));
        let expected_sa = tok_ws.encode(single_added.as_str(), false).unwrap();
        let budget = EncodeThreadBudget::new(8);
        let (sa_ids, sa_offs) = encode_with_budget_fast(
            &tok_ws,
            Some((&fast_ws, true)),
            &single_added,
            false,
            true,
            &budget,
        )
        .unwrap();
        assert_eq!(sa_ids.as_slice(), expected_sa.get_ids());
        assert_eq!(sa_offs.as_slice(), expected_sa.get_offsets());

        // Step 3 probe cap (`probes >= 8` breaks; 7 failing probes before a valid space succeeds,
        // 8 failing probes before that valid space returns `None`). A 5000-byte digit run just
        // before the probes makes every space within `straddle_half` (256 B) fail
        // `expand_verify_window_edges` (> 4096 non-ws bytes), while a 300-byte digit separator
        // (`256 < 300 < 4096`) places the subsequent space clear of the 5000-byte run.
        let build_probe_prompt = |bad_probes: usize| -> String {
            const TOTAL_LEN: usize = 256 * 1024 + 4096;
            const TARGET: usize = TOTAL_LEN / 2;
            let mut s = String::with_capacity(TOTAL_LEN);
            while s.len() + 8 <= TARGET - 5000 {
                s.push_str("123 456 ");
            }
            while s.len() < TARGET + 64 {
                s.push('1');
            }
            for _ in 1..bad_probes {
                s.push_str(" 1");
            }
            s.push(' ');
            for _ in 0..300 {
                s.push('2');
            }
            s.push_str(" 789012");
            while s.len() + 8 <= TOTAL_LEN {
                s.push_str(" 123 456");
            }
            while s.len() < TOTAL_LEN {
                s.push('9');
            }
            s
        };
        let prompt_7 = build_probe_prompt(7);
        let chunks_p7 = find_parallel_chunks_fast_bpe(&fast, &prompt_7, true, 8)
            .expect("7 failing Step 3 probes before a valid space must succeed");
        assert_eq!(chunks_p7.len(), 2);
        assert_eq!(prompt_7.as_bytes()[chunks_p7[0].end], b' ');
        let prompt_8 = build_probe_prompt(8);
        assert!(
            find_parallel_chunks_fast_bpe(&fast, &prompt_8, true, 8).is_none(),
            "8 failing Step 3 probes must stop before the 9th space"
        );
        // Also confirm Step 3 cut lands on ASCII space for CJK single-line prompt.
        let cjk_256k = "中文测试 123456 日本語 987654 ".repeat(7500);
        let cjk_chunks = find_parallel_chunks_fast_bpe(&fast, &cjk_256k, true, 8).unwrap();
        assert_eq!(cjk_256k.as_bytes()[cjk_chunks[0].end], b' ');
        let _ = tok;
    }

    #[test]
    fn fast_bpe_parallel_disables_heuristic_space_cuts_with_space_added_token() {
        let b2c = gpt2_byte_to_char();
        let mut vocab = serde_json::Map::new();
        for (b, &ch) in b2c.iter().enumerate() {
            vocab.insert(ch.to_string(), serde_json::json!(b as u32));
        }
        let root = serde_json::json!({
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": [{
                "id": 256,
                "content": " a a",
                "single_word": false,
                "lstrip": false,
                "rstrip": false,
                "normalized": false,
                "special": false
            }],
            "normalizer": null,
            "pre_tokenizer": {
                "type": "Sequence",
                "pretokenizers": [
                    {
                        "type": "Split",
                        "pattern": { "Regex": REGEX_NUM_1_TO_3 },
                        "behavior": "Isolated",
                        "invert": false
                    },
                    {
                        "type": "Split",
                        "pattern": { "Regex": REGEX_CJK_KANA },
                        "behavior": "Isolated",
                        "invert": false
                    },
                    {
                        "type": "Split",
                        "pattern": { "Regex": REGEX_WORD_PUNCT_WS },
                        "behavior": "Isolated",
                        "invert": false
                    },
                    {
                        "type": "ByteLevel",
                        "add_prefix_space": false,
                        "trim_offsets": false,
                        "use_regex": false
                    }
                ]
            },
            "post_processor": {
                "type": "ByteLevel",
                "add_prefix_space": false,
                "trim_offsets": false,
                "use_regex": false
            },
            "decoder": {
                "type": "ByteLevel",
                "add_prefix_space": false,
                "trim_offsets": false,
                "use_regex": false
            },
            "model": {
                "type": "BPE",
                "dropout": null,
                "unk_token": null,
                "continuing_subword_prefix": null,
                "end_of_word_suffix": null,
                "fuse_unk": false,
                "byte_fallback": false,
                "ignore_merges": false,
                "vocab": vocab,
                "merges": []
            }
        });
        let json_bytes = serde_json::to_vec(&root).unwrap();
        let tok = Tokenizer::from_bytes(&json_bytes).unwrap();
        let fast = FastByteLevelBpe::try_from_json_bytes(&json_bytes, &tok)
            .expect("structural byte-level tokenizer must activate fast BPE");
        assert!(fast.added_has_ascii_whitespace());

        // Single-line periodic input where a finite verification window can align `" a a"` at
        // the wrong parity relative to the global start of the prompt.
        let text = "a ".repeat(131_083);
        assert!(find_parallel_chunks_fast_bpe(&fast, &text, true, 3).is_none());

        let (seq_ids, seq_offs) = fast.encode(&text, true, true);
        let budget = EncodeThreadBudget::new(3);
        let (par_ids, par_offs) =
            encode_with_budget_fast(&tok, Some((&fast, true)), &text, false, true, &budget)
                .unwrap();
        let ref_enc = tok.encode(text.as_str(), false).unwrap();

        assert_eq!(seq_ids.len(), 65_543);
        assert_eq!(par_ids, seq_ids);
        assert_eq!(par_offs, seq_offs);
        assert_eq!(par_ids.as_slice(), ref_enc.get_ids());
        assert_eq!(par_offs.as_slice(), ref_enc.get_offsets());
    }

    #[test]
    fn fast_bpe_legacy_string_merges_ignore_version_prefix_while_tuple_merges_preserve() {
        let b2c = gpt2_byte_to_char();
        let encode_bytes = |bytes: &[u8]| -> String {
            bytes.iter().map(|&b| b2c[b as usize]).collect()
        };
        let build_version_bpe = |tuple_merges: bool, include_header: bool| {
            let mut vocab = serde_json::Map::new();
            let mut next_id = 0u32;
            for &ch in &b2c {
                vocab.insert(ch.to_string(), serde_json::json!(next_id));
                next_id += 1;
            }
            let pairs: &[(&[u8], &[u8])] = &[
                (b"#", b"v"),
                (b"#v", b"e"),
                (b"#ve", b"r"),
                (b"#ver", b"s"),
                (b"#vers", b"i"),
                (b"#versi", b"o"),
                (b"#versio", b"n"),
                (b"#version", b"s"),
            ];
            let mut merges = Vec::new();
            if include_header && !tuple_merges {
                merges.push(serde_json::json!("#version: 0.2"));
            }
            for &(left_b, right_b) in pairs {
                let left = encode_bytes(left_b);
                let right = encode_bytes(right_b);
                let merged = format!("{left}{right}");
                if !vocab.contains_key(&merged) {
                    vocab.insert(merged, serde_json::json!(next_id));
                    next_id += 1;
                }
                if tuple_merges {
                    merges.push(serde_json::json!([left, right]));
                } else {
                    merges.push(serde_json::json!(format!("{left} {right}")));
                }
            }
            let root = serde_json::json!({
                "version": "1.0",
                "truncation": null,
                "padding": null,
                "added_tokens": [],
                "normalizer": null,
                "pre_tokenizer": {
                    "type": "Sequence",
                    "pretokenizers": [
                        {
                            "type": "Split",
                            "pattern": { "Regex": REGEX_NUM_1_TO_3 },
                            "behavior": "Isolated",
                            "invert": false
                        },
                        {
                            "type": "Split",
                            "pattern": { "Regex": REGEX_CJK_KANA },
                            "behavior": "Isolated",
                            "invert": false
                        },
                        {
                            "type": "Split",
                            "pattern": { "Regex": REGEX_WORD_PUNCT_WS },
                            "behavior": "Isolated",
                            "invert": false
                        },
                        {
                            "type": "ByteLevel",
                            "add_prefix_space": false,
                            "trim_offsets": false,
                            "use_regex": false
                        }
                    ]
                },
                "post_processor": {
                    "type": "ByteLevel",
                    "add_prefix_space": false,
                    "trim_offsets": false,
                    "use_regex": false
                },
                "decoder": {
                    "type": "ByteLevel",
                    "add_prefix_space": false,
                    "trim_offsets": false,
                    "use_regex": false
                },
                "model": {
                    "type": "BPE",
                    "dropout": null,
                    "unk_token": null,
                    "continuing_subword_prefix": null,
                    "end_of_word_suffix": null,
                    "fuse_unk": false,
                    "byte_fallback": false,
                    "ignore_merges": false,
                    "vocab": vocab,
                    "merges": merges
                }
            });
            let json_bytes = serde_json::to_vec(&root).unwrap();
            let tok = Tokenizer::from_bytes(&json_bytes).unwrap();
            let fast = FastByteLevelBpe::try_from_json_bytes(&json_bytes, &tok)
                .expect("valid BPE tokenizer must activate fast BPE");
            (tok, fast)
        };

        // Legacy string merges: `"#version s"` (and `"#version: 0.2"`) are skipped by `tokenizers`,
        // leaving `["#version", "s"]` (two tokens).
        for include_header in [false, true] {
            let (tok, fast) = build_version_bpe(false, include_header);
            let ref_enc = tok.encode("#versions", false).unwrap();
            let (ids, offs) = fast.encode("#versions", true, true);
            assert_eq!(ref_enc.get_ids().len(), 2);
            assert_eq!(ids.as_slice(), ref_enc.get_ids());
            assert_eq!(offs.as_slice(), ref_enc.get_offsets());
        }

        // Array-form tuple merges: `["#version", "s"]` is NOT filtered by `tokenizers`, yielding
        // `["#versions"]` (one token).
        let (tok_tuple, fast_tuple) = build_version_bpe(true, false);
        let ref_tuple = tok_tuple.encode("#versions", false).unwrap();
        let (ids_tuple, offs_tuple) = fast_tuple.encode("#versions", true, true);
        assert_eq!(ref_tuple.get_ids().len(), 1);
        assert_eq!(ids_tuple.as_slice(), ref_tuple.get_ids());
        assert_eq!(offs_tuple.as_slice(), ref_tuple.get_offsets());
    }
}
