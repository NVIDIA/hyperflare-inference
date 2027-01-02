/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Release-mode CPU encode throughput benchmark comparing single-threaded Hugging Face
//! `tokenizers` (`Tokenizer::encode`, `T=1`) against full-text single-threaded
//! `Frontend::encode_ordinary_fast` (`T=1`) and parallel-eligible `Frontend::encode_ordinary`
//! (`T<=min(available_parallelism, 16)` at or above the active encoder's parallel threshold:
//! 256 KiB when `FastByteLevelBpe` is active, 32 KiB on `tokenizers` fallback).
//!
//! Both `Frontend::encode_ordinary_fast` and `Frontend::encode_ordinary` encode the complete
//! prompt into a single returned `Vec<u32>` with bit-exact token-ID parity asserted against
//! `tokenizers` before timing. Two workloads are measured:
//! 1. Structured prose/code (cache-friendly repeated vocabulary).
//! 2. High-cardinality random alphabetic words (8-13 byte `[\p{L}]+` pieces drawn from a
//!    PRNG so distinct pieces exceed the 1,024-slot thread-local piece cache by >4x-300x).
//!
//! Run with the self-contained 66,256-vocab / 66,000-merge synthetic BPE model:
//!   cargo bench --locked --manifest-path helios/Cargo.toml --features frontend --bench fast_bpe
//!
//! Run against a real checkpoint `tokenizer.json`:
//!   cargo bench --locked --manifest-path helios/Cargo.toml --features frontend --bench fast_bpe -- \
//!     --tokenizer /path/to/tokenizer.json

use std::collections::HashSet;
use std::fs;
use std::hint::black_box;
use std::path::PathBuf;
use std::time::Instant;

use flare_helios::frontend::{
    Asset, Frontend, FrontendAssets, FrontendSettings, PromptEncoder, TemplateEncoding,
    TokenizerSettings,
};
use serde_json::{Map, Value as Json, json};
use sha2::{Digest, Sha256};
use tokenizers::Tokenizer;

const REGEX_NUM_1_TO_3: &str = r"\p{N}{1,3}";
const REGEX_CJK_KANA: &str = "[\u{4e00}-\u{9fa5}\u{3040}-\u{309f}\u{30a0}-\u{30ff}]+";
const REGEX_WORD_PUNCT_WS: &str = concat!(
    r##"[!"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~][A-Za-z]+|"##,
    "[^\r\n\\p{L}\\p{P}\\p{S}]?[\\p{L}\\p{M}]+|",
    " ?[\\p{P}\\p{S}]+[\r\n]*|",
    "\\s*[\r\n]+|\\s+(?!\\S)|\\s+"
);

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

fn build_synthetic_66k_tokenizer_bytes() -> Vec<u8> {
    let b2c = gpt2_byte_to_char();
    let encode_bytes = |raw: &[u8]| -> String { raw.iter().map(|&b| b2c[b as usize]).collect() };
    let mut vocab = Map::new();
    let mut next_id = 0u32;
    for &ch in &b2c {
        vocab.insert(ch.to_string(), json!(next_id));
        next_id += 1;
    }
    let mut merges: Vec<Json> = Vec::with_capacity(66_500);
    let mut seen_pairs: HashSet<(String, String)> = HashSet::with_capacity(66_500);
    fn push_merge(
        vocab: &mut Map<String, Json>,
        merges: &mut Vec<Json>,
        seen_pairs: &mut HashSet<(String, String)>,
        next_id: &mut u32,
        left: &str,
        right: &str,
    ) {
        if seen_pairs.insert((left.to_owned(), right.to_owned())) {
            let merged = format!("{left}{right}");
            if !vocab.contains_key(&merged) {
                vocab.insert(merged, json!(*next_id));
                *next_id += 1;
            }
            merges.push(json!([left, right]));
        }
    }
    for word in [
        "In", " distributed", " inference", " systems", " prefill", " latency", " scales",
        " with", " prompt", " length", " KV", " cache", " page", " alignment", " and",
        " tokenizer", " throughput", " across", " worker", " threads", "fn", " schedule",
        "_chunk", "pos", " usize", " len", " min", "Measurements", " recorded", " at",
        " tokens", "section", " value", "hyper", "micro", "quant", "tensor", "sched",
        "prefill", "decode", "kernel", "stream", "radix", "graph", "layer", "block",
        "chunk", "token", "alpha", "beta", "gamma", "delta", "omega", "sigma", "theta",
        "kappa", "lambda", "vector", "matrix", "scalar", "buffer", "offset", "cursor",
        "window", " ->", " (", ", ", "): ", " {", " +", ").", "}\n", ".\n", "  ", "    ",
        "12", "123", "524", "288", "819", "327", "131", "072", "262", "144",
    ] {
        let raw = word.as_bytes();
        if raw.len() < 2 {
            continue;
        }
        let mut acc = encode_bytes(&raw[..1]);
        for &b in &raw[1..] {
            let r = encode_bytes(&[b]);
            push_merge(&mut vocab, &mut merges, &mut seen_pairs, &mut next_id, &acc, &r);
            acc.push_str(&r);
        }
    }
    // Fill remaining merge table entries deterministically up to 66,000 merges (524,288 flat slots = 8 MiB).
    'fill: for a in 0u8..=255 {
        let sa = b2c[a as usize].to_string();
        for b in 0u8..=255 {
            if merges.len() >= 66_000 {
                break 'fill;
            }
            let sb = b2c[b as usize].to_string();
            push_merge(&mut vocab, &mut merges, &mut seen_pairs, &mut next_id, &sa, &sb);
        }
    }
    'fill2: for a in 0u8..=255 {
        let left = format!("{}{}", b2c[b'a' as usize], b2c[a as usize]);
        if !vocab.contains_key(&left) {
            continue;
        }
        for b in 0u8..=255 {
            if merges.len() >= 66_000 {
                break 'fill2;
            }
            let right = b2c[b as usize].to_string();
            push_merge(&mut vocab, &mut merges, &mut seen_pairs, &mut next_id, &left, &right);
        }
    }
    let root = json!({
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": [
            {"id": next_id, "content": "<|bos|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
            {"id": next_id + 1, "content": "<|eot|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}
        ],
        "normalizer": {"type": "Sequence", "normalizers": []},
        "pre_tokenizer": {
            "type": "Sequence",
            "pretokenizers": [
                {"type": "Split", "pattern": {"Regex": REGEX_NUM_1_TO_3}, "behavior": "Isolated", "invert": false},
                {"type": "Split", "pattern": {"Regex": REGEX_CJK_KANA}, "behavior": "Isolated", "invert": false},
                {"type": "Split", "pattern": {"Regex": REGEX_WORD_PUNCT_WS}, "behavior": "Isolated", "invert": false},
                {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false, "use_regex": false}
            ]
        },
        "post_processor": {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false, "use_regex": false},
        "decoder": {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false, "use_regex": false},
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
    serde_json::to_vec(&root).unwrap()
}

const FAST_BPE_PARALLEL_MIN_BYTES: usize = 256 * 1024;
const FAST_BPE_PARALLEL_TARGET_CHUNK_BYTES: usize = 128 * 1024;
const FALLBACK_PARALLEL_MIN_BYTES: usize = 32 * 1024;
const FALLBACK_PARALLEL_TARGET_CHUNK_BYTES: usize = 16 * 1024;
const PARALLEL_ENCODE_MAX_THREADS: usize = 16;

fn default_parallel_encode_threads() -> usize {
    std::thread::available_parallelism()
        .map_or(1, std::num::NonZeroUsize::get)
        .min(PARALLEL_ENCODE_MAX_THREADS)
}

fn active_parallel_threads(
    prompt_bytes: usize,
    max_threads: usize,
    native_fast_bpe: bool,
) -> usize {
    let (min_bytes, target_chunk) = if native_fast_bpe {
        (
            FAST_BPE_PARALLEL_MIN_BYTES,
            FAST_BPE_PARALLEL_TARGET_CHUNK_BYTES,
        )
    } else {
        (FALLBACK_PARALLEL_MIN_BYTES, FALLBACK_PARALLEL_TARGET_CHUNK_BYTES)
    };
    if prompt_bytes < min_bytes {
        1
    } else {
        max_threads.min(prompt_bytes / target_chunk).max(1)
    }
}

fn median_ms(iters: usize, mut f: impl FnMut()) -> f64 {
    f(); // warmup
    let mut samples = Vec::with_capacity(iters);
    for _ in 0..iters {
        let t0 = Instant::now();
        f();
        samples.push(t0.elapsed().as_secs_f64() * 1000.0);
    }
    samples.sort_by(f64::total_cmp);
    samples[samples.len() / 2]
}

fn main() -> Result<(), String> {
    let args: Vec<String> = std::env::args().collect();
    let mut tok_path: Option<PathBuf> = None;
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--tokenizer" => {
                i += 1;
                tok_path = Some(PathBuf::from(
                    args.get(i).ok_or("missing --tokenizer value")?,
                ));
            }
            "--bench" => {}
            other => return Err(format!("unknown argument: {other}")),
        }
        i += 1;
    }

    let mut temp_dir = None;
    let (tok_file, tok_bytes) = if let Some(path) = tok_path {
        let abs = fs::canonicalize(&path).map_err(|e| format!("canonicalize {}: {e}", path.display()))?;
        let bytes = fs::read(&abs).map_err(|e| format!("read {}: {e}", abs.display()))?;
        (abs, bytes)
    } else {
        let dir = std::env::temp_dir().join(format!("helios-fast-bpe-bench-{}", std::process::id()));
        fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
        let path = dir.join("tokenizer.json");
        let bytes = build_synthetic_66k_tokenizer_bytes();
        fs::write(&path, &bytes).map_err(|e| e.to_string())?;
        temp_dir = Some(dir);
        (path, bytes)
    };

    let settings = FrontendSettings {
        prompt_encoder: PromptEncoder::RawText,
        image_placeholder_token_id: None,
        tokenizer: TokenizerSettings::default(),
        eos_token_ids: Vec::new(),
        template_encoding: TemplateEncoding::Text,
        #[cfg(feature = "images")]
        image: None,
        #[cfg(feature = "images")]
        video: None,
    };
    let frontend = Frontend::load_with_settings(
        FrontendAssets {
            tokenizer: Asset {
                path: tok_file,
                range: None,
                sha256: format!("{:x}", Sha256::digest(&tok_bytes)),
            },
            tokens: TokenizerSettings::default(),
            chat_template: None,
        },
        Map::new(),
        &settings,
    )
    .map_err(|e| e.to_string())?;

    let mut ref_ord = Tokenizer::from_bytes(&tok_bytes).map_err(|e| e.to_string())?;
    ref_ord.with_truncation(None).map_err(|e| e.to_string())?;
    ref_ord.with_padding(None);
    ref_ord.with_added_vocabulary(tokenizers::AddedVocabulary::new());

    let max_threads = default_parallel_encode_threads();
    let native_active = frontend.native_byte_level_bpe_active();
    let (threshold_kib, chunk_kib, encoder_label) = if native_active {
        (
            FAST_BPE_PARALLEL_MIN_BYTES / 1024,
            FAST_BPE_PARALLEL_TARGET_CHUNK_BYTES / 1024,
            "native FastByteLevelBpe",
        )
    } else {
        (
            FALLBACK_PARALLEL_MIN_BYTES / 1024,
            FALLBACK_PARALLEL_TARGET_CHUNK_BYTES / 1024,
            "tokenizers fallback",
        )
    };
    println!(
        "Benchmark model: vocab={}, encoder={encoder_label} (Frontend parallel budget: T<={max_threads} at >= {threshold_kib} KiB / {chunk_kib} KiB chunks; T=1 below {threshold_kib} KiB)",
        frontend.tokenizer().get_vocab_size(false),
    );

    let bench_prompt = |label: &str,
                        label_width: usize,
                        prompt: &str,
                        note: &str,
                        iters: usize|
     -> Result<(), String> {
        let ref_ids = ref_ord
            .encode(prompt, false)
            .map_err(|e| e.to_string())?
            .get_ids()
            .to_vec();
        let fast_t1_ids = frontend
            .encode_ordinary_fast(prompt)
            .map_err(|e| e.to_string())?;
        if fast_t1_ids != ref_ids {
            return Err(format!("{label}: encode_ordinary_fast bit-exact parity failed"));
        }
        let fast_par_ids = frontend
            .encode_ordinary(prompt)
            .map_err(|e| e.to_string())?;
        if fast_par_ids != ref_ids {
            return Err(format!("{label}: encode_ordinary bit-exact parity failed"));
        }
        let actual_toks = ref_ids.len();
        let mb = prompt.len() as f64 / (1024.0 * 1024.0);
        let active_t = active_parallel_threads(prompt.len(), max_threads, native_active);
        let ref_t1_ms = median_ms(iters, || {
            let r = ref_ord.encode(prompt, false).unwrap();
            black_box(r.get_ids().len());
        });
        let fast_t1_ms = median_ms(iters, || {
            let r = frontend.encode_ordinary_fast(prompt).unwrap();
            black_box(r.len());
        });
        let suffix = if note.is_empty() {
            String::new()
        } else {
            format!(", {note}")
        };
        if active_t == 1 {
            println!(
                "  {label:label_width$} ({actual_toks:7} tok, {mb:5.2} MiB{suffix}): tokenizers[T=1]={ref_t1_ms:7.2}ms | Frontend::encode_ordinary_fast[T=1]={fast_t1_ms:6.2}ms ({:.0} MiB/s, {:.1}x vs T=1)",
                mb / (fast_t1_ms / 1000.0),
                ref_t1_ms / fast_t1_ms,
            );
        } else {
            let fast_par_ms = median_ms(iters, || {
                let r = frontend.encode_ordinary(prompt).unwrap();
                black_box(r.len());
            });
            println!(
                "  {label:label_width$} ({actual_toks:7} tok, {mb:5.2} MiB{suffix}): tokenizers[T=1]={ref_t1_ms:7.2}ms | Frontend::encode_ordinary_fast[T=1]={fast_t1_ms:6.2}ms ({:.0} MiB/s, {:.1}x vs T=1) | Frontend::encode_ordinary[T<={active_t}]={fast_par_ms:6.2}ms ({:.0} MiB/s, {:.1}x vs T=1)",
                mb / (fast_t1_ms / 1000.0),
                ref_t1_ms / fast_t1_ms,
                mb / (fast_par_ms / 1000.0),
                ref_t1_ms / fast_par_ms,
            );
        }
        Ok(())
    };

    let block = concat!(
        "In distributed inference systems, prefill latency scales with prompt length, ",
        "KV cache page alignment, and tokenizer throughput across worker threads.\n",
        "fn schedule_chunk(pos: usize, len: usize) -> usize { (pos + len).min(524288) }\n",
        "Measurements recorded at 8192, 32768, 131072, 262144, and 524288 tokens.\n",
    );
    let block_tokens = frontend
        .encode_ordinary(block)
        .map_err(|e| e.to_string())?
        .len();

    let make_prompt = |target_tokens: usize| -> String {
        let reps = target_tokens.div_ceil(block_tokens);
        let mut s = String::with_capacity(reps * block.len());
        for i in 0..reps {
            s.push_str(block);
            if i % 16 == 0 {
                s.push_str(&format!("section_{i}: value={}\n", i * 17 + 3));
            }
        }
        s
    };

    println!("=== Byte-Level BPE CPU Benchmark (structured prose/code, ids-only) ===");
    for (label, target_toks) in [
        ("8K", 8_192usize),
        ("32K", 32_768usize),
        ("128K", 131_072usize),
        ("256K", 262_144usize),
        ("512K", 524_288usize),
    ] {
        let prompt = make_prompt(target_toks);
        let iters = if target_toks >= 262_144 { 5 } else { 9 };
        bench_prompt(label, 4, &prompt, "", iters)?;
    }

    println!("=== High-Cardinality Alphabetic Piece-Cache-Miss Stress (unique 7-12 char words) ===");
    let make_high_cardinality = |target_bytes: usize| -> (String, usize, usize) {
        let mut s = String::with_capacity(target_bytes + 256);
        let mut rng = 0x5EED_CAFE_BABE_1234u64;
        let mut col = 0usize;
        let mut total_words = 0usize;
        let mut distinct: HashSet<String> = HashSet::with_capacity(target_bytes / 10);
        let mut word = String::with_capacity(12);
        while s.len() < target_bytes {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            let word_len = 7 + ((rng as usize) % 6); // 7..=12 ASCII letters (8..=13 B with leading space)
            word.clear();
            let mut bits = rng;
            for j in 0..word_len {
                if j == 6 {
                    bits ^= bits << 13;
                    bits ^= bits >> 7;
                    bits ^= bits << 17;
                }
                let ch = b'a' + ((bits % 26) as u8);
                bits /= 26;
                word.push(ch as char);
            }
            if col > 0 {
                s.push(' ');
            }
            s.push_str(&word);
            distinct.insert(word.clone());
            total_words += 1;
            col += 1;
            if col >= 12 {
                s.push('\n');
                col = 0;
            }
        }
        (s, distinct.len(), total_words)
    };
    for (label, bytes_target) in [
        ("8K-HC", 52 * 1024usize),
        ("32K-HC", 208 * 1024usize),
        ("128K-HC", 832 * 1024usize),
        ("256K-HC", 1664 * 1024usize),
        ("512K-HC", 3328 * 1024usize),
    ] {
        let (prompt, distinct_words, total_words) = make_high_cardinality(bytes_target);
        let note = format!("distinct={distinct_words}/{total_words}");
        let iters = if bytes_target >= 1664 * 1024 { 5 } else { 7 };
        bench_prompt(label, 7, &prompt, &note, iters)?;
    }

    if let Some(dir) = temp_dir {
        let _ = fs::remove_dir_all(dir);
    }
    Ok(())
}
