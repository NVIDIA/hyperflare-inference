/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Measures latency and peak host heap allocation of `Frontend::render_chat` when
//! request text spells a control token, exercising `Frontend::push_segment` against
//! the host headroom left unallocated by `flare_selene::offload::host_pool_budget`.
//!
//! Run with default synthetic byte-level BPE tokenizer:
//!   cargo bench --manifest-path helios/Cargo.toml --features frontend --bench push_segment
//!
//! Run against a checkpoint tokenizer:
//!   cargo bench --manifest-path helios/Cargo.toml --features frontend --bench push_segment -- \
//!     --tokenizer /path/to/tokenizer.json \
//!     --tokenizer-config /path/to/tokenizer_config.json \
//!     [--chat-template /path/to/chat_template.jinja] \
//!     [--control '<|im_end|>']

use std::alloc::{GlobalAlloc, Layout, System};
use std::collections::BTreeMap;
use std::fs;
use std::hint::black_box;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicIsize, AtomicUsize, Ordering::Relaxed};
use std::time::Instant;

use flare_helios::frontend::{Asset, Frontend, FrontendAssets, TokenizerSettings};
use flare_selene::offload::{host_pool_budget_and_total, host_reserve_bytes};
use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};

struct CountingAllocator;

static COUNTING: AtomicBool = AtomicBool::new(false);
static ALLOCATIONS: AtomicUsize = AtomicUsize::new(0);
static BYTES: AtomicUsize = AtomicUsize::new(0);
static LIVE: AtomicIsize = AtomicIsize::new(0);
static PEAK: AtomicIsize = AtomicIsize::new(0);

fn record_alloc(size: usize) {
    if COUNTING.load(Relaxed) {
        ALLOCATIONS.fetch_add(1, Relaxed);
        BYTES.fetch_add(size, Relaxed);
        let live = LIVE.fetch_add(size as isize, Relaxed) + size as isize;
        PEAK.fetch_max(live, Relaxed);
    }
}

fn record_dealloc(size: usize) {
    if COUNTING.load(Relaxed) {
        LIVE.fetch_sub(size as isize, Relaxed);
    }
}

unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let ptr = unsafe { System.alloc(layout) };
        if !ptr.is_null() {
            record_alloc(layout.size());
        }
        ptr
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        record_dealloc(layout.size());
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        let ptr = unsafe { System.alloc_zeroed(layout) };
        if !ptr.is_null() {
            record_alloc(layout.size());
        }
        ptr
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let new_ptr = unsafe { System.realloc(ptr, layout, new_size) };
        if !new_ptr.is_null() && COUNTING.load(Relaxed) {
            ALLOCATIONS.fetch_add(1, Relaxed);
            BYTES.fetch_add(new_size, Relaxed);
            let delta = new_size as isize - layout.size() as isize;
            let live = LIVE.fetch_add(delta, Relaxed) + delta;
            PEAK.fetch_max(live, Relaxed);
        }
        new_ptr
    }
}

#[global_allocator]
static ALLOCATOR: CountingAllocator = CountingAllocator;

#[cfg(target_os = "linux")]
fn proc_status_kb(field: &str) -> Option<u64> {
    let text = fs::read_to_string("/proc/self/status").ok()?;
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix(field) {
            let kb: u64 = rest.split_whitespace().next()?.parse().ok()?;
            return Some(kb);
        }
    }
    None
}

#[cfg(not(target_os = "linux"))]
fn proc_status_kb(_field: &str) -> Option<u64> {
    None
}

fn asset_from_path(path: PathBuf) -> Result<Asset, String> {
    let bytes = fs::read(&path).map_err(|e| format!("read {}: {e}", path.display()))?;
    Ok(Asset {
        range: None,
        sha256: format!("{:x}", Sha256::digest(&bytes)),
        path,
    })
}

fn tokens_from_config(path: &PathBuf) -> Result<TokenizerSettings, String> {
    let bytes = fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?;
    let source: Value =
        serde_json::from_slice(&bytes).map_err(|e| format!("parse {}: {e}", path.display()))?;
    let content = |value: &Value| value.get("content").unwrap_or(value).clone();
    let mut settings = Map::new();
    for name in [
        "bos_token",
        "eos_token",
        "unk_token",
        "sep_token",
        "pad_token",
        "cls_token",
        "mask_token",
    ] {
        if let Some(value) = source.get(name).filter(|v| !v.is_null()) {
            settings.insert(name.into(), content(value));
        }
    }
    if let Some(values) = source
        .get("additional_special_tokens")
        .and_then(Value::as_array)
    {
        settings.insert(
            "additional_special_tokens".into(),
            json!({"values": values.iter().map(content).collect::<Vec<_>>()}),
        );
    }
    serde_json::from_value(settings.into()).map_err(|e| e.to_string())
}

fn synthetic_frontend() -> Result<(Frontend, PathBuf), String> {
    let dir =
        std::env::temp_dir().join(format!("helios-push-segment-bench-{}", std::process::id()));
    fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
    let mut vocab = BTreeMap::new();
    let mut next_id = 0u32;
    for b in 32u8..=126u8 {
        let s = if b == b' ' {
            "Ġ".to_string()
        } else {
            (b as char).to_string()
        };
        vocab.insert(s, next_id);
        next_id += 1;
    }
    vocab.insert("Ċ".to_string(), next_id);
    next_id += 1;
    let tok_json = json!({
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": [
            {"id": next_id, "content": "<|im_start|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
            {"id": next_id + 1, "content": "<|im_end|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}
        ],
        "normalizer": null,
        "pre_tokenizer": {
            "type": "ByteLevel",
            "add_prefix_space": false,
            "trim_offsets": true,
            "use_regex": true
        },
        "post_processor": null,
        "decoder": {
            "type": "ByteLevel",
            "add_prefix_space": true,
            "trim_offsets": true,
            "use_regex": true
        },
        "model": {
            "type": "BPE",
            "dropout": null,
            "unk_token": null,
            "continuing_subword_prefix": "",
            "end_of_word_suffix": "",
            "fuse_unk": false,
            "byte_fallback": false,
            "vocab": vocab,
            "merges": []
        }
    });
    let tok_path = dir.join("tokenizer.json");
    fs::write(&tok_path, serde_json::to_vec(&tok_json).unwrap()).map_err(|e| e.to_string())?;
    let tmpl_path = dir.join("chat_template.jinja");
    fs::write(
        &tmpl_path,
        "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% mark %}{% endfor %}<|im_start|>assistant\n",
    )
    .map_err(|e| e.to_string())?;
    let tokens: TokenizerSettings = serde_json::from_value(json!({
        "eos_token": "<|im_end|>",
        "additional_special_tokens": {"values": ["<|im_start|>", "<|im_end|>"]}
    }))
    .map_err(|e| e.to_string())?;
    let frontend = Frontend::load(
        FrontendAssets {
            tokenizer: asset_from_path(tok_path)?,
            tokens,
            chat_template: Some(asset_from_path(tmpl_path)?),
        },
        Map::new(),
    )
    .map_err(|e| e.to_string())?;
    Ok((frontend, dir))
}

fn build_prompt(target_bytes: usize, control: &str, mode: &str) -> String {
    let line = "The quick brown fox jumps over the lazy dog while serving CUDA graphs at 1048576 tokens.\n";
    let mut out = String::with_capacity(target_bytes + 256);
    let mut inserted_mid = false;
    let mut since_ctrl = 0usize;
    while out.len() < target_bytes {
        if mode == "one_control" && !inserted_mid && out.len() >= target_bytes / 2 {
            out.push_str("literal ");
            out.push_str(control);
            out.push_str(" marker\n");
            inserted_mid = true;
        } else if mode == "sparse_controls" && since_ctrl >= 64 * 1024 {
            out.push_str("literal ");
            out.push_str(control);
            out.push_str(" marker\n");
            since_ctrl = 0;
        } else if mode == "dense_controls" && since_ctrl >= 4096 {
            out.push_str("literal ");
            out.push_str(control);
            out.push_str(" marker\n");
            since_ctrl = 0;
        } else {
            out.push_str(line);
            since_ctrl += line.len();
        }
    }
    out
}

fn measure_case(
    frontend: &Frontend,
    label: &str,
    prompt: &str,
    iterations: usize,
    headroom_bytes: u64,
) -> Result<(), String> {
    let messages = vec![json!({"role": "user", "content": prompt})];
    let mut options = Map::new();
    options.insert("add_generation_prompt".into(), Value::Bool(true));

    // Warmup
    let warmup = frontend
        .render_chat(&messages, &options)
        .map_err(|e| e.to_string())?;
    let token_count = warmup.token_ids.len();
    black_box(&warmup.token_ids);
    drop(warmup);

    let mut times_us = Vec::with_capacity(iterations);
    for _ in 0..iterations {
        let t0 = Instant::now();
        let out = frontend
            .render_chat(&messages, &options)
            .map_err(|e| e.to_string())?;
        black_box(&out.token_ids);
        times_us.push(t0.elapsed().as_micros());
    }
    times_us.sort_unstable();
    let median_us = times_us[times_us.len() / 2];
    let max_us = *times_us.last().unwrap();

    ALLOCATIONS.store(0, Relaxed);
    BYTES.store(0, Relaxed);
    LIVE.store(0, Relaxed);
    PEAK.store(0, Relaxed);
    COUNTING.store(true, Relaxed);
    let out = frontend
        .render_chat(&messages, &options)
        .map_err(|e| e.to_string())?;
    black_box(&out.token_ids);
    let peak_with_out = PEAK.load(Relaxed).max(0) as u64;
    drop(out);
    COUNTING.store(false, Relaxed);

    let allocs = ALLOCATIONS.load(Relaxed);
    let total_alloc_bytes = BYTES.load(Relaxed) as u64;
    let pct_headroom = (peak_with_out as f64) * 100.0 / (headroom_bytes as f64);
    let vm_rss_mib = proc_status_kb("VmRSS:").unwrap_or(0) as f64 / 1024.0;
    let vm_hwm_mib = proc_status_kb("VmHWM:").unwrap_or(0) as f64 / 1024.0;

    println!(
        "{label:<24} tokens={token_count:>9} median_ms={:>8.2} max_ms={:>8.2} peak_live_mib={:>7.2} ({:>5.2}% headroom) total_alloc_mib={:>8.2} allocs={allocs:>9} vm_rss_mib={vm_rss_mib:>7.1} vm_hwm_mib={vm_hwm_mib:>7.1}",
        median_us as f64 / 1000.0,
        max_us as f64 / 1000.0,
        peak_with_out as f64 / (1024.0 * 1024.0),
        pct_headroom,
        total_alloc_bytes as f64 / (1024.0 * 1024.0),
    );
    Ok(())
}

fn validate_control_token(frontend: &Frontend, control: &str) -> Result<(), String> {
    if control.is_empty() {
        return Err("--control must not be empty".into());
    }
    let encoded = frontend.encode(control, false).map_err(|e| e.to_string())?;
    let added = frontend
        .tokenizer()
        .get_added_vocabulary()
        .get_added_tokens_decoder();
    let [control_id] = encoded.as_slice() else {
        return Err(format!(
            "--control {control:?} does not encode to a single added token (got {encoded:?}); pass a control token of the loaded tokenizer"
        ));
    };
    if !added.contains_key(control_id) {
        return Err(format!(
            "--control {control:?} (id {control_id}) is not an added token of the loaded tokenizer"
        ));
    }
    let messages = vec![json!({"role": "user", "content": format!("before {control} after")})];
    let mut options = Map::new();
    options.insert("add_generation_prompt".into(), Value::Bool(true));
    let rendered = frontend
        .render_chat(&messages, &options)
        .map_err(|e| e.to_string())?;
    let first_pass = frontend
        .encode(&rendered.text, false)
        .map_err(|e| e.to_string())?;
    let rendered_count = rendered
        .token_ids
        .iter()
        .filter(|&&id| id == *control_id)
        .count();
    let first_pass_count = first_pass.iter().filter(|&&id| id == *control_id).count();
    if rendered_count >= first_pass_count {
        return Err(format!(
            "--control {control:?} (id {control_id}) is treated as a lexical added token rather than a control; pass a special or template control token"
        ));
    }
    Ok(())
}

fn main() -> Result<(), String> {
    let args: Vec<String> = std::env::args().collect();
    let mut tok_path: Option<PathBuf> = None;
    let mut cfg_path: Option<PathBuf> = None;
    let mut tmpl_path: Option<PathBuf> = None;
    let mut control = "<|im_end|>".to_string();
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--tokenizer" => {
                i += 1;
                tok_path = Some(PathBuf::from(
                    args.get(i).ok_or("missing --tokenizer value")?,
                ));
            }
            "--tokenizer-config" => {
                i += 1;
                cfg_path = Some(PathBuf::from(
                    args.get(i).ok_or("missing --tokenizer-config value")?,
                ));
            }
            "--chat-template" => {
                i += 1;
                tmpl_path = Some(PathBuf::from(
                    args.get(i).ok_or("missing --chat-template value")?,
                ));
            }
            "--control" => {
                i += 1;
                control = args.get(i).ok_or("missing --control value")?.clone();
            }
            "--bench" => {}
            other => return Err(format!("unknown argument: {other}")),
        }
        i += 1;
    }

    if tok_path.is_some() != cfg_path.is_some() {
        return Err("--tokenizer and --tokenizer-config must be provided together".into());
    }
    if tmpl_path.is_some() && tok_path.is_none() {
        return Err("--chat-template requires --tokenizer and --tokenizer-config".into());
    }

    let mut temp_dir = None;
    let frontend = if let (Some(tp), Some(cp)) = (tok_path, cfg_path) {
        let mp = match tmpl_path {
            Some(path) => path,
            None => {
                let dir = std::env::temp_dir()
                    .join(format!("helios-push-segment-tmpl-{}", std::process::id()));
                fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
                let path = dir.join("chat_template.jinja");
                fs::write(
                    &path,
                    "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% mark %}{% endfor %}<|im_start|>assistant\n",
                )
                .map_err(|e| e.to_string())?;
                temp_dir = Some(dir);
                path
            }
        };
        Frontend::load(
            FrontendAssets {
                tokenizer: asset_from_path(tp)?,
                tokens: tokens_from_config(&cp)?,
                chat_template: Some(asset_from_path(mp)?),
            },
            Map::new(),
        )
        .map_err(|e| e.to_string())?
    } else {
        let (f, dir) = synthetic_frontend()?;
        temp_dir = Some(dir);
        f
    };

    validate_control_token(&frontend, &control)?;

    let (_, total_host) = host_pool_budget_and_total(0).map_err(|e| e.to_string())?;
    let headroom = host_reserve_bytes(total_host);
    println!(
        "host_mem_gib={:.2} headroom_gib={:.2} control={control:?}",
        total_host as f64 / (1u64 << 30) as f64,
        headroom as f64 / (1u64 << 30) as f64,
    );

    let cases = [
        (16 * 1024, "16KiB", 11),
        (256 * 1024, "256KiB", 7),
        (1024 * 1024, "1MiB", 5),
        (4 * 1024 * 1024, "4MiB", 3),
    ];
    for (bytes, size_label, iters) in cases {
        let modes: &[&str] = if bytes >= 256 * 1024 {
            &["clean", "one_control", "sparse_controls", "dense_controls"]
        } else {
            &["clean", "one_control", "dense_controls"]
        };
        for mode in modes {
            let prompt = build_prompt(bytes, &control, mode);
            measure_case(
                &frontend,
                &format!("{size_label}_{mode}"),
                &prompt,
                iters,
                headroom,
            )?;
        }
    }

    if let Some(dir) = temp_dir {
        let _ = fs::remove_dir_all(dir);
    }
    Ok(())
}
