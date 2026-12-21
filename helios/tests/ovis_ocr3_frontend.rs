/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

#![cfg(all(feature = "server", feature = "images"))]

use flare_helios::{
    frontend::{
        Asset, Frontend, FrontendAssets, RenderedPrompt, TemplateEncoding,
        images::{ImageLimits, ImageProcessor, ImageSettings, QwenImageSettings, RgbImage},
    },
    model::{
        ModelConfig, SamplingParameters, VisionCapabilities,
        contract::{
            CacheContract, FrontendContract, GraphContract, ImageLayoutKind, ImagePreparationKind,
            ImageSpan, ImageTokenLayout, PreparedContract,
        },
        prepare_input,
    },
    scheduler::SchedulerLimits,
};
use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};
use tokenizers::{
    AddedToken, Tokenizer,
    models::bpe::{BPE, Vocab},
    pre_tokenizers::whitespace::Whitespace,
};

const START_TOKEN: u32 = 10;
const IMAGE_TOKEN: u32 = 11;
const END_TOKEN: u32 = 12;
const VIDEO_TOKEN: u32 = 13;

const BRACKETED_CHAT_TEMPLATE: &str = concat!(
    "{%- for message in messages -%}",
    "{{- '<|im_start|>' + message.role + '\\n' -}}",
    "{%- if message.content is string -%}",
    "{{- message.content -}}",
    "{%- else -%}",
    "{%- for part in message.content -%}",
    "{%- if part.type == 'image' -%}{{- '<|image_pad|>' -}}",
    "{%- elif part.type == 'text' -%}{{- part.text -}}",
    "{%- endif -%}",
    "{%- endfor -%}",
    "{%- endif -%}",
    "{{- '<|im_end|>\\n' -}}{%- mark -%}",
    "{%- endfor -%}",
    "{%- if add_generation_prompt -%}{{- '<|im_start|>assistant\\n' -}}{%- endif -%}",
);

fn synthetic_ovis_frontend() -> Frontend {
    let vocab: Vocab = [
        ("user".to_string(), 0u32),
        ("assistant".to_string(), 1u32),
        ("OCR".to_string(), 2u32),
        ("text".to_string(), 3u32),
        ("\n".to_string(), 4u32),
        ("<|im_start|>".to_string(), 8u32),
        ("<|im_end|>".to_string(), 9u32),
        ("<|vision_start|>".to_string(), START_TOKEN),
        ("<|image_pad|>".to_string(), IMAGE_TOKEN),
        ("<|vision_end|>".to_string(), END_TOKEN),
        ("<|video_pad|>".to_string(), VIDEO_TOKEN),
    ]
    .into_iter()
    .collect();
    let bpe = BPE::builder()
        .vocab_and_merges(vocab, vec![])
        .build()
        .unwrap();
    let mut tokenizer = Tokenizer::new(bpe);
    tokenizer.with_pre_tokenizer(Some(Whitespace {}));
    tokenizer
        .add_special_tokens([
            AddedToken::from("<|im_start|>", true),
            AddedToken::from("<|im_end|>", true),
            AddedToken::from("<|vision_start|>", true),
            AddedToken::from("<|image_pad|>", true),
            AddedToken::from("<|vision_end|>", true),
            AddedToken::from("<|video_pad|>", true),
        ])
        .unwrap();
    let tok_bytes = tokenizer.to_string(false).unwrap().into_bytes();

    let tmp_dir = std::env::temp_dir().join(format!(
        "flare-ovis3-test-{}-{}",
        std::process::id(),
        std::thread::current().name().unwrap_or("main")
    ));
    let _ = std::fs::remove_dir_all(&tmp_dir);
    std::fs::create_dir_all(&tmp_dir).unwrap();
    let tok_path = tmp_dir.join("tokenizer.json");
    let tmpl_path = tmp_dir.join("chat_template.jinja");
    std::fs::write(&tok_path, &tok_bytes).unwrap();
    std::fs::write(&tmpl_path, BRACKETED_CHAT_TEMPLATE.as_bytes()).unwrap();

    let frontend = Frontend::load(
        FrontendAssets {
            tokenizer: Asset {
                path: tok_path,
                range: None,
                sha256: format!("{:x}", Sha256::digest(&tok_bytes)),
            },
            tokens: Default::default(),
            chat_template: Some(Asset {
                path: tmpl_path,
                range: None,
                sha256: format!("{:x}", Sha256::digest(BRACKETED_CHAT_TEMPLATE.as_bytes())),
            }),
        },
        Map::new(),
    )
    .unwrap()
    .with_template_encoding(TemplateEncoding::Text);
    let _ = std::fs::remove_dir_all(&tmp_dir);
    frontend
}

fn bracketed_3d_model_config() -> ModelConfig {
    ModelConfig {
        completion_token_capacity: 8,
        max_top_logprobs: 0,
        logprob_token_id_capacity: 0,
        prepared_sequence_tokens: 4096,
        contract: PreparedContract {
            version: 3,
            vocabulary: 32,
            input_vocabulary: 32,
            vision: VisionCapabilities {
                feature_slots: 2,
                features_per_request: 1024,
                max_images: 4,
                patches_per_feature: 4,
                patch_capacities: vec![4096],
                patch_features: 1536,
            },
            audio_input: Default::default(),
            cache: CacheContract {
                page_tokens: 16,
                regions: vec![],
                page_tables: vec![],
                codec_layout: None,
            },
            graphs: Vec::<GraphContract>::new(),
            frontend: FrontendContract {
                tools: None,
                reasoning: None,
                image_preparation: Some(ImagePreparationKind::Qwen),
                image_layout: Some(ImageLayoutKind::Bracketed),
                rejected_tokens: vec![],
                position_dimensions: 3,
                assistant_marker: String::new(),
                message_end_markers: vec![],
                prefix_boundary: None,
                image_tokens: Some(ImageTokenLayout {
                    feature_token: IMAGE_TOKEN,
                    span: Some(ImageSpan {
                        start_token: START_TOKEN,
                        end_token: END_TOKEN,
                        max_tokens: 1026,
                        interior_tokens: vec![],
                        unscoped_tokens: vec![],
                    }),
                }),
                speech: None,
            },
            core_parameters: vec![],
            iteration_bounds: None,
        },
        model_id: "ovis-ocr3-test".into(),
        identity: [0; 32],
        limits: SchedulerLimits {
            request_slots: 2,
            max_active: 2,
            max_sequence_tokens: 4096,
            prefill_chunk_size: 2048,
            pages: 256,
            snapshots: 4,
        },
        eos_token_ids: vec![9],
        sampling_ranges: Default::default(),
        sampling_defaults: SamplingParameters::default(),
        max_new_tokens: 64,
        speculative_widths: vec![],
        speculative_fixed_width: None,
        speculative_token_capacity: 0,
        decode_weight_bytes: 0,
        device_pages: None,
    }
}

#[test]
fn bracketed_layout_preserves_3d_mrope_positions_for_multimodal_and_text_prompts() {
    let frontend = synthetic_ovis_frontend();
    let config = bracketed_3d_model_config();
    let processor = ImageProcessor::load(
        ImageSettings::Qwen(QwenImageSettings {
            min_pixels: 65536,
            max_pixels: 8_388_608,
            position_side: 48,
            image_token_id: IMAGE_TOKEN,
            video_token_id: VIDEO_TOKEN,
        }),
        ImageLimits {
            max_input_pixels: 64 * 1024 * 1024,
            max_encoded_bytes: 32 << 20,
            max_images: 8,
            max_patches_per_image: 32_768,
            max_total_patches: 65_536,
            patches_per_feature: 4,
            ..ImageLimits::default()
        },
    )
    .unwrap();

    // Text-only prompt with 3D positions gets monotonic [p, p, p] coordinates.
    let mut opts = Map::new();
    opts.insert("add_generation_prompt".into(), Value::Bool(true));
    let text_only = frontend
        .render_chat(&[json!({"role": "user", "content": "text"})], &opts)
        .unwrap();
    let prepared_text =
        prepare_input(&config, &frontend, Some(&processor), &text_only, vec![]).unwrap();
    assert_eq!(
        prepared_text.data.positions.len(),
        prepared_text.tokens.len()
    );
    for (idx, &pos) in prepared_text.data.positions.iter().enumerate() {
        assert_eq!(pos, [idx as i64; 3]);
    }

    // 224x160 image -> Qwen grid_thw = [1, 14, 20] -> 280 patches -> 7x10 = 70 features.
    let (w, h) = (224usize, 160usize);
    let mut pixels = Vec::with_capacity(w * h * 3);
    for y in 0..h {
        for x in 0..w {
            pixels.push(((x * 3 + y) % 256) as u8);
            pixels.push(((y * 5 + 30) % 256) as u8);
            pixels.push((((x ^ y) * 2) % 256) as u8);
        }
    }
    let img = RgbImage::new(w, h, pixels).unwrap();
    let processed = processor.process(std::slice::from_ref(&img)).unwrap();
    assert_eq!(processed.geometry[0].grid_thw, [1, 14, 20]);
    assert_eq!(processed.geometry[0].patches, 280);
    assert_eq!(processed.geometry[0].tokens, 70);
    assert_eq!(processed.interpolation_indices.len(), 280);
    assert_eq!(processed.interpolation_weights.len(), 280);
    for (idx, weights) in processed
        .interpolation_indices
        .iter()
        .zip(&processed.interpolation_weights)
    {
        for &i in idx {
            assert!((0..2304).contains(&i), "pos_embed index out of bounds: {i}");
        }
        let sum: f32 = weights.iter().sum();
        assert!(
            (sum - 1.0).abs() < 1e-5,
            "bilinear weights must sum to 1, got {sum}"
        );
    }

    // Rendered prompt: [user(0), IMAGE_TOKEN(11), OCR(2)] -> bracketed expands IMAGE_TOKEN to
    // [START_TOKEN, 70 * IMAGE_TOKEN, END_TOKEN], total length = 1 + 72 + 1 = 74.
    let rendered = RenderedPrompt {
        text: String::new(),
        token_ids: vec![0, IMAGE_TOKEN, 2],
        message_boundaries: vec![],
        image_sources: vec![],
        image_checkpoint_hints: vec![],
        ordinary: vec![],
    };
    let prepared =
        prepare_input(&config, &frontend, Some(&processor), &rendered, vec![img]).unwrap();

    assert_eq!(prepared.tokens.len(), 74);
    assert_eq!(prepared.tokens[0], 0);
    assert_eq!(prepared.tokens[1], START_TOKEN);
    assert!(prepared.tokens[2..72].iter().all(|&id| id == IMAGE_TOKEN));
    assert_eq!(prepared.tokens[72], END_TOKEN);
    assert_eq!(prepared.tokens[73], 2);
    assert_eq!(prepared.data.spans, vec![1..73]);

    // Verify 3D mRoPE positions:
    // - token 0 ('user'):        [0, 0, 0]
    // - token 1 (START_TOKEN):   [1, 1, 1]
    // - tokens 2..72 (7x10 grid): [2, 2 + y, 2 + x] for y in 0..7, x in 0..10
    // - next pos advances by max(7, 10) = 10 -> 12
    // - token 72 (END_TOKEN):    [12, 12, 12]
    // - token 73 ('OCR'):        [13, 13, 13]
    assert_eq!(prepared.data.positions.len(), 74);
    assert_eq!(prepared.data.positions[0], [0, 0, 0]);
    assert_eq!(prepared.data.positions[1], [1, 1, 1]);
    for y in 0..7i64 {
        for x in 0..10i64 {
            let idx = 2 + (y * 10 + x) as usize;
            assert_eq!(prepared.data.positions[idx], [2, 2 + y, 2 + x]);
        }
    }
    assert_eq!(prepared.data.positions[72], [12, 12, 12]);
    assert_eq!(prepared.data.positions[73], [13, 13, 13]);
}
