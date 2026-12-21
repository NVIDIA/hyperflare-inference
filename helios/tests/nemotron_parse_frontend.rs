/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

#![cfg(all(feature = "server", feature = "images"))]

use flare_helios::{
    frontend::{
        Asset, Frontend, FrontendAssets, FrontendSettings, PromptEncoder, TemplateEncoding,
        TokenizerSettings,
        images::{ImageLimits, ImageProcessor, ImageSettings, RgbImage},
    },
    model::{
        ModelConfig, SamplingParameters, VisionCapabilities,
        contract::{
            CacheContract, FrontendContract, GraphContract, ImageLayoutKind, ImagePreparationKind,
            ImageTokenLayout, PreparedContract,
        },
        prepare_input,
    },
    scheduler::SchedulerLimits,
};
use serde_json::{Map, json};
use sha2::{Digest, Sha256};
use tokenizers::{
    AddedToken, Tokenizer,
    models::bpe::{BPE, Vocab},
    pre_tokenizers::whitespace::Whitespace,
};

const CHAT_TEMPLATE: &str = r#"{%- set ns = namespace(segments=[]) -%}
{%- for message in messages -%}
  {%- if message['content'] is string -%}
    {%- set ns.segments = ns.segments + [{"text": message['content'], "allow_special": true}] -%}
  {%- else -%}
    {%- for part in message['content'] -%}
      {%- if part['type'] == 'image' -%}
        {%- set ns.segments = ns.segments + [{"text": "<pad>", "allow_special": true, "image_index": part['image_index']}] -%}
      {%- endif -%}
    {%- endfor -%}
    {%- for part in message['content'] -%}
      {%- if part['type'] == 'text' -%}
        {%- set ns.segments = ns.segments + [{"text": part['text'], "allow_special": true}] -%}
      {%- endif -%}
    {%- endfor -%}
  {%- endif -%}
  {%- mark ns.segments | length -%}
{%- endfor -%}
{{- ns.segments | tojson -}}"#;

fn synthetic_nemotron_parse_frontend() -> Frontend {
    let vocab: Vocab = [
        ("<s>".to_string(), 0u32),
        ("<pad>".to_string(), 1u32),
        ("</s>".to_string(), 2u32),
        ("<predict_bbox>".to_string(), 3u32),
        ("<predict_classes>".to_string(), 4u32),
        ("<output_markdown>".to_string(), 5u32),
        ("<predict_text_in_pic>".to_string(), 6u32),
        ("hello".to_string(), 7u32),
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
            AddedToken::from("<s>", true),
            AddedToken::from("<pad>", true),
            AddedToken::from("</s>", true),
            AddedToken::from("<predict_bbox>", true),
            AddedToken::from("<predict_classes>", true),
            AddedToken::from("<output_markdown>", true),
            AddedToken::from("<predict_text_in_pic>", true),
        ])
        .unwrap();
    let tok_bytes = tokenizer.to_string(false).unwrap().into_bytes();

    let tmp_dir = std::env::temp_dir().join(format!(
        "flare-nemotron-parse-test-{}-{}",
        std::process::id(),
        std::thread::current().name().unwrap_or("main")
    ));
    let _ = std::fs::remove_dir_all(&tmp_dir);
    std::fs::create_dir_all(&tmp_dir).unwrap();
    let tok_path = tmp_dir.join("tokenizer.json");
    let tmpl_path = tmp_dir.join("chat_template.jinja");
    std::fs::write(&tok_path, &tok_bytes).unwrap();
    std::fs::write(&tmpl_path, CHAT_TEMPLATE.as_bytes()).unwrap();

    let settings = FrontendSettings {
        prompt_encoder: PromptEncoder::Jinja,
        image_placeholder_token_id: Some(1),
        tokenizer: TokenizerSettings {
            bos_token: Some("<s>".into()),
            eos_token: Some("</s>".into()),
            pad_token: Some("<pad>".into()),
            ..Default::default()
        },
        eos_token_ids: vec![2],
        template_encoding: TemplateEncoding::TokenSegments,
        image: Some(ImageSettings::NemotronParse {}),
    };
    let assets = FrontendAssets {
        tokenizer: Asset {
            path: tok_path,
            range: None,
            sha256: format!("{:x}", Sha256::digest(&tok_bytes)),
        },
        tokens: settings.tokenizer.clone(),
        chat_template: Some(Asset {
            path: tmpl_path,
            range: None,
            sha256: format!("{:x}", Sha256::digest(CHAT_TEMPLATE.as_bytes())),
        }),
    };
    let frontend = Frontend::load_with_settings(assets, Map::new(), &settings).unwrap();
    let _ = std::fs::remove_dir_all(&tmp_dir);
    frontend
}

fn nemotron_parse_model_config(max_patches: usize, features_per_request: usize) -> ModelConfig {
    ModelConfig {
        completion_token_capacity: 8,
        max_top_logprobs: 0,
        logprob_token_id_capacity: 0,
        prepared_sequence_tokens: 8192,
        contract: PreparedContract {
            version: 3,
            vocabulary: 16,
            input_vocabulary: 16,
            vision: VisionCapabilities {
                feature_slots: 1,
                features_per_request,
                max_images: 1,
                patches_per_feature: 4,
                patch_capacities: vec![max_patches],
                patch_features: 0,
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
                image_preparation: Some(ImagePreparationKind::NemotronParse),
                image_layout: Some(ImageLayoutKind::NemotronParse),
                rejected_tokens: vec![],
                position_dimensions: 0,
                assistant_marker: String::new(),
                message_end_markers: vec![],
                prefix_boundary: None,
                image_tokens: Some(ImageTokenLayout {
                    feature_token: 1,
                    span: None,
                }),
                speech: None,
            },
            core_parameters: vec![],
            iteration_bounds: None,
        },
        model_id: "nemotron-parse-test".into(),
        identity: [0; 32],
        limits: SchedulerLimits {
            request_slots: 2,
            max_active: 2,
            max_sequence_tokens: 8192,
            prefill_chunk_size: 4096,
            pages: 512,
            snapshots: 4,
        },
        eos_token_ids: vec![2],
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
fn nemotron_parse_image_processor_handles_resize_padding_and_normalization() {
    let limits = ImageLimits {
        max_patches_per_image: 13_312,
        max_total_patches: 13_312,
        patches_per_feature: 4,
        ..ImageLimits::default()
    };
    let processor = ImageProcessor::load(ImageSettings::NemotronParse {}, limits).unwrap();

    // Unresized page (1241x1754) -> pads to 1280x1760 (110x80 = 8800 patches, 2201 features).
    let unresized = RgbImage::new(1241, 1754, vec![200u8; 1241 * 1754 * 3]).unwrap();
    let out = processor.process(&[unresized]).unwrap();
    assert_eq!(out.geometry.len(), 1);
    assert_eq!(out.geometry[0].patches, 8800);
    assert_eq!(out.geometry[0].tokens, 2201);
    assert_eq!(out.position_ids, vec![[1760, 1280], [1754, 1241]]);
    assert_eq!(out.cu_seqlens, vec![0, 8810]);
    assert_eq!(out.pixel_values.len(), 8800 * 768);

    // Oversized portrait page (2480x3508) -> resizes to 1447x2048, pads to 1472x2048
    // (128x92 = 11776 patches, 2945 features).
    let oversized = RgbImage::new(2480, 3508, vec![255u8; 2480 * 3508 * 3]).unwrap();
    let out_big = processor.process(&[oversized]).unwrap();
    assert_eq!(out_big.geometry[0].patches, 11_776);
    assert_eq!(out_big.geometry[0].tokens, 2945);
    assert_eq!(out_big.position_ids, vec![[2048, 1472], [2048, 1447]]);
    assert_eq!(out_big.cu_seqlens, vec![0, 11_786]);
}

#[test]
fn nemotron_parse_token_segments_and_prompt_preparation_roundtrip() {
    let frontend = synthetic_nemotron_parse_frontend();
    let prompt = "</s><s><predict_bbox><predict_classes><output_markdown><predict_text_in_pic>";
    let expected = vec![1u32, 2, 0, 3, 4, 5, 6];

    let msg_text_first = vec![json!({
        "role": "user",
        "content": [
            {"type": "text", "text": prompt},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}},
        ]
    })];
    let r1 = frontend.render_chat(&msg_text_first, &Map::new()).unwrap();
    assert_eq!(r1.token_ids, expected);
    assert_eq!(r1.image_sources.len(), 1);

    let msg_img_first = vec![json!({
        "role": "user",
        "content": [
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}},
            {"type": "text", "text": prompt},
        ]
    })];
    let r2 = frontend.render_chat(&msg_img_first, &Map::new()).unwrap();
    assert_eq!(r2.token_ids, expected);

    // Prepare full prompt + conditioned image input and verify materialization.
    let limits = ImageLimits {
        max_patches_per_image: 13_312,
        max_total_patches: 13_312,
        patches_per_feature: 4,
        ..ImageLimits::default()
    };
    let processor = ImageProcessor::load(ImageSettings::NemotronParse {}, limits).unwrap();
    let config = nemotron_parse_model_config(13_312, 3329);
    // 100x50 -> pads to 128x64 -> 32 patches -> 9 feature tokens (8 spatial + 1 summary).
    let img = RgbImage::new(100, 50, vec![180u8; 100 * 50 * 3]).unwrap();
    let prepared = prepare_input(&config, &frontend, Some(&processor), &r1, vec![img]).unwrap();

    // Single <pad> placeholder expands to 9 feature tokens; 6 trailing prompt tokens follow.
    assert_eq!(prepared.tokens.len(), 9 + 6);
    assert!(prepared.tokens[..9].iter().all(|&id| id == 1));
    assert_eq!(&prepared.tokens[9..], &[2, 0, 3, 4, 5, 6]);
    assert_eq!(
        prepared.data.vision_token_indices,
        vec![0, 1, 2, 3, 4, 5, 6, 7, 8, -1, -1, -1, -1, -1, -1]
    );
    assert_eq!(prepared.conditioned_inputs.len(), 1);
    let materialized = prepared.conditioned_inputs[0].materialize().unwrap();
    assert_eq!(materialized.position_ids, vec![[64, 128], [50, 100]]);
    assert_eq!(materialized.cu_seqlens, vec![0, 42]);
}
