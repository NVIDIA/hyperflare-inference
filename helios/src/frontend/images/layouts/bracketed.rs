/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

//! Expand image envelopes and attach linear feature indices to image tokens.

use crate::{
    Result,
    cache::ConditioningEvent,
    frontend::{
        Frontend, RenderedPrompt,
        images::{EnvelopeStrings, ImageDescription, ImageProcessor},
    },
    model::{PreparedInput, PromptData, contract::ImageTokenLayout},
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ResolvedEnvelope {
    pub(crate) image_id: u32,
    pub(crate) start_id: u32,
    pub(crate) end_id: u32,
}

fn encode_single_token(frontend: &Frontend, marker: &str, error: &str) -> Result<u32> {
    let ids = frontend.encode(marker, false)?;
    match ids.as_slice() {
        [id] => Ok(*id),
        _ => Err(error.into()),
    }
}

/// Resolves bracketed/windowed envelope token IDs from `FrontendContract.image_tokens` when
/// `span.is_some()` (returning `atomic_spans = true`) or from processor envelope strings when
/// `span.is_none()` (returning `atomic_spans = false`). Enforces `span.is_some() ^ markers.is_some()`
/// for marker-only profiles and pairwise-distinct single-token IDs.
pub(crate) fn resolve_envelope(
    frontend: &Frontend,
    processor: Option<&ImageProcessor>,
    image_tokens: Option<&ImageTokenLayout>,
) -> Result<Option<(ResolvedEnvelope, bool)>> {
    let envelope_strings = processor.and_then(ImageProcessor::envelope_strings);
    if let Some(layout) = image_tokens
        && let Some(span) = layout.span.as_ref()
    {
        if matches!(envelope_strings, Some(EnvelopeStrings::Markers { .. })) {
            return Err(
                "windowed-patch envelope strings must be omitted when image_tokens.span is declared"
                    .into(),
            );
        }
        if layout.feature_token == span.start_token
            || layout.feature_token == span.end_token
            || span.start_token == span.end_token
        {
            return Err("bracketed image envelope token IDs must be distinct".into());
        }
        if let Some(EnvelopeStrings::Full { image, start, end }) = envelope_strings {
            let image_id = encode_single_token(frontend, image, "image placeholder must encode one token")?;
            let start_id = encode_single_token(frontend, start, "image envelope marker must encode one token")?;
            let end_id = encode_single_token(frontend, end, "image envelope marker must encode one token")?;
            if image_id != layout.feature_token {
                return Err("image placeholder token differs from prepared feature_token".into());
            }
            if start_id != span.start_token || end_id != span.end_token {
                return Err("image envelope markers differ from prepared image_tokens.span".into());
            }
        }
        return Ok(Some((
            ResolvedEnvelope {
                image_id: layout.feature_token,
                start_id: span.start_token,
                end_id: span.end_token,
            },
            true,
        )));
    }
    match envelope_strings {
        Some(EnvelopeStrings::Markers { start, end }) => {
            let Some(layout) = image_tokens else {
                return Err("bracketed image layout requires a prepared feature token".into());
            };
            let start_id = encode_single_token(frontend, start, "image envelope marker must encode one token")?;
            let end_id = encode_single_token(frontend, end, "image envelope marker must encode one token")?;
            if layout.feature_token == start_id
                || layout.feature_token == end_id
                || start_id == end_id
            {
                return Err("bracketed image envelope token IDs must be distinct".into());
            }
            Ok(Some((
                ResolvedEnvelope {
                    image_id: layout.feature_token,
                    start_id,
                    end_id,
                },
                false,
            )))
        }
        Some(EnvelopeStrings::Full { image, start, end }) => {
            let image_id = encode_single_token(frontend, image, "image placeholder must encode one token")?;
            let start_id = encode_single_token(frontend, start, "image envelope marker must encode one token")?;
            let end_id = encode_single_token(frontend, end, "image envelope marker must encode one token")?;
            if image_id == start_id || image_id == end_id || start_id == end_id {
                return Err("bracketed image envelope token IDs must be distinct".into());
            }
            if let Some(layout) = image_tokens
                && layout.feature_token != image_id
            {
                return Err("image placeholder token differs from prepared feature_token".into());
            }
            Ok(Some((
                ResolvedEnvelope {
                    image_id,
                    start_id,
                    end_id,
                },
                false,
            )))
        }
        None => {
            if processor.is_some() {
                Err("bracketed image layout requires image_tokens.span or processor envelope markers".into())
            } else {
                Ok(None)
            }
        }
    }
}

pub(crate) fn prepare_input(
    frontend: &Frontend,
    processor: Option<&ImageProcessor>,
    rendered: &RenderedPrompt,
    images: &[ImageDescription],
    image_tokens: Option<&ImageTokenLayout>,
) -> Result<PreparedInput> {
    let resolved = resolve_envelope(frontend, processor, image_tokens)?;
    if images.is_empty() {
        if let Some((envelope, _)) = resolved
            && rendered.token_ids.contains(&envelope.image_id)
        {
            return Err("image placeholder count does not match input images".into());
        }
        return Ok(PreparedInput {
            tokens: rendered.token_ids.clone(),
            data: PromptData {
                vision_token_indices: vec![-1; rendered.token_ids.len()],
                ..Default::default()
            },
            conditioning: vec![],
            token_expansions: vec![],
            conditioned_inputs: vec![],
        });
    }
    let processor = processor.ok_or("image processing is unavailable")?;
    let (envelope, atomic_spans) =
        resolved.ok_or("bracketed image layout requires image_tokens.span or processor envelope markers")?;
    let processed = processor.describe_inputs(images)?;
    let placeholders = rendered
        .token_ids
        .iter()
        .filter(|id| **id == envelope.image_id)
        .count();
    if placeholders != images.len() {
        return Err("image placeholder count does not match input images".into());
    }
    if processed.geometry.iter().any(|g| g.tokens == 0) {
        return Err("processed image has no prompt features".into());
    }
    let extra: usize = processed.geometry.iter().map(|g| g.tokens + 1).sum();
    let total = rendered.token_ids.len() + extra;
    let mut tokens = Vec::with_capacity(total);
    let mut indices = Vec::with_capacity(total);
    let mut conditioning = Vec::with_capacity(images.len());
    let mut token_expansions = Vec::with_capacity(images.len());
    let mut spans = if atomic_spans {
        Vec::with_capacity(images.len())
    } else {
        Vec::new()
    };
    let mut feature = 0i32;
    let mut image_iter = images.iter().zip(&processed.geometry);
    for (orig_idx, &id) in rendered.token_ids.iter().enumerate() {
        if id == envelope.image_id {
            let (source, geometry) = image_iter
                .next()
                .ok_or("unexpected image token span")?;
            let span_start = tokens.len();
            tokens.push(envelope.start_id);
            indices.push(-1);
            let feature_start = tokens.len();
            conditioning.push(ConditioningEvent {
                position: feature_start as u64,
                identity: source.identity,
            });
            for _ in 0..geometry.tokens {
                tokens.push(envelope.image_id);
                indices.push(feature);
                feature += 1;
            }
            tokens.push(envelope.end_id);
            indices.push(-1);
            if atomic_spans {
                spans.push(span_start..tokens.len());
            }
            token_expansions.push((orig_idx, geometry.tokens + 1));
        } else {
            tokens.push(id);
            indices.push(-1);
        }
    }
    Ok(PreparedInput {
        token_expansions,
        tokens,
        data: PromptData {
            vision_token_indices: indices,
            spans,
            ..Default::default()
        },
        conditioning,
        conditioned_inputs: vec![],
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::frontend::{
        Asset, FrontendAssets,
        images::{ImageLimits, ImageSettings, PatchMergeImageSettings, RgbImage},
    };
    use sha2::{Digest, Sha256};
    use std::{fs, path::PathBuf};

    #[test]
    fn checkpoint_image_envelopes_preserve_feature_order() {
        let Some(snapshot) = std::env::var_os("FLARE_MINIMAX_M3_SNAPSHOT").map(PathBuf::from) else {
            return;
        };
        if !snapshot.join("tokenizer.json").is_file() {
            return;
        }
        let asset = |name: &str| {
            let path = snapshot.join(name);
            Asset {
                sha256: format!("{:x}", Sha256::digest(fs::read(&path).unwrap())),
                path,
                range: None,
            }
        };
        let frontend = Frontend::load(
            FrontendAssets {
                tokenizer: asset("tokenizer.json"),
                tokens: crate::frontend::test_support::tokens(&asset("tokenizer_config.json"))
                    .unwrap(),
                chat_template: Some({
                    let path = crate::template_fixtures::path("minimax_m3", "chat_template");
                    Asset { sha256: format!("{:x}", Sha256::digest(fs::read(&path).unwrap())), path, range: None }
                }),
            },
            Default::default(),
        )
        .unwrap();
        let processor = ImageProcessor::load(
            ImageSettings::PatchMerge(PatchMergeImageSettings {
                patch_size: 14,
                min_pixels: 3136,
                max_pixels: 451584,
                image_mean: [0.48145466, 0.4578275, 0.40821073],
                image_std: [0.26862954, 0.26130258, 0.27577711],
                image_token: "]<]image[>[".into(),
                start_token: "]<]start of image[>[".into(),
                end_token: "]<]end of image[>[".into(),
            }),
            ImageLimits::default(),
        )
        .unwrap();
        let rendered = frontend.render_chat(&[serde_json::json!({"role":"user", "content":[
            {"type":"text", "text":"Compare "}, {"type":"image"}, {"type":"text", "text":" and "}, {"type":"image"} ]})],
            serde_json::json!({"add_generation_prompt":true}).as_object().unwrap()).unwrap();
        let images = vec![
            RgbImage::new(56, 56, vec![0; 56 * 56 * 3]).unwrap(),
            RgbImage::new(672, 672, vec![255; 672 * 672 * 3]).unwrap(),
        ];
        let images = images.iter().map(|image| processor.describe_image(image).unwrap()).collect::<Vec<_>>();
        let prepared = prepare_input(&frontend, Some(&processor), &rendered, &images, None).unwrap();
        assert_eq!(
            prepared.tokens.iter().filter(|id| **id == 200025).count(),
            580
        );
        assert_eq!(prepared.conditioning.len(), 2);
        assert_eq!(
            prepared
                .data
                .vision_token_indices
                .iter()
                .copied()
                .filter(|i| *i >= 0)
                .collect::<Vec<_>>(),
            (0..580).collect::<Vec<_>>()
        );
        let start = frontend.encode("]<]start of image[>[", false).unwrap()[0];
        let end = frontend.encode("]<]end of image[>[", false).unwrap()[0];
        for (event, count) in prepared.conditioning.iter().zip([4usize, 576]) {
            let p = event.position as usize;
            assert_eq!(prepared.tokens[p - 1], start);
            assert_eq!(prepared.tokens[p + count], end);
            assert!(prepared.tokens[p..p + count].iter().all(|id| *id == 200025));
        }
        assert!(prepare_input(&frontend, Some(&processor), &rendered, &[], None).is_err());
    }

    fn test_frontend() -> Frontend {
        let dir = std::env::temp_dir().join(format!(
            "flare-bracketed-test-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir(&dir).unwrap();
        let vocab: tokenizers::models::bpe::Vocab = (0..128)
            .map(|id| ((id as u8 as char).to_string(), id))
            .collect();
        let mut tokenizer = tokenizers::Tokenizer::new(
            tokenizers::models::bpe::BPE::builder()
                .vocab_and_merges(vocab, vec![])
                .build()
                .unwrap(),
        );
        tokenizer
            .add_special_tokens(
                ["<|patch|>", "<|image_start|>", "<|image_end|>"]
                    .map(|text| tokenizers::AddedToken::from(text, true)),
            )
            .unwrap();
        let path = dir.join("tokenizer.json");
        let bytes = tokenizer.to_string(false).unwrap();
        fs::write(&path, bytes.as_bytes()).unwrap();
        let template_path = dir.join("chat_template.jinja");
        let template_bytes = b"{% mark %}{{ messages[0].content }}";
        fs::write(&template_path, template_bytes).unwrap();
        let frontend = Frontend::load(
            FrontendAssets {
                tokenizer: Asset {
                    sha256: format!("{:x}", Sha256::digest(bytes.as_bytes())),
                    path,
                    range: None,
                },
                tokens: Default::default(),
                chat_template: Some(Asset {
                    sha256: format!("{:x}", Sha256::digest(template_bytes)),
                    path: template_path,
                    range: None,
                }),
            },
            Default::default(),
        )
        .unwrap();
        let _ = fs::remove_dir_all(&dir);
        frontend
    }

    #[test]
    fn bracketed_span_some_expands_from_contract_without_processor_envelope_strings() {
        use crate::frontend::images::WindowedPatchImageSettings;
        use crate::model::contract::{ImageLayoutKind, ImagePreparationKind, ImageSpan};

        let frontend = test_frontend();
        let image_id = frontend.encode("<|patch|>", false).unwrap()[0];
        let start_id = frontend.encode("<|image_start|>", false).unwrap()[0];
        let end_id = frontend.encode("<|image_end|>", false).unwrap()[0];
        let processor = ImageProcessor::load(
            ImageSettings::WindowedPatch(WindowedPatchImageSettings {
                max_image_tokens: 4096,
                image_mean: [0.5; 3],
                image_std: [0.5; 3],
                start_token: None,
                end_token: None,
            }),
            ImageLimits::default(),
        )
        .unwrap();
        let layout = ImageTokenLayout {
            feature_token: image_id,
            span: Some(ImageSpan {
                start_token: start_id,
                end_token: end_id,
                max_tokens: 64,
                interior_tokens: vec![],
                unscoped_tokens: vec![],
            }),
        };

        // Empty images: text-only prompt succeeds; stray placeholder is rejected.
        let text_only = RenderedPrompt {
            text: "hi".into(),
            token_ids: vec![b'h' as u32, b'i' as u32],
            ordinary: vec![],
            message_boundaries: vec![],
            image_sources: vec![],
            image_checkpoint_hints: vec![],
        };
        let empty = prepare_input(&frontend, Some(&processor), &text_only, &[], Some(&layout)).unwrap();
        assert_eq!(empty.tokens, text_only.token_ids);
        assert!(empty.data.spans.is_empty());

        let with_placeholder = RenderedPrompt {
            text: "a<|patch|>b".into(),
            token_ids: vec![b'a' as u32, image_id, b'b' as u32],
            ordinary: vec![],
            message_boundaries: vec![],
            image_sources: vec![],
            image_checkpoint_hints: vec![],
        };
        assert!(prepare_input(&frontend, Some(&processor), &with_placeholder, &[], Some(&layout)).is_err());

        // One 56x28 image -> 2 tokens -> [start, image, image, end] with atomic span 1..5.
        let desc = processor
            .describe_image(&RgbImage::new(56, 28, vec![0; 56 * 28 * 3]).unwrap())
            .unwrap();
        let prepared =
            prepare_input(&frontend, Some(&processor), &with_placeholder, &[desc], Some(&layout)).unwrap();
        assert_eq!(
            prepared.tokens,
            vec![b'a' as u32, start_id, image_id, image_id, end_id, b'b' as u32]
        );
        assert_eq!(prepared.data.vision_token_indices, vec![-1, -1, 0, 1, -1, -1]);
        assert_eq!(prepared.data.spans, vec![1..5]);
        assert_eq!(prepared.token_expansions, vec![(1, 3)]);

        let mut config =
            crate::frontend::test_support::model_config(crate::model::testing::metadata());
        config.contract.vocabulary = 256;
        config.contract.input_vocabulary = 256;
        config.contract.vision = crate::model::VisionCapabilities {
            feature_slots: 4,
            features_per_request: 4096,
            max_images: 4,
            patches_per_feature: 4,
            patch_capacities: vec![16384],
        };
        config.contract.frontend.position_dimensions = 0;
        config.contract.frontend.image_layout = Some(ImageLayoutKind::Windowed);
        config.contract.frontend.image_preparation = Some(ImagePreparationKind::WindowedPatch);
        config.contract.frontend.image_tokens = Some(layout);
        config.limits.prefill_chunk_size = 64;
        crate::model::validate_prompt_data(&config, &prepared.tokens, &prepared.data).unwrap();
    }

    #[test]
    fn bracketed_span_none_allows_non_atomic_windowed_images_exceeding_prefill_chunk() {
        use crate::frontend::images::WindowedPatchImageSettings;
        use crate::model::contract::{ImageLayoutKind, ImagePreparationKind};

        let frontend = test_frontend();
        let image_id = frontend.encode("<|patch|>", false).unwrap()[0];
        let start_id = frontend.encode("<|image_start|>", false).unwrap()[0];
        let end_id = frontend.encode("<|image_end|>", false).unwrap()[0];
        let processor = ImageProcessor::load(
            ImageSettings::WindowedPatch(WindowedPatchImageSettings {
                max_image_tokens: 4096,
                image_mean: [0.5; 3],
                image_std: [0.5; 3],
                start_token: Some("<|image_start|>".into()),
                end_token: Some("<|image_end|>".into()),
            }),
            ImageLimits {
                max_patches_per_image: 16384,
                max_total_patches: 16384,
                ..ImageLimits::default()
            },
        )
        .unwrap();
        let layout = ImageTokenLayout {
            feature_token: image_id,
            span: None,
        };
        let rendered = RenderedPrompt {
            text: "<|patch|>".into(),
            token_ids: vec![image_id],
            ordinary: vec![],
            message_boundaries: vec![],
            image_sources: vec![],
            image_checkpoint_hints: vec![],
        };
        // 1792x1792 -> 4096 image tokens -> 4098 envelope tokens (> prefill_chunk_size = 4096).
        let desc = processor
            .describe_image(&RgbImage::new(1792, 1792, vec![0; 1792 * 1792 * 3]).unwrap())
            .unwrap();
        assert_eq!(desc.geometry.tokens, 4096);
        let prepared =
            prepare_input(&frontend, Some(&processor), &rendered, &[desc], Some(&layout)).unwrap();
        assert_eq!(prepared.tokens.len(), 4098);
        assert_eq!(prepared.tokens[0], start_id);
        assert_eq!(prepared.tokens[4097], end_id);
        assert!(prepared.data.spans.is_empty());

        let mut config =
            crate::frontend::test_support::model_config(crate::model::testing::metadata());
        config.contract.vocabulary = 256;
        config.contract.input_vocabulary = 256;
        config.contract.vision = crate::model::VisionCapabilities {
            feature_slots: 4,
            features_per_request: 4096,
            max_images: 4,
            patches_per_feature: 4,
            patch_capacities: vec![16384],
        };
        config.contract.frontend.position_dimensions = 0;
        config.contract.frontend.image_layout = Some(ImageLayoutKind::Windowed);
        config.contract.frontend.image_preparation = Some(ImagePreparationKind::WindowedPatch);
        config.contract.frontend.image_tokens = Some(layout);
        config.limits.max_sequence_tokens = 8192;
        config.limits.prefill_chunk_size = 4096;
        crate::model::validate_prompt_data(&config, &prepared.tokens, &prepared.data).unwrap();
    }

    #[test]
    fn bracketed_rejects_mismatched_and_colliding_envelopes() {
        use crate::frontend::images::WindowedPatchImageSettings;
        use crate::model::contract::ImageSpan;

        let frontend = test_frontend();
        let image_id = frontend.encode("<|patch|>", false).unwrap()[0];
        let start_id = frontend.encode("<|image_start|>", false).unwrap()[0];
        let end_id = frontend.encode("<|image_end|>", false).unwrap()[0];

        let with_markers = ImageProcessor::load(
            ImageSettings::WindowedPatch(WindowedPatchImageSettings {
                max_image_tokens: 4096,
                image_mean: [0.5; 3],
                image_std: [0.5; 3],
                start_token: Some("<|image_start|>".into()),
                end_token: Some("<|image_end|>".into()),
            }),
            ImageLimits::default(),
        )
        .unwrap();
        let without_markers = ImageProcessor::load(
            ImageSettings::WindowedPatch(WindowedPatchImageSettings {
                max_image_tokens: 4096,
                image_mean: [0.5; 3],
                image_std: [0.5; 3],
                start_token: None,
                end_token: None,
            }),
            ImageLimits::default(),
        )
        .unwrap();

        let span_layout = ImageTokenLayout {
            feature_token: image_id,
            span: Some(ImageSpan {
                start_token: start_id,
                end_token: end_id,
                max_tokens: 64,
                interior_tokens: vec![],
                unscoped_tokens: vec![],
            }),
        };
        let spanless_layout = ImageTokenLayout {
            feature_token: image_id,
            span: None,
        };

        // span: Some + processor markers -> rejected.
        assert!(resolve_envelope(&frontend, Some(&with_markers), Some(&span_layout)).is_err());
        // span: None + no processor markers -> rejected.
        assert!(resolve_envelope(&frontend, Some(&without_markers), Some(&spanless_layout)).is_err());
        // span: Some with colliding feature_token == start_token -> rejected.
        let colliding = ImageTokenLayout {
            feature_token: start_id,
            span: span_layout.span.clone(),
        };
        assert!(resolve_envelope(&frontend, Some(&without_markers), Some(&colliding)).is_err());
        // span: None with processor start_token colliding with feature_token -> rejected.
        let colliding_spanless = ImageTokenLayout {
            feature_token: start_id,
            span: None,
        };
        assert!(resolve_envelope(&frontend, Some(&with_markers), Some(&colliding_spanless)).is_err());
    }
}
