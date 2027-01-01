/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Hy4-flash multimodal prompt layout.
//!
//! Expands each `<｜hy_image▁pad｜>` (120120) placeholder into `rows` lines of
//! `cols` feature tokens followed by the checkpoint's newline token (120121) and
//! assigns HF-exact 3D M-RoPE positions: image slots
//! `[current, current + r, current + c]` (the newline slot sits at column
//! `cols`), text tokens `[current, current, current]`, and the cursor advances by
//! `max(rows, cols + 1)` after each image.
//!
//! The vision tower emits `rows * cols` merged features for the feature tokens;
//! the newline slot carries the learned `image_newline` feature, injected at
//! `120121` by the recipe's vision state (the engine's `VisionState::inject`
//! only fills feature-index slots).

use crate::{
    Result,
    cache::ConditioningEvent,
    frontend::{
        RenderedPrompt,
        images::{ImageDescription, ImageProcessor},
    },
    model::{PreparedInput, PromptData, contract::ImageTokenLayout},
};

pub(crate) const IMAGE_NEWLINE_TOKEN_ID: u32 = 120121;
const VIDEO_TOKEN_IDS: [u32; 3] = [120122, 120123, 120124];

pub(crate) fn prepare_input(
    image_tokens: Option<&ImageTokenLayout>,
    processor: Option<&ImageProcessor>,
    rendered: &RenderedPrompt,
    images: &[ImageDescription],
) -> Result<PreparedInput> {
    let feature_token = image_tokens
        .ok_or("Hy4 image layout requires a prepared feature token")?
        .feature_token;
    if image_tokens.is_some_and(|layout| layout.span.is_some()) {
        return Err("Hy4 image layout does not declare atomic image spans".into());
    }
    if rendered
        .token_ids
        .iter()
        .any(|id| VIDEO_TOKEN_IDS.contains(id))
    {
        return Err("video inputs are not supported by the Hy4 image layout".into());
    }
    if rendered.token_ids.contains(&IMAGE_NEWLINE_TOKEN_ID) {
        return Err("prompt may not contain raw Hy4 image newline tokens".into());
    }
    if images.is_empty() {
        if rendered.token_ids.contains(&feature_token) {
            return Err("image placeholders require matching supported image inputs".into());
        }
        let positions = (0..rendered.token_ids.len()).map(|p| [p as i64; 3]).collect();
        let vision_token_indices = vec![-1; rendered.token_ids.len()];
        return Ok(PreparedInput {
            tokens: rendered.token_ids.clone(),
            token_expansions: Vec::new(),
            data: PromptData {
                positions,
                vision_token_indices,
                spans: Vec::new(),
                ..Default::default()
            },
            conditioning: Vec::new(),
            conditioned_inputs: Vec::new(),
        });
    }

    let placeholder_count = rendered
        .token_ids
        .iter()
        .filter(|id| **id == feature_token)
        .count();
    if placeholder_count != images.len() {
        return Err("image placeholder count does not match prepared images".into());
    }
    let processor = processor.ok_or("image processing is unavailable")?;
    let processed = processor.describe_inputs(images)?;

    let mut tokens = Vec::new();
    let mut positions = Vec::new();
    let mut vision_token_indices = Vec::new();
    let mut conditioning = Vec::new();
    let mut token_expansions = Vec::new();

    let mut image_index = 0usize;
    let mut feature_offset = 0i32;
    let mut current = 0i64;

    for (source_index, &token) in rendered.token_ids.iter().enumerate() {
        if token != feature_token {
            tokens.push(token);
            positions.push([current, current, current]);
            vision_token_indices.push(-1);
            current += 1;
            continue;
        }
        let source = &images[image_index];
        let geometry = processed.geometry[image_index];
        let rows = (geometry.grid_thw[1] / 2) as usize;
        let cols = (geometry.grid_thw[2] / 2) as usize;
        if rows == 0 || cols == 0 || rows * cols != geometry.tokens {
            return Err("Hy4 image grid does not match merged token count".into());
        }
        let before = tokens.len();
        conditioning.push(ConditioningEvent {
            position: before as u64,
            identity: source.identity,
        });
        for r in 0..rows {
            for c in 0..cols {
                tokens.push(feature_token);
                positions.push([current, current + r as i64, current + c as i64]);
                vision_token_indices.push(feature_offset);
                feature_offset += 1;
            }
            // Row newline: a 120121 token at column `cols` whose embedding is
            // replaced by the learned image_newline feature (recipe state).
            tokens.push(IMAGE_NEWLINE_TOKEN_ID);
            positions.push([current, current + r as i64, current + cols as i64]);
            vision_token_indices.push(-1);
        }
        let expanded_len = rows * (cols + 1);
        token_expansions.push((source_index, expanded_len - 1));
        current += (rows as i64).max(cols as i64 + 1);
        image_index += 1;
    }

    Ok(PreparedInput {
        tokens,
        token_expansions,
        data: PromptData {
            positions,
            vision_token_indices,
            spans: Vec::new(),
            ..Default::default()
        },
        conditioning,
        conditioned_inputs: Vec::new(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::frontend::images::{ImageLimits, ImageSettings, RgbImage};

    #[test]
    fn expands_newlines_and_matches_hy4_mrope_positions() {
        let limits = ImageLimits {
            max_patches_per_image: 16384,
            max_total_patches: 16384,
            patches_per_feature: 4,
            ..ImageLimits::default()
        };
        let processor = ImageProcessor::load(ImageSettings::Hy4 {}, limits).unwrap();
        // 64x96 -> gh=4, gw=6 -> rows=2, cols=3 -> 2 * 4 = 8 expanded tokens, 6 features
        let img = RgbImage::new(96, 64, vec![128; 96 * 64 * 3]).unwrap();
        let desc = processor.describe_image(&img).unwrap();
        assert_eq!(desc.geometry.grid_thw, [1, 4, 6]);
        assert_eq!(desc.geometry.tokens, 6);

        let rendered = RenderedPrompt {
            text: String::new(),
            token_ids: vec![10, 120118, 120120, 120119, 20],
            message_boundaries: vec![],
            image_sources: vec![],
            image_checkpoint_hints: vec![],
            ordinary: vec![],
        };
        let layout = ImageTokenLayout { feature_token: 120120, span: None, video_feature_token: None };
        let prepared = prepare_input(Some(&layout), Some(&processor), &rendered, &[desc]).unwrap();
        assert_eq!(
            prepared.tokens,
            vec![
                10, 120118,
                120120, 120120, 120120, 120121,
                120120, 120120, 120120, 120121,
                120119, 20
            ]
        );
        assert_eq!(
            prepared.data.vision_token_indices,
            vec![-1, -1, 0, 1, 2, -1, 3, 4, 5, -1, -1, -1]
        );
        // p = 2, rows = 2, cols + 1 = 4 => next = 2 + max(2, 4) = 6
        assert_eq!(
            prepared.data.positions,
            vec![
                [0, 0, 0],
                [1, 1, 1],
                [2, 2, 2], [2, 2, 3], [2, 2, 4], [2, 2, 5],
                [2, 3, 2], [2, 3, 3], [2, 3, 4], [2, 3, 5],
                [6, 6, 6],
                [7, 7, 7],
            ]
        );
        assert_eq!(prepared.token_expansions, vec![(2, 7)]);
    }
}
