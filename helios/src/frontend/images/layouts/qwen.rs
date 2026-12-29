/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

use crate::model::PromptData;
use crate::{
    Result,
    cache::ConditioningEvent,
    frontend::{
        Frontend, RenderedPrompt,
        images::{ImageDescription, ImageProcessor},
    },
    model::PreparedInput,
};

pub(crate) fn prepare_input(
    frontend: &Frontend,
    processor: Option<&ImageProcessor>,
    rendered: &RenderedPrompt,
    images: &[ImageDescription],
) -> Result<PreparedInput> {
    let image_ids = frontend.encode("<|image_pad|>", false)?;
    let video_ids = frontend.encode("<|video_pad|>", false)?;
    let placeholders = [image_ids.clone(), video_ids.clone()].concat();
    let (tokens, positions, vision_token_indices, conditioning, token_expansions) = if images.is_empty() {
        if rendered
            .token_ids
            .iter()
            .any(|id| placeholders.contains(id))
        {
            return Err("image/video placeholders require matching supported image inputs".into());
        }
        let positions = (0..rendered.token_ids.len())
            .map(|position| [position as i64; 3])
            .collect();
        let indices = vec![-1; rendered.token_ids.len()];
        (
            rendered.token_ids.clone(),
            positions,
            indices,
            Vec::new(),
            Vec::new(),
        )
    } else {
        let processor = processor.ok_or("image processing is unavailable")?;
        let processed = processor.describe_inputs(images)?;
        let use_timestamps = processor.video_config().is_some_and(|cfg| {
            cfg.framing == crate::frontend::images::video::VideoFramingKind::TimestampedBracketed
        });
        let timestamps: Vec<Option<&[u64]>> = images
            .iter()
            .map(|desc| {
                (use_timestamps && !desc.video_chunk_timestamps_ms.is_empty())
                    .then_some(desc.video_chunk_timestamps_ms.as_slice())
            })
            .collect();
        let expanded = processor.expand_prompt_with_timestamps(
            frontend,
            &rendered.token_ids,
            &processed,
            &timestamps,
        )?;
        if expanded.item_expansions.len() != images.len() {
            return Err("expanded image/video spans do not match input count".into());
        }
        let positions = (0..expanded.token_ids.len())
            .map(|position| {
                [
                    expanded.position_ids[1][position],
                    expanded.position_ids[2][position],
                    expanded.position_ids[3][position],
                ]
            })
            .collect();
        let mut conditioning = Vec::new();
        let mut token_expansions = Vec::with_capacity(images.len());
        for (desc, span) in images.iter().zip(&expanded.item_expansions) {
            token_expansions.push((span.original_index, span.additional_tokens));
            if desc.is_video() {
                for (chunk, &pos) in span.chunk_starts.iter().enumerate() {
                    let identity = desc
                        .video_chunk_identities
                        .get(chunk)
                        .copied()
                        .unwrap_or(desc.identity);
                    conditioning.push(ConditioningEvent {
                        position: pos as u64,
                        identity,
                    });
                }
            } else {
                let &pos = span
                    .chunk_starts
                    .first()
                    .ok_or("expanded image span is missing its start position")?;
                conditioning.push(ConditioningEvent {
                    position: pos as u64,
                    identity: desc.identity,
                });
            }
        }
        let mut index = 0i32;
        let indices = expanded
            .mm_token_type_ids
            .iter()
            .map(|kind| {
                if *kind == 1 || *kind == 2 {
                    let value = index;
                    index += 1;
                    value
                } else {
                    -1
                }
            })
            .collect();
        (
            expanded.token_ids,
            positions,
            indices,
            conditioning,
            token_expansions,
        )
    };
    Ok(PreparedInput {
        tokens,
        token_expansions,
        data: PromptData {
            positions,
            vision_token_indices,
            spans: Vec::new(),
            ..PromptData::default()
        },
        conditioning,
        conditioned_inputs: vec![],
    })
}
