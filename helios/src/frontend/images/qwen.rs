/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Qwen image and video profile, learned position interpolation, and multimodal prompt positions.

use super::*;

const VIDEO_TOKEN: &str = "<|video_pad|>";
const VISION_START_TOKEN: &str = "<|vision_start|>";
const VISION_END_TOKEN: &str = "<|vision_end|>";

#[derive(Clone)]
pub(super) struct QwenProcessor {
    pub(super) patches: patches::PatchProcessor,
    pub(super) position_side: usize,
    pub(super) image_token_id: u32,
    pub(super) video_token_id: u32,
}

impl QwenProcessor {
    pub(super) fn load(settings: &QwenImageSettings, limits: ImageLimits) -> Result<Self> {
        if settings.min_pixels == 0
            || settings.max_pixels < settings.min_pixels
            || settings.position_side != 48
            || settings.image_token_id == settings.video_token_id
        {
            return Err("invalid prepared Qwen image settings".into());
        }
        Ok(Self {
            patches: patches::PatchProcessor {
                limits,
                patch_size: PATCH,
                min_pixels: settings.min_pixels,
                max_pixels: settings.max_pixels,
                normalization: patches::Normalization::Symmetric,
                resize: resize::resize,
            },
            position_side: settings.position_side,
            image_token_id: settings.image_token_id,
            video_token_id: settings.video_token_id,
        })
    }

    fn populate_interpolation(&self, result: &mut ProcessedImages) {
        let side = self.position_side;
        let mut start = 0;
        result
            .interpolation_indices
            .reserve_exact(result.position_ids.len());
        result
            .interpolation_weights
            .reserve_exact(result.position_ids.len());
        for geometry in &result.geometry {
            let grid_h = geometry.height / PATCH;
            let grid_w = geometry.width / PATCH;
            for &[row, col] in &result.position_ids[start..start + geometry.patches] {
                let (yi, yw) = interpolation_axis(row as usize, grid_h, side);
                let (xi, xw) = interpolation_axis(col as usize, grid_w, side);
                result.interpolation_indices.push([
                    (yi[0] * side + xi[0]) as i64,
                    (yi[0] * side + xi[1]) as i64,
                    (yi[1] * side + xi[0]) as i64,
                    (yi[1] * side + xi[1]) as i64,
                ]);
                result.interpolation_weights.push([
                    yw[0] * xw[0],
                    yw[0] * xw[1],
                    yw[1] * xw[0],
                    yw[1] * xw[1],
                ]);
            }
            start += geometry.patches;
        }
    }

    pub fn process(&self, images: &[RgbImage]) -> Result<ProcessedImages> {
        let mut result = self.patches.process(images)?;
        self.populate_interpolation(&mut result);
        Ok(result)
    }

    /// Pack one temporal pair of video frames with bilinear position interpolation.
    pub fn process_frame_pair(
        &self,
        first: &RgbImage,
        second: &RgbImage,
        geometry: ImageGeometry,
    ) -> Result<ProcessedImages> {
        let mut result = self.patches.process_frame_pair(first, second, geometry)?;
        self.populate_interpolation(&mut result);
        Ok(result)
    }

    /// Expands image and video placeholders in already rendered chat tokens, in order.
    /// Inputs contain no padding; the scheduler adds padding outside logical lengths.
    #[cfg(test)]
    pub fn expand_prompt(
        &self,
        frontend: &Frontend,
        prompt_token_ids: &[u32],
        images: &ProcessedImages,
    ) -> Result<ImagePrompt> {
        self.expand_prompt_with_timestamps(frontend, prompt_token_ids, images, &[])
    }

    /// Expands image and video placeholders in rendered chat tokens. When a video entry
    /// supplies per-pair millisecond timestamps (`Some(ts)` with `ts.len() == grid_thw[0]`),
    /// each temporal pair is framed as `<X.X seconds><|vision_start|><|video_pad|>...<|vision_end|>`
    /// matching `Qwen3VLProcessor` and `Qwen4ExpModel::get_rope_index`. When timestamps are
    /// absent (`None`), the video expands as one contiguous `<|video_pad|>` span whose MRoPE
    /// temporal row advances per pair.
    pub(super) fn expand_prompt_with_timestamps(
        &self,
        frontend: &Frontend,
        prompt_token_ids: &[u32],
        images: &ProcessedImages,
        pair_timestamps_ms: &[Option<&[u64]>],
    ) -> Result<ImagePrompt> {
        let has_videos = prompt_token_ids.contains(&self.video_token_id);
        if frontend.encode(IMAGE_TOKEN, false)? != [self.image_token_id] {
            return Err(Error::frontend(FrontendError::Input(Failure::new(
                "image token ID does not match tokenizer",
            ))));
        }
        if has_videos && frontend.encode(VIDEO_TOKEN, false)? != [self.video_token_id] {
            return Err(Error::frontend(FrontendError::Input(Failure::new(
                "video token ID does not match tokenizer",
            ))));
        }
        let placeholder_count = prompt_token_ids
            .iter()
            .filter(|id| **id == self.image_token_id || **id == self.video_token_id)
            .count();
        if placeholder_count != images.geometry.len() {
            return Err(Error::frontend(FrontendError::Input(Failure::new(
                "image/video placeholder count does not match prepared inputs",
            ))));
        }
        let needs_vision_delimiters = pair_timestamps_ms
            .iter()
            .any(|ts| ts.is_some_and(|slice| !slice.is_empty()));
        let (vision_start_id, vision_end_id) = if needs_vision_delimiters {
            let start = frontend.encode(VISION_START_TOKEN, false)?;
            let end = frontend.encode(VISION_END_TOKEN, false)?;
            if start.len() != 1
                || end.len() != 1
                || start[0] == end[0]
                || start[0] == self.image_token_id
                || start[0] == self.video_token_id
                || end[0] == self.image_token_id
                || end[0] == self.video_token_id
            {
                return Err(Error::frontend(FrontendError::Input(Failure::new(
                    "Qwen video timestamp framing requires distinct single-token vision start/end markers",
                ))));
            }
            (start[0], end[0])
        } else {
            (0, 0)
        };

        let mut token_ids = Vec::new();
        let mut mm_token_type_ids = Vec::new();
        // Per-vision-group (modality, grid_t, merged_height, merged_width) consumed by MRoPE.
        let mut group_grids: Vec<(i32, i64, i64, i64)> = Vec::new();
        let mut item_expansions = Vec::with_capacity(images.geometry.len());
        let mut item_index = 0usize;
        let mut idx = 0usize;
        while idx < prompt_token_ids.len() {
            let id = prompt_token_ids[idx];
            // Chat-templated Qwen video placeholders appear as `<|vision_start|><|video_pad|><|vision_end|>`.
            // Timestamped expansion emits per-chunk `<X.X seconds><|vision_start|><|video_pad|>...<|vision_end|>`
            // spans and replaces the full 3-token bracketed placeholder so no duplicate outer
            // delimiters remain.
            let bracketed_timestamped_video = needs_vision_delimiters
                && id == vision_start_id
                && prompt_token_ids.get(idx + 1) == Some(&self.video_token_id)
                && prompt_token_ids.get(idx + 2) == Some(&vision_end_id)
                && pair_timestamps_ms
                    .get(item_index)
                    .copied()
                    .flatten()
                    .is_some_and(|ts| !ts.is_empty());

            if id == self.image_token_id {
                let geometry = &images.geometry[item_index];
                if geometry.grid_thw[0] != 1 {
                    return Err(Error::frontend(FrontendError::Input(Failure::new(
                        "image placeholder requires temporal grid size 1",
                    ))));
                }
                let (h, w) = (
                    geometry.grid_thw[1] / MERGE as i64,
                    geometry.grid_thw[2] / MERGE as i64,
                );
                if (h * w) as usize != geometry.tokens {
                    return Err(Error::frontend(FrontendError::Input(Failure::new(
                        "image token count does not match image grid",
                    ))));
                }
                let start_pos = token_ids.len();
                token_ids.extend(std::iter::repeat_n(self.image_token_id, geometry.tokens));
                mm_token_type_ids.extend(std::iter::repeat_n(1i32, geometry.tokens));
                group_grids.push((1, 1, h, w));
                item_expansions.push(ExpandedMediaSpan {
                    original_index: idx,
                    additional_tokens: geometry.tokens - 1,
                    chunk_starts: vec![start_pos],
                });
                item_index += 1;
                idx += 1;
            } else if bracketed_timestamped_video || id == self.video_token_id {
                let geometry = &images.geometry[item_index];
                let t = geometry.grid_thw[0];
                let (h, w) = (
                    geometry.grid_thw[1] / MERGE as i64,
                    geometry.grid_thw[2] / MERGE as i64,
                );
                if t <= 0 || h <= 0 || w <= 0 || (t * h * w) as usize != geometry.tokens {
                    return Err(Error::frontend(FrontendError::Input(Failure::new(
                        "video token count does not match video grid",
                    ))));
                }
                let frame_tokens = (h * w) as usize;
                let span_start = token_ids.len();
                let mut chunk_starts = Vec::with_capacity(t as usize);
                let timestamps = pair_timestamps_ms.get(item_index).copied().flatten();
                if let Some(ts) = timestamps.filter(|ts| !ts.is_empty()) {
                    if ts.len() != t as usize {
                        return Err(Error::frontend(FrontendError::Input(Failure::new(
                            "video timestamp count does not match temporal chunk count",
                        ))));
                    }
                    for &ms in ts {
                        let seconds = ms as f64 / 1000.0;
                        let label = format!("<{seconds:.1} seconds>");
                        let label_ids = frontend.encode(&label, false)?;
                        token_ids.extend_from_slice(&label_ids);
                        mm_token_type_ids.extend(std::iter::repeat_n(0i32, label_ids.len()));

                        token_ids.push(vision_start_id);
                        mm_token_type_ids.push(0);

                        chunk_starts.push(token_ids.len());
                        token_ids.extend(std::iter::repeat_n(self.video_token_id, frame_tokens));
                        mm_token_type_ids.extend(std::iter::repeat_n(2i32, frame_tokens));
                        group_grids.push((2, 1, h, w));

                        token_ids.push(vision_end_id);
                        mm_token_type_ids.push(0);
                    }
                } else {
                    for chunk in 0..(t as usize) {
                        chunk_starts.push(span_start + chunk * frame_tokens);
                    }
                    token_ids.extend(std::iter::repeat_n(self.video_token_id, geometry.tokens));
                    mm_token_type_ids.extend(std::iter::repeat_n(2i32, geometry.tokens));
                    group_grids.push((2, t, h, w));
                }
                let emitted = token_ids.len() - span_start;
                let (original_index, replaced) = if bracketed_timestamped_video {
                    (idx + 1, 3)
                } else {
                    (idx, 1)
                };
                item_expansions.push(ExpandedMediaSpan {
                    original_index,
                    additional_tokens: emitted.saturating_sub(replaced),
                    chunk_starts,
                });
                item_index += 1;
                idx += replaced;
            } else {
                token_ids.push(id);
                mm_token_type_ids.push(0);
                idx += 1;
            }
        }

        let mut positions: [Vec<i64>; 4] =
            std::array::from_fn(|_| Vec::with_capacity(token_ids.len()));
        positions[0].extend((0..token_ids.len()).map(|index| index as i64));
        let (mut offset, mut current, mut group_index) = (0usize, 0i64, 0usize);
        while offset < token_ids.len() {
            let modality = mm_token_type_ids[offset];
            let end = offset
                + mm_token_type_ids[offset..]
                    .iter()
                    .take_while(|value| **value == modality)
                    .count();
            if modality == 0 {
                for row in &mut positions[1..] {
                    row.extend((0..end - offset).map(|index| current + index as i64));
                }
                current += (end - offset) as i64;
            } else {
                let &(expected_modality, t, height, width) =
                    group_grids.get(group_index).ok_or_else(|| {
                        Error::frontend(FrontendError::Input(Failure::new(
                            "unexpected image/video token group",
                        )))
                    })?;
                if expected_modality != modality || end - offset != (t * height * width) as usize {
                    return Err(Error::frontend(FrontendError::Input(Failure::new(
                        "vision token group does not match grid",
                    ))));
                }
                for frame in 0..t {
                    for y in 0..height {
                        for x in 0..width {
                            positions[1].push(current + frame);
                            positions[2].push(current + y);
                            positions[3].push(current + x);
                        }
                    }
                }
                current += t.max(height).max(width);
                group_index += 1;
            }
            offset = end;
        }
        if group_index != group_grids.len() {
            return Err(Error::frontend(FrontendError::Input(Failure::new(
                "prepared vision group was not consumed by prompt",
            ))));
        }
        Ok(ImagePrompt {
            rope_delta: current - token_ids.len() as i64,
            token_ids,
            mm_token_type_ids,
            position_ids: positions,
            item_expansions,
        })
    }
}

fn interpolation_axis(index: usize, size: usize, side: usize) -> ([usize; 2], [f32; 2]) {
    let source = index as f32 * (side - 1) as f32 / (size - 1).max(1) as f32;
    let floor = source.floor();
    let distance = source - floor;
    (
        [floor as usize, (floor as usize + 1).min(side - 1)],
        [1.0 - distance, 1.0 - (distance - 1.0).abs()],
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn qwen_test_frontend() -> (Frontend, u32, u32, u32, u32) {
        use crate::frontend::{Asset, FrontendAssets};
        use sha2::{Digest, Sha256};
        static SERIAL: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let root = std::env::temp_dir().join(format!(
            "flare-qwen-video-{}-{}",
            std::process::id(),
            SERIAL.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
        ));
        std::fs::create_dir_all(&root).unwrap();
        let vocab: tokenizers::models::bpe::Vocab = (0..128)
            .map(|id| ((id as u8 as char).to_string(), id))
            .collect();
        let model = tokenizers::models::bpe::BPE::builder()
            .vocab_and_merges(vocab, vec![])
            .build()
            .unwrap();
        let mut tok = tokenizers::Tokenizer::new(model);
        tok.add_special_tokens(
            [
                "<|image_pad|>",
                "<|video_pad|>",
                "<|vision_start|>",
                "<|vision_end|>",
            ]
            .map(|text| tokenizers::AddedToken::from(text, true)),
        )
        .unwrap();
        let image_id = tok.token_to_id("<|image_pad|>").unwrap();
        let video_id = tok.token_to_id("<|video_pad|>").unwrap();
        let start_id = tok.token_to_id("<|vision_start|>").unwrap();
        let end_id = tok.token_to_id("<|vision_end|>").unwrap();
        let asset = |name: &str, bytes: &[u8]| {
            let path = root.join(name);
            std::fs::write(&path, bytes).unwrap();
            Asset {
                range: None,
                path,
                sha256: format!("{:x}", Sha256::digest(bytes)),
            }
        };
        let frontend = Frontend::load(
            FrontendAssets {
                tokenizer: asset("tokenizer.json", tok.to_string(false).unwrap().as_bytes()),
                tokens: Default::default(),
                chat_template: Some(asset(
                    "chat_template.jinja",
                    b"{% mark %}{{ messages[0].content }}",
                )),
            },
            Default::default(),
        )
        .unwrap();
        std::fs::remove_dir_all(&root).unwrap();
        (frontend, image_id, video_id, start_id, end_id)
    }

    fn solid_frame(w: usize, h: usize, rgb: [u8; 3]) -> RgbImage {
        let mut pixels = Vec::with_capacity(w * h * 3);
        for _ in 0..(w * h) {
            pixels.extend_from_slice(&rgb);
        }
        RgbImage::new(w, h, pixels).unwrap()
    }

    #[test]
    fn process_frame_pair_packs_distinct_temporal_slices_and_reuses_identical_frames() {
        let settings = QwenImageSettings {
            min_pixels: 4096,
            max_pixels: 65536,
            position_side: 48,
            image_token_id: 100,
            video_token_id: 101,
        };
        let proc = QwenProcessor::load(&settings, ImageLimits::default()).unwrap();
        let f0 = solid_frame(64, 64, [0, 0, 0]);
        let f1 = solid_frame(64, 64, [255, 255, 255]);
        let geo = proc.patches.geometry_with_bounds(64, 64, 4096, 65536).unwrap();
        let pair0 = proc.process_frame_pair(&f0, &f1, geo).unwrap();
        assert_eq!(pair0.geometry.len(), 1);
        assert_eq!(pair0.geometry[0].grid_thw, [1, 4, 4]);
        assert_eq!(pair0.geometry[0].patches, 16);
        assert_eq!(pair0.geometry[0].tokens, 4);
        assert_eq!(pair0.cu_seqlens, vec![0, 16]);
        assert_eq!(pair0.position_ids.len(), 16);
        assert_eq!(pair0.interpolation_indices.len(), 16);
        assert_eq!(pair0.interpolation_weights.len(), 16);
        // First patch: channel 0 temporal slice 0 is 0 (-1.0), slice 1 is 255 (+1.0).
        assert!((pair0.pixel_values[0] - (-1.0)).abs() < 1e-5);
        assert!((pair0.pixel_values[256] - 1.0).abs() < 1e-5);
        // Padded odd final frame (same pointer) matches still-image packing.
        let padded = proc.process_frame_pair(&f1, &f1, geo).unwrap();
        let still = proc.process(&[f1]).unwrap();
        assert_eq!(padded.pixel_values, still.pixel_values);
        assert_eq!(padded.interpolation_indices, still.interpolation_indices);
        assert_eq!(padded.interpolation_weights, still.interpolation_weights);
    }

    #[test]
    fn expand_prompt_supports_video_temporal_mrope_and_absorbs_template_delimiters() {
        let (frontend, image_id, video_id, start_id, end_id) = qwen_test_frontend();
        let settings = QwenImageSettings {
            min_pixels: 4096,
            max_pixels: 65536,
            position_side: 48,
            image_token_id: image_id,
            video_token_id: video_id,
        };
        let proc = QwenProcessor::load(&settings, ImageLimits::default()).unwrap();
        let video_geo = ImageGeometry {
            height: 64,
            width: 64,
            grid_thw: [2, 4, 4],
            patches: 32,
            tokens: 8,
        };
        let bare_prompt = frontend.encode("a<|video_pad|>b", false).unwrap();

        // 1. Without timestamps: contiguous video span with temporal MRoPE advancing per pair.
        let expanded = proc
            .expand_prompt(
                &frontend,
                &bare_prompt,
                &ProcessedImages {
                    geometry: vec![video_geo],
                    ..Default::default()
                },
            )
            .unwrap();
        assert_eq!(expanded.token_ids.len(), 1 + 8 + 1);
        assert_eq!(
            expanded.mm_token_type_ids,
            vec![0, 2, 2, 2, 2, 2, 2, 2, 2, 0]
        );
        // Pair 0 (indices 1..5): T = 1, H = [1,1,2,2], W = [1,2,1,2].
        assert_eq!(&expanded.position_ids[1][1..5], &[1, 1, 1, 1]);
        assert_eq!(&expanded.position_ids[2][1..5], &[1, 1, 2, 2]);
        assert_eq!(&expanded.position_ids[3][1..5], &[1, 2, 1, 2]);
        // Pair 1 (indices 5..9): T = 2, H = [1,1,2,2], W = [1,2,1,2].
        assert_eq!(&expanded.position_ids[1][5..9], &[2, 2, 2, 2]);
        assert_eq!(&expanded.position_ids[2][5..9], &[1, 1, 2, 2]);
        assert_eq!(&expanded.position_ids[3][5..9], &[1, 2, 1, 2]);
        // Text after video advances by max(t=2, h=2, w=2) = 2 -> position 3.
        assert_eq!(expanded.position_ids[1][9], 3);
        assert_eq!(expanded.position_ids[2][9], 3);
        assert_eq!(expanded.position_ids[3][9], 3);

        // 2. With timestamps on chat-templated `<|vision_start|><|video_pad|><|vision_end|>`:
        // outer template delimiters are absorbed so output matches bare expansion identically.
        let templated_prompt = frontend
            .encode("a<|vision_start|><|video_pad|><|vision_end|>b", false)
            .unwrap();
        let ts = [250u64, 1250];
        let framed_templated = proc
            .expand_prompt_with_timestamps(
                &frontend,
                &templated_prompt,
                &ProcessedImages {
                    geometry: vec![video_geo],
                    ..Default::default()
                },
                &[Some(&ts)],
            )
            .unwrap();
        let framed_bare = proc
            .expand_prompt_with_timestamps(
                &frontend,
                &bare_prompt,
                &ProcessedImages {
                    geometry: vec![video_geo],
                    ..Default::default()
                },
                &[Some(&ts)],
            )
            .unwrap();
        assert_eq!(framed_templated.token_ids, framed_bare.token_ids);
        assert_eq!(
            framed_templated.mm_token_type_ids,
            framed_bare.mm_token_type_ids
        );
        assert_eq!(framed_templated.position_ids, framed_bare.position_ids);
        assert_eq!(framed_templated.rope_delta, framed_bare.rope_delta);
        assert_eq!(
            framed_templated
                .token_ids
                .iter()
                .filter(|&&id| id == video_id)
                .count(),
            8
        );
        // Exactly one start and one end per temporal pair (no spurious outer delimiters).
        assert_eq!(
            framed_templated
                .token_ids
                .iter()
                .filter(|&&id| id == start_id)
                .count(),
            2
        );
        assert_eq!(
            framed_templated
                .token_ids
                .iter()
                .filter(|&&id| id == end_id)
                .count(),
            2
        );
        // Token right after 'a' is the timestamp label '<', not a duplicate `<|vision_start|>`.
        assert_ne!(framed_templated.token_ids[1], start_id);
        // Token right before 'b' is the final pair's `<|vision_end|>`, preceded by `<|video_pad|>`.
        let n = framed_templated.token_ids.len();
        assert_eq!(framed_templated.token_ids[n - 2], end_id);
        assert_eq!(framed_templated.token_ids[n - 3], video_id);
        // Each pair's 4 video tokens have mm_token_type_id == 2 and constant temporal pos within the pair.
        let video_positions: Vec<usize> = framed_templated
            .mm_token_type_ids
            .iter()
            .enumerate()
            .filter_map(|(i, &k)| (k == 2).then_some(i))
            .collect();
        assert_eq!(video_positions.len(), 8);
        let p0_start = video_positions[0];
        let p1_start = video_positions[4];
        assert!(p1_start > p0_start + 4);
        let t0 = framed_templated.position_ids[1][p0_start];
        assert_eq!(&framed_templated.position_ids[1][p0_start..p0_start + 4], &[t0; 4]);
        let t1 = framed_templated.position_ids[1][p1_start];
        assert!(t1 > t0);
        assert_eq!(&framed_templated.position_ids[1][p1_start..p1_start + 4], &[t1; 4]);
    }

    #[test]
    fn expand_prompt_supports_mixed_image_and_video_ordering() {
        let (frontend, image_id, video_id, _, _) = qwen_test_frontend();
        let settings = QwenImageSettings {
            min_pixels: 4096,
            max_pixels: 65536,
            position_side: 48,
            image_token_id: image_id,
            video_token_id: video_id,
        };
        let proc = QwenProcessor::load(&settings, ImageLimits::default()).unwrap();
        let img_geo = ImageGeometry {
            height: 64,
            width: 64,
            grid_thw: [1, 4, 4],
            patches: 16,
            tokens: 4,
        };
        let vid_geo = ImageGeometry {
            height: 64,
            width: 64,
            grid_thw: [2, 4, 4],
            patches: 32,
            tokens: 8,
        };
        let prompt_ids = frontend
            .encode("a <|image_pad|> b <|video_pad|> c <|image_pad|> d", false)
            .unwrap();
        let ts = [500u64, 1500];
        let expanded = proc
            .expand_prompt_with_timestamps(
                &frontend,
                &prompt_ids,
                &ProcessedImages {
                    geometry: vec![img_geo, vid_geo, img_geo],
                    ..Default::default()
                },
                &[None, Some(&ts), None],
            )
            .unwrap();
        assert_eq!(
            expanded.mm_token_type_ids.iter().filter(|&&k| k == 1).count(),
            8
        );
        assert_eq!(
            expanded.mm_token_type_ids.iter().filter(|&&k| k == 2).count(),
            8
        );
        // Ordering: image (1) before video (2) before second image (1).
        let first_img = expanded.mm_token_type_ids.iter().position(|&k| k == 1).unwrap();
        let first_vid = expanded.mm_token_type_ids.iter().position(|&k| k == 2).unwrap();
        let last_img = expanded.mm_token_type_ids.iter().rposition(|&k| k == 1).unwrap();
        assert!(first_img < first_vid && first_vid < last_img);
    }
}
