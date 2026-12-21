/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Content-normalized NaViT image preparation for Nemotron Parse (C-RADIOv4-SO400M).
//!
//! Preparation steps:
//! 1. Aspect-ratio-preserving downscale to at most 2048 px high and 1664 px wide with
//!    Pillow-compatible bilinear resampling, recording `(content_h, content_w)`.
//! 2. Bottom/right white (`255`) padding so `H_pad % 16 == 0` and `W_pad % 64 == 0`.
//! 3. Rescaling by `1 / 255.0` and OpenAI CLIP channel normalization `(v / 255.0 - mean) / std`.
//! 4. Unfolding `16x16` patches in `(C, pH, pW)` order into `[patches, 768]` float32 rows.
//! 5. Output feature count is `(H_pad / 16) * (W_pad / 64) + 1` (4x horizontal neck compression
//!    plus one summary token).
//! 6. `position_ids` carries `[[H_pad, W_pad], [content_h, content_w]]` (2 rows = 4 int64
//!    scalars) for on-GPU content-normalized 2D positional interpolation; `cu_seqlens` carries
//!    cumulative patch counts with 10 prepended C-RADIOv4 class/register tokens per image.

use super::{
    ImageGeometry, ImageLimits, ProcessedImages, RgbImage, check_image_patches, check_input_extent,
    resize,
};
use crate::{Error, Failure, FrontendError, Result};

pub(super) const PATCH: usize = 16;
pub(super) const PATCHES_PER_FEATURE: usize = 4;
pub(super) const WIDTH_ALIGN: usize = PATCH * PATCHES_PER_FEATURE; // 64
pub(super) const MAX_HEIGHT: usize = 2048;
pub(super) const MAX_WIDTH: usize = 1664;
pub(super) const MAX_PATCHES: usize = (MAX_HEIGHT / PATCH) * (MAX_WIDTH / PATCH); // 13,312
pub(super) const CLS_TOKENS: usize = 10;
pub(super) const FEATURES: usize = 3 * PATCH * PATCH; // 768
const MAX_RESIZE_WORKING_BYTES: usize = 64 * 1024 * 1024;

const MEAN: [f32; 3] = [0.48145466, 0.4578275, 0.40821073];
const STD: [f32; 3] = [0.26862954, 0.26130258, 0.27577711];

/// Compute `(content_h, content_w)` under aspect-preserving `(MAX_HEIGHT, MAX_WIDTH)` clamping.
pub(super) fn resized_content_hw(width: usize, height: usize) -> (usize, usize) {
    let aspect = width as f64 / height as f64;
    let mut new_h = height;
    let mut new_w = width;
    if height > MAX_HEIGHT {
        new_h = MAX_HEIGHT;
        new_w = ((new_h as f64) * aspect) as usize;
    }
    if new_w > MAX_WIDTH {
        new_w = MAX_WIDTH;
        new_h = ((new_w as f64) / aspect) as usize;
    }
    (new_h.max(1), new_w.max(1))
}

pub(super) fn geometry(limits: ImageLimits, width: usize, height: usize) -> Result<ImageGeometry> {
    check_input_extent(limits, width, height)?;
    let (content_h, content_w) = resized_content_hw(width, height);
    let pad_h = content_h.div_ceil(PATCH) * PATCH;
    let pad_w = content_w.div_ceil(WIDTH_ALIGN) * WIDTH_ALIGN;
    let rows = pad_h / PATCH;
    let cols = pad_w / PATCH;
    let patches = rows
        .checked_mul(cols)
        .ok_or("NemotronParse patch count overflows")?;
    debug_assert!(patches <= MAX_PATCHES);
    check_image_patches(limits, patches)?;
    if (content_w, content_h) != (width, height)
        && resize::working_memory_bytes(width, height, content_w, content_h)
            .is_none_or(|bytes| bytes > MAX_RESIZE_WORKING_BYTES)
    {
        return Err(Error::frontend(FrontendError::Input(Failure::new(
            "NemotronParse image resize exceeds working memory budget",
        ))));
    }
    // The vision neck compresses width by 4x and appends 1 summary token.
    let tokens = rows * (cols / PATCHES_PER_FEATURE) + 1;
    Ok(ImageGeometry {
        width: pad_w,
        height: pad_h,
        grid_thw: [1, rows as i64, cols as i64],
        patches,
        tokens,
    })
}

pub(super) fn process(limits: ImageLimits, images: &[RgbImage]) -> Result<ProcessedImages> {
    limits.check_batch(images.len(), 0)?;
    let geometries: Vec<_> = images
        .iter()
        .map(|image| geometry(limits, image.width, image.height))
        .collect::<Result<_>>()?;
    let total_patches: usize = geometries.iter().map(|g| g.patches).sum();
    limits.check_batch(images.len(), total_patches)?;

    // Precompute exact normalized values for uint8 [0..=255] per RGB channel, including white=255 pad.
    let mut lut = [[0.0f32; 256]; 3];
    for (c, channel_lut) in lut.iter_mut().enumerate() {
        for (v, entry) in channel_lut.iter_mut().enumerate() {
            *entry = (v as f32 / 255.0 - MEAN[c]) / STD[c];
        }
    }

    let mut result = ProcessedImages {
        pixel_values: Vec::with_capacity(total_patches * FEATURES),
        geometry: Vec::with_capacity(images.len()),
        position_ids: Vec::with_capacity(images.len() * 2),
        interpolation_indices: Vec::new(),
        interpolation_weights: Vec::new(),
        cu_seqlens: Vec::with_capacity(images.len() + 1),
    };
    result.cu_seqlens.push(0);

    for (image, geom) in images.iter().zip(geometries) {
        let (content_h, content_w) = resized_content_hw(image.width, image.height);
        let resized: std::borrow::Cow<'_, [u8]> =
            if content_h == image.height && content_w == image.width {
                std::borrow::Cow::Borrowed(&image.pixels)
            } else {
                std::borrow::Cow::Owned(resize::pillow_bilinear(image, content_w, content_h))
            };
        let rows = geom.height / PATCH;
        let cols = geom.width / PATCH;
        let pad_val = [lut[0][255], lut[1][255], lut[2][255]];

        for r in 0..rows {
            let y0 = r * PATCH;
            for c_idx in 0..cols {
                let x0 = c_idx * PATCH;
                // Unfold each 16x16 patch in (C, pH, pW) order matching
                // tensor.unfold(1, 16, 16).unfold(2, 16, 16).permute(1, 2, 0, 3, 4).reshape(-1, 768).
                for ch in 0..3 {
                    let ch_lut = &lut[ch];
                    let pad_c = pad_val[ch];
                    for dy in 0..PATCH {
                        let y = y0 + dy;
                        if y < content_h {
                            let row_base = y * content_w;
                            for dx in 0..PATCH {
                                let x = x0 + dx;
                                if x < content_w {
                                    let px = resized[(row_base + x) * 3 + ch] as usize;
                                    result.pixel_values.push(ch_lut[px]);
                                } else {
                                    result.pixel_values.push(pad_c);
                                }
                            }
                        } else {
                            result
                                .pixel_values
                                .extend(std::iter::repeat_n(pad_c, PATCH));
                        }
                    }
                }
            }
        }

        // Carry [[H_pad, W_pad], [content_h, content_w]] in position_ids (2 rows = 4 i64s).
        result
            .position_ids
            .push([geom.height as i64, geom.width as i64]);
        result
            .position_ids
            .push([content_h as i64, content_w as i64]);
        let seq_end = i32::try_from(geom.patches + CLS_TOKENS)
            .ok()
            .and_then(|len| result.cu_seqlens.last().unwrap().checked_add(len))
            .ok_or("NemotronParse cu_seqlens overflows int32")?;
        result.cu_seqlens.push(seq_end);
        result.geometry.push(geom);
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_limits() -> ImageLimits {
        ImageLimits {
            max_patches_per_image: MAX_PATCHES,
            max_total_patches: MAX_PATCHES * 2,
            patches_per_feature: 4,
            ..ImageLimits::default()
        }
    }

    #[test]
    fn geometry_clamps_aspect_ratio_and_aligns_padding() {
        let limits = test_limits();

        // Small image pads to 16x64 (1x4 patches -> 1*1 + 1 = 2 tokens).
        let g = geometry(limits, 1, 1).unwrap();
        assert_eq!((g.width, g.height), (64, 16));
        assert_eq!(g.grid_thw, [1, 1, 4]);
        assert_eq!(g.patches, 4);
        assert_eq!(g.tokens, 2);

        // Tall portrait page exceeding MAX_HEIGHT clamps height to 2048 and preserves aspect.
        let g = geometry(limits, 2480, 3508).unwrap();
        assert_eq!(resized_content_hw(2480, 3508), (2048, 1447));
        assert_eq!((g.width, g.height), (1472, 2048));
        assert_eq!(g.grid_thw, [1, 128, 92]);
        assert_eq!(g.patches, 11776);
        assert_eq!(g.tokens, 2945);

        // Wide landscape exceeding MAX_WIDTH clamps width to 1664.
        let g = geometry(limits, 3328, 1000).unwrap();
        assert_eq!(resized_content_hw(3328, 1000), (500, 1664));
        assert_eq!((g.width, g.height), (1664, 512));
        assert_eq!(g.grid_thw, [1, 32, 104]);
        assert_eq!(g.patches, 3328);
        assert_eq!(g.tokens, 833);

        // Maximum capacity image (1664x2048) hits MAX_PATCHES exactly.
        let g = geometry(limits, 1664, 2048).unwrap();
        assert_eq!(g.patches, MAX_PATCHES);
        assert_eq!(g.tokens, 128 * 26 + 1);

        // Rejects image exceeding caller's max_patches_per_image.
        let tight = ImageLimits {
            max_patches_per_image: 8,
            max_total_patches: 8,
            patches_per_feature: PATCHES_PER_FEATURE,
            extra_features_per_image: 1,
            ..ImageLimits::default()
        };
        assert!(geometry(tight, 100, 100).is_err());

        // Rejects extreme-aspect images whose bilinear resize tap tables exceed the 64 MiB cap.
        for (w, h) in [(1, 64_000_000), (64_000_000, 1)] {
            let err = geometry(limits, w, h).unwrap_err();
            assert!(
                matches!(err, Error::Frontend(FrontendError::Input(_))),
                "expected FrontendError::Input for {w}x{h}, got {err:?}"
            );
            assert!(err.to_string().contains("working memory budget"), "{err}");
        }
    }

    #[test]
    fn process_unfolds_chw_patches_with_clip_normalization_and_white_pad() {
        let limits = test_limits();
        // 2x3 image: content occupies top-left 2x3 of the first 16x16 patch; remaining
        // pixels in the 16x64 padded canvas take white (255).
        let pixels = vec![
            0, 128, 255, // (y=0, x=0)
            10, 20, 30, // (y=0, x=1)
            40, 50, 60, // (y=1, x=0)
            70, 80, 90, // (y=1, x=1)
            100, 110, 120, // (y=2, x=0)
            130, 140, 150, // (y=2, x=1)
        ];
        let img = RgbImage::new(2, 3, pixels).unwrap();
        let out = process(limits, &[img]).unwrap();

        assert_eq!(out.geometry.len(), 1);
        assert_eq!(out.geometry[0].patches, 4);
        assert_eq!(out.geometry[0].tokens, 2);
        assert_eq!(out.position_ids, vec![[16, 64], [3, 2]]);
        assert_eq!(out.cu_seqlens, vec![0, 14]);
        assert!(out.interpolation_indices.is_empty());
        assert!(out.interpolation_weights.is_empty());
        assert_eq!(out.pixel_values.len(), 4 * FEATURES);

        let norm = |ch: usize, v: u8| (v as f32 / 255.0 - MEAN[ch]) / STD[ch];
        // Patch 0 (r=0, c=0), channel 0, (dy=0, dx=0) -> R=0
        assert!((out.pixel_values[0] - norm(0, 0)).abs() < 1e-6);
        // Patch 0, channel 0, (dy=0, dx=1) -> R=10
        assert!((out.pixel_values[1] - norm(0, 10)).abs() < 1e-6);
        // Patch 0, channel 0, (dy=0, dx=2) -> white pad 255
        assert!((out.pixel_values[2] - norm(0, 255)).abs() < 1e-6);
        // Patch 0, channel 1, (dy=2, dx=1) -> G=140
        assert!((out.pixel_values[256 + 2 * 16 + 1] - norm(1, 140)).abs() < 1e-6);
        // Patch 0, channel 2, (dy=3, dx=0) -> white pad 255
        assert!((out.pixel_values[512 + 3 * 16] - norm(2, 255)).abs() < 1e-6);
        // Patch 1 (r=0, c=1) is entirely white pad across all 3 channels.
        for ch in 0..3 {
            let expected = norm(ch, 255);
            for offset in 0..256 {
                assert!((out.pixel_values[FEATURES + ch * 256 + offset] - expected).abs() < 1e-6);
            }
        }
    }
}
