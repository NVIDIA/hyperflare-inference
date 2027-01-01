/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Aspect-adaptive thumbnail + slice-grid bicubic resizing and hierarchical merge-block CHW packing.

use std::collections::HashSet;

use super::{
    ImageGeometry, ImageLimits, ProcessedImages, RgbImage, SlicedCanvasImageSettings,
    check_image_patches, check_input_extent, resize,
};
use crate::{Error, Failure, FrontendError, Result};

const MAX_RESIZE_WORKING_BYTES: usize = 64 * 1024 * 1024;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct SlicedCanvasPlan {
    pub thumb_pixel_size: (usize, usize),
    /// `(patch_rows, patch_cols)` of the overview thumbnail.
    pub thumb_grid: (usize, usize),
    /// `(slice_rows, slice_cols)` across the refined high-resolution grid (`(0, 0)` when unsliced).
    pub rows: usize,
    pub cols: usize,
    pub slice_pixel_size: (usize, usize),
    /// `(patch_rows, patch_cols)` of each high-resolution slice (`(0, 0)` when unsliced).
    pub slice_grid: (usize, usize),
    pub patches_per_feature: usize,
    pub patches: usize,
    pub tokens: usize,
}

impl SlicedCanvasPlan {
    pub fn thumb_patches(&self) -> usize {
        self.thumb_grid.0 * self.thumb_grid.1
    }

    pub fn thumb_tokens(&self) -> usize {
        self.thumb_patches() / self.patches_per_feature
    }

    pub fn slice_patches(&self) -> usize {
        self.slice_grid.0 * self.slice_grid.1
    }

    pub fn slice_tokens(&self) -> usize {
        self.slice_patches() / self.patches_per_feature
    }

    pub fn num_slices(&self) -> usize {
        self.rows * self.cols
    }

    #[cfg(test)]
    pub fn num_views(&self) -> usize {
        1 + self.num_slices()
    }
}

#[derive(Clone)]
pub(crate) struct Processor {
    limits: ImageLimits,
    settings: SlicedCanvasImageSettings,
    boundaries: Vec<f32>,
    resolved_tokens: Option<super::layouts::sliced_canvas::ResolvedTokens>,
}

fn ensure_divide(length: f64, divisor: usize) -> usize {
    let rounded = (length / divisor as f64).round_ties_even();
    let scaled = if rounded <= 1.0 {
        divisor
    } else {
        (rounded as usize).saturating_mul(divisor)
    };
    scaled.max(divisor)
}

fn find_best_resize(
    width: f64,
    height: f64,
    scale_resolution: usize,
    size_divisor: usize,
    allow_upscale: bool,
) -> (usize, usize) {
    let scale_area = (scale_resolution as f64) * (scale_resolution as f64);
    let (mut w, mut h) = (width, height);
    if (w * h > scale_area) || allow_upscale {
        let ratio = w / h;
        h = ((scale_resolution as f64) / ratio.sqrt()).floor();
        w = (h * ratio).floor();
    }
    (ensure_divide(w, size_divisor), ensure_divide(h, size_divisor))
}

fn choose_sliced_grid(
    width: usize,
    height: usize,
    scale_resolution: usize,
    max_slice_nums: usize,
) -> Option<(usize, usize)> {
    if max_slice_nums <= 1 {
        return None;
    }
    let scale_area = (scale_resolution as f64) * (scale_resolution as f64);
    let ratio = (width as f64) * (height as f64) / scale_area;
    let multiple = (ratio.ceil() as usize).min(max_slice_nums);
    if multiple <= 1 {
        return None;
    }
    let log_ratio = (width as f64 / height as f64).ln();
    let mut best_grid = (1usize, 1usize);
    let mut min_error = f64::INFINITY;
    for candidate_num in [
        multiple.saturating_sub(1),
        multiple,
        multiple.saturating_add(1),
    ] {
        if candidate_num <= 1 || candidate_num > max_slice_nums {
            continue;
        }
        for cols in 1..=candidate_num {
            if candidate_num % cols == 0 {
                let rows = candidate_num / cols;
                let err = (log_ratio - (cols as f64 / rows as f64).ln()).abs();
                if err < min_error {
                    min_error = err;
                    best_grid = (cols, rows);
                }
            }
        }
    }
    Some(best_grid)
}

fn nearest_position_boundaries(side: usize) -> Vec<f32> {
    let step = 1.0_f64 / (side as f64);
    let count = ((1.0_f64 - step) / step).ceil() as usize;
    (0..count)
        .map(|k| (step + (k as f64) * step) as f32)
        .collect()
}

impl Processor {
    pub(super) fn load(settings: SlicedCanvasImageSettings, limits: ImageLimits) -> Result<Self> {
        if settings.patch_size == 0 || settings.patch_size > 64 {
            return Err(format!(
                "sliced-canvas patch_size ({}) must lie in 1..=64",
                settings.patch_size
            )
            .into());
        }
        if !matches!(settings.spatial_merge_size, 2 | 4) {
            return Err(format!(
                "sliced-canvas spatial_merge_size ({}) must be 2 or 4",
                settings.spatial_merge_size
            )
            .into());
        }
        let patches_per_feature = settings.spatial_merge_size * settings.spatial_merge_size;
        if patches_per_feature != limits.patches_per_feature {
            return Err(format!(
                "sliced-canvas merge area ({patches_per_feature}) differs from prepared patches_per_feature ({})",
                limits.patches_per_feature
            )
            .into());
        }
        let side_divisor = settings.patch_size * settings.spatial_merge_size;
        if settings.scale_resolution < side_divisor || settings.scale_resolution > 16_384 {
            return Err(format!(
                "sliced-canvas scale_resolution ({}) must lie in {side_divisor}..=16384",
                settings.scale_resolution
            )
            .into());
        }
        if settings.max_slice_nums == 0 || settings.max_slice_nums > 16 {
            return Err(format!(
                "sliced-canvas max_slice_nums ({}) must lie in 1..=16",
                settings.max_slice_nums
            )
            .into());
        }
        if settings.position_grid_size == 0 || settings.position_grid_size > 256 {
            return Err(format!(
                "sliced-canvas position_grid_size ({}) must lie in 1..=256",
                settings.position_grid_size
            )
            .into());
        }
        if settings.image_mean.iter().any(|v| !v.is_finite()) {
            return Err("sliced-canvas image_mean must contain finite values".into());
        }
        if settings
            .image_std
            .iter()
            .any(|v| !v.is_finite() || *v <= 0.0)
        {
            return Err("sliced-canvas image_std must contain positive finite values".into());
        }
        if settings.placeholder_text.is_empty() {
            return Err("sliced-canvas placeholder_text must be non-empty".into());
        }
        let core_tokens = [
            settings.image_token.as_str(),
            settings.image_start_token.as_str(),
            settings.image_end_token.as_str(),
            settings.slice_start_token.as_str(),
            settings.slice_end_token.as_str(),
        ];
        if core_tokens.iter().any(|t| t.is_empty()) {
            return Err("sliced-canvas image and slice delimiter tokens must be non-empty".into());
        }
        let mut distinct: HashSet<&str> = core_tokens.into_iter().collect();
        if distinct.len() != 5 {
            return Err("sliced-canvas image and slice delimiter tokens must be distinct".into());
        }
        if settings.image_id_start_token.is_empty() != settings.image_id_end_token.is_empty() {
            return Err(
                "sliced-canvas image_id_start_token and image_id_end_token must both be set or both be empty"
                    .into(),
            );
        }
        if !settings.image_id_start_token.is_empty() {
            distinct.insert(settings.image_id_start_token.as_str());
            distinct.insert(settings.image_id_end_token.as_str());
            if distinct.len() != 7 {
                return Err(
                    "sliced-canvas image_id delimiter tokens must be distinct from image and slice tokens"
                        .into(),
                );
            }
        }
        let boundaries = nearest_position_boundaries(settings.position_grid_size);
        Ok(Self {
            limits,
            settings,
            boundaries,
            resolved_tokens: None,
        })
    }

    pub(crate) fn settings(&self) -> &SlicedCanvasImageSettings {
        &self.settings
    }

    pub(crate) fn resolved_tokens(&self) -> Option<&super::layouts::sliced_canvas::ResolvedTokens> {
        self.resolved_tokens.as_ref()
    }

    pub(crate) fn set_resolved_tokens(
        &mut self,
        tokens: Option<super::layouts::sliced_canvas::ResolvedTokens>,
    ) {
        self.resolved_tokens = tokens;
    }

    pub(super) fn patch_features(&self) -> usize {
        3 * self.settings.patch_size * self.settings.patch_size
    }

    pub(super) fn patches_per_feature(&self) -> usize {
        self.settings.spatial_merge_size * self.settings.spatial_merge_size
    }

    pub(crate) fn plan(&self, width: usize, height: usize) -> Result<SlicedCanvasPlan> {
        check_input_extent(self.limits, width, height)?;
        let patch_size = self.settings.patch_size;
        let side_divisor = patch_size * self.settings.spatial_merge_size;
        let patches_per_feature = self.patches_per_feature();
        let sliced_grid = choose_sliced_grid(
            width,
            height,
            self.settings.scale_resolution,
            self.settings.max_slice_nums,
        );

        let (thumb_w, thumb_h, cols, rows, slice_w, slice_h) = match sliced_grid {
            None => {
                let (tw, th) = find_best_resize(
                    width as f64,
                    height as f64,
                    self.settings.scale_resolution,
                    side_divisor,
                    true,
                );
                if resize::working_memory_bytes(width, height, tw, th)
                    .is_none_or(|b| b > MAX_RESIZE_WORKING_BYTES)
                {
                    return Err(Error::frontend(FrontendError::Input(Failure::new(
                        "sliced-canvas thumbnail resize exceeds working memory budget",
                    ))));
                }
                (tw, th, 0usize, 0usize, 0usize, 0usize)
            }
            Some((cols, rows)) => {
                let (tw, th) = find_best_resize(
                    width as f64,
                    height as f64,
                    self.settings.scale_resolution,
                    side_divisor,
                    false,
                );
                let refine_w_base = ensure_divide(width as f64, cols) as f64 / cols as f64;
                let refine_h_base = ensure_divide(height as f64, rows) as f64 / rows as f64;
                let (sw, sh) = find_best_resize(
                    refine_w_base,
                    refine_h_base,
                    self.settings.scale_resolution,
                    side_divisor,
                    true,
                );
                let refine_w = sw.checked_mul(cols).ok_or_else(|| {
                    Error::frontend(FrontendError::Input(Failure::new(
                        "sliced-canvas refine width overflow",
                    )))
                })?;
                let refine_h = sh.checked_mul(rows).ok_or_else(|| {
                    Error::frontend(FrontendError::Input(Failure::new(
                        "sliced-canvas refine height overflow",
                    )))
                })?;
                if resize::working_memory_bytes(width, height, tw, th)
                    .is_none_or(|b| b > MAX_RESIZE_WORKING_BYTES)
                    || resize::working_memory_bytes(width, height, refine_w, refine_h)
                        .is_none_or(|b| b > MAX_RESIZE_WORKING_BYTES)
                {
                    return Err(Error::frontend(FrontendError::Input(Failure::new(
                        "sliced-canvas image resize exceeds working memory budget",
                    ))));
                }
                (tw, th, cols, rows, sw, sh)
            }
        };

        let thumb_grid = (thumb_h / patch_size, thumb_w / patch_size);
        let slice_grid = (slice_h / patch_size, slice_w / patch_size);
        let thumb_patches = thumb_grid.0.checked_mul(thumb_grid.1).ok_or_else(|| {
            Error::frontend(FrontendError::Input(Failure::new(
                "sliced-canvas thumbnail patch count overflow",
            )))
        })?;
        let slice_patches = slice_grid.0.checked_mul(slice_grid.1).ok_or_else(|| {
            Error::frontend(FrontendError::Input(Failure::new(
                "sliced-canvas slice patch count overflow",
            )))
        })?;
        let total_slice_patches = rows
            .checked_mul(cols)
            .and_then(|n| n.checked_mul(slice_patches))
            .ok_or_else(|| {
                Error::frontend(FrontendError::Input(Failure::new(
                    "sliced-canvas total slice patch count overflow",
                )))
            })?;
        let patches = thumb_patches
            .checked_add(total_slice_patches)
            .ok_or_else(|| {
                Error::frontend(FrontendError::Input(Failure::new(
                    "sliced-canvas total patch count overflow",
                )))
            })?;
        check_image_patches(self.limits, patches)?;
        let tokens = patches / patches_per_feature;
        if tokens == 0 {
            return Err(Error::frontend(FrontendError::Input(Failure::new(
                "sliced-canvas image produced zero visual tokens",
            ))));
        }

        Ok(SlicedCanvasPlan {
            thumb_pixel_size: (thumb_w, thumb_h),
            thumb_grid,
            rows,
            cols,
            slice_pixel_size: (slice_w, slice_h),
            slice_grid,
            patches_per_feature,
            patches,
            tokens,
        })
    }

    pub(super) fn geometry(&self, width: usize, height: usize) -> Result<ImageGeometry> {
        let plan = self.plan(width, height)?;
        Ok(ImageGeometry {
            width: plan.thumb_pixel_size.0,
            height: plan.thumb_pixel_size.1,
            grid_thw: [1, plan.thumb_grid.0 as i64, plan.thumb_grid.1 as i64],
            patches: plan.patches,
            tokens: plan.tokens,
        })
    }

    pub(super) fn video_target_size(
        &self,
        src_width: usize,
        src_height: usize,
        min_pixels: usize,
        max_pixels: usize,
    ) -> Result<(usize, usize)> {
        check_input_extent(self.limits, src_width, src_height)?;
        let area = src_width
            .checked_mul(src_height)
            .ok_or_else(|| Error::frontend(FrontendError::Input(Failure::new("video frame pixel area overflow"))))?;
        let (w, h) = if area > max_pixels {
            let factor = ((max_pixels as f64) / (area as f64)).sqrt();
            (
                ((src_width as f64) * factor).floor().max(2.0) as usize,
                ((src_height as f64) * factor).floor().max(2.0) as usize,
            )
        } else if area < min_pixels {
            let factor = ((min_pixels as f64) / (area as f64)).sqrt();
            (
                ((src_width as f64) * factor).ceil().max(2.0) as usize,
                ((src_height as f64) * factor).ceil().max(2.0) as usize,
            )
        } else {
            (src_width, src_height)
        };
        check_input_extent(self.limits, w, h)?;
        Ok((w, h))
    }

    pub(crate) fn video_frame_plan(
        &self,
        src_width: usize,
        src_height: usize,
        min_pixels: usize,
        max_pixels: usize,
    ) -> Result<SlicedCanvasPlan> {
        let (tw, th) = self.video_target_size(src_width, src_height, min_pixels, max_pixels)?;
        self.plan(tw, th)
    }

    pub(super) fn video_frame_geometry(
        &self,
        src_width: usize,
        src_height: usize,
        min_pixels: usize,
        max_pixels: usize,
    ) -> Result<ImageGeometry> {
        let (tw, th) = self.video_target_size(src_width, src_height, min_pixels, max_pixels)?;
        self.geometry(tw, th)
    }

    pub(super) fn resized_rgb(&self, image: &RgbImage) -> Result<(ImageGeometry, Vec<u8>)> {
        let geometry = self.geometry(image.width, image.height)?;
        Ok((
            geometry,
            resize::pillow(image, geometry.width, geometry.height),
        ))
    }

    fn bucket_indices(&self, len: usize) -> Vec<usize> {
        let side = self.settings.position_grid_size;
        (0..len)
            .map(|i| {
                let coord = (i as f32) / (len as f32);
                self.boundaries
                    .partition_point(|&b| b <= coord)
                    .min(side - 1)
            })
            .collect()
    }

    fn append_view(
        &self,
        result: &mut ProcessedImages,
        pixels: &[u8],
        pixel_stride_w: usize,
        x_offset_px: usize,
        y_offset_px: usize,
        grid_h: usize,
        grid_w: usize,
        view_id: usize,
    ) {
        let patch_size = self.settings.patch_size;
        let side = self.settings.position_grid_size;
        let mean = self.settings.image_mean;
        let inv_std = [
            1.0 / self.settings.image_std[0],
            1.0 / self.settings.image_std[1],
            1.0 / self.settings.image_std[2],
        ];
        let bucket_h = self.bucket_indices(grid_h);
        let bucket_w = self.bucket_indices(grid_w);

        let mut emit_patch = |py: usize, px: usize| {
            // Sliced-canvas vision encoders index a flattened `position_grid_size^2` 2D bucket
            // table alongside a per-view attention segment ID (`[flat_pos_id, view_id]`) inside
            // the standard `[patches, 2]` `vision_position_ids` binding.
            let pos_id = (bucket_h[py] * side + bucket_w[px]) as i64;
            result.position_ids.push([pos_id, view_id as i64]);
            let base_y = y_offset_px + py * patch_size;
            let base_x = x_offset_px + px * patch_size;
            for ch in 0..3 {
                for dy in 0..patch_size {
                    let row_base = ((base_y + dy) * pixel_stride_w + base_x) * 3 + ch;
                    for dx in 0..patch_size {
                        let raw = pixels[row_base + dx * 3];
                        result
                            .pixel_values
                            .push((f32::from(raw) * (1.0 / 255.0) - mean[ch]) * inv_std[ch]);
                    }
                }
            }
        };

        if self.settings.spatial_merge_size == 4 {
            // Two successive 2x2 spatial merges (`vit_merger` window attention followed by
            // `resampler` 2x2 downsample): emit (r, c, wy, wx, dy, dx) so every 4 consecutive
            // patches form a 2x2 window and every 4 consecutive windows form a 4x4 LLM token
            // in row-major `(r, c)` order with zero dynamic GPU gathers.
            for r in 0..(grid_h / 4) {
                for c in 0..(grid_w / 4) {
                    for wy in 0..2 {
                        for wx in 0..2 {
                            for dy in 0..2 {
                                for dx in 0..2 {
                                    emit_patch(r * 4 + wy * 2 + dy, c * 4 + wx * 2 + dx);
                                }
                            }
                        }
                    }
                }
            }
        } else {
            for r in 0..(grid_h / 2) {
                for c in 0..(grid_w / 2) {
                    for dy in 0..2 {
                        for dx in 0..2 {
                            emit_patch(r * 2 + dy, c * 2 + dx);
                        }
                    }
                }
            }
        }
    }

    pub(super) fn process(&self, images: &[RgbImage]) -> Result<ProcessedImages> {
        self.limits.check_batch(images.len(), 0)?;
        let mut plans = Vec::with_capacity(images.len());
        let mut geometry = Vec::with_capacity(images.len());
        let mut total_patches = 0usize;
        for image in images {
            let plan = self.plan(image.width, image.height)?;
            total_patches = total_patches
                .checked_add(plan.patches)
                .ok_or_else(|| Error::frontend(FrontendError::Input(Failure::new("patch count overflow"))))?;
            geometry.push(ImageGeometry {
                width: plan.thumb_pixel_size.0,
                height: plan.thumb_pixel_size.1,
                grid_thw: [1, plan.thumb_grid.0 as i64, plan.thumb_grid.1 as i64],
                patches: plan.patches,
                tokens: plan.tokens,
            });
            plans.push(plan);
        }
        self.limits.check_batch(images.len(), total_patches)?;

        let mut result = ProcessedImages {
            geometry,
            cu_seqlens: vec![0],
            ..Default::default()
        };
        result.reserve_outputs(
            total_patches,
            self.patch_features(),
            false,
            images.len(),
            images.len() + 1,
        )?;

        for (image, plan) in images.iter().zip(&plans) {
            let thumb_pixels =
                resize::pillow(image, plan.thumb_pixel_size.0, plan.thumb_pixel_size.1);
            self.append_view(
                &mut result,
                &thumb_pixels,
                plan.thumb_pixel_size.0,
                0,
                0,
                plan.thumb_grid.0,
                plan.thumb_grid.1,
                0,
            );
            if plan.num_slices() > 0 {
                let refine_w = plan.slice_pixel_size.0 * plan.cols;
                let refine_h = plan.slice_pixel_size.1 * plan.rows;
                let refine_pixels = resize::pillow(image, refine_w, refine_h);
                let mut view_id = 1usize;
                for sr in 0..plan.rows {
                    for sc in 0..plan.cols {
                        self.append_view(
                            &mut result,
                            &refine_pixels,
                            refine_w,
                            sc * plan.slice_pixel_size.0,
                            sr * plan.slice_pixel_size.1,
                            plan.slice_grid.0,
                            plan.slice_grid.1,
                            view_id,
                        );
                        view_id += 1;
                    }
                }
            }
            result
                .cu_seqlens
                .push(result.cu_seqlens.last().unwrap() + plan.patches as i32);
        }
        Ok(result)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::frontend::images::{ImageProcessor, ImageSettings};

    fn settings() -> SlicedCanvasImageSettings {
        SlicedCanvasImageSettings {
            patch_size: 14,
            spatial_merge_size: 4,
            scale_resolution: 448,
            max_slice_nums: 9,
            position_grid_size: 70,
            image_mean: [0.5, 0.5, 0.5],
            image_std: [0.5, 0.5, 0.5],
            placeholder_text: "<image>./</image>".into(),
            image_token: "<unk>".into(),
            image_start_token: "<image>".into(),
            image_end_token: "</image>".into(),
            slice_start_token: "<slice>".into(),
            slice_end_token: "</slice>".into(),
            image_id_start_token: "<image_id>".into(),
            image_id_end_token: "</image_id>".into(),
        }
    }

    #[test]
    fn validates_settings_and_computes_unsliced_and_sliced_plans() {
        let limits = ImageLimits {
            max_patches_per_image: 16_384,
            max_total_patches: 32_768,
            patches_per_feature: 16,
            ..ImageLimits::default()
        };
        let proc = ImageProcessor::load(ImageSettings::SlicedCanvas(settings()), limits).unwrap();

        // 448x448 -> unsliced 448x448 (32x32 = 1024 patches -> 64 tokens).
        let g_small = proc.geometry(448, 448).unwrap();
        assert_eq!(g_small.grid_thw, [1, 32, 32]);
        assert_eq!(g_small.patches, 1024);
        assert_eq!(g_small.tokens, 64);

        // 1344x896 -> sliced into 3x2 = 6 slices + 1 thumbnail = 7 views; grid_thw[0] stays 1 for single image.
        let plan_hd = proc.sliced_canvas().unwrap().plan(1344, 896).unwrap();
        assert_eq!((plan_hd.cols, plan_hd.rows), (3, 2));
        assert_eq!(plan_hd.num_views(), 7);
        assert_eq!(plan_hd.patches % 16, 0);
        assert_eq!(plan_hd.tokens * 16, plan_hd.patches);
        assert_eq!(proc.geometry(1344, 896).unwrap().grid_thw[0], 1);

        let img = RgbImage::new(896, 448, vec![128; 896 * 448 * 3]).unwrap();
        let processed = proc.process(&[img]).unwrap();
        assert_eq!(processed.position_ids.len(), processed.geometry[0].patches);
        assert_eq!(processed.pixel_values.len(), processed.geometry[0].patches * 588);

        let mut bad = settings();
        bad.slice_end_token = "<unk>".into();
        assert!(ImageProcessor::load(ImageSettings::SlicedCanvas(bad), limits).is_err());
    }
}
