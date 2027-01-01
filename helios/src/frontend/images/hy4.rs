/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Hy4-flash image preparation: smart_resize (factor 32, 4096..=4194304 px),
//! white-background alpha compositing, antialiased bicubic resize, [-1, 1]
//! normalization, 2x2 merge-block 16x16 patches (width 768), and 128x128
//! bilinear position-embedding taps matching PyTorch F.interpolate.

use std::borrow::Cow;

use super::{
    ImageGeometry, ImageLimits, ProcessedImages, RgbImage, check_image_patches,
    check_input_extent, resize,
};
use crate::{Error, Failure, FrontendError, Result};

const PATCH: usize = 16;
const MERGE: usize = 2;
const FACTOR: usize = PATCH * MERGE;
const MIN_PIXELS: usize = 4096;
const MAX_PIXELS: usize = 4_194_304;
const MAX_RATIO: usize = 200;
const POSITION_SIDE: usize = 128;
pub(super) const FEATURES: usize = 3 * PATCH * PATCH;

pub(super) fn geometry(limits: ImageLimits, width: usize, height: usize) -> Result<ImageGeometry> {
    check_input_extent(limits, width, height)?;
    if width.max(height) > width.min(height).saturating_mul(MAX_RATIO) {
        return Err(Error::frontend(FrontendError::Input(Failure::new(
            "image aspect ratio exceeds Hy4 maximum of 200",
        ))));
    }
    let mut h_bar = ((height as f64 / FACTOR as f64).round_ties_even() as usize) * FACTOR;
    let mut w_bar = ((width as f64 / FACTOR as f64).round_ties_even() as usize) * FACTOR;
    if h_bar.saturating_mul(w_bar) > MAX_PIXELS {
        let beta = ((height as f64) * (width as f64) / MAX_PIXELS as f64).sqrt();
        h_bar = ((height as f64 / beta / FACTOR as f64).floor() as usize * FACTOR).max(FACTOR);
        w_bar = ((width as f64 / beta / FACTOR as f64).floor() as usize * FACTOR).max(FACTOR);
    } else if h_bar.saturating_mul(w_bar) < MIN_PIXELS {
        let beta = (MIN_PIXELS as f64 / ((height as f64) * (width as f64))).sqrt();
        h_bar = ((height as f64 * beta / FACTOR as f64).ceil() as usize * FACTOR).max(FACTOR);
        w_bar = ((width as f64 * beta / FACTOR as f64).ceil() as usize * FACTOR).max(FACTOR);
    }
    let gh = h_bar / PATCH;
    let gw = w_bar / PATCH;
    let patches = gh.checked_mul(gw).ok_or("image patch count overflows")?;
    let tokens = patches / (MERGE * MERGE);
    check_image_patches(limits, patches)?;
    Ok(ImageGeometry {
        height: h_bar,
        width: w_bar,
        grid_thw: [1, gh as i64, gw as i64],
        patches,
        tokens,
    })
}

/// Composite retained alpha onto opaque white (matching Pillow alpha_composite) before resizing.
fn composited_white(image: &RgbImage) -> Result<Cow<'_, RgbImage>> {
    let Some(alpha) = image.alpha.as_deref() else {
        return Ok(Cow::Borrowed(image));
    };
    if alpha.len() != image.width * image.height {
        return Err("image alpha extent differs from its pixels".into());
    }
    let mut pixels = Vec::with_capacity(image.pixels.len());
    for (rgb, &a) in image.pixels.chunks_exact(3).zip(alpha) {
        for &c in rgb {
            pixels.push(resize::composite_sample(c, a));
        }
    }
    Ok(Cow::Owned(RgbImage::new(image.width, image.height, pixels)?))
}

pub(super) fn resized_rgb(
    limits: ImageLimits,
    image: &RgbImage,
) -> Result<(ImageGeometry, Vec<u8>)> {
    let geometry = geometry(limits, image.width(), image.height())?;
    let rgb = composited_white(image)?;
    Ok((geometry, resize::resize(&rgb, geometry.width, geometry.height)))
}

/// Matches PyTorch `F.interpolate(..., scale_factor=(extent + 0.1) / 128, mode="bilinear", align_corners=False)`.
fn interpolation_axis(index: usize, extent: usize) -> ([i64; 2], [f32; 2]) {
    if extent == POSITION_SIDE {
        return ([index as i64, index as i64], [1.0, 0.0]);
    }
    let scale = POSITION_SIDE as f64 / (extent as f64 + 0.1);
    let source = (scale * (index as f64 + 0.5) - 0.5).clamp(0.0, (POSITION_SIDE - 1) as f64);
    let lo = (source.floor() as usize).min(POSITION_SIDE - 1);
    let hi = (lo + 1).min(POSITION_SIDE - 1);
    let frac = if lo < POSITION_SIDE - 1 {
        (source - lo as f64) as f32
    } else {
        0.0
    };
    ([lo as i64, hi as i64], [1.0 - frac, frac])
}

pub(super) fn process(limits: ImageLimits, images: &[RgbImage]) -> Result<ProcessedImages> {
    limits.check_batch(images.len(), 0)?;
    let geometries: Vec<_> = images
        .iter()
        .map(|image| geometry(limits, image.width(), image.height()))
        .collect::<Result<_>>()?;
    let total_patches = geometries
        .iter()
        .try_fold(0usize, |sum, g| sum.checked_add(g.patches))
        .ok_or("image patch count overflows")?;
    limits.check_batch(images.len(), total_patches)?;

    let mut result = ProcessedImages {
        geometry: geometries,
        cu_seqlens: vec![0],
        ..Default::default()
    };
    result.reserve_outputs(total_patches, FEATURES, true, images.len(), images.len() + 1)?;

    let lut: [f32; 256] = std::array::from_fn(|v| (v as f32 - 127.5) / 127.5);
    for (image, &geometry) in images.iter().zip(&result.geometry) {
        let rgb = composited_white(image)?;
        let pixels = resize::resize(&rgb, geometry.width, geometry.height);
        let gh = geometry.height / PATCH;
        let gw = geometry.width / PATCH;
        // 2x2 merge-block order so perceive Conv2d(k=2, s=2) is a static Linear(4608, 4608).
        for by in 0..gh / MERGE {
            for bx in 0..gw / MERGE {
                for dy in 0..MERGE {
                    for dx in 0..MERGE {
                        let y = by * MERGE + dy;
                        let x = bx * MERGE + dx;
                        result.position_ids.push([y as i64, x as i64]);
                        let (yi, yw) = interpolation_axis(y, gh);
                        let (xi, xw) = interpolation_axis(x, gw);
                        result.interpolation_indices.push([
                            yi[0] * POSITION_SIDE as i64 + xi[0],
                            yi[0] * POSITION_SIDE as i64 + xi[1],
                            yi[1] * POSITION_SIDE as i64 + xi[0],
                            yi[1] * POSITION_SIDE as i64 + xi[1],
                        ]);
                        result.interpolation_weights.push([
                            yw[0] * xw[0],
                            yw[0] * xw[1],
                            yw[1] * xw[0],
                            yw[1] * xw[1],
                        ]);
                        for c in 0..3 {
                            for py in 0..PATCH {
                                let row = (y * PATCH + py) * geometry.width;
                                for px in 0..PATCH {
                                    let value = pixels[(row + x * PATCH + px) * 3 + c];
                                    result.pixel_values.push(lut[value as usize]);
                                }
                            }
                        }
                    }
                }
            }
        }
        result.cu_seqlens.push(result.position_ids.len() as i32);
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn smart_resize_matches_hf_bounds() {
        let limits = ImageLimits {
            max_patches_per_image: 16384,
            max_total_patches: 16384,
            patches_per_feature: 4,
            ..ImageLimits::default()
        };
        let g = geometry(limits, 1920, 1080).unwrap();
        assert_eq!((g.height, g.width), (1088, 1920));
        assert_eq!(g.grid_thw, [1, 68, 120]);
        assert_eq!(g.patches, 8160);
        assert_eq!(g.tokens, 2040);

        let big = geometry(limits, 4096, 4096).unwrap();
        assert_eq!((big.height, big.width), (2048, 2048));
        assert_eq!(big.patches, 16384);
        assert_eq!(big.tokens, 4096);

        let tiny = geometry(limits, 16, 16).unwrap();
        assert_eq!((tiny.height, tiny.width), (64, 64));
        assert_eq!(tiny.patches, 16);
        assert_eq!(tiny.tokens, 4);

        assert!(geometry(limits, 2010, 10).is_err());
    }

    #[test]
    fn interpolation_identity_at_128() {
        for i in [0usize, 1, 63, 127] {
            let (idx, w) = interpolation_axis(i, 128);
            assert_eq!(idx, [i as i64, i as i64]);
            assert_eq!(w, [1.0, 0.0]);
        }
        let (idx, w) = interpolation_axis(0, 4);
        assert_eq!(idx, [15, 16]);
        let coord = idx[0] as f32 * w[0] + idx[1] as f32 * w[1];
        assert!((coord - 15.1097565).abs() < 1e-5);
    }
}
