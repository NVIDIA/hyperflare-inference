/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Token-budgeted Lanczos-3 resizing with standard temporal merge-block patch packing.

use super::*;

const PATCH: usize = 14;

#[derive(Clone)]
pub(super) struct Processor {
    pub(super) inner: patch_merge::Processor,
    max_image_tokens: usize,
}

impl Processor {
    pub(super) fn load(
        settings: LanczosPatchMergeImageSettings,
        limits: ImageLimits,
    ) -> Result<Self> {
        let max_pixels = settings
            .max_image_tokens
            .checked_mul((PATCH * MERGE).pow(2))
            .filter(|_| settings.max_image_tokens > 0)
            .ok_or("invalid Lanczos patch-merge token budget")?;
        if settings
            .image_mean
            .iter()
            .zip(settings.image_std)
            .any(|(&mean, std)| {
                let m = mean * 255.0f32;
                let s = std * 255.0f32;
                !m.is_finite()
                    || !s.is_finite()
                    || s <= 0.0
                    || !((0.0f32 - m) / s).is_finite()
                    || !((255.0f32 - m) / s).is_finite()
            })
        {
            return Err("invalid Lanczos patch-merge normalization".into());
        }
        let mut inner = patch_merge::Processor::load(
            PatchMergeImageSettings {
                patch_size: PATCH,
                min_pixels: (PATCH * MERGE).pow(2),
                max_pixels,
                image_mean: settings.image_mean,
                image_std: settings.image_std,
                image_token: settings.image_token,
                start_token: settings.start_token,
                end_token: settings.end_token,
            },
            limits,
        )?;
        inner.patches.resize = resize::lanczos;
        Ok(Self {
            inner,
            max_image_tokens: settings.max_image_tokens,
        })
    }

    pub(super) fn max_feature_tokens(&self) -> usize {
        self.max_image_tokens
            .min(self.inner.patches.limits.max_patches_per_image / (MERGE * MERGE))
    }

    pub(super) fn geometry(&self, width: usize, height: usize) -> Result<ImageGeometry> {
        check_input_extent(self.inner.patches.limits, width, height)?;
        let factor = (PATCH * MERGE) as f64;
        let max_tokens = self.max_image_tokens as f64;
        let max_tokens_u64 = self.max_image_tokens as u64;
        let (h, w) = (height as f64, width as f64);
        let mut ideal_h = h / factor;
        let mut ideal_w = w / factor;
        let ratio = ideal_w / ideal_h;
        if ideal_h * ideal_w > max_tokens {
            ideal_h = (max_tokens / ratio).sqrt();
            ideal_w = ideal_h * ratio;
        }
        let product = [
            (ideal_h.floor(), ideal_w.floor()),
            (ideal_h.floor(), ideal_w.ceil()),
            (ideal_h.ceil(), ideal_w.floor()),
            (ideal_h.ceil(), ideal_w.ceil()),
        ]
        .map(|(gh, gw)| (gh as u64, gw as u64));
        let aspect = h / w;
        let distance = |(gh, gw): (u64, u64)| (gh as f64 / gw as f64 - aspect).abs();
        let mut best: Option<(u64, u64)> = None;
        for candidate in cpython_set_order(product).into_iter().filter(|(gh, gw)| {
            *gh >= 1
                && *gw >= 1
                && gh
                    .checked_mul(*gw)
                    .is_some_and(|tokens| tokens <= max_tokens_u64)
        }) {
            // Python's `min` keeps the first of equal keys in set iteration order.
            if best.is_none_or(|b| distance(candidate) < distance(b)) {
                best = Some(candidate);
            }
        }
        let (grid_h, grid_w) = best.unwrap_or((
            (ideal_h.round_ties_even() as u64).max(1),
            (ideal_w.round_ties_even() as u64).max(1),
        ));
        let tokens = grid_h
            .checked_mul(grid_w)
            .and_then(|t| usize::try_from(t).ok())
            .filter(|t| *t >= 1 && *t <= self.max_image_tokens)
            .ok_or_else(|| {
                Error::frontend(FrontendError::Input(Failure::new(format!(
                    "image exceeds max_image_tokens ({})",
                    self.max_image_tokens
                ))))
            })?;
        let (rows, cols, patches, out_height, out_width) = usize::try_from(grid_h)
            .ok()
            .and_then(|gh| gh.checked_mul(MERGE))
            .zip(
                usize::try_from(grid_w)
                    .ok()
                    .and_then(|gw| gw.checked_mul(MERGE)),
            )
            .and_then(|(rows, cols)| {
                let patches = rows.checked_mul(cols)?;
                let out_height = rows.checked_mul(PATCH)?;
                let out_width = cols.checked_mul(PATCH)?;
                Some((rows, cols, patches, out_height, out_width))
            })
            .ok_or_else(|| {
                Error::frontend(FrontendError::Input(Failure::new(
                    "image geometry overflow",
                )))
            })?;
        check_image_patches(self.inner.patches.limits, patches)?;
        Ok(ImageGeometry {
            height: out_height,
            width: out_width,
            grid_thw: [1, rows as i64, cols as i64],
            patches,
            tokens,
        })
    }

    pub(super) fn resized_rgb(&self, image: &RgbImage) -> Result<(ImageGeometry, Vec<u8>)> {
        let geometry = self.geometry(image.width, image.height)?;
        let pixels = resize::lanczos(image, geometry.width, geometry.height);
        Ok((geometry, pixels))
    }

    pub(super) fn process(&self, images: &[RgbImage]) -> Result<ProcessedImages> {
        self.inner.patches.limits.check_batch(images.len(), 0)?;
        let geometry = images
            .iter()
            .map(|i| self.geometry(i.width, i.height))
            .collect::<Result<_>>()?;
        self.inner.patches.pack(images, geometry)
    }
}

/// Iteration order of CPython 3.12's `set` built from these four `(int, int)` tuples: the
/// reference's `min(list(set(itertools.product(...))))` resolves equal aspect distances by
/// it, so the same grid needs the same order. Tuple hashing is CPython's xxHash-derived
/// `tuplehash`; the small table has eight slots probed by `i * 5 + 1 + (perturb >>= 5)`.
fn cpython_set_order(items: [(u64, u64); 4]) -> Vec<(u64, u64)> {
    const PRIME_1: u64 = 11_400_714_785_074_694_791;
    const PRIME_2: u64 = 14_029_467_366_897_019_727;
    const PRIME_5: u64 = 2_870_177_450_012_600_261;
    const MASK: u64 = 7;
    fn hash(item: (u64, u64)) -> u64 {
        let mut acc = PRIME_5;
        for lane in [item.0, item.1] {
            acc = acc
                .wrapping_add(lane.wrapping_mul(PRIME_2))
                .rotate_left(31)
                .wrapping_mul(PRIME_1);
        }
        acc = acc.wrapping_add(2 ^ (PRIME_5 ^ 3_527_539));
        if acc == u64::MAX { 1_546_275_796 } else { acc }
    }
    let mut table: [Option<(u64, u64)>; 8] = [None; 8];
    for item in items {
        let hash = hash(item);
        let mut perturb = hash;
        let mut slot = (hash & MASK) as usize;
        loop {
            match table[slot] {
                None => {
                    table[slot] = Some(item);
                    break;
                }
                Some(present) if present == item => break,
                Some(_) => {
                    perturb >>= 5;
                    slot = ((slot as u64 * 5 + 1 + perturb) & MASK) as usize;
                }
            }
        }
    }
    table.into_iter().flatten().collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use sha2::{Digest, Sha256};

    fn settings() -> LanczosPatchMergeImageSettings {
        LanczosPatchMergeImageSettings {
            max_image_tokens: 4096,
            image_mean: [0.5; 3],
            image_std: [0.5; 3],
            image_token: "image".into(),
            start_token: "start".into(),
            end_token: "end".into(),
        }
    }

    fn reference() -> serde_json::Value {
        serde_json::from_str(include_str!(
            "../../../../tests/frontend/lanczos_images.json"
        ))
        .unwrap()
    }

    #[test]
    fn geometry_matches_reference_including_ties_and_token_budgets() {
        for value in reference()["geometry"].as_array().unwrap() {
            let dims: Vec<usize> = value
                .as_array()
                .unwrap()
                .iter()
                .map(|n| n.as_u64().unwrap() as usize)
                .collect();
            let [w, h, cap, out_w, out_h] = dims.as_slice() else {
                unreachable!()
            };
            let p = Processor::load(
                LanczosPatchMergeImageSettings {
                    max_image_tokens: *cap,
                    ..settings()
                },
                ImageLimits::default(),
            )
            .unwrap();
            let actual = p.geometry(*w, *h);
            if (out_w / 28) * (out_h / 28) > *cap {
                assert!(actual.is_err(), "over-budget fallback {dims:?}");
            } else {
                let actual = actual.unwrap();
                assert_eq!((actual.width, actual.height), (*out_w, *out_h), "{dims:?}");
                assert_eq!(actual.tokens, (out_w / 28) * (out_h / 28));
            }
        }
    }

    #[test]
    fn both_filters_match_independent_torchvision_rgb_bytes() {
        for case in reference()["resizes"].as_array().unwrap() {
            let dims: Vec<usize> = case["shape"]
                .as_array()
                .unwrap()
                .iter()
                .map(|n| n.as_u64().unwrap() as usize)
                .collect();
            let [w, h, out_w, out_h] = dims.as_slice() else {
                unreachable!()
            };
            let pixels = (0..w * h * 3)
                .map(|i| ((i * 37 + 11) % 256) as u8)
                .collect();
            let image = RgbImage::new(*w, *h, pixels).unwrap();
            for (name, pixels) in [
                ("bicubic", resize::resize(&image, *out_w, *out_h)),
                ("lanczos", resize::lanczos(&image, *out_w, *out_h)),
            ] {
                assert_eq!(
                    format!("{:x}", Sha256::digest(pixels)),
                    case[name].as_str().unwrap(),
                    "{name} {dims:?}"
                );
            }
        }
    }

    #[test]
    fn packing_uses_existing_bracketed_tensors_and_separates_cache_identity() {
        let settings = settings();
        let image =
            RgbImage::new(32, 24, (0..32 * 24 * 3).map(|i| (i % 251) as u8).collect()).unwrap();
        let canonical = ImageProcessor::load(
            ImageSettings::LanczosPatchMerge(settings.clone()),
            ImageLimits::default(),
        )
        .unwrap();
        let legacy = ImageProcessor::load(
            ImageSettings::PatchMerge(PatchMergeImageSettings {
                patch_size: 14,
                min_pixels: 784,
                max_pixels: 4096 * 784,
                image_mean: settings.image_mean,
                image_std: settings.image_std,
                image_token: settings.image_token,
                start_token: settings.start_token,
                end_token: settings.end_token,
            }),
            ImageLimits::default(),
        )
        .unwrap();
        assert_ne!(
            canonical.semantic_identity(&image),
            legacy.semantic_identity(&image)
        );
        let actual = canonical.process(&[image.clone()]).unwrap();
        assert_eq!(actual.pixel_values.len(), actual.geometry[0].patches * 1176);
        assert_eq!(actual.cu_seqlens, [0, actual.geometry[0].patches as i32]);
        assert_eq!(actual.position_ids.len(), actual.geometry[0].patches);
        assert!(actual.interpolation_indices.is_empty());
        for patch in actual.pixel_values.chunks_exact(1176) {
            for channel in patch.chunks_exact(392) {
                assert_eq!(&channel[..196], &channel[196..]);
            }
        }
        let encoded = actual.encode().unwrap();
        let decoded = ProcessedImages::decode(&encoded).unwrap();
        assert_eq!(decoded.pixel_values, actual.pixel_values);
        assert_eq!(decoded.geometry, actual.geometry);
    }

    #[test]
    fn rejects_invalid_normalization_budgets_and_prepared_extents() {
        for change in [
            |s: &mut LanczosPatchMergeImageSettings| s.max_image_tokens = 0,
            |s: &mut LanczosPatchMergeImageSettings| s.max_image_tokens = usize::MAX,
            |s: &mut LanczosPatchMergeImageSettings| s.image_mean[0] = f32::INFINITY,
            |s: &mut LanczosPatchMergeImageSettings| s.image_mean[0] = 1e38,
            |s: &mut LanczosPatchMergeImageSettings| s.image_std[0] = 0.0,
            |s: &mut LanczosPatchMergeImageSettings| s.image_std[0] = -1.0,
            |s: &mut LanczosPatchMergeImageSettings| s.image_std[0] = f32::NAN,
            |s: &mut LanczosPatchMergeImageSettings| s.start_token = s.end_token.clone(),
        ] {
            let mut s = settings();
            change(&mut s);
            assert!(Processor::load(s, ImageLimits::default()).is_err());
        }
        let p = Processor::load(
            settings(),
            ImageLimits {
                max_patches_per_image: 1024,
                ..ImageLimits::default()
            },
        )
        .unwrap();
        assert!(p.geometry(1792, 1792).is_err());
        assert!(p.geometry(0, 10).is_err());
    }
}
