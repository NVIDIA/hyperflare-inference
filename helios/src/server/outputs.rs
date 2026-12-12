/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Prepared bulk-output variants shared by diffusion scheduling and HTTP serving.

use crate::{
    Result,
    execution::{BufferReadback, Dtype, ExecutionManifest},
    model::{
        Modality,
        contract::{GraphOperation, OutputKind, PreparedContract},
    },
    scheduler::DiffusionCatalog,
};

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct PreviewOutput {
    pub graph_index: usize,
    pub buffer: String,
    pub width: u32,
    pub height: u32,
    pub batch: usize,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct OutputVariant {
    pub buffer: String,
    pub kind: OutputKind,
    pub rate_hz: u32,
    pub default_variant: bool,
    pub shape: Vec<usize>,
}

impl OutputVariant {
    pub fn modality(&self) -> Modality {
        match self.kind {
            OutputKind::ImageRgbU8 | OutputKind::ImageRgbaU8 => Modality::Image,
            OutputKind::VideoRgbU8 => Modality::Video,
            OutputKind::AudioPcmF32 => Modality::Audio,
            _ => unreachable!("nonterminal output variant"),
        }
    }

    pub fn dimensions(&self) -> Option<(u32, u32)> {
        match self.kind {
            OutputKind::ImageRgbU8 | OutputKind::ImageRgbaU8 => {
                Some((self.shape[2] as u32, self.shape[1] as u32))
            }
            OutputKind::VideoRgbU8 => Some((self.shape[3] as u32, self.shape[2] as u32)),
            _ => None,
        }
    }

    pub fn validate_terminal_readback(&self, readback: &BufferReadback) -> Result<()> {
        let expected_dtype = if self.kind == OutputKind::AudioPcmF32 {
            Dtype::Float32
        } else {
            Dtype::Uint8
        };
        if readback.dtype != expected_dtype
            || readback.shape != self.shape
            || readback.bytes.len()
                != self
                    .shape
                    .iter()
                    .try_fold(1usize, |n, &dimension| n.checked_mul(dimension))
                    .and_then(|elements| elements.checked_mul(expected_dtype.size()))
                    .ok_or("terminal output byte extent overflow")?
        {
            return Err("terminal output layout does not match its prepared binding".into());
        }
        Ok(())
    }
}

#[derive(Clone, Debug, Default)]
pub(crate) struct OutputCatalog {
    variants: Vec<OutputVariant>,
    previews: Vec<PreviewOutput>,
}

impl OutputCatalog {
    pub fn variant(&self, index: usize) -> Option<&OutputVariant> {
        self.variants.get(index)
    }

    pub fn preview(&self, graph_index: usize) -> Option<&PreviewOutput> {
        self.previews
            .iter()
            .find(|preview| preview.graph_index == graph_index)
    }

    pub fn default_index(&self, modality: Modality) -> Option<usize> {
        self.variants
            .iter()
            .position(|variant| variant.modality() == modality && variant.default_variant)
            .or_else(|| {
                self.variants
                    .iter()
                    .position(|variant| variant.modality() == modality)
            })
    }

    pub fn resolutions(&self, modality: Modality) -> Vec<String> {
        self.variants
            .iter()
            .filter(|variant| variant.modality() == modality)
            .filter_map(|variant| variant.dimensions())
            .map(|(width, height)| format!("{width}x{height}"))
            .collect()
    }

    pub fn default_resolution(&self, modality: Modality) -> Option<String> {
        let index = self.default_index(modality)?;
        let (width, height) = self.variant(index)?.dimensions()?;
        Some(format!("{width}x{height}"))
    }

    pub fn resolve_index(&self, modality: Modality, requested: Option<&str>) -> Result<usize> {
        let default = self.default_index(modality).ok_or_else(|| {
            crate::Error::admission(
                crate::AdmissionError::Feature,
                format!(
                    "{} generation is not supported by this model core",
                    modality.as_str()
                ),
            )
        })?;
        let Some(requested) = requested.filter(|size| !size.eq_ignore_ascii_case("auto")) else {
            return Ok(default);
        };
        if modality == Modality::Audio {
            return Err(crate::Error::admission(
                crate::AdmissionError::Invalid,
                "size is not configurable for audio generation; use 'auto'",
            ));
        }
        let (width, height) = requested
            .split_once(['x', 'X'])
            .and_then(|(width, height)| {
                Some((width.parse::<u32>().ok()?, height.parse::<u32>().ok()?))
            })
            .filter(|&(width, height)| width > 0 && height > 0)
            .ok_or_else(|| {
                crate::Error::admission(
                    crate::AdmissionError::Invalid,
                    format!("invalid size '{requested}'; expected WIDTHxHEIGHT or 'auto'"),
                )
            })?;
        self.variants
            .iter()
            .position(|variant| {
                variant.modality() == modality && variant.dimensions() == Some((width, height))
            })
            .ok_or_else(|| {
                let prepared = self.resolutions(modality).join(", ");
                crate::Error::admission(
                    crate::AdmissionError::Invalid,
                    format!(
                        "requested {} size {width}x{height} is not prepared; prepared sizes: {prepared}",
                        modality.as_str()
                    ),
                )
            })
    }

    /// Enumerate every terminal and preview output while retaining the scheduler's
    /// established graph and capacity checks. Audio uses sample and channel counts as
    /// scheduling geometry; its HTTP representation remains the canonical [B, C, S] shape.
    pub fn from_contract(
        manifest: &ExecutionManifest,
        contract: &PreparedContract,
    ) -> Result<(DiffusionCatalog, Self)> {
        let catalog = DiffusionCatalog::from_contract(manifest, contract)?;
        let mut output = Self::default();
        for graph in &catalog.decode_graphs {
            let name = &manifest.graphs[graph.graph_index].name;
            let buffer = &catalog.output_buffers[graph.profile as usize];
            let binding = contract
                .graph(name)?
                .outputs
                .iter()
                .find(|binding| binding.buffer == *buffer)
                .ok_or("missing terminal media binding")?;
            output.variants.push(OutputVariant {
                buffer: buffer.clone(),
                kind: binding.kind,
                rate_hz: binding.rate_hz,
                default_variant: binding.default_variant,
                shape: manifest.buffer(buffer)?.shape.clone(),
            });
        }
        for (graph_index, graph) in manifest.graphs.iter().enumerate() {
            let semantics = contract.graph(&graph.name)?;
            for binding in &semantics.outputs {
                if binding.kind != OutputKind::ImagePreviewRgbU8 {
                    continue;
                }
                if semantics.kind != GraphOperation::DiffusionDenoise
                    || output.preview(graph_index).is_some()
                {
                    return Err("only one preview is supported per diffusion_denoise graph".into());
                }
                if !graph
                    .output_bindings
                    .iter()
                    .any(|readback| readback.buffer_name == binding.buffer)
                {
                    return Err("preview output requires a matching graph output_bindings readback".into());
                }
                let buffer = manifest.buffer(&binding.buffer)?;
                output.previews.push(PreviewOutput {
                    graph_index,
                    buffer: binding.buffer.clone(),
                    width: buffer.shape[2] as u32,
                    height: buffer.shape[1] as u32,
                    batch: graph.batch_capacity,
                });
            }
        }
        Ok((catalog, output))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        model::contract::OutputBinding,
        server::diffusion_runtime::tests::{
            test_diffusion_manifest_and_config, test_media_manifest_and_config,
        },
    };

    #[test]
    fn terminal_video_and_audio_variants_drive_diffusion_catalogs() {
        for kind in [OutputKind::VideoRgbU8, OutputKind::AudioPcmF32] {
            let (manifest, config) = test_media_manifest_and_config(kind);
            crate::model::catalog::validate(&config, &manifest).unwrap();
            let shape = manifest.buffer("media").unwrap().shape.clone();
            let rate_hz = if kind == OutputKind::VideoRgbU8 {
                24
            } else {
                48000
            };
            let (catalog, outputs) = OutputCatalog::from_contract(&manifest, &config.contract)
                .expect("media-only core must construct a diffusion catalog");
            assert_eq!(catalog.resolutions.len(), 1);
            assert_eq!(outputs.variants[0].kind, kind);
            assert_eq!(outputs.variants[0].rate_hz, rate_hz);
            assert_eq!(outputs.variants[0].shape, shape);
        }
    }

    #[test]
    fn video_before_image_keeps_image_requests_on_the_image_decode_graph() {
        let (mut manifest, mut config) = test_diffusion_manifest_and_config(Vec::new());
        let video = manifest
            .buffers
            .iter_mut()
            .find(|b| b.name == "rgb_16x16")
            .unwrap();
        video.shape.insert(1, 1);
        video.strides.insert(1, video.strides[0]);
        let binding = &mut config.contract.graphs[4].outputs[0];
        binding.kind = OutputKind::VideoRgbU8;
        binding.rate_hz = 24;
        crate::model::catalog::validate(&config, &manifest).unwrap();
        let (catalog, outputs) = OutputCatalog::from_contract(&manifest, &config.contract).unwrap();
        assert_eq!(outputs.variant(0).unwrap().kind, OutputKind::ImageRgbU8);
        assert_eq!(
            catalog.decode_graph_for_resolution(0).unwrap().graph_index,
            5
        );
        let index = outputs
            .resolve_index(Modality::Video, Some("16x16"))
            .unwrap();
        assert_eq!(
            catalog
                .decode_graph_for_resolution(index)
                .unwrap()
                .graph_index,
            4
        );
        manifest
            .buffers
            .iter_mut()
            .find(|b| b.name == "rgb_16x16")
            .unwrap()
            .strides[2] += 1;
        assert!(crate::model::catalog::validate(&config, &manifest).is_err());
    }

    #[test]
    fn preview_outputs_are_enumerated_only_for_denoise_graphs() {
        let (mut manifest, mut config) = test_diffusion_manifest_and_config(Vec::new());
        manifest.buffers.push(crate::execution::BufferDescriptor {
            name: "preview".into(),
            address: 0,
            nbytes: 2 * 4 * 4 * 3,
            dtype: Dtype::Uint8,
            shape: vec![2, 4, 4, 3],
            strides: Vec::new(),
        });
        manifest.graphs[2]
            .output_bindings
            .push(crate::execution::OutputReadback {
                buffer_name: "preview".into(),
                rank_zero_only: true,
            });
        config.contract.graphs[2].outputs.push(OutputBinding {
            buffer: "preview".into(),
            kind: OutputKind::ImagePreviewRgbU8,
            rate_hz: 0,
            default_variant: false,
        });
        let (_, outputs) = OutputCatalog::from_contract(&manifest, &config.contract).unwrap();
        let preview = outputs.preview(2).unwrap();
        assert_eq!((preview.width, preview.height, preview.batch), (4, 4, 2));

        let mut missing_readback = manifest.clone();
        missing_readback.graphs[2].output_bindings.clear();
        assert!(OutputCatalog::from_contract(&missing_readback, &config.contract).is_err());

        config.contract.graphs[2].kind = GraphOperation::DiffusionDecode;
        assert!(OutputCatalog::from_contract(&manifest, &config.contract).is_err());
    }

    #[test]
    fn video_resolution_discovery_and_missing_size_error_list_prepared_sizes() {
        let (manifest, config) = test_media_manifest_and_config(OutputKind::VideoRgbU8);
        let (_, outputs) = OutputCatalog::from_contract(&manifest, &config.contract).unwrap();
        assert_eq!(outputs.resolutions(Modality::Video), vec!["16x16"]);
        assert_eq!(
            outputs.default_resolution(Modality::Video).as_deref(),
            Some("16x16")
        );
        let err = outputs
            .resolve_index(Modality::Video, Some("64x64"))
            .unwrap_err()
            .to_string();
        assert!(err.contains("16x16"), "expected prepared sizes in error: {err}");
    }
}
