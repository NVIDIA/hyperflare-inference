/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Shared validation and selection for every prepared model's graph catalog.

use crate::{
    Result,
    execution::{ExecutionManifest, GraphKind, SamplingMode},
    model::ModelConfig,
    scheduler::speculation,
};

pub fn validate(config: &ModelConfig, manifest: &ExecutionManifest) -> Result<()> {
    let has_text = config.contract.has_text();
    let has_diffusion = config.contract.has_diffusion();
    let has_encode = config.contract.has_encode();
    let wrap = |error: crate::Error| match error {
        crate::Error::Execution(crate::ExecutionError::Manifest(_)) => error,
        _ => crate::ExecutionError::Manifest(crate::Failure::caused_by(error.to_string(), error))
            .into(),
    };
    if has_encode {
        if has_text || has_diffusion {
            return Err(wrap(
                "stateless encode graphs cannot be mixed with text or diffusion graphs".into(),
            ));
        }
        validate_encode_inner(config, manifest).map_err(wrap)?;
        return Ok(());
    }
    if has_text || !has_diffusion {
        validate_inner(config, manifest).map_err(wrap)?;
    }
    if has_diffusion {
        validate_diffusion_inner(config, manifest, has_text).map_err(wrap)?;
    }
    Ok(())
}

fn validate_encode_inner(config: &ModelConfig, manifest: &ExecutionManifest) -> Result<()> {
    manifest.validate()?;
    if config.max_top_logprobs != 0
        || config.logprob_token_id_capacity != 0
        || manifest.max_top_logprobs()? != 0
        || manifest.logprob_token_id_capacity() != 0
    {
        return Err("stateless encode cores do not support generation logprobs".into());
    }
    config.contract.validate(manifest)?;
    validate_context_variants(manifest)?;
    validate_context_variant_plans(config, manifest)?;
    if config.model_id.is_empty()
        || config.limits.max_active == 0
        || config.limits.max_active > manifest.max_active
        || config.limits.request_slots != manifest.request_capacity()
        || config.limits.max_sequence_tokens == 0
        || config.limits.max_sequence_tokens > config.prepared_sequence_tokens
        || config.limits.prefill_chunk_size != 0
        || config.limits.pages != 0
        || config.limits.snapshots != 0
        || config.contract.cache.page_tokens != 0
        || config.contract.vocabulary != 0
        || config.completion_token_capacity != manifest.completion_token_capacity
        || config.eos_token_ids.len() > 8
        || !config.speculative_widths.is_empty()
        || config.speculative_fixed_width.is_some()
    {
        return Err("invalid prepared encode model configuration".into());
    }
    if manifest.graphs.is_empty()
        || manifest.graphs.iter().any(|graph| graph.kind != GraphKind::Encode)
    {
        return Err("stateless encode core must declare only encode graphs".into());
    }
    let mut seen_buckets = std::collections::HashSet::new();
    for graph in &manifest.graphs {
        let key = (
            graph.batch_capacity,
            graph.token_capacity,
            graph.packed_tokens(),
        );
        if !seen_buckets.insert(key) {
            return Err(format!(
                "duplicate encode bucket (B={}, T={}, P={})",
                key.0, key.1, key.2
            )
            .into());
        }
    }
    let capabilities = crate::model::CoreCapabilities::from_contract(&config.contract, manifest)?;
    if capabilities.embedding_dim.is_none() && capabilities.score_dim.is_none() {
        return Err("prepared encode model declares no embedding or score output ports".into());
    }
    Ok(())
}

pub fn validate_diffusion(config: &ModelConfig, manifest: &ExecutionManifest) -> Result<()> {
    validate_diffusion_inner(config, manifest, config.contract.has_text()).map_err(|error| {
        match error {
            crate::Error::Execution(crate::ExecutionError::Manifest(_)) => error,
            _ => crate::ExecutionError::Manifest(crate::Failure::caused_by(
                error.to_string(),
                error,
            ))
            .into(),
        }
    })
}

fn validate_diffusion_inner(
    config: &ModelConfig,
    manifest: &ExecutionManifest,
    has_text: bool,
) -> Result<()> {
    use std::collections::HashSet;

    manifest.validate()?;
    if !has_text
        && (config.max_top_logprobs != 0
            || config.logprob_token_id_capacity != 0
            || manifest.max_top_logprobs()? != 0
            || manifest.logprob_token_id_capacity() != 0)
    {
        return Err("diffusion cores do not support generation logprobs".into());
    }
    config.contract.validate(manifest)?;
    validate_context_variants(manifest)?;
    validate_context_variant_plans(config, manifest)?;
    let bounds = config
        .contract
        .iteration_bounds
        .as_ref()
        .ok_or("diffusion validation requires iteration_bounds")?;
    bounds.validate()?;
    if config.model_id.is_empty()
        || config.limits.max_active == 0
        || config.limits.max_active > manifest.max_active
        || config.limits.request_slots != manifest.request_capacity()
        || config.limits.max_sequence_tokens == 0
        || config.limits.max_sequence_tokens > config.prepared_sequence_tokens
        || config.completion_token_capacity != manifest.completion_token_capacity
        || config.eos_token_ids.len() > 8
        || (!has_text
            && (config.contract.cache.page_tokens != 0
                || config.limits.pages != 0
                || config.limits.snapshots != 0
                || !config.speculative_widths.is_empty()
                || config.speculative_fixed_width.is_some()))
    {
        return Err("invalid prepared diffusion model configuration".into());
    }
    if !has_text
        && manifest
            .graphs
            .iter()
            .any(|graph| !graph.kind.is_diffusion() && graph.kind != GraphKind::Vision)
    {
        return Err("diffusion-only model cannot include non-diffusion graphs".into());
    }
    if !has_text {
        for graph in &manifest.graphs {
            if graph.kind == GraphKind::Vision {
                select_shape_with_drafts(
                    config,
                    manifest,
                    graph.kind,
                    graph.batch_capacity,
                    graph.token_capacity,
                    graph.prefill_capacity,
                    graph.packed_token_capacity,
                    graph.draft_tokens,
                    graph.sampling_mode,
                )?;
            }
        }
        for &tokens in &config.contract.vision.patch_capacities {
            select(
                config,
                manifest,
                GraphKind::Vision,
                1,
                tokens,
                0,
                SamplingMode::General,
            )?;
        }
    }
    if !manifest
        .graphs
        .iter()
        .any(|graph| graph.kind == GraphKind::DiffusionEncode)
    {
        return Err("prepared diffusion model lacks a diffusion_encode graph".into());
    }
    if !manifest
        .graphs
        .iter()
        .any(|graph| graph.kind == GraphKind::DiffusionDenoise)
    {
        return Err("prepared diffusion model lacks a diffusion_denoise graph".into());
    }
    if !manifest
        .graphs
        .iter()
        .any(|graph| graph.kind == GraphKind::DiffusionDecode)
    {
        return Err("prepared diffusion model lacks a diffusion_decode graph".into());
    }

    let mut decode_patch_tokens = HashSet::new();
    let mut denoise_patch_tokens = HashSet::new();
    let mut seen_image_variants = HashSet::new();
    for graph in &manifest.graphs {
        if !graph.kind.is_diffusion() {
            continue;
        }
        if !(1..=config.limits.request_slots).contains(&graph.batch_capacity)
            || graph.token_capacity == 0
        {
            return Err("invalid diffusion graph batch or token capacity".into());
        }
        let semantics = config.contract.graph(&graph.name)?;
        match graph.kind {
            GraphKind::DiffusionDenoise => {
                denoise_patch_tokens.insert(graph.token_capacity);
            }
            GraphKind::DiffusionDecode => {
                decode_patch_tokens.insert(graph.token_capacity);
                for output in &semantics.outputs {
                    if output.kind.uses_frame_telemetry() {
                        continue;
                    }
                    let buffer = manifest.buffer(&output.buffer)?;
                    output.kind.validate_buffer_layout(
                        graph.batch_capacity,
                        buffer.dtype,
                        &buffer.shape,
                        buffer.nbytes,
                        output.rate_hz,
                    )?;
                    if output.kind.is_image_output() {
                        let (width, height) = output
                            .kind
                            .image_dimensions(&buffer.shape)
                            .ok_or("invalid image output buffer shape")?;
                        if !seen_image_variants.insert((graph.batch_capacity, width, height)) {
                            return Err(format!(
                                "duplicate diffusion_decode image resolution {width}x{height} at batch_capacity {}",
                                graph.batch_capacity
                            )
                            .into());
                        }
                    }
                }
            }
            GraphKind::DiffusionEncode => {}
            _ => unreachable!(),
        }
    }

    for &patch_tokens in &decode_patch_tokens {
        if !denoise_patch_tokens.contains(&patch_tokens) {
            return Err(format!(
                "diffusion_decode token_capacity {patch_tokens} lacks a matching diffusion_denoise graph"
            )
            .into());
        }
    }
    for &patch_tokens in &denoise_patch_tokens {
        if !decode_patch_tokens.contains(&patch_tokens) {
            return Err(format!(
                "diffusion_denoise token_capacity {patch_tokens} matches no diffusion_decode graph"
            )
            .into());
        }
    }

    let capabilities = crate::model::CoreCapabilities::from_contract(&config.contract, manifest)?;
    capabilities.validate_unique_video_variants(manifest)?;
    if capabilities.image_outputs.is_empty() && capabilities.video_outputs.is_empty() {
        return Err("prepared diffusion model declares no image or video output ports".into());
    }
    Ok(())
}

fn validate_inner(config: &ModelConfig, manifest: &ExecutionManifest) -> Result<()> {
    manifest.validate()?;
    if config.max_top_logprobs != manifest.max_top_logprobs()?
        || config.logprob_token_id_capacity != manifest.logprob_token_id_capacity()
    {
        return Err("model logprob capacity differs from its declared output buffers".into());
    }
    config.contract.validate(manifest)?;
    validate_context_variants(manifest)?;
    validate_context_variant_plans(config, manifest)?;
    config.sampling_ranges.validate(&config.sampling_defaults)?;
    if config
        .sampling_ranges
        .top_k
        .is_some_and(|range| range.max > config.contract.vocabulary as i32)
    {
        return Err("sampling top_k range exceeds the prepared vocabulary".into());
    }
    config.limits.validate_prefill()?;
    let page_tokens = crate::model::scheduler_capabilities(config).page_tokens;
    if config.model_id.is_empty()
        || config.limits.max_active == 0
        || config.limits.max_active > manifest.max_active
        || config.limits.request_slots != manifest.request_capacity()
        || config.limits.max_sequence_tokens == 0
        || config.limits.max_sequence_tokens > config.prepared_sequence_tokens
        || !config
            .prepared_sequence_tokens
            .is_multiple_of(page_tokens.max(1))
        || page_tokens == 0
        || !config
            .limits
            .max_sequence_tokens
            .is_multiple_of(page_tokens)
        || config.limits.pages == 0
        || config.limits.pages > i32::MAX as u32
        || config.limits.snapshots > i32::MAX as u32 - (config.limits.request_capacity() + 1) as u32
        || config.max_new_tokens == 0
        || config.max_new_tokens > i32::MAX as u32
        || config.sampling_defaults.top_k > config.contract.vocabulary as i32
        || config.eos_token_ids.len() > 8
        || config
            .eos_token_ids
            .iter()
            .any(|id| *id as usize >= config.contract.vocabulary)
    {
        return Err("invalid prepared model configuration".into());
    }
    speculation::validate_widths(&config.speculative_widths)?;
    if config.completion_token_capacity != manifest.completion_token_capacity
        || config.speculative_widths.iter().any(|&width| width > manifest.completion_token_capacity) {
        return Err("model widths exceed the declared completion capacity".into());
    }
    if !config.speculative_widths.is_empty() && config.speculative_token_capacity == 0 {
        return Err("speculative token capacity must be positive".into());
    }
    if config
        .speculative_fixed_width
        .is_some_and(|w| !config.speculative_widths.contains(&w))
    {
        return Err(
            "speculative_fixed_width must belong to the prepared speculative_widths".into(),
        );
    }
    for graph in &manifest.graphs {
        if graph.kind.is_diffusion() {
            continue;
        }
        select_shape_with_drafts(
            config,
            manifest,
            graph.kind,
            graph.batch_capacity,
            graph.token_capacity,
            graph.prefill_capacity,
            graph.packed_token_capacity,
            graph.draft_tokens,
            graph.sampling_mode,
        )?;
    }
    let lifecycle_batches: std::collections::BTreeSet<usize> = manifest
        .graphs
        .iter()
        .filter(|graph| {
            matches!(
                graph.kind,
                GraphKind::Init | GraphKind::Restore | GraphKind::Snapshot | GraphKind::Resume
            ) && graph.token_capacity == 1
                && graph.prefill_capacity == 0
                && graph.sampling_mode == SamplingMode::General
        })
        .map(|graph| graph.batch_capacity)
        .collect();
    if lifecycle_batches.is_empty() {
        return Err("prepared model lacks lifecycle graphs".into());
    }
    let generation_batches: std::collections::BTreeSet<usize> = manifest
        .graphs
        .iter()
        .filter(|graph| {
            if config.speculative_widths.is_empty() {
                graph.kind == GraphKind::Decode
                    && graph.token_capacity == 1
                    && graph.prefill_capacity == 0
                    && graph.sampling_mode == SamplingMode::General
            } else {
                graph.kind == GraphKind::Speculative
            }
        })
        .map(|graph| graph.batch_capacity)
        .collect();
    if generation_batches.is_empty() {
        let missing = if config.speculative_widths.is_empty() {
            "Decode"
        } else {
            "speculative"
        };
        return Err(format!("prepared model lacks {missing} graph").into());
    }
    let required_batches: std::collections::BTreeSet<usize> =
        lifecycle_batches.union(&generation_batches).copied().collect();
    for &batch in &required_batches {
        for kind in [
            GraphKind::Init,
            GraphKind::Restore,
            GraphKind::Snapshot,
            GraphKind::Resume,
        ] {
            select(config, manifest, kind, batch, 1, 0, SamplingMode::General)?;
        }
        if config.speculative_widths.is_empty() {
            select(
                config,
                manifest,
                GraphKind::Decode,
                batch,
                1,
                0,
                SamplingMode::General,
            )?;
        }
    }
    select(
        config,
        manifest,
        GraphKind::Prefill,
        1,
        config.limits.prefill_chunk_size,
        0,
        SamplingMode::General,
    )?;
    for &tokens in &config.contract.vision.patch_capacities {
        select(
            config,
            manifest,
            GraphKind::Vision,
            1,
            tokens,
            0,
            SamplingMode::General,
        )?;
    }
    if config.contract.audio_input.enabled() {
        select(
            config,
            manifest,
            GraphKind::AudioEncode,
            1,
            1,
            0,
            SamplingMode::General,
        )?;
    }
    if !config.speculative_widths.is_empty() {
        let has_wider_width = config.speculative_widths.iter().any(|&width| width > 1);
        for &batch in &required_batches {
            if !manifest.graphs.iter().any(|graph| {
                graph.kind == GraphKind::Speculative
                    && graph.batch_capacity == batch
                    && graph.token_capacity == 1
            }) {
                return Err(format!(
                    "prepared model lacks width-one speculative graph for batch {batch}"
                )
                .into());
            }
            if has_wider_width
                && batch * 2 <= config.speculative_token_capacity
                && !manifest.graphs.iter().any(|graph| {
                    graph.kind == GraphKind::Speculative
                        && graph.batch_capacity == batch
                        && graph.token_capacity > 1
                })
            {
                return Err(
                    format!("prepared model lacks speculative graph for batch {batch}").into(),
                );
            }
        }
    }
    Ok(())
}

/// Long-context variant marker: a single-request `Prefill` or `TerminalPrefill` graph named
/// `<base>-split-ctx<tokens>` is a long-context variant of the graph named `<base>`: same kind,
/// shape, uploads, output readbacks, and grammar-delivery setting, with a different kernel plan
/// (such as a row-split indexer). Ordinary shape selection never returns it;
/// [`ContextVariantIndex::select`] swaps it in for a single-lane chunk that starts at `tokens` or
/// later (see `helios/manifest.md`).
pub const CONTEXT_VARIANT_MARK: &str = "-split-ctx";

/// `(base name, minimum start position)` of a canonical context variant graph name, else `None`.
pub fn context_variant(name: &str) -> Option<(&str, u64)> {
    let (base, tail) = name.rsplit_once(CONTEXT_VARIANT_MARK)?;
    if base.is_empty()
        || tail.is_empty()
        || tail.starts_with('0')
        || !tail.bytes().all(|b| b.is_ascii_digit())
    {
        return None;
    }
    // Non-empty ASCII digits without a leading `'0'` always parse to a positive `u64`.
    tail.parse::<u64>().ok().map(|min| (base, min))
}

/// The graph a one-lane prefill chunk starting at position `start` runs, given the graph `base`
/// ordinary selection chose: the context variant of `base` with the largest minimum start position
/// not above `start`, else `base` itself.
#[cfg(test)]
pub fn select_context_variant(manifest: &ExecutionManifest, base: usize, start: u64) -> usize {
    let Some(chosen) = manifest.graphs.get(base) else {
        return base;
    };
    if !matches!(chosen.kind, GraphKind::Prefill | GraphKind::TerminalPrefill)
        || chosen.batch_capacity != 1
    {
        return base;
    }
    let mut best = (base, 0u64);
    for (index, graph) in manifest.graphs.iter().enumerate() {
        if let Some((name, min)) = context_variant(&graph.name)
            && name == chosen.name
            && min <= start
            && min > best.1
            && same_shape(graph, chosen)
        {
            best = (index, min);
        }
    }
    best.0
}

/// Precomputed per-base-graph lookup table of sorted `(threshold, variant_graph_index)` entries
/// for single-lane `Prefill` / `TerminalPrefill` context-variant dispatch. Cores without context
/// variants keep an empty outer `Vec` with zero heap allocation.
#[derive(Clone, Debug, Default)]
pub struct ContextVariantIndex {
    by_base: Vec<Vec<(u64, usize)>>,
}

impl ContextVariantIndex {
    pub fn new(manifest: &ExecutionManifest) -> Self {
        let mut by_base: Vec<Vec<(u64, usize)>> = Vec::new();
        for (index, graph) in manifest.graphs.iter().enumerate() {
            let Some(min) = context_variant_threshold(graph.kind, graph.batch_capacity, &graph.name)
            else {
                continue;
            };
            let Some((base_name, _)) = context_variant(&graph.name) else {
                continue;
            };
            let Some(base_index) = manifest
                .graphs
                .iter()
                .position(|candidate| candidate.name == base_name && same_shape(graph, candidate))
            else {
                continue;
            };
            if by_base.is_empty() {
                by_base.resize_with(manifest.graphs.len(), Vec::new);
            }
            by_base[base_index].push((min, index));
        }
        for variants in &mut by_base {
            variants.sort_unstable_by_key(|&(min, _)| min);
        }
        Self { by_base }
    }

    pub fn select(&self, base: usize, start: u64) -> usize {
        let Some(variants) = self.by_base.get(base) else {
            return base;
        };
        if variants.is_empty() {
            return base;
        }
        match variants.partition_point(|&(min, _)| min <= start).checked_sub(1) {
            Some(pos) => variants[pos].1,
            None => base,
        }
    }
}

/// True for a context variant graph name (see [`CONTEXT_VARIANT_MARK`]).
pub fn is_context_variant(name: &str) -> bool {
    context_variant(name).is_some()
}

/// Minimum start-position threshold when `(kind, batch_capacity, name)` is an eligible
/// single-lane `Prefill` / `TerminalPrefill` context variant with a non-chained base name.
pub(crate) fn context_variant_threshold(
    kind: GraphKind,
    batch_capacity: usize,
    name: &str,
) -> Option<u64> {
    if !matches!(kind, GraphKind::Prefill | GraphKind::TerminalPrefill) || batch_capacity != 1 {
        return None;
    }
    let (base, min) = context_variant(name)?;
    (!base.contains(CONTEXT_VARIANT_MARK)).then_some(min)
}

fn descriptor_shape(
    g: &crate::execution::GraphDescriptor,
) -> (GraphKind, usize, usize, usize, usize, usize, SamplingMode) {
    (
        g.kind,
        g.batch_capacity,
        g.token_capacity,
        g.prefill_capacity,
        g.packed_token_capacity,
        g.draft_tokens,
        g.sampling_mode,
    )
}

fn same_shape(
    a: &crate::execution::GraphDescriptor,
    b: &crate::execution::GraphDescriptor,
) -> bool {
    descriptor_shape(a) == descriptor_shape(b)
}

/// Every context variant names an existing non-variant one-lane `Prefill` or `TerminalPrefill`
/// base graph of the same shape, grammar-delivery setting, audio-output-samples allowance, output
/// readbacks, and uploads (the runtime packs the step before selecting the variant).
pub(crate) fn validate_context_variants(manifest: &ExecutionManifest) -> Result<()> {
    fn uploads(graph: &crate::execution::GraphDescriptor) -> Vec<&str> {
        let mut names: Vec<_> = graph
            .input_bindings
            .iter()
            .map(|b| b.buffer_name.as_str())
            .collect();
        names.sort_unstable();
        names
    }
    fn readbacks(graph: &crate::execution::GraphDescriptor) -> Vec<(&str, bool)> {
        let mut names: Vec<_> = graph
            .output_bindings
            .iter()
            .map(|b| (b.buffer_name.as_str(), b.rank_zero_only))
            .collect();
        names.sort_unstable();
        names
    }
    for (variant_idx, graph) in manifest.graphs.iter().enumerate() {
        if !graph.name.contains(CONTEXT_VARIANT_MARK) {
            continue;
        }
        let Some((base, _)) = context_variant(&graph.name) else {
            return Err(format!(
                "graph {} uses reserved {} suffix without a canonical positive threshold",
                graph.name, CONTEXT_VARIANT_MARK
            )
            .into());
        };
        let ok = context_variant_threshold(graph.kind, graph.batch_capacity, &graph.name).is_some()
            && manifest.graphs.iter().enumerate().any(|(base_idx, other)| {
                other.name == base
                    && same_shape(other, graph)
                    && other.grammar_delivery == graph.grammar_delivery
                    && manifest.allows_audio_output_samples(variant_idx)
                        == manifest.allows_audio_output_samples(base_idx)
                    && uploads(other) == uploads(graph)
                    && readbacks(other) == readbacks(graph)
            });
        if !ok {
            return Err(format!(
                "context variant {} lacks a one-lane prefill base {base} with the same shape and bindings",
                graph.name
            )
            .into());
        }
    }
    Ok(())
}

/// A context variant's semantic input/output plan, state-access declarations, and contract
/// metadata must match its base's: the runtime packs a step with the shape's base contract
/// (including `GrammarMask` unconstrained-mask cache invalidation) and swaps the variant in at
/// submit. `tuned_bindings` may differ between base and variant because each graph is validated
/// against its own tuning descriptors.
pub(crate) fn validate_context_variant_plans(
    config: &ModelConfig,
    manifest: &ExecutionManifest,
) -> Result<()> {
    let plan = |name: &str| -> Result<_> {
        let g = config.contract.graph(name)?;
        let mut inputs: Vec<_> = g
            .inputs
            .iter()
            .map(|b| {
                (
                    b.buffer.clone(),
                    b.source as i32,
                    b.indexing as i32,
                    b.value_offset,
                    b.padding,
                    b.tensor.clone(),
                    b.parameter.clone(),
                )
            })
            .collect();
        inputs.sort();
        // Comparing `default_variant` assumes prefill/terminal_prefill graphs with context variants
        // do not declare a `default_variant == true` bulk output (contract validation allows at
        // most one `default_variant` per `OutputKind` across all graphs, and frame-telemetry
        // outputs always require `default_variant == false`).
        let mut outputs: Vec<_> = g
            .outputs
            .iter()
            .map(|o| (o.buffer.clone(), o.kind as i32, o.rate_hz, o.default_variant))
            .collect();
        outputs.sort();
        let mut state: Vec<_> = g
            .state
            .iter()
            .map(|s| {
                (
                    s.view.buffer.clone(),
                    s.view.offset,
                    s.view.stride,
                    s.view.nbytes,
                    s.access as i32,
                )
            })
            .collect();
        state.sort();
        let draft_cursor = g.draft_cursor.as_ref().map(|c| {
            (
                c.state.buffer.clone(),
                c.state.offset,
                c.state.stride,
                c.state.nbytes,
                c.lag_tokens,
            )
        });
        let pending_token = g.pending_token.as_ref().map(|v| {
            (v.buffer.clone(), v.offset, v.stride, v.nbytes)
        });
        let mut tables = g.embedding_tables.clone();
        tables.sort_unstable();
        Ok((
            inputs,
            outputs,
            state,
            g.state_rows_per_request,
            draft_cursor,
            pending_token,
            tables,
        ))
    };
    for graph in &manifest.graphs {
        let Some((base, _)) = context_variant(&graph.name) else {
            continue;
        };
        if plan(&graph.name)? != plan(base)? {
            return Err(format!(
                "context variant {} binds a different contract plan than {base}",
                graph.name
            )
            .into());
        }
    }
    Ok(())
}

fn speculative_shape(config: &ModelConfig, batch: usize, tokens: usize) -> bool {
    (1..=config.limits.request_slots).contains(&batch)
        && config.speculative_widths.contains(&tokens)
        && (tokens == 1 || (batch * tokens <= config.speculative_token_capacity && config
            .speculative_fixed_width
            .is_none_or(|width| width == tokens)))
}

pub fn select(
    config: &ModelConfig,
    manifest: &ExecutionManifest,
    kind: GraphKind,
    batch: usize,
    tokens: usize,
    prefill: usize,
    mode: SamplingMode,
) -> Result<usize> {
    if kind == GraphKind::Speculative {
        let mut matching = manifest.graphs.iter().enumerate().filter(|(_, graph)|
            graph.kind == kind && graph.batch_capacity == batch && graph.token_capacity == tokens
                && graph.prefill_capacity == prefill && graph.sampling_mode == mode);
        let (index, _) = matching.next().ok_or_else(|| format!("prepared model lacks speculative graph for batch {batch}, width {tokens}"))?;
        if matching.next().is_some() {
            return Err("speculative graph selection requires explicit draft and target-row capacities".into());
        }
        return Ok(index);
    }

    select_shape(config, manifest, kind, batch, tokens, prefill, 0, mode)
}

pub fn select_shape(
    config: &ModelConfig, manifest: &ExecutionManifest, kind: GraphKind,
    batch: usize, tokens: usize, prefill: usize, packed: usize, mode: SamplingMode,
) -> Result<usize> {
    select_shape_with_drafts(config, manifest, kind, batch, tokens, prefill, packed, 0, mode)
}

pub fn select_shape_with_drafts(
    config: &ModelConfig, manifest: &ExecutionManifest, kind: GraphKind,
    batch: usize, tokens: usize, prefill: usize, packed: usize, drafts: usize, mode: SamplingMode,
) -> Result<usize> {
    let declared = (1..=config.limits.request_slots).contains(&batch)
        && match kind {
            GraphKind::Mixed => {
                batch >= 2
                    && prefill > 0
                    && prefill.is_multiple_of(64)
                    && prefill <= config.limits.prefill_chunk_size
                    && if config.speculative_widths.is_empty() {
                        tokens == 1
                    } else {
                        speculative_shape(config, batch, tokens)
                    }
            }
            GraphKind::Prefill | GraphKind::TerminalPrefill => {
                if batch == 1 {
                    packed == 0
                        && tokens > 0
                        && tokens <= config.limits.prefill_chunk_size
                        && tokens.is_multiple_of(64)
                } else {
                    crate::execution::valid_packed_prefill_geometry(
                        batch,
                        tokens,
                        packed,
                        usize::MAX,
                        Some(config.limits.prefill_chunk_size),
                    )
                }
            }
            GraphKind::ScoredPrefill => {
                batch == 1
                    && packed == 0
                    && tokens > 0
                    && tokens <= config.limits.prefill_chunk_size
                    && tokens.is_multiple_of(64)
            }
            GraphKind::Vision => {
                batch == 1 && config.contract.vision.patch_capacities.contains(&tokens)
            }
            GraphKind::AudioEncode => {
                batch == 1 && tokens == 1 && packed == 0 && config.contract.audio_input.enabled()
            }
            GraphKind::Speculative => {
                config.speculative_widths.contains(&tokens)
                    && drafts < config.completion_token_capacity
                    && packed >= batch && packed <= batch.saturating_mul(tokens)
                    && (tokens == 1 || packed <= config.speculative_token_capacity)
            }
            _ => tokens == 1,
        };
    if !declared || (kind != GraphKind::Mixed && prefill != 0) {
        return Err(format!(
            "undeclared prepared graph kind or capacity: {kind:?}, batch {batch}, tokens {tokens}"
        )
        .into());
    }
    let target_shape = (kind, batch, tokens, prefill, packed, drafts, mode);
    let mut matches = manifest.graphs.iter().enumerate().filter(|(_, graph)| {
        context_variant(&graph.name).is_none() && descriptor_shape(graph) == target_shape
    });
    let (index, _) = matches.next().ok_or_else(|| {
        format!("prepared model lacks {kind:?}/{mode:?} graph with batch {batch}, tokens {tokens}")
    })?;
    if matches.next().is_some() {
        return Err("ambiguous prepared model graph capacity".into());
    }
    Ok(index)
}

#[cfg(test)]
mod context_variant_tests {
    use super::*;
    use crate::execution::{GraphDescriptor, InputBinding, OutputReadback};

    fn graph(name: &str, kind: GraphKind, tokens: usize, inputs: &[&str]) -> GraphDescriptor {
        GraphDescriptor {
            tuned_bindings: vec![],
            confidence_width: 0,
            draft_tokens: 0,
            packed_token_capacity: 0,
            name: name.into(),
            kind,
            sampling_mode: SamplingMode::General,
            handle: 0x5000,
            batch_capacity: 1,
            token_capacity: tokens,
            prefill_capacity: 0,
            estimated_duration_ns: 0,
            output_bindings: vec![],
            grammar_delivery: false,
            input_bindings: inputs
                .iter()
                .map(|buffer| InputBinding {
                    buffer_name: (*buffer).into(),
                    host_offset: 0,
                    nbytes: 4,
                })
                .collect(),
        }
    }

    fn manifest(graphs: Vec<GraphDescriptor>) -> ExecutionManifest {
        ExecutionManifest {
            tuning_graphs: vec![],
            completion_token_capacity: 1,
            engram: None,
            grammar_delivery: None,
            collectives: None,
            async_transfers: None,
            cache: None,
            shared_host_kv: None,
            copy_gate: None,
            offload: None,
            persistent_workers: vec![],
            abi_version: crate::execution::ABI_VERSION,
            context: 1,
            device: 0,
            max_active: 1,
            input_frame_bytes: 0,
            async_transfer_channels: 0,
            queued_upload_module: None,
            buffers: vec![],
            graphs,
            peer_copy_graphs: vec![],
            video_outputs: vec![],
            audio_output_graphs: vec![],
        }
    }

    fn sample_manifest() -> ExecutionManifest {
        manifest(vec![
            graph("prefill3584", GraphKind::Prefill, 3584, &["tokens", "positions"]),
            graph("prefill4096", GraphKind::Prefill, 4096, &["tokens", "positions"]),
            graph(
                "prefill4096-split-ctx32768",
                GraphKind::Prefill,
                4096,
                &["positions", "tokens"],
            ),
            graph("prefill18432", GraphKind::Prefill, 18432, &["tokens", "positions"]),
            graph(
                "prefill18432-split-ctx262144",
                GraphKind::Prefill,
                18432,
                &["tokens", "positions"],
            ),
            graph(
                "terminal_prefill4096",
                GraphKind::TerminalPrefill,
                4096,
                &["tokens", "positions"],
            ),
            graph(
                "terminal_prefill4096-split-ctx32768",
                GraphKind::TerminalPrefill,
                4096,
                &["tokens", "positions"],
            ),
            graph(
                "terminal_prefill4096-split-ctx262144",
                GraphKind::TerminalPrefill,
                4096,
                &["tokens", "positions"],
            ),
        ])
    }

    #[test]
    fn context_variant_names_parse_strictly() {
        assert_eq!(
            context_variant("prefill4096-split-ctx32768"),
            Some(("prefill4096", 32768))
        );
        assert_eq!(
            context_variant("prefill18432-split-ctx262144"),
            Some(("prefill18432", 262144))
        );
        assert_eq!(
            context_variant("terminal_prefill4096-no-mtp-split-ctx65536"),
            Some(("terminal_prefill4096-no-mtp", 65536))
        );
        for name in [
            "prefill4096",
            "prefill4096-no-mtp",
            "prefill4096-split-ctx",
            "prefill4096-split-ctx0",
            "prefill4096-split-ctx032768",
            "prefill4096-split-ctx12x",
            "-split-ctx4096",
            "prefill4096-split-ctx-5",
            "prefill4096-split-ctx999999999999999999999",
        ] {
            assert_eq!(context_variant(name), None, "{name}");
        }
    }

    #[test]
    fn variants_are_chosen_by_start_position_and_never_by_ordinary_selection() {
        let m = sample_manifest();
        let index = |name: &str| m.graphs.iter().position(|g| g.name == name).unwrap();
        let (prefill, prefill18k, terminal) = (
            index("prefill4096"),
            index("prefill18432"),
            index("terminal_prefill4096"),
        );
        let mut config_free = m.graphs.iter().enumerate().filter(|(_, g)| {
            g.kind == GraphKind::Prefill
                && g.token_capacity == 4096
                && context_variant(&g.name).is_none()
        });
        assert_eq!(config_free.next().map(|(i, _)| i), Some(prefill));
        assert!(config_free.next().is_none());
        let precomputed = ContextVariantIndex::new(&m);
        let no_variants = ContextVariantIndex::new(&manifest(vec![graph(
            "prefill4096",
            GraphKind::Prefill,
            4096,
            &["tokens", "positions"],
        )]));
        assert!(no_variants.by_base.is_empty());
        assert_eq!(no_variants.select(0, 1 << 20), 0);
        for (start, want) in [
            (0, "prefill4096"),
            (32767, "prefill4096"),
            (32768, "prefill4096-split-ctx32768"),
            (1 << 20, "prefill4096-split-ctx32768"),
        ] {
            let selected = select_context_variant(&m, prefill, start);
            assert_eq!(m.graphs[selected].name, want, "start {start}");
            assert_eq!(precomputed.select(prefill, start), selected, "precomputed start {start}");
        }
        for (start, want) in [
            (0, "prefill18432"),
            (261_888, "prefill18432"),
            (262_144, "prefill18432-split-ctx262144"),
            (1_048_320, "prefill18432-split-ctx262144"),
        ] {
            let selected = select_context_variant(&m, prefill18k, start);
            assert_eq!(m.graphs[selected].name, want, "start {start}");
            assert_eq!(
                precomputed.select(prefill18k, start),
                selected,
                "precomputed start {start}"
            );
        }
        for (start, want) in [
            (4096, "terminal_prefill4096"),
            (40960, "terminal_prefill4096-split-ctx32768"),
            (262143, "terminal_prefill4096-split-ctx32768"),
            (262144, "terminal_prefill4096-split-ctx262144"),
        ] {
            assert_eq!(
                m.graphs[select_context_variant(&m, terminal, start)].name,
                want,
                "start {start}"
            );
        }
        let other = index("prefill3584");
        assert_eq!(select_context_variant(&m, other, 1 << 20), other);
        assert!(validate_context_variants(&m).is_ok());
    }

    #[test]
    fn variants_must_match_their_base() {
        let mut orphan = sample_manifest();
        orphan.graphs.push(graph(
            "prefill2048-split-ctx32768",
            GraphKind::Prefill,
            2048,
            &["tokens", "positions"],
        ));
        assert!(validate_context_variants(&orphan).is_err());

        let mut chained = sample_manifest();
        chained.graphs.push(graph(
            "prefill4096-split-ctx32768-split-ctx65536",
            GraphKind::Prefill,
            4096,
            &["tokens", "positions"],
        ));
        assert!(validate_context_variants(&chained).is_err());

        let mut shape = sample_manifest();
        shape.graphs[2].token_capacity = 3584;
        assert!(validate_context_variants(&shape).is_err());

        let mut uploads = sample_manifest();
        uploads.graphs[2].input_bindings.pop();
        assert!(validate_context_variants(&uploads).is_err());

        let mut grammar = sample_manifest();
        grammar.graphs[2].grammar_delivery = true;
        assert!(validate_context_variants(&grammar).is_err());

        let mut audio_base_only = sample_manifest();
        audio_base_only.audio_output_graphs = vec![1];
        assert!(validate_context_variants(&audio_base_only).is_err());

        let mut audio_variant_only = sample_manifest();
        audio_variant_only.audio_output_graphs = vec![2];
        assert!(validate_context_variants(&audio_variant_only).is_err());

        let mut audio_both = sample_manifest();
        audio_both.audio_output_graphs = vec![1, 2];
        assert!(validate_context_variants(&audio_both).is_ok());

        let mut readbacks = sample_manifest();
        readbacks.graphs[2].output_bindings.push(OutputReadback {
            buffer_name: "extra_out".into(),
            rank_zero_only: false,
        });
        assert!(validate_context_variants(&readbacks).is_err());

        let mut readback_rank = sample_manifest();
        readback_rank.graphs[1].output_bindings.push(OutputReadback {
            buffer_name: "shared_out".into(),
            rank_zero_only: false,
        });
        readback_rank.graphs[2].output_bindings.push(OutputReadback {
            buffer_name: "shared_out".into(),
            rank_zero_only: true,
        });
        assert!(validate_context_variants(&readback_rank).is_err());

        let mut kind_mismatch = sample_manifest();
        kind_mismatch.graphs[2].kind = GraphKind::TerminalPrefill;
        assert!(validate_context_variants(&kind_mismatch).is_err());

        let mut decode = sample_manifest();
        decode
            .graphs
            .push(graph("decode1-split-ctx32768", GraphKind::Decode, 1, &[]));
        decode.graphs.push(graph("decode1", GraphKind::Decode, 1, &[]));
        assert!(validate_context_variants(&decode).is_err());

        let mut multi_lane = sample_manifest();
        let mut packed_base = graph("prefill_b2", GraphKind::Prefill, 64, &["tokens"]);
        packed_base.batch_capacity = 2;
        packed_base.packed_token_capacity = 128;
        let mut packed_var = graph("prefill_b2-split-ctx32768", GraphKind::Prefill, 64, &["tokens"]);
        packed_var.batch_capacity = 2;
        packed_var.packed_token_capacity = 128;
        multi_lane.graphs.push(packed_base);
        multi_lane.graphs.push(packed_var);
        assert!(validate_context_variants(&multi_lane).is_err());

        // Malformed reserved `-split-ctx` suffixes (even on unique shapes) and chained malformed
        // bases must all be rejected rather than accepted as ordinary start_position >= 0 graphs.
        for bad_name in [
            "prefill8192-split-ctx",
            "prefill8192-split-ctx0",
            "prefill8192-split-ctx032768",
            "prefill8192-split-ctx32k",
            "prefill8192-split-ctx-5",
            "-split-ctx4096",
            "prefill8192-split-ctx99999999999999999999999",
        ] {
            let mut malformed = sample_manifest();
            malformed
                .graphs
                .push(graph(bad_name, GraphKind::Prefill, 8192, &["tokens", "positions"]));
            assert!(
                validate_context_variants(&malformed).is_err(),
                "expected malformed reserved suffix {bad_name:?} to be rejected"
            );
        }

        let mut chained_malformed = sample_manifest();
        chained_malformed.graphs.push(graph(
            "prefill8192-split-ctx0",
            GraphKind::Prefill,
            8192,
            &["tokens", "positions"],
        ));
        chained_malformed.graphs.push(graph(
            "prefill8192-split-ctx0-split-ctx32768",
            GraphKind::Prefill,
            8192,
            &["tokens", "positions"],
        ));
        assert!(validate_context_variants(&chained_malformed).is_err());
    }

    #[test]
    fn context_variant_threshold_and_index_match_specification_across_boundaries() {
        // Every GraphKind x batch_capacity combination must satisfy the exact eligibility predicate.
        let all_kinds = [
            GraphKind::Init,
            GraphKind::Restore,
            GraphKind::Snapshot,
            GraphKind::Resume,
            GraphKind::Decode,
            GraphKind::Speculative,
            GraphKind::Prefill,
            GraphKind::TerminalPrefill,
            GraphKind::ScoredPrefill,
            GraphKind::Mixed,
            GraphKind::Vision,
            GraphKind::AudioEncode,
            GraphKind::DiffusionEncode,
            GraphKind::DiffusionDenoise,
            GraphKind::DiffusionDecode,
            GraphKind::Encode,
        ];
        // Exhaustive match guarantees new GraphKind variants cannot be omitted from this test.
        for kind in all_kinds {
            let kind_eligible = match kind {
                GraphKind::Prefill | GraphKind::TerminalPrefill => true,
                GraphKind::Init
                | GraphKind::Restore
                | GraphKind::Snapshot
                | GraphKind::Resume
                | GraphKind::Decode
                | GraphKind::Speculative
                | GraphKind::ScoredPrefill
                | GraphKind::Mixed
                | GraphKind::Vision
                | GraphKind::AudioEncode
                | GraphKind::DiffusionEncode
                | GraphKind::DiffusionDenoise
                | GraphKind::DiffusionDecode
                | GraphKind::Encode => false,
            };
            for batch in [0usize, 1, 2, 4] {
                let expected = kind_eligible && batch == 1;
                assert_eq!(
                    context_variant_threshold(kind, batch, "base-split-ctx1"),
                    expected.then_some(1),
                    "{kind:?} batch={batch}"
                );
                assert_eq!(
                    context_variant_threshold(kind, batch, &format!("base-split-ctx{}", u64::MAX)),
                    expected.then_some(u64::MAX),
                    "{kind:?} batch={batch} u64::MAX"
                );
                assert_eq!(
                    context_variant_threshold(kind, batch, "base-split-ctx1-split-ctx2"),
                    None,
                    "chained suffix must be rejected for {kind:?} batch={batch}"
                );
                assert_eq!(
                    context_variant_threshold(kind, batch, "base-split-ctx0-split-ctx2"),
                    None,
                    "chained malformed base must be rejected for {kind:?} batch={batch}"
                );
            }
        }

        // Unsorted variant declaration order including u64::MAX must still match the linear oracle
        // at every boundary (0, 1, t-1, t, t+1, u64::MAX-1, u64::MAX) and out-of-bounds bases.
        let max_name = format!("prefill4096-split-ctx{}", u64::MAX);
        let unsorted = manifest(vec![
            graph("prefill4096", GraphKind::Prefill, 4096, &["tokens"]),
            graph(&max_name, GraphKind::Prefill, 4096, &["tokens"]),
            graph("prefill4096-split-ctx262144", GraphKind::Prefill, 4096, &["tokens"]),
            graph("prefill4096-split-ctx1", GraphKind::Prefill, 4096, &["tokens"]),
            graph("prefill4096-split-ctx32768", GraphKind::Prefill, 4096, &["tokens"]),
        ]);
        let index = ContextVariantIndex::new(&unsorted);
        for start in [
            0u64,
            1,
            2,
            32767,
            32768,
            32769,
            262143,
            262144,
            262145,
            u64::MAX - 1,
            u64::MAX,
        ] {
            assert_eq!(
                index.select(0, start),
                select_context_variant(&unsorted, 0, start),
                "start={start}"
            );
        }
        assert_eq!(index.select(99, u64::MAX), 99);
    }
}
