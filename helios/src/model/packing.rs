/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Resolve prepared value bindings once and pack bounded host uploads for each submission.

use std::collections::BTreeMap;

use crate::{
    Result,
    execution::{Dtype, ExecutionManifest, GraphKind, REQUEST_LANES, Upload},
    model::{
        Admission, InputStep, ModelConfig,
        contract::*,
        inputs::{UploadBatch, append_pages},
    },
    scheduler::RequestScheduler,
};

struct BoundInput {
    binding: ValueBinding,
    dtype: Dtype,
    width: usize,
    elements: usize,
    page_view: Option<usize>,
    cache_mask: bool,
    cache_state_rows: bool,
}

struct BoundGraph {
    drafts: usize,
    semantics: GraphContract,
    inputs: Vec<BoundInput>,
    kind: GraphKind,
    batch: usize,
    tokens: usize,
    packed_tokens: usize,
    prefill: usize,
}

pub struct BoundContract {
    graphs: Vec<BoundGraph>,
}

/// Per-buffer index of disjoint cached unconstrained grammar-mask byte spans `[offset, offset+len)`,
/// providing O(log N) lookup and overlap eviction without O(N^2) per-lane string scans.
#[derive(Default)]
struct UnconstrainedMaskCache {
    buffers: Vec<(String, BTreeMap<usize, usize>)>,
}

impl UnconstrainedMaskCache {
    #[inline]
    fn is_empty(&self) -> bool {
        self.buffers.is_empty()
    }

    #[inline]
    fn clear(&mut self) {
        self.buffers.clear();
    }

    #[inline]
    fn retain_buffers(&mut self, mut keep: impl FnMut(&str) -> bool) {
        self.buffers.retain(|(name, _)| keep(name.as_str()));
    }

    #[inline]
    fn spans(&self, buffer: &str) -> Option<&BTreeMap<usize, usize>> {
        self.buffers
            .iter()
            .find(|(name, _)| name == buffer)
            .map(|(_, spans)| spans)
    }

    #[inline]
    fn spans_mut(&mut self, buffer: &str) -> Option<&mut BTreeMap<usize, usize>> {
        self.buffers
            .iter_mut()
            .find(|(name, _)| name == buffer)
            .map(|(_, spans)| spans)
    }

    #[inline]
    fn contains_exact(&self, buffer: &str, offset: usize, bytes: usize) -> bool {
        self.spans(buffer)
            .and_then(|spans| spans.get(&offset))
            .is_some_and(|&cached_bytes| cached_bytes == bytes)
    }

    /// Removes every cached span `[off, off + len)` in `buffer` overlapping `[write_offset, write_end)`.
    /// Because stored spans within each buffer are maintained pairwise disjoint, at most one span
    /// starting before `write_offset` can overlap it.
    fn evict_overlapping(&mut self, buffer: &str, write_offset: usize, write_end: usize) {
        let Some(spans) = self.spans_mut(buffer) else {
            return;
        };
        if let Some((&prev_off, &prev_len)) = spans.range(..write_offset).next_back()
            && prev_off.saturating_add(prev_len) > write_offset
        {
            spans.remove(&prev_off);
        }
        let mut to_remove = Vec::new();
        for (&off, _) in spans.range(write_offset..write_end) {
            to_remove.push(off);
        }
        for off in to_remove {
            spans.remove(&off);
        }
    }

    /// Records an unconstrained span `[offset, offset + bytes)` after evicting any overlapping span
    /// so the disjointness invariant always holds.
    fn insert(&mut self, buffer: &str, offset: usize, bytes: usize) {
        let end = offset.saturating_add(bytes);
        if self.spans(buffer).is_some() {
            self.evict_overlapping(buffer, offset, end);
            self.spans_mut(buffer).unwrap().insert(offset, bytes);
        } else {
            let mut spans = BTreeMap::new();
            spans.insert(offset, bytes);
            self.buffers.push((buffer.to_owned(), spans));
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct CachedStateRow {
    state_slot: u32,
    execution_rows: usize,
    width: usize,
    value_offset: i64,
    dtype: Dtype,
}

struct StateRowBuffer {
    name: String,
    width: usize,
    dtype: Dtype,
    rows: Vec<Option<CachedStateRow>>,
}

/// Per-buffer resident device shadow for read-only `LiveStateRows` (`RequestRow`) bindings,
/// keyed by physical request slot so steady-state decode/speculative waves skip re-uploading
/// unchanged `request_state_rows` rows on every launch.
///
/// Each buffer entry records its `(width, dtype)` row stride so switching to a graph that binds
/// the same buffer name with a different row stride invalidates all cached rows for that buffer.
#[derive(Default)]
struct StateRowCache {
    buffers: Vec<StateRowBuffer>,
}

impl StateRowCache {
    #[inline]
    fn is_empty(&self) -> bool {
        self.buffers.is_empty()
    }

    #[inline]
    fn clear(&mut self) {
        self.buffers.clear();
    }

    #[inline]
    fn retain_buffers(&mut self, mut keep: impl FnMut(&str, usize, Dtype) -> bool) {
        self.buffers
            .retain(|entry| keep(entry.name.as_str(), entry.width, entry.dtype));
    }

    #[inline]
    fn matches(&self, buffer: &str, slot: usize, expected: CachedStateRow) -> bool {
        self.buffers
            .iter()
            .find(|entry| {
                entry.name == buffer
                    && entry.width == expected.width
                    && entry.dtype == expected.dtype
            })
            .and_then(|entry| entry.rows.get(slot))
            .is_some_and(|&cached| cached == Some(expected))
    }

    fn record(&mut self, buffer: &str, slot: usize, capacity: usize, entry: CachedStateRow) {
        let rows = if let Some(buf) = self.buffers.iter_mut().find(|buf| buf.name == buffer) {
            if buf.width != entry.width || buf.dtype != entry.dtype {
                buf.width = entry.width;
                buf.dtype = entry.dtype;
                buf.rows.fill(None);
            }
            &mut buf.rows
        } else {
            self.buffers.push(StateRowBuffer {
                name: buffer.to_owned(),
                width: entry.width,
                dtype: entry.dtype,
                rows: vec![None; capacity.max(slot + 1)],
            });
            &mut self.buffers.last_mut().unwrap().rows
        };
        if slot >= rows.len() {
            rows.resize(slot + 1, None);
        }
        rows[slot] = Some(entry);
    }
}

pub struct Inputs {
    contract: BoundContract,
    staging: UploadBatch,
    pages: Vec<[(u64, usize); REQUEST_LANES]>,
    /// Grammar-mask byte ranges per buffer that already hold an unconstrained mask.
    unconstrained_masks: UnconstrainedMaskCache,
    /// Resident device shadow per buffer and physical slot for read-only `LiveStateRows`.
    resident_state_rows: StateRowCache,
    /// Last graph index whose cache retention predicates were enforced.
    last_retained_graph: Option<usize>,
    integers: Vec<i64>,
    core_parameters: Vec<f32>,
    values: Vec<i64>,
}

impl Inputs {
    pub fn new(config: &ModelConfig, manifest: &ExecutionManifest) -> Result<Self> {
        config.contract.validate(manifest)?;
        let graphs = manifest
            .graphs
            .iter()
            .map(|graph| {
                let semantics = config.contract.graph(&graph.name)?;
                if semantics
                    .draft_cursor
                    .as_ref()
                    .is_some_and(|cursor| cursor.lag_tokens > config.prepared_sequence_tokens)
                {
                    return Err("history cursor lag exceeds the prepared context".into());
                }
                let inputs = semantics
                    .inputs
                    .iter()
                    .map(|binding| {
                        let buffer = manifest.buffer(&binding.buffer)?;
                        let elements = buffer.nbytes / buffer.dtype.size();
                        #[cfg(feature = "images")]
                        if binding.source == ValueSource::ImageTensor {
                            let layout = config
                                .contract
                                .frontend
                                .image_layout
                                .ok_or("image tensor has no prepared layout")?;
                            let (dtype, minimum) = crate::frontend::images::packing::tensor_layout(
                                layout,
                                &binding.tensor,
                                graph.token_capacity,
                            )?;
                            if buffer.dtype != dtype || elements < minimum {
                                return Err(
                                    "image tensor type or extent differs from its layout".into()
                                );
                            }
                        }
                        let width = match binding.indexing {
                            InputIndexing::Scalar => elements,
                            _ => buffer.shape.get(1..).unwrap_or(&[]).iter().product(),
                        };
                        let page_view = config
                            .contract
                            .cache
                            .page_tables
                            .iter()
                            .position(|v| v.buffer == binding.buffer);
                        if binding.source == ValueSource::PageTable && page_view.is_none() {
                            return Err("page-table input lacks a declared view".into());
                        }
                        use InputIndexing::*;
                        use ValueSource::*;
                        let valid_indexing = match binding.source {
                            ImageTensor => {
                                graph.kind == GraphKind::Vision && binding.indexing == Scalar
                            }
                            LiveRows | PrefillRow => binding.indexing == Scalar,
                            ImageFeatureSlot => binding.indexing == Scalar && elements == 1
                                && (matches!(graph.kind, GraphKind::Vision | GraphKind::Mixed)
                                    || (graph.kind.is_prefill() && graph.batch_capacity == 1)),
                            PageTable | LiveStateRows => binding.indexing == RequestRow,
                            PromptToken | PromptTargetToken
                            | PromptLookaheadToken
                            | PromptAndPendingToken
                            | PromptPosition => binding.indexing == PackedToken,
                            ImageFeatureIndex
                            | ImageLeftContext
                            | ImageRightContext => {
                                binding.indexing == PackedToken
                                    && !(graph.kind.is_prefill() && graph.batch_capacity >= 2)
                            }
                            PendingToken => matches!(binding.indexing, SubmissionRow | PackedToken),
                            Constant => binding.indexing != PackedToken,
                            RequestSlot | RequestGeneration if graph.kind == GraphKind::Vision => {
                                binding.indexing == Scalar
                            }
                            CoreParameter => {
                                graph.kind.is_text_forward()
                                    && matches!(
                                        binding.indexing,
                                        SubmissionRow | RequestRow | ActiveRow
                                    )
                            }
                            _ => matches!(binding.indexing, SubmissionRow | RequestRow | ActiveRow),
                        };
                        if !valid_indexing {
                            return Err(
                                "semantic value source has incompatible row indexing".into()
                            );
                        }
                        if matches!(binding.indexing, SubmissionRow | RequestRow | ActiveRow)
                            && config
                                .limits
                                .request_capacity()
                                .checked_mul(width)
                                .is_none_or(|required| elements < required)
                        {
                            return Err("row input cannot cover the prepared request slots".into());
                        }
                        if matches!(
                            binding.source,
                            SamplingParameters | CoreParameter | ImageTensor | PageTable
                        ) && binding.value_offset != 0
                        {
                            return Err("value offset requires an integer value source".into());
                        }
                        if binding.source == PageTable
                            && width
                                < config.prepared_sequence_tokens
                                    / config.contract.cache.page_tokens
                        {
                            return Err("page-table view cannot cover the prepared context".into());
                        }
                        if binding.indexing == PackedToken && graph.kind != GraphKind::Vision {
                            let rows = if graph.kind == GraphKind::Mixed {
                                graph.prefill_capacity
                                    + (graph.batch_capacity - 1) * graph.token_capacity
                            } else if graph.packed_token_capacity != 0 {
                                graph.packed_token_capacity
                            } else if graph.kind.is_prefill() {
                                graph.token_capacity
                            } else {
                                graph.packed_tokens()
                            };
                            if rows
                                .checked_mul(width)
                                .is_none_or(|required| elements < required)
                            {
                                return Err(
                                    "packed input cannot cover the graph token capacity".into()
                                );
                            }
                        }
                        let expected_width = match binding.source {
                            ValueSource::SamplingParameters => 6,
                            ValueSource::EosTokenIds => 8,
                            ValueSource::LiveStateRows => {
                                if width < semantics.state_rows_per_request {
                                    return Err("state-row input does not cover the graph storage extent".into());
                                }
                                width
                            },
                            ValueSource::PromptHistogram => config.contract.vocabulary,
                            ValueSource::GrammarMask => config.contract.vocabulary.div_ceil(32),
                            ValueSource::CopyTokenIds => {
                                if width < graph.draft_tokens.max(1) {
                                    return Err("copied-token input does not cover the graph draft extent".into());
                                }
                                width
                            },
                            ValueSource::CopyGrammarMask => {
                                let words = config.contract.vocabulary.div_ceil(32);
                                let positions = width / words;
                                let required = if matches!(graph.kind, GraphKind::Speculative | GraphKind::Mixed) { graph.token_capacity } else { 1 };
                                if !width.is_multiple_of(words) || positions < required {
                                    return Err("copy grammar input does not cover the graph verification extent".into());
                                }
                                width
                            }
                            ValueSource::PromptPosition => {
                                config.contract.frontend.position_dimensions
                            }
                            ValueSource::PageTable | ValueSource::ImageTensor => width,
                            _ => 1,
                        };
                        if width == 0
                            || width != expected_width
                            || (binding.source == ValueSource::PageTable
                                && buffer.dtype != Dtype::Int32)
                            || (matches!(
                                binding.source,
                                ValueSource::SamplingSeed
                                    | ValueSource::RequestGeneration
                                    | ValueSource::CopyGeneration
                            ) && buffer.dtype != Dtype::Int64)
                            || (matches!(
                                binding.source,
                                ValueSource::SamplingParameters | ValueSource::CoreParameter
                            ) && buffer.dtype != Dtype::Float32)
                            || (!matches!(
                                binding.source,
                                ValueSource::SamplingParameters
                                    | ValueSource::CoreParameter
                                    | ValueSource::ImageTensor
                            ) && !matches!(buffer.dtype, Dtype::Int32 | Dtype::Int64))
                            || (binding.indexing != InputIndexing::Scalar
                                && graph
                                    .batch_capacity
                                    .checked_mul(width)
                                    .is_none_or(|required| elements < required))
                        {
                            return Err(format!(
                                "invalid shape or dtype for semantic input {}",
                                binding.buffer
                            )
                            .into());
                        }
                        let read_only_in_graph = !semantics.state.iter().any(|state| {
                            state.view.buffer == binding.buffer
                                && state.access != StateAccessKind::Read
                        });
                        Ok(BoundInput {
                            binding: binding.clone(),
                            dtype: buffer.dtype,
                            width,
                            elements,
                            page_view,
                            cache_mask: binding.source == GrammarMask
                                && buffer.dtype == Dtype::Int32
                                && binding.value_offset == 0
                                && matches!(binding.indexing, RequestRow | ActiveRow)
                                && read_only_in_graph,
                            cache_state_rows: binding.source == LiveStateRows
                                && binding.indexing == RequestRow
                                && read_only_in_graph,
                        })
                    })
                    .collect::<Result<Vec<_>>>()?;
                Ok(BoundGraph {
                    semantics: semantics.clone(),
                    inputs,
                    kind: graph.kind,
                    drafts: graph.draft_tokens,
                    batch: graph.batch_capacity,
                    tokens: graph.token_capacity,
                    packed_tokens: graph.packed_token_capacity,
                    prefill: graph.prefill_capacity,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let core_parameter_capacity = if graphs.iter().flat_map(|graph| &graph.inputs).any(|input| {
            input.binding.source == ValueSource::CoreParameter
                && input.binding.indexing == InputIndexing::SubmissionRow
        }) {
            config.limits.request_capacity()
        } else {
            0
        };
        let maximum = graphs
            .iter()
            .flat_map(|g| &g.inputs)
            .filter(|b| b.binding.source != ValueSource::ImageTensor)
            .map(|b| b.elements)
            .max()
            .unwrap_or(0);
        Ok(Self {
            contract: BoundContract { graphs },
            staging: UploadBatch::default(),
            pages: vec![[(0, 0); REQUEST_LANES]; config.contract.cache.page_tables.len()],
            unconstrained_masks: UnconstrainedMaskCache::default(),
            resident_state_rows: StateRowCache::default(),
            last_retained_graph: None,
            integers: Vec::with_capacity(maximum),
            core_parameters: Vec::with_capacity(core_parameter_capacity),
            values: Vec::with_capacity(maximum),
        })
    }

    pub fn uploads(&self) -> Vec<Upload<'_>> {
        self.staging.uploads()
    }

    /// Invalidates host-side cached device input rows (`sampling_grammar_mask`,
    /// read-only `LiveStateRows`, and incremental `PageTable` append cursors) so
    /// the next pack re-uploads every active and neutral row.
    pub fn invalidate_mask_caches(&mut self) {
        self.unconstrained_masks.clear();
        self.resident_state_rows.clear();
        for view in &mut self.pages {
            view.fill((0, 0));
        }
        self.last_retained_graph = None;
    }

    #[inline]
    fn retain_caches_for_graph(&mut self, graph_index: usize) {
        let graph = &self.contract.graphs[graph_index];
        // Fast path: skipping retention when repeating the same `graph_index` relies on
        // the invariant that cache inserts only occur for buffers read by the currently
        // packed graph with `input.cache_mask` / `input.cache_state_rows` enabled.
        if self.last_retained_graph == Some(graph_index) {
            debug_assert!(
                self.unconstrained_masks.buffers.iter().all(|(name, _)| {
                    graph
                        .inputs
                        .iter()
                        .any(|input| input.cache_mask && input.binding.buffer == *name)
                }),
                "cached unconstrained mask buffer is not retained by repeated graph {graph_index}"
            );
            debug_assert!(
                self.resident_state_rows.buffers.iter().all(|entry| {
                    graph.inputs.iter().any(|input| {
                        input.cache_state_rows
                            && input.binding.buffer == entry.name
                            && input.width == entry.width
                            && input.dtype == entry.dtype
                    })
                }),
                "cached resident state-row buffer is not retained by repeated graph {graph_index}"
            );
            return;
        }
        // Only retain cached bytes while this graph treats the same registered
        // buffer as a read-only mask/state input. Other bindings, graph state writes,
        // and graphs without that input may replace its contents.
        if !self.unconstrained_masks.is_empty() {
            self.unconstrained_masks.retain_buffers(|name| {
                graph
                    .inputs
                    .iter()
                    .any(|input| input.cache_mask && input.binding.buffer == name)
            });
        }
        if !self.resident_state_rows.is_empty() {
            self.resident_state_rows
                .retain_buffers(|name, width, dtype| {
                    graph.inputs.iter().any(|input| {
                        input.cache_state_rows
                            && input.binding.buffer == name
                            && input.width == width
                            && input.dtype == dtype
                    })
                });
        }
        self.last_retained_graph = Some(graph_index);
    }

    pub fn completion_contract(
        &self,
        step: &crate::scheduler::ScheduledStep,
    ) -> Result<&GraphContract> {
        self.contract
            .graphs
            .iter()
            .find(|g| {
                g.kind == step.kind
                    && g.drafts == step.draft_tokens
                    && g.batch == step.batch_capacity
                    && g.tokens == step.token_capacity
                    && g.packed_tokens == step.packed_token_capacity
                    && g.prefill == step.prefill_capacity()
            })
            .map(|g| &g.semantics)
            .ok_or_else(|| "completion has no prepared graph contract".into())
    }

    #[cfg(feature = "images")]
    pub fn pack_vision(
        &mut self,
        step: &crate::scheduler::ScheduledStep,
        config: &ModelConfig,
        handle: crate::scheduler::RequestHandle,
        image_slot: usize,
        images: &crate::frontend::images::ProcessedImages,
        image: usize,
        destination_feature_offset: usize,
    ) -> Result<()> {
        let (graph_index, _) = self
            .contract
            .graphs
            .iter()
            .enumerate()
            .find(|(_, g)| g.kind == GraphKind::Vision && g.tokens == step.token_capacity)
            .ok_or("vision submission lacks a prepared packing plan")?;
        let validated = crate::frontend::images::packing::validate(
            config,
            handle,
            images,
            image,
            destination_feature_offset,
        )?;
        self.staging.clear();
        self.retain_caches_for_graph(graph_index);
        let graph = &self.contract.graphs[graph_index];
        for input in &graph.inputs {
            match input.binding.source {
                ValueSource::RequestSlot => {
                    write_integers(&mut self.staging, input, 0, &[handle.slot as i64])?
                }
                ValueSource::RequestGeneration => {
                    write_integers(&mut self.staging, input, 0, &[handle.generation as i64])?
                }
                ValueSource::ImageFeatureSlot => {
                    if image_slot >= config.contract.vision.feature_slots {
                        return Err("image feature slot exceeds the prepared arena".into());
                    }
                    write_integers(&mut self.staging, input, 0, &[image_slot as i64])?
                }
                ValueSource::ImageTensor => {
                    validated.write_tensor(
                        &input.binding.tensor,
                        &input.binding.buffer,
                        input.elements * input.dtype.size(),
                        &mut self.staging,
                    )?;
                }
                _ => return Err("invalid image graph value source".into()),
            }
        }
        Ok(())
    }

    pub fn pack(&mut self, frame: &InputStep<'_>) -> Result<()> {
        let result = self.pack_step(frame);
        if result.is_err() {
            // A failed pack has not uploaded any of the staged mask bytes.
            self.invalidate_mask_caches();
        }
        result
    }

    fn pack_step(&mut self, frame: &InputStep<'_>) -> Result<()> {
        let (graph_index, _) = self
            .contract
            .graphs
            .iter()
            .enumerate()
            .find(|(_, g)| {
                g.kind == frame.step.kind
                    && g.drafts == frame.step.draft_tokens
                    && g.batch == frame.step.batch_capacity
                    && g.tokens == frame.step.token_capacity
                    && g.packed_tokens == frame.step.packed_token_capacity
                    && g.prefill == frame.step.prefill_capacity()
            })
            .ok_or("submission has no resolved packing plan")?;
        let graph = &self.contract.graphs[graph_index];
        if graph.kind.is_prefill() && graph.batch >= 2 {
            let mut total_tokens = 0usize;
            for lane in &frame.step.lanes {
                if lane.tokens > graph.tokens {
                    return Err("packed prefill lane exceeds per-request token capacity".into());
                }
                let live = frame.scheduler.request(lane.request)?;
                if live.image_slot.is_some() {
                    return Err("packed prefill graph does not support image-conditioned lanes".into());
                }
                total_tokens = total_tokens
                    .checked_add(lane.tokens)
                    .ok_or("packed prefill token sum overflow")?;
            }
            if total_tokens > graph.packed_tokens {
                return Err("packed prefill lanes exceed packed token capacity".into());
            }
        }
        self.staging.clear();
        self.retain_caches_for_graph(graph_index);
        let graph = &self.contract.graphs[graph_index];
        let lanes = frame.step.lanes.len();
        let mut lookahead = [(0usize, 0usize); REQUEST_LANES];
        if let Some(la_input) = graph
            .inputs
            .iter()
            .find(|i| i.binding.source == ValueSource::PromptLookaheadToken)
        {
            let capacity = la_input.elements / la_input.width;
            let prefill_lanes = frame
                .step
                .lanes
                .iter()
                .enumerate()
                .filter(|(row, _)| frame.step.lane_kind(*row).is_prefill())
                .count();
            let mut budget = capacity;
            for (row, lane) in frame.step.lanes.iter().enumerate() {
                if !frame.step.lane_kind(row).is_prefill() || budget == 0 {
                    continue;
                }
                let slot = lane.request.slot as usize;
                let admission = frame.admissions[slot]
                    .as_ref()
                    .ok_or("missing packing admission")?;
                let end = usize::try_from(lane.start_position)
                    .map_err(|_| "prompt offset overflow")?
                    .checked_add(lane.tokens)
                    .ok_or("prompt extent overflow")?;
                let remaining = admission.prompt.len().saturating_sub(end);
                let take = if prefill_lanes == 1 {
                    remaining.min(budget)
                } else {
                    remaining.min(lane.tokens).min(budget)
                };
                lookahead[row] = (end, take);
                budget -= take;
            }
        }
        for input in &graph.inputs {
            let binding = &input.binding;
            if binding.source == ValueSource::PageTable {
                let view = input.page_view.unwrap();
                let offset = frame.config.contract.cache.page_tables[view].page_offset;
                for lane in &frame.step.lanes {
                    let live = frame.scheduler.request(lane.request)?;
                    let count = live.pages().count().saturating_sub(offset).min(input.width);
                    append_pages(
                        &mut self.staging,
                        &mut self.pages[view],
                        &binding.buffer,
                        live,
                        input.width,
                        offset..offset + count,
                    )?;
                }
                continue;
            }
            if binding.source == ValueSource::ImageTensor {
                return Err("vision tensors require an image submission".into());
            }
            if binding.indexing == InputIndexing::Scalar {
                self.integers.clear();
                self.integers.resize(
                    input.width,
                    match binding.source {
                        ValueSource::Constant => 0,
                        ValueSource::LiveRows => lanes as i64,
                        ValueSource::ImageFeatureSlot => {
                            match frame.step.lanes.iter().enumerate().find(|(row, _)|
                                frame.step.lane_kind(*row).is_prefill()) {
                                Some((_, lane)) => frame.scheduler.request(lane.request)?.image_slot.map_or(-1, |slot| slot as i64),
                                None => -1,
                            }
                        }
                        ValueSource::PrefillRow => frame
                            .step
                            .mixed
                            .as_ref()
                            .and_then(|m| m.prefill_row)
                            .map_or(-1, |r| r as i64),
                        _ => return Err("input source does not have scalar indexing".into()),
                    },
                );
                write_integers(&mut self.staging, input, 0, &self.integers)?;
                continue;
            }
            if binding.indexing == InputIndexing::SubmissionRow {
                let elements = frame
                    .config
                    .limits
                    .request_capacity()
                    .checked_mul(input.width)
                    .ok_or("submission-row input extent overflow")?;
                if elements > input.elements {
                    return Err("packed values exceed prepared input storage".into());
                }
                if binding.source == ValueSource::CoreParameter {
                    self.core_parameters.clear();
                    self.core_parameters.resize(elements, 0.);
                } else if binding.source != ValueSource::SamplingParameters {
                    self.integers.clear();
                    self.integers.resize(elements, binding.padding);
                }
            }
            // Fast path for contiguous `ActiveRow` `SamplingParameters` (`input.width == 6`):
            // batch all lanes into `self.core_parameters` and emit one upload instead of `lanes` slot writes.
            if binding.indexing == InputIndexing::ActiveRow
                && binding.source == ValueSource::SamplingParameters
                && input.width == 6
                && lanes * input.width * size_of::<f32>() <= 256 * 1024
            {
                if lanes == 0 {
                    continue;
                }
                self.core_parameters.clear();
                self.core_parameters.reserve(lanes * input.width);
                for lane in &frame.step.lanes {
                    let slot = lane.request.slot as usize;
                    let admission = frame.admissions[slot]
                        .as_ref()
                        .ok_or("missing packing admission")?;
                    let _ = frame.scheduler.request(lane.request)?;
                    let values = admission.sampling.values();
                    debug_assert_eq!(values.len(), input.width);
                    self.core_parameters.extend_from_slice(&values);
                }
                write_floats(&mut self.staging, input, 0, &self.core_parameters)?;
                continue;
            }
            // Fast path for dense scalar (`width == 1`) `ActiveRow` / `SubmissionRow` integer
            // bindings: evaluate all lanes directly into `self.integers` with zero `self.values`
            // bounce and a single `write_integers` staging call per binding.
            if input.width == 1
                && matches!(
                    binding.indexing,
                    InputIndexing::ActiveRow | InputIndexing::SubmissionRow
                )
                && (binding.indexing == InputIndexing::SubmissionRow
                    || lanes * input.dtype.size() <= 256 * 1024)
                && let Some(dense_source) =
                    DenseScalarSource::from_binding(binding.source, graph.kind)
            {
                if binding.indexing == InputIndexing::ActiveRow {
                    if lanes == 0 {
                        continue;
                    }
                    self.integers.clear();
                    self.integers.reserve(lanes);
                    for (row, lane) in frame.step.lanes.iter().enumerate() {
                        let slot = lane.request.slot as usize;
                        let admission = frame.admissions[slot]
                            .as_ref()
                            .ok_or("missing packing admission")?;
                        let live = frame.scheduler.request(lane.request)?;
                        let value = dense_source.eval(
                            frame.config,
                            frame.scheduler,
                            lane,
                            row,
                            slot,
                            admission,
                            live,
                            &lookahead,
                            &frame.samples,
                        )?;
                        self.integers.push(value);
                    }
                    write_integers(&mut self.staging, input, 0, &self.integers)?;
                } else {
                    for (row, lane) in frame.step.lanes.iter().enumerate() {
                        let slot = lane.request.slot as usize;
                        let admission = frame.admissions[slot]
                            .as_ref()
                            .ok_or("missing packing admission")?;
                        let live = frame.scheduler.request(lane.request)?;
                        let value = dense_source.eval(
                            frame.config,
                            frame.scheduler,
                            lane,
                            row,
                            slot,
                            admission,
                            live,
                            &lookahead,
                            &frame.samples,
                        )?;
                        let shifted = value
                            .checked_add(binding.value_offset)
                            .ok_or("input value overflow")?;
                        *self
                            .integers
                            .get_mut(row)
                            .ok_or("packed values exceed integer staging storage")? = shifted;
                    }
                    write_integers_offset(&mut self.staging, input, 0, &self.integers, 0)?;
                }
                continue;
            }
            let mut packed_offset: usize = 0;
            let is_lookahead_tokens = binding.source == ValueSource::PromptLookaheadToken;
            for (row, lane) in frame.step.lanes.iter().enumerate() {
                let slot = lane.request.slot as usize;
                let admission = frame.admissions[slot]
                    .as_ref()
                    .ok_or("missing packing admission")?;
                let live = frame.scheduler.request(lane.request)?;
                let lane_kind = frame.step.lane_kind(row);
                let destination = match binding.indexing {
                    InputIndexing::SubmissionRow | InputIndexing::ActiveRow => {
                        row.checked_mul(input.width)
                    }
                    InputIndexing::RequestRow => slot.checked_mul(input.width),
                    InputIndexing::PackedToken => packed_offset.checked_mul(input.width),
                    InputIndexing::Scalar => unreachable!(),
                }
                .ok_or("packed input offset overflow")?;
                let advance = if is_lookahead_tokens {
                    lookahead[row].1
                } else {
                    lane.tokens
                };
                packed_offset = packed_offset
                    .checked_add(advance)
                    .ok_or("packed token offset overflow")?;
                if binding.source == ValueSource::SamplingParameters {
                    let values = admission.sampling.values();
                    write_floats(&mut self.staging, input, destination, &values)?;
                    continue;
                }
                if binding.source == ValueSource::CoreParameter {
                    let value = admission
                        .core_parameters
                        .get(&binding.parameter)
                        .copied()
                        .ok_or("core-parameter admission is incomplete")?;
                    let planned = live
                        .core_parameters()
                        .get(&binding.parameter)
                        .copied()
                        .ok_or("core-parameter admission plan is incomplete")?;
                    if value.to_bits() != planned.to_bits() {
                        return Err(
                            "packed core parameter differs from its prefix-history value".into(),
                        );
                    }
                    if destination
                        .checked_add(1)
                        .is_none_or(|end| end > input.elements)
                    {
                        return Err("packed values exceed prepared input storage".into());
                    }
                    if binding.indexing == InputIndexing::SubmissionRow {
                        *self
                            .core_parameters
                            .get_mut(destination)
                            .ok_or("packed values exceed core-parameter staging storage")? = value;
                    } else {
                        write_floats(
                            &mut self.staging,
                            input,
                            destination,
                            std::slice::from_ref(&value),
                        )?;
                    }
                    continue;
                }
                if binding.source == ValueSource::GrammarMask
                    && input.dtype == Dtype::Int32
                    && binding.value_offset == 0
                    && matches!(
                        binding.indexing,
                        InputIndexing::RequestRow | InputIndexing::ActiveRow
                    )
                {
                    // Grammar masks already contain packed i32 bit patterns.
                    // Preserve those bytes without widening and validating every word.
                    let mask = admission.grammar.mask();
                    let count = mask.map_or(input.width, <[i32]>::len);
                    if count == 0 {
                        continue;
                    }
                    if destination
                        .checked_add(count)
                        .is_none_or(|end| end > input.elements)
                    {
                        return Err("packed values exceed prepared input storage".into());
                    }
                    let write_offset = destination * size_of::<i32>();
                    let write_bytes = count * size_of::<i32>();
                    let write_end = write_offset + write_bytes;
                    if let Some(mask) = mask {
                        // Evict only cached unconstrained spans overlapping this written range.
                        self.unconstrained_masks.evict_overlapping(
                            &binding.buffer,
                            write_offset,
                            write_end,
                        );
                        self.staging
                            .put_i32_slice(&binding.buffer, write_offset, mask);
                    } else if !input.cache_mask
                        || !self.unconstrained_masks.contains_exact(
                            &binding.buffer,
                            write_offset,
                            write_bytes,
                        )
                    {
                        // Cache only rows whose graph contract preserves the uploaded mask.
                        self.staging
                            .put_fill(&binding.buffer, write_offset, 0xff, write_bytes);
                        if input.cache_mask {
                            self.unconstrained_masks.insert(
                                &binding.buffer,
                                write_offset,
                                write_bytes,
                            );
                        }
                    }
                    continue;
                }
                if binding.source == ValueSource::PromptHistogram
                    && input.dtype == Dtype::Int32
                    && binding.value_offset == 0
                    && binding.indexing != InputIndexing::SubmissionRow
                {
                    if input.width == 0 {
                        continue;
                    }
                    if destination
                        .checked_add(input.width)
                        .is_none_or(|end| end > input.elements)
                    {
                        return Err("packed values exceed prepared input storage".into());
                    }
                    let byte_offset = destination
                        .checked_mul(size_of::<i32>())
                        .ok_or("packed input byte offset overflow")?;
                    let byte_len = input
                        .width
                        .checked_mul(size_of::<i32>())
                        .ok_or("packed input byte extent overflow")?;
                    let out = self
                        .staging
                        .put_zeroed_mut(&binding.buffer, byte_offset, byte_len);
                    let (chunks, _) = out.as_chunks_mut::<4>();
                    for &token in &admission.prompt {
                        let idx = token as usize;
                        if let Some(slot_bytes) = chunks.get_mut(idx) {
                            let cur = i32::from_le_bytes(*slot_bytes);
                            let next = cur.checked_add(1).ok_or("input value exceeds int32")?;
                            *slot_bytes = next.to_le_bytes();
                        }
                    }
                    continue;
                }
                if binding.source == ValueSource::LiveStateRows
                    && binding.indexing == InputIndexing::RequestRow
                {
                    let execution_rows = frame.scheduler.execution_rows();
                    let cache_entry = CachedStateRow {
                        state_slot: live.state_slot.0,
                        execution_rows,
                        width: input.width,
                        value_offset: binding.value_offset,
                        dtype: input.dtype,
                    };
                    if input.cache_state_rows
                        && self
                            .resident_state_rows
                            .matches(&binding.buffer, slot, cache_entry)
                    {
                        continue;
                    }
                    if input.width > 0 {
                        if destination
                            .checked_add(input.width)
                            .is_none_or(|end| end > input.elements)
                        {
                            return Err("packed values exceed prepared input storage".into());
                        }
                        self.values.clear();
                        self.values.extend((0..input.width).map(|column| {
                            if column < execution_rows {
                                live.state_slot.0 as i64 + column as i64
                            } else {
                                0
                            }
                        }));
                        write_integers(&mut self.staging, input, destination, &self.values)?;
                    }
                    if input.cache_state_rows {
                        self.resident_state_rows.record(
                            &binding.buffer,
                            slot,
                            frame.config.limits.request_capacity(),
                            cache_entry,
                        );
                    }
                    continue;
                }
                if binding.indexing != InputIndexing::SubmissionRow
                    && binding.value_offset == 0
                    && matches!(input.dtype, Dtype::Int32 | Dtype::Int64)
                {
                    match binding.source {
                        ValueSource::PromptLookaheadToken => {
                            let (end, take) = lookahead[row];
                            if take > 0 {
                                if destination
                                    .checked_add(take)
                                    .is_none_or(|limit| limit > input.elements)
                                {
                                    return Err("packed values exceed prepared input storage".into());
                                }
                                let byte_offset = destination
                                    .checked_mul(input.dtype.size())
                                    .ok_or("packed input byte offset overflow")?;
                                let slice = &admission.prompt[end..end + take];
                                match input.dtype {
                                    Dtype::Int32 => self.staging.try_put_u32_as_i32(
                                        &binding.buffer,
                                        byte_offset,
                                        slice,
                                    )?,
                                    Dtype::Int64 => self.staging.put_u32_as_i64(
                                        &binding.buffer,
                                        byte_offset,
                                        slice,
                                    ),
                                    _ => unreachable!(),
                                }
                            }
                            continue;
                        }
                        ValueSource::PromptToken | ValueSource::PromptAndPendingToken
                            if lane_kind.is_prefill() =>
                        {
                            let start = usize::try_from(lane.start_position)
                                .map_err(|_| "prompt offset overflow")?;
                            let end = start
                                .checked_add(lane.tokens)
                                .ok_or("prompt extent overflow")?;
                            let slice = admission
                                .prompt
                                .get(start..end)
                                .ok_or("prompt slice exceeds admission")?;
                            if !slice.is_empty() {
                                if destination
                                    .checked_add(slice.len())
                                    .is_none_or(|limit| limit > input.elements)
                                {
                                    return Err("packed values exceed prepared input storage".into());
                                }
                                let byte_offset = destination
                                    .checked_mul(input.dtype.size())
                                    .ok_or("packed input byte offset overflow")?;
                                match input.dtype {
                                    Dtype::Int32 => self.staging.try_put_u32_as_i32(
                                        &binding.buffer,
                                        byte_offset,
                                        slice,
                                    )?,
                                    Dtype::Int64 => self.staging.put_u32_as_i64(
                                        &binding.buffer,
                                        byte_offset,
                                        slice,
                                    ),
                                    _ => unreachable!(),
                                }
                            }
                            continue;
                        }
                        _ => {}
                    }
                }
                self.values.clear();
                let values = &mut self.values;
                use ValueSource::*;
                match binding.source {
                    Constant => values.resize(input.width, 0),
                    RequestSlot => values.push(slot as i64),
                    RequestGeneration => values.push(lane.request.generation as i64),
                    QueryLength | SpeculativePrefixLimit => values.push(lane.tokens as i64),
                    PromptLookaheadLength => values.push(lookahead[row].1 as i64),
                    PromptLookaheadToken => {
                        let (end, take) = lookahead[row];
                        if take > 0 {
                            values.extend(
                                admission.prompt[end..end + take]
                                    .iter()
                                    .map(|t| *t as i64),
                            );
                        }
                    }
                    SampleEnabled => values.push(frame.samples[row] as i64),
                    PromptTargetToken => {
                        for position in lane.start_position as usize + 1..=lane.start_position as usize + lane.tokens {
                            let token = admission.prompt.get(position).copied();
                            let image = admission.data.is_image_position(position);
                            values.push(token.filter(|t| !image && (*t as usize) < frame.config.contract.vocabulary)
                                .map_or(-1, |t| t as i64));
                        }
                    }
                    PromptToken | PendingToken | PromptAndPendingToken => {
                        if lane_kind.is_prefill() && binding.source != PendingToken {
                            let start = usize::try_from(lane.start_position)
                                .map_err(|_| "prompt offset overflow")?;
                            let end = start
                                .checked_add(lane.tokens)
                                .ok_or("prompt extent overflow")?;
                            values.extend(
                                admission
                                    .prompt
                                    .get(start..end)
                                    .ok_or("prompt slice exceeds admission")?
                                    .iter()
                                    .map(|t| *t as i64),
                            );
                        } else if !lane_kind.is_prefill() && binding.source != PromptToken {
                            values.push(
                                *live
                                    .tokens()
                                    .get(live.consumed_tokens as usize)
                                    .ok_or("decode has no completed pending token")?
                                    as i64,
                            );
                        }
                    }
                    PromptPosition | ImageFeatureIndex | ImageLeftContext | ImageRightContext => {
                        if !lane_kind.is_prefill() {
                            continue;
                        }
                        let start = usize::try_from(lane.start_position)
                            .map_err(|_| "prompt offset overflow")?;
                        let end = start
                            .checked_add(lane.tokens)
                            .ok_or("prompt extent overflow")?;
                        match binding.source {
                            PromptPosition => values.extend(
                                admission
                                    .data
                                    .positions
                                    .get(start..end)
                                    .ok_or("prompt positions exceed admission")?
                                    .iter()
                                    .flatten(),
                            ),
                            ImageFeatureIndex => values.extend(
                                admission
                                    .data
                                    .vision_token_indices
                                    .get(start..end)
                                    .ok_or("image indices exceed admission")?
                                    .iter()
                                    .map(|v| {
                                        let index = frame.scheduler.request(lane.request)?.feature_index(*v)?;
                                        if index >= frame.config.contract.vision.features_per_request as i64 {
                                            return Err("image feature index exceeds prepared execution arena".into());
                                        }
                                        Ok(index)
                                    })
                                    .collect::<Result<Vec<_>>>()?,
                            ),
                            _ => {
                                values.resize(lane.tokens, 0);
                                for span in admission
                                    .data
                                    .spans
                                    .iter()
                                    .filter(|s| s.start < end && s.end > start)
                                {
                                    if span.start < start || span.end > end {
                                        return Err("prefill splits an atomic image span".into());
                                    }
                                    for position in span.clone() {
                                        values[position - start] =
                                            if binding.source == ImageLeftContext {
                                                position - span.start
                                            } else {
                                                span.end - position - 1
                                            } as i64;
                                    }
                                }
                            }
                        }
                    }
                    LiveStateRows => values.extend((0..input.width).map(|column| {
                        if column < frame.scheduler.execution_rows() {
                            live.state_slot.0 as i64 + column as i64
                        } else {
                            0
                        }
                    })),
                    LiveStateRow => values.push(live.state_slot.0 as i64),
                    PrefixStateRow => values.push(
                        frame
                            .scheduler
                            .snapshot_slot(
                                live.prefix_snapshot()
                                    .ok_or("restore has no prefix state")?,
                            )
                            .0 as i64,
                    ),
                    SnapshotStateRow => values
                        .push(frame.scheduler.snapshot_slot(live.snapshot_destination()).0 as i64),
                    ConsumedTokens => values.push(live.consumed_tokens as i64),
                    SnapshotConsumedTokens => values.push(live.snapshot_consumed() as i64),
                    SamplingSeed => values.push(admission.sampling.seed as i64),
                    SamplingTopK => values.push(admission.sampling.top_k as i64),
                    MaxNewTokens => values.push(admission.max_new_tokens as i64),
                    EosTokenIds => values.extend(
                        frame
                            .config
                            .eos_token_ids
                            .iter()
                            .map(|t| *t as i64)
                            .chain(std::iter::repeat(-1))
                            .take(input.width),
                    ),
                    EosCount => values.push(if admission.ignore_eos {
                        0
                    } else {
                        frame.config.eos_token_ids.len() as i64
                    }),
                    PromptHistogram => {
                        values.resize(input.width, 0);
                        for token in &admission.prompt {
                            if let Some(count) = values.get_mut(*token as usize) {
                                *count += 1;
                            }
                        }
                    }
                    GrammarMask => {
                        if let Some(mask) = admission.grammar.mask() {
                            values.extend(mask.iter().map(|v| *v as i64));
                        } else {
                            values.resize(input.width, -1);
                        }
                    }
                    GrammarEnabled => values.push(i64::from(admission.grammar.is_enabled())),
                    // Legacy copy-draft inputs in existing cores receive inactive sentinels.
                    CopyTokenIds => values.resize(input.width, -1),
                    CopyTokenCount | CopyGeneration | CopyGrammarCount => values.push(0),
                    CopyConsumedTokens => values.push(-1),
                    CopyGrammarMask => {}
                    _ => return Err("input source has incompatible indexing".into()),
                }
                if values.is_empty() {
                    continue;
                }
                if destination
                    .checked_add(values.len())
                    .is_none_or(|end| end > input.elements)
                {
                    return Err("packed values exceed prepared input storage".into());
                }
                if binding.indexing == InputIndexing::SubmissionRow {
                    if values.len() != input.width {
                        return Err("submission row has an invalid value count".into());
                    }
                    let end = destination
                        .checked_add(input.width)
                        .ok_or("submission-row input extent overflow")?;
                    let target = self
                        .integers
                        .get_mut(destination..end)
                        .ok_or("packed values exceed integer staging storage")?;
                    for (to, value) in target.iter_mut().zip(values.iter()) {
                        *to = value
                            .checked_add(binding.value_offset)
                            .ok_or("input value overflow")?;
                    }
                } else {
                    write_integers(&mut self.staging, input, destination, values)?;
                }
            }
            if binding.indexing == InputIndexing::SubmissionRow {
                if binding.source == ValueSource::CoreParameter {
                    write_floats(&mut self.staging, input, 0, &self.core_parameters)?;
                } else if binding.source != ValueSource::SamplingParameters {
                    write_integers_offset(&mut self.staging, input, 0, &self.integers, 0)?;
                }
            }
        }
        Ok(())
    }
}

#[derive(Clone, Copy)]
enum DenseScalarSource {
    Constant,
    RequestSlot,
    RequestGeneration,
    QueryLength,
    SpeculativePrefixLimit,
    PromptLookaheadLength,
    SampleEnabled,
    PendingToken,
    LiveStateRow,
    PrefixStateRow,
    SnapshotStateRow,
    ConsumedTokens,
    SnapshotConsumedTokens,
    SamplingSeed,
    SamplingTopK,
    MaxNewTokens,
    EosCount,
    GrammarEnabled,
    CopyTokenCount,
    CopyGeneration,
    CopyGrammarCount,
    CopyConsumedTokens,
}

impl DenseScalarSource {
    #[inline]
    fn from_binding(source: ValueSource, graph_kind: GraphKind) -> Option<Self> {
        Some(match source {
            ValueSource::Constant => Self::Constant,
            ValueSource::RequestSlot => Self::RequestSlot,
            ValueSource::RequestGeneration => Self::RequestGeneration,
            ValueSource::QueryLength => Self::QueryLength,
            ValueSource::SpeculativePrefixLimit => Self::SpeculativePrefixLimit,
            ValueSource::PromptLookaheadLength => Self::PromptLookaheadLength,
            ValueSource::SampleEnabled => Self::SampleEnabled,
            ValueSource::PendingToken
                if !graph_kind.is_prefill() && graph_kind != GraphKind::Mixed =>
            {
                Self::PendingToken
            }
            ValueSource::LiveStateRow => Self::LiveStateRow,
            ValueSource::PrefixStateRow => Self::PrefixStateRow,
            ValueSource::SnapshotStateRow => Self::SnapshotStateRow,
            ValueSource::ConsumedTokens => Self::ConsumedTokens,
            ValueSource::SnapshotConsumedTokens => Self::SnapshotConsumedTokens,
            ValueSource::SamplingSeed => Self::SamplingSeed,
            ValueSource::SamplingTopK => Self::SamplingTopK,
            ValueSource::MaxNewTokens => Self::MaxNewTokens,
            ValueSource::EosCount => Self::EosCount,
            ValueSource::GrammarEnabled => Self::GrammarEnabled,
            ValueSource::CopyTokenCount => Self::CopyTokenCount,
            ValueSource::CopyGeneration => Self::CopyGeneration,
            ValueSource::CopyGrammarCount => Self::CopyGrammarCount,
            ValueSource::CopyConsumedTokens => Self::CopyConsumedTokens,
            _ => return None,
        })
    }

    #[allow(clippy::too_many_arguments)]
    #[inline]
    fn eval(
        self,
        config: &ModelConfig,
        scheduler: &RequestScheduler,
        lane: &crate::scheduler::ScheduledLane,
        row: usize,
        slot: usize,
        admission: &Admission,
        live: &crate::scheduler::LiveRequest,
        lookahead: &[(usize, usize)],
        samples: &[i32],
    ) -> Result<i64> {
        Ok(match self {
            Self::Constant => 0,
            Self::RequestSlot => slot as i64,
            Self::RequestGeneration => lane.request.generation as i64,
            Self::QueryLength | Self::SpeculativePrefixLimit => lane.tokens as i64,
            Self::PromptLookaheadLength => lookahead[row].1 as i64,
            Self::SampleEnabled => samples[row] as i64,
            Self::PendingToken => *live
                .tokens()
                .get(live.consumed_tokens as usize)
                .ok_or("decode has no completed pending token")? as i64,
            Self::LiveStateRow => live.state_slot.0 as i64,
            Self::PrefixStateRow => scheduler
                .snapshot_slot(
                    live.prefix_snapshot()
                        .ok_or("restore has no prefix state")?,
                )
                .0 as i64,
            Self::SnapshotStateRow => scheduler.snapshot_slot(live.snapshot_destination()).0 as i64,
            Self::ConsumedTokens => live.consumed_tokens as i64,
            Self::SnapshotConsumedTokens => live.snapshot_consumed() as i64,
            Self::SamplingSeed => admission.sampling.seed as i64,
            Self::SamplingTopK => admission.sampling.top_k as i64,
            Self::MaxNewTokens => admission.max_new_tokens as i64,
            Self::EosCount => {
                if admission.ignore_eos {
                    0
                } else {
                    config.eos_token_ids.len() as i64
                }
            }
            Self::GrammarEnabled => i64::from(admission.grammar.is_enabled()),
            Self::CopyTokenCount | Self::CopyGeneration | Self::CopyGrammarCount => 0,
            Self::CopyConsumedTokens => -1,
        })
    }
}

fn write_floats(
    staging: &mut UploadBatch,
    input: &BoundInput,
    offset: usize,
    values: &[f32],
) -> Result<()> {
    if input.dtype != Dtype::Float32 {
        return Err("floating-point source requires a float32 input buffer".into());
    }
    if offset
        .checked_add(values.len())
        .is_none_or(|end| end > input.elements)
    {
        return Err("packed values exceed prepared input storage".into());
    }
    let byte_offset = offset
        .checked_mul(input.dtype.size())
        .ok_or("packed input byte offset overflow")?;
    staging.put_f32_slice(&input.binding.buffer, byte_offset, values);
    Ok(())
}

fn write_integers(
    staging: &mut UploadBatch,
    input: &BoundInput,
    offset: usize,
    values: &[i64],
) -> Result<()> {
    write_integers_offset(staging, input, offset, values, input.binding.value_offset)
}

fn write_integers_offset(
    staging: &mut UploadBatch,
    input: &BoundInput,
    offset: usize,
    values: &[i64],
    value_offset: i64,
) -> Result<()> {
    if offset
        .checked_add(values.len())
        .is_none_or(|end| end > input.elements)
    {
        return Err("packed values exceed prepared input storage".into());
    }
    let byte_offset = offset
        .checked_mul(input.dtype.size())
        .ok_or("packed input byte offset overflow")?;
    match input.dtype {
        Dtype::Int64 => {
            staging.try_put_i64_offset(&input.binding.buffer, byte_offset, values, value_offset)
        }
        Dtype::Int32 => {
            staging.try_put_i32_from_i64(&input.binding.buffer, byte_offset, values, value_offset)
        }
        _ => Err("integer source requires an integer input buffer".into()),
    }
}

#[cfg(test)]
mod unconstrained_mask_cache_tests {
    use super::UnconstrainedMaskCache;

    #[test]
    fn state_row_cache_invalidates_on_width_or_dtype_stride_change() {
        use super::{CachedStateRow, StateRowCache};
        use crate::execution::Dtype;

        let mut cache = StateRowCache::default();
        let row_w8 = CachedStateRow {
            state_slot: 3,
            execution_rows: 2,
            width: 8,
            value_offset: 0,
            dtype: Dtype::Int64,
        };
        cache.record("request_state_rows", 1, 8, row_w8);
        assert!(cache.matches("request_state_rows", 1, row_w8));

        // Retaining with a different width or dtype drops the cached buffer entry.
        cache.retain_buffers(|name, width, dtype| {
            name == "request_state_rows" && width == 16 && dtype == Dtype::Int64
        });
        assert!(!cache.matches("request_state_rows", 1, row_w8));

        // Recording a row with a different stride on the same buffer wipes other cached slots.
        cache.record("request_state_rows", 1, 8, row_w8);
        cache.record("request_state_rows", 2, 8, row_w8);
        let row_w4 = CachedStateRow {
            width: 4,
            ..row_w8
        };
        cache.record("request_state_rows", 2, 8, row_w4);
        assert!(!cache.matches("request_state_rows", 1, row_w8));
        assert!(cache.matches("request_state_rows", 2, row_w4));
    }

    #[test]
    fn unconstrained_mask_cache_tracks_exact_hits_overlap_eviction_and_buffer_retention() {
        let mut cache = UnconstrainedMaskCache::default();
        // Populate 256 disjoint slots (16 KiB stride) on two buffers.
        let stride = 16_384;
        for slot in 0..256 {
            cache.insert("sampling_grammar_mask", slot * stride, stride);
        }
        cache.insert("aux_mask", 0, 4096);
        assert!(cache.contains_exact("sampling_grammar_mask", 0, stride));
        assert!(cache.contains_exact("sampling_grammar_mask", 255 * stride, stride));
        assert!(!cache.contains_exact("sampling_grammar_mask", 0, stride / 2));

        // Partial overlap across the boundary of slots 3 and 4 evicts both and leaves 2 and 5 intact.
        cache.evict_overlapping(
            "sampling_grammar_mask",
            3 * stride + 100,
            4 * stride + 100,
        );
        assert!(cache.contains_exact("sampling_grammar_mask", 2 * stride, stride));
        assert!(!cache.contains_exact("sampling_grammar_mask", 3 * stride, stride));
        assert!(!cache.contains_exact("sampling_grammar_mask", 4 * stride, stride));
        assert!(cache.contains_exact("sampling_grammar_mask", 5 * stride, stride));

        // Inserting a wider overlapping span preserves disjointness by evicting covered spans.
        cache.insert("sampling_grammar_mask", 10 * stride, 2 * stride);
        assert!(cache.contains_exact("sampling_grammar_mask", 10 * stride, 2 * stride));
        assert!(!cache.contains_exact("sampling_grammar_mask", 11 * stride, stride));
        cache.evict_overlapping(
            "sampling_grammar_mask",
            11 * stride + 8,
            11 * stride + 16,
        );
        assert!(!cache.contains_exact("sampling_grammar_mask", 10 * stride, 2 * stride));

        // Buffer retention drops only non-retained buffers.
        cache.retain_buffers(|name| name == "sampling_grammar_mask");
        assert!(cache.contains_exact("sampling_grammar_mask", 0, stride));
        assert!(!cache.contains_exact("aux_mask", 0, 4096));

        cache.clear();
        assert!(!cache.contains_exact("sampling_grammar_mask", 0, stride));
    }
}
