/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Stateless `GraphOperation::ENCODE` catalog, input packing, and single-worker runtime.

use std::{
    collections::{BTreeMap, VecDeque},
    ops::ControlFlow,
    sync::{
        Arc, Condvar, Mutex, OnceLock,
        atomic::{AtomicBool, AtomicU64, Ordering},
        mpsc,
    },
    thread::{self, JoinHandle},
    time::{Duration, Instant},
};

use tokio::sync::{OwnedSemaphorePermit, Semaphore, oneshot};

use crate::{
    AdmissionError, Error, ExecutionError, Failure, Result, Shutdown,
    cache::Fence,
    execution::{
        Dtype, ExecutionManifest, FrameCompletion, GraphKind, PersistentWorkerDescriptor,
        PersistentWorkerSnapshot, RankExecutor, RankPeers, SleepController, SleepLevel,
        SleepOutcome, SleepStatus, Upload, WakeOutcome,
    },
    model::{
        CoreCapabilities, CoreParameters, ModelConfig,
        contract::{GraphContract, InputIndexing, OutputKind, ValueBinding, ValueSource},
        inputs::UploadBatch,
    },
};

/// Which typed float32 output port an encode request reads back.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum EncodeOutputSelection {
    Embedding,
    Score,
}

/// One tokenized input sequence submitted to [`EncodeRuntime`].
#[derive(Clone, Debug)]
pub struct EncodeItem {
    pub tokens: Vec<u32>,
    /// Leading token count shared identically across all items of one rerank query, or `0`.
    pub shared_prefix_len: usize,
}

/// Validated request batch submitted to [`EncodeRuntime`].
#[derive(Clone, Debug)]
pub struct EncodeRequest {
    pub items: Vec<EncodeItem>,
    pub output: EncodeOutputSelection,
    pub core_parameters: CoreParameters,
}

/// Dense float32 vectors or scalar scores returned in original request item order.
#[derive(Clone, Debug, PartialEq)]
pub struct EncodeResponse {
    /// Row-major `float32[items.len(), dim]`.
    pub values: Vec<f32>,
    pub dim: usize,
}

/// Async handle for an in-flight encode request. Dropping it marks remaining items cancelled.
#[derive(Debug)]
pub struct EncodeTicket {
    rx: oneshot::Receiver<Result<EncodeResponse>>,
    _capacity: Option<OwnedSemaphorePermit>,
    cancelled: Arc<AtomicBool>,
}

impl EncodeTicket {
    pub async fn wait(mut self) -> Result<EncodeResponse> {
        match (&mut self.rx).await {
            Ok(result) => result,
            Err(_) => Err(Error::execution(
                ExecutionError::Worker,
                "encode worker closed before completing the request",
            )),
        }
    }
}

impl Drop for EncodeTicket {
    fn drop(&mut self) {
        self.cancelled.store(true, Ordering::Release);
    }
}

/// One typed float32 output buffer declared on an `ENCODE` graph.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct EncodeOutputPort {
    pub buffer_name: String,
    pub dim: usize,
}

/// One prepared `ENCODE` graph bucket derived directly from the loaded core manifest.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct EncodeBucket {
    pub graph_index: usize,
    pub graph_name: String,
    pub packed_token_capacity: usize,
    pub batch_capacity: usize,
    pub effective_batch_capacity: usize,
    pub token_capacity: usize,
    pub embedding_output: Option<EncodeOutputPort>,
    pub score_output: Option<EncodeOutputPort>,
    pub binds_shared_prefix: bool,
}

impl EncodeBucket {
    pub fn output_port(&self, selection: EncodeOutputSelection) -> Option<&EncodeOutputPort> {
        match selection {
            EncodeOutputSelection::Embedding => self.embedding_output.as_ref(),
            EncodeOutputSelection::Score => self.score_output.as_ref(),
        }
    }
}

/// One prepared `VISION` graph bucket derived directly from the loaded core manifest.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct VisionBucket {
    pub graph_index: usize,
    pub token_capacity: usize,
}

/// Manifest-derived catalog of stateless `ENCODE` buckets (no hardcoded shape lists).
#[derive(Clone, Debug)]
pub struct EncodeCatalog {
    buckets: Vec<EncodeBucket>,
    vision_buckets: Vec<VisionBucket>,
    max_item_tokens: usize,
    max_packed_tokens: usize,
    max_batch: usize,
    embedding_dim: Option<usize>,
    score_dim: Option<usize>,
    any_binds_shared_prefix: bool,
}

impl EncodeCatalog {
    pub fn from_contract(config: &ModelConfig, manifest: &ExecutionManifest) -> Result<Self> {
        crate::model::catalog::validate(config, manifest)?;
        let max_active = config.limits.max_active;
        let mut buckets = Vec::new();
        let mut vision_buckets = Vec::new();
        let mut embedding_dim: Option<usize> = None;
        let mut score_dim: Option<usize> = None;
        let mut any_binds_shared_prefix = false;

        for (graph_index, descriptor) in manifest.graphs.iter().enumerate() {
            if descriptor.kind == GraphKind::Vision {
                vision_buckets.push(VisionBucket {
                    graph_index,
                    token_capacity: descriptor.token_capacity,
                });
                continue;
            }
            if descriptor.kind != GraphKind::Encode {
                continue;
            }
            let semantics = config.contract.graph(&descriptor.name)?;
            let mut embedding_output = None;
            let mut score_output = None;
            for output in &semantics.outputs {
                let buffer = manifest.buffer(&output.buffer)?;
                let dim = output
                    .kind
                    .encode_vector_dim(&buffer.shape)
                    .ok_or("invalid encode output buffer shape")?;
                match output.kind {
                    OutputKind::EmbeddingF32 => {
                        embedding_dim = Some(dim);
                        embedding_output = Some(EncodeOutputPort {
                            buffer_name: output.buffer.clone(),
                            dim,
                        });
                    }
                    OutputKind::ScoreF32 => {
                        score_dim = Some(dim);
                        score_output = Some(EncodeOutputPort {
                            buffer_name: output.buffer.clone(),
                            dim,
                        });
                    }
                    _ => return Err("encode graph declared non-encode output kind".into()),
                }
            }
            let binds_shared_prefix = semantics
                .inputs
                .iter()
                .any(|input| input.source == ValueSource::SharedPrefixLength);
            any_binds_shared_prefix |= binds_shared_prefix;
            let effective_batch_capacity = descriptor.batch_capacity.min(max_active);
            if effective_batch_capacity == 0 {
                continue;
            }
            buckets.push(EncodeBucket {
                graph_index,
                graph_name: descriptor.name.clone(),
                packed_token_capacity: descriptor.packed_tokens(),
                batch_capacity: descriptor.batch_capacity,
                effective_batch_capacity,
                token_capacity: descriptor.token_capacity,
                embedding_output,
                score_output,
                binds_shared_prefix,
            });
        }
        if buckets.is_empty() {
            return Err("prepared encode core has no eligible encode buckets".into());
        }
        buckets.sort_by_key(|bucket| {
            (
                bucket.packed_token_capacity,
                bucket.token_capacity,
                bucket.batch_capacity,
                bucket.graph_index,
            )
        });
        vision_buckets.sort_by_key(|bucket| (bucket.token_capacity, bucket.graph_index));
        let max_item_tokens = buckets
            .iter()
            .map(|b| b.token_capacity)
            .max()
            .unwrap_or(0)
            .min(config.limits.max_sequence_tokens);
        let max_packed_tokens = buckets
            .iter()
            .map(|b| b.packed_token_capacity)
            .max()
            .unwrap_or(0);
        let max_batch = buckets
            .iter()
            .map(|b| b.effective_batch_capacity)
            .max()
            .unwrap_or(0);
        Ok(Self {
            buckets,
            vision_buckets,
            max_item_tokens,
            max_packed_tokens,
            max_batch,
            embedding_dim,
            score_dim,
            any_binds_shared_prefix,
        })
    }

    pub fn buckets(&self) -> &[EncodeBucket] {
        &self.buckets
    }

    pub fn vision_buckets(&self) -> &[VisionBucket] {
        &self.vision_buckets
    }

    pub fn select_vision_bucket(&self, patches: usize) -> Option<&VisionBucket> {
        if patches == 0 {
            return None;
        }
        self.vision_buckets
            .iter()
            .find(|bucket| bucket.token_capacity >= patches)
    }

    pub fn max_item_tokens(&self) -> usize {
        self.max_item_tokens
    }

    pub fn max_packed_tokens(&self) -> usize {
        self.max_packed_tokens
    }

    pub fn max_batch(&self) -> usize {
        self.max_batch
    }

    pub fn embedding_dim(&self) -> Option<usize> {
        self.embedding_dim
    }

    pub fn score_dim(&self) -> Option<usize> {
        self.score_dim
    }

    pub fn any_binds_shared_prefix(&self) -> bool {
        self.any_binds_shared_prefix
    }

    /// Select the index of the smallest prepared bucket covering `(item_count, total_tokens, max_item_len)`.
    pub fn select_bucket_index(
        &self,
        item_count: usize,
        total_tokens: usize,
        max_item_len: usize,
    ) -> Option<usize> {
        if item_count == 0 || total_tokens == 0 || max_item_len == 0 {
            return None;
        }
        self.buckets.iter().position(|bucket| {
            bucket.effective_batch_capacity >= item_count
                && bucket.packed_token_capacity >= total_tokens
                && bucket.token_capacity >= max_item_len
        })
    }

    /// Select the smallest prepared bucket covering `(item_count, total_tokens, max_item_len)`.
    pub fn select_bucket(
        &self,
        item_count: usize,
        total_tokens: usize,
        max_item_len: usize,
    ) -> Option<&EncodeBucket> {
        self.select_bucket_index(item_count, total_tokens, max_item_len)
            .map(|idx| &self.buckets[idx])
    }
}

struct BoundEncodeInput {
    binding: ValueBinding,
    dtype: Dtype,
    width: usize,
    elements: usize,
}

struct BoundEncodeGraph {
    _semantics: GraphContract,
    inputs: Vec<BoundEncodeInput>,
    batch: usize,
    tokens: usize,
    packed_tokens: usize,
}

/// Validated, pre-allocated host input packer for stateless `ENCODE` and `VISION` graphs.
pub(crate) struct EncodeInputs {
    graphs: Vec<Option<BoundEncodeGraph>>,
    vision_graphs: Vec<Option<BoundEncodeGraph>>,
    request_capacity: usize,
    staging: UploadBatch,
    integers: Vec<i64>,
    core_parameters: Vec<f32>,
}

impl EncodeInputs {
    pub(crate) fn new(config: &ModelConfig, manifest: &ExecutionManifest) -> Result<Self> {
        config.contract.validate(manifest)?;
        let request_capacity = manifest.request_capacity();
        let vision_graphs = manifest
            .graphs
            .iter()
            .map(|graph| {
                if graph.kind != GraphKind::Vision {
                    return Ok(None);
                }
                if !config.contract.vision.enabled() {
                    return Err("vision graph requires enabled vision capabilities".into());
                }
                let layout = config
                    .contract
                    .frontend
                    .image_layout
                    .ok_or("vision graph requires a prepared image layout")?;
                let semantics = config.contract.graph(&graph.name)?;
                let inputs = semantics
                    .inputs
                    .iter()
                    .map(|binding| {
                        let buffer = manifest.buffer(&binding.buffer)?;
                        let elements = buffer.nbytes / buffer.dtype.size();
                        if binding.indexing != InputIndexing::Scalar {
                            return Err(format!(
                                "vision input {} must use Scalar indexing, got {:?}",
                                binding.buffer, binding.indexing
                            )
                            .into());
                        }
                        use ValueSource::*;
                        match binding.source {
                            RequestSlot => {
                                if elements != 1
                                    || !matches!(buffer.dtype, Dtype::Int32 | Dtype::Int64)
                                {
                                    return Err(format!(
                                        "invalid shape or dtype for vision RequestSlot input {}",
                                        binding.buffer
                                    )
                                    .into());
                                }
                                let max_slot =
                                    i64::try_from(request_capacity.saturating_sub(1))
                                        .map_err(|_| Error::from("request_capacity exceeds i64"))?;
                                let min_adj = 0i64.checked_add(binding.value_offset).ok_or_else(
                                    || Error::from("vision RequestSlot value_offset overflows i64"),
                                )?;
                                let max_adj =
                                    max_slot.checked_add(binding.value_offset).ok_or_else(|| {
                                        Error::from("vision RequestSlot value_offset overflows i64")
                                    })?;
                                if buffer.dtype == Dtype::Int32
                                    && (i32::try_from(min_adj).is_err()
                                        || i32::try_from(max_adj).is_err())
                                {
                                    return Err(format!(
                                        "vision int32 input {} cannot represent adjusted slot range [{min_adj}, {max_adj}]",
                                        binding.buffer
                                    )
                                    .into());
                                }
                            }
                            RequestGeneration => {
                                if elements != 1
                                    || buffer.dtype != Dtype::Int64
                                    || binding.value_offset != 0
                                {
                                    return Err(format!(
                                        "invalid shape, dtype, or value_offset for vision RequestGeneration input {}",
                                        binding.buffer
                                    )
                                    .into());
                                }
                            }
                            ImageFeatureSlot => {
                                if elements != 1
                                    || !matches!(buffer.dtype, Dtype::Int32 | Dtype::Int64)
                                    || config.contract.vision.feature_slots == 0
                                {
                                    return Err(format!(
                                        "invalid shape or dtype for vision ImageFeatureSlot input {}",
                                        binding.buffer
                                    )
                                    .into());
                                }
                                let max_slot = i64::try_from(
                                    config.contract.vision.feature_slots.saturating_sub(1),
                                )
                                .map_err(|_| Error::from("feature_slots exceeds i64"))?;
                                let min_adj = 0i64.checked_add(binding.value_offset).ok_or_else(
                                    || Error::from("vision ImageFeatureSlot value_offset overflows i64"),
                                )?;
                                let max_adj =
                                    max_slot.checked_add(binding.value_offset).ok_or_else(|| {
                                        Error::from(
                                            "vision ImageFeatureSlot value_offset overflows i64",
                                        )
                                    })?;
                                if buffer.dtype == Dtype::Int32
                                    && (i32::try_from(min_adj).is_err()
                                        || i32::try_from(max_adj).is_err())
                                {
                                    return Err(format!(
                                        "vision int32 input {} cannot represent adjusted feature slot range [{min_adj}, {max_adj}]",
                                        binding.buffer
                                    )
                                    .into());
                                }
                            }
                            ImageTensor => {
                                if binding.value_offset != 0 {
                                    return Err(format!(
                                        "vision ImageTensor input {} does not support nonzero value_offset",
                                        binding.buffer
                                    )
                                    .into());
                                }
                                let (expected_dtype, expected_elements) =
                                    crate::frontend::images::packing::tensor_layout(
                                        layout,
                                        &config.contract.vision,
                                        &binding.tensor,
                                        graph.token_capacity,
                                    )?;
                                if buffer.dtype != expected_dtype || elements < expected_elements {
                                    return Err(format!(
                                        "vision ImageTensor input {} ({:?}, {} elems) does not match expected layout ({:?}, {} elems)",
                                        binding.buffer, buffer.dtype, elements, expected_dtype, expected_elements
                                    )
                                    .into());
                                }
                                if binding.tensor == "vision_pixel_values" && buffer.shape.len() >= 2
                                {
                                    let row_width: usize = buffer.shape[1..].iter().product();
                                    let expected_width =
                                        crate::frontend::images::packing::pixel_row_width(
                                            layout,
                                            &config.contract.vision,
                                        )?;
                                    if row_width != expected_width {
                                        return Err(
                                            "vision_pixel_values buffer shape differs from its row layout"
                                                .into(),
                                        );
                                    }
                                }
                            }
                            other => {
                                return Err(format!(
                                    "unsupported vision input value source {other:?} on buffer {}",
                                    binding.buffer
                                )
                                .into());
                            }
                        }
                        Ok(BoundEncodeInput {
                            binding: binding.clone(),
                            dtype: buffer.dtype,
                            width: elements,
                            elements,
                        })
                    })
                    .collect::<Result<Vec<_>>>()?;
                Ok(Some(BoundEncodeGraph {
                    _semantics: semantics.clone(),
                    inputs,
                    batch: graph.batch_capacity,
                    tokens: graph.token_capacity,
                    packed_tokens: graph.packed_tokens(),
                }))
            })
            .collect::<Result<Vec<_>>>()?;
        let graphs = manifest
            .graphs
            .iter()
            .map(|graph| {
                if graph.kind != GraphKind::Encode {
                    return Ok(None);
                }
                let semantics = config.contract.graph(&graph.name)?;
                let inputs = semantics
                    .inputs
                    .iter()
                    .map(|binding| {
                        let buffer = manifest.buffer(&binding.buffer)?;
                        let elements = buffer.nbytes / buffer.dtype.size();
                        let width = match binding.indexing {
                            InputIndexing::Scalar => elements,
                            _ => buffer.shape.get(1..).unwrap_or(&[]).iter().product(),
                        };
                        use InputIndexing::*;
                        use ValueSource::*;
                        let row_or_single_scalar = matches!(
                            binding.indexing,
                            SubmissionRow | RequestRow | ActiveRow
                        ) || (binding.indexing == Scalar && graph.batch_capacity == 1);
                        let valid_indexing = match binding.source {
                            LiveRows | SharedPrefixLength => binding.indexing == Scalar,
                            Constant => binding.indexing != PackedToken,
                            PromptToken | PromptPosition => binding.indexing == PackedToken,
                            RequestSlot | RequestGeneration | QueryLength | ImageFeatureSlot => {
                                if binding.source == ImageFeatureSlot
                                    && !config.contract.vision.enabled()
                                {
                                    return Err(format!(
                                        "encode ImageFeatureSlot input {} requires enabled vision",
                                        binding.buffer
                                    )
                                    .into());
                                }
                                row_or_single_scalar
                            }
                            CoreParameter => matches!(
                                binding.indexing,
                                SubmissionRow | RequestRow | ActiveRow
                            ),
                            _ => {
                                return Err(format!(
                                    "unsupported encode value source {:?} on buffer {}",
                                    binding.source, binding.buffer
                                )
                                .into());
                            }
                        };
                        if !valid_indexing {
                            return Err(format!(
                                "encode input {} has incompatible indexing {:?}",
                                binding.buffer, binding.indexing
                            )
                            .into());
                        }
                        if matches!(binding.indexing, SubmissionRow | RequestRow | ActiveRow) {
                            let required_rows = if binding.indexing == RequestRow {
                                request_capacity
                            } else {
                                graph.batch_capacity
                            };
                            if required_rows
                                .checked_mul(width)
                                .is_none_or(|required| elements < required)
                            {
                                return Err(
                                    "encode row input cannot cover prepared batch or request slots"
                                        .into(),
                                );
                            }
                        }
                        if binding.indexing == PackedToken {
                            let required_tokens = graph.packed_tokens();
                            if required_tokens
                                .checked_mul(width)
                                .is_none_or(|required| elements < required)
                            {
                                return Err(
                                    "packed encode input cannot cover graph packed token capacity"
                                        .into(),
                                );
                            }
                        }
                        let expected_width = match binding.source {
                            Constant if binding.indexing == Scalar => width,
                            _ => 1,
                        };
                        let dtype_ok = match binding.source {
                            RequestGeneration => buffer.dtype == Dtype::Int64,
                            CoreParameter => buffer.dtype == Dtype::Float32,
                            _ => matches!(buffer.dtype, Dtype::Int32 | Dtype::Int64),
                        };
                        if width == 0 || width != expected_width || !dtype_ok {
                            return Err(format!(
                                "invalid shape or dtype for encode input {}",
                                binding.buffer
                            )
                            .into());
                        }
                        let domain: Option<(i64, i64)> = match binding.source {
                            PromptToken => {
                                let max_tok = i64::try_from(config.contract.input_vocabulary - 1)
                                    .map_err(|_| {
                                        Error::from("encode input_vocabulary exceeds i64 range")
                                    })?;
                                Some((0, max_tok))
                            }
                            PromptPosition => {
                                let max_pos =
                                    i64::try_from(graph.token_capacity.saturating_sub(1))
                                        .map_err(|_| {
                                            Error::from("encode token_capacity exceeds i64 range")
                                        })?;
                                Some((0, max_pos))
                            }
                            QueryLength => {
                                let max_len = i64::try_from(graph.token_capacity).map_err(|_| {
                                    Error::from("encode token_capacity exceeds i64 range")
                                })?;
                                Some((1, max_len))
                            }
                            SharedPrefixLength => {
                                let max_len = i64::try_from(graph.token_capacity).map_err(|_| {
                                    Error::from("encode token_capacity exceeds i64 range")
                                })?;
                                Some((0, max_len))
                            }
                            LiveRows => {
                                let max_rows =
                                    i64::try_from(graph.batch_capacity).map_err(|_| {
                                        Error::from("encode batch_capacity exceeds i64 range")
                                    })?;
                                Some((1, max_rows))
                            }
                            RequestSlot => {
                                let max_slot =
                                    i64::try_from(graph.batch_capacity.saturating_sub(1))
                                        .map_err(|_| {
                                            Error::from("encode batch_capacity exceeds i64 range")
                                        })?;
                                Some((0, max_slot))
                            }
                            ImageFeatureSlot => {
                                let max_slot = i64::try_from(
                                    config.contract.vision.feature_slots.saturating_sub(1),
                                )
                                .map_err(|_| Error::from("feature_slots exceeds i64 range"))?;
                                Some((0, max_slot))
                            }
                            Constant => Some((0, 0)),
                            RequestGeneration => {
                                if binding.value_offset != 0 {
                                    return Err(format!(
                                        "encode RequestGeneration input {} does not support nonzero value_offset {}",
                                        binding.buffer, binding.value_offset
                                    )
                                    .into());
                                }
                                None
                            }
                            CoreParameter => None,
                            _ => unreachable!(),
                        };
                        if let Some((min_val, max_val)) = domain {
                            let min_adj =
                                min_val.checked_add(binding.value_offset).ok_or_else(|| {
                                    format!(
                                        "encode input {} value domain overflows i64 with value_offset {}",
                                        binding.buffer, binding.value_offset
                                    )
                                })?;
                            let max_adj =
                                max_val.checked_add(binding.value_offset).ok_or_else(|| {
                                    format!(
                                        "encode input {} value domain overflows i64 with value_offset {}",
                                        binding.buffer, binding.value_offset
                                    )
                                })?;
                            if buffer.dtype == Dtype::Int32
                                && (i32::try_from(min_adj).is_err()
                                    || i32::try_from(max_adj).is_err()
                                    || i32::try_from(binding.padding).is_err())
                            {
                                return Err(format!(
                                    "encode int32 input {} cannot represent full admitted domain [{min_adj}, {max_adj}] or padding {}",
                                    binding.buffer, binding.padding
                                )
                                .into());
                            }
                        }
                        Ok(BoundEncodeInput {
                            binding: binding.clone(),
                            dtype: buffer.dtype,
                            width,
                            elements,
                        })
                    })
                    .collect::<Result<Vec<_>>>()?;
                Ok(Some(BoundEncodeGraph {
                    _semantics: semantics.clone(),
                    inputs,
                    batch: graph.batch_capacity,
                    tokens: graph.token_capacity,
                    packed_tokens: graph.packed_tokens(),
                }))
            })
            .collect::<Result<Vec<_>>>()?;

        let max_elements = graphs
            .iter()
            .flatten()
            .flat_map(|g| &g.inputs)
            .map(|b| b.elements)
            .max()
            .unwrap_or(0);
        let core_param_cap = graphs
            .iter()
            .flatten()
            .flat_map(|g| &g.inputs)
            .filter(|b| b.binding.source == ValueSource::CoreParameter)
            .map(|b| b.elements)
            .max()
            .unwrap_or(0);
        Ok(Self {
            graphs,
            vision_graphs,
            request_capacity,
            staging: UploadBatch::default(),
            integers: Vec::with_capacity(max_elements),
            core_parameters: Vec::with_capacity(core_param_cap),
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn pack_vision(
        &mut self,
        graph_index: usize,
        config: &ModelConfig,
        slot: usize,
        generation: u64,
        image_slot: usize,
        images: &crate::frontend::images::ProcessedImages,
        image: usize,
        destination_feature_offset: usize,
    ) -> Result<()> {
        let graph = self
            .vision_graphs
            .get(graph_index)
            .and_then(Option::as_ref)
            .ok_or("vision launch references an unknown or non-vision graph index")?;
        let handle = crate::scheduler::RequestHandle {
            slot: u32::try_from(slot).map_err(|_| Error::from("vision slot exceeds u32"))?,
            generation,
        };
        let tensors = crate::frontend::images::packing::prepare(
            config,
            handle,
            images,
            image,
            destination_feature_offset,
        )?;
        let uploads = tensors.uploads();
        self.staging.clear();
        for input in &graph.inputs {
            match input.binding.source {
                ValueSource::RequestSlot => {
                    write_adjusted(&mut self.staging, input, 0, &[slot as i64])?;
                }
                ValueSource::RequestGeneration => {
                    write_adjusted(&mut self.staging, input, 0, &[generation as i64])?;
                }
                ValueSource::ImageFeatureSlot => {
                    if image_slot >= config.contract.vision.feature_slots {
                        return Err("image feature slot exceeds the prepared arena".into());
                    }
                    write_adjusted(&mut self.staging, input, 0, &[image_slot as i64])?;
                }
                ValueSource::ImageTensor => {
                    let tensor = uploads
                        .iter()
                        .find(|t| t.buffer == input.binding.tensor)
                        .ok_or("image layout did not produce a required tensor")?;
                    if tensor
                        .offset
                        .checked_add(tensor.bytes.len())
                        .is_none_or(|end| end > input.elements * input.dtype.size())
                    {
                        return Err("prepared image upload exceeds vision buffer capacity".into());
                    }
                    self.staging.put(
                        &input.binding.buffer,
                        tensor.offset,
                        tensor.bytes.iter().copied(),
                    );
                }
                other => {
                    return Err(format!(
                        "unsupported vision input value source {other:?} on buffer {}",
                        input.binding.buffer
                    )
                    .into());
                }
            }
        }
        Ok(())
    }

    pub(crate) fn pack(
        &mut self,
        graph_index: usize,
        lanes: &[PackedEncodeLane<'_>],
        shared_prefix_len: usize,
        core_parameters: &CoreParameters,
    ) -> Result<()> {
        let graph = self
            .graphs
            .get(graph_index)
            .and_then(Option::as_ref)
            .ok_or("encode launch references an unknown or non-encode graph index")?;
        if lanes.is_empty() || lanes.len() > graph.batch {
            return Err("encode lane count exceeds graph batch capacity".into());
        }
        let mut total_tokens = 0usize;
        for lane in lanes {
            if lane.tokens.is_empty() || lane.tokens.len() > graph.tokens {
                return Err("encode item length exceeds bucket token_capacity".into());
            }
            if shared_prefix_len > lane.tokens.len() {
                return Err("encode shared_prefix_len exceeds item token length".into());
            }
            total_tokens = total_tokens
                .checked_add(lane.tokens.len())
                .ok_or("encode packed token count overflow")?;
        }
        if total_tokens > graph.packed_tokens {
            return Err("encode packed token count exceeds bucket packed_token_capacity".into());
        }

        self.staging.clear();
        for input in &graph.inputs {
            let binding = &input.binding;
            match binding.indexing {
                InputIndexing::Scalar => {
                    self.integers.clear();
                    if binding.source == ValueSource::ImageFeatureSlot
                        && lanes[0].image_feature_slot.is_none()
                    {
                        self.integers.resize(input.width, binding.padding);
                        write_raw(&mut self.staging, input, 0, &self.integers)?;
                        continue;
                    }
                    let scalar = match binding.source {
                        ValueSource::Constant => 0i64,
                        ValueSource::LiveRows => lanes.len() as i64,
                        ValueSource::SharedPrefixLength => shared_prefix_len as i64,
                        ValueSource::RequestSlot => 0i64,
                        ValueSource::RequestGeneration => lanes[0].generation as i64,
                        ValueSource::QueryLength => lanes[0].tokens.len() as i64,
                        ValueSource::ImageFeatureSlot => {
                            lanes[0].image_feature_slot.expect("checked above") as i64
                        }
                        other => {
                            return Err(format!(
                                "unsupported scalar encode value source {other:?}"
                            )
                            .into());
                        }
                    };
                    self.integers.resize(input.width, scalar);
                    write_adjusted(&mut self.staging, input, 0, &self.integers)?;
                }
                InputIndexing::SubmissionRow
                | InputIndexing::RequestRow
                | InputIndexing::ActiveRow => {
                    let row_extent = match binding.indexing {
                        InputIndexing::ActiveRow => lanes.len(),
                        InputIndexing::RequestRow => self.request_capacity.min(input.elements),
                        InputIndexing::SubmissionRow => {
                            if input.elements >= self.request_capacity {
                                self.request_capacity
                            } else {
                                graph.batch
                            }
                        }
                        _ => unreachable!(),
                    };
                    if binding.source == ValueSource::CoreParameter {
                        let value = *core_parameters
                            .get(&binding.parameter)
                            .ok_or("missing resolved core parameter for encode graph")?;
                        self.core_parameters.clear();
                        self.core_parameters.resize(row_extent, 0.0f32);
                        for row in 0..lanes.len() {
                            self.core_parameters[row] = value;
                        }
                        self.staging.i32(
                            &binding.buffer,
                            0,
                            self.core_parameters.iter().map(|v| v.to_bits() as i32),
                        );
                        continue;
                    }
                    self.integers.clear();
                    let pad = binding.padding;
                    for row in 0..row_extent {
                        if let Some(lane) = lanes.get(row) {
                            let val_opt = match binding.source {
                                ValueSource::Constant => Some(0i64),
                                ValueSource::RequestSlot => Some(row as i64),
                                ValueSource::RequestGeneration => Some(lane.generation as i64),
                                ValueSource::QueryLength => Some(lane.tokens.len() as i64),
                                ValueSource::ImageFeatureSlot => {
                                    lane.image_feature_slot.map(|s| s as i64)
                                }
                                other => {
                                    return Err(format!(
                                        "unsupported row encode value source {other:?}"
                                    )
                                    .into());
                                }
                            };
                            if let Some(val) = val_opt {
                                let adjusted = val
                                    .checked_add(binding.value_offset)
                                    .ok_or("encode input value overflow")?;
                                self.integers.push(adjusted);
                            } else {
                                self.integers.push(pad);
                            }
                        } else {
                            self.integers.push(pad);
                        }
                    }
                    write_raw(&mut self.staging, input, 0, &self.integers)?;
                }
                InputIndexing::PackedToken => {
                    self.integers.clear();
                    let pad = binding.padding;
                    match binding.source {
                        ValueSource::PromptToken => {
                            for lane in lanes {
                                for &tok in lane.tokens {
                                    let adjusted = i64::from(tok)
                                        .checked_add(binding.value_offset)
                                        .ok_or("encode token value overflow")?;
                                    self.integers.push(adjusted);
                                }
                            }
                        }
                        ValueSource::PromptPosition => {
                            for lane in lanes {
                                for pos in 0..lane.tokens.len() {
                                    let adjusted = (pos as i64)
                                        .checked_add(binding.value_offset)
                                        .ok_or("encode position value overflow")?;
                                    self.integers.push(adjusted);
                                }
                            }
                        }
                        other => {
                            return Err(format!(
                                "unsupported packed encode value source {other:?}"
                            )
                            .into());
                        }
                    }
                    self.integers.resize(graph.packed_tokens, pad);
                    write_raw(&mut self.staging, input, 0, &self.integers)?;
                }
            }
        }
        Ok(())
    }

    pub(crate) fn with_uploads<R>(&self, f: impl FnOnce(&[Upload<'_>]) -> R) -> R {
        self.staging.with_uploads(f)
    }
}

pub(crate) struct PackedEncodeLane<'a> {
    pub(crate) generation: u64,
    pub(crate) tokens: &'a [u32],
    pub(crate) image_feature_slot: Option<usize>,
}

fn write_adjusted(
    staging: &mut UploadBatch,
    input: &BoundEncodeInput,
    offset: usize,
    values: &[i64],
) -> Result<()> {
    if offset
        .checked_add(values.len())
        .is_none_or(|end| end > input.elements)
    {
        return Err("packed encode values exceed prepared input storage".into());
    }
    let byte_offset = offset
        .checked_mul(input.dtype.size())
        .ok_or("packed encode byte offset overflow")?;
    let value_offset = input.binding.value_offset;
    match input.dtype {
        Dtype::Int64 => {
            for &value in values {
                if value.checked_add(value_offset).is_none() {
                    return Err("encode input value overflow".into());
                }
            }
            staging.i64(
                &input.binding.buffer,
                byte_offset,
                values.iter().map(|&v| v + value_offset),
            );
        }
        Dtype::Int32 => {
            for &value in values {
                let adjusted = value
                    .checked_add(value_offset)
                    .ok_or("encode input value overflow")?;
                if i32::try_from(adjusted).is_err() {
                    return Err("encode input value exceeds int32".into());
                }
            }
            staging.i32(
                &input.binding.buffer,
                byte_offset,
                values.iter().map(|&v| (v + value_offset) as i32),
            );
        }
        _ => return Err("integer encode source requires an integer buffer".into()),
    }
    Ok(())
}

fn write_raw(
    staging: &mut UploadBatch,
    input: &BoundEncodeInput,
    offset: usize,
    values: &[i64],
) -> Result<()> {
    if offset
        .checked_add(values.len())
        .is_none_or(|end| end > input.elements)
    {
        return Err("packed encode values exceed prepared input storage".into());
    }
    let byte_offset = offset
        .checked_mul(input.dtype.size())
        .ok_or("packed encode byte offset overflow")?;
    match input.dtype {
        Dtype::Int64 => staging.i64(&input.binding.buffer, byte_offset, values.iter().copied()),
        Dtype::Int32 => {
            if values.iter().any(|&v| i32::try_from(v).is_err()) {
                return Err("encode input value exceeds int32".into());
            }
            staging.i32(
                &input.binding.buffer,
                byte_offset,
                values.iter().map(|&v| v as i32),
            );
        }
        _ => return Err("integer encode source requires an integer buffer".into()),
    }
    Ok(())
}

/// Graph execution surface used by the encode worker thread.
pub(crate) trait EncodeExecutor: 'static {
    fn can_submit_step(
        &self,
        graph: usize,
        requires_empty_queue: bool,
        blocks_following: bool,
    ) -> bool;
    fn next_fence(&self) -> Result<Fence>;
    fn submit_step(
        &mut self,
        graph: usize,
        uploads: &[Upload<'_>],
        requires_empty_queue: bool,
        blocks_following: bool,
    ) -> Result<Option<Fence>>;
    fn poll(&mut self) -> Result<Option<FrameCompletion>>;
    fn park(&self) -> bool;
    fn outstanding(&self) -> usize;
    fn has_async_transfers(&self) -> bool;
    fn synchronize_idle(&self) -> Result<()>;
    fn validate_peers_sleep(&mut self, level: SleepLevel) -> Result<()>;
    fn sleep_peers(&mut self, level: SleepLevel, timeout: Duration) -> Result<Option<SleepOutcome>>;
    fn downgrade_peers(&mut self, timeout: Duration) -> Result<Option<SleepOutcome>>;
    fn wake_peers(
        &mut self,
        current_level: SleepLevel,
        timeout: Duration,
    ) -> Result<Option<WakeOutcome>>;
    fn coordinates_wake_tuning(&self) -> bool {
        false
    }
    fn replay_wake_tuning(&mut self, _timeout: Duration) -> Result<()> {
        Ok(())
    }
    fn close(&mut self) -> Shutdown;
}

impl EncodeExecutor for RankExecutor {
    fn can_submit_step(
        &self,
        graph: usize,
        requires_empty_queue: bool,
        blocks_following: bool,
    ) -> bool {
        RankExecutor::can_submit_step(self, graph, requires_empty_queue, blocks_following)
    }

    fn next_fence(&self) -> Result<Fence> {
        RankExecutor::next_fence(self)
    }

    fn submit_step(
        &mut self,
        graph: usize,
        uploads: &[Upload<'_>],
        requires_empty_queue: bool,
        blocks_following: bool,
    ) -> Result<Option<Fence>> {
        RankExecutor::submit_step(self, graph, uploads, requires_empty_queue, blocks_following)
    }

    fn poll(&mut self) -> Result<Option<FrameCompletion>> {
        RankExecutor::poll(self)
    }

    fn park(&self) -> bool {
        RankExecutor::park(self)
    }

    fn outstanding(&self) -> usize {
        RankExecutor::outstanding(self)
    }

    fn has_async_transfers(&self) -> bool {
        RankExecutor::manifest(self).async_transfers.is_some()
    }

    fn synchronize_idle(&self) -> Result<()> {
        RankExecutor::synchronize_idle(self)
    }

    fn validate_peers_sleep(&mut self, level: SleepLevel) -> Result<()> {
        RankExecutor::validate_peers_sleep(self, level)
    }

    fn sleep_peers(&mut self, level: SleepLevel, timeout: Duration) -> Result<Option<SleepOutcome>> {
        RankExecutor::sleep_peers(self, level, timeout)
    }

    fn downgrade_peers(&mut self, timeout: Duration) -> Result<Option<SleepOutcome>> {
        RankExecutor::downgrade_peers(self, timeout)
    }

    fn wake_peers(
        &mut self,
        current_level: SleepLevel,
        timeout: Duration,
    ) -> Result<Option<WakeOutcome>> {
        RankExecutor::wake_peers(self, current_level, timeout)
    }

    fn coordinates_wake_tuning(&self) -> bool {
        RankExecutor::coordinates_wake_tuning(self)
    }

    fn replay_wake_tuning(&mut self, timeout: Duration) -> Result<()> {
        RankExecutor::replay_wake_tuning(self, timeout)
    }

    fn close(&mut self) -> Shutdown {
        RankExecutor::close(self)
    }
}

use super::zero_kv_sleep::{
    AdmissionGate, SLEEP_PHASE_AWAKE, SLEEP_PHASE_MASK, ZeroKvAdminCommand, ZeroKvSleepExecutor,
    ZeroKvSleepHandles, check_transfer_health_with_phase, collect_async_transfer_health,
    require_sleep_controller,
};

/// Upper bound on items admitted in one stateless encode request (`/v1/embeddings` or `/v1/rerank`).
pub(crate) const MAX_ENCODE_ITEMS_PER_REQUEST: usize = 4096;

/// Upper bound on total float32 output elements (`items * dim`) allocated for one request (256 MiB).
pub(crate) const MAX_ENCODE_OUTPUT_FLOATS_PER_REQUEST: usize = 64 * 1024 * 1024;

/// Upper bound on total materialized input tokens across all items of one request (64 MiB of `u32`).
pub(crate) const MAX_ENCODE_TOTAL_TOKENS_PER_REQUEST: usize = 16 * 1024 * 1024;

struct IncomingEncode {
    request: EncodeRequest,
    item_images: Vec<Vec<Arc<crate::frontend::images::ProcessedImages>>>,
    response: oneshot::Sender<Result<EncodeResponse>>,
    cancelled: Arc<AtomicBool>,
}

impl IncomingEncode {
    fn is_cancelled(&self) -> bool {
        self.cancelled.load(Ordering::Acquire) || self.response.is_closed()
    }
}

type EncodeAdmissionGate = AdmissionGate<IncomingEncode>;
type EncodeAdminCommand = ZeroKvAdminCommand;

struct EncodeSleepAdapter<'a, E>(&'a mut E);

impl<E: EncodeExecutor> ZeroKvSleepExecutor for EncodeSleepAdapter<'_, E> {
    fn has_async_transfers(&self) -> bool {
        self.0.has_async_transfers()
    }
    fn synchronize_idle(&self) -> Result<()> {
        self.0.synchronize_idle()
    }
    fn validate_peers_sleep(&mut self, level: SleepLevel) -> Result<()> {
        self.0.validate_peers_sleep(level)
    }
    fn sleep_peers(&mut self, level: SleepLevel, timeout: Duration) -> Result<Option<SleepOutcome>> {
        self.0.sleep_peers(level, timeout)
    }
    fn downgrade_peers(&mut self, timeout: Duration) -> Result<Option<SleepOutcome>> {
        self.0.downgrade_peers(timeout)
    }
    fn wake_peers(
        &mut self,
        current_level: SleepLevel,
        timeout: Duration,
    ) -> Result<Option<WakeOutcome>> {
        self.0.wake_peers(current_level, timeout)
    }
    fn coordinates_wake_tuning(&self) -> bool {
        self.0.coordinates_wake_tuning()
    }
    fn replay_wake_tuning(&mut self, timeout: Duration) -> Result<()> {
        self.0.replay_wake_tuning(timeout)
    }
}

struct ActiveEncodeRequest {
    output: EncodeOutputSelection,
    dim: usize,
    item_count: usize,
    core_parameters: CoreParameters,
    values: Vec<f32>,
    remaining: usize,
    response: Option<oneshot::Sender<Result<EncodeResponse>>>,
    cancelled: Arc<AtomicBool>,
    terminal_recorded: bool,
    pending_reaped: bool,
}

impl ActiveEncodeRequest {
    fn is_cancelled(&self) -> bool {
        self.cancelled.load(Ordering::Acquire)
            || self
                .response
                .as_ref()
                .is_none_or(oneshot::Sender::is_closed)
    }
}

struct PendingEncodeItem {
    request_id: u64,
    item_index: usize,
    tokens: Vec<u32>,
    shared_prefix_len: usize,
    images: Vec<Arc<crate::frontend::images::ProcessedImages>>,
}

fn same_image_arcs(
    a: &[Arc<crate::frontend::images::ProcessedImages>],
    b: &[Arc<crate::frontend::images::ProcessedImages>],
) -> bool {
    a.len() == b.len() && a.iter().zip(b.iter()).all(|(x, y)| Arc::ptr_eq(x, y))
}

struct DispatchedLane {
    request_id: u64,
    item_index: usize,
    generation: u64,
}

struct InFlightEncode {
    fence: Fence,
    graph_index: usize,
    bucket_index: usize,
    lanes: Vec<DispatchedLane>,
}

fn core_parameters_bit_equal(a: &CoreParameters, b: &CoreParameters) -> bool {
    a.len() == b.len()
        && a.iter()
            .all(|(k, v)| b.get(k).is_some_and(|other| v.to_bits() == other.to_bits()))
}

struct EncodeWorker {
    config: Arc<ModelConfig>,
    catalog: EncodeCatalog,
    inputs: EncodeInputs,
    receiver: mpsc::Receiver<IncomingEncode>,
    admin_rx: mpsc::Receiver<EncodeAdminCommand>,
    stop: Arc<AtomicBool>,
    sleep_handles: ZeroKvSleepHandles<IncomingEncode>,
    next_request_id: u64,
    next_generation: u64,
    active_requests: BTreeMap<u64, ActiveEncodeRequest>,
    pending_items: VecDeque<PendingEncodeItem>,
    in_flight: Option<InFlightEncode>,
    batch_items_scratch: Vec<PendingEncodeItem>,
    lanes_scratch: Vec<DispatchedLane>,
    lane_feature_slots_scratch: Vec<Option<usize>>,
    decoded_scratch: Vec<f32>,
    decoded_lanes_scratch: Vec<Option<(usize, usize)>>,
}

impl EncodeWorker {
    #[allow(clippy::too_many_arguments)]
    fn new(
        config: Arc<ModelConfig>,
        catalog: EncodeCatalog,
        inputs: EncodeInputs,
        receiver: mpsc::Receiver<IncomingEncode>,
        admin_rx: mpsc::Receiver<EncodeAdminCommand>,
        stop: Arc<AtomicBool>,
        sleep_handles: ZeroKvSleepHandles<IncomingEncode>,
    ) -> Self {
        let max_batch = catalog.max_batch();
        let max_dim = catalog
            .embedding_dim()
            .unwrap_or(0)
            .max(catalog.score_dim().unwrap_or(0));
        Self {
            config,
            catalog,
            inputs,
            receiver,
            admin_rx,
            stop,
            sleep_handles,
            next_request_id: 1,
            next_generation: 1,
            active_requests: BTreeMap::new(),
            pending_items: VecDeque::new(),
            in_flight: None,
            batch_items_scratch: Vec::with_capacity(max_batch),
            lanes_scratch: Vec::with_capacity(max_batch),
            lane_feature_slots_scratch: Vec::with_capacity(max_batch),
            decoded_scratch: Vec::with_capacity(max_batch.saturating_mul(max_dim)),
            decoded_lanes_scratch: Vec::with_capacity(max_batch),
        }
    }

    fn sleeping_level(&self) -> Option<SleepLevel> {
        self.sleep_handles.sleeping_level()
    }

    fn update_metrics(&self) {
        let active = self.in_flight.as_ref().map_or(0, |f| f.lanes.len());
        let free = self.catalog.max_batch().saturating_sub(active);
        self.sleep_handles.metrics.diffusion_scheduler(active, free, 0);
        self.sleep_handles
            .metrics
            .pending
            .store(self.pending_items.len() as u64, Ordering::Relaxed);
    }

    fn check_async_transfers(&self) -> Result<()> {
        self.sleep_handles.check_async_transfers()
    }

    fn enqueue_incoming(&mut self, incoming: IncomingEncode) {
        if incoming.is_cancelled() {
            self.sleep_handles
                .metrics
                .cancelled
                .fetch_add(1, Ordering::Relaxed);
            return;
        }
        let dim = match incoming.request.output {
            EncodeOutputSelection::Embedding => self.catalog.embedding_dim(),
            EncodeOutputSelection::Score => self.catalog.score_dim(),
        };
        let Some(dim) = dim else {
            let _ = incoming.response.send(Err(Error::admission(
                AdmissionError::Feature,
                "requested encode output is not provided by this model core",
            )));
            self.sleep_handles
                .metrics
                .failed
                .fetch_add(1, Ordering::Relaxed);
            return;
        };
        let item_count = incoming.request.items.len();
        if item_count
            .checked_mul(dim)
            .is_none_or(|n| item_count > MAX_ENCODE_ITEMS_PER_REQUEST || n > MAX_ENCODE_OUTPUT_FLOATS_PER_REQUEST)
        {
            let _ = incoming.response.send(Err(Error::admission(
                AdmissionError::Invalid,
                "encode request exceeds maximum output element budget",
            )));
            self.sleep_handles
                .metrics
                .failed
                .fetch_add(1, Ordering::Relaxed);
            return;
        }
        let request_id = self.next_request_id;
        self.next_request_id = self.next_request_id.wrapping_add(1).max(1);
        self.sleep_handles
            .metrics
            .admitted
            .fetch_add(1, Ordering::Relaxed);
        self.active_requests.insert(
            request_id,
            ActiveEncodeRequest {
                output: incoming.request.output,
                dim,
                item_count,
                core_parameters: incoming.request.core_parameters,
                values: Vec::new(),
                remaining: item_count,
                response: Some(incoming.response),
                cancelled: incoming.cancelled,
                terminal_recorded: false,
                pending_reaped: false,
            },
        );
        let mut item_images = incoming.item_images.into_iter();
        for (item_index, item) in incoming.request.items.into_iter().enumerate() {
            self.pending_items.push_back(PendingEncodeItem {
                request_id,
                item_index,
                tokens: item.tokens,
                shared_prefix_len: item.shared_prefix_len,
                images: item_images.next().unwrap_or_default(),
            });
        }
    }

    fn drain_incoming(&mut self) -> ControlFlow<(), bool> {
        let mut received = false;
        loop {
            match self.receiver.try_recv() {
                Ok(incoming) => {
                    received = true;
                    self.enqueue_incoming(incoming);
                }
                Err(mpsc::TryRecvError::Empty) => return ControlFlow::Continue(received),
                Err(mpsc::TryRecvError::Disconnected) => return ControlFlow::Break(()),
            }
        }
    }

    fn reap_cancelled_pending(&mut self) -> bool {
        let mut changed = false;
        let mut any_cancelled_pending = false;
        for req in self.active_requests.values_mut() {
            if req.is_cancelled() {
                if !req.terminal_recorded {
                    req.terminal_recorded = true;
                    req.response.take();
                    self.sleep_handles
                        .metrics
                        .cancelled
                        .fetch_add(1, Ordering::Relaxed);
                    changed = true;
                }
                // Release output storage immediately even if queued behind live requests.
                if !req.values.is_empty() {
                    req.values = Vec::new();
                    changed = true;
                }
                if !req.pending_reaped {
                    req.pending_reaped = true;
                    any_cancelled_pending = true;
                }
            }
        }
        if !any_cancelled_pending {
            return changed;
        }
        let mut remaining_pending = self.pending_items.len();
        while remaining_pending > 0 {
            remaining_pending -= 1;
            let item = self.pending_items.pop_front().unwrap();
            let cancelled = self
                .active_requests
                .get(&item.request_id)
                .is_none_or(ActiveEncodeRequest::is_cancelled);
            if cancelled {
                self.discard_cancelled_item(item.request_id);
                changed = true;
            } else {
                self.pending_items.push_back(item);
            }
        }
        changed
    }

    fn discard_cancelled_item(&mut self, request_id: u64) {
        let remove = if let Some(req) = self.active_requests.get_mut(&request_id) {
            if !req.terminal_recorded {
                req.terminal_recorded = true;
                req.response.take();
                self.sleep_handles
                    .metrics
                    .cancelled
                    .fetch_add(1, Ordering::Relaxed);
            }
            if !req.values.is_empty() {
                req.values = Vec::new();
            }
            req.remaining = req.remaining.saturating_sub(1);
            req.remaining == 0
        } else {
            false
        };
        if remove {
            self.active_requests.remove(&request_id);
        }
    }

    fn poll_completion<E: EncodeExecutor>(&mut self, executor: &mut E) -> Result<bool> {
        let Some(completion) = executor.poll()? else {
            return Ok(false);
        };
        let in_flight = self
            .in_flight
            .take()
            .ok_or("unexpected encode completion with no in-flight batch")?;
        if completion.fence != in_flight.fence || completion.graph_index != in_flight.graph_index {
            return Err(Error::execution(
                ExecutionError::Completion,
                "encode completion fence or graph_index mismatch",
            ));
        }
        let bucket = self
            .catalog
            .buckets()
            .get(in_flight.bucket_index)
            .filter(|b| b.graph_index == in_flight.graph_index)
            .ok_or("encode completion references an unknown bucket")?;

        // Validate completion records for every active lane before reading float32 outputs.
        for (slot, lane) in in_flight.lanes.iter().enumerate() {
            let record = completion.records.get(slot).ok_or_else(|| {
                Error::execution(
                    ExecutionError::Completion,
                    "encode completion missing active lane record",
                )
            })?;
            if record.generation != lane.generation as i64
                || record.submission_sequence != in_flight.fence.0 as i64
            {
                return Err(Error::execution(
                    ExecutionError::Completion,
                    "encode completion lane generation or sequence mismatch",
                ));
            }
            if record.status == 3 {
                return Err(Error::execution(
                    ExecutionError::Completion,
                    format!(
                        "encode graph failed on lane {slot} with error code {}",
                        record.error_code
                    ),
                ));
            }
            if !matches!(record.status, 1 | 2) {
                return Err(Error::execution(
                    ExecutionError::Completion,
                    format!("encode lane {slot} returned inactive status {}", record.status),
                ));
            }
        }

        let decode_output = |selection: EncodeOutputSelection| -> Result<Option<(&[u8], usize)>> {
            let Some(port) = bucket.output_port(selection) else {
                return Ok(None);
            };
            let readback = completion
                .outputs
                .iter()
                .find(|out| out.buffer_name == port.buffer_name)
                .ok_or_else(|| {
                    Error::execution(
                        ExecutionError::Completion,
                        format!("encode completion missing output buffer {:?}", port.buffer_name),
                    )
                })?;
            let expected_bytes = bucket
                .batch_capacity
                .checked_mul(port.dim)
                .and_then(|n| n.checked_mul(4))
                .ok_or("encode output byte count overflow")?;
            if readback.dtype != Dtype::Float32
                || readback.shape != [bucket.batch_capacity, port.dim]
                || readback.bytes.len() != expected_bytes
            {
                return Err(Error::execution(
                    ExecutionError::Completion,
                    "encode output readback shape or byte length mismatch",
                ));
            }
            Ok(Some((readback.bytes.as_slice(), port.dim)))
        };
        let emb_bytes = decode_output(EncodeOutputSelection::Embedding)?;
        let score_bytes = decode_output(EncodeOutputSelection::Score)?;

        // Decode and validate every active lane's float32 readbacks once into reusable scratch
        // before mutating request state or publishing responses so a failed batch cannot half-commit.
        self.decoded_scratch.clear();
        self.decoded_lanes_scratch.clear();
        for (slot, lane) in in_flight.lanes.iter().enumerate() {
            let Some(req) = self.active_requests.get(&lane.request_id) else {
                self.decoded_lanes_scratch.push(None);
                continue;
            };
            if req.is_cancelled() {
                self.decoded_lanes_scratch.push(None);
                continue;
            }
            let (bytes, dim) = match req.output {
                EncodeOutputSelection::Embedding => emb_bytes.ok_or_else(|| {
                    Error::execution(
                        ExecutionError::Completion,
                        "encode bucket lacks embedding output",
                    )
                })?,
                EncodeOutputSelection::Score => score_bytes.ok_or_else(|| {
                    Error::execution(
                        ExecutionError::Completion,
                        "encode bucket lacks score output",
                    )
                })?,
            };
            if dim != req.dim {
                return Err(Error::execution(
                    ExecutionError::Completion,
                    "encode readback dimension mismatch",
                ));
            }
            let row_bytes = dim * 4;
            let row_slice = &bytes[slot * row_bytes..(slot + 1) * row_bytes];
            let start = self.decoded_scratch.len();
            self.decoded_scratch.reserve(dim);
            for chunk in row_slice.chunks_exact(4) {
                let value = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                if !value.is_finite() {
                    return Err(Error::execution(
                        ExecutionError::Completion,
                        "encode graph emitted a non-finite float32 output",
                    ));
                }
                self.decoded_scratch.push(value);
            }
            self.decoded_lanes_scratch.push(Some((start, dim)));
        }

        self.sleep_handles
            .metrics
            .replay_completed(super::observation::monotonic_ns(), completion.timing, 0);

        for (slot, lane) in in_flight.lanes.iter().enumerate() {
            let Some((start, dim)) = self.decoded_lanes_scratch[slot] else {
                if self.active_requests.contains_key(&lane.request_id) {
                    self.discard_cancelled_item(lane.request_id);
                }
                continue;
            };
            let Some(req) = self.active_requests.get_mut(&lane.request_id) else {
                continue;
            };
            if req.is_cancelled() {
                self.discard_cancelled_item(lane.request_id);
                continue;
            }
            if req.values.is_empty() {
                req.values = vec![0.0f32; req.item_count * dim];
            }
            let dst = &mut req.values[lane.item_index * dim..(lane.item_index + 1) * dim];
            dst.copy_from_slice(&self.decoded_scratch[start..start + dim]);
            req.remaining = req.remaining.saturating_sub(1);
            if req.remaining == 0 {
                let finished = self.active_requests.remove(&lane.request_id).unwrap();
                if let Some(tx) = finished.response {
                    let _ = tx.send(Ok(EncodeResponse {
                        values: finished.values,
                        dim: finished.dim,
                    }));
                }
                self.sleep_handles
                    .metrics
                    .completed
                    .fetch_add(1, Ordering::Relaxed);
            }
        }

        let mut reusable_lanes = in_flight.lanes;
        reusable_lanes.clear();
        self.lanes_scratch = reusable_lanes;
        Ok(true)
    }

    fn dispatch_next<E: EncodeExecutor>(&mut self, executor: &mut E) -> Result<bool> {
        if self.in_flight.is_some() {
            return Ok(false);
        }
        self.reap_cancelled_pending();
        let Some(first) = self.pending_items.pop_front() else {
            return Ok(false);
        };
        let (first_output, first_params) = match self.active_requests.get(&first.request_id) {
            Some(req) => (req.output, req.core_parameters.clone()),
            None => return Ok(true),
        };
        let first_request_id = first.request_id;
        let mut batch_items = std::mem::take(&mut self.batch_items_scratch);
        batch_items.clear();
        batch_items.push(first);
        let mut total_tokens = batch_items[0].tokens.len();
        let mut max_item_len = total_tokens;
        let max_feature_slots = self.config.contract.vision.feature_slots;
        let mut unique_vision_slots = usize::from(!batch_items[0].images.is_empty());
        let mut shared_prefix_request = if batch_items[0].shared_prefix_len > 0 {
            Some((batch_items[0].request_id, batch_items[0].shared_prefix_len))
        } else {
            None
        };

        // Greedily pack consecutive compatible pending items while a prepared bucket fits.
        while let Some(next) = self.pending_items.front() {
            let Some(next_req) = self.active_requests.get(&next.request_id) else {
                let stale = self.pending_items.pop_front().unwrap();
                self.discard_cancelled_item(stale.request_id);
                continue;
            };
            if next_req.is_cancelled() {
                let stale = self.pending_items.pop_front().unwrap();
                self.discard_cancelled_item(stale.request_id);
                continue;
            }
            if next_req.output != first_output
                || !core_parameters_bit_equal(&first_params, &next_req.core_parameters)
            {
                break;
            }
            // Respect the prepared vision feature arena slot capacity while allowing
            // items that share identical Arc<ProcessedImages> sequences (e.g. a rerank
            // query image across documents) to reuse one feature slot.
            let needs_new_vision_slot = !next.images.is_empty()
                && !batch_items
                    .iter()
                    .any(|existing| same_image_arcs(&existing.images, &next.images));
            if needs_new_vision_slot && unique_vision_slots >= max_feature_slots {
                break;
            }
            // Keep shared-prefix batches isolated by request when graphs bind SHARED_PREFIX_LENGTH
            // so a 1-item tail or zero-prefix item never merges into a following rerank request.
            if self.catalog.any_binds_shared_prefix()
                && next.request_id != first_request_id
                && (shared_prefix_request.is_some() || next.shared_prefix_len > 0)
            {
                break;
            }
            let next_count = batch_items.len() + 1;
            let next_total = match total_tokens.checked_add(next.tokens.len()) {
                Some(sum) => sum,
                None => break,
            };
            let next_max = max_item_len.max(next.tokens.len());
            if self
                .catalog
                .select_bucket_index(next_count, next_total, next_max)
                .is_none()
            {
                break;
            }
            let item = self.pending_items.pop_front().unwrap();
            if needs_new_vision_slot {
                unique_vision_slots += 1;
            }
            if let Some((req_id, prefix_len)) = shared_prefix_request {
                if item.request_id != req_id {
                    shared_prefix_request = None;
                } else {
                    shared_prefix_request =
                        Some((req_id, prefix_len.min(item.shared_prefix_len)));
                }
            }
            total_tokens = next_total;
            max_item_len = next_max;
            batch_items.push(item);
        }

        let bucket_index = self
            .catalog
            .select_bucket_index(batch_items.len(), total_tokens, max_item_len)
            .ok_or("encode item exceeds all prepared bucket capacities")?;
        let graph_index = self.catalog.buckets()[bucket_index].graph_index;
        // Pre-check that the executor can accept every Vision graph needed by this batch
        // before mutating state or dispatching any step.
        let mut vision_ready = executor.can_submit_step(graph_index, true, true);
        if vision_ready {
            for item in &batch_items {
                for processed in &item.images {
                    for geometry in &processed.geometry {
                        if let Some(vb) = self.catalog.select_vision_bucket(geometry.patches)
                            && !executor.can_submit_step(vb.graph_index, true, true)
                        {
                            vision_ready = false;
                            break;
                        }
                    }
                    if !vision_ready {
                        break;
                    }
                }
                if !vision_ready {
                    break;
                }
            }
        }
        if !vision_ready {
            // Put items back in original order if executor cannot accept yet.
            for item in batch_items.drain(..).rev() {
                self.pending_items.push_front(item);
            }
            self.batch_items_scratch = batch_items;
            return Ok(false);
        }
        let shared_prefix_len = shared_prefix_request
            .map(|(_, len)| len.min(batch_items.iter().map(|i| i.tokens.len()).min().unwrap_or(0)))
            .unwrap_or(0);

        let mut dispatched = std::mem::take(&mut self.lanes_scratch);
        dispatched.clear();
        dispatched.reserve(batch_items.len());
        let mut lane_feature_slots = std::mem::take(&mut self.lane_feature_slots_scratch);
        lane_feature_slots.clear();
        lane_feature_slots.reserve(batch_items.len());
        let mut next_feature_slot = 0usize;
        for (row, item) in batch_items.iter().enumerate() {
            let generation = self.next_generation;
            self.next_generation = self.next_generation.wrapping_add(1).max(1);
            dispatched.push(DispatchedLane {
                request_id: item.request_id,
                item_index: item.item_index,
                generation,
            });
            if item.images.is_empty() {
                lane_feature_slots.push(None);
            } else if let Some(prev_slot) = batch_items[..row]
                .iter()
                .enumerate()
                .find_map(|(prev_row, prev)| {
                    same_image_arcs(&prev.images, &item.images)
                        .then(|| lane_feature_slots[prev_row])
                        .flatten()
                })
            {
                lane_feature_slots.push(Some(prev_slot));
            } else {
                lane_feature_slots.push(Some(next_feature_slot));
                next_feature_slot += 1;
            }
        }

        // Execute any prepared Vision graphs once per unique feature_slot in this batch
        // before launching the Encode graph so vision_arena[feature_slot] holds each item's features.
        let mut launched_slots = 0usize;
        for (row, ((item, lane), &feature_slot)) in batch_items
            .iter()
            .zip(dispatched.iter())
            .zip(lane_feature_slots.iter())
            .enumerate()
        {
            let Some(image_slot) = feature_slot else {
                continue;
            };
            if item.images.is_empty() || image_slot < launched_slots {
                continue;
            }
            launched_slots = image_slot + 1;
            let mut feature_offset = 0usize;
            for processed in &item.images {
                for (image_idx, geometry) in processed.geometry.iter().enumerate() {
                    let vision_bucket = self
                        .catalog
                        .select_vision_bucket(geometry.patches)
                        .ok_or_else(|| {
                            Error::admission(
                                AdmissionError::Image,
                                format!(
                                    "image patch count {} exceeds prepared vision capacity",
                                    geometry.patches
                                ),
                            )
                        })?;
                    let vision_graph = vision_bucket.graph_index;
                    self.inputs.pack_vision(
                        vision_graph,
                        &self.config,
                        row,
                        lane.generation,
                        image_slot,
                        processed,
                        image_idx,
                        feature_offset,
                    )?;
                    let vfence = executor.next_fence()?;
                    let vsub = self.inputs.with_uploads(|uploads| {
                        executor.submit_step(vision_graph, uploads, true, true)
                    })?;
                    if vsub != Some(vfence) {
                        return Err("executor refused a reserved vision submission".into());
                    }
                    self.sleep_handles.metrics.launched(GraphKind::Vision);
                    loop {
                        if let Some(completion) = executor.poll()? {
                            if completion.fence != vfence || completion.graph_index != vision_graph
                            {
                                return Err(Error::execution(
                                    ExecutionError::Completion,
                                    "vision completion fence or graph_index mismatch",
                                ));
                            }
                            let record = completion.records.get(row).ok_or_else(|| {
                                Error::execution(
                                    ExecutionError::Completion,
                                    "vision completion missing lane record",
                                )
                            })?;
                            if record.generation != lane.generation as i64
                                || record.submission_sequence != vfence.0 as i64
                            {
                                return Err(Error::execution(
                                    ExecutionError::Completion,
                                    "vision completion lane generation or sequence mismatch",
                                ));
                            }
                            if record.status == 3 {
                                return Err(Error::execution(
                                    ExecutionError::Completion,
                                    format!(
                                        "vision graph failed on lane {row} with error code {}",
                                        record.error_code
                                    ),
                                ));
                            }
                            if !matches!(record.status, 1 | 2) {
                                return Err(Error::execution(
                                    ExecutionError::Completion,
                                    format!(
                                        "vision lane {row} returned inactive status {}",
                                        record.status
                                    ),
                                ));
                            }
                            self.sleep_handles.metrics.replay_completed(
                                super::observation::monotonic_ns(),
                                completion.timing,
                                0,
                            );
                            break;
                        }
                        if !executor.park() {
                            thread::sleep(Duration::from_micros(25));
                        }
                    }
                    feature_offset = feature_offset
                        .checked_add(geometry.tokens)
                        .ok_or("vision feature offset overflow")?;
                }
            }
        }

        let mut packed_lanes = Vec::with_capacity(batch_items.len());
        for ((item, lane), &feature_slot) in batch_items
            .iter()
            .zip(dispatched.iter())
            .zip(lane_feature_slots.iter())
        {
            packed_lanes.push(PackedEncodeLane {
                generation: lane.generation,
                tokens: &item.tokens,
                image_feature_slot: feature_slot,
            });
        }

        self.inputs
            .pack(graph_index, &packed_lanes, shared_prefix_len, &first_params)?;
        drop(packed_lanes);
        batch_items.clear();
        self.batch_items_scratch = batch_items;
        self.lane_feature_slots_scratch = lane_feature_slots;

        let fence = executor.next_fence()?;
        let submitted = self
            .inputs
            .with_uploads(|uploads| executor.submit_step(graph_index, uploads, true, true))?;
        if submitted != Some(fence) {
            return Err("executor refused a reserved encode submission".into());
        }
        self.sleep_handles.metrics.launched(GraphKind::Encode);
        self.in_flight = Some(InFlightEncode {
            fence,
            graph_index,
            bucket_index,
            lanes: dispatched,
        });
        Ok(true)
    }

    fn drain_for_sleep<E: EncodeExecutor>(
        &mut self,
        executor: &mut E,
        timeout: Duration,
    ) -> Result<()> {
        let started = Instant::now();
        if self.drain_incoming().is_break() {
            return Err(Error::admission(
                AdmissionError::Unavailable,
                "prepared encode runtime is stopping",
            ));
        }
        self.reap_cancelled_pending();
        while self.in_flight.is_some()
            || !self.pending_items.is_empty()
            || !self.active_requests.is_empty()
            || executor.outstanding() > 0
        {
            if self.stop.load(Ordering::Acquire) {
                return Err(Error::admission(
                    AdmissionError::Unavailable,
                    "prepared encode runtime is stopping",
                ));
            }
            if started.elapsed() >= timeout {
                return Err(Error::admission(
                    AdmissionError::Conflict,
                    "timed out waiting for in-flight encode requests to drain before sleep",
                ));
            }
            self.check_async_transfers()?;
            let ControlFlow::Continue(received) = self.drain_incoming() else {
                return Err(Error::admission(
                    AdmissionError::Unavailable,
                    "prepared encode runtime is stopping",
                ));
            };
            let reaped = self.reap_cancelled_pending();
            let completed = self.poll_completion(executor)?;
            let dispatched = self.dispatch_next(executor)?;
            self.update_metrics();
            if !received && !reaped && !completed && !dispatched {
                if executor.outstanding() > 0 {
                    if !executor.park() {
                        thread::sleep(Duration::from_micros(25));
                    }
                } else {
                    let remaining = timeout.saturating_sub(started.elapsed());
                    if !remaining.is_zero() {
                        thread::sleep(Duration::from_millis(1).min(remaining));
                    }
                }
            }
        }
        self.update_metrics();
        Ok(())
    }

    fn handle_admin_command<E: EncodeExecutor>(
        &mut self,
        executor: &mut E,
        command: EncodeAdminCommand,
    ) -> Result<()> {
        let handles = self.sleep_handles.clone();
        let mut adapter = EncodeSleepAdapter(executor);
        handles.handle_admin_command(&mut adapter, command, "encode", |exec, timeout| {
            self.drain_for_sleep(exec.0, timeout)
        })
    }

    fn poll_admin_command<E: EncodeExecutor>(&mut self, executor: &mut E) -> Result<bool> {
        let command = match self.admin_rx.try_recv() {
            Ok(command) => command,
            Err(mpsc::TryRecvError::Empty) | Err(mpsc::TryRecvError::Disconnected) => {
                return Ok(false);
            }
        };
        self.handle_admin_command(executor, command)?;
        Ok(true)
    }

    fn sleep_step<E: EncodeExecutor>(&mut self, executor: &mut E) -> Result<ControlFlow<()>> {
        super::runtime::check_async_transfers_fatal_only(&self.sleep_handles.metrics)?;
        // Reject any stray requests queued concurrently while sleeping.
        loop {
            match self.receiver.try_recv() {
                Ok(incoming) => {
                    if incoming.is_cancelled() {
                        self.sleep_handles
                            .metrics
                            .cancelled
                            .fetch_add(1, Ordering::Relaxed);
                    } else {
                        let _ = incoming.response.send(Err(Error::admission(
                            AdmissionError::Unavailable,
                            "server is sleeping",
                        )));
                        self.sleep_handles
                            .metrics
                            .failed
                            .fetch_add(1, Ordering::Relaxed);
                    }
                }
                Err(mpsc::TryRecvError::Empty) => break,
                Err(mpsc::TryRecvError::Disconnected) => return Ok(ControlFlow::Break(())),
            }
        }
        match self.admin_rx.recv_timeout(Duration::from_millis(10)) {
            Ok(command) => {
                self.handle_admin_command(executor, command)?;
                Ok(ControlFlow::Continue(()))
            }
            Err(mpsc::RecvTimeoutError::Timeout) => Ok(ControlFlow::Continue(())),
            Err(mpsc::RecvTimeoutError::Disconnected) => Ok(ControlFlow::Break(())),
        }
    }

    fn run<E: EncodeExecutor>(&mut self, executor: &mut E) -> Result<()> {
        let mut disconnected = false;
        while !self.stop.load(Ordering::Acquire) {
            if self.sleeping_level().is_some() {
                if self.sleep_step(executor)?.is_break() {
                    break;
                }
                continue;
            }
            self.check_async_transfers()?;
            if self.poll_admin_command(executor)?
                && (self.sleeping_level().is_some() || self.stop.load(Ordering::Acquire))
            {
                continue;
            }
            let received = match self.drain_incoming() {
                ControlFlow::Continue(received) => received,
                ControlFlow::Break(()) => {
                    disconnected = true;
                    false
                }
            };
            let reaped = self.reap_cancelled_pending();
            let completed = self.poll_completion(executor)?;
            let dispatched = self.dispatch_next(executor)?;
            self.update_metrics();

            if disconnected
                && self.in_flight.is_none()
                && self.pending_items.is_empty()
                && self.active_requests.is_empty()
                && executor.outstanding() == 0
            {
                break;
            }
            if received || reaped || completed || dispatched {
                continue;
            }
            if executor.outstanding() > 0 {
                if !executor.park() {
                    thread::sleep(Duration::from_micros(25));
                }
            } else if self.in_flight.is_none() && self.pending_items.is_empty() {
                match self.receiver.recv_timeout(Duration::from_millis(5)) {
                    Ok(incoming) => self.enqueue_incoming(incoming),
                    Err(mpsc::RecvTimeoutError::Timeout) => {}
                    Err(mpsc::RecvTimeoutError::Disconnected) => {
                        disconnected = true;
                    }
                }
            } else {
                thread::sleep(Duration::from_micros(25));
            }
        }

        // Drain any in-flight launch before shutdown so GPU buffers are never unmapped in use.
        while self.in_flight.is_some() || executor.outstanding() > 0 {
            if !self.poll_completion(executor)? && !executor.park() {
                thread::sleep(Duration::from_micros(50));
            }
        }
        Ok(())
    }

    fn fail_all(&mut self, error: &Error) {
        while let Ok(incoming) = self.receiver.try_recv() {
            if !incoming.is_cancelled() {
                let _ = incoming.response.send(Err(error.clone()));
                self.sleep_handles
                    .metrics
                    .failed
                    .fetch_add(1, Ordering::Relaxed);
            }
        }
        self.pending_items.clear();
        self.in_flight = None;
        for (_, req) in std::mem::take(&mut self.active_requests) {
            if !req.terminal_recorded {
                if let Some(tx) = req.response {
                    let _ = tx.send(Err(error.clone()));
                }
                self.sleep_handles
                    .metrics
                    .failed
                    .fetch_add(1, Ordering::Relaxed);
            }
        }
    }
}

struct PreparedEncodeStartup {
    config: Arc<ModelConfig>,
    catalog: Arc<EncodeCatalog>,
    capabilities: Arc<CoreCapabilities>,
    inputs: EncodeInputs,
    metrics: Arc<super::metrics::Metrics>,
    queue_capacity: usize,
}

/// Native single-worker runtime executing stateless `GraphOperation::ENCODE` batches.
pub struct EncodeRuntime {
    admission_gate: Arc<Mutex<EncodeAdmissionGate>>,
    admin_tx: mpsc::SyncSender<EncodeAdminCommand>,
    stop: Arc<AtomicBool>,
    healthy: Arc<AtomicBool>,
    config: Arc<ModelConfig>,
    catalog: Arc<EncodeCatalog>,
    capabilities: Arc<CoreCapabilities>,
    capacity: Arc<Semaphore>,
    thread: Mutex<Option<JoinHandle<Shutdown>>>,
    shutdown: Mutex<Option<Shutdown>>,
    finished: Arc<(Mutex<bool>, Condvar)>,
    metrics: Arc<super::metrics::Metrics>,
    sleep_controller: Arc<OnceLock<Arc<dyn SleepController>>>,
    sleep_state: Arc<Mutex<SleepStatus>>,
    sleep_phase: Arc<AtomicU64>,
}

impl EncodeRuntime {
    /// # Safety
    /// Prepared graphs, contexts, buffers, and peer allocations must remain
    /// exclusive and retained until confirmed drain, including when startup
    /// returns `StartFailure { drained: false, .. }`.
    pub unsafe fn start_retaining_drain(
        manifest: ExecutionManifest,
        config: ModelConfig,
        queue_capacity: usize,
        peers: Option<RankPeers>,
    ) -> std::result::Result<Self, super::StartFailure> {
        let persistent_worker = manifest
            .persistent_workers
            .first()
            .and_then(PersistentWorkerDescriptor::reader);
        let async_transfer_health = collect_async_transfer_health(&manifest, peers.as_ref());
        let prepared = Self::prepare_startup(
            &manifest,
            config,
            queue_capacity,
            persistent_worker,
            async_transfer_health,
        )?;
        Self::spawn_worker(prepared, move || unsafe { RankExecutor::new(manifest, peers) })
    }

    #[cfg(test)]
    pub(crate) fn start_with_executor<E, F>(
        manifest: &ExecutionManifest,
        config: ModelConfig,
        queue_capacity: usize,
        make_executor: F,
    ) -> std::result::Result<Self, super::StartFailure>
    where
        E: EncodeExecutor,
        F: FnOnce() -> Result<E> + Send + 'static,
    {
        let prepared = Self::prepare_startup(manifest, config, queue_capacity, None, Vec::new())?;
        Self::spawn_worker(prepared, make_executor)
    }

    fn prepare_startup(
        manifest: &ExecutionManifest,
        mut config: ModelConfig,
        queue_capacity: usize,
        persistent_worker: Option<crate::execution::PersistentWorkerReader>,
        async_transfer_health: Vec<crate::execution::AsyncTransferHealth>,
    ) -> std::result::Result<PreparedEncodeStartup, super::StartFailure> {
        crate::model::catalog::validate(&config, manifest)?;
        super::observation::initialize_clock();
        if queue_capacity == 0 || queue_capacity > 1024 {
            return Err("invalid native encode request queue capacity".into());
        }
        let capabilities = CoreCapabilities::from_contract(&config.contract, manifest)?;
        let catalog = EncodeCatalog::from_contract(&config, manifest)?;
        let inputs = EncodeInputs::new(&config, manifest)?;
        // Align runtime-advertised sequence limits (used by /v1/models and /v1/model/info)
        // with the surviving prepared encode bucket capacity enforced by submit().
        config.limits.max_sequence_tokens = catalog.max_item_tokens();
        let mut metrics = super::metrics::Metrics::new(
            0,
            0,
            config.decode_weight_bytes,
            config.completion_token_capacity,
        );
        metrics.persistent_worker = persistent_worker;
        metrics.async_transfer_health = async_transfer_health;
        let metrics = Arc::new(metrics);
        metrics.scheduler_trace.configure(&manifest.graphs);
        Ok(PreparedEncodeStartup {
            config: Arc::new(config),
            catalog: Arc::new(catalog),
            capabilities: Arc::new(capabilities),
            inputs,
            metrics,
            queue_capacity,
        })
    }

    fn spawn_worker<E, F>(
        prepared: PreparedEncodeStartup,
        make_executor: F,
    ) -> std::result::Result<Self, super::StartFailure>
    where
        E: EncodeExecutor,
        F: FnOnce() -> Result<E> + Send + 'static,
    {
        let PreparedEncodeStartup {
            config,
            catalog,
            capabilities,
            inputs,
            metrics,
            queue_capacity,
        } = prepared;
        let capacity = Arc::new(Semaphore::new(queue_capacity + config.limits.max_active));
        let (sender, receiver) = mpsc::sync_channel(queue_capacity);
        let admission_gate = Arc::new(Mutex::new(EncodeAdmissionGate {
            accepting: true,
            sender,
        }));
        let (admin_tx, admin_rx) = mpsc::sync_channel(4);
        let (ready_tx, ready_rx) = mpsc::sync_channel::<Result<()>>(1);
        let stop = Arc::new(AtomicBool::new(false));
        let healthy = Arc::new(AtomicBool::new(false));
        let finished = Arc::new((Mutex::new(false), Condvar::new()));
        let sleep_controller: Arc<OnceLock<Arc<dyn SleepController>>> = Arc::new(OnceLock::new());
        let sleep_state = Arc::new(Mutex::new(SleepStatus::default()));
        let sleep_phase = Arc::new(AtomicU64::new(SLEEP_PHASE_AWAKE));

        let worker_config = config.clone();
        let worker_catalog = (*catalog).clone();
        let worker_admission_gate = admission_gate.clone();
        let worker_stop = stop.clone();
        let worker_health = healthy.clone();
        let worker_finished = finished.clone();
        let worker_metrics = metrics.clone();
        let worker_sleep_controller = sleep_controller.clone();
        let worker_sleep_state = sleep_state.clone();
        let worker_sleep_phase = sleep_phase.clone();

        let thread = thread::Builder::new()
            .name("flare-encode".into())
            .spawn(move || {
                let mut executor = match make_executor() {
                    Ok(executor) => executor,
                    Err(error) => {
                        let _ = ready_tx.send(Err(error.clone()));
                        let (lock, condvar) = &*worker_finished;
                        *lock.lock().unwrap_or_else(|e| e.into_inner()) = true;
                        condvar.notify_all();
                        return Shutdown {
                            drained: true,
                            error: Some(error),
                        };
                    }
                };
                let worker_sleep_handles = ZeroKvSleepHandles {
                    admission_gate: worker_admission_gate,
                    sleep_controller: worker_sleep_controller,
                    sleep_state: worker_sleep_state,
                    sleep_phase: worker_sleep_phase,
                    metrics: worker_metrics.clone(),
                    healthy: worker_health.clone(),
                };
                let mut worker = EncodeWorker::new(
                    worker_config,
                    worker_catalog,
                    inputs,
                    receiver,
                    admin_rx,
                    worker_stop,
                    worker_sleep_handles,
                );
                worker.update_metrics();
                worker_health.store(true, Ordering::Release);
                let _ = ready_tx.send(Ok(()));

                let run = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    worker.run(&mut executor)
                }));
                worker_health.store(false, Ordering::Release);
                let error = match run {
                    Ok(Ok(())) => None,
                    Ok(Err(error)) => Some(error),
                    Err(_) => Some(Error::execution(
                        ExecutionError::Worker,
                        "native encode worker panicked",
                    )),
                };
                let final_error = error.clone().unwrap_or_else(|| {
                    Error::admission(
                        AdmissionError::Unavailable,
                        "encode runtime is shutting down",
                    )
                });
                worker.fail_all(&final_error);
                let mut shutdown = executor.close();
                super::runtime::apply_sleep_undrained_shutdown(
                    &mut shutdown,
                    worker.sleep_handles.sleep_controller.get(),
                );
                worker_metrics.pending.store(0, Ordering::Relaxed);
                if shutdown.error.is_none() {
                    shutdown.error = error;
                }
                let (lock, condvar) = &*worker_finished;
                *lock.lock().unwrap_or_else(|e| e.into_inner()) = true;
                condvar.notify_all();
                shutdown
            })
            .map_err(|error| {
                Error::Execution(ExecutionError::Worker(Failure::caused_by(
                    format!("cannot start encode worker: {error}"),
                    error,
                )))
            })?;

        match ready_rx.recv() {
            Ok(Ok(())) => Ok(Self {
                admission_gate,
                admin_tx,
                stop,
                healthy,
                config,
                catalog,
                capabilities,
                capacity,
                thread: Mutex::new(Some(thread)),
                shutdown: Mutex::new(None),
                finished,
                metrics,
                sleep_controller,
                sleep_state,
                sleep_phase,
            }),
            Ok(Err(error)) => {
                let shutdown = thread.join().unwrap_or(Shutdown {
                    drained: false,
                    error: Some(error.clone()),
                });
                Err(super::StartFailure {
                    message: error,
                    drained: shutdown.drained,
                })
            }
            Err(_) => {
                let shutdown = thread.join().unwrap_or(Shutdown {
                    drained: false,
                    error: Some(Error::execution(
                        ExecutionError::Worker,
                        "encode worker exited before signaling ready",
                    )),
                });
                Err(super::StartFailure {
                    message: shutdown.error.unwrap_or_else(|| {
                        Error::execution(
                            ExecutionError::Worker,
                            "encode worker exited before signaling ready",
                        )
                    }),
                    drained: shutdown.drained,
                })
            }
        }
    }

    pub fn config(&self) -> &ModelConfig {
        &self.config
    }

    pub fn catalog(&self) -> &EncodeCatalog {
        &self.catalog
    }

    pub fn capabilities(&self) -> &CoreCapabilities {
        &self.capabilities
    }

    pub(super) fn metrics(&self) -> &Arc<super::metrics::Metrics> {
        &self.metrics
    }

    pub fn persistent_worker_snapshot(&self) -> Option<PersistentWorkerSnapshot> {
        self.metrics.persistent_worker_snapshot()
    }

    #[cfg(feature = "runtime-core")]
    pub fn attach_async_transfers(
        &self,
        channels: Vec<Arc<crate::async_transfer::AsyncTransferRuntime>>,
    ) {
        let _ = self.metrics.async_transfers.set(channels);
    }

    pub fn healthy(&self) -> bool {
        if !self.healthy.load(Ordering::Acquire) || self.stop.load(Ordering::Acquire) {
            return false;
        }
        check_transfer_health_with_phase(
            self.sleep_phase.as_ref(),
            || super::runtime::check_async_transfers_health(&self.metrics).is_ok(),
            || super::runtime::check_async_transfers_fatal_only(&self.metrics).is_ok(),
        )
    }

    pub fn submit(&self, request: EncodeRequest) -> Result<EncodeTicket> {
        self.submit_with_images(request, Vec::new())
    }

    pub fn submit_with_images(
        &self,
        request: EncodeRequest,
        item_images: Vec<Vec<Arc<crate::frontend::images::ProcessedImages>>>,
    ) -> Result<EncodeTicket> {
        if !item_images.is_empty() && item_images.len() != request.items.len() {
            return Err(Error::admission(
                AdmissionError::Invalid,
                "encode item_images length must match items length",
            ));
        }
        let vision = &self.config.contract.vision;
        if item_images.iter().any(|v| !v.is_empty())
            && (self.catalog.vision_buckets().is_empty() || vision.feature_slots == 0)
        {
            return Err(Error::admission(
                AdmissionError::Feature,
                "image inputs are not supported by this encode model core",
            ));
        }
        let probe_handle = crate::scheduler::RequestHandle {
            slot: 0,
            generation: 1,
        };
        let mut validated_arcs = std::collections::HashSet::<(usize, usize)>::new();
        for per_item in &item_images {
            if per_item.is_empty() {
                continue;
            }
            let mut total_images = 0usize;
            let mut total_features = 0usize;
            for imgs in per_item {
                if imgs.geometry.is_empty() {
                    return Err(Error::admission(
                        AdmissionError::Image,
                        "image payload must contain at least one image",
                    ));
                }
                total_images = total_images
                    .checked_add(imgs.geometry.len())
                    .filter(|&count| count <= vision.max_images)
                    .ok_or_else(|| {
                        Error::admission(
                            AdmissionError::Image,
                            format!(
                                "image count exceeds prepared max_images of {}",
                                vision.max_images
                            ),
                        )
                    })?;
                let base_offset = total_features;
                let mut probe_offset = base_offset;
                let arc_key = (Arc::as_ptr(imgs) as usize, base_offset);
                let already_validated = validated_arcs.contains(&arc_key);
                for (img_idx, geom) in imgs.geometry.iter().enumerate() {
                    if geom.tokens == 0 {
                        return Err(Error::admission(
                            AdmissionError::Image,
                            "image geometry must produce at least one vision feature token",
                        ));
                    }
                    if self.catalog.select_vision_bucket(geom.patches).is_none() {
                        return Err(Error::admission(
                            AdmissionError::Image,
                            format!(
                                "image patch count {} exceeds prepared vision capacity",
                                geom.patches
                            ),
                        ));
                    }
                    total_features = total_features
                        .checked_add(geom.tokens)
                        .filter(|&sum| sum <= vision.features_per_request)
                        .ok_or_else(|| {
                            Error::admission(
                                AdmissionError::Image,
                                format!(
                                    "cumulative image features exceed prepared features_per_request of {}",
                                    vision.features_per_request
                                ),
                            )
                        })?;
                    if !already_validated {
                        crate::frontend::images::packing::validate(
                            &self.config,
                            probe_handle,
                            imgs,
                            img_idx,
                            probe_offset,
                        )
                        .map_err(|error| Error::admission(AdmissionError::Image, error.to_string()))?;
                    }
                    probe_offset += geom.tokens;
                }
                if !already_validated {
                    validated_arcs.insert(arc_key);
                }
            }
        }
        self.submit_inner(request, item_images)
    }

    fn submit_inner(
        &self,
        request: EncodeRequest,
        item_images: Vec<Vec<Arc<crate::frontend::images::ProcessedImages>>>,
    ) -> Result<EncodeTicket> {
        if !self.healthy() {
            return Err(Error::admission(
                AdmissionError::Unavailable,
                "prepared encode runtime is unavailable",
            ));
        }
        if request.items.is_empty() {
            return Err(Error::admission(
                AdmissionError::Invalid,
                "encode request must contain at least one item",
            ));
        }
        if request.items.len() > MAX_ENCODE_ITEMS_PER_REQUEST {
            return Err(Error::admission(
                AdmissionError::Invalid,
                format!(
                    "encode request exceeds maximum of {MAX_ENCODE_ITEMS_PER_REQUEST} items per request"
                ),
            ));
        }
        let dim = match request.output {
            EncodeOutputSelection::Embedding => self.catalog.embedding_dim(),
            EncodeOutputSelection::Score => self.catalog.score_dim(),
        };
        let Some(dim) = dim else {
            return Err(Error::admission(
                AdmissionError::Feature,
                "requested encode output is not provided by this model core",
            ));
        };
        if request
            .items
            .len()
            .checked_mul(dim)
            .is_none_or(|n| n > MAX_ENCODE_OUTPUT_FLOATS_PER_REQUEST)
        {
            return Err(Error::admission(
                AdmissionError::Invalid,
                format!(
                    "encode request output ({} x {dim} floats) exceeds maximum of {MAX_ENCODE_OUTPUT_FLOATS_PER_REQUEST} floats per request",
                    request.items.len()
                ),
            ));
        }
        let max_item_tokens = self.catalog.max_item_tokens();
        let input_vocab = self.config.contract.input_vocabulary;
        let mut total_tokens = 0usize;
        let first_item = &request.items[0];
        for item in &request.items {
            if item.tokens.is_empty() {
                return Err(Error::admission(
                    AdmissionError::Invalid,
                    "encode input tokenized to zero tokens",
                ));
            }
            if item.tokens.iter().any(|&tok| (tok as usize) >= input_vocab) {
                return Err(Error::admission(
                    AdmissionError::Invalid,
                    "encode input token ID exceeds model input vocabulary",
                ));
            }
            if item.tokens.len() > max_item_tokens {
                return Err(Error::admission(
                    AdmissionError::Context,
                    format!(
                        "input token count {} exceeds prepared encode capacity of {}",
                        item.tokens.len(),
                        max_item_tokens
                    ),
                ));
            }
            total_tokens = total_tokens
                .checked_add(item.tokens.len())
                .filter(|&sum| sum <= MAX_ENCODE_TOTAL_TOKENS_PER_REQUEST)
                .ok_or_else(|| {
                    Error::admission(
                        AdmissionError::Invalid,
                        format!(
                            "total input tokens exceed maximum of {MAX_ENCODE_TOTAL_TOKENS_PER_REQUEST} per request"
                        ),
                    )
                })?;
            if item.shared_prefix_len > item.tokens.len() {
                return Err(Error::admission(
                    AdmissionError::Invalid,
                    "shared prefix length exceeds input token length",
                ));
            }
            if item.shared_prefix_len > 0 {
                let common = item.shared_prefix_len.min(first_item.shared_prefix_len);
                if common != item.shared_prefix_len
                    || first_item.tokens.get(..common) != item.tokens.get(..common)
                {
                    return Err(Error::admission(
                        AdmissionError::Invalid,
                        "shared prefix tokens must match across all items in an encode request",
                    ));
                }
            } else if first_item.shared_prefix_len > 0 {
                return Err(Error::admission(
                    AdmissionError::Invalid,
                    "shared prefix tokens must match across all items in an encode request",
                ));
            }
        }
        self.config
            .contract
            .validate_core_parameters(&request.core_parameters)
            .map_err(|e| Error::admission(AdmissionError::Invalid, e.to_string()))?;

        let permit = self.capacity.clone().try_acquire_owned().map_err(|_| {
            self.metrics
                .admission_rejected(super::metrics::AdmissionLimit::GenerationCapacity);
            Error::admission(
                AdmissionError::Capacity,
                "native encode admission capacity is full",
            )
        })?;
        let (tx, rx) = oneshot::channel();
        let cancelled = Arc::new(AtomicBool::new(false));
        let incoming = IncomingEncode {
            request,
            item_images,
            response: tx,
            cancelled: cancelled.clone(),
        };
        let gate = self.admission_gate.lock().unwrap_or_else(|e| e.into_inner());
        if !gate.accepting {
            return Err(Error::admission(
                AdmissionError::Unavailable,
                "server is sleeping",
            ));
        }
        gate.sender.try_send(incoming).map_err(|error| match error {
            mpsc::TrySendError::Full(_) => {
                self.metrics
                    .admission_rejected(super::metrics::AdmissionLimit::RequestQueue);
                Error::admission(
                    AdmissionError::Capacity,
                    "native encode request queue is full",
                )
            }
            mpsc::TrySendError::Disconnected(_) => Error::admission(
                AdmissionError::Unavailable,
                "prepared encode runtime is unavailable",
            ),
        })?;
        Ok(EncodeTicket {
            rx,
            _capacity: Some(permit),
            cancelled,
        })
    }

    pub fn attach_sleep_controller(&self, controller: Arc<dyn SleepController>) {
        let _ = self.sleep_controller.set(controller);
    }

    pub fn sleep_status(&self) -> SleepStatus {
        *self.sleep_state.lock().unwrap_or_else(|e| e.into_inner())
    }

    pub fn sleep_or_transitioning(&self) -> bool {
        (self.sleep_phase.load(Ordering::Acquire) & SLEEP_PHASE_MASK) != SLEEP_PHASE_AWAKE
    }

    pub fn has_sleep_controller(&self) -> bool {
        self.sleep_controller.get().is_some()
    }

    pub fn default_sleep_level(&self) -> SleepLevel {
        self.sleep_controller
            .get()
            .map_or(SleepLevel::Level1, |c| c.default_sleep_level())
    }

    pub fn validate_sleep(&self, level: SleepLevel) -> Result<()> {
        let controller = require_sleep_controller(&self.sleep_controller)?;
        if !self.healthy() {
            return Err(Error::admission(
                AdmissionError::Unavailable,
                "prepared encode runtime is unavailable",
            ));
        }
        let current = self.sleep_status();
        if current.is_sleeping && current.level == Some(2) && level == SleepLevel::Level1 {
            return Err(Error::admission(
                AdmissionError::Invalid,
                "server is already sleeping at level 2; wake before sleeping at level 1",
            ));
        }
        controller.validate(level)
    }

    pub fn validate_wake(&self) -> Result<()> {
        let _ = require_sleep_controller(&self.sleep_controller)?;
        if !self.healthy() {
            return Err(Error::admission(
                AdmissionError::Unavailable,
                "prepared encode runtime is unavailable",
            ));
        }
        Ok(())
    }

    fn admin_request<T>(
        &self,
        build: impl FnOnce(mpsc::SyncSender<Result<T>>) -> EncodeAdminCommand,
    ) -> Result<T> {
        if !self.healthy() {
            return Err(Error::admission(
                AdmissionError::Unavailable,
                "prepared encode runtime is unavailable",
            ));
        }
        let (reply_tx, reply_rx) = mpsc::sync_channel(1);
        self.admin_tx.send(build(reply_tx)).map_err(|_| {
            Error::admission(
                AdmissionError::Unavailable,
                "prepared encode runtime is unavailable",
            )
        })?;
        reply_rx.recv().map_err(|_| {
            Error::admission(
                AdmissionError::Unavailable,
                "prepared encode runtime exited before completing admin command",
            )
        })?
    }

    pub fn sleep(
        &self,
        level: SleepLevel,
        timeout: Duration,
    ) -> Result<super::runtime::SleepReport> {
        let _ = require_sleep_controller(&self.sleep_controller)?;
        self.admin_request(|reply| EncodeAdminCommand::Sleep {
            level,
            timeout,
            reply,
        })
    }

    pub fn wake_up(&self) -> Result<super::runtime::WakeReport> {
        let _ = require_sleep_controller(&self.sleep_controller)?;
        self.admin_request(EncodeAdminCommand::Wake)
    }

    pub fn request_stop(&self) {
        self.stop.store(true, Ordering::Release);
    }

    pub fn wait(&self, timeout: Duration) -> bool {
        let (lock, condvar) = &*self.finished;
        let guard = lock.lock().unwrap_or_else(|e| e.into_inner());
        if *guard {
            return false;
        }
        let (guard, _) = condvar
            .wait_timeout_while(guard, timeout, |done| !*done)
            .unwrap_or_else(|e| e.into_inner());
        !*guard
    }

    pub fn close(&self) -> Shutdown {
        self.stop.store(true, Ordering::Release);
        if let Some(handle) = self
            .thread
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take()
        {
            let shutdown = handle.join().unwrap_or(Shutdown {
                drained: false,
                error: Some(Error::execution(
                    ExecutionError::Worker,
                    "encode worker panicked",
                )),
            });
            *self.shutdown.lock().unwrap_or_else(|e| e.into_inner()) = Some(shutdown.clone());
            return shutdown;
        }
        self.shutdown
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
            .unwrap_or(Shutdown {
                drained: true,
                error: None,
            })
    }
}

impl Drop for EncodeRuntime {
    fn drop(&mut self) {
        self.close();
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::{
        execution::{
            BufferDescriptor, BufferReadback, CompletionRecord, ExecutionTiming, GraphDescriptor,
            InputBinding, OutputReadback, SamplingMode, TokenVector,
        },
        model::{
            VisionCapabilities,
            contract::{
                CacheContract, EncodeFrontendContract, FrontendContract, GraphOperation,
                OutputBinding, PreparedContract,
            },
        },
        scheduler::SchedulerLimits,
    };

    pub(crate) struct RecordedLaunch {
        pub(crate) graph_index: usize,
        pub(crate) live_rows: usize,
        pub(crate) shared_prefix_length: usize,
        pub(crate) query_lengths: Vec<i32>,
        pub(crate) token_ids: Vec<i32>,
    }

    pub(crate) struct FakeEncodeExecutor {
        manifest: ExecutionManifest,
        next_seq: u64,
        pending: VecDeque<FrameCompletion>,
        pub(crate) launches: Arc<Mutex<Vec<RecordedLaunch>>>,
        output_mode: OutputKind,
        output_dim: usize,
        fail_next: Arc<AtomicBool>,
        emit_nan: Arc<AtomicBool>,
        nan_lane: Arc<Mutex<Option<usize>>>,
        hold_poll: Arc<AtomicBool>,
        panic_on_submit: Arc<AtomicBool>,
        park_calls: Arc<std::sync::atomic::AtomicUsize>,
        peer_sleep_calls: Arc<std::sync::atomic::AtomicUsize>,
        peer_wake_calls: Arc<std::sync::atomic::AtomicUsize>,
        peer_downgrade_calls: Arc<std::sync::atomic::AtomicUsize>,
        has_peers: bool,
    }

    impl FakeEncodeExecutor {
        pub(crate) fn new(
            manifest: ExecutionManifest,
            output_mode: OutputKind,
            output_dim: usize,
        ) -> (Self, Arc<Mutex<Vec<RecordedLaunch>>>, Arc<AtomicBool>, Arc<AtomicBool>) {
            let launches = Arc::new(Mutex::new(Vec::new()));
            let fail_next = Arc::new(AtomicBool::new(false));
            let emit_nan = Arc::new(AtomicBool::new(false));
            (
                Self {
                    manifest,
                    next_seq: 1,
                    pending: VecDeque::new(),
                    launches: launches.clone(),
                    output_mode,
                    output_dim,
                    fail_next: fail_next.clone(),
                    emit_nan: emit_nan.clone(),
                    nan_lane: Arc::new(Mutex::new(None)),
                    hold_poll: Arc::new(AtomicBool::new(false)),
                    panic_on_submit: Arc::new(AtomicBool::new(false)),
                    park_calls: Arc::new(std::sync::atomic::AtomicUsize::new(0)),
                    peer_sleep_calls: Arc::new(std::sync::atomic::AtomicUsize::new(0)),
                    peer_wake_calls: Arc::new(std::sync::atomic::AtomicUsize::new(0)),
                    peer_downgrade_calls: Arc::new(std::sync::atomic::AtomicUsize::new(0)),
                    has_peers: false,
                },
                launches,
                fail_next,
                emit_nan,
            )
        }
    }

    fn read_i32s(bytes: &[u8]) -> Vec<i32> {
        bytes
            .chunks_exact(4)
            .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    }

    fn read_i64s(bytes: &[u8]) -> Vec<i64> {
        bytes
            .chunks_exact(8)
            .map(|c| i64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]))
            .collect()
    }

    impl EncodeExecutor for FakeEncodeExecutor {
        fn can_submit_step(&self, _graph: usize, _req: bool, _blocks: bool) -> bool {
            self.pending.is_empty()
        }

        fn next_fence(&self) -> Result<Fence> {
            Ok(Fence(self.next_seq))
        }

        fn submit_step(
            &mut self,
            graph: usize,
            uploads: &[Upload<'_>],
            _requires_empty_queue: bool,
            _blocks_following: bool,
        ) -> Result<Option<Fence>> {
            if self.panic_on_submit.load(Ordering::Acquire) {
                panic!("simulated encode worker panic");
            }
            let fence = Fence(self.next_seq);
            self.next_seq += 1;
            let desc = &self.manifest.graphs[graph];
            let mut live_rows = 0usize;
            let mut shared_prefix_length = 0usize;
            let mut query_lengths = Vec::new();
            let mut token_ids = Vec::new();
            let mut generations = Vec::new();
            let mut vision_slot: Option<usize> = None;
            let mut vision_generation: i64 = 0;
            for upload in uploads {
                match upload.buffer {
                    "live_rows" => live_rows = read_i32s(upload.bytes)[0] as usize,
                    "shared_prefix_length" => {
                        shared_prefix_length = read_i32s(upload.bytes)[0] as usize
                    }
                    "query_lengths" => query_lengths = read_i32s(upload.bytes),
                    "token_ids" => token_ids = read_i32s(upload.bytes),
                    "row_generations" => generations = read_i64s(upload.bytes),
                    "vision_slot" => vision_slot = Some(read_i32s(upload.bytes)[0] as usize),
                    "vision_generation" => vision_generation = read_i64s(upload.bytes)[0],
                    _ => {}
                }
            }
            self.launches.lock().unwrap().push(RecordedLaunch {
                graph_index: graph,
                live_rows,
                shared_prefix_length,
                query_lengths: query_lengths.clone(),
                token_ids: token_ids.clone(),
            });

            let request_cap = self.manifest.request_capacity();
            let fail = self.fail_next.swap(false, Ordering::AcqRel);
            let mut records = Vec::with_capacity(request_cap);
            if desc.kind == GraphKind::Vision {
                let target_slot = vision_slot.unwrap_or(0);
                for slot in 0..request_cap {
                    if slot == target_slot {
                        records.push(CompletionRecord {
                            generation: vision_generation,
                            submission_sequence: fence.0 as i64,
                            consumed_tokens: 0,
                            generated_tokens: 0,
                            token_id: -1,
                            status: if fail { 3 } else { 2 },
                            error_code: if fail { 7 } else { 0 },
                            reserved: 0,
                            vector: None,
                        });
                    } else {
                        records.push(CompletionRecord {
                            generation: 0,
                            submission_sequence: 0,
                            consumed_tokens: 0,
                            generated_tokens: 0,
                            token_id: -1,
                            status: 0,
                            error_code: 0,
                            reserved: 0,
                            vector: None,
                        });
                    }
                }
                self.pending.push_back(FrameCompletion {
                    fence,
                    graph_index: graph,
                    timing: ExecutionTiming::default(),
                    records: records.into(),
                    logprobs: None,
                    prompt_logprobs: None,
                    proposal_confidence: None,
                    speculative_survival: None,
                    outputs: Vec::new(),
                    video_outputs: Vec::new(),
                });
                return Ok(Some(fence));
            }
            for slot in 0..request_cap {
                if slot < live_rows {
                    records.push(CompletionRecord {
                        generation: generations[slot],
                        submission_sequence: fence.0 as i64,
                        consumed_tokens: query_lengths[slot] as i64,
                        generated_tokens: 0,
                        token_id: -1,
                        status: if fail { 3 } else { 2 },
                        error_code: if fail { 7 } else { 0 },
                        reserved: 0,
                        vector: Some(TokenVector {
                            emitted_count: 0,
                            offered_drafts: 0,
                            accepted_drafts: 0,
                            copy_offered_mask: 0,
                            model_reserved: -1,
                            draft_cache_consumed: -1,
                            verification_width: 1,
                            tokens: vec![-1; self.manifest.completion_token_capacity],
                        }),
                    });
                } else {
                    records.push(CompletionRecord::default());
                }
            }

            let emit_nan = self.emit_nan.swap(false, Ordering::AcqRel);
            let nan_lane = self.nan_lane.lock().unwrap().take();
            let mut outputs = Vec::with_capacity(desc.output_bindings.len());
            for binding in &desc.output_bindings {
                let mut out_bytes = Vec::with_capacity(desc.batch_capacity * self.output_dim * 4);
                let mut cursor = 0usize;
                for row in 0..desc.batch_capacity {
                    if row < live_rows {
                        let len = query_lengths[row] as usize;
                        let slice = &token_ids[cursor..cursor + len];
                        cursor += len;
                        let sum: i64 = slice.iter().map(|&t| i64::from(t)).sum();
                        let row_nan = emit_nan || nan_lane == Some(row);
                        for d in 0..self.output_dim {
                            let val = if row_nan {
                                f32::NAN
                            } else if self.output_mode == OutputKind::ScoreF32 {
                                (sum as f32) / 100.0
                            } else {
                                (sum as f32) + (d as f32) * 0.25
                            };
                            out_bytes.extend_from_slice(&val.to_le_bytes());
                        }
                    } else {
                        for _ in 0..self.output_dim {
                            out_bytes.extend_from_slice(&0.0f32.to_le_bytes());
                        }
                    }
                }
                outputs.push(BufferReadback {
                    buffer_name: binding.buffer_name.clone(),
                    dtype: Dtype::Float32,
                    shape: vec![desc.batch_capacity, self.output_dim],
                    bytes: out_bytes,
                });
            }

            self.pending.push_back(FrameCompletion {
                fence,
                graph_index: graph,
                timing: ExecutionTiming::default(),
                records: records.into(),
                logprobs: None,
                prompt_logprobs: None,
                proposal_confidence: None,
                speculative_survival: None,
                outputs,
                video_outputs: Vec::new(),
            });
            Ok(Some(fence))
        }

        fn poll(&mut self) -> Result<Option<FrameCompletion>> {
            if self.hold_poll.load(Ordering::Acquire) {
                return Ok(None);
            }
            Ok(self.pending.pop_front())
        }

        fn park(&self) -> bool {
            self.park_calls.fetch_add(1, Ordering::Relaxed);
            false
        }

        fn outstanding(&self) -> usize {
            self.pending.len()
        }

        fn has_async_transfers(&self) -> bool {
            false
        }

        fn synchronize_idle(&self) -> Result<()> {
            Ok(())
        }

        fn validate_peers_sleep(&mut self, _level: SleepLevel) -> Result<()> {
            Ok(())
        }

        fn sleep_peers(&mut self, level: SleepLevel, _timeout: Duration) -> Result<Option<SleepOutcome>> {
            if self.has_peers {
                self.peer_sleep_calls.fetch_add(1, Ordering::Relaxed);
                Ok(Some(SleepOutcome {
                    level: level.as_u8(),
                    reclaimed_bytes: 1024,
                    kept_mapped_bytes: 256,
                    host_backup_bytes: 128,
                }))
            } else {
                Ok(None)
            }
        }

        fn downgrade_peers(&mut self, _timeout: Duration) -> Result<Option<SleepOutcome>> {
            if self.has_peers {
                self.peer_downgrade_calls.fetch_add(1, Ordering::Relaxed);
                Ok(Some(SleepOutcome {
                    level: SleepLevel::Level2.as_u8(),
                    reclaimed_bytes: 2048,
                    kept_mapped_bytes: 0,
                    host_backup_bytes: 0,
                }))
            } else {
                Ok(None)
            }
        }

        fn wake_peers(&mut self, _level: SleepLevel, _timeout: Duration) -> Result<Option<WakeOutcome>> {
            if self.has_peers {
                self.peer_wake_calls.fetch_add(1, Ordering::Relaxed);
                Ok(Some(WakeOutcome {
                    restored_bytes: 1024,
                }))
            } else {
                Ok(None)
            }
        }

        fn close(&mut self) -> Shutdown {
            Shutdown {
                drained: true,
                error: None,
            }
        }
    }

    pub(crate) fn encode_fixture(
        buckets: &[(usize, usize, usize)], // (B, T, P)
        output_kind: OutputKind,
        output_dim: usize,
        bind_shared_prefix: bool,
        encode_frontend: Option<EncodeFrontendContract>,
    ) -> (ModelConfig, ExecutionManifest) {
        let max_active = buckets.iter().map(|b| b.0).max().unwrap_or(1);
        let request_cap = max_active.next_power_of_two();
        let max_packed = buckets.iter().map(|b| b.2).max().unwrap_or(64);
        let max_seq = buckets.iter().map(|b| b.1).max().unwrap_or(64);
        let comp_cap = 1usize;
        let comp_fields = 16 + comp_cap;

        let mut next_addr = 0x10_0000usize;
        let mut next_host = 0usize;
        let mut buffers = Vec::new();
        let mut host_offsets = BTreeMap::<String, (usize, usize)>::new();
        let mut add_buf = |name: &str, dtype: Dtype, shape: Vec<usize>, is_input: bool| {
            let elems: usize = shape.iter().product();
            let nbytes = elems * dtype.size();
            let mut strides = vec![1usize; shape.len()];
            for i in (0..shape.len().saturating_sub(1)).rev() {
                strides[i] = strides[i + 1] * shape[i + 1];
            }
            let addr = (next_addr + 255) & !255;
            next_addr = addr + nbytes + 256;
            buffers.push(BufferDescriptor {
                name: name.into(),
                address: addr,
                nbytes,
                dtype,
                shape,
                strides,
            });
            if is_input {
                let off = (next_host + dtype.size() - 1) & !(dtype.size() - 1);
                next_host = off + nbytes;
                host_offsets.insert(name.into(), (off, nbytes));
            }
        };

        add_buf("frame_index", Dtype::Int32, vec![1], true);
        add_buf("submission_sequence", Dtype::Int64, vec![1], true);
        add_buf(
            "completion_records",
            Dtype::Int64,
            vec![2, request_cap, comp_fields],
            false,
        );
        add_buf("live_rows", Dtype::Int32, vec![1], true);
        add_buf("row_slot_ids", Dtype::Int32, vec![request_cap], true);
        add_buf("row_generations", Dtype::Int64, vec![request_cap], true);
        add_buf("query_lengths", Dtype::Int32, vec![request_cap], true);
        add_buf("token_ids", Dtype::Int32, vec![max_packed], true);
        add_buf("positions", Dtype::Int32, vec![max_packed], true);
        if bind_shared_prefix {
            add_buf("shared_prefix_length", Dtype::Int32, vec![1], true);
        }

        for &(b, t, p) in buckets {
            let out_name = format!("out_b{b}_t{t}_p{p}");
            add_buf(&out_name, Dtype::Float32, vec![b, output_dim], false);
        }
        drop(add_buf);

        let mut graphs = Vec::new();
        let mut graph_contracts = Vec::new();
        for (idx, &(b, t, p)) in buckets.iter().enumerate() {
            let gname = format!("encode_b{b}_t{t}_p{p}");
            let out_name = format!("out_b{b}_t{t}_p{p}");
            let mut input_names = vec![
                "frame_index",
                "submission_sequence",
                "live_rows",
                "row_slot_ids",
                "row_generations",
                "query_lengths",
                "token_ids",
                "positions",
            ];
            if bind_shared_prefix {
                input_names.push("shared_prefix_length");
            }
            let input_bindings = input_names
                .iter()
                .map(|&name| {
                    let (host_offset, nbytes) = host_offsets[name];
                    InputBinding {
                        buffer_name: name.into(),
                        host_offset,
                        nbytes,
                    }
                })
                .collect();
            graphs.push(GraphDescriptor {
                name: gname.clone(),
                kind: GraphKind::Encode,
                sampling_mode: SamplingMode::General,
                handle: idx + 1,
                batch_capacity: b,
                token_capacity: t,
                packed_token_capacity: p,
                prefill_capacity: 0,
                draft_tokens: 0,
                confidence_width: 0,
                estimated_duration_ns: 0,
                input_bindings,
                tuned_bindings: vec![],
                output_bindings: vec![OutputReadback {
                    buffer_name: out_name.clone(),
                    rank_zero_only: true,
                }],
                grammar_delivery: false,
            });
            let mut semantic_inputs = vec![
                ValueBinding {
                    buffer: "live_rows".into(),
                    source: ValueSource::LiveRows,
                    indexing: InputIndexing::Scalar,
                    value_offset: 0,
                    padding: 0,
                    tensor: String::new(),
                    parameter: String::new(),
                },
                ValueBinding {
                    buffer: "row_slot_ids".into(),
                    source: ValueSource::RequestSlot,
                    indexing: InputIndexing::SubmissionRow,
                    value_offset: 0,
                    padding: -1,
                    tensor: String::new(),
                    parameter: String::new(),
                },
                ValueBinding {
                    buffer: "row_generations".into(),
                    source: ValueSource::RequestGeneration,
                    indexing: InputIndexing::SubmissionRow,
                    value_offset: 0,
                    padding: 0,
                    tensor: String::new(),
                    parameter: String::new(),
                },
                ValueBinding {
                    buffer: "query_lengths".into(),
                    source: ValueSource::QueryLength,
                    indexing: InputIndexing::SubmissionRow,
                    value_offset: 0,
                    padding: 0,
                    tensor: String::new(),
                    parameter: String::new(),
                },
                ValueBinding {
                    buffer: "token_ids".into(),
                    source: ValueSource::PromptToken,
                    indexing: InputIndexing::PackedToken,
                    value_offset: 0,
                    padding: 0,
                    tensor: String::new(),
                    parameter: String::new(),
                },
                ValueBinding {
                    buffer: "positions".into(),
                    source: ValueSource::PromptPosition,
                    indexing: InputIndexing::PackedToken,
                    value_offset: 0,
                    padding: 0,
                    tensor: String::new(),
                    parameter: String::new(),
                },
            ];
            if bind_shared_prefix {
                semantic_inputs.push(ValueBinding {
                    buffer: "shared_prefix_length".into(),
                    source: ValueSource::SharedPrefixLength,
                    indexing: InputIndexing::Scalar,
                    value_offset: 0,
                    padding: 0,
                    tensor: String::new(),
                    parameter: String::new(),
                });
            }
            graph_contracts.push(GraphContract {
                graph: gname,
                kind: GraphOperation::Encode,
                inputs: semantic_inputs,
                state: vec![],
                state_rows_per_request: 0,
                draft_cursor: None,
                embedding_tables: vec![],
                pending_token: None,
                tuned_bindings: vec![],
                outputs: vec![OutputBinding {
                    buffer: out_name,
                    kind: output_kind,
                    rate_hz: 0,
                    default_variant: idx == 0,
                }],
            });
        }

        let manifest = ExecutionManifest {
            abi_version: crate::execution::ABI_VERSION,
            device: 0,
            context: 1,
            max_active,
            completion_token_capacity: comp_cap,
            input_frame_bytes: ((next_host + 7) & !7).max(64),
            async_transfer_channels: 0,
            queued_upload_module: None,
            buffers,
            graphs,
            peer_copy_graphs: vec![],
            tuning_graphs: vec![],
            persistent_workers: vec![],
            video_outputs: vec![],
            audio_output_graphs: vec![],
            cache: None,
            engram: None,
            grammar_delivery: None,
            shared_host_kv: None,
            copy_gate: None,
            offload: None,
            collectives: None,
            async_transfers: None,
        };
        let config = ModelConfig {
            completion_token_capacity: comp_cap,
            max_top_logprobs: 0,
            logprob_token_id_capacity: 0,
            prepared_sequence_tokens: max_seq,
            contract: PreparedContract {
                version: 3,
                vocabulary: 0,
                input_vocabulary: 32_000,
                vision: VisionCapabilities::disabled(),
                cache: CacheContract {
                    codec_layout: None,
                    page_tokens: 0,
                    regions: vec![],
                    page_tables: vec![],
                },
                graphs: graph_contracts,
                frontend: FrontendContract {
                    tools: None,
                    reasoning: None,
                    image_preparation: None,
                    image_layout: None,
                    rejected_tokens: vec![],
                    position_dimensions: 0,
                    assistant_marker: String::new(),
                    message_end_markers: vec![],
                    prefix_boundary: None,
                    image_tokens: None,
                    speech: None,
                    reasoning_effort: None,
                    encode: encode_frontend,
                    transcription: None,
                },
                core_parameters: vec![],
                iteration_bounds: None,
                audio_input: Default::default(),
            },
            identity: [0x42; 32],
            model_id: "test/bge-encode".into(),
            limits: SchedulerLimits {
                request_slots: request_cap,
                max_active,
                max_sequence_tokens: max_seq,
                prefill_chunk_size: 0,
                pages: 0,
                snapshots: 0,
            },
            eos_token_ids: vec![],
            sampling_defaults: Default::default(),
            sampling_ranges: Default::default(),
            max_new_tokens: 0,
            speculative_widths: vec![],
            speculative_fixed_width: None,
            speculative_token_capacity: 0,
            decode_weight_bytes: 0,
            device_pages: None,
        };
        (config, manifest)
    }

    #[test]
    fn encode_catalog_selects_smallest_matching_bucket_from_manifest() {
        let (config, manifest) = encode_fixture(
            &[(4, 16, 32), (1, 8, 8), (8, 64, 128)],
            OutputKind::EmbeddingF32,
            4,
            false,
            None,
        );
        let catalog = EncodeCatalog::from_contract(&config, &manifest).unwrap();
        assert_eq!(catalog.embedding_dim(), Some(4));
        assert_eq!(catalog.score_dim(), None);
        assert_eq!(catalog.max_item_tokens(), 64);
        // 1 item of 6 tokens fits (B=1, T=8, P=8).
        let b1 = catalog.select_bucket(1, 6, 6).unwrap();
        assert_eq!((b1.batch_capacity, b1.token_capacity, b1.packed_token_capacity), (1, 8, 8));
        // 3 items totaling 24 tokens (max 12) fits (B=4, T=16, P=32).
        let b2 = catalog.select_bucket(3, 24, 12).unwrap();
        assert_eq!((b2.batch_capacity, b2.token_capacity, b2.packed_token_capacity), (4, 16, 32));
        // 1 item of 40 tokens needs (B=8, T=64, P=128).
        let b3 = catalog.select_bucket(1, 40, 40).unwrap();
        assert_eq!((b3.batch_capacity, b3.token_capacity, b3.packed_token_capacity), (8, 64, 128));
        // Exceeding max item tokens or packed capacity returns None.
        assert!(catalog.select_bucket(1, 65, 65).is_none());
        assert!(catalog.select_bucket(9, 18, 2).is_none());
    }

    #[tokio::test]
    async fn encode_runtime_splits_batches_and_scatters_in_order() {
        let (config, manifest) = encode_fixture(
            &[(1, 8, 8), (2, 16, 16)],
            OutputKind::EmbeddingF32,
            4,
            false,
            None,
        );
        let (exec, launches, _, _) =
            FakeEncodeExecutor::new(manifest.clone(), OutputKind::EmbeddingF32, 4);
        let runtime =
            EncodeRuntime::start_with_executor(&manifest, config, 16, move || Ok(exec)).unwrap();

        // 5 items with max bucket B=2 splits into 3 launches (2 + 2 + 1) and scatters in order.
        let items = vec![
            EncodeItem { tokens: vec![1, 2], shared_prefix_len: 0 },
            EncodeItem { tokens: vec![10, 20], shared_prefix_len: 0 },
            EncodeItem { tokens: vec![3, 4, 5], shared_prefix_len: 0 },
            EncodeItem { tokens: vec![7], shared_prefix_len: 0 },
            EncodeItem { tokens: vec![100], shared_prefix_len: 0 },
        ];
        let resp = runtime
            .submit(EncodeRequest {
                items,
                output: EncodeOutputSelection::Embedding,
                core_parameters: Default::default(),
            })
            .unwrap()
            .wait()
            .await
            .unwrap();
        assert_eq!(resp.dim, 4);
        assert_eq!(resp.values.len(), 5 * 4);
        // Expected row sums: 3, 30, 12, 7, 100.
        let expected_sums = [3.0f32, 30.0, 12.0, 7.0, 100.0];
        for (i, &sum) in expected_sums.iter().enumerate() {
            assert_eq!(resp.values[i * 4], sum);
            assert_eq!(resp.values[i * 4 + 1], sum + 0.25);
        }
        let recorded = launches.lock().unwrap();
        assert_eq!(recorded.len(), 3);
        assert_eq!(recorded[0].live_rows, 2);
        assert_eq!(recorded[1].live_rows, 2);
        assert_eq!(recorded[2].live_rows, 1);
        // Final single-item launch should pick the smaller (B=1, T=8, P=8) bucket (graph 0).
        assert_eq!(recorded[2].graph_index, 0);
        let shutdown = runtime.close();
        assert!(shutdown.drained && shutdown.error.is_none());
    }

    #[tokio::test]
    async fn encode_runtime_propagates_shared_prefix_length_for_rerank_batches() {
        let (config, manifest) = encode_fixture(
            &[(4, 16, 32)],
            OutputKind::ScoreF32,
            1,
            true,
            None,
        );
        let (exec, launches, _, _) =
            FakeEncodeExecutor::new(manifest.clone(), OutputKind::ScoreF32, 1);
        let runtime =
            EncodeRuntime::start_with_executor(&manifest, config, 16, move || Ok(exec)).unwrap();

        let items = vec![
            EncodeItem { tokens: vec![0, 5, 6, 2, 2, 10, 2], shared_prefix_len: 5 },
            EncodeItem { tokens: vec![0, 5, 6, 2, 2, 20, 30, 2], shared_prefix_len: 5 },
            EncodeItem { tokens: vec![0, 5, 6, 2, 2, 40, 2], shared_prefix_len: 5 },
        ];
        let resp = runtime
            .submit(EncodeRequest {
                items,
                output: EncodeOutputSelection::Score,
                core_parameters: Default::default(),
            })
            .unwrap()
            .wait()
            .await
            .unwrap();
        assert_eq!(resp.dim, 1);
        assert_eq!(resp.values.len(), 3);
        let recorded = launches.lock().unwrap();
        assert_eq!(recorded.len(), 1);
        assert_eq!(recorded[0].live_rows, 3);
        assert_eq!(recorded[0].shared_prefix_length, 5);
        assert_eq!(&recorded[0].query_lengths[..3], &[7, 8, 7]);
        assert_eq!(
            &recorded[0].token_ids[..22],
            &[0, 5, 6, 2, 2, 10, 2, 0, 5, 6, 2, 2, 20, 30, 2, 0, 5, 6, 2, 2, 40, 2]
        );
        assert!(runtime.close().drained);
    }

    #[tokio::test]
    async fn encode_runtime_rejects_non_finite_output_and_error_status() {
        let (config, manifest) = encode_fixture(
            &[(2, 16, 16)],
            OutputKind::EmbeddingF32,
            4,
            false,
            None,
        );
        let (exec, _, _, emit_nan) =
            FakeEncodeExecutor::new(manifest.clone(), OutputKind::EmbeddingF32, 4);
        emit_nan.store(true, Ordering::Release);
        let runtime =
            EncodeRuntime::start_with_executor(&manifest, config, 8, move || Ok(exec)).unwrap();

        let err = runtime
            .submit(EncodeRequest {
                items: vec![EncodeItem { tokens: vec![1, 2], shared_prefix_len: 0 }],
                output: EncodeOutputSelection::Embedding,
                core_parameters: Default::default(),
            })
            .unwrap()
            .wait()
            .await
            .unwrap_err();
        assert!(err.to_string().contains("non-finite"), "{err}");
        let shutdown = runtime.close();
        assert!(shutdown.drained);
    }

    #[tokio::test]
    async fn encode_runtime_isolates_shared_prefix_tail_and_zero_prefix_batches() {
        let (config, manifest) = encode_fixture(
            &[(4, 16, 64)],
            OutputKind::ScoreF32,
            1,
            true,
            None,
        );
        let (exec, launches, _, _) =
            FakeEncodeExecutor::new(manifest.clone(), OutputKind::ScoreF32, 1);
        let hold = exec.hold_poll.clone();
        hold.store(true, Ordering::Release);
        let runtime =
            EncodeRuntime::start_with_executor(&manifest, config, 16, move || Ok(exec)).unwrap();

        // Request A has 5 items (4 + 1 tail) with shared_prefix_len = 3.
        let req_a = runtime
            .submit(EncodeRequest {
                items: (0..5)
                    .map(|i| EncodeItem {
                        tokens: vec![1, 2, 3, 10 + i],
                        shared_prefix_len: 3,
                    })
                    .collect(),
                output: EncodeOutputSelection::Score,
                core_parameters: Default::default(),
            })
            .unwrap();
        // Wait for A's first 4-item batch to launch and park in-flight so A's 1-item tail
        // stays queued ahead of B and C.
        for _ in 0..200 {
            if launches.lock().unwrap().len() == 1 {
                break;
            }
            tokio::time::sleep(Duration::from_millis(2)).await;
        }
        assert_eq!(launches.lock().unwrap().len(), 1);

        // Request B has 3 items with shared_prefix_len = 2 (different query).
        let req_b = runtime
            .submit(EncodeRequest {
                items: (0..3)
                    .map(|i| EncodeItem {
                        tokens: vec![7, 8, 20 + i],
                        shared_prefix_len: 2,
                    })
                    .collect(),
                output: EncodeOutputSelection::Score,
                core_parameters: Default::default(),
            })
            .unwrap();
        // Request C has 1 item with shared_prefix_len = 0, followed by D with shared_prefix_len = 2.
        let req_c = runtime
            .submit(EncodeRequest {
                items: vec![EncodeItem {
                    tokens: vec![99],
                    shared_prefix_len: 0,
                }],
                output: EncodeOutputSelection::Score,
                core_parameters: Default::default(),
            })
            .unwrap();
        let req_d = runtime
            .submit(EncodeRequest {
                items: (0..2)
                    .map(|i| EncodeItem {
                        tokens: vec![4, 5, 30 + i],
                        shared_prefix_len: 2,
                    })
                    .collect(),
                output: EncodeOutputSelection::Score,
                core_parameters: Default::default(),
            })
            .unwrap();

        hold.store(false, Ordering::Release);
        let (ra, rb, rc, rd) = tokio::join!(req_a.wait(), req_b.wait(), req_c.wait(), req_d.wait());
        assert_eq!(ra.unwrap().values.len(), 5);
        assert_eq!(rb.unwrap().values.len(), 3);
        assert_eq!(rc.unwrap().values.len(), 1);
        assert_eq!(rd.unwrap().values.len(), 2);

        let recorded = launches.lock().unwrap();
        assert_eq!(recorded.len(), 5, "expected 5 isolated launches: {:#?}", recorded.iter().map(|l| (l.live_rows, l.shared_prefix_length)).collect::<Vec<_>>());
        assert_eq!((recorded[0].live_rows, recorded[0].shared_prefix_length), (4, 3));
        assert_eq!((recorded[1].live_rows, recorded[1].shared_prefix_length), (1, 3));
        assert_eq!((recorded[2].live_rows, recorded[2].shared_prefix_length), (3, 2));
        assert_eq!((recorded[3].live_rows, recorded[3].shared_prefix_length), (1, 0));
        assert_eq!((recorded[4].live_rows, recorded[4].shared_prefix_length), (2, 2));
        assert!(runtime.close().drained);
    }

    #[tokio::test]
    async fn encode_runtime_reaps_cancelled_request_out_of_order_and_validates_submit_bounds() {
        let (config, manifest) = encode_fixture(
            &[(2, 16, 32)],
            OutputKind::EmbeddingF32,
            4,
            false,
            None,
        );
        let (exec, launches, _, _) =
            FakeEncodeExecutor::new(manifest.clone(), OutputKind::EmbeddingF32, 4);
        let hold = exec.hold_poll.clone();
        let park_calls = exec.park_calls.clone();
        hold.store(true, Ordering::Release);
        let runtime =
            EncodeRuntime::start_with_executor(&manifest, config, 16, move || Ok(exec)).unwrap();

        // While idle, park() must not be called.
        tokio::time::sleep(Duration::from_millis(10)).await;
        assert_eq!(park_calls.load(Ordering::Relaxed), 0);

        // Submit validation: reject > MAX_ENCODE_ITEMS_PER_REQUEST and mismatched shared prefix.
        let too_many: Vec<_> = (0..=MAX_ENCODE_ITEMS_PER_REQUEST)
            .map(|_| EncodeItem {
                tokens: vec![1],
                shared_prefix_len: 0,
            })
            .collect();
        let err = runtime
            .submit(EncodeRequest {
                items: too_many,
                output: EncodeOutputSelection::Embedding,
                core_parameters: Default::default(),
            })
            .unwrap_err();
        assert!(matches!(err, Error::Admission(AdmissionError::Invalid(_))), "{err}");

        let err = runtime
            .submit(EncodeRequest {
                items: vec![
                    EncodeItem { tokens: vec![1, 2, 3], shared_prefix_len: 2 },
                    EncodeItem { tokens: vec![1, 9, 4], shared_prefix_len: 2 },
                ],
                output: EncodeOutputSelection::Embedding,
                core_parameters: Default::default(),
            })
            .unwrap_err();
        assert!(err.to_string().contains("shared prefix tokens must match"), "{err}");

        // Hold request A in flight, queue B (live) and C (cancelled behind B).
        let req_a = runtime
            .submit(EncodeRequest {
                items: vec![EncodeItem { tokens: vec![1, 2], shared_prefix_len: 0 }],
                output: EncodeOutputSelection::Embedding,
                core_parameters: Default::default(),
            })
            .unwrap();
        for _ in 0..200 {
            if launches.lock().unwrap().len() == 1 {
                break;
            }
            tokio::time::sleep(Duration::from_millis(2)).await;
        }
        // In-flight wait calls executor.park().
        assert!(park_calls.load(Ordering::Relaxed) > 0);

        let req_b = runtime
            .submit(EncodeRequest {
                items: vec![EncodeItem { tokens: vec![3, 4], shared_prefix_len: 0 }],
                output: EncodeOutputSelection::Embedding,
                core_parameters: Default::default(),
            })
            .unwrap();
        let req_c = runtime
            .submit(EncodeRequest {
                items: vec![
                    EncodeItem { tokens: vec![5, 6], shared_prefix_len: 0 },
                    EncodeItem { tokens: vec![7, 8], shared_prefix_len: 0 },
                    EncodeItem { tokens: vec![9, 10], shared_prefix_len: 0 },
                ],
                output: EncodeOutputSelection::Embedding,
                core_parameters: Default::default(),
            })
            .unwrap();
        // Cancel C while A is still in flight and B is ahead of C in pending_items.
        drop(req_c);
        for _ in 0..200 {
            if runtime.metrics().cancelled.load(Ordering::Relaxed) == 1 {
                break;
            }
            tokio::time::sleep(Duration::from_millis(2)).await;
        }
        assert_eq!(runtime.metrics().cancelled.load(Ordering::Relaxed), 1);

        hold.store(false, Ordering::Release);
        assert_eq!(req_a.wait().await.unwrap().values[0], 3.0);
        assert_eq!(req_b.wait().await.unwrap().values[0], 7.0);

        // Cancelled C must never have been launched.
        let recorded = launches.lock().unwrap();
        assert_eq!(recorded.len(), 2);
        assert_eq!(recorded[0].live_rows, 1);
        assert_eq!(recorded[1].live_rows, 1);
        assert!(runtime.close().drained);
    }

    #[tokio::test]
    async fn encode_runtime_fails_batch_atomically_when_later_lane_is_non_finite() {
        let (config, manifest) = encode_fixture(
            &[(2, 16, 32)],
            OutputKind::EmbeddingF32,
            4,
            false,
            None,
        );
        let (exec, launches, _, _) =
            FakeEncodeExecutor::new(manifest.clone(), OutputKind::EmbeddingF32, 4);
        let hold = exec.hold_poll.clone();
        let nan_lane = exec.nan_lane.clone();
        hold.store(true, Ordering::Release);
        let runtime =
            EncodeRuntime::start_with_executor(&manifest, config, 16, move || Ok(exec)).unwrap();

        // Prime one in-flight launch so the next two requests coalesce into a single 2-lane batch.
        let primer = runtime
            .submit(EncodeRequest {
                items: vec![EncodeItem { tokens: vec![1], shared_prefix_len: 0 }],
                output: EncodeOutputSelection::Embedding,
                core_parameters: Default::default(),
            })
            .unwrap();
        for _ in 0..200 {
            if launches.lock().unwrap().len() == 1 {
                break;
            }
            tokio::time::sleep(Duration::from_millis(2)).await;
        }
        *nan_lane.lock().unwrap() = Some(1);
        let req0 = runtime
            .submit(EncodeRequest {
                items: vec![EncodeItem { tokens: vec![2], shared_prefix_len: 0 }],
                output: EncodeOutputSelection::Embedding,
                core_parameters: Default::default(),
            })
            .unwrap();
        let req1 = runtime
            .submit(EncodeRequest {
                items: vec![EncodeItem { tokens: vec![3], shared_prefix_len: 0 }],
                output: EncodeOutputSelection::Embedding,
                core_parameters: Default::default(),
            })
            .unwrap();
        hold.store(false, Ordering::Release);
        assert!(primer.wait().await.is_ok());
        // Lane 0 must NOT receive Ok(...) when lane 1 in the same launch emits NaN.
        let r0 = req0.wait().await;
        let r1 = req1.wait().await;
        assert!(r0.is_err(), "lane 0 must fail atomically with lane 1, got {r0:?}");
        assert!(r1.is_err(), "lane 1 must fail on NaN, got {r1:?}");
        assert!(!runtime.healthy());
        assert!(runtime.close().drained);
    }

    struct FakeEncodeSleepController {
        fail_sleep_admission: AtomicBool,
        fail_sleep_fatal: AtomicBool,
        fail_wake_admission: AtomicBool,
        undrained: AtomicBool,
    }

    impl FakeEncodeSleepController {
        fn new() -> Self {
            Self {
                fail_sleep_admission: AtomicBool::new(false),
                fail_sleep_fatal: AtomicBool::new(false),
                fail_wake_admission: AtomicBool::new(false),
                undrained: AtomicBool::new(false),
            }
        }
    }

    impl SleepController for FakeEncodeSleepController {
        fn status(&self) -> SleepStatus {
            SleepStatus::default()
        }
        fn default_sleep_level(&self) -> SleepLevel {
            SleepLevel::Level1
        }
        fn validate(&self, _level: SleepLevel) -> Result<()> {
            Ok(())
        }
        fn has_undrained_work(&self) -> bool {
            self.undrained.load(Ordering::Acquire)
        }
        fn sleep(&self, level: SleepLevel) -> Result<SleepOutcome> {
            if self.fail_sleep_fatal.swap(false, Ordering::AcqRel) {
                return Err(Error::execution(ExecutionError::Worker, "fatal VMM sleep failure"));
            }
            if self.fail_sleep_admission.swap(false, Ordering::AcqRel) {
                return Err(Error::admission(AdmissionError::Conflict, "simulated sleep rejection"));
            }
            Ok(SleepOutcome {
                level: level.as_u8(),
                reclaimed_bytes: if level == SleepLevel::Level2 { 4096 } else { 2048 },
                kept_mapped_bytes: 512,
                host_backup_bytes: 256,
            })
        }
        fn wake(&self) -> Result<WakeOutcome> {
            if self.fail_wake_admission.swap(false, Ordering::AcqRel) {
                return Err(Error::admission(AdmissionError::Conflict, "simulated wake rejection"));
            }
            Ok(WakeOutcome { restored_bytes: 2048 })
        }
    }

    #[tokio::test]
    async fn encode_runtime_sleep_wake_downgrade_rollback_and_fail_closed() {
        let (config, manifest) = encode_fixture(
            &[(2, 16, 32)],
            OutputKind::EmbeddingF32,
            4,
            false,
            None,
        );
        let (mut exec, launches, _, _) =
            FakeEncodeExecutor::new(manifest.clone(), OutputKind::EmbeddingF32, 4);
        exec.has_peers = true;
        let hold = exec.hold_poll.clone();
        let peer_sleep_calls = exec.peer_sleep_calls.clone();
        let peer_wake_calls = exec.peer_wake_calls.clone();
        let peer_downgrade_calls = exec.peer_downgrade_calls.clone();
        let runtime =
            EncodeRuntime::start_with_executor(&manifest, config, 16, move || Ok(exec)).unwrap();
        let controller = Arc::new(FakeEncodeSleepController::new());
        runtime.attach_sleep_controller(controller.clone());

        // 1. Drain timeout reopens admission so requests continue working.
        hold.store(true, Ordering::Release);
        let in_flight = runtime
            .submit(EncodeRequest {
                items: vec![EncodeItem { tokens: vec![1, 2], shared_prefix_len: 0 }],
                output: EncodeOutputSelection::Embedding,
                core_parameters: Default::default(),
            })
            .unwrap();
        for _ in 0..200 {
            if launches.lock().unwrap().len() == 1 {
                break;
            }
            tokio::time::sleep(Duration::from_millis(2)).await;
        }
        let timeout_err = runtime
            .sleep(SleepLevel::Level1, Duration::from_millis(15))
            .unwrap_err();
        assert!(matches!(timeout_err, Error::Admission(AdmissionError::Conflict(_))), "{timeout_err}");
        assert!(!runtime.sleep_or_transitioning());
        assert!(runtime.healthy());
        hold.store(false, Ordering::Release);
        assert!(in_flight.wait().await.is_ok());

        // 2. Recoverable rank-0 sleep rejection rolls back peers and reopens admission.
        controller.fail_sleep_admission.store(true, Ordering::Release);
        let rej = runtime
            .sleep(SleepLevel::Level1, Duration::from_secs(1))
            .unwrap_err();
        assert!(matches!(rej, Error::Admission(AdmissionError::Conflict(_))), "{rej}");
        assert_eq!(peer_sleep_calls.load(Ordering::Relaxed), 1);
        assert_eq!(peer_wake_calls.load(Ordering::Relaxed), 1);
        assert!(!runtime.sleep_or_transitioning());
        assert!(runtime.healthy());

        // 3. Successful Level 1 sleep -> rejects submit while sleeping -> Level 1->2 downgrade ->
        // rejects Level 2->1 -> recoverable wake rejection keeps sleeping -> wake succeeds.
        let rep1 = runtime.sleep(SleepLevel::Level1, Duration::from_secs(1)).unwrap();
        assert_eq!(rep1.level, 1);
        assert!(runtime.sleep_status().is_sleeping);
        assert!(runtime.sleep_or_transitioning());
        let while_sleeping = runtime
            .submit(EncodeRequest {
                items: vec![EncodeItem { tokens: vec![5], shared_prefix_len: 0 }],
                output: EncodeOutputSelection::Embedding,
                core_parameters: Default::default(),
            })
            .unwrap_err();
        assert!(while_sleeping.to_string().contains("sleeping"), "{while_sleeping}");

        let rep2 = runtime.sleep(SleepLevel::Level2, Duration::from_secs(1)).unwrap();
        assert_eq!(rep2.level, 2);
        assert_eq!(peer_downgrade_calls.load(Ordering::Relaxed), 1);
        assert!(runtime.validate_sleep(SleepLevel::Level1).is_err());

        controller.fail_wake_admission.store(true, Ordering::Release);
        let wake_rej = runtime.wake_up().unwrap_err();
        assert!(matches!(wake_rej, Error::Admission(AdmissionError::Conflict(_))), "{wake_rej}");
        assert!(runtime.sleep_status().is_sleeping);
        assert!(runtime.healthy());

        let wake_ok = runtime.wake_up().unwrap();
        assert!(wake_ok.restored_bytes > 0);
        assert!(!runtime.sleep_status().is_sleeping);
        assert!(!runtime.sleep_or_transitioning());
        let after_wake = runtime
            .submit(EncodeRequest {
                items: vec![EncodeItem { tokens: vec![9, 10], shared_prefix_len: 0 }],
                output: EncodeOutputSelection::Embedding,
                core_parameters: Default::default(),
            })
            .unwrap()
            .wait()
            .await
            .unwrap();
        assert_eq!(after_wake.values[0], 19.0);

        // 4. Fatal sleep error fails closed: clears healthy BEFORE returning and leaves admission closed.
        controller.fail_sleep_fatal.store(true, Ordering::Release);
        let fatal = runtime
            .sleep(SleepLevel::Level1, Duration::from_secs(1))
            .unwrap_err();
        assert!(matches!(fatal, Error::Execution(_)), "{fatal}");
        assert!(!runtime.healthy());
        assert!(runtime.sleep_or_transitioning());
        assert!(runtime.close().drained);
    }

    #[tokio::test]
    async fn encode_runtime_isolates_embedding_and_score_requests_on_dual_output_core() {
        let (mut config, mut manifest) = encode_fixture(
            &[(4, 16, 64)],
            OutputKind::EmbeddingF32,
            4,
            false,
            None,
        );
        // Add a second SCORE_F32 output binding to the same encode graph (dual-output core).
        let score_buf = "score_out_0".to_string();
        let next_device = manifest
            .buffers
            .iter()
            .map(|b| b.address + b.nbytes)
            .max()
            .unwrap_or(0)
            .next_multiple_of(256)
            + 256;
        manifest.buffers.push(BufferDescriptor {
            name: score_buf.clone(),
            dtype: Dtype::Float32,
            shape: vec![4, 4],
            strides: vec![4, 1],
            nbytes: 4 * 4 * 4,
            address: next_device,
        });
        manifest.graphs[0].output_bindings.push(OutputReadback {
            buffer_name: score_buf.clone(),
            rank_zero_only: false,
        });
        config.contract.graphs[0].outputs.push(OutputBinding {
            buffer: score_buf,
            kind: OutputKind::ScoreF32,
            rate_hz: 0,
            default_variant: false,
        });

        let (exec, launches, _, _) =
            FakeEncodeExecutor::new(manifest.clone(), OutputKind::EmbeddingF32, 4);
        let hold = exec.hold_poll.clone();
        hold.store(true, Ordering::Release);
        let runtime =
            EncodeRuntime::start_with_executor(&manifest, config, 16, move || Ok(exec)).unwrap();

        let primer = runtime
            .submit(EncodeRequest {
                items: vec![EncodeItem { tokens: vec![1], shared_prefix_len: 0 }],
                output: EncodeOutputSelection::Embedding,
                core_parameters: Default::default(),
            })
            .unwrap();
        for _ in 0..200 {
            if launches.lock().unwrap().len() == 1 {
                break;
            }
            tokio::time::sleep(Duration::from_millis(2)).await;
        }
        let emb_req = runtime
            .submit(EncodeRequest {
                items: vec![EncodeItem { tokens: vec![2], shared_prefix_len: 0 }],
                output: EncodeOutputSelection::Embedding,
                core_parameters: Default::default(),
            })
            .unwrap();
        let score_req = runtime
            .submit(EncodeRequest {
                items: vec![EncodeItem { tokens: vec![3], shared_prefix_len: 0 }],
                output: EncodeOutputSelection::Score,
                core_parameters: Default::default(),
            })
            .unwrap();
        hold.store(false, Ordering::Release);
        assert!(primer.wait().await.is_ok());
        assert!(emb_req.wait().await.is_ok());
        assert!(score_req.wait().await.is_ok());

        let recorded = launches.lock().unwrap();
        assert_eq!(recorded.len(), 3, "Embedding and Score requests must launch separately");
        assert_eq!(recorded[1].live_rows, 1);
        assert_eq!(recorded[2].live_rows, 1);
        assert!(runtime.close().drained);
    }

    #[tokio::test]
    async fn encode_runtime_marks_undrained_when_sleep_controller_has_undrained_work() {
        let (config, manifest) = encode_fixture(
            &[(2, 16, 32)],
            OutputKind::EmbeddingF32,
            4,
            false,
            None,
        );
        let (exec, _, _, _) =
            FakeEncodeExecutor::new(manifest.clone(), OutputKind::EmbeddingF32, 4);
        let runtime =
            EncodeRuntime::start_with_executor(&manifest, config, 8, move || Ok(exec)).unwrap();
        let controller = Arc::new(FakeEncodeSleepController::new());
        runtime.attach_sleep_controller(controller.clone());

        controller.undrained.store(true, Ordering::Release);
        let shutdown = runtime.close();
        assert!(!shutdown.drained);
        assert!(shutdown.error.is_none());
    }

    #[tokio::test]
    async fn encode_runtime_panic_cleans_up_health_pending_waiters_and_shutdown() {
        let (config, manifest) = encode_fixture(
            &[(2, 16, 32)],
            OutputKind::EmbeddingF32,
            4,
            false,
            None,
        );
        let (exec, _, _, _) =
            FakeEncodeExecutor::new(manifest.clone(), OutputKind::EmbeddingF32, 4);
        exec.panic_on_submit.store(true, Ordering::Release);
        let runtime =
            EncodeRuntime::start_with_executor(&manifest, config, 8, move || Ok(exec)).unwrap();

        let err = runtime
            .submit(EncodeRequest {
                items: vec![EncodeItem { tokens: vec![1, 2], shared_prefix_len: 0 }],
                output: EncodeOutputSelection::Embedding,
                core_parameters: Default::default(),
            })
            .unwrap()
            .wait()
            .await
            .unwrap_err();
        assert!(err.to_string().contains("panicked"), "{err}");
        assert!(!runtime.wait(Duration::from_secs(2)));
        assert!(!runtime.healthy());
        assert_eq!(runtime.metrics().pending.load(Ordering::Relaxed), 0);
        let shutdown = runtime.close();
        assert!(shutdown.drained);
        assert!(
            shutdown
                .error
                .as_ref()
                .is_some_and(|e| e.to_string().contains("panicked")),
            "unexpected shutdown error: {:?}",
            shutdown.error
        );
    }

    #[test]
    fn encode_runtime_wait_returns_true_while_running_and_false_after_stop() {
        let (config, manifest) = encode_fixture(
            &[(2, 16, 32)],
            OutputKind::EmbeddingF32,
            4,
            false,
            None,
        );
        let (exec, _, _, _) =
            FakeEncodeExecutor::new(manifest.clone(), OutputKind::EmbeddingF32, 4);
        let runtime =
            EncodeRuntime::start_with_executor(&manifest, config, 8, move || Ok(exec)).unwrap();

        assert!(runtime.wait(Duration::from_millis(20)));
        assert!(runtime.healthy());

        runtime.request_stop();
        assert!(!runtime.wait(Duration::from_secs(2)));
        let shutdown = runtime.close();
        assert!(shutdown.drained);
        assert!(shutdown.error.is_none());
    }

    #[tokio::test]
    async fn encode_runtime_submit_rejects_out_of_vocab_tokens_without_killing_worker() {
        let (config, manifest) = encode_fixture(
            &[(2, 16, 32)],
            OutputKind::EmbeddingF32,
            4,
            false,
            None,
        );
        let (exec, _, _, _) =
            FakeEncodeExecutor::new(manifest.clone(), OutputKind::EmbeddingF32, 4);
        let runtime =
            EncodeRuntime::start_with_executor(&manifest, config, 8, move || Ok(exec)).unwrap();

        // Out-of-vocab token <= i32::MAX and > i32::MAX must both fail admission cleanly.
        for bad_token in [32_000u32, (i32::MAX as u32) + 1] {
            let err = runtime
                .submit(EncodeRequest {
                    items: vec![EncodeItem {
                        tokens: vec![1, bad_token],
                        shared_prefix_len: 0,
                    }],
                    output: EncodeOutputSelection::Embedding,
                    core_parameters: Default::default(),
                })
                .unwrap_err();
            assert!(
                matches!(err, Error::Admission(AdmissionError::Invalid(_))),
                "unexpected error for token {bad_token}: {err}"
            );
        }

        // Worker remains healthy and continues serving valid requests.
        assert!(runtime.healthy());
        let ok = runtime
            .submit(EncodeRequest {
                items: vec![EncodeItem {
                    tokens: vec![10, 20],
                    shared_prefix_len: 0,
                }],
                output: EncodeOutputSelection::Embedding,
                core_parameters: Default::default(),
            })
            .unwrap()
            .wait()
            .await
            .unwrap();
        assert_eq!(ok.values[0], 30.0);
        assert!(runtime.close().drained);
    }

    #[test]
    fn encode_inputs_rejects_int32_bindings_exceeding_admitted_domain() {
        // 1. input_vocabulary > i32::MAX + 1 with Int32 token_ids must fail EncodeInputs::new.
        let (mut config, manifest) = encode_fixture(
            &[(2, 16, 32)],
            OutputKind::EmbeddingF32,
            4,
            false,
            None,
        );
        config.contract.input_vocabulary = (i32::MAX as usize) + 2;
        let err = EncodeInputs::new(&config, &manifest).err().unwrap();
        assert!(err.to_string().contains("int32"), "{err}");

        // Switching token_ids to Int64 makes input_vocabulary > i32::MAX + 1 representable.
        let mut manifest_i64 = manifest.clone();
        let token_buf = manifest_i64
            .buffers
            .iter_mut()
            .find(|b| b.name == "token_ids")
            .unwrap();
        token_buf.dtype = Dtype::Int64;
        token_buf.nbytes *= 2;
        let token_nbytes = token_buf.nbytes;
        manifest_i64.input_frame_bytes += token_nbytes;
        for graph in &mut manifest_i64.graphs {
            for ib in &mut graph.input_bindings {
                if ib.buffer_name == "token_ids" {
                    ib.nbytes = token_nbytes;
                }
            }
        }
        assert!(EncodeInputs::new(&config, &manifest_i64).is_ok());

        // 2. value_offset pushing admitted tokens past i32::MAX must fail EncodeInputs::new.
        let (mut offset_cfg, offset_manifest) = encode_fixture(
            &[(2, 16, 32)],
            OutputKind::EmbeddingF32,
            4,
            false,
            None,
        );
        offset_cfg.contract.graphs[0]
            .inputs
            .iter_mut()
            .find(|b| b.source == ValueSource::PromptToken)
            .unwrap()
            .value_offset = i64::from(i32::MAX);
        let err = EncodeInputs::new(&offset_cfg, &offset_manifest).err().unwrap();
        assert!(err.to_string().contains("int32"), "{err}");

        // 3. Out-of-i32 padding on an Int32 binding must fail EncodeInputs::new.
        let (mut pad_cfg, pad_manifest) = encode_fixture(
            &[(2, 16, 32)],
            OutputKind::EmbeddingF32,
            4,
            false,
            None,
        );
        pad_cfg.contract.graphs[0]
            .inputs
            .iter_mut()
            .find(|b| b.source == ValueSource::PromptToken)
            .unwrap()
            .padding = i64::from(i32::MAX) + 1;
        let err = EncodeInputs::new(&pad_cfg, &pad_manifest).err().unwrap();
        assert!(err.to_string().contains("int32"), "{err}");

        // 4. PreparedContract::validate rejects state_rows_per_request == 1 on Encode graphs.
        let (mut rows_cfg, rows_manifest) = encode_fixture(
            &[(2, 16, 32)],
            OutputKind::EmbeddingF32,
            4,
            false,
            None,
        );
        rows_cfg.contract.graphs[0].state_rows_per_request = 1;
        assert!(rows_cfg.contract.validate(&rows_manifest).is_err());

        // 5. RequestGeneration rejects nonzero value_offset at load time instead of overflowing
        // inside the worker loop.
        for bad_offset in [i64::MAX, 1, -1] {
            let (mut gen_cfg, gen_manifest) = encode_fixture(
                &[(2, 16, 32)],
                OutputKind::EmbeddingF32,
                4,
                false,
                None,
            );
            gen_cfg.contract.graphs[0]
                .inputs
                .iter_mut()
                .find(|b| b.source == ValueSource::RequestGeneration)
                .unwrap()
                .value_offset = bad_offset;
            let err = EncodeInputs::new(&gen_cfg, &gen_manifest).err().unwrap();
            assert!(err.to_string().contains("RequestGeneration"), "{err}");
        }

        // 6. Multi-dimensional score-only cores (score_dim > 1) remain valid for native
        // EncodeRuntime callers per model-contract.md (S > 0), but HTTP server startup rejects
        // them because /v1/rerank requires scalar (S=1) scores and no HTTP endpoint is servable.
        let (multi_score_cfg, multi_score_manifest) =
            encode_fixture(&[(1, 8, 8)], OutputKind::ScoreF32, 2, false, None);
        assert!(crate::model::catalog::validate(&multi_score_cfg, &multi_score_manifest).is_ok());
        let multi_caps =
            CoreCapabilities::from_contract(&multi_score_cfg.contract, &multi_score_manifest)
                .unwrap();
        let err = super::super::validate_encode_http_capabilities(true, &multi_caps)
            .err()
            .expect("multi-dim score-only encode core must be rejected by HTTP startup");
        assert!(err.to_string().contains("scalar (S=1) SCORE_F32"), "{err}");

        // Scalar score-only cores (score_dim == 1) remain servable over HTTP.
        let (scalar_score_cfg, scalar_score_manifest) =
            encode_fixture(&[(1, 8, 8)], OutputKind::ScoreF32, 1, false, None);
        assert!(crate::model::catalog::validate(&scalar_score_cfg, &scalar_score_manifest).is_ok());
        let scalar_caps =
            CoreCapabilities::from_contract(&scalar_score_cfg.contract, &scalar_score_manifest)
                .unwrap();
        assert!(super::super::validate_encode_http_capabilities(true, &scalar_caps).is_ok());

        // 7. EncodeRuntime clamps runtime-advertised max_sequence_tokens to the surviving
        // prepared encode bucket capacity so /v1/models and /v1/model/info agree with submit().
        let (mut short_cfg, short_manifest) =
            encode_fixture(&[(1, 16, 16)], OutputKind::EmbeddingF32, 4, false, None);
        short_cfg.prepared_sequence_tokens = 32;
        short_cfg.limits.max_sequence_tokens = 32;
        let (exec, _, _, _) =
            FakeEncodeExecutor::new(short_manifest.clone(), OutputKind::EmbeddingF32, 4);
        let runtime =
            EncodeRuntime::start_with_executor(&short_manifest, short_cfg, 16, move || Ok(exec))
                .unwrap();
        assert_eq!(runtime.catalog().max_item_tokens(), 16);
        assert_eq!(runtime.config().limits.max_sequence_tokens, 16);
    }

    fn test_worker(
        buckets: &[(usize, usize, usize)],
        output_dim: usize,
    ) -> (EncodeWorker, FakeEncodeExecutor) {
        let (config, manifest) =
            encode_fixture(buckets, OutputKind::EmbeddingF32, output_dim, false, None);
        let catalog = EncodeCatalog::from_contract(&config, &manifest).unwrap();
        let inputs = EncodeInputs::new(&config, &manifest).unwrap();
        let (sender, receiver) = mpsc::sync_channel(16);
        let (_admin_tx, admin_rx) = mpsc::sync_channel(4);
        let metrics = Arc::new(super::super::metrics::Metrics::new(
            0,
            0,
            config.decode_weight_bytes,
            config.completion_token_capacity,
        ));
        let sleep_handles = ZeroKvSleepHandles {
            admission_gate: Arc::new(Mutex::new(EncodeAdmissionGate {
                accepting: true,
                sender,
            })),
            sleep_controller: Arc::new(OnceLock::new()),
            sleep_state: Arc::new(Mutex::new(SleepStatus::default())),
            sleep_phase: Arc::new(AtomicU64::new(SLEEP_PHASE_AWAKE)),
            metrics,
            healthy: Arc::new(AtomicBool::new(true)),
        };
        let worker = EncodeWorker::new(
            Arc::new(config),
            catalog,
            inputs,
            receiver,
            admin_rx,
            Arc::new(AtomicBool::new(false)),
            sleep_handles,
        );
        let (exec, _, _, _) =
            FakeEncodeExecutor::new(manifest, OutputKind::EmbeddingF32, output_dim);
        (worker, exec)
    }

    #[test]
    fn encode_worker_reap_cancelled_pending_does_not_rescan_pending_items_while_in_flight() {
        let (mut worker, mut exec) = test_worker(&[(1, 16, 16)], 4);
        exec.hold_poll.store(true, Ordering::Release);

        // Request 1 has 2 items; item 0 will dispatch in-flight while item 1 stays pending.
        let (tx1, _rx1) = oneshot::channel();
        let cancel1 = Arc::new(AtomicBool::new(false));
        worker.enqueue_incoming(IncomingEncode {
            request: EncodeRequest {
                items: vec![
                    EncodeItem { tokens: vec![1], shared_prefix_len: 0 },
                    EncodeItem { tokens: vec![2], shared_prefix_len: 0 },
                ],
                output: EncodeOutputSelection::Embedding,
                core_parameters: Default::default(),
            },
            response: tx1,
            item_images: Vec::new(),
            cancelled: cancel1.clone(),
        });

        // Requests 2 and 3 remain queued behind request 1 with multiple unrelated pending items.
        let (tx2, mut rx2) = oneshot::channel();
        worker.enqueue_incoming(IncomingEncode {
            request: EncodeRequest {
                items: vec![
                    EncodeItem { tokens: vec![10], shared_prefix_len: 0 },
                    EncodeItem { tokens: vec![20], shared_prefix_len: 0 },
                ],
                output: EncodeOutputSelection::Embedding,
                core_parameters: Default::default(),
            },
            response: tx2,
            item_images: Vec::new(),
            cancelled: Arc::new(AtomicBool::new(false)),
        });
        let (tx3, mut rx3) = oneshot::channel();
        worker.enqueue_incoming(IncomingEncode {
            request: EncodeRequest {
                items: vec![EncodeItem { tokens: vec![30], shared_prefix_len: 0 }],
                output: EncodeOutputSelection::Embedding,
                core_parameters: Default::default(),
            },
            response: tx3,
            item_images: Vec::new(),
            cancelled: Arc::new(AtomicBool::new(false)),
        });

        // Dispatch item 0 of request 1; it remains in flight while hold_poll is set.
        assert!(worker.dispatch_next(&mut exec).unwrap());
        assert!(worker.in_flight.is_some());
        assert_eq!(worker.pending_items.len(), 4);

        // Cancel request 1 while its first lane is in flight.
        cancel1.store(true, Ordering::Release);
        assert!(worker.reap_cancelled_pending());
        // Item 1 of request 1 was reaped; request 1 remains active for its in-flight lane.
        assert_eq!(worker.pending_items.len(), 3);
        assert!(worker.active_requests[&1].pending_reaped);
        assert_eq!(worker.active_requests[&1].remaining, 1);

        // Record the ring-buffer slice layout; subsequent ticks must not rotate pending_items.
        let (head_before, tail_before) = worker.pending_items.as_slices();
        let before_layout = (
            head_before.as_ptr(),
            head_before.len(),
            tail_before.as_ptr(),
            tail_before.len(),
        );
        for _ in 0..8 {
            assert!(!worker.reap_cancelled_pending());
        }
        let (head_after, tail_after) = worker.pending_items.as_slices();
        let after_layout = (
            head_after.as_ptr(),
            head_after.len(),
            tail_after.as_ptr(),
            tail_after.len(),
        );
        assert_eq!(before_layout, after_layout);

        // Releasing completion drains the cancelled lane and serves requests 2 and 3 in order.
        exec.hold_poll.store(false, Ordering::Release);
        assert!(worker.poll_completion(&mut exec).unwrap());
        assert!(!worker.active_requests.contains_key(&1));
        while worker.in_flight.is_some() || !worker.pending_items.is_empty() {
            let _ = worker.dispatch_next(&mut exec).unwrap();
            let _ = worker.poll_completion(&mut exec).unwrap();
        }
        assert_eq!(rx2.try_recv().unwrap().unwrap().values[0], 10.0);
        assert_eq!(rx3.try_recv().unwrap().unwrap().values[0], 30.0);
    }

    #[test]
    fn encode_worker_allocates_output_storage_lazily_on_first_completion() {
        let (mut worker, mut exec) = test_worker(&[(1, 16, 16)], 8);

        let (tx1, mut rx1) = oneshot::channel();
        worker.enqueue_incoming(IncomingEncode {
            request: EncodeRequest {
                items: vec![
                    EncodeItem { tokens: vec![3], shared_prefix_len: 0 },
                    EncodeItem { tokens: vec![4], shared_prefix_len: 0 },
                ],
                output: EncodeOutputSelection::Embedding,
                core_parameters: Default::default(),
            },
            response: tx1,
            item_images: Vec::new(),
            cancelled: Arc::new(AtomicBool::new(false)),
        });
        let (tx2, mut rx2) = oneshot::channel();
        worker.enqueue_incoming(IncomingEncode {
            request: EncodeRequest {
                items: vec![EncodeItem { tokens: vec![5], shared_prefix_len: 0 }],
                output: EncodeOutputSelection::Embedding,
                core_parameters: Default::default(),
            },
            response: tx2,
            item_images: Vec::new(),
            cancelled: Arc::new(AtomicBool::new(false)),
        });

        // Queued requests must not allocate output vectors prior to completion.
        assert_eq!(worker.active_requests[&1].values.capacity(), 0);
        assert_eq!(worker.active_requests[&2].values.capacity(), 0);

        // Dispatch and complete item 0 of request 1: request 1 allocates; queued request 2 stays empty.
        assert!(worker.dispatch_next(&mut exec).unwrap());
        assert_eq!(worker.active_requests[&1].values.capacity(), 0);
        assert!(worker.poll_completion(&mut exec).unwrap());
        assert_eq!(worker.active_requests[&1].values.len(), 16);
        assert_eq!(worker.active_requests[&2].values.capacity(), 0);

        // Finish remaining items and verify values.
        while worker.in_flight.is_some() || !worker.pending_items.is_empty() {
            let _ = worker.dispatch_next(&mut exec).unwrap();
            let _ = worker.poll_completion(&mut exec).unwrap();
        }
        let r1 = rx1.try_recv().unwrap().unwrap();
        assert_eq!(r1.values.len(), 16);
        assert_eq!(r1.values[0], 3.0);
        assert_eq!(r1.values[8], 4.0);
        let r2 = rx2.try_recv().unwrap().unwrap();
        assert_eq!(r2.values.len(), 8);
        assert_eq!(r2.values[0], 5.0);
    }

    fn multimodal_encode_fixture(feature_slots: usize) -> (ModelConfig, ExecutionManifest) {
        let (mut config, mut manifest) = encode_fixture(
            &[(2, 32, 64)],
            OutputKind::EmbeddingF32,
            4,
            false,
            None,
        );
        // Enable RowBroken vision with 1 patch capacity (16 patches -> 4 features).
        config.contract.vision = VisionCapabilities {
            feature_slots,
            features_per_request: 4,
            max_images: 2,
            patches_per_feature: 4,
            patch_capacities: vec![16],
            patch_features: 12,
        };
        config.contract.frontend.image_layout =
            Some(crate::model::contract::ImageLayoutKind::RowBroken);
        config.contract.frontend.image_preparation =
            Some(crate::model::contract::ImagePreparationKind::MaxSidePatchMerge);
        config.contract.frontend.image_tokens =
            Some(crate::model::contract::ImageTokenLayout {
                feature_token: 10,
                video_feature_token: None,
                span: None,
            });

        // Add vision_feature_slots to ENCODE graph.
        let mut next_addr = manifest
            .buffers
            .iter()
            .map(|b| b.address + b.nbytes)
            .max()
            .unwrap_or(0)
            + 256;
        let slot_buf_offset = manifest.input_frame_bytes;
        manifest.buffers.push(BufferDescriptor {
            name: "vision_feature_slots".into(),
            address: next_addr,
            dtype: Dtype::Int32,
            shape: vec![2],
            strides: vec![1],
            nbytes: 8,
        });
        next_addr += 256;
        manifest.input_frame_bytes += 8;
        manifest.graphs[0].input_bindings.push(InputBinding {
            buffer_name: "vision_feature_slots".into(),
            host_offset: slot_buf_offset,
            nbytes: 8,
        });
        config.contract.graphs[0]
            .inputs
            .push(crate::model::contract::ValueBinding {
                buffer: "vision_feature_slots".into(),
                source: ValueSource::ImageFeatureSlot,
                indexing: InputIndexing::SubmissionRow,
                value_offset: 0,
                padding: -1,
                tensor: String::new(),
                parameter: String::new(),
            });

        // Add VISION graph buffers (patch_capacity = 16, patch_features = 12).
        let vision_bufs: Vec<(&str, Dtype, Vec<usize>, Vec<usize>, usize)> = vec![
            ("vision_slot", Dtype::Int32, vec![1], vec![1], 4),
            ("vision_generation", Dtype::Int64, vec![1], vec![1], 8),
            ("vision_feature_slot", Dtype::Int32, vec![1], vec![1], 4),
            ("vision_pixel_values", Dtype::Float32, vec![16, 12], vec![12, 1], 16 * 12 * 4),
            ("vision_position_ids", Dtype::Int64, vec![16, 2], vec![2, 1], 16 * 2 * 8),
            ("vision_cu_seqlens", Dtype::Int32, vec![2], vec![1], 8),
            ("vision_num_patches", Dtype::Int32, vec![1], vec![1], 4),
            ("vision_feature_offset", Dtype::Int32, vec![1], vec![1], 4),
        ];
        let mut v_bindings: Vec<InputBinding> = manifest.graphs[0].input_bindings[..2].to_vec();
        for (name, dtype, shape, strides, nbytes) in vision_bufs {
            let align = dtype.size();
            let offset = (manifest.input_frame_bytes + align - 1) & !(align - 1);
            let addr = (next_addr + 255) & !255;
            manifest.buffers.push(BufferDescriptor {
                name: name.into(),
                address: addr,
                dtype,
                shape,
                strides,
                nbytes,
            });
            next_addr = addr + nbytes + 256;
            manifest.input_frame_bytes = offset + nbytes;
            v_bindings.push(InputBinding {
                buffer_name: name.into(),
                host_offset: offset,
                nbytes,
            });
        }
        manifest.input_frame_bytes = (manifest.input_frame_bytes + 7) & !7;
        manifest.graphs.push(GraphDescriptor {
            name: "vision_p16".into(),
            kind: GraphKind::Vision,
            sampling_mode: SamplingMode::General,
            handle: 2,
            batch_capacity: 1,
            token_capacity: 16,
            packed_token_capacity: 0,
            prefill_capacity: 0,
            draft_tokens: 0,
            confidence_width: 0,
            estimated_duration_ns: 0,
            input_bindings: v_bindings,
            output_bindings: Vec::new(),
            tuned_bindings: Vec::new(),
            grammar_delivery: false,
        });
        let v_contract_inputs = vec![
            ("vision_slot", ValueSource::RequestSlot, ""),
            ("vision_generation", ValueSource::RequestGeneration, ""),
            ("vision_feature_slot", ValueSource::ImageFeatureSlot, ""),
            ("vision_pixel_values", ValueSource::ImageTensor, "vision_pixel_values"),
            ("vision_position_ids", ValueSource::ImageTensor, "vision_position_ids"),
            ("vision_cu_seqlens", ValueSource::ImageTensor, "vision_cu_seqlens"),
            ("vision_num_patches", ValueSource::ImageTensor, "vision_num_patches"),
            ("vision_feature_offset", ValueSource::ImageTensor, "vision_feature_offset"),
        ]
        .into_iter()
        .map(|(buf, src, tensor)| crate::model::contract::ValueBinding {
            buffer: buf.into(),
            source: src,
            indexing: InputIndexing::Scalar,
            value_offset: 0,
            padding: 0,
            tensor: tensor.into(),
            parameter: String::new(),
        })
        .collect();
        config
            .contract
            .graphs
            .push(crate::model::contract::GraphContract {
                graph: "vision_p16".into(),
                kind: GraphOperation::Vision,
                inputs: v_contract_inputs,
                outputs: Vec::new(),
                state: Vec::new(),
                state_rows_per_request: 0,
                draft_cursor: None,
                embedding_tables: Vec::new(),
                pending_token: None,
                tuned_bindings: Vec::new(),
            });
        (config, manifest)
    }

    #[tokio::test]
    async fn encode_runtime_vision_contract_validation_and_feature_slot_bounding() {
        // 1. Valid multimodal encode+vision fixture passes catalog & EncodeInputs validation.
        let (config, manifest) = multimodal_encode_fixture(1);
        crate::model::catalog::validate(&config, &manifest).unwrap();
        EncodeInputs::new(&config, &manifest).unwrap();

        // 2. 3D position_dimensions is rejected structurally by contract & catalog validation.
        let mut bad_pos = config.clone();
        bad_pos.contract.frontend.position_dimensions = 3;
        assert!(crate::model::catalog::validate(&bad_pos, &manifest).is_err());

        // 3. Enabled vision without VISION graph is rejected by catalog validation.
        let (mut no_v_cfg, no_v_manifest) =
            encode_fixture(&[(2, 32, 64)], OutputKind::EmbeddingF32, 4, false, None);
        no_v_cfg.contract.vision = config.contract.vision.clone();
        no_v_cfg.contract.frontend.image_layout = config.contract.frontend.image_layout;
        no_v_cfg.contract.frontend.image_preparation = config.contract.frontend.image_preparation;
        no_v_cfg.contract.frontend.image_tokens = config.contract.frontend.image_tokens.clone();
        assert!(crate::model::catalog::validate(&no_v_cfg, &no_v_manifest).is_err());

        // 4. Non-zero value_offset on Vision RequestGeneration is rejected by EncodeInputs::new.
        let mut bad_v_offset = config.clone();
        bad_v_offset.contract.graphs[1]
            .inputs
            .iter_mut()
            .find(|b| b.source == ValueSource::RequestGeneration)
            .unwrap()
            .value_offset = 1;
        assert!(EncodeInputs::new(&bad_v_offset, &manifest).is_err());

        // 5. Runtime with feature_slots = 1 and batch_capacity = 2:
        //    - Rejects cumulative features > features_per_request (4) cleanly with 400.
        //    - Dispatches 2 image-bearing items in one request across 2 batches without killing worker.
        let (exec, launches, _, _) =
            FakeEncodeExecutor::new(manifest.clone(), OutputKind::EmbeddingF32, 4);
        let runtime =
            EncodeRuntime::start_with_executor(&manifest, config, 8, move || Ok(exec)).unwrap();

        let make_img = |tokens: usize, patches: usize| crate::frontend::images::ImageGeometry {
            height: 8,
            width: patches / 4 * 2,
            grid_thw: [1, 4, (patches / 4) as i64],
            patches,
            tokens,
        };
        let overflow = Arc::new(crate::frontend::images::ProcessedImages {
            pixel_values: vec![0.0; 2 * 16 * 12],
            geometry: vec![make_img(3, 16), make_img(3, 16)], // 3 + 3 = 6 > features_per_request(4)
            position_ids: vec![[0, 0]; 2 * 16],
            interpolation_indices: Vec::new(),
            interpolation_weights: Vec::new(),
            cu_seqlens: vec![0, 16, 32],
        });
        let err = runtime
            .submit_with_images(
                EncodeRequest {
                    items: vec![EncodeItem {
                        tokens: vec![1, 10, 2],
                        shared_prefix_len: 0,
                    }],
                    output: EncodeOutputSelection::Embedding,
                    core_parameters: Default::default(),
                },
                vec![vec![overflow]],
            )
            .unwrap_err();
        assert!(matches!(err, Error::Admission(AdmissionError::Image(_))), "{err}");
        assert!(runtime.healthy());

        // Malformed pixel_values extent is rejected at admission (400) without killing worker.
        let malformed_pixels = Arc::new(crate::frontend::images::ProcessedImages {
            pixel_values: vec![0.0; 4], // truncated; expected 16 * 12
            geometry: vec![make_img(4, 16)],
            position_ids: vec![[0, 0]; 16],
            interpolation_indices: Vec::new(),
            interpolation_weights: Vec::new(),
            cu_seqlens: vec![0, 16],
        });
        let err = runtime
            .submit_with_images(
                EncodeRequest {
                    items: vec![EncodeItem {
                        tokens: vec![1, 10, 2],
                        shared_prefix_len: 0,
                    }],
                    output: EncodeOutputSelection::Embedding,
                    core_parameters: Default::default(),
                },
                vec![vec![malformed_pixels]],
            )
            .unwrap_err();
        assert!(matches!(err, Error::Admission(AdmissionError::Image(_))), "{err}");
        assert!(runtime.healthy());

        // Empty ProcessedImages geometry and zero-token geometry are rejected cleanly.
        let empty_imgs = Arc::new(crate::frontend::images::ProcessedImages {
            pixel_values: Vec::new(),
            geometry: Vec::new(),
            position_ids: Vec::new(),
            interpolation_indices: Vec::new(),
            interpolation_weights: Vec::new(),
            cu_seqlens: vec![0],
        });
        let err = runtime
            .submit_with_images(
                EncodeRequest {
                    items: vec![EncodeItem {
                        tokens: vec![1, 2],
                        shared_prefix_len: 0,
                    }],
                    output: EncodeOutputSelection::Embedding,
                    core_parameters: Default::default(),
                },
                vec![vec![empty_imgs]],
            )
            .unwrap_err();
        assert!(matches!(err, Error::Admission(AdmissionError::Image(_))), "{err}");
        assert!(runtime.healthy());

        let single_img = Arc::new(crate::frontend::images::ProcessedImages {
            pixel_values: vec![0.25; 16 * 12],
            geometry: vec![make_img(4, 16)],
            position_ids: vec![[0, 0]; 16],
            interpolation_indices: Vec::new(),
            interpolation_weights: Vec::new(),
            cu_seqlens: vec![0, 16],
        });
        // Two items sharing the same Arc<ProcessedImages> (e.g. rerank query image across docs)
        // deduplicate into 1 shared feature_slot: 1 Vision + 1 Encode launch even with feature_slots == 1.
        let res = runtime
            .submit_with_images(
                EncodeRequest {
                    items: vec![
                        EncodeItem {
                            tokens: vec![5, 10],
                            shared_prefix_len: 0,
                        },
                        EncodeItem {
                            tokens: vec![7, 10],
                            shared_prefix_len: 0,
                        },
                    ],
                    output: EncodeOutputSelection::Embedding,
                    core_parameters: Default::default(),
                },
                vec![vec![single_img.clone()], vec![single_img.clone()]],
            )
            .unwrap()
            .wait()
            .await
            .unwrap();
        assert_eq!(res.values.len(), 8);
        assert_eq!(res.values[0], 15.0); // 5 + 10
        assert_eq!(res.values[4], 17.0); // 7 + 10
        assert!(runtime.healthy());
        {
            let mut recorded = launches.lock().unwrap();
            let vision_launches = recorded.iter().filter(|l| l.graph_index == 1).count();
            let encode_launches = recorded.iter().filter(|l| l.graph_index == 0).count();
            assert_eq!(vision_launches, 1);
            assert_eq!(encode_launches, 1);
            recorded.clear();
        }

        // Two items with DISTINCT Arc<ProcessedImages> must respect feature_slots == 1
        // and execute as 2 Vision + 2 Encode steps.
        let other_img = Arc::new(crate::frontend::images::ProcessedImages {
            pixel_values: vec![0.5; 16 * 12],
            geometry: vec![make_img(4, 16)],
            position_ids: vec![[0, 0]; 16],
            interpolation_indices: Vec::new(),
            interpolation_weights: Vec::new(),
            cu_seqlens: vec![0, 16],
        });
        let res = runtime
            .submit_with_images(
                EncodeRequest {
                    items: vec![
                        EncodeItem {
                            tokens: vec![5, 10],
                            shared_prefix_len: 0,
                        },
                        EncodeItem {
                            tokens: vec![7, 10],
                            shared_prefix_len: 0,
                        },
                    ],
                    output: EncodeOutputSelection::Embedding,
                    core_parameters: Default::default(),
                },
                vec![vec![single_img], vec![other_img]],
            )
            .unwrap()
            .wait()
            .await
            .unwrap();
        assert_eq!(res.values.len(), 8);
        assert!(runtime.healthy());
        let recorded = launches.lock().unwrap();
        let vision_launches = recorded.iter().filter(|l| l.graph_index == 1).count();
        let encode_launches = recorded.iter().filter(|l| l.graph_index == 0).count();
        assert_eq!(vision_launches, 2);
        assert_eq!(encode_launches, 2);
        assert!(runtime.close().drained);
    }
}
