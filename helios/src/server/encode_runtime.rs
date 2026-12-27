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

/// Manifest-derived catalog of stateless `ENCODE` buckets (no hardcoded shape lists).
#[derive(Clone, Debug)]
pub struct EncodeCatalog {
    buckets: Vec<EncodeBucket>,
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
        let mut embedding_dim: Option<usize> = None;
        let mut score_dim: Option<usize> = None;
        let mut any_binds_shared_prefix = false;

        for (graph_index, descriptor) in manifest.graphs.iter().enumerate() {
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

    /// Select the smallest prepared bucket covering `(item_count, total_tokens, max_item_len)`.
    pub fn select_bucket(
        &self,
        item_count: usize,
        total_tokens: usize,
        max_item_len: usize,
    ) -> Option<&EncodeBucket> {
        if item_count == 0 || total_tokens == 0 || max_item_len == 0 {
            return None;
        }
        self.buckets.iter().find(|bucket| {
            bucket.effective_batch_capacity >= item_count
                && bucket.packed_token_capacity >= total_tokens
                && bucket.token_capacity >= max_item_len
        })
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

/// Validated, pre-allocated host input packer for stateless `ENCODE` graphs.
pub(crate) struct EncodeInputs {
    graphs: Vec<Option<BoundEncodeGraph>>,
    request_capacity: usize,
    staging: UploadBatch,
    integers: Vec<i64>,
    core_parameters: Vec<f32>,
}

impl EncodeInputs {
    pub(crate) fn new(config: &ModelConfig, manifest: &ExecutionManifest) -> Result<Self> {
        config.contract.validate(manifest)?;
        let request_capacity = manifest.request_capacity();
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
                            RequestSlot | RequestGeneration | QueryLength => row_or_single_scalar,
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
            request_capacity,
            staging: UploadBatch::default(),
            integers: Vec::with_capacity(max_elements),
            core_parameters: Vec::with_capacity(core_param_cap),
        })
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
                    let scalar = match binding.source {
                        ValueSource::Constant => 0i64,
                        ValueSource::LiveRows => lanes.len() as i64,
                        ValueSource::SharedPrefixLength => shared_prefix_len as i64,
                        ValueSource::RequestSlot => 0i64,
                        ValueSource::RequestGeneration => lanes[0].generation as i64,
                        ValueSource::QueryLength => lanes[0].tokens.len() as i64,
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
                            let val = match binding.source {
                                ValueSource::Constant => 0i64,
                                ValueSource::RequestSlot => row as i64,
                                ValueSource::RequestGeneration => lane.generation as i64,
                                ValueSource::QueryLength => lane.tokens.len() as i64,
                                other => {
                                    return Err(format!(
                                        "unsupported row encode value source {other:?}"
                                    )
                                    .into());
                                }
                            };
                            let adjusted = val
                                .checked_add(binding.value_offset)
                                .ok_or("encode input value overflow")?;
                            self.integers.push(adjusted);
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

    pub(crate) fn uploads(&self) -> Vec<Upload<'_>> {
        self.staging.uploads()
    }
}

pub(crate) struct PackedEncodeLane<'a> {
    pub(crate) generation: u64,
    pub(crate) tokens: &'a [u32],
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

const SLEEP_PHASE_MASK: u64 = 0b11;
const SLEEP_PHASE_AWAKE: u64 = 0;
const SLEEP_PHASE_TRANSITIONING: u64 = 1;
const SLEEP_PHASE_SLEEPING: u64 = 2;

fn set_sleep_phase(word: &AtomicU64, target: u64) {
    let masked = target & SLEEP_PHASE_MASK;
    let mut prev = word.load(Ordering::Acquire);
    loop {
        let next_gen = (prev >> 2).wrapping_add(1);
        let next = (next_gen << 2) | masked;
        match word.compare_exchange_weak(prev, next, Ordering::AcqRel, Ordering::Acquire) {
            Ok(_) => return,
            Err(actual) => prev = actual,
        }
    }
}

fn require_sleep_controller(
    slot: &OnceLock<Arc<dyn SleepController>>,
) -> Result<Arc<dyn SleepController>> {
    slot.get().cloned().ok_or_else(|| {
        Error::admission(
            AdmissionError::Feature,
            "VMM GPU sleep is not configured for this runtime",
        )
    })
}

fn check_transfer_health_with_phase(
    phase_word: &AtomicU64,
    mut check_strict: impl FnMut() -> bool,
    mut check_fatal_only: impl FnMut() -> bool,
) -> bool {
    loop {
        let before = phase_word.load(Ordering::Acquire);
        if (before & SLEEP_PHASE_MASK) != SLEEP_PHASE_AWAKE {
            return check_fatal_only();
        }
        if check_strict() {
            return true;
        }
        let after = phase_word.load(Ordering::Acquire);
        if after == before {
            return false;
        }
    }
}

struct IncomingEncode {
    request: EncodeRequest,
    response: oneshot::Sender<Result<EncodeResponse>>,
    cancelled: Arc<AtomicBool>,
}

impl IncomingEncode {
    fn is_cancelled(&self) -> bool {
        self.cancelled.load(Ordering::Acquire) || self.response.is_closed()
    }
}

struct EncodeAdmissionGate {
    accepting: bool,
    sender: mpsc::SyncSender<IncomingEncode>,
}

struct PhaseTransitionGuard<'a> {
    phase: &'a AtomicU64,
    rollback_to: u64,
}

impl<'a> PhaseTransitionGuard<'a> {
    fn enter(phase: &'a AtomicU64, rollback_to: u64) -> Self {
        set_sleep_phase(phase, SLEEP_PHASE_TRANSITIONING);
        Self { phase, rollback_to }
    }

    fn commit(self, target: u64) {
        set_sleep_phase(self.phase, target);
    }

    fn rollback(self) {
        set_sleep_phase(self.phase, self.rollback_to);
    }
}

struct AdmissionPauseGuard {
    gate: Arc<Mutex<EncodeAdmissionGate>>,
}

impl AdmissionPauseGuard {
    fn pause(gate: Arc<Mutex<EncodeAdmissionGate>>) -> Self {
        gate.lock().unwrap_or_else(|e| e.into_inner()).accepting = false;
        Self { gate }
    }

    fn reopen(self) {
        self.gate.lock().unwrap_or_else(|e| e.into_inner()).accepting = true;
    }
}

enum EncodeAdminCommand {
    Sleep {
        level: SleepLevel,
        timeout: Duration,
        reply: mpsc::SyncSender<Result<super::runtime::SleepReport>>,
    },
    Wake(mpsc::SyncSender<Result<super::runtime::WakeReport>>),
}

struct ActiveEncodeRequest {
    output: EncodeOutputSelection,
    dim: usize,
    core_parameters: CoreParameters,
    values: Vec<f32>,
    remaining: usize,
    response: Option<oneshot::Sender<Result<EncodeResponse>>>,
    cancelled: Arc<AtomicBool>,
    terminal_recorded: bool,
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
}

struct DispatchedLane {
    request_id: u64,
    item_index: usize,
    generation: u64,
}

struct InFlightEncode {
    fence: Fence,
    graph_index: usize,
    lanes: Vec<DispatchedLane>,
}

fn core_parameters_bit_equal(a: &CoreParameters, b: &CoreParameters) -> bool {
    a.len() == b.len()
        && a.iter()
            .all(|(k, v)| b.get(k).is_some_and(|other| v.to_bits() == other.to_bits()))
}

struct EncodeWorker {
    catalog: EncodeCatalog,
    inputs: EncodeInputs,
    receiver: mpsc::Receiver<IncomingEncode>,
    admission_gate: Arc<Mutex<EncodeAdmissionGate>>,
    admin_rx: mpsc::Receiver<EncodeAdminCommand>,
    stop: Arc<AtomicBool>,
    metrics: Arc<super::metrics::Metrics>,
    sleep_controller: Arc<OnceLock<Arc<dyn SleepController>>>,
    sleep_state: Arc<Mutex<SleepStatus>>,
    sleep_phase: Arc<AtomicU64>,
    next_request_id: u64,
    next_generation: u64,
    active_requests: BTreeMap<u64, ActiveEncodeRequest>,
    pending_items: VecDeque<PendingEncodeItem>,
    in_flight: Option<InFlightEncode>,
}

impl EncodeWorker {
    #[allow(clippy::too_many_arguments)]
    fn new(
        catalog: EncodeCatalog,
        inputs: EncodeInputs,
        receiver: mpsc::Receiver<IncomingEncode>,
        admission_gate: Arc<Mutex<EncodeAdmissionGate>>,
        admin_rx: mpsc::Receiver<EncodeAdminCommand>,
        stop: Arc<AtomicBool>,
        metrics: Arc<super::metrics::Metrics>,
        sleep_controller: Arc<OnceLock<Arc<dyn SleepController>>>,
        sleep_state: Arc<Mutex<SleepStatus>>,
        sleep_phase: Arc<AtomicU64>,
    ) -> Self {
        Self {
            catalog,
            inputs,
            receiver,
            admission_gate,
            admin_rx,
            stop,
            metrics,
            sleep_controller,
            sleep_state,
            sleep_phase,
            next_request_id: 1,
            next_generation: 1,
            active_requests: BTreeMap::new(),
            pending_items: VecDeque::new(),
            in_flight: None,
        }
    }

    fn sleeping_level(&self) -> Option<SleepLevel> {
        let status = *self.sleep_state.lock().unwrap_or_else(|e| e.into_inner());
        if !status.is_sleeping {
            return None;
        }
        status
            .level
            .and_then(|level| SleepLevel::from_u8(level).ok())
    }

    fn set_sleep_status(&self, status: SleepStatus) {
        *self.sleep_state.lock().unwrap_or_else(|e| e.into_inner()) = status;
    }

    fn update_metrics(&self) {
        let active = self.in_flight.as_ref().map_or(0, |f| f.lanes.len());
        let free = self.catalog.max_batch().saturating_sub(active);
        self.metrics.diffusion_scheduler(active, free, 0);
        self.metrics
            .pending
            .store(self.pending_items.len() as u64, Ordering::Relaxed);
    }

    fn check_async_transfers(&self) -> Result<()> {
        for health in &self.metrics.async_transfer_health {
            health.check()?;
        }
        #[cfg(feature = "runtime-core")]
        if let Some(channels) = self.metrics.async_transfers.get() {
            for channel in channels {
                crate::async_transfer::validate_channel_health(
                    channel.name(),
                    channel.rank(),
                    channel.state(),
                    channel.fatal_error(),
                )?;
            }
        }
        Ok(())
    }

    fn enqueue_incoming(&mut self, incoming: IncomingEncode) {
        if incoming.is_cancelled() {
            self.metrics.cancelled.fetch_add(1, Ordering::Relaxed);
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
            self.metrics.failed.fetch_add(1, Ordering::Relaxed);
            return;
        };
        let item_count = incoming.request.items.len();
        let request_id = self.next_request_id;
        self.next_request_id = self.next_request_id.wrapping_add(1).max(1);
        self.metrics.admitted.fetch_add(1, Ordering::Relaxed);
        self.active_requests.insert(
            request_id,
            ActiveEncodeRequest {
                output: incoming.request.output,
                dim,
                core_parameters: incoming.request.core_parameters,
                values: vec![0.0f32; item_count * dim],
                remaining: item_count,
                response: Some(incoming.response),
                cancelled: incoming.cancelled,
                terminal_recorded: false,
            },
        );
        for (item_index, item) in incoming.request.items.into_iter().enumerate() {
            self.pending_items.push_back(PendingEncodeItem {
                request_id,
                item_index,
                tokens: item.tokens,
                shared_prefix_len: item.shared_prefix_len,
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
        while let Some(front) = self.pending_items.front() {
            let cancelled = self
                .active_requests
                .get(&front.request_id)
                .is_none_or(ActiveEncodeRequest::is_cancelled);
            if !cancelled {
                break;
            }
            let item = self.pending_items.pop_front().unwrap();
            self.discard_cancelled_item(item.request_id);
            changed = true;
        }
        changed
    }

    fn discard_cancelled_item(&mut self, request_id: u64) {
        let remove = if let Some(req) = self.active_requests.get_mut(&request_id) {
            if !req.terminal_recorded {
                req.terminal_recorded = true;
                req.response.take();
                self.metrics.cancelled.fetch_add(1, Ordering::Relaxed);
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
        self.metrics
            .replay_completed(super::observation::monotonic_ns(), completion.timing, 0);
        if completion.fence != in_flight.fence || completion.graph_index != in_flight.graph_index {
            return Err(Error::execution(
                ExecutionError::Completion,
                "encode completion fence or graph_index mismatch",
            ));
        }
        let bucket = self
            .catalog
            .buckets()
            .iter()
            .find(|b| b.graph_index == in_flight.graph_index)
            .ok_or("encode completion references an unknown bucket")?
            .clone();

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

        for (slot, lane) in in_flight.lanes.iter().enumerate() {
            let Some(req) = self.active_requests.get_mut(&lane.request_id) else {
                continue;
            };
            if req.is_cancelled() {
                self.discard_cancelled_item(lane.request_id);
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
            let dst = &mut req.values[lane.item_index * dim..(lane.item_index + 1) * dim];
            for (dst_val, chunk) in dst.iter_mut().zip(row_slice.chunks_exact(4)) {
                let value = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                if !value.is_finite() {
                    return Err(Error::execution(
                        ExecutionError::Completion,
                        "encode graph emitted a non-finite float32 output",
                    ));
                }
                *dst_val = value;
            }
            req.remaining = req.remaining.saturating_sub(1);
            if req.remaining == 0 {
                let finished = self.active_requests.remove(&lane.request_id).unwrap();
                if let Some(tx) = finished.response {
                    let _ = tx.send(Ok(EncodeResponse {
                        values: finished.values,
                        dim: finished.dim,
                    }));
                }
                self.metrics.completed.fetch_add(1, Ordering::Relaxed);
            }
        }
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
        let first_params = match self.active_requests.get(&first.request_id) {
            Some(req) => req.core_parameters.clone(),
            None => return Ok(true),
        };
        let mut batch_items = vec![first];
        let mut total_tokens = batch_items[0].tokens.len();
        let mut max_item_len = total_tokens;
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
            if !core_parameters_bit_equal(&first_params, &next_req.core_parameters) {
                break;
            }
            // Keep multi-item shared-prefix batches intact when graphs bind SHARED_PREFIX_LENGTH.
            if self.catalog.any_binds_shared_prefix()
                && let Some((req_id, _)) = shared_prefix_request
                && next.request_id != req_id
                && batch_items.len() >= 2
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
                .select_bucket(next_count, next_total, next_max)
                .is_none()
            {
                break;
            }
            let item = self.pending_items.pop_front().unwrap();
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

        let bucket = self
            .catalog
            .select_bucket(batch_items.len(), total_tokens, max_item_len)
            .ok_or("encode item exceeds all prepared bucket capacities")?
            .clone();
        if !executor.can_submit_step(bucket.graph_index, true, true) {
            // Put items back in original order if executor cannot accept yet.
            for item in batch_items.into_iter().rev() {
                self.pending_items.push_front(item);
            }
            return Ok(false);
        }
        let shared_prefix_len = shared_prefix_request
            .map(|(_, len)| len.min(batch_items.iter().map(|i| i.tokens.len()).min().unwrap_or(0)))
            .unwrap_or(0);

        let mut dispatched = Vec::with_capacity(batch_items.len());
        let mut packed_lanes = Vec::with_capacity(batch_items.len());
        for item in &batch_items {
            let generation = self.next_generation;
            self.next_generation = self.next_generation.wrapping_add(1).max(1);
            dispatched.push(DispatchedLane {
                request_id: item.request_id,
                item_index: item.item_index,
                generation,
            });
            packed_lanes.push(PackedEncodeLane {
                generation,
                tokens: &item.tokens,
            });
        }

        self.inputs.pack(
            bucket.graph_index,
            &packed_lanes,
            shared_prefix_len,
            &first_params,
        )?;
        let fence = executor.next_fence()?;
        let uploads = self.inputs.uploads();
        let submitted = executor.submit_step(bucket.graph_index, &uploads, true, true)?;
        if submitted != Some(fence) {
            return Err("executor refused a reserved encode submission".into());
        }
        self.metrics.launched(GraphKind::Encode);
        self.in_flight = Some(InFlightEncode {
            fence,
            graph_index: bucket.graph_index,
            lanes: dispatched,
        });
        Ok(true)
    }

    fn drain_for_sleep<E: EncodeExecutor>(
        &mut self,
        executor: &mut E,
        deadline: Instant,
    ) -> Result<bool> {
        loop {
            let _ = self.drain_incoming();
            self.reap_cancelled_pending();
            let progressed = self.poll_completion(executor)?;
            if self.in_flight.is_none()
                && self.pending_items.is_empty()
                && self.active_requests.is_empty()
                && executor.outstanding() == 0
            {
                self.update_metrics();
                return Ok(true);
            }
            let dispatched = self.dispatch_next(executor)?;
            self.update_metrics();
            if Instant::now() >= deadline {
                return Ok(false);
            }
            if !progressed && !dispatched {
                thread::sleep(Duration::from_micros(50));
            }
        }
    }

    fn commit_sleep_outcome(
        &self,
        level: SleepLevel,
        local: SleepOutcome,
        peer: Option<SleepOutcome>,
        transition: PhaseTransitionGuard<'_>,
    ) -> super::runtime::SleepReport {
        let reclaimed_bytes = local
            .reclaimed_bytes
            .saturating_add(peer.map_or(0, |p| p.reclaimed_bytes));
        let kept_mapped_bytes = local
            .kept_mapped_bytes
            .saturating_add(peer.map_or(0, |p| p.kept_mapped_bytes));
        let host_backup_bytes = local
            .host_backup_bytes
            .saturating_add(peer.map_or(0, |p| p.host_backup_bytes));
        self.set_sleep_status(SleepStatus {
            is_sleeping: true,
            level: Some(level.as_u8()),
            reclaimed_bytes,
            kept_mapped_bytes,
            host_backup_bytes,
        });
        transition.commit(SLEEP_PHASE_SLEEPING);
        super::runtime::SleepReport {
            level: level.as_u8(),
            reclaimed_bytes,
            kept_mapped_bytes,
            host_backup_bytes,
            evicted_checkpoints: 0,
            evicted_pages: 0,
        }
    }

    fn handle_sleep<E: EncodeExecutor>(
        &mut self,
        executor: &mut E,
        level: SleepLevel,
        timeout: Duration,
    ) -> Result<super::runtime::SleepReport> {
        let controller = require_sleep_controller(&self.sleep_controller)?;
        if let Some(current_level) = self.sleeping_level() {
            if current_level == level {
                let status = *self.sleep_state.lock().unwrap_or_else(|e| e.into_inner());
                return Ok(super::runtime::SleepReport {
                    level: level.as_u8(),
                    reclaimed_bytes: status.reclaimed_bytes,
                    kept_mapped_bytes: status.kept_mapped_bytes,
                    host_backup_bytes: status.host_backup_bytes,
                    evicted_checkpoints: 0,
                    evicted_pages: 0,
                });
            }
            if current_level == SleepLevel::Level2 && level == SleepLevel::Level1 {
                return Err(Error::admission(
                    AdmissionError::Invalid,
                    "server is already sleeping at level 2; wake before sleeping at level 1",
                ));
            }
            if controller.defers_wake_tuning() != executor.coordinates_wake_tuning() {
                return Err(Error::admission(
                    AdmissionError::Invalid,
                    "VMM sleep controller wake-tuning mode disagrees with executor multi-host coordination",
                ));
            }
            controller.validate(level)?;
            executor.validate_peers_sleep(level)?;
            let transition =
                PhaseTransitionGuard::enter(self.sleep_phase.as_ref(), SLEEP_PHASE_SLEEPING);
            let local = match controller.sleep(level) {
                Ok(local) => local,
                Err(err) => {
                    if matches!(err, Error::Admission(_)) {
                        transition.rollback();
                    }
                    return Err(err);
                }
            };
            let peer = match executor.downgrade_peers(timeout) {
                Ok(peer) => peer,
                Err(err) => {
                    return Err(Error::execution(
                        ExecutionError::Worker,
                        format!(
                            "multi-rank level-1 -> level-2 downgrade failed on peers after rank 0 committed: {err}"
                        ),
                    ));
                }
            };
            return Ok(self.commit_sleep_outcome(level, local, peer, transition));
        }

        if controller.defers_wake_tuning() != executor.coordinates_wake_tuning() {
            return Err(Error::admission(
                AdmissionError::Invalid,
                "VMM sleep controller wake-tuning mode disagrees with executor multi-host coordination",
            ));
        }
        controller.validate(level)?;
        let admission_pause = AdmissionPauseGuard::pause(self.admission_gate.clone());
        let deadline = Instant::now() + timeout;
        let drain_result = (|| -> Result<()> {
            if !self.drain_for_sleep(executor, deadline)? {
                return Err(Error::admission(
                    AdmissionError::Conflict,
                    "timed out waiting for in-flight encode requests to drain before sleep",
                ));
            }
            executor.validate_peers_sleep(level)?;
            executor.synchronize_idle()?;
            Ok(())
        })();
        if let Err(err) = drain_result {
            if matches!(err, Error::Admission(_)) {
                admission_pause.reopen();
            }
            return Err(err);
        }

        let transition = PhaseTransitionGuard::enter(self.sleep_phase.as_ref(), SLEEP_PHASE_AWAKE);
        let peer = match executor.sleep_peers(level, timeout) {
            Ok(peer) => peer,
            Err(err) => {
                if matches!(err, Error::Admission(_)) {
                    transition.rollback();
                    admission_pause.reopen();
                }
                return Err(err);
            }
        };
        let local = match controller.sleep(level) {
            Ok(local) => local,
            Err(err) => {
                if matches!(err, Error::Admission(_)) {
                    if peer.is_some() {
                        if executor.has_async_transfers() {
                            return Err(Error::execution(
                                ExecutionError::Worker,
                                format!(
                                    "sleep failed on rank 0 after peers slept on an Execution.async_transfers core: {err}"
                                ),
                            ));
                        }
                        if let Err(wake_err) = executor.wake_peers(level, Duration::from_secs(600))
                        {
                            return Err(Error::execution(
                                ExecutionError::Worker,
                                format!(
                                    "sleep rollback failed to wake already-sleeping peers after rank 0 rejected ({err}): {wake_err}"
                                ),
                            ));
                        }
                    }
                    transition.rollback();
                    admission_pause.reopen();
                }
                return Err(err);
            }
        };
        Ok(self.commit_sleep_outcome(level, local, peer, transition))
    }

    fn handle_wake<E: EncodeExecutor>(
        &mut self,
        executor: &mut E,
    ) -> Result<super::runtime::WakeReport> {
        let controller = require_sleep_controller(&self.sleep_controller)?;
        let Some(current_level) = self.sleeping_level() else {
            return Ok(super::runtime::WakeReport { restored_bytes: 0 });
        };
        super::runtime::check_async_transfers_fatal_only(&self.metrics)?;
        if controller.defers_wake_tuning() != executor.coordinates_wake_tuning() {
            return Err(Error::execution(
                ExecutionError::State,
                "VMM sleep controller wake-tuning mode disagrees with executor multi-host coordination",
            ));
        }
        let wake_timeout = Duration::from_secs(600);
        let wake_started = Instant::now();
        let transition =
            PhaseTransitionGuard::enter(self.sleep_phase.as_ref(), SLEEP_PHASE_SLEEPING);
        let peer = match executor.wake_peers(current_level, wake_timeout) {
            Ok(peer) => peer,
            Err(err) => {
                if matches!(err, Error::Admission(_)) {
                    transition.rollback();
                }
                return Err(err);
            }
        };
        let local = match controller.wake() {
            Ok(local) => local,
            Err(err) => {
                if matches!(err, Error::Admission(_)) {
                    if peer.is_some()
                        && let Err(resleep_err) = executor.sleep_peers(current_level, wake_timeout)
                    {
                        return Err(Error::execution(
                            ExecutionError::Worker,
                            format!(
                                "wake rollback failed to re-sleep already-awake peers after rank 0 rejected ({err}): {resleep_err}"
                            ),
                        ));
                    }
                    transition.rollback();
                }
                return Err(err);
            }
        };
        let remaining_wake = wake_timeout.saturating_sub(wake_started.elapsed());
        executor.replay_wake_tuning(remaining_wake)?;
        let restored_bytes = local
            .restored_bytes
            .saturating_add(peer.map_or(0, |p| p.restored_bytes));
        self.set_sleep_status(SleepStatus::default());
        transition.commit(SLEEP_PHASE_AWAKE);
        self.admission_gate
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .accepting = true;
        Ok(super::runtime::WakeReport { restored_bytes })
    }

    fn run<E: EncodeExecutor>(&mut self, executor: &mut E) -> Result<()> {
        let mut disconnected = false;
        while !self.stop.load(Ordering::Acquire) {
            if let Ok(command) = self.admin_rx.try_recv() {
                match command {
                    EncodeAdminCommand::Sleep {
                        level,
                        timeout,
                        reply,
                    } => {
                        let result = self.handle_sleep(executor, level, timeout);
                        let fatal = result
                            .as_ref()
                            .err()
                            .is_some_and(|e| !matches!(e, Error::Admission(_)));
                        let err_clone = result.as_ref().err().cloned();
                        let _ = reply.send(result);
                        if fatal && let Some(error) = err_clone {
                            return Err(error);
                        }
                    }
                    EncodeAdminCommand::Wake(reply) => {
                        let result = self.handle_wake(executor);
                        let fatal = result
                            .as_ref()
                            .err()
                            .is_some_and(|e| !matches!(e, Error::Admission(_)));
                        let err_clone = result.as_ref().err().cloned();
                        let _ = reply.send(result);
                        if fatal && let Some(error) = err_clone {
                            return Err(error);
                        }
                    }
                }
                continue;
            }
            if self.sleeping_level().is_some() {
                thread::sleep(Duration::from_millis(5));
                continue;
            }
            if executor.has_async_transfers() {
                self.check_async_transfers()?;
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
            if !received && !reaped && !completed && !dispatched {
                if self.in_flight.is_none() && self.pending_items.is_empty() {
                    if executor.park() {
                        match self.receiver.recv_timeout(Duration::from_millis(5)) {
                            Ok(incoming) => self.enqueue_incoming(incoming),
                            Err(mpsc::RecvTimeoutError::Timeout) => {}
                            Err(mpsc::RecvTimeoutError::Disconnected) => {
                                disconnected = true;
                            }
                        }
                    } else {
                        thread::sleep(Duration::from_micros(200));
                    }
                } else {
                    thread::sleep(Duration::from_micros(25));
                }
            }
        }

        // Drain any in-flight launch before shutdown so GPU buffers are never unmapped in use.
        while self.in_flight.is_some() || executor.outstanding() > 0 {
            if !self.poll_completion(executor)? {
                thread::sleep(Duration::from_micros(50));
            }
        }
        Ok(())
    }

    fn fail_all(&mut self, error: &Error) {
        while let Ok(incoming) = self.receiver.try_recv() {
            if !incoming.is_cancelled() {
                let _ = incoming.response.send(Err(error.clone()));
                self.metrics.failed.fetch_add(1, Ordering::Relaxed);
            }
        }
        self.pending_items.clear();
        self.in_flight = None;
        for (_, req) in std::mem::take(&mut self.active_requests) {
            if !req.terminal_recorded {
                if let Some(tx) = req.response {
                    let _ = tx.send(Err(error.clone()));
                }
                self.metrics.failed.fetch_add(1, Ordering::Relaxed);
            }
        }
    }
}

fn collect_async_transfer_health(
    manifest: &ExecutionManifest,
    peers: Option<&RankPeers>,
) -> Vec<crate::execution::AsyncTransferHealth> {
    let mut checks = Vec::new();
    if let Some(health) = &manifest.async_transfers {
        checks.push(health.clone());
    }
    if let Some(RankPeers::Threads(peer_manifests)) = peers {
        for peer in peer_manifests {
            if let Some(health) = &peer.async_transfers {
                checks.push(health.clone());
            }
        }
    }
    checks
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
        config: ModelConfig,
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
                worker_health.store(true, Ordering::Release);
                let _ = ready_tx.send(Ok(()));

                let mut worker = EncodeWorker::new(
                    worker_catalog,
                    inputs,
                    receiver,
                    worker_admission_gate,
                    admin_rx,
                    worker_stop,
                    worker_metrics,
                    worker_sleep_controller,
                    worker_sleep_state,
                    worker_sleep_phase,
                );
                let run_result = worker.run(&mut executor);
                worker_health.store(false, Ordering::Release);
                if let Err(ref error) = run_result {
                    worker.fail_all(error);
                } else {
                    worker.fail_all(&Error::admission(
                        AdmissionError::Unavailable,
                        "encode runtime is shutting down",
                    ));
                }
                let mut shutdown = executor.close();
                if let Err(error) = run_result
                    && shutdown.error.is_none()
                {
                    shutdown.error = Some(error);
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
        if !self.healthy.load(Ordering::Acquire) {
            return false;
        }
        check_transfer_health_with_phase(
            &self.sleep_phase,
            || {
                let rank_ok = self
                    .metrics
                    .async_transfer_health
                    .iter()
                    .all(|health| health.check().is_ok());
                #[cfg(feature = "runtime-core")]
                let runtime_ok = self.metrics.async_transfers.get().is_none_or(|channels| {
                    channels.iter().all(|channel| {
                        crate::async_transfer::validate_channel_health(
                            channel.name(),
                            channel.rank(),
                            channel.state(),
                            channel.fatal_error(),
                        )
                        .is_ok()
                    })
                });
                #[cfg(not(feature = "runtime-core"))]
                let runtime_ok = true;
                rank_ok && runtime_ok
            },
            || super::runtime::check_async_transfers_fatal_only(&self.metrics).is_ok(),
        )
    }

    pub fn submit(&self, request: EncodeRequest) -> Result<EncodeTicket> {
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
        if match request.output {
            EncodeOutputSelection::Embedding => self.catalog.embedding_dim().is_none(),
            EncodeOutputSelection::Score => self.catalog.score_dim().is_none(),
        } {
            return Err(Error::admission(
                AdmissionError::Feature,
                "requested encode output is not provided by this model core",
            ));
        }
        let max_item_tokens = self.catalog.max_item_tokens();
        for item in &request.items {
            if item.tokens.is_empty() {
                return Err(Error::admission(
                    AdmissionError::Invalid,
                    "encode input tokenized to zero tokens",
                ));
            }
            if item.tokens.len() > max_item_tokens
                || self
                    .catalog
                    .select_bucket(1, item.tokens.len(), item.tokens.len())
                    .is_none()
            {
                return Err(Error::admission(
                    AdmissionError::Context,
                    format!(
                        "input token count {} exceeds prepared encode capacity of {}",
                        item.tokens.len(),
                        max_item_tokens
                    ),
                ));
            }
            if item.shared_prefix_len > item.tokens.len() {
                return Err(Error::admission(
                    AdmissionError::Invalid,
                    "shared prefix length exceeds input token length",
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
        if !self.healthy() {
            return Err(Error::admission(
                AdmissionError::Unavailable,
                "prepared encode runtime is unavailable",
            ));
        }
        let controller = require_sleep_controller(&self.sleep_controller)?;
        controller.validate(level)
    }

    pub fn validate_wake(&self) -> Result<()> {
        if !self.healthy() {
            return Err(Error::admission(
                AdmissionError::Unavailable,
                "prepared encode runtime is unavailable",
            ));
        }
        let _ = require_sleep_controller(&self.sleep_controller)?;
        Ok(())
    }

    pub fn sleep(
        &self,
        level: SleepLevel,
        timeout: Duration,
    ) -> Result<super::runtime::SleepReport> {
        let (reply_tx, reply_rx) = mpsc::sync_channel(1);
        self.admin_tx
            .send(EncodeAdminCommand::Sleep {
                level,
                timeout,
                reply: reply_tx,
            })
            .map_err(|_| {
                Error::admission(
                    AdmissionError::Unavailable,
                    "prepared encode runtime is unavailable",
                )
            })?;
        reply_rx.recv().map_err(|_| {
            Error::admission(
                AdmissionError::Unavailable,
                "prepared encode runtime exited during sleep",
            )
        })?
    }

    pub fn wake_up(&self) -> Result<super::runtime::WakeReport> {
        let (reply_tx, reply_rx) = mpsc::sync_channel(1);
        self.admin_tx
            .send(EncodeAdminCommand::Wake(reply_tx))
            .map_err(|_| {
                Error::admission(
                    AdmissionError::Unavailable,
                    "prepared encode runtime is unavailable",
                )
            })?;
        reply_rx.recv().map_err(|_| {
            Error::admission(
                AdmissionError::Unavailable,
                "prepared encode runtime exited during wake",
            )
        })?
    }

    pub fn request_stop(&self) {
        self.stop.store(true, Ordering::Release);
    }

    pub fn wait(&self, timeout: Duration) -> bool {
        let (lock, condvar) = &*self.finished;
        let guard = lock.lock().unwrap_or_else(|e| e.into_inner());
        if *guard {
            return true;
        }
        let (guard, _) = condvar
            .wait_timeout_while(guard, timeout, |done| !*done)
            .unwrap_or_else(|e| e.into_inner());
        *guard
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
            let fence = Fence(self.next_seq);
            self.next_seq += 1;
            let desc = &self.manifest.graphs[graph];
            let mut live_rows = 0usize;
            let mut shared_prefix_length = 0usize;
            let mut query_lengths = Vec::new();
            let mut token_ids = Vec::new();
            let mut generations = Vec::new();
            for upload in uploads {
                match upload.buffer {
                    "live_rows" => live_rows = read_i32s(upload.bytes)[0] as usize,
                    "shared_prefix_length" => {
                        shared_prefix_length = read_i32s(upload.bytes)[0] as usize
                    }
                    "query_lengths" => query_lengths = read_i32s(upload.bytes),
                    "token_ids" => token_ids = read_i32s(upload.bytes),
                    "row_generations" => generations = read_i64s(upload.bytes),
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

            let out_name = &desc.output_bindings[0].buffer_name;
            let mut out_bytes = Vec::with_capacity(desc.batch_capacity * self.output_dim * 4);
            let emit_nan = self.emit_nan.swap(false, Ordering::AcqRel);
            let mut cursor = 0usize;
            for row in 0..desc.batch_capacity {
                if row < live_rows {
                    let len = query_lengths[row] as usize;
                    let slice = &token_ids[cursor..cursor + len];
                    cursor += len;
                    let sum: i64 = slice.iter().map(|&t| i64::from(t)).sum();
                    for d in 0..self.output_dim {
                        let val = if emit_nan {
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

            self.pending.push_back(FrameCompletion {
                fence,
                graph_index: graph,
                timing: ExecutionTiming::default(),
                records: records.into(),
                logprobs: None,
                prompt_logprobs: None,
                proposal_confidence: None,
                speculative_survival: None,
                outputs: vec![BufferReadback {
                    buffer_name: out_name.clone(),
                    dtype: Dtype::Float32,
                    shape: vec![desc.batch_capacity, self.output_dim],
                    bytes: out_bytes,
                }],
                video_outputs: Vec::new(),
            });
            Ok(Some(fence))
        }

        fn poll(&mut self) -> Result<Option<FrameCompletion>> {
            Ok(self.pending.pop_front())
        }

        fn park(&self) -> bool {
            true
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

        fn sleep_peers(&mut self, _level: SleepLevel, _timeout: Duration) -> Result<Option<SleepOutcome>> {
            Ok(None)
        }

        fn downgrade_peers(&mut self, _timeout: Duration) -> Result<Option<SleepOutcome>> {
            Ok(None)
        }

        fn wake_peers(&mut self, _level: SleepLevel, _timeout: Duration) -> Result<Option<WakeOutcome>> {
            Ok(None)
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
}
