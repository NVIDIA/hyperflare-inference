/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Fixed-capacity graph execution over two pinned transport frames.

mod lazy_graphs;
mod manifest;
pub(crate) use manifest::valid_packed_prefill_geometry;
mod parallel;
mod rank_stream;
mod ranks;
mod readiness;
pub use readiness::{MAX_READINESS_INTERVALS, ReadinessIntervals};
pub mod rendezvous;
#[cfg(feature = "roce")]
pub mod roce;
pub mod roce_proxy;
pub mod roce_fabric;
mod sleep;
pub use sleep::{
    CacheResetReport, SleepController, SleepLevel, SleepOutcome, SleepStatus, WakeOutcome,
};
mod threaded;
mod watchdog;
pub use rank_stream::RankStream;
pub use ranks::RankPeers;
mod transport;
#[cfg(any(all(target_arch = "aarch64", target_os = "linux"), target_arch = "x86_64"))]
pub(crate) use transport::host_wait;
pub(crate) use transport::validate_speculative_survival;
mod worker;
pub use parallel::{TensorParallelExecutor, serve_rank, serve_rank_with_sleep};
pub(crate) use ranks::RankExecutor;
pub use transport::{
    CompletionRecord, CompletionRecords, ExecutionTiming, FrameCompletion, GraphExecutor,
    PromptLogprobs, TokenLogprobs, TokenVector, Upload,
};
pub use worker::{ExecutionWorker, OwnedUpload};

#[cfg(test)]
mod tests;

pub use lazy_graphs::{
    COMPACT_LAZY_SPEC_CACHE_SLOTS, COMPACT_LAZY_SPEC_GRAPH_THRESHOLD,
    DEFAULT_LAZY_PREFILL_CACHE_SLOTS, DEFAULT_LAZY_PREFILL_SLOT_CAP_MIB,
    DEFAULT_LAZY_SPEC_CACHE_SLOTS, DEFAULT_LAZY_SPEC_SLOT_CAP_MIB, HOT_ONLY_MIN_SPEC_GRAPHS,
    LAZY_PREFILL_CACHE_SLOTS_ENV, LAZY_SPEC_CACHE_SLOTS_ENV, LazyGraphTemplate, LazySpecPolicy,
    MAX_LAZY_PREFILL_CACHE_SLOTS, MIN_LAZY_PREFILL_CACHE_SLOTS,
};
#[cfg_attr(not(feature = "runtime-core"), allow(unused_imports))]
pub(crate) use lazy_graphs::{
    LazyGraphCache, LazyGraphSpec, lazy_graph_reserve_bytes_with_cap, lazy_prefill_cache_slots,
    lazy_spec_cache_slots_for, lazy_spec_reserve_bytes_with_cap,
    select_deferred_graphs_with_variants, spec_evict_priority_for_batch,
};

pub use manifest::{
    ABI_VERSION, AsyncTransferHealth, BufferDescriptor, CollectiveHealth, Dtype, ExecutionManifest,
    GraphDescriptor, TuningGraphDescriptor, TunedBinding, GraphKind, PersistentWorkerControl,
    PersistentWorkerDescriptor, PersistentWorkerReader, PersistentWorkerSnapshot, PrefixAllocation,
    InputBinding, LOGPROB_FIELDS, LOGPROB_PAIR_FIELDS, DEFAULT_COMPLETION_TOKEN_CAPACITY,
    COMPLETION_METADATA_FIELDS, resolve_completion_token_capacity,
    MAX_TOP_LOGPROBS, MAX_LOGPROB_TOKEN_IDS, PROMPT_FIELDS, REQUEST_LANES, SamplingMode,
    WorkerState,
};
