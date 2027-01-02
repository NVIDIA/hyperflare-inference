/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Serving metrics and their Prometheus text exposition. Every histogram observed
//! in this process is a [`Histogram`] over a [`Buckets`] preset, which renders
//! `# HELP`, cumulative buckets, `_sum`, then `_count` (the store-owned
//! `flare_host_cache_retirement_seconds` histogram mirrors cumulative counts
//! from `flare_selene` directly in the same format).

use std::{
    fmt::Write,
    sync::atomic::{AtomicBool, AtomicU64, Ordering, fence},
};

pub(super) mod scheduler;

pub(super) fn input_metrics(
    stats: flare_selene::input::InputStats,
    preparation: crate::frontend::images::ImagePreparationCounts,
) -> Vec<(&'static str, &'static str, &'static str, u64)> {
    vec![
        ("input_decoded_images_total", "counter", "Images decoded from encoded request sources.", preparation.decoded_images),
        ("input_prepared_images_total", "counter", "Images resized and converted into vision input tensors.", preparation.prepared_images),
        ("input_decoded_videos_total", "counter", "Video MP4 clips probed and admitted for frame extraction.", preparation.decoded_videos),
        ("input_decoded_video_frames_total", "counter", "Video frames decoded from MP4 input clips.", preparation.decoded_video_frames),
        ("input_prepared_video_chunks_total", "counter", "Temporal video chunks resized and packed into vision input tensors.", preparation.prepared_video_chunks),
        ("input_decoded_source_bytes", "gauge", "Decoded source bytes retained for one-use image preparation.", preparation.decoded_source_bytes),
        ("input_decoded_source_capacity", "gauge", "Maximum decoded source bytes retained across requests.", preparation.decoded_source_capacity),
        ("input_cache_metadata_hits_total", "counter", "Coalesced source-description lookups served by host retention.", stats.metadata_hits),
        ("input_cache_metadata_misses_total", "counter", "Coalesced source-description lookups requiring decoding.", stats.metadata_misses),
        ("input_cache_payload_hits_total", "counter", "Coalesced prepared-input lookups served by host retention.", stats.payload_hits),
        ("input_cache_payload_misses_total", "counter", "Coalesced prepared-input lookups requiring preprocessing.", stats.payload_misses),
        ("input_cache_memory_hits_total", "counter", "Prepared-input records read from host memory.", stats.memory_hits),
        ("input_cache_disk_hits_total", "counter", "Prepared-input records read from disk.", stats.disk_hits),
        ("input_cache_failures_total", "counter", "Failed prepared-input reads or writes.", stats.failures),
        ("input_cache_stored_total", "counter", "Prepared-input records committed to disk.", stats.stored),
        ("input_cache_skipped_total", "counter", "Prepared-input jobs skipped because a resource bound was reached.", stats.skipped),
        ("input_cache_queued", "gauge", "Outstanding prepared-input retention jobs.", stats.queued as u64),
        ("input_cache_pending_writes", "gauge", "Prepared-input writes waiting for shared disk capacity.", stats.pending_writes as u64),
        ("input_cache_staging_bytes", "gauge", "Prepared-input bytes held by queued writes and disk-read leases.", stats.staging_bytes),
        ("input_cache_staging_limit", "gauge", "Prepared-input serialization and disk-read window capacity.", stats.staging_limit),
        ("input_cache_index_bytes", "gauge", "Host bytes charged to the prepared-input disk index.", stats.index_bytes),
        ("input_cache_memory_limit", "gauge", "Host memory capacity reserved for prepared-input retention.", stats.memory_limit),
        ("input_cache_memory_records", "gauge", "Prepared-input records retained in host memory.", stats.memory_records as u64),
        ("input_cache_memory_bytes", "gauge", "Host bytes charged to prepared-input retention and active leases.", stats.memory_bytes),
        ("input_cache_disk_records", "gauge", "Prepared-input records retained on disk.", stats.disk_records as u64),
        ("input_cache_disk_bytes", "gauge", "Prepared-input record bytes retained on disk.", stats.disk_bytes),
    ]
}

use serde::{Deserialize, Serialize};
use flare_selene::StoreStats;

use crate::{
    execution::{CompletionRecord, GraphKind},
    scheduler::SchedulerStats,
};

/// A text generation has one terminal outcome, even when its reader and worker race.
#[derive(Clone, Copy)]
pub(super) enum FinishReason {
    Stop,
    Length,
    StopSequence,
    ToolCalls,
    ProtocolStop,
    Abort,
    Error,
}

impl FinishReason {
    const LABELS: [(Self, &'static str); 7] = [
        (Self::Stop, "stop"),
        (Self::Length, "length"),
        (Self::StopSequence, "stop_sequence"),
        (Self::ToolCalls, "tool_calls"),
        (Self::ProtocolStop, "protocol_stop"),
        (Self::Abort, "abort"),
        (Self::Error, "error"),
    ];
}

impl From<crate::output::Termination> for FinishReason {
    fn from(termination: crate::output::Termination) -> Self {
        use crate::output::Termination;
        match termination {
            Termination::Eos => Self::Stop,
            Termination::OutputLimit => Self::Length,
            Termination::UserStop => Self::StopSequence,
            Termination::ProtocolStop => Self::ProtocolStop,
            Termination::Cancelled => Self::Abort,
            Termination::ExecutionError => Self::Error,
        }
    }
}

/// RAII guard for a live queue-depth gauge (`flare_parked_requests`, with
/// `flare_swapped_requests` as its packed KV-page preemption subset), kept with
/// the continuation across failed admission attempts and decremented
/// automatically on readmission, cancellation, or drop.
pub(super) struct GaugeGuard<'a> {
    counter: &'a AtomicU64,
    delta: u64,
}

impl Drop for GaugeGuard<'_> {
    fn drop(&mut self) {
        self.counter.fetch_sub(self.delta, Ordering::Relaxed);
    }
}

#[derive(Default)]
struct RoundMetrics {
    rounds: AtomicU64,
    gpu_ns: AtomicU64,
    emitted: AtomicU64,
    offered: AtomicU64,
    accepted: AtomicU64,
}

/// Point-in-time serving counters and gauges for dashboards.
///
/// `GET /metrics?format=json` serializes this structure with its field names as
/// keys. Totals count from server start; `active`, `pending`, the page fields,
/// and the host record fields are instantaneous gauges. Fields absent from a
/// serialized snapshot deserialize as zero.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct Snapshot {
    /// Prompt tokens consumed by completed prefill work, excluding padding and prefix reuse.
    pub prefill_tokens: u64,
    /// Committed generated tokens, including EOS and tokens withheld by text stops.
    pub generated_tokens: u64,
    /// Draft positions run by the learned drafter; zero for models without one.
    pub draft_steps: u64,
    /// Completed speculative generation graphs, including terminal no-op rounds.
    pub verify_steps: u64,
    /// Draft positions allocated for progressing request rounds, including rejected drafts.
    pub verification_drafts: u64,
    /// Progressing decode or verification request rounds, including zero-draft rounds.
    pub verification_rounds: u64,
    /// Accepted draft tokens from progressing request rounds, excluding the bonus token.
    pub accepted_drafts: u64,
    /// Progressing request rounds that offered at least one draft.
    pub draft_rounds: u64,
    /// Physical model slots with a live request.
    pub active: u64,
    /// Requests waiting inside the model scheduler for their first admission, excluding its ingress channel.
    pub pending: u64,
    /// Served HTTP and Decisions requests whose generation and output validation completed successfully, plus direct `ModelRuntime::generate*` requests whose model generation completed successfully.
    pub completed: u64,
    /// Requests whose reasoning was closed by their hard token budget.
    pub reasoning_budget_cuts: u64,
    /// Requests failed by admission, execution, grammar, or output processing.
    pub failed: u64,
    /// Sum of maximum rank-local CUDA intervals of completed graphs, including readiness waits.
    pub replay_gpu_ns: u64,
    /// Sum of exposed embedding readiness delay measured by instrumented graphs.
    pub replay_readiness_wait_ns: u64,
    /// Sum of exposed asynchronous grammar delivery readiness delay measured on GPU.
    pub grammar_readiness_wait_ns: u64,
    /// Completed graphs with prepared readiness timing outputs.
    pub replay_readiness_samples: u64,
    /// Tokens covered by checkpoints returned from GPU prefix lookups.
    pub reused_tokens: u64,
    /// KV pages owned by immutable checkpoints.
    pub cached_pages: u64,
    /// KV pages owned by immutable checkpoints with at least one active pin.
    pub cached_pages_pinned: u64,
    /// KV pages owned by unpinned immutable checkpoints (descendants, unready fences, or pending GPU reads can still delay reclamation).
    pub cached_pages_idle: u64,
    /// Distinct KV pages currently held by active requests (private pages, active inbound restore destination pages, and deduplicated shared prefix pages; excludes `reserved_kv_pages`).
    pub request_kv_pages: u64,
    /// KV pages reserved for active requests' upcoming prefill, decode, and draft writes (not yet held by a request and not in `cached_pages`).
    pub reserved_kv_pages: u64,
    /// KV pages reusable after completed GPU fences.
    pub free_pages: u64,
    /// Pages in the per-rank KV pool.
    pub total_pages: u64,
    /// Logical history tokens per KV page.
    pub page_tokens: u64,
    /// Requests attached to a successfully restored host prefix.
    pub host_hits: u64,
    /// Successfully restored tokens beyond each request's admission GPU prefix.
    pub host_reused_tokens: u64,
    /// Checkpoint records resident in the host store's registered memory.
    pub host_memory_records: u64,
    /// Checkpoint records in the host store's record directory.
    pub host_disk_records: u64,
    /// Bytes copied from GPU checkpoints to the host store.
    pub host_bytes_out: u64,
    /// Bytes copied from the host store into GPU pages and rows.
    pub host_bytes_in: u64,
    /// Bytes of weights one decode step reads for one request, as the core declares; zero
    /// when it declares none. Times verification steps per second, the weight bandwidth consumed.
    #[serde(default)]
    pub decode_weight_bytes: u64,
    /// Unused target-model forward token positions across completed progressing sampling CUDA graphs.
    #[serde(default)]
    pub graph_padding_tokens: u64,
}

impl Snapshot {
    /// JSON object of every field plus `learned_drafter`, which reports whether
    /// the model has a learned drafter; `draft_steps` is zero without one.
    pub(super) fn json(&self, learned_drafter: bool) -> serde_json::Value {
        let mut value = serde_json::to_value(self).unwrap_or_default();
        if let Some(fields) = value.as_object_mut() {
            fields.insert("learned_drafter".into(), learned_drafter.into());
        }
        value
    }
}

/// Response body formats of `GET /metrics`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Format {
    /// Prometheus text exposition format 0.0.4 of every Helios counter and gauge.
    Prometheus,
    /// The [`Snapshot`] fields as one JSON object.
    Json,
}

impl Format {
    /// Selects the format from the `format` query parameter (`json` or
    /// `prometheus`), else from whichever of `application/json` and
    /// `text/plain` the `Accept` header ranks higher, else Prometheus text.
    /// Equal quality values keep the earlier media range.
    pub(super) fn negotiate(query: Option<&str>, accept: Option<&str>) -> Result<Self, String> {
        if let Some(format) = query
            .into_iter()
            .flat_map(|query| query.split('&'))
            .find_map(|pair| pair.strip_prefix("format="))
        {
            return match format {
                "json" => Ok(Self::Json),
                "prometheus" => Ok(Self::Prometheus),
                _ => Err(format!(
                    "unsupported metrics format {format:?}; use json or prometheus"
                )),
            };
        }
        let mut selected = (0.0, Self::Prometheus);
        for range in accept.unwrap_or_default().split(',') {
            let mut parameters = range.split(';');
            let media = parameters.next().unwrap_or_default().trim();
            let format = if media.eq_ignore_ascii_case("application/json") {
                Self::Json
            } else if media.eq_ignore_ascii_case("text/plain") {
                Self::Prometheus
            } else {
                continue;
            };
            let quality = parameters
                .find_map(|parameter| {
                    let (name, value) = parameter.split_once('=')?;
                    name.trim()
                        .eq_ignore_ascii_case("q")
                        .then(|| value.trim().parse::<f32>().ok())
                        .flatten()
                })
                .unwrap_or(1.0);
            if quality > selected.0 {
                selected = (quality, format);
            }
        }
        Ok(selected.1)
    }
}

const US: u64 = 1_000;
const MS: u64 = 1_000_000;
const S: u64 = 1_000_000_000;

/// Upper bucket bounds of a Prometheus histogram on the integer grid of its
/// observations, ending at `u64::MAX`, which renders as `+Inf`. `per_unit`
/// observations make one exposed unit: nanoseconds per second, or 1 when the
/// exposed unit is the observed one.
struct Buckets<const N: usize> {
    bounds: [u64; N],
    per_unit: u64,
}

impl<const N: usize> Buckets<N> {
    fn index(&self, value: u64) -> usize {
        self.bounds
            .iter()
            .position(|bound| value <= *bound)
            .unwrap_or(N - 1)
    }

    fn write_exposed(&self, text: &mut String, value: u64) {
        if self.per_unit == 1 {
            let _ = write!(text, "{value}");
        } else {
            let _ = write!(text, "{}", value as f64 / self.per_unit as f64);
        }
    }
}

const REQUEST_SECONDS: Buckets<21> = Buckets {
    bounds: [
        MS, 5 * MS, 10 * MS, 25 * MS, 50 * MS, 100 * MS, 250 * MS, 500 * MS, S, 2500 * MS,
        5 * S, 10 * S, 20 * S, 40 * S, 80 * S, 160 * S, 320 * S, 640 * S, 1280 * S, 2560 * S,
        u64::MAX,
    ],
    per_unit: S,
};

const TOKEN_SECONDS: Buckets<19> = Buckets {
    bounds: [
        MS, 2500 * US, 5 * MS, 7500 * US, 10 * MS, 15 * MS, 20 * MS, 30 * MS, 40 * MS, 50 * MS,
        75 * MS, 100 * MS, 150 * MS, 200 * MS, 300 * MS, 500 * MS, S, 2500 * MS, u64::MAX,
    ],
    per_unit: S,
};

const TOKEN_COUNTS: Buckets<21> = Buckets {
    bounds: [
        1, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072,
        262144, 524288, 1048576, 2097152, u64::MAX,
    ],
    per_unit: 1,
};

/// Separate misses and one-token prefixes from longer matches.
const GPU_PREFIX_TOKENS: Buckets<3> = Buckets {
    bounds: [0, 1, u64::MAX],
    per_unit: 1,
};

/// vLLM's preemption-count bounds with a leading zero bound, so never-preempted
/// requests stay separate from requests preempted once.
const PREEMPTION_COUNTS: Buckets<9> = Buckets {
    bounds: [0, 1, 2, 3, 4, 5, 10, 20, u64::MAX],
    per_unit: 1,
};

/// vLLM's bounds for the `n` request parameter.
const CHOICE_COUNTS: Buckets<6> = Buckets {
    bounds: [1, 2, 5, 10, 20, u64::MAX],
    per_unit: 1,
};

/// Host prefix-store cost estimates, exposed in nanoseconds.
const HOST_NANOSECONDS: Buckets<8> = Buckets {
    bounds: [100 * US, MS, 10 * MS, 100 * MS, S, 10 * S, 100 * S, u64::MAX],
    per_unit: 1,
};

const HOST_TOKEN_COUNTS: Buckets<8> = Buckets {
    bounds: [64, 256, 1024, 4096, 16384, 65536, 262144, u64::MAX],
    per_unit: 1,
};

/// Active request lanes (`1..=REQUEST_LANES`, up to `64`) progressing in one text-model step.
const STEP_REQUEST_COUNTS: Buckets<9> = Buckets {
    bounds: [1, 2, 4, 8, 12, 16, 32, 64, u64::MAX],
    per_unit: 1,
};

/// Completed denoising iterations per diffusion generation, resolving distilled turbo
/// schedules (`4..8` steps) separately from standard `20..100`-step schedules.
const DIFFUSION_STEP_COUNTS: Buckets<13> = Buckets {
    bounds: [1, 2, 4, 8, 12, 16, 20, 28, 30, 40, 50, 100, u64::MAX],
    per_unit: 1,
};

/// End-to-end `/v1/audio/speech` real-time factor (`elapsed / audio_duration`, `< 1` faster
/// than real time), observed in micro-RTF units (`1_000_000 == 1.0`).
const AUDIO_RTF: Buckets<15> = Buckets {
    bounds: [
        10_000,
        25_000,
        50_000,
        100_000,
        250_000,
        500_000,
        750_000,
        900_000,
        1_000_000,
        1_250_000,
        1_500_000,
        2_000_000,
        5_000_000,
        10_000_000,
        u64::MAX,
    ],
    per_unit: 1_000_000,
};

/// Simulated client audio playback buffer deficit across multi-chunk streaming speech
/// responses, with a leading zero bucket isolating continuous zero-underrun streams.
const UNDERRUN_SECONDS: Buckets<13> = Buckets {
    bounds: [
        0,
        MS,
        5 * MS,
        10 * MS,
        25 * MS,
        50 * MS,
        100 * MS,
        250 * MS,
        500 * MS,
        S,
        2500 * MS,
        5 * S,
        u64::MAX,
    ],
    per_unit: S,
};

/// Modality output produced by one completed diffusion generation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum DiffusionOutputMetric {
    Image,
    Video { frames: u32 },
    Audio,
}

/// Fixed-bucket Prometheus histogram: per-bucket observations and the sum of the
/// observed values, both in observation units.
struct Histogram<const N: usize> {
    counts: [AtomicU64; N],
    sum: AtomicU64,
}

impl<const N: usize> Default for Histogram<N> {
    fn default() -> Self {
        Self {
            counts: std::array::from_fn(|_| AtomicU64::new(0)),
            sum: AtomicU64::new(0),
        }
    }
}

impl<const N: usize> Histogram<N> {
    fn observe(&self, buckets: &Buckets<N>, value: u64) {
        let index = buckets.index(value);
        self.counts[index].fetch_add(1, Ordering::Relaxed);
        self.sum.fetch_add(value, Ordering::Release);
    }

    /// Adds a plain store of bucket counts and their sum, which shares this
    /// histogram's buckets.
    fn absorb(&self, counts: &[u32; N], sum: u64) {
        for (count, added) in self.counts.iter().zip(counts) {
            if *added != 0 {
                count.fetch_add(u64::from(*added), Ordering::Relaxed);
            }
        }
        self.sum.fetch_add(sum, Ordering::Release);
    }

    fn snapshot(&self) -> ([u64; N], u64) {
        // Each release addition publishes its bucket updates. Acquiring the sum
        // covers all contributing additions through the sum's RMW release sequence.
        let sum = self.sum.load(Ordering::Acquire);
        let counts = self.counts.each_ref().map(|count| count.load(Ordering::Relaxed));
        (counts, sum)
    }

    fn render_snapshot(
        text: &mut String,
        name: &str,
        help: &str,
        buckets: &Buckets<N>,
        counts: [u64; N],
        sum: u64,
    ) {
        let _ = writeln!(
            text,
            "# HELP flare_{name} {help}\n# TYPE flare_{name} histogram"
        );
        let mut cumulative = 0;
        for (count, &bound) in counts.into_iter().zip(&buckets.bounds) {
            cumulative += count;
            let _ = write!(text, "flare_{name}_bucket{{le=\"");
            if bound == u64::MAX {
                text.push_str("+Inf");
            } else {
                buckets.write_exposed(text, bound);
            }
            let _ = writeln!(text, "\"}} {cumulative}");
        }
        let _ = write!(text, "flare_{name}_sum ");
        buckets.write_exposed(text, sum);
        let _ = writeln!(text, "\nflare_{name}_count {cumulative}");
    }

    fn render(&self, text: &mut String, name: &str, help: &str, buckets: &Buckets<N>) {
        let (counts, sum) = self.snapshot();
        Self::render_snapshot(text, name, help, buckets, counts, sum);
    }
}

/// Request lifecycle instants on the `observation::monotonic_ns` clock, kept across preemption.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct RequestTimes {
    pub first_scheduled_ns: Option<u64>,
    pub first_token_ns: Option<u64>,
    pub last_token_ns: u64,
}

/// Inter-token intervals accumulated for one request, in bucket counts and the
/// summed interval in nanoseconds. The worker thread owns the record until the
/// request completes, so this store uses no atomics; [`Metrics::request_completed`]
/// merges it into `inter_token_latency` through the same buckets.
#[derive(Default)]
struct InterTokenIntervals {
    counts: [u32; 19],
    sum: u64,
}

impl InterTokenIntervals {
    fn observe(&mut self, value: u64) {
        let index = TOKEN_SECONDS.index(value);
        self.counts[index] += 1;
        self.sum += value;
    }
}

/// Values a request accumulates for the completion histograms. The record moves
/// with the request through preemption and readmission and is observed once, by
/// [`Metrics::request_completed`], only if the request completes successfully.
#[derive(Default)]
pub(super) struct RequestRecord {
    pub times: RequestTimes,
    /// Output token limit at first admission, including tokens allowed after a
    /// reasoning budget.
    pub max_tokens: u32,
    /// Times the request was preempted and parked for readmission.
    pub preemptions: u32,
    /// Host-injected reasoning-close tokens folded into generated output without
    /// a model step.
    pub forced_tokens: u32,
    /// Intervals between successive model steps that committed generated tokens
    /// for the request, merged into the server histogram on completion.
    inter_token: InterTokenIntervals,
}

impl RequestRecord {
    /// Records a model step that committed at least one generated token for the
    /// request at `now_ns`: the first stamps the first token, each later one adds
    /// one inter-token interval, however many tokens the step committed.
    pub(super) fn tokens_committed(&mut self, now_ns: u64) {
        if self.times.first_token_ns.is_some() {
            self.inter_token
                .observe(now_ns.saturating_sub(self.times.last_token_ns));
        } else {
            self.times.first_token_ns = Some(now_ns);
        }
        self.times.last_token_ns = now_ns;
    }
}

/// Token counts of one successfully completed request.
pub(super) struct CompletedRequest {
    pub prompt_tokens: usize,
    /// Prompt tokens supplied by GPU or host prefix reuse at first admission.
    pub reused_prompt_tokens: u64,
    pub generated_tokens: u32,
}

/// Queue limits that reject a generation request before the model scheduler
/// holds it; each is one `reason` of `flare_admission_rejections_total`.
#[derive(Clone, Copy)]
pub(super) enum AdmissionLimit {
    /// HTTP admission slots, one per generated choice, are all reserved.
    HttpSlots,
    /// Runtime generation capacity is fully reserved.
    GenerationCapacity,
    /// The channel into the model worker is full.
    RequestQueue,
}

impl AdmissionLimit {
    const ALL: [Self; 3] = [Self::HttpSlots, Self::GenerationCapacity, Self::RequestQueue];

    fn reason(self) -> &'static str {
        match self {
            Self::HttpSlots => "http_slots",
            Self::GenerationCapacity => "generation_capacity",
            Self::RequestQueue => "request_queue",
        }
    }
}

/// Outcome of a Decode-side disaggregated prefix handoff restore attempt.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum HandoffRestoreOutcome {
    Hit,
    GpuResident,
    Fallback,
    StrictFailed,
}

impl HandoffRestoreOutcome {
    const LABELS: [(Self, &'static str); 4] = [
        (Self::Hit, "hit"),
        (Self::GpuResident, "gpu_resident"),
        (Self::Fallback, "fallback"),
        (Self::StrictFailed, "strict_failed"),
    ];
}

/// Reason a Decode instance fell back from disaggregated prefill handoff to local prefill.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum HandoffFallbackReason {
    RpcFailed,
    ClaimFailed,
    ScopeMismatch,
    UnsupportedMedia,
}

impl HandoffFallbackReason {
    const LABELS: [(Self, &'static str); 4] = [
        (Self::RpcFailed, "rpc_failed"),
        (Self::ClaimFailed, "claim_failed"),
        (Self::ScopeMismatch, "scope_mismatch"),
        (Self::UnsupportedMedia, "unsupported_media"),
    ];
}

#[derive(Default)]
pub(super) struct Metrics {
    pub media: super::media::MediaMetrics,
    pub scheduler_trace: scheduler::SchedulerMetrics,
    pub prefill_plot: std::sync::OnceLock<Box<super::dashboard::PrefillPlot>>,
    total_pages: u64,
    device_pages: u64,
    page_tokens: u64,
    decode_weight_bytes: u64,
    pub engram: Vec<std::sync::Arc<crate::engram::Stats>>,
    pub persistent_worker: Option<crate::execution::PersistentWorkerReader>,
    pub async_transfer_health: Vec<crate::execution::AsyncTransferHealth>,
    #[cfg(feature = "runtime-core")]
    pub async_transfers:
        std::sync::OnceLock<Vec<std::sync::Arc<crate::async_transfer::AsyncTransferRuntime>>>,
    prefill_tokens: AtomicU64,
    generated_tokens: AtomicU64,
    /// Offered and accepted prefixes of live, progressing lanes, indexed by length minus one.
    draft_lengths: Vec<[AtomicU64; 2]>,
    verification_rounds: AtomicU64,
    speculative_draft_tokens: u64,
    pub(super) finished: [AtomicU64; FinishReason::LABELS.len()],
    pub admitted: AtomicU64,
    admission_gpu_prefix_tokens: Histogram<3>,
    pub http_requests: [AtomicU64; 14],
    pub completed: AtomicU64,
    request_e2e: Histogram<21>,
    request_choices: Histogram<6>,
    request_max_choice_generated_tokens: Histogram<21>,
    request_queue: Histogram<21>,
    request_prefill: Histogram<21>,
    request_decode: Histogram<21>,
    request_inference: Histogram<21>,
    time_to_first_token: Histogram<21>,
    time_to_first_response: Histogram<21>,
    time_per_output_token: Histogram<19>,
    inter_token_latency: Histogram<19>,
    request_prompt_tokens: Histogram<21>,
    request_prefill_computed_tokens: Histogram<21>,
    request_generated_tokens: Histogram<21>,
    request_max_tokens: Histogram<21>,
    request_preemptions: Histogram<9>,
    model_step_tokens: Histogram<21>,
    model_step_requests: Histogram<9>,
    graph_padding_tokens: AtomicU64,
    audio_input_duration: Histogram<21>,
    time_to_first_audio: Histogram<21>,
    audio_speech_e2e: Histogram<21>,
    audio_output_duration: Histogram<21>,
    audio_speech_rtf: Histogram<15>,
    audio_stream_underrun: Histogram<13>,
    diffusion_queue: Histogram<21>,
    diffusion_inference: Histogram<21>,
    diffusion_e2e: Histogram<21>,
    diffusion_decode: Histogram<21>,
    diffusion_denoise_step: Histogram<19>,
    diffusion_steps: Histogram<13>,
    generated_images: AtomicU64,
    generated_image_previews: AtomicU64,
    generated_videos: AtomicU64,
    generated_video_frames: AtomicU64,
    video_mux: Histogram<19>,
    admission_rejections: [AtomicU64; AdmissionLimit::ALL.len()],
    pub reasoning_budget_cuts: AtomicU64,
    pub cancelled: AtomicU64,
    pub failed: AtomicU64,
    replay_gpu_ns: AtomicU64,
    replay_readiness_wait_ns: AtomicU64,
    grammar_readiness_wait_ns: AtomicU64,
    replay_readiness_samples: AtomicU64,
    launches: [AtomicU64; 14],
    sampling_launches: [AtomicU64; 5],
    speculative: Vec<Vec<RoundMetrics>>,
    draft_sources: Vec<[AtomicU64; 2]>,
    mixed_grammar_decode_steps: AtomicU64,
    constrained_max_inflight: AtomicU64,
    cache_lookups: AtomicU64,
    cache_hits: AtomicU64,
    cache_lookup_tokens: AtomicU64,
    cache_misses: AtomicU64,
    reused_tokens: AtomicU64,
    snapshot_publications: AtomicU64,
    snapshot_evictions: AtomicU64,
    preemptions: AtomicU64,
    message_checkpoints: AtomicU64,
    prompt_checkpoints: AtomicU64,
    checkpoint_captures: [AtomicU64; 3],
    checkpoint_skips: [AtomicU64; 3],
    checkpoint_extra_work_ns: AtomicU64,
    checkpoint_anchor_guards: AtomicU64,
    pub(super) copyout_headroom_deferrals: AtomicU64,
    active_requests: AtomicU64,
    free_slots: AtomicU64,
    retiring_slots: AtomicU64,
    free_pages: AtomicU64,
    free_device_pages: AtomicU64,
    free_host_pages: AtomicU64,
    device_pages_demoted: AtomicU64,
    device_pages_promoted: AtomicU64,
    free_snapshots: AtomicU64,
    snapshot_capacity: AtomicU64,
    snapshot_backing_pages: AtomicU64,
    cached_checkpoints: AtomicU64,
    /// Packed `(cached_pages << 32) | cached_pages_pinned` so `cached`, `pinned`,
    /// and derived `idle = cached - pinned` are always read consistently in one load.
    cached_pages_packed: AtomicU64,
    /// Packed `(request_kv_pages << 32) | reserved_kv_pages` so `request_kv_pages`,
    /// `request_kv_tokens`, `reserved_kv_pages`, and `kv_cache_usage_ratio` are
    /// always read consistently in one load.
    request_and_reserved_pages: AtomicU64,
    pub pending: AtomicU64,
    /// Packed `(parked_requests << 32) | swapped_requests` so both queue gauges
    /// are always read consistently in one load and
    /// `flare_swapped_requests <= flare_parked_requests` holds on every scrape.
    parked_and_swapped: AtomicU64,
    host_lookups: AtomicU64,
    host_lookup_tokens: AtomicU64,
    host_hits: AtomicU64,
    host_reused_tokens: AtomicU64,
    host_stored: AtomicU64,
    host_row_refills: AtomicU64,
    host_retirement: [AtomicU64; 4],
    host_retirement_buckets: [AtomicU64; 8],
    host_retirement_pinned: AtomicU64,
    host_restores_by_tier: [AtomicU64; 3],
    host_lookup_outcomes: [AtomicU64; 5],
    host_store_reasons: [AtomicU64; 7],
    pub(super) host_retry_success: AtomicU64,
    pub(super) host_retry_abandoned: [AtomicU64; 6],
    host_missing_tokens: Histogram<8>,
    host_transfer_ns: Histogram<8>,
    host_prefill_ns: Histogram<8>,
    host_store_skipped: AtomicU64,
    host_store_failed: AtomicU64,
    host_held: [AtomicU64; 2],
    host_expired: [AtomicU64; 2],
    host_rows_thinned: [AtomicU64; 2],
    host_spill_skipped_unprofitable: [AtomicU64; 2],
    host_spill_skipped_unprofitable_bytes: [AtomicU64; 2],
    host_packed_records: [AtomicU64; 2],
    host_per_rank_records: [AtomicU64; 2],
    host_abandoned_stores: AtomicU64,
    host_root_records: [[AtomicU64; flare_selene::RootReason::COUNT]; 2],
    host_root_pages: [[AtomicU64; flare_selene::RootReason::COUNT]; 2],
    host_deeper_link_records: [AtomicU64; 2],
    host_deeper_link_pages: [AtomicU64; 2],
    host_slots: [AtomicU64; 3],
    host_dropped: [AtomicU64; 8],
    decode: std::sync::Mutex<flare_selene::codec_copy::DecodeStats>,
    codec_state: std::sync::OnceLock<crate::offload::KvCompression>,
    pub(super) copy_gate: Option<std::sync::Arc<crate::offload::CopyEngineGate>>,
    host_refusal_drops: [AtomicU64; 5],
    pub(super) host_reoffer_calls: AtomicU64,
    pub(super) host_reoffer_present: AtomicU64,
    host_parked: AtomicU64,
    host_fetched: AtomicU64,
    host_fetch_failed: AtomicU64,
    host_bytes_out: AtomicU64,
    host_bytes_in: AtomicU64,
    host_outbound_in_flight: AtomicU64,
    host_inbound_in_flight: AtomicU64,
    host_memory_records: AtomicU64,
    host_memory_bytes: AtomicU64,
    host_disk_records: AtomicU64,
    host_disk_bytes: AtomicU64,
    host_disk_reserved_records: AtomicU64,
    host_disk_reserved_bytes: AtomicU64,
    host_outbound_rate: AtomicU64,
    host_inbound_rate: AtomicU64,
    host_pool_rates_present: AtomicBool,
    host_pool_inbound_rates: [AtomicU64; 4],
    host_inbound_waiting: AtomicU64,
    handoff_prefill: [AtomicU64; 4],
    handoff_store_wait_ns: Histogram<21>,
    handoff_rpc_ns: Histogram<21>,
    handoff_restore: [AtomicU64; 4],
    handoff_fallback: [AtomicU64; 4],
    learned_draft_steps: AtomicU64,
    pub sampling_clamps: super::request::clamps::SamplingClampCounts,
}

impl Metrics {
    pub fn new(total_pages: u32, page_tokens: usize, decode_weight_bytes: u64, token_capacity: usize) -> Self {
        Self {
            total_pages: total_pages as u64,
            device_pages: total_pages as u64,
            page_tokens: page_tokens as u64,
            decode_weight_bytes,
            speculative: (0..=crate::execution::REQUEST_LANES)
                .map(|_| (0..token_capacity).map(|_| RoundMetrics::default()).collect())
                .collect(),
            draft_sources: (1..token_capacity).map(|_| Default::default()).collect(),
            draft_lengths: (1..token_capacity).map(|_| Default::default()).collect(),
            ..Self::default()
        }
    }

    pub(super) fn with_speculation(
        mut self,
        config: &crate::model::ModelConfig,
        graphs: &[crate::execution::GraphDescriptor],
    ) -> Self {
        // Proposal depth is independent of verification width and completion storage.
        if config.has_learned_drafts() {
            self.speculative_draft_tokens = graphs
                .iter()
                .filter(|g| g.kind == GraphKind::Speculative)
                .filter(|g| {
                    config
                        .speculative_fixed_width
                        .is_none_or(|w| w == g.token_capacity)
                })
                .map(|g| g.draft_tokens)
                .max()
                .unwrap_or(0) as u64;
        }
        self
    }

    pub(super) fn park_request(&self, swapped: bool) -> GaugeGuard<'_> {
        let delta = (1u64 << 32) | u64::from(swapped);
        self.parked_and_swapped.fetch_add(delta, Ordering::Relaxed);
        GaugeGuard {
            counter: &self.parked_and_swapped,
            delta,
        }
    }

    pub(super) fn finish_request(&self, reason: FinishReason) {
        let total = match reason {
            FinishReason::Abort => &self.cancelled,
            FinishReason::Error => &self.failed,
            _ => &self.completed,
        };
        total.fetch_add(1, Ordering::Relaxed);
        self.finished[reason as usize].fetch_add(1, Ordering::Relaxed);
    }

    pub fn with_device_pages(mut self, device_pages: u32) -> Self {
        self.device_pages = (device_pages as u64).min(self.total_pages);
        self
    }

    pub fn progress(
        &self,
        prefill: u64,
        generated: usize,
        verification_rounds: u64,
        drafts: &[(u16, u16)],
    ) {
        if !drafts.is_empty() {
            let depth = self.draft_lengths.len();
            for &(offered, _) in drafts {
                let offered = usize::from(offered).min(depth);
                if offered > 0 {
                    self.draft_lengths[offered - 1][0].fetch_add(1, Ordering::Relaxed);
                }
            }
            // A reader that observes any acceptance before its acquire fence
            // must see at least the corresponding offers after that fence.
            fence(Ordering::Release);
            for &(offered, accepted) in drafts {
                let accepted = usize::from(accepted.min(offered)).min(depth);
                if accepted > 0 {
                    self.draft_lengths[accepted - 1][1].fetch_add(1, Ordering::Relaxed);
                }
            }
        }
        for (counter, value) in [
            (&self.prefill_tokens, prefill),
            (&self.generated_tokens, generated as u64),
            (&self.verification_rounds, verification_rounds),
        ] {
            if value != 0 {
                counter.fetch_add(value, Ordering::Relaxed);
            }
        }
    }

    /// A prefix of length n covers positions 0..n. Sum suffixes in place,
    /// retaining configured positions even before the first offer.
    fn draft_positions(&self) -> Vec<(u64, u64)> {
        let mut depth = self.speculative_draft_tokens as usize;
        // This probe only skips allocation for inactive cores. Never reuse it
        // as an offer sample: those loads must follow the acquire fence.
        if depth == 0 && self.draft_lengths.iter().all(|c| c[0].load(Ordering::Relaxed) == 0) {
            return Vec::new();
        }
        let mut positions: Vec<_> = self
            .draft_lengths
            .iter()
            .map(|counts| (0, counts[1].load(Ordering::Relaxed)))
            .collect();
        // As in snapshot, pair with progress's release fence across all lengths.
        fence(Ordering::Acquire);
        let (mut offered, mut accepted) = (0, 0);
        let buckets = self.draft_lengths.iter().zip(&mut positions);
        for (i, (counts, position)) in buckets.enumerate().rev() {
            offered += counts[0].load(Ordering::Relaxed);
            accepted += position.1;
            *position = (offered, accepted);
            if offered != 0 {
                depth = depth.max(i + 1);
            }
        }
        positions.truncate(depth);
        positions
    }

    /// Records one completed generation in the per-request histograms;
    /// `RequestOutcome` owns `completed`.
    pub(super) fn request_completed(
        &self,
        arrival_ns: u64,
        record: &RequestRecord,
        completed: CompletedRequest,
    ) {
        let CompletedRequest {
            prompt_tokens,
            reused_prompt_tokens,
            generated_tokens,
        } = completed;
        let times = record.times;
        self.request_prompt_tokens
            .observe(&TOKEN_COUNTS, prompt_tokens as u64);
        self.request_prefill_computed_tokens.observe(
            &TOKEN_COUNTS,
            (prompt_tokens as u64).saturating_sub(reused_prompt_tokens),
        );
        self.request_generated_tokens
            .observe(&TOKEN_COUNTS, u64::from(generated_tokens));
        if record.max_tokens > 0 {
            self.request_max_tokens
                .observe(&TOKEN_COUNTS, u64::from(record.max_tokens));
        }
        self.request_preemptions
            .observe(&PREEMPTION_COUNTS, u64::from(record.preemptions));
        self.inter_token_latency
            .absorb(&record.inter_token.counts, record.inter_token.sum);
        if let Some(first) = times.first_token_ns {
            self.time_to_first_token
                .observe(&REQUEST_SECONDS, first.saturating_sub(arrival_ns));
        }
        if let Some(scheduled) = times.first_scheduled_ns {
            self.request_queue
                .observe(&REQUEST_SECONDS, scheduled.saturating_sub(arrival_ns));
            if let Some(first) = times.first_token_ns {
                self.request_prefill
                    .observe(&REQUEST_SECONDS, first.saturating_sub(scheduled));
                self.request_inference.observe(
                    &REQUEST_SECONDS,
                    times.last_token_ns.saturating_sub(scheduled),
                );
            }
        }
        // Decode time covers steps after the first committing one; forced
        // reasoning-close tokens have no model step and are excluded from the
        // TPOT denominator.
        let step_tokens = generated_tokens.saturating_sub(record.forced_tokens);
        if let Some(first) = times.first_token_ns
            && record.inter_token.counts.iter().any(|&c| c > 0)
            && step_tokens > 1
        {
            let decode = times.last_token_ns.saturating_sub(first);
            self.request_decode.observe(&REQUEST_SECONDS, decode);
            self.time_per_output_token.observe(
                &TOKEN_SECONDS,
                decode / u64::from(step_tokens - 1),
            );
        }
    }

    /// Records one successful HTTP generation response delivered `elapsed_ns`
    /// after admission. `generated` holds each choice's generated-token count in
    /// response order, `choices` consecutive choices per prompt, and `None` for a
    /// choice the runtime cancelled, which happens when a choice reaches the
    /// parallel-tool-call limit. Cancelled choices enter neither choice histogram,
    /// and a response without a delivered choice is not observed.
    pub(super) fn response_completed(&self, elapsed_ns: u64, choices: usize, generated: &[Option<u32>]) {
        if generated.iter().all(Option::is_none) {
            return;
        }
        self.request_e2e.observe(&REQUEST_SECONDS, elapsed_ns);
        for prompt in generated.chunks(choices) {
            let delivered = prompt.iter().flatten();
            let Some(&max) = delivered.clone().max() else {
                continue;
            };
            self.request_choices
                .observe(&CHOICE_COUNTS, delivered.count() as u64);
            self.request_max_choice_generated_tokens
                .observe(&TOKEN_COUNTS, u64::from(max));
        }
    }

    /// Records the server-side interval from HTTP admission to the first answer
    /// or reasoning text a response offers.
    pub(super) fn first_response(&self, elapsed_ns: u64) {
        self.time_to_first_response
            .observe(&REQUEST_SECONDS, elapsed_ns);
    }

    pub fn persistent_worker_snapshot(&self) -> Option<crate::execution::PersistentWorkerSnapshot> {
        self.persistent_worker
            .as_ref()
            .map(crate::execution::PersistentWorkerReader::snapshot)
    }

    fn load_cached_pages(&self) -> (u64, u64, u64) {
        let packed = self.cached_pages_packed.load(Ordering::Relaxed);
        let cached = packed >> 32;
        let pinned = (packed & 0xffff_ffff).min(cached);
        (cached, pinned, cached - pinned)
    }

    fn load_request_and_reserved_pages(&self) -> (u64, u64) {
        let packed = self.request_and_reserved_pages.load(Ordering::Relaxed);
        (packed >> 32, packed & 0xffff_ffff)
    }

    pub fn snapshot(&self, learned_drafter: bool) -> Snapshot {
        let (cached_pages, cached_pages_pinned, cached_pages_idle) = self.load_cached_pages();
        let (request_kv_pages, reserved_kv_pages) = self.load_request_and_reserved_pages();
        let mut snapshot = Snapshot {
            draft_steps: if learned_drafter { self.learned_draft_steps.load(Ordering::Relaxed) } else { 0 },
            prefill_tokens: self.prefill_tokens.load(Ordering::Relaxed),
            generated_tokens: self.generated_tokens.load(Ordering::Relaxed),
            verification_rounds: self.verification_rounds.load(Ordering::Relaxed),
            active: self.active_requests.load(Ordering::Relaxed),
            pending: self.pending.load(Ordering::Relaxed),
            completed: self.completed.load(Ordering::Relaxed),
            reasoning_budget_cuts: self.reasoning_budget_cuts.load(Ordering::Relaxed),
            failed: self.failed.load(Ordering::Relaxed),
            replay_gpu_ns: self.replay_gpu_ns.load(Ordering::Relaxed),
            replay_readiness_wait_ns: self.replay_readiness_wait_ns.load(Ordering::Relaxed),
            grammar_readiness_wait_ns: self.grammar_readiness_wait_ns.load(Ordering::Relaxed),
            replay_readiness_samples: self.replay_readiness_samples.load(Ordering::Relaxed),
            reused_tokens: self.reused_tokens.load(Ordering::Relaxed),
            cached_pages,
            cached_pages_pinned,
            cached_pages_idle,
            request_kv_pages,
            reserved_kv_pages,
            free_pages: self.free_pages.load(Ordering::Relaxed),
            total_pages: self.total_pages,
            page_tokens: self.page_tokens,
            host_hits: self.host_hits.load(Ordering::Relaxed),
            host_reused_tokens: self.host_reused_tokens.load(Ordering::Relaxed),
            host_memory_records: self.host_memory_records.load(Ordering::Relaxed),
            host_disk_records: self.host_disk_records.load(Ordering::Relaxed),
            host_bytes_out: self.host_bytes_out.load(Ordering::Relaxed),
            host_bytes_in: self.host_bytes_in.load(Ordering::Relaxed),
            decode_weight_bytes: self.decode_weight_bytes,
            graph_padding_tokens: self.graph_padding_tokens.load(Ordering::Relaxed),
            ..Snapshot::default()
        };
        for (i, counts) in self.draft_lengths.iter().enumerate() {
            snapshot.accepted_drafts += (i + 1) as u64 * counts[1].load(Ordering::Relaxed);
        }
        // An accepted prefix can be shorter than its offer, so the acquire
        // fence must separate the two entire scans, not individual buckets.
        fence(Ordering::Acquire);
        for (i, counts) in self.draft_lengths.iter().enumerate() {
            let offered = counts[0].load(Ordering::Relaxed);
            snapshot.draft_rounds += offered;
            snapshot.verification_drafts += (i + 1) as u64 * offered;
        }
        for widths in &self.speculative {
            for counts in widths {
                let rounds = counts.rounds.load(Ordering::Relaxed);
                snapshot.verify_steps += rounds;
            }
        }
        snapshot
    }

    pub fn replay_completed(&self, completed_at_ns: u64, timing: crate::execution::ExecutionTiming, prefill: u64) {
        let raw = timing.gpu_ns.into_iter().flatten().max().unwrap_or(0);
        self.replay_gpu_ns.fetch_add(raw, Ordering::Relaxed);
        if prefill > 0 && self.scheduler_trace.is_enabled() && let Some(plot) = self.prefill_plot.get() {
            plot.record(completed_at_ns, raw, prefill);
        }
        if let Some(intervals) = timing.readiness {
            self.replay_readiness_wait_ns
                .fetch_add(intervals.wait_ns(), Ordering::Relaxed);
            self.replay_readiness_samples.fetch_add(1, Ordering::Relaxed);
        }
        if let Some(grammar_wait) = timing.grammar_wait_ns {
            self.grammar_readiness_wait_ns
                .fetch_add(grammar_wait, Ordering::Relaxed);
            if timing.readiness.is_none() {
                self.replay_readiness_samples.fetch_add(1, Ordering::Relaxed);
            }
        }
    }

    pub const HTTP_REQUEST_IMAGES_GENERATIONS: usize = 5;
    pub const HTTP_REQUEST_IMAGES_EDITS: usize = 6;
    pub const HTTP_REQUEST_TOKENIZE: usize = 7;
    pub const HTTP_REQUEST_VIDEOS: usize = 8;
    pub const HTTP_REQUEST_EMBEDDINGS: usize = 9;
    pub const HTTP_REQUEST_RERANK: usize = 10;
    pub const HTTP_REQUEST_AUDIO_SPEECH: usize = 11;
    pub const HTTP_REQUEST_AUDIO_TRANSCRIPTIONS: usize = 12;
    pub const HTTP_REQUEST_AUDIO_TRANSLATIONS: usize = 13;

    /// Records one completed text-model step with `tokens` active prompt plus committed
    /// generated tokens across `requests` distinct progressing request lanes and
    /// `padding_tokens` unused target-model forward token positions.
    pub(super) fn model_step_with_occupancy(
        &self,
        tokens: u64,
        requests: u64,
        padding_tokens: u64,
    ) {
        if tokens != 0 {
            self.model_step_tokens.observe(&TOKEN_COUNTS, tokens);
            if requests != 0 {
                self.model_step_requests
                    .observe(&STEP_REQUEST_COUNTS, requests);
            }
            if padding_tokens != 0 {
                self.graph_padding_tokens
                    .fetch_add(padding_tokens, Ordering::Relaxed);
            }
        }
    }

    /// Records decoded and resampled input audio duration (`samples_per_channel / sample_rate`).
    pub(super) fn observe_audio_input(&self, samples_per_channel: usize, sample_rate: u32) {
        if samples_per_channel == 0 || sample_rate == 0 {
            return;
        }
        let duration_ns = ((samples_per_channel as u128).saturating_mul(u128::from(S))
            / u128::from(sample_rate))
        .min(u128::from(u64::MAX - 1)) as u64;
        self.audio_input_duration
            .observe(&REQUEST_SECONDS, duration_ns);
    }

    /// Records the server-side interval from `/v1/audio/speech` generation admission to
    /// the first offered audio chunk (or completed payload for buffered responses).
    pub(super) fn observe_first_audio(&self, elapsed_ns: u64) {
        self.time_to_first_audio
            .observe(&REQUEST_SECONDS, elapsed_ns);
    }

    /// Records one completed `/v1/audio/speech` response with total server elapsed time
    /// `elapsed_ns`, synthesized output duration `output_audio_ns`, and optional cumulative
    /// streaming playback buffer deficit `stream_underrun_ns` (observed for completed
    /// streaming responses that emitted at least two audio chunks).
    pub(super) fn speech_completed(
        &self,
        elapsed_ns: u64,
        output_audio_ns: u64,
        stream_underrun_ns: Option<u64>,
    ) {
        self.audio_speech_e2e.observe(&REQUEST_SECONDS, elapsed_ns);
        if output_audio_ns > 0 {
            self.audio_output_duration
                .observe(&REQUEST_SECONDS, output_audio_ns);
            let rtf_micros = ((elapsed_ns as u128).saturating_mul(1_000_000)
                / u128::from(output_audio_ns))
            .min(u128::from(u64::MAX - 1)) as u64;
            self.audio_speech_rtf.observe(&AUDIO_RTF, rtf_micros);
        }
        if let Some(underrun_ns) = stream_underrun_ns {
            self.audio_stream_underrun
                .observe(&UNDERRUN_SECONDS, underrun_ns);
        }
    }

    pub(super) fn diffusion_preview_emitted(&self) {
        self.generated_image_previews
            .fetch_add(1, Ordering::Relaxed);
    }

    /// Records one completed diffusion generation at `completed_at_ns`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn diffusion_completed(
        &self,
        arrival_ns: u64,
        first_scheduled_ns: Option<u64>,
        completed_at_ns: u64,
        denoise_gpu_ns: u64,
        denoise_steps: u32,
        decode_gpu_ns: u64,
        output: DiffusionOutputMetric,
    ) {
        self.diffusion_e2e
            .observe(&REQUEST_SECONDS, completed_at_ns.saturating_sub(arrival_ns));
        if let Some(scheduled) = first_scheduled_ns {
            self.diffusion_queue
                .observe(&REQUEST_SECONDS, scheduled.saturating_sub(arrival_ns));
            self.diffusion_inference.observe(
                &REQUEST_SECONDS,
                completed_at_ns.saturating_sub(scheduled),
            );
        }
        self.diffusion_decode
            .observe(&REQUEST_SECONDS, decode_gpu_ns);
        if denoise_steps > 0 {
            let steps = u64::from(denoise_steps);
            self.diffusion_steps.observe(&DIFFUSION_STEP_COUNTS, steps);
            self.diffusion_denoise_step
                .observe(&TOKEN_SECONDS, denoise_gpu_ns / steps);
        }
        match output {
            DiffusionOutputMetric::Image => {
                self.generated_images.fetch_add(1, Ordering::Relaxed);
            }
            DiffusionOutputMetric::Video { frames } => {
                self.generated_videos.fetch_add(1, Ordering::Relaxed);
                self.generated_video_frames
                    .fetch_add(u64::from(frames), Ordering::Relaxed);
            }
            DiffusionOutputMetric::Audio => {}
        }
    }

    /// Records wall-clock MP4 container muxing and persistence duration for `/v1/videos`.
    pub(super) fn observe_video_mux(&self, elapsed_ns: u64) {
        self.video_mux.observe(&TOKEN_SECONDS, elapsed_ns);
    }

    pub(super) fn admission_rejected(&self, limit: AdmissionLimit) {
        self.admission_rejections[limit as usize].fetch_add(1, Ordering::Relaxed);
    }

    pub fn launched(&self, kind: GraphKind) {
        let index = match kind {
            GraphKind::Init => 0,
            GraphKind::Restore => 1,
            GraphKind::Resume => 2,
            GraphKind::Prefill | GraphKind::TerminalPrefill | GraphKind::ScoredPrefill => 3,
            GraphKind::Decode => 4,
            GraphKind::Vision => 5,
            GraphKind::Snapshot => 6,
            GraphKind::Speculative => 7,
            GraphKind::Mixed => 8,
            GraphKind::DiffusionEncode => 9,
            GraphKind::DiffusionDenoise => 10,
            GraphKind::DiffusionDecode => 11,
            GraphKind::AudioEncode => 12,
            GraphKind::Encode => 13,
            GraphKind::PatchBegin | GraphKind::PatchAccumulate | GraphKind::PatchCommit => return,
        };
        self.launches[index].fetch_add(1, Ordering::Relaxed);
        let sampling_index = match kind {
            GraphKind::Prefill | GraphKind::TerminalPrefill | GraphKind::ScoredPrefill => 0,
            GraphKind::Decode => 1,
            GraphKind::Resume => 2,
            GraphKind::Speculative => 3,
            GraphKind::Mixed => 4,
            _ => return,
        };
        self.sampling_launches[sampling_index].fetch_add(1, Ordering::Relaxed);
    }

    pub fn speculative_completed(
        &self,
        batch: usize,
        width: usize,
        drafts: usize,
        elapsed_ns: u64,
        records: &[CompletionRecord],
    ) {
        self.learned_draft_steps.fetch_add(drafts as u64, Ordering::Relaxed);
        let Some(counters) = self.speculative.get(batch).and_then(|widths| widths.get(width - 1)) else { return; };
        counters.rounds.fetch_add(1, Ordering::Relaxed);
        counters.gpu_ns.fetch_add(elapsed_ns, Ordering::Relaxed);
        for record in records.iter().filter(|r| r.status != 0) {
            let Some(v) = record.vector.as_ref() else {
                continue;
            };
            counters
                .emitted
                .fetch_add(v.emitted_count as u64, Ordering::Relaxed);
            counters
                .offered
                .fetch_add(v.offered_drafts as u64, Ordering::Relaxed);
            counters
                .accepted
                .fetch_add(v.accepted_drafts as u64, Ordering::Relaxed);
            for depth in 0..v.offered_drafts as usize {
                self.draft_sources[depth][0].fetch_add(1, Ordering::Relaxed);
                if depth < v.accepted_drafts as usize {
                    self.draft_sources[depth][1].fetch_add(1, Ordering::Relaxed);
                }
            }
        }
    }

    pub fn constrained_submission(&self, outstanding: usize, mixed_decode: bool) {
        self.constrained_max_inflight
            .fetch_max(outstanding as u64, Ordering::Relaxed);
        if mixed_decode {
            self.mixed_grammar_decode_steps
                .fetch_add(1, Ordering::Relaxed);
        }
    }

    pub fn diffusion_scheduler(&self, active: usize, free: usize, retiring: usize) {
        self.active_requests.store(active as u64, Ordering::Relaxed);
        self.free_slots.store(free as u64, Ordering::Relaxed);
        self.retiring_slots.store(retiring as u64, Ordering::Relaxed);
    }

    pub fn scheduler(&self, stats: SchedulerStats) {
        let host_active = stats.host_lookups != 0 || stats.host_hits != 0;
        if host_active {
            self.host_lookups.store(stats.host_lookups, Ordering::Relaxed);
            self.host_lookup_tokens
                .store(stats.host_lookup_tokens, Ordering::Relaxed);
        }
        self.cache_lookups
            .store(stats.cache_lookups, Ordering::Relaxed);
        self.cache_lookup_tokens
            .store(stats.cache_lookup_tokens, Ordering::Relaxed);
        // The scheduler worker publishes cumulative lookup totals before their outcomes.
        fence(Ordering::Release);
        if host_active {
            for (target, value) in [
                (&self.host_hits, stats.host_hits),
                (&self.host_reused_tokens, stats.host_reused_tokens),
                (&self.host_inbound_waiting, stats.inbound_waiting as u64),
            ] {
                target.store(value, Ordering::Relaxed);
            }
        }
        for (target, value) in [
            (&self.cache_hits, stats.cache_hits),
            (&self.cache_misses, stats.cache_lookups - stats.cache_hits),
            (&self.reused_tokens, stats.reused_tokens),
            (&self.snapshot_publications, stats.snapshot_publications),
            (&self.snapshot_evictions, stats.snapshot_evictions),
            (&self.preemptions, stats.preemptions),
            (&self.message_checkpoints, stats.message_checkpoints),
            (&self.prompt_checkpoints, stats.prompt_checkpoints),
            (&self.checkpoint_captures[0], stats.checkpoint_anchor_captures),
            (&self.checkpoint_captures[1], stats.checkpoint_message_captures),
            (&self.checkpoint_captures[2], stats.checkpoint_endpoint_captures),
            (&self.checkpoint_skips[0], stats.checkpoint_skip_unknown_cost),
            (&self.checkpoint_skips[1], stats.checkpoint_skip_work_budget),
            (&self.checkpoint_skips[2], stats.checkpoint_skip_storage),
            (&self.checkpoint_extra_work_ns, stats.checkpoint_extra_work_ns),
            (&self.checkpoint_anchor_guards, stats.checkpoint_anchor_guards as u64),
            (&self.active_requests, stats.active_requests as u64),
            (&self.free_slots, stats.free_slots as u64),
            (&self.retiring_slots, stats.retiring_slots as u64),
            (&self.free_pages, stats.free_pages as u64),
            (&self.free_device_pages, stats.free_device_pages as u64),
            (&self.free_host_pages, stats.free_host_pages as u64),
            (&self.device_pages_demoted, stats.device_pages_demoted),
            (&self.device_pages_promoted, stats.device_pages_promoted),
            (&self.free_snapshots, stats.free_snapshots as u64),
            (&self.snapshot_capacity, stats.snapshot_capacity as u64),
            (
                &self.snapshot_backing_pages,
                stats.snapshot_backing_pages as u64,
            ),
            (&self.cached_checkpoints, stats.cached_checkpoints as u64),
            (
                &self.cached_pages_packed,
                {
                    debug_assert!(
                        stats.cached_pages <= u32::MAX as usize
                            && stats.cached_pages_pinned <= stats.cached_pages
                    );
                    let cached = (stats.cached_pages as u64).min(u32::MAX as u64);
                    let pinned = (stats.cached_pages_pinned as u64).min(cached);
                    (cached << 32) | pinned
                },
            ),
            (
                &self.request_and_reserved_pages,
                {
                    debug_assert!(
                        stats.request_kv_pages <= u32::MAX as usize
                            && stats.reserved_kv_pages <= u32::MAX as usize
                    );
                    let req = (stats.request_kv_pages as u64).min(u32::MAX as u64);
                    let res = (stats.reserved_kv_pages as u64).min(u32::MAX as u64);
                    (req << 32) | res
                },
            ),
        ] {
            target.store(value, Ordering::Relaxed);
        }
    }

    pub(super) fn admission_gpu_prefix(&self, tokens: u64) {
        self.admission_gpu_prefix_tokens.observe(&GPU_PREFIX_TOKENS, tokens);
    }

    pub(super) fn host_lookup_outcome(&self, outcome: crate::offload::LookupOutcome) {
        self.host_lookup_outcomes[outcome as usize].fetch_add(1, Ordering::Relaxed);
    }

    pub(super) fn handoff_prefill(&self, ok: bool, ephemeral: bool) {
        let idx = usize::from(!ok) * 2 + usize::from(ephemeral);
        self.handoff_prefill[idx].fetch_add(1, Ordering::Relaxed);
    }

    pub(super) fn handoff_store_wait(&self, duration: std::time::Duration) {
        let ns = duration.as_nanos().min(u64::MAX as u128) as u64;
        self.handoff_store_wait_ns.observe(&REQUEST_SECONDS, ns);
    }

    pub(super) fn handoff_rpc(&self, duration: std::time::Duration) {
        let ns = duration.as_nanos().min(u64::MAX as u128) as u64;
        self.handoff_rpc_ns.observe(&REQUEST_SECONDS, ns);
    }

    pub(super) fn handoff_restore(&self, outcome: HandoffRestoreOutcome) {
        self.handoff_restore[outcome as usize].fetch_add(1, Ordering::Relaxed);
    }

    pub(super) fn handoff_fallback(&self, reason: HandoffFallbackReason) {
        self.handoff_fallback[reason as usize].fetch_add(1, Ordering::Relaxed);
    }

    pub(super) fn host_store_outcome(&self, outcome: flare_selene::StoreOutcome) {
        use flare_selene::StoreOutcome;
        let reason = match outcome {
            StoreOutcome::Queued => return,
            StoreOutcome::Present => 0,
            StoreOutcome::Retry(reason) => reason as usize + 1,
            StoreOutcome::Oversize => 5,
            StoreOutcome::Unprofitable => 6,
        };
        self.host_store_reasons[reason].fetch_add(1, Ordering::Relaxed);
    }

    pub(super) fn host_lookup_cost(
        &self,
        missing_tokens: u64,
        transfer_seconds: f64,
        prefill_saved_seconds: f64,
    ) {
        self.host_missing_tokens
            .observe(&HOST_TOKEN_COUNTS, missing_tokens);
        self.host_transfer_ns
            .observe(&HOST_NANOSECONDS, (transfer_seconds * 1e9) as u64);
        self.host_prefill_ns
            .observe(&HOST_NANOSECONDS, (prefill_saved_seconds * 1e9) as u64);
    }

    pub(super) fn codec_placement(&self, placement: crate::offload::KvCompression) {
        let _ = self.codec_state.set(placement);
    }

    /// Host prefix store counters and gauges, written from the model thread.
    /// Lookups, hits, and reused tokens come from the scheduler, which applies
    /// the fetch policy.
    pub fn store(&self, stats: StoreStats) {
        if self.codec_state.get().is_some_and(|placement| *placement != crate::offload::KvCompression::Off) {
            *self.decode.lock().unwrap() = stats.decode;
        }
        // The selene store owns the cumulative retirement-latency counts, so this
        // histogram copies them instead of observing through `Histogram::observe`.
        for (gauge, value) in self
            .host_retirement_buckets
            .iter()
            .zip(stats.retirement_latency_buckets)
        {
            gauge.store(value, Ordering::Relaxed);
        }
        self.host_retirement_pinned
            .store(stats.retirement_pinned_bytes, Ordering::Relaxed);
        for (gauge, count) in self
            .host_restores_by_tier
            .iter()
            .zip(stats.restores_by_tier)
        {
            gauge.store(count, Ordering::Relaxed);
        }
        for (gauge, value) in self.host_retirement.iter().zip([
            stats.retirement_paths,
            stats.retirement_max_depth,
            stats.retirement_ns,
            stats.retirement_max_ns,
        ]) {
            gauge.store(value, Ordering::Relaxed);
        }
        for (counter, value) in self
            .host_held
            .iter()
            .chain(&self.host_refusal_drops)
            .chain(&self.host_dropped)
            .chain(&self.host_expired)
            .chain(&self.host_rows_thinned)
            .chain(&self.host_packed_records)
            .chain(&self.host_per_rank_records)
            .zip(
                stats
                    .held
                    .into_iter()
                    .chain(stats.refusal_drops)
                    .chain(stats.dropped)
                    .chain(stats.expired)
                    .chain(stats.rows_thinned)
                    .chain(stats.packed_records)
                    .chain(stats.per_rank_records),
            )
        {
            counter.store(value, Ordering::Relaxed);
        }
        for tier in 0..stats.root_records.len() {
            self.host_deeper_link_records[tier]
                .store(stats.deeper_link_records[tier], Ordering::Relaxed);
            self.host_deeper_link_pages[tier]
                .store(stats.deeper_link_pages[tier], Ordering::Relaxed);
            self.host_spill_skipped_unprofitable[tier]
                .store(stats.spill_skipped_unprofitable[tier], Ordering::Relaxed);
            self.host_spill_skipped_unprofitable_bytes[tier].store(
                stats.spill_skipped_unprofitable_bytes[tier],
                Ordering::Relaxed,
            );
            for reason in 0..flare_selene::RootReason::COUNT {
                self.host_root_records[tier][reason]
                    .store(stats.root_records[tier][reason], Ordering::Relaxed);
                self.host_root_pages[tier][reason]
                    .store(stats.root_pages[tier][reason], Ordering::Relaxed);
            }
        }
        for (target, value) in [
            (&self.host_stored, stats.stored),
            (&self.host_abandoned_stores, stats.abandoned_stores),
            (&self.host_row_refills, stats.row_refills),
            (&self.host_store_skipped, stats.store_skipped),
            (&self.host_store_failed, stats.store_failed),
            (&self.host_parked, stats.parked_records as u64),
            (&self.host_fetched, stats.fetched),
            (&self.host_fetch_failed, stats.fetch_failed),
            (&self.host_bytes_out, stats.bytes_out),
            (&self.host_bytes_in, stats.bytes_in),
            (
                &self.host_outbound_in_flight,
                stats.outbound_in_flight as u64,
            ),
            (&self.host_inbound_in_flight, stats.inbound_in_flight as u64),
            (&self.host_memory_records, stats.memory_records as u64),
            (&self.host_slots[0], stats.slots_used as u64),
            (&self.host_slots[1], stats.slots_total as u64),
            (&self.host_slots[2], stats.intake_slots as u64),
            (&self.host_memory_bytes, stats.memory_bytes),
            (&self.host_disk_records, stats.disk_records as u64),
            (&self.host_disk_bytes, stats.disk_bytes),
            (
                &self.host_disk_reserved_records,
                stats.disk_reserved_records as u64,
            ),
            (&self.host_disk_reserved_bytes, stats.disk_reserved_bytes),
            (
                &self.host_outbound_rate,
                stats.outbound_rate.max(0.0) as u64,
            ),
            (&self.host_inbound_rate, stats.inbound_rate.max(0.0) as u64),
        ] {
            target.store(value, Ordering::Relaxed);
        }
        if let Some(rates) = stats.pool_inbound_rates {
            for (target, rate) in self.host_pool_inbound_rates.iter().zip(rates) {
                target.store(rate.max(0.0) as u64, Ordering::Relaxed);
            }
            self.host_pool_rates_present.store(true, Ordering::Release);
        } else {
            self.host_pool_rates_present.store(false, Ordering::Release);
        }
    }

    pub fn render(&self) -> String {
        let mut text = String::with_capacity(4096);
        use crate::offload::KvCompression;
        let placement = self.codec_state.get().copied().unwrap_or_default();
        if placement != KvCompression::Off {
            let _ = writeln!(text, "# HELP flare_kv_codec_active Active lossless KV checkpoint codec placement.");
            let _ = writeln!(text, "# TYPE flare_kv_codec_active gauge");
            let _ = writeln!(text, "flare_kv_codec_active{{placement=\"{placement}\"}} 1");
            let stats = *self.decode.lock().unwrap();
            for (name, help, value) in [
                (
                    "original_bytes_total",
                    "Logical uncompressed KV checkpoint bytes processed by the codec.",
                    stats.original_bytes,
                ),
                (
                    "stored_bytes_total",
                    "Compressed or literal stored KV checkpoint bytes processed by the codec.",
                    stats.stored_bytes,
                ),
                (
                    "failed_windows_total",
                    "KV checkpoint codec windows that failed encode or decode.",
                    stats.failed_windows,
                ),
                (
                    "transform_nanoseconds_total",
                    "Cumulative time spent in KV checkpoint codec transforms and coding.",
                    stats.transform_ns,
                ),
            ] {
                let _ = writeln!(text, "# HELP flare_kv_codec_{name} {help}");
                let _ = writeln!(text, "# TYPE flare_kv_codec_{name} counter");
                let _ = writeln!(text, "flare_kv_codec_{name}{{placement=\"{placement}\"}} {value}");
            }
            let _ = writeln!(
                text,
                "# HELP flare_kv_codec_verification_failures_total CRC-32/IEEE verification failures during KV checkpoint decode."
            );
            let _ = writeln!(text, "# TYPE flare_kv_codec_verification_failures_total counter");
            for (stage, value) in [("stored", stats.stored_failures), ("original", stats.original_failures)] {
                let _ = writeln!(text, "flare_kv_codec_verification_failures_total{{stage=\"{stage}\"}} {value}");
            }
        }
        for (tier, count) in ["gpu", "dram", "nvme"]
            .iter()
            .zip(&self.host_restores_by_tier)
        {
            let _ = writeln!(
                text,
                "flare_host_cache_restores_total{{tier=\"{tier}\"}} {}",
                count.load(Ordering::Relaxed)
            );
        }
        // Counts copied from the selene store in `store`; see the comment there.
        let _ = writeln!(
            text,
            "# HELP flare_host_cache_retirement_seconds Host prefix-store checkpoint retirement latency in seconds.\n# TYPE flare_host_cache_retirement_seconds histogram"
        );
        for (ms, count) in flare_selene::RETIREMENT_LATENCY_MS
            .iter()
            .zip(&self.host_retirement_buckets)
        {
            let _ = writeln!(
                text,
                "flare_host_cache_retirement_seconds_bucket{{le=\"{}\"}} {}",
                *ms as f64 / 1000.0,
                count.load(Ordering::Relaxed)
            );
        }
        let [paths, max_depth, elapsed_ns, max_ns] = self
            .host_retirement
            .each_ref()
            .map(|value| value.load(Ordering::Relaxed));
        let _ = writeln!(
            text,
            "flare_host_cache_retirement_seconds_bucket{{le=\"+Inf\"}} {paths}"
        );
        let _ = writeln!(
            text,
            "flare_host_cache_retirement_seconds_sum {}",
            elapsed_ns as f64 / 1e9
        );
        let _ = writeln!(text, "flare_host_cache_retirement_seconds_count {paths}");
        let _ = writeln!(
            text,
            "flare_host_cache_retirement_pinned_bytes {}",
            self.host_retirement_pinned.load(Ordering::Relaxed)
        );
        for (name, value) in [
            ("paths_total", paths),
            ("max_depth", max_depth),
            ("nanoseconds_total", elapsed_ns),
            ("max_nanoseconds", max_ns),
        ] {
            let _ = writeln!(text, "flare_host_cache_retirement_{name} {value}");
        }
        text.push_str("# HELP flare_host_cache_held_total Records held because the next tier could not accept them.\n# TYPE flare_host_cache_held_total counter\n# HELP flare_host_cache_dropped_total Host records dropped at the local end, through oversize or I/O errors, or by a refused pool put.\n# TYPE flare_host_cache_dropped_total counter\n");
        text.push_str("# TYPE flare_host_cache_pool_refusal_drops_total counter\n");
        for (reason, count) in ["invalid", "unlinked", "oversize", "budget", "inflight"]
            .iter()
            .zip(&self.host_refusal_drops)
        {
            let _ = writeln!(
                text,
                "flare_host_cache_pool_refusal_drops_total{{reason=\"{reason}\"}} {}",
                count.load(Ordering::Relaxed)
            );
        }
        text.push_str("# TYPE flare_host_cache_expired_total counter\n");
        text.push_str("# HELP flare_host_cache_rows_thinned_total Rows eagerly dropped after a child commits.\n# TYPE flare_host_cache_rows_thinned_total counter\n");
        text.push_str("# HELP flare_host_cache_packed_records_total Records stored with identical rank bytes packed once.\n# TYPE flare_host_cache_packed_records_total counter\n# HELP flare_host_cache_per_rank_records_total Records stored with separate rank bytes.\n# TYPE flare_host_cache_per_rank_records_total counter\n# HELP flare_host_cache_abandoned_stores_total Stores abandoned after later rank bytes differed.\n# TYPE flare_host_cache_abandoned_stores_total counter\n");
        let _ = writeln!(
            text,
            "flare_host_cache_abandoned_stores_total {}",
            self.host_abandoned_stores.load(Ordering::Relaxed)
        );
        text.push_str("# HELP flare_host_cache_root_records_total Records copied as roots.\n# TYPE flare_host_cache_root_records_total counter\n");
        text.push_str("# HELP flare_host_cache_root_pages_total Pages copied in root records.\n# TYPE flare_host_cache_root_pages_total counter\n");
        text.push_str("# HELP flare_host_cache_deeper_link_records_total Records linked under a later offered ancestor.\n# TYPE flare_host_cache_deeper_link_records_total counter\n");
        text.push_str("# HELP flare_host_cache_deeper_link_pages_total Pages copied in records linked under a later offered ancestor.\n# TYPE flare_host_cache_deeper_link_pages_total counter\n");
        for (tier, name) in ["dram", "pool"].into_iter().enumerate() {
            for (metric, counters) in [
                ("deeper_link_records", &self.host_deeper_link_records),
                ("deeper_link_pages", &self.host_deeper_link_pages),
            ] {
                let _ = writeln!(
                    text,
                    "flare_host_cache_{metric}_total{{tier=\"{name}\"}} {}",
                    counters[tier].load(Ordering::Relaxed)
                );
            }
            for (reason, label) in ["first", "no_held_ancestor"].into_iter().enumerate() {
                let _ = writeln!(
                    text,
                    "flare_host_cache_root_records_total{{tier=\"{name}\",reason=\"{label}\"}} {}",
                    self.host_root_records[tier][reason].load(Ordering::Relaxed)
                );
                let _ = writeln!(
                    text,
                    "flare_host_cache_root_pages_total{{tier=\"{name}\",reason=\"{label}\"}} {}",
                    self.host_root_pages[tier][reason].load(Ordering::Relaxed)
                );
            }
        }
        for (i, tier) in ["dram", "nvme"].into_iter().enumerate() {
            for (name, counters) in [
                ("packed_records", &self.host_packed_records),
                ("per_rank_records", &self.host_per_rank_records),
            ] {
                let _ = writeln!(
                    text,
                    "flare_host_cache_{name}_total{{tier=\"{tier}\"}} {}",
                    counters[i].load(Ordering::Relaxed)
                );
            }
            let _ = writeln!(
                text,
                "flare_host_cache_rows_thinned_total{{tier=\"{tier}\"}} {}",
                self.host_rows_thinned[i].load(Ordering::Relaxed)
            );
            let _ = writeln!(
                text,
                "flare_host_cache_expired_total{{tier=\"{tier}\"}} {}",
                self.host_expired[i].load(Ordering::Relaxed)
            );
            let _ = writeln!(
                text,
                "flare_host_cache_held_total{{tier=\"{tier}\"}} {}",
                self.host_held[i].load(Ordering::Relaxed)
            );
            for (reason, index) in [
                ("end_of_chain", i * 3),
                ("oversize", i * 3 + 1),
                ("io_error", i * 3 + 2),
                ("pool_refused", 6 + i),
            ]
            {
                let _ = writeln!(
                    text,
                    "flare_host_cache_dropped_total{{tier=\"{tier}\",reason=\"{reason}\"}} {}",
                    self.host_dropped[index].load(Ordering::Relaxed)
                );
            }
        }
        text.push_str("# HELP flare_host_cache_spill_skipped_unprofitable_total Spills skipped because standalone restore latency exceeds the profitability threshold.\n# TYPE flare_host_cache_spill_skipped_unprofitable_total counter\n");
        text.push_str("# HELP flare_host_cache_spill_skipped_unprofitable_bytes_total Bytes of spills skipped because standalone restore latency exceeds the profitability threshold.\n# TYPE flare_host_cache_spill_skipped_unprofitable_bytes_total counter\n");
        for (i, tier) in ["nvme", "pool"].into_iter().enumerate() {
            let _ = writeln!(
                text,
                "flare_host_cache_spill_skipped_unprofitable_total{{tier=\"{tier}\"}} {}",
                self.host_spill_skipped_unprofitable[i].load(Ordering::Relaxed)
            );
            let _ = writeln!(
                text,
                "flare_host_cache_spill_skipped_unprofitable_bytes_total{{tier=\"{tier}\"}} {}",
                self.host_spill_skipped_unprofitable_bytes[i].load(Ordering::Relaxed)
            );
        }
        for (name, label, names, counters) in [
            ("checkpoint_captures_total", "role", &["anchor", "message", "endpoint"][..], &self.checkpoint_captures[..]),
            ("checkpoint_skips_total", "reason", &["unknown_cost", "work_budget", "storage"][..], &self.checkpoint_skips[..]),
        ] {
            let _ = writeln!(text, "# TYPE flare_{name} counter");
            for (value, counter) in names.iter().zip(counters) {
                let _ = writeln!(text, "flare_{name}{{{label}=\"{value}\"}} {}", counter.load(Ordering::Relaxed));
            }
        }
        for (name, kind, counter) in [
            ("checkpoint_extra_work_nanoseconds_total", "counter", &self.checkpoint_extra_work_ns),
            ("checkpoint_anchor_reservations", "gauge", &self.checkpoint_anchor_guards),
            ("host_cache_copyout_headroom_deferrals_total", "counter", &self.copyout_headroom_deferrals),
        ] {
            let _ = writeln!(text, "# TYPE flare_{name} {kind}\nflare_{name} {}", counter.load(Ordering::Relaxed));
        }
        let gate_stats = self
            .copy_gate
            .as_deref()
            .map(crate::offload::CopyEngineGate::stats)
            .unwrap_or_default();
        for (name, kind, value) in [
            ("host_cache_background_gate_wait_nanoseconds_total", "counter", gate_stats.background_wait_ns),
            ("host_cache_background_gate_quanta_total", "counter", gate_stats.background_quanta),
            ("host_cache_background_batch_bytes", "gauge", gate_stats.background_batch_bytes),
            ("host_cache_peer_gate_wait_nanoseconds_total", "counter", gate_stats.peer_wait_ns),
            ("host_cache_peer_gate_waits_total", "counter", gate_stats.peer_waits),
            ("host_cache_peer_gate_drains_total", "counter", gate_stats.offload_drains),
        ] {
            let _ = writeln!(text, "# TYPE flare_{name} {kind}\nflare_{name} {value}");
        }
        for (name, labels, counters) in [
            (
                "host_cache_retry_abandoned_total",
                &[
                    "inflight", "slabs", "queue", "budget", "oversize", "io_error",
                ][..],
                &self.host_retry_abandoned[..],
            ),
            (
                "host_cache_lookup_outcomes_total",
                &[
                    "no_match",
                    "cost_rejected",
                    "capacity_rejected",
                    "enqueue_rejected",
                    "admitted",
                ][..],
                &self.host_lookup_outcomes[..],
            ),
            (
                "host_cache_store_reasons_total",
                &[
                    "present",
                    "inflight",
                    "slabs",
                    "queue",
                    "budget",
                    "oversize",
                    "unprofitable",
                ][..],
                &self.host_store_reasons[..],
            ),
        ] {
            text.push_str(&format!("# TYPE flare_{name} counter\n"));
            for (label, counter) in labels.iter().zip(counters) {
                text.push_str(&format!(
                    "flare_{name}{{reason=\"{label}\"}} {}\n",
                    counter.load(Ordering::Relaxed)
                ));
            }
        }
        self.host_missing_tokens.render(
            &mut text,
            "host_cache_missing_tokens",
            "Tokens each host prefix-store match evaluated at admission covers beyond the resident GPU checkpoint.",
            &HOST_TOKEN_COUNTS,
        );
        text.push_str(
            "# HELP flare_handoff_prefill_total Disaggregated prefill handoff completions on this server by outcome and ephemeral mode.\n\
             # TYPE flare_handoff_prefill_total counter\n",
        );
        for (idx, (outcome, ephemeral)) in [
            ("ok", "false"),
            ("ok", "true"),
            ("error", "false"),
            ("error", "true"),
        ]
        .into_iter()
        .enumerate()
        {
            let _ = writeln!(
                text,
                "flare_handoff_prefill_total{{outcome=\"{outcome}\",ephemeral=\"{ephemeral}\"}} {}",
                self.handoff_prefill[idx].load(Ordering::Relaxed)
            );
        }
        self.handoff_store_wait_ns.render(
            &mut text,
            "handoff_store_wait_seconds",
            "Elapsed seconds between prompt-end checkpoint readiness on a prefill server and Selene Stored confirmation.",
            &REQUEST_SECONDS,
        );
        self.handoff_rpc_ns.render(
            &mut text,
            "handoff_rpc_seconds",
            "Elapsed seconds for a Decode-to-Prefill PrefillHandoff gRPC round-trip.",
            &REQUEST_SECONDS,
        );
        text.push_str(
            "# HELP flare_handoff_restore_total Disaggregated prefix handoff restore outcomes on a Decode server.\n\
             # TYPE flare_handoff_restore_total counter\n",
        );
        for (outcome, label) in HandoffRestoreOutcome::LABELS {
            let _ = writeln!(
                text,
                "flare_handoff_restore_total{{outcome=\"{label}\"}} {}",
                self.handoff_restore[outcome as usize].load(Ordering::Relaxed)
            );
        }
        text.push_str(
            "# HELP flare_handoff_fallback_total Disaggregated prefill handoff fallbacks to local prefill on a Decode server by reason.\n\
             # TYPE flare_handoff_fallback_total counter\n",
        );
        for (reason, label) in HandoffFallbackReason::LABELS {
            let _ = writeln!(
                text,
                "flare_handoff_fallback_total{{reason=\"{label}\"}} {}",
                self.handoff_fallback[reason as usize].load(Ordering::Relaxed)
            );
        }
        for (histogram, name, help) in [
            (
                &self.host_transfer_ns,
                "host_cache_estimated_transfer_ns",
                "Estimated nanoseconds to restore each host prefix-store match evaluated at admission.",
            ),
            (
                &self.host_prefill_ns,
                "host_cache_estimated_prefill_ns",
                "Estimated prefill nanoseconds for the tokens each host prefix-store match evaluated at admission covers beyond the resident GPU checkpoint.",
            ),
        ] {
            histogram.render(&mut text, name, help, &HOST_NANOSECONDS);
        }

        for (name, help, counts) in [
            ("execution_nanoseconds_total", "Raw execution time by scheduler selection reason, including readiness stalls and isolated host handoff.", &self.scheduler_trace.execution_ns),
            ("executions_total", "Completed physical executions by scheduler selection reason; each generation round counts once.", &self.scheduler_trace.executions),
        ] {
            let _ = writeln!(text, "# HELP flare_scheduler_{name} {help}\n# TYPE flare_scheduler_{name} counter");
            for (reason, count) in ["ordinary", "discovery", "timing_refresh", "acceptance_learning"].into_iter().zip(counts) {
                let _ = writeln!(text, "flare_scheduler_{name}{{reason=\"{reason}\"}} {}", count.load(Ordering::Relaxed));
            }
        }
        for (name, help, count) in [
            ("replay_gpu_nanoseconds_total", "Sum of maximum rank-local CUDA durations of completed graphs, including readiness waits.", &self.replay_gpu_ns),
            ("replay_readiness_wait_nanoseconds_total", "Exposed embedding readiness delay measured across ranks; includes RAM and disk delivery.", &self.replay_readiness_wait_ns),
            ("grammar_readiness_wait_nanoseconds_total", "Exposed asynchronous grammar mask readiness delay measured on GPU before logit masking.", &self.grammar_readiness_wait_ns),
            ("replay_readiness_samples_total", "Completed graphs with prepared readiness timing outputs.", &self.replay_readiness_samples),
        ] {
            let _ = writeln!(text, "# HELP flare_{name} {help}\n# TYPE flare_{name} counter\nflare_{name} {}",
                             count.load(Ordering::Relaxed));
        }
        text.push_str("# HELP flare_http_requests_total HTTP generation or token-count requests by API, before request validation.\n# TYPE flare_http_requests_total counter\n");
        for (api, count) in [
            "chat",
            "completions",
            "messages",
            "responses",
            "count_tokens",
            "images_generations",
            "images_edits",
            "tokenize",
            "videos",
            "embeddings",
            "rerank",
            "audio_speech",
            "audio_transcriptions",
            "audio_translations",
        ]
        .into_iter()
        .zip(&self.http_requests)
        {
            let _ = writeln!(
                &mut text,
                "flare_http_requests_total{{api=\"{api}\"}} {}",
                count.load(Ordering::Relaxed)
            );
        }
        self.sampling_clamps.render(&mut text);

        crate::engram::Stats::render_all(&self.engram, &mut text);
        if let Some(worker) = self.persistent_worker_snapshot() {
            render_persistent_worker_metrics(&mut text, &worker);
        }
        #[cfg(feature = "runtime-core")]
        if let Some(channels) = self.async_transfers.get() {
            if !channels.is_empty() {
                render_async_transfer_metrics(&mut text, channels);
            }
        }
        text.push_str("# HELP flare_sampling_graph_launches_total Successful native submissions by captured sampler mode; includes consumption-only prefill.\n# TYPE flare_sampling_graph_launches_total counter\n");
        for (kind, count) in ["prefill", "decode", "resume", "speculative", "mixed"]
            .into_iter()
            .zip(&self.sampling_launches)
        {
            let _ = writeln!(
                text,
                "flare_sampling_graph_launches_total{{kind=\"{kind}\",mode=\"general\"}} {}",
                count.load(Ordering::Relaxed)
            );
        }
        for (metric, help) in [
            (
                "rounds_total",
                "Completed speculative generation programs, including terminal no-op rounds.",
            ),
            (
                "gpu_nanoseconds_total",
                "CUDA event duration of complete speculative generation programs, including proposal and verification work; excludes transport.",
            ),
            (
                "emitted_tokens_total",
                "Raw emitted tokens in completed speculative records, including lanes cancelled after submission.",
            ),
            (
                "offered_drafts_total",
                "Drafts offered in completed speculative records.",
            ),
            (
                "accepted_drafts_total",
                "Accepted draft tokens after EOS and output-budget clipping.",
            ),
        ] {
            let _ = writeln!(
                text,
                "# HELP flare_speculative_{metric} {help}\n# TYPE flare_speculative_{metric} counter"
            );
            for (batch, widths) in self.speculative.iter().enumerate().skip(1) {
                if widths.iter().all(|counts| counts.rounds.load(Ordering::Relaxed) == 0) {
                    continue;
                }
                for (width, counts) in (1..).zip(widths) {
                    let value = match metric {
                        "rounds_total" => &counts.rounds,
                        "gpu_nanoseconds_total" => &counts.gpu_ns,
                        "emitted_tokens_total" => &counts.emitted,
                        "offered_drafts_total" => &counts.offered,
                        _ => &counts.accepted,
                    }
                    .load(Ordering::Relaxed);
                    let _ = writeln!(
                        text,
                        "flare_speculative_{metric}{{batch=\"{batch}\",width=\"{width}\"}} {value}"
                    );
                }
            }
        }
        metric(
            &mut text,
            "speculative_draft_tokens",
            "gauge",
            "Maximum draft tokens per request in the selected speculative graphs, or zero when disabled.",
            self.speculative_draft_tokens,
        );
        text.push_str("# HELP flare_speculative_drafts_total Draft outcomes by one-based depth and proposal source; accepted counts are clipped at EOS/output budget.\n# TYPE flare_speculative_drafts_total counter\n");
        for (index, outcomes) in self.draft_sources.iter().enumerate() {
            let depth = index + 1;
            let offered = outcomes[0].load(Ordering::Relaxed);
            let accepted = outcomes[1].load(Ordering::Relaxed);
            let _ = writeln!(
                text,
                "flare_speculative_drafts_total{{depth=\"{depth}\",source=\"mtp\",outcome=\"offered\"}} {offered}"
            );
            let _ = writeln!(
                text,
                "flare_speculative_drafts_total{{depth=\"{depth}\",source=\"mtp\",outcome=\"accepted\"}} {accepted}"
            );
        }
        text.push_str("# HELP flare_requests_finished_total Terminal text generations by finish reason.\n# TYPE flare_requests_finished_total counter\n");
        for (reason, label) in FinishReason::LABELS {
            let value = self.finished[reason as usize].load(Ordering::Relaxed);
            let _ = writeln!(
                text,
                "flare_requests_finished_total{{finish_reason=\"{label}\"}} {value}"
            );
        }
        let prefill_tokens = self.prefill_tokens.load(Ordering::Relaxed);
        // The worker records generation before completing directly or handing
        // the request to the response consumer through the staged completion
        // mutex. Acquiring the histogram sum therefore also covers generation.
        let (generated_hist_counts, emitted_tokens) = self.request_generated_tokens.snapshot();
        let generated_tokens = self.generated_tokens.load(Ordering::Relaxed);
        // Both alias families use the same samples, even during a concurrent completion.
        let draft_pos_counts = self.draft_positions();
        let draft_rounds = draft_pos_counts.first().map_or(0, |&(offered, _)| offered);
        let verification_drafts: u64 = draft_pos_counts.iter().map(|p| p.0).sum();
        let accepted_drafts: u64 = draft_pos_counts.iter().map(|p| p.1).sum();
        let verification_rounds = self.verification_rounds.load(Ordering::Relaxed);
        let reused_tokens = self.reused_tokens.load(Ordering::Relaxed);
        let cache_hits = self.cache_hits.load(Ordering::Relaxed);
        let cache_misses = self.cache_misses.load(Ordering::Relaxed);
        let host_reused_tokens = self.host_reused_tokens.load(Ordering::Relaxed);
        let host_hits = self.host_hits.load(Ordering::Relaxed);
        // Reading an outcome pairs this acquire fence with the scheduler's
        // release fence, so lookup totals include at least that admission.
        fence(Ordering::Acquire);
        let cache_lookup_tokens = self.cache_lookup_tokens.load(Ordering::Relaxed);
        let cache_lookups = self.cache_lookups.load(Ordering::Relaxed);
        let host_lookup_tokens = self.host_lookup_tokens.load(Ordering::Relaxed);
        let host_lookups = self.host_lookups.load(Ordering::Relaxed);
        let prompt_tokens_cached = reused_tokens.saturating_add(host_reused_tokens);
        let prompt_tokens_total = prefill_tokens.saturating_add(prompt_tokens_cached);
        if self.speculative_draft_tokens > 0 || draft_rounds > 0 {
            for (name, help, value) in [
                (
                    "vllm:spec_decode_num_drafts_total",
                    "Alias of flare_draft_request_rounds_total for vLLM tooling compatibility.",
                    draft_rounds,
                ),
                (
                    "vllm:spec_decode_num_draft_tokens_total",
                    "Alias of flare_verification_draft_tokens_total for vLLM tooling compatibility.",
                    verification_drafts,
                ),
                (
                    "vllm:spec_decode_num_accepted_tokens_total",
                    "Alias of flare_accepted_draft_tokens_total for vLLM tooling compatibility.",
                    accepted_drafts,
                ),
                (
                    "vllm:spec_decode_num_verified_tokens_total",
                    "Alias of flare_verification_draft_tokens_total for vLLM tooling compatibility.",
                    verification_drafts,
                ),
            ] {
                let _ = writeln!(text, "# HELP {name} {help}\n# TYPE {name} counter\n{name} {value}");
            }
            if !draft_pos_counts.is_empty() {
                text.push_str("# HELP vllm:spec_decode_num_accepted_tokens_per_pos_total Accepted drafts by zero-based position in progressing live request rounds.\n# TYPE vllm:spec_decode_num_accepted_tokens_per_pos_total counter\n");
                for (pos, &(_, accepted)) in draft_pos_counts.iter().enumerate() {
                    let _ = writeln!(
                        text,
                        "vllm:spec_decode_num_accepted_tokens_per_pos_total{{position=\"{pos}\"}} {accepted}"
                    );
                }
            }
        }
        for (name, help, value) in [
            (
                "prefill_tokens_total",
                "Prompt tokens consumed by successful completed prefill work, excluding padding and prefix reuse.",
                prefill_tokens,
            ),
            (
                "prompt_tokens_cached_total",
                "GPU prefix reuse at admission plus host prefix reuse on successful restore (flare_cache_reused_tokens_total + flare_host_cache_reused_tokens_total).",
                prompt_tokens_cached,
            ),
            (
                "prompt_tokens_total",
                "Reuse at admission or restore (flare_prompt_tokens_cached_total) plus completed prefill steps (flare_prefill_tokens_total). Reuse can precede cancellation or fall in a different scrape window. For completed requests see flare_request_prompt_tokens_sum and flare_request_prefill_computed_tokens_sum.",
                prompt_tokens_total,
            ),
            (
                "generated_tokens_total",
                "Model-step tokens clipped at EOS on the GPU, plus host-forced reasoning-close tokens. Includes burst tails skipped after a host stop.",
                generated_tokens,
            ),
            (
                "accepted_draft_tokens_total",
                "Accepted draft tokens from progressing live request rounds, excluding the bonus token.",
                accepted_drafts,
            ),
            (
                "draft_request_rounds_total",
                "Progressing live request rounds offering at least one draft; denominator for mean acceptance length.",
                draft_rounds,
            ),
            (
                "verification_draft_tokens_total",
                "Draft positions allocated for progressing live request rounds, including rejected drafts and excluding padding.",
                verification_drafts,
            ),
            (
                "verification_request_rounds_total",
                "Progressing live decode or verification request rounds, including zero-draft rounds; denominator for mean planned verification depth.",
                verification_rounds,
            ),
            (
                "requests_admitted_total",
                "Requests admitted into a physical model slot.",
                self.admitted.load(Ordering::Relaxed),
            ),
            (
                "requests_completed_total",
                "Served HTTP and Decisions requests whose generation and output validation completed successfully (including explicit token stops), plus direct in-process ModelRuntime::generate* requests whose model generation completed successfully.",
                self.completed.load(Ordering::Relaxed),
            ),
            (
                "reasoning_budget_cuts_total",
                "Requests whose reasoning was closed by their hard token budget.",
                self.reasoning_budget_cuts.load(Ordering::Relaxed),
            ),
            (
                "requests_cancelled_total",
                "Queued, active, or unread served HTTP and Decisions requests cancelled or disconnected before output validation completes (or before model generation completes for direct in-process ModelRuntime::generate* callers).",
                self.cancelled.load(Ordering::Relaxed),
            ),
            (
                "requests_failed_total",
                "Model requests failed by admission, execution, grammar, or output processing.",
                self.failed.load(Ordering::Relaxed),
            ),
            (
                "mixed_grammar_decode_steps_total",
                "Successful decode and speculative submissions containing both grammar-constrained and unconstrained request lanes.",
                self.mixed_grammar_decode_steps.load(Ordering::Relaxed),
            ),
            (
                "cache_lookups_total",
                "GPU prefix lookups at scheduler slot assignment, including readmissions and assignments later rolled back.",
                cache_lookups,
            ),
            (
                "cache_hits_total",
                "Prefix lookups returning a GPU-ready checkpoint.",
                cache_hits,
            ),
            (
                "cache_lookup_tokens_total",
                "Prompt tokens offered by the GPU prefix lookups counted in flare_cache_lookups_total.",
                cache_lookup_tokens,
            ),
            (
                "cache_reused_tokens_total",
                "Tokens covered by checkpoints returned from GPU prefix lookups (disjoint from flare_host_cache_reused_tokens_total).",
                reused_tokens,
            ),
            (
                "snapshot_publications_total",
                "Unique checkpoints made visible after completed GPU writes.",
                self.snapshot_publications.load(Ordering::Relaxed),
            ),
            (
                "message_checkpoints_total",
                "Exact rendered message endpoints retained after completed snapshot copies.",
                self.message_checkpoints.load(Ordering::Relaxed),
            ),
            (
                "prompt_checkpoints_total",
                "Exact prompt endpoints retained after completed snapshot copies.",
                self.prompt_checkpoints.load(Ordering::Relaxed),
            ),
            (
                "snapshot_evictions_total",
                "Checkpoints logically evicted; GPU retirement may still be pending.",
                self.snapshot_evictions.load(Ordering::Relaxed),
            ),
            (
                "preemptions_total",
                "KV page preemptions initiated, including repeat preemptions of a request.",
                self.preemptions.load(Ordering::Relaxed),
            ),
            (
                "device_kv_pages_demoted_total",
                "Idle checkpoint KV pages migrated from device memory (VRAM) to host-backed CUDA VMM.",
                self.device_pages_demoted.load(Ordering::Relaxed),
            ),
            (
                "device_kv_pages_promoted_total",
                "Prefix-hit checkpoint KV pages promoted from host-backed CUDA VMM back into device memory (VRAM).",
                self.device_pages_promoted.load(Ordering::Relaxed),
            ),
            (
                "host_cache_lookups_total",
                "Host prefix store lookups above the GPU checkpoint during admission.",
                host_lookups,
            ),
            (
                "host_cache_lookup_tokens_total",
                "Prompt tokens beyond each admitted request's resident GPU prefix offered to host prefix lookups; flare_host_cache_reused_tokens_total counts the tokens restored.",
                host_lookup_tokens,
            ),
            (
                "host_cache_hits_total",
                "Requests attached to a successfully restored host prefix.",
                host_hits,
            ),
            (
                "host_cache_reused_tokens_total",
                "Successfully restored tokens beyond each request's admission GPU prefix (disjoint from flare_cache_reused_tokens_total).",
                host_reused_tokens,
            ),
            (
                "host_cache_row_refills_total",
                "Compacted endpoints restored by complete record replacement.",
                self.host_row_refills.load(Ordering::Relaxed),
            ),
            (
                "host_cache_reoffer_calls_total",
                "Store calls for reoffered publications.",
                self.host_reoffer_calls.load(Ordering::Relaxed),
            ),
            (
                "host_cache_reoffer_present_total",
                "Reoffered publication calls answered PRESENT.",
                self.host_reoffer_present.load(Ordering::Relaxed),
            ),
            (
                "host_cache_retry_success_total",
                "Deferred publications admitted or found present after resource progress.",
                self.host_retry_success.load(Ordering::Relaxed),
            ),
            (
                "host_cache_stored_total",
                "Published checkpoints whose copy to the host store completed.",
                self.host_stored.load(Ordering::Relaxed),
            ),
            (
                "host_cache_store_skipped_total",
                "Published checkpoints the host store did not copy: already present, in flight, or no free slabs.",
                self.host_store_skipped.load(Ordering::Relaxed),
            ),
            (
                "host_cache_store_failed_total",
                "Host store copy-outs that failed after draining their transfers.",
                self.host_store_failed.load(Ordering::Relaxed),
            ),
            (
                "host_cache_fetched_total",
                "Host store chains restored into GPU pages and rows.",
                self.host_fetched.load(Ordering::Relaxed),
            ),
            (
                "host_cache_fetch_failed_total",
                "Host store restores that failed; their requests were re-admitted without the host store.",
                self.host_fetch_failed.load(Ordering::Relaxed),
            ),
            (
                "host_cache_bytes_out_total",
                "Bytes copied from GPU checkpoints to the host store.",
                self.host_bytes_out.load(Ordering::Relaxed),
            ),
            (
                "host_cache_bytes_in_total",
                "Bytes copied from the host store into GPU pages and rows.",
                self.host_bytes_in.load(Ordering::Relaxed),
            ),
            (
                "graph_padding_tokens_total",
                "Unused target-model forward token positions across completed progressing sampling CUDA graphs.",
                self.graph_padding_tokens.load(Ordering::Relaxed),
            ),
            (
                "generated_images_total",
                "Completed diffusion image outputs emitted by diffusion_decode.",
                self.generated_images.load(Ordering::Relaxed),
            ),
            (
                "generated_image_previews_total",
                "Intermediate partial_images preview frames emitted during diffusion denoising.",
                self.generated_image_previews.load(Ordering::Relaxed),
            ),
            (
                "generated_videos_total",
                "Completed diffusion video clips emitted by diffusion_decode.",
                self.generated_videos.load(Ordering::Relaxed),
            ),
            (
                "generated_video_frames_total",
                "Encoded video frames across completed diffusion video clips.",
                self.generated_video_frames.load(Ordering::Relaxed),
            ),
        ] {
            metric(&mut text, name, "counter", help, value);
        }
        metric(
            &mut text,
            "cache_misses_total",
            "counter",
            "Prefix lookups without a GPU-ready checkpoint.",
            cache_misses,
        );
        text.push_str("# HELP flare_graph_launches_total Successful native CUDA graph submissions.\n# TYPE flare_graph_launches_total counter\n");
        for (kind, count) in [
            "init",
            "restore",
            "resume",
            "prefill",
            "decode",
            "vision",
            "snapshot",
            "speculative",
            "mixed",
            "diffusion_encode",
            "diffusion_denoise",
            "diffusion_decode",
            "audio_encode",
            "encode",
        ]
        .into_iter()
        .zip(&self.launches)
        {
            let _ = writeln!(
                text,
                "flare_graph_launches_total{{kind=\"{kind}\"}} {}",
                count.load(Ordering::Relaxed)
            );
        }
        for (histogram, name, help) in [
            (
                &self.request_e2e,
                "request_e2e_seconds",
                "Server-side generation admission to the completed response of a successful HTTP or WebSocket generation request.",
            ),
            (
                &self.request_queue,
                "request_queue_seconds",
                "Model-scheduler arrival to the first model step that includes the request after any requeue before token generation, for completed requests.",
            ),
            (
                &self.request_prefill,
                "request_prefill_seconds",
                "First model step that includes the request to its first committed generated token, for completed requests.",
            ),
            (
                &self.request_decode,
                "request_decode_seconds",
                "First to last committed generated token, for completed requests whose first token was followed by another committing step.",
            ),
            (
                &self.request_inference,
                "request_inference_seconds",
                "First model step that includes the request to its last committed generated token, for completed requests.",
            ),
            (
                &self.time_to_first_token,
                "time_to_first_token_seconds",
                "Model-scheduler arrival to the first committed generated token, for completed requests.",
            ),
            (
                &self.time_to_first_response,
                "time_to_first_response_seconds",
                "Server-side generation admission to the first offered answer or reasoning text on HTTP or WebSocket.",
            ),
        ] {
            histogram.render(&mut text, name, help, &REQUEST_SECONDS);
        }
        for (histogram, name, help) in [
            (
                &self.time_per_output_token,
                "time_per_output_token_seconds",
                "Decode time divided by generated tokens after the first, excluding forced reasoning-close tokens, for completed requests whose first token was followed by another committing step.",
            ),
            (
                &self.inter_token_latency,
                "inter_token_latency_seconds",
                "Interval between successive model steps that committed generated tokens for a request, observed once per step after the first, for completed requests.",
            ),
        ] {
            histogram.render(&mut text, name, help, &TOKEN_SECONDS);
        }
        for (histogram, name, help) in [
            (
                &self.request_prompt_tokens,
                "request_prompt_tokens",
                "Prompt tokens per completed request, including tokens reused from the prefix cache.",
            ),
            (
                &self.request_prefill_computed_tokens,
                "request_prefill_computed_tokens",
                "Prompt tokens per completed request minus the tokens GPU or host prefix reuse supplied at its first admission.",
            ),
            (
                &self.request_max_tokens,
                "request_max_tokens",
                "Output token limit of each completed request: the client's limit, else the server default capped by the remaining context.",
            ),
            (
                &self.request_max_choice_generated_tokens,
                "request_max_choice_generated_tokens",
                "Largest generated-token count among the delivered choices of one prompt, for successful HTTP or WebSocket generation responses.",
            ),
        ] {
            histogram.render(&mut text, name, help, &TOKEN_COUNTS);
        }
        self.admission_gpu_prefix_tokens.render(
            &mut text,
            "admission_gpu_prefix_tokens",
            "GPU-resident prefix tokens at first text admission with a cache lookup, before any host restore. Zero denotes a miss.",
            &GPU_PREFIX_TOKENS,
        );
        Histogram::render_snapshot(
            &mut text,
            "request_generated_tokens",
            "Generated tokens per completed request, including EOS and tokens withheld by text stops.",
            &TOKEN_COUNTS,
            generated_hist_counts,
            emitted_tokens,
        );
        metric(
            &mut text,
            "emitted_tokens_total",
            "counter",
            "Sum of usage.completion_tokens for completed text generations (flare_request_generated_tokens_sum). Excludes in-flight, cancelled (including parallel_tool_calls: false worker cancellations) and failed requests, and burst tails skipped after a host stop or TMLv0 frame guard.",
            emitted_tokens,
        );
        self.request_choices.render(
            &mut text,
            "request_choices",
            "Choices (the n parameter) per prompt in successful HTTP or WebSocket generation responses, excluding choices cancelled by the parallel-tool-call limit.",
            &CHOICE_COUNTS,
        );
        self.request_preemptions.render(
            &mut text,
            "request_preemptions",
            "Times each completed request was preempted and readmitted.",
            &PREEMPTION_COUNTS,
        );
        self.model_step_tokens.render(
            &mut text,
            "model_step_tokens",
            "Prompt tokens computed plus generated tokens committed by each completed text-model step.",
            &TOKEN_COUNTS,
        );
        self.model_step_requests.render(
            &mut text,
            "model_step_requests",
            "Distinct active request lanes that computed prompt tokens or committed generated tokens in each completed text-model step.",
            &STEP_REQUEST_COUNTS,
        );
        for (histogram, name, help) in [
            (
                &self.audio_input_duration,
                "audio_input_duration_seconds",
                "Decoded and resampled input audio duration in seconds across audio transcriptions, translations, chat input_audio, and speech voice references.",
            ),
            (
                &self.time_to_first_audio,
                "time_to_first_audio_seconds",
                "Server-side /v1/audio/speech generation admission to the first offered audio chunk or completed buffered payload.",
            ),
            (
                &self.audio_speech_e2e,
                "audio_speech_e2e_seconds",
                "Server-side /v1/audio/speech generation admission to completed audio response delivery.",
            ),
            (
                &self.audio_output_duration,
                "audio_output_duration_seconds",
                "Synthesized output audio duration in seconds for completed /v1/audio/speech responses.",
            ),
            (
                &self.diffusion_queue,
                "diffusion_queue_seconds",
                "Diffusion arrival to first submitted graph step for completed diffusion generations.",
            ),
            (
                &self.diffusion_inference,
                "diffusion_inference_seconds",
                "First submitted graph step to completed diffusion_decode output for completed diffusion generations.",
            ),
            (
                &self.diffusion_e2e,
                "diffusion_e2e_seconds",
                "Diffusion arrival to completed diffusion_decode output for completed diffusion generations.",
            ),
            (
                &self.diffusion_decode,
                "diffusion_decode_seconds",
                "Rank-max GPU execution duration of the terminal diffusion_decode graph for completed diffusion generations.",
            ),
        ] {
            histogram.render(&mut text, name, help, &REQUEST_SECONDS);
        }
        self.audio_speech_rtf.render(
            &mut text,
            "audio_speech_rtf",
            "Server-side /v1/audio/speech processing duration divided by synthesized audio duration (< 1 denotes faster than real time).",
            &AUDIO_RTF,
        );
        self.audio_stream_underrun.render(
            &mut text,
            "audio_stream_underrun_seconds",
            "Cumulative simulated client audio playback buffer deficit across completed multi-chunk streaming /v1/audio/speech responses (bucket le=\"0\" counts zero-underrun streams).",
            &UNDERRUN_SECONDS,
        );
        self.diffusion_denoise_step.render(
            &mut text,
            "diffusion_denoise_step_seconds",
            "Mean rank-max GPU execution duration per completed diffusion_denoise step for completed diffusion generations.",
            &TOKEN_SECONDS,
        );
        self.diffusion_steps.render(
            &mut text,
            "diffusion_steps",
            "Completed denoising steps per completed diffusion generation.",
            &DIFFUSION_STEP_COUNTS,
        );
        self.video_mux.render(
            &mut text,
            "video_mux_seconds",
            "Wall-clock MP4 container muxing and persistence duration for completed /v1/videos jobs.",
            &TOKEN_SECONDS,
        );
        let _ = writeln!(
            text,
            "# HELP flare_admission_rejections_total Generation requests rejected because a queue limit was full.\n# TYPE flare_admission_rejections_total counter"
        );
        for limit in AdmissionLimit::ALL {
            let reason = limit.reason();
            let count = &self.admission_rejections[limit as usize];
            let _ = writeln!(
                text,
                "flare_admission_rejections_total{{reason=\"{reason}\"}} {}",
                count.load(Ordering::Relaxed)
            );
        }
        let parked_and_swapped = self.parked_and_swapped.load(Ordering::Relaxed);
        let parked = parked_and_swapped >> 32;
        let swapped = parked_and_swapped & 0xffff_ffff;
        for (name, help, value) in [
            (
                "constrained_max_inflight",
                "Maximum outstanding executor frames immediately after a successful grammar-constrained graph submission; zero until the first such submission.",
                &self.constrained_max_inflight,
            ),
            (
                "active_requests",
                "Physical model slots with a live request (decrements when the scheduler retires the slot on generation completion, before HTTP response delivery drops its ingress permit; see flare_http_inflight_requests).",
                &self.active_requests,
            ),
            (
                "free_request_slots",
                "Request slots available for admission.",
                &self.free_slots,
            ),
            (
                "retiring_request_slots",
                "Cancelled slots waiting for GPU completion.",
                &self.retiring_slots,
            ),
            (
                "free_kv_pages",
                "KV pages reusable after completed GPU fences.",
                &self.free_pages,
            ),
            (
                "free_device_kv_pages",
                "Free KV pages in the device-VRAM tier [0..device_pages) reusable after completed GPU fences.",
                &self.free_device_pages,
            ),
            (
                "free_host_kv_pages",
                "Free KV pages in the host-extended tier [device_pages..total_pages) (unpinned planes in host VMM; pin_in_device planes remain in VRAM) reusable after completed GPU fences.",
                &self.free_host_pages,
            ),
            (
                "snapshot_capacity",
                "Prepared snapshot slot capacity.",
                &self.snapshot_capacity,
            ),
            (
                "free_snapshots",
                "Unowned snapshot slots; shared backing may be held by KV pages.",
                &self.free_snapshots,
            ),
            (
                "snapshot_backing_pages",
                "KV page ids excluded by owned snapshots, including pending GPU retirement.",
                &self.snapshot_backing_pages,
            ),
            (
                "cached_checkpoints",
                "GPU-ready immutable checkpoints.",
                &self.cached_checkpoints,
            ),
            (
                "pending_requests",
                "Requests waiting inside the model scheduler for first admission, excluding its ingress channel.",
                &self.pending,
            ),
            (
                "host_cache_outbound_in_flight",
                "Host store copy-outs in progress.",
                &self.host_outbound_in_flight,
            ),
            (
                "host_cache_parked_records",
                "Complete DRAM records waiting for a disk write.",
                &self.host_parked,
            ),
            (
                "host_cache_inbound_in_flight",
                "Host store restores in progress.",
                &self.host_inbound_in_flight,
            ),
            (
                "host_cache_inbound_waiting",
                "Admitted requests waiting for a host store restore.",
                &self.host_inbound_waiting,
            ),
            (
                "host_cache_slots_in_use",
                "Allocated host checkpoint and intake slots.",
                &self.host_slots[0],
            ),
            (
                "host_cache_slots_total",
                "Host checkpoint slot capacity, including intake.",
                &self.host_slots[1],
            ),
            (
                "host_cache_intake_slots",
                "Slots reserved for automatic host checkpoint intake.",
                &self.host_slots[2],
            ),
            (
                "host_cache_memory_records",
                "Checkpoint records resident in the host store's registered memory.",
                &self.host_memory_records,
            ),
            (
                "host_cache_memory_bytes",
                "Bytes of records resident in the host store's registered memory.",
                &self.host_memory_bytes,
            ),
            (
                "host_cache_disk_records",
                "Ready indexed checkpoint records in the host store's record directory.",
                &self.host_disk_records,
            ),
            (
                "host_cache_disk_bytes",
                "Logical bytes of ready indexed checkpoint records in the host store's record directory.",
                &self.host_disk_bytes,
            ),
            (
                "host_cache_disk_reserved_records",
                "Uncommitted checkpoint records reserved against the disk cache budget.",
                &self.host_disk_reserved_records,
            ),
            (
                "host_cache_disk_reserved_bytes",
                "Disk cache budget bytes reserved for uncommitted checkpoint records.",
                &self.host_disk_reserved_bytes,
            ),
            (
                "host_cache_outbound_bytes_per_second",
                "Measured copy-out rate of the host store's most recent transfers.",
                &self.host_outbound_rate,
            ),
            (
                "host_cache_inbound_bytes_per_second",
                "Measured restore rate of the host store's most recent transfers.",
                &self.host_inbound_rate,
            ),
        ] {
            metric(
                &mut text,
                name,
                "gauge",
                help,
                value.load(Ordering::Relaxed),
            );
        }
        metric(
            &mut text,
            "swapped_requests",
            "gauge",
            "Requests waiting for readmission after KV page preemption.",
            swapped,
        );
        metric(
            &mut text,
            "parked_requests",
            "gauge",
            "Requests waiting inside the model scheduler for readmission after a preemption, a reasoning budget cut, a speculative-grammar transition, a TML frame guard transition, or a host-store restore that failed or was retried. Includes flare_swapped_requests as its KV-page preemption subset.",
            parked,
        );
        if self.host_pool_rates_present.load(Ordering::Acquire) {
            let _ = writeln!(
                text,
                "# HELP flare_host_cache_pool_inbound_bytes_per_second Pool restore rate estimate used for source ranking."
            );
            let _ = writeln!(
                text,
                "# TYPE flare_host_cache_pool_inbound_bytes_per_second gauge"
            );
            for ((_, level), value) in flare_selene::levels::POOL_LEVELS
                .iter()
                .zip(&self.host_pool_inbound_rates)
            {
                let _ = writeln!(
                    text,
                    "flare_host_cache_pool_inbound_bytes_per_second{{level=\"{level}\"}} {}",
                    value.load(Ordering::Relaxed)
                );
            }
        }
        let (cached_pages, cached_pages_pinned, cached_pages_idle) = self.load_cached_pages();
        for (name, help, value) in [
            (
                "total_kv_pages",
                "Total pages in the per-rank KV pool before checkpoint retention.",
                self.total_pages,
            ),
            (
                "device_kv_pages",
                "Cluster-wide minimum device-VRAM KV page boundary in the per-rank KV pool (pages in [0..device_pages) with all planes in VRAM on every rank).",
                self.device_pages,
            ),
            (
                "host_kv_pages",
                "KV pages in the host-extended tier [device_pages..total_pages) (unpinned planes backed by host VMM on at least one rank; pin_in_device planes remain in VRAM).",
                self.total_pages.saturating_sub(self.device_pages),
            ),
            (
                "kv_page_tokens",
                "Logical history tokens per KV page, including compressed storage.",
                self.page_tokens,
            ),
            (
                "decode_weight_bytes",
                "Bytes of weights one decode step reads for one request, as the core declares; zero when undeclared.",
                self.decode_weight_bytes,
            ),
            (
                "total_kv_tokens",
                "Logical token capacity of the per-rank KV pool before checkpoint retention.",
                self.total_pages.saturating_mul(self.page_tokens),
            ),
            (
                "free_kv_tokens",
                "Logical token capacity of KV pages reusable after completed GPU fences.",
                self.free_pages
                    .load(Ordering::Relaxed)
                    .saturating_mul(self.page_tokens),
            ),
            (
                "cached_kv_pages",
                "Pages owned by immutable checkpoints.",
                cached_pages,
            ),
            (
                "cached_kv_pages_pinned",
                "Pages owned by immutable checkpoints with at least one pin.",
                cached_pages_pinned,
            ),
            (
                "cached_kv_pages_idle",
                "Pages owned by immutable checkpoints with zero pins.",
                cached_pages_idle,
            ),
            (
                "cached_kv_tokens",
                "Logical token capacity of pages owned by immutable checkpoints.",
                cached_pages.saturating_mul(self.page_tokens),
            ),
        ] {
            metric(&mut text, name, "gauge", help, value);
        }
        // Load once so request_kv_pages, request_kv_tokens, reserved_kv_pages,
        // and kv_cache_usage_ratio agree atomically within one scrape.
        let (request_kv_pages, reserved_kv_pages) = self.load_request_and_reserved_pages();
        for (name, help, value) in [
            (
                "request_kv_pages",
                "Distinct KV pages currently held by active requests (private pages, active inbound restore destination pages, and deduplicated shared prefix pages; excludes reserved pages).",
                request_kv_pages,
            ),
            (
                "request_kv_tokens",
                "Logical token capacity of KV pages currently held by active requests (flare_request_kv_pages * page_tokens).",
                request_kv_pages.saturating_mul(self.page_tokens),
            ),
            (
                "reserved_kv_pages",
                "KV pages reserved for active requests' upcoming prefill, decode, and draft writes (not yet held by a request and not in flare_cached_kv_pages).",
                reserved_kv_pages,
            ),
        ] {
            metric(&mut text, name, "gauge", help, value);
        }
        let kv_usage_ratio = if self.total_pages == 0 {
            0.0
        } else {
            (request_kv_pages.saturating_add(reserved_kv_pages) as f64 / self.total_pages as f64)
                .clamp(0.0, 1.0)
        };
        metric(
            &mut text,
            "kv_cache_usage_ratio",
            "gauge",
            "Fraction of total KV pool pages held or reserved by active requests ((flare_request_kv_pages + flare_reserved_kv_pages) / flare_total_kv_pages).",
            kv_usage_ratio,
        );
        text
    }
}

pub(super) fn metric(
    text: &mut String,
    name: &str,
    kind: &str,
    help: &str,
    value: impl std::fmt::Display,
) {
    let _ = writeln!(
        text,
        "# HELP flare_{name} {help}\n# TYPE flare_{name} {kind}\nflare_{name} {value}"
    );
}

fn escape_prometheus_label(value: &str) -> String {
    let mut escaped = String::with_capacity(value.len());
    for ch in value.chars() {
        match ch {
            '\\' => escaped.push_str("\\\\"),
            '"' => escaped.push_str("\\\""),
            '\n' => escaped.push_str("\\n"),
            _ => escaped.push(ch),
        }
    }
    escaped
}

fn render_persistent_worker_metrics(
    text: &mut String,
    worker: &crate::execution::PersistentWorkerSnapshot,
) {
    let label = escape_prometheus_label(&worker.name);
    let active = u8::from(worker.state.is_active());
    let _ = writeln!(
        text,
        "# HELP flare_persistent_worker_active Whether the core's persistent GPU worker is actively running (1) or not (0).\n\
         # TYPE flare_persistent_worker_active gauge\n\
         flare_persistent_worker_active{{worker=\"{label}\"}} {active}\n\
         # HELP flare_persistent_worker_sm_count Streaming multiprocessors partitioned for the persistent GPU worker.\n\
         # TYPE flare_persistent_worker_sm_count gauge\n\
         flare_persistent_worker_sm_count{{worker=\"{label}\"}} {}",
        worker.worker_sm_count
    );
    if !worker.counters.is_empty() {
        text.push_str(
            "# HELP flare_persistent_worker_counter Raw 64-bit counter values reported by the persistent worker in mapped-host memory.\n\
             # TYPE flare_persistent_worker_counter gauge\n",
        );
        for (index, value) in worker.counters.iter().enumerate() {
            let _ = writeln!(
                text,
                "flare_persistent_worker_counter{{worker=\"{label}\",index=\"{index}\"}} {value}"
            );
        }
    }
}

#[cfg(feature = "runtime-core")]
fn render_async_transfer_metrics(
    text: &mut String,
    channels: &[std::sync::Arc<crate::async_transfer::AsyncTransferRuntime>],
) {
    let snapshots: Vec<_> = channels.iter().map(|c| c.snapshot()).collect();
    render_async_transfer_snapshots(text, &snapshots);
}

#[cfg(feature = "runtime-core")]
fn render_async_transfer_snapshots(
    text: &mut String,
    snapshots: &[crate::async_transfer::AsyncTransferSnapshot],
) {
    text.push_str(
        "# HELP flare_async_transfer_device_pool_bytes Mapped device pool capacity in bytes.\n\
         # TYPE flare_async_transfer_device_pool_bytes gauge\n\
         # HELP flare_async_transfer_host_pool_bytes Mapped pinned host pool capacity in bytes.\n\
         # TYPE flare_async_transfer_host_pool_bytes gauge\n\
         # HELP flare_async_transfer_submitted_cmds_total Validated commands enqueued on the channel.\n\
         # TYPE flare_async_transfer_submitted_cmds_total counter\n\
         # HELP flare_async_transfer_completed_cmds_total Completed commands on the channel.\n\
         # TYPE flare_async_transfer_completed_cmds_total counter\n\
         # HELP flare_async_transfer_canceled_cmds_total Canceled commands on the channel.\n\
         # TYPE flare_async_transfer_canceled_cmds_total counter\n\
         # HELP flare_async_transfer_rejected_cmds_total Rejected commands on the channel.\n\
         # TYPE flare_async_transfer_rejected_cmds_total counter\n\
         # HELP flare_async_transfer_bytes_disk_to_host_total Total direct-IO bytes read from storage into host pool.\n\
         # TYPE flare_async_transfer_bytes_disk_to_host_total counter\n\
         # HELP flare_async_transfer_bytes_host_to_dev_total Total Copy Engine bytes copied from host pool into device pool.\n\
         # TYPE flare_async_transfer_bytes_host_to_dev_total counter\n\
         # HELP flare_async_transfer_bytes_disk_to_dev_total Total fused direct-IO plus Copy Engine bytes transferred to device pool.\n\
         # TYPE flare_async_transfer_bytes_disk_to_dev_total counter\n\
         # HELP flare_async_transfer_last_error Most recent non-zero async transfer error code (0 when error-free).\n\
         # TYPE flare_async_transfer_last_error gauge\n",
    );
    for s in snapshots {
        let rank = s.rank;
        let label = escape_prometheus_label(&s.name);
        let _ = writeln!(
            text,
            "flare_async_transfer_device_pool_bytes{{channel=\"{label}\",rank=\"{rank}\"}} {}\n\
             flare_async_transfer_host_pool_bytes{{channel=\"{label}\",rank=\"{rank}\"}} {}\n\
             flare_async_transfer_submitted_cmds_total{{channel=\"{label}\",rank=\"{rank}\"}} {}\n\
             flare_async_transfer_completed_cmds_total{{channel=\"{label}\",rank=\"{rank}\"}} {}\n\
             flare_async_transfer_canceled_cmds_total{{channel=\"{label}\",rank=\"{rank}\"}} {}\n\
             flare_async_transfer_rejected_cmds_total{{channel=\"{label}\",rank=\"{rank}\"}} {}\n\
             flare_async_transfer_bytes_disk_to_host_total{{channel=\"{label}\",rank=\"{rank}\"}} {}\n\
             flare_async_transfer_bytes_host_to_dev_total{{channel=\"{label}\",rank=\"{rank}\"}} {}\n\
             flare_async_transfer_bytes_disk_to_dev_total{{channel=\"{label}\",rank=\"{rank}\"}} {}\n\
             flare_async_transfer_last_error{{channel=\"{label}\",rank=\"{rank}\"}} {}",
            s.device_pool_bytes,
            s.host_pool_bytes,
            s.submitted_cmds,
            s.completed_cmds,
            s.canceled_cmds,
            s.rejected_cmds,
            s.bytes_disk_to_host,
            s.bytes_host_to_dev,
            s.bytes_disk_to_dev,
            s.last_error,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(feature = "runtime-core")]
    #[test]
    fn async_transfer_metrics_label_true_rank_ids_not_flat_vector_indices() {
        use crate::async_transfer::{AsyncTransferSnapshot, ChannelState};

        let make = |name: &str, rank: usize, submitted: u64| AsyncTransferSnapshot {
            name: name.into(),
            rank,
            state: ChannelState::Running,
            device_pool_bytes: 1024,
            host_pool_bytes: 2048,
            extent_count: 4,
            submitted_cmds: submitted,
            completed_cmds: submitted,
            canceled_cmds: 0,
            rejected_cmds: 0,
            bytes_disk_to_host: 0,
            bytes_host_to_dev: 0,
            bytes_disk_to_dev: 0,
            last_error: 0,
        };
        let snapshots = vec![
            make("experts_a", 0, 11),
            make("experts_b", 0, 22),
            make("experts_a", 3, 33),
        ];
        let mut text = String::new();
        render_async_transfer_snapshots(&mut text, &snapshots);
        assert!(text.contains(
            "flare_async_transfer_submitted_cmds_total{channel=\"experts_a\",rank=\"0\"} 11\n"
        ));
        assert!(text.contains(
            "flare_async_transfer_submitted_cmds_total{channel=\"experts_b\",rank=\"0\"} 22\n"
        ));
        assert!(text.contains(
            "flare_async_transfer_submitted_cmds_total{channel=\"experts_a\",rank=\"3\"} 33\n"
        ));
        assert!(!text.contains("rank=\"1\""));
        assert!(!text.contains("rank=\"2\""));
    }

    #[test]
    fn request_histograms_bucket_completed_request_timings() {
        let metrics = Metrics::new(0, 0, 0, 16);
        let mut record = RequestRecord {
            max_tokens: 256,
            preemptions: 1,
            ..Default::default()
        };
        record.times.first_scheduled_ns = Some(1_250_000_000);
        // Three committing steps: the first token, then a step committing several
        // tokens and a final step, which add two inter-token intervals.
        for now_ns in [1_750_000_000, 2_000_000_000, 2_750_000_000] {
            record.tokens_committed(now_ns);
        }
        metrics.request_completed(
            1_000_000_000,
            &record,
            CompletedRequest {
                prompt_tokens: 3000,
                reused_prompt_tokens: 1000,
                generated_tokens: 101,
            },
        );
        let text = metrics.render();
        for expected in [
            "flare_request_queue_seconds_bucket{le=\"0.25\"} 1",
            "flare_request_queue_seconds_bucket{le=\"0.1\"} 0",
            "flare_request_prefill_seconds_bucket{le=\"0.5\"} 1",
            "flare_request_decode_seconds_sum 1",
            "flare_request_inference_seconds_bucket{le=\"2.5\"} 1",
            "flare_request_inference_seconds_bucket{le=\"1\"} 0",
            "flare_request_inference_seconds_sum 1.5",
            "flare_time_to_first_token_seconds_bucket{le=\"1\"} 1",
            "flare_time_to_first_token_seconds_bucket{le=\"0.5\"} 0",
            "flare_time_per_output_token_seconds_bucket{le=\"0.01\"} 1",
            "flare_time_per_output_token_seconds_bucket{le=\"0.0075\"} 0",
            "flare_inter_token_latency_seconds_bucket{le=\"0.3\"} 1",
            "flare_inter_token_latency_seconds_bucket{le=\"1\"} 2",
            "flare_inter_token_latency_seconds_sum 1",
            "flare_inter_token_latency_seconds_count 2",
            "flare_request_prompt_tokens_bucket{le=\"4096\"} 1",
            "flare_request_prompt_tokens_bucket{le=\"2048\"} 0",
            "flare_request_prefill_computed_tokens_bucket{le=\"2048\"} 1",
            "flare_request_prefill_computed_tokens_bucket{le=\"1024\"} 0",
            "flare_request_prefill_computed_tokens_sum 2000",
            "flare_request_generated_tokens_bucket{le=\"128\"} 1",
            "flare_request_generated_tokens_bucket{le=\"64\"} 0",
            "flare_request_max_tokens_sum 256",
            "flare_request_preemptions_bucket{le=\"0\"} 0",
            "flare_request_preemptions_bucket{le=\"1\"} 1",
        ] {
            assert!(
                text.contains(&format!("\n{expected}\n")),
                "missing {expected}"
            );
        }
    }

    #[test]
    fn zero_token_completion_enters_only_token_count_and_preemption_histograms() {
        let metrics = Metrics::new(0, 0, 0, 16);
        // A zero-token completion reaches no model step and commits no token.
        metrics.request_completed(
            1_000_000_000,
            &RequestRecord::default(),
            CompletedRequest {
                prompt_tokens: 3000,
                reused_prompt_tokens: 0,
                generated_tokens: 0,
            },
        );
        let text = metrics.render();
        for expected in [
            "flare_request_queue_seconds_count 0",
            "flare_request_prefill_seconds_count 0",
            "flare_request_inference_seconds_count 0",
            "flare_time_to_first_token_seconds_count 0",
            "flare_request_decode_seconds_count 0",
            "flare_time_per_output_token_seconds_count 0",
            "flare_inter_token_latency_seconds_count 0",
            "flare_request_max_tokens_count 0",
            "flare_request_prompt_tokens_count 1",
            "flare_request_prefill_computed_tokens_sum 3000",
            "flare_request_generated_tokens_bucket{le=\"1\"} 1",
            "flare_request_generated_tokens_sum 0",
            "flare_request_preemptions_bucket{le=\"0\"} 1",
        ] {
            assert!(
                text.contains(&format!("\n{expected}\n")),
                "missing {expected}"
            );
        }
    }

    #[test]
    fn a_token_without_a_following_committing_step_records_no_decode() {
        let metrics = Metrics::new(0, 0, 0, 16);
        let mut record = RequestRecord::default();
        record.times.first_scheduled_ns = Some(1_000_000_000);
        // One model step commits the first token; a host-forced reasoning close
        // then counts a second token without running a step.
        record.tokens_committed(1_500_000_000);
        metrics.request_completed(
            900_000_000,
            &record,
            CompletedRequest {
                prompt_tokens: 10,
                reused_prompt_tokens: 0,
                generated_tokens: 2,
            },
        );
        let text = metrics.render();
        for expected in [
            "flare_request_decode_seconds_count 0",
            "flare_time_per_output_token_seconds_count 0",
            "flare_inter_token_latency_seconds_count 0",
            "flare_time_to_first_token_seconds_count 1",
            "flare_request_inference_seconds_count 1",
        ] {
            assert!(
                text.contains(&format!("\n{expected}\n")),
                "missing {expected}"
            );
        }
    }

    #[test]
    fn parked_and_swapped_gauges_stay_consistent_across_guard_drops() {
        let metrics = Metrics::new(0, 0, 0, 16);
        let gauges = |text: &str| {
            let value = |name: &str| {
                text.lines()
                    .find_map(|line| line.strip_prefix(&format!("flare_{name} ")))
                    .unwrap()
                    .parse::<u64>()
                    .unwrap()
            };
            (value("parked_requests"), value("swapped_requests"))
        };
        let parked = metrics.park_request(false);
        let (parked_count, swapped_count) = gauges(&metrics.render());
        assert_eq!((parked_count, swapped_count), (1, 0));
        let swapped = metrics.park_request(true);
        let (parked_count, swapped_count) = gauges(&metrics.render());
        assert_eq!((parked_count, swapped_count), (2, 1));
        assert!(swapped_count <= parked_count);
        drop(swapped);
        assert_eq!(gauges(&metrics.render()), (1, 0));
        drop(parked);
        assert_eq!(gauges(&metrics.render()), (0, 0));
    }

    #[test]
    fn forced_reasoning_close_tokens_are_excluded_from_tpot_denominator() {
        let metrics = Metrics::new(0, 0, 0, 16);
        let mut record = RequestRecord {
            forced_tokens: 2,
            ..Default::default()
        };
        record.tokens_committed(1_000_000_000);
        record.tokens_committed(3_000_000_000);
        metrics.request_completed(
            0,
            &record,
            CompletedRequest {
                prompt_tokens: 10,
                reused_prompt_tokens: 0,
                generated_tokens: 5,
            },
        );
        let text = metrics.render();
        for expected in [
            "flare_request_decode_seconds_sum 2",
            "flare_time_per_output_token_seconds_sum 1",
            "flare_time_per_output_token_seconds_bucket{le=\"0.5\"} 0",
            "flare_time_per_output_token_seconds_bucket{le=\"1\"} 1",
            "flare_request_generated_tokens_sum 5",
            "flare_request_generated_tokens_bucket{le=\"8\"} 1",
        ] {
            assert!(
                text.contains(&format!("\n{expected}\n")),
                "missing {expected}"
            );
        }
    }

    #[test]
    fn same_tick_committing_steps_record_zero_decode_and_tpot_samples() {
        let metrics = Metrics::new(0, 0, 0, 16);
        let mut record = RequestRecord::default();
        record.tokens_committed(1_000_000_000);
        record.tokens_committed(1_000_000_000);
        assert_eq!(record.times.first_token_ns, Some(record.times.last_token_ns));
        assert_eq!(record.inter_token.counts.iter().sum::<u32>(), 1);
        metrics.request_completed(
            0,
            &record,
            CompletedRequest {
                prompt_tokens: 4,
                reused_prompt_tokens: 0,
                generated_tokens: 3,
            },
        );
        let text = metrics.render();
        for expected in [
            "flare_request_decode_seconds_count 1",
            "flare_request_decode_seconds_sum 0",
            "flare_request_decode_seconds_bucket{le=\"0.001\"} 1",
            "flare_time_per_output_token_seconds_count 1",
            "flare_time_per_output_token_seconds_sum 0",
            "flare_time_per_output_token_seconds_bucket{le=\"0.001\"} 1",
        ] {
            assert!(
                text.contains(&format!("\n{expected}\n")),
                "missing {expected}"
            );
        }
    }

    #[test]
    fn per_request_inter_token_buckets_match_direct_observation() {
        let intervals = [750_000u64, 3_000_000, 60_000_000, 900_000_000, 5_000_000_000];
        let metrics = Metrics::new(0, 0, 0, 16);
        let mut record = RequestRecord::default();
        let mut now = 1_000_000_000u64;
        record.tokens_committed(now);
        for interval in intervals {
            now += interval;
            record.tokens_committed(now);
        }
        metrics.request_completed(
            0,
            &record,
            CompletedRequest {
                prompt_tokens: 1,
                reused_prompt_tokens: 0,
                generated_tokens: intervals.len() as u32 + 1,
            },
        );
        let direct = Metrics::new(0, 0, 0, 16);
        for interval in intervals {
            direct.inter_token_latency.observe(&TOKEN_SECONDS, interval);
        }
        let section = |text: &str| {
            text.lines()
                .filter(|line| line.contains("flare_inter_token_latency_seconds"))
                .map(str::to_owned)
                .collect::<Vec<_>>()
        };
        let absorbed_text = metrics.render();
        assert_eq!(section(&absorbed_text), section(&direct.render()));
        assert!(absorbed_text.contains("flare_inter_token_latency_seconds_count 5"));
        assert!(absorbed_text.contains("flare_inter_token_latency_seconds_sum 5.96375"));
    }

    #[test]
    fn response_histograms_count_choices_and_largest_choice_per_prompt() {
        let metrics = Metrics::new(0, 0, 0, 16);
        // Two prompts with two choices each, as a completions batch orders them.
        metrics.response_completed(300_000_000, 2, &[Some(3), Some(9), Some(0), Some(4)]);
        metrics.response_completed(300_000_000, 1, &[Some(7)]);
        let text = metrics.render();
        for expected in [
            "flare_request_e2e_seconds_count 2",
            "flare_request_choices_bucket{le=\"1\"} 1",
            "flare_request_choices_bucket{le=\"2\"} 3",
            "flare_request_choices_sum 5",
            "flare_request_max_choice_generated_tokens_count 3",
            "flare_request_max_choice_generated_tokens_sum 20",
        ] {
            assert!(
                text.contains(&format!("\n{expected}\n")),
                "missing {expected}"
            );
        }
    }

    #[test]
    fn response_histograms_exclude_choices_cancelled_by_the_tool_call_limit() {
        use crate::output::{Event, Termination};
        use crate::server::inference::{Tool, ToolChoice};
        use crate::server::protocol::{Encoder, PromptUsage, Protocol};
        let tool = Tool {
            name: "lookup".into(),
            namespace: None,
            namespace_description: None,
            description: String::new(),
            parameters: serde_json::json!({"type":"object"}),
            raw_parameters: None,
            declared_parameters: true,
            defer_loading: false,
            strict: false,
            custom: false,
            grammar: None,
        };
        // One prompt with two choices and parallel tool calls disabled.
        let mut encoder = Encoder::new(
            Protocol::Completions,
            "test".into(),
            "model".into(),
            1,
            2,
            vec![PromptUsage { tokens: 17, image_tokens: 0 }],
            vec![tool],
            ToolChoice::Auto,
            false,
            true,
            serde_json::json!({}),
        );
        let call = |id: &str| {
            [
                Event::ToolBegin { index: 0, name: "lookup".into(), id: Some(id.into()) },
                Event::ToolArguments { index: 0, text: "{}".into() },
                Event::ToolEnd { index: 0 },
            ]
        };
        encoder
            .apply(0, [call("call_1"), call("call_2")].concat())
            .unwrap();
        assert!(encoder.tool_limit_reached(0));
        assert!(!encoder.tool_limit_reached(1));
        // The runtime completes choice 1 at EOS; choice 0 reached the tool limit
        // and must be treated as cancelled even if natural EOS wins the race.
        encoder.finish(1, Termination::Eos, 5, 0, None).unwrap();
        encoder.finish(0, Termination::Eos, 9, 0, None).unwrap();
        let generated = encoder.choice_generated_tokens();
        assert_eq!(generated, [None, Some(5)]);
        let metrics = Metrics::new(0, 0, 0, 16);
        metrics.response_completed(300_000_000, 2, &generated);
        // A response whose only choice was cancelled delivers nothing.
        metrics.response_completed(300_000_000, 1, &[None]);
        let text = metrics.render();
        for expected in [
            "flare_request_e2e_seconds_count 1",
            "flare_request_choices_bucket{le=\"1\"} 1",
            "flare_request_choices_count 1",
            "flare_request_max_choice_generated_tokens_count 1",
            "flare_request_max_choice_generated_tokens_sum 5",
        ] {
            assert!(
                text.contains(&format!("\n{expected}\n")),
                "missing {expected}"
            );
        }
    }

    #[test]
    fn every_rendered_histogram_has_help_and_sum_before_count() {
        let metrics = Metrics::new(0, 0, 0, 16);
        let text = metrics.render();
        let lines: Vec<&str> = text.lines().collect();
        let mut histogram_count = 0;
        for (i, line) in lines.iter().enumerate() {
            if let Some(rest) = line.strip_prefix("# TYPE ")
                && let Some(name) = rest.strip_suffix(" histogram")
            {
                histogram_count += 1;
                assert!(
                    i > 0 && lines[i - 1].starts_with(&format!("# HELP {name} ")),
                    "histogram {name} missing preceding # HELP line"
                );
                let sum_pos = lines[i..]
                    .iter()
                    .position(|l| l.starts_with(&format!("{name}_sum ")))
                    .unwrap_or_else(|| panic!("histogram {name} missing _sum"));
                let count_pos = lines[i..]
                    .iter()
                    .position(|l| l.starts_with(&format!("{name}_count ")))
                    .unwrap_or_else(|| panic!("histogram {name} missing _count"));
                assert!(
                    sum_pos < count_pos,
                    "histogram {name} rendered _count before _sum"
                );
            }
        }
        assert!(histogram_count >= 17, "expected all histograms, got {histogram_count}");
    }

    #[test]
    fn checkpoint_metrics_report_capture_roles_rejection_reasons_work_and_reservations() {
        let metrics = Metrics::new(0, 0, 0, 16);
        metrics.scheduler(SchedulerStats {
            checkpoint_anchor_captures: 2,
            checkpoint_message_captures: 3,
            checkpoint_endpoint_captures: 4,
            checkpoint_skip_unknown_cost: 5,
            checkpoint_skip_work_budget: 6,
            checkpoint_skip_storage: 7,
            checkpoint_extra_work_ns: 800,
            checkpoint_anchor_guards: 1,
            ..Default::default()
        });
        metrics.copyout_headroom_deferrals.fetch_add(9, Ordering::Relaxed);
        let text = metrics.render();
        for expected in [
            "flare_checkpoint_captures_total{role=\"anchor\"} 2\n",
            "flare_checkpoint_captures_total{role=\"message\"} 3\n",
            "flare_checkpoint_captures_total{role=\"endpoint\"} 4\n",
            "flare_checkpoint_skips_total{reason=\"unknown_cost\"} 5\n",
            "flare_checkpoint_skips_total{reason=\"work_budget\"} 6\n",
            "flare_checkpoint_skips_total{reason=\"storage\"} 7\n",
            "flare_checkpoint_extra_work_nanoseconds_total 800\n",
            "flare_checkpoint_anchor_reservations 1\n",
            "flare_host_cache_copyout_headroom_deferrals_total 9\n",
            "flare_host_cache_background_gate_wait_nanoseconds_total 0\n",
            "flare_host_cache_background_gate_quanta_total 0\n",
            "flare_host_cache_background_batch_bytes 0\n",
            "flare_host_cache_peer_gate_wait_nanoseconds_total 0\n",
            "flare_host_cache_peer_gate_waits_total 0\n",
            "flare_host_cache_peer_gate_drains_total 0\n",
        ] {
            assert!(text.contains(expected), "missing {expected}");
        }
    }

    #[test]
    fn host_outcomes_and_capacity_have_bounded_labels_and_cost_histograms() {
        use flare_selene::{StoreOutcome, StoreReason};
        use crate::offload::LookupOutcome;
        let metrics = Metrics::new(0, 0, 0, 16);
        for outcome in [
            LookupOutcome::NoMatch,
            LookupOutcome::CostRejected,
            LookupOutcome::CapacityRejected,
            LookupOutcome::EnqueueRejected,
            LookupOutcome::Admitted,
        ] {
            metrics.host_lookup_outcome(outcome);
        }
        for outcome in [
            StoreOutcome::Present,
            StoreOutcome::Retry(StoreReason::Inflight),
            StoreOutcome::Retry(StoreReason::Slabs),
            StoreOutcome::Retry(StoreReason::Queue),
            StoreOutcome::Retry(StoreReason::Budget),
            StoreOutcome::Oversize,
        ] {
            metrics.host_store_outcome(outcome);
        }
        metrics.host_lookup_cost(1024, 0.001, 1.0);
        metrics.scheduler(SchedulerStats {
            snapshot_capacity: 256,
            ..Default::default()
        });
        let text = metrics.render();
        assert!(text.contains("flare_snapshot_capacity 256\n"));
        for line in [
            "# HELP flare_host_cache_missing_tokens Tokens each host prefix-store match evaluated at admission covers beyond the resident GPU checkpoint.",
            "flare_host_cache_missing_tokens_bucket{le=\"256\"} 0",
            "flare_host_cache_missing_tokens_bucket{le=\"1024\"} 1",
            "flare_host_cache_missing_tokens_bucket{le=\"+Inf\"} 1",
            "flare_host_cache_missing_tokens_sum 1024",
            "flare_host_cache_missing_tokens_count 1",
            "flare_host_cache_estimated_transfer_ns_bucket{le=\"100000\"} 0",
            "flare_host_cache_estimated_transfer_ns_bucket{le=\"1000000\"} 1",
            "flare_host_cache_estimated_transfer_ns_sum 1000000",
            "flare_host_cache_estimated_transfer_ns_count 1",
            "flare_host_cache_estimated_prefill_ns_bucket{le=\"100000000\"} 0",
            "flare_host_cache_estimated_prefill_ns_bucket{le=\"1000000000\"} 1",
            "flare_host_cache_estimated_prefill_ns_bucket{le=\"100000000000\"} 1",
            "flare_host_cache_estimated_prefill_ns_sum 1000000000",
            "flare_host_cache_estimated_prefill_ns_count 1",
        ] {
            assert!(text.lines().any(|value| value == line), "{line}");
        }
        // Prometheus orders the sum before the count.
        let sum = text.find("flare_host_cache_missing_tokens_sum").unwrap();
        assert!(sum < text.find("flare_host_cache_missing_tokens_count").unwrap());
        assert_eq!(
            metrics
                .host_lookup_outcomes
                .iter()
                .map(|c| c.load(Ordering::Relaxed))
                .sum::<u64>(),
            5
        );
        assert_eq!(
            metrics
                .host_store_reasons
                .iter()
                .map(|c| c.load(Ordering::Relaxed))
                .sum::<u64>(),
            6
        );
    }

    #[test]
    fn readiness_metrics_retain_raw_gpu_time_and_count_only_measured_waits() {
        let metrics = Metrics::new(0, 0, 0, 16);
        let mut timing = crate::execution::ExecutionTiming::default();
        timing.gpu_ns[0] = Some(10_000);
        timing.gpu_ns[1] = Some(9_000);
        metrics.replay_completed(0, timing, 0);
        let bytes = [1000u64, 3000, 3100].into_iter().flat_map(u64::to_ne_bytes).collect::<Vec<_>>();
        timing.readiness = Some(crate::execution::ReadinessIntervals::decode(&bytes).unwrap());
        metrics.replay_completed(0, timing, 0);
        let snapshot = metrics.snapshot(false);
        assert_eq!(snapshot.replay_gpu_ns, 20_000);
        assert_eq!(snapshot.replay_readiness_wait_ns, 2_000);
        assert_eq!(snapshot.replay_readiness_samples, 1);
        let text = metrics.render();
        assert!(text.contains("flare_replay_gpu_nanoseconds_total 20000\n"));
        assert!(text.contains("flare_replay_readiness_wait_nanoseconds_total 2000\n"));
        assert!(text.contains("flare_replay_readiness_samples_total 1\n"));
    }

    #[test]
    fn scheduler_host_gauges_reset_after_inbound_requests_finish() {
        let metrics = Metrics::new(0, 0, 0, 16);
        let mut stats = SchedulerStats::default();
        metrics.scheduler(stats);
        assert_eq!(metrics.host_inbound_waiting.load(Ordering::Relaxed), 0);
        stats.host_lookups = 1;
        stats.host_hits = 1;
        stats.host_reused_tokens = 64;
        stats.inbound_waiting = 1;
        metrics.scheduler(stats);
        assert_eq!(metrics.host_inbound_waiting.load(Ordering::Relaxed), 1);
        stats.inbound_waiting = 0;
        metrics.scheduler(stats);
        assert_eq!(metrics.host_inbound_waiting.load(Ordering::Relaxed), 0);
        assert_eq!(metrics.host_lookups.load(Ordering::Relaxed), 1);
        assert_eq!(metrics.host_hits.load(Ordering::Relaxed), 1);
        assert_eq!(metrics.host_reused_tokens.load(Ordering::Relaxed), 64);
    }

    #[test]
    fn engram_gather_breakdown_renders_with_unlabeled_replay_readiness_wait() {
        let mut metrics = Metrics::new(0, 0, 0, 16);
        let mut timing = crate::execution::ExecutionTiming::default();
        timing.gpu_ns[0] = Some(12_000);
        let bytes = [1000u64, 3000, 3100]
            .into_iter()
            .flat_map(u64::to_ne_bytes)
            .collect::<Vec<_>>();
        timing.readiness = Some(crate::execution::ReadinessIntervals::decode(&bytes).unwrap());
        metrics.replay_completed(0, timing, 0);

        let store_a = std::sync::Arc::new(crate::engram::Stats::default());
        store_a.record_gather_breakdown_for_test([2, 5, 1, 3], [1_000, 4_000, 15_000]);
        let store_b = std::sync::Arc::new(crate::engram::Stats::default());
        store_b.record_gather_breakdown_for_test([1, 4, 2, 1], [500, 3_500, 25_000]);
        metrics.engram = vec![store_a, store_b];

        let text = metrics.render();
        assert!(text.contains("flare_replay_readiness_wait_nanoseconds_total 2000\n"));
        assert!(!text.contains("flare_replay_readiness_wait_nanoseconds_total{"));
        assert!(text.contains("flare_engram_gathers_total 19\n"));
        assert!(text.contains("flare_engram_gather_nanoseconds_total 49000\n"));
        assert!(
            text.contains("flare_engram_gather_source_nanoseconds_total{source=\"ram\"} 1500\n")
        );
        assert!(
            text.contains("flare_engram_gather_source_nanoseconds_total{source=\"cache\"} 7500\n")
        );
        assert!(
            text.contains("flare_engram_gather_source_nanoseconds_total{source=\"disk\"} 40000\n")
        );
        assert!(text.contains("flare_engram_gather_outcomes_total{outcome=\"ram\"} 3\n"));
        assert!(text.contains("flare_engram_gather_outcomes_total{outcome=\"cache\"} 9\n"));
        assert!(text.contains("flare_engram_gather_outcomes_total{outcome=\"disk\"} 3\n"));
        assert!(text.contains("flare_engram_gather_outcomes_total{outcome=\"mixed\"} 4\n"));
    }

    fn scrape_counter(text: &str, name: &str) -> u64 {
        text.lines()
            .find_map(|line| line.strip_prefix(name)?.strip_prefix(' ')?.parse().ok())
            .unwrap_or_else(|| panic!("missing integer counter {name}"))
    }

    #[test]
    fn progress_clamps_draft_lengths_and_matches_rendered_totals() {
        let metrics = Metrics::new(0, 0, 0, 4);
        metrics.progress(0, 11, 5, &[(0, 1), (5, 6), (1, 3), (3, 2), (2, 0)]);
        let snapshot = metrics.snapshot(true);
        assert_eq!(snapshot.draft_rounds, 4);
        assert_eq!(snapshot.verification_drafts, 9);
        assert_eq!(snapshot.accepted_drafts, 6);
        let text = metrics.render();
        for (name, expected) in [
            ("flare_draft_request_rounds_total", snapshot.draft_rounds),
            ("flare_verification_draft_tokens_total", snapshot.verification_drafts),
            ("flare_accepted_draft_tokens_total", snapshot.accepted_drafts),
        ] {
            assert_eq!(scrape_counter(&text, name), expected, "{name}");
        }
        assert_eq!(metrics.draft_positions(), [(4, 3), (3, 2), (2, 1)]);

        let plain = Metrics::new(0, 0, 0, 1);
        plain.progress(0, 1, 1, &[(1, 1)]);
        assert_eq!(plain.snapshot(false).draft_rounds, 0);
        assert!(!plain.render().contains("vllm:spec_decode_"));
    }

    #[test]
    fn vllm_bench_serve_counts_adaptive_draft_tokens_once() {
        let mut metrics = Metrics::new(0, 0, 0, 8);
        metrics.speculative_draft_tokens = 7;
        metrics.progress(0, 14, 3, &[(7, 6), (5, 4), (3, 1)]);
        let text = metrics.render();
        let offered = scrape_counter(&text, "flare_verification_draft_tokens_total");
        assert_eq!(offered, 15);

        // Match the substring tests in vllm/benchmarks/serve.py. Only the parser
        // that separates both position series checks them before scalar totals.
        for (parser, separate_positions) in [
            ("fetch_spec_decode_metrics (6f42d974cf)", false),
            ("parse_spec_decode_metrics (150ddcc9d3)", true),
        ] {
            let (mut num_drafts, mut draft_tokens, mut accepted_tokens, mut verified_tokens) =
                (0, 0, 0, 0);
            let mut accepted_per_pos = [0; 7];
            let mut draft_per_pos = [0; 7];
            for line in text.lines().map(str::trim) {
                if !line.starts_with("vllm:spec_decode") {
                    continue;
                }
                let (sample, value) = line.split_once(' ').unwrap();
                let name = sample.split('{').next().unwrap();
                if !name.ends_with("_total") {
                    continue;
                }
                let value = value.parse::<f64>().unwrap() as u64;
                let position = || {
                    let (_, pos) = sample.split_once("position=\"").unwrap();
                    pos.split_once('"').unwrap().0.parse::<usize>().unwrap()
                };
                if separate_positions && name.contains("num_accepted_tokens_per_pos") {
                    accepted_per_pos[position()] += value;
                } else if separate_positions && name.contains("num_draft_tokens_per_pos") {
                    draft_per_pos[position()] += value;
                } else if name.contains("num_drafts") {
                    num_drafts += value;
                } else if name.contains("num_draft_tokens") {
                    draft_tokens += value;
                } else if name.contains("num_accepted_tokens_per_pos") {
                    accepted_per_pos[position()] += value;
                } else if name.contains("num_accepted_tokens") {
                    accepted_tokens += value;
                } else if name.contains("num_verified_tokens_total") {
                    verified_tokens += value;
                }
            }
            assert_eq!(num_drafts, 3, "{parser}");
            assert_eq!(draft_tokens, offered, "{parser}");
            assert_eq!(accepted_tokens, 11, "{parser}");
            assert_eq!(verified_tokens, 15, "{parser}");
            assert_eq!(accepted_per_pos, [3, 2, 2, 2, 1, 1, 0], "{parser}");
            assert_eq!(draft_per_pos, [0; 7], "{parser}");
        }
    }

    #[test]
    fn concurrent_scrapes_keep_counters_within_denominators() {
        let mut metrics = Metrics::new(0, 0, 0, 4);
        metrics.speculative_draft_tokens = 3;
        let metrics = &metrics;
        // Rendezvous before each batch, not between a counter update and its scrape.
        let (start, batches) = std::sync::mpsc::sync_channel(0);
        std::thread::scope(|scope| {
            scope.spawn(move || {
                for batch in 0..32 {
                    start.send(()).unwrap();
                    for step in 1..=256 {
                        let n = batch * 256 + step;
                        metrics.progress(0, 9, 3, &[(1, 1), (2, 2), (3, 3)]);
                        metrics.scheduler(SchedulerStats {
                            cache_lookups: 2 * n,
                            cache_hits: n,
                            cache_lookup_tokens: 8 * n,
                            reused_tokens: 8 * n,
                            host_lookups: n,
                            host_hits: n,
                            host_lookup_tokens: 4 * n,
                            host_reused_tokens: 4 * n,
                            ..SchedulerStats::default()
                        });
                        metrics.request_generated_tokens.observe(&TOKEN_COUNTS, 9);
                    }
                }
            });
            for () in batches {
                let snapshot = metrics.snapshot(true);
                assert!(snapshot.accepted_drafts <= snapshot.verification_drafts);
                let text = metrics.render();
                let count = |name: &str| scrape_counter(&text, name);
                let offered = count("flare_verification_draft_tokens_total");
                let accepted = count("flare_accepted_draft_tokens_total");
                assert!(accepted <= offered);
                let draft_rounds = count("flare_draft_request_rounds_total");
                assert!(draft_rounds <= offered && offered <= 3 * draft_rounds);
                assert_eq!(count("vllm:spec_decode_num_drafts_total"), draft_rounds);
                assert_eq!(count("vllm:spec_decode_num_draft_tokens_total"), offered);
                assert_eq!(count("vllm:spec_decode_num_verified_tokens_total"), offered);
                assert_eq!(count("vllm:spec_decode_num_accepted_tokens_total"), accepted);
                assert!(!text.contains("vllm:spec_decode_num_draft_tokens_per_pos_total"));
                let accepted_per_pos = [0, 1, 2].map(|pos| {
                    count(&format!(
                        "vllm:spec_decode_num_accepted_tokens_per_pos_total{{position=\"{pos}\"}}"
                    ))
                });
                assert!(accepted_per_pos.is_sorted_by(|a, b| a >= b));
                assert_eq!(accepted_per_pos.iter().sum::<u64>(), accepted);
                assert!(accepted_per_pos.iter().all(|&n| n <= draft_rounds));
                for (pos, pair) in metrics.draft_positions().iter().enumerate() {
                    assert!(pair.1 <= pair.0, "position {pos}: {pair:?}");
                }
                for cache in ["flare_cache", "flare_host_cache"] {
                    let hits = count(&format!("{cache}_hits_total"));
                    let lookups = count(&format!("{cache}_lookups_total"));
                    let reused = count(&format!("{cache}_reused_tokens_total"));
                    let tokens = count(&format!("{cache}_lookup_tokens_total"));
                    assert!(hits <= lookups && reused <= tokens, "{cache}");
                }
                let outcomes = count("flare_cache_hits_total") + count("flare_cache_misses_total");
                assert!(outcomes <= count("flare_cache_lookups_total"));
                let emitted = count("flare_emitted_tokens_total");
                assert_eq!(emitted, count("flare_request_generated_tokens_sum"));
                assert!(emitted <= count("flare_generated_tokens_total"));
                assert!(emitted <= 9 * count("flare_request_generated_tokens_count"));
            }
        });
        assert_eq!(
            scrape_counter(&metrics.render(), "flare_emitted_tokens_total"),
            32 * 256 * 9
        );
    }

    #[test]
    fn speculative_metrics_preserve_depth_and_clipped_progress() {
        let metrics = Metrics::new(0, 0, 0, 16);
        let mut records = vec![CompletionRecord::default(); 4];
        records[2] = CompletionRecord {
            status: 2,
            vector: Some(crate::execution::TokenVector {
                verification_width: 8,
                emitted_count: 2,
                offered_drafts: 7,
                accepted_drafts: 2,
                copy_offered_mask: 0,
                ..Default::default()
            }),
            ..Default::default()
        };
        metrics.speculative_completed(1, 8, 7, 1000, &records);
        for learned in [false, true] {
            let snapshot = metrics.snapshot(learned);
            assert_eq!(snapshot.verify_steps, 1);
        }
        let text = metrics.render();
        for line in [
            "flare_speculative_rounds_total{batch=\"1\",width=\"8\"} 1",
            "flare_speculative_gpu_nanoseconds_total{batch=\"1\",width=\"8\"} 1000",
            "flare_speculative_emitted_tokens_total{batch=\"1\",width=\"8\"} 2",
            "flare_speculative_offered_drafts_total{batch=\"1\",width=\"8\"} 7",
            "flare_speculative_drafts_total{depth=\"1\",source=\"mtp\",outcome=\"accepted\"} 1",
            "flare_speculative_drafts_total{depth=\"2\",source=\"mtp\",outcome=\"accepted\"} 1",
            "flare_speculative_drafts_total{depth=\"3\",source=\"mtp\",outcome=\"offered\"} 1",
            "flare_speculative_drafts_total{depth=\"3\",source=\"mtp\",outcome=\"accepted\"} 0",
        ] {
            assert!(text.lines().any(|value| value == line), "{line}");
        }
        assert!(!text.contains("source=\"copy\""));
    }

    #[test]
    fn complete_round_metrics_count_actual_draft_depth_once() {
        let metrics = Metrics::new(0, 0, 0, 16);
        metrics.speculative_completed(2, 8, 5, 300, &[]);
        metrics.speculative_completed(2, 1, 0, 100, &[]);
        let snapshot = metrics.snapshot(true);
        assert_eq!(snapshot.draft_steps, 5);
        assert_eq!(snapshot.verify_steps, 2);
        let text = metrics.render();
        assert!(text.contains("flare_speculative_gpu_nanoseconds_total{batch=\"2\",width=\"8\"} 300"));
    }

    #[test]
    fn snapshot_json_round_trips_beside_the_prometheus_counters() {
        let metrics = Metrics::new(100, 128, 0, 16);
        metrics.progress(40, 3, 2, &[(5, 2)]);
        metrics.scheduler(SchedulerStats {
            active_requests: 2,
            free_pages: 10,
            free_device_pages: 4,
            free_host_pages: 6,
            device_pages_demoted: 12,
            device_pages_promoted: 8,
            cached_pages: 3,
            ..SchedulerStats::default()
        });
        let snapshot = metrics.snapshot(true);
        let json = snapshot.json(true);
        assert_eq!(json["generated_tokens"], 3);
        assert_eq!(json["verification_drafts"], 5);
        assert_eq!(json["verification_rounds"], 2);
        assert_eq!(json["free_pages"], 10);
        assert_eq!(json["learned_drafter"], true);
        assert_eq!(serde_json::from_value::<Snapshot>(json).unwrap(), snapshot);
        assert_eq!(
            serde_json::from_str::<Snapshot>(r#"{"generated_tokens":5}"#).unwrap(),
            Snapshot {
                generated_tokens: 5,
                ..Snapshot::default()
            }
        );
        let text = metrics.render();
        for line in [
            "flare_generated_tokens_total 3",
            "flare_verification_draft_tokens_total 5",
            "flare_verification_request_rounds_total 2",
            "flare_prefill_tokens_total 40",
            "flare_active_requests 2",
            "flare_free_kv_pages 10",
            "flare_total_kv_pages 100",
        ] {
            assert!(text.lines().any(|value| value == line), "{line}");
        }
    }

    #[test]
    fn metrics_format_follows_query_then_ranked_accept_then_prometheus() {
        for (query, accept, format) in [
            (None, None, Format::Prometheus),
            (None, Some("*/*"), Format::Prometheus),
            (None, Some("application/json"), Format::Json),
            (
                None,
                Some("application/json, text/plain, */*"),
                Format::Json,
            ),
            (
                None,
                Some("text/plain, application/json"),
                Format::Prometheus,
            ),
            (
                None,
                Some("text/plain;q=0.5, Application/JSON; Q=0.9"),
                Format::Json,
            ),
            (None, Some("application/json;q=0"), Format::Prometheus),
            (
                None,
                Some(
                    "application/openmetrics-text;version=1.0.0;q=0.5,text/plain;version=0.0.4;q=0.3,*/*;q=0.2",
                ),
                Format::Prometheus,
            ),
            (Some("format=json"), Some("text/plain"), Format::Json),
            (
                Some("x=1&format=prometheus"),
                Some("application/json"),
                Format::Prometheus,
            ),
        ] {
            assert_eq!(
                Format::negotiate(query, accept),
                Ok(format),
                "{query:?} {accept:?}"
            );
        }
        assert!(Format::negotiate(Some("format=yaml"), None).is_err());
    }

    #[test]
    fn sampling_clamp_counters_render_one_series_per_parameter_per_server() {
        use crate::server::request::clamps::{SamplingClamps, SamplingParameter};
        let series = |text: &str, parameter: SamplingParameter| {
            text.lines()
                .find(|line| {
                    line.starts_with(&format!(
                        "flare_sampling_parameter_clamped_total{{parameter=\"{}\"}}",
                        parameter.name()
                    ))
                })
                .unwrap_or_else(|| panic!("missing {parameter:?} in scrape"))
                .to_owned()
        };
        let metrics = Metrics::new(0, 0, 0, 16);
        let fresh = metrics.render();
        assert!(fresh.contains("# HELP flare_sampling_parameter_clamped_total "));
        assert!(fresh.contains("\n# TYPE flare_sampling_parameter_clamped_total counter\n"));
        for parameter in SamplingParameter::ALL {
            assert_eq!(
                series(&fresh, parameter),
                format!(
                    "flare_sampling_parameter_clamped_total{{parameter=\"{}\"}} 0",
                    parameter.name()
                )
            );
        }
        assert_eq!(
            fresh
                .lines()
                .filter(|line| line.starts_with("flare_sampling_parameter_clamped_total{"))
                .count(),
            SamplingParameter::ALL.len()
        );

        let mut clamps = SamplingClamps::default();
        clamps.insert(SamplingParameter::Temperature);
        clamps.insert(SamplingParameter::TopK);
        metrics.sampling_clamps.record(clamps);
        metrics.sampling_clamps.record(clamps);
        metrics.sampling_clamps.record(SamplingClamps::default());
        let scrape = metrics.render();
        for (parameter, count) in [
            (SamplingParameter::Temperature, 2),
            (SamplingParameter::TopK, 2),
            (SamplingParameter::TopP, 0),
            (SamplingParameter::MinP, 0),
            (SamplingParameter::RepetitionPenalty, 0),
            (SamplingParameter::PresencePenalty, 0),
            (SamplingParameter::FrequencyPenalty, 0),
        ] {
            assert_eq!(
                series(&scrape, parameter),
                format!(
                    "flare_sampling_parameter_clamped_total{{parameter=\"{}\"}} {count}",
                    parameter.name()
                )
            );
        }
        let other = Metrics::new(0, 0, 0, 16);
        assert_eq!(
            series(&other.render(), SamplingParameter::Temperature),
            "flare_sampling_parameter_clamped_total{parameter=\"temperature\"} 0"
        );
    }

    #[test]
    fn counters_expose_fixed_names_without_request_payloads() {
        let metrics = Metrics::new(100, 128, 0, 16).with_device_pages(40);
        metrics.scheduler(SchedulerStats {
            cache_lookups: 5,
            cache_hits: 2,
            reused_tokens: 192,
            free_pages: 10,
            free_device_pages: 4,
            free_host_pages: 6,
            device_pages_demoted: 12,
            device_pages_promoted: 8,
            cached_pages: 3,
            host_lookups: 4,
            host_hits: 1,
            host_reused_tokens: 640,
            inbound_waiting: 1,
            cache_lookup_tokens: 320,
            ..SchedulerStats::default()
        });
        metrics.launched(GraphKind::Restore);
        let _parked = [metrics.park_request(false), metrics.park_request(false)];
        metrics.model_step_with_occupancy(3, 1, 0);
        metrics.model_step_with_occupancy(20, 1, 0);
        // A step in which no lane made progress is not observed.
        metrics.model_step_with_occupancy(0, 0, 0);
        for limit in [
            AdmissionLimit::HttpSlots,
            AdmissionLimit::HttpSlots,
            AdmissionLimit::RequestQueue,
        ] {
            metrics.admission_rejected(limit);
        }
        metrics.launched(GraphKind::Decode);
        metrics.launched(GraphKind::Decode);
        metrics.store(StoreStats {
            bytes_out: 1 << 20,
            memory_records: 3,
            parked_records: 2,
            slots_used: 3,
            slots_total: 8,
            intake_slots: 2,
            expired: [7, 9],
            rows_thinned: [5, 6],
            packed_records: [7, 8],
            per_rank_records: [9, 10],
            abandoned_stores: 11,
            held: [3, 4],
            dropped: [1, 2, 3, 4, 5, 6, 7, 8],
            refusal_drops: [1, 2, 3, 4, 5],
            root_records: [[1, 2], [3, 4]],
            deeper_link_records: [5, 6],
            deeper_link_pages: [50, 60],
            root_pages: [[10, 20], [30, 40]],
            retirement_paths: 2,
            retirement_ns: 1_250_000_000,
            retirement_latency_buckets: [0, 0, 0, 1, 2, 2, 2, 2],
            disk_records: 4,
            disk_bytes: 4096,
            disk_reserved_records: 2,
            disk_reserved_bytes: 2048,
            outbound_rate: 2.5e9,
            ..StoreStats::default()
        });
        let text = metrics.render();
        for (name, value) in [
            ("total_kv_pages", 100),
            ("device_kv_pages", 40),
            ("host_kv_pages", 60),
            ("kv_page_tokens", 128),
            ("total_kv_tokens", 12800),
            ("free_kv_pages", 10),
            ("free_device_kv_pages", 4),
            ("free_host_kv_pages", 6),
            ("free_kv_tokens", 1280),
            ("cached_kv_pages", 3),
            ("cached_kv_tokens", 384),
            ("host_cache_slots_in_use", 3),
            ("host_cache_slots_total", 8),
            ("host_cache_intake_slots", 2),
            ("host_cache_disk_records", 4),
            ("host_cache_disk_bytes", 4096),
            ("host_cache_disk_reserved_records", 2),
            ("host_cache_disk_reserved_bytes", 2048),
            ("parked_requests", 2),
        ] {
            assert!(text.contains(&format!("# TYPE flare_{name} gauge\n")));
            assert!(text.contains(&format!("\nflare_{name} {value}\n")));
        }
        assert!(
            !text.contains("flare_host_cache_pool_inbound_bytes_per_second"),
            "non-pooled store must omit pool inbound rate gauges"
        );
        assert!(text.contains("flare_host_cache_lookups_total 4\n"));
        assert!(text.contains("flare_device_kv_pages_demoted_total 12\n"));
        assert!(text.contains("flare_device_kv_pages_promoted_total 8\n"));
        assert!(text.contains("flare_host_cache_hits_total 1\n"));
        assert!(text.contains("flare_host_cache_reused_tokens_total 640\n"));
        assert!(text.contains("flare_host_cache_inbound_waiting 1\n"));
        assert!(text.contains("flare_host_cache_bytes_out_total 1048576\n"));
        assert!(text.contains("flare_host_cache_memory_records 3\n"));
        assert!(text.contains("flare_host_cache_expired_total{tier=\"dram\"} 7\n"));
        assert!(text.contains("flare_host_cache_expired_total{tier=\"nvme\"} 9\n"));
        assert!(text.contains("flare_host_cache_packed_records_total{tier=\"dram\"} 7\n"));
        assert!(text.contains("flare_host_cache_packed_records_total{tier=\"nvme\"} 8\n"));
        assert!(text.contains("flare_host_cache_per_rank_records_total{tier=\"dram\"} 9\n"));
        assert!(text.contains("flare_host_cache_per_rank_records_total{tier=\"nvme\"} 10\n"));
        assert!(text.contains("flare_host_cache_abandoned_stores_total 11\n"));
        for (tier, name) in ["dram", "pool"].into_iter().enumerate() {
            for (metric, value) in [
                ("deeper_link_records", 5 + tier),
                ("deeper_link_pages", (5 + tier) * 10),
            ] {
                assert!(text.contains(&format!(
                    "flare_host_cache_{metric}_total{{tier=\"{name}\"}} {value}\n"
                )));
            }
            for (reason, label) in ["first", "no_held_ancestor"].into_iter().enumerate() {
                let records = (tier * flare_selene::RootReason::COUNT + reason + 1) as u64;
                assert!(text.contains(&format!(
                    "flare_host_cache_root_records_total{{tier=\"{name}\",reason=\"{label}\"}} {records}\n"
                )));
                assert!(text.contains(&format!(
                    "flare_host_cache_root_pages_total{{tier=\"{name}\",reason=\"{label}\"}} {}\n",
                    records * 10
                )));
            }
        }
        assert!(text.contains("flare_host_cache_rows_thinned_total{tier=\"dram\"} 5\n"));
        assert!(text.contains("flare_host_cache_rows_thinned_total{tier=\"nvme\"} 6\n"));
        for reason in [
            "inflight", "slabs", "queue", "budget", "oversize", "io_error",
        ] {
            assert!(text.contains(&format!(
                "flare_host_cache_retry_abandoned_total{{reason=\"{reason}\"}} 0\n"
            )));
        }
        assert!(text.contains("# TYPE flare_host_cache_retirement_seconds histogram\n"));
        assert!(text.contains("flare_host_cache_retirement_seconds_bucket{le=\"0.5\"} 1\n"));
        assert!(text.contains("flare_host_cache_retirement_seconds_bucket{le=\"+Inf\"} 2\n"));
        assert!(text.contains("flare_host_cache_retirement_seconds_count 2\n"));
        assert!(text.contains("flare_host_cache_retirement_seconds_sum 1.25\n"));
        assert!(text.contains("flare_host_cache_retirement_paths_total 2\n"));
        assert!(text.contains("flare_host_cache_retirement_nanoseconds_total 1250000000\n"));
        assert!(!text.contains("flare_host_cache_replay_tokens_total"));
        assert!(text.contains("# TYPE flare_host_cache_parked_records gauge\n"));
        assert!(text.contains("flare_host_cache_parked_records 2\n"));
        for (i, reason) in ["invalid", "unlinked", "oversize", "budget", "inflight"].iter().enumerate() {
            assert!(text.contains(&format!("flare_host_cache_pool_refusal_drops_total{{reason=\"{reason}\"}} {}\n", i + 1)));
        }
        for (i, tier) in ["dram", "nvme"].into_iter().enumerate() {
            assert!(text.contains(&format!(
                "flare_host_cache_held_total{{tier=\"{tier}\"}} {}\n",
                i + 3
            )));
            for (reason, value) in [
                ("end_of_chain", i * 3 + 1),
                ("oversize", i * 3 + 2),
                ("io_error", i * 3 + 3),
                ("pool_refused", 7 + i),
            ]
            {
                assert!(text.contains(&format!(
                    "flare_host_cache_dropped_total{{tier=\"{tier}\",reason=\"{reason}\"}} {}\n",
                    value
                )));
            }
        }
        assert!(text.contains("flare_host_cache_outbound_bytes_per_second 2500000000\n"));
        assert!(text.contains("flare_cache_misses_total 3\n"));
        assert!(text.contains("\nflare_cache_lookup_tokens_total 320\n"));
        for line in [
            "flare_model_step_tokens_bucket{le=\"8\"} 1",
            "flare_model_step_tokens_bucket{le=\"32\"} 2",
            "flare_model_step_tokens_count 2",
            "flare_model_step_tokens_sum 23",
            "flare_admission_rejections_total{reason=\"http_slots\"} 2",
            "flare_admission_rejections_total{reason=\"generation_capacity\"} 0",
            "flare_admission_rejections_total{reason=\"request_queue\"} 1",
        ] {
            assert!(text.lines().any(|value| value == line), "{line}");
        }
        assert!(text.contains("flare_cache_reused_tokens_total 192\n"));
        assert!(text.contains("flare_graph_launches_total{kind=\"restore\"} 1\n"));
        assert!(!text.contains("mode=\"greedy\""));
        assert!(
            text.contains(
                "flare_sampling_graph_launches_total{kind=\"decode\",mode=\"general\"} 2\n"
            )
        );
        assert_eq!(
            text.lines()
                .filter(|line| line.starts_with("flare_graph_launches_total{"))
                .count(),
            14
        );
        assert!(text.contains("flare_http_requests_total{api=\"images_generations\"} 0\n"));
        assert!(text.contains("flare_http_requests_total{api=\"images_edits\"} 0\n"));
        assert!(text.contains("flare_http_requests_total{api=\"tokenize\"} 0\n"));
        assert!(text.contains("flare_http_requests_total{api=\"videos\"} 0\n"));
        assert!(text.contains("flare_http_requests_total{api=\"embeddings\"} 0\n"));
        assert!(text.contains("flare_http_requests_total{api=\"rerank\"} 0\n"));
        assert!(text.contains("flare_graph_launches_total{kind=\"diffusion_encode\"} 0\n"));
        assert!(text.contains("flare_graph_launches_total{kind=\"diffusion_denoise\"} 0\n"));
        assert!(text.contains("flare_graph_launches_total{kind=\"diffusion_decode\"} 0\n"));
        assert!(text.contains("flare_graph_launches_total{kind=\"audio_encode\"} 0\n"));
        assert!(text.contains("flare_graph_launches_total{kind=\"encode\"} 0\n"));
    }
    #[test]
    fn persistent_worker_prometheus_metrics_render_only_when_present() {
        use crate::execution::{PersistentWorkerReader, PersistentWorkerSnapshot, WorkerState};
        use std::sync::{Arc, Mutex};

        let mut metrics = Metrics::new(0, 0, 0, 16);
        let without_worker = metrics.render();
        assert!(!without_worker.contains("flare_persistent_worker_"));

        let state = Arc::new(Mutex::new(PersistentWorkerSnapshot {
            name: "sm103_expert_mover".into(),
            worker_sm_count: 8,
            state: WorkerState::Running,
            counters: vec![12, 4096, 1, 3, (2u64 << 32) | 19, 95, 5, 16],
        }));
        let state_ref = Arc::clone(&state);
        metrics.persistent_worker = Some(PersistentWorkerReader::new(Arc::new(move || {
            state_ref.lock().unwrap().clone()
        })));

        let text = metrics.render();
        for expected in [
            "# TYPE flare_persistent_worker_active gauge\n",
            "flare_persistent_worker_active{worker=\"sm103_expert_mover\"} 1\n",
            "# TYPE flare_persistent_worker_sm_count gauge\n",
            "flare_persistent_worker_sm_count{worker=\"sm103_expert_mover\"} 8\n",
            "# TYPE flare_persistent_worker_counter gauge\n",
            "flare_persistent_worker_counter{worker=\"sm103_expert_mover\",index=\"0\"} 12\n",
            "flare_persistent_worker_counter{worker=\"sm103_expert_mover\",index=\"1\"} 4096\n",
            "flare_persistent_worker_counter{worker=\"sm103_expert_mover\",index=\"7\"} 16\n",
        ] {
            assert!(text.contains(expected), "missing {expected}");
        }

        // Transitioning to Draining/Stopped flips active gauge to 0 and preserves label escaping.
        {
            let mut snap = state.lock().unwrap();
            snap.state = WorkerState::Stopped;
            snap.name = "custom\"worker".into();
            snap.counters.clear();
        }
        let stopped = metrics.render();
        assert!(stopped.contains("flare_persistent_worker_active{worker=\"custom\\\"worker\"} 0\n"));
        assert!(stopped.contains("flare_persistent_worker_sm_count{worker=\"custom\\\"worker\"} 8\n"));
        assert!(!stopped.contains("flare_persistent_worker_counter{"));
    }

    #[test]
    fn pool_inbound_rates_render_only_when_present() {
        let metrics = Metrics::new(10, 64, 0, 8);
        metrics.store(StoreStats {
            inbound_rate: 1.5e9,
            pool_inbound_rates: None,
            ..StoreStats::default()
        });
        let unpooled = metrics.render();
        assert!(unpooled.contains("flare_host_cache_inbound_bytes_per_second 1500000000\n"));
        assert!(!unpooled.contains("flare_host_cache_pool_inbound_bytes_per_second"));

        metrics.store(StoreStats {
            inbound_rate: 1.5e9,
            pool_inbound_rates: Some([2.0e10, 1.8e10, 3.0e9, 4.0e8]),
            ..StoreStats::default()
        });
        let pooled = metrics.render();
        for expected in [
            "# HELP flare_host_cache_pool_inbound_bytes_per_second Pool restore rate estimate used for source ranking.\n",
            "# TYPE flare_host_cache_pool_inbound_bytes_per_second gauge\n",
            "flare_host_cache_pool_inbound_bytes_per_second{level=\"neighbour_gpu\"} 20000000000\n",
            "flare_host_cache_pool_inbound_bytes_per_second{level=\"host_dram\"} 18000000000\n",
            "flare_host_cache_pool_inbound_bytes_per_second{level=\"host_nvme\"} 3000000000\n",
            "flare_host_cache_pool_inbound_bytes_per_second{level=\"remote_nvme\"} 400000000\n",
            "flare_host_cache_inbound_bytes_per_second 1500000000\n",
        ] {
            assert!(pooled.contains(expected), "missing {expected}");
        }
    }

    #[test]
    fn spill_skipped_unprofitable_metrics_and_store_reason_render() {
        let metrics = Metrics::new(10, 64, 0, 8);
        metrics.host_store_outcome(flare_selene::StoreOutcome::Unprofitable);
        metrics.store(StoreStats {
            spill_skipped_unprofitable: [3, 5],
            spill_skipped_unprofitable_bytes: [1024, 4096],
            ..StoreStats::default()
        });
        let text = metrics.render();
        for expected in [
            "# TYPE flare_host_cache_spill_skipped_unprofitable_total counter\n",
            "# TYPE flare_host_cache_spill_skipped_unprofitable_bytes_total counter\n",
            "flare_host_cache_spill_skipped_unprofitable_total{tier=\"nvme\"} 3\n",
            "flare_host_cache_spill_skipped_unprofitable_total{tier=\"pool\"} 5\n",
            "flare_host_cache_spill_skipped_unprofitable_bytes_total{tier=\"nvme\"} 1024\n",
            "flare_host_cache_spill_skipped_unprofitable_bytes_total{tier=\"pool\"} 4096\n",
            "flare_host_cache_store_reasons_total{reason=\"unprofitable\"} 1\n",
        ] {
            assert!(text.contains(expected), "missing {expected}");
        }
    }
}

#[cfg(test)]
#[test]
fn sixteen_width_metrics_include_fifteenth_draft() {
    let metrics = Metrics::new(0, 0, 0, 16);
    let record = CompletionRecord { status: 1,
        vector: Some(crate::execution::TokenVector { verification_width: 16, emitted_count: 16,
            offered_drafts: 15, accepted_drafts: 15, copy_offered_mask: 0,
            ..Default::default() }), ..Default::default() };
    metrics.speculative_completed(1, 16, 15, 1000, &[record]);
    let text = metrics.render();
    assert!(text.contains("flare_speculative_rounds_total{batch=\"1\",width=\"16\"} 1"));
    assert!(text.contains("flare_speculative_drafts_total{depth=\"15\",source=\"mtp\",outcome=\"accepted\"} 1"));
}

#[cfg(test)]
#[test]
fn core_capacity_sizes_metrics_to_declared_draft_depth() {
    for capacity in [8, 13, 16, 32, 65] {
        let metrics = Metrics::new(0, 0, 0, capacity);
        let drafts = capacity - 1;
        let record = CompletionRecord { status: 1,
            vector: Some(crate::execution::TokenVector {
                verification_width: capacity as i64, emitted_count: capacity as i64,
                offered_drafts: drafts as i64, accepted_drafts: drafts as i64,
                copy_offered_mask: 0, tokens: vec![7; capacity], ..Default::default()
            }), ..Default::default() };
        metrics.speculative_completed(1, capacity, drafts, 1000, &[record]);
        assert_eq!(metrics.speculative[0].len(), capacity);
        assert_eq!(metrics.draft_sources.len(), drafts);
        assert_eq!(metrics.draft_sources[drafts - 1][1].load(Ordering::Relaxed), 1);
        let drafts = u16::try_from(drafts).unwrap();
        metrics.progress(0, capacity, 1, &[(drafts, drafts)]);
        let text = metrics.render();
        assert!(!text.contains("vllm:spec_decode_num_draft_tokens_per_pos_total"));
        assert!(text.contains(&format!(
            "vllm:spec_decode_num_accepted_tokens_per_pos_total{{position=\"{}\"}} 1\n",
            drafts - 1
        )));
    }
}

#[cfg(test)]
#[test]
fn copy_gate_metrics_render_live_stats_when_attached() {
    let gate = std::sync::Arc::new(
        crate::offload::CopyEngineGate::with_background_batch_bytes(Some(8 << 20)).unwrap(),
    );
    let mut metrics = Metrics::new(0, 0, 0, 16);
    metrics.copy_gate = Some(gate.clone());
    let initial = metrics.render();
    assert!(initial.contains("flare_host_cache_background_batch_bytes 8388608\n"));
    assert!(initial.contains("flare_host_cache_background_gate_quanta_total 0\n"));
    assert!(initial.contains("flare_host_cache_background_gate_wait_nanoseconds_total 0\n"));
    assert!(initial.contains("flare_host_cache_peer_gate_wait_nanoseconds_total 0\n"));
    assert!(initial.contains("flare_host_cache_peer_gate_waits_total 0\n"));
    assert!(initial.contains("flare_host_cache_peer_gate_drains_total 0\n"));

    let peer = gate.enter_peer_graph().unwrap();
    let bg = gate.clone();
    let waiter = std::thread::spawn(move || {
        let _lease = bg
            .enter_offload_batch(crate::offload::OffloadPriority::Background)
            .unwrap();
    });
    gate.wait_offload_waiting(1, std::time::Duration::from_secs(2));
    std::thread::sleep(std::time::Duration::from_millis(2));
    drop(peer);
    waiter.join().unwrap();

    // Contended peer graph wait behind an active background offload lease.
    let bg_hold = gate
        .enter_offload_batch(crate::offload::OffloadPriority::Background)
        .unwrap();
    let peer_gate = gate.clone();
    let peer_waiter = std::thread::spawn(move || peer_gate.enter_peer_graph().unwrap());
    gate.wait_peer_waiting(1, std::time::Duration::from_secs(2));
    std::thread::sleep(std::time::Duration::from_millis(2));
    drop(bg_hold);
    drop(peer_waiter.join().unwrap());

    // Trigger one offload drain through PeerGraphLeases.
    let mut leases = crate::offload::PeerGraphLeases::new(Some(gate.clone()), vec![true]);
    let g1 = leases.enter(0).unwrap();
    leases.track(Some(crate::cache::Fence(1)), g1);
    let urg_gate = gate.clone();
    let urg_waiter = std::thread::spawn(move || {
        let _lease = urg_gate
            .enter_offload_batch(crate::offload::OffloadPriority::Urgent)
            .unwrap();
    });
    gate.wait_offload_waiting(1, std::time::Duration::from_secs(2));
    for step in 2u64..=5 {
        let next = leases.enter(0).unwrap();
        leases.track(Some(crate::cache::Fence(step)), next);
        leases.release_through(crate::cache::Fence(step - 1));
    }
    assert!(leases.should_drain_for_offload());
    leases.release_through(crate::cache::Fence(5));
    urg_waiter.join().unwrap();

    let after = metrics.render();
    assert!(after.contains("flare_host_cache_background_batch_bytes 8388608\n"));
    assert!(after.contains("flare_host_cache_background_gate_quanta_total 2\n"));
    assert!(after.contains("flare_host_cache_peer_gate_waits_total 1\n"));
    assert!(after.contains("flare_host_cache_peer_gate_drains_total 1\n"));
    for metric_name in [
        "flare_host_cache_background_gate_wait_nanoseconds_total ",
        "flare_host_cache_peer_gate_wait_nanoseconds_total ",
    ] {
        let line = after
            .lines()
            .find(|line| line.starts_with(metric_name))
            .unwrap_or_else(|| panic!("missing {metric_name}"));
        let value: u64 = line.split_whitespace().nth(1).unwrap().parse().unwrap();
        assert!(value > 0, "expected non-zero {metric_name}");
    }
}

#[cfg(test)]
#[test]
fn kv_cache_usage_ratio_and_pinned_idle_gauges_handle_zero_and_active_load() {
    let metrics = Metrics::new(100, 128, 0, 16);
    metrics.scheduler(SchedulerStats {
        active_requests: 2,
        free_pages: 70,
        cached_pages: 25,
        cached_pages_pinned: 6,
        request_kv_pages: 7,
        reserved_kv_pages: 2,
        ..SchedulerStats::default()
    });
    let snap = metrics.snapshot(false);
    assert_eq!(snap.cached_pages, 25);
    assert_eq!(snap.cached_pages_pinned, 6);
    assert_eq!(snap.cached_pages_idle, 19);
    assert_eq!(snap.request_kv_pages, 7);
    assert_eq!(snap.reserved_kv_pages, 2);
    let json = snap.json(false);
    assert_eq!(json["cached_pages_pinned"], 6);
    assert_eq!(json["cached_pages_idle"], 19);
    assert_eq!(json["request_kv_pages"], 7);
    assert_eq!(json["reserved_kv_pages"], 2);

    let text = metrics.render();
    for line in [
        "flare_cached_kv_pages 25",
        "flare_cached_kv_pages_pinned 6",
        "flare_cached_kv_pages_idle 19",
        "flare_request_kv_pages 7",
        "flare_request_kv_tokens 896",
        "flare_reserved_kv_pages 2",
        "flare_kv_cache_usage_ratio 0.09",
    ] {
        assert!(text.lines().any(|value| value == line), "missing {line}");
    }

    // Idle with cached prefix pages reports 0 usage ratio (vLLM semantics).
    metrics.scheduler(SchedulerStats {
        active_requests: 0,
        free_pages: 75,
        cached_pages: 25,
        cached_pages_pinned: 0,
        request_kv_pages: 0,
        reserved_kv_pages: 0,
        ..SchedulerStats::default()
    });
    let idle_text = metrics.render();
    for line in [
        "flare_request_kv_pages 0",
        "flare_request_kv_tokens 0",
        "flare_reserved_kv_pages 0",
        "flare_kv_cache_usage_ratio 0",
    ] {
        assert!(idle_text.lines().any(|value| value == line), "missing {line}");
    }

    // Zero total_pages never produces NaN or Inf.
    let zero_metrics = Metrics::new(0, 128, 0, 16);
    zero_metrics.scheduler(SchedulerStats {
        request_kv_pages: 4,
        reserved_kv_pages: 2,
        ..SchedulerStats::default()
    });
    assert!(
        zero_metrics
            .render()
            .lines()
            .any(|line| line == "flare_kv_cache_usage_ratio 0")
    );
}

#[cfg(test)]
#[test]
fn grammar_readiness_wait_renders_separately_from_embedding_readiness_wait() {
    let metrics = Metrics::new(0, 0, 0, 8);
    let raw: Vec<u8> = [100u64, 115, 120]
        .into_iter()
        .flat_map(u64::to_ne_bytes)
        .collect();
    let readiness = crate::execution::ReadinessIntervals::decode(&raw).unwrap();
    let timing = crate::execution::ExecutionTiming {
        readiness: Some(readiness),
        grammar_wait_ns: Some(42),
        ..Default::default()
    };
    metrics.replay_completed(1_000, timing, 0);
    let rendered = metrics.render();
    assert!(rendered.contains("flare_replay_readiness_wait_nanoseconds_total 15\n"));
    assert!(rendered.contains("flare_grammar_readiness_wait_nanoseconds_total 42\n"));
}

#[cfg(test)]
#[test]
fn vllm_spec_decode_aliases_and_prompt_emitted_parity_counters_match_flare_metrics() {
    // Non-speculative core omits all vllm:spec_decode_* series while still exposing
    // prompt totals, emitted tokens, and host lookup token counters.
    let plain = Metrics::new(100, 128, 0, 16);
    plain.progress(250, 14, 1, &[]);
    plain.scheduler(SchedulerStats {
        cache_lookups: 2,
        cache_hits: 1,
        cache_lookup_tokens: 400,
        reused_tokens: 100,
        host_lookups: 1,
        host_lookup_tokens: 300,
        host_hits: 1,
        host_reused_tokens: 50,
        ..SchedulerStats::default()
    });
    plain.request_completed(
        0,
        &RequestRecord::default(),
        CompletedRequest {
            prompt_tokens: 400,
            reused_prompt_tokens: 150,
            generated_tokens: 1,
        },
    );
    let plain_text = plain.render();
    assert!(!plain_text.contains("vllm:spec_decode_"));
    for line in [
        "flare_prefill_tokens_total 250",
        "flare_prompt_tokens_cached_total 150",
        "flare_prompt_tokens_total 400",
        "flare_generated_tokens_total 14",
        "flare_emitted_tokens_total 1",
        "flare_request_generated_tokens_sum 1",
        "flare_host_cache_lookup_tokens_total 300",
        "flare_host_cache_reused_tokens_total 50",
    ] {
        assert!(
            plain_text.lines().any(|value| value == line),
            "missing {line}"
        );
    }

    // Speculative core emits vllm:spec_decode_* aliases consistent with flare_* counters,
    // including zero-based per-position counts up to configured draft depth.
    let mut spec = Metrics::new(100, 128, 0, 16);
    spec.speculative_draft_tokens = 3;
    let cold_spec = spec.render();
    for line in [
        "vllm:spec_decode_num_drafts_total 0",
        "vllm:spec_decode_num_draft_tokens_total 0",
        "vllm:spec_decode_num_accepted_tokens_total 0",
        "vllm:spec_decode_num_verified_tokens_total 0",
        "vllm:spec_decode_num_accepted_tokens_per_pos_total{position=\"0\"} 0",
        "vllm:spec_decode_num_accepted_tokens_per_pos_total{position=\"1\"} 0",
        "vllm:spec_decode_num_accepted_tokens_per_pos_total{position=\"2\"} 0",
    ] {
        assert!(
            cold_spec.lines().any(|value| value == line),
            "missing cold spec line {line}"
        );
    }
    assert!(!cold_spec.contains("vllm:spec_decode_num_draft_tokens_per_pos_total"));
    assert!(
        !cold_spec.contains("vllm:spec_decode_num_accepted_tokens_per_pos_total{position=\"3\"}")
    );

    spec.progress(120, 9, 1, &[(3, 2)]);
    let records = [CompletionRecord {
        status: 1,
        vector: Some(crate::execution::TokenVector {
            verification_width: 4,
            emitted_count: 3,
            offered_drafts: 3,
            accepted_drafts: 2,
            copy_offered_mask: 0,
            ..Default::default()
        }),
        ..Default::default()
    }];
    spec.speculative_completed(1, 4, 3, 500, &records);
    let warm_spec = spec.render();
    assert!(!warm_spec.contains("vllm:spec_decode_num_draft_tokens_per_pos_total"));
    for line in [
        "vllm:spec_decode_num_drafts_total 1",
        "vllm:spec_decode_num_draft_tokens_total 3",
        "vllm:spec_decode_num_accepted_tokens_total 2",
        "vllm:spec_decode_num_verified_tokens_total 3",
        "vllm:spec_decode_num_accepted_tokens_per_pos_total{position=\"0\"} 1",
        "vllm:spec_decode_num_accepted_tokens_per_pos_total{position=\"1\"} 1",
        "vllm:spec_decode_num_accepted_tokens_per_pos_total{position=\"2\"} 0",
    ] {
        assert!(
            warm_spec.lines().any(|value| value == line),
            "missing warm spec line {line}"
        );
    }
}

#[cfg(test)]
#[test]
fn multimodal_audio_diffusion_step_occupancy_and_input_metrics_round_trip() {
    let metrics = Metrics::new(64, 64, 0, 8);
    metrics.http_requests[Metrics::HTTP_REQUEST_AUDIO_SPEECH].fetch_add(2, Ordering::Relaxed);
    metrics.http_requests[Metrics::HTTP_REQUEST_AUDIO_TRANSCRIPTIONS]
        .fetch_add(3, Ordering::Relaxed);
    metrics.http_requests[Metrics::HTTP_REQUEST_AUDIO_TRANSLATIONS].fetch_add(1, Ordering::Relaxed);

    // Progressing steps across 1, 3, 32, and 64 lanes exercise the full
    // STEP_REQUEST_COUNTS grid; a zero-token no-op step records nothing.
    metrics.model_step_with_occupancy(3, 3, 5);
    metrics.model_step_with_occupancy(100, 1, 28);
    metrics.model_step_with_occupancy(32, 32, 0);
    metrics.model_step_with_occupancy(64, 64, 0);
    metrics.model_step_with_occupancy(0, 0, 8);

    // 48,000 samples at 16,000 Hz = 3.0 s input audio.
    metrics.observe_audio_input(48_000, 16_000);
    metrics.observe_audio_input(0, 16_000);

    // Fast turbo music/TTS synthesis: 300 ms elapsed for 30 s audio -> RTF = 0.01;
    // streaming voice synthesis: 1.5 s elapsed for 3.0 s audio -> RTF = 0.5, zero underrun;
    // stalled stream: 4.0 s elapsed for 2.0 s audio -> RTF = 2.0, 250 ms underrun.
    metrics.observe_first_audio(60 * MS);
    metrics.speech_completed(300 * MS, 30 * S, None);
    metrics.observe_first_audio(45 * MS);
    metrics.speech_completed(1500 * MS, 3 * S, Some(0));
    metrics.speech_completed(4 * S, 2 * S, Some(250 * MS));

    // Diffusion image (with 2 previews) and 8-step 49-frame video + MP4 muxing.
    metrics.diffusion_preview_emitted();
    metrics.diffusion_preview_emitted();
    metrics.diffusion_completed(
        100 * MS,
        Some(150 * MS),
        2150 * MS,
        1600 * MS,
        28,
        350 * MS,
        DiffusionOutputMetric::Image,
    );
    metrics.diffusion_completed(
        200 * MS,
        Some(220 * MS),
        3720 * MS,
        2800 * MS,
        8,
        600 * MS,
        DiffusionOutputMetric::Video { frames: 49 },
    );
    metrics.observe_video_mux(15 * MS);

    let snap = metrics.snapshot(false);
    assert_eq!(snap.graph_padding_tokens, 33);
    let json = snap.json(false);
    for omitted in [
        "audio_input_ns",
        "audio_output_ns",
        "generated_images",
        "generated_image_previews",
        "generated_videos",
        "generated_video_frames",
    ] {
        assert!(json.get(omitted).is_none(), "unexpected Snapshot JSON field {omitted}");
    }
    assert_eq!(serde_json::from_value::<Snapshot>(json).unwrap(), snap);

    let prep = crate::frontend::images::ImagePreparationCounts {
        decoded_images: 10,
        prepared_images: 8,
        decoded_videos: 2,
        decoded_video_frames: 16,
        prepared_video_chunks: 8,
        decoded_source_capacity: 1024,
        decoded_source_bytes: 256,
    };
    let in_series = input_metrics(flare_selene::input::InputStats::default(), prep);
    assert!(in_series.contains(&(
        "input_decoded_videos_total",
        "counter",
        "Video MP4 clips probed and admitted for frame extraction.",
        2
    )));
    assert!(in_series.contains(&(
        "input_decoded_video_frames_total",
        "counter",
        "Video frames decoded from MP4 input clips.",
        16
    )));
    assert!(in_series.contains(&(
        "input_prepared_video_chunks_total",
        "counter",
        "Temporal video chunks resized and packed into vision input tensors.",
        8
    )));

    let text = metrics.render();
    for line in [
        "flare_http_requests_total{api=\"audio_speech\"} 2",
        "flare_http_requests_total{api=\"audio_transcriptions\"} 3",
        "flare_http_requests_total{api=\"audio_translations\"} 1",
        "flare_model_step_tokens_count 4",
        "flare_model_step_requests_count 4",
        "flare_model_step_requests_bucket{le=\"1\"} 1",
        "flare_model_step_requests_bucket{le=\"4\"} 2",
        "flare_model_step_requests_bucket{le=\"16\"} 2",
        "flare_model_step_requests_bucket{le=\"32\"} 3",
        "flare_model_step_requests_bucket{le=\"64\"} 4",
        "flare_model_step_requests_sum 100",
        "flare_graph_padding_tokens_total 33",
        "flare_audio_input_duration_seconds_count 1",
        "flare_audio_input_duration_seconds_sum 3",
        "flare_time_to_first_audio_seconds_count 2",
        "flare_audio_speech_e2e_seconds_count 3",
        "flare_audio_output_duration_seconds_count 3",
        "flare_audio_output_duration_seconds_sum 35",
        "flare_audio_speech_rtf_bucket{le=\"0.01\"} 1",
        "flare_audio_speech_rtf_bucket{le=\"0.5\"} 2",
        "flare_audio_speech_rtf_bucket{le=\"2\"} 3",
        "flare_audio_speech_rtf_count 3",
        "flare_audio_stream_underrun_seconds_bucket{le=\"0\"} 1",
        "flare_audio_stream_underrun_seconds_bucket{le=\"0.25\"} 2",
        "flare_audio_stream_underrun_seconds_count 2",
        "flare_diffusion_queue_seconds_count 2",
        "flare_diffusion_inference_seconds_count 2",
        "flare_diffusion_e2e_seconds_count 2",
        "flare_diffusion_decode_seconds_count 2",
        "flare_diffusion_denoise_step_seconds_count 2",
        "flare_diffusion_steps_bucket{le=\"8\"} 1",
        "flare_diffusion_steps_bucket{le=\"28\"} 2",
        "flare_diffusion_steps_sum 36",
        "flare_generated_images_total 1",
        "flare_generated_image_previews_total 2",
        "flare_generated_videos_total 1",
        "flare_generated_video_frames_total 49",
        "flare_video_mux_seconds_count 1",
    ] {
        assert!(text.lines().any(|value| value == line), "missing {line}");
    }
}
