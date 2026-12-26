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
    sync::atomic::{AtomicBool, AtomicU64, Ordering},
};

pub(super) mod scheduler;

pub(super) fn input_metrics(
    stats: flare_selene::input::InputStats,
    preparation: crate::frontend::images::ImagePreparationCounts,
) -> Vec<(&'static str, &'static str, &'static str, u64)> {
    vec![
        ("input_decoded_images_total", "counter", "Images decoded from encoded request sources.", preparation.decoded_images),
        ("input_prepared_images_total", "counter", "Images resized and converted into vision input tensors.", preparation.prepared_images),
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
    execution::{CompletionRecord, GraphKind, REQUEST_LANES},
    output::OutputPhase,
    scheduler::{RequestPhase, SchedulerStats},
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
    metrics: &'a Metrics,
    delta: u64,
}

impl Drop for GaugeGuard<'_> {
    fn drop(&mut self) {
        let _transition = self.metrics.transition();
        let _guard = self.metrics.lock_queue();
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

/// One anonymous phase sample for a reusable physical request slot.
///
/// Phase codes are 0=inactive, 1=unknown, 2=prefill, 3=decode/thinking,
/// 4=decode/writing, and 5=decode/tool_use. The slot is an opaque array index;
/// no request identifier or request content is exported.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub struct RequestPhaseRow {
    pub slot: u32,
    pub phase: u8,
    /// Visible model-generated tokens for the current request. `None` means
    /// unknown or inactive; it is never inferred from aggregate counters.
    pub generated: Option<u32>,
    /// Opaque per-admission generation used only to invalidate rate baselines.
    pub request_generation: Option<u64>,
}

impl Default for RequestPhaseRow {
    fn default() -> Self {
        // Missing phase data is unknown, not evidence of an inactive slot.
        Self { slot: 0, phase: 1, generated: None, request_generation: None }
    }
}

impl<'de> Deserialize<'de> for RequestPhaseRow {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        let value = serde_json::Value::deserialize(deserializer)?;
        let object = value
            .as_object()
            .ok_or_else(|| serde::de::Error::custom("expected a phase row object"))?;
        let mut row = Self::default();
        if let Some(slot) = object.get("slot") {
            row.slot = serde_json::from_value(slot.clone()).map_err(serde::de::Error::custom)?;
        }
        if let Some(phase) = object.get("phase") {
            let phase: u8 = serde_json::from_value(phase.clone())
                .map_err(serde::de::Error::custom)?;
            if phase > 5 {
                return Err(serde::de::Error::custom("phase must be between 0 and 5"));
            }
            row.phase = phase;
        }
        if let Some(generated) = object.get("generated") {
            row.generated = serde_json::from_value(generated.clone())
                .map_err(serde::de::Error::custom)?;
        }
        if let Some(generation) = object.get("request_generation") {
            row.request_generation = serde_json::from_value(generation.clone())
                .map_err(serde::de::Error::custom)?;
        }
        Ok(row)
    }
}

impl RequestPhaseRow {
    pub(crate) fn new(
        slot: u32,
        scheduler: Option<RequestPhase>,
        output: OutputPhase,
    ) -> Self {
        let phase = match scheduler {
            None => 0,
            Some(RequestPhase::Prefill) => 2,
            Some(RequestPhase::Decode) => match output {
                OutputPhase::Thinking => 3,
                OutputPhase::Writing => 4,
                OutputPhase::ToolUse => 5,
                OutputPhase::Unknown => 1,
            },
            // Other scheduler lifecycle states do not have a display phase.
            Some(_) => 1,
        };
        Self { slot, phase, generated: None, request_generation: None }
    }

    pub(crate) fn set_generated(&mut self, generated: Option<u32>) {
        self.generated = if matches!(self.phase, 2..=5) {
            generated
        } else {
            None
        };
    }
}

/// Phase rows are sized to the scheduler's request capacity. The accompanying
/// capacity field lets consumers distinguish a complete variable-length snapshot
/// from a partial scrape.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(transparent)]
pub struct RequestPhaseRows(pub Vec<RequestPhaseRow>);

impl RequestPhaseRows {
    /// Explicitly inactive rows used by a live scheduler snapshot.
    #[cfg(test)]
    pub(crate) fn inactive() -> Self {
        Self::inactive_with_capacity(REQUEST_LANES)
    }

    pub(crate) fn inactive_with_capacity(capacity: usize) -> Self {
        Self(
            (0..capacity)
                .map(|slot| RequestPhaseRow {
                    slot: slot as u32,
                    phase: 0,
                    generated: None,
                    request_generation: None,
                })
                .collect(),
        )
    }

    pub(crate) fn unknown_with_capacity(capacity: usize) -> Self {
        Self(
            (0..capacity)
                .map(|slot| RequestPhaseRow {
                    slot: slot as u32,
                    phase: 1,
                    generated: None,
                    request_generation: None,
                })
                .collect(),
        )
    }
}

impl Default for RequestPhaseRows {
    fn default() -> Self {
        // A missing request_phase field is incomplete data, so every row is
        // unknown until the worker publishes a real snapshot.
        Self::unknown_with_capacity(REQUEST_LANES)
    }
}

fn normalized_request_phases(
    rows: RequestPhaseRows,
    expected_capacity: usize,
) -> RequestPhaseRows {
    let valid = rows.0.len() == expected_capacity
        && rows
            .0
            .iter()
            .enumerate()
            .all(|(slot, row)| row.slot as usize == slot && row.phase <= 5);
    if valid {
        rows
    } else {
        RequestPhaseRows::unknown_with_capacity(expected_capacity)
    }
}

#[derive(Clone, Debug)]
struct LiveTelemetry {
    phases: RequestPhaseRows,
    prefill_tokens: u64,
    decode_tokens: u64,
    capacity: usize,
}

impl Default for LiveTelemetry {
    fn default() -> Self {
        Self {
            phases: RequestPhaseRows::default(),
            prefill_tokens: 0,
            decode_tokens: 0,
            capacity: REQUEST_LANES,
        }
    }
}

/// Point-in-time serving counters and gauges for dashboards.
///
/// `GET /metrics?format=json` serializes this structure with its field names as
/// keys. Totals count from server start; `active`, `pending`, the page fields,
/// and the host record fields are instantaneous gauges. Fields absent from a
/// serialized snapshot deserialize as zero.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct Snapshot {
    /// Prompt tokens consumed by completed prefill work, excluding padding and prefix reuse.
    pub prefill_tokens: u64,
    /// Process-start epoch in nanoseconds, used only for telemetry baselines.
    pub instance_epoch_ns: u64,
    /// Committed generated tokens, including EOS and tokens withheld by text stops.
    pub generated_tokens: u64,
    /// Sum of first-generated-token latencies in nanoseconds. Zero when no samples exist.
    pub time_to_first_token_ns_sum: u64,
    /// Number of first-generated-token latency samples. Zero means TTFT is unknown.
    pub time_to_first_token_count: u64,
    /// Anonymous current phase for each reusable physical request slot.
    pub request_phase: RequestPhaseRows,
    /// Number of rows in `request_phase`, allowing consumers to validate complete
    /// variable-capacity snapshots without confusing missing rows with inactive slots.
    pub request_phase_capacity: usize,
    /// Tokens committed by validated live prefill scheduler steps since server start.
    pub live_prefill_tokens: u64,
    /// Tokens committed by validated live decode scheduler steps since server start.
    pub live_decode_tokens: u64,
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
    /// Requests waiting for readmission in the parked queue.
    pub parked: u64,
    /// Requests waiting in the worker's receiver ingress queue.
    pub ingress_pending: u64,
    /// Whether queue state is stable for derived flying/queued/total values.
    pub queue_stable: bool,
    /// Requests admitted into a physical model slot.
    pub admitted: u64,
    /// Served HTTP and Decisions requests whose generation and output validation completed successfully, plus direct `ModelRuntime::generate*` requests whose model generation completed successfully.
    pub completed: u64,
    /// Requests cancelled or disconnected before output validation completes.
    pub cancelled: u64,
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
}

macro_rules! snapshot_default {
    ($($field:ident),* $(,)?) => {
        Snapshot {
            $($field: Default::default(),)*
            request_phase: RequestPhaseRows::default(),
            request_phase_capacity: REQUEST_LANES,
        }
    };
}

impl Default for Snapshot {
    fn default() -> Self {
        snapshot_default!(
            prefill_tokens,
            instance_epoch_ns,
            generated_tokens,
            time_to_first_token_ns_sum,
            time_to_first_token_count,
            live_prefill_tokens,
            live_decode_tokens,
            draft_steps,
            verify_steps,
            verification_drafts,
            verification_rounds,
            accepted_drafts,
            draft_rounds,
            active,
            pending,
            parked,
            ingress_pending,
            queue_stable,
            admitted,
            completed,
            cancelled,
            reasoning_budget_cuts,
            failed,
            replay_gpu_ns,
            replay_readiness_wait_ns,
            grammar_readiness_wait_ns,
            replay_readiness_samples,
            reused_tokens,
            cached_pages,
            cached_pages_pinned,
            cached_pages_idle,
            request_kv_pages,
            reserved_kv_pages,
            free_pages,
            total_pages,
            page_tokens,
            host_hits,
            host_reused_tokens,
            host_memory_records,
            host_disk_records,
            host_bytes_out,
            host_bytes_in,
            decode_weight_bytes
        )
    }
}

macro_rules! snapshot_assign {
    ($snapshot:ident, $object:ident, $($field:ident),* $(,)?) => {
        $(
            if let Some(value) = $object.get(stringify!($field)) {
                $snapshot.$field = serde_json::from_value(value.clone())
                    .map_err(serde::de::Error::custom)?;
            }
        )*
    };
}

impl<'de> Deserialize<'de> for Snapshot {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        let value = serde_json::Value::deserialize(deserializer)?;
        let object = value
            .as_object()
            .ok_or_else(|| serde::de::Error::custom("expected a snapshot object"))?;
        let rows_value = object.get("request_phase");
        let rows_len = match rows_value {
            Some(value) => value
                .as_array()
                .ok_or_else(|| serde::de::Error::custom("request_phase must be an array"))?
                .len(),
            None => REQUEST_LANES,
        };
        let capacity = match object.get("request_phase_capacity") {
            Some(value) => value
                .as_u64()
                .ok_or_else(|| serde::de::Error::custom("request_phase_capacity must be an integer"))?
                as usize,
            None if rows_len == REQUEST_LANES => REQUEST_LANES,
            None => {
                return Err(serde::de::Error::custom(
                    "request_phase_capacity is required for variable row counts",
                ))
            }
        };
        if capacity == 0 || capacity != rows_len {
            return Err(serde::de::Error::custom(
                "request_phase_capacity must be positive and match the row count",
            ));
        }
        if let Some(rows) = rows_value.and_then(|value| value.as_array()) {
            for (index, row) in rows.iter().enumerate() {
                let slot = row
                    .get("slot")
                    .and_then(|value| value.as_u64())
                    .ok_or_else(|| serde::de::Error::custom("phase row slot must be an integer"))?;
                if slot != index as u64 {
                    return Err(serde::de::Error::custom(
                        "phase rows must have contiguous slot IDs starting at zero",
                    ));
                }
                let phase = row
                    .get("phase")
                    .and_then(|value| value.as_u64())
                    .ok_or_else(|| serde::de::Error::custom("phase row phase must be an integer"))?;
                if phase > 5 {
                    return Err(serde::de::Error::custom("phase must be between 0 and 5"));
                }
            }
        }

        let mut snapshot = Self::default();
        snapshot_assign!(
            snapshot,
            object,
            prefill_tokens,
            instance_epoch_ns,
            generated_tokens,
            time_to_first_token_ns_sum,
            time_to_first_token_count,
            live_prefill_tokens,
            live_decode_tokens,
            draft_steps,
            verify_steps,
            verification_drafts,
            verification_rounds,
            accepted_drafts,
            draft_rounds,
            active,
            pending,
            parked,
            ingress_pending,
            queue_stable,
            admitted,
            completed,
            cancelled,
            reasoning_budget_cuts,
            failed,
            replay_gpu_ns,
            replay_readiness_wait_ns,
            grammar_readiness_wait_ns,
            replay_readiness_samples,
            reused_tokens,
            cached_pages,
            cached_pages_pinned,
            cached_pages_idle,
            request_kv_pages,
            reserved_kv_pages,
            free_pages,
            total_pages,
            page_tokens,
            host_hits,
            host_reused_tokens,
            host_memory_records,
            host_disk_records,
            host_bytes_out,
            host_bytes_in,
            decode_weight_bytes
        );
        if let Some(rows) = rows_value {
            snapshot.request_phase = serde_json::from_value(rows.clone())
                .map_err(serde::de::Error::custom)?;
            snapshot.request_phase_capacity = capacity;
        }
        Ok(snapshot)
    }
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

/// Fixed-bucket Prometheus histogram: per-bucket observations and the sum of the
/// observed values, both in observation units.
struct Histogram<const N: usize> {
    counts: [AtomicU64; N],
    sum: AtomicU64,
    // Observations and scrapes must not observe a new count with an old sum.
    lock: std::sync::Mutex<()>,
}

impl<const N: usize> Default for Histogram<N> {
    fn default() -> Self {
        Self {
            counts: std::array::from_fn(|_| AtomicU64::new(0)),
            sum: AtomicU64::new(0),
            lock: std::sync::Mutex::new(()),
        }
    }
}

struct HistogramSnapshot<const N: usize> {
    counts: [u64; N],
    sum: u64,
}

impl<const N: usize> HistogramSnapshot<N> {
    fn render(&self, text: &mut String, name: &str, help: &str, buckets: &Buckets<N>) {
        let _ = writeln!(
            text,
            "# HELP flare_{name} {help}\n# TYPE flare_{name} histogram"
        );
        let mut cumulative = 0;
        for (count, &bound) in self.counts.iter().zip(&buckets.bounds) {
            cumulative += *count;
            let _ = write!(text, "flare_{name}_bucket{{le=\"");
            if bound == u64::MAX {
                text.push_str("+Inf");
            } else {
                buckets.write_exposed(text, bound);
            }
            let _ = writeln!(text, "\"}} {cumulative}");
        }
        let _ = write!(text, "flare_{name}_sum ");
        buckets.write_exposed(text, self.sum);
        let _ = writeln!(text, "\nflare_{name}_count {cumulative}");
    }
}

impl<const N: usize> Histogram<N> {
    fn observe(&self, buckets: &Buckets<N>, value: u64) {
        let _guard = self.lock.lock().unwrap_or_else(|error| error.into_inner());
        let index = buckets.index(value);
        self.sum.fetch_add(value, Ordering::Relaxed);
        self.counts[index].fetch_add(1, Ordering::Relaxed);
    }

    /// Adds a plain store of bucket counts and their sum, which shares this
    /// histogram's buckets.
    fn absorb(&self, counts: &[u32; N], sum: u64) {
        let _guard = self.lock.lock().unwrap_or_else(|error| error.into_inner());
        for (count, added) in self.counts.iter().zip(counts) {
            if *added != 0 {
                count.fetch_add(u64::from(*added), Ordering::Relaxed);
            }
        }
        self.sum.fetch_add(sum, Ordering::Relaxed);
    }

    fn snapshot(&self) -> HistogramSnapshot<N> {
        let _guard = self.lock.lock().unwrap_or_else(|error| error.into_inner());
        HistogramSnapshot {
            counts: std::array::from_fn(|index| self.counts[index].load(Ordering::Relaxed)),
            sum: self.sum.load(Ordering::Relaxed),
        }
    }

    fn sum_and_count(&self) -> (u64, u64) {
        let snapshot = self.snapshot();
        let count = snapshot.counts.iter().fold(0u64, |total, count| {
            total.saturating_add(*count)
        });
        (snapshot.sum, count)
    }

    fn render(&self, text: &mut String, name: &str, help: &str, buckets: &Buckets<N>) {
        self.snapshot().render(text, name, help, buckets);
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

/// Serializes the final producer health check/send with worker teardown.
pub(super) struct ProducerGate {
    pub(super) accepting: bool,
    pub(super) sleep_paused: bool,
    active: usize,
}

impl Default for ProducerGate {
    fn default() -> Self {
        Self { accepting: true, sleep_paused: false, active: 0 }
    }
}

#[derive(Clone, Copy)]
pub(super) struct ProducerGateSnapshot {
    pub(super) accepting: bool,
    pub(super) sleep_paused: bool,
}

/// Registered for the complete producer operation, including validation and
/// any rejection settlement. Drop releases the teardown barrier.
pub(super) struct ProducerGuard<'a> {
    metrics: &'a Metrics,
    registered: bool,
    snapshot: ProducerGateSnapshot,
}

impl ProducerGuard<'_> {
    pub(super) fn is_registered(&self) -> bool {
        self.registered
    }

    /// Immutable registration snapshot used for unregistered late rejections.
    pub(super) fn snapshot(&self) -> ProducerGateSnapshot {
        self.snapshot
    }

    /// Consistent final snapshot for a registered producer's send decision.
    pub(super) fn current_snapshot(&self) -> ProducerGateSnapshot {
        let gate = self.metrics.lock_producer_gate();
        ProducerGateSnapshot {
            accepting: gate.accepting,
            sleep_paused: gate.sleep_paused,
        }
    }
}

impl Drop for ProducerGuard<'_> {
    fn drop(&mut self) {
        if !self.registered {
            return;
        }
        let mut gate = self.metrics.lock_producer_gate();
        gate.active = gate.active.saturating_sub(1);
        if gate.active == 0 {
            self.metrics.producer_idle.notify_all();
        }
    }
}

#[derive(Default)]
pub(super) struct Metrics {
    pub scheduler_trace: scheduler::SchedulerMetrics,
    pub prefill_plot: std::sync::OnceLock<Box<super::dashboard::PrefillPlot>>,
    total_pages: u64,
    instance_epoch_ns: u64,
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
    live: std::sync::Mutex<LiveTelemetry>,
    accepted_drafts: AtomicU64,
    draft_rounds: AtomicU64,
    verification_drafts: AtomicU64,
    verification_rounds: AtomicU64,
    speculative_draft_tokens: u64,
    pub(super) finished: [AtomicU64; FinishReason::LABELS.len()],
    pub admitted: AtomicU64,
    pub http_requests: [AtomicU64; 9],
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
    admission_rejections: [AtomicU64; AdmissionLimit::ALL.len()],
    pub reasoning_budget_cuts: AtomicU64,
    pub cancelled: AtomicU64,
    pub failed: AtomicU64,
    replay_gpu_ns: AtomicU64,
    replay_readiness_wait_ns: AtomicU64,
    grammar_readiness_wait_ns: AtomicU64,
    replay_readiness_samples: AtomicU64,
    launches: [AtomicU64; 13],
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
    // Tracks complete producer operations and serializes their final send checks.
    producer_gate: std::sync::Mutex<ProducerGate>,
    producer_idle: std::sync::Condvar,
    // Serializes all request-queue gauge writers and snapshot/render readers.
    queue_lock: std::sync::Mutex<()>,
    queue_dirty: AtomicBool,
    queue_reconcile_pending: AtomicBool,
    queue_transitions: AtomicU64,
    pub(super) queue_terminal_pending: AtomicU64,
    pub(super) output_pending: AtomicU64,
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
    /// Requests waiting in the worker receiver ingress queue, counted per request
    /// rather than per batch message.
    pub ingress_pending: AtomicU64,
    /// Packed `(parked_requests << 32) | swapped_requests` so both queue gauges
    /// are always read consistently in one load and
    /// `flare_swapped_requests <= flare_parked_requests` holds on every scrape.
    parked_and_swapped: AtomicU64,
    host_lookups: AtomicU64,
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
    learned_draft_steps: AtomicU64,
    pub sampling_clamps: super::request::clamps::SamplingClampCounts,
}

/// Marks a logical request-queue transition. Derived queue values remain
/// unknown until the transition has ended and metrics have been republished.
pub(super) struct QueueTransitionGuard<'a> {
    metrics: &'a Metrics,
    armed: bool,
}

impl QueueTransitionGuard<'_> {
    /// Finishes a transition while `queue_lock` is already held. `publish`
    /// permits clearing the dirty mark only when no other transition remains.
    pub(super) fn complete_unlocked(&mut self, publish: bool) {
        if !self.armed {
            return;
        }
        self.metrics
            .queue_transitions
            .fetch_sub(1, Ordering::AcqRel);
        self.armed = false;
        if publish
            && !self.metrics.queue_reconcile_pending.load(Ordering::Acquire)
            && self.metrics.queue_transitions.load(Ordering::Acquire) == 0
            && self.metrics.queue_terminal_pending.load(Ordering::Acquire) == 0
        {
            self.metrics.queue_dirty.store(false, Ordering::Release);
        } else {
            self.metrics.queue_dirty.store(true, Ordering::Release);
        }
    }
}

impl Drop for QueueTransitionGuard<'_> {
    fn drop(&mut self) {
        if !self.armed {
            return;
        }
        let _guard = self.metrics.lock_queue();
        self.complete_unlocked(false);
    }
}

impl Metrics {
    pub fn new(total_pages: u32, page_tokens: usize, decode_weight_bytes: u64, token_capacity: usize) -> Self {
        Self {
            total_pages: total_pages as u64,
            instance_epoch_ns: super::process::start_time_ns(),
            device_pages: total_pages as u64,
            page_tokens: page_tokens as u64,
            decode_weight_bytes,
            speculative: (0..=crate::execution::REQUEST_LANES)
                .map(|_| (0..token_capacity).map(|_| RoundMetrics::default()).collect())
                .collect(),
            draft_sources: (0..token_capacity.saturating_sub(1)).map(|_| Default::default()).collect(),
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

    pub(super) fn lock_queue(&self) -> std::sync::MutexGuard<'_, ()> {
        self.queue_lock
            .lock()
            .unwrap_or_else(|error| error.into_inner())
    }

    pub(super) fn lock_producer_gate(&self) -> std::sync::MutexGuard<'_, ProducerGate> {
        self.producer_gate
            .lock()
            .unwrap_or_else(|error| error.into_inner())
    }

    /// Registers a producer before validation or request construction. If the
    /// gate is already closed, the returned guard is unregistered and callers
    /// reject immediately without creating requests or changing metrics.
    pub(super) fn begin_producer(&self) -> ProducerGuard<'_> {
        let mut gate = self.lock_producer_gate();
        let snapshot = ProducerGateSnapshot {
            accepting: gate.accepting,
            sleep_paused: gate.sleep_paused,
        };
        let registered = snapshot.accepting;
        if registered {
            gate.active += 1;
        }
        ProducerGuard { metrics: self, registered, snapshot }
    }

    /// Pauses admission for a sleep drain and waits for all registered producers.
    pub(super) fn pause_producer_gate(&self) {
        {
            let mut gate = self.lock_producer_gate();
            gate.accepting = false;
            gate.sleep_paused = true;
        }
        self.wait_for_producers();
    }

    /// Reopens admission after a successful wake or recoverable sleep rollback.
    pub(super) fn reopen_producer_gate(&self) {
        let mut gate = self.lock_producer_gate();
        gate.accepting = true;
        gate.sleep_paused = false;
    }

    /// Closes admission for teardown and waits for every registered producer,
    /// including its rejection settlement, before final queue reconciliation.
    pub(super) fn close_producer_gate(&self) {
        {
            let mut gate = self.lock_producer_gate();
            gate.accepting = false;
            gate.sleep_paused = false;
        }
        self.wait_for_producers();
    }

    fn wait_for_producers(&self) {
        let mut gate = self.lock_producer_gate();
        while gate.active != 0 {
            gate = self
                .producer_idle
                .wait(gate)
                .unwrap_or_else(|error| error.into_inner());
        }
    }

    /// Starts a transition while `queue_lock` is already held.
    pub(super) fn transition_unlocked(&self) -> QueueTransitionGuard<'_> {
        self.queue_dirty.store(true, Ordering::Release);
        self.queue_transitions.fetch_add(1, Ordering::AcqRel);
        QueueTransitionGuard { metrics: self, armed: true }
    }

    pub(super) fn transition(&self) -> QueueTransitionGuard<'_> {
        let _guard = self.lock_queue();
        self.transition_unlocked()
    }

    /// Whether queue gauges and phases have a complete published snapshot,
    /// ignoring deferred-output stability (which is tracked separately).
    pub(super) fn queue_publication_clean(&self) -> bool {
        !self.queue_reconcile_pending.load(Ordering::Acquire)
            && self.queue_transitions.load(Ordering::Acquire) == 0
            && self.queue_terminal_pending.load(Ordering::Acquire) == 0
            && !self.queue_dirty.load(Ordering::Acquire)
    }

    pub(super) fn queue_is_stable(&self) -> bool {
        !self.queue_reconcile_pending.load(Ordering::Acquire)
            && self.queue_transitions.load(Ordering::Acquire) == 0
            && self.queue_terminal_pending.load(Ordering::Acquire) == 0
            && self.output_pending.load(Ordering::Acquire) == 0
            && !self.queue_dirty.load(Ordering::Acquire)
    }

    /// Called with `queue_lock` held after queue gauges and request phases have
    /// been published together. Active transitions keep the dirty mark until a
    /// later complete publication; deferred output is tracked separately.
    pub(super) fn queue_update_complete_unlocked(&self) {
        if !self.queue_reconcile_pending.load(Ordering::Acquire)
            && self.queue_transitions.load(Ordering::Acquire) == 0
            && self.queue_terminal_pending.load(Ordering::Acquire) == 0
        {
            self.queue_dirty.store(false, Ordering::Release);
        }
    }

    /// Marks worker teardown until scheduler resources are released and the
    /// final queue/phase snapshot has been published.
    pub(super) fn queue_reconcile_started(&self) {
        let _guard = self.lock_queue();
        self.queue_reconcile_pending.store(true, Ordering::Release);
        self.queue_dirty.store(true, Ordering::Release);
    }

    /// Allows the next complete publication to clear the teardown dirty mark.
    pub(super) fn queue_reconcile_completed(&self) {
        let _guard = self.lock_queue();
        self.queue_reconcile_pending.store(false, Ordering::Release);
        self.queue_dirty.store(true, Ordering::Release);
    }

    /// Records a final queue/slot removal while `queue_lock` is held. The
    /// dirty mark remains until the next complete publication.
    pub(super) fn queue_removal_unlocked(&self, release_terminal: bool) {
        self.queue_dirty.store(true, Ordering::Release);
        if release_terminal {
            self.queue_terminal_pending.fetch_sub(1, Ordering::AcqRel);
        }
    }

    pub(super) fn park_request(&self, swapped: bool) -> GaugeGuard<'_> {
        let _transition = self.transition();
        let _guard = self.lock_queue();
        self.park_request_unlocked(swapped)
    }

    pub(super) fn park_request_unlocked(&self, swapped: bool) -> GaugeGuard<'_> {
        let delta = (1u64 << 32) | u64::from(swapped);
        self.parked_and_swapped.fetch_add(delta, Ordering::Relaxed);
        GaugeGuard {
            counter: &self.parked_and_swapped,
            metrics: self,
            delta,
        }
    }

    pub(super) fn finish_request(&self, reason: FinishReason) {
        let _transition = self.transition();
        let _guard = self.lock_queue();
        self.finish_request_unlocked(reason);
    }

    pub(super) fn increment_completed(&self) {
        let _transition = self.transition();
        let _guard = self.lock_queue();
        self.increment_completed_unlocked();
    }

    pub(super) fn increment_completed_unlocked(&self) {
        self.completed.fetch_add(1, Ordering::Relaxed);
    }

    pub(super) fn increment_cancelled(&self) {
        let _transition = self.transition();
        let _guard = self.lock_queue();
        self.increment_cancelled_unlocked();
    }

    pub(super) fn increment_cancelled_unlocked(&self) {
        self.cancelled.fetch_add(1, Ordering::Relaxed);
    }

    pub(super) fn increment_failed(&self) {
        let _transition = self.transition();
        let _guard = self.lock_queue();
        self.increment_failed_unlocked();
    }

    pub(super) fn increment_failed_unlocked(&self) {
        self.failed.fetch_add(1, Ordering::Relaxed);
    }

    pub(super) fn finish_request_unlocked(&self, reason: FinishReason) {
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

    pub fn progress(&self, prefill: u64, generated: usize, accepted: u64, rounds: u64,
        verification_drafts: u64, verification_rounds: u64) {
        for (counter, value) in [
            (&self.prefill_tokens, prefill),
            (&self.generated_tokens, generated as u64),
            (&self.accepted_drafts, accepted),
            (&self.draft_rounds, rounds),
            (&self.verification_drafts, verification_drafts),
            (&self.verification_rounds, verification_rounds),
        ] {
            if value != 0 {
                counter.fetch_add(value, Ordering::Relaxed);
            }
        }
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

    /// Publishes one coherent phase snapshot. Slot numbers are normalized to
    /// the fixed array indices so callers cannot introduce request identities.
    pub fn update_request_phases(&self, rows: RequestPhaseRows) {
        let expected_capacity = rows.0.len();
        self.update_request_phases_with_capacity(rows, expected_capacity);
    }

    pub fn update_request_phases_with_capacity(
        &self,
        rows: RequestPhaseRows,
        expected_capacity: usize,
    ) {
        let mut live = self
            .live
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        live.capacity = expected_capacity;
        live.phases = normalized_request_phases(rows, expected_capacity);
    }

    fn live_snapshot(&self) -> LiveTelemetry {
        self
            .live
            .lock()
            .unwrap_or_else(|error| error.into_inner())
            .clone()
    }

    /// Publishes validated step-level work and its phase snapshot together.
    /// Completed-request counters and host-forced output remain separate.
    pub fn live_progress(&self, prefill: u64, decode: u64, rows: RequestPhaseRows) {
        let expected_capacity = rows.0.len();
        self.live_progress_with_capacity(prefill, decode, rows, expected_capacity);
    }

    pub fn live_progress_with_capacity(
        &self,
        prefill: u64,
        decode: u64,
        rows: RequestPhaseRows,
        expected_capacity: usize,
    ) {
        let mut live = self
            .live
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        live.prefill_tokens = live.prefill_tokens.saturating_add(prefill);
        live.decode_tokens = live.decode_tokens.saturating_add(decode);
        live.capacity = expected_capacity;
        live.phases = normalized_request_phases(rows, expected_capacity);
    }

    /// Publishes scheduler gauges, live counters, and phase rows as one queue
    /// snapshot. The caller holds `queue_lock` across the whole operation.
    pub(super) fn publish_telemetry_unlocked(
        &self,
        stats: SchedulerStats,
        pending: usize,
        prefill: u64,
        decode: u64,
        rows: RequestPhaseRows,
        expected_capacity: usize,
    ) {
        self.scheduler_with_pending_unlocked(stats, pending);
        self.live_progress_with_capacity(prefill, decode, rows, expected_capacity);
        self.queue_update_complete_unlocked();
    }

    pub fn persistent_worker_snapshot(&self) -> Option<crate::execution::PersistentWorkerSnapshot> {
        self.persistent_worker
            .as_ref()
            .map(crate::execution::PersistentWorkerReader::snapshot)
    }

    fn scheduler_stats(&self) -> SchedulerStats {
        SchedulerStats {
            cache_lookups: self.cache_lookups.load(Ordering::Relaxed),
            cache_hits: self.cache_hits.load(Ordering::Relaxed),
            cache_lookup_tokens: self.cache_lookup_tokens.load(Ordering::Relaxed),
            reused_tokens: self.reused_tokens.load(Ordering::Relaxed),
            snapshot_publications: self.snapshot_publications.load(Ordering::Relaxed),
            snapshot_evictions: self.snapshot_evictions.load(Ordering::Relaxed),
            message_checkpoints: self.message_checkpoints.load(Ordering::Relaxed),
            prompt_checkpoints: self.prompt_checkpoints.load(Ordering::Relaxed),
            active_requests: self.active_requests.load(Ordering::Relaxed) as usize,
            free_slots: self.free_slots.load(Ordering::Relaxed) as usize,
            retiring_slots: self.retiring_slots.load(Ordering::Relaxed) as usize,
            free_pages: self.free_pages.load(Ordering::Relaxed) as usize,
            free_device_pages: self.free_device_pages.load(Ordering::Relaxed) as usize,
            free_host_pages: self.free_host_pages.load(Ordering::Relaxed) as usize,
            device_pages_demoted: self.device_pages_demoted.load(Ordering::Relaxed),
            device_pages_promoted: self.device_pages_promoted.load(Ordering::Relaxed),
            free_snapshots: self.free_snapshots.load(Ordering::Relaxed) as usize,
            snapshot_capacity: self.snapshot_capacity.load(Ordering::Relaxed) as usize,
            snapshot_backing_pages: self.snapshot_backing_pages.load(Ordering::Relaxed) as usize,
            cached_checkpoints: self.cached_checkpoints.load(Ordering::Relaxed) as usize,
            cached_pages: (self.cached_pages_packed.load(Ordering::Relaxed) >> 32) as usize,
            cached_pages_pinned: self.cached_pages_packed.load(Ordering::Relaxed) as u32 as usize,
            request_kv_pages: (self.request_and_reserved_pages.load(Ordering::Relaxed) >> 32) as usize,
            reserved_kv_pages: self.request_and_reserved_pages.load(Ordering::Relaxed) as u32 as usize,
            host_lookups: self.host_lookups.load(Ordering::Relaxed),
            host_hits: self.host_hits.load(Ordering::Relaxed),
            host_reused_tokens: self.host_reused_tokens.load(Ordering::Relaxed),
            inbound_waiting: self.host_inbound_waiting.load(Ordering::Relaxed) as usize,
            preemptions: self.preemptions.load(Ordering::Relaxed),
            checkpoint_anchor_captures: self.checkpoint_captures[0].load(Ordering::Relaxed),
            checkpoint_message_captures: self.checkpoint_captures[1].load(Ordering::Relaxed),
            checkpoint_endpoint_captures: self.checkpoint_captures[2].load(Ordering::Relaxed),
            checkpoint_skip_unknown_cost: self.checkpoint_skips[0].load(Ordering::Relaxed),
            checkpoint_skip_work_budget: self.checkpoint_skips[1].load(Ordering::Relaxed),
            checkpoint_skip_storage: self.checkpoint_skips[2].load(Ordering::Relaxed),
            checkpoint_extra_work_ns: self.checkpoint_extra_work_ns.load(Ordering::Relaxed),
            checkpoint_anchor_guards: self.checkpoint_anchor_guards.load(Ordering::Relaxed) as usize,
        }
    }

    pub fn snapshot(&self, learned_drafter: bool) -> Snapshot {
        let (
            stats,
            pending,
            parked,
            ingress_pending,
            admitted,
            completed,
            cancelled,
            failed,
            queue_stable,
            live,
            (time_to_first_token_ns_sum, time_to_first_token_count),
        ) = {
            let _queue_guard = self.lock_queue();
            (
                self.scheduler_stats(),
                self.pending.load(Ordering::Relaxed),
                self.parked_and_swapped.load(Ordering::Relaxed) >> 32,
                self.ingress_pending.load(Ordering::Relaxed),
                self.admitted.load(Ordering::Relaxed),
                self.completed.load(Ordering::Relaxed),
                self.cancelled.load(Ordering::Relaxed),
                self.failed.load(Ordering::Relaxed),
                self.queue_is_stable(),
                self.live_snapshot(),
                self.time_to_first_token.sum_and_count(),
            )
        };
        let LiveTelemetry {
            phases,
            prefill_tokens: live_prefill_tokens,
            decode_tokens: live_decode_tokens,
            capacity: request_phase_capacity,
        } = live;
        let mut snapshot = Snapshot {
            draft_steps: if learned_drafter { self.learned_draft_steps.load(Ordering::Relaxed) } else { 0 },
            prefill_tokens: self.prefill_tokens.load(Ordering::Relaxed),
            instance_epoch_ns: self.instance_epoch_ns,
            generated_tokens: self.generated_tokens.load(Ordering::Relaxed),
            time_to_first_token_ns_sum,
            time_to_first_token_count,
            request_phase: phases,
            request_phase_capacity,
            live_prefill_tokens,
            live_decode_tokens,
            accepted_drafts: self.accepted_drafts.load(Ordering::Relaxed),
            draft_rounds: self.draft_rounds.load(Ordering::Relaxed),
            verification_drafts: self.verification_drafts.load(Ordering::Relaxed),
            verification_rounds: self.verification_rounds.load(Ordering::Relaxed),
            active: stats.active_requests as u64,
            pending,
            parked,
            ingress_pending,
            queue_stable,
            admitted,
            completed,
            cancelled,
            reasoning_budget_cuts: self.reasoning_budget_cuts.load(Ordering::Relaxed),
            failed,
            replay_gpu_ns: self.replay_gpu_ns.load(Ordering::Relaxed),
            replay_readiness_wait_ns: self.replay_readiness_wait_ns.load(Ordering::Relaxed),
            grammar_readiness_wait_ns: self.grammar_readiness_wait_ns.load(Ordering::Relaxed),
            replay_readiness_samples: self.replay_readiness_samples.load(Ordering::Relaxed),
            reused_tokens: stats.reused_tokens,
            cached_pages: stats.cached_pages as u64,
            cached_pages_pinned: stats.cached_pages_pinned as u64,
            cached_pages_idle: stats.cached_pages_idle() as u64,
            request_kv_pages: stats.request_kv_pages as u64,
            reserved_kv_pages: stats.reserved_kv_pages as u64,
            free_pages: stats.free_pages as u64,
            total_pages: self.total_pages,
            page_tokens: self.page_tokens,
            host_hits: stats.host_hits,
            host_reused_tokens: stats.host_reused_tokens,
            host_memory_records: self.host_memory_records.load(Ordering::Relaxed),
            host_disk_records: self.host_disk_records.load(Ordering::Relaxed),
            host_bytes_out: self.host_bytes_out.load(Ordering::Relaxed),
            host_bytes_in: self.host_bytes_in.load(Ordering::Relaxed),
            decode_weight_bytes: self.decode_weight_bytes,
            ..Snapshot::default()
        };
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

    /// Records one completed text-model step that computed `tokens` prompt tokens
    /// and committed generated tokens in total. A step in which no lane made
    /// progress, such as one whose every lane failed, is not observed.
    pub(super) fn model_step(&self, tokens: u64) {
        if tokens != 0 {
            self.model_step_tokens.observe(&TOKEN_COUNTS, tokens);
        }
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

    fn diffusion_scheduler_inner(&self, active: usize, free: usize, retiring: usize) {
        self.active_requests.store(active as u64, Ordering::Relaxed);
        self.free_slots.store(free as u64, Ordering::Relaxed);
        self.retiring_slots.store(retiring as u64, Ordering::Relaxed);
    }

    #[cfg(test)]
    pub fn diffusion_scheduler(&self, active: usize, free: usize, retiring: usize) {
        let _guard = self.lock_queue();
        self.diffusion_scheduler_inner(active, free, retiring);
    }

    pub(super) fn diffusion_scheduler_with_pending_unlocked(
        &self,
        active: usize,
        free: usize,
        retiring: usize,
        pending: usize,
    ) {
        self.diffusion_scheduler_inner(active, free, retiring);
        self.pending.store(pending as u64, Ordering::Relaxed);
    }

    fn scheduler_inner(&self, stats: SchedulerStats) {
        if stats.host_lookups != 0 || stats.host_hits != 0 {
            for (target, value) in [
                (&self.host_lookups, stats.host_lookups),
                (&self.host_hits, stats.host_hits),
                (&self.host_reused_tokens, stats.host_reused_tokens),
                (&self.host_inbound_waiting, stats.inbound_waiting as u64),
            ] {
                target.store(value, Ordering::Relaxed);
            }
        }
        for (target, value) in [
            (&self.cache_lookups, stats.cache_lookups),
            (&self.cache_hits, stats.cache_hits),
            (&self.cache_lookup_tokens, stats.cache_lookup_tokens),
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

    #[cfg(test)]
    pub fn scheduler(&self, stats: SchedulerStats) {
        let _guard = self.lock_queue();
        self.scheduler_inner(stats);
    }

    pub(super) fn scheduler_with_pending_unlocked(&self, stats: SchedulerStats, pending: usize) {
        self.scheduler_inner(stats);
        self.pending.store(pending as u64, Ordering::Relaxed);
    }

    pub(super) fn host_lookup_outcome(&self, outcome: crate::offload::LookupOutcome) {
        self.host_lookup_outcomes[outcome as usize].fetch_add(1, Ordering::Relaxed);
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
        let (
            capture_stats,
            capture_finished,
            capture_admitted,
            capture_completed,
            capture_cancelled,
            capture_failed,
            capture_active,
            capture_pending,
            capture_parked_and_swapped,
            capture_ingress_pending,
            capture_queue_stable,
            capture_live,
            capture_request_e2e,
            capture_request_queue,
            capture_request_prefill,
            capture_request_decode,
            capture_request_inference,
            capture_time_to_first_token,
            capture_time_to_first_response,
            capture_time_per_output_token,
            capture_inter_token_latency,
            capture_request_prompt_tokens,
            capture_request_prefill_computed_tokens,
            capture_request_generated_tokens,
            capture_request_max_tokens,
            capture_request_max_choice_generated_tokens,
            capture_request_choices,
            capture_request_preemptions,
        ) = {
            let _queue_guard = self.lock_queue();
            (
                self.scheduler_stats(),
                self.finished.each_ref().map(|value| value.load(Ordering::Relaxed)),
                self.admitted.load(Ordering::Relaxed),
                self.completed.load(Ordering::Relaxed),
                self.cancelled.load(Ordering::Relaxed),
                self.failed.load(Ordering::Relaxed),
                self.active_requests.load(Ordering::Relaxed),
                self.pending.load(Ordering::Relaxed),
                self.parked_and_swapped.load(Ordering::Relaxed),
                self.ingress_pending.load(Ordering::Relaxed),
                self.queue_is_stable(),
                self.live_snapshot(),
                self.request_e2e.snapshot(),
                self.request_queue.snapshot(),
                self.request_prefill.snapshot(),
                self.request_decode.snapshot(),
                self.request_inference.snapshot(),
                self.time_to_first_token.snapshot(),
                self.time_to_first_response.snapshot(),
                self.time_per_output_token.snapshot(),
                self.inter_token_latency.snapshot(),
                self.request_prompt_tokens.snapshot(),
                self.request_prefill_computed_tokens.snapshot(),
                self.request_generated_tokens.snapshot(),
                self.request_max_tokens.snapshot(),
                self.request_max_choice_generated_tokens.snapshot(),
                self.request_choices.snapshot(),
                self.request_preemptions.snapshot(),
            )
        };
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
        for (name, label, values) in [
            (
                "checkpoint_captures_total",
                "role",
                [
                    ("anchor", capture_stats.checkpoint_anchor_captures),
                    ("message", capture_stats.checkpoint_message_captures),
                    ("endpoint", capture_stats.checkpoint_endpoint_captures),
                ],
            ),
            (
                "checkpoint_skips_total",
                "reason",
                [
                    ("unknown_cost", capture_stats.checkpoint_skip_unknown_cost),
                    ("work_budget", capture_stats.checkpoint_skip_work_budget),
                    ("storage", capture_stats.checkpoint_skip_storage),
                ],
            ),
        ] {
            let _ = writeln!(text, "# TYPE flare_{name} counter");
            for (value, count) in values {
                let _ = writeln!(text, "flare_{name}{{{label}=\"{value}\"}} {count}");
            }
        }
        let copyout_headroom_deferrals = self.copyout_headroom_deferrals.load(Ordering::Relaxed);
        for (name, kind, value) in [
            ("checkpoint_extra_work_nanoseconds_total", "counter", capture_stats.checkpoint_extra_work_ns),
            ("checkpoint_anchor_reservations", "gauge", capture_stats.checkpoint_anchor_guards as u64),
            ("host_cache_copyout_headroom_deferrals_total", "counter", copyout_headroom_deferrals),
        ] {
            let _ = writeln!(text, "# TYPE flare_{name} {kind}\nflare_{name} {value}");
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
            for (outcome, count) in ["offered", "accepted"].into_iter().zip(outcomes) {
                let value = count.load(Ordering::Relaxed);
                let _ = writeln!(
                    text,
                    "flare_speculative_drafts_total{{depth=\"{depth}\",source=\"mtp\",outcome=\"{outcome}\"}} {value}"
                );
            }
        }
        text.push_str("# HELP flare_requests_finished_total Terminal text generations by finish reason.\n# TYPE flare_requests_finished_total counter\n");
        for (reason, label) in FinishReason::LABELS {
            let value = capture_finished[reason as usize];
            let _ = writeln!(
                text,
                "flare_requests_finished_total{{finish_reason=\"{label}\"}} {value}"
            );
        }
        for (name, help, value) in [
            (
                "prefill_tokens_total",
                "Prompt tokens consumed by successful completed prefill work, excluding padding and prefix reuse.",
                &self.prefill_tokens,
            ),
            (
                "generated_tokens_total",
                "Committed generated tokens, including host-forced tokens, EOS and tokens subsequently withheld by text stops.",
                &self.generated_tokens,
            ),
            (
                "accepted_draft_tokens_total",
                "Accepted draft tokens from progressing live request rounds, excluding the bonus token.",
                &self.accepted_drafts,
            ),
            (
                "draft_request_rounds_total",
                "Progressing live request rounds offering at least one draft; denominator for mean acceptance length.",
                &self.draft_rounds,
            ),
            (
                "verification_draft_tokens_total",
                "Draft positions allocated for progressing live request rounds, including rejected drafts and excluding padding.",
                &self.verification_drafts,
            ),
            (
                "verification_request_rounds_total",
                "Progressing live decode or verification request rounds, including zero-draft rounds; denominator for mean planned verification depth.",
                &self.verification_rounds,
            ),
            (
                "reasoning_budget_cuts_total",
                "Requests whose reasoning was closed by their hard token budget.",
                &self.reasoning_budget_cuts,
            ),
            (
                "mixed_grammar_decode_steps_total",
                "Successful decode and speculative submissions containing both grammar-constrained and unconstrained request lanes.",
                &self.mixed_grammar_decode_steps,
            ),
            (
                "host_cache_row_refills_total",
                "Compacted endpoints restored by complete record replacement.",
                &self.host_row_refills,
            ),
            (
                "host_cache_reoffer_calls_total",
                "Store calls for reoffered publications.",
                &self.host_reoffer_calls,
            ),
            (
                "host_cache_reoffer_present_total",
                "Reoffered publication calls answered PRESENT.",
                &self.host_reoffer_present,
            ),
            (
                "host_cache_retry_success_total",
                "Deferred publications admitted or found present after resource progress.",
                &self.host_retry_success,
            ),
            (
                "host_cache_stored_total",
                "Published checkpoints whose copy to the host store completed.",
                &self.host_stored,
            ),
            (
                "host_cache_store_skipped_total",
                "Published checkpoints the host store did not copy: already present, in flight, or no free slabs.",
                &self.host_store_skipped,
            ),
            (
                "host_cache_store_failed_total",
                "Host store copy-outs that failed after draining their transfers.",
                &self.host_store_failed,
            ),
            (
                "host_cache_fetched_total",
                "Host store chains restored into GPU pages and rows.",
                &self.host_fetched,
            ),
            (
                "host_cache_fetch_failed_total",
                "Host store restores that failed; their requests were re-admitted without the host store.",
                &self.host_fetch_failed,
            ),
            (
                "host_cache_bytes_out_total",
                "Bytes copied from GPU checkpoints to the host store.",
                &self.host_bytes_out,
            ),
            (
                "host_cache_bytes_in_total",
                "Bytes copied from the host store into GPU pages and rows.",
                &self.host_bytes_in,
            ),
        ] {
            metric(
                &mut text,
                name,
                "counter",
                help,
                value.load(Ordering::Relaxed),
            );
        }
        for (name, help, value) in [
            ("cache_lookups_total", "Prefix lookups during model admission, including admissions rejected for resource pressure.", capture_stats.cache_lookups),
            ("cache_hits_total", "Prefix lookups returning a GPU-ready checkpoint.", capture_stats.cache_hits),
            ("cache_lookup_tokens_total", "Prompt tokens of admitted requests offered to GPU prefix lookups; flare_cache_reused_tokens_total counts the tokens found.", capture_stats.cache_lookup_tokens),
            ("cache_reused_tokens_total", "Tokens covered by checkpoints returned from prefix lookups.", capture_stats.reused_tokens),
            ("snapshot_publications_total", "Unique checkpoints made visible after completed GPU writes.", capture_stats.snapshot_publications),
            ("message_checkpoints_total", "Exact rendered message endpoints retained after completed snapshot copies.", capture_stats.message_checkpoints),
            ("prompt_checkpoints_total", "Exact prompt endpoints retained after completed snapshot copies.", capture_stats.prompt_checkpoints),
            ("snapshot_evictions_total", "Checkpoints logically evicted; GPU retirement may still be pending.", capture_stats.snapshot_evictions),
            ("preemptions_total", "KV page preemptions initiated, including repeat preemptions of a request.", capture_stats.preemptions),
            ("device_kv_pages_demoted_total", "Idle checkpoint KV pages migrated from device memory (VRAM) to host-backed CUDA VMM.", capture_stats.device_pages_demoted),
            ("device_kv_pages_promoted_total", "Prefix-hit checkpoint KV pages promoted from host-backed CUDA VMM back into device memory (VRAM).", capture_stats.device_pages_promoted),
            ("host_cache_lookups_total", "Host prefix store lookups above the GPU checkpoint during admission.", capture_stats.host_lookups),
            ("host_cache_hits_total", "Requests attached to a successfully restored host prefix.", capture_stats.host_hits),
            ("host_cache_reused_tokens_total", "Successfully restored tokens beyond each request's admission GPU prefix.", capture_stats.host_reused_tokens),
        ] {
            metric(&mut text, name, "counter", help, value);
        }
        for (name, help, value) in [
            (
                "requests_admitted_total",
                "Requests admitted into a physical model slot.",
                capture_admitted,
            ),
            (
                "requests_completed_total",
                "Served HTTP and Decisions requests whose generation and output validation completed successfully (including explicit token stops), plus direct in-process ModelRuntime::generate* requests whose model generation completed successfully.",
                capture_completed,
            ),
            (
                "requests_cancelled_total",
                "Queued, active, or unread served HTTP and Decisions requests cancelled or disconnected before output validation completes (or before model generation completes for direct in-process ModelRuntime::generate* callers).",
                capture_cancelled,
            ),
            (
                "requests_failed_total",
                "Model requests failed by admission, execution, grammar, or output processing.",
                capture_failed,
            ),
        ] {
            metric(&mut text, name, "counter", help, value);
        }
        metric(
            &mut text,
            "cache_misses_total",
            "counter",
            "Prefix lookups without a GPU-ready checkpoint.",
            capture_stats.cache_lookups.saturating_sub(capture_stats.cache_hits),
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
                &capture_request_e2e,
                "request_e2e_seconds",
                "Server-side generation admission to the completed response of a successful HTTP or WebSocket generation request.",
            ),
            (
                &capture_request_queue,
                "request_queue_seconds",
                "Model-scheduler arrival to the first model step that includes the request after any requeue before token generation, for completed requests.",
            ),
            (
                &capture_request_prefill,
                "request_prefill_seconds",
                "First model step that includes the request to its first committed generated token, for completed requests.",
            ),
            (
                &capture_request_decode,
                "request_decode_seconds",
                "First to last committed generated token, for completed requests whose first token was followed by another committing step.",
            ),
            (
                &capture_request_inference,
                "request_inference_seconds",
                "First model step that includes the request to its last committed generated token, for completed requests.",
            ),
            (
                &capture_time_to_first_token,
                "time_to_first_token_seconds",
                "Model-scheduler arrival to the first committed generated token, for completed requests.",
            ),
            (
                &capture_time_to_first_response,
                "time_to_first_response_seconds",
                "Server-side generation admission to the first offered answer or reasoning text on HTTP or WebSocket.",
            ),
        ] {
            histogram.render(&mut text, name, help, &REQUEST_SECONDS);
        }
        for (histogram, name, help) in [
            (
                &capture_time_per_output_token,
                "time_per_output_token_seconds",
                "Decode time divided by generated tokens after the first, excluding forced reasoning-close tokens, for completed requests whose first token was followed by another committing step.",
            ),
            (
                &capture_inter_token_latency,
                "inter_token_latency_seconds",
                "Interval between successive model steps that committed generated tokens for a request, observed once per step after the first, for completed requests.",
            ),
        ] {
            histogram.render(&mut text, name, help, &TOKEN_SECONDS);
        }
        for (histogram, name, help) in [
            (
                &capture_request_prompt_tokens,
                "request_prompt_tokens",
                "Prompt tokens per completed request, including tokens reused from the prefix cache.",
            ),
            (
                &capture_request_prefill_computed_tokens,
                "request_prefill_computed_tokens",
                "Prompt tokens per completed request minus the tokens GPU or host prefix reuse supplied at its first admission.",
            ),
            (
                &capture_request_generated_tokens,
                "request_generated_tokens",
                "Committed generated tokens per completed request, including EOS and tokens withheld by text stops.",
            ),
            (
                &capture_request_max_tokens,
                "request_max_tokens",
                "Output token limit of each completed request: the client's limit, else the server default capped by the remaining context.",
            ),
            (
                &capture_request_max_choice_generated_tokens,
                "request_max_choice_generated_tokens",
                "Largest generated-token count among the delivered choices of one prompt, for successful HTTP or WebSocket generation responses.",
            ),
        ] {
            histogram.render(&mut text, name, help, &TOKEN_COUNTS);
        }
        capture_request_choices.render(
            &mut text,
            "request_choices",
            "Choices (the n parameter) per prompt in successful HTTP or WebSocket generation responses, excluding choices cancelled by the parallel-tool-call limit.",
            &CHOICE_COUNTS,
        );
        capture_request_preemptions.render(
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
        let parked_and_swapped = capture_parked_and_swapped;
        let parked = parked_and_swapped >> 32;
        let swapped = parked_and_swapped & 0xffff_ffff;
        for (name, help, value) in [
            (
                "constrained_max_inflight",
                "Maximum outstanding executor frames immediately after a successful grammar-constrained graph submission; zero until the first such submission.",
                &self.constrained_max_inflight,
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
        for (name, help, value) in [
            ("free_request_slots", "Request slots available for admission.", capture_stats.free_slots),
            ("retiring_request_slots", "Cancelled slots waiting for GPU completion.", capture_stats.retiring_slots),
            ("free_kv_pages", "KV pages reusable after completed GPU fences.", capture_stats.free_pages),
            ("free_device_kv_pages", "Free KV pages in the device-VRAM tier [0..device_pages) reusable after completed GPU fences.", capture_stats.free_device_pages),
            ("free_host_kv_pages", "Free KV pages in the host-extended tier [device_pages..total_pages) (unpinned planes in host VMM; pin_in_device planes remain in VRAM) reusable after completed GPU fences.", capture_stats.free_host_pages),
            ("snapshot_capacity", "Prepared snapshot slot capacity.", capture_stats.snapshot_capacity),
            ("free_snapshots", "Unowned snapshot slots; shared backing may be held by KV pages.", capture_stats.free_snapshots),
            ("snapshot_backing_pages", "KV page ids excluded by owned snapshots, including pending GPU retirement.", capture_stats.snapshot_backing_pages),
            ("cached_checkpoints", "GPU-ready immutable checkpoints.", capture_stats.cached_checkpoints),
            ("host_cache_inbound_waiting", "Admitted requests waiting for a host store restore.", capture_stats.inbound_waiting),
        ] {
            metric(&mut text, name, "gauge", help, value);
        }
        metric(
            &mut text,
            "active_requests",
            "gauge",
            "Physical model slots with a live request.",
            capture_active,
        );
        metric(
            &mut text,
            "pending_requests",
            "gauge",
            "Requests waiting inside the model scheduler for first admission, excluding its ingress channel.",
            capture_pending,
        );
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
        metric(
            &mut text,
            "ingress_pending_requests",
            "gauge",
            "Requests waiting in the worker receiver ingress queue.",
            capture_ingress_pending,
        );
        metric(
            &mut text,
            "queue_stable",
            "gauge",
            "Whether request queue state is stable for derived flying, queued, and total values.",
            u64::from(capture_queue_stable),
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
        let (cached_pages, cached_pages_pinned, cached_pages_idle) = (
            capture_stats.cached_pages as u64,
            capture_stats.cached_pages_pinned as u64,
            capture_stats.cached_pages_idle() as u64,
        );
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
                (capture_stats.free_pages as u64).saturating_mul(self.page_tokens),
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
        let (request_kv_pages, reserved_kv_pages) = (
            capture_stats.request_kv_pages as u64,
            capture_stats.reserved_kv_pages as u64,
        );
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
        let live = capture_live;
        metric(
            &mut text,
            "live_prefill_tokens_total",
            "counter",
            "Tokens committed by validated live prefill scheduler steps since server start.",
            live.prefill_tokens,
        );
        metric(
            &mut text,
            "live_decode_tokens_total",
            "counter",
            "Tokens committed by validated live decode scheduler steps since server start.",
            live.decode_tokens,
        );
        metric(
            &mut text,
            "request_phase_capacity",
            "gauge",
            "Number of rows in the current request phase snapshot.",
            live.capacity,
        );
        text.push_str(
            "# HELP flare_request_phase Anonymous current phase by reusable physical slot: 0=inactive, 1=unknown, 2=prefill, 3=decode/thinking, 4=decode/writing, 5=decode/tool_use.\n\
             # TYPE flare_request_phase gauge\n",
        );
        for row in &live.phases.0 {
            let _ = writeln!(
                text,
                "flare_request_phase{{slot=\"{}\"}} {}",
                row.slot, row.phase
            );
        }
        text.push_str(
            "# HELP flare_request_live_generated_tokens Visible model-generated tokens for the current request in each slot.\n\
             # TYPE flare_request_live_generated_tokens gauge\n",
        );
        for row in &live.phases.0 {
            if let Some(generated) = row.generated {
                let _ = writeln!(
                    text,
                    "flare_request_live_generated_tokens{{slot=\"{}\"}} {}",
                    row.slot, generated
                );
            }
        }
        text.push_str(
            "# HELP flare_request_slot_generation Opaque per-admission generation used only for telemetry baseline invalidation.\n\
             # TYPE flare_request_slot_generation gauge\n",
        );
        for row in &live.phases.0 {
            if let Some(generation) = row.request_generation {
                let _ = writeln!(
                    text,
                    "flare_request_slot_generation{{slot=\"{}\"}} {}",
                    row.slot, generation
                );
            }
        }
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
    use std::sync::Arc;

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
    fn histogram_snapshots_stay_coherent_with_concurrent_writers() {
        let histogram = Arc::new(Histogram::<2>::default());
        let buckets = Arc::new(Buckets {
            bounds: [1, u64::MAX],
            per_unit: 1,
        });
        let barrier = Arc::new(std::sync::Barrier::new(6));
        let mut writers = Vec::new();
        for writer in 0..4 {
            let histogram = histogram.clone();
            let buckets = buckets.clone();
            let barrier = barrier.clone();
            writers.push(std::thread::spawn(move || {
                barrier.wait();
                for _ in 0..1000 {
                    if writer == 0 {
                        histogram.absorb(&[1, 0], 1);
                    } else {
                        histogram.observe(&buckets, 1);
                    }
                }
            }));
        }
        let reader = {
            let histogram = histogram.clone();
            let barrier = barrier.clone();
            std::thread::spawn(move || {
                barrier.wait();
                for _ in 0..1000 {
                    let snapshot = histogram.snapshot();
                    let count = snapshot.counts.iter().sum::<u64>();
                    assert_eq!(snapshot.sum, count);
                }
            })
        };
        barrier.wait();
        for writer in writers {
            writer.join().unwrap();
        }
        reader.join().unwrap();
        let snapshot = histogram.snapshot();
        assert_eq!(snapshot.sum, 4000);
        assert_eq!(snapshot.counts.iter().sum::<u64>(), 4000);
    }

    #[test]
    fn queue_transition_marks_derived_state_unstable_until_publication() {
        let metrics = Metrics::new(0, 0, 0, 16);
        assert!(metrics.snapshot(false).queue_stable);
        {
            let _transition = metrics.transition();
            assert!(!metrics.snapshot(false).queue_stable);
            assert!(metrics.render().contains("flare_queue_stable 0\n"));
        }
        assert!(!metrics.snapshot(false).queue_stable);
        {
            let _guard = metrics.lock_queue();
            metrics.queue_update_complete_unlocked();
        }
        assert!(metrics.snapshot(false).queue_stable);
        assert!(metrics.render().contains("flare_queue_stable 1\n"));

        metrics.output_pending.store(1, Ordering::Relaxed);
        assert!(!metrics.snapshot(false).queue_stable);
        metrics.output_pending.store(0, Ordering::Relaxed);
        {
            let _guard = metrics.lock_queue();
            metrics.queue_update_complete_unlocked();
        }
        assert!(metrics.snapshot(false).queue_stable);
    }

    #[test]
    fn queue_reconciliation_preserves_unrelated_transition_dirty_state() {
        let metrics = Metrics::new(0, 0, 0, 16);
        let transition = metrics.transition();
        metrics.queue_reconcile_started();
        metrics.queue_reconcile_completed();
        {
            let _guard = metrics.lock_queue();
            metrics.queue_update_complete_unlocked();
        }
        assert!(!metrics.snapshot(false).queue_stable);
        drop(transition);
        {
            let _guard = metrics.lock_queue();
            metrics.queue_update_complete_unlocked();
        }
        assert!(metrics.snapshot(false).queue_stable);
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
    fn checkpoint_render_uses_one_scheduler_capture() {
        let metrics = Arc::new(Metrics::new(0, 0, 0, 16));
        let state_a = SchedulerStats {
            checkpoint_anchor_captures: 1,
            checkpoint_message_captures: 2,
            checkpoint_endpoint_captures: 3,
            checkpoint_skip_unknown_cost: 4,
            checkpoint_skip_work_budget: 5,
            checkpoint_skip_storage: 6,
            checkpoint_extra_work_ns: 7,
            checkpoint_anchor_guards: 8,
            ..Default::default()
        };
        let state_b = SchedulerStats {
            checkpoint_anchor_captures: 11,
            checkpoint_message_captures: 12,
            checkpoint_endpoint_captures: 13,
            checkpoint_skip_unknown_cost: 14,
            checkpoint_skip_work_budget: 15,
            checkpoint_skip_storage: 16,
            checkpoint_extra_work_ns: 17,
            checkpoint_anchor_guards: 18,
            ..Default::default()
        };
        metrics.scheduler(state_a);
        let writer_metrics = metrics.clone();
        let writer = std::thread::spawn(move || {
            for _ in 0..100 {
                writer_metrics.scheduler(state_a);
                writer_metrics.scheduler(state_b);
            }
        });
        let value = |text: &str, prefix: &str| {
            text.lines()
                .find_map(|line| line.strip_prefix(prefix))
                .unwrap()
                .parse::<u64>()
                .unwrap()
        };
        for _ in 0..100 {
            let text = metrics.render();
            let labeled = |name: &str, key: &str, label: &str| {
                value(&text, &format!("flare_{name}{{{key}=\"{label}\"}} "))
            };
            let actual = (
                labeled("checkpoint_captures_total", "role", "anchor"),
                labeled("checkpoint_captures_total", "role", "message"),
                labeled("checkpoint_captures_total", "role", "endpoint"),
                labeled("checkpoint_skips_total", "reason", "unknown_cost"),
                labeled("checkpoint_skips_total", "reason", "work_budget"),
                labeled("checkpoint_skips_total", "reason", "storage"),
                value(&text, "flare_checkpoint_extra_work_nanoseconds_total "),
                value(&text, "flare_checkpoint_anchor_reservations "),
            );
            assert!(
                actual == (1, 2, 3, 4, 5, 6, 7, 8)
                    || actual == (11, 12, 13, 14, 15, 16, 17, 18),
                "mixed checkpoint states: {actual:?}"
            );
        }
        writer.join().unwrap();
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
    fn live_generated_gauge_does_not_conflict_with_completion_histogram() {
        let text = Metrics::new(0, 0, 0, 16).render();
        let types: Vec<&str> = text
            .lines()
            .filter(|line| {
                line.starts_with("# TYPE flare_request_generated_tokens ")
                    || line.starts_with("# TYPE flare_request_live_generated_tokens ")
            })
            .collect();
        assert_eq!(
            types,
            vec![
                "# TYPE flare_request_generated_tokens histogram",
                "# TYPE flare_request_live_generated_tokens gauge",
            ]
        );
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
        metrics.progress(40, 3, 2, 1, 5, 2);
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
        metrics.model_step(3);
        metrics.model_step(20);
        // A step in which no lane made progress is not observed.
        metrics.model_step(0);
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
            13
        );
        assert!(text.contains("flare_http_requests_total{api=\"images_generations\"} 0\n"));
        assert!(text.contains("flare_http_requests_total{api=\"images_edits\"} 0\n"));
        assert!(text.contains("flare_http_requests_total{api=\"tokenize\"} 0\n"));
        assert!(text.contains("flare_http_requests_total{api=\"videos\"} 0\n"));
        assert!(text.contains("flare_graph_launches_total{kind=\"diffusion_encode\"} 0\n"));
        assert!(text.contains("flare_graph_launches_total{kind=\"diffusion_denoise\"} 0\n"));
        assert!(text.contains("flare_graph_launches_total{kind=\"diffusion_decode\"} 0\n"));
        assert!(text.contains("flare_graph_launches_total{kind=\"audio_encode\"} 0\n"));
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

    let after = metrics.render();
    assert!(after.contains("flare_host_cache_background_batch_bytes 8388608\n"));
    assert!(after.contains("flare_host_cache_background_gate_quanta_total 1\n"));
    let wait_line = after
        .lines()
        .find(|line| line.starts_with("flare_host_cache_background_gate_wait_nanoseconds_total "))
        .expect("missing wait metric");
    let wait_ns: u64 = wait_line.split_whitespace().nth(1).unwrap().parse().unwrap();
    assert!(wait_ns > 0);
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
mod telemetry_tests {
    use super::*;

    #[test]
    fn missing_phase_defaults_to_unknown_and_lifecycle_counters_are_exported() {
        let snapshot: Snapshot = serde_json::from_str(r#"{"active":1}"#).unwrap();
        assert!(snapshot.request_phase.0.iter().all(|row| row.phase == 1));

        let metrics = Metrics::new(100, 128, 0, 16);
        metrics.admitted.fetch_add(4, Ordering::Relaxed);
        metrics.completed.fetch_add(3, Ordering::Relaxed);
        metrics.cancelled.fetch_add(2, Ordering::Relaxed);
        metrics.failed.fetch_add(1, Ordering::Relaxed);
        metrics.ingress_pending.store(3, Ordering::Relaxed);
        metrics.parked_and_swapped.store((2 << 32) | 1, Ordering::Relaxed);
        metrics.time_to_first_token.observe(&REQUEST_SECONDS, 2_000_000_000);
        let snapshot = metrics.snapshot(false);
        assert_eq!(snapshot.admitted, 4);
        assert_eq!(snapshot.completed, 3);
        assert_eq!(snapshot.cancelled, 2);
        assert_eq!(snapshot.failed, 1);
        assert_eq!(snapshot.time_to_first_token_ns_sum, 2_000_000_000);
        assert_eq!(snapshot.time_to_first_token_count, 1);
        assert_eq!(snapshot.parked, 2);
        assert_eq!(snapshot.ingress_pending, 3);
        let json = snapshot.json(false);
        assert_eq!(json["admitted"], 4);
        assert_eq!(json["completed"], 3);
        assert_eq!(json["cancelled"], 2);
        assert_eq!(json["failed"], 1);
        assert_eq!(json["time_to_first_token_ns_sum"], 2_000_000_000);
        assert_eq!(json["time_to_first_token_count"], 1);
        assert_eq!(json["parked"], 2);
        assert_eq!(json["ingress_pending"], 3);
        assert_eq!(serde_json::from_value::<Snapshot>(json).unwrap(), snapshot);
    }

    #[test]
    fn phase_codes_require_explicit_scheduler_and_parser_state() {
        assert_eq!(RequestPhaseRow::new(0, None, OutputPhase::Unknown).phase, 0);
        assert_eq!(
            RequestPhaseRow::new(0, Some(RequestPhase::Prefill), OutputPhase::Unknown).phase,
            2
        );
        for (output, code) in [
            (OutputPhase::Thinking, 3),
            (OutputPhase::Writing, 4),
            (OutputPhase::ToolUse, 5),
            (OutputPhase::Unknown, 1),
        ] {
            assert_eq!(
                RequestPhaseRow::new(0, Some(RequestPhase::Decode), output).phase,
                code
            );
        }
        for phase in [
            RequestPhase::Initialize,
            RequestPhase::Inbound,
            RequestPhase::Restore,
            RequestPhase::Vision,
            RequestPhase::AudioEncode,
            RequestPhase::Resume,
            RequestPhase::Snapshot,
            RequestPhase::Finishing,
        ] {
            assert_eq!(
                RequestPhaseRow::new(0, Some(phase), OutputPhase::Writing).phase,
                1
            );
        }
    }

    #[test]
    fn phase_rows_are_fixed_normalized_and_rendered_with_live_counters() {
        let metrics = Metrics::new(100, 128, 0, 16);
        let mut rows = RequestPhaseRows::inactive();
        rows.0[0] = RequestPhaseRow::new(0, Some(RequestPhase::Decode), OutputPhase::Writing);
        rows.0[1] = RequestPhaseRow::new(1, Some(RequestPhase::Prefill), OutputPhase::Unknown);
        rows.0[0].generated = Some(7);
        rows.0[1].generated = Some(2);
        rows.0[0].request_generation = Some(11);
        rows.0[1].request_generation = Some(12);
        metrics.update_request_phases(rows.clone());
        metrics.live_progress(40, 3, rows.clone());
        metrics.live_progress(5, 2, rows);
        metrics.progress(40, 3, 2, 1, 5, 2);

        let snapshot = metrics.snapshot(false);
        assert_eq!(snapshot.request_phase.0[0].slot, 0);
        assert_eq!(snapshot.request_phase.0[0].phase, 4);
        assert_eq!(snapshot.request_phase.0[1].phase, 2);
        assert_eq!(snapshot.request_phase.0[2].phase, 0);
        assert_eq!(snapshot.request_phase.0[0].generated, Some(7));
        assert_eq!(snapshot.request_phase.0[1].generated, Some(2));
        assert_eq!(snapshot.request_phase.0[2].generated, None);
        assert_eq!(snapshot.request_phase.0[0].request_generation, Some(11));
        assert_eq!(snapshot.request_phase.0[1].request_generation, Some(12));
        assert_eq!(snapshot.request_phase.0[2].request_generation, None);
        assert_eq!(snapshot.live_prefill_tokens, 45);
        assert_eq!(snapshot.live_decode_tokens, 5);
        assert_eq!(snapshot.prefill_tokens, 40);
        assert_eq!(snapshot.generated_tokens, 3);

        let json = snapshot.json(false);
        assert_eq!(json["request_phase"].as_array().unwrap().len(), REQUEST_LANES);
        assert_eq!(json["live_prefill_tokens"], 45);
        assert_eq!(json["live_decode_tokens"], 5);
        assert_eq!(json["request_phase"][0]["generated"], 7);
        assert_eq!(json["request_phase"][1]["generated"], 2);
        assert_eq!(json["request_phase"][0]["request_generation"], 11);
        assert_eq!(json["request_phase"][1]["request_generation"], 12);
        assert!(json.get("request_id").is_none());
        assert!(json.get("prompt").is_none());
        assert_eq!(serde_json::from_value::<Snapshot>(json).unwrap(), snapshot);

        let text = metrics.render();
        assert!(text.contains("flare_request_phase{slot=\"0\"} 4\n"));
        assert!(text.contains("flare_request_phase{slot=\"1\"} 2\n"));
        assert!(text.contains("flare_request_live_generated_tokens{slot=\"0\"} 7\n"));
        assert!(text.contains("flare_request_live_generated_tokens{slot=\"1\"} 2\n"));
        assert!(text.contains("flare_request_slot_generation{slot=\"0\"} 11\n"));
        assert!(text.contains("flare_request_slot_generation{slot=\"1\"} 12\n"));
        assert!(text.contains("flare_live_prefill_tokens_total 45\n"));
        assert!(text.contains("flare_live_decode_tokens_total 5\n"));

        let phase_header = text.find("# HELP flare_request_phase ").unwrap();
        let live_header = text.find("# HELP flare_request_live_generated_tokens ").unwrap();
        let generation_header = text.find("# HELP flare_request_slot_generation ").unwrap();
        let last_phase_sample = text.rfind("flare_request_phase{slot=").unwrap();
        let last_live_sample = text.rfind("flare_request_live_generated_tokens{slot=").unwrap();
        let first_generation_sample = text.find("flare_request_slot_generation{slot=").unwrap();
        assert!(phase_header < live_header && live_header < generation_header);
        assert!(last_phase_sample < live_header);
        assert!(last_live_sample < generation_header);
        assert!(first_generation_sample > generation_header);
    }

    #[test]
    fn phase_rows_export_variable_capacity_and_high_slots() {
        let metrics = Metrics::new(100, 128, 0, 16);
        let mut rows = RequestPhaseRows::inactive_with_capacity(65);
        rows.0[64] = RequestPhaseRow::new(
            64,
            Some(RequestPhase::Decode),
            OutputPhase::Writing,
        );
        rows.0[64].generated = Some(9);
        metrics.update_request_phases(rows);

        let snapshot = metrics.snapshot(false);
        assert_eq!(snapshot.request_phase_capacity, 65);
        assert_eq!(snapshot.request_phase.0.len(), 65);
        assert_eq!(snapshot.request_phase.0[64].generated, Some(9));
        let json = snapshot.json(false);
        assert_eq!(json["request_phase_capacity"], 65);
        assert_eq!(json["request_phase"].as_array().unwrap().len(), 65);
        assert_eq!(serde_json::from_value::<Snapshot>(json).unwrap(), snapshot);

        let text = metrics.render();
        assert!(text.contains("flare_request_phase_capacity 65\n"));
        assert!(text.contains("flare_request_phase{slot=\"64\"} 4\n"));
        assert!(text.contains("flare_request_live_generated_tokens{slot=\"64\"} 9\n"));
    }

    #[test]
    fn invalid_phase_rows_and_legacy_capacity_are_handled_explicitly() {
        let metrics = Metrics::new(100, 128, 0, 16);
        let mut rows = RequestPhaseRows::inactive();
        rows.0[0].slot = 99;
        metrics.update_request_phases(rows);
        let snapshot = metrics.snapshot(false);
        assert!(snapshot.request_phase.0.iter().all(|row| row.phase == 1));
        assert_eq!(snapshot.request_phase_capacity, 64);

        let mut legacy = Snapshot::default().json(false);
        legacy.as_object_mut().unwrap().remove("request_phase_capacity");
        let decoded: Snapshot = serde_json::from_value(legacy).unwrap();
        assert_eq!(decoded.request_phase_capacity, 64);

        let mut mismatch = Snapshot::default().json(false);
        mismatch["request_phase_capacity"] = 63.into();
        assert!(serde_json::from_value::<Snapshot>(mismatch).is_err());

        let mut variable = Snapshot {
            request_phase: RequestPhaseRows::inactive_with_capacity(2),
            request_phase_capacity: 2,
            ..Snapshot::default()
        }
        .json(false);
        variable.as_object_mut().unwrap().remove("request_phase_capacity");
        assert!(serde_json::from_value::<Snapshot>(variable).is_err());
    }

    #[test]
    fn invalid_phase_codes_fail_closed_or_reject_deserialization() {
        let metrics = Metrics::new(100, 128, 0, 16);
        let mut rows = RequestPhaseRows::inactive();
        rows.0[0].phase = 6;
        metrics.update_request_phases(rows);
        assert!(metrics.snapshot(false).request_phase.0.iter().all(|row| row.phase == 1));

        let invalid_row = serde_json::json!({"slot": 0, "phase": 6});
        assert!(serde_json::from_value::<RequestPhaseRow>(invalid_row).is_err());

        let mut snapshot = Snapshot::default().json(false);
        snapshot["request_phase"][0]["phase"] = 6.into();
        assert!(serde_json::from_value::<Snapshot>(snapshot).is_err());
    }

    #[test]
    fn unknown_phase_rows_never_export_generated_counts() {
        let mut unknown = RequestPhaseRow::new(
            0,
            Some(RequestPhase::Decode),
            OutputPhase::Unknown,
        );
        unknown.set_generated(Some(9));
        assert_eq!(unknown.phase, 1);
        assert_eq!(unknown.generated, None);

        let mut inactive = RequestPhaseRow::new(1, None, OutputPhase::Unknown);
        inactive.set_generated(Some(9));
        assert_eq!(inactive.phase, 0);
        assert_eq!(inactive.generated, None);

        let mut writing = RequestPhaseRow::new(
            2,
            Some(RequestPhase::Decode),
            OutputPhase::Writing,
        );
        writing.set_generated(Some(9));
        assert_eq!(writing.generated, Some(9));
    }

    #[test]
    fn phase_updates_keep_concurrent_slots_and_clear_reused_slots() {
        let metrics = Metrics::new(100, 128, 0, 16);
        let mut rows = RequestPhaseRows::inactive();
        rows.0[0] = RequestPhaseRow::new(0, Some(RequestPhase::Decode), OutputPhase::Thinking);
        rows.0[1] = RequestPhaseRow::new(1, Some(RequestPhase::Decode), OutputPhase::Writing);
        metrics.update_request_phases(rows.clone());
        assert_eq!(metrics.live_snapshot().phases.0[0].phase, 3);
        assert_eq!(metrics.live_snapshot().phases.0[1].phase, 4);

        rows.0[0] = RequestPhaseRow::new(0, Some(RequestPhase::Decode), OutputPhase::ToolUse);
        metrics.update_request_phases(rows.clone());
        let current = metrics.live_snapshot().phases;
        assert_eq!(current.0[0].phase, 5);
        assert_eq!(current.0[1].phase, 4);

        rows = RequestPhaseRows::inactive();
        metrics.update_request_phases(rows);
        let current = metrics.live_snapshot().phases;
        assert!(current.0.iter().all(|row| row.phase == 0));
        for (slot, row) in current.0.iter().enumerate() {
            assert_eq!(row.slot as usize, slot);
        }
    }

    #[test]
    fn producer_gate_waits_for_registered_guards_and_reopens() {
        let metrics = std::sync::Arc::new(Metrics::new(0, 0, 0, 16));
        let guard = metrics.begin_producer();
        assert!(guard.is_registered());
        let (started_tx, started_rx) = std::sync::mpsc::channel();
        let (done_tx, done_rx) = std::sync::mpsc::channel();
        let waiter_metrics = metrics.clone();
        let waiter = std::thread::spawn(move || {
            started_tx.send(()).unwrap();
            waiter_metrics.pause_producer_gate();
            done_tx.send(()).unwrap();
        });
        started_rx.recv().unwrap();
        assert!(done_rx.recv_timeout(std::time::Duration::from_millis(50)).is_err());
        drop(guard);
        done_rx.recv_timeout(std::time::Duration::from_secs(1)).unwrap();
        waiter.join().unwrap();
        metrics.reopen_producer_gate();

        let registered = metrics.begin_producer();
        assert!(registered.is_registered());
        drop(registered);
        metrics.close_producer_gate();
        let unregistered = metrics.begin_producer();
        assert!(!unregistered.is_registered());
        drop(unregistered);
        metrics.reopen_producer_gate();
        let reopened = metrics.begin_producer();
        assert!(reopened.is_registered());
    }
}
