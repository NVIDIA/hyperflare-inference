/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Native multi-rank DP-EP serving runtime over independent per-rank workers and a
//! lockstep collective wave coordinator.

use std::{
    collections::VecDeque,
    sync::{
        Arc, Condvar, Mutex,
        atomic::{AtomicBool, AtomicUsize, Ordering},
        mpsc,
    },
    thread::{self, JoinHandle},
    time::Duration,
};

use crate::{
    Error, ExecutionError, Result, Shutdown,
    cache::{Fence, SnapshotId},
    execution::{
        ExecutionManifest, FrameCompletion, GraphExecutor, GraphKind, RankPeers, Upload,
        dp_ep::{
            CachePadded, DecodeProposal, DpEpCatalog, DpEpCoordinator, DpEpGraphInfo,
            DpEpRankAction, DpEpRankProposal, DpEpRankWave, DpRouter, ExecutionMode,
            NarrowCancelMasks, NarrowCycleDecision, NarrowPressureAction, NarrowRankStatus,
            NarrowReservationPressure, NarrowStep, NarrowSurvivingCounts, PrefillProposal,
        },
        host_snapshot_overflow::{HostSnapshotPlan, available_host_memory_bytes},
    },
    model::ModelConfig,
    scheduler::{
        PolicyConfig, RequestScheduler, ScheduledPlan, ScheduledStep, SchedulerCatalog,
        SchedulerStats,
    },
};

use super::{
    ImagePreparation, Incoming, ModelRuntime, NarrowAdmitOutcome, RuntimeIngress, Worker,
    check_async_transfers_health, collect_async_transfer_health, collect_engram_stats,
    configure_scheduler, configure_scheduler_for_graphs_with_options, observe_submission,
    validate_sampling_admissions,
};

/// Minimal rank execution seam allowing production [`GraphExecutor`] execution and
/// deterministic multi-thread CPU tests backed by a blocking cross-rank barrier.
pub(super) trait RankBackend {
    fn manifest(&self) -> &ExecutionManifest;
    fn next_fence(&self) -> Result<Fence>;
    fn outstanding(&self) -> usize;
    fn submit_step(
        &mut self,
        graph_index: usize,
        uploads: &[Upload<'_>],
        requires_empty_queue: bool,
        blocks_following: bool,
    ) -> Result<Option<Fence>>;
    fn poll(&mut self) -> Result<Option<FrameCompletion>>;
    fn park(&self) -> bool;
    fn host_snapshot_overflow_active(&self) -> bool {
        false
    }

    fn copy_gate(&self) -> Option<&crate::offload::CopyEngineGate> {
        None
    }
}

/// Production DP-EP rank executor pairing [`GraphExecutor`] with [`crate::offload::PeerGraphLeases`]
/// so host prefix-cache Copy Engine batches never overlap PCIe peer-access collective graphs.
struct DpEpRankExecutor {
    inner: GraphExecutor,
    leases: crate::offload::PeerGraphLeases,
    copy_gate: Option<Arc<crate::offload::CopyEngineGate>>,
}

impl DpEpRankExecutor {
    fn new(
        inner: GraphExecutor,
        copy_gate: Option<Arc<crate::offload::CopyEngineGate>>,
        peer_copy_graphs: Vec<bool>,
    ) -> Self {
        let leases = crate::offload::PeerGraphLeases::new(copy_gate.clone(), peer_copy_graphs);
        Self {
            inner,
            leases,
            copy_gate,
        }
    }

    fn host_snapshot_overflow_info(&self) -> Option<(u32, u32, usize)> {
        self.inner.host_snapshot_overflow_info()
    }

    fn host_snapshot_row_backing(
        &self,
    ) -> Option<Arc<dyn crate::offload::RowAddressResolver>> {
        self.inner.host_snapshot_row_backing()
    }
}

impl RankBackend for DpEpRankExecutor {
    fn manifest(&self) -> &ExecutionManifest {
        self.inner.manifest()
    }

    fn next_fence(&self) -> Result<Fence> {
        self.inner.next_fence()
    }

    fn outstanding(&self) -> usize {
        self.inner.outstanding()
    }

    fn submit_step(
        &mut self,
        graph_index: usize,
        uploads: &[Upload<'_>],
        requires_empty_queue: bool,
        blocks_following: bool,
    ) -> Result<Option<Fence>> {
        let inner = &mut self.inner;
        self.leases.with_submit_lease(
            graph_index,
            inner,
            |inner| {
                inner.submit_step(
                    graph_index,
                    uploads,
                    requires_empty_queue,
                    blocks_following,
                )
            },
            |inner| inner.is_poisoned(),
        )
    }

    fn poll(&mut self) -> Result<Option<FrameCompletion>> {
        match self.inner.poll() {
            Ok(completion) => {
                if let Some(ref frame) = completion {
                    self.leases.release_through(frame.fence);
                }
                Ok(completion)
            }
            Err(error) => {
                if self.inner.is_poisoned() && !self.leases.is_empty() {
                    self.leases.poison(error.to_string());
                }
                Err(error)
            }
        }
    }

    fn park(&self) -> bool {
        self.inner.park()
    }

    fn host_snapshot_overflow_active(&self) -> bool {
        self.inner.host_snapshot_overflow_info().is_some()
    }

    fn copy_gate(&self) -> Option<&crate::offload::CopyEngineGate> {
        self.copy_gate.as_deref()
    }
}

impl StartupBackend for DpEpRankExecutor {
    fn referenced_tuning_graphs(&self) -> Vec<usize> {
        self.inner.manifest().referenced_tuning_graphs()
    }

    fn run_tuning_graph(&mut self, index: usize) -> Result<()> {
        self.inner.run_tuning_graph(index)
    }

    fn finish_startup(&mut self) -> Result<()> {
        self.inner.finish_startup()
    }

    fn outstanding(&self) -> usize {
        self.inner.outstanding()
    }

    fn close(&mut self) -> Shutdown {
        let shutdown = self.inner.close();
        self.leases.finish_shutdown(&shutdown);
        shutdown
    }

    fn abandon(&mut self, error: Error) -> Shutdown {
        self.leases.poison(error.to_string());
        self.inner.abandon(error)
    }
}

impl RankBackend for GraphExecutor {
    fn manifest(&self) -> &ExecutionManifest {
        GraphExecutor::manifest(self)
    }

    fn next_fence(&self) -> Result<Fence> {
        GraphExecutor::next_fence(self)
    }

    fn outstanding(&self) -> usize {
        GraphExecutor::outstanding(self)
    }

    fn submit_step(
        &mut self,
        graph_index: usize,
        uploads: &[Upload<'_>],
        requires_empty_queue: bool,
        blocks_following: bool,
    ) -> Result<Option<Fence>> {
        GraphExecutor::submit_step(
            self,
            graph_index,
            uploads,
            requires_empty_queue,
            blocks_following,
        )
    }

    fn poll(&mut self) -> Result<Option<FrameCompletion>> {
        GraphExecutor::poll(self)
    }

    fn park(&self) -> bool {
        GraphExecutor::park(self)
    }

    fn host_snapshot_overflow_active(&self) -> bool {
        GraphExecutor::host_snapshot_overflow_info(self).is_some()
    }
}

fn apply_scheduler_stats_delta(
    total: &mut SchedulerStats,
    old: SchedulerStats,
    new: SchedulerStats,
) {
    macro_rules! delta {
        ($($field:ident),+ $(,)?) => {
            let SchedulerStats { $($field: _),+ } = old;
            $(
                total.$field = total.$field.wrapping_sub(old.$field).wrapping_add(new.$field);
            )+
        };
    }
    delta!(
        cache_lookups,
        cache_hits,
        reused_tokens,
        snapshot_publications,
        snapshot_evictions,
        message_checkpoints,
        prompt_checkpoints,
        active_requests,
        free_slots,
        retiring_slots,
        free_pages,
        free_device_pages,
        free_host_pages,
        device_pages_demoted,
        device_pages_promoted,
        free_snapshots,
        snapshot_capacity,
        snapshot_backing_pages,
        cached_checkpoints,
        cached_pages,
        host_lookups,
        host_hits,
        host_reused_tokens,
        inbound_waiting,
        preemptions,
        checkpoint_anchor_captures,
        checkpoint_message_captures,
        checkpoint_endpoint_captures,
        checkpoint_skip_unknown_cost,
        checkpoint_skip_work_budget,
        checkpoint_skip_storage,
        checkpoint_extra_work_ns,
        checkpoint_anchor_guards,
    );
}

#[derive(Default)]
struct RankMetricsSlot {
    stats: SchedulerStats,
    active: usize,
    pending: usize,
    last_raw_cache: (u64, u64, u64),
}

struct FleetMetricsState {
    ranks: Vec<RankMetricsSlot>,
    owned_cache: (u64, u64, u64),
    total: SchedulerStats,
    total_pending: usize,
    store_stats: Vec<Option<flare_selene::StoreStats>>,
    offload_urgent: Vec<bool>,
    gate_urgent_published: bool,
}

fn sum_store_stats(ranks: &[Option<flare_selene::StoreStats>]) -> Option<flare_selene::StoreStats> {
    let mut any = false;
    let mut total = flare_selene::StoreStats::default();
    for stats in ranks.iter().flatten() {
        any = true;
        total.decode.original_bytes = total
            .decode
            .original_bytes
            .saturating_add(stats.decode.original_bytes);
        total.decode.stored_bytes = total
            .decode
            .stored_bytes
            .saturating_add(stats.decode.stored_bytes);
        total.decode.transform_ns = total
            .decode
            .transform_ns
            .saturating_add(stats.decode.transform_ns);
        total.decode.failed_windows = total
            .decode
            .failed_windows
            .saturating_add(stats.decode.failed_windows);
        total.decode.stored_failures = total
            .decode
            .stored_failures
            .saturating_add(stats.decode.stored_failures);
        total.decode.original_failures = total
            .decode
            .original_failures
            .saturating_add(stats.decode.original_failures);
        total.retirement_paths = total.retirement_paths.saturating_add(stats.retirement_paths);
        total.retirement_max_depth = total.retirement_max_depth.max(stats.retirement_max_depth);
        total.retirement_ns = total.retirement_ns.saturating_add(stats.retirement_ns);
        total.retirement_max_ns = total.retirement_max_ns.max(stats.retirement_max_ns);
        for (dst, src) in total
            .retirement_latency_buckets
            .iter_mut()
            .zip(stats.retirement_latency_buckets)
        {
            *dst = dst.saturating_add(src);
        }
        total.retirement_pinned_bytes = total
            .retirement_pinned_bytes
            .saturating_add(stats.retirement_pinned_bytes);
        for (dst, src) in total.restores_by_tier.iter_mut().zip(stats.restores_by_tier) {
            *dst = dst.saturating_add(src);
        }
        total.lookups = total.lookups.saturating_add(stats.lookups);
        total.hits = total.hits.saturating_add(stats.hits);
        total.reused_tokens = total.reused_tokens.saturating_add(stats.reused_tokens);
        total.stored = total.stored.saturating_add(stats.stored);
        total.row_refills = total.row_refills.saturating_add(stats.row_refills);
        total.progress = total.progress.saturating_add(stats.progress);
        total.store_skipped = total.store_skipped.saturating_add(stats.store_skipped);
        total.store_failed = total.store_failed.saturating_add(stats.store_failed);
        for (dst, src) in total.held.iter_mut().zip(stats.held) {
            *dst = dst.saturating_add(src);
        }
        for (dst, src) in total.dropped.iter_mut().zip(stats.dropped) {
            *dst = dst.saturating_add(src);
        }
        for (dst, src) in total.refusal_drops.iter_mut().zip(stats.refusal_drops) {
            *dst = dst.saturating_add(src);
        }
        for (dst, src) in total.expired.iter_mut().zip(stats.expired) {
            *dst = dst.saturating_add(src);
        }
        for (dst, src) in total.rows_thinned.iter_mut().zip(stats.rows_thinned) {
            *dst = dst.saturating_add(src);
        }
        for (dst, src) in total.packed_records.iter_mut().zip(stats.packed_records) {
            *dst = dst.saturating_add(src);
        }
        for (dst, src) in total.per_rank_records.iter_mut().zip(stats.per_rank_records) {
            *dst = dst.saturating_add(src);
        }
        total.abandoned_stores = total.abandoned_stores.saturating_add(stats.abandoned_stores);
        for (dst_tier, src_tier) in total.root_records.iter_mut().zip(&stats.root_records) {
            for (dst, &src) in dst_tier.iter_mut().zip(src_tier) {
                *dst = dst.saturating_add(src);
            }
        }
        for (dst_tier, src_tier) in total.root_pages.iter_mut().zip(&stats.root_pages) {
            for (dst, &src) in dst_tier.iter_mut().zip(src_tier) {
                *dst = dst.saturating_add(src);
            }
        }
        for (dst, src) in total
            .deeper_link_records
            .iter_mut()
            .zip(stats.deeper_link_records)
        {
            *dst = dst.saturating_add(src);
        }
        for (dst, src) in total
            .deeper_link_pages
            .iter_mut()
            .zip(stats.deeper_link_pages)
        {
            *dst = dst.saturating_add(src);
        }
        total.fetched = total.fetched.saturating_add(stats.fetched);
        total.fetch_failed = total.fetch_failed.saturating_add(stats.fetch_failed);
        total.bytes_out = total.bytes_out.saturating_add(stats.bytes_out);
        total.bytes_in = total.bytes_in.saturating_add(stats.bytes_in);
        total.outbound_in_flight = total
            .outbound_in_flight
            .saturating_add(stats.outbound_in_flight);
        total.parked_records = total.parked_records.saturating_add(stats.parked_records);
        total.inbound_in_flight = total
            .inbound_in_flight
            .saturating_add(stats.inbound_in_flight);
        total.memory_records = total.memory_records.saturating_add(stats.memory_records);
        total.slots_used = total.slots_used.saturating_add(stats.slots_used);
        total.slots_total = total.slots_total.saturating_add(stats.slots_total);
        total.intake_slots = total.intake_slots.saturating_add(stats.intake_slots);
        total.memory_bytes = total.memory_bytes.saturating_add(stats.memory_bytes);
        total.disk_records = total.disk_records.saturating_add(stats.disk_records);
        total.disk_bytes = total.disk_bytes.saturating_add(stats.disk_bytes);
        total.disk_reserved_records = total
            .disk_reserved_records
            .saturating_add(stats.disk_reserved_records);
        total.disk_reserved_bytes = total
            .disk_reserved_bytes
            .saturating_add(stats.disk_reserved_bytes);
        if stats.outbound_rate.is_finite() && stats.outbound_rate > 0.0 {
            total.outbound_rate += stats.outbound_rate;
        }
        if stats.inbound_rate.is_finite() && stats.inbound_rate > 0.0 {
            total.inbound_rate += stats.inbound_rate;
        }
        if let Some(rates) = stats.pool_inbound_rates {
            let acc = total.pool_inbound_rates.get_or_insert([0.0; 4]);
            for (dst, src) in acc.iter_mut().zip(rates) {
                if src.is_finite() && src > 0.0 {
                    *dst += src;
                }
            }
        }
        for (dst, src) in total
            .spill_skipped_unprofitable
            .iter_mut()
            .zip(stats.spill_skipped_unprofitable)
        {
            *dst = dst.saturating_add(src);
        }
        for (dst, src) in total
            .spill_skipped_unprofitable_bytes
            .iter_mut()
            .zip(stats.spill_skipped_unprofitable_bytes)
        {
            *dst = dst.saturating_add(src);
        }
    }
    any.then_some(total)
}

/// Aggregates per-rank scheduler gauges into the server's fleet-wide [`Metrics`].
///
/// Physical KV pool counters (`free_pages`, `free_slots`, `cached_pages`, snapshots) are
/// summed across all `W` independent rank pools. Logical request ownership counters
/// (`active_requests`, `pending`, `cache_lookups`, `cache_hits`, `reused_tokens`) count
/// each request once on its deterministic owner rank so `W`-way Narrow replication never
/// inflates logical fleet totals by `W`.
/// Computes this rank's physical occupied request KV tokens in O(1) from `SchedulerStats`.
///
/// `total_pages - free_pages` counts every non-free page in the KV pool, including VMM-aliased
/// snapshot backing pages removed from `free_pages` by `reserve_snapshot_id`. Subtracting
/// `snapshot_backing_pages` excludes those continuation-state pages so the value measures
/// strictly occupied request KV tokens; under host-snapshot overflow with
/// `skip_snapshot_aliases`, `snapshot_backing_pages` is zero.
#[inline]
fn worker_physical_kv_tokens(worker: &Worker<'_>, stats: &SchedulerStats) -> u64 {
    let total_pages = worker.config.limits.pages as usize;
    let occupied_kv_pages = total_pages
        .saturating_sub(stats.free_pages)
        .saturating_sub(stats.snapshot_backing_pages);
    (occupied_kv_pages as u64).saturating_mul(worker.config.contract.cache.page_tokens as u64)
}

pub(super) struct DpEpFleetMetrics {
    metrics: Arc<super::super::metrics::Metrics>,
    shared_host_store: bool,
    router: Option<Arc<DpRouter>>,
    state: Mutex<FleetMetricsState>,
}

impl DpEpFleetMetrics {
    #[cfg(test)]
    pub fn new(metrics: Arc<super::super::metrics::Metrics>, world_size: usize) -> Self {
        Self::new_with_shared_store(metrics, world_size, false)
    }

    pub fn new_with_shared_store(
        metrics: Arc<super::super::metrics::Metrics>,
        world_size: usize,
        shared_host_store: bool,
    ) -> Self {
        Self {
            metrics,
            shared_host_store,
            router: None,
            state: Mutex::new(FleetMetricsState {
                ranks: (0..world_size).map(|_| RankMetricsSlot::default()).collect(),
                owned_cache: (0, 0, 0),
                total: SchedulerStats::default(),
                total_pending: 0,
                store_stats: vec![None; world_size],
                offload_urgent: vec![false; world_size],
                gate_urgent_published: false,
            }),
        }
    }

    /// Attaches the fleet [`DpRouter`] so every rank update publishes lock-free live KV
    /// headroom (`free_pages` / usable `config.limits.pages`) and O(1) physical KV token volume.
    pub(super) fn with_router(mut self, router: Arc<DpRouter>) -> Self {
        self.router = Some(router);
        self
    }

    pub fn update_store_stats(&self, rank: usize, stats: flare_selene::StoreStats) {
        if self.shared_host_store {
            let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(slot) = state.store_stats.first_mut() {
                *slot = Some(stats);
            }
            self.metrics.store(stats);
            return;
        }
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let Some(slot) = state.store_stats.get_mut(rank) else {
            return;
        };
        *slot = Some(stats);
        if let Some(total) = sum_store_stats(&state.store_stats) {
            self.metrics.store(total);
        }
    }

    pub fn update_offload_urgent(
        &self,
        rank: usize,
        urgent: bool,
        copy_gate: Option<&crate::offload::CopyEngineGate>,
    ) {
        let Some(gate) = copy_gate else {
            return;
        };
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let Some(slot) = state.offload_urgent.get_mut(rank) else {
            return;
        };
        if *slot == urgent {
            return;
        }
        *slot = urgent;
        let any_urgent = state.offload_urgent.iter().any(|&flag| flag);
        if any_urgent != state.gate_urgent_published {
            state.gate_urgent_published = any_urgent;
            gate.set_background_urgent(any_urgent);
        }
    }

    #[cfg(test)]
    pub fn update(&self, rank: usize, stats: SchedulerStats, pending: usize) {
        self.update_with_ownership(rank, stats, stats.active_requests, pending, false);
    }

    pub(super) fn publish_shutdown(
        &self,
        rank: usize,
        stats: SchedulerStats,
        active: usize,
        total_pages: usize,
        in_narrow: bool,
    ) {
        if let Some(router) = self.router.as_deref() {
            router.update_rank_kv_state(rank, stats.free_pages, total_pages, 0);
        }
        self.update_with_ownership(rank, stats, active, 0, in_narrow);
    }

    pub(super) fn update_worker(&self, rank: usize, worker: &Worker<'_>, in_narrow: bool) {
        let stats = worker.scheduler.stats();
        if let Some(router) = self.router.as_deref() {
            // `worker.config.limits.pages` already excludes any carved host-snapshot
            // transfer rows, matching the scheduler's usable KV page pool.
            router.update_rank_kv_state(
                rank,
                stats.free_pages,
                worker.config.limits.pages as usize,
                worker_physical_kv_tokens(worker, &stats),
            );
        }
        let active = if in_narrow {
            worker.owned_active_count()
        } else {
            stats.active_requests
        };
        let pending = if in_narrow {
            worker.owned_pending_count()
        } else {
            worker.pending.len()
        };
        self.update_with_ownership(rank, stats, active, pending, in_narrow);
    }

    pub(super) fn record_owned_cache(&self, delta: (u64, u64, u64)) {
        if delta == (0, 0, 0) {
            return;
        }
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        state.owned_cache.0 = state.owned_cache.0.saturating_add(delta.0);
        state.owned_cache.1 = state.owned_cache.1.saturating_add(delta.1);
        state.owned_cache.2 = state.owned_cache.2.saturating_add(delta.2);
        state.total.cache_lookups = state.owned_cache.0;
        state.total.cache_hits = state.owned_cache.1;
        state.total.reused_tokens = state.owned_cache.2;
        // Keep `state` locked across gauge publication so concurrent rank updates cannot
        // interleave torn or reordered fleet-total writes (callers may still sample rank-local
        // `stats` in arbitrary order before acquiring the lock).
        self.metrics.scheduler(state.total);
        self.metrics
            .pending
            .store(state.total_pending as u64, Ordering::Relaxed);
    }

    fn update_with_ownership(
        &self,
        rank: usize,
        stats: SchedulerStats,
        active: usize,
        pending: usize,
        in_narrow: bool,
    ) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let Some(slot) = state.ranks.get_mut(rank) else {
            return;
        };
        let raw_cache = (stats.cache_lookups, stats.cache_hits, stats.reused_tokens);
        if slot.stats == stats
            && slot.active == active
            && slot.pending == pending
            && slot.last_raw_cache == raw_cache
        {
            return;
        }
        let old_stats = slot.stats;
        let old_active = slot.active;
        let old_pending = slot.pending;
        let delta = (
            raw_cache.0.saturating_sub(slot.last_raw_cache.0),
            raw_cache.1.saturating_sub(slot.last_raw_cache.1),
            raw_cache.2.saturating_sub(slot.last_raw_cache.2),
        );
        slot.last_raw_cache = raw_cache;
        slot.stats = stats;
        slot.active = active;
        slot.pending = pending;
        if !in_narrow {
            state.owned_cache.0 = state.owned_cache.0.saturating_add(delta.0);
            state.owned_cache.1 = state.owned_cache.1.saturating_add(delta.1);
            state.owned_cache.2 = state.owned_cache.2.saturating_add(delta.2);
        }
        let prev_active_total = state.total.active_requests;
        apply_scheduler_stats_delta(&mut state.total, old_stats, stats);
        state.total.active_requests = prev_active_total
            .wrapping_sub(old_active)
            .wrapping_add(active);
        state.total.cache_lookups = state.owned_cache.0;
        state.total.cache_hits = state.owned_cache.1;
        state.total.reused_tokens = state.owned_cache.2;
        state.total_pending = state
            .total_pending
            .wrapping_sub(old_pending)
            .wrapping_add(pending);
        // Keep `state` locked across gauge publication so concurrent rank updates cannot
        // interleave torn or reordered fleet-total writes (callers may still sample rank-local
        // `stats` in arbitrary order before acquiring the lock).
        self.metrics.scheduler(state.total);
        self.metrics
            .pending
            .store(state.total_pending as u64, Ordering::Relaxed);
    }

    pub fn clear_pending(&self, rank: usize) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let Some(slot) = state.ranks.get_mut(rank) else {
            return;
        };
        let old_pending = std::mem::take(&mut slot.pending);
        if old_pending == 0 {
            return;
        }
        state.total_pending = state.total_pending.wrapping_sub(old_pending);
        self.metrics
            .pending
            .store(state.total_pending as u64, Ordering::Relaxed);
    }
}

/// Validates every rank manifest for multi-rank DP-EP serving, including cross-rank graph
/// catalog parity, tuning-graph schema and reference-order parity, independent per-rank
/// local host prefix-cache offload bindings, and rejection of unsupported features
/// (remote prefix-cache pools, sharded offload, host-hashed Engram tables, persistent workers).
fn validate_dp_ep_rank_manifests(
    config: &ModelConfig,
    manifests: &[ExecutionManifest],
) -> Result<DpEpCatalog> {
    let any_offload = manifests.iter().any(|m| m.offload.is_some());
    let shared_dp_ep_offload = manifests
        .first()
        .and_then(|m| m.offload.as_ref())
        .is_some_and(|b| b.is_data_parallel_shared());
    for (rank, manifest) in manifests.iter().enumerate() {
        crate::model::catalog::validate(config, manifest)
            .map_err(|err| Error::from(format!("DP-EP rank {rank} catalog validation failed: {err}")))?;
        if manifest.offload.is_some() != any_offload {
            return Err(
                "host prefix offload must be configured uniformly across all DP-EP ranks".into(),
            );
        }
        if let Some(binding) = manifest.offload.as_ref() {
            if binding.has_pool() {
                return Err(
                    "remote prefix-cache pools are not supported with multi-rank DP-EP serving"
                        .into(),
                );
            }
            if binding.sharded() {
                return Err(
                    "sharded multi-host prefix offload is not supported with multi-rank DP-EP serving"
                        .into(),
                );
            }
            if shared_dp_ep_offload {
                if !binding.is_data_parallel_shared() {
                    return Err(
                        "host prefix offload must be uniformly shared across all DP-EP ranks"
                            .into(),
                    );
                }
                if binding.geometry_ranks().is_some_and(|n| n != manifests.len()) {
                    return Err(format!(
                        "shared DP-EP host prefix offload must cover all {} ranks",
                        manifests.len()
                    )
                    .into());
                }
                if let Some(first) = manifests[0].offload.as_ref()
                    && !binding.shares(first)
                {
                    return Err(
                        "shared DP-EP host prefix offload ranks must share one prepared store"
                            .into(),
                    );
                }
            } else {
                if binding.is_data_parallel_shared() {
                    return Err(
                        "host prefix offload must be uniformly shared across all DP-EP ranks"
                            .into(),
                    );
                }
                if binding.geometry_ranks().is_some_and(|n| n != 1) {
                    return Err(
                        "DP-EP host prefix offload requires one independent single-rank store per rank or one shared DP-EP store"
                            .into(),
                    );
                }
                for earlier in &manifests[..rank] {
                    if let Some(other) = earlier.offload.as_ref()
                        && binding.shares(other)
                    {
                        return Err(
                            "DP-EP ranks must own independent host prefix offload stores or a shared DP-EP store"
                                .into(),
                        );
                    }
                }
            }
        }
        if !manifest.persistent_workers.is_empty() {
            return Err(
                "persistent workers are not supported with multi-rank DP-EP serving".into(),
            );
        }
        if manifest.engram.as_ref().is_some_and(|binding| {
            binding
                .shared
                .index
                .tables
                .iter()
                .any(|table| table.request.is_none())
        }) {
            return Err(
                "host-hashed Engram tables are not supported with multi-rank DP-EP serving".into(),
            );
        }
    }
    let catalog = DpEpCatalog::from_manifest(&manifests[0], config.parallelism)?;
    let rank0_tuning_refs = manifests[0].referenced_tuning_graphs();
    for (rank, manifest) in manifests.iter().enumerate().skip(1) {
        let peer_catalog = DpEpCatalog::from_manifest(manifest, config.parallelism)
            .map_err(|err| Error::from(format!("DP-EP rank {rank} catalog build failed: {err}")))?;
        if peer_catalog.graphs != catalog.graphs
            || !manifests[0]
                .graphs
                .iter()
                .zip(&manifest.graphs)
                .all(|(a, b)| a.name == b.name)
        {
            return Err(Error::from(format!(
                "DP-EP rank {rank} graph catalog differs from rank 0"
            )));
        }
        let tuning_schema_matches = manifests[0].tuning_graphs.len() == manifest.tuning_graphs.len()
            && manifests[0]
                .tuning_graphs
                .iter()
                .zip(&manifest.tuning_graphs)
                .all(|(a, b)| {
                    a.name == b.name && a.outputs == b.outputs && a.status_buffer == b.status_buffer
                });
        if !tuning_schema_matches || manifest.referenced_tuning_graphs() != rank0_tuning_refs {
            return Err(Error::from(format!(
                "DP-EP rank {rank} tuning graphs differ from rank 0"
            )));
        }
        if !manifests[0]
            .graphs
            .iter()
            .zip(&manifest.graphs)
            .all(|(a, b)| a.tuned_bindings == b.tuned_bindings)
        {
            return Err(Error::from(format!(
                "DP-EP rank {rank} tuning graph bindings differ from rank 0"
            )));
        }
    }
    Ok(catalog)
}

struct DualIngressInner {
    closed: bool,
    queued_items: usize,
    next_narrow_request_id: u64,
    queue: VecDeque<Vec<Incoming>>,
    narrow_batches: Vec<VecDeque<Incoming>>,
    wide_queues: Vec<VecDeque<Incoming>>,
    narrow_pending_host_hit: Option<flare_selene::HostHit>,
    narrow_agreed_host_hits: Vec<Option<flare_selene::HostHit>>,
    /// In-flight Narrow lockstep host-KV restores: `key -> per-rank completion`
    /// (`None` = DMA still in flight, `Some(ok)` = `StoreEvent::Fetched` received).
    narrow_fetches: std::collections::HashMap<flare_selene::PrefixKey, Vec<Option<bool>>>,
    /// Per-rank completed Narrow fetches latched inside `decide_narrow_leader`
    /// for lockstep application across all `W` ranks.
    latched_narrow_fetches: Vec<Vec<(flare_selene::PrefixKey, bool)>>,
}

/// Bounded, closable fleet ingress gate for dual-catalog DP-EP deployments.
///
/// Request groups enqueue atomically into one FIFO queue; wave-boundary barrier leaders
/// inspect queue depth and image-conditioning requirements against
/// `dp_ep_narrow_max_fleet_concurrency`, either replicating each request across all `W` ranks
/// (real HTTP `Incoming` on its deterministic [`DpRouter`] owner, silent shadow replicas on
/// peer ranks) or draining directly into per-rank Wide queues on `Narrow -> Wide` handoff
/// while keeping multi-item groups co-located on one rank.
pub(super) struct DualModeIngress {
    router: Arc<DpRouter>,
    world_size: usize,
    max_queue: usize,
    shared_host_store: bool,
    /// Mirror of `inner.queue.len()` updated under `self.inner` so steady-Wide ranks skip
    /// acquiring `self.inner` when no new requests are queued.
    pending_queue_len: CachePadded<AtomicUsize>,
    /// Per-rank mirror of `inner.wide_queues[rank].len()` updated under `self.inner`.
    wide_queue_lens: Vec<CachePadded<AtomicUsize>>,
    /// Rank 0's lock-free `HostStore::has_records()` observation refreshed right before
    /// each Narrow cycle barrier and latched unanimously inside `decide_narrow_leader`.
    shared_store_nonempty_hint: AtomicBool,
    /// Cycle-latched snapshot of `shared_store_nonempty_hint` written by the barrier
    /// leader inside `decide_narrow_leader` before `agree_narrow_cycle` releases all `W`
    /// ranks. Guarantees every rank takes the identical branch before `agree_narrow_host_hit`.
    narrow_cycle_store_nonempty: AtomicBool,
    inner: Mutex<DualIngressInner>,
}

impl DualModeIngress {
    #[cfg_attr(not(test), allow(dead_code))]
    pub(super) fn new(router: Arc<DpRouter>, world_size: usize, max_queue: usize) -> Self {
        Self::new_with_shared_host_store(router, world_size, max_queue, false)
    }

    pub(super) fn new_with_shared_host_store(
        router: Arc<DpRouter>,
        world_size: usize,
        max_queue: usize,
        shared_host_store: bool,
    ) -> Self {
        Self {
            router,
            world_size,
            max_queue: max_queue.max(1),
            shared_host_store,
            pending_queue_len: CachePadded::new(AtomicUsize::new(0)),
            wide_queue_lens: (0..world_size)
                .map(|_| CachePadded::new(AtomicUsize::new(0)))
                .collect(),
            shared_store_nonempty_hint: AtomicBool::new(true),
            narrow_cycle_store_nonempty: AtomicBool::new(true),
            inner: Mutex::new(DualIngressInner {
                closed: false,
                queued_items: 0,
                next_narrow_request_id: 1,
                queue: VecDeque::new(),
                narrow_batches: (0..world_size).map(|_| VecDeque::new()).collect(),
                wide_queues: (0..world_size).map(|_| VecDeque::new()).collect(),
                narrow_pending_host_hit: None,
                narrow_agreed_host_hits: vec![None; world_size],
                narrow_fetches: std::collections::HashMap::new(),
                latched_narrow_fetches: (0..world_size).map(|_| Vec::new()).collect(),
            }),
        }
    }

    pub(super) fn shared_host_store(&self) -> bool {
        self.shared_host_store
    }

    pub(super) fn note_shared_store_nonempty(&self, nonempty: bool) {
        self.shared_store_nonempty_hint
            .store(nonempty, Ordering::Release);
    }

    pub(super) fn narrow_cycle_store_nonempty(&self) -> bool {
        self.narrow_cycle_store_nonempty.load(Ordering::Acquire)
    }

    pub(super) fn world_size(&self) -> usize {
        self.world_size
    }

    /// Broadcasts Rank 0's selected shared host-store hit to all `W` ranks in
    /// lockstep using a single abort-aware coordinator barrier.
    pub(super) fn agree_narrow_host_hit(
        &self,
        rank: usize,
        coordinator: &DpEpCoordinator,
        rank0_hit: Option<flare_selene::HostHit>,
    ) -> Result<Option<flare_selene::HostHit>> {
        if rank == 0 {
            let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            inner.narrow_pending_host_hit = rank0_hit;
        }
        coordinator.startup_barrier_with_release(rank, || {
            let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            let chosen = inner.narrow_pending_host_hit.take();
            for slot in &mut inner.narrow_agreed_host_hits {
                *slot = chosen.clone();
            }
        })?;
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        Ok(inner
            .narrow_agreed_host_hits
            .get_mut(rank)
            .and_then(Option::take))
    }

    /// Registers a Narrow lockstep host-KV fetch before any rank submits `store.fetch`.
    pub(super) fn register_narrow_fetch(&self, key: flare_selene::PrefixKey) {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        inner
            .narrow_fetches
            .entry(key)
            .or_insert_with(|| vec![None; self.world_size]);
    }

    /// Records `rank`'s `StoreEvent::Fetched` outcome if `key` belongs to an
    /// active Narrow lockstep restore. Returns `(was_tracked, all_ranks_done)`.
    pub(super) fn record_narrow_fetch_done_if_tracked(
        &self,
        rank: usize,
        key: flare_selene::PrefixKey,
        ok: bool,
    ) -> (bool, bool) {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let Some(ranks) = inner.narrow_fetches.get_mut(&key) else {
            return (false, false);
        };
        if let Some(slot) = ranks.get_mut(rank) {
            *slot = Some(ok);
        }
        let all_done = ranks.iter().all(Option::is_some);
        (true, all_done)
    }

    fn latch_completed_narrow_fetches(inner: &mut DualIngressInner, world_size: usize) {
        let ready: Vec<flare_selene::PrefixKey> = inner
            .narrow_fetches
            .iter()
            .filter(|(_, ranks)| ranks.iter().all(Option::is_some))
            .map(|(&key, _)| key)
            .collect();
        for key in ready {
            if let Some(ranks) = inner.narrow_fetches.remove(&key) {
                let all_ok = ranks.iter().all(|r| *r == Some(true));
                for r in 0..world_size {
                    inner.latched_narrow_fetches[r].push((key, all_ok));
                }
            }
        }
    }

    fn drain_all_narrow_fetches_for_wide(inner: &mut DualIngressInner, world_size: usize) {
        for (key, ranks) in inner.narrow_fetches.drain() {
            for r in 0..world_size {
                if let Some(ok) = ranks.get(r).copied().flatten() {
                    inner.latched_narrow_fetches[r].push((key, ok));
                }
            }
        }
    }

    pub(super) fn take_latched_narrow_fetches(
        &self,
        rank: usize,
    ) -> Vec<(flare_selene::PrefixKey, bool)> {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        inner
            .latched_narrow_fetches
            .get_mut(rank)
            .map(std::mem::take)
            .unwrap_or_default()
    }

    /// Drains any already-received per-rank Narrow `Fetched` events during an
    /// admission-triggered `Narrow -> Wide` escalation.
    pub(super) fn drain_rank_narrow_fetches_for_wide(
        &self,
        rank: usize,
    ) -> Vec<(flare_selene::PrefixKey, bool)> {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let mut out = inner
            .latched_narrow_fetches
            .get_mut(rank)
            .map(std::mem::take)
            .unwrap_or_default();
        for (&key, ranks) in inner.narrow_fetches.iter_mut() {
            if let Some(ok) = ranks.get_mut(rank).and_then(Option::take) {
                out.push((key, ok));
            }
        }
        out
    }

    #[inline]
    fn publish_queue_len(&self, inner: &DualIngressInner) {
        self.pending_queue_len
            .store(inner.queue.len(), Ordering::Release);
    }

    #[inline]
    fn publish_wide_len(&self, inner: &DualIngressInner, rank: usize) {
        self.wide_queue_lens[rank].store(inner.wide_queues[rank].len(), Ordering::Release);
    }

    #[inline]
    fn publish_all_wide_lens(&self, inner: &DualIngressInner) {
        self.publish_queue_len(inner);
        for rank in 0..self.world_size {
            self.publish_wide_len(inner, rank);
        }
    }

    pub(super) fn try_enqueue(&self, items: Vec<Incoming>) -> Result<()> {
        if items.is_empty() {
            return Ok(());
        }
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if inner.closed {
            return Err(Error::admission(
                crate::AdmissionError::Unavailable,
                "native model worker disconnected",
            ));
        }
        Self::purge_cancelled(&mut inner);
        if inner.queued_items.saturating_add(items.len()) > self.max_queue {
            self.publish_queue_len(&inner);
            return Err(Error::admission(
                crate::AdmissionError::Capacity,
                "native request queue is full",
            ));
        }
        inner.queued_items += items.len();
        inner.queue.push_back(items);
        self.publish_queue_len(&inner);
        Ok(())
    }

    fn purge_cancelled(inner: &mut DualIngressInner) {
        let mut remaining = 0usize;
        inner.queue.retain_mut(|group| {
            group.retain(|incoming| {
                let cancelled = incoming.cancelled.load(Ordering::Acquire);
                if cancelled {
                    incoming.record_cancelled();
                }
                !cancelled
            });
            remaining += group.len();
            !group.is_empty()
        });
        inner.queued_items = remaining;
    }

    fn has_image_conditioned(inner: &DualIngressInner) -> bool {
        inner
            .queue
            .iter()
            .flatten()
            .any(|inc| !inc.prompt.conditioned_inputs.is_empty())
    }

    fn assign_wide_group_owner(&self, group: &mut [Incoming]) -> usize {
        if group.len() == 1 {
            let (owner, guard) = self.router.route(&group[0].prompt.tokens);
            group[0]._rank_load = Some(guard);
            owner
        } else {
            let (owner, guards) = self.router.route_group(&group[0].prompt.tokens, group.len());
            for (incoming, guard) in group.iter_mut().zip(guards) {
                incoming._rank_load = Some(guard);
            }
            owner
        }
    }

    fn assign_narrow_group_owner(&self, group: &mut [Incoming]) -> usize {
        if group.len() == 1 {
            let (owner, guard) = self.router.route_narrow(&group[0].prompt.tokens);
            group[0]._rank_load = Some(guard);
            owner
        } else {
            let (owner, guards) = self
                .router
                .route_group_narrow(&group[0].prompt.tokens, group.len());
            for (incoming, guard) in group.iter_mut().zip(guards) {
                incoming._rank_load = Some(guard);
            }
            owner
        }
    }

    fn record_wide_owner_prefixes(&self, rank: usize, worker: &Worker<'_>) {
        for active in worker.active.iter().flatten() {
            if !active.incoming.shadow_replica {
                self.router
                    .record_rank_prefix(rank, &active.incoming.prompt.tokens);
            }
        }
        for (incoming, _) in &worker.parked {
            if !incoming.shadow_replica {
                self.router.record_rank_prefix(rank, &incoming.prompt.tokens);
            }
        }
        for incoming in &worker.pending {
            if !incoming.shadow_replica {
                self.router.record_rank_prefix(rank, &incoming.prompt.tokens);
            }
        }
    }

    fn record_replicated_prefix(&self, tokens: &[u32]) {
        self.router.record_replicated_prefix(tokens);
    }

    fn route_queue_to_wide(&self, inner: &mut DualIngressInner) {
        Self::purge_cancelled(inner);
        while let Some(mut group) = inner.queue.pop_front() {
            let owner = self.assign_wide_group_owner(&mut group);
            inner.wide_queues[owner].extend(group);
            self.publish_wide_len(inner, owner);
        }
        inner.queued_items = 0;
        self.publish_queue_len(inner);
    }

    fn decide_narrow_leader(
        &self,
        narrow_lanes: usize,
        surviving: NarrowSurvivingCounts,
        cancels: NarrowCancelMasks,
        pressure_action: Option<NarrowPressureAction>,
        retry_deferred: bool,
        rank0_step: NarrowStep,
    ) -> NarrowCycleDecision {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        self.narrow_cycle_store_nonempty.store(
            self.shared_store_nonempty_hint.load(Ordering::Acquire),
            Ordering::Release,
        );
        Self::latch_completed_narrow_fetches(&mut inner, self.world_size);
        Self::purge_cancelled(&mut inner);
        self.publish_queue_len(&inner);
        let queued = inner.queued_items;
        let has_wide_only = Self::has_image_conditioned(&inner);
        if has_wide_only || surviving.total().saturating_add(queued) > narrow_lanes {
            Self::drain_all_narrow_fetches_for_wide(&mut inner, self.world_size);
            self.route_queue_to_wide(&mut inner);
            return NarrowCycleDecision::TransitionToWide { cancels };
        }
        if cancels.any() {
            return NarrowCycleDecision::Step {
                cancels,
                step: NarrowStep::Idle,
            };
        }
        if let Some(action) = pressure_action {
            return NarrowCycleDecision::RelievePressure { action };
        }
        if retry_deferred && (surviving.parked > 0 || surviving.pending > 0) {
            return NarrowCycleDecision::RetryDeferred {
                cancels: NarrowCancelMasks::default(),
            };
        }
        if queued > 0 && surviving.total() < narrow_lanes {
            let mut budget = queued.min(narrow_lanes - surviving.total());
            let mut taken = 0usize;
            while budget > 0 {
                let Some(mut group) = inner.queue.pop_front() else {
                    break;
                };
                if group.len() > budget {
                    let remainder = group.split_off(budget);
                    inner.queue.push_front(remainder);
                }
                // Reserve tentative Narrow owner load without recording fleet-wide residency in
                // `DpRouter` until Narrow checkpoints actually publish; aborted/escalated Narrow
                // admissions or dropped shadow replicas must not poison Wide prefix affinity.
                let owner = self.assign_narrow_group_owner(&mut group);
                let count = group.len();
                for mut incoming in group {
                    let request_id = inner.next_narrow_request_id;
                    inner.next_narrow_request_id = request_id.wrapping_add(1).max(1);
                    incoming.narrow_request_id = request_id;
                    for r in 0..self.world_size {
                        if r != owner {
                            inner.narrow_batches[r].push_back(incoming.clone_shadow_replica());
                        }
                    }
                    inner.narrow_batches[owner].push_back(incoming);
                }
                inner.queued_items = inner.queued_items.saturating_sub(count);
                budget -= count;
                taken += count;
            }
            self.publish_queue_len(&inner);
            return NarrowCycleDecision::Admit {
                cancels: NarrowCancelMasks::default(),
                count: taken,
            };
        }
        NarrowCycleDecision::Step {
            cancels: NarrowCancelMasks::default(),
            step: rank0_step,
        }
    }

    fn take_narrow_batch(&self, rank: usize, count: usize) -> Vec<Incoming> {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let batch = &mut inner.narrow_batches[rank];
        let n = count.min(batch.len());
        batch.drain(..n).collect()
    }

    fn drain_wide_for_rank(&self, rank: usize, coordinator: &DpEpCoordinator) -> Vec<Incoming> {
        if self.wide_queue_lens[rank].load(Ordering::Acquire) == 0
            && (self.pending_queue_len.load(Ordering::Acquire) == 0
                || coordinator.mode() != ExecutionMode::Wide)
        {
            return Vec::new();
        }
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if coordinator.mode() == ExecutionMode::Wide {
            self.route_queue_to_wide(&mut inner);
        }
        let drained = inner.wide_queues[rank].drain(..).collect();
        self.publish_wide_len(&inner, rank);
        drained
    }

    fn can_reenter_narrow(&self, narrow_lanes: usize) -> bool {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        Self::purge_cancelled(&mut inner);
        self.publish_queue_len(&inner);
        inner.wide_queues.iter().all(VecDeque::is_empty)
            && !Self::has_image_conditioned(&inner)
            && inner.queued_items <= narrow_lanes
    }

    pub(super) fn close_and_fail_all(&self, error: &Error) {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        inner.closed = true;
        inner.queued_items = 0;
        for group in inner.queue.drain(..) {
            for incoming in group {
                incoming.fail(error.clone());
            }
        }
        for q in &mut inner.narrow_batches {
            for incoming in q.drain(..) {
                incoming.fail(error.clone());
            }
        }
        for q in &mut inner.wide_queues {
            for incoming in q.drain(..) {
                incoming.fail(error.clone());
            }
        }
        self.publish_all_wide_lens(&inner);
    }
}

fn build_scheduler_for_graphs(
    config: &ModelConfig,
    manifest: &ExecutionManifest,
    scheduler_graphs: &[crate::execution::GraphDescriptor],
    policy: PolicyConfig,
    max_snapshot_restore_batch: Option<usize>,
    skip_snapshot_aliases: bool,
) -> Result<RequestScheduler> {
    configure_scheduler_for_graphs_with_options(
        config,
        manifest,
        scheduler_graphs,
        policy,
        max_snapshot_restore_batch,
        skip_snapshot_aliases,
    )
}

/// Configures a per-rank [`RequestScheduler`] containing strictly wide (`!is_narrow()`)
/// graphs from `config` and `manifest`.
#[cfg_attr(not(test), allow(dead_code))]
pub(super) fn configure_rank_scheduler(
    config: &ModelConfig,
    manifest: &ExecutionManifest,
    policy: PolicyConfig,
) -> Result<RequestScheduler> {
    configure_scheduler(config, manifest, policy)
}

/// Configures isolated wide and narrow scheduler catalogs sharing one KV pool.
///
/// On pure DP-EP manifests (`dp_ep_narrow_max_fleet_concurrency == 0` or no `narrow-*` graphs), returns
/// the wide scheduler and `None`. On dual-catalog manifests, returns the narrow scheduler
/// active at startup alongside the inactive wide [`SchedulerCatalog`] for mode switches.
#[cfg_attr(not(test), allow(dead_code))]
pub(super) fn configure_dual_rank_scheduler(
    config: &ModelConfig,
    manifest: &ExecutionManifest,
    policy: PolicyConfig,
) -> Result<(RequestScheduler, Option<(ExecutionMode, SchedulerCatalog)>)> {
    configure_dual_rank_scheduler_with_overflow(config, manifest, policy, None, false)
}

pub(super) fn configure_dual_rank_scheduler_with_overflow(
    config: &ModelConfig,
    manifest: &ExecutionManifest,
    policy: PolicyConfig,
    max_snapshot_restore_batch: Option<usize>,
    skip_snapshot_aliases: bool,
) -> Result<(RequestScheduler, Option<(ExecutionMode, SchedulerCatalog)>)> {
    let wide_graphs: Vec<_> = manifest
        .graphs
        .iter()
        .filter(|graph| !graph.is_narrow())
        .cloned()
        .collect();
    let wide_scheduler = build_scheduler_for_graphs(
        config,
        manifest,
        &wide_graphs,
        policy,
        max_snapshot_restore_batch,
        skip_snapshot_aliases,
    )?;
    if config.parallelism.dp_ep_narrow_max_fleet_concurrency() == 0
        || !manifest.graphs.iter().any(|g| g.is_narrow())
    {
        return Ok((wide_scheduler, None));
    }
    let narrow_graphs: Vec<_> = manifest
        .graphs
        .iter()
        .filter(|g| {
            g.is_narrow()
                || matches!(
                    g.kind,
                    GraphKind::Init | GraphKind::Restore | GraphKind::Snapshot
                )
        })
        .cloned()
        .collect();
    let narrow_scheduler = build_scheduler_for_graphs(
        config,
        manifest,
        &narrow_graphs,
        policy,
        max_snapshot_restore_batch,
        skip_snapshot_aliases,
    )?;
    Ok((
        narrow_scheduler,
        Some((ExecutionMode::Narrow, wide_scheduler.into_catalog())),
    ))
}

fn sync_scheduler_mode(worker: &mut Worker<'_>, target: ExecutionMode) -> Result<()> {
    if let Some((active_mode, inactive_catalog)) = worker.dual_catalog.as_mut() {
        if *active_mode != target {
            worker.scheduler.swap_catalog(inactive_catalog)?;
            *active_mode = target;
        }
        worker
            .scheduler
            .set_coordinated_preemption(target == ExecutionMode::Narrow)?;
    }
    Ok(())
}

/// Drains every pending rank-local `Snapshot` capture before calling `worker.publish_narrow()`
/// once so slots that complete or park on the same step append to `worker.parked` in ascending
/// slot order on every rank regardless of rank-local snapshot retention differences.
fn drain_narrow_local_snapshots_and_publish<B: RankBackend>(
    rank: usize,
    worker: &mut Worker<'_>,
    backend: &mut B,
    coordinator: &DpEpCoordinator,
    dual: &DualModeIngress,
) -> Result<bool> {
    let mut drained_snapshot = false;
    while let Some(snap_plan) = worker.scheduler.plan_rank_local_snapshot() {
        let graph_index = crate::model::catalog::select_shape_with_drafts(
            worker.config,
            backend.manifest(),
            snap_plan.kind,
            snap_plan.batch_capacity,
            snap_plan.token_capacity,
            snap_plan.prefill_capacity(),
            snap_plan.packed_token_capacity,
            snap_plan.draft_tokens,
            crate::execution::SamplingMode::General,
        )?;
        execute_active_single_phase_with_metrics(
            worker,
            backend,
            coordinator,
            graph_index,
            &snap_plan,
            rank == 0,
        )?;
        if rank == 0 {
            record_narrow_snapshot_prefixes(worker, &snap_plan, dual);
        }
        drained_snapshot = true;
    }
    let published = worker.publish_narrow()?;
    Ok(drained_snapshot || published)
}

fn record_narrow_snapshot_prefixes(
    worker: &Worker<'_>,
    plan: &ScheduledPlan,
    dual: &DualModeIngress,
) {
    if plan.kind != GraphKind::Snapshot {
        return;
    }
    for lane in &plan.lanes {
        if let Ok(live) = worker.scheduler.request(lane.request) {
            let tokens = live.tokens();
            let consumed = (live.consumed_tokens as usize).min(tokens.len());
            if consumed > 0 {
                dual.record_replicated_prefix(&tokens[..consumed]);
            }
        }
    }
}

/// Builds a DP-EP rank worker with a detached admin command receiver and default awake sleep
/// state. DP-EP runtimes run `run_dp_ep_rank` rather than `Worker::run`, and `ModelRuntime`
/// rejects sleep, wake, and cache-reset admin calls with `AdmissionError::Feature` for DP-EP.
fn new_dp_ep_worker<'a>(
    config: &'a ModelConfig,
    frontend: &'a crate::frontend::Frontend,
    stop: &'a AtomicBool,
    metrics: &'a super::super::metrics::Metrics,
    scheduler: crate::scheduler::RequestScheduler,
    receiver: mpsc::Receiver<Vec<Incoming>>,
    queue_capacity: usize,
) -> Worker<'a> {
    let (_admin_tx, admin_rx) = mpsc::sync_channel(1);
    Worker::new(
        config,
        frontend,
        stop,
        metrics,
        scheduler,
        receiver,
        admin_rx,
        Arc::new(Mutex::new(None)),
        Arc::new(Mutex::new(crate::execution::SleepStatus::default())),
        queue_capacity,
    )
}

fn disabled_dp_ep_admin_tx() -> mpsc::SyncSender<super::AdminCommand> {
    let (admin_tx, _admin_rx) = mpsc::sync_channel(1);
    admin_tx
}

/// Launches `world_size` independent per-rank worker threads sharing one [`DpEpCoordinator`].
///
/// # Safety
/// Every rank manifest's prepared CUDA resources must remain exclusively owned and
/// retained until [`ModelRuntime::close`] confirms all rank streams have drained.
pub(super) unsafe fn start_dp_ep_runtime(
    rank0_manifest: ExecutionManifest,
    config: ModelConfig,
    queue_capacity: usize,
    event_capacity: usize,
    frontend: Arc<crate::frontend::Frontend>,
    peers: Option<RankPeers>,
    policy: PolicyConfig,
) -> std::result::Result<ModelRuntime, crate::server::StartFailure> {
    let world_size = config.parallelism.world_size();
    if config
        .device_pages
        .is_some_and(|device_pages| device_pages < config.limits.pages)
    {
        return Err(Error::from(
            "online KV cache tiering (--kv-cache-extend) is not yet supported on DP-EP cores",
        )
        .into());
    }
    let engram_stats = collect_engram_stats(&rank0_manifest, peers.as_ref());
    let async_transfer_health = collect_async_transfer_health(&rank0_manifest, peers.as_ref());
    let peer_manifests = match peers {
        Some(RankPeers::Threads(manifests)) if 1 + manifests.len() == world_size => manifests,
        Some(RankPeers::Processes(_)) => {
            return Err("in-process DP-EP serving requires all ranks in one process".into());
        }
        _ => {
            return Err(Error::from(format!(
                "DP-EP core declares {world_size} ranks but received mismatched rank manifests"
            ))
            .into());
        }
    };
    let mut manifests = Vec::with_capacity(world_size);
    manifests.push(rank0_manifest);
    manifests.extend(peer_manifests);
    let catalog = validate_dp_ep_rank_manifests(&config, &manifests)?;
    let dual_catalog = catalog.is_dual_catalog();
    let wide_decode_buckets = catalog.wide_decode_batch_capacities();
    let coordinator = Arc::new(DpEpCoordinator::new(catalog));
    let router = Arc::new(DpRouter::with_batch_capacities(
        world_size,
        config.limits.max_active,
        wide_decode_buckets,
    ));
    let ingress_capacity = super::super::http_ingress_capacity(
        queue_capacity,
        config.limits.max_active,
        config.parallelism,
    )?;
    let shared_host_store = manifests
        .first()
        .and_then(|m| m.offload.as_ref())
        .is_some_and(|b| b.is_data_parallel_shared());
    let dual_ingress = dual_catalog.then(|| {
        Arc::new(DualModeIngress::new_with_shared_host_store(
            router.clone(),
            world_size,
            ingress_capacity,
            shared_host_store,
        ))
    });
    let fleet_pages = config
        .limits
        .pages
        .checked_mul(world_size as u32)
        .ok_or("DP-EP fleet KV page capacity overflow")?;
    let fleet_device_pages = config
        .device_pages
        .unwrap_or(config.limits.pages)
        .checked_mul(world_size as u32)
        .ok_or("DP-EP fleet device KV page capacity overflow")?;
    let capacity = Arc::new(tokio::sync::Semaphore::new(ingress_capacity));
    let mut metrics = super::super::metrics::Metrics::with_request_capacity(
        fleet_pages,
        config.contract.cache.page_tokens,
        config.decode_weight_bytes,
        config.completion_token_capacity,
        config.limits.request_capacity(),
    )
    .with_device_pages(fleet_device_pages);
    metrics.engram = engram_stats;
    metrics.async_transfer_health = async_transfer_health;
    let metrics = Arc::new(metrics);
    metrics.scheduler_trace.configure(&manifests[0].graphs);
    let fleet_metrics = Arc::new(
        DpEpFleetMetrics::new_with_shared_store(metrics.clone(), world_size, shared_host_store)
            .with_router(router.clone()),
    );
    let shared_offload = shared_host_store.then(|| Arc::new(DpEpSharedOffloadInit::new(world_size)));

    let config = Arc::new(config);
    let stop = Arc::new(AtomicBool::new(false));
    let healthy = Arc::new(AtomicBool::new(false));
    let finished = Arc::new((Mutex::new(false), Condvar::new()));
    let finished_ranks = Arc::new(std::sync::atomic::AtomicUsize::new(0));

    // Intentionally per-rank (queue_capacity + max_active); fleet-wide admission is bounded
    // above by `ingress_capacity` (`queue_capacity + max_active * world_size`).
    let channel_cap = queue_capacity.saturating_add(config.limits.max_active);
    let (ready_tx, ready_rx) = mpsc::channel::<(usize, Result<()>)>();
    let input_store = manifests
        .first()
        .and_then(|m| m.offload.as_ref())
        .and_then(|b| b.inputs());
    let mut senders = Vec::with_capacity(world_size);
    let mut rank_inputs = Vec::with_capacity(world_size);
    for manifest in manifests {
        let (tx, rx) = mpsc::sync_channel::<Vec<Incoming>>(channel_cap);
        senders.push(tx);
        rank_inputs.push((manifest, rx, ready_tx.clone()));
    }
    drop(ready_tx);

    let available_host_bytes = available_host_memory_bytes();
    let threads = spawn_rank_threads(rank_inputs, &stop, &coordinator, |rank, (manifest, rx, ready_tx)| {
        let r_config = config.clone();
        let r_frontend = frontend.clone();
        let r_stop = stop.clone();
        let r_health = healthy.clone();
        let r_metrics = metrics.clone();
        let r_fleet = fleet_metrics.clone();
        let r_coord = coordinator.clone();
        let r_dual = dual_ingress.clone();
        let r_input_store = input_store.clone();
        let r_shared_offload = shared_offload.clone();
        let r_finished = finished.clone();
        let r_finished_ranks = finished_ranks.clone();

        thread::Builder::new()
            .name(format!("flare-dpep-r{rank}"))
            .spawn(move || {
                let shutdown = run_dp_ep_rank_thread(
                    rank,
                    manifest,
                    &r_config,
                    available_host_bytes,
                    &r_frontend,
                    r_input_store,
                    r_shared_offload.as_deref(),
                    &r_stop,
                    &r_health,
                    &r_metrics,
                    &r_fleet,
                    &r_coord,
                    r_dual.as_deref(),
                    rx,
                    queue_capacity,
                    policy,
                    ready_tx,
                );
                r_health.store(false, Ordering::Release);
                if r_finished_ranks.fetch_add(1, Ordering::AcqRel) + 1 == world_size {
                    *r_finished.0.lock().unwrap_or_else(|e| e.into_inner()) = true;
                    r_finished.1.notify_all();
                }
                shutdown
            })
    })?;

    let threads = collect_startup_readiness(world_size, ready_rx, &stop, &coordinator, threads)?;
    // `healthy` was published inside the final readiness `startup_barrier_with_release`
    // before any rank entered `run_dp_ep_rank`; do not overwrite a post-ready exit here.
    Ok(ModelRuntime {
        ingress: RuntimeIngress::DpEp {
            senders,
            router,
            coordinator,
            dual_ingress,
        },
        stop,
        healthy,
        config,
        event_capacity,
        input_store,
        admin_tx: disabled_dp_ep_admin_tx(),
        sleep_controller: Arc::new(Mutex::new(None)),
        sleep_state: Arc::new(Mutex::new(crate::execution::SleepStatus::default())),
        sleep_transitioning: Arc::new(AtomicBool::new(false)),
        capacity,
        threads: Mutex::new(threads),
        shutdown: Mutex::new(None),
        finished,
        metrics,
    })
}

fn abort_and_join_startup(
    stop: &AtomicBool,
    coordinator: &DpEpCoordinator,
    threads: Vec<JoinHandle<Shutdown>>,
    error: Error,
) -> crate::server::StartFailure {
    stop.store(true, Ordering::Release);
    coordinator.abort(error.clone());
    let mut all_drained = true;
    let mut first_err = Some(error);
    for handle in threads {
        let s = handle.join().unwrap_or_else(|_| Shutdown {
            drained: false,
            error: Some(Error::execution(
                ExecutionError::Worker,
                "DP-EP rank thread panicked before readiness",
            )),
        });
        all_drained &= s.drained;
        if first_err.is_none() {
            first_err = s.error;
        }
    }
    crate::server::StartFailure {
        message: first_err.unwrap_or_else(|| "DP-EP startup failed".into()),
        drained: all_drained,
    }
}

fn spawn_rank_threads<T, F>(
    items: Vec<T>,
    stop: &AtomicBool,
    coordinator: &DpEpCoordinator,
    mut spawn_one: F,
) -> std::result::Result<Vec<JoinHandle<Shutdown>>, crate::server::StartFailure>
where
    F: FnMut(usize, T) -> std::io::Result<JoinHandle<Shutdown>>,
{
    let mut threads = Vec::with_capacity(items.len());
    for (rank, item) in items.into_iter().enumerate() {
        match spawn_one(rank, item) {
            Ok(handle) => threads.push(handle),
            Err(error) => {
                let err = Error::Execution(ExecutionError::Worker(crate::Failure::caused_by(
                    format!("cannot start DP-EP rank {rank} thread: {error}"),
                    error,
                )));
                return Err(abort_and_join_startup(stop, coordinator, threads, err));
            }
        }
    }
    Ok(threads)
}

/// Minimal startup seam allowing production [`GraphExecutor`] tuning/startup execution and
/// deterministic multi-thread CPU tests of peer-abort abandonment during startup tuning.
pub(super) trait StartupBackend {
    fn referenced_tuning_graphs(&self) -> Vec<usize>;
    fn run_tuning_graph(&mut self, index: usize) -> Result<()>;
    fn finish_startup(&mut self) -> Result<()>;
    fn outstanding(&self) -> usize;
    fn close(&mut self) -> Shutdown;
    fn abandon(&mut self, error: Error) -> Shutdown;
}

impl StartupBackend for GraphExecutor {
    fn referenced_tuning_graphs(&self) -> Vec<usize> {
        self.manifest().referenced_tuning_graphs()
    }

    fn run_tuning_graph(&mut self, index: usize) -> Result<()> {
        GraphExecutor::run_tuning_graph(self, index)
    }

    fn finish_startup(&mut self) -> Result<()> {
        GraphExecutor::finish_startup(self)
    }

    fn outstanding(&self) -> usize {
        GraphExecutor::outstanding(self)
    }

    fn close(&mut self) -> Shutdown {
        GraphExecutor::close(self)
    }

    fn abandon(&mut self, error: Error) -> Shutdown {
        GraphExecutor::abandon(self, error)
    }
}

/// Runs synchronized startup tuning graphs and startup finalization across DP-EP ranks.
/// Once any tuning graph barrier has released, peer or local failure abandons rather than
/// closing so potentially stranded collective GPU work retains its prepared allocations.
fn run_dp_ep_startup_tuning<S: StartupBackend>(
    rank: usize,
    executor: &mut S,
    coordinator: &DpEpCoordinator,
) -> std::result::Result<(), Shutdown> {
    let tuning_order = executor.referenced_tuning_graphs();
    let has_tuning = !tuning_order.is_empty();
    let abandon_on_tuning_abort = |executor: &mut S, err: Error| -> Shutdown {
        // Once the first tuning barrier has released (`startup_generation > 0`), at least
        // one peer may have entered a collective tuning graph, so every rank must abandon.
        let mut s = if (has_tuning && coordinator.startup_generation() > 0)
            || executor.outstanding() > 0
        {
            executor.abandon(err.clone())
        } else {
            executor.close()
        };
        s.error.get_or_insert(err);
        s
    };
    for graph_idx in tuning_order {
        if let Err(err) = coordinator.startup_barrier(rank) {
            return Err(abandon_on_tuning_abort(executor, err));
        }
        if let Err(err) = executor.run_tuning_graph(graph_idx) {
            coordinator.abort(err.clone());
            let mut s = executor.abandon(err.clone());
            s.error.get_or_insert(err);
            return Err(s);
        }
    }
    if let Err(err) = coordinator.startup_barrier(rank) {
        return Err(abandon_on_tuning_abort(executor, err));
    }
    if let Err(err) = executor.finish_startup() {
        coordinator.abort(err.clone());
        let mut s = if executor.outstanding() > 0 {
            executor.abandon(err.clone())
        } else {
            executor.close()
        };
        s.error.get_or_insert(err);
        return Err(s);
    }
    Ok(())
}

fn collect_startup_readiness(
    world_size: usize,
    ready_rx: mpsc::Receiver<(usize, Result<()>)>,
    stop: &AtomicBool,
    coordinator: &DpEpCoordinator,
    threads: Vec<JoinHandle<Shutdown>>,
) -> std::result::Result<Vec<JoinHandle<Shutdown>>, crate::server::StartFailure> {
    for _ in 0..world_size {
        match ready_rx.recv() {
            Ok((_, Ok(()))) => {}
            Ok((_, Err(error))) => {
                return Err(abort_and_join_startup(stop, coordinator, threads, error));
            }
            Err(_) => {
                let error = Error::execution(
                    ExecutionError::Worker,
                    "DP-EP rank exited before readiness",
                );
                return Err(abort_and_join_startup(stop, coordinator, threads, error));
            }
        }
    }
    Ok(threads)
}

/// Runs one DP-EP rank's full startup sequence (`create_backend`, synchronized startup
/// tuning, worker construction, and final readiness barrier) inside `catch_unwind`.
///
/// Any error or panic prior to passing the final readiness barrier aborts `coordinator`,
/// sends `(rank, Err(..))` on `ready_tx` so `collect_startup_readiness` unwinds immediately,
/// and properly abandons or closes `executor` based on whether collective tuning or device
/// work may remain stranded.
fn run_dp_ep_startup_phase<S, W, FCreate, FSetup>(
    rank: usize,
    coordinator: &DpEpCoordinator,
    healthy: &AtomicBool,
    ready_tx: &mpsc::Sender<(usize, Result<()>)>,
    create_backend: FCreate,
    setup_worker: FSetup,
) -> std::result::Result<(S, W), Shutdown>
where
    S: StartupBackend,
    FCreate: FnOnce() -> Result<S>,
    FSetup: FnOnce(&S) -> Result<W>,
{
    let mut executor: Option<S> = None;
    let mut has_tuning = false;
    let mut tuning_finished = false;
    let mut tuning_shutdown: Option<Shutdown> = None;

    let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| -> Result<W> {
        let exec = create_backend()?;
        has_tuning = !exec.referenced_tuning_graphs().is_empty();
        executor = Some(exec);
        if let Err(shutdown) =
            run_dp_ep_startup_tuning(rank, executor.as_mut().unwrap(), coordinator)
        {
            let err = shutdown
                .error
                .clone()
                .unwrap_or_else(|| "DP-EP startup tuning failed".into());
            tuning_shutdown = Some(shutdown);
            return Err(err);
        }
        tuning_finished = true;
        let worker = setup_worker(executor.as_ref().unwrap())?;
        coordinator.startup_barrier_with_release(rank, || {
            healthy.store(true, Ordering::Release);
        })?;
        Ok(worker)
    }));

    match outcome {
        Ok(Ok(worker)) => {
            let _ = ready_tx.send((rank, Ok(())));
            Ok((
                executor.expect("startup backend initialized before readiness"),
                worker,
            ))
        }
        Ok(Err(err)) => {
            coordinator.abort(err.clone());
            let _ = ready_tx.send((rank, Err(err.clone())));
            if let Some(mut shutdown) = tuning_shutdown {
                shutdown.error.get_or_insert(err);
                return Err(shutdown);
            }
            if let Some(mut exec) = executor.take() {
                let mut s = if exec.outstanding() > 0 {
                    exec.abandon(err.clone())
                } else {
                    exec.close()
                };
                s.error.get_or_insert(err);
                return Err(s);
            }
            Err(Shutdown {
                drained: true,
                error: Some(err),
            })
        }
        Err(_) => {
            let err = Error::execution(
                ExecutionError::Worker,
                format!("DP-EP rank {rank} panicked during startup"),
            );
            coordinator.abort(err.clone());
            let _ = ready_tx.send((rank, Err(err.clone())));
            if let Some(mut shutdown) = tuning_shutdown {
                shutdown.error.get_or_insert(err);
                return Err(shutdown);
            }
            if let Some(mut exec) = executor.take() {
                let may_have_stranded_tuning =
                    !tuning_finished && has_tuning && coordinator.startup_generation() > 0;
                let mut s = if may_have_stranded_tuning || exec.outstanding() > 0 {
                    exec.abandon(err.clone())
                } else {
                    exec.close()
                };
                s.error.get_or_insert(err);
                return Err(s);
            }
            Err(Shutdown {
                drained: true,
                error: Some(err),
            })
        }
    }
}

/// Coordinates startup initialization of one shared DP-EP host prefix store
/// once every rank thread has optionally allocated its host-snapshot overflow
/// chunks (`RowAddressResolver`).
struct DpEpSharedOffloadInit {
    resolvers: Mutex<Vec<Option<Arc<dyn crate::offload::RowAddressResolver>>>>,
    stores: Mutex<Vec<Option<flare_selene::offload::SharedDpEpRankStore>>>,
}

impl DpEpSharedOffloadInit {
    fn new(world_size: usize) -> Self {
        Self {
            resolvers: Mutex::new(vec![None; world_size]),
            stores: Mutex::new((0..world_size).map(|_| None).collect()),
        }
    }

    fn set_resolver(&self, rank: usize, resolver: Option<Arc<dyn crate::offload::RowAddressResolver>>) {
        let mut guard = self.resolvers.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(slot) = guard.get_mut(rank) {
            *slot = resolver;
        }
    }

    fn open_from_binding(
        &self,
        binding: crate::offload::Binding,
        metrics: &super::super::metrics::Metrics,
    ) -> Result<()> {
        let gate = binding.copy_gate();
        let Some((prepared, gpu_cubins)) = binding.take() else {
            return Err("shared DP-EP host prefix offload resources already taken".into());
        };
        if let Some(rank_geom) = prepared.geometry.first() {
            metrics.codec_placement(rank_geom.placement);
        }
        if let Some(warning) = prepared.intake_warning() {
            eprintln!("warning: {warning}");
        }
        let resolvers = self
            .resolvers
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        let handles = crate::offload::open_shared_dp_ep(prepared, gpu_cubins, gate, resolvers)?;
        let mut stores = self.stores.lock().unwrap_or_else(|e| e.into_inner());
        if stores.len() != handles.len() {
            return Err("shared DP-EP host store handle count mismatch".into());
        }
        for (slot, handle) in stores.iter_mut().zip(handles) {
            *slot = Some(handle);
        }
        Ok(())
    }

    fn take_rank_store(&self, rank: usize) -> Result<Box<dyn flare_selene::HostStore>> {
        self.stores
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get_mut(rank)
            .and_then(Option::take)
            .map(|handle| Box::new(handle) as Box<dyn flare_selene::HostStore>)
            .ok_or_else(|| format!("shared DP-EP host prefix store handle missing for rank {rank}").into())
    }
}

impl Drop for DpEpSharedOffloadInit {
    fn drop(&mut self) {
        let mut stores = self.stores.lock().unwrap_or_else(|e| e.into_inner());
        for handle in stores.iter_mut().filter_map(Option::take) {
            let mut handle = handle;
            let _ = flare_selene::HostStore::close(&mut handle);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn run_dp_ep_rank_thread(
    rank: usize,
    mut manifest: ExecutionManifest,
    config: &ModelConfig,
    available_host_bytes: Option<u64>,
    frontend: &crate::frontend::Frontend,
    input_store: Option<flare_selene::input::InputStore>,
    shared_offload: Option<&DpEpSharedOffloadInit>,
    stop: &AtomicBool,
    healthy: &AtomicBool,
    metrics: &super::super::metrics::Metrics,
    fleet_metrics: &DpEpFleetMetrics,
    coordinator: &DpEpCoordinator,
    dual_ingress: Option<&DualModeIngress>,
    receiver: mpsc::Receiver<Vec<Incoming>>,
    queue_capacity: usize,
    policy: PolicyConfig,
    ready_tx: mpsc::Sender<(usize, Result<()>)>,
) -> Shutdown {
    let host_plan_slot: std::sync::OnceLock<Option<HostSnapshotPlan>> = std::sync::OnceLock::new();
    let copy_gate = manifest.offload.as_ref().and_then(|b| b.copy_gate());
    let peer_copy_graphs = manifest.peer_copy_graphs.clone();
    let offload_binding = manifest.offload.take();
    let has_offload = offload_binding.is_some();
    let opened_store: Mutex<Option<Box<dyn flare_selene::HostStore>>> = Mutex::new(None);
    let rank_config_slot: std::sync::OnceLock<ModelConfig> = std::sync::OnceLock::new();
    let (mut executor, mut worker) = match run_dp_ep_startup_phase(
        rank,
        coordinator,
        healthy,
        &ready_tx,
        || {
            let host_plan =
                HostSnapshotPlan::plan_required(config, &manifest, available_host_bytes)?;
            // SAFETY: Caller retains every rank's prepared resources until ModelRuntime::close
            // confirms all rank streams have drained; this rank thread exclusively owns `executor`.
            let mut exec = unsafe { GraphExecutor::new_unstarted(manifest) }?;
            if let Some(plan) = host_plan.as_ref() {
                let enabled = exec.enable_host_snapshot_overflow(plan, has_offload)?;
                if !enabled {
                    eprintln!(
                        "warning: DP-EP rank {rank} host-DRAM state-snapshot overflow fell back to GPU VMM snapshots (insufficient pinned host memory)"
                    );
                } else if rank == 0
                    && let Some(warning) = plan.format_budget_clamp_warning(
                        config.parallelism.world_size() as u64,
                        available_host_bytes,
                    )
                {
                    eprintln!("warning: {warning}");
                }
                debug_assert_eq!(enabled, exec.host_snapshot_overflow_info().is_some());
            }
            let _ = host_plan_slot.set(host_plan);
            if let Some(init) = shared_offload {
                init.set_resolver(rank, exec.host_snapshot_row_backing());
            }
            Ok(DpEpRankExecutor::new(
                exec,
                copy_gate.clone(),
                peer_copy_graphs,
            ))
        },
        |executor| {
            let overflow_info = executor.host_snapshot_overflow_info();
            let effective_config = rank_config_slot.get_or_init(|| {
                if let Some((usable_kv_pages, actual_host_rows, _)) = overflow_info {
                    let mut cfg = config.clone();
                    cfg.limits.pages = usable_kv_pages;
                    cfg.limits.snapshots = actual_host_rows;
                    if let Some(device_pages) = cfg.device_pages.as_mut() {
                        *device_pages = (*device_pages).min(usable_kv_pages);
                    }
                    cfg
                } else {
                    config.clone()
                }
            });
            let (scheduler, dual_catalog_state) = configure_dual_rank_scheduler_with_overflow(
                effective_config,
                executor.manifest(),
                policy,
                overflow_info.map(|(_, _, max_batch)| max_batch),
                overflow_info.is_some(),
            )?;
            if let (Some(Some(plan)), Some(_)) = (host_plan_slot.get(), overflow_info)
                && scheduler.snapshot_slot(SnapshotId(0)).0 != plan.execution_rows
            {
                return Err(Error::execution(
                    ExecutionError::State,
                    "host snapshot overflow execution row offset differs from scheduler",
                ));
            }
            let host_store = if let Some(init) = shared_offload {
                // Barrier 1: all ranks have published their optional host-snapshot RowAddressResolver.
                coordinator.startup_barrier_with_release(rank, || {})?;
                if rank == 0 {
                    let binding = offload_binding.ok_or_else(|| {
                        Error::from("shared DP-EP host prefix offload binding missing on rank 0")
                    })?;
                    init.open_from_binding(binding, metrics)?;
                }
                // Barrier 2: rank 0 opened the shared store and populated per-rank handles.
                coordinator.startup_barrier_with_release(rank, || {})?;
                Some(init.take_rank_store(rank)?)
            } else {
                offload_binding
                    .and_then(|binding| {
                        let gate = binding.copy_gate();
                        binding
                            .take()
                            .map(|(prepared, gpu_cubins)| (prepared, gpu_cubins, gate))
                    })
                    .map(|(prepared, gpu_cubins, gate)| {
                        if let Some(rank_geom) = prepared.geometry.first() {
                            metrics.codec_placement(rank_geom.placement);
                        }
                        if rank == 0
                            && let Some(warning) = prepared.intake_warning()
                        {
                            eprintln!("warning: {warning}");
                        }
                        let row_resolver = executor.host_snapshot_row_backing();
                        crate::offload::open_with_row_resolver(
                            prepared,
                            gpu_cubins,
                            gate,
                            row_resolver,
                        )
                    })
                    .transpose()?
            };
            *opened_store.lock().unwrap_or_else(|e| e.into_inner()) = host_store;
            let inputs = crate::model::Inputs::new(effective_config, executor.manifest())?;
            let mut worker = new_dp_ep_worker(
                effective_config,
                frontend,
                stop,
                metrics,
                scheduler,
                receiver,
                queue_capacity,
            );
            worker.inputs = Some(inputs);
            worker.dual_catalog = dual_catalog_state;
            if worker.config.contract.vision.enabled() {
                worker.image_preparation = Some(ImagePreparation::new(input_store));
            }
            worker.check_async_transfers()?;
            fleet_metrics.update_worker(rank, &worker, coordinator.mode() == ExecutionMode::Narrow);
            Ok(worker)
        },
    ) {
        Ok(ready) => ready,
        Err(mut shutdown) => {
            let store = opened_store.lock().unwrap_or_else(|e| e.into_inner()).take();
            super::close_store(store, &mut shutdown);
            return shutdown;
        }
    };
    let host_store = opened_store.lock().unwrap_or_else(|e| e.into_inner()).take();
    if let Some(store) = host_store.as_ref() {
        fleet_metrics.update_store_stats(rank, store.stats());
    }
    worker.attach_store(host_store);

    let run = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        run_dp_ep_rank_with_ingress(
            rank,
            &mut worker,
            &mut executor,
            coordinator,
            fleet_metrics,
            dual_ingress,
        )
    }));
    let error = match run {
        Ok(Ok(())) => None,
        Ok(Err(err)) => {
            coordinator.abort(err.clone());
            Some(err)
        }
        Err(_) => {
            let err = Error::execution(
                ExecutionError::Worker,
                format!("DP-EP rank {rank} worker panicked"),
            );
            coordinator.abort(err.clone());
            Some(err)
        }
    };
    if let Some(dual) = dual_ingress {
        let final_error = error.clone().unwrap_or_else(|| {
            Error::execution(ExecutionError::Closed, "DP-EP model runtime stopped")
        });
        dual.close_and_fail_all(&final_error);
    }
    fleet_metrics.update_offload_urgent(rank, false, executor.copy_gate());
    finalize_dp_ep_rank_shutdown(rank, &mut worker, &mut executor, coordinator, fleet_metrics, error)
}

fn finalize_dp_ep_rank_shutdown<S: StartupBackend>(
    rank: usize,
    worker: &mut Worker<'_>,
    executor: &mut S,
    coordinator: &DpEpCoordinator,
    fleet_metrics: &DpEpFleetMetrics,
    error: Option<Error>,
) -> Shutdown {
    let final_error = error.clone().unwrap_or_else(|| {
        Error::execution(ExecutionError::Closed, "DP-EP model runtime stopped")
    });
    worker.fail_all(&final_error);
    fleet_metrics.clear_pending(rank);
    let mut shutdown = if let Some(aborted) = coordinator.is_aborted() {
        if executor.outstanding() > 0 {
            executor.abandon(aborted)
        } else {
            let mut s = executor.close();
            s.error.get_or_insert(aborted);
            s
        }
    } else {
        executor.close()
    };
    worker.close_store(&mut shutdown);
    if shutdown.drained {
        if worker.scheduler.release_after_shutdown(&shutdown).is_ok() {
            for slot in &mut worker.active {
                *slot = None;
            }
        }
        let in_narrow = coordinator.mode() == ExecutionMode::Narrow;
        let stats = worker.scheduler.stats();
        let active = if in_narrow {
            worker.owned_active_count()
        } else {
            stats.active_requests
        };
        fleet_metrics.publish_shutdown(
            rank,
            stats,
            active,
            worker.config.limits.pages as usize,
            in_narrow,
        );
    }
    if shutdown.error.is_none() {
        shutdown.error = error;
    }
    shutdown
}

/// Applies pre-cycle Narrow cancellations *before* latched host-KV fetch completions so
/// failed-restore requeues (`worker.parked.push_front`) cannot shift `parked` indices or
/// move an active `Inbound` slot out from under `cancels`.
///
/// Returns `(had_cancels, applied_fetches)`.
fn apply_narrow_cycle_cancels_and_fetches(
    rank: usize,
    worker: &mut Worker<'_>,
    dual: &DualModeIngress,
    fleet_metrics: &DpEpFleetMetrics,
    decision: &mut NarrowCycleDecision,
    narrow_want_retry_deferred: &mut bool,
) -> Result<(bool, bool)> {
    let had_cancels = match decision {
        NarrowCycleDecision::TransitionToWide { cancels }
        | NarrowCycleDecision::RetryDeferred { cancels }
        | NarrowCycleDecision::Admit { cancels, .. }
        | NarrowCycleDecision::Step { cancels, .. } => {
            if cancels.any() {
                let taken = std::mem::take(cancels);
                if worker.cancel_narrow_queues(taken)? {
                    *narrow_want_retry_deferred = true;
                }
                fleet_metrics.update_worker(rank, worker, true);
                true
            } else {
                false
            }
        }
        NarrowCycleDecision::Stop | NarrowCycleDecision::RelievePressure { .. } => false,
    };
    let latched_fetches = dual.take_latched_narrow_fetches(rank);
    let applied_fetches = if !latched_fetches.is_empty() {
        let changed = worker.apply_narrow_fetched_completions(&latched_fetches)?;
        if changed {
            *narrow_want_retry_deferred = true;
            fleet_metrics.update_worker(rank, worker, true);
        }
        changed
    } else {
        false
    };
    Ok((had_cancels, applied_fetches))
}

/// Executes one DP-EP rank's serving loop over any [`RankBackend`] (pure Wide mode).
#[allow(dead_code)]
pub(super) fn run_dp_ep_rank<B: RankBackend>(
    rank: usize,
    worker: &mut Worker<'_>,
    backend: &mut B,
    coordinator: &DpEpCoordinator,
    fleet_metrics: &DpEpFleetMetrics,
) -> Result<()> {
    run_dp_ep_rank_with_ingress(rank, worker, backend, coordinator, fleet_metrics, None)
}

/// Services this rank's local host prefix store, refreshes aggregated fleet store metrics,
/// and updates shared `CopyEngineGate` background urgency across ranks.
fn service_dp_ep_store<B: RankBackend>(
    rank: usize,
    worker: &mut Worker<'_>,
    backend: &B,
    coordinator: &DpEpCoordinator,
    fleet_metrics: &DpEpFleetMetrics,
) -> Result<bool> {
    let (progress, stats) = worker.service_store_for_dp_ep()?;
    if let Some(stats) = stats {
        fleet_metrics.update_store_stats(rank, stats);
    }
    fleet_metrics.update_offload_urgent(
        rank,
        worker.wants_offload_background_urgent(),
        backend.copy_gate(),
    );
    if progress {
        coordinator.wake_all();
    }
    Ok(progress)
}

/// Services a shared DP-EP host prefix store during Narrow mode: polls completions
/// (deferring tracked Narrow lockstep `Fetched` events to `dual`'s cycle latch),
/// forwards eviction/reuse notices, and publishes Narrow checkpoints solely from
/// Rank 0 to avoid `W`-way duplicate D2H copies.
fn service_narrow_dp_ep_store<B: RankBackend>(
    rank: usize,
    worker: &mut Worker<'_>,
    backend: &B,
    coordinator: &DpEpCoordinator,
    fleet_metrics: &DpEpFleetMetrics,
    dual: &DualModeIngress,
) -> Result<bool> {
    let (progress, stats) = worker.service_narrow_store_for_dp_ep(rank, dual)?;
    if let Some(stats) = stats {
        fleet_metrics.update_store_stats(rank, stats);
    }
    fleet_metrics.update_offload_urgent(
        rank,
        worker.wants_offload_background_urgent(),
        backend.copy_gate(),
    );
    if progress {
        coordinator.wake_all();
    }
    Ok(progress)
}

/// Executes one DP-EP rank's serving loop over any [`RankBackend`], supporting dual-mode
/// (`Narrow` <-> `Wide`) transitions when `dual_ingress` is present on a dual-catalog core.
pub(super) fn run_dp_ep_rank_with_ingress<B: RankBackend>(
    rank: usize,
    worker: &mut Worker<'_>,
    backend: &mut B,
    coordinator: &DpEpCoordinator,
    fleet_metrics: &DpEpFleetMetrics,
    dual_ingress: Option<&DualModeIngress>,
) -> Result<()> {
    let mut prefill_wait_waves = 0usize;
    let mut decode_wait_waves = 0usize;
    // Advisory local hint OR'd across all ranks inside `agree_narrow_cycle`; never branch on it
    // directly to enter an all-rank admission barrier.
    let mut narrow_want_retry_deferred = true;
    loop {
        if !worker.stop.load(Ordering::Acquire) {
            worker.check_async_transfers()?;
        }
        let mode = coordinator.mode();
        sync_scheduler_mode(worker, mode)?;
        if mode == ExecutionMode::Narrow
            && let Some(dual) = dual_ingress
        {
            // Drain all strictly rank-local `Snapshot` captures before publishing once in slot order
            // so uneven snapshot retention cannot desync phase, active counts, or `worker.parked`.
            if drain_narrow_local_snapshots_and_publish(rank, worker, backend, coordinator, dual)? {
                narrow_want_retry_deferred = true;
                fleet_metrics.update_worker(rank, worker, true);
            }
            if dual.shared_host_store() {
                let _ = service_narrow_dp_ep_store(
                    rank,
                    worker,
                    backend,
                    coordinator,
                    fleet_metrics,
                    dual,
                )?;
            }
            let local_pressure = worker.scheduler.inspect_reservation_pressure()?;
            let pressure = NarrowReservationPressure {
                finish_early_mask: local_pressure.finish_early_mask,
                starved: local_pressure.starved,
            };
            let newest_decode_slot = worker.scheduler.newest_preemptable_decode_slot();
            let queue_fingerprint = worker.narrow_queue_fingerprint()?;
            let cancels = worker.narrow_cancel_masks();
            let active_count = worker.active_count();
            let parked_count = worker.parked.len();
            let pending_count = worker.pending.len();
            let has_deferred = parked_count > 0 || pending_count > 0;
            let retry_deferred = has_deferred && (narrow_want_retry_deferred || active_count == 0);
            let proposed_step = if rank == 0 {
                if !pressure.finish_early_mask.is_empty() || pressure.starved {
                    Some(NarrowStep::Idle)
                } else {
                    Some(plan_narrow_step(
                        worker,
                        backend,
                        coordinator.catalog(),
                        prefill_wait_waves,
                        decode_wait_waves,
                    )?)
                }
            } else {
                None
            };
            let narrow_lanes = coordinator
                .catalog()
                .dp_ep_narrow_max_fleet_concurrency
                .min(worker.config.limits.max_active);
            if rank == 0 && dual.shared_host_store() {
                dual.note_shared_store_nonempty(
                    worker.store.as_ref().is_some_and(|store| store.has_records()),
                );
            }
            let (wake_epoch, mut decision) = coordinator.agree_narrow_cycle(
                rank,
                NarrowRankStatus {
                    active_count,
                    parked_count,
                    pending_count,
                    queue_fingerprint,
                    newest_decode_slot,
                    pressure,
                    cancels,
                    retry_deferred,
                    proposed_step,
                },
                worker.stop,
                |surviving, c_masks, pressure_action, retry, r0_step| {
                    dual.decide_narrow_leader(
                        narrow_lanes,
                        surviving,
                        c_masks,
                        pressure_action,
                        retry,
                        r0_step,
                    )
                },
            )?;
            if matches!(decision, NarrowCycleDecision::Stop) {
                return Ok(());
            }
            let (had_cancels, applied_fetches) = apply_narrow_cycle_cancels_and_fetches(
                rank,
                worker,
                dual,
                fleet_metrics,
                &mut decision,
                &mut narrow_want_retry_deferred,
            )?;
            match decision {
                NarrowCycleDecision::Stop => return Ok(()),
                NarrowCycleDecision::TransitionToWide { .. } => {
                    let partial_fetches = dual.drain_rank_narrow_fetches_for_wide(rank);
                    if !partial_fetches.is_empty() {
                        let _ = worker.apply_narrow_fetched_completions(&partial_fetches)?;
                    }
                    worker.drop_shadow_replica_slots()?;
                    dual.record_wide_owner_prefixes(rank, worker);
                    fleet_metrics.update_worker(rank, worker, true);
                    sync_scheduler_mode(worker, ExecutionMode::Wide)?;
                    // Publish or park any owned request immediately finished or preempted when
                    // leaving coordinated Narrow preemption before entering the Wide idle barrier.
                    let _ = worker.publish()?;
                    prefill_wait_waves = 0;
                    decode_wait_waves = 0;
                    narrow_want_retry_deferred = true;
                    let wide_items = dual.drain_wide_for_rank(rank, coordinator);
                    if !wide_items.is_empty() {
                        worker.enqueue(wide_items);
                    }
                    fleet_metrics.update_worker(rank, worker, false);
                }
                NarrowCycleDecision::RelievePressure { action } => {
                    let (finish_early_mask, preempt_slot) = match action {
                        NarrowPressureAction::FinishEarly(mask) => (mask, None),
                        NarrowPressureAction::PreemptSlot(slot) => {
                            (crate::execution::LaneMask::default(), Some(slot))
                        }
                    };
                    worker
                        .scheduler
                        .apply_coordinated_pressure(finish_early_mask, preempt_slot)?;
                    let progressed = drain_narrow_local_snapshots_and_publish(
                        rank,
                        worker,
                        backend,
                        coordinator,
                        dual,
                    )?;
                    if progressed || worker.active_count() < active_count {
                        narrow_want_retry_deferred = true;
                    }
                    fleet_metrics.update_worker(rank, worker, true);
                }
                NarrowCycleDecision::RetryDeferred { .. } => {
                    // Bounded pass-once FIFO retry executed unanimously by every rank so local
                    // snapshot drain or publication differences cannot split barrier participation.
                    let hit_capacity = worker.retry_narrow_deferred_once(
                        rank,
                        coordinator,
                        fleet_metrics,
                        dual,
                    )?;
                    narrow_want_retry_deferred = !hit_capacity;
                    fleet_metrics.update_worker(rank, worker, true);
                }
                NarrowCycleDecision::Admit { count, .. } => {
                    let batch = dual.take_narrow_batch(rank, count);
                    let mut defer_tail =
                        !worker.parked.is_empty() || !worker.pending.is_empty();
                    for incoming in batch {
                        if defer_tail {
                            worker.pending.push_back(incoming);
                            continue;
                        }
                        match worker.admit_narrow_item(rank, incoming, None, coordinator, Some(dual))? {
                            NarrowAdmitOutcome::Admitted { owned_cache_delta } => {
                                fleet_metrics.record_owned_cache(owned_cache_delta);
                            }
                            NarrowAdmitOutcome::Rejected => {}
                            NarrowAdmitOutcome::CapacityDeferred => {
                                if worker.active_count() == 0
                                    && let Some(inc) = worker.pending.pop_front()
                                {
                                    inc.reject_admission(Error::admission(
                                        crate::AdmissionError::Capacity,
                                        "request exceeds per-rank KV cache capacity when fleet is idle",
                                    ));
                                } else {
                                    // `admit_narrow_item` pushed the deferred request to the front
                                    // of `pending` (empty before this call); append any remaining
                                    // batch items behind it to preserve FIFO order.
                                    defer_tail = true;
                                    narrow_want_retry_deferred = false;
                                }
                            }
                        }
                    }
                    fleet_metrics.update_worker(rank, worker, true);
                }
                NarrowCycleDecision::Step { step, .. } => {
                    if had_cancels {
                        continue;
                    }
                    match step {
                        NarrowStep::Idle => {
                            if applied_fetches {
                                continue;
                            }
                            let completely_idle = worker.active_count() == 0
                                && worker.parked.is_empty()
                                && worker.pending.is_empty();
                            if dual.shared_host_store() {
                                if completely_idle {
                                    worker.scheduler.assert_idle()?;
                                }
                                if service_narrow_dp_ep_store(
                                    rank,
                                    worker,
                                    backend,
                                    coordinator,
                                    fleet_metrics,
                                    dual,
                                )? {
                                    continue;
                                }
                            } else if completely_idle {
                                worker.scheduler.assert_idle()?;
                                let _ = service_dp_ep_store(
                                    rank,
                                    worker,
                                    backend,
                                    coordinator,
                                    fleet_metrics,
                                )?;
                            }
                            let wait = if worker.has_store_in_flight() {
                                Duration::from_micros(250)
                            } else {
                                Duration::from_millis(2)
                            };
                            coordinator.wait_idle(wake_epoch, worker.stop, wait)?;
                        }
                        other => {
                            let summary = worker.scheduler.dp_ep_ready_summary();
                            let offered_prefill = summary.ready_prefill_lanes > 0;
                            let offered_decode = summary.ready_decode_lanes > 0;
                            let (did_prefill, did_decode) = execute_narrow_step(
                                rank,
                                worker,
                                backend,
                                coordinator,
                                other,
                            )?;
                            if offered_prefill && !did_prefill {
                                prefill_wait_waves = prefill_wait_waves.saturating_add(1);
                            } else {
                                prefill_wait_waves = 0;
                            }
                            if offered_decode && !did_decode {
                                decode_wait_waves = decode_wait_waves.saturating_add(1);
                            } else {
                                decode_wait_waves = 0;
                            }
                            let progressed = drain_narrow_local_snapshots_and_publish(
                                rank,
                                worker,
                                backend,
                                coordinator,
                                dual,
                            )?;
                            if dual.shared_host_store() {
                                let _ = service_narrow_dp_ep_store(
                                    rank,
                                    worker,
                                    backend,
                                    coordinator,
                                    fleet_metrics,
                                    dual,
                                )?;
                            } else {
                                worker.drain_narrow_store_notices();
                            }
                            if progressed || worker.active_count() < active_count {
                                narrow_want_retry_deferred = true;
                            }
                            fleet_metrics.update_worker(rank, worker, true);
                        }
                    }
                }
            }
            continue;
        }

        let mut progress = service_dp_ep_store(rank, worker, backend, coordinator, fleet_metrics)?;
        if let Some(dual) = dual_ingress {
            let wide_items = dual.drain_wide_for_rank(rank, coordinator);
            if !wide_items.is_empty() {
                worker.enqueue(wide_items);
            }
        }
        match worker.admit()? {
            std::ops::ControlFlow::Continue(admitted) => progress |= admitted,
            std::ops::ControlFlow::Break(()) => {
                worker.stop.store(true, Ordering::Release);
                coordinator.wake_all();
            }
        }
        // Flush slots retired during admission (such as local cancellation into `Finishing`)
        // and immediately re-admit queued work before proposing a wave or entering `wait_idle`.
        if progress && worker.publish()? {
            match worker.admit()? {
                std::ops::ControlFlow::Continue(admitted) => progress |= admitted,
                std::ops::ControlFlow::Break(()) => {
                    worker.stop.store(true, Ordering::Release);
                    coordinator.wake_all();
                }
            }
        }
        // Drain rank-local work (`Snapshot`, `Init`, `Restore`, `Vision`, `Resume`) without
        // blocking peer ranks. Yield after one local step whenever a peer is already waiting
        // at the collective wave barrier so local bursts cannot starve collective waves.
        let mut local_steps = 0usize;
        while let Some(local_plan) = worker.scheduler.plan_rank_local() {
            let graph = crate::model::catalog::select_shape_with_drafts(
                worker.config,
                backend.manifest(),
                local_plan.kind,
                local_plan.batch_capacity,
                local_plan.token_capacity,
                local_plan.prefill_capacity(),
                local_plan.packed_token_capacity,
                local_plan.draft_tokens,
                crate::execution::SamplingMode::General,
            )?;
            execute_active_single_phase(worker, backend, coordinator, graph, &local_plan)?;
            let _ = worker.publish()?;
            fleet_metrics.update_worker(rank, worker, false);
            local_steps += 1;
            if coordinator.any_waiting_at_wave() && local_steps >= 1 {
                break;
            }
            if worker.stop.load(Ordering::Acquire) {
                break;
            }
            match worker.admit()? {
                std::ops::ControlFlow::Continue(admitted) => progress |= admitted,
                std::ops::ControlFlow::Break(()) => {
                    worker.stop.store(true, Ordering::Release);
                    coordinator.wake_all();
                    break;
                }
            }
        }
        if local_steps > 0 {
            progress |= service_dp_ep_store(rank, worker, backend, coordinator, fleet_metrics)?;
        }

        let summary = worker.scheduler.dp_ep_ready_summary();
        if summary.ready_scored_prefill_lanes > 0 {
            return Err(Error::admission(
                crate::AdmissionError::Feature,
                "prompt logprobs are not supported with data-parallel expert-parallel serving",
            ));
        }
        let (proposal, cached_prefill_plan) = build_rank_proposal(
            worker,
            coordinator.catalog(),
            summary,
            prefill_wait_waves,
            decode_wait_waves,
        );
        let offered_prefill = proposal.prefill.is_some();
        let offered_decode = proposal.decode.is_some();
        if local_steps > 0 && (offered_prefill || offered_decode) {
            coordinator.wake_all();
        }
        let rank_idle = worker.active_count() == 0
            && worker.parked.is_empty()
            && worker.pending.is_empty()
            && !worker.has_store_in_flight()
            && worker.scheduler.plan_rank_local().is_none();
        let narrow_lanes = coordinator
            .catalog()
            .dp_ep_narrow_max_fleet_concurrency
            .min(worker.config.limits.max_active);

        let (wake_epoch, decision) = coordinator.agree_wave_with_reentry(
            rank,
            proposal,
            rank_idle,
            worker.stop,
            || dual_ingress.is_some_and(|dual| dual.can_reenter_narrow(narrow_lanes)),
        )?;
        let (did_prefill, did_decode) = match decision {
            DpEpRankWave::Stop => return Ok(()),
            DpEpRankWave::ReturnToNarrow => {
                sync_scheduler_mode(worker, ExecutionMode::Narrow)?;
                prefill_wait_waves = 0;
                decode_wait_waves = 0;
                narrow_want_retry_deferred = true;
                continue;
            }
            DpEpRankWave::Idle => {
                worker.scheduler.assert_idle()?;
                if worker.scheduler.plan_rank_local().is_none() {
                    let wait = if worker.has_store_in_flight() {
                        Duration::from_micros(250)
                    } else {
                        Duration::from_millis(2)
                    };
                    coordinator.wait_idle(wake_epoch, worker.stop, wait)?;
                }
                (false, false)
            }
            DpEpRankWave::Hetero { action, .. } => {
                execute_hetero_action(worker, backend, coordinator, action, cached_prefill_plan)?
            }
            DpEpRankWave::Homogeneous { graph_index } => execute_homogeneous_wave(
                worker,
                backend,
                coordinator,
                graph_index,
                cached_prefill_plan,
            )?,
        };

        if offered_prefill && !did_prefill {
            prefill_wait_waves = prefill_wait_waves.saturating_add(1);
        } else {
            prefill_wait_waves = 0;
        }
        if offered_decode && !did_decode {
            decode_wait_waves = decode_wait_waves.saturating_add(1);
        } else {
            decode_wait_waves = 0;
        }

        let published = worker.publish()?;
        let store_progressed =
            service_dp_ep_store(rank, worker, backend, coordinator, fleet_metrics)?;
        if progress || did_prefill || did_decode || published || store_progressed {
            fleet_metrics.update_worker(rank, worker, false);
        }
    }
}

fn plan_narrow_step<B: RankBackend>(
    worker: &Worker<'_>,
    backend: &B,
    catalog: &DpEpCatalog,
    prefill_wait_waves: usize,
    decode_wait_waves: usize,
) -> Result<NarrowStep> {
    // 1. Shared state maintenance (`Snapshot`, `Init`, `Restore`), excluding `Resume`.
    if let Some(plan) = worker.scheduler.plan_rank_local_maintenance() {
        let graph_index = crate::model::catalog::select_shape_with_drafts(
            worker.config,
            backend.manifest(),
            plan.kind,
            plan.batch_capacity,
            plan.token_capacity,
            plan.prefill_capacity(),
            plan.packed_token_capacity,
            plan.draft_tokens,
            crate::execution::SamplingMode::General,
        )?;
        return Ok(NarrowStep::Maintenance {
            graph_index,
            plan: worker.scheduler.export_locked_plan(&plan),
        });
    }

    let summary = worker.scheduler.dp_ep_ready_summary();
    if summary.ready_scored_prefill_lanes > 0 {
        return Err(Error::admission(
            crate::AdmissionError::Feature,
            "prompt logprobs are not supported with data-parallel expert-parallel serving",
        ));
    }
    // 2. Exact-prompt cache hit resume runs lockstep `narrow-resume*` across all `W` ranks
    //    (never wide `resume*` on rank 0 alone).
    if summary.ready_resume_lanes > 0 {
        let graph_index = catalog
            .narrow_resume_for(summary.ready_resume_lanes)
            .ok_or("dual-catalog DP-EP deployment lacks covering narrow-resume graph")?;
        let info = catalog.graph(graph_index);
        debug_assert!(info.is_narrow);
        let plan = worker
            .scheduler
            .plan_resume_shape(info.batch_capacity)
            .ok_or("dual-catalog narrow resume shape missing from scheduler catalog")?;
        return Ok(NarrowStep::Resume {
            graph_index,
            plan: worker.scheduler.export_locked_plan(&plan),
        });
    }

    // 3. Narrow compute: strictly `narrow-*` prefill vs. `narrow-*` speculative/decode.
    let prefill = if summary.ready_prefill_lanes > 0 {
        select_best_prefill_proposal_family(worker, catalog, summary, true)
    } else {
        None
    };
    let decode = if summary.ready_decode_lanes > 0 {
        best_decode_graph_family(worker, catalog, summary, true)
    } else {
        None
    };
    let choose_prefill = match (&prefill, decode) {
        (Some(_), None) => true,
        (None, Some(_)) => false,
        (None, None) => return Ok(NarrowStep::Idle),
        (Some(_), Some(_)) => {
            decode_wait_waves < 2
                || (prefill_wait_waves >= 3 && prefill_wait_waves - 3 > decode_wait_waves - 2)
        }
    };
    if choose_prefill {
        let (pf, plan) = prefill.unwrap();
        let info = catalog.graph(pf.graph_index);
        debug_assert!(info.is_narrow);
        Ok(NarrowStep::Compute {
            graph_index: pf.graph_index,
            packed_prefill: pf.packed,
            plan: worker.scheduler.export_locked_plan(&plan),
        })
    } else {
        let graph_index = decode.unwrap();
        let info = catalog.graph(graph_index);
        debug_assert!(info.is_narrow);
        let plan = if info.kind == GraphKind::Speculative {
            worker.scheduler.plan_speculative_shape(
                info.batch_capacity,
                info.token_capacity,
                info.draft_tokens,
                info.packed_token_capacity,
            )
        } else if info.kind == GraphKind::Decode {
            worker.scheduler.plan_decode_shape(info.batch_capacity)
        } else {
            None
        }
        .ok_or("dual-catalog narrow decode shape failed to plan on rank 0")?;
        Ok(NarrowStep::Compute {
            graph_index,
            packed_prefill: false,
            plan: worker.scheduler.export_locked_plan(&plan),
        })
    }
}

fn execute_narrow_step<B: RankBackend>(
    rank: usize,
    worker: &mut Worker<'_>,
    backend: &mut B,
    coordinator: &DpEpCoordinator,
    step: NarrowStep,
) -> Result<(bool, bool)> {
    let catalog = coordinator.catalog();
    let record_step_metrics = rank == 0;
    let (graph_index, plan, outcome) = match step {
        NarrowStep::Idle => return Ok((false, false)),
        NarrowStep::Maintenance { graph_index, plan } => (graph_index, plan, (false, false)),
        NarrowStep::Resume { graph_index, plan } => {
            debug_assert!(catalog.graph(graph_index).is_narrow);
            (graph_index, plan, (false, false))
        }
        NarrowStep::Compute {
            graph_index,
            packed_prefill: _,
            plan,
        } => {
            let info = catalog.graph(graph_index);
            debug_assert!(info.is_narrow);
            let is_prefill = info.kind.is_prefill();
            (graph_index, plan, (is_prefill, !is_prefill))
        }
    };
    let materialized = match worker.scheduler.materialize_locked_plan(&plan) {
        Ok(materialized) => materialized,
        Err(err) => {
            return Err(coordinator
                .agree_narrow_prepare(rank, Err(err.clone()))
                .err()
                .unwrap_or(err));
        }
    };
    execute_active_single_phase_inner(
        worker,
        backend,
        coordinator,
        graph_index,
        &materialized,
        record_step_metrics,
        Some(rank),
    )?;
    Ok(outcome)
}

fn best_decode_graph_family(
    worker: &Worker<'_>,
    catalog: &DpEpCatalog,
    summary: crate::scheduler::DpEpReadySummary,
    narrow: bool,
) -> Option<usize> {
    if !worker.config.speculative_widths.is_empty() {
        let want_width = summary.max_decode_width.max(1);
        let want_tokens = summary
            .ready_decode_tokens
            .max(summary.ready_decode_lanes);
        best_speculative_graph_family(
            catalog,
            summary.ready_decode_lanes,
            want_width,
            want_tokens,
            narrow,
            worker.config.speculative_fixed_width,
        )
    } else {
        catalog
            .graphs
            .iter()
            .filter(|g| {
                g.is_narrow == narrow
                    && g.kind == GraphKind::Decode
                    && g.batch_capacity >= summary.ready_decode_lanes
            })
            .min_by_key(|g| (g.batch_capacity, g.index))
            .or_else(|| {
                catalog
                    .graphs
                    .iter()
                    .filter(|g| g.is_narrow == narrow && g.kind == GraphKind::Decode)
                    .max_by_key(|g| g.batch_capacity)
            })
            .map(|g| g.index)
    }
}

fn build_rank_proposal(
    worker: &Worker<'_>,
    catalog: &DpEpCatalog,
    summary: crate::scheduler::DpEpReadySummary,
    prefill_wait_waves: usize,
    decode_wait_waves: usize,
) -> (DpEpRankProposal, Option<(usize, ScheduledPlan)>) {
    let mut proposal = DpEpRankProposal {
        prefill_wait_waves,
        decode_wait_waves,
        ..Default::default()
    };

    if summary.ready_decode_lanes > 0 {
        if !worker.config.speculative_widths.is_empty() {
            let want_width = summary.max_decode_width.max(1);
            let fixed_width = worker.config.speculative_fixed_width;
            let want_tokens = summary
                .ready_decode_tokens
                .max(summary.ready_decode_lanes);
            if let Some(graph_index) = best_speculative_graph(
                catalog,
                summary.ready_decode_lanes,
                want_width,
                want_tokens,
                fixed_width,
            ) {
                proposal.decode = Some(DecodeProposal {
                    graph_index,
                    lanes: summary.ready_decode_lanes,
                });
            }
            if let Some(w1) = catalog.smallest_width_one_for(summary.ready_decode_lanes)
                && speculative_graph_allowed_for_fixed(catalog, catalog.speculative_indices.as_slice(), catalog.graph(w1), fixed_width)
            {
                proposal.width_one_decode = Some(DecodeProposal {
                    graph_index: w1,
                    lanes: summary.ready_decode_lanes,
                });
            }
        } else if let Some(graph_index) = catalog
            .decode_indices
            .iter()
            .map(|&idx| &catalog.graphs[idx])
            .filter(|g| g.batch_capacity >= summary.ready_decode_lanes)
            .min_by_key(|g| (g.batch_capacity, g.index))
            .or_else(|| {
                catalog
                    .decode_indices
                    .iter()
                    .map(|&idx| &catalog.graphs[idx])
                    .max_by_key(|g| g.batch_capacity)
            })
            .map(|g| g.index)
        {
            proposal.decode = Some(DecodeProposal {
                graph_index,
                lanes: summary.ready_decode_lanes,
            });
        }
    }

    let mut cached_prefill_plan = None;
    if summary.ready_prefill_lanes > 0
        && let Some((prefill, plan)) = select_best_prefill_proposal(worker, catalog, summary)
    {
        cached_prefill_plan = Some((prefill.graph_index, plan));
        proposal.prefill = Some(prefill);
    }

    (proposal, cached_prefill_plan)
}

/// Mirrors `RequestScheduler::speculative_graphs`: when `fixed_width` is pinned and a
/// batch capacity within `family_indices` includes that width, suppress alternate widths
/// for that batch.
fn speculative_graph_allowed_for_fixed(
    catalog: &DpEpCatalog,
    family_indices: &[usize],
    graph: &DpEpGraphInfo,
    fixed_width: Option<usize>,
) -> bool {
    match fixed_width {
        Some(fixed) => {
            graph.token_capacity == fixed
                || !family_indices.iter().any(|&idx| {
                    let other = &catalog.graphs[idx];
                    other.kind == GraphKind::Speculative
                        && other.batch_capacity == graph.batch_capacity
                        && other.token_capacity == fixed
                })
        }
        None => true,
    }
}

fn best_speculative_graph(
    catalog: &DpEpCatalog,
    lanes: usize,
    want_width: usize,
    want_tokens: usize,
    fixed_width: Option<usize>,
) -> Option<usize> {
    best_speculative_graph_family(catalog, lanes, want_width, want_tokens, false, fixed_width)
}

fn best_speculative_graph_family(
    catalog: &DpEpCatalog,
    lanes: usize,
    want_width: usize,
    want_tokens: usize,
    narrow: bool,
    fixed_width: Option<usize>,
) -> Option<usize> {
    if fixed_width.is_none() && want_width <= 1 {
        let w1 = if narrow {
            catalog.narrow_speculative_width_one_for(lanes)
        } else {
            catalog.smallest_width_one_for(lanes)
        };
        if w1.is_some() {
            return w1;
        }
    }
    let want_packed = want_tokens.max(lanes);
    let effective_packed = |g: &DpEpGraphInfo| {
        if g.packed_token_capacity > 0 {
            g.packed_token_capacity
        } else {
            g.batch_capacity.saturating_mul(g.token_capacity)
        }
    };
    let family_indices = if narrow {
        catalog.narrow_indices.as_slice()
    } else {
        catalog.speculative_indices.as_slice()
    };
    let family_specs = || {
        family_indices
            .iter()
            .map(|&idx| &catalog.graphs[idx])
            .filter(|g| {
                g.kind == GraphKind::Speculative
                    && speculative_graph_allowed_for_fixed(catalog, family_indices, g, fixed_width)
            })
    };
    family_specs()
        .filter(|g| {
            g.token_capacity >= want_width
                && g.batch_capacity >= lanes
                && effective_packed(g) >= want_packed
        })
        .min_by_key(|g| (g.batch_capacity, g.token_capacity, effective_packed(g), g.index))
        .or_else(|| {
            family_specs()
                .filter(|g| g.token_capacity >= want_width && g.batch_capacity >= lanes)
                .max_by_key(|g| {
                    (
                        effective_packed(g),
                        std::cmp::Reverse(g.batch_capacity),
                        std::cmp::Reverse(g.token_capacity),
                        std::cmp::Reverse(g.index),
                    )
                })
        })
        .or_else(|| {
            family_specs()
                .filter(|g| g.batch_capacity >= lanes)
                .max_by_key(|g| {
                    (
                        g.token_capacity,
                        effective_packed(g),
                        std::cmp::Reverse(g.batch_capacity),
                        std::cmp::Reverse(g.index),
                    )
                })
        })
        .or_else(|| {
            family_specs().max_by_key(|g| {
                (
                    g.batch_capacity,
                    g.token_capacity,
                    effective_packed(g),
                    std::cmp::Reverse(g.index),
                )
            })
        })
        .map(|g| g.index)
}

fn select_best_prefill_proposal(
    worker: &Worker<'_>,
    catalog: &DpEpCatalog,
    summary: crate::scheduler::DpEpReadySummary,
) -> Option<(PrefillProposal, ScheduledPlan)> {
    select_best_prefill_proposal_family(worker, catalog, summary, false)
}

fn select_best_prefill_proposal_family(
    worker: &Worker<'_>,
    catalog: &DpEpCatalog,
    summary: crate::scheduler::DpEpReadySummary,
    narrow: bool,
) -> Option<(PrefillProposal, ScheduledPlan)> {
    // 1. Prefer multi-lane packed prefill when >= 2 non-scored prefill lanes fit a
    //    declared packed prefill graph. Mirror single-lane kind preference so pure
    //    `EncoderOnly` queues try paired `GraphKind::Prefill` first and return in one pass
    //    rather than letting its `TerminalPrefill` twin tie-win and double-planning.
    if summary.ready_prefill_lanes >= 2 {
        let pure_encoder_queue =
            summary.ready_encoder_prefill_lanes > 0 && summary.ready_terminal_prefill_lanes == 0;
        let packed_kinds: &[GraphKind] = if pure_encoder_queue {
            &[GraphKind::Prefill, GraphKind::TerminalPrefill]
        } else {
            &[GraphKind::TerminalPrefill, GraphKind::Prefill]
        };
        let mut best_packed: Option<(PrefillProposal, ScheduledPlan)> = None;
        for &kind in packed_kinds {
            let indices = catalog.packed_prefill_indices_for_family(kind, narrow);
            if indices.is_empty() {
                continue;
            }
            let has_standalone_packed_prefill =
                catalog.has_standalone_packed_prefill_for_family(narrow);
            let (ready_lanes, ready_tokens) =
                if kind == GraphKind::TerminalPrefill || has_standalone_packed_prefill {
                    (
                        summary.ready_terminal_prefill_lanes + summary.ready_encoder_prefill_lanes,
                        summary.ready_terminal_prefill_tokens
                            + summary.ready_encoder_prefill_tokens,
                    )
                } else {
                    (
                        summary.ready_encoder_prefill_lanes,
                        summary.ready_encoder_prefill_tokens,
                    )
                };
            if ready_lanes < 2 {
                continue;
            }
            let candidates = || indices.iter().map(|&idx| &catalog.graphs[idx]);
            let chosen = candidates()
                .filter(|g| {
                    g.batch_capacity >= ready_lanes && g.packed_token_capacity >= ready_tokens
                })
                .min_by_key(|g| (g.packed_token_capacity, g.batch_capacity, g.index))
                .or_else(|| {
                    candidates()
                        .filter(|g| {
                            g.packed_token_capacity
                                >= ready_tokens.min(worker.config.limits.prefill_chunk_size)
                        })
                        .max_by_key(|g| (g.batch_capacity, g.packed_token_capacity))
                })
                .or_else(|| candidates().max_by_key(|g| (g.packed_token_capacity, g.batch_capacity)));
            if let Some(info) = chosen
                && let Some(plan) = worker.scheduler.plan_packed_prefill(
                    info.kind,
                    info.batch_capacity,
                    info.token_capacity,
                    info.packed_token_capacity,
                )
                && plan.lanes.len() >= 2
            {
                let work_tokens: usize = plan.lanes.iter().map(|l| l.tokens).sum();
                let cand = PrefillProposal {
                    graph_index: info.index,
                    lanes: plan.lanes.len(),
                    work_tokens,
                    packed: true,
                };
                if pure_encoder_queue
                    && kind == GraphKind::Prefill
                    && !has_standalone_packed_prefill
                {
                    return Some((cand, plan));
                }
                if best_packed
                    .as_ref()
                    .is_none_or(|(b, _)| (cand.work_tokens, cand.lanes) > (b.work_tokens, b.lanes))
                {
                    best_packed = Some((cand, plan));
                }
            }
        }
        if best_packed.is_some() {
            return best_packed;
        }
    }

    // 2. Single-lane prefill: check merged `FullMainOnly` buckets (`TerminalPrefill` plus
    //    smaller standalone `FullMainOnly` `Prefill` buckets sorted by `(token_capacity, index)`)
    //    and `Prefill` buckets so short prompts on partial-`TerminalPrefill` cores pick the
    //    tightest standalone `FullMainOnly` bucket instead of launching an oversized
    //    `TerminalPrefill` bucket. ScoredPrefill is rejected at DP-EP admission because
    //    zero-live idle peers do not stage prompt_target_tokens.
    let single_prefill_slice = catalog.single_prefill_indices_for_family(narrow);
    let single_full_main_slice = catalog.single_full_main_prefill_indices_for_family(narrow);
    let single_passes: [(&[usize], usize); 2] =
        if summary.ready_encoder_prefill_lanes > 0 && summary.ready_terminal_prefill_lanes == 0 {
            [
                (
                    single_prefill_slice,
                    if summary.max_encoder_prefill_tokens > 0 {
                        summary.max_encoder_prefill_tokens
                    } else {
                        summary.max_single_prefill_tokens
                    },
                ),
                (
                    single_full_main_slice,
                    if summary.max_terminal_prefill_tokens > 0 {
                        summary.max_terminal_prefill_tokens
                    } else {
                        summary.max_single_prefill_tokens
                    },
                ),
            ]
        } else {
            [
                (
                    single_full_main_slice,
                    if summary.max_terminal_prefill_tokens > 0 {
                        summary.max_terminal_prefill_tokens
                    } else {
                        summary.max_single_prefill_tokens
                    },
                ),
                (
                    single_prefill_slice,
                    if summary.max_encoder_prefill_tokens > 0 {
                        summary.max_encoder_prefill_tokens
                    } else {
                        summary.max_single_prefill_tokens
                    },
                ),
            ]
        };

    for (indices, target_tokens) in single_passes {
        if indices.is_empty() {
            continue;
        }
        // Probe the first sorted bucket covering this pass's `target_tokens` (or the first largest
        // bucket when `target_tokens` exceeds the catalog max) so mixed EncoderOnly + TerminalPrefill
        // lanes do not fall through every bucket planning and discarding checkpoints on the barrier path.
        let raw_pos =
            indices.partition_point(|&idx| catalog.graphs[idx].token_capacity < target_tokens);
        let probe_pos = if raw_pos < indices.len() {
            raw_pos
        } else {
            let max_cap = catalog.graphs[*indices.last().unwrap()].token_capacity;
            indices.partition_point(|&idx| catalog.graphs[idx].token_capacity < max_cap)
        };
        let probe_info = &catalog.graphs[indices[probe_pos]];
        let mut best: Option<(usize, usize, usize, ScheduledPlan)> = None;
        if let Some(plan) = worker
            .scheduler
            .plan_single_prefill(probe_info.kind, probe_info.token_capacity)
        {
            let work = plan.lanes[0].tokens;
            if work >= target_tokens.min(probe_info.token_capacity) {
                return Some((
                    PrefillProposal {
                        graph_index: probe_info.index,
                        lanes: 1,
                        work_tokens: work,
                        packed: false,
                    },
                    plan,
                ));
            }
            best = Some((probe_pos, probe_info.index, work, plan));
        }
        for (pos, &idx) in indices.iter().enumerate() {
            if pos == probe_pos {
                continue;
            }
            let info = &catalog.graphs[idx];
            if let Some(plan) = worker
                .scheduler
                .plan_single_prefill(info.kind, info.token_capacity)
            {
                let work = plan.lanes[0].tokens;
                if best.as_ref().is_none_or(|&(best_pos, _, best_work, _)| {
                    work > best_work || (work == best_work && pos < best_pos)
                }) {
                    best = Some((pos, info.index, work, plan));
                }
                if work >= target_tokens {
                    break;
                }
            }
        }
        if let Some((_, graph_index, work_tokens, plan)) = best {
            return Some((
                PrefillProposal {
                    graph_index,
                    lanes: 1,
                    work_tokens,
                    packed: false,
                },
                plan,
            ));
        }
    }
    None
}

fn execute_hetero_action<B: RankBackend>(
    worker: &mut Worker<'_>,
    backend: &mut B,
    coordinator: &DpEpCoordinator,
    action: DpEpRankAction,
    cached_prefill_plan: Option<(usize, ScheduledPlan)>,
) -> Result<(bool, bool)> {
    let catalog = coordinator.catalog();
    match action {
        DpEpRankAction::Prefill {
            graph_index,
            packed,
        } => {
            let plan = match cached_prefill_plan {
                Some((cached_idx, plan)) if cached_idx == graph_index => Some(plan),
                _ => {
                    let info = catalog.graph(graph_index);
                    if packed {
                        worker.scheduler.plan_packed_prefill(
                            info.kind,
                            info.batch_capacity,
                            info.token_capacity,
                            info.packed_token_capacity,
                        )
                    } else {
                        worker
                            .scheduler
                            .plan_single_prefill(info.kind, info.token_capacity)
                    }
                }
            };
            if let Some(plan) = plan {
                execute_active_single_phase(worker, backend, coordinator, graph_index, &plan)?;
                Ok((true, false))
            } else {
                execute_zero_live(worker, backend, coordinator, graph_index)?;
                Ok((false, false))
            }
        }
        DpEpRankAction::SpecWidthOne { graph_index } => {
            let info = catalog.graph(graph_index);
            if let Some(plan) = worker.scheduler.plan_speculative_shape(
                info.batch_capacity,
                1,
                info.draft_tokens,
                info.packed_token_capacity,
            ) {
                execute_active_single_phase(worker, backend, coordinator, graph_index, &plan)?;
                Ok((false, true))
            } else {
                execute_zero_live(worker, backend, coordinator, graph_index)?;
                Ok((false, false))
            }
        }
        DpEpRankAction::ZeroLive { graph_index } => {
            execute_zero_live(worker, backend, coordinator, graph_index)?;
            Ok((false, false))
        }
    }
}

fn execute_homogeneous_wave<B: RankBackend>(
    worker: &mut Worker<'_>,
    backend: &mut B,
    coordinator: &DpEpCoordinator,
    graph_index: usize,
    cached_prefill_plan: Option<(usize, ScheduledPlan)>,
) -> Result<(bool, bool)> {
    let info = coordinator.catalog().graph(graph_index);
    let plan = match cached_prefill_plan {
        Some((cached_idx, plan)) if cached_idx == graph_index => Some(plan),
        _ if info.packed_prefill => worker.scheduler.plan_packed_prefill(
            info.kind,
            info.batch_capacity,
            info.token_capacity,
            info.packed_token_capacity,
        ),
        _ if info.kind.is_prefill() => worker
            .scheduler
            .plan_single_prefill(info.kind, info.token_capacity),
        _ if info.kind == GraphKind::Speculative => worker.scheduler.plan_speculative_shape(
            info.batch_capacity,
            info.token_capacity,
            info.draft_tokens,
            info.packed_token_capacity,
        ),
        _ if info.kind == GraphKind::Decode => {
            worker.scheduler.plan_decode_shape(info.batch_capacity)
        }
        _ => None,
    };
    if let Some(plan) = plan {
        let is_prefill = info.kind.is_prefill();
        execute_active_single_phase(worker, backend, coordinator, graph_index, &plan)?;
        Ok((is_prefill, !is_prefill))
    } else {
        execute_zero_live(worker, backend, coordinator, graph_index)?;
        Ok((false, false))
    }
}

fn execute_active_single_phase<B: RankBackend>(
    worker: &mut Worker<'_>,
    backend: &mut B,
    coordinator: &DpEpCoordinator,
    graph_index: usize,
    plan: &ScheduledPlan,
) -> Result<()> {
    execute_active_single_phase_with_metrics(worker, backend, coordinator, graph_index, plan, true)
}

fn execute_active_single_phase_with_metrics<B: RankBackend>(
    worker: &mut Worker<'_>,
    backend: &mut B,
    coordinator: &DpEpCoordinator,
    graph_index: usize,
    plan: &ScheduledPlan,
    record_step_metrics: bool,
) -> Result<()> {
    execute_active_single_phase_inner(
        worker,
        backend,
        coordinator,
        graph_index,
        plan,
        record_step_metrics,
        None,
    )
}

fn execute_active_single_phase_inner<B: RankBackend>(
    worker: &mut Worker<'_>,
    backend: &mut B,
    coordinator: &DpEpCoordinator,
    graph_index: usize,
    plan: &ScheduledPlan,
    record_step_metrics: bool,
    narrow_prepare_rank: Option<usize>,
) -> Result<()> {
    let staged = (|| -> Result<(Fence, bool, bool)> {
        worker
            .scheduler
            .advance_to(super::super::observation::monotonic_ns())?;
        validate_sampling_admissions(plan, &worker.admissions)?;
        let fence = backend.next_fence()?;
        worker.scheduler.commit(plan, fence)?;
        {
            let inputs = worker
                .inputs
                .as_mut()
                .expect("worker inputs initialized before submission");
            if plan.kind == GraphKind::Vision {
                let request = worker.active[plan.lanes[0].request.slot as usize]
                    .as_mut()
                    .ok_or("missing active vision request")?;
                inputs.pack_vision(
                    plan,
                    worker.config,
                    request.request,
                    worker
                        .scheduler
                        .request(request.request)?
                        .image_slot
                        .ok_or("vision request lacks an image feature slot")?,
                    request
                        .prepared_image
                        .as_ref()
                        .ok_or("missing selected vision inputs")?,
                    0,
                    usize::try_from(
                        worker.scheduler.request(request.request)?.feature_index(
                            i32::try_from(
                                request.selected_images[request.next_image]
                                    .feature_range
                                    .start,
                            )
                            .map_err(|_| "conditioned feature index exceeds integer range")?,
                        )?,
                    )
                    .map_err(|_| "conditioned feature destination is negative")?,
                )?;
                request.prepared_image = None;
                request.next_image += 1;
                worker.preparing_image = None;
                worker
                    .scheduler
                    .conditioned_inputs_ready(request.request, false)?;
            } else {
                crate::model::pack_inputs_for_graph(
                    inputs,
                    worker.config,
                    &worker.scheduler,
                    plan,
                    &worker.admissions,
                    graph_index,
                )?;
            }
        }
        let requires_empty_queue = worker.scheduler.plan_requires_empty_queue(plan);
        let blocks_following = worker.scheduler.submitted_step(fence)?.requires_feedback;
        Ok((fence, requires_empty_queue, blocks_following))
    })();
    let (fence, requires_empty_queue, blocks_following) = if let Some(rank) = narrow_prepare_rank {
        match staged {
            Ok(triple) => {
                coordinator.agree_narrow_prepare(rank, Ok(()))?;
                triple
            }
            Err(err) => {
                return Err(coordinator
                    .agree_narrow_prepare(rank, Err(err.clone()))
                    .err()
                    .unwrap_or(err));
            }
        }
    } else {
        staged?
    };
    submit_staged_backend(
        worker,
        backend,
        coordinator,
        graph_index,
        Some(plan),
        fence,
        requires_empty_queue,
        blocks_following,
        true,
    )?;
    if record_step_metrics {
        observe_submission(worker.metrics, &worker.scheduler, plan, backend.outstanding())?;
        worker.metrics.scheduler_trace.submitted(
            super::super::observation::monotonic_ns(),
            graph_index,
            plan,
            blocks_following,
        );
    }
    let completion = poll_until_fence(backend, fence, coordinator, worker.metrics)?;
    let kind = backend.manifest().graphs[completion.graph_index].kind;
    let host_restore_lanes = if record_step_metrics
        && kind == GraphKind::Restore
        && backend.host_snapshot_overflow_active()
    {
        plan.lanes.len() as u64
    } else {
        0
    };
    worker.complete_with_metrics(kind, completion, record_step_metrics)?;
    if host_restore_lanes != 0 {
        worker.metrics.record_host_dram_restores(host_restore_lanes);
    }
    Ok(())
}

fn execute_zero_live<B: RankBackend>(
    worker: &mut Worker<'_>,
    backend: &mut B,
    coordinator: &DpEpCoordinator,
    graph_index: usize,
) -> Result<()> {
    let fence = backend.next_fence()?;
    {
        let inputs = worker
            .inputs
            .as_mut()
            .expect("worker inputs initialized before zero-live submission");
        inputs.pack_zero_live(graph_index, worker.config)?;
    }
    submit_staged_backend(
        worker,
        backend,
        coordinator,
        graph_index,
        None,
        fence,
        true,
        true,
        false,
    )?;
    let completion = poll_until_fence(backend, fence, coordinator, worker.metrics)?;
    worker.check_async_transfers()?;
    for record in completion.records.iter() {
        if record.status == 3 {
            return Err(ExecutionError::Device {
                code: record.error_code,
            }
            .into());
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn submit_staged_backend<B: RankBackend>(
    worker: &Worker<'_>,
    backend: &mut B,
    coordinator: &DpEpCoordinator,
    graph_index: usize,
    step: Option<&ScheduledStep>,
    fence: Fence,
    requires_empty_queue: bool,
    blocks_following: bool,
    include_logprobs: bool,
) -> Result<()> {
    let gate_bytes = worker.config.limits.request_capacity() * size_of::<i32>();
    let mut flags = if worker.config.max_top_logprobs != 0 {
        vec![0u8; gate_bytes]
    } else {
        Vec::new()
    };
    let mut counts = if worker.config.logprob_token_id_capacity != 0 {
        vec![0u8; gate_bytes]
    } else {
        Vec::new()
    };
    let mut selections = Vec::new();
    if include_logprobs
        && (!flags.is_empty() || !counts.is_empty())
        && let Some(step) = step
    {
        for lane in &step.lanes {
            let slot = lane.request.slot as usize;
            if let Some(active) = &worker.active[slot] {
                let start = slot * size_of::<i32>();
                let end = start + size_of::<i32>();
                if !flags.is_empty() && active.incoming.prompt.logprobs {
                    flags[start..end].copy_from_slice(&1i32.to_ne_bytes());
                }
                if !counts.is_empty() {
                    let ids = &active.incoming.prompt.logprob_token_ids;
                    counts[start..end].copy_from_slice(&(ids.len() as i32).to_ne_bytes());
                    if !ids.is_empty() {
                        selections.push((
                            slot,
                            ids.iter()
                                .flat_map(|id| id.to_ne_bytes())
                                .collect::<Vec<_>>(),
                        ));
                    }
                }
            }
        }
    }
    let mut uploads = crate::model::Inputs::uploads(
        worker
            .inputs
            .as_ref()
            .expect("worker inputs initialized before submission"),
    );
    let graph_desc = &backend.manifest().graphs[graph_index];
    let binds = |name: &str| {
        graph_desc
            .input_bindings
            .iter()
            .any(|binding| binding.buffer_name == name)
    };
    if worker.config.max_top_logprobs != 0 && binds("logprob_requested") {
        uploads.push(Upload {
            buffer: "logprob_requested",
            offset: 0,
            bytes: &flags[..worker.config.limits.request_capacity() * size_of::<i32>()],
        });
    }
    if worker.config.logprob_token_id_capacity != 0 && binds("logprob_token_id_counts") {
        uploads.push(Upload {
            buffer: "logprob_token_id_counts",
            offset: 0,
            bytes: &counts[..worker.config.limits.request_capacity() * size_of::<i32>()],
        });
        if binds("logprob_token_ids") {
            for (slot, bytes) in &selections {
                uploads.push(Upload {
                    buffer: "logprob_token_ids",
                    offset: slot * crate::execution::MAX_LOGPROB_TOKEN_IDS * size_of::<i32>(),
                    bytes,
                });
            }
        }
    }
    if let Some(aborted) = coordinator.is_aborted() {
        return Err(aborted);
    }
    worker.check_async_transfers()?;
    if backend.submit_step(graph_index, &uploads, requires_empty_queue, blocks_following)?
        != Some(fence)
    {
        return Err("DP-EP executor refused a reserved submission".into());
    }
    Ok(())
}

fn poll_until_fence<B: RankBackend>(
    backend: &mut B,
    expected: Fence,
    coordinator: &DpEpCoordinator,
    metrics: &super::super::metrics::Metrics,
) -> Result<FrameCompletion> {
    let mut spins = 0u32;
    loop {
        if let Some(completion) = backend.poll()? {
            if completion.fence != expected {
                return Err("DP-EP completion fence mismatch".into());
            }
            return Ok(completion);
        }
        if let Some(aborted) = coordinator.is_aborted() {
            return Err(aborted);
        }
        if spins & 63 == 0 {
            check_async_transfers_health(metrics)?;
        }
        spins = spins.wrapping_add(1);
        if !backend.park() {
            std::hint::spin_loop();
        }
        thread::yield_now();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        execution::{CollectiveClass, CompletionRecord, ExecutionTiming, TokenVector},
        frontend::{Asset, Frontend, FrontendAssets},
        grammar::GrammarCompiler,
        model::{ParallelismContract, SamplingParameters, SamplingRanges, testing},
        scheduler::SchedulerLimits,
        server::{GenerationEvent, Prompt},
    };
    use serde_json::json;
    use sha2::{Digest, Sha256};
    use std::collections::HashMap;
    use std::sync::Barrier;
    use std::time::Instant;
    use std::sync::atomic::AtomicUsize;

    /// Shared cross-rank collective barrier checking EP collective invariants on every
    /// collective wave across `W` real worker threads.
    struct MockEpFabric {
        world_size: usize,
        ep_hetero_recv_tokens: usize,
        barrier: Barrier,
        wave_entries: Mutex<Vec<(usize, CollectiveClass, usize, usize, bool)>>,
        observed_waves: Mutex<Vec<Vec<(usize, CollectiveClass, usize, bool)>>>,
        observed_submit_flags: Mutex<Vec<(usize, GraphKind, bool, bool, bool)>>,
        observed_launches: Mutex<Vec<(usize, String, GraphKind, bool, usize)>>,
        fail_rank_at_wave: Option<(usize, usize)>,
    }

    impl MockEpFabric {
        fn new(world_size: usize, ep_hetero_recv_tokens: usize) -> Self {
            Self {
                world_size,
                ep_hetero_recv_tokens,
                barrier: Barrier::new(world_size),
                wave_entries: Mutex::new(Vec::with_capacity(world_size)),
                observed_waves: Mutex::new(Vec::new()),
                observed_submit_flags: Mutex::new(Vec::new()),
                observed_launches: Mutex::new(Vec::new()),
                fail_rank_at_wave: None,
            }
        }

        fn record_launch(
            &self,
            rank: usize,
            name: &str,
            kind: GraphKind,
            is_narrow: bool,
            live_rows: usize,
        ) {
            self.observed_launches.lock().unwrap().push((
                rank,
                name.to_owned(),
                kind,
                is_narrow,
                live_rows,
            ));
        }

        fn clear_launches(&self) {
            self.observed_launches.lock().unwrap().clear();
        }

        fn launches(&self) -> Vec<(usize, String, GraphKind, bool, usize)> {
            self.observed_launches.lock().unwrap().clone()
        }

        fn with_failure(mut self, rank: usize, wave: usize) -> Self {
            self.fail_rank_at_wave = Some((rank, wave));
            self
        }

        fn collective_sync(
            &self,
            rank: usize,
            class: CollectiveClass,
            graph_index: usize,
            effective_tokens: usize,
            live: bool,
        ) -> Result<()> {
            let wave_index = {
                let mut entries = self.wave_entries.lock().unwrap();
                entries.push((rank, class, graph_index, effective_tokens, live));
                self.observed_waves.lock().unwrap().len()
            };
            let leader = self.barrier.wait();
            if leader.is_leader() {
                let mut entries = self.wave_entries.lock().unwrap();
                assert_eq!(entries.len(), self.world_size);
                let first_class = entries[0].1;
                let mut total_tokens = 0usize;
                let mut distinct_graphs = std::collections::HashSet::new();
                for &(_, c, g, t, _) in entries.iter() {
                    assert_eq!(
                        c, first_class,
                        "EP collective violation: mixed {first_class:?} and {c:?} in one wave"
                    );
                    total_tokens += t;
                    distinct_graphs.insert(g);
                }
                if distinct_graphs.len() > 1 {
                    assert!(
                        total_tokens <= self.ep_hetero_recv_tokens,
                        "hetero EP wave total tokens {total_tokens} exceeds budget {}",
                        self.ep_hetero_recv_tokens
                    );
                }
                let snapshot = entries
                    .iter()
                    .map(|&(r, c, g, _, l)| (r, c, g, l))
                    .collect();
                entries.clear();
                self.observed_waves.lock().unwrap().push(snapshot);
            }
            self.barrier.wait();
            if let Some((fail_rank, fail_wave)) = self.fail_rank_at_wave
                && rank == fail_rank
                && wave_index >= fail_wave
            {
                return Err(ExecutionError::Device { code: 7 }.into());
            }
            Ok(())
        }
    }

    struct MockRankBackend {
        rank: usize,
        manifest: ExecutionManifest,
        fabric: Arc<MockEpFabric>,
        next_fence: u64,
        pending: Option<FrameCompletion>,
        /// Simulated per-slot state: (generation, consumed, generated, max_new, eos, is_grammar)
        slots: Vec<(i64, i64, i64, i64, u32, bool)>,
        /// Target token sequence to emit for grammar-constrained lanes.
        grammar_target: Vec<u32>,
        /// Resident `sampling_grammar_mask` words (`[slots * words]`).
        slot_mask: Vec<i32>,
        words: usize,
        vocab: usize,
    }

    impl MockRankBackend {
        fn new(
            rank: usize,
            manifest: ExecutionManifest,
            config: &ModelConfig,
            fabric: Arc<MockEpFabric>,
            grammar_target: Vec<u32>,
        ) -> Self {
            let slots_cap = config.limits.request_capacity();
            let words = config.contract.vocabulary.div_ceil(32);
            let eos = config.eos_token_ids[0];
            Self {
                rank,
                manifest,
                fabric,
                next_fence: 1,
                pending: None,
                slots: vec![(0, 0, 0, 0, eos, false); slots_cap],
                grammar_target,
                slot_mask: vec![-1; slots_cap * words],
                words,
                vocab: config.contract.vocabulary,
            }
        }

        fn mask_allows(slice: &[i32], token: u32) -> bool {
            let idx = (token as usize) / 32;
            let bit = (token as usize) % 32;
            slice
                .get(idx)
                .is_some_and(|&word| ((word as u32) >> bit) & 1 != 0)
        }

        fn first_allowed(slice: &[i32], vocab: usize) -> Option<u32> {
            for t in 0..vocab {
                if Self::mask_allows(slice, t as u32) {
                    return Some(t as u32);
                }
            }
            None
        }
    }

    impl RankBackend for MockRankBackend {
        fn manifest(&self) -> &ExecutionManifest {
            &self.manifest
        }

        fn next_fence(&self) -> Result<Fence> {
            Ok(Fence(self.next_fence))
        }

        fn outstanding(&self) -> usize {
            usize::from(self.pending.is_some())
        }

        fn submit_step(
            &mut self,
            graph_index: usize,
            uploads: &[Upload<'_>],
            requires_empty_queue: bool,
            blocks_following: bool,
        ) -> Result<Option<Fence>> {
            if self.pending.is_some() {
                return Ok(None);
            }
            let fence = Fence(self.next_fence);
            self.next_fence += 1;
            let graph = self.manifest.graphs[graph_index].clone();
            let class = self.manifest.collective_class(&graph);

            let mut by_buf: HashMap<&str, &[u8]> = HashMap::new();
            let mut active_uploads: HashMap<&str, Vec<(usize, &[u8])>> = HashMap::new();
            for u in uploads {
                if u.buffer == "sampling_grammar_mask" {
                    let start_word = u.offset / 4;
                    for (i, chunk) in u.bytes.chunks_exact(4).enumerate() {
                        if start_word + i < self.slot_mask.len() {
                            self.slot_mask[start_word + i] =
                                i32::from_le_bytes(chunk.try_into().unwrap());
                        }
                    }
                } else {
                    active_uploads
                        .entry(u.buffer)
                        .or_default()
                        .push((u.offset, u.bytes));
                    if u.offset == 0 {
                        by_buf.insert(u.buffer, u.bytes);
                    }
                }
            }
            let live_flag = by_buf
                .get("live_rows")
                .and_then(|b| b.get(..4))
                .map(|c| i32::from_le_bytes(c.try_into().unwrap()) > 0)
                .unwrap_or(false);
            self.fabric.observed_submit_flags.lock().unwrap().push((
                self.rank,
                graph.kind,
                live_flag,
                requires_empty_queue,
                blocks_following,
            ));
            let read_i32s = |name: &str| -> Vec<i32> {
                by_buf
                    .get(name)
                    .map(|b| {
                        b.chunks_exact(4)
                            .map(|c| i32::from_le_bytes(c.try_into().unwrap()))
                            .collect()
                    })
                    .unwrap_or_default()
            };
            let read_i64s = |name: &str| -> Vec<i64> {
                by_buf
                    .get(name)
                    .map(|b| {
                        b.chunks_exact(8)
                            .map(|c| i64::from_le_bytes(c.try_into().unwrap()))
                            .collect()
                    })
                    .unwrap_or_default()
            };
            let read_active_i32 = |name: &str, row: usize| -> Option<i32> {
                active_uploads.get(name).and_then(|list| {
                    list.iter()
                        .find(|(off, _)| *off == row * 4)
                        .map(|(_, b)| i32::from_le_bytes(b[..4].try_into().unwrap()))
                })
            };
            let read_active_i64 = |name: &str, row: usize| -> Option<i64> {
                active_uploads.get(name).and_then(|list| {
                    list.iter()
                        .find(|(off, _)| *off == row * 8)
                        .map(|(_, b)| i64::from_le_bytes(b[..8].try_into().unwrap()))
                })
            };

            let live_rows = read_i32s("live_rows")
                .first()
                .copied()
                .or_else(|| read_i32s("admission_count").first().copied())
                .unwrap_or(0)
                .max(0) as usize;

            self.fabric.record_launch(
                self.rank,
                &graph.name,
                graph.kind,
                graph.is_narrow(),
                live_rows,
            );
            if class != CollectiveClass::RankLocal {
                self.fabric.collective_sync(
                    self.rank,
                    class,
                    graph_index,
                    graph.packed_tokens(),
                    live_rows > 0,
                )?;
            }

            let slots = read_i32s("row_slot_ids");
            let gens = read_i64s("row_generations");
            let qlens = read_i32s("query_lengths");
            let samples = read_i32s("sample_enabled");
            let cap = self.manifest.request_capacity();
            let mut records = vec![CompletionRecord::default(); cap];
            let mut speculative_survival = None;

            match graph.kind {
                GraphKind::Init | GraphKind::Restore => {
                    let adm_slots = read_i32s("admission_slots");
                    let adm_gens = read_i64s("admission_generations");
                    let adm_consumed = read_i64s("state_expected_consumed");
                    for row in 0..live_rows {
                        let slot = adm_slots[row] as usize;
                        let generation_id = adm_gens[row];
                        let consumed = adm_consumed.get(row).copied().unwrap_or(0).max(0);
                        let max_new = read_active_i64("admission_max_new_tokens", row).unwrap_or(32);
                        let is_gram =
                            read_active_i32("admission_grammar_enabled", row).unwrap_or(0) != 0;
                        if let Some(list) = active_uploads.get("admission_grammar_mask") {
                            let row_byte_off = row * self.words * 4;
                            if let Some((_, bytes)) = list.iter().find(|(off, _)| *off == row_byte_off)
                            {
                                for (w, chunk) in bytes.chunks_exact(4).enumerate() {
                                    self.slot_mask[slot * self.words + w] =
                                        i32::from_le_bytes(chunk.try_into().unwrap());
                                }
                            }
                        }
                        let eos = self.slots[slot].4;
                        self.slots[slot] = (generation_id, consumed, 0, max_new, eos, is_gram);
                        records[slot] = CompletionRecord {
                            generation: generation_id,
                            submission_sequence: fence.0 as i64,
                            consumed_tokens: consumed,
                            generated_tokens: 0,
                            token_id: -1,
                            status: 1,
                            ..Default::default()
                        };
                    }
                }
                GraphKind::Snapshot => {
                    for row in 0..live_rows {
                        let slot = slots[row] as usize;
                        let (generation_id, consumed, generated, _, _, _) = self.slots[slot];
                        records[slot] = CompletionRecord {
                            generation: generation_id,
                            submission_sequence: fence.0 as i64,
                            consumed_tokens: consumed,
                            generated_tokens: generated,
                            token_id: -1,
                            status: 1,
                            ..Default::default()
                        };
                    }
                }
                GraphKind::Resume => {
                    // Device `resume` samples the first token from the restored hidden state
                    // without advancing `consumed_tokens` (`consumed_tokens == start_position`).
                    for row in 0..live_rows {
                        let slot = slots[row] as usize;
                        let (generation_id, consumed, mut generated, max_new, eos, is_gram) =
                            self.slots[slot];
                        let smask =
                            &self.slot_mask[slot * self.words..(slot + 1) * self.words];
                        let want = if is_gram {
                            self.grammar_target
                                .get(generated as usize)
                                .copied()
                                .unwrap_or(eos)
                        } else {
                            b'R' as u32
                        };
                        let tok = if !is_gram || Self::mask_allows(smask, want) {
                            want
                        } else {
                            Self::first_allowed(smask, self.vocab).unwrap_or(eos)
                        };
                        generated += 1;
                        let finished = tok == eos || generated >= max_new;
                        self.slots[slot] = (generation_id, consumed, generated, max_new, eos, is_gram);
                        records[slot] = CompletionRecord {
                            generation: generation_id,
                            submission_sequence: fence.0 as i64,
                            consumed_tokens: consumed,
                            generated_tokens: generated,
                            token_id: tok as i64,
                            status: if finished { 2 } else { 1 },
                            ..Default::default()
                        };
                    }
                }
                GraphKind::Prefill | GraphKind::TerminalPrefill | GraphKind::ScoredPrefill => {
                    for row in 0..live_rows {
                        let slot = slots[row] as usize;
                        let q = qlens[row] as i64;
                        let sample = samples.get(row).copied().unwrap_or(0) != 0
                            && (graph.kind != GraphKind::Prefill
                                || self.manifest.collective_class(&graph)
                                    == CollectiveClass::FullMainOnly);
                        let (generation_id, mut consumed, mut generated, max_new, eos, is_gram) =
                            self.slots[slot];
                        consumed += q;
                        let mut tok = -1i64;
                        let mut status = 1i64;
                        if sample {
                            let chosen = if is_gram {
                                let target = self
                                    .grammar_target
                                    .get(generated as usize)
                                    .copied()
                                    .unwrap_or(eos);
                                let smask =
                                    &self.slot_mask[slot * self.words..(slot + 1) * self.words];
                                if Self::mask_allows(smask, target) {
                                    target
                                } else {
                                    Self::first_allowed(smask, self.vocab).unwrap_or(eos)
                                }
                            } else {
                                b'A' as u32
                            };
                            tok = chosen as i64;
                            generated += 1;
                            if chosen == eos || generated >= max_new {
                                status = 2;
                            }
                        }
                        self.slots[slot] = (generation_id, consumed, generated, max_new, eos, is_gram);
                        records[slot] = CompletionRecord {
                            generation: gens[row],
                            submission_sequence: fence.0 as i64,
                            consumed_tokens: consumed,
                            generated_tokens: generated,
                            token_id: tok,
                            status,
                            ..Default::default()
                        };
                    }
                }
                GraphKind::Speculative => {
                    let width = graph.token_capacity;
                    let mut surv = vec![
                        vec![-1.0f32; self.manifest.completion_token_capacity - 1];
                        cap
                    ];
                    for row in 0..live_rows {
                        let slot = slots[row] as usize;
                        let requested = qlens
                            .get(row)
                            .copied()
                            .unwrap_or(1)
                            .max(1)
                            .min(width as i32) as usize;
                        let (generation_id, mut consumed, mut generated, max_new, eos, is_gram) =
                            self.slots[slot];
                        let smask =
                            &self.slot_mask[slot * self.words..(slot + 1) * self.words];
                        let remaining_budget = (max_new - generated).max(1) as usize;
                        let emit_count = if is_gram {
                            1
                        } else {
                            requested.min(remaining_budget)
                        };
                        let offered = emit_count.saturating_sub(1);
                        let mut emitted = Vec::with_capacity(emit_count);
                        let mut finished = false;
                        for pos in 0..emit_count {
                            let tok = if is_gram {
                                let want = self
                                    .grammar_target
                                    .get(generated as usize + pos)
                                    .copied()
                                    .unwrap_or(eos);
                                if Self::mask_allows(smask, want) {
                                    want
                                } else {
                                    Self::first_allowed(smask, self.vocab).unwrap_or(eos)
                                }
                            } else {
                                b'A' as u32 + ((generated as u32 + pos as u32) % 26)
                            };
                            emitted.push(tok);
                            if pos < offered {
                                surv[slot][pos] = 0.9;
                            }
                            if tok == eos || (generated + emitted.len() as i64) >= max_new {
                                finished = true;
                                break;
                            }
                        }
                        let accepted = emitted.len().saturating_sub(1).min(offered);
                        consumed += emitted.len() as i64;
                        generated += emitted.len() as i64;
                        let mut tokens = vec![-1i64; self.manifest.completion_token_capacity];
                        for (i, &t) in emitted.iter().enumerate() {
                            tokens[i] = t as i64;
                        }
                        let last_tok = emitted.last().map_or(-1, |&t| t as i64);
                        self.slots[slot] = (generation_id, consumed, generated, max_new, eos, is_gram);
                        records[slot] = CompletionRecord {
                            generation: generation_id,
                            submission_sequence: fence.0 as i64,
                            consumed_tokens: consumed,
                            generated_tokens: generated,
                            token_id: last_tok,
                            status: if finished { 2 } else { 1 },
                            vector: Some(TokenVector {
                                emitted_count: emitted.len() as i64,
                                offered_drafts: offered as i64,
                                accepted_drafts: accepted as i64,
                                copy_offered_mask: 0,
                                model_reserved: -1,
                                draft_cache_consumed: consumed - 1,
                                verification_width: width as i64,
                                tokens,
                            }),
                            ..Default::default()
                        };
                    }
                    if width > 1 {
                        speculative_survival = Some(surv);
                    }
                }
                _ => {}
            }

            let token_cap = self.manifest.completion_token_capacity;
            for record in &mut records {
                if record.vector.is_none() {
                    let mut tokens = vec![-1i64; token_cap];
                    let emitted = i64::from(record.status != 0 && record.token_id >= 0);
                    if emitted > 0 {
                        tokens[0] = record.token_id;
                    }
                    record.vector = Some(TokenVector {
                        emitted_count: emitted,
                        offered_drafts: 0,
                        accepted_drafts: 0,
                        copy_offered_mask: 0,
                        model_reserved: -1,
                        draft_cache_consumed: if record.status != 0 {
                            (record.consumed_tokens - 1).max(0)
                        } else {
                            0
                        },
                        verification_width: 1,
                        tokens,
                    });
                }
            }

            self.pending = Some(FrameCompletion {
                fence,
                graph_index,
                timing: ExecutionTiming {
                    gpu_ns: [
                        Some(100_000),
                        None,
                        None,
                        None,
                        None,
                        None,
                        None,
                        None,
                        None,
                        None,
                        None,
                        None,
                        None,
                        None,
                        None,
                        None,
                    ],
                    readiness: None,
                    wall_ns: 120_000,
                    queued: false,
                },
                records: records.into(),
                logprobs: None,
                prompt_logprobs: None,
                proposal_confidence: None,
                speculative_survival,
            });
            Ok(Some(fence))
        }

        fn poll(&mut self) -> Result<Option<FrameCompletion>> {
            Ok(self.pending.take())
        }

        fn park(&self) -> bool {
            false
        }
    }

    fn dp_ep_test_config_and_manifest() -> (ModelConfig, ExecutionManifest, Frontend) {
        let mut config = ModelConfig {
            completion_token_capacity: 8,
            max_top_logprobs: 0,
            logprob_token_id_capacity: 0,
            prepared_sequence_tokens: 1024,
            contract: testing::metadata(),
            identity: [41; 32],
            model_id: "dpep-test".into(),
            limits: SchedulerLimits {
                request_slots: 4,
                max_active: 4,
                max_sequence_tokens: 1024,
                prefill_chunk_size: 256,
                pages: 64,
                snapshots: 8,
            },
            eos_token_ids: vec![256],
            sampling_ranges: SamplingRanges::default(),
            sampling_defaults: SamplingParameters::default(),
            max_new_tokens: 64,
            speculative_widths: vec![1, 8],
            speculative_fixed_width: None,
            speculative_token_capacity: 32,
            decode_weight_bytes: 0,
            device_pages: None,
            parallelism: ParallelismContract::DpEp {
                world_size: 4,
                ep_hetero_recv_tokens: 1024,
                ep_max_local_tokens: 1024,
                dp_ep_narrow_max_fleet_concurrency: 0,
            },
        };
        config.contract.vocabulary = 260;

        let mut manifest = testing::manifest(&config);
        manifest.completion_token_capacity = 8;
        let words = config.contract.vocabulary.div_ceil(32);

        if let Some(comp) = manifest.buffers.iter_mut().find(|b| b.name == "completion_records") {
            comp.shape = vec![2, 4, 24];
            comp.strides = vec![96, 24, 1];
            comp.nbytes = 2 * 4 * 24 * 8;
        }
        for b in &mut manifest.buffers {
            if b.name == "sampling_grammar_mask" || b.name == "admission_grammar_mask" {
                b.shape = vec![4, words];
                b.strides = vec![words, 1];
                b.nbytes = 4 * words * 4;
            } else if b.name == "admission_prompt_histogram" {
                b.shape = vec![4, config.contract.vocabulary];
                b.strides = vec![config.contract.vocabulary, 1];
                b.nbytes = 4 * config.contract.vocabulary * 4;
            }
        }

        let base_spec = manifest
            .graphs
            .iter()
            .find(|g| g.kind == GraphKind::Speculative && g.token_capacity == 1)
            .expect("testing::manifest builds speculative graphs")
            .clone();
        let base_spec_sem = config.contract.graph(&base_spec.name).unwrap().clone();

        manifest.graphs.retain(|g| {
            g.kind != GraphKind::Decode && !(g.kind == GraphKind::Prefill && g.batch_capacity > 1)
        });
        config.contract.graphs.retain(|g| {
            manifest.graphs.iter().any(|mg| mg.name == g.graph)
        });

        let prefill_256 = manifest
            .graphs
            .iter()
            .find(|g| g.kind == GraphKind::Prefill && g.token_capacity == 256)
            .unwrap()
            .clone();
        let prefill_256_sem = config.contract.graph(&prefill_256.name).unwrap().clone();

        // Add prefill128 (FullMainOnly, no terminal twin) alongside prefill256 (EncoderOnly).
        let mut p128 = prefill_256.clone();
        p128.name = "prefill128".into();
        p128.token_capacity = 128;
        let mut p128_sem = prefill_256_sem.clone();
        p128_sem.graph = p128.name.clone();
        manifest.graphs.push(p128);
        config.contract.graphs.push(p128_sem);

        // Add terminal_prefill256 (makes prefill256 EncoderOnly while prefill128 stays FullMainOnly).
        let mut tp256 = prefill_256.clone();
        tp256.name = "terminal_prefill256".into();
        tp256.kind = GraphKind::TerminalPrefill;
        let mut tp256_sem = prefill_256_sem.clone();
        tp256_sem.graph = tp256.name.clone();
        tp256_sem.kind = crate::model::contract::GraphOperation::TerminalPrefill;
        manifest.graphs.push(tp256);
        config.contract.graphs.push(tp256_sem);

        // Add packed_prefill4x256 (EncoderOnly) and terminal_packed_prefill4x256 (FullMainOnly).
        for (name, kind, op) in [
            (
                "packed_prefill4x256",
                GraphKind::Prefill,
                crate::model::contract::GraphOperation::Prefill,
            ),
            (
                "terminal_packed_prefill4x256",
                GraphKind::TerminalPrefill,
                crate::model::contract::GraphOperation::TerminalPrefill,
            ),
        ] {
            let mut g = prefill_256.clone();
            g.name = name.into();
            g.kind = kind;
            g.batch_capacity = 4;
            g.token_capacity = 256;
            g.packed_token_capacity = 256;
            g.input_bindings.retain(|b| {
                b.buffer_name != "vision_token_indices" && b.buffer_name != "vision_feature_slot"
            });
            let mut sem = prefill_256_sem.clone();
            sem.graph = name.into();
            sem.kind = op;
            sem.inputs.retain(|inp| {
                inp.buffer != "vision_token_indices" && inp.buffer != "vision_feature_slot"
            });
            manifest.graphs.push(g);
            config.contract.graphs.push(sem);
        }

        manifest.graphs.retain(|g| g.kind != GraphKind::Speculative);
        config
            .contract
            .graphs
            .retain(|g| g.kind != crate::model::contract::GraphOperation::Speculative);

        // Add standard fused speculative graphs (`speculative{1,2,4}x1` and `speculative{1,2,4}x8`).
        for batch in [1usize, 2, 4] {
            for width in [1usize, 8] {
                let mut g = base_spec.clone();
                g.name = format!("speculative{batch}x{width}");
                g.batch_capacity = batch;
                g.token_capacity = width;
                g.packed_token_capacity = batch * width;
                g.draft_tokens = width - 1;
                g.confidence_width = 0;
                let mut sem = base_spec_sem.clone();
                sem.graph = g.name.clone();
                manifest.graphs.push(g);
                config.contract.graphs.push(sem);
            }
        }
        for g in &mut manifest.graphs {
            for b in &mut g.input_bindings {
                if let Some(desc) = manifest.buffers.iter().find(|d| d.name == b.buffer_name) {
                    b.nbytes = desc.nbytes;
                }
            }
        }
        let mut offsets = HashMap::new();
        let mut cursor = 16usize;
        for g in &mut manifest.graphs {
            for b in &mut g.input_bindings {
                let off = *offsets.entry(b.buffer_name.clone()).or_insert_with(|| {
                    let o = cursor;
                    cursor = (cursor + b.nbytes).next_multiple_of(16);
                    o
                });
                b.host_offset = off;
            }
        }
        manifest.input_frame_bytes = cursor;
        for (i, g) in manifest.graphs.iter_mut().enumerate() {
            g.handle = i + 1;
        }
        crate::model::catalog::validate(&config, &manifest).unwrap();

        static SERIAL: AtomicUsize = AtomicUsize::new(0);
        let dir = std::env::temp_dir().join(format!(
            "flare-dpep-test-{}-{}",
            std::process::id(),
            SERIAL.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir(&dir).unwrap();
        let tok_bytes = byte_tokenizer().to_string(false).unwrap().into_bytes();
        let tok_path = dir.join("tokenizer.json");
        std::fs::write(&tok_path, &tok_bytes).unwrap();
        let tmpl_bytes = b"{% mark %}{{ messages[0].content }}";
        let tmpl_path = dir.join("chat.jinja");
        std::fs::write(&tmpl_path, tmpl_bytes).unwrap();
        let frontend = Frontend::load(
            FrontendAssets {
                tokenizer: Asset {
                    range: None,
                    path: tok_path,
                    sha256: format!("{:x}", Sha256::digest(&tok_bytes)),
                },
                tokens: Default::default(),
                chat_template: Some(Asset {
                    range: None,
                    path: tmpl_path,
                    sha256: format!("{:x}", Sha256::digest(tmpl_bytes)),
                }),
            },
            Default::default(),
        )
        .unwrap();
        let _ = std::fs::remove_dir_all(&dir);
        (config, manifest, frontend)
    }

    fn byte_tokenizer() -> tokenizers::Tokenizer {
        let mut vocab = serde_json::Map::new();
        for b in 0u32..256 {
            let s = if (0x20..0x7f).contains(&b) {
                char::from_u32(b).unwrap().to_string()
            } else {
                format!("<0x{b:02X}>")
            };
            vocab.insert(s, json!(b));
        }
        vocab.insert("<eos>".into(), json!(256));
        let raw = json!({
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": [
                {"id": 256, "content": "<eos>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}
            ],
            "normalizer": null,
            "pre_tokenizer": null,
            "post_processor": null,
            "decoder": {"type": "Sequence", "decoders": [{"type": "ByteFallback"}]},
            "model": {"type": "BPE", "vocab": vocab, "merges": []}
        });
        tokenizers::Tokenizer::from_bytes(raw.to_string().as_bytes()).unwrap()
    }

    fn make_incoming(
        prompt: Prompt,
        metrics: Arc<super::super::super::metrics::Metrics>,
        guard: crate::execution::dp_ep::RankLoadGuard,
    ) -> (Incoming, super::super::Generation) {
        let (events, receiver) = tokio::sync::mpsc::channel(256);
        let (admission, admitted) = tokio::sync::oneshot::channel();
        let (first_token, first_token_ready) = tokio::sync::oneshot::channel();
        let cancelled = Arc::new(AtomicBool::new(false));
        let failure = Arc::new(Mutex::new(None));
        let outcome = super::super::RequestOutcome::new(metrics.clone(), false);
        let incoming = Incoming {
            _capacity: None,
            _rank_load: Some(guard),
            arrival_ns: 1,
            publications: Default::default(),
            prompt_score_end: 0,
            prompt_scored: 0,
            prompt,
            events,
            admission: Mutex::new(Some(admission)),
            first_token: std::cell::Cell::new(Some(first_token)),
            cancelled: cancelled.clone(),
            failure: failure.clone(),
            outcome: outcome.clone(),
            metrics,
            observation: None,
            host_lookup: false,
            readmitted: false,
            blocked: None,
            pool_lookup: None,
            pool_lookup_started: None,
            pool_lookup_reissued: false,
            host_lookup_outcome: None,
            pool_plan: None,
            restore_wait: super::super::RestoreWait::default(),
            grammar_reasoning_mode: None,
            one_shot_mask: None,
            shadow_replica: false,
            narrow_request_id: 0,
        };
        let generation_id = super::super::Generation {
            events: receiver,
            _capacity: None,
            admission: admitted,
            first_token: Some(first_token_ready),
            cancelled,
            failure,
            outcome,
            enqueue_ns: None,
        };
        (incoming, generation_id)
    }

    fn plain_prompt(
        tokens: Vec<u32>,
        max_new_tokens: u32,
        grammar: Option<crate::grammar::RequestGrammar>,
    ) -> Prompt {
        let len = tokens.len();
        Prompt {
            tokens,
            message_boundaries: vec![],
            data: crate::model::PromptData {
                positions: (0..len as i64).map(|i| [i; 3]).collect(),
                vision_token_indices: vec![-1; len],
                ..Default::default()
            },
            conditioned_inputs: vec![],
            conditioning: vec![],
            sampling: crate::model::SamplingParameters::default(),
            core_parameters: Default::default(),
            max_new_tokens,
            reasoning_cut: None,
            stop_sequences: vec![],
            stop_strings: vec![],
            grammar,
            grammar_reasoning: None,
            tml_guard: None,
            ignore_eos: false,
            logprobs: false,
            logprob_token_ids: vec![],
            prompt_logprobs: false,
            preserve_message_anchor: false,
        }
    }

    #[test]
    fn dp4_ep4_c1_plain_fused_speculative_and_grammar_with_blocking_barrier() {
        let (config, manifest, frontend) = dp_ep_test_config_and_manifest();
        let config = Arc::new(config);
        let frontend = Arc::new(frontend);
        let catalog = DpEpCatalog::from_manifest(&manifest, config.parallelism).unwrap();
        let coordinator = Arc::new(DpEpCoordinator::new(catalog));
        let router = Arc::new(DpRouter::new(4, config.limits.max_active));
        let fabric = Arc::new(MockEpFabric::new(4, 1024));
        let metrics = Arc::new(super::super::super::metrics::Metrics::new(
            config.limits.pages * 4,
            config.contract.cache.page_tokens,
            config.decode_weight_bytes,
            config.completion_token_capacity,
        ));
        let fleet_metrics = Arc::new(DpEpFleetMetrics::new(metrics.clone(), 4));
        let stop = Arc::new(AtomicBool::new(false));

        let grammar_bytes = br#"{"tool":"bash"}"#;
        let grammar_target: Vec<u32> = grammar_bytes
            .iter()
            .map(|&b| u32::from(b))
            .chain(std::iter::once(256u32))
            .collect();

        let mut senders = Vec::new();
        let mut threads = Vec::new();
        for rank in 0..4 {
            let (tx, rx) = mpsc::sync_channel::<Vec<Incoming>>(64);
            senders.push(tx);
            let cfg = config.clone();
            let fe = frontend.clone();
            let st = stop.clone();
            let m = metrics.clone();
            let fm = fleet_metrics.clone();
            let coord = coordinator.clone();
            let fab = fabric.clone();
            let man = manifest.clone();
            let target = grammar_target.clone();
            threads.push(thread::spawn(move || {
                let scheduler =
                    configure_scheduler(&cfg, &man, PolicyConfig::default()).unwrap();
                let mut worker = new_dp_ep_worker(&cfg, &fe, &st, &m, scheduler, rx, 64);
                worker.inputs = Some(crate::model::Inputs::new(&cfg, &man).unwrap());
                let mut backend = MockRankBackend::new(rank, man, &cfg, fab, target);
                let res = run_dp_ep_rank(rank, &mut worker, &mut backend, &coord, &fm);
                if let Err(err) = &res {
                    coord.abort(err.clone());
                }
                res
            }));
        }

        // 1. Send one plain C1 request on a single rank (3 idle peers must participate zero-live).
        let p1 = plain_prompt(vec![65; 80], 12, None);
        let (r1, g1) = router.route(&p1.tokens);
        let (inc1, mut gen1) = make_incoming(p1, metrics.clone(), g1);
        senders[r1].send(vec![inc1]).unwrap();
        coordinator.wake_all();

        let mut plain_tokens = Vec::new();
        while let Some(ev) = gen1.events.blocking_recv() {
            match ev {
                GenerationEvent::Token(t) => plain_tokens.push(t),
                GenerationEvent::Finished { generated_tokens, .. } => {
                    assert_eq!(generated_tokens, 12);
                    break;
                }
                GenerationEvent::Error(e) | GenerationEvent::AdmissionRejected(e) => {
                    panic!("unexpected plain request error: {e}");
                }
                _ => {}
            }
        }
        assert_eq!(plain_tokens.len(), 12);
        assert!(metrics.snapshot(true).accepted_drafts > 0);

        // 2. Send one strict JSON-schema request exercising grammar-masked decode across 4 ranks.
        let compiler = GrammarCompiler::new(&byte_tokenizer(), 260, &[256], &[]).unwrap();
        let grammar = compiler
            .compile_json_schema(&json!({"const": {"tool": "bash"}}))
            .unwrap();
        let p2 = plain_prompt(vec![66; 80], 32, Some(grammar));
        let (r2, g2) = router.route(&p2.tokens);
        let (inc2, mut gen2) = make_incoming(p2, metrics.clone(), g2);
        senders[r2].send(vec![inc2]).unwrap();
        coordinator.wake_all();

        let mut gram_tokens = Vec::new();
        while let Some(ev) = gen2.events.blocking_recv() {
            match ev {
                GenerationEvent::Token(t) => gram_tokens.push(t),
                GenerationEvent::Finished { reason, .. } => {
                    assert_eq!(reason, "stop");
                    break;
                }
                GenerationEvent::Error(e) | GenerationEvent::AdmissionRejected(e) => {
                    panic!("unexpected grammar request error: {e}");
                }
                _ => {}
            }
        }
        let produced: Vec<u8> = gram_tokens
            .iter()
            .filter(|&&t| t < 256)
            .map(|&t| t as u8)
            .collect();
        assert_eq!(produced.as_slice(), grammar_bytes);

        // 3. Clean shutdown drain across all 4 rank threads.
        stop.store(true, Ordering::Release);
        coordinator.wake_all();
        for handle in threads {
            handle.join().unwrap().unwrap();
        }
        assert_eq!(router.loads(), vec![0, 0, 0, 0]);
        assert!(!fabric.observed_waves.lock().unwrap().is_empty());
        let submit_flags = fabric.observed_submit_flags.lock().unwrap();
        // Zero-live submissions always set (requires_empty_queue = true, blocks_following = true).
        assert!(
            submit_flags
                .iter()
                .filter(|(_, _, live, _, _)| !live)
                .all(|(_, _, _, req_empty, blocks)| *req_empty && *blocks),
            "zero-live submissions must pass requires_empty_queue=true and blocks_following=true"
        );
        // Active grammar-constrained / terminal / init steps pass blocks_following=true.
        assert!(
            submit_flags
                .iter()
                .any(|(_, kind, live, req_empty, blocks)| {
                    *live && *kind == GraphKind::Speculative && *req_empty && *blocks
                }),
            "grammar-constrained speculative decode must pass (requires_empty_queue=true, blocks_following=true)"
        );
    }

    #[test]
    fn dp4_ep4_uneven_multi_rank_packed_prefill_hetero_overlap_and_cancel() {
        let (config, manifest, frontend) = dp_ep_test_config_and_manifest();
        let config = Arc::new(config);
        let frontend = Arc::new(frontend);
        let catalog = DpEpCatalog::from_manifest(&manifest, config.parallelism).unwrap();
        let coordinator = Arc::new(DpEpCoordinator::new(catalog));
        let router = Arc::new(DpRouter::new(4, config.limits.max_active));
        let fabric = Arc::new(MockEpFabric::new(4, 1024));
        let metrics = Arc::new(super::super::super::metrics::Metrics::new(
            config.limits.pages * 4,
            config.contract.cache.page_tokens,
            config.decode_weight_bytes,
            config.completion_token_capacity,
        ));
        let fleet_metrics = Arc::new(DpEpFleetMetrics::new(metrics.clone(), 4));
        let stop = Arc::new(AtomicBool::new(false));

        let mut senders = Vec::new();
        let mut threads = Vec::new();
        for rank in 0..4 {
            let (tx, rx) = mpsc::sync_channel::<Vec<Incoming>>(64);
            senders.push(tx);
            let cfg = config.clone();
            let fe = frontend.clone();
            let st = stop.clone();
            let m = metrics.clone();
            let fm = fleet_metrics.clone();
            let coord = coordinator.clone();
            let fab = fabric.clone();
            let man = manifest.clone();
            threads.push(thread::spawn(move || {
                let scheduler =
                    configure_scheduler(&cfg, &man, PolicyConfig::default()).unwrap();
                let mut worker = new_dp_ep_worker(&cfg, &fe, &st, &m, scheduler, rx, 64);
                worker.inputs = Some(crate::model::Inputs::new(&cfg, &man).unwrap());
                let mut backend = MockRankBackend::new(rank, man, &cfg, fab, vec![]);
                let res = run_dp_ep_rank(rank, &mut worker, &mut backend, &coord, &fm);
                if let Err(err) = &res {
                    coord.abort(err.clone());
                }
                res
            }));
        }

        // Submit 10 uneven requests across all 4 ranks (short prompts for packed terminal
        // prefill, long 320-token prompts triggering EncoderOnly prefill256 + terminal chunk,
        // plus one cancelled mid-flight).
        let mut gens: Vec<super::super::Generation> = Vec::new();
        for i in 0u32..10 {
            let len = if i % 3 == 0 { 320 } else { 64 };
            let mut prompt_tokens = vec![40 + (i % 20); len];
            prompt_tokens[0] = 10 + i;
            let p = plain_prompt(prompt_tokens, 10, None);
            let (r, g) = router.route(&p.tokens);
            let (inc, generation_id) = make_incoming(p, metrics.clone(), g);
            senders[r].send(vec![inc]).unwrap();
            gens.push(generation_id);
        }
        gens.remove(2).cancel();
        coordinator.wake_all();

        for mut generation_id in gens {
            let mut finished = false;
            while let Some(ev) = generation_id.events.blocking_recv() {
                match ev {
                    GenerationEvent::Finished { generated_tokens, .. } => {
                        assert_eq!(generated_tokens, 10);
                        finished = true;
                        break;
                    }
                    GenerationEvent::Error(e) | GenerationEvent::AdmissionRejected(e) => {
                        panic!("unexpected uneven workload error: {e}");
                    }
                    _ => {}
                }
            }
            assert!(finished);
        }

        stop.store(true, Ordering::Release);
        coordinator.wake_all();
        for handle in threads {
            handle.join().unwrap().unwrap();
        }
        assert_eq!(router.loads(), vec![0, 0, 0, 0]);
        let waves = fabric.observed_waves.lock().unwrap();
        let active_ranks: std::collections::HashSet<usize> = waves
            .iter()
            .flatten()
            .filter(|&&(_, _, _, live)| live)
            .map(|&(r, _, _, _)| r)
            .collect();
        assert!(
            active_ranks.len() >= 3,
            "expected multi-rank activity, got {active_ranks:?}"
        );
    }

    #[test]
    fn dp4_ep4_peer_error_aborts_coordinator_without_deadlock() {
        let (config, manifest, frontend) = dp_ep_test_config_and_manifest();
        let config = Arc::new(config);
        let frontend = Arc::new(frontend);
        let catalog = DpEpCatalog::from_manifest(&manifest, config.parallelism).unwrap();
        let coordinator = Arc::new(DpEpCoordinator::new(catalog));
        let router = Arc::new(DpRouter::new(4, config.limits.max_active));
        // Inject device failure on rank 2 at wave 0.
        let fabric = Arc::new(MockEpFabric::new(4, 1024).with_failure(2, 0));
        let metrics = Arc::new(super::super::super::metrics::Metrics::new(
            config.limits.pages * 4,
            config.contract.cache.page_tokens,
            config.decode_weight_bytes,
            config.completion_token_capacity,
        ));
        let fleet_metrics = Arc::new(DpEpFleetMetrics::new(metrics.clone(), 4));
        let stop = Arc::new(AtomicBool::new(false));

        let mut senders = Vec::new();
        let mut threads = Vec::new();
        for rank in 0..4 {
            let (tx, rx) = mpsc::sync_channel::<Vec<Incoming>>(16);
            senders.push(tx);
            let cfg = config.clone();
            let fe = frontend.clone();
            let st = stop.clone();
            let m = metrics.clone();
            let fm = fleet_metrics.clone();
            let coord = coordinator.clone();
            let fab = fabric.clone();
            let man = manifest.clone();
            threads.push(thread::spawn(move || {
                let scheduler =
                    configure_scheduler(&cfg, &man, PolicyConfig::default()).unwrap();
                let mut worker = new_dp_ep_worker(&cfg, &fe, &st, &m, scheduler, rx, 16);
                worker.inputs = Some(crate::model::Inputs::new(&cfg, &man).unwrap());
                let mut backend = MockRankBackend::new(rank, man, &cfg, fab, vec![]);
                let res = run_dp_ep_rank(rank, &mut worker, &mut backend, &coord, &fm);
                if let Err(err) = &res {
                    coord.abort(err.clone());
                }
                res
            }));
        }

        let p = plain_prompt(vec![65; 80], 4, None);
        let (r, g) = router.route(&p.tokens);
        let (inc, mut gen_stream) = make_incoming(p, metrics.clone(), g);
        senders[r].send(vec![inc]).unwrap();
        coordinator.wake_all();

        // Keep `senders` alive so workers process the request and hit the injected
        // rank-2 device failure on wave 0 instead of observing channel disconnect.
        let mut saw_err = 0usize;
        for handle in threads {
            if handle.join().unwrap().is_err() {
                saw_err += 1;
            }
        }
        drop(senders);
        let _ = gen_stream.events.try_recv();
        assert_eq!(saw_err, 4, "all 4 ranks must unwind cleanly on peer error abort");
    }

    #[test]
    fn dp4_ep4_exact_prompt_prefix_cache_hit_runs_restore_resume_and_fused_decode() {
        // Request 1 populates the rank's exact-prompt prefix cache; Request 2 with the same
        // prompt routes to the same rank, hits Restore -> Resume, and continues into decode
        // (covering plain multi-token, single-token, and grammar-constrained hits).
        let (config, manifest, frontend) = dp_ep_test_config_and_manifest();
        let config = Arc::new(config);
        let frontend = Arc::new(frontend);
        let catalog = DpEpCatalog::from_manifest(&manifest, config.parallelism).unwrap();
        let coordinator = Arc::new(DpEpCoordinator::new(catalog));
        let router = Arc::new(DpRouter::new(4, config.limits.max_active));
        let fabric = Arc::new(MockEpFabric::new(4, 1024));
        let metrics = Arc::new(super::super::super::metrics::Metrics::new(
            config.limits.pages * 4,
            config.contract.cache.page_tokens,
            config.decode_weight_bytes,
            config.completion_token_capacity,
        ));
        let fleet_metrics = Arc::new(DpEpFleetMetrics::new(metrics.clone(), 4));
        let stop = Arc::new(AtomicBool::new(false));
        let target_bytes = b"{\"tool\":\"ok\"}";
        let grammar_target: Vec<u32> = target_bytes
            .iter()
            .map(|&b| b as u32)
            .chain(std::iter::once(256u32))
            .collect();
        let compiler = GrammarCompiler::new(&byte_tokenizer(), 260, &[256], &[]).unwrap();
        let schema = json!({
            "type": "object",
            "properties": { "tool": { "const": "ok" } },
            "required": ["tool"],
            "additionalProperties": false
        });

        let mut senders = Vec::new();
        let mut threads = Vec::new();
        for rank in 0..4 {
            let (tx, rx) = mpsc::sync_channel::<Vec<Incoming>>(16);
            senders.push(tx);
            let cfg = config.clone();
            let fe = frontend.clone();
            let st = stop.clone();
            let m = metrics.clone();
            let fm = fleet_metrics.clone();
            let coord = coordinator.clone();
            let fab = fabric.clone();
            let man = manifest.clone();
            let target = grammar_target.clone();
            threads.push(thread::spawn(move || {
                let scheduler =
                    configure_scheduler(&cfg, &man, PolicyConfig::default()).unwrap();
                let mut worker = new_dp_ep_worker(&cfg, &fe, &st, &m, scheduler, rx, 16);
                worker.inputs = Some(crate::model::Inputs::new(&cfg, &man).unwrap());
                let mut backend = MockRankBackend::new(rank, man, &cfg, fab, target);
                let res = run_dp_ep_rank(rank, &mut worker, &mut backend, &coord, &fm);
                if let Err(err) = &res {
                    coord.abort(err.clone());
                }
                res
            }));
        }

        let plain_tokens: Vec<u32> = (0..43).map(|i| 65 + (i % 26)).collect();
        for round in 0..2 {
            let p = plain_prompt(plain_tokens.clone(), 16, None);
            let (r, g) = router.route(&p.tokens);
            let (inc, mut stream) = make_incoming(p, metrics.clone(), g);
            senders[r].send(vec![inc]).unwrap();
            coordinator.wake_all();

            let mut toks = Vec::new();
            let mut finished = false;
            let mut reused = 0u64;
            while let Some(ev) = stream.events.blocking_recv() {
                match ev {
                    GenerationEvent::Token(t) => toks.push(t),
                    GenerationEvent::Finished {
                        generated_tokens,
                        reused_prompt_tokens,
                        ..
                    } => {
                        finished = true;
                        reused = reused_prompt_tokens;
                        assert_eq!(generated_tokens, 16);
                        break;
                    }
                    GenerationEvent::Error(e) | GenerationEvent::AdmissionRejected(e) => {
                        panic!("round {round} failed unexpectedly: {e}");
                    }
                    _ => {}
                }
            }
            if !finished || toks.len() != 16 {
                stop.store(true, Ordering::Release);
                coordinator.wake_all();
                let errs: Vec<String> = threads
                    .into_iter()
                    .enumerate()
                    .filter_map(|(i, h)| h.join().unwrap().err().map(|e| format!("rank {i}: {e}")))
                    .collect();
                panic!(
                    "round {round} did not finish cleanly (finished={finished}, toks={}): {:?}",
                    toks.len(),
                    errs
                );
            }
            if round == 1 {
                assert_eq!(
                    reused, 43,
                    "second identical-prompt request must hit exact prefix cache and exercise Restore -> Resume"
                );
            }
        }

        // Test max_new_tokens == 1 on an exact-prompt hit (Restore -> Resume finishing on token 0).
        {
            let p = plain_prompt(plain_tokens.clone(), 1, None);
            let (r, g) = router.route(&p.tokens);
            let (inc, mut stream) = make_incoming(p, metrics.clone(), g);
            senders[r].send(vec![inc]).unwrap();
            coordinator.wake_all();

            let mut toks = Vec::new();
            let mut finished = false;
            let mut reused = 0u64;
            while let Some(ev) = stream.events.blocking_recv() {
                match ev {
                    GenerationEvent::Token(t) => toks.push(t),
                    GenerationEvent::Finished {
                        generated_tokens,
                        reused_prompt_tokens,
                        ..
                    } => {
                        finished = true;
                        reused = reused_prompt_tokens;
                        assert_eq!(generated_tokens, 1);
                        break;
                    }
                    GenerationEvent::Error(e) | GenerationEvent::AdmissionRejected(e) => {
                        panic!("single-token resume failed unexpectedly: {e}");
                    }
                    _ => {}
                }
            }
            assert!(finished && toks.len() == 1);
            assert_eq!(reused, 43);
        }

        // Test grammar-constrained exact-prompt cache hit (Restore -> Resume -> decode).
        let tool_tokens: Vec<u32> = (0..48).map(|i| 97 + (i % 26)).collect();
        for round in 0..2 {
            let matcher = compiler.compile_json_schema(&schema).unwrap();
            let p = plain_prompt(tool_tokens.clone(), 24, Some(matcher));
            let (r, g) = router.route(&p.tokens);
            let (inc, mut stream) = make_incoming(p, metrics.clone(), g);
            senders[r].send(vec![inc]).unwrap();
            coordinator.wake_all();

            let mut toks = Vec::new();
            let mut finished = false;
            let mut reused = 0u64;
            while let Some(ev) = stream.events.blocking_recv() {
                match ev {
                    GenerationEvent::Token(t) => toks.push(t),
                    GenerationEvent::Finished {
                        reused_prompt_tokens,
                        reason,
                        ..
                    } => {
                        assert_eq!(reason, "stop");
                        finished = true;
                        reused = reused_prompt_tokens;
                        break;
                    }
                    GenerationEvent::Error(e) | GenerationEvent::AdmissionRejected(e) => {
                        panic!("grammar round {round} failed unexpectedly: {e}");
                    }
                    _ => {}
                }
            }
            assert!(finished);
            let out: String = toks
                .iter()
                .filter(|&&t| t < 256)
                .map(|&t| t as u8 as char)
                .collect();
            assert_eq!(out, "{\"tool\":\"ok\"}");
            assert_eq!(toks.last().copied(), Some(256));
            if round == 1 {
                assert_eq!(reused, 48);
            }
        }

        stop.store(true, Ordering::Release);
        coordinator.wake_all();
        for handle in threads {
            handle.join().unwrap().unwrap();
        }
        assert_eq!(router.loads(), vec![0, 0, 0, 0]);
    }

    /// Blocking-barrier regression test proving that when one rank fails after `agree_wave`
    /// and before `backend.submit`, peers already launched and blocked inside `poll_until_fence`
    /// observe `coordinator.is_aborted()` and unwind with `outstanding() > 0` so
    /// `run_dp_ep_rank_thread` calls `executor.abandon(aborted)` instead of hanging forever.
    #[test]
    fn dp4_ep4_pre_submit_peer_failure_unwinds_peers_blocked_in_poll_for_abandon() {
        struct PreSubmitFailBackend {
            rank: usize,
            fail_rank: usize,
            manifest: ExecutionManifest,
            next_fence: u64,
            pending_local: Option<FrameCompletion>,
            stranded_collective: bool,
            in_poll_barrier: Arc<Barrier>,
            tripped_barrier: bool,
        }

        impl RankBackend for PreSubmitFailBackend {
            fn manifest(&self) -> &ExecutionManifest {
                &self.manifest
            }

            fn next_fence(&self) -> Result<Fence> {
                if self.rank == self.fail_rank {
                    // Fail after peers have submitted the collective and entered poll().
                    self.in_poll_barrier.wait();
                    return Err(Error::execution(
                        ExecutionError::Worker,
                        "injected pre-submit failure on peer rank",
                    ));
                }
                Ok(Fence(self.next_fence))
            }

            fn outstanding(&self) -> usize {
                usize::from(self.pending_local.is_some() || self.stranded_collective)
            }

            fn submit_step(
                &mut self,
                graph_index: usize,
                uploads: &[Upload<'_>],
                _requires_empty_queue: bool,
                _blocks_following: bool,
            ) -> Result<Option<Fence>> {
                let fence = Fence(self.next_fence);
                self.next_fence += 1;
                let graph = &self.manifest.graphs[graph_index];
                let class = self.manifest.collective_class(graph);
                if class == CollectiveClass::RankLocal {
                    // Complete Init synchronously so the rank reaches the first collective wave.
                    let cap = self.manifest.request_capacity();
                    let mut records = vec![CompletionRecord::default(); cap];
                    let adm_slots: Vec<i32> = uploads
                        .iter()
                        .find(|u| u.buffer == "admission_slots" && u.offset == 0)
                        .map(|u| {
                            u.bytes
                                .chunks_exact(4)
                                .map(|c| i32::from_le_bytes(c.try_into().unwrap()))
                                .collect()
                        })
                        .unwrap_or_default();
                    let adm_gens: Vec<i64> = uploads
                        .iter()
                        .find(|u| u.buffer == "admission_generations" && u.offset == 0)
                        .map(|u| {
                            u.bytes
                                .chunks_exact(8)
                                .map(|c| i64::from_le_bytes(c.try_into().unwrap()))
                                .collect()
                        })
                        .unwrap_or_default();
                    let live_rows = uploads
                        .iter()
                        .find(|u| u.buffer == "admission_count" && u.offset == 0)
                        .map(|u| i32::from_le_bytes(u.bytes[..4].try_into().unwrap()).max(0) as usize)
                        .unwrap_or(0);
                    for row in 0..live_rows {
                        let slot = adm_slots[row] as usize;
                        records[slot] = CompletionRecord {
                            generation: adm_gens[row],
                            submission_sequence: fence.0 as i64,
                            consumed_tokens: 0,
                            generated_tokens: 0,
                            token_id: -1,
                            status: 1,
                            ..Default::default()
                        };
                    }
                    self.pending_local = Some(FrameCompletion {
                        fence,
                        graph_index,
                        timing: ExecutionTiming {
                            gpu_ns: [None; 16],
                            readiness: None,
                            wall_ns: 1_000,
                            queued: false,
                        },
                        records: records.into(),
                        logprobs: None,
                        prompt_logprobs: None,
                        proposal_confidence: None,
                        speculative_survival: None,
                    });
                } else {
                    // Collective launch never completes because `fail_rank` never submits it.
                    self.stranded_collective = true;
                }
                Ok(Some(fence))
            }

            fn poll(&mut self) -> Result<Option<FrameCompletion>> {
                if let Some(local) = self.pending_local.take() {
                    return Ok(Some(local));
                }
                if self.stranded_collective && !self.tripped_barrier {
                    self.tripped_barrier = true;
                    self.in_poll_barrier.wait();
                }
                Ok(None)
            }

            fn park(&self) -> bool {
                false
            }
        }

        let (config, manifest, frontend) = dp_ep_test_config_and_manifest();
        let config = Arc::new(config);
        let frontend = Arc::new(frontend);
        let catalog = DpEpCatalog::from_manifest(&manifest, config.parallelism).unwrap();
        let coordinator = Arc::new(DpEpCoordinator::new(catalog));
        let router = Arc::new(DpRouter::new(4, config.limits.max_active));
        let metrics = Arc::new(super::super::super::metrics::Metrics::new(
            config.limits.pages * 4,
            config.contract.cache.page_tokens,
            config.decode_weight_bytes,
            config.completion_token_capacity,
        ));
        let fleet_metrics = Arc::new(DpEpFleetMetrics::new(metrics.clone(), 4));
        let stop = Arc::new(AtomicBool::new(false));
        let in_poll_barrier = Arc::new(Barrier::new(4));

        // Pick a prompt whose routed rank != fail_rank (rank 2) so rank 2 fails inside
        // execute_zero_live -> next_fence() while the active rank + 2 idle peers are all
        // blocked inside poll_until_fence on the collective wave.
        let mut prompt_tokens = vec![65u32; 80];
        let fail_rank = 2usize;
        let (active_rank, guard) = loop {
            let (r, g) = router.route(&prompt_tokens);
            if r != fail_rank {
                break (r, g);
            }
            drop(g);
            prompt_tokens[0] += 1;
        };

        let mut senders = Vec::new();
        let mut threads = Vec::new();
        for rank in 0..4 {
            let (tx, rx) = mpsc::sync_channel::<Vec<Incoming>>(16);
            senders.push(tx);
            let cfg = config.clone();
            let fe = frontend.clone();
            let st = stop.clone();
            let m = metrics.clone();
            let fm = fleet_metrics.clone();
            let coord = coordinator.clone();
            let man = manifest.clone();
            let barrier = in_poll_barrier.clone();
            threads.push(thread::spawn(move || {
                let scheduler =
                    configure_scheduler(&cfg, &man, PolicyConfig::default()).unwrap();
                let mut worker = new_dp_ep_worker(&cfg, &fe, &st, &m, scheduler, rx, 16);
                worker.inputs = Some(crate::model::Inputs::new(&cfg, &man).unwrap());
                let mut backend = PreSubmitFailBackend {
                    rank,
                    fail_rank,
                    manifest: man,
                    next_fence: 1,
                    pending_local: None,
                    stranded_collective: false,
                    in_poll_barrier: barrier,
                    tripped_barrier: false,
                };
                let res = run_dp_ep_rank(rank, &mut worker, &mut backend, &coord, &fm);
                if let Err(err) = &res {
                    coord.abort(err.clone());
                }
                (rank, res.is_err(), backend.outstanding())
            }));
        }

        let p = plain_prompt(prompt_tokens, 4, None);
        let (inc, _gen_stream) = make_incoming(p, metrics.clone(), guard);
        senders[active_rank].send(vec![inc]).unwrap();
        coordinator.wake_all();

        let mut results = Vec::new();
        for handle in threads {
            results.push(handle.join().unwrap());
        }
        drop(senders);
        assert!(coordinator.is_aborted().is_some());
        for (rank, failed, outstanding) in results {
            assert!(failed, "rank {rank} must unwind with error on peer abort");
            if rank == fail_rank {
                assert_eq!(
                    outstanding, 0,
                    "failing rank must exit before submitting the collective"
                );
            } else {
                assert_eq!(
                    outstanding, 1,
                    "peer rank {rank} blocked in poll() must preserve outstanding > 0 for abandon()"
                );
            }
        }
    }

    #[test]
    fn dp4_ep4_startup_tuning_peer_abort_abandons_and_partial_spawn_joins_threads() {
        struct MockStartup {
            tuning_graphs: Vec<usize>,
            fail_graph: Option<usize>,
            abandoned: bool,
            closed: bool,
        }

        impl StartupBackend for MockStartup {
            fn referenced_tuning_graphs(&self) -> Vec<usize> {
                self.tuning_graphs.clone()
            }

            fn run_tuning_graph(&mut self, index: usize) -> Result<()> {
                if self.fail_graph == Some(index) {
                    return Err("injected startup tuning failure".into());
                }
                Ok(())
            }

            fn finish_startup(&mut self) -> Result<()> {
                Ok(())
            }

            fn outstanding(&self) -> usize {
                0
            }

            fn close(&mut self) -> Shutdown {
                self.closed = true;
                Shutdown {
                    drained: true,
                    error: None,
                }
            }

            fn abandon(&mut self, error: Error) -> Shutdown {
                self.abandoned = true;
                Shutdown {
                    drained: false,
                    error: Some(error),
                }
            }
        }

        let (config, manifest, _frontend) = dp_ep_test_config_and_manifest();
        let catalog = DpEpCatalog::from_manifest(&manifest, config.parallelism).unwrap();

        // 1a. Pre-tuning abort (before barrier 0 releases, e.g. peer failed new_unstarted)
        //     must close cleanly (drained == true) because no GPU tuning work launched.
        let pre_coord = Arc::new(DpEpCoordinator::new(catalog.clone()));
        pre_coord.abort("peer failed before tuning barrier".into());
        let mut pre_exec = MockStartup {
            tuning_graphs: vec![0, 1],
            fail_graph: None,
            abandoned: false,
            closed: false,
        };
        let pre_shutdown = run_dp_ep_startup_tuning(0, &mut pre_exec, &pre_coord).unwrap_err();
        assert!(pre_shutdown.drained);
        assert!(pre_exec.closed && !pre_exec.abandoned);

        // 1b. Startup tuning failure on rank 2 after the pre-tuning barrier must cause every
        //     rank to abandon (drained == false) rather than calling close().
        let tuning_coord = Arc::new(DpEpCoordinator::new(catalog.clone()));
        let mut tuning_threads = Vec::new();
        for rank in 0..4 {
            let coord = tuning_coord.clone();
            tuning_threads.push(thread::spawn(move || {
                let mut exec = MockStartup {
                    tuning_graphs: vec![0, 1],
                    fail_graph: (rank == 2).then_some(0),
                    abandoned: false,
                    closed: false,
                };
                let shutdown = run_dp_ep_startup_tuning(rank, &mut exec, &coord).unwrap_err();
                (rank, shutdown.drained, exec.abandoned, exec.closed)
            }));
        }
        for handle in tuning_threads {
            let (rank, drained, abandoned, closed) = handle.join().unwrap();
            assert!(!drained, "rank {rank} must report drained=false on tuning abort");
            assert!(abandoned, "rank {rank} must abandon on startup tuning peer abort");
            assert!(!closed, "rank {rank} must not close() on startup tuning peer abort");
        }

        // 2. Partial spawn failure at rank 2 must abort, join ranks 0..2, and aggregate
        //    drained = false when any already-spawned thread reports drained = false.
        for rank1_drained in [false, true] {
            let coord = Arc::new(DpEpCoordinator::new(catalog.clone()));
            let stop = Arc::new(AtomicBool::new(false));
            let joined_count = Arc::new(AtomicUsize::new(0));
            let err = spawn_rank_threads(
                vec![0usize, 1, 2, 3],
                &stop,
                &coord,
                |rank, _| {
                    if rank == 2 {
                        return Err(std::io::Error::other("simulated thread spawn exhaustion"));
                    }
                    let c = coord.clone();
                    let s = stop.clone();
                    let joined = joined_count.clone();
                    let drained = if rank == 1 { rank1_drained } else { true };
                    thread::Builder::new()
                        .name(format!("test-dpep-spawn-r{rank}"))
                        .spawn(move || {
                            let abort_err = c.startup_barrier(rank).unwrap_err();
                            assert!(s.load(Ordering::Acquire));
                            joined.fetch_add(1, Ordering::AcqRel);
                            Shutdown {
                                drained,
                                error: Some(abort_err),
                            }
                        })
                },
            )
            .unwrap_err();
            assert_eq!(
                joined_count.load(Ordering::Acquire),
                2,
                "both already-spawned rank threads must be joined before returning StartFailure"
            );
            assert!(stop.load(Ordering::Acquire));
            assert!(coord.is_aborted().is_some());
            assert_eq!(err.drained, rank1_drained);
        }
    }

    #[test]
    fn dp4_ep4_generate_many_is_atomic_on_full_and_disconnected_rank_channel() {
        let (config, manifest, _frontend) = dp_ep_test_config_and_manifest();
        let catalog = DpEpCatalog::from_manifest(&manifest, config.parallelism).unwrap();
        let coordinator = Arc::new(DpEpCoordinator::new(catalog));
        let router = Arc::new(DpRouter::new(4, config.limits.max_active));
        let metrics = Arc::new(super::super::super::metrics::Metrics::new(
            config.limits.pages * 4,
            config.contract.cache.page_tokens,
            config.decode_weight_bytes,
            config.completion_token_capacity,
        ));
        let mut senders = Vec::new();
        let mut receivers = Vec::new();
        for _ in 0..4 {
            let (tx, rx) = mpsc::sync_channel::<Vec<Incoming>>(1);
            senders.push(tx);
            receivers.push(rx);
        }
        let capacity = Arc::new(tokio::sync::Semaphore::new(16));
        let runtime = ModelRuntime {
            ingress: RuntimeIngress::DpEp {
                senders,
                router: router.clone(),
                coordinator: coordinator.clone(),
                dual_ingress: None,
            },
            stop: Arc::new(AtomicBool::new(false)),
            healthy: Arc::new(AtomicBool::new(true)),
            config: Arc::new(config),
            event_capacity: 16,
            input_store: None,
            admin_tx: disabled_dp_ep_admin_tx(),
            sleep_controller: Arc::new(Mutex::new(None)),
            sleep_state: Arc::new(Mutex::new(crate::execution::SleepStatus::default())),
            sleep_transitioning: Arc::new(AtomicBool::new(false)),
            capacity: capacity.clone(),
            threads: Mutex::new(Vec::new()),
            shutdown: Mutex::new(Some(Shutdown {
                drained: true,
                error: None,
            })),
            finished: Arc::new((Mutex::new(true), Condvar::new())),
            metrics,
        };

        // 1. Atomic multi-choice submit delivers the entire group in one message to one rank.
        let make_group = || {
            vec![
                plain_prompt(vec![65; 16], 4, None),
                plain_prompt(vec![65; 16], 4, None),
                plain_prompt(vec![65; 16], 4, None),
            ]
        };
        let gens = runtime.generate_many(make_group()).unwrap();
        assert_eq!(gens.len(), 3);
        assert_eq!(capacity.available_permits(), 13);
        let loads_after_ok = router.loads();
        let chosen = loads_after_ok
            .iter()
            .position(|&l| l == 3)
            .expect("all 3 choices route atomically to one rank");
        assert_eq!(loads_after_ok.iter().sum::<usize>(), 3);

        // 2. Fill the remaining 3 rank channels with 1 item each so every rank channel is full,
        //    then verify a 3-choice generate_many fails with Capacity and ZERO partial mutation.
        let mut fillers = Vec::new();
        for r in 0..4 {
            if r == chosen {
                continue;
            }
            let mut tok = vec![66 + r as u32; 16];
            while {
                let (cand, g) = router.route(&tok);
                drop(g);
                cand != r
            } {
                tok[0] += 1;
            }
            fillers.push(runtime.generate(plain_prompt(tok, 4, None)).unwrap());
        }
        let loads_before_full = router.loads();
        let permits_before_full = capacity.available_permits();
        let err = runtime
            .generate_many(make_group())
            .err()
            .expect("full rank channel must reject multi-choice submission");
        assert!(
            matches!(err, Error::Admission(crate::AdmissionError::Capacity(_))),
            "unexpected error kind: {err}"
        );
        assert_eq!(
            router.loads(),
            loads_before_full,
            "rejected multi-choice submission must not leak RankLoadGuard occupancy"
        );
        assert_eq!(
            capacity.available_permits(),
            permits_before_full,
            "rejected multi-choice submission must restore all semaphore permits"
        );

        // Drain the 4 queued messages and verify exact expected sizes (3 on chosen, 1 on peers).
        for (r, rx) in receivers.iter().enumerate() {
            let batch = rx.try_recv().unwrap();
            assert_eq!(batch.len(), if r == chosen { 3 } else { 1 });
            assert!(
                rx.try_recv().is_err(),
                "no partial items may leak into rank {r} channel after rejected submit"
            );
        }
        drop(gens);
        drop(fillers);
        assert_eq!(router.loads(), vec![0, 0, 0, 0]);
        assert_eq!(capacity.available_permits(), 16);

        // 3. Disconnecting all rank receivers rejects multi-choice submission atomically with
        //    Unavailable and zero leaked load or permits.
        drop(receivers);
        let disc = runtime
            .generate_many(make_group())
            .err()
            .expect("disconnected rank channel must reject multi-choice submission");
        assert!(
            matches!(
                disc,
                Error::Admission(crate::AdmissionError::Unavailable(_))
            ),
            "unexpected error kind: {disc}"
        );
        assert_eq!(router.loads(), vec![0, 0, 0, 0]);
        assert_eq!(capacity.available_permits(), 16);
    }

    #[test]
    fn dp4_ep4_rejects_sleep_wake_and_cache_reset_as_unsupported_feature() {
        let (config, manifest, _frontend) = dp_ep_test_config_and_manifest();
        let catalog = DpEpCatalog::from_manifest(&manifest, config.parallelism).unwrap();
        let coordinator = Arc::new(DpEpCoordinator::new(catalog));
        let router = Arc::new(DpRouter::new(4, config.limits.max_active));
        let metrics = Arc::new(super::super::super::metrics::Metrics::new(
            config.limits.pages * 4,
            config.contract.cache.page_tokens,
            config.decode_weight_bytes,
            config.completion_token_capacity,
        ));
        let mut senders = Vec::new();
        let mut _receivers = Vec::new();
        for _ in 0..4 {
            let (tx, rx) = mpsc::sync_channel(1);
            senders.push(tx);
            _receivers.push(rx);
        }
        let runtime = ModelRuntime {
            ingress: RuntimeIngress::DpEp {
                senders,
                router,
                coordinator,
                dual_ingress: None,
            },
            stop: Arc::new(AtomicBool::new(false)),
            healthy: Arc::new(AtomicBool::new(true)),
            config: Arc::new(config),
            event_capacity: 16,
            input_store: None,
            admin_tx: disabled_dp_ep_admin_tx(),
            sleep_controller: Arc::new(Mutex::new(None)),
            sleep_state: Arc::new(Mutex::new(crate::execution::SleepStatus::default())),
            sleep_transitioning: Arc::new(AtomicBool::new(false)),
            capacity: Arc::new(tokio::sync::Semaphore::new(16)),
            threads: Mutex::new(Vec::new()),
            shutdown: Mutex::new(Some(Shutdown {
                drained: true,
                error: None,
            })),
            finished: Arc::new((Mutex::new(true), Condvar::new())),
            metrics,
        };
        assert!(runtime.healthy());
        assert!(!runtime.sleep_status().is_sleeping);
        assert!(matches!(
            runtime.validate_sleep(crate::execution::SleepLevel::Level1),
            Err(Error::Admission(crate::AdmissionError::Feature(_)))
        ));
        assert!(matches!(
            runtime.sleep(crate::execution::SleepLevel::Level1, Duration::from_secs(1)),
            Err(Error::Admission(crate::AdmissionError::Feature(_)))
        ));
        assert!(matches!(
            runtime.wake_up(),
            Err(Error::Admission(crate::AdmissionError::Feature(_)))
        ));
        assert!(matches!(
            runtime.reset_cache(),
            Err(Error::Admission(crate::AdmissionError::Feature(_)))
        ));
        assert!(runtime.healthy());
    }

    #[test]
    fn dp4_ep4_rejects_prompt_logprobs_at_admission_without_partial_mutation() {
        let (config, manifest, _frontend) = dp_ep_test_config_and_manifest();
        let catalog = DpEpCatalog::from_manifest(&manifest, config.parallelism).unwrap();
        let coordinator = Arc::new(DpEpCoordinator::new(catalog));
        let router = Arc::new(DpRouter::new(4, config.limits.max_active));
        let metrics = Arc::new(super::super::super::metrics::Metrics::new(
            config.limits.pages * 4,
            config.contract.cache.page_tokens,
            config.decode_weight_bytes,
            config.completion_token_capacity,
        ));
        let mut senders = Vec::new();
        let mut receivers = Vec::new();
        for _ in 0..4 {
            let (tx, rx) = mpsc::sync_channel::<Vec<Incoming>>(2);
            senders.push(tx);
            receivers.push(rx);
        }
        let capacity = Arc::new(tokio::sync::Semaphore::new(16));
        let runtime = ModelRuntime {
            ingress: RuntimeIngress::DpEp {
                senders,
                router: router.clone(),
                coordinator,
                dual_ingress: None,
            },
            stop: Arc::new(AtomicBool::new(false)),
            healthy: Arc::new(AtomicBool::new(true)),
            config: Arc::new(config),
            event_capacity: 16,
            input_store: None,
            admin_tx: disabled_dp_ep_admin_tx(),
            sleep_controller: Arc::new(Mutex::new(None)),
            sleep_state: Arc::new(Mutex::new(crate::execution::SleepStatus::default())),
            sleep_transitioning: Arc::new(AtomicBool::new(false)),
            capacity: capacity.clone(),
            threads: Mutex::new(Vec::new()),
            shutdown: Mutex::new(Some(Shutdown {
                drained: true,
                error: None,
            })),
            finished: Arc::new((Mutex::new(true), Condvar::new())),
            metrics,
        };
        let mut scored = plain_prompt(vec![65; 16], 4, None);
        scored.prompt_logprobs = true;
        let err = runtime
            .generate_many(vec![plain_prompt(vec![65; 16], 4, None), scored])
            .err()
            .expect("DP-EP admission must reject prompt_logprobs");
        assert!(
            matches!(err, Error::Admission(crate::AdmissionError::Feature(_))),
            "expected AdmissionError::Feature, got: {err}"
        );
        assert_eq!(router.loads(), vec![0, 0, 0, 0]);
        assert_eq!(capacity.available_permits(), 16);
        for rx in &receivers {
            assert!(rx.try_recv().is_err());
        }
        // Direct validate_prompt rejects prompt_logprobs on DP-EP configs as well.
        let mut direct_scored = plain_prompt(vec![65; 16], 4, None);
        direct_scored.prompt_logprobs = true;
        assert!(matches!(
            crate::model::admission::validate_prompt(&runtime.config, &direct_scored),
            Err(Error::Admission(crate::AdmissionError::Feature(_)))
        ));
    }

    #[test]
    fn dp4_ep4_startup_readiness_preserves_false_health_on_immediate_post_ready_exit() {
        let (config, manifest, _frontend) = dp_ep_test_config_and_manifest();
        let catalog = DpEpCatalog::from_manifest(&manifest, config.parallelism).unwrap();

        // Case 1: Rank 0 passes the final readiness barrier (which publishes healthy = true
        // under the coordinator lock), sends Ok(()), then immediately exits and clears
        // healthy = false BEFORE collect_startup_readiness finishes reading ready_rxs.
        // healthy must remain false (never overwritten back to true).
        let coordinator = Arc::new(DpEpCoordinator::new(catalog.clone()));
        let stop = Arc::new(AtomicBool::new(false));
        let healthy = Arc::new(AtomicBool::new(false));
        let rank0_exited = Arc::new((Mutex::new(false), Condvar::new()));
        let (ready_tx, ready_rx) = mpsc::channel::<(usize, Result<()>)>();
        let rank_inputs: Vec<_> = (0..4).map(|_| ready_tx.clone()).collect();
        drop(ready_tx);
        let threads = spawn_rank_threads(rank_inputs, &stop, &coordinator, |rank, ready_tx| {
            let c = Arc::clone(&coordinator);
            let h = Arc::clone(&healthy);
            let exited = Arc::clone(&rank0_exited);
            thread::Builder::new()
                .name(format!("test-dpep-health-r{rank}"))
                .spawn(move || {
                    c.startup_barrier_with_release(rank, || {
                        h.store(true, Ordering::Release);
                    })
                    .unwrap();
                    assert!(
                        h.load(Ordering::Acquire) || *exited.0.lock().unwrap(),
                        "healthy must be true before rank 0 exits"
                    );
                    if rank == 0 {
                        let _ = ready_tx.send((rank, Ok(())));
                        h.store(false, Ordering::Release);
                        *exited.0.lock().unwrap() = true;
                        exited.1.notify_all();
                        return Shutdown {
                            drained: true,
                            error: Some("immediate post-ready exit".into()),
                        };
                    }
                    // Delay peer ready_tx until rank 0 has already exited and cleared healthy.
                    let mut done = exited.0.lock().unwrap();
                    while !*done {
                        done = exited.1.wait(done).unwrap();
                    }
                    let _ = ready_tx.send((rank, Ok(())));
                    Shutdown {
                        drained: true,
                        error: None,
                    }
                })
        })
        .unwrap();
        let threads = collect_startup_readiness(4, ready_rx, &stop, &coordinator, threads).unwrap();
        assert!(
            !healthy.load(Ordering::Acquire),
            "collect_startup_readiness must not overwrite false health after immediate rank exit"
        );
        for t in threads {
            let _ = t.join().unwrap();
        }

        // Case 2: All 4 ranks stay alive past readiness -> healthy is true immediately when
        // collect_startup_readiness returns, and clears to false only after ranks exit.
        let coordinator2 = Arc::new(DpEpCoordinator::new(catalog));
        let stop2 = Arc::new(AtomicBool::new(false));
        let healthy2 = Arc::new(AtomicBool::new(false));
        let release_exit = Arc::new(std::sync::Barrier::new(5));
        let (ready_tx2, ready_rx2) = mpsc::channel::<(usize, Result<()>)>();
        let rank_inputs2: Vec<_> = (0..4).map(|_| ready_tx2.clone()).collect();
        drop(ready_tx2);
        let threads2 =
            spawn_rank_threads(rank_inputs2, &stop2, &coordinator2, |rank, ready_tx| {
                let c = Arc::clone(&coordinator2);
                let h = Arc::clone(&healthy2);
                let gate = Arc::clone(&release_exit);
                thread::Builder::new()
                    .name(format!("test-dpep-health-ok-r{rank}"))
                    .spawn(move || {
                        c.startup_barrier_with_release(rank, || {
                            h.store(true, Ordering::Release);
                        })
                        .unwrap();
                        let _ = ready_tx.send((rank, Ok(())));
                        gate.wait();
                        h.store(false, Ordering::Release);
                        Shutdown {
                            drained: true,
                            error: None,
                        }
                    })
            })
            .unwrap();
        let threads2 =
            collect_startup_readiness(4, ready_rx2, &stop2, &coordinator2, threads2).unwrap();
        assert!(healthy2.load(Ordering::Acquire));
        release_exit.wait();
        for t in threads2 {
            let _ = t.join().unwrap();
        }
        assert!(!healthy2.load(Ordering::Acquire));
    }

    #[test]
    fn dp4_ep4_start_rejects_host_hashed_engram_and_pre_submit_checks_abort() {
        let (config, mut manifest, frontend) = dp_ep_test_config_and_manifest();
        let host_hashed = crate::engram::Table {
            planes: crate::engram::Planes::single(crate::engram::Plane::single(0, 0, 64, 64)),
            partition: None,
            heads: 1,
            weights: "engram_w".into(),
            scales: None,
            hashes: "engram_h".into(),
            event: "engram_e".into(),
            request: None,
            prefetch: None,
        };
        let shared = crate::engram::Shared::layout_fixture(
            crate::engram::Index {
                tables: vec![host_hashed],
            },
            1,
        );
        manifest.engram = Some(crate::engram::Binding {
            shared,
            rank: 0,
            events: vec![0],
        });
        let peers = vec![manifest.clone(), manifest.clone(), manifest.clone()];
        let err = unsafe {
            start_dp_ep_runtime(
                manifest,
                config.clone(),
                8,
                8,
                Arc::new(frontend),
                Some(RankPeers::Threads(peers)),
                PolicyConfig::default(),
            )
        }
        .err()
        .expect("host-hashed Engram table must be rejected at DP-EP startup");
        assert!(
            format!("{err:?}").contains("host-hashed Engram"),
            "unexpected error: {err:?}"
        );

        // Pre-submit abort check avoids invoking backend.submit when a peer already aborted.
        let (cfg2, m2, fe2) = dp_ep_test_config_and_manifest();
        let catalog = DpEpCatalog::from_manifest(&m2, cfg2.parallelism).unwrap();
        let coord = DpEpCoordinator::new(catalog);
        coord.abort("peer aborted before submit".into());
        let metrics = super::super::super::metrics::Metrics::new(
            cfg2.limits.pages,
            cfg2.contract.cache.page_tokens,
            cfg2.decode_weight_bytes,
            cfg2.completion_token_capacity,
        );
        let stop = AtomicBool::new(false);
        let (_tx, rx) = mpsc::sync_channel(4);
        let scheduler = configure_scheduler(&cfg2, &m2, PolicyConfig::default()).unwrap();
        let mut worker = new_dp_ep_worker(&cfg2, &fe2, &stop, &metrics, scheduler, rx, 4);
        let mut inputs = crate::model::Inputs::new(&cfg2, &m2).unwrap();
        let decode_idx = m2
            .graphs
            .iter()
            .position(|g| g.kind == GraphKind::Speculative || g.kind == GraphKind::Decode)
            .unwrap();
        inputs.pack_zero_live(decode_idx, &cfg2).unwrap();
        worker.inputs = Some(inputs);
        struct CountingBackend {
            manifest: ExecutionManifest,
            submits: usize,
        }
        impl RankBackend for CountingBackend {
            fn manifest(&self) -> &ExecutionManifest {
                &self.manifest
            }
            fn next_fence(&self) -> Result<Fence> {
                Ok(Fence(1))
            }
            fn submit_step(
                &mut self,
                _graph_index: usize,
                _uploads: &[Upload<'_>],
                _requires_empty_queue: bool,
                _blocks_following: bool,
            ) -> Result<Option<Fence>> {
                self.submits += 1;
                Ok(Some(Fence(1)))
            }
            fn poll(&mut self) -> Result<Option<FrameCompletion>> {
                Ok(None)
            }
            fn outstanding(&self) -> usize {
                0
            }
            fn park(&self) -> bool {
                false
            }
        }
        let mut backend = CountingBackend {
            manifest: m2,
            submits: 0,
        };
        let sub_err = submit_staged_backend(
            &worker,
            &mut backend,
            &coord,
            decode_idx,
            None,
            Fence(1),
            true,
            true,
            false,
        )
        .unwrap_err();
        assert!(sub_err.to_string().contains("peer aborted before submit"));
        assert_eq!(backend.submits, 0);
    }

    #[test]
    fn dp4_ep4_start_rejects_mismatched_tuning_graphs_and_persistent_workers() {
        let (config, manifest, frontend) = dp_ep_test_config_and_manifest();
        let frontend = Arc::new(frontend);

        let add_tuning = |m: &mut ExecutionManifest| {
            let next_addr = m
                .buffers
                .iter()
                .map(|b| b.address + b.nbytes)
                .max()
                .unwrap_or(0x10000)
                .next_multiple_of(64);
            m.buffers.push(crate::execution::BufferDescriptor {
                name: "tune_out".into(),
                address: next_addr,
                nbytes: 16,
                dtype: crate::execution::Dtype::Uint8,
                shape: vec![16],
                strides: vec![1],
            });
            m.buffers.push(crate::execution::BufferDescriptor {
                name: "tune_status".into(),
                address: next_addr + 64,
                nbytes: 4,
                dtype: crate::execution::Dtype::Int32,
                shape: vec![1],
                strides: vec![1],
            });
            m.tuning_graphs.push(crate::execution::TuningGraphDescriptor {
                name: "tune0".into(),
                handle: 0x9999,
                outputs: vec!["tune_out".into()],
                status_buffer: "tune_status".into(),
            });
        };

        // 1. Mismatched tuning_graphs across ranks must fail before thread launch.
        let mut peer_diff_tuning = manifest.clone();
        add_tuning(&mut peer_diff_tuning);
        let err = unsafe {
            start_dp_ep_runtime(
                manifest.clone(),
                config.clone(),
                8,
                8,
                frontend.clone(),
                Some(RankPeers::Threads(vec![
                    manifest.clone(),
                    peer_diff_tuning,
                    manifest.clone(),
                ])),
                PolicyConfig::default(),
            )
        }
        .err()
        .expect("mismatched tuning_graphs must be rejected");
        assert!(err.drained);
        assert!(
            err.message.to_string().contains("tuning"),
            "expected tuning parity error, got: {}",
            err.message
        );

        // 2. Mismatched tuning graph schema (`status_buffer`) across ranks must fail before thread launch.
        let mut with_tuning = manifest.clone();
        add_tuning(&mut with_tuning);
        let mut peer_diff_status = with_tuning.clone();
        peer_diff_status.buffers.last_mut().unwrap().name = "tune_status_alt".into();
        peer_diff_status.tuning_graphs[0].status_buffer = "tune_status_alt".into();
        let err = unsafe {
            start_dp_ep_runtime(
                with_tuning.clone(),
                config.clone(),
                8,
                8,
                frontend.clone(),
                Some(RankPeers::Threads(vec![
                    with_tuning.clone(),
                    peer_diff_status,
                    with_tuning,
                ])),
                PolicyConfig::default(),
            )
        }
        .err()
        .expect("mismatched tuning graph schema must be rejected");
        assert!(err.drained);
        assert!(
            err.message.to_string().contains("tuning"),
            "expected tuning parity error, got: {}",
            err.message
        );

        // 3. Persistent workers must be rejected on multi-rank DP-EP cores.
        let mut with_pw = manifest.clone();
        with_pw
            .persistent_workers
            .push(crate::execution::PersistentWorkerDescriptor {
                worker_sm_count: 1,
                graph: "pw0".into(),
                handle: 0x8888,
                stop_flag_allocation: "pw_stop".into(),
                stop_flag_offset: 0,
                stop_flag_address: 0x20000,
                metrics_allocation: None,
                metrics_offset: 0,
                metrics_address: 0,
                metrics_count: 0,
                control: None,
            });
        let err = unsafe {
            start_dp_ep_runtime(
                with_pw.clone(),
                config,
                8,
                8,
                frontend,
                Some(RankPeers::Threads(vec![
                    with_pw.clone(),
                    with_pw.clone(),
                    with_pw,
                ])),
                PolicyConfig::default(),
            )
        }
        .err()
        .expect("persistent workers must be rejected on multi-rank DP-EP cores");
        assert!(err.drained);
        assert!(
            err.message.to_string().contains("persistent worker"),
            "expected persistent worker rejection, got: {}",
            err.message
        );
    }

    #[test]
    fn dp4_ep4_startup_readiness_aborts_promptly_when_rank0_or_peer_exits_early() {
        let (config, manifest, _frontend) = dp_ep_test_config_and_manifest();
        let catalog = DpEpCatalog::from_manifest(&manifest, config.parallelism).unwrap();

        // 1. Direct readiness collector test: an error from rank 0 OR peer rank 3 immediately
        //    triggers abort_and_join_startup without blocking on sibling ranks stuck in a barrier.
        for failing_rank in [0usize, 3usize] {
            let coordinator = Arc::new(DpEpCoordinator::new(catalog.clone()));
            let stop = Arc::new(AtomicBool::new(false));
            let (ready_tx, ready_rx) = mpsc::channel::<(usize, Result<()>)>();
            let rank_inputs: Vec<_> = (0..4).map(|_| ready_tx.clone()).collect();
            drop(ready_tx);
            let threads = spawn_rank_threads(rank_inputs, &stop, &coordinator, |rank, ready_tx| {
                let c = Arc::clone(&coordinator);
                thread::Builder::new()
                    .name(format!("test-dpep-early-exit-r{rank}"))
                    .spawn(move || {
                        if rank == failing_rank {
                            let err = Error::execution(
                                ExecutionError::Worker,
                                format!("rank {rank} failed before readiness"),
                            );
                            let _ = ready_tx.send((rank, Err(err.clone())));
                            return Shutdown {
                                drained: true,
                                error: Some(err),
                            };
                        }
                        if let Err(err) = c.startup_barrier(rank) {
                            let _ = ready_tx.send((rank, Err(err.clone())));
                            return Shutdown {
                                drained: true,
                                error: Some(err),
                            };
                        }
                        let _ = ready_tx.send((rank, Ok(())));
                        Shutdown {
                            drained: true,
                            error: None,
                        }
                    })
            })
            .unwrap();

            let (done_tx, done_rx) = mpsc::channel();
            let c_wait = Arc::clone(&coordinator);
            let s_wait = Arc::clone(&stop);
            let collector = thread::spawn(move || {
                let res = collect_startup_readiness(4, ready_rx, &s_wait, &c_wait, threads);
                let _ = done_tx.send(res.err().map(|f| (f.drained, f.message.to_string())));
            });
            match done_rx.recv_timeout(Duration::from_secs(2)) {
                Ok(Some((drained, msg))) => {
                    collector.join().unwrap();
                    assert!(drained);
                    assert!(msg.contains("failed before readiness"), "{msg}");
                }
                other => {
                    stop.store(true, Ordering::Release);
                    coordinator.abort("watchdog timeout".into());
                    let _ = collector.join();
                    panic!(
                        "collect_startup_readiness deadlocked or succeeded when rank {failing_rank} failed: {other:?}"
                    );
                }
            }
        }

        // 2. Full `run_dp_ep_startup_phase` panic tests across all three pre-readiness stages:
        //    - PreCreate: panic before backend exists -> drained == true
        //    - DuringTuning: panic after tuning barrier 0 released -> drained == false (abandoned!)
        //    - DuringSetup: panic after finish_startup (simulating ImagePreparation::new panic) -> drained == true
        #[derive(Clone, Copy)]
        enum PanicStage {
            PreCreate,
            DuringTuning,
            DuringSetup,
        }
        struct PanicMockStartup {
            tuning: Vec<usize>,
            panic_in_tuning: bool,
            closed: Arc<std::sync::atomic::AtomicUsize>,
            abandoned: Arc<std::sync::atomic::AtomicUsize>,
        }
        impl StartupBackend for PanicMockStartup {
            fn referenced_tuning_graphs(&self) -> Vec<usize> {
                self.tuning.clone()
            }
            fn run_tuning_graph(&mut self, _index: usize) -> Result<()> {
                if self.panic_in_tuning {
                    panic!("injected panic during startup tuning graph");
                }
                Ok(())
            }
            fn finish_startup(&mut self) -> Result<()> {
                Ok(())
            }
            fn outstanding(&self) -> usize {
                0
            }
            fn close(&mut self) -> Shutdown {
                self.closed.fetch_add(1, Ordering::AcqRel);
                Shutdown {
                    drained: true,
                    error: None,
                }
            }
            fn abandon(&mut self, error: Error) -> Shutdown {
                self.abandoned.fetch_add(1, Ordering::AcqRel);
                Shutdown {
                    drained: false,
                    error: Some(error),
                }
            }
        }

        for stage in [
            PanicStage::PreCreate,
            PanicStage::DuringTuning,
            PanicStage::DuringSetup,
        ] {
            for panic_rank in [0usize, 3usize] {
                let coordinator = Arc::new(DpEpCoordinator::new(catalog.clone()));
                let stop = Arc::new(AtomicBool::new(false));
                let healthy = Arc::new(AtomicBool::new(false));
                let closed = Arc::new(std::sync::atomic::AtomicUsize::new(0));
                let abandoned = Arc::new(std::sync::atomic::AtomicUsize::new(0));
                let (ready_tx, ready_rx) = mpsc::channel::<(usize, Result<()>)>();
                let rank_inputs: Vec<_> = (0..4).map(|_| ready_tx.clone()).collect();
                drop(ready_tx);
                let tuning = if matches!(stage, PanicStage::DuringTuning) {
                    vec![0]
                } else {
                    vec![]
                };
                let threads =
                    spawn_rank_threads(rank_inputs, &stop, &coordinator, |rank, ready_tx| {
                        let c = Arc::clone(&coordinator);
                        let h = Arc::clone(&healthy);
                        let cl = Arc::clone(&closed);
                        let ab = Arc::clone(&abandoned);
                        let t = tuning.clone();
                        thread::Builder::new()
                            .name(format!("test-dpep-panic-r{rank}"))
                            .spawn(move || {
                                let res = run_dp_ep_startup_phase(
                                    rank,
                                    &c,
                                    &h,
                                    &ready_tx,
                                    || {
                                        if rank == panic_rank
                                            && matches!(stage, PanicStage::PreCreate)
                                        {
                                            panic!("injected pre-create panic");
                                        }
                                        Ok(PanicMockStartup {
                                            tuning: t,
                                            panic_in_tuning: rank == panic_rank
                                                && matches!(stage, PanicStage::DuringTuning),
                                            closed: cl,
                                            abandoned: ab,
                                        })
                                    },
                                    |_exec| {
                                        if rank == panic_rank
                                            && matches!(stage, PanicStage::DuringSetup)
                                        {
                                            panic!("injected setup_worker panic");
                                        }
                                        Ok(())
                                    },
                                );
                                match res {
                                    Ok((mut exec, ())) => exec.close(),
                                    Err(shutdown) => shutdown,
                                }
                            })
                    })
                    .unwrap();

                let failure = collect_startup_readiness(4, ready_rx, &stop, &coordinator, threads)
                    .err()
                    .expect("startup panic must fail readiness");
                assert!(
                    coordinator.is_aborted().is_some(),
                    "coordinator must be aborted on startup panic"
                );
                assert!(
                    !healthy.load(Ordering::Acquire),
                    "healthy must never become true after pre-readiness panic"
                );
                match stage {
                    PanicStage::DuringTuning => {
                        assert!(
                            !failure.drained,
                            "panic after tuning barrier release must abandon (drained=false)"
                        );
                        assert_eq!(abandoned.load(Ordering::Acquire), 4);
                    }
                    PanicStage::PreCreate => {
                        assert!(failure.drained);
                        assert_eq!(abandoned.load(Ordering::Acquire), 0);
                    }
                    PanicStage::DuringSetup => {
                        assert!(failure.drained);
                        assert_eq!(closed.load(Ordering::Acquire), 4);
                        assert_eq!(abandoned.load(Ordering::Acquire), 0);
                    }
                }
            }
        }
    }

    #[test]
    fn dp4_ep4_cached_prefill_plan_and_fleet_metrics_serialization() {
        let (config, manifest, frontend) = dp_ep_test_config_and_manifest();
        let catalog = DpEpCatalog::from_manifest(&manifest, config.parallelism).unwrap();
        assert!(
            !catalog.single_prefill_indices.is_empty(),
            "precomputed single prefill indices must be populated"
        );
        assert!(
            !catalog.packed_prefill_indices.is_empty()
                || !catalog.packed_terminal_prefill_indices.is_empty(),
            "precomputed packed prefill indices must be populated"
        );

        // Verify build_rank_proposal returns a cached ScheduledPlan matching the proposed
        // prefill graph index using a single dp_ep_ready_summary snapshot.
        let metrics = Arc::new(super::super::super::metrics::Metrics::new(
            config.limits.pages * 4,
            config.contract.cache.page_tokens,
            config.decode_weight_bytes,
            config.completion_token_capacity,
        ));
        let fleet_metrics = Arc::new(DpEpFleetMetrics::new(metrics.clone(), 4));
        let stop = AtomicBool::new(false);
        let (tx, rx) = mpsc::sync_channel(8);
        let scheduler = configure_scheduler(&config, &manifest, PolicyConfig::default()).unwrap();
        let mut worker = new_dp_ep_worker(&config, &frontend, &stop, &metrics, scheduler, rx, 8);
        let router = Arc::new(DpRouter::new(4, config.limits.max_active));
        let p = plain_prompt(vec![65; 100], 8, None);
        let (_, guard) = router.route(&p.tokens);
        let (inc, _gen) = make_incoming(p, metrics.clone(), guard);
        tx.send(vec![inc]).unwrap();
        assert!(matches!(
            worker.admit().unwrap(),
            std::ops::ControlFlow::Continue(true)
        ));
        // Execute Init locally so request advances to Prefill.
        let init_plan = worker.scheduler.plan_rank_local().unwrap();
        let init_idx = crate::model::catalog::select_shape_with_drafts(
            worker.config,
            &manifest,
            init_plan.kind,
            init_plan.batch_capacity,
            init_plan.token_capacity,
            init_plan.prefill_capacity(),
            init_plan.packed_token_capacity,
            init_plan.draft_tokens,
            crate::execution::SamplingMode::General,
        )
        .unwrap();
        let fabric = Arc::new(MockEpFabric::new(4, 8192));
        let mut backend = MockRankBackend::new(0, manifest.clone(), &config, fabric, vec![]);
        let coordinator = DpEpCoordinator::new(catalog.clone());
        worker.inputs = Some(crate::model::Inputs::new(&config, &manifest).unwrap());
        execute_active_single_phase(&mut worker, &mut backend, &coordinator, init_idx, &init_plan)
            .unwrap();

        let summary = worker.scheduler.dp_ep_ready_summary();
        assert_eq!(summary.ready_prefill_lanes, 1);
        let (proposal, cached) = build_rank_proposal(&worker, &catalog, summary, 0, 0);
        let prefill = proposal.prefill.expect("expected prefill proposal");
        let (cached_idx, cached_plan) =
            cached.expect("expected cached prefill plan matching proposal");
        assert_eq!(cached_idx, prefill.graph_index);
        assert_eq!(cached_plan.lanes.len(), prefill.lanes);
        // 100-token non-deferred prompt on partial-TerminalPrefill manifest must pick standalone
        // FullMainOnly `prefill128` rather than overshooting to `terminal_prefill256`.
        let chosen_graph = catalog.graph(prefill.graph_index);
        assert_eq!(chosen_graph.kind, GraphKind::Prefill);
        assert_eq!(chosen_graph.token_capacity, 128);
        assert_eq!(
            chosen_graph.collective_class,
            crate::execution::CollectiveClass::FullMainOnly
        );

        // Paired EncoderOnly packed Prefill (`packed_prefill4x128p256`) must beat its
        // `TerminalPrefill` twin (`terminal_packed_prefill4x128p256`) on a pure encoder-only queue.
        let mut enc_manifest = manifest.clone();
        for g in &mut enc_manifest.graphs {
            if g.name == "packed_prefill4x256" || g.name == "terminal_packed_prefill4x256" {
                g.token_capacity = 128;
                g.packed_token_capacity = 256;
            }
        }
        let enc_catalog = DpEpCatalog::from_manifest(&enc_manifest, config.parallelism).unwrap();
        let (tx2, rx2) = mpsc::sync_channel(8);
        let mut worker2 = new_dp_ep_worker(
            &config,
            &frontend,
            &stop,
            &metrics,
            configure_scheduler(&config, &enc_manifest, PolicyConfig::default()).unwrap(),
            rx2,
            8,
        );
        worker2.inputs = Some(crate::model::Inputs::new(&config, &enc_manifest).unwrap());
        let mut backend2 = MockRankBackend::new(
            0,
            enc_manifest.clone(),
            &config,
            Arc::new(MockEpFabric::new(4, 8192)),
            vec![],
        );
        let enc_coordinator = DpEpCoordinator::new(enc_catalog.clone());
        let mut gens2 = Vec::new();
        for seed in 0..2u32 {
            // > prefill_chunk_size (256) + terminal_prefill_window (128) so chunk 1 stays EncoderOnly.
            let prompt: Vec<u32> = (0..450u32).map(|k| 10 + ((seed * 31 + k) % 200)).collect();
            let p2 = plain_prompt(prompt, 8, None);
            let (_, g2) = router.route(&p2.tokens);
            let (inc2, gen2) = make_incoming(p2, metrics.clone(), g2);
            gens2.push(gen2);
            tx2.send(vec![inc2]).unwrap();
        }
        assert!(matches!(
            worker2.admit().unwrap(),
            std::ops::ControlFlow::Continue(true)
        ));
        while let Some(ip) = worker2.scheduler.plan_rank_local() {
            let idx = crate::model::catalog::select_shape_with_drafts(
                worker2.config,
                &enc_manifest,
                ip.kind,
                ip.batch_capacity,
                ip.token_capacity,
                ip.prefill_capacity(),
                ip.packed_token_capacity,
                ip.draft_tokens,
                crate::execution::SamplingMode::General,
            )
            .unwrap();
            execute_active_single_phase(&mut worker2, &mut backend2, &enc_coordinator, idx, &ip)
                .unwrap();
        }
        let enc_summary = worker2.scheduler.dp_ep_ready_summary();
        assert_eq!(enc_summary.ready_encoder_prefill_lanes, 2);
        assert_eq!(enc_summary.ready_terminal_prefill_lanes, 0);
        let (enc_prop, _) = build_rank_proposal(&worker2, &enc_catalog, enc_summary, 0, 0);
        let enc_pf = enc_prop.prefill.expect("expected packed EncoderOnly prefill proposal");
        assert!(enc_pf.packed);
        assert_eq!(enc_catalog.graph(enc_pf.graph_index).kind, GraphKind::Prefill);
        assert_eq!(
            enc_catalog.graph(enc_pf.graph_index).collective_class,
            crate::execution::CollectiveClass::EncoderOnly
        );
        drop(gens2);

        // Concurrent fleet_metrics updates publish final consistent totals without losing updates.
        let mut s_active = SchedulerStats::default();
        s_active.active_requests = 2;
        fleet_metrics.update(0, s_active, 3);
        fleet_metrics.update(1, s_active, 1);
        let snap = metrics.snapshot(true);
        assert_eq!(snap.active, 4);
        assert_eq!(snap.pending, 4);
        fleet_metrics.update(0, SchedulerStats::default(), 0);
        fleet_metrics.update(1, SchedulerStats::default(), 0);
        let snap_idle = metrics.snapshot(true);
        assert_eq!(snap_idle.active, 0);
        assert_eq!(snap_idle.pending, 0);
    }

    #[test]
    fn dp4_ep4_responses_match_bounded_lifecycle_invariants() {
        use std::collections::{BTreeSet, VecDeque};
        const CAPACITY: usize = 2;
        const RESPONSES: usize = 3;
        const OUTPUT_EVENTS: u64 = 2;
        const MAX_DEPTH: usize = 8;

        #[derive(Default)]
        struct Row {
            producer: Option<Incoming>,
            reader: Option<crate::server::Generation>,
            group: usize,
            sent: u64,
            received: u64,
            terminal: u64,
        }
        struct DpResponses {
            runtime: ModelRuntime,
            router: Arc<DpRouter>,
            receivers: Vec<mpsc::Receiver<Vec<Incoming>>>,
            rows: [Row; RESPONSES],
            sizes: [u64; RESPONSES],
        }
        impl DpResponses {
            fn new(config: &Arc<ModelConfig>, catalog: &DpEpCatalog) -> Self {
                let router = Arc::new(DpRouter::new(4, config.limits.max_active));
                let coordinator = Arc::new(DpEpCoordinator::new(catalog.clone()));
                let metrics = Arc::new(super::super::super::metrics::Metrics::new(
                    config.limits.pages * 4,
                    config.contract.cache.page_tokens,
                    config.decode_weight_bytes,
                    config.completion_token_capacity,
                ));
                let mut senders = Vec::new();
                let mut receivers = Vec::new();
                for _ in 0..4 {
                    let (tx, rx) = mpsc::sync_channel::<Vec<Incoming>>(8);
                    senders.push(tx);
                    receivers.push(rx);
                }
                let runtime = ModelRuntime {
                    ingress: RuntimeIngress::DpEp {
                        senders,
                        router: Arc::clone(&router),
                        coordinator,
                        dual_ingress: None,
                    },
                    stop: Arc::new(AtomicBool::new(false)),
                    healthy: Arc::new(AtomicBool::new(true)),
                    config: Arc::clone(config),
                    event_capacity: 2,
                    input_store: None,
                    admin_tx: disabled_dp_ep_admin_tx(),
                    sleep_controller: Arc::new(Mutex::new(None)),
                    sleep_state: Arc::new(Mutex::new(crate::execution::SleepStatus::default())),
                    sleep_transitioning: Arc::new(AtomicBool::new(false)),
                    capacity: Arc::new(tokio::sync::Semaphore::new(CAPACITY)),
                    threads: Mutex::new(Vec::new()),
                    shutdown: Mutex::new(Some(Shutdown {
                        drained: true,
                        error: None,
                    })),
                    finished: Arc::new((Mutex::new(true), Condvar::new())),
                    metrics,
                };
                Self {
                    runtime,
                    router,
                    receivers,
                    rows: std::array::from_fn(|_| Row::default()),
                    sizes: [0; RESPONSES],
                }
            }
            fn projection(&self) -> Vec<u64> {
                let mut st = vec![
                    self.runtime.capacity.available_permits() as u64,
                    self.router.loads().iter().sum::<usize>() as u64,
                ];
                st.extend(self.sizes);
                for row in &self.rows {
                    let cancel = row
                        .producer
                        .as_ref()
                        .map(|p| &p.cancelled)
                        .or_else(|| row.reader.as_ref().map(|r| &r.cancelled));
                    st.extend([
                        row.group as u64,
                        u64::from(row.producer.is_some()),
                        u64::from(row.reader.is_some()),
                        row.sent,
                        row.received,
                        row.reader.as_ref().map_or(0, |r| r.events.len() as u64),
                        row.terminal,
                        u64::from(cancel.is_some_and(|c| c.load(Ordering::Acquire))),
                    ]);
                }
                st
            }
            fn assert_invariants(&self) {
                let held_permits: u64 = self
                    .sizes
                    .iter()
                    .enumerate()
                    .filter_map(|(g, &sz)| {
                        self.rows
                            .iter()
                            .any(|r| {
                                r.group == g + 1 && (r.producer.is_some() || r.reader.is_some())
                            })
                            .then_some(sz)
                    })
                    .sum();
                assert_eq!(
                    self.runtime.capacity.available_permits() as u64 + held_permits,
                    CAPACITY as u64
                );
                let live_producers = self.rows.iter().filter(|r| r.producer.is_some()).count();
                assert_eq!(self.router.loads().iter().sum::<usize>(), live_producers);
                for row in &self.rows {
                    if let Some(p) = &row.producer {
                        if row.reader.is_none() {
                            assert!(p.cancelled.load(Ordering::Acquire));
                        }
                    }
                    if let Some(r) = &row.reader {
                        assert_eq!(row.sent, row.received + r.events.len() as u64);
                    }
                }
            }
            fn apply(&mut self, [kind, arg, value]: [u64; 3]) {
                if kind == 1 || kind == 8 {
                    let slots: Vec<_> = (0..RESPONSES)
                        .filter(|slot| arg & (1 << slot) != 0)
                        .collect();
                    let prompts: Vec<_> = slots
                        .iter()
                        .map(|_| plain_prompt(vec![65 + value as u32; 4], OUTPUT_EVENTS as u32, None))
                        .collect();
                    let res = self.runtime.generate_many(prompts);
                    if kind == 8 {
                        assert!(matches!(
                            res,
                            Err(Error::Admission(crate::AdmissionError::Capacity(_)))
                        ));
                        return;
                    }
                    let readers = res.unwrap();
                    let mut received: Option<Vec<Incoming>> = None;
                    for rx in &self.receivers {
                        if let Ok(batch) = rx.try_recv() {
                            assert!(
                                received.is_none(),
                                "group must land atomically on exactly one rank channel"
                            );
                            received = Some(batch);
                        }
                    }
                    let producers = received.expect("accepted group missing from rank channels");
                    assert_eq!(producers.len(), slots.len());
                    self.sizes[value as usize - 1] = slots.len() as u64;
                    for ((slot, p), r) in slots.into_iter().zip(producers).zip(readers) {
                        self.rows[slot] = Row {
                            producer: Some(p),
                            reader: Some(r),
                            group: value as usize,
                            ..Default::default()
                        };
                    }
                    return;
                }
                let row = &mut self.rows[arg as usize - 1];
                match kind {
                    2 => {
                        row.producer.as_ref().unwrap().emit_token(1);
                        row.sent += 1;
                    }
                    3 => {
                        row.producer
                            .as_ref()
                            .unwrap()
                            .emit_finished(crate::server::GenerationEvent::Finished {
                                prompt_tokens: 4,
                                generated_tokens: row.sent as u32,
                                reused_prompt_tokens: 0,
                                reason: "length",
                                stop_sequence: None,
                                termination: crate::output::Termination::OutputLimit,
                            });
                        row.sent += 1;
                        row.terminal = 1;
                    }
                    4 => {
                        row.reader.as_mut().unwrap().events.try_recv().unwrap();
                        row.received += 1;
                    }
                    5 => drop(row.reader.take()),
                    6 => drop(row.producer.take()),
                    7 => {
                        row.producer.as_ref().unwrap().fail(Error::execution(
                            ExecutionError::Worker,
                            "dp-ep lifecycle fault",
                        ));
                        row.sent += 1;
                        row.terminal = 2;
                    }
                    9 => row.reader.as_ref().unwrap().cancel(),
                    _ => unreachable!(),
                }
                if row.reader.is_none() && row.producer.is_none() {
                    let group = row.group;
                    *row = Row::default();
                    if !self.rows.iter().any(|other| other.group == group) {
                        self.sizes[group - 1] = 0;
                    }
                }
            }
            fn actions(&self) -> Vec<[u64; 3]> {
                let mut acts = Vec::new();
                let free = self.rows.iter().enumerate().fold(0u64, |m, (s, r)| {
                    m | if r.group == 0 { 1 << s } else { 0 }
                });
                for mask in 1u64..(1 << RESPONSES) {
                    if mask & free != mask || mask.count_ones() as usize > CAPACITY {
                        continue;
                    }
                    if mask.count_ones() as usize <= self.runtime.capacity.available_permits() {
                        let group = self.sizes.iter().position(|&sz| sz == 0).unwrap() + 1;
                        acts.push([1, mask, group as u64]);
                    } else {
                        acts.push([8, mask, 0]);
                    }
                }
                for (slot, row) in self.rows.iter().enumerate() {
                    let id = slot as u64 + 1;
                    if row.producer.is_some() {
                        if row.reader.is_none() || row.terminal != 0 {
                            acts.push([6, id, 0]);
                        } else {
                            if row.sent < OUTPUT_EVENTS {
                                acts.push([2, id, 0]);
                            }
                            acts.extend([[3, id, 0], [7, id, 0]]);
                        }
                    }
                    if let Some(r) = &row.reader {
                        if !r.cancelled.load(Ordering::Acquire) {
                            acts.push([9, id, 0]);
                        }
                        acts.push([5, id, 0]);
                        if !r.events.is_empty() {
                            acts.push([4, id, 0]);
                        }
                    }
                }
                acts
            }
        }

        let (config, manifest, _fe) = dp_ep_test_config_and_manifest();
        let catalog = DpEpCatalog::from_manifest(&manifest, config.parallelism).unwrap();
        let config = Arc::new(config);
        let mut queue = VecDeque::from([Vec::<[u64; 3]>::new()]);
        let mut visited = BTreeSet::from([DpResponses::new(&config, &catalog).projection()]);
        let mut checked_edges = 0usize;
        while let Some(path) = queue.pop_front() {
            let mut st = DpResponses::new(&config, &catalog);
            for &act in &path {
                st.apply(act);
            }
            st.assert_invariants();
            if path.len() >= MAX_DEPTH {
                continue;
            }
            for act in st.actions() {
                let mut next = DpResponses::new(&config, &catalog);
                for &p in &path {
                    next.apply(p);
                }
                next.apply(act);
                next.assert_invariants();
                checked_edges += 1;
                if visited.insert(next.projection()) {
                    let mut next_path = path.clone();
                    next_path.push(act);
                    queue.push_back(next_path);
                }
            }
        }
        assert!(visited.len() > 200, "explored states={}", visited.len());
        assert!(checked_edges > 1000, "checked_edges={checked_edges}");
    }

    #[test]
    fn dp4_ep4_build_rank_proposal_honors_speculative_fixed_width_when_want_width_is_smaller() {
        let (mut config, manifest, frontend) = dp_ep_test_config_and_manifest();
        config.speculative_fixed_width = Some(8);
        let catalog = DpEpCatalog::from_manifest(&manifest, config.parallelism).unwrap();
        let metrics = Arc::new(super::super::super::metrics::Metrics::new(
            config.limits.pages * 4,
            config.contract.cache.page_tokens,
            config.decode_weight_bytes,
            config.completion_token_capacity,
        ));
        let stop = AtomicBool::new(false);
        let (_tx, rx) = mpsc::sync_channel(8);
        let scheduler = configure_scheduler(&config, &manifest, PolicyConfig::default()).unwrap();
        let worker = new_dp_ep_worker(&config, &frontend, &stop, &metrics, scheduler, rx, 8);
        let summary = crate::scheduler::DpEpReadySummary {
            ready_decode_lanes: 1,
            max_decode_width: 1,
            ..Default::default()
        };
        let (proposal, _) = build_rank_proposal(&worker, &catalog, summary, 0, 0);
        let decode = proposal.decode.expect("expected speculative decode proposal");
        assert_eq!(
            catalog.graph(decode.graph_index).token_capacity,
            8,
            "fixed speculative width 8 must not downgrade to width 1 when batch 1 has width 8"
        );
        assert!(
            proposal.width_one_decode.is_none(),
            "width_one_decode must not offer width 1 at a batch where speculative_fixed_width=8 exists"
        );
    }

    #[test]
    fn dp4_ep4_validate_rank_manifests_rejects_name_confidence_and_prefill_capacity_mismatch() {
        let (mut config, mut rank0, _frontend) = dp_ep_test_config_and_manifest();
        let renamed = format!("{}_alt", rank0.graphs[0].name);
        let mut renamed_sem = config.contract.graph(&rank0.graphs[0].name).unwrap().clone();
        renamed_sem.graph = renamed.clone();
        config.contract.graphs.push(renamed_sem);

        // 1. Graph name mismatch across ranks.
        let mut peer_name = rank0.clone();
        peer_name.graphs[0].name = renamed;
        let err = validate_dp_ep_rank_manifests(
            &config,
            &[rank0.clone(), peer_name, rank0.clone(), rank0.clone()],
        )
        .expect_err("mismatched graph name must fail cross-rank parity");
        assert!(
            err.to_string().contains("differs from rank 0"),
            "unexpected name parity error: {err}"
        );

        // 2. confidence_width mismatch across ranks on a speculative graph (both ranks carry
        //    a valid `proposal_confidence` buffer so `catalog::validate` passes and cross-rank
        //    manifest parity itself rejects the mismatch).
        let spec_idx = rank0
            .graphs
            .iter()
            .position(|g| g.kind == GraphKind::Speculative && g.token_capacity == 8)
            .expect("expected speculative width-8 graph");
        let draft_depth = rank0.graphs[spec_idx].draft_tokens;
        let next_addr = rank0
            .buffers
            .iter()
            .map(|b| b.address + b.nbytes)
            .max()
            .unwrap_or(0x10000)
            .next_multiple_of(64);
        rank0.buffers.push(crate::execution::BufferDescriptor {
            name: "proposal_confidence".into(),
            address: next_addr,
            nbytes: 2 * 4 * draft_depth * 4,
            dtype: crate::execution::Dtype::Float32,
            shape: vec![2, 4, draft_depth],
            strides: vec![4 * draft_depth, draft_depth, 1],
        });
        let mut peer_conf = rank0.clone();
        peer_conf.graphs[spec_idx].confidence_width = draft_depth;
        let err = validate_dp_ep_rank_manifests(
            &config,
            &[rank0.clone(), peer_conf, rank0.clone(), rank0.clone()],
        )
        .expect_err("mismatched confidence_width must fail cross-rank parity");
        assert!(
            err.to_string().contains("differs from rank 0"),
            "unexpected confidence_width parity error: {err}"
        );

        // 3. prefill_capacity mismatch across ranks on a Mixed graph.
        let prefill_row_addr = rank0
            .buffers
            .iter()
            .map(|b| b.address + b.nbytes)
            .max()
            .unwrap_or(0x10000)
            .next_multiple_of(64);
        rank0.buffers.push(crate::execution::BufferDescriptor {
            name: "prefill_row".into(),
            address: prefill_row_addr,
            nbytes: 4,
            dtype: crate::execution::Dtype::Int32,
            shape: vec![1],
            strides: vec![1],
        });
        let prefill_row_offset = rank0.input_frame_bytes.next_multiple_of(4);
        rank0.input_frame_bytes = prefill_row_offset + 8;
        let mut mixed0 = rank0.graphs[spec_idx].clone();
        mixed0.handle = rank0.graphs.iter().map(|g| g.handle).max().unwrap_or(0) + 1;
        mixed0.name = "mixed_b2_w8_p64".into();
        mixed0.kind = GraphKind::Mixed;
        mixed0.batch_capacity = 2;
        mixed0.token_capacity = 8;
        mixed0.prefill_capacity = 64;
        mixed0.packed_token_capacity = 0;
        mixed0.draft_tokens = 0;
        mixed0.input_bindings.push(crate::execution::InputBinding {
            buffer_name: "prefill_row".into(),
            host_offset: prefill_row_offset,
            nbytes: 4,
        });
        let mut mixed_sem = config.contract.graph(&rank0.graphs[spec_idx].name).unwrap().clone();
        mixed_sem.graph = mixed0.name.clone();
        mixed_sem.kind = crate::model::contract::GraphOperation::Mixed;
        config.contract.graphs.push(mixed_sem);
        let mut peer_prefill = rank0.clone();
        rank0.graphs.push(mixed0.clone());
        mixed0.prefill_capacity = 128;
        peer_prefill.graphs.push(mixed0);
        let err = validate_dp_ep_rank_manifests(
            &config,
            &[rank0.clone(), peer_prefill, rank0.clone(), rank0.clone()],
        )
        .expect_err("mismatched prefill_capacity must fail cross-rank parity");
        assert!(
            err.to_string().contains("differs from rank 0"),
            "unexpected prefill_capacity parity error: {err}"
        );
    }

    #[test]
    fn best_speculative_graph_filters_intermediate_and_falls_back_when_batch_lacks_fixed() {
        let make_spec = |index: usize, batch: usize, width: usize| DpEpGraphInfo {
            index,
            kind: GraphKind::Speculative,
            collective_class: if width > 1 {
                crate::execution::CollectiveClass::DraftAndMain
            } else {
                crate::execution::CollectiveClass::FullMainOnly
            },
            batch_capacity: batch,
            token_capacity: width,
            packed_token_capacity: batch * width,
            prefill_capacity: 0,
            confidence_width: 0,
            draft_tokens: width.saturating_sub(1),
            effective_tokens: batch * width,
            single_strip: true,
            packed_prefill: false,
            is_narrow: false,
        };
        let catalog = DpEpCatalog {
            world_size: 4,
            ep_hetero_recv_tokens: 1024,
            dp_ep_narrow_max_fleet_concurrency: 0,
            graphs: vec![
                make_spec(0, 1, 1),
                make_spec(1, 1, 2),
                make_spec(2, 1, 4),
                make_spec(3, 8, 1),
            ],
            wide_indices: vec![0, 1, 2, 3],
            narrow_indices: vec![],
            zero_live_full_main: Some(0),
            zero_live_encoder: None,
            has_standalone_packed_prefill: false,
            single_prefill_indices: vec![],
            single_full_main_prefill_indices: vec![],
            single_terminal_prefill_indices: vec![],
            packed_prefill_indices: vec![],
            packed_terminal_prefill_indices: vec![],
            decode_indices: vec![],
            speculative_indices: vec![0, 1, 2, 3],
            width_one_speculative_indices: vec![0, 3],
            narrow_has_standalone_packed_prefill: false,
            narrow_single_prefill_indices: vec![],
            narrow_single_full_main_prefill_indices: vec![],
            narrow_packed_prefill_indices: vec![],
            narrow_packed_terminal_prefill_indices: vec![],
        };
        // With fixed_width = Some(4), batch 1 suppresses widths 1 and 2 in favor of width 4.
        assert_eq!(best_speculative_graph(&catalog, 1, 1, 1, Some(4)), Some(2));
        assert_eq!(best_speculative_graph(&catalog, 1, 2, 2, Some(4)), Some(2));
        assert_eq!(best_speculative_graph(&catalog, 1, 4, 4, Some(4)), Some(2));
        // Batch 8 has no width-4 graph, so width 1 remains eligible (matching scheduler.rs:1250).
        assert_eq!(best_speculative_graph(&catalog, 8, 1, 8, Some(4)), Some(3));
        assert_eq!(best_speculative_graph(&catalog, 8, 4, 32, Some(4)), Some(3));
        // Adaptive mode (fixed_width = None) selects the tightest covering width.
        assert_eq!(best_speculative_graph(&catalog, 1, 1, 1, None), Some(0));
        assert_eq!(best_speculative_graph(&catalog, 1, 2, 2, None), Some(1));
    }

    #[test]
    fn dp4_ep4_fleet_metrics_delta_handles_noop_increment_decrement_and_oob() {
        let metrics = Arc::new(super::super::super::metrics::Metrics::new(256, 64, 0, 8));
        let fleet = DpEpFleetMetrics::new(metrics.clone(), 4);
        let r0 = SchedulerStats {
            cache_lookups: 5,
            cache_hits: 3,
            reused_tokens: 120,
            active_requests: 2,
            free_pages: 40,
            ..Default::default()
        };
        let r2 = SchedulerStats {
            cache_lookups: 4,
            cache_hits: 4,
            reused_tokens: 200,
            active_requests: 1,
            free_pages: 55,
            ..Default::default()
        };
        fleet.update(0, r0, 3);
        // Repeating identical stats is a clean no-op without doubling totals.
        fleet.update(0, r0, 3);
        fleet.update(2, r2, 1);
        // Out-of-range rank updates are safely ignored.
        fleet.update(9, r2, 7);
        let snap = metrics.snapshot(true);
        assert_eq!(snap.active, 3);
        assert_eq!(snap.pending, 4);
        assert_eq!(snap.free_pages, 95);

        let r0_next = SchedulerStats {
            cache_lookups: 6,
            cache_hits: 4,
            reused_tokens: 184,
            active_requests: 1,
            free_pages: 52,
            ..Default::default()
        };
        fleet.update(0, r0_next, 0);
        let snap2 = metrics.snapshot(true);
        assert_eq!(snap2.active, 2);
        assert_eq!(snap2.pending, 1);
        assert_eq!(snap2.free_pages, 107);

        fleet.update(0, SchedulerStats::default(), 0);
        fleet.update(2, SchedulerStats::default(), 0);
        let snap3 = metrics.snapshot(true);
        assert_eq!(snap3.active, 0);
        assert_eq!(snap3.pending, 0);
        assert_eq!(snap3.free_pages, 0);
    }

    #[test]
    fn dp4_ep4_rank_fails_closed_when_async_transfer_faults() {
        let (config, mut rank0_manifest, frontend) = dp_ep_test_config_and_manifest();
        let mut peer_manifest = rank0_manifest.clone();
        let faulted = Arc::new(AtomicBool::new(true));
        let peer_faulted = faulted.clone();
        rank0_manifest.async_transfers = Some(crate::execution::AsyncTransferHealth::new(Arc::new(
            || Ok(()),
        )));
        peer_manifest.async_transfers = Some(crate::execution::AsyncTransferHealth::new(Arc::new(
            move || {
                if peer_faulted.load(Ordering::Acquire) {
                    Err(Error::execution(
                        ExecutionError::Worker,
                        "async transfer channel 'experts' on rank 1 faulted: IoFailure",
                    ))
                } else {
                    Ok(())
                }
            },
        )));
        let peers = RankPeers::Threads(vec![peer_manifest]);
        let health = collect_async_transfer_health(&rank0_manifest, Some(&peers));
        assert_eq!(health.len(), 2);

        let mut metrics = super::super::super::metrics::Metrics::new(256, 64, 0, 8);
        metrics.async_transfer_health = health;
        let metrics = Arc::new(metrics);
        let fleet = DpEpFleetMetrics::new(metrics.clone(), 4);
        let catalog = DpEpCatalog::from_manifest(&rank0_manifest, config.parallelism).unwrap();
        let coordinator = DpEpCoordinator::new(catalog);
        let scheduler =
            configure_scheduler(&config, &rank0_manifest, PolicyConfig::default()).unwrap();
        let stop = AtomicBool::new(false);
        let (_tx, rx) = mpsc::channel();
        let mut worker = new_dp_ep_worker(&config, &frontend, &stop, &metrics, scheduler, rx, 4);
        let fabric = Arc::new(MockEpFabric::new(4, 0));
        let mut backend = MockRankBackend::new(0, rank0_manifest, &config, fabric, Vec::new());

        let err = run_dp_ep_rank(0, &mut worker, &mut backend, &coordinator, &fleet)
            .expect_err("DP-EP rank loop must fail closed when a peer AsyncTransfer channel faults");
        assert!(err.to_string().contains("IoFailure"), "{err}");
        assert_eq!(backend.next_fence, 1, "no graph submission may occur after a channel fault");
    }

    #[test]
    fn dp4_ep4_undrained_shutdown_clears_rank_pending_while_preserving_slot_gauges() {
        struct ShutdownBackend {
            outstanding: usize,
            abandoned: bool,
            closed: bool,
        }

        impl StartupBackend for ShutdownBackend {
            fn referenced_tuning_graphs(&self) -> Vec<usize> {
                Vec::new()
            }
            fn run_tuning_graph(&mut self, _index: usize) -> Result<()> {
                Ok(())
            }
            fn finish_startup(&mut self) -> Result<()> {
                Ok(())
            }
            fn outstanding(&self) -> usize {
                self.outstanding
            }
            fn close(&mut self) -> Shutdown {
                self.closed = true;
                Shutdown {
                    drained: true,
                    error: None,
                }
            }
            fn abandon(&mut self, error: Error) -> Shutdown {
                self.abandoned = true;
                Shutdown {
                    drained: false,
                    error: Some(error),
                }
            }
        }

        let (config, manifest, frontend) = dp_ep_test_config_and_manifest();
        let catalog = DpEpCatalog::from_manifest(&manifest, config.parallelism).unwrap();
        let coordinator = DpEpCoordinator::new(catalog);
        let abort_err = Error::execution(ExecutionError::Worker, "injected peer abort");
        coordinator.abort(abort_err.clone());

        let metrics = Arc::new(super::super::super::metrics::Metrics::new(256, 64, 0, 8));
        let fleet = DpEpFleetMetrics::new(metrics.clone(), 4);
        let r0_stats = SchedulerStats {
            active_requests: 2,
            free_pages: 40,
            ..Default::default()
        };
        let r1_stats = SchedulerStats {
            active_requests: 1,
            free_pages: 55,
            ..Default::default()
        };
        fleet.update(0, r0_stats, 3);
        fleet.update(1, r1_stats, 2);

        let stop = AtomicBool::new(false);
        let (_tx0, rx0) = mpsc::channel();
        let mut worker0 = new_dp_ep_worker(
            &config,
            &frontend,
            &stop,
            &metrics,
            configure_scheduler(&config, &manifest, PolicyConfig::default()).unwrap(),
            rx0,
            4,
        );
        let mut exec0 = ShutdownBackend {
            outstanding: 1,
            abandoned: false,
            closed: false,
        };
        let shutdown0 = finalize_dp_ep_rank_shutdown(
            0,
            &mut worker0,
            &mut exec0,
            &coordinator,
            &fleet,
            Some(abort_err.clone()),
        );
        assert!(exec0.abandoned);
        assert!(!shutdown0.drained);
        let snap0 = metrics.snapshot(true);
        assert_eq!(snap0.pending, 2, "abandoned rank 0 pending count must be cleared");
        assert_eq!(
            snap0.active, 3,
            "unreleased active_requests gauge must stay intact when drained == false"
        );
        assert_eq!(
            snap0.free_pages, 95,
            "unreleased free_pages gauge must stay intact when drained == false"
        );

        let (_tx1, rx1) = mpsc::channel();
        let mut worker1 = new_dp_ep_worker(
            &config,
            &frontend,
            &stop,
            &metrics,
            configure_scheduler(&config, &manifest, PolicyConfig::default()).unwrap(),
            rx1,
            4,
        );
        let mut exec1 = ShutdownBackend {
            outstanding: 0,
            abandoned: false,
            closed: false,
        };
        let shutdown1 = finalize_dp_ep_rank_shutdown(
            1,
            &mut worker1,
            &mut exec1,
            &coordinator,
            &fleet,
            None,
        );
        assert!(exec1.closed);
        assert!(shutdown1.drained);
        let snap1 = metrics.snapshot(true);
        assert_eq!(snap1.pending, 0, "drained rank 1 must clear pending without underflow");
        assert_eq!(
            snap1.active, 2,
            "rank 1's released active_requests gauge should update while rank 0 stays intact"
        );

        // Redundant and out-of-range clears remain no-ops without underflow.
        fleet.clear_pending(0);
        fleet.clear_pending(99);
        assert_eq!(metrics.snapshot(true).pending, 0);

        // Drained Narrow-mode shutdown must clear owned worker.active entries so
        // active_requests drops to 0 rather than reporting stale pre-release counts.
        let (dual_cfg, dual_man, dual_fe) = dual_catalog_fixture(2);
        let dual_catalog =
            DpEpCatalog::from_manifest(&dual_man, dual_cfg.parallelism).unwrap();
        let dual_coord = DpEpCoordinator::new(dual_catalog);
        assert_eq!(dual_coord.mode(), ExecutionMode::Narrow);
        let dual_metrics = Arc::new(super::super::super::metrics::Metrics::new(256, 64, 0, 8));
        let dual_fleet = DpEpFleetMetrics::new(Arc::clone(&dual_metrics), 4);
        let (dual_sched, _) =
            configure_dual_rank_scheduler(&dual_cfg, &dual_man, PolicyConfig::default()).unwrap();
        let (tx_n, rx_n) = mpsc::channel();
        let mut narrow_worker = new_dp_ep_worker(
            &dual_cfg,
            &dual_fe,
            &stop,
            &dual_metrics,
            dual_sched,
            rx_n,
            4,
        );
        let dual_router = Arc::new(crate::execution::dp_ep::DpRouter::new(4, 4));
        let p_owned = plain_prompt(vec![10, 11, 12, 13], 4, None);
        let (_, g_owned) = dual_router.route(&p_owned.tokens);
        let (inc_owned, _gen_owned) = make_incoming(p_owned, Arc::clone(&dual_metrics), g_owned);
        tx_n.send(vec![inc_owned]).unwrap();
        let _ = narrow_worker.admit().unwrap();
        assert_eq!(narrow_worker.owned_active_count(), 1);
        dual_fleet.update_with_ownership(0, narrow_worker.scheduler.stats(), 1, 0, true);
        assert_eq!(dual_metrics.snapshot(true).active, 1);

        let mut exec_n = ShutdownBackend {
            outstanding: 0,
            abandoned: false,
            closed: false,
        };
        let shutdown_n = finalize_dp_ep_rank_shutdown(
            0,
            &mut narrow_worker,
            &mut exec_n,
            &dual_coord,
            &dual_fleet,
            None,
        );
        assert!(shutdown_n.drained);
        assert_eq!(narrow_worker.owned_active_count(), 0);
        assert_eq!(
            dual_metrics.snapshot(true).active,
            0,
            "drained Narrow-mode shutdown must zero active_requests gauge"
        );
    }

    #[test]
    fn dp4_ep4_start_rejects_online_kv_tiering_fail_closed() {
        let (mut config, rank0, frontend) = dp_ep_test_config_and_manifest();
        config.device_pages = Some(config.limits.pages.saturating_sub(1));
        let peers = Some(RankPeers::Threads(vec![
            rank0.clone(),
            rank0.clone(),
            rank0.clone(),
        ]));
        let err = match unsafe {
            start_dp_ep_runtime(
                rank0,
                config,
                16,
                16,
                Arc::new(frontend),
                peers,
                PolicyConfig::default(),
            )
        } {
            Ok(_) => panic!("DP-EP must reject online KV tiering (device_pages < pages)"),
            Err(err) => err,
        };
        assert!(
            err.message.to_string().contains("--kv-cache-extend"),
            "unexpected error: {}",
            err.message
        );
    }

    fn dual_catalog_fixture(narrow_lanes: usize) -> (ModelConfig, ExecutionManifest, Frontend) {
        let (mut config, mut manifest, frontend) = dp_ep_test_config_and_manifest();
        config.parallelism = ParallelismContract::DpEp {
            world_size: 4,
            ep_hetero_recv_tokens: 1024,
            ep_max_local_tokens: 1024,
            dp_ep_narrow_max_fleet_concurrency: narrow_lanes,
        };
        let mut extra_graphs = Vec::new();
        let mut extra_contracts = Vec::new();
        let narrow_batch_cap = narrow_lanes.next_power_of_two();
        for g in &manifest.graphs {
            let mirror = match g.kind {
                GraphKind::Prefill | GraphKind::TerminalPrefill => {
                    g.batch_capacity <= narrow_batch_cap
                }
                GraphKind::Resume | GraphKind::Speculative => g.batch_capacity <= narrow_batch_cap,
                _ => false,
            };
            if mirror {
                let mut narrow = g.clone();
                narrow.name = format!("narrow-{}", g.name);
                extra_graphs.push(narrow);
                let mut sem = config.contract.graph(&g.name).unwrap().clone();
                sem.graph = format!("narrow-{}", g.name);
                extra_contracts.push(sem);
            }
        }
        manifest.graphs.extend(extra_graphs);
        config.contract.graphs.extend(extra_contracts);
        for (i, g) in manifest.graphs.iter_mut().enumerate() {
            g.handle = i + 1;
        }
        crate::model::catalog::validate(&config, &manifest).unwrap();
        (config, manifest, frontend)
    }

    fn make_dual_incoming(
        prompt: Prompt,
        metrics: Arc<super::super::super::metrics::Metrics>,
    ) -> (Incoming, super::super::Generation) {
        let (events, receiver) = tokio::sync::mpsc::channel(256);
        let (admission, admitted) = tokio::sync::oneshot::channel();
        let (first_token, first_token_ready) = tokio::sync::oneshot::channel();
        let cancelled = Arc::new(AtomicBool::new(false));
        let failure = Arc::new(Mutex::new(None));
        let outcome = super::super::RequestOutcome::new(metrics.clone(), false);
        let incoming = Incoming {
            _capacity: None,
            _rank_load: None,
            arrival_ns: 1,
            publications: Default::default(),
            prompt_score_end: 0,
            prompt_scored: 0,
            prompt,
            events,
            admission: Mutex::new(Some(admission)),
            first_token: std::cell::Cell::new(Some(first_token)),
            cancelled: cancelled.clone(),
            failure: failure.clone(),
            outcome: outcome.clone(),
            metrics,
            observation: None,
            host_lookup: false,
            readmitted: false,
            blocked: None,
            pool_lookup: None,
            pool_lookup_started: None,
            pool_lookup_reissued: false,
            host_lookup_outcome: None,
            pool_plan: None,
            restore_wait: super::super::RestoreWait::default(),
            grammar_reasoning_mode: None,
            one_shot_mask: None,
            shadow_replica: false,
            narrow_request_id: 0,
        };
        let generation = super::super::Generation {
            events: receiver,
            _capacity: None,
            admission: admitted,
            first_token: Some(first_token_ready),
            cancelled,
            failure,
            outcome,
            enqueue_ns: None,
        };
        (incoming, generation)
    }

    fn spawn_dual_mode_cluster(
        config: Arc<ModelConfig>,
        manifest: ExecutionManifest,
        frontend: Arc<Frontend>,
        fabric: Arc<MockEpFabric>,
        grammar_target: Vec<u32>,
    ) -> (
        Arc<DpEpCoordinator>,
        Arc<DpRouter>,
        Arc<DualModeIngress>,
        Arc<super::super::super::metrics::Metrics>,
        Arc<AtomicBool>,
        Vec<mpsc::SyncSender<Vec<Incoming>>>,
        Vec<JoinHandle<Result<()>>>,
    ) {
        let catalog = DpEpCatalog::from_manifest(&manifest, config.parallelism).unwrap();
        let coordinator = Arc::new(DpEpCoordinator::new(catalog));
        let router = Arc::new(DpRouter::new(4, config.limits.max_active));
        let dual_ingress = Arc::new(DualModeIngress::new(router.clone(), 4, 64));
        let metrics = Arc::new(super::super::super::metrics::Metrics::new(
            config.limits.pages * 4,
            config.contract.cache.page_tokens,
            0,
            config.completion_token_capacity,
        ));
        let fleet_metrics = Arc::new(DpEpFleetMetrics::new(metrics.clone(), 4));
        let stop = Arc::new(AtomicBool::new(false));
        let mut senders = Vec::with_capacity(4);
        let mut threads = Vec::new();
        for rank in 0..4 {
            let (tx, rx) = mpsc::sync_channel::<Vec<Incoming>>(32);
            senders.push(tx);
            let r_cfg = config.clone();
            let r_fe = frontend.clone();
            let r_stop = stop.clone();
            let r_metrics = metrics.clone();
            let r_fleet = fleet_metrics.clone();
            let r_coord = coordinator.clone();
            let r_dual = dual_ingress.clone();
            let r_manifest = manifest.clone();
            let r_fabric = fabric.clone();
            let r_target = grammar_target.clone();
            threads.push(thread::spawn(move || {
                let (scheduler, dual_catalog_state) =
                    configure_dual_rank_scheduler(&r_cfg, &r_manifest, PolicyConfig::default())?;
                let inputs = crate::model::Inputs::new(&r_cfg, &r_manifest)?;
                let mut worker = new_dp_ep_worker(
                    &r_cfg, &r_fe, &r_stop, &r_metrics, scheduler, rx, 32,
                );
                worker.inputs = Some(inputs);
                worker.dual_catalog = dual_catalog_state;
                r_fleet.update_worker(rank, &worker, r_coord.mode() == ExecutionMode::Narrow);
                let mut backend =
                    MockRankBackend::new(rank, r_manifest, &r_cfg, r_fabric, r_target);
                let result = run_dp_ep_rank_with_ingress(
                    rank,
                    &mut worker,
                    &mut backend,
                    &r_coord,
                    &r_fleet,
                    Some(&r_dual),
                );
                let final_error = match &result {
                    Err(err) => {
                        r_coord.abort(err.clone());
                        err.clone()
                    }
                    Ok(()) => Error::execution(ExecutionError::Closed, "DP-EP test runtime stopped"),
                };
                r_dual.close_and_fail_all(&final_error);
                worker.fail_all(&final_error);
                result
            }));
        }
        (coordinator, router, dual_ingress, metrics, stop, senders, threads)
    }

    fn drain_generation(mut stream: super::super::Generation) -> (Vec<u32>, u64, &'static str, crate::output::Termination) {
        let mut toks = Vec::new();
        while let Some(ev) = stream.events.blocking_recv() {
            match ev {
                GenerationEvent::Token(t) => toks.push(t),
                GenerationEvent::Finished {
                    reused_prompt_tokens,
                    reason,
                    termination,
                    ..
                } => return (toks, reused_prompt_tokens, reason, termination),
                GenerationEvent::Error(e) | GenerationEvent::AdmissionRejected(e) => {
                    panic!("unexpected request failure: {e}");
                }
                _ => {}
            }
        }
        panic!("generation stream closed before Finished");
    }

    #[test]
    fn dp4_ep4_dual_mode_narrow_c1_plain_speculative_and_grammar_uses_only_narrow_compute() {
        let (config, manifest, frontend) = dual_catalog_fixture(2);
        let config = Arc::new(config);
        let frontend = Arc::new(frontend);
        let fabric = Arc::new(MockEpFabric::new(4, 1024));
        let mut grammar_target: Vec<u32> = b"{\"tool\":\"ok\"}".iter().map(|&b| b as u32).collect();
        grammar_target.push(256);
        let (coordinator, router, dual_ingress, metrics, stop, _senders, threads) = spawn_dual_mode_cluster(
            config.clone(),
            manifest,
            frontend,
            fabric.clone(),
            grammar_target,
        );
        assert_eq!(coordinator.mode(), ExecutionMode::Narrow);

        // 1. Plain C1 speculative decode in Narrow mode.
        let p1 = plain_prompt(vec![65, 66, 67, 68, 69, 70], 10, None);
        let (inc1, stream1) = make_dual_incoming(p1, metrics.clone());
        dual_ingress.try_enqueue(vec![inc1]).unwrap();
        coordinator.wake_all();
        let (toks1, _, _, _) = drain_generation(stream1);
        assert_eq!(toks1.len(), 10);

        // 2. Grammar-constrained C2 in Narrow mode (<= dp_ep_narrow_max_fleet_concurrency = 2).
        let tok = byte_tokenizer();
        let compiler = GrammarCompiler::new(&tok, config.contract.vocabulary, &[256], &[]).unwrap();
        let schema = json!({
            "type": "object",
            "properties": { "tool": { "const": "ok" } },
            "required": ["tool"],
            "additionalProperties": false
        });
        let m_a = compiler.compile_json_schema(&schema).unwrap();
        let m_b = compiler.compile_json_schema(&schema).unwrap();
        let (inc_a, stream_a) = make_dual_incoming(
            plain_prompt(vec![71, 72, 73, 74], 24, Some(m_a)),
            metrics.clone(),
        );
        let (inc_b, stream_b) = make_dual_incoming(
            plain_prompt(vec![75, 76, 77, 78], 24, Some(m_b)),
            metrics.clone(),
        );
        dual_ingress.try_enqueue(vec![inc_a, inc_b]).unwrap();
        coordinator.wake_all();
        for stream in [stream_a, stream_b] {
            let (toks, _, reason, _) = drain_generation(stream);
            assert_eq!(reason, "stop");
            let out: String = toks
                .iter()
                .filter(|&&t| t < 256)
                .map(|&t| t as u8 as char)
                .collect();
            assert_eq!(out, "{\"tool\":\"ok\"}");
            assert_eq!(toks.last().copied(), Some(256));
        }

        assert_eq!(coordinator.mode(), ExecutionMode::Narrow);
        let launches = fabric.launches();
        let wide_compute: Vec<_> = launches
            .iter()
            .filter(|(_, _, kind, is_narrow, _)| {
                !*is_narrow
                    && !matches!(
                        kind,
                        GraphKind::Init | GraphKind::Restore | GraphKind::Snapshot | GraphKind::Vision
                    )
            })
            .collect();
        assert!(
            wide_compute.is_empty(),
            "Narrow mode must never launch wide compute graphs: {wide_compute:?}"
        );
        assert!(
            launches
                .iter()
                .any(|(_, name, _, is_narrow, _)| *is_narrow && name.starts_with("narrow-speculative")),
            "expected narrow-speculative launches"
        );

        stop.store(true, Ordering::Release);
        coordinator.wake_all();
        for h in threads {
            h.join().unwrap().unwrap();
        }
        assert_eq!(router.loads(), vec![0, 0, 0, 0]);
    }

    #[test]
    fn dp4_ep4_dual_mode_narrow_exact_prompt_hit_runs_lockstep_narrow_resume_never_wide() {
        let (config, manifest, frontend) = dual_catalog_fixture(2);
        let config = Arc::new(config);
        let frontend = Arc::new(frontend);
        let fabric = Arc::new(MockEpFabric::new(4, 1024));
        let (coordinator, router, dual_ingress, metrics, stop, _senders, threads) = spawn_dual_mode_cluster(
            config,
            manifest,
            frontend,
            fabric.clone(),
            Vec::new(),
        );

        let prompt_tokens: Vec<u32> = (0..43).map(|i| 65 + (i % 26)).collect();
        // Round 0: cold prefill + snapshot on all 4 ranks.
        let (inc0, s0) = make_dual_incoming(plain_prompt(prompt_tokens.clone(), 6, None), metrics.clone());
        dual_ingress.try_enqueue(vec![inc0]).unwrap();
        coordinator.wake_all();
        let (toks0, reused0, _, _) = drain_generation(s0);
        assert_eq!(toks0.len(), 6);
        assert_eq!(reused0, 0);

        // Round 1: exact-prompt hit must Restore on all 4 ranks and run lockstep narrow-resume1 (never wide resume1).
        fabric.clear_launches();
        let (inc1, s1) = make_dual_incoming(plain_prompt(prompt_tokens.clone(), 6, None), metrics.clone());
        dual_ingress.try_enqueue(vec![inc1]).unwrap();
        coordinator.wake_all();
        let (toks1, reused1, _, _) = drain_generation(s1);
        assert_eq!(toks1.len(), 6);
        assert_eq!(reused1, 43);

        let launches = fabric.launches();
        let restore_ranks: std::collections::BTreeSet<usize> = launches
            .iter()
            .filter(|(_, _, kind, _, _)| *kind == GraphKind::Restore)
            .map(|(r, _, _, _, _)| *r)
            .collect();
        assert_eq!(restore_ranks, [0, 1, 2, 3].into_iter().collect());
        let narrow_resume_ranks: std::collections::BTreeSet<usize> = launches
            .iter()
            .filter(|(_, name, kind, is_narrow, _)| {
                *kind == GraphKind::Resume && *is_narrow && name.starts_with("narrow-")
            })
            .map(|(r, _, _, _, _)| *r)
            .collect();
        assert_eq!(narrow_resume_ranks, [0, 1, 2, 3].into_iter().collect());
        assert!(
            launches
                .iter()
                .all(|(_, _, kind, is_narrow, _)| !(*kind == GraphKind::Resume && !*is_narrow)),
            "Narrow exact-prompt hit must NEVER run wide resume*: {launches:?}"
        );

        // Round 2: max_new_tokens == 1 exact-prompt hit finishes cleanly in narrow-resume1.
        let (inc2, s2) = make_dual_incoming(plain_prompt(prompt_tokens, 1, None), metrics.clone());
        dual_ingress.try_enqueue(vec![inc2]).unwrap();
        coordinator.wake_all();
        let (toks2, reused2, _, _) = drain_generation(s2);
        assert_eq!(toks2.len(), 1);
        assert_eq!(reused2, 43);

        stop.store(true, Ordering::Release);
        coordinator.wake_all();
        for h in threads {
            h.join().unwrap().unwrap();
        }
        assert_eq!(router.loads(), vec![0, 0, 0, 0]);
    }

    #[test]
    fn dp4_ep4_dual_mode_cross_rank_prefix_consensus_blocks_wide_only_phantom_restore() {
        let (config, manifest, frontend) = dual_catalog_fixture(2);
        let config = Arc::new(config);
        let frontend = Arc::new(frontend);
        let fabric = Arc::new(MockEpFabric::new(4, 1024));
        let (coordinator, router, dual_ingress, metrics, stop, _senders, threads) = spawn_dual_mode_cluster(
            config,
            manifest,
            frontend,
            fabric.clone(),
            Vec::new(),
        );

        // Burst 4 distinct prompts (> narrow_lanes = 2) so each prompt is cached on ONLY ONE rank in Wide mode.
        let wide_only_prompt: Vec<u32> = (0..45).map(|i| 80 + (i % 20)).collect();
        let mut batch = Vec::new();
        let mut streams = Vec::new();
        for idx in 0..4u32 {
            let prompt = if idx == 0 {
                wide_only_prompt.clone()
            } else {
                (0..40).map(|i| 40 + idx * 7 + (i % 15)).collect()
            };
            let (inc, stream) = make_dual_incoming(plain_prompt(prompt, 4, None), metrics.clone());
            batch.push(inc);
            streams.push(stream);
        }
        dual_ingress.try_enqueue(batch).unwrap();
        coordinator.wake_all();
        for s in streams {
            let (toks, _, _, _) = drain_generation(s);
            assert_eq!(toks.len(), 4);
        }
        // Wait for clean idle-boundary Wide -> Narrow re-entry.
        for _ in 0..200 {
            if coordinator.mode() == ExecutionMode::Narrow {
                break;
            }
            thread::sleep(Duration::from_millis(5));
        }
        assert_eq!(
            coordinator.mode(),
            ExecutionMode::Narrow,
            "fleet must re-enter Narrow mode once Wide burst drains to zero active requests"
        );

        // Now submit `wide_only_prompt` in Narrow mode: only 1 rank has it cached!
        // Cross-rank prefix consensus must reject the 1-rank hit -> cold Init + narrow-prefill + Snapshot on all 4 ranks.
        fabric.clear_launches();
        let (inc_cold, s_cold) = make_dual_incoming(
            plain_prompt(wide_only_prompt.clone(), 4, None),
            metrics.clone(),
        );
        dual_ingress.try_enqueue(vec![inc_cold]).unwrap();
        coordinator.wake_all();
        let (toks_cold, reused_cold, _, _) = drain_generation(s_cold);
        assert_eq!(toks_cold.len(), 4);
        assert_eq!(
            reused_cold, 0,
            "Wide-only single-rank prefix must NOT trigger a phantom Restore in Narrow mode"
        );
        let cold_launches = fabric.launches();
        assert!(
            cold_launches
                .iter()
                .all(|(_, _, kind, _, _)| *kind != GraphKind::Restore && *kind != GraphKind::Resume),
            "expected cold Init + narrow-prefill fallback without Restore/Resume: {cold_launches:?}"
        );

        // Now all 4 ranks cached `wide_only_prompt` in lockstep; the next Narrow request MUST hit unanimous Restore -> narrow-resume!
        fabric.clear_launches();
        let (inc_hit, s_hit) =
            make_dual_incoming(plain_prompt(wide_only_prompt, 4, None), metrics.clone());
        dual_ingress.try_enqueue(vec![inc_hit]).unwrap();
        coordinator.wake_all();
        let (toks_hit, reused_hit, _, _) = drain_generation(s_hit);
        assert_eq!(toks_hit.len(), 4);
        assert_eq!(reused_hit, 45);
        assert!(fabric.launches().iter().any(|(_, name, kind, is_narrow, _)| {
            *kind == GraphKind::Resume && *is_narrow && name.starts_with("narrow-")
        }));

        stop.store(true, Ordering::Release);
        coordinator.wake_all();
        for h in threads {
            h.join().unwrap().unwrap();
        }
        assert_eq!(router.loads(), vec![0, 0, 0, 0]);
    }

    #[test]
    fn dp4_ep4_dual_mode_midflight_zero_copy_narrow_to_wide_burst_and_wide_to_narrow_reentry() {
        let (config, manifest, frontend) = dual_catalog_fixture(2);
        let config = Arc::new(config);
        let frontend = Arc::new(frontend);
        let fabric = Arc::new(MockEpFabric::new(4, 1024));
        let (coordinator, router, dual_ingress, metrics, stop, _senders, threads) = spawn_dual_mode_cluster(
            config,
            manifest,
            frontend,
            fabric.clone(),
            Vec::new(),
        );

        // Start a longer request in Narrow mode and wait until it has emitted its first token in Narrow.
        let (inc_long, mut stream_long) =
            make_dual_incoming(plain_prompt(vec![65, 66, 67, 68], 40, None), metrics.clone());
        dual_ingress.try_enqueue(vec![inc_long]).unwrap();
        coordinator.wake_all();
        let first_tok = stream_long.first_token.take().unwrap().blocking_recv().unwrap();
        assert!(first_tok.is_ok());
        assert_eq!(coordinator.mode(), ExecutionMode::Narrow);

        // Burst 5 concurrent requests mid-flight (1 + 5 = 6 > narrow_lanes = 2) -> zero-copy Narrow -> Wide handoff.
        let mut burst_in = Vec::new();
        let mut burst_streams = Vec::new();
        for i in 0..5u32 {
            let prompt: Vec<u32> = (0..16).map(|k| 70 + i * 5 + (k % 10)).collect();
            let (inc, s) = make_dual_incoming(plain_prompt(prompt, 12, None), metrics.clone());
            burst_in.push(inc);
            burst_streams.push(s);
        }
        dual_ingress.try_enqueue(burst_in).unwrap();
        coordinator.wake_all();

        // Both the pre-existing Narrow request (continued zero-copy in Wide) and all 5 burst requests complete cleanly.
        let (long_toks, _, _, _) = drain_generation(stream_long);
        assert_eq!(long_toks.len(), 40);
        for s in burst_streams {
            let (toks, _, _, _) = drain_generation(s);
            assert_eq!(toks.len(), 12);
        }
        let saw_wide_compute = fabric.launches().iter().any(|(_, _, kind, is_narrow, _)| {
            !*is_narrow && matches!(kind, GraphKind::Speculative | GraphKind::Prefill | GraphKind::TerminalPrefill)
        });
        assert!(saw_wide_compute, "expected wide compute graphs during burst");

        // After draining to 0 active requests, fleet re-enters Narrow mode cleanly.
        for _ in 0..200 {
            if coordinator.mode() == ExecutionMode::Narrow {
                break;
            }
            thread::sleep(Duration::from_millis(5));
        }
        assert_eq!(coordinator.mode(), ExecutionMode::Narrow);

        // Post-drain C1 request runs strictly on narrow-* compute graphs.
        fabric.clear_launches();
        let (inc_post, stream_post) =
            make_dual_incoming(plain_prompt(vec![90, 91, 92, 93], 8, None), metrics.clone());
        dual_ingress.try_enqueue(vec![inc_post]).unwrap();
        coordinator.wake_all();
        let (post_toks, _, _, _) = drain_generation(stream_post);
        assert_eq!(post_toks.len(), 8);
        assert!(
            fabric.launches().iter().all(|(_, _, kind, is_narrow, _)| {
                *is_narrow
                    || matches!(
                        kind,
                        GraphKind::Init | GraphKind::Restore | GraphKind::Snapshot | GraphKind::Vision
                    )
            }),
            "post-reentry C1 request must run strictly on narrow-* compute graphs"
        );

        stop.store(true, Ordering::Release);
        coordinator.wake_all();
        for h in threads {
            h.join().unwrap().unwrap();
        }
        assert_eq!(router.loads(), vec![0, 0, 0, 0]);
    }

    #[test]
    fn dp4_ep4_dual_mode_narrow_midflight_cancel_keeps_sibling_alive_without_deadlock() {
        let (config, manifest, frontend) = dual_catalog_fixture(2);
        let config = Arc::new(config);
        let frontend = Arc::new(frontend);
        let fabric = Arc::new(MockEpFabric::new(4, 1024));
        let (coordinator, router, dual_ingress, metrics, stop, _senders, threads) = spawn_dual_mode_cluster(
            config,
            manifest,
            frontend,
            fabric,
            Vec::new(),
        );

        let (inc0, mut s0) =
            make_dual_incoming(plain_prompt(vec![65, 66, 67, 68], 48, None), metrics.clone());
        let (inc1, s1) =
            make_dual_incoming(plain_prompt(vec![75, 76, 77, 78], 16, None), metrics.clone());
        dual_ingress.try_enqueue(vec![inc0, inc1]).unwrap();
        coordinator.wake_all();

        let _ = s0.first_token.take().unwrap().blocking_recv().unwrap();
        s0.cancel();
        let (_, _, _, term0) = drain_generation(s0);
        assert!(matches!(
            term0,
            crate::output::Termination::Cancelled | crate::output::Termination::OutputLimit
        ));

        let (toks1, _, _, _) = drain_generation(s1);
        assert_eq!(toks1.len(), 16);
        assert_eq!(coordinator.mode(), ExecutionMode::Narrow);

        stop.store(true, Ordering::Release);
        coordinator.wake_all();
        for h in threads {
            h.join().unwrap().unwrap();
        }
        assert_eq!(router.loads(), vec![0, 0, 0, 0]);
    }

    #[test]
    fn dp4_ep4_dual_mode_narrow_peer_device_error_unwinds_all_ranks_without_deadlock() {
        let (config, manifest, frontend) = dual_catalog_fixture(2);
        let config = Arc::new(config);
        let frontend = Arc::new(frontend);
        let fabric = Arc::new(MockEpFabric::new(4, 1024).with_failure(2, 1));
        let (coordinator, router, dual_ingress, metrics, stop, _senders, threads) = spawn_dual_mode_cluster(
            config,
            manifest,
            frontend,
            fabric,
            Vec::new(),
        );

        let (inc, mut stream) =
            make_dual_incoming(plain_prompt(vec![65, 66, 67, 68], 16, None), metrics.clone());
        dual_ingress.try_enqueue(vec![inc]).unwrap();
        coordinator.wake_all();

        let mut saw_error = false;
        while let Some(ev) = stream.events.blocking_recv() {
            if matches!(ev, GenerationEvent::Error(_)) {
                saw_error = true;
                break;
            }
        }
        assert!(saw_error, "expected peer device error to fail Narrow request");
        assert!(coordinator.is_aborted().is_some());

        stop.store(true, Ordering::Release);
        coordinator.wake_all();
        let mut err_count = 0usize;
        for h in threads {
            if h.join().unwrap().is_err() {
                err_count += 1;
            }
        }
        assert!(err_count >= 1);
        assert_eq!(router.loads(), vec![0, 0, 0, 0]);
    }

    fn dual_budget_cut(close: Vec<u32>, after: u32) -> super::super::ReasoningCut {
        let mut syntax = crate::model::testing::metadata().frontend;
        syntax.reasoning = Some(crate::model::contract::ReasoningParser {
            kind: crate::model::contract::ReasoningParserKind::ThinkTags,
            open: "<think>".into(),
            close: "</think>".into(),
            wrapping_newlines: 0,
            terminal_markers: vec![],
        });
        let close_tok = close[0];
        super::super::ReasoningCut {
            close,
            after,
            output: Some(crate::output::OutputConfig {
                syntax,
                content: crate::output::tagged::OutputConfig {
                    structured: false,
                    start: crate::output::tagged::OutputStart::Reasoning,
                    tools: vec![],
                },
                control_tokens: vec![(close_tok, "</think>".into())],
            }),
        }
    }

    fn spawn_dual_mode_runtime(
        config: Arc<ModelConfig>,
        manifest: ExecutionManifest,
        frontend: Arc<Frontend>,
        fabric: Arc<MockEpFabric>,
        queue_capacity: usize,
    ) -> (
        ModelRuntime,
        Arc<DpEpCoordinator>,
        Arc<DpRouter>,
        Arc<DualModeIngress>,
        usize,
    ) {
        let world_size = 4usize;
        let catalog = DpEpCatalog::from_manifest(&manifest, config.parallelism).unwrap();
        let coordinator = Arc::new(DpEpCoordinator::new(catalog));
        let router = Arc::new(DpRouter::new(world_size, config.limits.max_active));
        let fleet_slots = config.limits.max_active * world_size;
        let total_permits = queue_capacity + fleet_slots;
        let dual_ingress = Arc::new(DualModeIngress::new(router.clone(), world_size, total_permits));
        let metrics = Arc::new(super::super::super::metrics::Metrics::new(
            config.limits.pages * world_size as u32,
            config.contract.cache.page_tokens,
            0,
            config.completion_token_capacity,
        ));
        let fleet_metrics = Arc::new(DpEpFleetMetrics::new(metrics.clone(), world_size));
        let stop = Arc::new(AtomicBool::new(false));
        let healthy = Arc::new(AtomicBool::new(true));
        let finished = Arc::new((Mutex::new(false), Condvar::new()));
        let finished_ranks = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let capacity = Arc::new(tokio::sync::Semaphore::new(total_permits));
        let mut senders = Vec::with_capacity(world_size);
        let mut threads = Vec::with_capacity(world_size);
        for rank in 0..world_size {
            let (tx, rx) = mpsc::sync_channel::<Vec<Incoming>>(queue_capacity.max(1));
            senders.push(tx);
            let r_cfg = config.clone();
            let r_fe = frontend.clone();
            let r_stop = stop.clone();
            let r_health = healthy.clone();
            let r_metrics = metrics.clone();
            let r_fleet = fleet_metrics.clone();
            let r_coord = coordinator.clone();
            let r_dual = dual_ingress.clone();
            let r_manifest = manifest.clone();
            let r_fabric = fabric.clone();
            let r_finished = finished.clone();
            let r_finished_ranks = finished_ranks.clone();
            threads.push(thread::spawn(move || {
                let (scheduler, dual_catalog_state) =
                    configure_dual_rank_scheduler(&r_cfg, &r_manifest, PolicyConfig::default())
                        .unwrap();
                let inputs = crate::model::Inputs::new(&r_cfg, &r_manifest).unwrap();
                let mut worker = new_dp_ep_worker(
                    &r_cfg,
                    &r_fe,
                    &r_stop,
                    &r_metrics,
                    scheduler,
                    rx,
                    queue_capacity.max(1),
                );
                worker.inputs = Some(inputs);
                worker.dual_catalog = dual_catalog_state;
                r_fleet.update_worker(rank, &worker, r_coord.mode() == ExecutionMode::Narrow);
                let mut backend =
                    MockRankBackend::new(rank, r_manifest, &r_cfg, r_fabric, Vec::new());
                let result = run_dp_ep_rank_with_ingress(
                    rank,
                    &mut worker,
                    &mut backend,
                    &r_coord,
                    &r_fleet,
                    Some(&r_dual),
                );
                let error = match result {
                    Ok(()) => None,
                    Err(err) => {
                        r_coord.abort(err.clone());
                        Some(err)
                    }
                };
                let final_error = error.clone().unwrap_or_else(|| {
                    Error::execution(ExecutionError::Closed, "DP-EP model runtime stopped")
                });
                r_dual.close_and_fail_all(&final_error);
                worker.fail_all(&final_error);
                r_health.store(false, Ordering::Release);
                if r_finished_ranks.fetch_add(1, Ordering::AcqRel) + 1 == world_size {
                    *r_finished.0.lock().unwrap_or_else(|e| e.into_inner()) = true;
                    r_finished.1.notify_all();
                }
                Shutdown {
                    drained: error.is_none(),
                    error,
                }
            }));
        }
        let runtime = ModelRuntime {
            ingress: RuntimeIngress::DpEp {
                senders,
                router: router.clone(),
                coordinator: coordinator.clone(),
                dual_ingress: Some(dual_ingress.clone()),
            },
            stop,
            healthy,
            config,
            event_capacity: 256,
            input_store: None,
            admin_tx: disabled_dp_ep_admin_tx(),
            sleep_controller: Arc::new(Mutex::new(None)),
            sleep_state: Arc::new(Mutex::new(crate::execution::SleepStatus::default())),
            sleep_transitioning: Arc::new(AtomicBool::new(false)),
            capacity,
            threads: Mutex::new(threads),
            shutdown: Mutex::new(None),
            finished,
            metrics,
        };
        (runtime, coordinator, router, dual_ingress, total_permits)
    }

    #[test]
    fn dual_ingress_rejects_enqueue_after_fail_all() {
        let (config, manifest, frontend) = dual_catalog_fixture(2);
        let router = Arc::new(DpRouter::new(4, config.limits.max_active));
        let dual = DualModeIngress::new(router, 4, 2);
        let metrics = Arc::new(super::super::super::metrics::Metrics::new(
            config.limits.pages * 4,
            config.contract.cache.page_tokens,
            0,
            config.completion_token_capacity,
        ));
        // Bounded capacity: 1 item fits, a 2-item group overflowing max_queue=2 is rejected
        // atomically without partial enqueue, and a 2nd single item fits.
        let (inc_a, mut stream_a) =
            make_dual_incoming(plain_prompt(vec![65, 66], 4, None), metrics.clone());
        dual.try_enqueue(vec![inc_a]).unwrap();
        let (inc_over1, _s_over1) =
            make_dual_incoming(plain_prompt(vec![67, 68], 4, None), metrics.clone());
        let (inc_over2, _s_over2) =
            make_dual_incoming(plain_prompt(vec![69, 70], 4, None), metrics.clone());
        let cap_err = dual.try_enqueue(vec![inc_over1, inc_over2]).unwrap_err();
        assert!(matches!(cap_err, Error::Admission(crate::AdmissionError::Capacity(_))), "got {cap_err:?}");
        assert_eq!(dual.inner.lock().unwrap().queued_items, 1);

        // close_and_fail_all fails buffered requests and permanently rejects later enqueues.
        dual.close_and_fail_all(&Error::execution(ExecutionError::Closed, "stopped"));
        assert!(matches!(
            stream_a.events.try_recv(),
            Ok(GenerationEvent::Error(_))
        ));
        let (inc_late, mut stream_late) =
            make_dual_incoming(plain_prompt(vec![65, 66, 67], 4, None), metrics);
        let closed_err = dual.try_enqueue(vec![inc_late]).unwrap_err();
        assert!(matches!(closed_err, Error::Admission(crate::AdmissionError::Unavailable(_))), "got {closed_err:?}");
        let inner = dual.inner.lock().unwrap();
        assert_eq!(inner.queue.len(), 0);
        assert_eq!(inner.queued_items, 0);
        drop(inner);
        assert!(matches!(
            stream_late.events.try_recv(),
            Err(tokio::sync::mpsc::error::TryRecvError::Disconnected)
        ));

        // ModelRuntime::generate_many returns Unavailable post-close without leaking permits.
        let fabric = Arc::new(MockEpFabric::new(4, 1024));
        let (runtime, _coord, _router, rt_dual, total_permits) = spawn_dual_mode_runtime(
            Arc::new(config),
            manifest,
            Arc::new(frontend),
            fabric,
            4,
        );
        rt_dual.close_and_fail_all(&Error::execution(ExecutionError::Closed, "rank exited"));
        let err = runtime
            .generate_many(vec![plain_prompt(vec![65, 66, 67], 4, None)])
            .err()
            .expect("generate_many after close_and_fail_all must fail");
        assert!(matches!(err, Error::Admission(crate::AdmissionError::Unavailable(_))), "got {err:?}");
        assert_eq!(runtime.capacity.available_permits(), total_permits);
        let _ = runtime.close();
    }

    #[test]
    fn narrow_capacity_deferral_and_asymmetric_reject() {
        let (mut config, manifest, frontend) = dual_catalog_fixture(2);
        config.limits.pages = 3; // page_tokens=64 -> each 70-token prompt needs 2 pages.
        let config = Arc::new(config);
        let frontend = Arc::new(frontend);
        let fabric = Arc::new(MockEpFabric::new(4, 1024));
        let (coordinator, router, dual_ingress, metrics, stop, _senders, threads) =
            spawn_dual_mode_cluster(
                config.clone(),
                manifest,
                frontend,
                fabric,
                Vec::new(),
            );
        let p1 = plain_prompt(vec![65; 70], 4, None);
        let p2 = plain_prompt(vec![66; 70], 4, None);
        let (inc1, s1) = make_dual_incoming(p1, metrics.clone());
        let (inc2, mut s2) = make_dual_incoming(p2, metrics.clone());
        dual_ingress.try_enqueue(vec![inc1, inc2]).unwrap();
        coordinator.wake_all();
        let (t1, _, _, _) = drain_generation(s1);
        assert_eq!(t1.len(), 4);

        let deadline = std::time::Instant::now() + Duration::from_secs(2);
        let mut t2 = Vec::new();
        let mut finished2 = false;
        while std::time::Instant::now() < deadline {
            match s2.events.try_recv() {
                Ok(GenerationEvent::Token(t)) => t2.push(t),
                Ok(GenerationEvent::Finished { .. }) => {
                    finished2 = true;
                    break;
                }
                Ok(GenerationEvent::Error(e) | GenerationEvent::AdmissionRejected(e)) => {
                    panic!("unexpected req2 error: {e}");
                }
                Ok(_) => {}
                Err(tokio::sync::mpsc::error::TryRecvError::Empty) => {
                    thread::sleep(Duration::from_millis(5));
                }
                Err(tokio::sync::mpsc::error::TryRecvError::Disconnected) => break,
            }
        }
        assert!(
            finished2 && t2.len() == 4,
            "KV-capacity-deferred Narrow request hung in worker.pending (finished={finished2}, tokens={})",
            t2.len()
        );

        // An oversized request exceeding the entire idle pool (3 * 64 = 192 tokens) must be
        // rejected with AdmissionRejected rather than deferring forever when idle.
        let (inc_big, mut s_big) =
            make_dual_incoming(plain_prompt(vec![67; 210], 4, None), metrics.clone());
        dual_ingress.try_enqueue(vec![inc_big]).unwrap();
        coordinator.wake_all();
        let ev = s_big.events.blocking_recv();
        assert!(
            matches!(ev, Some(GenerationEvent::AdmissionRejected(_))),
            "oversized idle Narrow request must be rejected, got {ev:?}"
        );

        stop.store(true, Ordering::Release);
        coordinator.wake_all();
        for h in threads {
            h.join().unwrap().unwrap();
        }
        assert_eq!(router.loads(), vec![0, 0, 0, 0]);
    }

    #[test]
    fn narrow_parked_capacity_exhaustion_is_bounded() {
        let (mut config, manifest, frontend) = dual_catalog_fixture(2);
        config.limits.pages = 4; // 4 * 64 = 256 tokens per rank.
        let config = Arc::new(config);
        let frontend = Arc::new(frontend);
        let fabric = Arc::new(MockEpFabric::new(4, 1024));
        let (coordinator, router, dual_ingress, metrics, stop, _senders, threads) =
            spawn_dual_mode_cluster(
                config.clone(),
                manifest,
                frontend,
                fabric,
                Vec::new(),
            );
        // p1 holds 3 pages (130..142 tokens). p2 initially fits in 1 page (58 + 2 = 60 <= 64),
        // then its reasoning_cut appends 10 close tokens (70 > 64 -> needs 2 pages), so p2
        // parks under capacity exhaustion while p1 is still active. Bounded pass-once retry
        // must let p1 finish instead of spinning infinitely on worker.parked, then resume p2.
        let p1 = plain_prompt(vec![65; 130], 12, None);
        let mut p2 = plain_prompt(vec![66; 58], 2, None);
        p2.reasoning_cut = Some(dual_budget_cut(vec![126; 10], 4));
        let (inc1, s1) = make_dual_incoming(p1, metrics.clone());
        let (inc2, s2) = make_dual_incoming(p2, metrics.clone());
        dual_ingress.try_enqueue(vec![inc1, inc2]).unwrap();
        coordinator.wake_all();
        let (t1, _, _, _) = drain_generation(s1);
        let (t2, _, _, _) = drain_generation(s2);
        assert_eq!(t1.len(), 12);
        assert!(t2.len() >= 2, "parked reasoning_cut request must complete: {t2:?}");
        assert_eq!(
            metrics.snapshot(true).reasoning_budget_cuts,
            1,
            "reasoning_budget_cuts must be counted once across all 4 Narrow ranks"
        );
        stop.store(true, Ordering::Release);
        coordinator.wake_all();
        for h in threads {
            h.join().unwrap().unwrap();
        }
        assert_eq!(router.loads(), vec![0, 0, 0, 0]);
    }

    #[test]
    fn narrow_asymmetric_peer_rejection_notifies_owner() {
        let (config, manifest, frontend) = dual_catalog_fixture(2);
        let config = Arc::new(config);
        let frontend = Arc::new(frontend);
        let catalog = DpEpCatalog::from_manifest(&manifest, config.parallelism).unwrap();
        let coord = Arc::new(DpEpCoordinator::new(catalog));
        let metrics = Arc::new(super::super::super::metrics::Metrics::new(
            config.limits.pages * 4,
            config.contract.cache.page_tokens,
            0,
            config.completion_token_capacity,
        ));
        let (owner_inc, mut owner_stream) =
            make_dual_incoming(plain_prompt(vec![65; 12], 4, None), metrics.clone());
        let mut peer_incs: Vec<Incoming> = (1..4)
            .map(|r| {
                let mut rep = owner_inc.clone_shadow_replica();
                if r == 1 {
                    // Trigger AdmissionError::Invalid only on shadow rank 1 (max_top_logprobs == 0).
                    rep.prompt.logprobs = true;
                }
                rep
            })
            .collect();
        let mut all_incs = Vec::with_capacity(4);
        all_incs.push(owner_inc);
        all_incs.append(&mut peer_incs);
        let mut handles = Vec::new();
        for (rank, inc) in all_incs.into_iter().enumerate() {
            let cfg = config.clone();
            let fe = frontend.clone();
            let mf = manifest.clone();
            let m = metrics.clone();
            let c = coord.clone();
            handles.push(thread::spawn(move || {
                let stop = AtomicBool::new(false);
                let (_tx, rx) = mpsc::sync_channel(8);
                let (sched, dual_cat) =
                    configure_dual_rank_scheduler(&cfg, &mf, PolicyConfig::default()).unwrap();
                let mut worker = new_dp_ep_worker(&cfg, &fe, &stop, &m, sched, rx, 8);
                worker.dual_catalog = dual_cat;
                worker.admit_narrow_item(rank, inc, None, &c, None).unwrap()
            }));
        }
        for h in handles {
            assert_eq!(h.join().unwrap(), NarrowAdmitOutcome::Rejected);
        }
        assert!(
            matches!(
                owner_stream.events.try_recv(),
                Ok(GenerationEvent::AdmissionRejected(_))
            ),
            "owner must receive AdmissionRejected when a shadow rank rejects admission"
        );
    }

    #[test]
    fn dual_mode_escalates_image_conditioned_prompt_to_wide() {
        use crate::frontend::images::{
            ImageDescription, ImageEncoding, ImageGeometry, ImageInput, ImageLimits,
            ImageProcessor, ImageSettings, PreparedImageInput,
        };
        let (config, _, _) = dual_catalog_fixture(2);
        let router = Arc::new(DpRouter::new(4, config.limits.max_active));
        let dual = DualModeIngress::new(router, 4, 8);
        let metrics = Arc::new(super::super::super::metrics::Metrics::new(
            config.limits.pages * 4,
            config.contract.cache.page_tokens,
            0,
            config.completion_token_capacity,
        ));
        let mut prompt = plain_prompt(vec![65; 24], 4, None);
        let processor = Arc::new(
            ImageProcessor::load(ImageSettings::Moonvit {}, ImageLimits::default()).unwrap(),
        );
        prompt.conditioned_inputs.push(PreparedImageInput::new(
            ImageInput {
                description: ImageDescription {
                    identity: [1; 32],
                    width: 112,
                    height: 112,
                    geometry: ImageGeometry {
                        height: 112,
                        width: 112,
                        grid_thw: [1, 8, 8],
                        patches: 64,
                        tokens: 16,
                    },
                },
                source: processor.encoded_source(ImageEncoding::Png, Arc::from(&b"png"[..]), None),
            },
            4..20,
            0..16,
            processor,
        ));
        let (inc, _stream) = make_dual_incoming(prompt, metrics.clone());
        dual.try_enqueue(vec![inc]).unwrap();
        assert!(
            !dual.can_reenter_narrow(2),
            "Wide must not re-enter Narrow while an image-conditioned prompt is queued"
        );
        let decision = dual.decide_narrow_leader(
            2,
            NarrowSurvivingCounts::default(),
            NarrowCancelMasks::default(),
            None,
            false,
            NarrowStep::Idle,
        );
        assert!(
            matches!(decision, NarrowCycleDecision::TransitionToWide { .. }),
            "image-conditioned prompt must escalate to Wide instead of stalling in Narrow: {decision:?}"
        );
        // Multi-item groups drained to Wide stay co-located on a single owner rank.
        let (g0, _sg0) = make_dual_incoming(plain_prompt(vec![70; 12], 4, None), metrics.clone());
        let (g1, _sg1) = make_dual_incoming(plain_prompt(vec![70; 12], 4, None), metrics);
        dual.try_enqueue(vec![g0, g1]).unwrap();
        {
            let mut inner = dual.inner.lock().unwrap();
            for q in &mut inner.wide_queues {
                q.clear();
            }
            dual.route_queue_to_wide(&mut inner);
            let non_empty: Vec<usize> = inner
                .wide_queues
                .iter()
                .map(VecDeque::len)
                .filter(|&n| n > 0)
                .collect();
            assert_eq!(non_empty, vec![2], "multi-item group must route to one rank");
        }
    }

    #[test]
    fn separate_wide_and_narrow_scheduler_catalogs() {
        let (mut config, mut manifest, frontend) = dual_catalog_fixture(2);
        // Keep wide terminal_prefill256 while stripping narrow-terminal_prefill* so
        // narrow-prefill256 is standalone (no narrow terminal twin).
        assert!(
            manifest
                .graphs
                .iter()
                .any(|g| !g.is_narrow() && g.kind == GraphKind::TerminalPrefill),
            "fixture must include wide terminal_prefill"
        );
        manifest
            .graphs
            .retain(|g| !(g.is_narrow() && g.kind == GraphKind::TerminalPrefill));
        // Add a narrow-only narrow-resume3 (absent from wide) and confirm Wide never sees it.
        let nr1 = manifest
            .graphs
            .iter()
            .find(|g| g.is_narrow() && g.kind == GraphKind::Resume && g.batch_capacity == 1)
            .unwrap()
            .clone();
        let mut nr3 = nr1.clone();
        nr3.name = "narrow-resume3".into();
        nr3.batch_capacity = 3;
        nr3.packed_token_capacity = 3 * nr1.token_capacity;
        let mut nr3_sem = config.contract.graph(&nr1.name).unwrap().clone();
        nr3_sem.graph = nr3.name.clone();
        manifest.graphs.push(nr3);
        config.contract.graphs.push(nr3_sem);
        for (i, g) in manifest.graphs.iter_mut().enumerate() {
            g.handle = i + 1;
        }
        let catalog = DpEpCatalog::from_manifest(&manifest, config.parallelism).unwrap();
        let stop = AtomicBool::new(false);
        let metrics = Arc::new(super::super::super::metrics::Metrics::new(
            config.limits.pages * 4,
            config.contract.cache.page_tokens,
            0,
            config.completion_token_capacity,
        ));
        let (_tx, rx) = mpsc::sync_channel(8);
        let (sched, dual_cat) =
            configure_dual_rank_scheduler(&config, &manifest, PolicyConfig::default()).unwrap();
        let mut worker = new_dp_ep_worker(&config, &frontend, &stop, &metrics, sched, rx, 8);
        worker.dual_catalog = dual_cat;
        let backend = MockRankBackend::new(
            0,
            manifest.clone(),
            &config,
            Arc::new(MockEpFabric::new(1, 1024)),
            Vec::new(),
        );
        let tokens: Vec<u32> = vec![65; 40];
        let h = worker
            .scheduler
            .admit(crate::scheduler::RequestSpec {
                prompt_logprobs: false,
                message_boundaries: vec![],
                prompt: tokens,
                conditioning: vec![],
                max_new_tokens: 4,
                grammar_constrained: false,
                growable_output: false,
                preserve_message_anchor: false,
            })
            .unwrap();
        let init = worker.scheduler.plan_rank_local_maintenance().unwrap();
        worker
            .scheduler
            .commit(&init, crate::cache::Fence(1))
            .unwrap();
        let mut recs = vec![crate::execution::CompletionRecord::default(); 4];
        recs[h.slot as usize] = crate::execution::CompletionRecord {
            generation: h.generation as i64,
            submission_sequence: 1,
            consumed_tokens: 0,
            generated_tokens: 0,
            token_id: -1,
            status: 1,
            ..Default::default()
        };
        worker
            .scheduler
            .complete(crate::cache::Fence(1), &recs, Default::default())
            .unwrap();
        let step = plan_narrow_step(&worker, &backend, &catalog, 0, 0).unwrap();
        assert!(
            matches!(step, NarrowStep::Compute { .. }),
            "standalone narrow-prefill256 must run even when wide has terminal_prefill256, got {step:?}"
        );
        // Swap to Wide and confirm narrow-resume3 never leaked into the Wide catalog while
        // wide terminal_prefill IS active.
        sync_scheduler_mode(&mut worker, ExecutionMode::Wide).unwrap();
        assert!(
            worker
                .scheduler
                .capabilities()
                .completion_inputs
                .iter()
                .all(|((kind, batch, ..), _)| !(*kind == GraphKind::Resume && *batch == 3)),
            "narrow-only resume3 leaked into Wide scheduler catalog"
        );
        let wide_plan = worker.scheduler.plan_single_prefill(GraphKind::TerminalPrefill, 256);
        assert!(
            wide_plan.is_some(),
            "Wide scheduler must retain wide terminal_prefill256 after swap"
        );

        // best_speculative_graph_family fits packed_token_capacity instead of picking
        // the lowest packed_token_capacity by tuple order.
        let spec_catalog = DpEpCatalog {
            world_size: 4,
            ep_hetero_recv_tokens: 1024,
            dp_ep_narrow_max_fleet_concurrency: 2,
            graphs: vec![
                DpEpGraphInfo {
                    index: 0,
                    kind: GraphKind::Speculative,
                    collective_class: CollectiveClass::FullMainOnly,
                    batch_capacity: 2,
                    token_capacity: 8,
                    packed_token_capacity: 4,
                    prefill_capacity: 0,
                    confidence_width: 0,
                    effective_tokens: 4,
                    draft_tokens: 7,
                    packed_prefill: false,
                    single_strip: true,
                    is_narrow: true,
                },
                DpEpGraphInfo {
                    index: 1,
                    kind: GraphKind::Speculative,
                    collective_class: CollectiveClass::FullMainOnly,
                    batch_capacity: 2,
                    token_capacity: 8,
                    packed_token_capacity: 16,
                    prefill_capacity: 0,
                    confidence_width: 0,
                    effective_tokens: 16,
                    draft_tokens: 7,
                    packed_prefill: false,
                    single_strip: true,
                    is_narrow: true,
                },
            ],
            wide_indices: vec![],
            narrow_indices: vec![0, 1],
            zero_live_full_main: None,
            zero_live_encoder: None,
            has_standalone_packed_prefill: false,
            single_prefill_indices: vec![],
            single_full_main_prefill_indices: vec![],
            single_terminal_prefill_indices: vec![],
            packed_prefill_indices: vec![],
            packed_terminal_prefill_indices: vec![],
            decode_indices: vec![],
            speculative_indices: vec![],
            width_one_speculative_indices: vec![],
            narrow_has_standalone_packed_prefill: false,
            narrow_single_prefill_indices: vec![],
            narrow_single_full_main_prefill_indices: vec![],
            narrow_packed_prefill_indices: vec![],
            narrow_packed_terminal_prefill_indices: vec![],
        };
        assert_eq!(
            best_speculative_graph_family(&spec_catalog, 2, 8, 16, true, None),
            Some(1),
            "must select p=16 over lower-index p=4 when 2 lanes need 16 tokens"
        );
        assert_eq!(
            best_speculative_graph_family(&spec_catalog, 2, 3, 4, true, None),
            Some(0),
            "must still pick tightest fitting p=4 when 2 lanes need 4 tokens"
        );
        assert_eq!(
            best_speculative_graph_family(&spec_catalog, 2, 8, 24, true, None),
            Some(1),
            "when want_tokens exceeds all packed caps, must fall back to largest p=16"
        );
    }

    #[test]
    fn shadow_replica_tracks_publications_for_lockstep_scheduler() {
        let (config, manifest, frontend) = dual_catalog_fixture(2);
        let metrics = Arc::new(super::super::super::metrics::Metrics::new(
            config.limits.pages * 4,
            config.contract.cache.page_tokens,
            0,
            config.completion_token_capacity,
        ));
        // Shadow replica tracks publication counts identically to the owner rank.
        let (owner, _stream) =
            make_dual_incoming(plain_prompt(vec![65; 8], 4, None), metrics.clone());
        let shadow = owner.clone_shadow_replica();
        owner.emit(GenerationEvent::Token(66));
        shadow.emit(GenerationEvent::Token(66));
        assert_eq!(
            shadow.publications.get(),
            owner.publications.get(),
            "shadow replica must track publications so scheduler.published_output stays synchronized"
        );

        // Post-Wide cost/policy divergence on a 250-token prompt with anchor boundary at 200:
        // rank 0 exports LockedStepPlan and rank 1 materializes the exact same lane token count
        // with freshly re-quoted local checkpoints.
        let mut policy0 = PolicyConfig::default();
        policy0.checkpoint_extra_work_fraction = 0.0;
        let mut policy1 = PolicyConfig::default();
        policy1.checkpoint_extra_work_fraction = 1.0;
        let (mut sched0, _) =
            configure_dual_rank_scheduler(&config, &manifest, policy0).unwrap();
        let (mut sched1, _) =
            configure_dual_rank_scheduler(&config, &manifest, policy1).unwrap();
        let spec = crate::scheduler::RequestSpec {
            prompt_logprobs: false,
            message_boundaries: vec![200],
            prompt: vec![65; 250],
            conditioning: vec![],
            max_new_tokens: 4,
            grammar_constrained: false,
            growable_output: false,
            preserve_message_anchor: true,
        };
        let h0 = sched0.admit(spec.clone()).unwrap();
        let h1 = sched1.admit(spec).unwrap();
        for (sched, h) in [(&mut sched0, h0), (&mut sched1, h1)] {
            let init = sched.plan_rank_local_maintenance().unwrap();
            sched.commit(&init, crate::cache::Fence(1)).unwrap();
            let mut recs = vec![crate::execution::CompletionRecord::default(); 4];
            recs[h.slot as usize] = crate::execution::CompletionRecord {
                generation: h.generation as i64,
                submission_sequence: 1,
                status: 1,
                token_id: -1,
                ..Default::default()
            };
            sched
                .complete(crate::cache::Fence(1), &recs, Default::default())
                .unwrap();
        }
        let plan0 = sched0
            .plan_single_prefill(GraphKind::Prefill, 256)
            .or_else(|| sched0.plan_single_prefill(GraphKind::TerminalPrefill, 256))
            .expect("rank 0 prefill plan");
        let locked = sched0.export_locked_plan(&plan0);
        let plan1 = sched1
            .materialize_locked_plan(&locked)
            .expect("rank 1 must materialize rank 0's locked plan");
        let tokens0: Vec<usize> = plan0.lanes.iter().map(|l| l.tokens).collect();
        let tokens1: Vec<usize> = plan1.lanes.iter().map(|l| l.tokens).collect();
        assert_eq!(tokens0, tokens1, "materialized Narrow lane tokens must match rank 0");
        sched0.commit(&plan0, crate::cache::Fence(2)).unwrap();
        sched1.commit(&plan1, crate::cache::Fence(2)).unwrap();

        // publish_narrow ignores raw unsynchronized incoming.cancelled loads during
        // reasoning_cut parking so rank 0 and rank 1 park identically until the barrier cancel mask.
        let stop = AtomicBool::new(false);
        let mut p = plain_prompt(vec![65; 10], 1, None);
        p.reasoning_cut = Some(dual_budget_cut(vec![126], 4));
        let (inc0, _s0) = make_dual_incoming(p, metrics.clone());
        let inc1 = inc0.clone_shadow_replica();
        let mut parked_counts = Vec::new();
        for (rank_idx, inc) in [inc0, inc1].into_iter().enumerate() {
            let (_tx, rx) = mpsc::sync_channel(8);
            let (sched, dual_cat) =
                configure_dual_rank_scheduler(&config, &manifest, PolicyConfig::default()).unwrap();
            let mut w = new_dp_ep_worker(&config, &frontend, &stop, &metrics, sched, rx, 8);
            w.dual_catalog = dual_cat;
            w.enqueue(vec![inc]);
            let _ = w.admit().unwrap();
            let h = w.active[0].as_ref().unwrap().request;
            let init = w.scheduler.plan_rank_local_maintenance().unwrap();
            w.scheduler.commit(&init, crate::cache::Fence(1)).unwrap();
            let mut recs = vec![crate::execution::CompletionRecord::default(); 4];
            recs[h.slot as usize] = crate::execution::CompletionRecord {
                generation: h.generation as i64,
                submission_sequence: 1,
                consumed_tokens: 0,
                generated_tokens: 0,
                token_id: -1,
                status: 1,
                ..Default::default()
            };
            w.scheduler
                .complete(crate::cache::Fence(1), &recs, Default::default())
                .unwrap();
            let pf = w
                .scheduler
                .plan_single_prefill(GraphKind::TerminalPrefill, 256)
                .expect("terminal prefill plan");
            w.scheduler.commit(&pf, crate::cache::Fence(2)).unwrap();
            let mut pf_recs = vec![crate::execution::CompletionRecord::default(); 4];
            pf_recs[h.slot as usize] = crate::execution::CompletionRecord {
                generation: h.generation as i64,
                submission_sequence: 2,
                consumed_tokens: 10,
                generated_tokens: 1,
                token_id: 66,
                status: 2,
                ..Default::default()
            };
            w.scheduler
                .complete(crate::cache::Fence(2), &pf_recs, Default::default())
                .unwrap();
            if let Some(snap) = w.scheduler.plan_rank_local_snapshot() {
                w.scheduler.commit(&snap, crate::cache::Fence(3)).unwrap();
                let mut snap_recs = vec![crate::execution::CompletionRecord::default(); 4];
                snap_recs[h.slot as usize] = crate::execution::CompletionRecord {
                    generation: h.generation as i64,
                    submission_sequence: 3,
                    consumed_tokens: 10,
                    generated_tokens: 1,
                    token_id: -1,
                    status: 1,
                    ..Default::default()
                };
                w.scheduler
                    .complete(crate::cache::Fence(3), &snap_recs, Default::default())
                    .unwrap();
            }
            if rank_idx == 1 {
                w.active[0]
                    .as_ref()
                    .unwrap()
                    .incoming
                    .cancelled
                    .store(true, Ordering::Release);
            }
            let _ = w.publish_narrow().unwrap();
            parked_counts.push((w.active_count(), w.parked.len()));
        }
        assert_eq!(
            parked_counts,
            vec![(0, 1), (0, 1)],
            "both ranks must park identically under publish_narrow despite mid-step cancelled flag"
        );
    }

    #[test]
    fn narrow_metrics_not_inflated_by_world_size() {
        let (config, manifest, frontend) = dual_catalog_fixture(2);
        let per_rank_pages = config.limits.pages as u64;
        let config = Arc::new(config);
        let frontend = Arc::new(frontend);
        let fabric = Arc::new(MockEpFabric::new(4, 1024));
        let (coordinator, _router, dual_ingress, metrics, stop, _senders, threads) =
            spawn_dual_mode_cluster(config, manifest, frontend, fabric, Vec::new());
        let prompt_tokens: Vec<u32> = (0..43).map(|i| 65 + (i % 26)).collect();

        // Cold request: 43 prefill tokens, 10 generated tokens.
        let (inc0, s0) = make_dual_incoming(
            plain_prompt(prompt_tokens.clone(), 10, None),
            metrics.clone(),
        );
        dual_ingress.try_enqueue(vec![inc0]).unwrap();
        coordinator.wake_all();
        let (t0, reused0, _, _) = drain_generation(s0);
        assert_eq!(t0.len(), 10);
        assert_eq!(reused0, 0);

        // Exact-prompt hit: 43 reused tokens, 0 new prefill tokens, 6 generated tokens.
        let (inc1, s1) =
            make_dual_incoming(plain_prompt(prompt_tokens, 6, None), metrics.clone());
        dual_ingress.try_enqueue(vec![inc1]).unwrap();
        coordinator.wake_all();
        let (t1, reused1, _, _) = drain_generation(s1);
        assert_eq!(t1.len(), 6);
        assert_eq!(reused1, 43);

        stop.store(true, Ordering::Release);
        coordinator.wake_all();
        for h in threads {
            h.join().unwrap().unwrap();
        }
        let snap = metrics.snapshot(true);
        let prom = metrics.render();
        assert_eq!(snap.generated_tokens, 16, "generated_tokens inflated: {snap:?}");
        assert_eq!(snap.prefill_tokens, 43, "prefill_tokens inflated: {snap:?}");
        assert_eq!(snap.reused_tokens, 43, "reused_tokens inflated: {snap:?}");
        assert_eq!(snap.active, 0, "idle active gauge must be 0: {snap:?}");
        assert!(
            snap.accepted_drafts <= snap.generated_tokens,
            "accepted_drafts inflated above generated_tokens: {snap:?}"
        );
        assert!(
            snap.verification_rounds <= snap.generated_tokens,
            "verification_rounds inflated: {snap:?}"
        );
        assert!(
            snap.draft_steps <= snap.generated_tokens * 2,
            "draft_steps inflated: {snap:?}"
        );
        assert_eq!(
            snap.free_pages + snap.cached_pages,
            per_rank_pages * 4,
            "physical free_pages + cached_pages must remain 4x per-rank pool sum: {snap:?}"
        );
        assert!(
            prom.contains("flare_cache_lookups_total 2\n"),
            "cache_lookups_total must be 2 (not 8), got:\n{}",
            prom.lines()
                .filter(|l| l.contains("cache_"))
                .collect::<Vec<_>>()
                .join("\n")
        );
        assert!(
            prom.contains("flare_cache_hits_total 1\n"),
            "cache_hits_total must be 1 (not 4), got:\n{}",
            prom.lines()
                .filter(|l| l.contains("cache_"))
                .collect::<Vec<_>>()
                .join("\n")
        );
    }

    #[test]
    fn dp4_ep4_dual_mode_responses_match_bounded_lifecycle_invariants() {
        let (config, manifest, frontend) = dual_catalog_fixture(2);
        let config = Arc::new(config);
        let frontend = Arc::new(frontend);
        let fabric = Arc::new(MockEpFabric::new(4, 1024));
        let (runtime, coordinator, router, _dual, total_permits) =
            spawn_dual_mode_runtime(config, manifest, frontend, fabric.clone(), 4);
        assert_eq!(coordinator.mode(), ExecutionMode::Narrow);

        // 1. Narrow C1 request through public ModelRuntime::generate_many.
        let mut g1 = runtime
            .generate_many(vec![plain_prompt(vec![65; 12], 6, None)])
            .unwrap();
        let (t1, _, _, _) = drain_generation(g1.pop().unwrap());
        assert_eq!(t1.len(), 6);
        assert_eq!(coordinator.mode(), ExecutionMode::Narrow);
        // Wait for the owning rank to run `clear_active_slot` and drop `Incoming._capacity` after
        // transmitting `GenerationEvent::Finished`, before checking synchronous rejection permits.
        for _ in 0..2000 {
            if runtime.capacity.available_permits() == total_permits {
                break;
            }
            thread::sleep(Duration::from_millis(1));
        }
        assert_eq!(runtime.capacity.available_permits(), total_permits);

        // 2. Atomic prompt_logprobs rejection leaves permits and Narrow mode intact.
        let mut bad = plain_prompt(vec![66; 8], 4, None);
        bad.prompt_logprobs = true;
        let bad_err = runtime
            .generate_many(vec![plain_prompt(vec![67; 8], 4, None), bad])
            .err()
            .expect("prompt_logprobs must be rejected on DP-EP");
        assert!(matches!(bad_err, Error::Admission(crate::AdmissionError::Feature(_))), "got {bad_err:?}");
        assert_eq!(runtime.capacity.available_permits(), total_permits);
        assert_eq!(coordinator.mode(), ExecutionMode::Narrow);

        // 3. Capacity overflow batch (> total_permits) rejected atomically without permit leak.
        let too_many: Vec<_> = (0..=total_permits)
            .map(|i| plain_prompt(vec![68 + (i as u32 % 10); 8], 2, None))
            .collect();
        let cap_err = runtime
            .generate_many(too_many)
            .err()
            .expect("oversized batch must hit AdmissionError::Capacity");
        assert!(matches!(cap_err, Error::Admission(crate::AdmissionError::Capacity(_))), "got {cap_err:?}");
        assert_eq!(runtime.capacity.available_permits(), total_permits);

        // 4. Mid-flight Narrow -> Wide burst (5 concurrent + 2-item sibling group) & Wide -> Narrow re-entry.
        let mut long_g = runtime
            .generate_many(vec![plain_prompt(vec![70; 10], 24, None)])
            .unwrap();
        let mut long_stream = long_g.pop().unwrap();
        let _ = long_stream
            .first_token
            .take()
            .unwrap()
            .blocking_recv()
            .unwrap();
        let burst: Vec<_> = (0..4u32)
            .map(|i| plain_prompt(vec![72 + i; 14], 6, None))
            .collect();
        let burst_streams = runtime.generate_many(burst).unwrap();
        let group_streams = runtime
            .generate_many(vec![
                plain_prompt(vec![80; 14], 6, None),
                plain_prompt(vec![80; 14], 6, None),
            ])
            .unwrap();
        assert_eq!(drain_generation(long_stream).0.len(), 24);
        for s in burst_streams.into_iter().chain(group_streams) {
            assert_eq!(drain_generation(s).0.len(), 6);
        }
        assert!(
            fabric.launches().iter().any(|(_, _, kind, is_narrow, _)| {
                !*is_narrow
                    && matches!(
                        kind,
                        GraphKind::Speculative | GraphKind::Prefill | GraphKind::TerminalPrefill
                    )
            }),
            "burst must exercise Wide compute graphs"
        );
        for _ in 0..200 {
            if coordinator.mode() == ExecutionMode::Narrow {
                break;
            }
            thread::sleep(Duration::from_millis(5));
        }
        assert_eq!(coordinator.mode(), ExecutionMode::Narrow);

        // 5. Mid-flight cancel in Narrow alongside surviving sibling.
        let mut pair = runtime
            .generate_many(vec![
                plain_prompt(vec![82; 10], 40, None),
                plain_prompt(vec![83; 10], 8, None),
            ])
            .unwrap();
        let sib = pair.pop().unwrap();
        let mut victim = pair.pop().unwrap();
        let _ = victim.first_token.take().unwrap().blocking_recv().unwrap();
        victim.cancel();
        let (_, _, _, v_term) = drain_generation(victim);
        assert!(matches!(
            v_term,
            crate::output::Termination::Cancelled | crate::output::Termination::OutputLimit
        ));
        assert_eq!(drain_generation(sib).0.len(), 8);

        // 6. Clean close, post-close Unavailable rejection, full permit/load/outcome conservation.
        let shutdown = runtime.close();
        assert!(shutdown.drained && shutdown.error.is_none(), "shutdown: {shutdown:?}");
        let post_err = runtime
            .generate_many(vec![plain_prompt(vec![90; 8], 4, None)])
            .err()
            .expect("generate_many after close must fail");
        assert!(matches!(post_err, Error::Admission(crate::AdmissionError::Unavailable(_))), "got {post_err:?}");
        assert_eq!(runtime.capacity.available_permits(), total_permits);
        assert_eq!(router.loads(), vec![0, 0, 0, 0]);
        let snap = runtime.metrics.snapshot(true);
        let cancelled = runtime.metrics.cancelled.load(Ordering::Relaxed);
        assert_eq!(
            snap.completed + cancelled + snap.failed,
            10,
            "every accepted request must resolve to exactly one terminal outcome: completed={} cancelled={} failed={}",
            snap.completed,
            cancelled,
            snap.failed
        );
    }

    #[test]
    fn narrow_asymmetric_snapshot_drain_with_deferred_request_does_not_deadlock() {
        let (mut config, manifest, frontend) = dual_catalog_fixture(2);
        config.limits.pages = 5;
        config.limits.snapshots = 2;
        let config = Arc::new(config);
        let frontend = Arc::new(frontend);
        let fabric = Arc::new(MockEpFabric::new(4, 1024));
        let catalog = DpEpCatalog::from_manifest(&manifest, config.parallelism).unwrap();
        let coordinator = Arc::new(DpEpCoordinator::new(catalog));
        let router = Arc::new(DpRouter::new(4, config.limits.max_active));
        let dual_ingress = Arc::new(DualModeIngress::new(router.clone(), 4, 16));
        let metrics = Arc::new(super::super::super::metrics::Metrics::new(
            config.limits.pages * 4,
            config.contract.cache.page_tokens,
            0,
            config.completion_token_capacity,
        ));
        let fleet_metrics = Arc::new(DpEpFleetMetrics::new(metrics.clone(), 4));
        let stop = Arc::new(AtomicBool::new(false));
        let mut senders = Vec::with_capacity(4);
        let mut threads = Vec::new();
        for rank in 0..4 {
            let (tx, rx) = mpsc::sync_channel::<Vec<Incoming>>(16);
            senders.push(tx);
            let r_cfg = config.clone();
            let r_fe = frontend.clone();
            let r_stop = stop.clone();
            let r_metrics = metrics.clone();
            let r_fleet = fleet_metrics.clone();
            let r_coord = coordinator.clone();
            let r_dual = dual_ingress.clone();
            let r_manifest = manifest.clone();
            let r_fabric = fabric.clone();
            threads.push(thread::spawn(move || {
                let (mut scheduler, dual_catalog_state) =
                    configure_dual_rank_scheduler(&r_cfg, &r_manifest, PolicyConfig::default())?;
                if rank == 0 {
                    scheduler.share_snapshot_pages(&[0..0, 0..0])?;
                } else {
                    scheduler.share_snapshot_pages(&[0..5, 0..5])?;
                }
                let inputs = crate::model::Inputs::new(&r_cfg, &r_manifest)?;
                let mut worker =
                    new_dp_ep_worker(&r_cfg, &r_fe, &r_stop, &r_metrics, scheduler, rx, 16);
                worker.inputs = Some(inputs);
                worker.dual_catalog = dual_catalog_state;
                r_fleet.update_worker(rank, &worker, r_coord.mode() == ExecutionMode::Narrow);
                let mut backend =
                    MockRankBackend::new(rank, r_manifest, &r_cfg, r_fabric, Vec::new());
                run_dp_ep_rank_with_ingress(
                    rank,
                    &mut worker,
                    &mut backend,
                    &r_coord,
                    &r_fleet,
                    Some(&r_dual),
                )
            }));
        }
        // Each 140-token request needs 3 pages; with 5 pages per rank, p2 stays deferred in
        // `worker.pending` while p1 executes. Only rank 0 has unaliased snapshot slots, so rank 0
        // drains a rank-local `Snapshot` while peers do not.
        let mut p1 = plain_prompt(vec![65; 140], 6, None);
        p1.message_boundaries = vec![70];
        let p2 = plain_prompt(vec![66; 140], 4, None);
        let (inc1, mut s1) = make_dual_incoming(p1, metrics.clone());
        let (inc2, mut s2) = make_dual_incoming(p2, metrics.clone());
        dual_ingress.try_enqueue(vec![inc1, inc2]).unwrap();
        coordinator.wake_all();

        let wait_stream = |stream: &mut super::super::Generation, expected: usize| -> Result<()> {
            let deadline = std::time::Instant::now() + Duration::from_secs(3);
            let mut count = 0usize;
            while std::time::Instant::now() < deadline {
                match stream.events.try_recv() {
                    Ok(GenerationEvent::Token(_)) => count += 1,
                    Ok(GenerationEvent::Finished { .. }) => {
                        return if count == expected {
                            Ok(())
                        } else {
                            Err(format!("expected {expected} tokens, got {count}").into())
                        };
                    }
                    Ok(GenerationEvent::Error(e) | GenerationEvent::AdmissionRejected(e)) => {
                        return Err(format!("unexpected stream error: {e}").into());
                    }
                    Ok(_) => {}
                    Err(tokio::sync::mpsc::error::TryRecvError::Empty) => {
                        thread::sleep(Duration::from_millis(5));
                    }
                    Err(tokio::sync::mpsc::error::TryRecvError::Disconnected) => {
                        return Err("stream disconnected before Finished".into());
                    }
                }
            }
            Err(format!(
                "timed out waiting for {expected} tokens (got {count}, any_waiting_at_wave={}, aborted={:?})",
                coordinator.any_waiting_at_wave(),
                coordinator.is_aborted()
            )
            .into())
        };
        let r1 = wait_stream(&mut s1, 6);
        let r2 = if r1.is_ok() {
            wait_stream(&mut s2, 4)
        } else {
            Ok(())
        };
        if r1.is_err() || r2.is_err() {
            stop.store(true, Ordering::Release);
            coordinator.abort("test timeout abort".into());
            for h in threads {
                let _ = h.join();
            }
            panic!("narrow asymmetric snapshot drain failed: r1={r1:?} r2={r2:?}");
        }
        let snapshot_ranks: std::collections::BTreeSet<usize> = fabric
            .launches()
            .into_iter()
            .filter(|(_, _, kind, _, _)| *kind == GraphKind::Snapshot)
            .map(|(rank, _, _, _, _)| rank)
            .collect();
        assert!(
            snapshot_ranks.contains(&0) && snapshot_ranks.len() < 4,
            "expected rank-local Snapshot drain on a strict subset of ranks including rank 0, got {snapshot_ranks:?}"
        );
        stop.store(true, Ordering::Release);
        coordinator.wake_all();
        for h in threads {
            h.join().unwrap().unwrap();
        }
        assert_eq!(router.loads(), vec![0, 0, 0, 0]);
    }

    #[test]
    fn narrow_stage2_asymmetric_snapshot_alias_cold_fallback_stays_in_lockstep() {
        let (mut config, manifest, frontend) = dual_catalog_fixture(2);
        config.limits.pages = 7;
        config.limits.snapshots = 4;
        let config = Arc::new(config);
        let frontend = Arc::new(frontend);
        let catalog = DpEpCatalog::from_manifest(&manifest, config.parallelism).unwrap();
        let coord = Arc::new(DpEpCoordinator::new(catalog));
        let metrics = Arc::new(super::super::super::metrics::Metrics::new(
            config.limits.pages * 4,
            config.contract.cache.page_tokens,
            0,
            config.completion_token_capacity,
        ));
        let aliases = [0..0, 4..7, 4..7, 4..7];
        let unrelated = vec![50u32; 70];
        let prefix = vec![65u32; 70];
        let mut query = prefix.clone();
        query.extend(std::iter::repeat_n(66u32, 200));

        // Rank 1 owns the request so `owned_cache_delta` covers an owner that initially restored
        // before rolling back to cold admission.
        let (owner_inc, _owner_stream) =
            make_dual_incoming(plain_prompt(query.clone(), 4, None), metrics.clone());
        let rank_incs: Vec<Incoming> = (0..4)
            .map(|r| {
                if r == 1 {
                    make_dual_incoming(plain_prompt(query.clone(), 4, None), metrics.clone()).0
                } else {
                    owner_inc.clone_shadow_replica()
                }
            })
            .collect();
        drop(owner_inc);

        let barrier = Arc::new(std::sync::Barrier::new(4));
        let locked_init = Arc::new(Mutex::new(None));
        let mut handles = Vec::new();
        for (rank, inc) in rank_incs.into_iter().enumerate() {
            let cfg = config.clone();
            let fe = frontend.clone();
            let mf = manifest.clone();
            let m = metrics.clone();
            let c = coord.clone();
            let b = barrier.clone();
            let l_init = locked_init.clone();
            let unrelated_r = unrelated.clone();
            let prefix_r = prefix.clone();
            let aliases_r = aliases.clone();
            handles.push(thread::spawn(move || {
                let stop = AtomicBool::new(false);
                let (_tx, rx) = mpsc::sync_channel(8);
                let (mut sched, dual_cat) =
                    configure_dual_rank_scheduler(&cfg, &mf, PolicyConfig::default()).unwrap();
                sched.share_snapshot_pages(&aliases_r).unwrap();
                let mut worker = new_dp_ep_worker(&cfg, &fe, &stop, &m, sched, rx, 8);
                worker.inputs = Some(crate::model::Inputs::new(&cfg, &mf).unwrap());
                worker.dual_catalog = dual_cat;
                let local_fabric = Arc::new(MockEpFabric::new(1, 1024));
                let mut backend = MockRankBackend::new(0, mf, &cfg, local_fabric, Vec::new());

                let warm = |worker: &mut Worker<'_>,
                            backend: &mut MockRankBackend,
                            tokens: Vec<u32>| {
                    let (w_inc, _w_stream) =
                        make_dual_incoming(plain_prompt(tokens, 1, None), m.clone());
                    worker.enqueue(vec![w_inc]);
                    let _ = worker.admit().unwrap();
                    while worker.active_count() > 0 {
                        if let Some(plan) = worker.scheduler.plan_rank_local() {
                            let gi = crate::model::catalog::select_shape_with_drafts(
                                worker.config,
                                backend.manifest(),
                                plan.kind,
                                plan.batch_capacity,
                                plan.token_capacity,
                                plan.prefill_capacity(),
                                plan.packed_token_capacity,
                                plan.draft_tokens,
                                crate::execution::SamplingMode::General,
                            )
                            .unwrap();
                            execute_active_single_phase(worker, backend, &c, gi, &plan).unwrap();
                        } else {
                            let step =
                                plan_narrow_step(worker, backend, c.catalog(), 0, 0).unwrap();
                            let (gi, locked) = match step {
                                NarrowStep::Maintenance { graph_index, plan }
                                | NarrowStep::Resume { graph_index, plan }
                                | NarrowStep::Compute {
                                    graph_index, plan, ..
                                } => (graph_index, plan),
                                NarrowStep::Idle => break,
                            };
                            let mat = worker.scheduler.materialize_locked_plan(&locked).unwrap();
                            execute_active_single_phase(worker, backend, &c, gi, &mat).unwrap();
                        }
                        let _ = worker.publish().unwrap();
                    }
                };
                if rank == 0 {
                    // Simulate prior Wide traffic occupying snapshot slot 0 (`0..0`).
                    warm(&mut worker, &mut backend, unrelated_r);
                }
                warm(&mut worker, &mut backend, prefix_r);

                let probe = worker
                    .scheduler
                    .plan_admission_with_core_parameters(
                        &inc.spec(!cfg.speculative_widths.is_empty()),
                        &inc.prompt.core_parameters,
                    )
                    .unwrap();
                assert!(probe.has_prefix_hit(), "rank {rank} expected resident prefix hit");
                assert_eq!(probe.resident_tokens(), 70, "rank {rank} resident mismatch");

                b.wait();
                let outcome = worker.admit_narrow_item(rank, inc, None, &c, None).unwrap();
                let (slot, phase, consumed) = {
                    let active = worker
                        .active
                        .iter()
                        .flatten()
                        .next()
                        .expect("admitted active request");
                    let live = worker.scheduler.request(active.request).unwrap();
                    (active.request.slot, live.phase, live.consumed_tokens)
                };
                if rank == 0 {
                    let plan = worker
                        .scheduler
                        .plan_rank_local_maintenance()
                        .expect("rank 0 Init plan");
                    assert_eq!(plan.kind, GraphKind::Init);
                    *l_init.lock().unwrap() = Some(worker.scheduler.export_locked_plan(&plan));
                }
                b.wait();
                let locked = l_init.lock().unwrap().clone().unwrap();
                let materialized = worker
                    .scheduler
                    .materialize_locked_plan(&locked)
                    .expect("all ranks must materialize rank 0's locked Init plan");
                assert_eq!(materialized.kind, GraphKind::Init);
                (rank, outcome, slot, phase, consumed)
            }));
        }
        let results: Vec<_> = handles.into_iter().map(|h| h.join().unwrap()).collect();
        for (rank, outcome, slot, phase, consumed) in &results {
            assert_eq!(
                *phase,
                crate::scheduler::RequestPhase::Initialize,
                "rank {rank} diverged from unanimous cold fallback: {results:?}"
            );
            assert_eq!(*consumed, 0, "rank {rank} consumed_tokens diverged: {results:?}");
            assert_eq!(*slot, results[0].2, "rank {rank} slot diverged: {results:?}");
            if *rank == 1 {
                assert_eq!(
                    *outcome,
                    NarrowAdmitOutcome::Admitted {
                        owned_cache_delta: (1, 0, 0),
                    },
                    "owner rank cache delta must reflect the committed cold admission"
                );
            } else {
                assert_eq!(
                    *outcome,
                    NarrowAdmitOutcome::Admitted {
                        owned_cache_delta: (0, 0, 0),
                    }
                );
            }
        }
    }

    fn run_narrow_asymmetric_starvation_case(aliased_rank: usize) {
        let (mut config, manifest, frontend) = dual_catalog_fixture(2);
        config.limits.pages = 8;
        config.limits.snapshots = 4;
        let config = Arc::new(config);
        let frontend = Arc::new(frontend);
        let fabric = Arc::new(MockEpFabric::new(4, 1024));
        let catalog = DpEpCatalog::from_manifest(&manifest, config.parallelism).unwrap();
        let coordinator = Arc::new(DpEpCoordinator::new(catalog));
        let router = Arc::new(DpRouter::new(4, config.limits.max_active));
        let dual_ingress = Arc::new(DualModeIngress::new(router.clone(), 4, 16));
        let metrics = Arc::new(super::super::super::metrics::Metrics::new(
            config.limits.pages * 4,
            config.contract.cache.page_tokens,
            0,
            config.completion_token_capacity,
        ));
        let fleet_metrics = Arc::new(DpEpFleetMetrics::new(metrics.clone(), 4));
        let stop = Arc::new(AtomicBool::new(false));
        let (ready_tx, ready_rx) = mpsc::channel::<()>();
        let aliases = [0..0, 5..8, 5..8, 5..8];
        let unrelated = vec![50u32; 70];
        let prefix = vec![65u32; 70];

        let mut threads = Vec::new();
        for rank in 0..4 {
            let r_cfg = config.clone();
            let r_fe = frontend.clone();
            let r_stop = stop.clone();
            let r_metrics = metrics.clone();
            let r_fleet = fleet_metrics.clone();
            let r_coord = coordinator.clone();
            let r_dual = dual_ingress.clone();
            let r_manifest = manifest.clone();
            let r_fabric = fabric.clone();
            let r_ready = ready_tx.clone();
            let r_aliases = aliases.clone();
            let r_unrelated = unrelated.clone();
            let r_prefix = prefix.clone();
            threads.push(thread::spawn(move || -> Result<u64> {
                let (_tx, rx) = mpsc::sync_channel::<Vec<Incoming>>(16);
                let (mut scheduler, dual_catalog_state) =
                    configure_dual_rank_scheduler(&r_cfg, &r_manifest, PolicyConfig::default())?;
                scheduler.share_snapshot_pages(&r_aliases)?;
                let mut worker =
                    new_dp_ep_worker(&r_cfg, &r_fe, &r_stop, &r_metrics, scheduler, rx, 16);
                worker.inputs = Some(crate::model::Inputs::new(&r_cfg, &r_manifest)?);
                worker.dual_catalog = dual_catalog_state;
                let warm_fabric = Arc::new(MockEpFabric::new(1, 1024));
                let mut warm_backend =
                    MockRankBackend::new(0, r_manifest.clone(), &r_cfg, warm_fabric, Vec::new());
                let warm = |worker: &mut Worker<'_>,
                            backend: &mut MockRankBackend,
                            tokens: Vec<u32>|
                 -> Result<()> {
                    let (w_inc, _w_stream) =
                        make_dual_incoming(plain_prompt(tokens, 1, None), r_metrics.clone());
                    worker.enqueue(vec![w_inc]);
                    let _ = worker.admit()?;
                    while worker.active_count() > 0 {
                        if let Some(plan) = worker.scheduler.plan_rank_local() {
                            let gi = crate::model::catalog::select_shape_with_drafts(
                                worker.config,
                                backend.manifest(),
                                plan.kind,
                                plan.batch_capacity,
                                plan.token_capacity,
                                plan.prefill_capacity(),
                                plan.packed_token_capacity,
                                plan.draft_tokens,
                                crate::execution::SamplingMode::General,
                            )?;
                            execute_active_single_phase(worker, backend, &r_coord, gi, &plan)?;
                        } else {
                            let step = plan_narrow_step(worker, backend, r_coord.catalog(), 0, 0)?;
                            let (gi, locked) = match step {
                                NarrowStep::Maintenance { graph_index, plan }
                                | NarrowStep::Resume { graph_index, plan }
                                | NarrowStep::Compute {
                                    graph_index, plan, ..
                                } => (graph_index, plan),
                                NarrowStep::Idle => break,
                            };
                            let mat = worker.scheduler.materialize_locked_plan(&locked)?;
                            execute_active_single_phase(worker, backend, &r_coord, gi, &mat)?;
                        }
                        let _ = worker.publish()?;
                    }
                    Ok(())
                };
                if rank == aliased_rank {
                    warm(&mut worker, &mut warm_backend, r_unrelated)?;
                }
                warm(&mut worker, &mut warm_backend, r_prefix.clone())?;
                let probe_spec = plain_prompt(r_prefix, 250, None);
                let (probe_inc, _probe_stream) = make_dual_incoming(probe_spec, r_metrics.clone());
                let probe = worker.scheduler.plan_admission_with_core_parameters(
                    &probe_inc.spec(!r_cfg.speculative_widths.is_empty()),
                    &probe_inc.prompt.core_parameters,
                )?;
                let st = worker.scheduler.stats();
                assert!(
                    probe.has_prefix_hit() && probe.resident_tokens() == 70,
                    "rank {rank} missing warmed prefix: hit={} resident={} stats={st:?}",
                    probe.has_prefix_hit(),
                    probe.resident_tokens()
                );
                if rank == aliased_rank {
                    assert_eq!(st.snapshot_backing_pages, 3);
                    assert_eq!(st.free_pages, 3);
                } else {
                    assert_eq!(st.snapshot_backing_pages, 0);
                    assert_eq!(st.free_pages, 7);
                }
                r_fleet.update_worker(rank, &worker, r_coord.mode() == ExecutionMode::Narrow);
                let _ = r_ready.send(());
                let mut backend =
                    MockRankBackend::new(rank, r_manifest, &r_cfg, r_fabric, Vec::new());
                backend.next_fence = warm_backend.next_fence;
                let res = run_dp_ep_rank_with_ingress(
                    rank,
                    &mut worker,
                    &mut backend,
                    &r_coord,
                    &r_fleet,
                    Some(&r_dual),
                );
                if let Err(err) = &res {
                    r_coord.abort(err.clone());
                }
                res?;
                Ok(worker.scheduler.stats().preemptions)
            }));
        }
        drop(ready_tx);
        for _ in 0..4 {
            ready_rx.recv().expect("rank thread failed during warmup");
        }

        let (inc, mut stream) = make_dual_incoming(plain_prompt(prefix, 250, None), metrics);
        dual_ingress.try_enqueue(vec![inc]).unwrap();
        coordinator.wake_all();

        let deadline = std::time::Instant::now() + Duration::from_secs(10);
        let mut generated = 0usize;
        let mut finished = false;
        while std::time::Instant::now() < deadline {
            if let Some(err) = coordinator.is_aborted() {
                stop.store(true, Ordering::Release);
                coordinator.wake_all();
                for h in threads {
                    let _ = h.join();
                }
                panic!(
                    "aliased_rank={aliased_rank} aborted after {generated} tokens: {err:?}"
                );
            }
            match stream.events.try_recv() {
                Ok(GenerationEvent::Token(_) | GenerationEvent::LogprobToken(_)) => {
                    generated += 1;
                }
                Ok(GenerationEvent::Finished { .. }) => {
                    finished = true;
                    break;
                }
                Ok(_) => {}
                Err(tokio::sync::mpsc::error::TryRecvError::Empty) => {
                    thread::sleep(Duration::from_millis(1));
                }
                Err(tokio::sync::mpsc::error::TryRecvError::Disconnected) => break,
            }
        }
        stop.store(true, Ordering::Release);
        coordinator.wake_all();
        if !finished {
            coordinator.abort("test timeout abort".into());
        }
        let preemptions: Vec<Result<u64>> = threads.into_iter().map(|h| h.join().unwrap()).collect();
        assert!(
            finished && generated == 250,
            "aliased_rank={aliased_rank} expected 250 tokens (finished={finished}, generated={generated}, aborted={:?}, preemptions={preemptions:?})",
            coordinator.is_aborted()
        );
        let counts: Vec<u64> = preemptions.into_iter().map(|r| r.unwrap()).collect();
        assert!(
            counts[0] >= 1 && counts.iter().all(|&c| c == counts[0]),
            "aliased_rank={aliased_rank} expected unanimous nonzero preemption counts across all ranks, got {counts:?}"
        );
        let restore_ranks: std::collections::BTreeSet<usize> = fabric
            .launches()
            .into_iter()
            .filter(|(_, _, kind, _, _)| *kind == GraphKind::Restore)
            .map(|(rank, _, _, _, _)| rank)
            .collect();
        assert_eq!(
            restore_ranks.len(),
            4,
            "aliased_rank={aliased_rank} expected initial unanimous Restore across all 4 ranks, got {restore_ranks:?}"
        );
        assert_eq!(coordinator.is_aborted().map(|e| e.to_string()), None);
        assert_eq!(router.loads(), vec![0, 0, 0, 0]);
    }

    #[test]
    fn narrow_asymmetric_reservation_starvation_on_leader_preempts_in_lockstep() {
        run_narrow_asymmetric_starvation_case(0);
    }

    #[test]
    fn narrow_asymmetric_reservation_starvation_on_peer_preempts_in_lockstep() {
        run_narrow_asymmetric_starvation_case(1);
    }

    fn run_narrow_asymmetric_terminal_snapshot_order_case(len_a: usize, len_b: usize) {
        struct RecordingBackend {
            inner: MockRankBackend,
            snapshot_ns: u64,
            prefills: Arc<Mutex<Vec<(usize, i64)>>>,
        }

        impl RankBackend for RecordingBackend {
            fn manifest(&self) -> &ExecutionManifest {
                self.inner.manifest()
            }
            fn next_fence(&self) -> Result<Fence> {
                self.inner.next_fence()
            }
            fn outstanding(&self) -> usize {
                self.inner.outstanding()
            }
            fn submit_step(
                &mut self,
                graph_index: usize,
                uploads: &[Upload<'_>],
                requires_empty_queue: bool,
                blocks_following: bool,
            ) -> Result<Option<Fence>> {
                let kind = self.inner.manifest().graphs[graph_index].kind;
                if kind.is_prefill() {
                    let read_i32s = |name: &str| -> Vec<i32> {
                        uploads
                            .iter()
                            .find(|u| u.buffer == name && u.offset == 0)
                            .map(|u| {
                                u.bytes
                                    .chunks_exact(4)
                                    .map(|c| i32::from_le_bytes(c.try_into().unwrap()))
                                    .collect()
                            })
                            .unwrap_or_default()
                    };
                    let live_rows = read_i32s("live_rows")
                        .first()
                        .copied()
                        .unwrap_or(0)
                        .max(0) as usize;
                    let slots = read_i32s("row_slot_ids");
                    let qlens = read_i32s("query_lengths");
                    let tokens: Vec<i64> = uploads
                        .iter()
                        .find(|u| u.buffer == "token_ids" && u.offset == 0)
                        .map(|u| {
                            u.bytes
                                .chunks_exact(8)
                                .map(|c| i64::from_le_bytes(c.try_into().unwrap()))
                                .collect()
                        })
                        .unwrap_or_default();
                    let mut offset = 0usize;
                    let mut log = self.prefills.lock().unwrap();
                    for row in 0..live_rows {
                        let slot = slots[row] as usize;
                        let first_tok = tokens.get(offset).copied().unwrap_or(-1);
                        log.push((slot, first_tok));
                        offset += qlens.get(row).copied().unwrap_or(0).max(0) as usize;
                    }
                }
                self.inner.submit_step(
                    graph_index,
                    uploads,
                    requires_empty_queue,
                    blocks_following,
                )
            }
            fn poll(&mut self) -> Result<Option<FrameCompletion>> {
                let mut done = self.inner.poll()?;
                if let Some(comp) = done.as_mut()
                    && self.inner.manifest().graphs[comp.graph_index].kind == GraphKind::Snapshot
                {
                    comp.timing.gpu_ns[0] = Some(self.snapshot_ns);
                }
                Ok(done)
            }
            fn park(&self) -> bool {
                self.inner.park()
            }
        }

        let (mut config, manifest, frontend) = dual_catalog_fixture(2);
        config.limits.pages = 16;
        config.limits.snapshots = 3;
        let config = Arc::new(config);
        let frontend = Arc::new(frontend);
        let fabric = Arc::new(MockEpFabric::new(4, 1024));
        let catalog = DpEpCatalog::from_manifest(&manifest, config.parallelism).unwrap();
        let coordinator = Arc::new(DpEpCoordinator::new(catalog));
        let router = Arc::new(DpRouter::new(4, config.limits.max_active));
        let dual_ingress = Arc::new(DualModeIngress::new(router.clone(), 4, 16));
        let metrics = Arc::new(super::super::super::metrics::Metrics::new(
            config.limits.pages * 4,
            config.contract.cache.page_tokens,
            0,
            config.completion_token_capacity,
        ));
        let fleet_metrics = Arc::new(DpEpFleetMetrics::new(metrics.clone(), 4));
        let stop = Arc::new(AtomicBool::new(false));
        let prefill_logs: Vec<Arc<Mutex<Vec<(usize, i64)>>>> =
            (0..4).map(|_| Arc::new(Mutex::new(Vec::new()))).collect();
        let (done_tx, done_rx) = mpsc::channel::<(usize, Result<()>)>();

        for rank in 0..4 {
            let (_tx, rx) = mpsc::sync_channel::<Vec<Incoming>>(16);
            let r_cfg = config.clone();
            let r_fe = frontend.clone();
            let r_stop = stop.clone();
            let r_metrics = metrics.clone();
            let r_fleet = fleet_metrics.clone();
            let r_coord = coordinator.clone();
            let r_dual = dual_ingress.clone();
            let r_manifest = manifest.clone();
            let r_fabric = fabric.clone();
            let r_prefills = prefill_logs[rank].clone();
            let r_done = done_tx.clone();
            thread::spawn(move || {
                let res = (|| -> Result<()> {
                    let (mut scheduler, dual_catalog_state) =
                        configure_dual_rank_scheduler(&r_cfg, &r_manifest, PolicyConfig::default())?;
                    if rank == 0 {
                        scheduler.share_snapshot_pages(&[0..0, 0..0, 0..0])?;
                    } else {
                        scheduler.share_snapshot_pages(&[0..16, 0..16, 0..16])?;
                    }
                    let mut worker =
                        new_dp_ep_worker(&r_cfg, &r_fe, &r_stop, &r_metrics, scheduler, rx, 16);
                    worker.inputs = Some(crate::model::Inputs::new(&r_cfg, &r_manifest)?);
                    worker.dual_catalog = dual_catalog_state;
                    r_fleet.update_worker(rank, &worker, r_coord.mode() == ExecutionMode::Narrow);
                    let mut backend = RecordingBackend {
                        inner: MockRankBackend::new(rank, r_manifest, &r_cfg, r_fabric, Vec::new()),
                        snapshot_ns: 1_000,
                        prefills: r_prefills,
                    };
                    run_dp_ep_rank_with_ingress(
                        rank,
                        &mut worker,
                        &mut backend,
                        &r_coord,
                        &r_fleet,
                        Some(&r_dual),
                    )
                })();
                if let Err(err) = &res {
                    r_coord.abort(err.clone());
                }
                let _ = r_done.send((rank, res));
            });
        }
        drop(done_tx);

        let wait_stream = |stream: &mut super::super::Generation| -> Result<usize> {
            let deadline = std::time::Instant::now() + Duration::from_secs(10);
            let mut count = 0usize;
            while std::time::Instant::now() < deadline {
                if let Some(err) = coordinator.is_aborted() {
                    return Err(err);
                }
                match stream.events.try_recv() {
                    Ok(GenerationEvent::Token(_) | GenerationEvent::LogprobToken(_)) => count += 1,
                    Ok(GenerationEvent::Finished { .. }) => return Ok(count),
                    Ok(_) => {}
                    Err(tokio::sync::mpsc::error::TryRecvError::Empty) => {
                        thread::sleep(Duration::from_millis(1));
                    }
                    Err(tokio::sync::mpsc::error::TryRecvError::Disconnected) => {
                        return Err("stream disconnected before Finished".into());
                    }
                }
            }
            Err("timed out waiting for stream completion".into())
        };

        // Warm one short request so rank 0 discovers the low measured Snapshot duration.
        let (warm_inc, mut warm_stream) =
            make_dual_incoming(plain_prompt(vec![90; 16], 1, None), metrics.clone());
        dual_ingress.try_enqueue(vec![warm_inc]).unwrap();
        coordinator.wake_all();
        assert_eq!(wait_stream(&mut warm_stream).unwrap(), 1);

        let mut pa = plain_prompt(vec![65; len_a], 35, None);
        pa.reasoning_cut = Some(dual_budget_cut(vec![126], 4));
        let mut pb = plain_prompt(vec![66; len_b], 35, None);
        pb.reasoning_cut = Some(dual_budget_cut(vec![126], 4));
        let (inc_a, mut stream_a) = make_dual_incoming(pa, metrics.clone());
        let (inc_b, mut stream_b) = make_dual_incoming(pb, metrics);
        dual_ingress.try_enqueue(vec![inc_a, inc_b]).unwrap();
        coordinator.wake_all();

        let ra = wait_stream(&mut stream_a);
        let rb = wait_stream(&mut stream_b);
        stop.store(true, Ordering::Release);
        coordinator.wake_all();

        let join_deadline = std::time::Instant::now() + Duration::from_secs(3);
        let mut exited = Vec::new();
        while exited.len() < 4 {
            let rem = join_deadline.saturating_duration_since(std::time::Instant::now());
            if rem.is_zero() {
                break;
            }
            match done_rx.recv_timeout(rem) {
                Ok(entry) => exited.push(entry),
                Err(_) => break,
            }
        }
        let hung_ranks = 4 - exited.len();
        let observed: Vec<Vec<(usize, i64)>> = prefill_logs
            .iter()
            .map(|l| l.lock().unwrap().clone())
            .collect();
        assert_eq!(
            hung_ranks,
            0,
            "ranks stranded after exit: ra={ra:?} rb={rb:?} aborted={:?} observed={observed:?}",
            coordinator.is_aborted()
        );
        assert_eq!(ra.unwrap(), 39);
        assert_eq!(rb.unwrap(), 39);
        for (rank, res) in exited {
            res.unwrap_or_else(|err| panic!("rank {rank} exited with error: {err:?}"));
        }
        for rank in 1..4 {
            assert_eq!(
                observed[rank], observed[0],
                "rank {rank} prefill slot/token sequence diverged from rank 0: {observed:?}"
            );
        }
        let snap_counts: Vec<usize> = (0..4)
            .map(|r| {
                fabric
                    .launches()
                    .into_iter()
                    .filter(|(rank, _, kind, _, _)| *rank == r && *kind == GraphKind::Snapshot)
                    .count()
            })
            .collect();
        assert!(
            snap_counts[0] >= 2 && snap_counts[1..].iter().all(|&c| c == 0),
            "expected asymmetric terminal Snapshot capture on rank 0 only, got {snap_counts:?}"
        );
        assert_eq!(router.loads(), vec![0, 0, 0, 0]);
    }

    #[test]
    fn narrow_asymmetric_terminal_snapshot_preserves_parked_order_for_equal_lengths() {
        run_narrow_asymmetric_terminal_snapshot_order_case(32, 32);
    }

    #[test]
    fn narrow_asymmetric_terminal_snapshot_preserves_parked_order_for_mismatched_lengths() {
        run_narrow_asymmetric_terminal_snapshot_order_case(32, 50);
    }

    #[test]
    fn narrow_execute_step_prepare_barrier_prevents_stranding_peer_in_collective() {
        let (config, manifest, frontend) = dual_catalog_fixture(2);
        let config = Arc::new(config);
        let frontend = Arc::new(frontend);
        let fabric = Arc::new(MockEpFabric::new(4, 1024));
        let catalog = DpEpCatalog::from_manifest(&manifest, config.parallelism).unwrap();
        let coordinator = Arc::new(DpEpCoordinator::new(catalog));
        let metrics = Arc::new(super::super::super::metrics::Metrics::new(
            config.limits.pages * 4,
            config.contract.cache.page_tokens,
            0,
            config.completion_token_capacity,
        ));
        let locked_step = Arc::new(Mutex::new(None));
        let ready = Arc::new(std::sync::Barrier::new(4));
        let (done_tx, done_rx) = mpsc::channel::<(usize, Result<(bool, bool)>)>();

        for rank in 0..4 {
            let r_cfg = config.clone();
            let r_fe = frontend.clone();
            let r_mf = manifest.clone();
            let r_metrics = metrics.clone();
            let r_coord = coordinator.clone();
            let r_fabric = fabric.clone();
            let r_step = locked_step.clone();
            let r_ready = ready.clone();
            let r_done = done_tx.clone();
            thread::spawn(move || {
                let stop = AtomicBool::new(false);
                let (_tx, rx) = mpsc::sync_channel::<Vec<Incoming>>(4);
                let (scheduler, dual_cat) =
                    configure_dual_rank_scheduler(&r_cfg, &r_mf, PolicyConfig::default()).unwrap();
                let mut worker = new_dp_ep_worker(&r_cfg, &r_fe, &stop, &r_metrics, scheduler, rx, 4);
                worker.inputs = Some(crate::model::Inputs::new(&r_cfg, &r_mf).unwrap());
                worker.dual_catalog = dual_cat;
                let prompt_len = if rank == 0 { 64 } else { 32 };
                let (inc, _stream) = make_dual_incoming(
                    plain_prompt(vec![65; prompt_len], 4, None),
                    r_metrics.clone(),
                );
                worker.enqueue(vec![inc]);
                let _ = worker.admit().unwrap();
                // Run rank-local Init independently so all ranks sit at RequestPhase::Prefill.
                let local_fabric = Arc::new(MockEpFabric::new(1, 1024));
                let mut init_backend =
                    MockRankBackend::new(0, r_mf.clone(), &r_cfg, local_fabric, Vec::new());
                let init_plan = worker.scheduler.plan_rank_local_maintenance().unwrap();
                let init_gi = crate::model::catalog::select_shape_with_drafts(
                    worker.config,
                    init_backend.manifest(),
                    init_plan.kind,
                    init_plan.batch_capacity,
                    init_plan.token_capacity,
                    init_plan.prefill_capacity(),
                    init_plan.packed_token_capacity,
                    init_plan.draft_tokens,
                    crate::execution::SamplingMode::General,
                )
                .unwrap();
                execute_active_single_phase(&mut worker, &mut init_backend, &r_coord, init_gi, &init_plan)
                    .unwrap();
                let mut backend =
                    MockRankBackend::new(rank, r_mf, &r_cfg, r_fabric, Vec::new());
                backend.next_fence = init_backend.next_fence;
                if rank == 0 {
                    let step =
                        plan_narrow_step(&worker, &backend, r_coord.catalog(), 0, 0).unwrap();
                    *r_step.lock().unwrap() = Some(step);
                }
                r_ready.wait();
                let step = r_step.lock().unwrap().clone().unwrap();
                let res = execute_narrow_step(rank, &mut worker, &mut backend, &r_coord, step);
                let _ = r_done.send((rank, res));
            });
        }
        drop(done_tx);

        let deadline = std::time::Instant::now() + Duration::from_secs(3);
        let mut results = Vec::new();
        while results.len() < 4 {
            let rem = deadline.saturating_duration_since(std::time::Instant::now());
            results.push(
                done_rx
                    .recv_timeout(rem)
                    .expect("rank stranded in execute_narrow_step despite prepare barrier"),
            );
        }
        for (rank, res) in results {
            assert!(res.is_err(), "rank {rank} unexpectedly succeeded on divergent step");
        }
        assert!(
            fabric.launches().is_empty(),
            "no rank may invoke backend.submit_step when pre-submit staging fails: {:?}",
            fabric.launches()
        );
        assert!(coordinator.is_aborted().is_some());
    }

    #[test]
    fn narrow_leaving_coordinated_preemption_flushes_deferred_pressure() {
        let (mut config, manifest, frontend) = dual_catalog_fixture(2);
        config.limits.pages = 8;
        config.limits.snapshots = 4;
        let stop = AtomicBool::new(false);
        let (_tx, rx) = mpsc::sync_channel::<Vec<Incoming>>(8);
        let metrics = Arc::new(super::super::super::metrics::Metrics::new(
            config.limits.pages * 4,
            config.contract.cache.page_tokens,
            0,
            config.completion_token_capacity,
        ));
        let catalog = DpEpCatalog::from_manifest(&manifest, config.parallelism).unwrap();
        let coordinator = DpEpCoordinator::new(catalog);
        let (mut scheduler, dual_cat) =
            configure_dual_rank_scheduler(&config, &manifest, PolicyConfig::default()).unwrap();
        scheduler.share_snapshot_pages(&[0..0, 5..8, 5..8, 5..8]).unwrap();
        let mut worker = new_dp_ep_worker(&config, &frontend, &stop, &metrics, scheduler, rx, 8);
        worker.inputs = Some(crate::model::Inputs::new(&config, &manifest).unwrap());
        worker.dual_catalog = dual_cat;
        let local_fabric = Arc::new(MockEpFabric::new(1, 1024));
        let mut backend = MockRankBackend::new(0, manifest, &config, local_fabric, Vec::new());

        let step_once = |worker: &mut Worker<'_>, backend: &mut MockRankBackend| {
            let (gi, plan) = if let Some(plan) = worker.scheduler.plan_rank_local() {
                let gi = crate::model::catalog::select_shape_with_drafts(
                    worker.config,
                    backend.manifest(),
                    plan.kind,
                    plan.batch_capacity,
                    plan.token_capacity,
                    plan.prefill_capacity(),
                    plan.packed_token_capacity,
                    plan.draft_tokens,
                    crate::execution::SamplingMode::General,
                )
                .unwrap();
                (gi, plan)
            } else {
                let step = plan_narrow_step(worker, backend, coordinator.catalog(), 0, 0).unwrap();
                let (gi, locked) = match step {
                    NarrowStep::Maintenance { graph_index, plan }
                    | NarrowStep::Resume { graph_index, plan }
                    | NarrowStep::Compute {
                        graph_index, plan, ..
                    } => (graph_index, plan),
                    NarrowStep::Idle => panic!("unexpected Idle while warming/stepping"),
                };
                let mat = worker.scheduler.materialize_locked_plan(&locked).unwrap();
                (gi, mat)
            };
            execute_active_single_phase(worker, backend, &coordinator, gi, &plan).unwrap();
        };
        let prefix = vec![65u32; 70];
        for tokens in [vec![50u32; 70], prefix.clone()] {
            let (inc, _stream) = make_dual_incoming(plain_prompt(tokens, 1, None), metrics.clone());
            worker.enqueue(vec![inc]);
            let _ = worker.admit().unwrap();
            while worker.active_count() > 0 {
                step_once(&mut worker, &mut backend);
                let _ = worker.publish().unwrap();
            }
        }
        worker.scheduler.set_coordinated_preemption(true).unwrap();
        let (inc, _stream) = make_dual_incoming(plain_prompt(prefix, 250, None), metrics.clone());
        worker.enqueue(vec![inc]);
        let _ = worker.admit().unwrap();
        loop {
            let pressure = worker.scheduler.inspect_reservation_pressure().unwrap();
            if pressure.starved {
                break;
            }
            step_once(&mut worker, &mut backend);
        }
        assert_eq!(worker.scheduler.stats().preemptions, 0);
        assert_eq!(worker.scheduler.newest_preemptable_decode_slot(), Some(0));
        worker.scheduler.set_coordinated_preemption(false).unwrap();
        assert_eq!(worker.scheduler.stats().preemptions, 1);
    }

    #[test]
    fn requote_locked_captures_preserves_peer_demand_epoch_under_clock_skew() {
        let (config, manifest, _frontend) = dual_catalog_fixture(2);
        let (mut sched0, _) =
            configure_dual_rank_scheduler(&config, &manifest, PolicyConfig::default()).unwrap();
        let (mut sched1, _) =
            configure_dual_rank_scheduler(&config, &manifest, PolicyConfig::default()).unwrap();

        let dummy_spec = || crate::scheduler::RequestSpec {
            prompt_logprobs: false,
            message_boundaries: vec![],
            prompt: vec![42; 16],
            conditioning: vec![],
            max_new_tokens: 1,
            grammar_constrained: false,
            growable_output: false,
            preserve_message_anchor: false,
        };
        let capture_spec = || crate::scheduler::RequestSpec {
            prompt_logprobs: false,
            message_boundaries: vec![200],
            prompt: vec![65; 250],
            conditioning: vec![],
            max_new_tokens: 4,
            grammar_constrained: false,
            growable_output: false,
            preserve_message_anchor: true,
        };
        let mut next_fence = 1u64;
        let run_init = |sched: &mut RequestScheduler,
                        h: crate::scheduler::RequestHandle,
                        fence: u64| {
            let init = sched.plan_rank_local_maintenance().unwrap();
            sched.commit(&init, crate::cache::Fence(fence)).unwrap();
            let mut recs = vec![crate::execution::CompletionRecord::default(); 4];
            recs[h.slot as usize] = crate::execution::CompletionRecord {
                generation: h.generation as i64,
                submission_sequence: fence as i64,
                status: 1,
                token_id: -1,
                ..Default::default()
            };
            sched
                .complete(crate::cache::Fence(fence), &recs, Default::default())
                .unwrap();
        };

        // Case 1: rank0.clock >> rank1.clock (asymmetric Wide traffic on rank 0).
        for _ in 0..10 {
            let h = sched0.admit(dummy_spec()).unwrap();
            sched0.cancel(h).unwrap();
        }
        let h0 = sched0.admit(capture_spec()).unwrap();
        let h1 = sched1.admit(capture_spec()).unwrap();
        let epoch0 = sched0.request_demand_epoch(h0);
        let epoch1 = sched1.request_demand_epoch(h1);
        assert!(
            epoch0 > epoch1 + 5,
            "expected rank0 demand_epoch ({epoch0}) >> rank1 ({epoch1})"
        );
        run_init(&mut sched0, h0, next_fence);
        run_init(&mut sched1, h1, next_fence);
        next_fence += 1;

        let plan0 = sched0
            .plan_single_prefill(GraphKind::Prefill, 256)
            .or_else(|| sched0.plan_single_prefill(GraphKind::TerminalPrefill, 256))
            .expect("rank 0 prefill plan");
        assert!(
            !RequestScheduler::plan_checkpoint_demand_epochs(&plan0).is_empty(),
            "expected checkpoint capture plan for message boundary at 200"
        );
        let locked = sched0.export_locked_plan(&plan0);
        let plan1 = sched1
            .materialize_locked_plan(&locked)
            .expect("rank 1 materialize locked plan");
        let epochs1 = RequestScheduler::plan_checkpoint_demand_epochs(&plan1);
        assert!(!epochs1.is_empty());
        for ep in epochs1 {
            assert_eq!(
                ep, epoch1,
                "peer CapturePlan must preserve peer local demand_epoch (rank0 > rank1)"
            );
        }
        sched0.commit(&plan0, crate::cache::Fence(next_fence)).unwrap();
        sched1.commit(&plan1, crate::cache::Fence(next_fence)).unwrap();
        assert_eq!(
            sched1.request_demand_epoch(h1),
            epoch1,
            "commit_checkpoint_plans must preserve peer local demand_epoch (rank0 > rank1)"
        );
        sched0.cancel(h0).unwrap();
        sched1.cancel(h1).unwrap();
        let mut cancel_recs = vec![crate::execution::CompletionRecord::default(); 4];
        cancel_recs[h0.slot as usize] = crate::execution::CompletionRecord {
            generation: h0.generation as i64,
            submission_sequence: next_fence as i64,
            status: 1,
            consumed_tokens: 200,
            token_id: -1,
            ..Default::default()
        };
        sched0
            .complete(crate::cache::Fence(next_fence), &cancel_recs, Default::default())
            .unwrap();
        cancel_recs[h1.slot as usize].generation = h1.generation as i64;
        sched1
            .complete(crate::cache::Fence(next_fence), &cancel_recs, Default::default())
            .unwrap();
        next_fence += 1;

        // Case 2: rank1.clock >> rank0.clock (asymmetric Wide traffic on rank 1).
        for _ in 0..25 {
            let h = sched1.admit(dummy_spec()).unwrap();
            sched1.cancel(h).unwrap();
        }
        let h0b = sched0.admit(capture_spec()).unwrap();
        let h1b = sched1.admit(capture_spec()).unwrap();
        let epoch0b = sched0.request_demand_epoch(h0b);
        let epoch1b = sched1.request_demand_epoch(h1b);
        assert!(
            epoch1b > epoch0b + 5,
            "expected rank1 demand_epoch ({epoch1b}) >> rank0 ({epoch0b})"
        );
        run_init(&mut sched0, h0b, next_fence);
        run_init(&mut sched1, h1b, next_fence);
        next_fence += 1;

        let plan0b = sched0
            .plan_single_prefill(GraphKind::Prefill, 256)
            .or_else(|| sched0.plan_single_prefill(GraphKind::TerminalPrefill, 256))
            .expect("rank 0 prefill plan (case 2)");
        let locked_b = sched0.export_locked_plan(&plan0b);
        let plan1b = sched1
            .materialize_locked_plan(&locked_b)
            .expect("rank 1 materialize locked plan (case 2)");
        let epochs1b = RequestScheduler::plan_checkpoint_demand_epochs(&plan1b);
        assert!(!epochs1b.is_empty());
        for ep in epochs1b {
            assert_eq!(
                ep, epoch1b,
                "peer CapturePlan must preserve peer local demand_epoch (rank1 > rank0)"
            );
        }
        sched0.commit(&plan0b, crate::cache::Fence(next_fence)).unwrap();
        sched1.commit(&plan1b, crate::cache::Fence(next_fence)).unwrap();
        assert_eq!(
            sched1.request_demand_epoch(h1b),
            epoch1b,
            "commit_checkpoint_plans must preserve peer local demand_epoch (rank1 > rank0)"
        );
    }

    #[test]
    fn dual_mode_clamps_narrow_lanes_to_max_active_and_records_shadow_step_prefill() {
        // 1. Direct runtime start with max_active (2) < dp_ep_narrow_max_fleet_concurrency (4):
        //    3 concurrent prompts must escalate to Wide (2 * 4 = 8 fleet slots) instead of
        //    stalling the 3rd request behind Narrow max_active=2.
        let (mut config, manifest, frontend) = dual_catalog_fixture(4);
        config.limits.max_active = 2;
        crate::model::catalog::validate(&config, &manifest).unwrap();
        let config = Arc::new(config);
        let frontend = Arc::new(frontend);
        let fabric = Arc::new(MockEpFabric::new(4, 1024));
        let (coordinator, _router, dual, metrics, stop, _senders, handles) =
            spawn_dual_mode_cluster(config.clone(), manifest.clone(), frontend.clone(), fabric, vec![]);

        let mut streams = Vec::new();
        for i in 0..3 {
            let (inc, stream) = make_dual_incoming(
                plain_prompt(vec![65 + i as u32; 8], 4, None),
                metrics.clone(),
            );
            dual.try_enqueue(vec![inc]).unwrap();
            coordinator.wake_all();
            streams.push(stream);
        }
        for (idx, stream) in streams.into_iter().enumerate() {
            let (toks, _, _, _) = drain_generation(stream);
            assert!(
                !toks.is_empty(),
                "clamped-narrow escalation request {idx} must complete with tokens"
            );
        }
        stop.store(true, Ordering::Release);
        coordinator.wake_all();
        for h in handles {
            h.join().unwrap().unwrap();
        }

        // 2. Shadow-lane Narrow prefill with record_step_metrics=true must populate
        //    PrefillPlot via replay_completed(step_prefill) while keeping owner-only
        //    progress() prefill_tokens at 0.
        let (cfg2, man2, fe2) = dual_catalog_fixture(2);
        let m2 = Arc::new(super::super::super::metrics::Metrics::new(16, 4, 0, 4));
        let _ = m2.prefill_plot.set(Box::default());
        m2.scheduler_trace.configure(&man2.graphs);
        m2.scheduler_trace.start();
        let stop2 = AtomicBool::new(false);
        let (_tx2, rx2) = mpsc::sync_channel(8);
        let (sched2, dual_cat2) =
            configure_dual_rank_scheduler(&cfg2, &man2, PolicyConfig::default()).unwrap();
        let mut w2 = new_dp_ep_worker(&cfg2, &fe2, &stop2, &m2, sched2, rx2, 8);
        w2.inputs = Some(crate::model::Inputs::new(&cfg2, &man2).unwrap());
        w2.dual_catalog = dual_cat2;
        let (inc_owner, _stream_owner) =
            make_dual_incoming(plain_prompt(vec![65; 16], 1, None), m2.clone());
        let inc_shadow = inc_owner.clone_shadow_replica();
        w2.enqueue(vec![inc_shadow]);
        let _ = w2.admit().unwrap();
        let h = w2.active[0].as_ref().unwrap().request;
        let init = w2.scheduler.plan_rank_local_maintenance().unwrap();
        w2.scheduler.commit(&init, crate::cache::Fence(1)).unwrap();
        let mut init_recs = vec![crate::execution::CompletionRecord::default(); 4];
        init_recs[h.slot as usize] = crate::execution::CompletionRecord {
            generation: h.generation as i64,
            submission_sequence: 1,
            status: 1,
            token_id: -1,
            ..Default::default()
        };
        w2.scheduler
            .complete(crate::cache::Fence(1), &init_recs, Default::default())
            .unwrap();
        let pf = w2
            .scheduler
            .plan_single_prefill(GraphKind::TerminalPrefill, 256)
            .expect("terminal prefill plan");
        let gi = crate::model::catalog::select_shape_with_drafts(
            w2.config,
            &man2,
            pf.kind,
            pf.batch_capacity,
            pf.token_capacity,
            pf.prefill_capacity(),
            pf.packed_token_capacity,
            pf.draft_tokens,
            crate::execution::SamplingMode::General,
        )
        .unwrap();
        w2.scheduler.commit(&pf, crate::cache::Fence(2)).unwrap();
        let mut pf_recs = vec![crate::execution::CompletionRecord::default(); 4];
        pf_recs[h.slot as usize] = crate::execution::CompletionRecord {
            generation: h.generation as i64,
            submission_sequence: 2,
            consumed_tokens: 16,
            generated_tokens: 1,
            token_id: 66,
            status: 2,
            ..Default::default()
        };
        let mut gpu_ns = [None; 16];
        gpu_ns[0] = Some(1_000_000);
        let timing = crate::execution::ExecutionTiming {
            gpu_ns,
            wall_ns: 1_000_000,
            readiness: None,
            queued: false,
        };
        let completion = FrameCompletion {
            fence: crate::cache::Fence(2),
            graph_index: gi,
            timing,
            records: pf_recs.into(),
            logprobs: None,
            prompt_logprobs: None,
            proposal_confidence: None,
            speculative_survival: None,
        };
        w2.complete_with_metrics(pf.kind, completion, true).unwrap();
        assert_eq!(
            m2.snapshot(false).prefill_tokens,
            0,
            "shadow replica prefill must not increment owner-only progress prefill_tokens"
        );
        let now_ns = crate::server::observation::monotonic_ns().saturating_add(2_000_000_000);
        let plot_sum: f64 = m2
            .prefill_plot
            .get()
            .unwrap()
            .points(now_ns)
            .into_iter()
            .map(|(_, rate)| rate)
            .sum();
        assert!(
            plot_sum > 0.0,
            "replay_completed must record full step_prefill into PrefillPlot even on rank-0 shadow lanes"
        );
    }

    #[test]
    fn dp4_ep4_serves_128_and_256_lanes_per_rank_across_wide_slots() {
        for lanes_per_rank in [128usize, 256] {
            let world_size = 4usize;
            let mut config = ModelConfig {
                completion_token_capacity: 8,
                max_top_logprobs: 0,
                logprob_token_id_capacity: 0,
                prepared_sequence_tokens: 256,
                contract: testing::metadata(),
                identity: [53; 32],
                model_id: "dpep-wide-lanes".into(),
                limits: SchedulerLimits {
                    request_slots: lanes_per_rank,
                    max_active: lanes_per_rank,
                    max_sequence_tokens: 256,
                    prefill_chunk_size: 256,
                    pages: (lanes_per_rank as u32) * 2,
                    snapshots: 8,
                },
                eos_token_ids: vec![256],
                sampling_ranges: SamplingRanges::default(),
                sampling_defaults: SamplingParameters::default(),
                max_new_tokens: 8,
                speculative_widths: vec![1, 8],
                speculative_fixed_width: None,
                speculative_token_capacity: lanes_per_rank * 8,
                decode_weight_bytes: 0,
                device_pages: None,
                parallelism: ParallelismContract::DpEp {
                    world_size,
                    ep_hetero_recv_tokens: lanes_per_rank * 32,
                    ep_max_local_tokens: lanes_per_rank * 8,
                    dp_ep_narrow_max_fleet_concurrency: 0,
                },
            };
            config.contract.vocabulary = 260;
            config.contract.input_vocabulary = 260;
            config.contract.graphs.retain(|g| {
                g.kind != crate::model::contract::GraphOperation::Speculative
                    || matches!(g.graph.split('-').nth(2), Some("1") | Some("8"))
            });
            let extra: Vec<_> = config
                .contract
                .graphs
                .iter()
                .filter(|g| {
                    g.graph.split('-').nth(1) == Some("4")
                        && matches!(
                            g.kind,
                            crate::model::contract::GraphOperation::Init
                                | crate::model::contract::GraphOperation::Restore
                                | crate::model::contract::GraphOperation::Snapshot
                                | crate::model::contract::GraphOperation::Resume
                                | crate::model::contract::GraphOperation::Decode
                                | crate::model::contract::GraphOperation::Speculative
                        )
                })
                .cloned()
                .map(|mut g| {
                    let parts: Vec<_> = g.graph.split('-').collect();
                    g.graph = format!("{}-{lanes_per_rank}-{}", parts[0], parts[2]);
                    g
                })
                .collect();
            config.contract.graphs.extend(extra);
            let mut manifest = testing::manifest(&config);
            for (idx, g) in manifest.graphs.iter_mut().enumerate() {
                g.handle = idx + 1;
            }
            manifest.validate().unwrap();
            let (_, _, frontend) = dp_ep_test_config_and_manifest();
            let config = Arc::new(config);
            let frontend = Arc::new(frontend);
            let catalog = DpEpCatalog::from_manifest(&manifest, config.parallelism).unwrap();
            let coordinator = Arc::new(DpEpCoordinator::new(catalog));
            let router = Arc::new(DpRouter::new(world_size, lanes_per_rank));
            let fabric = Arc::new(MockEpFabric::new(world_size, lanes_per_rank * 32));
            let metrics = Arc::new(super::super::super::metrics::Metrics::with_request_capacity(
                config.limits.pages * world_size as u32,
                config.contract.cache.page_tokens,
                0,
                config.completion_token_capacity,
                config.limits.request_capacity(),
            ));
            let fleet_metrics = Arc::new(DpEpFleetMetrics::new(metrics.clone(), world_size));
            let stop = Arc::new(AtomicBool::new(false));
            let mut senders = Vec::with_capacity(world_size);
            let mut threads = Vec::with_capacity(world_size);
            for rank in 0..world_size {
                let (tx, rx) = mpsc::sync_channel::<Vec<Incoming>>(lanes_per_rank + 16);
                senders.push(tx);
                let cfg = config.clone();
                let fe = frontend.clone();
                let st = stop.clone();
                let m = metrics.clone();
                let fm = fleet_metrics.clone();
                let coord = coordinator.clone();
                let fab = fabric.clone();
                let man = manifest.clone();
                threads.push(thread::spawn(move || {
                    let scheduler =
                        configure_rank_scheduler(&cfg, &man, PolicyConfig::default()).unwrap();
                    let mut worker =
                        new_dp_ep_worker(&cfg, &fe, &st, &m, scheduler, rx, lanes_per_rank + 16);
                    worker.inputs = Some(crate::model::Inputs::new(&cfg, &man).unwrap());
                    let mut backend = MockRankBackend::new(rank, man, &cfg, fab, vec![65, 66, 256]);
                    let res = run_dp_ep_rank(rank, &mut worker, &mut backend, &coord, &fm);
                    if let Err(err) = &res {
                        coord.abort(err.clone());
                    }
                    res
                }));
            }
            let total_requests = lanes_per_rank * world_size;
            let mut receivers = Vec::with_capacity(total_requests);
            for i in 0..total_requests {
                let prompt = plain_prompt(vec![65 + (i % 180) as u32, (i / 180) as u32 + 1, 70, 71], 2, None);
                let (rank, guard) = router.route(&prompt.tokens);
                let (inc, gen_handle) = make_incoming(prompt, metrics.clone(), guard);
                senders[rank].send(vec![inc]).unwrap();
                receivers.push(gen_handle);
            }
            coordinator.wake_all();
            for mut handle in receivers {
                let mut done = false;
                while let Some(ev) = handle.events.blocking_recv() {
                    match ev {
                        GenerationEvent::Finished { generated_tokens, .. } => {
                            assert_eq!(generated_tokens, 2);
                            done = true;
                            break;
                        }
                        GenerationEvent::Error(e) | GenerationEvent::AdmissionRejected(e) => {
                            panic!("unexpected wide DP-EP failure (lanes={lanes_per_rank}): {e}");
                        }
                        _ => {}
                    }
                }
                assert!(done, "request stream ended early (lanes={lanes_per_rank})");
            }
            stop.store(true, Ordering::Release);
            drop(senders);
            coordinator.wake_all();
            for t in threads {
                t.join().unwrap().unwrap();
            }
        }
    }

    #[test]
    fn validate_dp_ep_rank_manifests_accepts_independent_local_offload_and_rejects_mismatched_or_shared() {
        use flare_selene::offload::{
            self, Binding as SeleneBinding, PrefixCacheOffload, PrepareInputs, Startup,
        };

        struct DummyRegistration(u64);
        impl flare_selene::Registration for DummyRegistration {
            fn device_address(&self) -> u64 {
                self.0
            }
        }
        struct FakeRegistrar;
        impl flare_selene::HostRegistrar for FakeRegistrar {
            fn register(
                &self,
                _context: usize,
                ptr: usize,
                _bytes: usize,
            ) -> flare_selene::Result<Box<dyn flare_selene::Registration>> {
                Ok(Box::new(DummyRegistration(ptr as u64)))
            }
            fn map_split(
                &self,
                _ranks: &[(usize, i32, usize)],
            ) -> flare_selene::Result<Box<dyn flare_selene::SplitMapping>> {
                Err("split mapping unused in CPU test".into())
            }
        }

        let (config, base_manifest, _frontend) = dp_ep_test_config_and_manifest();
        let geom1 = vec![flare_selene::testing::geometry(64, &[("kv", 8192)], 8192)];
        let layout1 = flare_selene::Layout::new(&geom1).unwrap();
        let opts = PrefixCacheOffload {
            memory_bytes: Some(8 * layout1.page_record_bytes),
            compression: offload::KvCompression::Cpu,
            ..Default::default()
        };
        let inputs = PrepareInputs {
            max_active: 4,
            input_staging: 0,
            shard: None,
            integrated: false,
            max_sequence_pages: None,
        };
        let mut startup = Startup::default();
        let preps = (0..2)
            .map(|rank| {
                offload::prepare_with_inputs(
                    &opts,
                    [rank as u8; 32],
                    geom1.clone(),
                    vec![(rank + 1, rank as i32)],
                    inputs,
                    &FakeRegistrar,
                )
                .unwrap()
            })
            .collect();
        startup.attach_per_rank(preps).unwrap();

        // 1. Independent 1-rank local bindings on every rank are accepted.
        let mut ok_manifests = vec![base_manifest.clone(), base_manifest.clone()];
        for (rank, m) in ok_manifests.iter_mut().enumerate() {
            m.offload = Some(crate::offload::Binding::new(
                startup.binding(rank).unwrap(),
                Vec::new(),
                None,
            ));
        }
        assert!(validate_dp_ep_rank_manifests(&config, &ok_manifests).is_ok());

        // 2. Partial offload presence across ranks fails closed.
        let mut partial = ok_manifests.clone();
        partial[1].offload = None;
        let err = validate_dp_ep_rank_manifests(&config, &partial)
            .err()
            .expect("partial offload across ranks must fail")
            .to_string();
        assert!(err.contains("uniformly across all DP-EP ranks"), "{err}");

        // 3. Shared offload binding across two ranks fails closed.
        let mut shared = vec![base_manifest.clone(), base_manifest.clone()];
        let b0 = startup.binding(0).unwrap();
        shared[0].offload = Some(crate::offload::Binding::new(b0.clone(), Vec::new(), None));
        shared[1].offload = Some(crate::offload::Binding::new(b0, Vec::new(), None));
        let err = validate_dp_ep_rank_manifests(&config, &shared)
            .err()
            .expect("shared offload store across DP-EP ranks must fail")
            .to_string();
        assert!(err.contains("independent host prefix offload stores"), "{err}");

        // 4. Multi-rank geometry binding (2 ranks in one Prepared) fails closed.
        let geom2 = vec![
            flare_selene::testing::geometry(64, &[("kv", 8192)], 8192),
            flare_selene::testing::geometry(64, &[("kv", 8192)], 8192),
        ];
        let layout2 = flare_selene::Layout::new(&geom2).unwrap();
        let opts2 = PrefixCacheOffload {
            memory_bytes: Some(8 * layout2.page_record_bytes),
            compression: offload::KvCompression::Cpu,
            ..Default::default()
        };
        let mut multi_manifests = vec![base_manifest.clone(), base_manifest];
        for (rank, m) in multi_manifests.iter_mut().enumerate() {
            let prep = offload::prepare_with_inputs(
                &opts2,
                [rank as u8; 32],
                geom2.clone(),
                vec![(1, 0), (2, 1)],
                inputs,
                &FakeRegistrar,
            )
            .unwrap();
            let shared_multi = prep.into_shared().unwrap();
            m.offload = Some(crate::offload::Binding::new(
                SeleneBinding::new(shared_multi, rank),
                Vec::new(),
                None,
            ));
        }
        let err = validate_dp_ep_rank_manifests(&config, &multi_manifests)
            .err()
            .expect("multi-rank offload geometry in DP-EP must fail")
            .to_string();
        assert!(err.contains("independent single-rank store"), "{err}");

        // 5. Uniform shared DP-EP binding (data_parallel_shared=true covering all ranks) is accepted.
        let shared_dp_ep_prep = offload::prepare_shared_dp_ep_with_scan_progress(
            &opts,
            [0x42; 32],
            geom2.clone(),
            vec![(1, 0), (2, 1)],
            inputs,
            None,
            &FakeRegistrar,
            |_| {},
            None,
        )
        .unwrap();
        let shared_dp_ep = shared_dp_ep_prep.into_shared().unwrap();
        let mut shared_dp_ep_manifests = vec![ok_manifests[0].clone(), ok_manifests[1].clone()];
        for (rank, m) in shared_dp_ep_manifests.iter_mut().enumerate() {
            m.offload = Some(crate::offload::Binding::new(
                SeleneBinding::new(shared_dp_ep.clone(), rank),
                Vec::new(),
                None,
            ));
        }
        assert!(validate_dp_ep_rank_manifests(&config, &shared_dp_ep_manifests).is_ok());

        // 6. Two distinct shared DP-EP stores across ranks fail closed.
        let other_shared = offload::prepare_shared_dp_ep_with_scan_progress(
            &opts,
            [0x42; 32],
            geom2,
            vec![(1, 0), (2, 1)],
            inputs,
            None,
            &FakeRegistrar,
            |_| {},
            None,
        )
        .unwrap()
        .into_shared()
        .unwrap();
        shared_dp_ep_manifests[1].offload = Some(crate::offload::Binding::new(
            SeleneBinding::new(other_shared, 1),
            Vec::new(),
            None,
        ));
        let err = validate_dp_ep_rank_manifests(&config, &shared_dp_ep_manifests)
            .err()
            .expect("mismatched shared DP-EP stores across ranks must fail")
            .to_string();
        assert!(err.contains("must share one prepared store"), "{err}");
    }

    #[test]
    fn dp_ep_fleet_metrics_aggregates_per_rank_store_stats_and_preserves_overflow_counter() {
        let metrics = Arc::new(super::super::super::metrics::Metrics::new(200, 64, 0, 8));
        let fleet = DpEpFleetMetrics::new(metrics.clone(), 2);

        // Seed monotonic host-DRAM snapshot overflow restores first.
        metrics.record_host_dram_restores(5);

        let mut r0 = flare_selene::StoreStats::default();
        r0.memory_records = 12;
        r0.memory_bytes = 1024;
        r0.fetched = 3;
        r0.bytes_in = 4096;
        r0.bytes_out = 8192;
        r0.restores_by_tier = [0, 3, 1];
        r0.retirement_max_depth = 4;
        r0.retirement_max_ns = 2_000;
        r0.inbound_rate = 10.0e9;

        let mut r1 = flare_selene::StoreStats::default();
        r1.memory_records = 18;
        r1.memory_bytes = 2048;
        r1.fetched = 7;
        r1.bytes_in = 6144;
        r1.bytes_out = 12288;
        r1.restores_by_tier = [0, 7, 2];
        r1.retirement_max_depth = 9;
        r1.retirement_max_ns = 1_500;
        r1.inbound_rate = 12.0e9;

        fleet.update_store_stats(0, r0);
        fleet.update_store_stats(1, r1);

        let text = metrics.render();
        assert!(text.contains("flare_host_cache_memory_records 30\n"), "{text}");
        assert!(text.contains("flare_host_cache_memory_bytes 3072\n"), "{text}");
        // DRAM restores = 3 (r0) + 7 (r1) + 5 (monotonic overflow counter) = 15.
        assert!(
            text.contains("flare_host_cache_restores_total{tier=\"dram\"} 15\n"),
            "{text}"
        );
        assert!(
            text.contains("flare_host_cache_restores_total{tier=\"nvme\"} 3\n"),
            "{text}"
        );
        assert!(text.contains("flare_host_cache_fetched_total 10\n"), "{text}");
        assert!(text.contains("flare_host_cache_bytes_in_total 10240\n"), "{text}");
        assert!(text.contains("flare_host_cache_bytes_out_total 20480\n"), "{text}");

        // Shared CopyEngineGate background urgency stays true while ANY rank is urgent.
        let gate = Arc::new(crate::offload::CopyEngineGate::new());
        fleet.update_offload_urgent(0, true, Some(&gate));
        fleet.update_offload_urgent(1, false, Some(&gate));
        fleet.update_offload_urgent(0, false, Some(&gate));
    }

    #[test]
    fn dp_ep_wide_worker_publishes_evicts_and_restores_via_per_rank_host_store() {
        use flare_selene::{
            History, HostHit, HostStore, InboundTicket, PublishedCheckpoint, StoreEvent,
            StoreOutcome, StoreStats, index, shared::Tier,
        };

        struct InMemoryMockStore {
            page_tokens: u64,
            saved: std::collections::HashMap<crate::cache::PrefixKey, u64>,
            events: Vec<StoreEvent>,
            stats: StoreStats,
            closed: Arc<AtomicBool>,
        }
        impl HostStore for InMemoryMockStore {
            fn lookup(&mut self, history: &dyn History, resident: u64, before: u64) -> Option<HostHit> {
                self.stats.lookups += 1;
                let mut best: Option<HostHit> = None;
                for (&key, &consumed_tokens) in &self.saved {
                    if consumed_tokens > resident
                        && consumed_tokens <= history.token_count()
                        && consumed_tokens < before
                        && history.key_at(consumed_tokens) == Some(key)
                    {
                        let pages = (consumed_tokens / self.page_tokens)
                            .saturating_sub(resident / self.page_tokens)
                            as usize;
                        let candidate = HostHit {
                            key,
                            consumed_tokens,
                            resident_tokens: resident,
                            pages,
                            bytes: (pages as u64) * 4096,
                            tier: Tier::Dram,
                            pooled: false,
                            estimated_seconds: 1e-9,
                            chain: index::Match {
                                key,
                                consumed_tokens,
                                resident_tokens: resident,
                                nodes: vec![key],
                                skip_pages: 0,
                                pages,
                            },
                        };
                        if best
                            .as_ref()
                            .is_none_or(|b| candidate.consumed_tokens > b.consumed_tokens)
                        {
                            best = Some(candidate);
                        }
                    }
                }
                if best.is_some() {
                    self.stats.hits += 1;
                }
                best
            }
            fn store(&mut self, checkpoint: &PublishedCheckpoint) -> flare_selene::Result<StoreOutcome> {
                let pages = checkpoint.chain_pages.len();
                self.saved
                    .insert(checkpoint.key, checkpoint.key.consumed_tokens);
                self.stats.stored += 1;
                self.stats.memory_records = self.saved.len();
                self.stats.memory_bytes = (self.saved.len() as u64) * 4096;
                self.stats.progress += 1;
                self.events.push(StoreEvent::Stored {
                    checkpoint: checkpoint.id,
                    key: checkpoint.key,
                    result: Ok((pages as u64) * 4096),
                });
                Ok(StoreOutcome::Queued)
            }
            fn can_fetch(&self, _hit: &HostHit) -> bool {
                true
            }
            fn fetch(&mut self, hit: HostHit, _ticket: InboundTicket) -> flare_selene::Result<()> {
                self.stats.fetched += 1;
                self.stats.restores_by_tier[1] += 1;
                self.stats.bytes_in += hit.bytes;
                self.stats.progress += 1;
                self.events.push(StoreEvent::Fetched {
                    key: hit.key,
                    result: Ok(hit.bytes),
                });
                Ok(())
            }
            fn poll(&mut self, events: &mut Vec<StoreEvent>) -> flare_selene::Result<()> {
                events.extend(self.events.drain(..));
                Ok(())
            }
            fn stats(&self) -> StoreStats {
                self.stats
            }
            fn close(&mut self) -> flare_selene::Result<()> {
                self.closed.store(true, Ordering::Release);
                Ok(())
            }
        }

        let (mut config, manifest, frontend) = dp_ep_test_config_and_manifest();
        let world_size = config.parallelism.world_size();
        // Keep GPU cache tiny so a second distinct prompt forces GPU eviction of prompt A,
        // proving prompt A's third turn restores from the per-rank HostStore.
        config.limits.pages = 16;
        config.limits.snapshots = 1;
        let catalog = DpEpCatalog::from_manifest(&manifest, config.parallelism).unwrap();
        let coordinator = Arc::new(DpEpCoordinator::new(catalog));
        let router = Arc::new(DpRouter::new(world_size, config.limits.max_active));
        let fabric = Arc::new(MockEpFabric::new(world_size, 1024));
        let metrics = Arc::new(super::super::super::metrics::Metrics::new(
            config.limits.pages * world_size as u32,
            config.contract.cache.page_tokens,
            0,
            config.completion_token_capacity,
        ));
        let fleet_metrics = Arc::new(DpEpFleetMetrics::new(metrics.clone(), world_size));
        let stop = Arc::new(AtomicBool::new(false));
        let closed_flags: Vec<Arc<AtomicBool>> = (0..world_size)
            .map(|_| Arc::new(AtomicBool::new(false)))
            .collect();

        let mut senders = Vec::with_capacity(world_size);
        let mut receivers = Vec::with_capacity(world_size);
        for _ in 0..world_size {
            let (tx, rx) = mpsc::sync_channel::<Vec<Incoming>>(16);
            senders.push(tx);
            receivers.push(rx);
        }

        struct StopGuard<'a> {
            stop: &'a AtomicBool,
            coord: &'a DpEpCoordinator,
        }
        impl Drop for StopGuard<'_> {
            fn drop(&mut self) {
                self.stop.store(true, Ordering::Release);
                self.coord.wake_all();
            }
        }

        thread::scope(|scope| {
            let _stop_guard = StopGuard {
                stop: &stop,
                coord: &coordinator,
            };
            let mut threads = Vec::new();
            for (rank, rx) in receivers.into_iter().enumerate() {
                let cfg = &config;
                let man = manifest.clone();
                let fe = &frontend;
                let st = &stop;
                let met = &metrics;
                let fmet = &fleet_metrics;
                let coord = &coordinator;
                let fab = fabric.clone();
                let closed = closed_flags[rank].clone();
                threads.push(scope.spawn(move || {
                    let scheduler = configure_rank_scheduler(cfg, &man, PolicyConfig::default()).unwrap();
                    let mut worker = new_dp_ep_worker(cfg, fe, st, met, scheduler, rx, 16);
                    worker.inputs = Some(crate::model::Inputs::new(cfg, &man).unwrap());
                    worker.attach_store(Some(Box::new(InMemoryMockStore {
                        page_tokens: cfg.contract.cache.page_tokens as u64,
                        saved: std::collections::HashMap::new(),
                        events: Vec::new(),
                        stats: StoreStats::default(),
                        closed,
                    })));
                    let mut backend = MockRankBackend::new(rank, man, cfg, fab, Vec::new());
                    let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        run_dp_ep_rank_with_ingress(
                            rank,
                            &mut worker,
                            &mut backend,
                            coord,
                            fmet,
                            None,
                        )
                    }));
                    let run_res = match res {
                        Ok(r) => r,
                        Err(payload) => {
                            coord.abort(Error::execution(
                                ExecutionError::Worker,
                                format!("rank {rank} test thread panicked"),
                            ));
                            std::panic::resume_unwind(payload);
                        }
                    };
                    if let Err(err) = run_res {
                        coord.abort(err.clone());
                        panic!("rank {rank} worker failed: {err}");
                    }
                    let mut shutdown = Shutdown {
                        drained: true,
                        error: None,
                    };
                    worker.close_store(&mut shutdown);
                    assert!(shutdown.drained);
                }));
            }

            let send_and_wait = |rank: usize, tokens: Vec<u32>| {
                let prompt = plain_prompt(tokens, 2, None);
                let (_, guard) = router.route(&prompt.tokens);
                let (mut inc, mut handle) = make_incoming(prompt, metrics.clone(), guard);
                inc._rank_load = None;
                inc.host_lookup = true;
                senders[rank].send(vec![inc]).unwrap();
                coordinator.wake_all();
                let mut finished = false;
                let deadline = Instant::now() + Duration::from_secs(5);
                while Instant::now() < deadline {
                    match handle.events.try_recv() {
                        Ok(crate::server::GenerationEvent::Finished { .. }) => {
                            finished = true;
                            break;
                        }
                        Ok(crate::server::GenerationEvent::Error(e))
                        | Ok(crate::server::GenerationEvent::AdmissionRejected(e)) => {
                            panic!("rank {rank} unexpected request error: {e}");
                        }
                        Ok(_) => continue,
                        Err(tokio::sync::mpsc::error::TryRecvError::Empty) => {
                            thread::sleep(Duration::from_millis(2))
                        }
                        Err(tokio::sync::mpsc::error::TryRecvError::Disconnected) => break,
                    }
                }
                assert!(finished, "rank {rank} request did not complete within 5s");
            };

            // 1. Run prompt A on rank 0 -> captures and stores checkpoint A into rank 0's HostStore.
            let prompt_a: Vec<u32> = vec![65; 160];
            send_and_wait(0, prompt_a.clone());
            // 2. Run unrelated prompt B on rank 0 -> with snapshots=1, evicts checkpoint A from GPU.
            let prompt_b: Vec<u32> = vec![66; 160];
            send_and_wait(0, prompt_b);
            // 3. Re-run prompt A (extended) on rank 0 -> restores checkpoint A from rank 0's HostStore.
            let mut prompt_a_ext = prompt_a;
            prompt_a_ext.extend(std::iter::repeat_n(67u32, 20));
            send_and_wait(0, prompt_a_ext);

            let rendered = metrics.render();
            assert!(
                rendered.contains("flare_host_cache_stored_total "),
                "expected stored checkpoints in metrics:\n{rendered}"
            );
            let fetched = rendered
                .lines()
                .find_map(|line| line.strip_prefix("flare_host_cache_fetched_total "))
                .and_then(|v| v.parse::<u64>().ok())
                .unwrap_or(0);
            assert!(
                fetched >= 1,
                "returning prompt A must restore from per-rank HostStore (fetched={fetched}):\n{rendered}"
            );

            stop.store(true, Ordering::Release);
            coordinator.wake_all();
            for t in threads {
                t.join().unwrap();
            }
        });
        assert!(closed_flags.iter().all(|flag| flag.load(Ordering::Acquire)));
    }

    #[test]
    fn dp_ep_fleet_metrics_shared_host_store_reports_exact_stats_without_4x_inflation() {
        let metrics = Arc::new(super::super::super::metrics::Metrics::new(400, 64, 0, 8));
        let fleet = DpEpFleetMetrics::new_with_shared_store(metrics.clone(), 4, true);
        metrics.record_host_dram_restores(5);

        let mut shared_stats = flare_selene::StoreStats::default();
        shared_stats.memory_records = 42;
        shared_stats.memory_bytes = 8192;
        shared_stats.fetched = 11;
        shared_stats.restores_by_tier = [0, 11, 2];

        for rank in 0..4 {
            fleet.update_store_stats(rank, shared_stats);
        }
        let text = metrics.render();
        assert!(text.contains("flare_host_cache_memory_records 42\n"), "{text}");
        assert!(text.contains("flare_host_cache_memory_bytes 8192\n"), "{text}");
        assert!(text.contains("flare_host_cache_fetched_total 11\n"), "{text}");
        // 11 shared DRAM restores + 5 monotonic host-snapshot overflow restores = 16 (not 4*11 + 5).
        assert!(
            text.contains("flare_host_cache_restores_total{tier=\"dram\"} 16\n"),
            "{text}"
        );
    }

    #[test]
    fn dp_ep_shared_host_store_restores_rank0_evicted_prefix_on_rank2() {
        use flare_selene::{
            History, HostHit, HostStore, InboundTicket, PrefixKey, PublishedCheckpoint, StoreEvent,
            StoreOutcome, StoreStats, index, shared::Tier,
        };

        struct CrossRankMockStore {
            page_tokens: u64,
            saved: std::collections::HashMap<PrefixKey, u64>,
            events: Vec<StoreEvent>,
            stats: StoreStats,
            last_store_rank: Option<usize>,
            last_fetch_rank: Option<usize>,
            active_rank: Option<usize>,
            closed: Arc<AtomicBool>,
        }
        impl HostStore for CrossRankMockStore {
            fn set_target_rank(&mut self, rank: Option<usize>) {
                self.active_rank = rank;
            }
            fn lookup(&mut self, history: &dyn History, resident: u64, before: u64) -> Option<HostHit> {
                self.stats.lookups += 1;
                let mut best: Option<HostHit> = None;
                for (&key, &consumed_tokens) in &self.saved {
                    if consumed_tokens > resident
                        && consumed_tokens < before
                        && history.key_at(consumed_tokens) == Some(key)
                    {
                        let pages = ((consumed_tokens / self.page_tokens)
                            - (resident / self.page_tokens)) as usize;
                        let candidate = HostHit {
                            key,
                            consumed_tokens,
                            resident_tokens: resident,
                            pages,
                            bytes: (pages as u64) * 4096,
                            tier: Tier::Dram,
                            pooled: false,
                            estimated_seconds: 1e-9,
                            chain: index::Match {
                                key,
                                consumed_tokens,
                                resident_tokens: resident,
                                nodes: vec![key],
                                skip_pages: 0,
                                pages,
                            },
                        };
                        if best
                            .as_ref()
                            .is_none_or(|b| candidate.consumed_tokens > b.consumed_tokens)
                        {
                            best = Some(candidate);
                        }
                    }
                }
                if best.is_some() {
                    self.stats.hits += 1;
                }
                best
            }
            fn store(&mut self, checkpoint: &PublishedCheckpoint) -> flare_selene::Result<StoreOutcome> {
                self.last_store_rank = self.active_rank;
                let pages = checkpoint.chain_pages.len();
                self.saved
                    .insert(checkpoint.key, checkpoint.key.consumed_tokens);
                self.stats.stored += 1;
                self.stats.memory_records = self.saved.len();
                self.stats.memory_bytes = (self.saved.len() as u64) * 4096;
                self.stats.progress += 1;
                self.events.push(StoreEvent::Stored {
                    checkpoint: checkpoint.id,
                    key: checkpoint.key,
                    result: Ok((pages as u64) * 4096),
                });
                Ok(StoreOutcome::Queued)
            }
            fn can_fetch(&self, _hit: &HostHit) -> bool {
                true
            }
            fn fetch(&mut self, hit: HostHit, _ticket: InboundTicket) -> flare_selene::Result<()> {
                self.last_fetch_rank = self.active_rank;
                self.stats.fetched += 1;
                self.stats.restores_by_tier[1] += 1;
                self.stats.bytes_in += hit.bytes;
                self.stats.progress += 1;
                self.events.push(StoreEvent::Fetched {
                    key: hit.key,
                    result: Ok(hit.bytes),
                });
                Ok(())
            }
            fn poll(&mut self, events: &mut Vec<StoreEvent>) -> flare_selene::Result<()> {
                events.extend(self.events.drain(..));
                Ok(())
            }
            fn stats(&self) -> StoreStats {
                self.stats
            }
            fn close(&mut self) -> flare_selene::Result<()> {
                self.closed.store(true, Ordering::Release);
                Ok(())
            }
        }

        let (mut config, manifest, frontend) = dp_ep_test_config_and_manifest();
        let world_size = config.parallelism.world_size();
        assert!(world_size >= 3, "test requires at least 3 DP-EP ranks");
        config.limits.pages = 16;
        config.limits.snapshots = 1;
        let catalog = DpEpCatalog::from_manifest(&manifest, config.parallelism).unwrap();
        let coordinator = Arc::new(DpEpCoordinator::new(catalog));
        let router = Arc::new(DpRouter::new(world_size, config.limits.max_active));
        let fabric = Arc::new(MockEpFabric::new(world_size, 1024));
        let metrics = Arc::new(super::super::super::metrics::Metrics::new(
            config.limits.pages * world_size as u32,
            config.contract.cache.page_tokens,
            0,
            config.completion_token_capacity,
        ));
        let fleet_metrics = Arc::new(DpEpFleetMetrics::new_with_shared_store(
            metrics.clone(),
            world_size,
            true,
        ));
        let stop = Arc::new(AtomicBool::new(false));
        let shared_closed = Arc::new(AtomicBool::new(false));
        let shared_handles = flare_selene::offload::share_across_dp_ep_ranks(
            Box::new(CrossRankMockStore {
                page_tokens: config.contract.cache.page_tokens as u64,
                saved: std::collections::HashMap::new(),
                events: Vec::new(),
                stats: StoreStats::default(),
                last_store_rank: None,
                last_fetch_rank: None,
                active_rank: None,
                closed: shared_closed.clone(),
            }),
            world_size,
        )
        .unwrap();

        let mut senders = Vec::with_capacity(world_size);
        let mut receivers = Vec::with_capacity(world_size);
        for _ in 0..world_size {
            let (tx, rx) = mpsc::sync_channel::<Vec<Incoming>>(16);
            senders.push(tx);
            receivers.push(rx);
        }

        struct StopGuard<'a> {
            stop: &'a AtomicBool,
            coord: &'a DpEpCoordinator,
        }
        impl Drop for StopGuard<'_> {
            fn drop(&mut self) {
                self.stop.store(true, Ordering::Release);
                self.coord.wake_all();
            }
        }

        thread::scope(|scope| {
            let _stop_guard = StopGuard {
                stop: &stop,
                coord: &coordinator,
            };
            let mut threads = Vec::new();
            for (rank, (rx, store_handle)) in
                receivers.into_iter().zip(shared_handles.into_iter()).enumerate()
            {
                let cfg = &config;
                let man = manifest.clone();
                let fe = &frontend;
                let st = &stop;
                let met = &metrics;
                let fmet = &fleet_metrics;
                let coord = &coordinator;
                let fab = fabric.clone();
                threads.push(scope.spawn(move || {
                    let scheduler = configure_scheduler(cfg, &man, PolicyConfig::default()).unwrap();
                    let mut worker = new_dp_ep_worker(cfg, fe, st, met, scheduler, rx, 16);
                    worker.inputs = Some(crate::model::Inputs::new(cfg, &man).unwrap());
                    worker.attach_store(Some(Box::new(store_handle)));
                    let mut backend = MockRankBackend::new(rank, man, cfg, fab, Vec::new());
                    let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        run_dp_ep_rank_with_ingress(
                            rank,
                            &mut worker,
                            &mut backend,
                            coord,
                            fmet,
                            None,
                        )
                    }));
                    let run_res = match res {
                        Ok(r) => r,
                        Err(payload) => {
                            coord.abort(Error::execution(
                                ExecutionError::Worker,
                                format!("rank {rank} test thread panicked"),
                            ));
                            std::panic::resume_unwind(payload);
                        }
                    };
                    if let Err(err) = run_res {
                        coord.abort(err.clone());
                        panic!("rank {rank} worker failed: {err}");
                    }
                    let mut shutdown = Shutdown {
                        drained: true,
                        error: None,
                    };
                    worker.close_store(&mut shutdown);
                    assert!(shutdown.drained);
                }));
            }

            let send_and_wait = |rank: usize, tokens: Vec<u32>| {
                let prompt = plain_prompt(tokens, 2, None);
                let (_, guard) = router.route(&prompt.tokens);
                let (mut inc, mut handle) = make_incoming(prompt, metrics.clone(), guard);
                inc._rank_load = None;
                inc.host_lookup = true;
                senders[rank].send(vec![inc]).unwrap();
                coordinator.wake_all();
                let mut finished = false;
                let deadline = Instant::now() + Duration::from_secs(5);
                while Instant::now() < deadline {
                    match handle.events.try_recv() {
                        Ok(crate::server::GenerationEvent::Finished { .. }) => {
                            finished = true;
                            break;
                        }
                        Ok(crate::server::GenerationEvent::Error(e))
                        | Ok(crate::server::GenerationEvent::AdmissionRejected(e)) => {
                            panic!("rank {rank} unexpected request error: {e}");
                        }
                        Ok(_) => continue,
                        Err(tokio::sync::mpsc::error::TryRecvError::Empty) => {
                            thread::sleep(Duration::from_millis(2))
                        }
                        Err(tokio::sync::mpsc::error::TryRecvError::Disconnected) => break,
                    }
                }
                assert!(finished, "rank {rank} request did not complete within 5s");
            };

            // 1. Run prompt A on rank 0 -> publishes checkpoint A into the shared host store.
            let prompt_a: Vec<u32> = vec![65; 160];
            send_and_wait(0, prompt_a.clone());
            // 2. Evict prompt A from rank 0's GPU KV.
            let prompt_b: Vec<u32> = vec![66; 160];
            send_and_wait(0, prompt_b);
            // 3. Send extended prompt A to RANK 2 (completely cold GPU KV!) -> must restore from shared host store.
            let mut prompt_a_ext = prompt_a;
            prompt_a_ext.extend(std::iter::repeat_n(67u32, 20));
            send_and_wait(2, prompt_a_ext);

            let rendered = metrics.render();
            let fetched = rendered
                .lines()
                .find_map(|line| line.strip_prefix("flare_host_cache_fetched_total "))
                .and_then(|v| v.parse::<u64>().ok())
                .unwrap_or(0);
            assert_eq!(
                fetched, 1,
                "rank 2 must restore rank 0's checkpoint exactly once without 4x metric inflation:\n{rendered}"
            );

            stop.store(true, Ordering::Release);
            coordinator.wake_all();
            for t in threads {
                t.join().unwrap();
            }
        });
        assert!(shared_closed.load(Ordering::Acquire));
    }

    #[test]
    fn dp_ep_narrow_mode_publishes_on_rank0_only_and_restores_across_all_ranks_in_parallel() {
        use flare_selene::{
            History, HostHit, HostStore, InboundTicket, PrefixKey, PublishedCheckpoint, StoreEvent,
            StoreOutcome, StoreStats, Tier,
            index::Match,
        };

        struct NarrowMockSharedStore {
            page_tokens: u64,
            saved: std::collections::HashMap<PrefixKey, usize>,
            events: Vec<(Option<usize>, StoreEvent)>,
            stats: StoreStats,
            active_rank: Option<usize>,
            store_ranks: Arc<Mutex<Vec<Option<usize>>>>,
            fetch_ranks: Arc<Mutex<Vec<Option<usize>>>>,
            closed: Arc<AtomicBool>,
        }
        impl HostStore for NarrowMockSharedStore {
            fn set_target_rank(&mut self, rank: Option<usize>) {
                self.active_rank = rank;
            }
            fn lookup(&mut self, history: &dyn History, resident: u64, before: u64) -> Option<HostHit> {
                self.stats.lookups += 1;
                let mut best: Option<(PrefixKey, usize)> = None;
                for (&key, &pages) in &self.saved {
                    if key.consumed_tokens > resident
                        && key.consumed_tokens < before
                        && history.key_at(key.consumed_tokens) == Some(key)
                        && best.is_none_or(|(b, _)| key.consumed_tokens > b.consumed_tokens)
                    {
                        best = Some((key, pages));
                    }
                }
                let (key, _total_pages) = best?;
                self.stats.hits += 1;
                let pages = ((key.consumed_tokens / self.page_tokens)
                    - (resident / self.page_tokens)) as usize;
                let bytes = (pages as u64) * 4096 + 4096;
                Some(HostHit {
                    key,
                    consumed_tokens: key.consumed_tokens,
                    resident_tokens: resident,
                    pages,
                    bytes,
                    tier: Tier::Dram,
                    pooled: false,
                    estimated_seconds: 1e-6,
                    chain: Match {
                        key,
                        consumed_tokens: key.consumed_tokens,
                        resident_tokens: resident,
                        pages,
                        nodes: vec![key],
                        skip_pages: 0,
                    },
                })
            }
            fn store(&mut self, checkpoint: &PublishedCheckpoint) -> flare_selene::Result<StoreOutcome> {
                self.store_ranks.lock().unwrap().push(self.active_rank);
                if self.saved.contains_key(&checkpoint.key) {
                    return Ok(StoreOutcome::Present);
                }
                let pages = checkpoint.chain_pages.len();
                self.saved.insert(checkpoint.key, pages);
                self.stats.stored += 1;
                self.stats.memory_records = self.saved.len();
                self.stats.progress += 1;
                self.events.push((
                    None,
                    StoreEvent::Stored {
                        checkpoint: checkpoint.id,
                        key: checkpoint.key,
                        result: Ok((pages as u64) * 4096),
                    },
                ));
                Ok(StoreOutcome::Queued)
            }
            fn can_fetch(&self, _hit: &HostHit) -> bool {
                true
            }
            fn fetch(&mut self, hit: HostHit, _ticket: InboundTicket) -> flare_selene::Result<()> {
                let target = self.active_rank;
                self.fetch_ranks.lock().unwrap().push(target);
                self.stats.fetched += 1;
                self.stats.restores_by_tier[1] += 1;
                self.stats.bytes_in += hit.bytes;
                self.stats.progress += 1;
                self.events.push((
                    target,
                    StoreEvent::Fetched {
                        key: hit.key,
                        result: Ok(hit.bytes),
                    },
                ));
                Ok(())
            }
            fn poll(&mut self, events: &mut Vec<StoreEvent>) -> flare_selene::Result<()> {
                events.extend(self.events.drain(..).map(|(_, ev)| ev));
                Ok(())
            }
            fn poll_with_ranks(
                &mut self,
                events: &mut Vec<(Option<usize>, StoreEvent)>,
            ) -> flare_selene::Result<()> {
                events.extend(self.events.drain(..));
                Ok(())
            }
            fn stats(&self) -> StoreStats {
                self.stats
            }
            fn close(&mut self) -> flare_selene::Result<()> {
                self.closed.store(true, Ordering::Release);
                Ok(())
            }
        }

        let (mut config, manifest, frontend) = dual_catalog_fixture(2);
        let world_size = 4usize;
        config.limits.pages = 16;
        config.limits.snapshots = 1;
        let catalog = DpEpCatalog::from_manifest(&manifest, config.parallelism).unwrap();
        let coordinator = Arc::new(DpEpCoordinator::new(catalog));
        let router = Arc::new(DpRouter::new(world_size, config.limits.max_active));
        let dual_ingress = Arc::new(DualModeIngress::new_with_shared_host_store(
            router.clone(),
            world_size,
            64,
            true,
        ));
        let fabric = Arc::new(MockEpFabric::new(world_size, 1024));
        let metrics = Arc::new(super::super::super::metrics::Metrics::new(
            config.limits.pages * world_size as u32,
            config.contract.cache.page_tokens,
            0,
            config.completion_token_capacity,
        ));
        let fleet_metrics = Arc::new(DpEpFleetMetrics::new_with_shared_store(
            metrics.clone(),
            world_size,
            true,
        ));
        let stop = Arc::new(AtomicBool::new(false));
        let store_ranks = Arc::new(Mutex::new(Vec::new()));
        let fetch_ranks = Arc::new(Mutex::new(Vec::new()));
        let shared_closed = Arc::new(AtomicBool::new(false));
        let shared_handles = flare_selene::offload::share_across_dp_ep_ranks(
            Box::new(NarrowMockSharedStore {
                page_tokens: config.contract.cache.page_tokens as u64,
                saved: std::collections::HashMap::new(),
                events: Vec::new(),
                stats: StoreStats::default(),
                active_rank: None,
                store_ranks: store_ranks.clone(),
                fetch_ranks: fetch_ranks.clone(),
                closed: shared_closed.clone(),
            }),
            world_size,
        )
        .unwrap();

        struct StopGuard<'a> {
            stop: &'a AtomicBool,
            coord: &'a DpEpCoordinator,
        }
        impl Drop for StopGuard<'_> {
            fn drop(&mut self) {
                self.stop.store(true, Ordering::Release);
                self.coord.wake_all();
            }
        }

        thread::scope(|scope| {
            let _stop_guard = StopGuard {
                stop: &stop,
                coord: &coordinator,
            };
            let mut threads = Vec::new();
            let mut txs = Vec::new();
            for (rank, store_handle) in shared_handles.into_iter().enumerate() {
                let cfg = &config;
                let man = manifest.clone();
                let fe = &frontend;
                let st = &stop;
                let met = &metrics;
                let fmet = &fleet_metrics;
                let coord = &coordinator;
                let dual = &dual_ingress;
                let fab = fabric.clone();
                let (tx, rx) = mpsc::sync_channel::<Vec<Incoming>>(16);
                txs.push(tx);
                threads.push(scope.spawn(move || {
                    let (scheduler, dual_catalog_state) =
                        configure_dual_rank_scheduler(cfg, &man, PolicyConfig::default()).unwrap();
                    let mut worker = new_dp_ep_worker(cfg, fe, st, met, scheduler, rx, 16);
                    worker.inputs = Some(crate::model::Inputs::new(cfg, &man).unwrap());
                    worker.dual_catalog = dual_catalog_state;
                    worker.attach_store(Some(Box::new(store_handle)));
                    fmet.update_worker(rank, &worker, coord.mode() == ExecutionMode::Narrow);
                    let mut backend = MockRankBackend::new(rank, man, cfg, fab, Vec::new());
                    let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        run_dp_ep_rank_with_ingress(
                            rank,
                            &mut worker,
                            &mut backend,
                            coord,
                            fmet,
                            Some(dual),
                        )
                    }));
                    let run_res = match res {
                        Ok(r) => r,
                        Err(payload) => {
                            coord.abort(Error::execution(
                                ExecutionError::Worker,
                                format!("narrow rank {rank} test thread panicked"),
                            ));
                            std::panic::resume_unwind(payload);
                        }
                    };
                    if let Err(err) = run_res {
                        coord.abort(err.clone());
                        panic!("narrow rank {rank} worker failed: {err}");
                    }
                    let mut shutdown = Shutdown {
                        drained: true,
                        error: None,
                    };
                    worker.close_store(&mut shutdown);
                    assert!(shutdown.drained);
                }));
            }

            let send_narrow = |tokens: Vec<u32>| -> u64 {
                let prompt = plain_prompt(tokens, 2, None);
                let (mut inc, mut handle) = make_dual_incoming(prompt, metrics.clone());
                inc.host_lookup = true;
                dual_ingress.try_enqueue(vec![inc]).unwrap();
                coordinator.wake_all();
                let deadline = Instant::now() + Duration::from_secs(5);
                while Instant::now() < deadline {
                    match handle.events.try_recv() {
                        Ok(crate::server::GenerationEvent::Finished {
                            reused_prompt_tokens,
                            ..
                        }) => {
                            return reused_prompt_tokens;
                        }
                        Ok(crate::server::GenerationEvent::Error(e))
                        | Ok(crate::server::GenerationEvent::AdmissionRejected(e)) => {
                            panic!("narrow request unexpected error: {e}");
                        }
                        Ok(_) => continue,
                        Err(tokio::sync::mpsc::error::TryRecvError::Empty) => {
                            thread::sleep(Duration::from_millis(2))
                        }
                        Err(tokio::sync::mpsc::error::TryRecvError::Disconnected) => break,
                    }
                }
                panic!("narrow request did not complete within 5s");
            };

            // 1. Prompt A in Narrow C1 -> Rank 0 publishes checkpoint A into shared host store.
            let prompt_a: Vec<u32> = vec![65; 160];
            let _ = send_narrow(prompt_a.clone());
            // Confirm only Narrow mode ran (never escalated to Wide) and only Rank 0 stored.
            assert_eq!(coordinator.mode(), ExecutionMode::Narrow);

            // 2. Prompt B in Narrow C1 -> evicts Prompt A from all 4 GPUs (snapshots = 1).
            let prompt_b: Vec<u32> = vec![66; 160];
            let _ = send_narrow(prompt_b);
            assert_eq!(coordinator.mode(), ExecutionMode::Narrow);

            // 3. Returning Prompt A extended in Narrow C1 -> must restore from shared host store
            //    across all 4 GPUs in parallel and stay in Narrow mode!
            let mut prompt_a_ext = prompt_a;
            prompt_a_ext.extend(std::iter::repeat_n(67u32, 20));
            let cached_tokens = send_narrow(prompt_a_ext);
            assert_eq!(coordinator.mode(), ExecutionMode::Narrow);
            assert!(
                cached_tokens >= 128,
                "returning Narrow request must reuse host-restored prefix, got cached_tokens={cached_tokens}"
            );

            let stored_by = store_ranks.lock().unwrap().clone();
            assert!(!stored_by.is_empty(), "expected Rank 0 Narrow publications");
            assert!(
                stored_by.iter().all(|r| *r == Some(0)),
                "Narrow publications must run solely on Rank 0 to avoid 4x duplicate D2H: {stored_by:?}"
            );

            let mut fetched_by = fetch_ranks.lock().unwrap().clone();
            fetched_by.sort();
            assert_eq!(
                fetched_by,
                vec![Some(0), Some(1), Some(2), Some(3)],
                "Narrow returning user must fan out parallel host restore to all 4 ranks"
            );

            stop.store(true, Ordering::Release);
            coordinator.wake_all();
            drop(txs);
            for t in threads {
                t.join().unwrap();
            }
        });
        assert!(shared_closed.load(Ordering::Acquire));
    }

    #[test]
    fn dp_ep_narrow_mode_host_restore_partial_failure_and_mid_restore_escalation_stay_lockstep() {
        use flare_selene::{
            History, HostHit, HostStore, InboundTicket, PrefixKey, PublishedCheckpoint, StoreEvent,
            StoreOutcome, StoreStats, Tier,
            index::Match,
        };

        struct FaultyNarrowStore {
            page_tokens: u64,
            saved: std::collections::HashMap<PrefixKey, usize>,
            events: Vec<(Option<usize>, StoreEvent)>,
            held_fetches: Vec<(Option<usize>, StoreEvent)>,
            stats: StoreStats,
            active_rank: Option<usize>,
            fail_fetch_rank: Option<usize>,
            hold_fetch_ranks: Arc<AtomicBool>,
            hold_target_ranks: [usize; 2],
            held_seen: Arc<std::sync::atomic::AtomicUsize>,
            closed: Arc<AtomicBool>,
        }
        impl HostStore for FaultyNarrowStore {
            fn set_target_rank(&mut self, rank: Option<usize>) {
                self.active_rank = rank;
            }
            fn lookup(&mut self, history: &dyn History, resident: u64, before: u64) -> Option<HostHit> {
                let mut best: Option<(PrefixKey, usize)> = None;
                for (&key, &pages) in &self.saved {
                    if key.consumed_tokens > resident
                        && key.consumed_tokens < before
                        && history.key_at(key.consumed_tokens) == Some(key)
                        && best.is_none_or(|(b, _)| key.consumed_tokens > b.consumed_tokens)
                    {
                        best = Some((key, pages));
                    }
                }
                let (key, _) = best?;
                let pages = ((key.consumed_tokens / self.page_tokens)
                    - (resident / self.page_tokens)) as usize;
                let bytes = (pages as u64) * 4096 + 4096;
                Some(HostHit {
                    key,
                    consumed_tokens: key.consumed_tokens,
                    resident_tokens: resident,
                    pages,
                    bytes,
                    tier: Tier::Dram,
                    pooled: false,
                    estimated_seconds: 1e-6,
                    chain: Match {
                        key,
                        consumed_tokens: key.consumed_tokens,
                        resident_tokens: resident,
                        pages,
                        nodes: vec![key],
                        skip_pages: 0,
                    },
                })
            }
            fn store(&mut self, checkpoint: &PublishedCheckpoint) -> flare_selene::Result<StoreOutcome> {
                if self.saved.contains_key(&checkpoint.key) {
                    return Ok(StoreOutcome::Present);
                }
                let pages = checkpoint.chain_pages.len();
                self.saved.insert(checkpoint.key, pages);
                self.stats.stored += 1;
                self.stats.memory_records = self.saved.len();
                self.stats.progress += 1;
                self.events.push((
                    None,
                    StoreEvent::Stored {
                        checkpoint: checkpoint.id,
                        key: checkpoint.key,
                        result: Ok((pages as u64) * 4096),
                    },
                ));
                Ok(StoreOutcome::Queued)
            }
            fn can_fetch(&self, _hit: &HostHit) -> bool {
                true
            }
            fn fetch(&mut self, hit: HostHit, _ticket: InboundTicket) -> flare_selene::Result<()> {
                let target = self.active_rank;
                self.stats.progress += 1;
                if target == self.fail_fetch_rank {
                    self.events.push((
                        target,
                        StoreEvent::Fetched {
                            key: hit.key,
                            result: Err(flare_selene::Error::new("simulated rank-2 DMA fault")),
                        },
                    ));
                    return Ok(());
                }
                let ev = (
                    target,
                    StoreEvent::Fetched {
                        key: hit.key,
                        result: Ok(hit.bytes),
                    },
                );
                if self.hold_fetch_ranks.load(Ordering::Acquire)
                    && target.is_some_and(|r| self.hold_target_ranks.contains(&r))
                {
                    self.held_fetches.push(ev);
                    self.held_seen.fetch_add(1, Ordering::Release);
                } else {
                    self.events.push(ev);
                }
                Ok(())
            }
            fn poll(&mut self, events: &mut Vec<StoreEvent>) -> flare_selene::Result<()> {
                let mut ranked = Vec::new();
                self.poll_with_ranks(&mut ranked)?;
                events.extend(ranked.into_iter().map(|(_, ev)| ev));
                Ok(())
            }
            fn poll_with_ranks(
                &mut self,
                events: &mut Vec<(Option<usize>, StoreEvent)>,
            ) -> flare_selene::Result<()> {
                if !self.hold_fetch_ranks.load(Ordering::Acquire) && !self.held_fetches.is_empty() {
                    events.extend(self.held_fetches.drain(..));
                }
                events.extend(self.events.drain(..));
                Ok(())
            }
            fn stats(&self) -> StoreStats {
                self.stats
            }
            fn close(&mut self) -> flare_selene::Result<()> {
                self.closed.store(true, Ordering::Release);
                Ok(())
            }
        }

        let run_case = |fail_rank: Option<usize>, escalate_mid_restore: bool| {
            let (mut config, manifest, frontend) = dual_catalog_fixture(2);
            let world_size = 4usize;
            config.limits.pages = 16;
            config.limits.snapshots = 1;
            let catalog = DpEpCatalog::from_manifest(&manifest, config.parallelism).unwrap();
            let coordinator = Arc::new(DpEpCoordinator::new(catalog));
            let router = Arc::new(DpRouter::new(world_size, config.limits.max_active));
            let dual_ingress = Arc::new(DualModeIngress::new_with_shared_host_store(
                router.clone(),
                world_size,
                64,
                true,
            ));
            let fabric = Arc::new(MockEpFabric::new(world_size, 1024));
            let metrics = Arc::new(super::super::super::metrics::Metrics::new(
                config.limits.pages * world_size as u32,
                config.contract.cache.page_tokens,
                0,
                config.completion_token_capacity,
            ));
            let fleet_metrics = Arc::new(DpEpFleetMetrics::new_with_shared_store(
                metrics.clone(),
                world_size,
                true,
            ));
            let stop = Arc::new(AtomicBool::new(false));
            let hold_fetch_ranks = Arc::new(AtomicBool::new(false));
            let held_seen = Arc::new(std::sync::atomic::AtomicUsize::new(0));
            let shared_closed = Arc::new(AtomicBool::new(false));
            let prompt_a_owner = {
                let (owner, guard) = router.route(&vec![65u32; 160]);
                drop(guard);
                owner
            };
            let hold_target_ranks = [prompt_a_owner, (prompt_a_owner + 1) % world_size];
            let shared_handles = flare_selene::offload::share_across_dp_ep_ranks(
                Box::new(FaultyNarrowStore {
                    page_tokens: config.contract.cache.page_tokens as u64,
                    saved: std::collections::HashMap::new(),
                    events: Vec::new(),
                    held_fetches: Vec::new(),
                    stats: StoreStats::default(),
                    active_rank: None,
                    fail_fetch_rank: fail_rank,
                    hold_fetch_ranks: hold_fetch_ranks.clone(),
                    hold_target_ranks,
                    held_seen: held_seen.clone(),
                    closed: shared_closed.clone(),
                }),
                world_size,
            )
            .unwrap();

            struct StopGuard<'a> {
                stop: &'a AtomicBool,
                coord: &'a DpEpCoordinator,
                hold: &'a AtomicBool,
            }
            impl Drop for StopGuard<'_> {
                fn drop(&mut self) {
                    self.hold.store(false, Ordering::Release);
                    self.stop.store(true, Ordering::Release);
                    self.coord.wake_all();
                }
            }

            thread::scope(|scope| {
                let _guard = StopGuard {
                    stop: &stop,
                    coord: &coordinator,
                    hold: &hold_fetch_ranks,
                };
                let mut threads = Vec::new();
                let mut txs = Vec::new();
                for (rank, store_handle) in shared_handles.into_iter().enumerate() {
                    let cfg = &config;
                    let man = manifest.clone();
                    let fe = &frontend;
                    let st = &stop;
                    let met = &metrics;
                    let fmet = &fleet_metrics;
                    let coord = &coordinator;
                    let dual = &dual_ingress;
                    let fab = fabric.clone();
                    let (tx, rx) = mpsc::sync_channel::<Vec<Incoming>>(16);
                    txs.push(tx);
                    threads.push(scope.spawn(move || {
                        let (scheduler, dual_catalog_state) =
                            configure_dual_rank_scheduler(cfg, &man, PolicyConfig::default())
                                .unwrap();
                        let mut worker = new_dp_ep_worker(cfg, fe, st, met, scheduler, rx, 16);
                        worker.inputs = Some(crate::model::Inputs::new(cfg, &man).unwrap());
                        worker.dual_catalog = dual_catalog_state;
                        worker.attach_store(Some(Box::new(store_handle)));
                        let mut backend = MockRankBackend::new(rank, man, cfg, fab, Vec::new());
                        let res = run_dp_ep_rank_with_ingress(
                            rank,
                            &mut worker,
                            &mut backend,
                            coord,
                            fmet,
                            Some(dual),
                        );
                        if let Err(err) = res {
                            coord.abort(err.clone());
                            panic!("rank {rank} worker failed: {err}");
                        }
                        let mut shutdown = Shutdown {
                            drained: true,
                            error: None,
                        };
                        worker.close_store(&mut shutdown);
                        assert!(shutdown.drained);
                    }));
                }

                let wait_finished = |mut handle: super::super::Generation| -> u64 {
                    let deadline = Instant::now() + Duration::from_secs(5);
                    while Instant::now() < deadline {
                        match handle.events.try_recv() {
                            Ok(crate::server::GenerationEvent::Finished {
                                reused_prompt_tokens,
                                ..
                            }) => return reused_prompt_tokens,
                            Ok(crate::server::GenerationEvent::Error(e))
                            | Ok(crate::server::GenerationEvent::AdmissionRejected(e)) => {
                                panic!("unexpected request error: {e}");
                            }
                            Ok(_) => continue,
                            Err(tokio::sync::mpsc::error::TryRecvError::Empty) => {
                                thread::sleep(Duration::from_millis(2));
                            }
                            Err(tokio::sync::mpsc::error::TryRecvError::Disconnected) => break,
                        }
                    }
                    panic!("request did not complete within 5s");
                };

                let submit = |tokens: Vec<u32>| {
                    let prompt = plain_prompt(tokens, 2, None);
                    let (mut inc, handle) = make_dual_incoming(prompt, metrics.clone());
                    inc.host_lookup = true;
                    dual_ingress.try_enqueue(vec![inc]).unwrap();
                    coordinator.wake_all();
                    handle
                };

                // Warm Prompt A -> publish on Rank 0; evict from all 4 GPUs via Prompt B.
                let prompt_a: Vec<u32> = vec![65; 160];
                let _ = wait_finished(submit(prompt_a.clone()));
                let _ = wait_finished(submit(vec![66; 160]));

                let mut prompt_a_ext = prompt_a;
                prompt_a_ext.extend(std::iter::repeat_n(67u32, 20));
                if !escalate_mid_restore {
                    // Case 1: Rank 2 fails DMA fetch -> all 4 ranks cleanly requeue cold in Narrow mode.
                    let reused = wait_finished(submit(prompt_a_ext));
                    assert_eq!(coordinator.mode(), ExecutionMode::Narrow);
                    assert_eq!(
                        reused, 0,
                        "partial rank fetch failure must fall back cleanly to cold prefill"
                    );
                } else {
                    // Case 2: Ranks 2 & 3 hold Fetched mid-restore while a C3 burst escalates Narrow -> Wide!
                    hold_fetch_ranks.store(true, Ordering::Release);
                    let h_restore = submit(prompt_a_ext);
                    let hold_deadline = Instant::now() + Duration::from_secs(3);
                    while held_seen.load(Ordering::Acquire) < 2 {
                        assert!(
                            Instant::now() < hold_deadline,
                            "ranks 2 & 3 did not enter held fetch"
                        );
                        thread::sleep(Duration::from_millis(2));
                    }
                    // Enqueue 3 extra requests atomically (> narrow_lanes = 2) to force
                    // TransitionToWide mid-restore regardless of release-mode mock speed!
                    let mut burst_incomings = Vec::with_capacity(3);
                    let mut burst_handles = Vec::with_capacity(3);
                    for i in 0..3 {
                        let prompt = plain_prompt(vec![70 + i as u32; 80], 2, None);
                        let (mut inc, handle) = make_dual_incoming(prompt, metrics.clone());
                        inc.host_lookup = true;
                        burst_incomings.push(inc);
                        burst_handles.push(handle);
                    }
                    dual_ingress.try_enqueue(burst_incomings).unwrap();
                    coordinator.wake_all();
                    let mode_deadline = Instant::now() + Duration::from_secs(3);
                    while coordinator.mode() != ExecutionMode::Wide {
                        assert!(
                            Instant::now() < mode_deadline,
                            "burst did not escalate Narrow -> Wide mid-restore"
                        );
                        thread::sleep(Duration::from_millis(2));
                    }
                    // Release held fetches on ranks 2 & 3 now that we are in Wide mode.
                    hold_fetch_ranks.store(false, Ordering::Release);
                    coordinator.wake_all();
                    let _ = wait_finished(h_restore);
                    for h in burst_handles {
                        let _ = wait_finished(h);
                    }
                }

                stop.store(true, Ordering::Release);
                coordinator.wake_all();
                drop(txs);
                for t in threads {
                    t.join().unwrap();
                }
            });
            assert!(shared_closed.load(Ordering::Acquire));
        };

        run_case(Some(2), false);
        run_case(None, true);
    }

    #[test]
    fn dp_ep_narrow_mode_cold_shared_store_skips_host_lookup_until_first_publication() {
        use flare_selene::{
            History, HostHit, HostStore, InboundTicket, PrefixKey, PublishedCheckpoint, StoreEvent,
            StoreOutcome, StoreStats, Tier,
            index::Match,
        };

        struct CountingColdStartStore {
            page_tokens: u64,
            saved: std::collections::HashMap<PrefixKey, usize>,
            events: Vec<(Option<usize>, StoreEvent)>,
            stats: StoreStats,
            active_rank: Option<usize>,
            lookup_calls: Arc<AtomicUsize>,
            fetch_ranks: Arc<Mutex<Vec<Option<usize>>>>,
            closed: Arc<AtomicBool>,
        }
        impl HostStore for CountingColdStartStore {
            fn set_target_rank(&mut self, rank: Option<usize>) {
                self.active_rank = rank;
            }
            fn has_records(&self) -> bool {
                !self.saved.is_empty()
            }
            fn lookup(&mut self, history: &dyn History, resident: u64, before: u64) -> Option<HostHit> {
                self.lookup_calls.fetch_add(1, Ordering::Relaxed);
                let mut best: Option<(PrefixKey, usize)> = None;
                for (&key, &pages) in &self.saved {
                    if key.consumed_tokens > resident
                        && key.consumed_tokens < before
                        && history.key_at(key.consumed_tokens) == Some(key)
                        && best.is_none_or(|(b, _)| key.consumed_tokens > b.consumed_tokens)
                    {
                        best = Some((key, pages));
                    }
                }
                let (key, _) = best?;
                let pages = ((key.consumed_tokens / self.page_tokens)
                    - (resident / self.page_tokens)) as usize;
                let bytes = (pages as u64) * 4096 + 4096;
                Some(HostHit {
                    key,
                    consumed_tokens: key.consumed_tokens,
                    resident_tokens: resident,
                    pages,
                    bytes,
                    tier: Tier::Dram,
                    pooled: false,
                    estimated_seconds: 1e-6,
                    chain: Match {
                        key,
                        consumed_tokens: key.consumed_tokens,
                        resident_tokens: resident,
                        pages,
                        nodes: vec![key],
                        skip_pages: 0,
                    },
                })
            }
            fn store(&mut self, checkpoint: &PublishedCheckpoint) -> flare_selene::Result<StoreOutcome> {
                if self.saved.contains_key(&checkpoint.key) {
                    return Ok(StoreOutcome::Present);
                }
                let pages = checkpoint.chain_pages.len();
                self.saved.insert(checkpoint.key, pages);
                self.stats.stored += 1;
                self.stats.memory_records = self.saved.len();
                self.stats.progress += 1;
                self.events.push((
                    None,
                    StoreEvent::Stored {
                        checkpoint: checkpoint.id,
                        key: checkpoint.key,
                        result: Ok((pages as u64) * 4096),
                    },
                ));
                Ok(StoreOutcome::Queued)
            }
            fn can_fetch(&self, _hit: &HostHit) -> bool {
                true
            }
            fn fetch(&mut self, hit: HostHit, _ticket: InboundTicket) -> flare_selene::Result<()> {
                let target = self.active_rank;
                self.fetch_ranks.lock().unwrap().push(target);
                self.stats.fetched += 1;
                self.stats.progress += 1;
                self.events.push((
                    target,
                    StoreEvent::Fetched {
                        key: hit.key,
                        result: Ok(hit.bytes),
                    },
                ));
                Ok(())
            }
            fn poll(&mut self, events: &mut Vec<StoreEvent>) -> flare_selene::Result<()> {
                events.extend(self.events.drain(..).map(|(_, ev)| ev));
                Ok(())
            }
            fn poll_with_ranks(
                &mut self,
                events: &mut Vec<(Option<usize>, StoreEvent)>,
            ) -> flare_selene::Result<()> {
                events.extend(self.events.drain(..));
                Ok(())
            }
            fn stats(&self) -> StoreStats {
                self.stats
            }
            fn close(&mut self) -> flare_selene::Result<()> {
                self.closed.store(true, Ordering::Release);
                Ok(())
            }
        }

        let (mut config, manifest, frontend) = dual_catalog_fixture(2);
        let world_size = 4usize;
        config.limits.pages = 16;
        config.limits.snapshots = 1;
        let catalog = DpEpCatalog::from_manifest(&manifest, config.parallelism).unwrap();
        let coordinator = Arc::new(DpEpCoordinator::new(catalog));
        let router = Arc::new(DpRouter::new(world_size, config.limits.max_active));
        let dual_ingress = Arc::new(DualModeIngress::new_with_shared_host_store(
            router,
            world_size,
            64,
            true,
        ));
        let fabric = Arc::new(MockEpFabric::new(world_size, 1024));
        let metrics = Arc::new(super::super::super::metrics::Metrics::new(
            config.limits.pages * world_size as u32,
            config.contract.cache.page_tokens,
            0,
            config.completion_token_capacity,
        ));
        let fleet_metrics = Arc::new(DpEpFleetMetrics::new_with_shared_store(
            metrics.clone(),
            world_size,
            true,
        ));
        let stop = Arc::new(AtomicBool::new(false));
        let lookup_calls = Arc::new(AtomicUsize::new(0));
        let fetch_ranks = Arc::new(Mutex::new(Vec::new()));
        let shared_closed = Arc::new(AtomicBool::new(false));
        let shared_handles = flare_selene::offload::share_across_dp_ep_ranks(
            Box::new(CountingColdStartStore {
                page_tokens: config.contract.cache.page_tokens as u64,
                saved: std::collections::HashMap::new(),
                events: Vec::new(),
                stats: StoreStats::default(),
                active_rank: None,
                lookup_calls: lookup_calls.clone(),
                fetch_ranks: fetch_ranks.clone(),
                closed: shared_closed.clone(),
            }),
            world_size,
        )
        .unwrap();

        struct StopGuard<'a> {
            stop: &'a AtomicBool,
            coord: &'a DpEpCoordinator,
        }
        impl Drop for StopGuard<'_> {
            fn drop(&mut self) {
                self.stop.store(true, Ordering::Release);
                self.coord.wake_all();
            }
        }

        thread::scope(|scope| {
            let _guard = StopGuard {
                stop: &stop,
                coord: &coordinator,
            };
            let mut threads = Vec::new();
            let mut txs = Vec::new();
            for (rank, store_handle) in shared_handles.into_iter().enumerate() {
                let cfg = &config;
                let man = manifest.clone();
                let fe = &frontend;
                let st = &stop;
                let met = &metrics;
                let fmet = &fleet_metrics;
                let coord = &coordinator;
                let dual = &dual_ingress;
                let fab = fabric.clone();
                let (tx, rx) = mpsc::sync_channel::<Vec<Incoming>>(16);
                txs.push(tx);
                threads.push(scope.spawn(move || {
                    let (scheduler, dual_catalog_state) =
                        configure_dual_rank_scheduler(cfg, &man, PolicyConfig::default()).unwrap();
                    let mut worker = new_dp_ep_worker(cfg, fe, st, met, scheduler, rx, 16);
                    worker.inputs = Some(crate::model::Inputs::new(cfg, &man).unwrap());
                    worker.dual_catalog = dual_catalog_state;
                    worker.attach_store(Some(Box::new(store_handle)));
                    let mut backend = MockRankBackend::new(rank, man, cfg, fab, Vec::new());
                    let res = run_dp_ep_rank_with_ingress(
                        rank,
                        &mut worker,
                        &mut backend,
                        coord,
                        fmet,
                        Some(dual),
                    );
                    if let Err(err) = res {
                        coord.abort(err.clone());
                        panic!("rank {rank} worker failed: {err}");
                    }
                    let mut shutdown = Shutdown {
                        drained: true,
                        error: None,
                    };
                    worker.close_store(&mut shutdown);
                    assert!(shutdown.drained);
                }));
            }

            let send_narrow = |tokens: Vec<u32>| -> u64 {
                let prompt = plain_prompt(tokens, 2, None);
                let (mut inc, mut handle) = make_dual_incoming(prompt, metrics.clone());
                inc.host_lookup = true;
                dual_ingress.try_enqueue(vec![inc]).unwrap();
                coordinator.wake_all();
                let deadline = Instant::now() + Duration::from_secs(5);
                while Instant::now() < deadline {
                    match handle.events.try_recv() {
                        Ok(crate::server::GenerationEvent::Finished {
                            reused_prompt_tokens,
                            ..
                        }) => return reused_prompt_tokens,
                        Ok(crate::server::GenerationEvent::Error(e))
                        | Ok(crate::server::GenerationEvent::AdmissionRejected(e)) => {
                            panic!("unexpected narrow error: {e}");
                        }
                        Ok(_) => continue,
                        Err(tokio::sync::mpsc::error::TryRecvError::Empty) => {
                            thread::sleep(Duration::from_millis(2));
                        }
                        Err(tokio::sync::mpsc::error::TryRecvError::Disconnected) => break,
                    }
                }
                panic!("narrow request did not complete within 5s");
            };

            // 1. Cold empty store: Prompt A admission must skip host lookup (and barrier) entirely!
            let prompt_a: Vec<u32> = vec![65; 160];
            let _ = send_narrow(prompt_a.clone());
            assert_eq!(
                lookup_calls.load(Ordering::Acquire),
                0,
                "cold empty shared host store must not invoke Rank 0 lookup or host-hit barrier"
            );

            // 2. Prompt B evicts Prompt A from all 4 GPUs; now that store has_records() == true,
            //    admission probes the store on Rank 0.
            let _ = send_narrow(vec![66; 160]);
            assert!(
                lookup_calls.load(Ordering::Acquire) >= 1,
                "after first Rank 0 publication, Narrow admission must resume probing host store"
            );

            // 3. Returning Prompt A extended restores in parallel across all 4 GPUs in Narrow mode.
            let mut prompt_a_ext = prompt_a;
            prompt_a_ext.extend(std::iter::repeat_n(67u32, 20));
            let reused = send_narrow(prompt_a_ext);
            assert_eq!(coordinator.mode(), ExecutionMode::Narrow);
            assert!(
                reused >= 128,
                "returning Prompt A must restore from shared host store, got reused={reused}"
            );
            let mut fetched_by = fetch_ranks.lock().unwrap().clone();
            fetched_by.sort();
            assert_eq!(fetched_by, vec![Some(0), Some(1), Some(2), Some(3)]);

            stop.store(true, Ordering::Release);
            coordinator.wake_all();
            drop(txs);
            for t in threads {
                t.join().unwrap();
            }
        });
        assert!(shared_closed.load(Ordering::Acquire));
    }

    #[test]
    fn narrow_cancel_runs_before_failed_fetch_requeue_preserving_parked_indices_and_cancelling_inbound() {
        let (config, manifest, frontend) = dual_catalog_fixture(2);
        let page_tokens = config.contract.cache.page_tokens as u64;
        let stop = AtomicBool::new(false);
        let metrics = Arc::new(super::super::super::metrics::Metrics::new(256, 64, 0, 8));
        let fleet_metrics = DpEpFleetMetrics::new_with_shared_store(metrics.clone(), 2, true);
        let router = Arc::new(DpRouter::new(2, 4));
        let dual = DualModeIngress::new_with_shared_host_store(router, 2, 16, true);
        let (scheduler, dual_catalog_state) =
            configure_dual_rank_scheduler(&config, &manifest, PolicyConfig::default()).unwrap();
        let (_tx, rx) = mpsc::sync_channel::<Vec<Incoming>>(16);
        let mut worker = new_dp_ep_worker(&config, &frontend, &stop, &metrics, scheduler, rx, 16);
        worker.dual_catalog = dual_catalog_state;

        let make_parked = |prompt_tok: u32, req_id: u64| {
            let prompt = plain_prompt(vec![prompt_tok; 16], 4, None);
            let (mut inc, handle) = make_dual_incoming(prompt, metrics.clone());
            inc.narrow_request_id = req_id;
            let stops = crate::server::stops::TokenStops::new(
                vec![],
                config.contract.vocabulary,
            )
            .unwrap();
            let parked = super::super::Parked {
                checkpoint_accounting: Default::default(),
                last_token: None,
                stops,
                text_stops: None,
                carried: Default::default(),
                held_logprobs: VecDeque::new(),
                reasoning: None,
            };
            (inc, parked, handle)
        };

        let admit_inbound_slot = |worker: &mut Worker<'_>,
                                  dual: &DualModeIngress,
                                  tok: u32,
                                  req_id: u64| {
            let prompt_tokens = vec![tok; (page_tokens * 2 + 16) as usize];
            let prompt = plain_prompt(prompt_tokens.clone(), 4, None);
            let (mut inc, handle) = make_dual_incoming(prompt, metrics.clone());
            inc.narrow_request_id = req_id;
            let spec = crate::scheduler::RequestSpec {
                prompt: prompt_tokens,
                message_boundaries: vec![],
                conditioning: vec![],
                max_new_tokens: 4,
                grammar_constrained: false,
                prompt_logprobs: false,
                growable_output: false,
                preserve_message_anchor: false,
            };
            let plan = worker.scheduler.plan_admission(&spec).unwrap();
            let consumed_tokens = page_tokens * 2;
            let key = plan.history().key_at(consumed_tokens).unwrap();
            let admitted = worker
                .scheduler
                .admit_planned_with_checkpoint_accounting(
                    spec,
                    plan,
                    Some(crate::scheduler::InboundRequest {
                        key,
                        consumed_tokens,
                        pages: 2,
                    }),
                    None,
                )
                .unwrap();
            assert!(admitted.ticket.is_some());
            assert!(worker.scheduler.has_inbound_ticket(&key));
            let slot = admitted.handle.slot as usize;
            let stops = crate::server::stops::TokenStops::new(
                vec![],
                config.contract.vocabulary,
            )
            .unwrap();
            worker.active[slot] = Some(super::super::Active {
                request: admitted.handle,
                incoming: inc,
                last_token: None,
                next_image: 0,
                selected_images: vec![],
                prepared_image: None,
                stops,
                text_stops: None,
                carried: Default::default(),
                checkpoint_accounting: Default::default(),
                held_logprobs: VecDeque::new(),
                reasoning: None,
                pending_grammar_park: None,
            });
            dual.register_narrow_fetch(key);
            let (tracked0, done0) = dual.record_narrow_fetch_done_if_tracked(0, key, false);
            assert!(tracked0 && !done0);
            let (tracked1, all_done) = dual.record_narrow_fetch_done_if_tracked(1, key, false);
            assert!(tracked1 && all_done);
            (slot, key, handle)
        };

        // Case A: active Inbound slot AND parked[1] are cancelled in the same cycle that the
        // Inbound host-KV restore fails (`ok = false`). Cancels must run BEFORE
        // `apply_narrow_fetched_completions` so:
        //   1. the cancelled Inbound request is cancelled (not requeued live into `parked`),
        //   2. `parked[0]` (`r_live`) is NOT erroneously cancelled by a shifted index,
        //   3. `parked[1]` (`r_dead`) IS cancelled, and
        //   4. the failed inbound ticket is still cleaned up.
        let (slot_a, key_a, gen_inbound_a) = admit_inbound_slot(&mut worker, &dual, 71, 100);
        let (inc_live_a, parked_live_a, _gen_live_a) = make_parked(72, 101);
        let (inc_dead_a, parked_dead_a, gen_dead_a) = make_parked(73, 102);
        let cancel_inbound_a = worker.active[slot_a].as_ref().unwrap().incoming.cancelled.clone();
        let cancel_dead_a = inc_dead_a.cancelled.clone();
        worker.parked.push_back((inc_live_a, parked_live_a));
        worker.parked.push_back((inc_dead_a, parked_dead_a));

        cancel_inbound_a.store(true, Ordering::Release);
        cancel_dead_a.store(true, Ordering::Release);
        let cancels_a = worker.narrow_cancel_masks();
        assert!(crate::execution::dp_ep::NarrowCancelMasks::has_word_bit(
            &cancels_a.active,
            slot_a
        ));
        assert!(!crate::execution::dp_ep::NarrowCancelMasks::has_word_bit(
            &cancels_a.parked,
            0
        ));
        assert!(crate::execution::dp_ep::NarrowCancelMasks::has_word_bit(
            &cancels_a.parked,
            1
        ));

        let mut decision_a = dual.decide_narrow_leader(
            4,
            crate::execution::dp_ep::NarrowSurvivingCounts {
                active: 0,
                parked: 1,
                pending: 0,
            },
            cancels_a,
            None,
            false,
            NarrowStep::Idle,
        );
        assert!(matches!(decision_a, NarrowCycleDecision::Step { .. }));
        let mut retry_a = false;
        let (had_cancels_a, applied_fetches_a) = apply_narrow_cycle_cancels_and_fetches(
            0,
            &mut worker,
            &dual,
            &fleet_metrics,
            &mut decision_a,
            &mut retry_a,
        )
        .unwrap();
        assert!(had_cancels_a);
        assert!(applied_fetches_a);
        assert!(retry_a);
        assert_eq!(worker.active_count(), 0);
        assert!(
            !worker.scheduler.has_inbound_ticket(&key_a),
            "failed inbound ticket must still be cleaned up after cancelling its waiter"
        );
        assert_eq!(
            worker.parked.len(),
            1,
            "cancelled Inbound request must not escape into parked; only live request survives"
        );
        assert_eq!(
            worker.parked[0].0.narrow_request_id, 101,
            "innocent live parked[0] must survive uncancelled"
        );
        drop(gen_inbound_a);
        drop(gen_dead_a);

        // Case B: active Inbound slot is LIVE (not cancelled) while `parked[1]` is cancelled in
        // the same cycle that the Inbound fetch fails (`ok = false`). Cancels still target exact
        // pre-requeue parked index 1 (`r_dead_b`), leaving `r_live_a` untouched, and the live
        // Inbound slot is then cleanly requeued to the front of `parked`.
        let (slot_b, key_b, _gen_inbound_b) = admit_inbound_slot(&mut worker, &dual, 81, 200);
        let (inc_dead_b, parked_dead_b, _gen_dead_b) = make_parked(82, 201);
        let cancel_dead_b = inc_dead_b.cancelled.clone();
        worker.parked.push_back((inc_dead_b, parked_dead_b));
        cancel_dead_b.store(true, Ordering::Release);
        let cancels_b = worker.narrow_cancel_masks();
        assert!(!crate::execution::dp_ep::NarrowCancelMasks::has_word_bit(
            &cancels_b.active,
            slot_b
        ));
        assert!(crate::execution::dp_ep::NarrowCancelMasks::has_word_bit(
            &cancels_b.parked,
            1
        ));

        let mut decision_b = dual.decide_narrow_leader(
            4,
            crate::execution::dp_ep::NarrowSurvivingCounts {
                active: 1,
                parked: 1,
                pending: 0,
            },
            cancels_b,
            None,
            false,
            NarrowStep::Idle,
        );
        let mut retry_b = false;
        let (had_cancels_b, applied_fetches_b) = apply_narrow_cycle_cancels_and_fetches(
            0,
            &mut worker,
            &dual,
            &fleet_metrics,
            &mut decision_b,
            &mut retry_b,
        )
        .unwrap();
        assert!(had_cancels_b);
        assert!(applied_fetches_b);
        assert_eq!(worker.active_count(), 0);
        assert!(!worker.scheduler.has_inbound_ticket(&key_b));
        let surviving_ids: Vec<u64> = worker
            .parked
            .iter()
            .map(|(inc, _)| inc.narrow_request_id)
            .collect();
        assert_eq!(
            surviving_ids,
            vec![200, 101],
            "live Inbound slot must requeue cleanly without shifting parked[1] cancel onto live parked[0]"
        );
    }

    #[test]
    fn dp4_ep4_fleet_metrics_publishes_live_worker_kv_state_to_dp_router() {
        let (mut config, manifest, frontend) = dp_ep_test_config_and_manifest();
        // Use a compact usable page pool (mirroring host-snapshot carved `effective_config`)
        // so admitting one real prompt visibly crosses KV-pressure tiers on ranks 0/1/3
        // while rank 2 remains healthy.
        config.limits.pages = 17;
        let page_tokens = config.contract.cache.page_tokens as u64;
        let metrics = Arc::new(super::super::super::metrics::Metrics::new(
            config.limits.pages * 4,
            config.contract.cache.page_tokens,
            config.decode_weight_bytes,
            config.completion_token_capacity,
        ));
        let router = Arc::new(DpRouter::with_batch_capacities(
            4,
            config.limits.max_active,
            vec![1, 4],
        ));
        let fleet_metrics =
            Arc::new(DpEpFleetMetrics::new(metrics.clone(), 4).with_router(router.clone()));
        let stop = AtomicBool::new(false);

        let mut workers = Vec::with_capacity(4);
        let mut txs = Vec::with_capacity(4);
        for _ in 0..4 {
            let (tx, rx) = mpsc::sync_channel(8);
            let sched = configure_scheduler(&config, &manifest, PolicyConfig::default()).unwrap();
            workers.push(new_dp_ep_worker(
                &config, &frontend, &stop, &metrics, sched, rx, 8,
            ));
            txs.push(tx);
        }

        // Admit real multi-page prompts on ranks 0, 1, 3 (leaving rank 2 empty/healthy)
        // plus a queued pending request on rank 0 that has not allocated KV pages yet.
        // Rank 0: 960 tokens (+ 8 max_new_tokens = 968 <= 1024 -> 16 pages reserved),
        //         1/17 free (5%, critical pressure bucket 3).
        // Ranks 1 & 3: 896 tokens (+ 8 max_new_tokens = 904 -> 15 pages reserved),
        //              2/17 free (11%, high pressure bucket 2).
        // Rank 2: 0 tokens -> 0 pages used, 17/17 free (100%, healthy pressure bucket 0).
        let mut gens = Vec::new();
        for (rank, tok_len, tok_id) in [(0usize, 960usize, 65u32), (1, 896, 66), (3, 896, 67)] {
            let prompt = plain_prompt(vec![tok_id; tok_len], 8, None);
            let (_, guard) = router.reserve_among(&[rank], &prompt.tokens);
            let (inc, stream) = make_incoming(prompt, metrics.clone(), guard);
            gens.push(stream);
            txs[rank].send(vec![inc]).unwrap();
            assert!(matches!(
                workers[rank].admit().unwrap(),
                std::ops::ControlFlow::Continue(true)
            ));
            assert_eq!(
                workers[rank].scheduler.stats().active_requests,
                1,
                "rank {rank} prompt ({tok_len} tokens) must be admitted into scheduler"
            );
        }
        // Queue an unadmitted pending request on rank 0 (holding its router load guard `g_pend`,
        // so rank 0 holds 2 guards total — 1 admitted + 1 pending — still lighter than ranks 1..3's
        // 3 guards below) and verify it does NOT inflate physical KV token occupancy.
        let p_pending = plain_prompt(vec![68; 256], 8, None);
        let (_, g_pend) = router.reserve_among(&[0], &p_pending.tokens);
        let (inc_pend, gen_pend) = make_incoming(p_pending, metrics.clone(), g_pend);
        gens.push(gen_pend);
        workers[0].pending.push_back(inc_pend);
        drop(txs);

        // Publish live worker state strictly through `DpEpFleetMetrics::update_worker`
        // (zero manual `router.update_rank_kv_state` calls).
        for (rank, worker) in workers.iter().enumerate() {
            fleet_metrics.update_worker(rank, worker, false);
        }

        let stats0 = workers[0].scheduler.stats();
        let stats1 = workers[1].scheduler.stats();
        let stats2 = workers[2].scheduler.stats();
        let stats3 = workers[3].scheduler.stats();
        let (free0, total0, tokens0) = router.rank_kv_snapshot(0);
        let (free1, total1, tokens1) = router.rank_kv_snapshot(1);
        let (free2, total2, tokens2) = router.rank_kv_snapshot(2);
        let (free3, total3, tokens3) = router.rank_kv_snapshot(3);

        assert_eq!((total0, total1, total2, total3), (17, 17, 17, 17));
        assert_eq!(free0, stats0.free_pages);
        assert_eq!(free1, stats1.free_pages);
        assert_eq!(free2, stats2.free_pages);
        assert_eq!(free3, stats3.free_pages);
        assert!(
            free0 * 100 / total0 < 10,
            "rank 0 must be in critical KV pressure (<10% free), got {free0}/{total0}"
        );
        assert!(
            free1 * 100 / total1 < 20 && free3 * 100 / total3 < 20,
            "ranks 1 and 3 must be in high/critical KV pressure (<20% free), got {free1}/{total1}, {free3}/{total3}"
        );
        assert_eq!(free2, 17, "idle rank 2 must keep full free page headroom");

        // Physical KV token volume counts occupied non-snapshot KV pages only:
        // queued `workers[0].pending` entries do NOT inflate physical KV tokens.
        // Pin literal admission facts (`page_tokens = 64`: rank 0 occupies 16 pages = 1,024
        // tokens; ranks 1 & 3 occupy 15 pages = 960 tokens; idle rank 2 occupies 0 pages)
        // rather than mirroring the implementation formula.
        assert_eq!(page_tokens, 64);
        assert_eq!(stats0.free_pages, 1);
        assert_eq!(stats1.free_pages, 2);
        assert_eq!(stats2.free_pages, 17);
        assert_eq!(stats3.free_pages, 2);
        assert_eq!(
            (
                stats0.snapshot_backing_pages,
                stats1.snapshot_backing_pages,
                stats2.snapshot_backing_pages,
                stats3.snapshot_backing_pages,
            ),
            (0, 0, 0, 0)
        );
        assert_eq!(
            tokens0,
            16 * 64,
            "rank 0 (960 prompt + 8 max_new -> 16 pages, plus unadmitted pending) must publish 1,024 physical KV tokens"
        );
        assert_eq!(
            tokens1,
            15 * 64,
            "rank 1 (896 prompt + 8 max_new -> 15 pages) must publish 960 physical KV tokens"
        );
        assert_eq!(tokens2, 0);
        assert_eq!(
            tokens3,
            15 * 64,
            "rank 3 (896 prompt + 8 max_new -> 15 pages) must publish 960 physical KV tokens"
        );

        // Give ranks 1, 2, 3 slightly higher active load than rank 0 (within `kv_load_slack = 2`
        // and inside the `B=4` decode bucket: loads `[2, 3, 3, 3]`, where rank 0 already holds
        // 2 guards from its admitted + pending requests). Because `update_worker` published real
        // KV pressure onto the live router, a fresh cold arrival must still steer to healthy rank 2.
        let seed: Vec<u32> = vec![1, 2, 3, 4];
        router.record_replicated_prefix(&seed);
        let mut held = Vec::new();
        for (r, extra) in [(1usize, 2usize), (2, 3), (3, 2)] {
            for _ in 0..extra {
                let (_, g) = router.reserve_among(&[r], &seed);
                held.push(g);
            }
        }
        assert_eq!(router.loads(), vec![2, 3, 3, 3]);
        let fresh: Vec<u32> = (0u32..512).map(|j| 900_000 + j).collect();
        let (chosen, guard_fresh) = router.route(&fresh);
        assert_eq!(
            chosen, 2,
            "live `update_worker` KV publications must steer fresh cold arrivals end-to-end to healthy rank 2"
        );
        drop(guard_fresh);
        drop(held);

        // Shutdown publication keeps Prometheus `pending == 0` even when `workers[0].pending`
        // still holds entries, publishes the shutdown `free_pages` and `total_pages`, and resets
        // router physical KV token volume to 0.
        let shutdown_stats = SchedulerStats {
            free_pages: 13,
            ..SchedulerStats::default()
        };
        fleet_metrics.publish_shutdown(
            0,
            shutdown_stats,
            shutdown_stats.active_requests,
            config.limits.pages as usize,
            false,
        );
        let (free0_after, total0_after, tokens0_after) = router.rank_kv_snapshot(0);
        assert_eq!(free0_after, 13, "publish_shutdown must publish shutdown free_pages");
        assert_eq!(total0_after, 17);
        assert_eq!(tokens0_after, 0);
        assert_eq!(metrics.snapshot(false).pending, 0);
        drop(gens);
    }

    #[test]
    fn dual_ingress_atomic_queue_mirrors_match_wide_and_narrow_transitions() {
        let (config, manifest, _) = dual_catalog_fixture(2);
        let catalog = DpEpCatalog::from_manifest(&manifest, config.parallelism).unwrap();
        let coordinator = Arc::new(DpEpCoordinator::new(catalog));
        let router = Arc::new(DpRouter::new(4, config.limits.max_active));
        let metrics = Arc::new(super::super::super::metrics::Metrics::new(
            config.limits.pages * 4,
            config.contract.cache.page_tokens,
            0,
            config.completion_token_capacity,
        ));
        let dual = DualModeIngress::new(router.clone(), 4, 16);

        assert_eq!(dual.pending_queue_len.load(Ordering::Acquire), 0);
        for r in 0..4 {
            assert_eq!(dual.wide_queue_lens[r].load(Ordering::Acquire), 0);
            assert!(dual.drain_wide_for_rank(r, &coordinator).is_empty());
        }

        // Enqueue 3 items (> narrow_lanes=2) -> mirror reflects pending queue length.
        let mut handles = Vec::new();
        for i in 0..3 {
            let (inc, h) = make_dual_incoming(plain_prompt(vec![100 + i; 32], 2, None), metrics.clone());
            handles.push(h);
            dual.try_enqueue(vec![inc]).unwrap();
        }
        assert_eq!(dual.pending_queue_len.load(Ordering::Acquire), 3);

        // Escalate via decide_narrow_leader -> pending drains to 0, wide mirrors sum to 3.
        let decision = dual.decide_narrow_leader(
            2,
            NarrowSurvivingCounts::default(),
            NarrowCancelMasks::default(),
            None,
            false,
            NarrowStep::Idle,
        );
        assert!(matches!(decision, NarrowCycleDecision::TransitionToWide { .. }));
        assert_eq!(dual.pending_queue_len.load(Ordering::Acquire), 0);
        let wide_sum: usize = (0..4)
            .map(|r| dual.wide_queue_lens[r].load(Ordering::Acquire))
            .sum();
        assert_eq!(wide_sum, 3);

        // Drain each rank and verify per-rank atomic mirrors clear to 0.
        let mut drained = 0usize;
        for r in 0..4 {
            drained += dual.drain_wide_for_rank(r, &coordinator).len();
            assert_eq!(dual.wide_queue_lens[r].load(Ordering::Acquire), 0);
        }
        assert_eq!(drained, 3);

        // Close clears all mirrors cleanly.
        let (inc_last, _h_last) = make_dual_incoming(plain_prompt(vec![200; 16], 2, None), metrics);
        dual.try_enqueue(vec![inc_last]).unwrap();
        assert_eq!(dual.pending_queue_len.load(Ordering::Acquire), 1);
        dual.close_and_fail_all(&Error::execution(ExecutionError::Closed, "test close"));
        assert_eq!(dual.pending_queue_len.load(Ordering::Acquire), 0);
        for r in 0..4 {
            assert_eq!(dual.wide_queue_lens[r].load(Ordering::Acquire), 0);
        }
        drop(handles);
    }
}
