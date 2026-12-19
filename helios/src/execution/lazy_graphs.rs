/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Deferred CUDA graph instantiation and bounded LRU/aged-LFU upload caches for
//! cold prefill/vision and speculative graphs.
//!
//! At startup, `NativeResources::prepare_graphs_with_deferral` builds and validates
//! every `CUgraph` template (including node attributes, peer-copy detection, and
//! dependency topology), eagerly instantiating and uploading lifecycle (`init`,
//! `restore`, `snapshot`, `resume`), `decode`, `mixed`, tuning, persistent-worker,
//! the largest single-request `prefill` graph (plus tiny single-request prefills
//! up to one prefix-hash block), and a compact hot speculative anchor set, while
//! retaining deferred templates for on-demand instantiation inside
//! [`crate::execution::GraphExecutor`].
//!
//! Prefill/vision and speculative deferred graphs use **separate** bounded caches
//! (`lazy_graphs` and `lazy_spec_graphs`) so:
//! 1. Heavy prefill/vision graphs and compact speculative graphs each reserve VRAM
//!    proportional to their own deferred node counts under separate per-slot caps.
//! 2. Prefill/vision launches never evict active speculative decode shapes, and
//!    speculative acceptance fluctuations never evict hot prefill graphs.
//! 3. Both caches enforce `max_slots >= MIN_LAZY_CACHE_SLOTS` (`3`) while
//!    `GraphExecutor` allows at most two frames in flight (`FRAMES == 2`),
//!    protecting the 2 most recently launched entries from eviction so the
//!    frequency-weighted victim always satisfies `victim.last_fence <= completed`
//!    and eviction order is lockstep-deterministic across TP ranks.
//! 4. Evicted `CUgraphExec`s are destroyed synchronously before instantiation on
//!    the rank's execution thread so `cuGraphExecDestroy` never contends with
//!    `cuGraphInstantiateWithFlags` or `cuGraphUpload` on CUDA's `CUcontext` lock
//!    or same-template state during live decode.

use std::collections::{BTreeMap, HashSet};

use crate::cache::{Fence, HASH_BLOCK_TOKENS};

/// Number of most-recently-used entries strictly protected from eviction to guarantee
/// 2-frame pipelining safety (`FRAMES == 2`).
const PIPELINE_PROTECTED_RECENT: usize = 2;

/// Minimum active cache slot count (`PIPELINE_PROTECTED_RECENT + 1 = 3`) so at least
/// one completed entry is always evictable without synchronizing an in-flight frame.
pub(crate) const MIN_LAZY_CACHE_SLOTS: usize = PIPELINE_PROTECTED_RECENT + 1;

/// Maximum concurrently uploaded lazy prefill/vision `CUgraphExec`s per rank.
/// Keeps per-rank lazy prefill reserve bounded (`<= 16 * 13 MiB = 208 MiB`, proportional
/// to deferred node counts below the per-slot cap) while priority-aware aged-LFU eviction
/// and prewarm protect hot solo and packed shapes.
pub(crate) const DEFAULT_LAZY_PREFILL_CACHE_SLOTS: usize = 16;

/// Maximum concurrently uploaded lazy speculative `CUgraphExec`s per rank (`24` for wide
/// deferred catalogs, `10` compact default when `<= 30` speculative graphs are deferred).
const DEFAULT_LAZY_SPEC_CACHE_SLOTS: usize = 24;
const COMPACT_LAZY_SPEC_CACHE_SLOTS: usize = 10;
const COMPACT_LAZY_SPEC_GRAPH_THRESHOLD: usize = 30;

/// Minimum speculative graph count before cold speculative buckets are deferred.
/// Small catalogs stay fully eager with negligible VRAM overhead.
const MIN_DEFERRED_SPEC_CATALOG_GRAPHS: usize = 16;

/// Saturating hit-count ceiling for LFU-protected eviction so stale shapes still age out
/// promptly across workload regime shifts.
const MAX_HOT_HITS: u32 = 8;

/// Active per-rank lazy prefill/vision executable cache slot count.
pub(crate) fn lazy_prefill_cache_slots() -> usize {
    DEFAULT_LAZY_PREFILL_CACHE_SLOTS
}

/// Bounded per-rank LRU slot count for cached lazy speculative `CUgraphExec`s:
/// `0` when no speculative graphs are deferred, `10` when `deferred_spec_count <= 30`,
/// and `24` otherwise.
pub(crate) fn lazy_spec_cache_slots_for(deferred_spec_count: usize) -> usize {
    if deferred_spec_count == 0 {
        0
    } else if deferred_spec_count <= COMPACT_LAZY_SPEC_GRAPH_THRESHOLD {
        COMPACT_LAZY_SPEC_CACHE_SLOTS
    } else {
        DEFAULT_LAZY_SPEC_CACHE_SLOTS
    }
}

/// VRAM reserve profile for one deferred executable cache pool.
#[cfg_attr(not(feature = "runtime-core"), allow(dead_code))]
#[derive(Clone, Copy, Debug)]
struct ReserveProfile {
    bytes_per_node: u64,
    fixed_per_slot_bytes: u64,
    cushion_bytes: u64,
    slot_cap_mib: u64,
}

/// Prefill/vision reserve profile: `2.5 KiB/node + 1 MiB/slot + 6 MiB` cushion,
/// capped at `13 MiB/slot` (`<= 208 MiB` at 16 slots) to cover denser row-sharded
/// graphs without hitting `cuGraphInstantiateWithFlags` OOM.
#[cfg_attr(not(feature = "runtime-core"), allow(dead_code))]
const PREFILL_RESERVE_PROFILE: ReserveProfile = ReserveProfile {
    bytes_per_node: 2560,
    fixed_per_slot_bytes: 1 << 20,
    cushion_bytes: 6 << 20,
    slot_cap_mib: 13,
};

/// Speculative reserve profile: `3.0 KiB/node + 1.25 MiB/slot + 8 MiB` cushion,
/// capped at `8 MiB/slot` (`<= 192 MiB` at 24 slots, `<= 80 MiB` at 10 slots).
#[cfg_attr(not(feature = "runtime-core"), allow(dead_code))]
const SPEC_RESERVE_PROFILE: ReserveProfile = ReserveProfile {
    bytes_per_node: 3072,
    fixed_per_slot_bytes: 1280 << 10,
    cushion_bytes: 8 << 20,
    slot_cap_mib: 8,
};

/// Green-context partition metadata preserved on deferred templates so a lazy
/// `cuGraphInstantiateWithFlags` rejection (`CUDA_ERROR_INVALID_CLUSTER_SIZE`) reports
/// the same actionable partition-SM diagnostic as eager startup instantiation.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PartitionClusterDiagnostic {
    pub avail_sms: u32,
    pub compute_coscheduled: Option<u32>,
    pub codec_hint: &'static str,
}

impl PartitionClusterDiagnostic {
    pub fn format_rejection(&self, operation: &str, graph_name: &str) -> String {
        let alignment_detail = self
            .compute_coscheduled
            .map(|alignment| format!(", co-scheduled alignment {alignment}"))
            .unwrap_or_default();
        format!(
            "graph {graph_name} kernel cluster size rejected by CUDA driver ({operation}: CUDA_ERROR_INVALID_CLUSTER_SIZE) on partition with {} SMs{alignment_detail}{}",
            self.avail_sms, self.codec_hint
        )
    }
}

/// Borrowed CUDA `CUgraph` template retained by `NativeResources` for deferred instantiation.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct LazyGraphTemplate {
    /// Nonzero `CUgraph` handle owned by `NativeResources::templates`.
    pub template: usize,
    /// `cuGraphInstantiateWithFlags` flags recorded in the prepared core.
    pub flags: u64,
    /// Graph node count used to size the KV-cache VRAM safety reservation.
    pub node_count: usize,
    /// Optional Green Context partition cluster context for instantiation error diagnostics.
    pub partition_cluster: Option<PartitionClusterDiagnostic>,
}

/// Minimal manifest graph metadata used to classify eager vs deferred instantiation at startup.
#[cfg_attr(not(feature = "runtime-core"), allow(dead_code))]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct LazyGraphSpec<'a> {
    pub name: &'a str,
    pub kind: &'a str,
    pub batch_capacity: usize,
    pub token_capacity: usize,
    pub packed_token_capacity: usize,
    pub draft_tokens: usize,
}

/// Startup partition of deferred graph names by LRU cache pool.
#[cfg_attr(not(feature = "runtime-core"), allow(dead_code))]
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub(crate) struct DeferredSelection<'a> {
    pub prefill: HashSet<&'a str>,
    pub speculative: HashSet<&'a str>,
}

impl DeferredSelection<'_> {
    #[cfg_attr(not(feature = "runtime-core"), allow(dead_code))]
    pub(crate) fn is_deferred(&self, name: &str) -> Option<bool> {
        if self.speculative.contains(name) {
            Some(true)
        } else if self.prefill.contains(name) {
            Some(false)
        } else {
            None
        }
    }
}

/// Manifest-relative eviction protection tier for a speculative graph:
/// - upper half of the manifest's declared speculative batch range (`B > 1` and `2*B >= max_batch`) -> tier `2`
/// - mid tier (`B > 1` and `4*B >= max_batch`) -> tier `1`
/// - single-request / low-batch tail-drain shapes -> tier `0`
pub(crate) fn spec_evict_priority(batch_capacity: usize, max_spec_batch: usize) -> u8 {
    if batch_capacity <= 1 || max_spec_batch <= 1 {
        0
    } else if batch_capacity.saturating_mul(2) >= max_spec_batch {
        2
    } else if batch_capacity.saturating_mul(4) >= max_spec_batch {
        1
    } else {
        0
    }
}

/// Eviction protection tier for a prefill/vision graph derived from packed multi-request structure:
/// - `batch_capacity > 1` (packed multi-request prefill) -> tier `1`
/// - `batch_capacity <= 1` (single-request prefill/vision) -> tier `0`
pub(crate) fn prefill_evict_priority(batch_capacity: usize) -> u8 {
    u8::from(batch_capacity > 1)
}

/// Computes the deterministic startup/idle prewarm order for deferred prefill graphs, capped at
/// `max_slots - 1` so one free cache slot always remains open for on-demand in-flight prewarm.
///
/// Interleaves packed multi-request prefill/terminal graphs with single-request terminal-prefill
/// and single-request non-terminal prefill buckets (largest capacities first in each class) so
/// hot solo and packed shapes warm together without delaying ready-to-serve.
#[cfg(any(feature = "server", test))]
pub(crate) fn select_idle_prefill_prewarm_order(
    graphs: &[crate::execution::GraphDescriptor],
    lazy_graphs: &[Option<LazyGraphTemplate>],
    max_slots: usize,
) -> Vec<usize> {
    let target = max_slots.saturating_sub(1);
    if target == 0 || lazy_graphs.is_empty() {
        return Vec::new();
    }
    let mut packed: Vec<(usize, usize, bool, usize, usize)> = Vec::new();
    let mut solo_terminal: Vec<(usize, usize)> = Vec::new();
    let mut solo_prefill: Vec<(usize, usize)> = Vec::new();
    for (index, graph) in graphs.iter().enumerate() {
        if lazy_graphs.get(index).copied().flatten().is_none() {
            continue;
        }
        if !matches!(
            graph.kind,
            crate::execution::GraphKind::Prefill | crate::execution::GraphKind::TerminalPrefill
        ) {
            continue;
        }
        if graph.batch_capacity >= 2 {
            packed.push((
                graph.packed_token_capacity,
                graph.batch_capacity,
                graph.kind == crate::execution::GraphKind::TerminalPrefill,
                graph.token_capacity,
                index,
            ));
        } else if graph.kind == crate::execution::GraphKind::TerminalPrefill {
            solo_terminal.push((graph.token_capacity, index));
        } else {
            solo_prefill.push((graph.token_capacity, index));
        }
    }
    packed.sort_unstable_by(|a, b| {
        b.0.cmp(&a.0)
            .then_with(|| b.1.cmp(&a.1))
            .then_with(|| b.2.cmp(&a.2))
            .then_with(|| b.3.cmp(&a.3))
            .then_with(|| a.4.cmp(&b.4))
    });
    solo_terminal.sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    solo_prefill.sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));

    let mut order = Vec::with_capacity(target);
    let mut pi = 0usize;
    let mut ti = 0usize;
    let mut si = 0usize;
    while order.len() < target
        && (pi < packed.len() || ti < solo_terminal.len() || si < solo_prefill.len())
    {
        if pi < packed.len() && order.len() < target {
            order.push(packed[pi].4);
            pi += 1;
        }
        if ti < solo_terminal.len() && order.len() < target {
            order.push(solo_terminal[ti].1);
            ti += 1;
        }
        if si < solo_prefill.len() && order.len() < target {
            order.push(solo_prefill[si].1);
            si += 1;
        }
    }
    order
}

/// Heavy prefill/vision graph kinds eligible for deferred instantiation/upload.
/// Lifecycle (`init`, `restore`, `snapshot`, `resume`), `decode`, and `mixed` graphs always
/// remain eagerly instantiated; `speculative` deferral is governed by [`select_deferred_graphs`].
#[cfg_attr(not(feature = "runtime-core"), allow(dead_code))]
pub(crate) fn is_lazy_graph_kind(kind: &str) -> bool {
    matches!(
        kind,
        "prefill" | "terminal_prefill" | "scored_prefill" | "vision"
    )
}

/// Select which execution graphs to defer into the prefill/vision and speculative LRU caches
/// using only declared manifest graph properties (`kind`, `batch_capacity`, `token_capacity`,
/// `packed_token_capacity`, `draft_tokens`) and startup exclusions (`tuning_graphs` /
/// `persistent_workers`).
///
/// - **Prefill/vision:** pins the largest single-request `prefill` graph eager (falling back to
///   the largest single-request `terminal_prefill` when a catalog declares no `prefill` graphs),
///   together with tiny single-request `prefill` graphs up to one prefix-hash block
///   (`HASH_BLOCK_TOKENS = 64`), and defers remaining prefill/vision graphs.
/// - **Speculative:** small catalogs (`<= 16` speculative graphs) stay fully eager. Wider
///   catalogs keep a uniform per-batch anchor set eager (`B = 1` single-token fallback, the
///   maximum-packed full-draft graph for every declared batch, and the median packed full-draft
///   graph when a batch declares more than 2 packed buckets) and defer the remaining buckets
///   into the dedicated speculative cache.
#[cfg_attr(not(feature = "runtime-core"), allow(dead_code))]
pub(crate) fn select_deferred_graphs<'a>(
    graphs: &[LazyGraphSpec<'a>],
    excluded: &HashSet<&str>,
) -> DeferredSelection<'a> {
    let mut selection = DeferredSelection::default();

    let pick_largest_solo = |kind: &str| {
        graphs
            .iter()
            .filter(|g| g.kind == kind && g.batch_capacity == 1 && !excluded.contains(g.name))
            .max_by(|a, b| {
                a.token_capacity
                    .cmp(&b.token_capacity)
                    .then_with(|| a.name.cmp(b.name))
            })
            .map(|g| g.name)
    };
    let pinned_prefill =
        pick_largest_solo("prefill").or_else(|| pick_largest_solo("terminal_prefill"));
    let is_pinned_small_prefill = |g: &LazyGraphSpec<'a>| {
        g.kind == "prefill" && g.batch_capacity == 1 && g.token_capacity <= HASH_BLOCK_TOKENS
    };

    for g in graphs {
        if excluded.contains(g.name) {
            continue;
        }
        if is_lazy_graph_kind(g.kind)
            && Some(g.name) != pinned_prefill
            && !is_pinned_small_prefill(g)
        {
            selection.prefill.insert(g.name);
        }
    }

    let spec_graphs: Vec<LazyGraphSpec<'a>> = graphs
        .iter()
        .copied()
        .filter(|g| g.kind == "speculative" && !excluded.contains(g.name))
        .collect();
    if spec_graphs.len() <= MIN_DEFERRED_SPEC_CATALOG_GRAPHS {
        return selection;
    }

    let mut by_batch: BTreeMap<usize, Vec<LazyGraphSpec<'a>>> = BTreeMap::new();
    for g in &spec_graphs {
        by_batch.entry(g.batch_capacity).or_default().push(*g);
    }
    let mut hot: HashSet<&'a str> = HashSet::new();
    for (batch, group) in by_batch {
        // Keep single-request non-packed fallback eager for zero-cold-upload grammar/fallback steps.
        if batch == 1 {
            for g in group.iter().filter(|g| g.token_capacity <= 1) {
                hot.insert(g.name);
            }
        }
        let packed: Vec<LazyGraphSpec<'a>> = group
            .iter()
            .copied()
            .filter(|g| g.token_capacity > 1)
            .collect();
        if packed.is_empty() {
            for g in &group {
                hot.insert(g.name);
            }
            continue;
        }
        let max_drafts = packed.iter().map(|g| g.draft_tokens).max().unwrap_or(0);
        let mut top_draft: Vec<LazyGraphSpec<'a>> = packed
            .into_iter()
            .filter(|g| g.draft_tokens == max_drafts)
            .collect();
        top_draft.sort_by(|a, b| {
            a.packed_token_capacity
                .cmp(&b.packed_token_capacity)
                .then_with(|| a.token_capacity.cmp(&b.token_capacity))
                .then_with(|| a.name.cmp(b.name))
        });
        if let Some(full) = top_draft.last() {
            hot.insert(full.name);
        }
        if top_draft.len() > 2 {
            hot.insert(top_draft[top_draft.len() / 2].name);
        }
    }
    for g in spec_graphs {
        if !hot.contains(g.name) {
            selection.speculative.insert(g.name);
        }
    }

    selection
}

#[cfg_attr(not(feature = "runtime-core"), allow(dead_code))]
fn reserve_bytes_for_pool(
    deferred_node_counts: &[usize],
    cache_slots: usize,
    profile: ReserveProfile,
) -> u64 {
    if deferred_node_counts.is_empty() || cache_slots == 0 {
        return 0;
    }
    let active_slots = cache_slots.min(deferred_node_counts.len());
    let mut sorted = deferred_node_counts.to_vec();
    sorted.sort_unstable_by(|a, b| b.cmp(a));
    let top_nodes: u64 = sorted.iter().take(active_slots).map(|&n| n as u64).sum();
    let estimate = top_nodes
        .saturating_mul(profile.bytes_per_node)
        .saturating_add((active_slots as u64).saturating_mul(profile.fixed_per_slot_bytes))
        .saturating_add(profile.cushion_bytes);
    let cap = (active_slots as u64).saturating_mul(profile.slot_cap_mib << 20);
    estimate.min(cap)
}

/// VRAM safety reservation (in bytes) held back during KV-cache sizing for deferred
/// prefill/vision executables.
#[cfg_attr(not(feature = "runtime-core"), allow(dead_code))]
pub(crate) fn lazy_prefill_reserve_bytes(
    deferred_node_counts: &[usize],
    cache_slots: usize,
) -> u64 {
    reserve_bytes_for_pool(deferred_node_counts, cache_slots, PREFILL_RESERVE_PROFILE)
}

/// VRAM safety reservation (in bytes) held back during KV-cache sizing for deferred
/// speculative executables.
#[cfg_attr(not(feature = "runtime-core"), allow(dead_code))]
pub(crate) fn lazy_spec_reserve_bytes(
    deferred_spec_node_counts: &[usize],
    cache_slots: usize,
) -> u64 {
    reserve_bytes_for_pool(deferred_spec_node_counts, cache_slots, SPEC_RESERVE_PROFILE)
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct CacheEntry<H> {
    graph_index: usize,
    handle: H,
    last_fence: Fence,
    /// Optional fence after which a prewarmed entry's `cuGraphUpload` is guaranteed complete.
    /// Checked against `completed` only if this entry is chosen as the eviction victim; kept
    /// separate from `last_fence` (`Fence(0)` on prewarm) so prewarmed entries never displace
    /// launched in-flight frames from `PIPELINE_PROTECTED_RECENT`.
    upload_fence: Option<Fence>,
    hits: u32,
    priority: u8,
}

impl<H> CacheEntry<H> {
    fn busy_fence(&self) -> Fence {
        self.last_fence.max(self.upload_fence.unwrap_or(Fence(0)))
    }
}

/// Single-threaded bounded cache of instantiated lazy `CUgraphExec`s owned by `GraphExecutor`.
///
/// Uses a 2-frame-safe, lockstep-deterministic priority-aware aged-LFU/LRU policy:
/// - The 2 most recently launched entries (highest `last_fence`) are never evicted, guaranteeing
///   `victim.last_fence <= completed` under 2-frame pipelining without stream synchronization.
/// - Among remaining entries, the cache evicts the lowest
///   `(upload_in_pipeline, effective_hits, effective_priority, last_fence, graph_index)` entry
///   so one-off low-priority arrivals never evict active high-batch working-set or packed prefill
///   shapes, while ties break deterministically by `graph_index` across TP ranks.
/// - On each eviction, remaining entries decrement `hits` by 1 so previously hot shapes age out
///   cleanly (losing their priority bonus once `hits == 0`) when the serving regime changes.
pub(crate) struct LazyGraphCache<H = usize> {
    max_slots: usize,
    entries: Vec<CacheEntry<H>>,
}

impl<H: Copy> LazyGraphCache<H> {
    pub(crate) fn new(max_slots: usize) -> Self {
        let capacity = if max_slots == 0 {
            0
        } else {
            max_slots.max(MIN_LAZY_CACHE_SLOTS)
        };
        Self {
            max_slots: capacity,
            entries: Vec::with_capacity(capacity),
        }
    }

    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        self.entries.len()
    }

    /// True if `graph_index` already has an instantiated executable cached.
    pub(crate) fn contains(&self, graph_index: usize) -> bool {
        self.entries
            .iter()
            .any(|entry| entry.graph_index == graph_index)
    }

    /// True if the cache is active and has at least one free slot available for in-flight prewarm.
    pub(crate) fn has_free_slot(&self) -> bool {
        self.max_slots > 0 && self.entries.len() < self.max_slots
    }

    /// True if `graph_index` is uncached and a free slot exists so prewarming will never call
    /// synchronous `cuGraphExecDestroy` while a GPU graph is running.
    pub(crate) fn can_prewarm(&self, graph_index: usize) -> bool {
        self.has_free_slot() && !self.contains(graph_index)
    }

    /// True if the cache is full (`len >= max_slots`) and should proactively evict one
    /// victim while the GPU is completely idle (`outstanding == 0`) so the next in-flight
    /// `prewarm()` always has a free slot without blocking on `cuGraphExecDestroy`.
    pub(crate) fn needs_idle_evict(&self) -> bool {
        self.max_slots > 0 && self.entries.len() >= self.max_slots
    }

    /// Proactively evict one victim (`max_slots -> max_slots - 1`) while the GPU is idle
    /// (`outstanding == 0`), synchronizing `model` whenever `victim.busy_fence() > completed`
    /// (for example a freshly prewarmed `cuGraphUpload`) before destroying its handle.
    /// Returns `Ok(true)` if a victim was evicted, or `Ok(false)` when a free slot already exists.
    pub(crate) fn evict_one_idle<E, SyncFn, Destroy>(
        &mut self,
        completed: Fence,
        current_fence: Option<Fence>,
        sync_stream: SyncFn,
        destroy: Destroy,
    ) -> std::result::Result<bool, E>
    where
        SyncFn: FnOnce() -> std::result::Result<(), E>,
        Destroy: FnOnce(H) -> std::result::Result<(), E>,
    {
        if !self.needs_idle_evict() {
            return Ok(false);
        }
        let victim_pos = self.select_victim_pos(current_fence);
        if self.entries[victim_pos].busy_fence() > completed {
            sync_stream()?;
        }
        // Detach the victim before calling `destroy` so a teardown error cannot leave a stale
        // handle in `self.entries` that `clear()` would attempt to destroy a second time.
        let victim = self.entries.swap_remove(victim_pos);
        destroy(victim.handle)?;
        self.age_entries();
        Ok(true)
    }

    /// Pre-instantiate and cache `graph_index` ahead of launch when a free slot already exists
    /// (`entries.len() < max_slots`), so prewarming never calls synchronous `cuGraphExecDestroy`
    /// while a GPU graph is executing.
    ///
    /// Gives prewarmed higher-priority entries `hits = 1 + priority` so they survive one-shot
    /// lower-priority bursts before first use. Inserts at `last_fence = Fence(0)` so prewarmed
    /// entries never displace launched in-flight frames from `PIPELINE_PROTECTED_RECENT`;
    /// `upload_fence` is tracked separately and synchronized if evicted before upload completes.
    pub(crate) fn prewarm<E, Inst>(
        &mut self,
        graph_index: usize,
        upload_fence: Fence,
        priority: u8,
        instantiate: Inst,
    ) -> std::result::Result<bool, E>
    where
        Inst: FnOnce() -> std::result::Result<H, E>,
    {
        if !self.can_prewarm(graph_index) {
            return Ok(false);
        }
        debug_assert!(self.entries.len() < self.max_slots);
        let handle = instantiate()?;
        self.entries.push(CacheEntry {
            graph_index,
            handle,
            last_fence: Fence(0),
            upload_fence: Some(upload_fence),
            hits: 1u32.saturating_add(u32::from(priority)),
            priority,
        });
        Ok(true)
    }

    /// Deterministically choose a victim slot outside the 2 most recently launched entries.
    fn select_victim_pos(&self, current_fence: Option<Fence>) -> usize {
        debug_assert!(self.entries.len() > PIPELINE_PROTECTED_RECENT);
        let mut newest = (usize::MAX, Fence(0), 0usize);
        let mut second = (usize::MAX, Fence(0), 0usize);
        for (pos, entry) in self.entries.iter().enumerate() {
            let recency = (entry.last_fence, entry.graph_index);
            if newest.0 == usize::MAX || recency > (newest.1, newest.2) {
                second = newest;
                newest = (pos, entry.last_fence, entry.graph_index);
            } else if second.0 == usize::MAX || recency > (second.1, second.2) {
                second = (pos, entry.last_fence, entry.graph_index);
            }
        }
        // Prefer evicting completed entries before freshly prewarmed entries whose upload is
        // still within the 2-frame pipeline window. Depends only on the lockstep submission
        // `current_fence`, preserving cross-rank eviction determinism.
        let upload_in_pipeline = |entry: &CacheEntry<H>| -> bool {
            current_fence.is_some_and(|cur| {
                entry.upload_fence.is_some_and(|uf| {
                    uf.0.saturating_add(PIPELINE_PROTECTED_RECENT as u64) > cur.0
                })
            })
        };
        self.entries
            .iter()
            .enumerate()
            .filter(|&(pos, _)| pos != newest.0 && pos != second.0)
            .min_by_key(|(_, entry)| {
                // Warm higher-priority entries (`hits > 0`, `priority > 0`) receive bounded
                // effective-hit protection against one-shot low-priority arrivals, while entries
                // aged down to `hits == 0` lose both bonus and priority tie-breaking so they
                // evict in pure LRU order on regime shifts. `entry.graph_index` breaks all
                // remaining ties independent of `swap_remove` slot order across ranks.
                let effective_priority = if entry.hits > 0 { entry.priority } else { 0 };
                let bonus = u32::from(effective_priority).saturating_mul(2);
                (
                    upload_in_pipeline(entry),
                    entry.hits.saturating_add(bonus),
                    effective_priority,
                    entry.last_fence,
                    entry.graph_index,
                )
            })
            .map(|(pos, _)| pos)
            .expect("full lazy graph cache (>=3 slots) must contain an evictable entry")
    }

    fn age_entries(&mut self) {
        for entry in &mut self.entries {
            entry.hits = entry.hits.saturating_sub(1);
        }
    }

    /// Resolve a lazy graph executable for `graph_index` at submission `fence`, destroying any
    /// evicted victim synchronously *before* instantiating the replacement.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn resolve<E, Inst, SyncFn, Destroy>(
        &mut self,
        graph_index: usize,
        fence: Fence,
        completed: Fence,
        priority: u8,
        instantiate: Inst,
        sync_stream: SyncFn,
        destroy: Destroy,
    ) -> std::result::Result<H, E>
    where
        Inst: FnOnce() -> std::result::Result<H, E>,
        SyncFn: FnOnce() -> std::result::Result<(), E>,
        Destroy: FnOnce(H) -> std::result::Result<(), E>,
    {
        assert!(
            self.max_slots >= MIN_LAZY_CACHE_SLOTS,
            "lazy graph resolve called on inactive cache"
        );
        if let Some(entry) = self
            .entries
            .iter_mut()
            .find(|entry| entry.graph_index == graph_index)
        {
            entry.last_fence = fence;
            entry.upload_fence = None;
            entry.hits = entry.hits.saturating_add(1).min(MAX_HOT_HITS);
            entry.priority = entry.priority.max(priority);
            return Ok(entry.handle);
        }
        if self.entries.len() >= self.max_slots {
            let victim_pos = self.select_victim_pos(Some(fence));
            if self.entries[victim_pos].busy_fence() > completed {
                sync_stream()?;
            }
            // Detach the victim before calling `destroy` so a teardown error cannot leave a
            // stale handle in `self.entries` that `clear()` would attempt to destroy again.
            let victim = self.entries.swap_remove(victim_pos);
            destroy(victim.handle)?;
            self.age_entries();
        }
        let handle = instantiate()?;
        self.entries.push(CacheEntry {
            graph_index,
            handle,
            last_fence: fence,
            upload_fence: None,
            hits: 1,
            priority,
        });
        Ok(handle)
    }

    /// Destroy every cached executable in reverse insertion order.
    pub(crate) fn clear<Destroy>(&mut self, mut destroy: Destroy)
    where
        Destroy: FnMut(H),
    {
        for entry in self.entries.drain(..).rev() {
            destroy(entry.handle);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn wide_speculative_catalog_names_and_specs(
    ) -> Vec<(String, &'static str, usize, usize, usize, usize)> {
        let mut items = Vec::new();
        for w in [
            128, 256, 512, 768, 1536, 2304, 3072, 4608, 6144, 8448, 9216, 12288, 15360, 18432,
        ] {
            items.push((format!("prefill{w}"), "prefill", 1, w, 0, 0));
        }
        items.push((
            "terminal_prefill18432".to_owned(),
            "terminal_prefill",
            1,
            18432,
            0,
            0,
        ));
        for w in [576, 1152, 2304, 4608, 9216] {
            items.push((format!("vision{w}"), "vision", 1, w, 0, 0));
        }
        for b in [1, 2, 4, 6, 8, 12, 16] {
            items.push((format!("speculative{b}x1"), "speculative", b, 1, b, 0));
        }
        let packed_d5: &[(usize, &[usize])] = &[
            (1, &[6]),
            (2, &[6, 7, 8, 10, 12]),
            (4, &[6, 7, 8, 9, 11, 13, 16, 20, 24]),
            (6, &[7, 8, 10, 12, 15, 18, 22, 27, 32, 36]),
            (8, &[9, 11, 12, 14, 17, 21, 26, 32, 39, 47]),
            (12, &[13, 16, 20, 25, 32, 38, 47, 62, 72]),
            (16, &[17, 19, 22, 28, 32, 36, 41, 47, 55, 64, 78, 96]),
        ];
        for &(b, ps) in packed_d5 {
            for &p in ps {
                items.push((
                    format!("packed-speculative{b}x6-drafts5-tokens{p}"),
                    "speculative",
                    b,
                    6,
                    p,
                    5,
                ));
            }
        }
        for b in [1, 2, 4] {
            items.push((
                format!("packed-speculative{b}x6-drafts4-tokens5"),
                "speculative",
                b,
                6,
                5,
                4,
            ));
        }
        for b in [1, 2] {
            items.push((
                format!("packed-speculative{b}x6-drafts3-tokens4"),
                "speculative",
                b,
                6,
                4,
                3,
            ));
            items.push((
                format!("packed-speculative{b}x6-drafts2-tokens3"),
                "speculative",
                b,
                6,
                3,
                2,
            ));
        }
        items.push((
            "packed-speculative1x6-drafts1-tokens2".to_owned(),
            "speculative",
            1,
            6,
            2,
            1,
        ));
        for b in [1, 2, 4, 6, 8, 12, 16] {
            for kind in ["resume", "init", "restore", "snapshot"] {
                items.push((format!("{kind}{b}"), kind, b, 1, 0, 0));
            }
        }
        assert_eq!(items.len(), 119);
        items
    }

    #[test]
    fn cache_slots_defaults_select_compact_spec_budget() {
        assert_eq!(DEFAULT_LAZY_PREFILL_CACHE_SLOTS, 16);
        assert_eq!(lazy_prefill_cache_slots(), DEFAULT_LAZY_PREFILL_CACHE_SLOTS);
        assert_eq!(lazy_spec_cache_slots_for(0), 0);
        assert_eq!(lazy_spec_cache_slots_for(28), 10);
        assert_eq!(lazy_spec_cache_slots_for(30), 10);
        assert_eq!(lazy_spec_cache_slots_for(54), 24);
    }

    #[test]
    fn lazy_graph_kind_filter_keeps_decode_speculative_and_lifecycle_separate() {
        for deferred in ["prefill", "terminal_prefill", "scored_prefill", "vision"] {
            assert!(is_lazy_graph_kind(deferred), "{deferred} should be lazy");
        }
        for eager in ["init", "restore", "snapshot", "decode", "speculative", "mixed", "resume"] {
            assert!(
                !is_lazy_graph_kind(eager),
                "{eager} must not match prefill/vision filter"
            );
        }
    }

    #[test]
    fn wide_speculative_catalog_pins_prefill_and_uniform_per_batch_spec_anchors() {
        let raw = wide_speculative_catalog_names_and_specs();
        let specs: Vec<LazyGraphSpec<'_>> = raw
            .iter()
            .map(|(name, kind, b, w, p, d)| LazyGraphSpec {
                name: name.as_str(),
                kind,
                batch_capacity: *b,
                token_capacity: *w,
                packed_token_capacity: *p,
                draft_tokens: *d,
            })
            .collect();
        let sel = select_deferred_graphs(&specs, &HashSet::new());
        assert!(!sel.prefill.contains("prefill18432"));
        assert!(sel.prefill.contains("prefill128"));
        assert_eq!(sel.prefill.len(), 19);
        assert!(sel.prefill.contains("terminal_prefill18432"));
        assert!(sel.prefill.contains("vision9216"));
        // 71 total spec graphs: 14 uniform eager anchors (B=1 fallback + full-draft ceiling
        // for all 7 batches + median bucket for the 6 multi-bucket batches) -> 57 deferred.
        assert_eq!(sel.speculative.len(), 57);
        for must_be_eager in [
            "speculative1x1",
            "packed-speculative1x6-drafts5-tokens6",
            "packed-speculative2x6-drafts5-tokens8",
            "packed-speculative2x6-drafts5-tokens12",
            "packed-speculative4x6-drafts5-tokens11",
            "packed-speculative4x6-drafts5-tokens24",
            "packed-speculative6x6-drafts5-tokens18",
            "packed-speculative6x6-drafts5-tokens36",
            "packed-speculative8x6-drafts5-tokens21",
            "packed-speculative8x6-drafts5-tokens47",
            "packed-speculative12x6-drafts5-tokens32",
            "packed-speculative12x6-drafts5-tokens72",
            "packed-speculative16x6-drafts5-tokens41",
            "packed-speculative16x6-drafts5-tokens96",
        ] {
            assert!(
                !sel.speculative.contains(must_be_eager),
                "{must_be_eager} must remain eager"
            );
        }
    }

    #[test]
    fn small_speculative_catalog_and_excluded_graphs_remain_eager() {
        let specs = [
            LazyGraphSpec {
                name: "prefill16",
                kind: "prefill",
                batch_capacity: 1,
                token_capacity: 16,
                packed_token_capacity: 0,
                draft_tokens: 0,
            },
            LazyGraphSpec {
                name: "prefill32",
                kind: "prefill",
                batch_capacity: 1,
                token_capacity: 32,
                packed_token_capacity: 0,
                draft_tokens: 0,
            },
            LazyGraphSpec {
                name: "prefill64",
                kind: "prefill",
                batch_capacity: 1,
                token_capacity: HASH_BLOCK_TOKENS,
                packed_token_capacity: 0,
                draft_tokens: 0,
            },
            LazyGraphSpec {
                name: "prefill128",
                kind: "prefill",
                batch_capacity: 1,
                token_capacity: 128,
                packed_token_capacity: 0,
                draft_tokens: 0,
            },
            LazyGraphSpec {
                name: "prefill18432",
                kind: "prefill",
                batch_capacity: 1,
                token_capacity: 18432,
                packed_token_capacity: 0,
                draft_tokens: 0,
            },
            LazyGraphSpec {
                name: "prefill_packed_b8_w64_p512",
                kind: "prefill",
                batch_capacity: 8,
                token_capacity: 64,
                packed_token_capacity: 512,
                draft_tokens: 0,
            },
            LazyGraphSpec {
                name: "terminal_prefill18432",
                kind: "terminal_prefill",
                batch_capacity: 1,
                token_capacity: 18432,
                packed_token_capacity: 0,
                draft_tokens: 0,
            },
            LazyGraphSpec {
                name: "spec_small",
                kind: "speculative",
                batch_capacity: 4,
                token_capacity: 4,
                packed_token_capacity: 16,
                draft_tokens: 3,
            },
        ];
        let excluded = HashSet::from(["prefill128"]);
        let sel = select_deferred_graphs(&specs, &excluded);
        for eager in [
            "prefill16",
            "prefill32",
            "prefill64",
            "prefill128",
            "prefill18432",
            "spec_small",
        ] {
            assert!(!sel.prefill.contains(eager), "{eager} must stay eager");
            assert!(!sel.speculative.contains(eager), "{eager} must stay eager");
        }
        for deferred in ["prefill_packed_b8_w64_p512", "terminal_prefill18432"] {
            assert!(
                sel.prefill.contains(deferred),
                "{deferred} must remain deferred"
            );
        }
    }

    #[test]
    fn reserve_bytes_formulas_respect_node_scaling_and_slot_caps() {
        assert_eq!(lazy_prefill_reserve_bytes(&[], 4), 0);
        assert_eq!(lazy_prefill_reserve_bytes(&[3000, 3000], 0), 0);
        assert_eq!(lazy_spec_reserve_bytes(&[], 8), 0);
        // Small graphs stay proportional below the per-slot cap:
        // 1024 * 2560 (2.5 MiB) + 2 * 1 MiB + 6 MiB = 10.5 MiB (< 26 MiB cap).
        assert_eq!(
            lazy_prefill_reserve_bytes(&[512, 512], 4),
            (10 << 20) + (512 << 10)
        );
        // Reserve cap aligns strictly with `active_slots * slot_cap_mib`.
        assert_eq!(
            lazy_prefill_reserve_bytes(&[100_000; 32], DEFAULT_LAZY_PREFILL_CACHE_SLOTS),
            208 << 20
        );
        assert_eq!(lazy_prefill_reserve_bytes(&[100_000; 20], 10), 130 << 20);
        assert_eq!(
            lazy_prefill_reserve_bytes(&[100_000; 8], DEFAULT_LAZY_PREFILL_CACHE_SLOTS),
            104 << 20
        );
        assert_eq!(lazy_spec_reserve_bytes(&[100_000; 20], 10), 80 << 20);
        assert_eq!(
            lazy_spec_reserve_bytes(&[100_000; 64], DEFAULT_LAZY_SPEC_CACHE_SLOTS),
            192 << 20
        );
        // Denser multi-rank prefill catalog (16 active slots, proportional below 208 MiB cap)
        // + 24 spec slots (650 nodes -> 87,769,088 bytes).
        let dense_nodes = [
            7048, 7006, 6930, 6924, 6890, 6844, 6696, 6536, 6364, 6354, 6354, 2475, 2459, 2026,
            1869, 748,
        ];
        let dense_prefill =
            lazy_prefill_reserve_bytes(&dense_nodes, DEFAULT_LAZY_PREFILL_CACHE_SLOTS);
        let expected_prefill = dense_nodes.iter().map(|&n| n as u64).sum::<u64>() * 2560
            + (16 << 20)
            + (6 << 20);
        assert_eq!(dense_prefill, expected_prefill.min(208 << 20));
        let spec24_reserve = lazy_spec_reserve_bytes(&[650; 63], DEFAULT_LAZY_SPEC_CACHE_SLOTS);
        let expected_spec = (24 * 650u64) * 3072 + 24 * (1280 << 10) + (8 << 20);
        assert_eq!(spec24_reserve, expected_spec);
        assert_eq!(spec24_reserve, 87_769_088);
    }

    #[test]
    fn lru_cache_eviction_is_lockstep_deterministic_and_prewarm_never_destroys_inflight() {
        let mut cache = LazyGraphCache::<usize>::new(4);
        let mut created = Vec::new();
        let mut destroyed = Vec::new();

        for (idx, fence) in [(10, Fence(1)), (11, Fence(2)), (12, Fence(3)), (13, Fence(4))] {
            cache
                .resolve::<&str, _, _, _>(
                    idx,
                    fence,
                    Fence(fence.0.saturating_sub(2)),
                    0,
                    || {
                        created.push(idx);
                        Ok(idx * 10)
                    },
                    || Ok(()),
                    |h| {
                        destroyed.push(h);
                        Ok(())
                    },
                )
                .unwrap();
        }
        assert!(cache.needs_idle_evict());
        assert!(!cache.can_prewarm(14));
        assert!(!cache.prewarm::<&str, _>(14, Fence(5), 0, || Ok(140)).unwrap());
        assert!(destroyed.is_empty());

        assert!(
            cache
                .evict_one_idle::<&str, _, _>(Fence(4), Some(Fence(5)), || Ok(()), |h| {
                    destroyed.push(h);
                    Ok(())
                })
                .unwrap()
        );
        assert_eq!(destroyed, vec![100]);
        assert!(cache.can_prewarm(14));
        assert!(
            cache
                .prewarm::<&str, _>(14, Fence(5), 0, || {
                    created.push(14);
                    Ok(140)
                })
                .unwrap()
        );
        assert!(cache.contains(14));
        let before = created.len();
        let h = cache
            .resolve::<&str, _, _, _>(14, Fence(5), Fence(3), 0, || Ok(999), || Ok(()), |_| Ok(()))
            .unwrap();
        assert_eq!(h, 140);
        assert_eq!(created.len(), before);
    }

    #[test]
    fn evict_one_idle_deprioritizes_fresh_upload_and_syncs_when_busy_fence_exceeds_completed() {
        let mut cache = LazyGraphCache::<usize>::new(4);
        cache.resolve::<&str, _, _, _>(1, Fence(1), Fence(0), 0, || Ok(10), || Ok(()), |_| Ok(())).unwrap();
        cache.resolve::<&str, _, _, _>(2, Fence(2), Fence(1), 0, || Ok(20), || Ok(()), |_| Ok(())).unwrap();
        cache.resolve::<&str, _, _, _>(3, Fence(3), Fence(2), 0, || Ok(30), || Ok(()), |_| Ok(())).unwrap();
        assert!(cache.prewarm::<&str, _>(4, Fence(4), 0, || Ok(40)).unwrap());
        let mut synced = false;
        let mut destroyed = Vec::new();
        assert!(
            cache
                .evict_one_idle::<&str, _, _>(
                    Fence(3),
                    Some(Fence(4)),
                    || {
                        synced = true;
                        Ok(())
                    },
                    |h| {
                        destroyed.push(h);
                        Ok(())
                    },
                )
                .unwrap()
        );
        assert_eq!(
            destroyed,
            vec![10],
            "older completed entry must be evicted before freshly prewarmed graph"
        );
        assert!(!synced, "completed victim must not trigger unnecessary stream sync");
        assert!(cache.contains(4));

        let mut tight = LazyGraphCache::<usize>::new(3);
        tight.resolve::<&str, _, _, _>(1, Fence(1), Fence(0), 0, || Ok(10), || Ok(()), |_| Ok(())).unwrap();
        tight.resolve::<&str, _, _, _>(2, Fence(2), Fence(1), 0, || Ok(20), || Ok(()), |_| Ok(())).unwrap();
        assert!(tight.prewarm::<&str, _>(3, Fence(3), 0, || Ok(30)).unwrap());
        let mut tight_synced = false;
        let mut tight_destroyed = Vec::new();
        assert!(
            tight
                .evict_one_idle::<&str, _, _>(
                    Fence(2),
                    Some(Fence(3)),
                    || {
                        tight_synced = true;
                        Ok(())
                    },
                    |h| {
                        tight_destroyed.push(h);
                        Ok(())
                    },
                )
                .unwrap()
        );
        assert_eq!(tight_destroyed, vec![30]);
        assert!(
            tight_synced,
            "evicting a victim with busy_fence > completed must synchronize the model stream first"
        );
    }

    #[test]
    fn prewarm_upload_fence_guards_against_premature_eviction_before_upload_completes() {
        let mut cache = LazyGraphCache::<usize>::new(3);
        cache.resolve::<&str, _, _, _>(1, Fence(1), Fence(0), 0, || Ok(10), || Ok(()), |_| Ok(())).unwrap();
        cache.resolve::<&str, _, _, _>(2, Fence(2), Fence(0), 0, || Ok(20), || Ok(()), |_| Ok(())).unwrap();
        assert!(cache.prewarm::<&str, _>(3, Fence(3), 0, || Ok(30)).unwrap());
        cache.resolve::<&str, _, _, _>(1, Fence(4), Fence(2), 0, || Ok(999), || Ok(()), |_| Ok(())).unwrap();
        cache.resolve::<&str, _, _, _>(2, Fence(5), Fence(2), 0, || Ok(999), || Ok(()), |_| Ok(())).unwrap();
        let mut synced = false;
        let mut destroyed = Vec::new();
        cache
            .resolve::<&str, _, _, _>(
                4,
                Fence(6),
                Fence(2),
                0,
                || Ok(40),
                || {
                    synced = true;
                    Ok(())
                },
                |h| {
                    destroyed.push(h);
                    Ok(())
                },
            )
            .unwrap();
        assert!(
            synced,
            "evicting a prewarmed graph before upload_fence completes must sync stream"
        );
        assert_eq!(destroyed, vec![30]);
    }

    #[test]
    fn prewarm_never_displaces_in_flight_frame_or_triggers_sync_stream() {
        let mut cache = LazyGraphCache::<usize>::new(5);
        cache.resolve::<&str, _, _, _>(1, Fence(1), Fence(0), 0, || Ok(100), || Ok(()), |_| Ok(())).unwrap();
        cache.resolve::<&str, _, _, _>(2, Fence(2), Fence(0), 0, || Ok(200), || Ok(()), |_| Ok(())).unwrap();
        cache.resolve::<&str, _, _, _>(10, Fence(5), Fence(4), 0, || Ok(1000), || Ok(()), |_| Ok(())).unwrap();

        assert!(cache.prewarm::<&str, _>(20, Fence(6), 0, || Ok(2000)).unwrap());
        assert!(cache.prewarm::<&str, _>(21, Fence(6), 0, || Ok(2100)).unwrap());
        assert_eq!(cache.len(), 5);

        let mut synced = false;
        let mut destroyed = Vec::new();
        cache
            .resolve::<&str, _, _, _>(
                30,
                Fence(6),
                Fence(4),
                0,
                || Ok(3000),
                || {
                    synced = true;
                    Ok(())
                },
                |h| {
                    destroyed.push(h);
                    Ok(())
                },
            )
            .unwrap();
        assert!(
            !synced,
            "prewarms must never displace in-flight frame or trigger sync_stream"
        );
        assert_eq!(destroyed, vec![100]);
        assert!(cache.contains(10), "in-flight frame must remain resident and protected");
        assert!(cache.contains(20));
        assert!(cache.contains(21));

        cache
            .resolve::<&str, _, _, _>(
                31,
                Fence(8),
                Fence(6),
                0,
                || Ok(3100),
                || {
                    synced = true;
                    Ok(())
                },
                |h| {
                    destroyed.push(h);
                    Ok(())
                },
            )
            .unwrap();
        assert!(!synced);
        assert!(destroyed.contains(&2000) || destroyed.contains(&2100));
    }

    #[test]
    fn manifest_relative_spec_priority_protects_high_batch_and_ages_on_regime_shift() {
        // Scales uniformly across different manifest max_spec_batch ceilings.
        assert_eq!(spec_evict_priority(16, 16), 2);
        assert_eq!(spec_evict_priority(8, 16), 2);
        assert_eq!(spec_evict_priority(6, 16), 1);
        assert_eq!(spec_evict_priority(4, 16), 1);
        assert_eq!(spec_evict_priority(2, 16), 0);
        assert_eq!(spec_evict_priority(1, 16), 0);
        assert_eq!(spec_evict_priority(32, 64), 2);
        assert_eq!(spec_evict_priority(16, 64), 1);
        assert_eq!(spec_evict_priority(8, 64), 0);
        assert_eq!(spec_evict_priority(2, 4), 2);
        assert_eq!(spec_evict_priority(1, 4), 0);
        assert_eq!(spec_evict_priority(1, 1), 0);

        let mut cache = LazyGraphCache::<usize>::new(5);
        let mut destroyed = Vec::new();
        let resolve_one = |cache: &mut LazyGraphCache<usize>,
                           destroyed: &mut Vec<usize>,
                           idx: usize,
                           fence: u64,
                           batch: usize| {
            let prio = spec_evict_priority(batch, 16);
            cache
                .resolve::<&str, _, _, _>(
                    idx,
                    Fence(fence),
                    Fence(fence.saturating_sub(2)),
                    prio,
                    || Ok(idx * 100),
                    || Ok(()),
                    |h| {
                        destroyed.push(h);
                        Ok(())
                    },
                )
                .unwrap()
        };

        resolve_one(&mut cache, &mut destroyed, 10, 1, 16);
        resolve_one(&mut cache, &mut destroyed, 11, 2, 16);
        resolve_one(&mut cache, &mut destroyed, 10, 3, 16);
        resolve_one(&mut cache, &mut destroyed, 11, 4, 16);
        resolve_one(&mut cache, &mut destroyed, 1, 5, 1);
        resolve_one(&mut cache, &mut destroyed, 2, 6, 2);
        resolve_one(&mut cache, &mut destroyed, 3, 7, 1);

        resolve_one(&mut cache, &mut destroyed, 4, 8, 1);
        assert_eq!(destroyed, vec![100]);
        assert!(cache.contains(10));
        assert!(cache.contains(11));

        resolve_one(&mut cache, &mut destroyed, 5, 9, 2);
        assert_eq!(destroyed, vec![100, 200]);
        assert!(cache.contains(10));
        assert!(cache.contains(11));

        for step in 0..8u64 {
            resolve_one(&mut cache, &mut destroyed, 20 + step as usize, 10 + step, 1);
        }
        assert!(
            !cache.contains(10) || !cache.contains(11),
            "stale high-batch entries must age out on sustained low-batch regime shift"
        );
    }

    #[test]
    fn prewarmed_high_batch_spec_graph_not_evicted_ahead_of_low_batch_tail_miss() {
        let mut cache = LazyGraphCache::<usize>::new(4);
        let mut destroyed = Vec::new();
        cache
            .resolve::<&str, _, _, _>(
                2,
                Fence(1),
                Fence(0),
                spec_evict_priority(2, 16),
                || Ok(200),
                || Ok(()),
                |_| Ok(()),
            )
            .unwrap();
        assert!(
            cache
                .prewarm::<&str, _>(16, Fence(1), spec_evict_priority(16, 16), || Ok(1600))
                .unwrap()
        );
        for (idx, fence) in [(40, Fence(3)), (41, Fence(4))] {
            cache
                .resolve::<&str, _, _, _>(
                    idx,
                    fence,
                    Fence(fence.0 - 2),
                    spec_evict_priority(4, 16),
                    || Ok(idx * 100),
                    || Ok(()),
                    |_| Ok(()),
                )
                .unwrap();
        }
        cache
            .resolve::<&str, _, _, _>(
                99,
                Fence(5),
                Fence(3),
                spec_evict_priority(2, 16),
                || Ok(9900),
                || Ok(()),
                |h| {
                    destroyed.push(h);
                    Ok(())
                },
            )
            .unwrap();
        assert_eq!(destroyed, vec![200]);
        assert!(
            cache.contains(16),
            "prewarmed high-batch speculative graph must not be evicted ahead of a low-batch tail miss"
        );
    }

    #[test]
    fn idle_prefill_prewarm_order_prioritizes_packed_terminal_and_solo_buckets() {
        let make = |name: &str, kind: crate::execution::GraphKind, batch: usize, tokens: usize| {
            crate::execution::GraphDescriptor {
                name: name.to_string(),
                kind,
                sampling_mode: crate::execution::SamplingMode::General,
                confidence_width: 0,
                draft_tokens: 0,
                handle: 0,
                batch_capacity: batch,
                token_capacity: tokens,
                packed_token_capacity: if batch >= 2 { tokens } else { 0 },
                prefill_capacity: 0,
                estimated_duration_ns: 0,
                input_bindings: Vec::new(),
                tuned_bindings: Vec::new(),
                output_bindings: Vec::new(),
                grammar_delivery: false,
            }
        };
        let graphs = vec![
            make("spec_b4", crate::execution::GraphKind::Speculative, 4, 4),
            make("prefill_solo_8k", crate::execution::GraphKind::Prefill, 1, 8192),
            make("prefill_solo_2k", crate::execution::GraphKind::Prefill, 1, 2048),
            make("term_solo_128", crate::execution::GraphKind::TerminalPrefill, 1, 128),
            make("packed_prefill_16k", crate::execution::GraphKind::Prefill, 8, 16384),
            make("packed_term_8k", crate::execution::GraphKind::TerminalPrefill, 8, 8192),
            make("eager_prefill_16k", crate::execution::GraphKind::Prefill, 1, 16384),
        ];
        let tmpl = Some(LazyGraphTemplate {
            template: 1,
            flags: 0,
            node_count: 100,
            partition_cluster: None,
        });
        let lazy = vec![tmpl, tmpl, tmpl, tmpl, tmpl, tmpl, None];
        let order = select_idle_prefill_prewarm_order(&graphs, &lazy, 6);
        assert_eq!(order, vec![4, 3, 1, 5, 2]);
        assert_eq!(
            select_idle_prefill_prewarm_order(&graphs, &lazy, 4),
            vec![4, 3, 1]
        );
        assert_eq!(
            select_idle_prefill_prewarm_order(&graphs, &lazy, 3),
            vec![4, 3]
        );
    }

    #[test]
    fn prefill_eviction_immunity_protects_packed_graphs_against_solo_bursts() {
        assert_eq!(prefill_evict_priority(1), 0);
        assert_eq!(prefill_evict_priority(2), 1);
        assert_eq!(prefill_evict_priority(8), 1);

        let mut cache = LazyGraphCache::<usize>::new(4);
        let mut destroyed = Vec::new();

        assert!(
            cache
                .prewarm::<&str, _>(10, Fence(1), prefill_evict_priority(4), || Ok(1000))
                .unwrap()
        );
        assert!(
            cache
                .prewarm::<&str, _>(11, Fence(1), prefill_evict_priority(1), || Ok(1100))
                .unwrap()
        );
        for (idx, fence, handle) in [(12usize, 2u64, 1200usize), (13, 3, 1300)] {
            cache
                .resolve::<&str, _, _, _>(
                    idx,
                    Fence(fence),
                    Fence(1),
                    prefill_evict_priority(1),
                    || Ok(handle),
                    || Ok(()),
                    |h| {
                        destroyed.push(h);
                        Ok(())
                    },
                )
                .unwrap();
        }
        assert_eq!(cache.len(), 4);

        cache
            .resolve::<&str, _, _, _>(
                14,
                Fence(4),
                Fence(2),
                prefill_evict_priority(1),
                || Ok(1400),
                || Ok(()),
                |h| {
                    destroyed.push(h);
                    Ok(())
                },
            )
            .unwrap();
        assert_eq!(destroyed, vec![1100]);
        assert!(
            cache.contains(10),
            "prewarmed packed prefill graph must survive 1-shot solo burst"
        );

        for (idx, fence) in [(15usize, 5u64), (16, 6), (17, 7), (18, 8)] {
            cache
                .resolve::<&str, _, _, _>(
                    idx,
                    Fence(fence),
                    Fence(fence - 2),
                    prefill_evict_priority(1),
                    || Ok(idx * 100),
                    || Ok(()),
                    |h| {
                        destroyed.push(h);
                        Ok(())
                    },
                )
                .unwrap();
        }
        assert!(
            !cache.contains(10) && destroyed.contains(&1000),
            "unused packed graph must still age out cleanly after sustained solo regime shift"
        );
    }

    #[test]
    fn eviction_pops_victim_before_destroy_error_preventing_double_destroy() {
        for idle_path in [false, true] {
            let mut cache = LazyGraphCache::<usize>::new(3);
            for (idx, fence) in [(1, Fence(1)), (2, Fence(2)), (3, Fence(3))] {
                cache
                    .resolve::<&str, _, _, _>(
                        idx,
                        fence,
                        Fence(3),
                        0,
                        || Ok(idx * 10),
                        || Ok(()),
                        |_| Ok(()),
                    )
                    .unwrap();
            }
            let mut destroyed = Vec::new();
            let err = if idle_path {
                cache
                    .evict_one_idle(
                        Fence(3),
                        Some(Fence(4)),
                        || Ok(()),
                        |h| {
                            destroyed.push(h);
                            Err("destroy failed")
                        },
                    )
                    .unwrap_err()
            } else {
                cache
                    .resolve(
                        4,
                        Fence(4),
                        Fence(3),
                        0,
                        || Ok(40),
                        || Ok(()),
                        |h| {
                            destroyed.push(h);
                            Err("destroy failed")
                        },
                    )
                    .unwrap_err()
            };
            assert_eq!(err, "destroy failed");
            assert_eq!(destroyed, vec![10]);
            assert!(!cache.contains(1), "failed victim must already be removed from cache");
            let mut cleared = Vec::new();
            cache.clear(|h| cleared.push(h));
            assert!(
                !cleared.contains(&10),
                "clear() must never attempt to destroy handle 10 a second time"
            );
            assert_eq!(cleared.len(), 2);
        }
    }

    #[test]
    fn select_victim_pos_breaks_ties_by_graph_index_independent_of_slot_order() {
        let mut forward = LazyGraphCache::<usize>::new(4);
        let mut reversed = LazyGraphCache::<usize>::new(4);
        for idx in [10, 20, 30, 40] {
            forward.prewarm::<&str, _>(idx, Fence(1), 0, || Ok(idx)).unwrap();
        }
        for idx in [40, 30, 20, 10] {
            reversed.prewarm::<&str, _>(idx, Fence(1), 0, || Ok(idx)).unwrap();
        }
        let mut evicted_fwd = None;
        let mut evicted_rev = None;
        forward
            .evict_one_idle::<&str, _, _>(Fence(10), Some(Fence(10)), || Ok(()), |h| {
                evicted_fwd = Some(h);
                Ok(())
            })
            .unwrap();
        reversed
            .evict_one_idle::<&str, _, _>(Fence(10), Some(Fence(10)), || Ok(()), |h| {
                evicted_rev = Some(h);
                Ok(())
            })
            .unwrap();
        assert_eq!(evicted_fwd, Some(10));
        assert_eq!(evicted_rev, Some(10));
    }
}
