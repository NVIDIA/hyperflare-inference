/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Deferred CUDA graph instantiation & bounded LRU upload caches for prefill/vision
//! and cold/wide speculative graphs.
//!
//! At startup, `NativeResources::prepare_graphs` builds and validates every `CUgraph`
//! template (including node attributes, peer-copy detection, and dependency topology),
//! eagerly instantiating and uploading lifecycle (`init`, `restore`, `snapshot`, `resume`),
//! `decode`, `mixed`, the largest base `prefill` graph (plus tiny `<= 64`-token base prefill
//! graphs), and the hot speculative anchor set, while retaining deferred `prefill`/`vision`
//! and cold/intermediate `speculative` templates for on-demand instantiation inside
//! [`crate::execution::GraphExecutor`].
//!
//! Prefill/vision and speculative deferred graphs use **separate** bounded caches
//! (`lazy_graphs` and `lazy_spec_graphs`) so:
//! 1. Heavy prefill graphs (~8–24 MiB measured on SM120, scaling with node count up to
//!    ~7K-node row-sharded DS41 prefill graphs) and compact speculative graphs
//!    (~3.1–4.0 MiB measured across 71 speculative graphs) each reserve VRAM proportional
//!    to their own node count (`24 MiB/slot` cap vs `6 MiB/slot` cap).
//! 2. Prefill/vision launches never evict active speculative decode shapes, and speculative
//!    acceptance fluctuations never evict hot prefill graphs.
//! 3. Both caches enforce `max_slots >= 3` while `GraphExecutor` allows at most two frames
//!    in flight (`FRAMES == 2`), protecting the 2 most recently launched entries from eviction
//!    so the frequency-weighted victim always satisfies `victim.last_fence <= completed` and
//!    eviction order is 100% lockstep-deterministic across TP ranks.
//! 4. Evicted `CUgraphExec`s are destroyed synchronously before instantiation on the rank's
//!    execution thread so `cuGraphExecDestroy` never contends with `cuGraphInstantiateWithFlags`
//!    or `cuGraphUpload` on CUDA's `CUcontext` lock or same-template state during live decode.

use std::collections::{BTreeMap, HashSet};

use crate::cache::Fence;

/// Maximum concurrently uploaded lazy prefill/vision `CUgraphExec`s per rank (`16`).
pub const DEFAULT_LAZY_PREFILL_CACHE_SLOTS: usize = 16;
pub const MIN_LAZY_PREFILL_CACHE_SLOTS: usize = 3;
pub const MAX_LAZY_PREFILL_CACHE_SLOTS: usize = 64;

/// Per-slot VRAM safety cap (MiB) for lazy prefill/vision graphs.
/// Measured on SM120 / CUDA 13.2: 6.4K–7.0K-node row-sharded DS41 prefill graphs
/// consume 20–24 MiB each (~3.3–3.7 KiB/node) upon `cuGraphInstantiateWithFlags` + upload.
pub const DEFAULT_LAZY_PREFILL_SLOT_CAP_MIB: u64 = 24;

/// Base non-terminal `prefill` graphs at or below this token capacity (e.g. `prefill16`,
/// `prefill32`, `prefill64`) are pinned eager alongside the largest base prefill graph.
pub const EAGER_TINY_PREFILL_MAX_TOKENS: usize = 64;

/// Maximum concurrently uploaded lazy speculative `CUgraphExec`s per rank (`24` default, `10`
/// compact default when `<= 30` deferred speculative graphs).
pub const DEFAULT_LAZY_SPEC_CACHE_SLOTS: usize = 24;
pub const COMPACT_LAZY_SPEC_CACHE_SLOTS: usize = 10;
pub const COMPACT_LAZY_SPEC_GRAPH_THRESHOLD: usize = 30;

/// Per-slot VRAM safety cap (MiB) for lazy speculative graphs.
pub const DEFAULT_LAZY_SPEC_SLOT_CAP_MIB: u64 = 6;

/// Minimum speculative graph count before `HotOnly` starts deferring cold buckets.
/// Small or non-packed catalogs (`<= 16` graphs) stay fully eager with negligible VRAM cost.
pub const HOT_ONLY_MIN_SPEC_GRAPHS: usize = 16;

/// Policy controlling which `speculative` graphs are deferred into `lazy_spec_graphs`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum LazySpecPolicy {
    /// Keep every speculative graph eagerly instantiated and uploaded.
    Disabled,
    /// Keep hot speculative anchor buckets eager (full-draft + acceptance-regime buckets per batch
    /// plus `B=1 W=1`) and defer cold/intermediate buckets when the catalog exceeds 16 spec graphs.
    HotOnly,
    /// Keep all speculative graphs with `batch_capacity <= max_batch` eager; defer wider batches.
    MaxEagerBatch(usize),
    /// Defer every non-excluded speculative graph into the speculative LRU cache.
    All,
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
}

/// Minimal graph metadata needed to classify eager vs deferred instantiation at startup.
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

/// Bounded per-rank LRU slot count for cached lazy speculative `CUgraphExec`s, returning `0`
/// when no speculative graphs are deferred, `10` when `deferred_spec_count <= 30`, and `24`
/// otherwise.
pub(crate) fn lazy_spec_cache_slots_for(deferred_spec_count: usize) -> usize {
    if deferred_spec_count == 0 {
        0
    } else if deferred_spec_count <= COMPACT_LAZY_SPEC_GRAPH_THRESHOLD {
        COMPACT_LAZY_SPEC_CACHE_SLOTS
    } else {
        DEFAULT_LAZY_SPEC_CACHE_SLOTS
    }
}

/// Eviction protection tier for a speculative graph by `batch_capacity`:
/// - `B >= 8` -> tier `2` (high-batch active working set)
/// - `B >= 4` -> tier `1` (mid-batch working set)
/// - `B < 4`  -> tier `0` (low-batch / 1-shot tail-drain)
pub(crate) fn spec_evict_priority_for_batch(batch_capacity: usize) -> u8 {
    if batch_capacity >= 8 {
        2
    } else if batch_capacity >= 4 {
        1
    } else {
        0
    }
}

/// Heavy prefill/vision graph kinds eligible for deferred instantiation/upload.
/// Lifecycle (`init`, `restore`, `snapshot`, `resume`), `decode`, and `mixed` graphs always
/// remain eagerly instantiated; `speculative` deferral is governed by
/// [`select_deferred_graphs_with_variants`].
#[cfg_attr(not(feature = "runtime-core"), allow(dead_code))]
pub(crate) fn is_lazy_graph_kind(kind: &str) -> bool {
    matches!(
        kind,
        "prefill" | "terminal_prefill" | "scored_prefill" | "vision"
    )
}

/// Select which execution graphs to defer into the prefill/vision and speculative LRU caches.
///
/// - **`eager_terminal_prefill`:** pins the largest base non-terminal `prefill` graph eager
///   at startup (falling back to the largest `terminal_prefill` when a catalog has no `prefill`
///   graphs) together with tiny base `prefill` graphs up to `EAGER_TINY_PREFILL_MAX_TOKENS` (64).
/// - **`spec_policy`:** under `HotOnly` (default), catalogs with `> 16` speculative graphs
///   keep a compact hot anchor set eager (`B=1 W=1`, the full-draft max-packed bucket for every
///   batch capacity `B`, a ~62.5% acceptance-regime bucket for mid/high batches with `>= 5`
///   buckets, a ~37.5% bucket for near-max batches with `>= 8` buckets, and ~67%/75% buckets for
///   the widest batch) while deferring the remaining cold/intermediate buckets into the dedicated
///   speculative LRU cache.
#[cfg_attr(not(feature = "runtime-core"), allow(dead_code))]
pub(crate) fn select_deferred_graphs_with_variants<'a>(
    graphs: &[LazyGraphSpec<'a>],
    excluded: &HashSet<&str>,
    lazy_enabled: bool,
    eager_terminal_prefill: bool,
    spec_policy: LazySpecPolicy,
    preupload_prefill_variants: bool,
) -> DeferredSelection<'a> {
    let mut selection = DeferredSelection::default();
    if !lazy_enabled {
        return selection;
    }

    let pick_largest_base = |kind: &str| {
        graphs
            .iter()
            .filter(|g| g.kind == kind && g.batch_capacity == 1 && !excluded.contains(g.name))
            .max_by(|a, b| {
                a.token_capacity
                    .cmp(&b.token_capacity)
                    .then_with(|| {
                        crate::model::catalog::context_variant(a.name)
                            .is_none()
                            .cmp(&crate::model::catalog::context_variant(b.name).is_none())
                    })
                    .then_with(|| a.name.cmp(b.name))
            })
            .map(|g| g.name)
    };
    let pinned_prefill = if eager_terminal_prefill {
        pick_largest_base("prefill").or_else(|| pick_largest_base("terminal_prefill"))
    } else {
        None
    };
    // Pre-upload solo context-split prefill variant graphs (e.g. `prefill18432-split-ctx32768`)
    // eagerly at startup when `preupload_prefill_variants` is enabled, eliminating the cold
    // variant-switch upload stall on long-context prefill chunk transitions.
    let is_preuploaded_prefill_variant = |g: &LazyGraphSpec<'a>| {
        preupload_prefill_variants
            && eager_terminal_prefill
            && matches!(g.kind, "prefill" | "terminal_prefill")
            && g.batch_capacity == 1
            && crate::model::catalog::context_variant(g.name).is_some()
    };
    let is_pinned_tiny_prefill = |g: &LazyGraphSpec<'a>| {
        eager_terminal_prefill
            && g.kind == "prefill"
            && g.batch_capacity == 1
            && g.token_capacity <= EAGER_TINY_PREFILL_MAX_TOKENS
            && crate::model::catalog::context_variant(g.name).is_none()
    };

    for g in graphs {
        if excluded.contains(g.name) {
            continue;
        }
        if is_lazy_graph_kind(g.kind)
            && Some(g.name) != pinned_prefill
            && !is_pinned_tiny_prefill(g)
            && !is_preuploaded_prefill_variant(g)
        {
            selection.prefill.insert(g.name);
        }
    }

    let spec_graphs: Vec<LazyGraphSpec<'a>> = graphs
        .iter()
        .copied()
        .filter(|g| g.kind == "speculative" && !excluded.contains(g.name))
        .collect();

    match spec_policy {
        LazySpecPolicy::Disabled => {}
        LazySpecPolicy::All => {
            for g in spec_graphs {
                selection.speculative.insert(g.name);
            }
        }
        LazySpecPolicy::MaxEagerBatch(max_batch) => {
            for g in spec_graphs {
                if g.batch_capacity > max_batch {
                    selection.speculative.insert(g.name);
                }
            }
        }
        LazySpecPolicy::HotOnly => {
            if spec_graphs.len() <= HOT_ONLY_MIN_SPEC_GRAPHS {
                return selection;
            }
            let mut by_batch: BTreeMap<usize, Vec<LazyGraphSpec<'a>>> = BTreeMap::new();
            for g in &spec_graphs {
                by_batch.entry(g.batch_capacity).or_default().push(*g);
            }
            let max_batch = by_batch.keys().copied().max().unwrap_or(1);
            let mut hot: HashSet<&'a str> = HashSet::new();
            for (batch, group) in by_batch {
                // Keep B=1 W=1 eager for zero-cold-upload non-speculative/grammar C=1 fallback.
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
                let len = top_draft.len();
                if let Some(full) = top_draft.last() {
                    hot.insert(full.name);
                }
                if batch > 1 && batch.saturating_mul(3) >= max_batch && len >= 5 {
                    hot.insert(top_draft[(len * 5) / 8].name);
                }
                if batch > 1
                    && batch < max_batch
                    && batch.saturating_mul(4) >= max_batch.saturating_mul(3)
                    && len >= 8
                {
                    hot.insert(top_draft[(len * 3) / 8].name);
                }
                if batch > 1 && batch == max_batch {
                    if len >= 11 {
                        hot.insert(top_draft[(len * 2) / 3].name);
                        hot.insert(top_draft[(len * 3) / 4].name);
                    } else if len >= 9 {
                        hot.insert(top_draft[len - 2].name);
                    }
                }
            }
            for g in spec_graphs {
                if !hot.contains(g.name) {
                    selection.speculative.insert(g.name);
                }
            }
        }
    }

    selection
}

/// VRAM safety reservation (in bytes) held back during KV-cache sizing for deferred
/// prefill/vision executables (`DEFAULT_LAZY_PREFILL_SLOT_CAP_MIB = 24 MiB/slot`).
#[cfg_attr(not(feature = "runtime-core"), allow(dead_code))]
pub(crate) fn lazy_graph_reserve_bytes_with_cap(
    deferred_node_counts: &[usize],
    cache_slots: usize,
    slot_cap_mib: u64,
) -> u64 {
    if deferred_node_counts.is_empty() || cache_slots == 0 {
        return 0;
    }
    let active_slots = cache_slots.min(deferred_node_counts.len());
    let mut sorted = deferred_node_counts.to_vec();
    sorted.sort_unstable_by(|a, b| b.cmp(a));
    let top_nodes: u64 = sorted.iter().take(active_slots).map(|&n| n as u64).sum();
    let estimate = top_nodes
        .saturating_mul(3584)
        .saturating_add((active_slots as u64).saturating_mul(1 << 20))
        .saturating_add(12 << 20);
    let cap = (active_slots as u64)
        .saturating_mul(slot_cap_mib << 20)
        .min(384 << 20);
    estimate.min(cap)
}

/// VRAM safety reservation (in bytes) held back during KV-cache sizing for deferred
/// speculative executables (`DEFAULT_LAZY_SPEC_SLOT_CAP_MIB = 6 MiB/slot`).
#[cfg_attr(not(feature = "runtime-core"), allow(dead_code))]
pub(crate) fn lazy_spec_reserve_bytes_with_cap(
    deferred_spec_node_counts: &[usize],
    cache_slots: usize,
    slot_cap_mib: u64,
) -> u64 {
    if deferred_spec_node_counts.is_empty() || cache_slots == 0 {
        return 0;
    }
    let active_slots = cache_slots.min(deferred_spec_node_counts.len());
    let mut sorted = deferred_spec_node_counts.to_vec();
    sorted.sort_unstable_by(|a, b| b.cmp(a));
    let top_nodes: u64 = sorted.iter().take(active_slots).map(|&n| n as u64).sum();
    let estimate = top_nodes
        .saturating_mul(3584)
        .saturating_add((active_slots as u64).saturating_mul(1536 << 10))
        .saturating_add(8 << 20);
    let cap = (active_slots as u64)
        .saturating_mul(slot_cap_mib << 20)
        .min(256 << 20);
    estimate.min(cap)
}

/// Saturating hit-count ceiling for LFU-protected eviction so stale shapes still age out
/// promptly across workload shifts (e.g. C=16 -> C=1).
const MAX_HOT_HITS: u32 = 8;

/// Number of most-recently-used entries strictly protected from eviction to guarantee
/// 2-frame pipelining safety (`FRAMES == 2`, `max_slots >= 3`).
const PIPELINE_PROTECTED_RECENT: usize = 2;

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
/// Uses a 2-frame-safe, lockstep-deterministic aged-LFU/LRU policy (optionally enhanced with
/// smart high-batch working-set protection via `smart_evict`):
/// - The 2 most recently used entries (highest `last_fence`) are never evicted, guaranteeing
///   `victim.last_fence <= completed` under 2-frame pipelining without stream synchronization.
/// - Among remaining entries, the cache evicts the lowest `(effective_hits, [priority,] last_fence)`
///   entry so one-off cold/tail-drain scans (`B=1,2`) never evict hot prefill or active `B >= 8`
///   speculative working-set shapes.
/// - On each eviction, remaining entries decrement `hits` by 1 so previously hot shapes age out
///   cleanly (losing their priority bonus once `hits == 0`) when the serving regime changes.
pub(crate) struct LazyGraphCache<H = usize> {
    max_slots: usize,
    smart_evict: bool,
    entries: Vec<CacheEntry<H>>,
}

impl<H: Copy> LazyGraphCache<H> {
    pub(crate) fn new(max_slots: usize) -> Self {
        Self::with_smart_evict(max_slots, false)
    }

    pub(crate) fn with_smart_evict(max_slots: usize, smart_evict: bool) -> Self {
        let capacity = if max_slots == 0 {
            0
        } else {
            max_slots.max(MIN_LAZY_PREFILL_CACHE_SLOTS)
        };
        Self {
            max_slots: capacity,
            smart_evict,
            entries: Vec::with_capacity(capacity),
        }
    }

    #[cfg(test)]
    #[allow(dead_code)]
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

    /// True if `graph_index` is uncached and a free slot exists so prewarming will NEVER call
    /// synchronous `cuGraphExecDestroy` while a GPU graph is running.
    pub(crate) fn can_prewarm(&self, graph_index: usize) -> bool {
        self.has_free_slot() && !self.contains(graph_index)
    }

    /// True if the cache is full (`len >= max_slots`) and should proactively evict one
    /// LRU/aged-LFU victim while the GPU is completely idle (`outstanding == 0`) so the next
    /// in-flight `prewarm()` always has a free slot without blocking on `cuGraphExecDestroy`.
    pub(crate) fn needs_idle_evict(&self) -> bool {
        self.max_slots > 0 && self.entries.len() >= self.max_slots
    }

    /// Proactively evict one LRU/aged-LFU victim (`max_slots -> max_slots - 1`) while the GPU
    /// is idle (`outstanding == 0`), synchronizing `model` whenever `victim.busy_fence() > completed`
    /// (for example a freshly prewarmed `cuGraphUpload`) before destroying its handle synchronously.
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
        destroy(self.entries[victim_pos].handle)?;
        self.entries.swap_remove(victim_pos);
        self.age_entries();
        Ok(true)
    }

    /// Pre-instantiate and cache `graph_index` ahead of launch while another frame is in-flight.
    ///
    /// Only runs when a free slot already exists (`entries.len() < max_slots`), so `prewarm()`
    /// NEVER calls synchronous `cuGraphExecDestroy` while a GPU graph is executing.
    /// Inserts the prewarmed entry at `last_fence = Fence(0)` so it never displaces the 2
    /// in-flight frames from `PIPELINE_PROTECTED_RECENT`. Returns `Ok(true)` if instantiated,
    /// `Ok(false)` if already cached or skipped because no free slot exists.
    ///
    /// `upload_fence` is stored separately from `last_fence` and checked against `completed`
    /// only if this entry is chosen as the eviction victim before its upload completes.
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
            hits: 1,
            priority,
        });
        Ok(true)
    }

    /// Deterministically choose a victim slot outside the 2 most recently launched entries.
    fn select_victim_pos(&self, current_fence: Option<Fence>) -> usize {
        debug_assert!(self.entries.len() > PIPELINE_PROTECTED_RECENT);
        let mut newest = (usize::MAX, Fence(0));
        let mut second = (usize::MAX, Fence(0));
        for (pos, entry) in self.entries.iter().enumerate() {
            if newest.0 == usize::MAX || entry.last_fence >= newest.1 {
                second = newest;
                newest = (pos, entry.last_fence);
            } else if second.0 == usize::MAX || entry.last_fence >= second.1 {
                second = (pos, entry.last_fence);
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
        if self.smart_evict {
            self.entries
                .iter()
                .enumerate()
                .filter(|&(pos, _)| pos != newest.0 && pos != second.0)
                .min_by_key(|(_, entry)| {
                    // Warm high-batch entries (`hits > 0`, `priority > 0`) receive bounded
                    // effective-hit protection against 1-shot tail-drain (`B=1,2`) arrivals,
                    // while entries aged down to `hits == 0` lose both bonus and priority
                    // tie-breaking so they evict in pure LRU order on regime shifts.
                    let effective_priority = if entry.hits > 0 { entry.priority } else { 0 };
                    let bonus = u32::from(effective_priority).saturating_mul(2);
                    (
                        upload_in_pipeline(entry),
                        entry.hits.saturating_add(bonus),
                        effective_priority,
                        entry.last_fence,
                    )
                })
                .map(|(pos, _)| pos)
                .expect("full lazy graph cache (>=3 slots) must contain an evictable entry")
        } else {
            self.entries
                .iter()
                .enumerate()
                .filter(|&(pos, _)| pos != newest.0 && pos != second.0)
                .min_by_key(|(_, entry)| (upload_in_pipeline(entry), entry.hits, entry.last_fence))
                .map(|(pos, _)| pos)
                .expect("full lazy graph cache (>=3 slots) must contain an evictable entry")
        }
    }

    fn age_entries(&mut self) {
        for entry in &mut self.entries {
            entry.hits = entry.hits.saturating_sub(1);
        }
    }

    /// Resolve a lazy graph executable for `graph_index` at submission `fence`, destroying any
    /// evicted victim synchronously *before* instantiating the replacement.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn resolve<E, Inst, SyncFn, Destroy>(
        &mut self,
        graph_index: usize,
        fence: Fence,
        completed: Fence,
        instantiate: Inst,
        sync_stream: SyncFn,
        destroy: Destroy,
    ) -> std::result::Result<H, E>
    where
        Inst: FnOnce() -> std::result::Result<H, E>,
        SyncFn: FnOnce() -> std::result::Result<(), E>,
        Destroy: FnOnce(H) -> std::result::Result<(), E>,
    {
        self.resolve_with_priority(
            graph_index,
            fence,
            completed,
            0,
            instantiate,
            sync_stream,
            destroy,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn resolve_with_priority<E, Inst, SyncFn, Destroy>(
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
            self.max_slots >= MIN_LAZY_PREFILL_CACHE_SLOTS,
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
            destroy(self.entries[victim_pos].handle)?;
            self.entries.swap_remove(victim_pos);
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

    fn ds41_catalog_names_and_specs() -> Vec<(String, &'static str, usize, usize, usize, usize)> {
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
            assert!(!is_lazy_graph_kind(eager), "{eager} must not match prefill/vision filter");
        }
    }

    #[test]
    fn ds41_catalog_pins_prefill_and_defers_56_cold_spec_graphs() {
        let raw = ds41_catalog_names_and_specs();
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
        let sel = select_deferred_graphs_with_variants(
            &specs,
            &HashSet::new(),
            true,
            true,
            LazySpecPolicy::HotOnly,
            false,
        );
        assert!(!sel.prefill.contains("prefill18432"));
        assert!(sel.prefill.contains("prefill128"));
        assert_eq!(sel.prefill.len(), 19);
        assert!(sel.prefill.contains("terminal_prefill18432"));
        assert!(sel.prefill.contains("vision9216"));
        assert_eq!(sel.speculative.len(), 56);
        for must_be_eager in [
            "speculative1x1",
            "packed-speculative1x6-drafts5-tokens6",
            "packed-speculative2x6-drafts5-tokens12",
            "packed-speculative4x6-drafts5-tokens24",
            "packed-speculative6x6-drafts5-tokens22",
            "packed-speculative6x6-drafts5-tokens36",
            "packed-speculative8x6-drafts5-tokens26",
            "packed-speculative8x6-drafts5-tokens47",
            "packed-speculative12x6-drafts5-tokens25",
            "packed-speculative12x6-drafts5-tokens38",
            "packed-speculative12x6-drafts5-tokens72",
            "packed-speculative16x6-drafts5-tokens47",
            "packed-speculative16x6-drafts5-tokens55",
            "packed-speculative16x6-drafts5-tokens64",
            "packed-speculative16x6-drafts5-tokens96",
        ] {
            assert!(!sel.speculative.contains(must_be_eager), "{must_be_eager} must remain eager");
        }
    }

    #[test]
    fn eager_prefill_pin_prefers_base_prefill_and_tiny_up_to_64() {
        let specs = [
            LazyGraphSpec { name: "prefill16", kind: "prefill", batch_capacity: 1, token_capacity: 16, packed_token_capacity: 0, draft_tokens: 0 },
            LazyGraphSpec { name: "prefill32", kind: "prefill", batch_capacity: 1, token_capacity: 32, packed_token_capacity: 0, draft_tokens: 0 },
            LazyGraphSpec { name: "prefill64", kind: "prefill", batch_capacity: 1, token_capacity: 64, packed_token_capacity: 0, draft_tokens: 0 },
            LazyGraphSpec { name: "prefill128", kind: "prefill", batch_capacity: 1, token_capacity: 128, packed_token_capacity: 0, draft_tokens: 0 },
            LazyGraphSpec { name: "prefill18432", kind: "prefill", batch_capacity: 1, token_capacity: 18432, packed_token_capacity: 0, draft_tokens: 0 },
            LazyGraphSpec { name: "prefill18432-split-ctx32768", kind: "prefill", batch_capacity: 1, token_capacity: 18432, packed_token_capacity: 0, draft_tokens: 0 },
            LazyGraphSpec { name: "prefill_packed_b8_w64_p512", kind: "prefill", batch_capacity: 8, token_capacity: 64, packed_token_capacity: 512, draft_tokens: 0 },
            LazyGraphSpec { name: "terminal_prefill18432", kind: "terminal_prefill", batch_capacity: 1, token_capacity: 18432, packed_token_capacity: 0, draft_tokens: 0 },
        ];
        let sel = select_deferred_graphs_with_variants(
            &specs,
            &HashSet::new(),
            true,
            true,
            LazySpecPolicy::HotOnly,
            false,
        );
        for eager in ["prefill16", "prefill32", "prefill64", "prefill18432"] {
            assert!(!sel.prefill.contains(eager), "{eager} must stay pinned eager");
        }
        for deferred in ["prefill128", "prefill18432-split-ctx32768", "prefill_packed_b8_w64_p512", "terminal_prefill18432"] {
            assert!(sel.prefill.contains(deferred), "{deferred} must remain deferred");
        }
        let preuploaded = select_deferred_graphs_with_variants(
            &specs,
            &HashSet::new(),
            true,
            true,
            LazySpecPolicy::HotOnly,
            true,
        );
        assert!(!preuploaded.prefill.contains("prefill18432"));
        assert!(!preuploaded.prefill.contains("prefill18432-split-ctx32768"));
        assert!(preuploaded.prefill.contains("terminal_prefill18432"));
    }

    #[test]
    fn reserve_bytes_formulas_match_sm120_caps() {
        assert_eq!(
            lazy_graph_reserve_bytes_with_cap(&[], 4, DEFAULT_LAZY_PREFILL_SLOT_CAP_MIB),
            0
        );
        assert_eq!(
            lazy_graph_reserve_bytes_with_cap(
                &[3000, 3000],
                0,
                DEFAULT_LAZY_PREFILL_SLOT_CAP_MIB
            ),
            0
        );
        assert_eq!(lazy_spec_reserve_bytes_with_cap(&[], 8, 4), 0);
        // 16 slots * 24 MiB hits the 384 MiB global prefill ceiling.
        let huge16 = lazy_graph_reserve_bytes_with_cap(
            &[100_000; 20],
            DEFAULT_LAZY_PREFILL_CACHE_SLOTS,
            DEFAULT_LAZY_PREFILL_SLOT_CAP_MIB,
        );
        assert_eq!(huge16, 384 << 20);
        // < 16 active slots stays bound by per-slot cap (`slots * 24 MiB < 384 MiB`), both when
        // `cache_slots < 16` and when fewer than 16 deferred graphs exist.
        assert_eq!(
            lazy_graph_reserve_bytes_with_cap(&[100_000; 20], 10, DEFAULT_LAZY_PREFILL_SLOT_CAP_MIB),
            240 << 20
        );
        assert_eq!(
            lazy_graph_reserve_bytes_with_cap(
                &[100_000; 8],
                DEFAULT_LAZY_PREFILL_CACHE_SLOTS,
                DEFAULT_LAZY_PREFILL_SLOT_CAP_MIB,
            ),
            192 << 20
        );
        // Speculative per-slot cap (`10 * 6 MiB = 60 MiB < 256 MiB`) vs global ceiling (`256 MiB`).
        assert_eq!(
            lazy_spec_reserve_bytes_with_cap(&[100_000; 20], 10, DEFAULT_LAZY_SPEC_SLOT_CAP_MIB),
            60 << 20
        );
        assert_eq!(
            lazy_spec_reserve_bytes_with_cap(&[100_000; 60], 60, DEFAULT_LAZY_SPEC_SLOT_CAP_MIB),
            256 << 20
        );
        // Row-sharded DS41 TP3 prefill catalog (11 large 6.4K-7.0K-node graphs + smaller packed/vision)
        let ds41_tp3_nodes = [
            7048, 7006, 6930, 6924, 6890, 6844, 6696, 6536, 6364, 6354, 6354, 2475, 2459, 2026,
            1869, 748,
        ];
        let ds41_tp3_prefill = lazy_graph_reserve_bytes_with_cap(
            &ds41_tp3_nodes,
            DEFAULT_LAZY_PREFILL_CACHE_SLOTS,
            DEFAULT_LAZY_PREFILL_SLOT_CAP_MIB,
        );
        let expected_prefill = 83_523u64 * 3584 + (16 << 20) + (12 << 20);
        assert_eq!(ds41_tp3_prefill, expected_prefill);
        assert_eq!(ds41_tp3_prefill, 328_706_560);
        let spec24_ds41 = lazy_spec_reserve_bytes_with_cap(
            &[650; 63],
            DEFAULT_LAZY_SPEC_CACHE_SLOTS,
            DEFAULT_LAZY_SPEC_SLOT_CAP_MIB,
        );
        let expected_spec = (24 * 650u64) * 3584 + 24 * (1536 << 10) + (8 << 20);
        assert_eq!(spec24_ds41, expected_spec);
        assert_eq!(spec24_ds41, 102_047_744);
        assert_eq!(ds41_tp3_prefill + spec24_ds41, 430_754_304);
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
        assert!(cache.prewarm::<&str, _>(14, Fence(5), 0, || { created.push(14); Ok(140) }).unwrap());
        assert!(cache.contains(14));
        let before = created.len();
        let h = cache
            .resolve::<&str, _, _, _>(14, Fence(5), Fence(3), || Ok(999), || Ok(()), |_| Ok(()))
            .unwrap();
        assert_eq!(h, 140);
        assert_eq!(created.len(), before);
    }

    #[test]
    fn evict_one_idle_deprioritizes_fresh_upload_and_syncs_when_busy_fence_exceeds_completed() {
        // Case 1: With a completed older entry available, `evict_one_idle` must deprioritize
        // a freshly prewarmed entry whose `upload_fence` is still within the pipeline window.
        let mut cache = LazyGraphCache::<usize>::new(4);
        cache.resolve::<&str, _, _, _>(1, Fence(1), Fence(0), || Ok(10), || Ok(()), |_| Ok(())).unwrap();
        cache.resolve::<&str, _, _, _>(2, Fence(2), Fence(1), || Ok(20), || Ok(()), |_| Ok(())).unwrap();
        cache.resolve::<&str, _, _, _>(3, Fence(3), Fence(2), || Ok(30), || Ok(()), |_| Ok(())).unwrap();
        // Prewarm graph 4 while fence 3 is in flight (`upload_fence = Fence(4)`), filling the cache.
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
        assert_eq!(destroyed, vec![10], "older completed entry must be evicted before freshly prewarmed graph");
        assert!(!synced, "completed victim must not trigger unnecessary stream sync");
        assert!(cache.contains(4));

        // Case 2: In a 3-slot cache where the only evictable entry is a freshly prewarmed graph
        // with `upload_fence > completed`, `evict_one_idle` must synchronize before destroying it.
        let mut tight = LazyGraphCache::<usize>::new(3);
        tight.resolve::<&str, _, _, _>(1, Fence(1), Fence(0), || Ok(10), || Ok(()), |_| Ok(())).unwrap();
        tight.resolve::<&str, _, _, _>(2, Fence(2), Fence(1), || Ok(20), || Ok(()), |_| Ok(())).unwrap();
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
        cache.resolve::<&str, _, _, _>(1, Fence(1), Fence(0), || Ok(10), || Ok(()), |_| Ok(())).unwrap();
        cache.resolve::<&str, _, _, _>(2, Fence(2), Fence(0), || Ok(20), || Ok(()), |_| Ok(())).unwrap();
        // Prewarm graph 3 behind in-flight fence 2; upload is guaranteed complete after fence 3.
        assert!(cache.prewarm::<&str, _>(3, Fence(3), 0, || Ok(30)).unwrap());
        // Promote 1 & 2 to be the two newest entries while completed is still Fence(2).
        cache.resolve::<&str, _, _, _>(1, Fence(4), Fence(2), || Ok(999), || Ok(()), |_| Ok(())).unwrap();
        cache.resolve::<&str, _, _, _>(2, Fence(5), Fence(2), || Ok(999), || Ok(()), |_| Ok(())).unwrap();
        // Evicting graph 3 while completed == Fence(2) < upload_fence == Fence(3) must synchronize!
        let mut synced = false;
        let mut destroyed = Vec::new();
        cache
            .resolve::<&str, _, _, _>(
                4,
                Fence(6),
                Fence(2),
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
        assert!(synced, "evicting a prewarmed graph before upload_fence completes must sync stream");
        assert_eq!(destroyed, vec![30]);
    }

    #[test]
    fn prewarm_never_displaces_in_flight_frame_or_triggers_sync_stream() {
        // 5-slot cache with 2 completed entries (1, 2) and 1 in-flight frame A (graph 10 at Fence(5)).
        let mut cache = LazyGraphCache::<usize>::new(5);
        cache.resolve::<&str, _, _, _>(1, Fence(1), Fence(0), || Ok(100), || Ok(()), |_| Ok(())).unwrap();
        cache.resolve::<&str, _, _, _>(2, Fence(2), Fence(0), || Ok(200), || Ok(()), |_| Ok(())).unwrap();
        cache.resolve::<&str, _, _, _>(10, Fence(5), Fence(4), || Ok(1000), || Ok(()), |_| Ok(())).unwrap();

        // Two prewarms run while frame A (Fence(5)) is in flight, both with upload_fence = Fence(6).
        // They must store last_fence = Fence(0) so neither displaces A from PIPELINE_PROTECTED_RECENT.
        assert!(cache.prewarm::<&str, _>(20, Fence(6), 0, || Ok(2000)).unwrap());
        assert!(cache.prewarm::<&str, _>(21, Fence(6), 0, || Ok(2100)).unwrap());
        assert_eq!(cache.len(), 5);

        // Next cold miss D (graph 30) at Fence(6), completed = Fence(4): must evict completed graph 1,
        // keep in-flight A (graph 10) protected, and NEVER trigger sync_stream().
        let mut synced = false;
        let mut destroyed = Vec::new();
        cache
            .resolve::<&str, _, _, _>(
                30,
                Fence(6),
                Fence(4),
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
        assert!(!synced, "prewarms must never displace in-flight frame A or trigger sync_stream");
        assert_eq!(destroyed, vec![100]);
        assert!(cache.contains(10), "in-flight frame A must remain resident and protected");
        assert!(cache.contains(20));
        assert!(cache.contains(21));

        // Once 2 frames advance (Fence(8), completed = Fence(6)), unused prewarm 20's upload is
        // complete and it can be evicted cleanly without calling sync_stream().
        cache
            .resolve::<&str, _, _, _>(31, Fence(8), Fence(6), || Ok(3100), || { synced = true; Ok(()) }, |h| { destroyed.push(h); Ok(()) })
            .unwrap();
        assert!(!synced);
        assert!(destroyed.contains(&2000) || destroyed.contains(&2100));
    }

    #[test]
    fn smart_evict_protects_warm_high_batch_from_tail_drain_and_ages_on_regime_shift() {
        assert_eq!(spec_evict_priority_for_batch(16), 2);
        assert_eq!(spec_evict_priority_for_batch(8), 2);
        assert_eq!(spec_evict_priority_for_batch(6), 1);
        assert_eq!(spec_evict_priority_for_batch(4), 1);
        assert_eq!(spec_evict_priority_for_batch(2), 0);
        assert_eq!(spec_evict_priority_for_batch(1), 0);

        let mut cache = LazyGraphCache::<usize>::with_smart_evict(5, true);
        let mut destroyed = Vec::new();
        let resolve_one = |cache: &mut LazyGraphCache<usize>,
                           destroyed: &mut Vec<usize>,
                           idx: usize,
                           fence: u64,
                           batch: usize| {
            let prio = spec_evict_priority_for_batch(batch);
            cache
                .resolve_with_priority::<&str, _, _, _>(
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

        // Populate 2 warm B=16 working-set graphs (10, 11) + 3 tail-drain B=1/2 graphs (1, 2, 3).
        resolve_one(&mut cache, &mut destroyed, 10, 1, 16);
        resolve_one(&mut cache, &mut destroyed, 11, 2, 16);
        resolve_one(&mut cache, &mut destroyed, 10, 3, 16);
        resolve_one(&mut cache, &mut destroyed, 11, 4, 16);
        resolve_one(&mut cache, &mut destroyed, 1, 5, 1);
        resolve_one(&mut cache, &mut destroyed, 2, 6, 2);
        resolve_one(&mut cache, &mut destroyed, 3, 7, 1);

        // One-shot tail-drain arrival (graph 4, B=1) evicts low-batch graph 1, keeping 10 & 11.
        resolve_one(&mut cache, &mut destroyed, 4, 8, 1);
        assert_eq!(destroyed, vec![100]);
        assert!(cache.contains(10));
        assert!(cache.contains(11));

        // Another one-shot tail-drain arrival (graph 5, B=2) evicts low-batch graph 2, keeping 10 & 11.
        resolve_one(&mut cache, &mut destroyed, 5, 9, 2);
        assert_eq!(destroyed, vec![100, 200]);
        assert!(cache.contains(10));
        assert!(cache.contains(11));

        // Sustained regime shift to B=1/2 graphs ages 10 & 11 down to hits==0 so they evict cleanly.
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
        let mut cache = LazyGraphCache::<usize>::with_smart_evict(4, true);
        let mut destroyed = Vec::new();
        // One completed B=2 entry (priority 0, last_fence = Fence(1)).
        cache
            .resolve_with_priority::<&str, _, _, _>(
                2,
                Fence(1),
                Fence(0),
                spec_evict_priority_for_batch(2),
                || Ok(200),
                || Ok(()),
                |_| Ok(()),
            )
            .unwrap();
        // Prewarm a B=16 speculative graph (priority 2, last_fence = Fence(0), upload_fence = Fence(1)).
        assert!(
            cache
                .prewarm::<&str, _>(16, Fence(1), spec_evict_priority_for_batch(16), || Ok(1600))
                .unwrap()
        );
        // Two newer B=4 entries occupy the 2 pipeline-protected recency slots.
        for (idx, fence) in [(40, Fence(3)), (41, Fence(4))] {
            cache
                .resolve_with_priority::<&str, _, _, _>(
                    idx,
                    fence,
                    Fence(fence.0 - 2),
                    spec_evict_priority_for_batch(4),
                    || Ok(idx * 100),
                    || Ok(()),
                    |_| Ok(()),
                )
                .unwrap();
        }
        // At Fence(5), graph 16's upload_fence (1) is well outside the 2-frame pipeline window,
        // so only its threaded priority (2) prevents eviction ahead of graph 2 (priority 0, Fence(1)).
        cache
            .resolve_with_priority::<&str, _, _, _>(
                99,
                Fence(5),
                Fence(3),
                spec_evict_priority_for_batch(2),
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
            "prewarmed B=16 speculative graph (priority 2) must not be evicted ahead of a B=2 tail miss"
        );
    }
}
