/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Native data-parallel / expert-parallel (DP-EP) catalog, prefix-affinity router,
//! lockstep wave election, and cross-rank coordinator.

use std::{
    cell::RefCell,
    collections::HashMap,
    hash::{BuildHasherDefault, Hasher},
    sync::{
        Arc, Condvar, Mutex, MutexGuard,
        atomic::{AtomicBool, AtomicU8, AtomicU64, AtomicUsize, Ordering},
    },
    time::{Duration, Instant},
};

use twox_hash::XxHash3_64;

use crate::{
    Error, Result,
    execution::{CollectiveClass, ExecutionManifest, GraphKind, LaneMask, SamplingMode},
    model::ParallelismContract,
};

#[inline]
fn dp_ep_mix64(mut x: u64) -> u64 {
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

/// Zero-`unsafe` SplitMix64 hasher for internal integer slot maps (`PrefixDirectory::wide_ranks`).
#[derive(Default)]
struct FastDpEpHasher(u64);

impl Hasher for FastDpEpHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }

    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.write_u64(u64::from(b));
        }
    }

    #[inline]
    fn write_u32(&mut self, i: u32) {
        self.write_u64(u64::from(i));
    }

    #[inline]
    fn write_usize(&mut self, i: usize) {
        self.write_u64(i as u64);
    }

    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.0 = dp_ep_mix64(self.0 ^ i.wrapping_add(0x9e37_79b9_7f4a_7c15));
    }
}

/// Target capacity retained in thread-local `ROUTER_FINGERPRINTS_SCRATCH` after an
/// oversized prompt (> 524,288 tokens) triggers a shrink.
const ROUTER_FINGERPRINTS_SCRATCH_RETAIN_CAP: usize = 4_096;
/// Upper capacity bound above which `ROUTER_FINGERPRINTS_SCRATCH` shrinks back down.
const ROUTER_FINGERPRINTS_SCRATCH_MAX_CAP: usize = 8_192;

thread_local! {
    static ROUTER_FINGERPRINTS_SCRATCH: RefCell<Vec<(usize, u64)>> =
        const { RefCell::new(Vec::new()) };
}

/// Token stride between prefix-directory fingerprints.
const ROUTER_PREFIX_BLOCK_TOKENS: usize = crate::cache::HASH_BLOCK_TOKENS;
/// Baseline maximum number of `(prefix_len, fingerprint)` entries retained in [`DpRouter`]'s
/// advisory prefix directory (2-tier scan-resistant SLRU, 75% protected / 25% probationary,
/// `<= C512` fleets). Larger fleets scale linearly via [`default_router_directory_entries`] up to
/// `ROUTER_MAX_DIRECTORY_ENTRIES_SCALED` so C1024+ workloads do not thrash under cold churn.
const ROUTER_MAX_DIRECTORY_ENTRIES: usize = 524_288;
const ROUTER_MAX_DIRECTORY_ENTRIES_SCALED: usize = 2_097_152;
const ROUTER_DIRECTORY_ENTRIES_PER_FLEET_SLOT: usize = 1_024;
/// Baseline maximum load skew (`preferred_load - min_load`) at low occupancy or Narrow mode.
const ROUTER_MAX_SKEW: usize = 2;
/// Upper bound on load-proportional affinity skew at high Wide concurrency so normal
/// turn-completion jitter does not evict deep KV prefixes onto cold ranks.
const ROUTER_HIGH_LOAD_MAX_SKEW: usize = 16;
/// Minimum unique cached prefix token gain (above the deepest prefix held by a peer that
/// avoids crossing a decode bucket cliff or active-slot ceiling) required to allow bounded
/// over-subscription queue slack on a saturated warm owner rank.
const ROUTER_DEEP_PREFIX_MIN_GAIN_TOKENS: usize = 512;
/// Scaling factor (`tokens * bucket_slots`) governing the unique cached token gain needed
/// to cross a decode batch bucket cliff (`fleet_bucket -> next_bucket`).
const ROUTER_CLIFF_BYPASS_TOKEN_SCALE: usize = 131_072;
/// Maximum per-rank over-subscription queue slack permitted on a warm owner rank when
/// preserving a deep unique prefix at active-slot saturation (`max_active_per_rank`).
const ROUTER_DEEP_PREFIX_MAX_QUEUE_SLACK: usize = 8;
/// Minimum fleet-wide per-rank occupancy (`min_load`) before deep-prefix skew relaxation
/// engages.
const ROUTER_DEEP_PREFIX_MIN_BASE_LOAD: usize = 4;
/// Upper bound on additional load skew permitted beyond `affinity_max_skew` to keep a deep
/// warm session on its KV owner during transient prime-pass or churn jitter.
const ROUTER_DEEP_PREFIX_MAX_EXTRA_SKEW: usize = 16;
/// Unique cached token savings required per lane of excess skew beyond `max_affinity_load`.
const ROUTER_DEEP_PREFIX_SKEW_GAIN_PER_LANE: usize = 512;
/// Granularity (in uncached prompt tokens) used to balance fresh cold-arrival prefill
/// backlogs across DP-EP ranks.
const ROUTER_COLD_PREFILL_CHUNK_TOKENS: u64 = 2_048;
/// Maximum within-bucket active-slot slack permitted when steering a heavy fresh cold
/// arrival away from a rank already carrying deep in-flight uncached prefill work.
const ROUTER_COLD_PREFILL_MAX_LOAD_SLACK: usize = 4;
/// Quantization step (in physical occupied KV tokens) for dual-dimension load balancing
/// (`active_seqs` + physical `occupied_kv_tokens`) under moderate KV pressure (`<35%` free).
const ROUTER_KV_LEN_QUANTUM_TOKENS: u64 = 16_384;
/// Maximum within-bucket active-slot slack permitted when steering fresh cold arrivals
/// away from a rank under high/critical KV-pool pressure (`<20%` free) toward a healthier rank.
const ROUTER_KV_PRESSURE_MAX_LOAD_SLACK: usize = 4;
/// Maximum consecutive waves a ready prefill may be deferred behind decode.
const MAX_PREFILL_WAIT_WAVES: usize = 3;
/// Maximum consecutive waves ready decode may be deferred behind prefill.
const MAX_DECODE_WAIT_WAVES: usize = 2;

/// Per-graph collective metadata derived solely from [`ExecutionManifest`] and
/// [`ParallelismContract`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct DpEpGraphInfo {
    pub index: usize,
    pub kind: GraphKind,
    pub collective_class: CollectiveClass,
    pub batch_capacity: usize,
    pub token_capacity: usize,
    pub packed_token_capacity: usize,
    pub prefill_capacity: usize,
    pub confidence_width: usize,
    pub draft_tokens: usize,
    pub effective_tokens: usize,
    pub single_strip: bool,
    pub packed_prefill: bool,
    pub is_narrow: bool,
}

/// Manifest-derived DP-EP graph catalog shared by every rank thread.
#[derive(Clone, Debug)]
pub(crate) struct DpEpCatalog {
    pub world_size: usize,
    pub ep_hetero_recv_tokens: usize,
    pub dp_ep_narrow_max_fleet_concurrency: usize,
    pub graphs: Vec<DpEpGraphInfo>,
    #[cfg_attr(not(test), allow(dead_code))]
    pub wide_indices: Vec<usize>,
    pub narrow_indices: Vec<usize>,
    pub zero_live_full_main: Option<usize>,
    pub zero_live_encoder: Option<usize>,
    /// True when the wide catalog contains at least one packed `Prefill` graph with no
    /// matching wide packed `TerminalPrefill` twin of the same `(B, W, P)` geometry.
    pub has_standalone_packed_prefill: bool,
    /// Pre-sorted wide single-lane `Prefill` graph indices ascending by `(token_capacity, index)`.
    pub single_prefill_indices: Vec<usize>,
    /// Pre-sorted wide single-lane `FullMainOnly` prefill graph indices (`TerminalPrefill` plus
    /// standalone unpaired `FullMainOnly` `Prefill` buckets) ascending by `(token_capacity, index)`.
    pub single_full_main_prefill_indices: Vec<usize>,
    /// Pre-sorted wide single-lane `TerminalPrefill` graph indices ascending by `(token_capacity, index)`.
    #[cfg_attr(not(test), allow(dead_code))]
    pub single_terminal_prefill_indices: Vec<usize>,
    /// Wide packed `Prefill` graph indices (`batch_capacity >= 2`).
    pub packed_prefill_indices: Vec<usize>,
    /// Wide packed `TerminalPrefill` graph indices (`batch_capacity >= 2`).
    pub packed_terminal_prefill_indices: Vec<usize>,
    /// Wide `Decode` graph indices.
    pub decode_indices: Vec<usize>,
    /// Wide `Speculative` graph indices.
    pub speculative_indices: Vec<usize>,
    /// Wide width-one `Speculative` graph indices sorted ascending by `(batch_capacity, index)`.
    pub width_one_speculative_indices: Vec<usize>,
    /// True when the narrow catalog contains at least one packed `Prefill` graph with no
    /// matching narrow packed `TerminalPrefill` twin of the same `(B, W, P)` geometry.
    pub narrow_has_standalone_packed_prefill: bool,
    /// Pre-sorted narrow single-lane `Prefill` graph indices ascending by `(token_capacity, index)`.
    pub narrow_single_prefill_indices: Vec<usize>,
    /// Pre-sorted narrow single-lane `FullMainOnly` prefill graph indices (`TerminalPrefill` plus
    /// standalone unpaired `FullMainOnly` `Prefill` buckets) ascending by `(token_capacity, index)`.
    pub narrow_single_full_main_prefill_indices: Vec<usize>,
    /// Narrow packed `Prefill` graph indices (`batch_capacity >= 2`).
    pub narrow_packed_prefill_indices: Vec<usize>,
    /// Narrow packed `TerminalPrefill` graph indices (`batch_capacity >= 2`).
    pub narrow_packed_terminal_prefill_indices: Vec<usize>,
}

impl DpEpCatalog {
    pub fn from_manifest(
        manifest: &ExecutionManifest,
        parallelism: ParallelismContract,
    ) -> Result<Self> {
        let ParallelismContract::DpEp {
            world_size,
            ep_hetero_recv_tokens,
            ep_max_local_tokens,
            dp_ep_narrow_max_fleet_concurrency,
        } = parallelism
        else {
            return Err("DP-EP catalog requires a DP-EP parallelism contract".into());
        };
        parallelism.validate()?;
        let mut graphs = Vec::with_capacity(manifest.graphs.len());
        let mut wide_indices = Vec::new();
        let mut narrow_indices = Vec::new();
        for (index, graph) in manifest.graphs.iter().enumerate() {
            // Compile-time guard: DP-EP wave election assumes general sampling graphs.
            // Any future non-General variant must be explicitly handled or rejected here.
            match graph.sampling_mode {
                SamplingMode::General => {}
            }
            let collective_class = manifest.collective_class(graph);
            let packed_prefill =
                matches!(graph.kind, GraphKind::Prefill | GraphKind::TerminalPrefill)
                    && graph.batch_capacity >= 2
                    && graph.packed_token_capacity > 0;
            let effective_tokens = graph.packed_tokens();
            // Derive single-strip eligibility solely from prepared metadata; fail closed
            // when strip capacity is undeclared (`ep_max_local_tokens == 0`).
            let single_strip = ep_max_local_tokens > 0 && effective_tokens <= ep_max_local_tokens;
            let is_narrow = graph.is_narrow();
            if is_narrow {
                narrow_indices.push(index);
            } else {
                wide_indices.push(index);
            }
            graphs.push(DpEpGraphInfo {
                index,
                kind: graph.kind,
                collective_class,
                batch_capacity: graph.batch_capacity,
                token_capacity: graph.token_capacity,
                packed_token_capacity: graph.packed_token_capacity,
                prefill_capacity: graph.prefill_capacity,
                confidence_width: graph.confidence_width,
                draft_tokens: graph.draft_tokens,
                effective_tokens,
                single_strip,
                packed_prefill,
                is_narrow,
            });
        }
        if dp_ep_narrow_max_fleet_concurrency > 0 && narrow_indices.is_empty() {
            return Err("dual-catalog DP-EP deployment declares dp_ep_narrow_max_fleet_concurrency > 0 but has no narrow-* graphs".into());
        }
        if dp_ep_narrow_max_fleet_concurrency == 0 && !narrow_indices.is_empty() {
            return Err("pure DP-EP deployment contains narrow-* graphs without dp_ep_narrow_max_fleet_concurrency > 0".into());
        }
        let zero_live_full_main = graphs
            .iter()
            .filter(|g| {
                !g.is_narrow
                    && g.kind != GraphKind::ScoredPrefill
                    && g.collective_class == CollectiveClass::FullMainOnly
                    && g.single_strip
            })
            .min_by_key(|g| (g.effective_tokens, g.batch_capacity, g.index))
            .map(|g| g.index);
        let zero_live_encoder = graphs
            .iter()
            .filter(|g| {
                !g.is_narrow
                    && g.kind != GraphKind::ScoredPrefill
                    && g.collective_class == CollectiveClass::EncoderOnly
                    && g.single_strip
            })
            .min_by_key(|g| (g.effective_tokens, g.batch_capacity, g.index))
            .map(|g| g.index);

        let mut single_prefill_indices = Vec::new();
        let mut single_full_main_prefill_indices = Vec::new();
        let mut single_terminal_prefill_indices = Vec::new();
        let mut packed_prefill_indices = Vec::new();
        let mut packed_terminal_prefill_indices = Vec::new();
        let mut decode_indices = Vec::new();
        let mut speculative_indices = Vec::new();
        let mut width_one_speculative_indices = Vec::new();
        let mut narrow_single_prefill_indices = Vec::new();
        let mut narrow_single_full_main_prefill_indices = Vec::new();
        let mut narrow_packed_prefill_indices = Vec::new();
        let mut narrow_packed_terminal_prefill_indices = Vec::new();
        for g in &graphs {
            if g.is_narrow {
                match g.kind {
                    GraphKind::Prefill if g.packed_prefill => {
                        narrow_packed_prefill_indices.push(g.index);
                    }
                    GraphKind::Prefill if g.batch_capacity == 1 => {
                        narrow_single_prefill_indices.push(g.index);
                        if g.collective_class == CollectiveClass::FullMainOnly {
                            narrow_single_full_main_prefill_indices.push(g.index);
                        }
                    }
                    GraphKind::TerminalPrefill if g.packed_prefill => {
                        narrow_packed_terminal_prefill_indices.push(g.index);
                    }
                    GraphKind::TerminalPrefill if g.batch_capacity == 1 => {
                        narrow_single_full_main_prefill_indices.push(g.index);
                    }
                    _ => {}
                }
                continue;
            }
            match g.kind {
                GraphKind::Prefill if g.packed_prefill => packed_prefill_indices.push(g.index),
                GraphKind::Prefill if g.batch_capacity == 1 => {
                    single_prefill_indices.push(g.index);
                    if g.collective_class == CollectiveClass::FullMainOnly {
                        single_full_main_prefill_indices.push(g.index);
                    }
                }
                GraphKind::TerminalPrefill if g.packed_prefill => {
                    packed_terminal_prefill_indices.push(g.index);
                }
                GraphKind::TerminalPrefill if g.batch_capacity == 1 => {
                    single_terminal_prefill_indices.push(g.index);
                    if g.collective_class == CollectiveClass::FullMainOnly {
                        single_full_main_prefill_indices.push(g.index);
                    }
                }
                GraphKind::Decode => decode_indices.push(g.index),
                GraphKind::Speculative => {
                    speculative_indices.push(g.index);
                    if g.token_capacity == 1 {
                        width_one_speculative_indices.push(g.index);
                    }
                }
                _ => {}
            }
        }
        single_prefill_indices.sort_by_key(|&idx| (graphs[idx].token_capacity, idx));
        single_full_main_prefill_indices.sort_by_key(|&idx| (graphs[idx].token_capacity, idx));
        single_terminal_prefill_indices.sort_by_key(|&idx| (graphs[idx].token_capacity, idx));
        width_one_speculative_indices.sort_by_key(|&idx| (graphs[idx].batch_capacity, idx));
        narrow_single_prefill_indices.sort_by_key(|&idx| (graphs[idx].token_capacity, idx));
        narrow_single_full_main_prefill_indices
            .sort_by_key(|&idx| (graphs[idx].token_capacity, idx));

        let has_standalone_packed = |prefill: &[usize], terminal: &[usize]| -> bool {
            prefill.iter().any(|&idx| {
                let g = &graphs[idx];
                !terminal.iter().any(|&twin_idx| {
                    let twin = &graphs[twin_idx];
                    twin.batch_capacity == g.batch_capacity
                        && twin.token_capacity == g.token_capacity
                        && twin.packed_token_capacity == g.packed_token_capacity
                })
            })
        };
        let has_standalone_packed_prefill =
            has_standalone_packed(&packed_prefill_indices, &packed_terminal_prefill_indices);
        let narrow_has_standalone_packed_prefill = has_standalone_packed(
            &narrow_packed_prefill_indices,
            &narrow_packed_terminal_prefill_indices,
        );

        Ok(Self {
            world_size,
            ep_hetero_recv_tokens,
            dp_ep_narrow_max_fleet_concurrency,
            graphs,
            wide_indices,
            narrow_indices,
            zero_live_full_main,
            zero_live_encoder,
            has_standalone_packed_prefill,
            single_prefill_indices,
            single_full_main_prefill_indices,
            single_terminal_prefill_indices,
            packed_prefill_indices,
            packed_terminal_prefill_indices,
            decode_indices,
            speculative_indices,
            width_one_speculative_indices,
            narrow_has_standalone_packed_prefill,
            narrow_single_prefill_indices,
            narrow_single_full_main_prefill_indices,
            narrow_packed_prefill_indices,
            narrow_packed_terminal_prefill_indices,
        })
    }

    pub fn is_dual_catalog(&self) -> bool {
        self.dp_ep_narrow_max_fleet_concurrency > 0
    }

    pub fn graph(&self, index: usize) -> &DpEpGraphInfo {
        &self.graphs[index]
    }

    pub fn packed_prefill_indices_for(&self, kind: GraphKind) -> &[usize] {
        match kind {
            GraphKind::Prefill => &self.packed_prefill_indices,
            GraphKind::TerminalPrefill => &self.packed_terminal_prefill_indices,
            _ => &[],
        }
    }

    pub fn packed_prefill_indices_for_family(&self, kind: GraphKind, narrow: bool) -> &[usize] {
        if narrow {
            match kind {
                GraphKind::Prefill => &self.narrow_packed_prefill_indices,
                GraphKind::TerminalPrefill => &self.narrow_packed_terminal_prefill_indices,
                _ => &[],
            }
        } else {
            self.packed_prefill_indices_for(kind)
        }
    }

    pub fn has_standalone_packed_prefill_for_family(&self, narrow: bool) -> bool {
        if narrow {
            self.narrow_has_standalone_packed_prefill
        } else {
            self.has_standalone_packed_prefill
        }
    }

    pub fn single_prefill_indices_for_family(&self, narrow: bool) -> &[usize] {
        if narrow {
            &self.narrow_single_prefill_indices
        } else {
            &self.single_prefill_indices
        }
    }

    pub fn single_full_main_prefill_indices_for_family(&self, narrow: bool) -> &[usize] {
        if narrow {
            &self.narrow_single_full_main_prefill_indices
        } else {
            &self.single_full_main_prefill_indices
        }
    }

    pub fn zero_live_for_class(&self, class: CollectiveClass) -> Option<usize> {
        match class {
            CollectiveClass::FullMainOnly => self.zero_live_full_main,
            CollectiveClass::EncoderOnly => self.zero_live_encoder,
            _ => None,
        }
    }

    pub fn smallest_width_one_for(&self, lanes: usize) -> Option<usize> {
        if lanes == 0 {
            return None;
        }
        self.width_one_speculative_indices
            .iter()
            .copied()
            .find(|&idx| self.graphs[idx].batch_capacity >= lanes)
            .or_else(|| self.width_one_speculative_indices.last().copied())
    }

    #[allow(dead_code)]
    pub fn narrow_resume_for(&self, lanes: usize) -> Option<usize> {
        if lanes == 0 || !self.is_dual_catalog() {
            return None;
        }
        self.narrow_indices
            .iter()
            .map(|&idx| &self.graphs[idx])
            .filter(|g| g.kind == GraphKind::Resume && g.batch_capacity >= lanes)
            .min_by_key(|g| (g.batch_capacity, g.index))
            .map(|g| g.index)
    }

    #[allow(dead_code)]
    pub fn narrow_speculative_width_one_for(&self, lanes: usize) -> Option<usize> {
        if lanes == 0 || !self.is_dual_catalog() {
            return None;
        }
        self.narrow_indices
            .iter()
            .map(|&idx| &self.graphs[idx])
            .filter(|g| {
                g.kind == GraphKind::Speculative
                    && g.token_capacity == 1
                    && g.batch_capacity >= lanes
            })
            .min_by_key(|g| (g.batch_capacity, g.index))
            .map(|g| g.index)
    }

    /// Sorted unique wide decode / speculative batch capacities enumerated from the manifest.
    #[cfg_attr(not(feature = "server"), allow(dead_code))]
    pub fn wide_decode_batch_capacities(&self) -> Vec<usize> {
        let mut caps: Vec<usize> = self
            .decode_indices
            .iter()
            .chain(&self.speculative_indices)
            .map(|&idx| self.graphs[idx].batch_capacity)
            .filter(|&cap| cap > 0)
            .collect();
        caps.sort_unstable();
        caps.dedup();
        caps
    }
}

/// Borrowed rank membership view returned by [`PrefixDirectory::get_ranks`]: inline `u64`
/// bitmask for `world_size <= 64`, or slice into the overflow bitset for `world_size > 64`.
#[derive(Clone, Copy, Debug)]
enum RankMaskRef<'a> {
    Inline(u64),
    Wide(&'a [u64]),
}

impl<'a> RankMaskRef<'a> {
    #[inline]
    fn contains(self, rank: usize) -> bool {
        match self {
            Self::Inline(bits) => rank < 64 && (bits & (1u64 << rank)) != 0,
            Self::Wide(words) => words
                .get(rank / 64)
                .is_some_and(|&w| (w & (1u64 << (rank % 64))) != 0),
        }
    }

    #[inline]
    fn len(self) -> usize {
        match self {
            Self::Inline(bits) => bits.count_ones() as usize,
            Self::Wide(words) => words.iter().map(|w| w.count_ones() as usize).sum(),
        }
    }
}

#[inline]
fn inline_all_ranks_mask(world_size: usize) -> u64 {
    debug_assert!(world_size <= 64);
    if world_size == 64 {
        u64::MAX
    } else {
        (1u64 << world_size) - 1
    }
}

/// Computes chained `XxHash3_64` fingerprints at every [`ROUTER_PREFIX_BLOCK_TOKENS`] boundary
/// plus the exact prompt length into `out`, returning `full_prompt_hash`.
///
/// Uses [`XxHash3_64::oneshot_with_seed`] over a stack-allocated `[u8; 8 + 64 * 4]` frame
/// rather than `XxHash3_64::with_seed` (which allocates a boxed `RawHasherCore` per block),
/// producing bit-identical digests with zero per-block heap allocations.
fn prefix_fingerprints_into(tokens: &[u32], out: &mut Vec<(usize, u64)>) -> u64 {
    let full_blocks = tokens.len() / ROUTER_PREFIX_BLOCK_TOKENS;
    let rem = tokens.len() % ROUTER_PREFIX_BLOCK_TOKENS;
    let needed = full_blocks + usize::from(rem > 0);
    out.clear();
    if out.capacity() < needed {
        out.reserve(needed);
    }
    if tokens.is_empty() {
        return XxHash3_64::oneshot_with_seed(0, &0u64.to_le_bytes());
    }
    const FRAME_LEN: usize = 8 + ROUTER_PREFIX_BLOCK_TOKENS * 4;
    let mut frame = [0u8; FRAME_LEN];
    let mut prev = 0u64;
    for (idx, chunk) in tokens.chunks_exact(ROUTER_PREFIX_BLOCK_TOKENS).enumerate() {
        let len = (idx + 1) * ROUTER_PREFIX_BLOCK_TOKENS;
        frame[..8].copy_from_slice(&(len as u64).to_le_bytes());
        for (dst, &tok) in frame[8..].chunks_exact_mut(4).zip(chunk) {
            dst.copy_from_slice(&tok.to_le_bytes());
        }
        prev = XxHash3_64::oneshot_with_seed(prev, &frame);
        out.push((len, prev));
    }
    if rem > 0 {
        let tail = &tokens[full_blocks * ROUTER_PREFIX_BLOCK_TOKENS..];
        frame[..8].copy_from_slice(&(tokens.len() as u64).to_le_bytes());
        let byte_len = rem * 4;
        for (dst, &tok) in frame[8..8 + byte_len].chunks_exact_mut(4).zip(tail) {
            dst.copy_from_slice(&tok.to_le_bytes());
        }
        let full_hash = XxHash3_64::oneshot_with_seed(prev, &frame[..8 + byte_len]);
        out.push((tokens.len(), full_hash));
        full_hash
    } else {
        prev
    }
}

/// Runs `f(fingerprints, full_hash)` backed by a reusable thread-local scratch buffer
/// (falling back to a local `Vec` on re-entrant borrows).
#[inline]
fn with_prefix_fingerprints<R>(
    tokens: &[u32],
    f: impl FnOnce(&[(usize, u64)], u64) -> R,
) -> R {
    ROUTER_FINGERPRINTS_SCRATCH.with(|cell| {
        if let Ok(mut guard) = cell.try_borrow_mut() {
            let full_hash = prefix_fingerprints_into(tokens, &mut guard);
            let res = f(&guard, full_hash);
            guard.clear();
            if guard.capacity() > ROUTER_FINGERPRINTS_SCRATCH_MAX_CAP {
                guard.shrink_to(ROUTER_FINGERPRINTS_SCRATCH_RETAIN_CAP);
            }
            res
        } else {
            let mut local = Vec::new();
            let full_hash = prefix_fingerprints_into(tokens, &mut local);
            f(&local, full_hash)
        }
    })
}

const DIR_NONE: u32 = u32::MAX;
const DIR_TIER_PROBATIONARY: u8 = 0;
const DIR_TIER_PROTECTED: u8 = 1;

/// Compact 32-byte SLRU directory slot (half a 64-byte cache line; down from 64 bytes).
///
/// For all `world_size <= 64` deployments, rank membership fits inline in `ranks_inline`.
/// Larger deployments store overflow rank bitsets lazily in `PrefixDirectory::wide_ranks`,
/// while tier tags sit in the parallel `PrefixDirectory::tiers` byte array.
struct PrefixDirSlot {
    key: (usize, u64),
    ranks_inline: u64,
    prev: u32,
    next: u32,
}

/// Fast per-directory-salted hasher for `(prefix_len, XxHash3_64)` keys.
/// Keys already carry a full 64-bit `XxHash3_64` digest, so skipping SipHash-1-3
/// avoids unnecessary per-lookup CPU cost and cuts hash-table maintenance latency.
#[derive(Clone, Copy)]
struct PrehashedDirBuildHasher(u64);

impl Default for PrehashedDirBuildHasher {
    fn default() -> Self {
        use std::collections::hash_map::RandomState;
        use std::hash::BuildHasher;
        Self(RandomState::new().hash_one(0x9E37_79B9_7F4A_7C15u64))
    }
}

struct PrehashedDirHasher(u64);

impl Hasher for PrehashedDirHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }

    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 = self.0.rotate_left(5) ^ (b as u64);
        }
    }

    #[inline]
    fn write_usize(&mut self, i: usize) {
        self.0 = self.0.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ (i as u64);
    }

    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.0 = self.0.rotate_left(27) ^ i;
    }
}

impl std::hash::BuildHasher for PrehashedDirBuildHasher {
    type Hasher = PrehashedDirHasher;

    #[inline]
    fn build_hasher(&self) -> Self::Hasher {
        PrehashedDirHasher(self.0)
    }
}

/// Arena-backed 2-tier scan-resistant SLRU prefix directory with strict O(1)
/// lookup, promotion, demotion, and eviction (zero stop-the-world mutex scans).
///
/// Newly inserted 1-hit entries enter `DIR_TIER_PROBATIONARY` (25% share) so
/// continuous cold-arrival churn evicts itself first; reused multi-turn prefix
/// blocks promote to `DIR_TIER_PROTECTED` (75% share) and remain pinned across
/// inter-turn idle gaps.
struct PrefixDirectory {
    index: HashMap<(usize, u64), u32, PrehashedDirBuildHasher>,
    slots: Vec<PrefixDirSlot>,
    tiers: Vec<u8>,
    wide_ranks: HashMap<u32, Box<[u64]>, BuildHasherDefault<FastDpEpHasher>>,
    free_list: Vec<u32>,
    /// MRU head and LRU tail per tier (`[probationary, protected]`).
    head: [u32; 2],
    tail: [u32; 2],
    tier_len: [usize; 2],
}

impl PrefixDirectory {
    fn new() -> Self {
        Self {
            index: HashMap::with_hasher(PrehashedDirBuildHasher::default()),
            slots: Vec::new(),
            tiers: Vec::new(),
            wide_ranks: HashMap::with_hasher(BuildHasherDefault::default()),
            free_list: Vec::new(),
            head: [DIR_NONE; 2],
            tail: [DIR_NONE; 2],
            tier_len: [0; 2],
        }
    }

    #[cfg(test)]
    #[inline]
    fn len(&self) -> usize {
        self.index.len()
    }

    #[inline]
    fn get_ranks(&self, key: &(usize, u64)) -> Option<RankMaskRef<'_>> {
        let &idx = self.index.get(key)?;
        if self.wide_ranks.is_empty() {
            Some(RankMaskRef::Inline(self.slots[idx as usize].ranks_inline))
        } else if let Some(words) = self.wide_ranks.get(&idx) {
            Some(RankMaskRef::Wide(words))
        } else {
            // A `PrefixDirectory` serves a fixed `world_size`, so once any slot uses
            // `wide_ranks` (`world_size > 64`), every live slot must carry one.
            debug_assert!(
                false,
                "wide-world prefix directory slot {idx} missing wide_ranks entry"
            );
            Some(RankMaskRef::Inline(self.slots[idx as usize].ranks_inline))
        }
    }

    fn clear(&mut self) {
        self.index.clear();
        self.slots.clear();
        self.tiers.clear();
        self.wide_ranks.clear();
        self.free_list.clear();
        self.head = [DIR_NONE; 2];
        self.tail = [DIR_NONE; 2];
        self.tier_len = [0; 2];
    }

    #[inline]
    fn apply_rank_update(&mut self, idx: u32, world_size: usize, rank: Option<usize>) {
        if world_size <= 64 {
            let bits = &mut self.slots[idx as usize].ranks_inline;
            match rank {
                Some(r) => *bits |= 1u64 << r,
                None => *bits = inline_all_ranks_mask(world_size),
            }
        } else {
            let words = self
                .wide_ranks
                .entry(idx)
                .or_insert_with(|| vec![0u64; world_size.div_ceil(64)].into_boxed_slice());
            match rank {
                Some(r) => words[r / 64] |= 1u64 << (r % 64),
                None => {
                    for word in words.iter_mut() {
                        *word = u64::MAX;
                    }
                    let rem = world_size % 64;
                    if rem != 0
                        && let Some(last) = words.last_mut()
                    {
                        *last = (1u64 << rem) - 1;
                    }
                }
            }
        }
    }

    #[inline]
    fn unlink(&mut self, idx: u32) {
        let tier = self.tiers[idx as usize] as usize;
        let slot = &self.slots[idx as usize];
        let prev = slot.prev;
        let next = slot.next;
        if prev != DIR_NONE {
            self.slots[prev as usize].next = next;
        } else {
            self.head[tier] = next;
        }
        if next != DIR_NONE {
            self.slots[next as usize].prev = prev;
        } else {
            self.tail[tier] = prev;
        }
        let slot = &mut self.slots[idx as usize];
        slot.prev = DIR_NONE;
        slot.next = DIR_NONE;
        self.tier_len[tier] = self.tier_len[tier].saturating_sub(1);
    }

    #[inline]
    fn push_front(&mut self, tier: u8, idx: u32) {
        let t = tier as usize;
        let old_head = self.head[t];
        self.tiers[idx as usize] = tier;
        {
            let slot = &mut self.slots[idx as usize];
            slot.prev = DIR_NONE;
            slot.next = old_head;
        }
        if old_head != DIR_NONE {
            self.slots[old_head as usize].prev = idx;
        } else {
            self.tail[t] = idx;
        }
        self.head[t] = idx;
        self.tier_len[t] += 1;
    }

    #[inline]
    fn demote_protected_tail(&mut self) {
        let victim = self.tail[DIR_TIER_PROTECTED as usize];
        if victim == DIR_NONE {
            return;
        }
        self.unlink(victim);
        self.push_front(DIR_TIER_PROBATIONARY, victim);
    }

    #[inline]
    fn evict_one(&mut self) -> bool {
        let victim = if self.tail[DIR_TIER_PROBATIONARY as usize] != DIR_NONE {
            self.tail[DIR_TIER_PROBATIONARY as usize]
        } else {
            self.tail[DIR_TIER_PROTECTED as usize]
        };
        if victim == DIR_NONE {
            debug_assert!(
                self.index.is_empty(),
                "PrefixDirectory tier lists empty with {} live index entries",
                self.index.len()
            );
            return false;
        }
        self.unlink(victim);
        let key = self.slots[victim as usize].key;
        self.index.remove(&key);
        if !self.wide_ranks.is_empty() {
            self.wide_ranks.remove(&victim);
        }
        self.free_list.push(victim);
        true
    }

    fn trim_to_cap(&mut self, max_entries: usize) {
        if max_entries == 0 {
            self.clear();
            return;
        }
        while self.index.len() > max_entries {
            if !self.evict_one() {
                // In release builds, reset the advisory prefix directory if tier lists ever
                // diverge from `index` so memory never grows past `max_entries`. Recovery
                // cost: discarding all cached hints causes temporary cold-style misses on
                // subsequent admissions until active sessions re-register their prefixes;
                // because the directory is strictly advisory, routing remains bounded and
                // self-healing.
                self.clear();
                return;
            }
        }
        let protected_cap = (max_entries * 3) / 4;
        while self.tier_len[DIR_TIER_PROTECTED as usize] > protected_cap {
            self.demote_protected_tail();
        }
    }

    #[inline]
    fn touch_or_insert_nonzero(
        &mut self,
        world_size: usize,
        key: (usize, u64),
        rank: Option<usize>,
        max_entries: usize,
        protected_cap: usize,
    ) {
        if let Some(&idx) = self.index.get(&key) {
            self.apply_rank_update(idx, world_size, rank);
            let was_protected = self.tiers[idx as usize] == DIR_TIER_PROTECTED;
            if idx != self.head[DIR_TIER_PROTECTED as usize] {
                self.unlink(idx);
                self.push_front(DIR_TIER_PROTECTED, idx);
            }
            if !was_protected
                || self.index.len() > max_entries
                || self.tier_len[DIR_TIER_PROTECTED as usize] > protected_cap
            {
                self.trim_to_cap(max_entries);
            }
            return;
        }

        while self.index.len() >= max_entries {
            if !self.evict_one() {
                // Same bounded recovery fallback as `trim_to_cap`: clearing discards all
                // advisory hints (causing temporary misses until re-populated) rather than
                // allowing unbounded growth if tier lists diverge from `index`.
                self.clear();
                break;
            }
        }
        let ranks_inline = if world_size <= 64 {
            match rank {
                Some(r) => 1u64 << r,
                None => inline_all_ranks_mask(world_size),
            }
        } else {
            0
        };
        let idx = if let Some(reused) = self.free_list.pop() {
            self.slots[reused as usize] = PrefixDirSlot {
                key,
                ranks_inline,
                prev: DIR_NONE,
                next: DIR_NONE,
            };
            self.tiers[reused as usize] = DIR_TIER_PROBATIONARY;
            reused
        } else {
            let new_idx = self.slots.len() as u32;
            self.slots.push(PrefixDirSlot {
                key,
                ranks_inline,
                prev: DIR_NONE,
                next: DIR_NONE,
            });
            self.tiers.push(DIR_TIER_PROBATIONARY);
            new_idx
        };
        if world_size > 64 {
            self.apply_rank_update(idx, world_size, rank);
        }
        self.index.insert(key, idx);
        self.push_front(DIR_TIER_PROBATIONARY, idx);
    }

    fn record_rank(
        &mut self,
        world_size: usize,
        fingerprints: &[(usize, u64)],
        rank: usize,
        max_entries: usize,
    ) {
        if max_entries == 0 {
            self.clear();
            return;
        }
        let protected_cap = (max_entries * 3) / 4;
        for &key in fingerprints {
            self.touch_or_insert_nonzero(world_size, key, Some(rank), max_entries, protected_cap);
        }
    }

    fn record_all_ranks(
        &mut self,
        world_size: usize,
        fingerprints: &[(usize, u64)],
        max_entries: usize,
    ) {
        if max_entries == 0 {
            self.clear();
            return;
        }
        let protected_cap = (max_entries * 3) / 4;
        for &key in fingerprints {
            self.touch_or_insert_nonzero(world_size, key, None, max_entries, protected_cap);
        }
    }
}

struct RouterState {
    loads: Vec<usize>,
    /// In-flight uncached prompt tokens currently routed to each rank (decremented on
    /// [`RankLoadGuard`] drop), used to spread fresh cold-arrival prefill work evenly
    /// across ranks and avoid single-rank cold queues / sibling `ZeroLive` waste.
    inflight_uncached_tokens: Vec<u64>,
    /// Count of fresh (unowned) conversations assigned to each rank, used to break equal-load
    /// ties evenly across ranks instead of letting hash collisions skew long-lived KV ownership.
    assigned_fresh: Vec<u64>,
    max_directory_entries: usize,
    directory: PrefixDirectory,
}

impl RouterState {
    fn record_rank(&mut self, world_size: usize, fingerprints: &[(usize, u64)], rank: usize) {
        let cap = self.max_directory_entries;
        self.directory
            .record_rank(world_size, fingerprints, rank, cap);
    }

    fn record_all_ranks(&mut self, world_size: usize, fingerprints: &[(usize, u64)]) {
        let cap = self.max_directory_entries;
        self.directory
            .record_all_ranks(world_size, fingerprints, cap);
    }
}

/// Prefix-affinity request router with occupancy-scaled load-skew bounds, deep-prefix skew
/// relaxation, prefill-backlog-aware fresh cold balancing, scan-resistant 2-tier SLRU prefix
/// directory eviction, and decode bucket-cliff protection for DP-EP fleets.
///
/// Tracks 64-token block-aligned prefix fingerprints per rank so multi-turn continuations
/// and replayed prompts stick to the rank holding their deepest cached prefix (within
/// `ROUTER_MAX_SKEW..=ROUTER_HIGH_LOAD_MAX_SKEW`, or relaxed for deep unique prefixes when
/// saved prefill tokens outweigh skew/bucket cost), while fresh cold arrivals spread
/// uncached prefill tokens evenly across ranks.
pub(crate) struct DpRouter {
    world_size: usize,
    max_active_per_rank: usize,
    /// Sorted unique manifest-derived wide decode batch capacities (empty if unspecified).
    decode_batch_capacities: Vec<usize>,
    /// Lock-free per-rank live KV telemetry (`free_kv_pages`, `total_kv_pages`,
    /// physical `occupied_kv_tokens`). When `total_kv_pages == 0`, KV-pressure steering
    /// stays neutral so callers without live telemetry preserve exact baseline routing.
    rank_free_kv_pages: Vec<AtomicU64>,
    rank_total_kv_pages: Vec<AtomicU64>,
    rank_active_kv_tokens: Vec<AtomicU64>,
    #[cfg(test)]
    kv_len_quantum_tokens: u64,
    state: Mutex<RouterState>,
}

/// RAII token tracking one admitted/queued request's occupancy and in-flight uncached prefill
/// tokens on a DP-EP rank.
pub(crate) struct RankLoadGuard {
    router: Arc<DpRouter>,
    rank: usize,
    uncached_tokens: u64,
}

impl Drop for RankLoadGuard {
    fn drop(&mut self) {
        self.router.release(self.rank, self.uncached_tokens);
    }
}

fn default_router_directory_entries(world_size: usize, max_active_per_rank: usize) -> usize {
    world_size
        .saturating_mul(max_active_per_rank)
        .saturating_mul(ROUTER_DIRECTORY_ENTRIES_PER_FLEET_SLOT)
        .clamp(
            ROUTER_MAX_DIRECTORY_ENTRIES,
            ROUTER_MAX_DIRECTORY_ENTRIES_SCALED,
        )
}

impl DpRouter {
    #[cfg_attr(not(test), allow(dead_code))]
    pub fn new(world_size: usize, max_active_per_rank: usize) -> Self {
        Self::with_batch_capacities(world_size, max_active_per_rank, Vec::new())
    }

    pub fn with_batch_capacities(
        world_size: usize,
        max_active_per_rank: usize,
        mut decode_batch_capacities: Vec<usize>,
    ) -> Self {
        assert!(world_size >= 2);
        decode_batch_capacities.retain(|&cap| cap > 0);
        decode_batch_capacities.sort_unstable();
        decode_batch_capacities.dedup();
        let max_directory_entries =
            default_router_directory_entries(world_size, max_active_per_rank);
        Self {
            world_size,
            max_active_per_rank,
            decode_batch_capacities,
            rank_free_kv_pages: (0..world_size).map(|_| AtomicU64::new(0)).collect(),
            rank_total_kv_pages: (0..world_size).map(|_| AtomicU64::new(0)).collect(),
            rank_active_kv_tokens: (0..world_size).map(|_| AtomicU64::new(0)).collect(),
            #[cfg(test)]
            kv_len_quantum_tokens: ROUTER_KV_LEN_QUANTUM_TOKENS,
            state: Mutex::new(RouterState {
                loads: vec![0; world_size],
                inflight_uncached_tokens: vec![0; world_size],
                assigned_fresh: vec![0; world_size],
                max_directory_entries,
                directory: PrefixDirectory::new(),
            }),
        }
    }

    /// Publishes lock-free per-rank live KV-pool telemetry so fresh cold arrivals steer away
    /// from KV-tight ranks and balance physical occupied KV token volume across ranks.
    ///
    /// Passing `total_kv_pages == 0` disables KV-pressure adjustment for `rank`.
    #[cfg_attr(not(feature = "server"), allow(dead_code))]
    pub fn update_rank_kv_state(
        &self,
        rank: usize,
        free_kv_pages: usize,
        total_kv_pages: usize,
        occupied_kv_tokens: u64,
    ) {
        if rank >= self.world_size {
            return;
        }
        self.rank_free_kv_pages[rank].store(free_kv_pages as u64, Ordering::Relaxed);
        self.rank_total_kv_pages[rank].store(total_kv_pages as u64, Ordering::Relaxed);
        self.rank_active_kv_tokens[rank].store(occupied_kv_tokens, Ordering::Relaxed);
    }

    /// Coarse KV pressure tier for `rank`: `0` (healthy / unreported, `>=35%` free),
    /// `1` (moderate, `20-34%` free), `2` (high, `10-19%` free), `3` (critical, `<10%` free).
    #[inline]
    fn rank_kv_pressure_bucket(&self, rank: usize) -> u8 {
        let total = self.rank_total_kv_pages[rank].load(Ordering::Relaxed);
        if total == 0 {
            return 0;
        }
        let free = self.rank_free_kv_pages[rank]
            .load(Ordering::Relaxed)
            .min(total);
        let free_pct = free.saturating_mul(100) / total;
        if free_pct < 10 {
            3
        } else if free_pct < 20 {
            2
        } else if free_pct < 35 {
            1
        } else {
            0
        }
    }

    #[inline]
    fn rank_kv_len_bucket(&self, rank: usize) -> u64 {
        #[cfg(test)]
        let quantum = self.kv_len_quantum_tokens;
        #[cfg(not(test))]
        let quantum = ROUTER_KV_LEN_QUANTUM_TOKENS;
        self.rank_active_kv_tokens[rank].load(Ordering::Relaxed) / quantum
    }

    #[cfg(test)]
    fn with_kv_len_quantum(
        world_size: usize,
        max_active_per_rank: usize,
        decode_batch_capacities: Vec<usize>,
        kv_len_quantum_tokens: u64,
    ) -> Self {
        let mut router =
            Self::with_batch_capacities(world_size, max_active_per_rank, decode_batch_capacities);
        router.kv_len_quantum_tokens = kv_len_quantum_tokens.max(1);
        router
    }

    #[inline]
    fn has_kv_telemetry(&self) -> bool {
        self.rank_total_kv_pages
            .iter()
            .any(|total| total.load(Ordering::Relaxed) > 0)
    }

    #[cfg(test)]
    pub(crate) fn rank_kv_snapshot(&self, rank: usize) -> (usize, usize, u64) {
        (
            self.rank_free_kv_pages[rank].load(Ordering::Relaxed) as usize,
            self.rank_total_kv_pages[rank].load(Ordering::Relaxed) as usize,
            self.rank_active_kv_tokens[rank].load(Ordering::Relaxed),
        )
    }

    #[cfg(test)]
    fn with_directory_cap(
        world_size: usize,
        max_active_per_rank: usize,
        decode_batch_capacities: Vec<usize>,
        max_directory_entries: usize,
    ) -> Self {
        let router =
            Self::with_batch_capacities(world_size, max_active_per_rank, decode_batch_capacities);
        let mut state = router.state.lock().unwrap();
        state.max_directory_entries = max_directory_entries;
        state.directory.trim_to_cap(max_directory_entries);
        drop(state);
        router
    }

    #[cfg(test)]
    fn set_directory_cap(&self, max_directory_entries: usize) {
        let mut state = self.state.lock().unwrap();
        state.max_directory_entries = max_directory_entries;
        state.directory.trim_to_cap(max_directory_entries);
    }

    #[inline]
    fn affinity_max_skew(&self, min_load: usize, record_all: bool) -> usize {
        if record_all {
            return ROUTER_MAX_SKEW;
        }
        let cap = (self.max_active_per_rank / 8).clamp(ROUTER_MAX_SKEW, ROUTER_HIGH_LOAD_MAX_SKEW);
        (min_load / 4).clamp(ROUTER_MAX_SKEW, cap)
    }

    #[inline]
    fn deep_prefix_max_skew(&self, min_load: usize, record_all: bool) -> usize {
        let base = self.affinity_max_skew(min_load, record_all);
        if record_all || min_load < ROUTER_DEEP_PREFIX_MIN_BASE_LOAD {
            return base;
        }
        let extra_cap = (self.max_active_per_rank / 16)
            .clamp(4, ROUTER_DEEP_PREFIX_MAX_EXTRA_SKEW);
        base.saturating_add((min_load / 4).clamp(4, extra_cap))
    }

    #[inline]
    fn decode_bucket(&self, load: usize) -> usize {
        if load == 0 || self.decode_batch_capacities.is_empty() {
            return 0;
        }
        self.decode_batch_capacities
            .iter()
            .copied()
            .find(|&cap| cap >= load)
            .unwrap_or(usize::MAX)
    }

    #[inline]
    fn deep_prefix_queue_slack(&self, record_all: bool) -> usize {
        if record_all {
            return 0;
        }
        (self.max_active_per_rank / 16).min(ROUTER_DEEP_PREFIX_MAX_QUEUE_SLACK)
    }

    #[inline]
    fn deep_prefix_required_gain(
        &self,
        fleet_bucket: usize,
        new_load: usize,
        guard_bucket_cliff: bool,
    ) -> usize {
        let next_bucket = self.decode_bucket(new_load);
        let effective_next = if next_bucket == usize::MAX {
            self.decode_batch_capacities.last().copied().unwrap_or(0)
        } else {
            next_bucket
        };
        if !guard_bucket_cliff || effective_next <= fleet_bucket {
            return ROUTER_DEEP_PREFIX_MIN_GAIN_TOKENS;
        }
        let jump = effective_next.saturating_sub(fleet_bucket) as u128;
        let denom = (fleet_bucket as u128)
            .saturating_mul(fleet_bucket as u128)
            .max(1);
        let scaled = (jump.saturating_mul(ROUTER_CLIFF_BYPASS_TOKEN_SCALE as u128) / denom)
            .min(usize::MAX as u128) as usize;
        scaled.max(ROUTER_DEEP_PREFIX_MIN_GAIN_TOKENS)
    }

    fn reserve_rank(&self, prompt_tokens: &[u32], count: usize, record_all: bool) -> (usize, u64) {
        with_prefix_fingerprints(prompt_tokens, |fingerprints, full_hash| {
            self.reserve_rank_with_fingerprints(
                prompt_tokens.len(),
                fingerprints,
                full_hash,
                count,
                record_all,
            )
        })
    }

    fn reserve_rank_with_fingerprints(
        &self,
        prompt_len: usize,
        fingerprints: &[(usize, u64)],
        full_hash: u64,
        count: usize,
        record_all: bool,
    ) -> (usize, u64) {
        let tie_rank = (full_hash as usize) % self.world_size;
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let min_load = *state.loads.iter().min().unwrap();
        let max_affinity_load =
            min_load.saturating_add(self.affinity_max_skew(min_load, record_all));
        let max_deep_affinity_load =
            min_load.saturating_add(self.deep_prefix_max_skew(min_load, record_all));
        // Protect decode batch bucket cliffs at C64+ (`fleet_bucket >= min(max_active / 4, 16)`)
        // when another rank can absorb the request without widening the fleet's lockstep batch
        // graph (e.g. preventing C64 B=16 -> B=24 spills on 128-slot/rank packages). Below that
        // threshold, prefix reuse outweighs small decode bucket transitions.
        let fleet_bucket = state
            .loads
            .iter()
            .map(|&l| self.decode_bucket(l))
            .max()
            .unwrap_or(0);
        let bucket_guard_threshold = (self.max_active_per_rank / 4).clamp(1, 16);
        let guard_bucket_cliff = !self.decode_batch_capacities.is_empty()
            && fleet_bucket >= bucket_guard_threshold
            && fleet_bucket < usize::MAX
            && self.decode_bucket(min_load.saturating_add(count)) <= fleet_bucket;
        let queue_slack = self.deep_prefix_queue_slack(record_all);
        let relaxed_load_cap = self.max_active_per_rank.saturating_add(queue_slack);
        let has_kv = self.has_kv_telemetry();
        let mut pressures = [0u8; 64];
        let mut kv_lens = [0u64; 64];
        let mut wide_pressures: Vec<u8> = Vec::new();
        let mut wide_kv_lens: Vec<u64> = Vec::new();
        let (min_pressure, max_pressure) = if has_kv {
            let mut min_p = u8::MAX;
            let mut max_p = 0u8;
            if self.world_size <= 64 {
                for r in 0..self.world_size {
                    let p = self.rank_kv_pressure_bucket(r);
                    pressures[r] = p;
                    kv_lens[r] = self.rank_kv_len_bucket(r);
                    min_p = min_p.min(p);
                    max_p = max_p.max(p);
                }
            } else {
                wide_pressures.resize(self.world_size, 0);
                wide_kv_lens.resize(self.world_size, 0);
                for r in 0..self.world_size {
                    let p = self.rank_kv_pressure_bucket(r);
                    wide_pressures[r] = p;
                    wide_kv_lens[r] = self.rank_kv_len_bucket(r);
                    min_p = min_p.min(p);
                    max_p = max_p.max(p);
                }
            }
            (min_p, max_p)
        } else {
            (0u8, 0u8)
        };
        let rank_pressure = |r: usize| -> u8 {
            if !has_kv {
                0
            } else if self.world_size <= 64 {
                pressures[r]
            } else {
                wide_pressures[r]
            }
        };
        let rank_kv_len = |r: usize| -> u64 {
            if !has_kv {
                0
            } else if self.world_size <= 64 {
                kv_lens[r]
            } else {
                wide_kv_lens[r]
            }
        };

        // Scan deepest -> shallowest for the deepest cached prefix held by a strict subset
        // of ranks. On the fast path (a warm rank is within load-skew, bucket-cliff, and
        // active-capacity bounds), select it immediately. When the deepest unique prefix is
        // blocked by transient load skew (e.g. prime-pass / churn jitter), a decode bucket
        // cliff, or saturated active-slot ceiling, continue scanning to measure the exact
        // cached-token loss (`deep_len - alt_len`) against the best strictly eligible
        // alternative and keep the warm owner when saved prefill exceeds `req_gain`.
        let mut chosen: Option<(usize, usize)> = None;
        let mut deep_relaxed: Option<(usize, usize, usize)> = None;
        let mut strict_match: Option<(usize, usize)> = None;
        let mut alt_len = 0usize;
        for &key in fingerprints.iter().rev() {
            let Some(ranks) = state.directory.get_ranks(&key) else {
                continue;
            };
            if ranks.len() >= self.world_size {
                alt_len = key.0;
                break;
            }
            let mut strict_best: Option<(usize, (usize, u64))> = None;
            let mut relax_best: Option<(usize, (usize, usize, u64))> = None;
            for offset in 0..self.world_size {
                let candidate = (tie_rank + offset) % self.world_size;
                if !ranks.contains(candidate) {
                    continue;
                }
                let load = state.loads[candidate];
                let fresh = state.assigned_fresh[candidate];
                let new_load = load.saturating_add(count);
                let skew_blocked = load > max_affinity_load;
                let cliff_blocked =
                    guard_bucket_cliff && self.decode_bucket(new_load) > fleet_bucket;
                let cap_blocked = new_load > self.max_active_per_rank;
                if !skew_blocked && !cliff_blocked && !cap_blocked {
                    let key = (load, fresh);
                    if strict_best.is_none_or(|(_, best_key)| key < best_key) {
                        strict_best = Some((candidate, key));
                    }
                } else if !record_all
                    && new_load <= relaxed_load_cap
                    && load <= max_deep_affinity_load
                    && !(has_kv && rank_pressure(candidate) >= 3 && min_pressure <= 1)
                {
                    let cliff_gain =
                        self.deep_prefix_required_gain(fleet_bucket, new_load, guard_bucket_cliff);
                    let excess_skew = load.saturating_sub(max_affinity_load);
                    let skew_gain = excess_skew
                        .saturating_mul(ROUTER_DEEP_PREFIX_SKEW_GAIN_PER_LANE)
                        .max(ROUTER_DEEP_PREFIX_MIN_GAIN_TOKENS);
                    let req_gain = cliff_gain.max(skew_gain);
                    let key = (req_gain, load, fresh);
                    if relax_best.is_none_or(|(_, best_key)| key < best_key) {
                        relax_best = Some((candidate, key));
                    }
                }
            }
            if let Some((rank, _)) = strict_best {
                if deep_relaxed.is_none() {
                    chosen = Some((rank, key.0));
                } else {
                    strict_match = Some((key.0, rank));
                    alt_len = key.0;
                }
                break;
            }
            if deep_relaxed.is_none()
                && let Some((rank, (req_gain, _, _))) = relax_best
            {
                deep_relaxed = Some((key.0, rank, req_gain));
            }
        }

        if chosen.is_none() {
            if let Some((deep_len, deep_rank, req_gain)) = deep_relaxed
                && deep_len.saturating_sub(alt_len) >= req_gain
            {
                chosen = Some((deep_rank, deep_len));
            } else if let Some((strict_len, strict_rank)) = strict_match {
                chosen = Some((strict_rank, strict_len));
            }
        }

        let is_fresh_assignment = chosen.is_none() && deep_relaxed.is_none();
        let (chosen, matched_len) = match chosen {
            Some(pair) => pair,
            None => {
                // Prefer least-loaded rank with capacity headroom; when live KV telemetry
                // shows uneven KV-pool pressure across ranks, steer fresh cold arrivals off
                // KV-tight ranks within a bounded same-bucket load slack (`kv_load_slack`),
                // breaking ties by `(pressure, inflight_uncached_chunks, active_kv_len_bucket,
                // load, assigned_fresh)` to jointly balance active sequences, cold prefill
                // backlog, and active KV cache length. For heavy fresh cold arrivals
                // (>= 2,048 uncached tokens) when KV pressure is uniform, spread across ranks
                // within `cold_load_slack` by fewest in-flight uncached prefill chunks.
                let uncached_fresh = prompt_len.saturating_sub(alt_len) as u64;
                let is_heavy_cold =
                    !record_all && uncached_fresh >= ROUTER_COLD_PREFILL_CHUNK_TOKENS;
                let cold_load_slack = if is_heavy_cold && min_load >= 16 {
                    (min_load / 16).min(ROUTER_COLD_PREFILL_MAX_LOAD_SLACK)
                } else {
                    0
                };
                let kv_skew_active =
                    has_kv && !record_all && max_pressure >= 2 && max_pressure > min_pressure;
                let kv_load_slack = if kv_skew_active {
                    (min_load / 16).clamp(2, ROUTER_KV_PRESSURE_MAX_LOAD_SLACK)
                } else {
                    0
                };
                let use_kv_len = has_kv && max_pressure >= 1;
                type ColdPressureKey = (u8, u64, u64, usize, u64);
                type RankBalanceKey = (usize, u8, u64, u64, u64);
                let mut best_kv_relief: Option<(usize, ColdPressureKey)> = None;
                let mut best_cold: Option<(usize, ColdPressureKey)> = None;
                let mut best_with_headroom: Option<(usize, RankBalanceKey)> = None;
                let mut best_any: Option<(usize, RankBalanceKey)> = None;
                for offset in 0..self.world_size {
                    let candidate = (tie_rank + offset) % self.world_size;
                    let load = state.loads[candidate];
                    let pressure = rank_pressure(candidate);
                    let kv_len = if use_kv_len {
                        rank_kv_len(candidate)
                    } else {
                        0
                    };
                    let cold_chunks = state.inflight_uncached_tokens[candidate]
                        / ROUTER_COLD_PREFILL_CHUNK_TOKENS;
                    let fresh = state.assigned_fresh[candidate];
                    let new_load = load.saturating_add(count);
                    let has_headroom = new_load <= self.max_active_per_rank;
                    let within_cliff =
                        !guard_bucket_cliff || self.decode_bucket(new_load) <= fleet_bucket;
                    if kv_skew_active
                        && has_headroom
                        && load <= min_load.saturating_add(kv_load_slack)
                        && within_cliff
                    {
                        let kv_key = (pressure, cold_chunks, kv_len, load, fresh);
                        if best_kv_relief.is_none_or(|(_, best_key)| kv_key < best_key) {
                            best_kv_relief = Some((candidate, kv_key));
                        }
                    }
                    if is_heavy_cold
                        && cold_load_slack > 0
                        && has_headroom
                        && load <= min_load.saturating_add(cold_load_slack)
                        && within_cliff
                    {
                        let cold_key = (pressure, cold_chunks, kv_len, load, fresh);
                        if best_cold.is_none_or(|(_, best_key)| cold_key < best_key) {
                            best_cold = Some((candidate, cold_key));
                        }
                    }
                    let rank_key = (load, pressure, cold_chunks, kv_len, fresh);
                    if has_headroom
                        && best_with_headroom.is_none_or(|(_, best_key)| rank_key < best_key)
                    {
                        best_with_headroom = Some((candidate, rank_key));
                    }
                    if best_any.is_none_or(|(_, best_key)| rank_key < best_key) {
                        best_any = Some((candidate, rank_key));
                    }
                }
                let rank = best_kv_relief
                    .map(|(r, _)| r)
                    .or_else(|| best_cold.map(|(r, _)| r))
                    .or_else(|| best_with_headroom.map(|(r, _)| r))
                    .unwrap_or_else(|| best_any.unwrap().0);
                (rank, alt_len)
            }
        };

        // Replicated admission executes the prefill identically across every rank, so
        // charging `uncached_tokens` to only `chosen` would skew cold-spreading against
        // one rank relative to its siblings.
        let uncached_tokens = if record_all {
            0
        } else {
            prompt_len.saturating_sub(matched_len) as u64
        };
        state.loads[chosen] = state.loads[chosen].saturating_add(count);
        state.inflight_uncached_tokens[chosen] = state.inflight_uncached_tokens[chosen]
            .saturating_add(uncached_tokens);
        if is_fresh_assignment && !record_all {
            state.assigned_fresh[chosen] = state.assigned_fresh[chosen].saturating_add(1);
        }
        if record_all {
            state.record_all_ranks(self.world_size, fingerprints);
        } else {
            state.record_rank(self.world_size, fingerprints, chosen);
        }
        (chosen, uncached_tokens)
    }

    pub fn route(self: &Arc<Self>, prompt_tokens: &[u32]) -> (usize, RankLoadGuard) {
        let (chosen, uncached_tokens) = self.reserve_rank(prompt_tokens, 1, false);
        (
            chosen,
            RankLoadGuard {
                router: Arc::clone(self),
                rank: chosen,
                uncached_tokens,
            },
        )
    }

    pub fn route_group(
        self: &Arc<Self>,
        prompt_tokens: &[u32],
        count: usize,
    ) -> (usize, Vec<RankLoadGuard>) {
        let (chosen, uncached_tokens) = self.reserve_rank(prompt_tokens, count, false);
        let per_guard = if count > 0 {
            uncached_tokens / (count as u64)
        } else {
            0
        };
        let rem = if count > 0 {
            uncached_tokens % (count as u64)
        } else {
            0
        };
        let guards = (0..count)
            .map(|i| RankLoadGuard {
                router: Arc::clone(self),
                rank: chosen,
                uncached_tokens: per_guard + if i == 0 { rem } else { 0 },
            })
            .collect();
        (chosen, guards)
    }

    /// Routes one request while recording fleet-wide residency across all `W` ranks
    /// (for Narrow-mode replicated admission) in a single pass.
    #[allow(dead_code)]
    pub fn route_replicated(self: &Arc<Self>, prompt_tokens: &[u32]) -> (usize, RankLoadGuard) {
        let (chosen, uncached_tokens) = self.reserve_rank(prompt_tokens, 1, true);
        (
            chosen,
            RankLoadGuard {
                router: Arc::clone(self),
                rank: chosen,
                uncached_tokens,
            },
        )
    }

    /// Routes a multi-item group while recording fleet-wide residency across all `W` ranks
    /// (for Narrow-mode replicated admission) in a single pass.
    #[allow(dead_code)]
    pub fn route_group_replicated(
        self: &Arc<Self>,
        prompt_tokens: &[u32],
        count: usize,
    ) -> (usize, Vec<RankLoadGuard>) {
        let (chosen, uncached_tokens) = self.reserve_rank(prompt_tokens, count, true);
        let per_guard = if count > 0 {
            uncached_tokens / (count as u64)
        } else {
            0
        };
        let rem = if count > 0 {
            uncached_tokens % (count as u64)
        } else {
            0
        };
        let guards = (0..count)
            .map(|i| RankLoadGuard {
                router: Arc::clone(self),
                rank: chosen,
                uncached_tokens: per_guard + if i == 0 { rem } else { 0 },
            })
            .collect();
        (chosen, guards)
    }

    /// Selects a Narrow-mode owner rank and reserves its load count and uncached prefill
    /// backlog without mutating the prefix directory. Replicated residency is recorded only
    /// after Narrow checkpoints actually publish, preventing aborted/escalated Narrow
    /// admissions or dropped shadow replicas from poisoning Wide prefix affinity.
    fn reserve_narrow_owner_only(&self, prompt_tokens: &[u32], count: usize) -> usize {
        with_prefix_fingerprints(prompt_tokens, |fingerprints, full_hash| {
            let tie_rank = (full_hash as usize) % self.world_size;
            let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
            let min_load = *state.loads.iter().min().unwrap();
            let max_affinity_load = min_load.saturating_add(ROUTER_MAX_SKEW);

            let mut chosen: Option<usize> = None;
            for &key in fingerprints.iter().rev() {
                let Some(ranks) = state.directory.get_ranks(&key) else {
                    continue;
                };
                if ranks.len() >= self.world_size {
                    break;
                }
                let mut best: Option<(usize, usize)> = None;
                for offset in 0..self.world_size {
                    let candidate = (tie_rank + offset) % self.world_size;
                    if !ranks.contains(candidate) {
                        continue;
                    }
                    let load = state.loads[candidate];
                    if load <= max_affinity_load
                        && load.saturating_add(count) <= self.max_active_per_rank
                        && best.is_none_or(|(_, best_load)| load < best_load)
                    {
                        best = Some((candidate, load));
                    }
                }
                if let Some((rank, _)) = best {
                    chosen = Some(rank);
                    break;
                }
            }

            let chosen = chosen.unwrap_or_else(|| {
                let mut best_with_headroom: Option<(usize, usize)> = None;
                let mut best_any: Option<(usize, usize)> = None;
                for offset in 0..self.world_size {
                    let candidate = (tie_rank + offset) % self.world_size;
                    let load = state.loads[candidate];
                    if load.saturating_add(count) <= self.max_active_per_rank
                        && best_with_headroom.is_none_or(|(_, best_load)| load < best_load)
                    {
                        best_with_headroom = Some((candidate, load));
                    }
                    if best_any.is_none_or(|(_, best_load)| load < best_load) {
                        best_any = Some((candidate, load));
                    }
                }
                best_with_headroom.or(best_any).unwrap().0
            });

            // Narrow admission executes the same prefill in lockstep across every rank
            // (shadow replicas run without router load guards), so per-rank differential
            // uncached prefill backlog is zero, matching `route_replicated`.
            state.loads[chosen] = state.loads[chosen].saturating_add(count);
            chosen
        })
    }

    /// Routes one request for tentative Narrow admission without recording phantom
    /// fleet-wide residency before Narrow execution publishes checkpoints.
    #[cfg_attr(not(feature = "server"), allow(dead_code))]
    pub fn route_narrow(self: &Arc<Self>, prompt_tokens: &[u32]) -> (usize, RankLoadGuard) {
        let chosen = self.reserve_narrow_owner_only(prompt_tokens, 1);
        (
            chosen,
            RankLoadGuard {
                router: Arc::clone(self),
                rank: chosen,
                uncached_tokens: 0,
            },
        )
    }

    /// Routes a multi-item group for tentative Narrow admission without recording phantom
    /// fleet-wide residency before Narrow execution publishes checkpoints.
    #[cfg_attr(not(feature = "server"), allow(dead_code))]
    pub fn route_group_narrow(
        self: &Arc<Self>,
        prompt_tokens: &[u32],
        count: usize,
    ) -> (usize, Vec<RankLoadGuard>) {
        let chosen = self.reserve_narrow_owner_only(prompt_tokens, count);
        let guards = (0..count)
            .map(|_| RankLoadGuard {
                router: Arc::clone(self),
                rank: chosen,
                uncached_tokens: 0,
            })
            .collect();
        (chosen, guards)
    }

    /// Reserves one slot on the least-loaded rank among `candidate_ranks` (typically the
    /// exact rank(s) holding a verified Wide-warmed checkpoint) and records residency on
    /// that chosen rank. Falls back to [`Self::route`] if `candidate_ranks` has no valid rank.
    #[cfg_attr(not(test), allow(dead_code))]
    pub fn reserve_among(
        self: &Arc<Self>,
        candidate_ranks: &[usize],
        prompt_tokens: &[u32],
    ) -> (usize, RankLoadGuard) {
        let (chosen, uncached_tokens) =
            with_prefix_fingerprints(prompt_tokens, |fingerprints, full_hash| {
                let tie_rank = (full_hash as usize) % self.world_size;
                let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
                let mut best_with_headroom: Option<(usize, usize, usize)> = None;
                let mut best_any: Option<(usize, usize, usize)> = None;
                for &candidate in candidate_ranks {
                    if candidate >= self.world_size {
                        continue;
                    }
                    let load = state.loads[candidate];
                    let tie_dist = (candidate + self.world_size - tie_rank) % self.world_size;
                    let key = (load, tie_dist);
                    if load.saturating_add(1) <= self.max_active_per_rank
                        && best_with_headroom.is_none_or(|(_, bl, bt)| key < (bl, bt))
                    {
                        best_with_headroom = Some((candidate, load, tie_dist));
                    }
                    if best_any.is_none_or(|(_, bl, bt)| key < (bl, bt)) {
                        best_any = Some((candidate, load, tie_dist));
                    }
                }
                let Some((chosen, _, _)) = best_with_headroom.or(best_any) else {
                    drop(state);
                    return self.reserve_rank_with_fingerprints(
                        prompt_tokens.len(),
                        fingerprints,
                        full_hash,
                        1,
                        false,
                    );
                };
                let matched_len = fingerprints
                    .iter()
                    .rev()
                    .find_map(|key| {
                        state
                            .directory
                            .get_ranks(key)
                            .filter(|ranks| ranks.contains(chosen))
                            .map(|_| key.0)
                    })
                    .unwrap_or(0);
                let uncached_tokens = prompt_tokens.len().saturating_sub(matched_len) as u64;
                state.loads[chosen] = state.loads[chosen].saturating_add(1);
                state.inflight_uncached_tokens[chosen] = state.inflight_uncached_tokens[chosen]
                    .saturating_add(uncached_tokens);
                state.record_rank(self.world_size, fingerprints, chosen);
                (chosen, uncached_tokens)
            });
        (
            chosen,
            RankLoadGuard {
                router: Arc::clone(self),
                rank: chosen,
                uncached_tokens,
            },
        )
    }

    /// Records verified single-rank prefix residency in the advisory directory.
    #[cfg_attr(not(feature = "server"), allow(dead_code))]
    pub fn record_rank_prefix(&self, rank: usize, prompt_tokens: &[u32]) {
        if rank >= self.world_size || prompt_tokens.is_empty() {
            return;
        }
        with_prefix_fingerprints(prompt_tokens, |fingerprints, _| {
            let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
            state.record_rank(self.world_size, fingerprints, rank);
        });
    }

    /// Records verified fleet-wide prefix residency across all `W` ranks in the advisory
    /// directory (after Narrow checkpoint publication completes across the fleet).
    #[cfg_attr(not(feature = "server"), allow(dead_code))]
    pub fn record_replicated_prefix(&self, prompt_tokens: &[u32]) {
        if prompt_tokens.is_empty() {
            return;
        }
        with_prefix_fingerprints(prompt_tokens, |fingerprints, _| {
            let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
            state.record_all_ranks(self.world_size, fingerprints);
        });
    }

    fn release(&self, rank: usize, uncached_tokens: u64) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(count) = state.loads.get_mut(rank) {
            *count = count.saturating_sub(1);
        }
        if let Some(toks) = state.inflight_uncached_tokens.get_mut(rank) {
            *toks = toks.saturating_sub(uncached_tokens);
        }
    }

    #[cfg(test)]
    pub fn loads(&self) -> Vec<usize> {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .loads
            .clone()
    }

    #[cfg(test)]
    pub fn inflight_uncached_tokens(&self) -> Vec<u64> {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .inflight_uncached_tokens
            .clone()
    }

    #[cfg(test)]
    pub fn directory_len(&self) -> usize {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .directory
            .len()
    }

    #[cfg(test)]
    fn directory_tier_lens(&self) -> (usize, usize) {
        let st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        (
            st.directory.tier_len[DIR_TIER_PROBATIONARY as usize],
            st.directory.tier_len[DIR_TIER_PROTECTED as usize],
        )
    }
}

/// A rank's candidate decode or fused speculative graph.

/// A rank's candidate decode or fused speculative graph.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct DecodeProposal {
    pub graph_index: usize,
    pub lanes: usize,
}

/// A rank's candidate prefill (single-lane or packed multi-request) graph.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PrefillProposal {
    pub graph_index: usize,
    pub lanes: usize,
    pub work_tokens: usize,
    pub packed: bool,
}

/// Collective work offered by one rank entering a DP-EP wave barrier.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct DpEpRankProposal {
    pub decode: Option<DecodeProposal>,
    pub width_one_decode: Option<DecodeProposal>,
    pub prefill: Option<PrefillProposal>,
    pub prefill_wait_waves: usize,
    pub decode_wait_waves: usize,
}

/// Per-rank graph assignment within a heterogeneous same-class collective wave.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum DpEpRankAction {
    Prefill { graph_index: usize, packed: bool },
    SpecWidthOne { graph_index: usize },
    ZeroLive { graph_index: usize },
}

impl DpEpRankAction {
    pub fn graph_index(self) -> usize {
        match self {
            Self::Prefill { graph_index, .. }
            | Self::SpecWidthOne { graph_index }
            | Self::ZeroLive { graph_index } => graph_index,
        }
    }
}

/// Active cross-rank serving mode for a DP-EP fleet.
///
/// Pure DP-EP deployments remain permanently in [`ExecutionMode::Wide`]. Dual-catalog
/// deployments (`dp_ep_narrow_max_fleet_concurrency > 0`) start in [`ExecutionMode::Narrow`], transition
/// zero-copy to [`ExecutionMode::Wide`] at a wave boundary when fleet demand exceeds
/// `dp_ep_narrow_max_fleet_concurrency`, and re-enter [`ExecutionMode::Narrow`] cleanly when all ranks
/// drain to zero active requests.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ExecutionMode {
    Wide = 0,
    Narrow = 1,
}

impl ExecutionMode {
    fn from_u8(raw: u8) -> Self {
        if raw == Self::Narrow as u8 {
            Self::Narrow
        } else {
            Self::Wide
        }
    }
}

/// Exact lockstep step broadcast from rank 0 to all `W` ranks during [`ExecutionMode::Narrow`].
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(not(feature = "server"), allow(dead_code))]
pub(crate) enum NarrowStep {
    Idle,
    /// Shared maintenance graph (`Snapshot`, `Init`, `Restore`) executed identically
    /// across all `W` ranks so every rank keeps identical KV and prefix-cache state.
    Maintenance {
        graph_index: usize,
        plan: crate::scheduler::LockedStepPlan,
    },
    /// Lockstep narrow exact-prompt resume (`narrow-resume*`) executed across all `W` ranks.
    Resume {
        graph_index: usize,
        plan: crate::scheduler::LockedStepPlan,
    },
    /// Lockstep narrow compute graph (`narrow-prefill*`, `narrow-terminal_prefill*`,
    /// `narrow-packed-*`, `narrow-speculative*`, `narrow-decode*`).
    Compute {
        graph_index: usize,
        packed_prefill: bool,
        plan: crate::scheduler::LockedStepPlan,
    },
}

/// Unanimous cross-rank cancellation bitsets across active slots and deferred FIFO queues.
///
/// Backed by lazily grown 64-bit word vectors so common cycles with zero cancellations perform
/// no heap allocation while arbitrarily wide active cohorts and deferred queues never truncate.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct NarrowCancelMasks {
    pub active: Vec<u64>,
    pub parked: Vec<u64>,
    pub pending: Vec<u64>,
}

impl NarrowCancelMasks {
    #[cfg_attr(not(feature = "server"), allow(dead_code))]
    pub fn set_word_bit(words: &mut Vec<u64>, index: usize) {
        let word = index / 64;
        if words.len() <= word {
            words.resize(word + 1, 0);
        }
        words[word] |= 1u64 << (index % 64);
    }

    #[cfg_attr(not(feature = "server"), allow(dead_code))]
    pub fn has_word_bit(words: &[u64], index: usize) -> bool {
        words
            .get(index / 64)
            .is_some_and(|word| (*word & (1u64 << (index % 64))) != 0)
    }

    fn count_words(words: &[u64]) -> usize {
        words.iter().map(|word| word.count_ones() as usize).sum()
    }

    fn or_words(left: &[u64], right: &[u64]) -> Vec<u64> {
        let len = left.len().max(right.len());
        let mut out = Vec::with_capacity(len);
        for i in 0..len {
            out.push(left.get(i).copied().unwrap_or(0) | right.get(i).copied().unwrap_or(0));
        }
        while out.last() == Some(&0) {
            out.pop();
        }
        out
    }

    #[cfg(test)]
    pub fn from_u64(active: u64, parked: u64, pending: u64) -> Self {
        let wrap = |word: u64| if word == 0 { Vec::new() } else { vec![word] };
        Self {
            active: wrap(active),
            parked: wrap(parked),
            pending: wrap(pending),
        }
    }

    #[cfg_attr(not(feature = "server"), allow(dead_code))]
    pub fn any(&self) -> bool {
        self.active.iter().any(|&w| w != 0)
            || self.parked.iter().any(|&w| w != 0)
            || self.pending.iter().any(|&w| w != 0)
    }

    fn bit_or(&self, other: &Self) -> Self {
        Self {
            active: Self::or_words(&self.active, &other.active),
            parked: Self::or_words(&self.parked, &other.parked),
            pending: Self::or_words(&self.pending, &other.pending),
        }
    }
}

/// Per-rank deferred growable-decode reservation pressure reported into the Narrow cycle barrier.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct NarrowReservationPressure {
    /// Active growable decode slots whose next decode horizon exceeds `limits.pages`.
    pub finish_early_mask: LaneMask,
    /// True when at least one active growable decode slot fits within `limits.pages` but still
    /// lacks enough free or reclaimable unpinned pages for its next decode horizon.
    pub starved: bool,
}

impl NarrowReservationPressure {
    fn bit_or(self, other: Self) -> Self {
        Self {
            finish_early_mask: self.finish_early_mask | other.finish_early_mask,
            starved: self.starved || other.starved,
        }
    }
}

/// Fleet-agreed action relieving growable-decode reservation pressure across all Narrow ranks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(not(feature = "server"), allow(dead_code))]
pub(crate) enum NarrowPressureAction {
    /// Finish the masked decoding slots early without preemption because they exceed `limits.pages`.
    FinishEarly(LaneMask),
    /// Preempt and park the agreed newest preemptable decode slot so its backing pages release.
    PreemptSlot(u32),
}

/// Per-rank status reported into the dual-catalog narrow-cycle barrier.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct NarrowRankStatus {
    pub active_count: usize,
    pub parked_count: usize,
    pub pending_count: usize,
    /// Order-sensitive digest of active Narrow slots (identity, phase, position) and deferred queues.
    pub queue_fingerprint: u64,
    /// Slot index of the newest preemptable growable decoder without work in flight, if any.
    pub newest_decode_slot: Option<u32>,
    /// Deferred local decode reservation pressure remaining after reclaiming unpinned cache.
    pub pressure: NarrowReservationPressure,
    pub cancels: NarrowCancelMasks,
    /// True when this rank holds deferred Narrow work (`parked` or `pending`) and observed local
    /// progress (or zero active slots) warranting a unanimous FIFO deferred-retry pass.
    pub retry_deferred: bool,
    pub proposed_step: Option<NarrowStep>,
}

/// World-agreed surviving queue counts passed to the Narrow cycle barrier leader.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct NarrowSurvivingCounts {
    pub active: usize,
    pub parked: usize,
    pub pending: usize,
}

impl NarrowSurvivingCounts {
    #[cfg_attr(not(feature = "server"), allow(dead_code))]
    pub fn total(self) -> usize {
        self.active
            .saturating_add(self.parked)
            .saturating_add(self.pending)
    }
}

/// World-agreed decision returned by [`DpEpCoordinator::agree_narrow_cycle`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum NarrowCycleDecision {
    Stop,
    TransitionToWide {
        cancels: NarrowCancelMasks,
    },
    #[cfg_attr(not(feature = "server"), allow(dead_code))]
    RelievePressure {
        action: NarrowPressureAction,
    },
    #[cfg_attr(not(feature = "server"), allow(dead_code))]
    RetryDeferred {
        cancels: NarrowCancelMasks,
    },
    Admit {
        cancels: NarrowCancelMasks,
        count: usize,
    },
    Step {
        cancels: NarrowCancelMasks,
        step: NarrowStep,
    },
}

/// Per-rank committed slot and prefix state reported after reservation during Narrow admission.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(not(feature = "server"), allow(dead_code))]
pub(crate) struct NarrowCommittedAdmission {
    pub slot: u32,
    pub is_restore: bool,
    pub consumed_tokens: u64,
}

/// World-agreed Stage 2 Narrow admission-commit outcome returned by
/// [`DpEpCoordinator::agree_narrow_commit`].
#[derive(Clone, Debug)]
#[cfg_attr(not(feature = "server"), allow(dead_code))]
pub(crate) enum NarrowCommitConsensus {
    /// Every rank committed the identical request slot, initial phase (`Initialize` or `Restore`),
    /// and consumed prefix token length.
    Committed(NarrowCommittedAdmission),
    /// Every rank committed the same slot without error, but initial phase or consumed prefix
    /// token length differed (for example, a rank-local cold fallback under snapshot-page
    /// aliasing); callers cancel their tentative handles and re-admit cold together.
    RetryCold,
    /// No rank hit a fatal error, and at least one rank returned `AdmissionError::Capacity`.
    CapacityDeferred,
    /// At least one rank returned a non-capacity admission error (lowest rank wins).
    Rejected(crate::Error),
    /// Ranks committed different request slots and cannot proceed in lockstep.
    Diverged(String),
}

/// World-agreed prefix-cache and admission consensus returned by
/// [`DpEpCoordinator::agree_narrow_prefix`].
#[derive(Clone, Debug)]
pub(crate) enum NarrowPrefixConsensus {
    /// Every rank succeeded; `use_prefix` is true only when every rank matched a resident
    /// checkpoint at the exact same nonzero consumed token length.
    Admit { use_prefix: bool },
    /// No rank hit a fatal error, and at least one rank returned `AdmissionError::Capacity`.
    CapacityDeferred,
    /// At least one rank returned a non-capacity admission/setup error (lowest rank wins).
    Rejected(crate::Error),
}

/// World-agreed collective wave decision broadcast identically to all `W` ranks.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum DpEpWaveDecision {
    /// Clean fleet shutdown at a wave boundary with zero stranded collectives.
    Stop,
    /// No rank has collective work ready; wait cooperatively on the coordinator condvar.
    Idle,
    /// Fleet drained to zero active requests in Wide mode and re-entered Narrow mode.
    ReturnToNarrow,
    /// Deadlock-free heterogeneous wave where every rank launches a single-strip graph of
    /// identical `class` (`FullMainOnly` or `EncoderOnly`) and fleet tokens fit within
    /// `ep_hetero_recv_tokens`.
    Hetero {
        class: CollectiveClass,
        actions: Vec<DpEpRankAction>,
    },
    /// Homogeneous collective wave where every rank launches `graph_index` (active ranks
    /// pack live lanes, idle ranks pack zero-live).
    Homogeneous { graph_index: usize },
}

/// Per-rank `Copy` projection of [`DpEpWaveDecision`] returned by [`DpEpCoordinator::agree_wave`]
/// without cloning the fleet action `Vec` per waiting rank under the coordinator mutex.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum DpEpRankWave {
    Stop,
    Idle,
    ReturnToNarrow,
    Hetero {
        class: CollectiveClass,
        action: DpEpRankAction,
    },
    Homogeneous {
        graph_index: usize,
    },
}

impl DpEpWaveDecision {
    fn for_rank(&self, rank: usize) -> DpEpRankWave {
        match self {
            Self::Stop => DpEpRankWave::Stop,
            Self::Idle => DpEpRankWave::Idle,
            Self::ReturnToNarrow => DpEpRankWave::ReturnToNarrow,
            Self::Hetero { class, actions } => DpEpRankWave::Hetero {
                class: *class,
                action: actions[rank],
            },
            Self::Homogeneous { graph_index } => DpEpRankWave::Homogeneous {
                graph_index: *graph_index,
            },
        }
    }
}

/// Pure, deterministic fleet wave election across all `W` rank proposals.
pub(crate) fn decide_dp_ep_wave(
    catalog: &DpEpCatalog,
    proposals: &[DpEpRankProposal],
    stop: bool,
) -> DpEpWaveDecision {
    if stop {
        return DpEpWaveDecision::Stop;
    }
    let any_prefill = proposals.iter().any(|p| p.prefill.is_some());
    let any_decode = proposals.iter().any(|p| p.decode.is_some());
    if !any_prefill && !any_decode {
        return DpEpWaveDecision::Idle;
    }

    let max_prefill_wait = proposals
        .iter()
        .filter(|p| p.prefill.is_some())
        .map(|p| p.prefill_wait_waves)
        .max()
        .unwrap_or(0);
    let max_decode_wait = proposals
        .iter()
        .filter(|p| p.decode.is_some())
        .map(|p| p.decode_wait_waves)
        .max()
        .unwrap_or(0);

    let prefill_starved = max_prefill_wait >= MAX_PREFILL_WAIT_WAVES;
    let decode_starved = max_decode_wait >= MAX_DECODE_WAIT_WAVES;
    // Prefer prefill while decode is within its wait bound. Once decode reaches
    // MAX_DECODE_WAIT_WAVES, yield to decode unless a waiting prefill has strictly
    // more excess wait beyond its own bound, guaranteeing bounded alternation.
    let choose_prefill = any_prefill
        && (!any_decode
            || !decode_starved
            || (prefill_starved
                && max_prefill_wait - MAX_PREFILL_WAIT_WAVES
                    > max_decode_wait - MAX_DECODE_WAIT_WAVES));

    if choose_prefill {
        let (_win_rank, _win_wait, win_prefill) = proposals
            .iter()
            .enumerate()
            .filter_map(|(r, p)| p.prefill.map(|pf| (r, p.prefill_wait_waves, pf)))
            .max_by_key(|&(rank, wait, pf)| {
                let info = catalog.graph(pf.graph_index);
                let starved = wait >= MAX_PREFILL_WAIT_WAVES;
                (
                    starved,
                    if starved { wait } else { 0 },
                    pf.packed && pf.lanes > 1,
                    pf.work_tokens,
                    info.collective_class == CollectiveClass::FullMainOnly,
                    std::cmp::Reverse(rank),
                )
            })
            .unwrap();
        let win_info = catalog.graph(win_prefill.graph_index);
        let win_class = win_info.collective_class;

        if catalog.ep_hetero_recv_tokens > 0
            && win_info.single_strip
            && matches!(
                win_class,
                CollectiveClass::FullMainOnly | CollectiveClass::EncoderOnly
            )
            && let Some(zero_graph) = catalog.zero_live_for_class(win_class)
        {
            let mut actions = Vec::with_capacity(proposals.len());
            let mut total_tokens = 0usize;
            for prop in proposals {
                let action = if let Some(pf) = prop.prefill
                    && catalog.graph(pf.graph_index).collective_class == win_class
                    && catalog.graph(pf.graph_index).single_strip
                {
                    DpEpRankAction::Prefill {
                        graph_index: pf.graph_index,
                        packed: pf.packed,
                    }
                } else if win_class == CollectiveClass::FullMainOnly
                    && let Some(w1) = prop.width_one_decode
                    && catalog.graph(w1.graph_index).collective_class
                        == CollectiveClass::FullMainOnly
                    && catalog.graph(w1.graph_index).single_strip
                {
                    DpEpRankAction::SpecWidthOne {
                        graph_index: w1.graph_index,
                    }
                } else {
                    DpEpRankAction::ZeroLive {
                        graph_index: zero_graph,
                    }
                };
                total_tokens = total_tokens
                    .saturating_add(catalog.graph(action.graph_index()).effective_tokens);
                actions.push(action);
            }
            if total_tokens <= catalog.ep_hetero_recv_tokens {
                return DpEpWaveDecision::Hetero {
                    class: win_class,
                    actions,
                };
            }
        }
        return DpEpWaveDecision::Homogeneous {
            graph_index: win_prefill.graph_index,
        };
    }

    let win_decode = proposals
        .iter()
        .enumerate()
        .filter_map(|(r, p)| p.decode.map(|d| (r, p.decode_wait_waves, d)))
        .max_by_key(|&(rank, wait, d)| {
            let info = catalog.graph(d.graph_index);
            let starved = wait >= MAX_DECODE_WAIT_WAVES;
            (
                starved,
                if starved { wait } else { 0 },
                info.batch_capacity,
                info.token_capacity,
                info.packed_token_capacity,
                std::cmp::Reverse(rank),
            )
        })
        .map(|(_, _, d)| d.graph_index)
        .unwrap();
    DpEpWaveDecision::Homogeneous {
        graph_index: win_decode,
    }
}

/// Cache-line-padded wrapper preventing cross-core false sharing between hot DP-EP
/// coordinator atomics and mutexes across lockstep rank threads.
#[repr(align(64))]
pub(crate) struct CachePadded<T>(T);

impl<T> CachePadded<T> {
    #[inline]
    pub(crate) const fn new(value: T) -> Self {
        Self(value)
    }
}

impl<T> std::ops::Deref for CachePadded<T> {
    type Target = T;

    #[inline]
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

struct CoordState {
    aborted: Option<Error>,
    condvar_sleepers: usize,
    wake_epoch: u64,
    startup_generation: u64,
    startup_arrived: usize,
    startup_arrived_ranks: Vec<bool>,
    wave_generation: u64,
    wave_arrived: usize,
    wave_proposals: Vec<Option<DpEpRankProposal>>,
    wave_scratch: Vec<DpEpRankProposal>,
    wave_rank_idle: Vec<bool>,
    wave_decision: Option<(u64, DpEpWaveDecision)>,
    narrow_generation: u64,
    narrow_arrived: usize,
    narrow_statuses: Vec<Option<NarrowRankStatus>>,
    narrow_statuses_scratch: Vec<NarrowRankStatus>,
    narrow_decision: Option<(u64, NarrowCycleDecision)>,
    prefix_generation: u64,
    prefix_arrived: usize,
    prefix_entries: Vec<Option<std::result::Result<Option<u64>, crate::Error>>>,
    prefix_entries_scratch: Vec<std::result::Result<Option<u64>, crate::Error>>,
    prefix_consensus: Option<NarrowPrefixConsensus>,
    commit_generation: u64,
    commit_arrived: usize,
    commit_entries: Vec<Option<std::result::Result<NarrowCommittedAdmission, crate::Error>>>,
    commit_entries_scratch: Vec<std::result::Result<NarrowCommittedAdmission, crate::Error>>,
    commit_consensus: Option<NarrowCommitConsensus>,
    prepare_generation: u64,
    prepare_arrived: usize,
    prepare_arrived_ranks: Vec<bool>,
}

/// Bounded spin duration before falling back to futex `Condvar::wait` on hot DP-EP barriers.
const BARRIER_SPIN_LIMIT: Duration = Duration::from_micros(150);
/// Number of `spin_loop()` iterations between `Instant::elapsed()` checks inside barrier spins.
const BARRIER_SPIN_CHECK_INTERVAL: u32 = 64;

/// Lockstep cross-rank barrier and cooperative wake coordinator for in-process DP-EP ranks.
pub(crate) struct DpEpCoordinator {
    catalog: DpEpCatalog,
    mode: CachePadded<AtomicU8>,
    state: CachePadded<Mutex<CoordState>>,
    condvar: Condvar,
    aborted: CachePadded<AtomicBool>,
    wave_waiters: CachePadded<AtomicUsize>,
    wave_gen_atomic: CachePadded<AtomicU64>,
    narrow_gen_atomic: CachePadded<AtomicU64>,
    prepare_gen_atomic: CachePadded<AtomicU64>,
}

impl DpEpCoordinator {
    pub fn new(catalog: DpEpCatalog) -> Self {
        let w = catalog.world_size;
        let initial_mode = if catalog.is_dual_catalog() {
            ExecutionMode::Narrow
        } else {
            ExecutionMode::Wide
        };
        Self {
            catalog,
            mode: CachePadded::new(AtomicU8::new(initial_mode as u8)),
            state: CachePadded::new(Mutex::new(CoordState {
                aborted: None,
                condvar_sleepers: 0,
                wake_epoch: 0,
                startup_generation: 0,
                startup_arrived: 0,
                startup_arrived_ranks: vec![false; w],
                wave_generation: 0,
                wave_arrived: 0,
                wave_proposals: vec![None; w],
                wave_scratch: Vec::with_capacity(w),
                wave_rank_idle: vec![false; w],
                wave_decision: None,
                narrow_generation: 0,
                narrow_arrived: 0,
                narrow_statuses: vec![None; w],
                narrow_statuses_scratch: Vec::with_capacity(w),
                narrow_decision: None,
                prefix_generation: 0,
                prefix_arrived: 0,
                prefix_entries: vec![None; w],
                prefix_entries_scratch: Vec::with_capacity(w),
                prefix_consensus: None,
                commit_generation: 0,
                commit_arrived: 0,
                commit_entries: vec![None; w],
                commit_entries_scratch: Vec::with_capacity(w),
                commit_consensus: None,
                prepare_generation: 0,
                prepare_arrived: 0,
                prepare_arrived_ranks: vec![false; w],
            })),
            condvar: Condvar::new(),
            aborted: CachePadded::new(AtomicBool::new(false)),
            wave_waiters: CachePadded::new(AtomicUsize::new(0)),
            wave_gen_atomic: CachePadded::new(AtomicU64::new(0)),
            narrow_gen_atomic: CachePadded::new(AtomicU64::new(0)),
            prepare_gen_atomic: CachePadded::new(AtomicU64::new(0)),
        }
    }

    /// Wakes threads parked on `self.condvar` only when at least one sleeper is registered
    /// under `state`, avoiding kernel `futex_wake` overhead on spin-hit barrier releases.
    #[inline]
    fn notify_sleepers(&self, state: &CoordState) {
        if state.condvar_sleepers > 0 {
            self.condvar.notify_all();
        }
    }

    /// Parks on `self.condvar` while tracking sleeper occupancy under `state`.
    #[inline]
    fn condvar_wait<'a>(&'a self, mut state: MutexGuard<'a, CoordState>) -> MutexGuard<'a, CoordState> {
        state.condvar_sleepers += 1;
        let mut state = self.condvar.wait(state).unwrap_or_else(|e| e.into_inner());
        state.condvar_sleepers -= 1;
        state
    }

    /// Parks on `self.condvar` with a timeout while tracking sleeper occupancy under `state`.
    #[inline]
    fn condvar_wait_timeout<'a>(
        &'a self,
        mut state: MutexGuard<'a, CoordState>,
        timeout: Duration,
    ) -> MutexGuard<'a, CoordState> {
        state.condvar_sleepers += 1;
        let (mut state, _) = self
            .condvar
            .wait_timeout(state, timeout)
            .unwrap_or_else(|e| e.into_inner());
        state.condvar_sleepers -= 1;
        state
    }

    /// Spins briefly on `gen_atomic` without holding `self.state`, polling `Instant::elapsed()`
    /// only once per [`BARRIER_SPIN_CHECK_INTERVAL`] iterations. Returns `true` when the
    /// generation advanced without an abort.
    #[inline]
    fn spin_for_generation(&self, gen_atomic: &AtomicU64, generation: u64) -> bool {
        let spin_start = Instant::now();
        loop {
            for _ in 0..BARRIER_SPIN_CHECK_INTERVAL {
                if gen_atomic.load(Ordering::Acquire) != generation {
                    return !self.aborted.load(Ordering::Acquire);
                }
                if self.aborted.load(Ordering::Acquire) {
                    return false;
                }
                std::hint::spin_loop();
            }
            if spin_start.elapsed() >= BARRIER_SPIN_LIMIT {
                return false;
            }
        }
    }

    /// Adaptive barrier wait: spins briefly on the lock-free generation atomic to avoid
    /// futex sleep/wake jitter across lockstep GPU ranks, then falls back to `Condvar::wait`.
    fn wait_for_generation<'a>(
        &'a self,
        state: MutexGuard<'a, CoordState>,
        gen_atomic: &AtomicU64,
        generation: u64,
        read_gen: impl Fn(&CoordState) -> u64,
    ) -> MutexGuard<'a, CoordState> {
        if read_gen(&state) != generation || state.aborted.is_some() {
            return state;
        }
        drop(state);
        let _ = self.spin_for_generation(gen_atomic, generation);
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        while read_gen(&state) == generation && state.aborted.is_none() {
            state = self.condvar_wait(state);
        }
        state
    }

    /// Adaptive barrier wait for unit-returning barriers (`agree_narrow_prepare`).
    /// When the generation advances cleanly during the spin window without an abort, exits
    /// immediately without re-acquiring `self.state`.
    fn wait_for_generation_unit(
        &self,
        state: MutexGuard<'_, CoordState>,
        gen_atomic: &AtomicU64,
        generation: u64,
        read_gen: impl Fn(&CoordState) -> u64,
    ) -> Result<()> {
        if let Some(err) = &state.aborted {
            return Err(err.clone());
        }
        if read_gen(&state) != generation {
            return Ok(());
        }
        drop(state);
        if self.spin_for_generation(gen_atomic, generation) {
            return Ok(());
        }
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        while read_gen(&state) == generation && state.aborted.is_none() {
            state = self.condvar_wait(state);
        }
        if let Some(err) = &state.aborted {
            return Err(err.clone());
        }
        Ok(())
    }

    pub fn catalog(&self) -> &DpEpCatalog {
        &self.catalog
    }

    pub fn mode(&self) -> ExecutionMode {
        ExecutionMode::from_u8(self.mode.load(Ordering::Acquire))
    }

    pub fn any_waiting_at_wave(&self) -> bool {
        self.wave_waiters.load(Ordering::Relaxed) > 0
    }

    pub fn wake_all(&self) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        state.wake_epoch = state.wake_epoch.wrapping_add(1);
        self.notify_sleepers(&state);
    }

    pub fn abort(&self, error: Error) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if state.aborted.is_none() {
            state.aborted = Some(error);
        }
        self.aborted.store(true, Ordering::Release);
        state.wake_epoch = state.wake_epoch.wrapping_add(1);
        self.notify_sleepers(&state);
    }

    pub fn is_aborted(&self) -> Option<Error> {
        if !self.aborted.load(Ordering::Acquire) {
            return None;
        }
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .aborted
            .clone()
    }

    pub fn startup_generation(&self) -> u64 {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .startup_generation
    }

    /// Synchronizes all `W` ranks during startup tuning-graph execution.
    pub fn startup_barrier(&self, rank: usize) -> Result<()> {
        self.startup_barrier_with_release(rank, || {})
    }

    /// Synchronizes all `W` ranks at a startup barrier and invokes `on_release`
    /// exactly once on the last-arriving rank under the coordinator lock before
    /// any rank is released into the next phase.
    pub fn startup_barrier_with_release(
        &self,
        rank: usize,
        on_release: impl FnOnce(),
    ) -> Result<()> {
        if rank >= self.catalog.world_size {
            return Err("DP-EP rank index out of range".into());
        }
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(err) = &state.aborted {
            return Err(err.clone());
        }
        if state.startup_arrived_ranks[rank] {
            return Err("DP-EP rank entered startup barrier twice in one generation".into());
        }
        let generation = state.startup_generation;
        state.startup_arrived_ranks[rank] = true;
        state.startup_arrived += 1;
        if state.startup_arrived == self.catalog.world_size {
            on_release();
            state.startup_arrived_ranks.fill(false);
            state.startup_arrived = 0;
            state.startup_generation = generation.wrapping_add(1);
            self.notify_sleepers(&state);
            return Ok(());
        }
        while state.startup_generation == generation {
            if let Some(err) = &state.aborted {
                return Err(err.clone());
            }
            state = self.condvar_wait(state);
        }
        if let Some(err) = &state.aborted {
            return Err(err.clone());
        }
        Ok(())
    }

    /// Exchanges collective wave proposals across all `W` ranks and returns this rank's
    /// `Copy` `(wake_epoch, DpEpRankWave)` projection without cloning the fleet action `Vec`.
    #[cfg(test)]
    pub fn agree_wave(
        &self,
        rank: usize,
        proposal: DpEpRankProposal,
        stop: &AtomicBool,
    ) -> Result<(u64, DpEpRankWave)> {
        self.agree_wave_with_reentry(rank, proposal, false, stop, || false)
    }

    /// Exchanges Wide-mode collective wave proposals across all `W` ranks, optionally
    /// re-entering [`ExecutionMode::Narrow`] at a clean idle boundary when every rank has
    /// zero active/parked/pending requests and `can_reenter_narrow` confirms fleet ingress
    /// fits within `dp_ep_narrow_max_fleet_concurrency`.
    pub fn agree_wave_with_reentry(
        &self,
        rank: usize,
        proposal: DpEpRankProposal,
        rank_idle: bool,
        stop: &AtomicBool,
        can_reenter_narrow: impl FnOnce() -> bool,
    ) -> Result<(u64, DpEpRankWave)> {
        if rank >= self.catalog.world_size {
            return Err("DP-EP rank index out of range".into());
        }
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(err) = &state.aborted {
            return Err(err.clone());
        }
        if state.wave_proposals[rank].is_some() {
            return Err("DP-EP rank submitted duplicate wave proposal in one generation".into());
        }
        let generation = state.wave_generation;
        state.wave_proposals[rank] = Some(proposal);
        state.wave_rank_idle[rank] = rank_idle;
        state.wave_arrived += 1;
        if state.wave_arrived == self.catalog.world_size {
            let (all_idle, stopped) = {
                let CoordState {
                    wave_proposals,
                    wave_scratch,
                    wave_rank_idle,
                    ..
                } = &mut *state;
                wave_scratch.clear();
                for slot in wave_proposals.iter_mut() {
                    wave_scratch.push(slot.take().unwrap());
                }
                let all_idle = wave_rank_idle.iter().all(|&idle| idle);
                wave_rank_idle.fill(false);
                (all_idle, stop.load(Ordering::Acquire))
            };
            let mut decision = decide_dp_ep_wave(&self.catalog, &state.wave_scratch, stopped);
            if !stopped
                && decision == DpEpWaveDecision::Idle
                && self.catalog.is_dual_catalog()
                && all_idle
            {
                let reenter =
                    std::panic::catch_unwind(std::panic::AssertUnwindSafe(can_reenter_narrow));
                match reenter {
                    Ok(true) => {
                        self.mode
                            .store(ExecutionMode::Narrow as u8, Ordering::Release);
                        decision = DpEpWaveDecision::ReturnToNarrow;
                    }
                    Ok(false) => {}
                    Err(payload) => {
                        let err = crate::Error::execution(
                            crate::ExecutionError::Worker,
                            "DP-EP coordinator Wide -> Narrow re-entry callback panicked",
                        );
                        state.aborted.get_or_insert(err);
                        self.aborted.store(true, Ordering::Release);
                        state.wave_arrived = 0;
                        state.wave_decision = None;
                        let next_gen = generation.wrapping_add(1);
                        state.wave_generation = next_gen;
                        self.wave_gen_atomic.store(next_gen, Ordering::Release);
                        self.notify_sleepers(&state);
                        drop(state);
                        std::panic::resume_unwind(payload);
                    }
                }
            }
            let epoch = state.wake_epoch;
            let rank_wave = decision.for_rank(rank);
            state.wave_decision = Some((epoch, decision));
            state.wave_arrived = 0;
            let next_gen = generation.wrapping_add(1);
            state.wave_generation = next_gen;
            self.wave_gen_atomic.store(next_gen, Ordering::Release);
            self.notify_sleepers(&state);
            return Ok((epoch, rank_wave));
        }
        self.wave_waiters.fetch_add(1, Ordering::Relaxed);
        let state = self.wait_for_generation(state, &self.wave_gen_atomic, generation, |s| {
            s.wave_generation
        });
        let result = if let Some(err) = &state.aborted {
            Err(err.clone())
        } else {
            let (epoch, decision) = state.wave_decision.as_ref().unwrap();
            Ok((*epoch, decision.for_rank(rank)))
        };
        self.wave_waiters.fetch_sub(1, Ordering::Relaxed);
        result
    }

    fn fail_narrow_cycle(&self, state: &mut CoordState, generation: u64, message: String) -> Error {
        let err = crate::Error::execution(crate::ExecutionError::State, message);
        state.aborted.get_or_insert_with(|| err.clone());
        self.aborted.store(true, Ordering::Release);
        state.narrow_arrived = 0;
        state.narrow_decision = None;
        let next_gen = generation.wrapping_add(1);
        state.narrow_generation = next_gen;
        self.narrow_gen_atomic.store(next_gen, Ordering::Release);
        self.notify_sleepers(state);
        err
    }

    /// Synchronizes all `W` ranks at a dual-catalog Narrow-mode cycle boundary.
    pub fn agree_narrow_cycle(
        &self,
        rank: usize,
        status: NarrowRankStatus,
        stop: &AtomicBool,
        on_leader: impl FnOnce(
            NarrowSurvivingCounts,
            NarrowCancelMasks,
            Option<NarrowPressureAction>,
            bool,
            NarrowStep,
        ) -> NarrowCycleDecision,
    ) -> Result<(u64, NarrowCycleDecision)> {
        if rank >= self.catalog.world_size {
            return Err("DP-EP rank index out of range".into());
        }
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(err) = &state.aborted {
            return Err(err.clone());
        }
        if state.narrow_statuses[rank].is_some() {
            return Err(
                "DP-EP rank submitted duplicate narrow cycle status in one generation".into(),
            );
        }
        let generation = state.narrow_generation;
        state.narrow_statuses[rank] = Some(status);
        state.narrow_arrived += 1;
        if state.narrow_arrived == self.catalog.world_size {
            {
                let CoordState {
                    narrow_statuses,
                    narrow_statuses_scratch,
                    ..
                } = &mut *state;
                narrow_statuses_scratch.clear();
                for slot in narrow_statuses.iter_mut() {
                    narrow_statuses_scratch.push(slot.take().unwrap());
                }
            }
            let expected_counts = (
                state.narrow_statuses_scratch[0].active_count,
                state.narrow_statuses_scratch[0].parked_count,
                state.narrow_statuses_scratch[0].pending_count,
            );
            if let Some((bad_rank, bad_counts)) = state
                .narrow_statuses_scratch
                .iter()
                .enumerate()
                .find_map(|(r, s)| {
                    let c = (s.active_count, s.parked_count, s.pending_count);
                    (c != expected_counts).then_some((r, c))
                })
            {
                return Err(self.fail_narrow_cycle(
                    &mut state,
                    generation,
                    format!(
                        "DP-EP narrow rank {bad_rank} queue counts {bad_counts:?} diverged from rank 0 {expected_counts:?}",
                    ),
                ));
            }
            let expected_fingerprint = state.narrow_statuses_scratch[0].queue_fingerprint;
            if let Some((bad_rank, bad_fp)) = state
                .narrow_statuses_scratch
                .iter()
                .enumerate()
                .find_map(|(r, s)| {
                    (s.queue_fingerprint != expected_fingerprint)
                        .then_some((r, s.queue_fingerprint))
                })
            {
                return Err(self.fail_narrow_cycle(
                    &mut state,
                    generation,
                    format!(
                        "DP-EP narrow rank {bad_rank} queue fingerprint {bad_fp:#018x} diverged from rank 0 {expected_fingerprint:#018x}",
                    ),
                ));
            }
            let expected_newest_decode = state.narrow_statuses_scratch[0].newest_decode_slot;
            if let Some((bad_rank, bad_slot)) = state
                .narrow_statuses_scratch
                .iter()
                .enumerate()
                .find_map(|(r, s)| {
                    (s.newest_decode_slot != expected_newest_decode)
                        .then_some((r, s.newest_decode_slot))
                })
            {
                return Err(self.fail_narrow_cycle(
                    &mut state,
                    generation,
                    format!(
                        "DP-EP narrow rank {bad_rank} newest preemptable decode slot {bad_slot:?} diverged from rank 0 {expected_newest_decode:?}",
                    ),
                ));
            }
            let cancels = state
                .narrow_statuses_scratch
                .iter()
                .fold(NarrowCancelMasks::default(), |acc, s| acc.bit_or(&s.cancels));
            let pressure = state
                .narrow_statuses_scratch
                .iter()
                .fold(NarrowReservationPressure::default(), |acc, s| {
                    acc.bit_or(s.pressure)
                });
            let pressure_action = if !pressure.finish_early_mask.is_empty() {
                Some(NarrowPressureAction::FinishEarly(pressure.finish_early_mask))
            } else if pressure.starved {
                let Some(slot) = expected_newest_decode else {
                    return Err(self.fail_narrow_cycle(
                        &mut state,
                        generation,
                        "DP-EP narrow rank reported decode reservation starvation without a preemptable decode slot".into(),
                    ));
                };
                Some(NarrowPressureAction::PreemptSlot(slot))
            } else {
                None
            };
            let retry_deferred = state
                .narrow_statuses_scratch
                .iter()
                .any(|s| s.retry_deferred);
            let surviving = NarrowSurvivingCounts {
                active: expected_counts
                    .0
                    .saturating_sub(NarrowCancelMasks::count_words(&cancels.active)),
                parked: expected_counts
                    .1
                    .saturating_sub(NarrowCancelMasks::count_words(&cancels.parked)),
                pending: expected_counts
                    .2
                    .saturating_sub(NarrowCancelMasks::count_words(&cancels.pending)),
            };
            let rank0_step = state.narrow_statuses_scratch[0]
                .proposed_step
                .take()
                .unwrap_or(NarrowStep::Idle);
            state.narrow_statuses_scratch.clear();
            let decision = if stop.load(Ordering::Acquire) {
                NarrowCycleDecision::Stop
            } else {
                match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    on_leader(surviving, cancels, pressure_action, retry_deferred, rank0_step)
                })) {
                    Ok(decision) => decision,
                    Err(payload) => {
                        let err = crate::Error::execution(
                            crate::ExecutionError::Worker,
                            "DP-EP coordinator narrow cycle leader callback panicked",
                        );
                        state.aborted.get_or_insert(err);
                        self.aborted.store(true, Ordering::Release);
                        state.narrow_arrived = 0;
                        state.narrow_decision = None;
                        let next_gen = generation.wrapping_add(1);
                        state.narrow_generation = next_gen;
                        self.narrow_gen_atomic.store(next_gen, Ordering::Release);
                        self.notify_sleepers(&state);
                        drop(state);
                        std::panic::resume_unwind(payload);
                    }
                }
            };
            if matches!(decision, NarrowCycleDecision::TransitionToWide { .. }) {
                self.mode
                    .store(ExecutionMode::Wide as u8, Ordering::Release);
            }
            let epoch = state.wake_epoch;
            state.narrow_decision = Some((epoch, decision.clone()));
            state.narrow_arrived = 0;
            let next_gen = generation.wrapping_add(1);
            state.narrow_generation = next_gen;
            self.narrow_gen_atomic.store(next_gen, Ordering::Release);
            self.notify_sleepers(&state);
            return Ok((epoch, decision));
        }
        self.wave_waiters.fetch_add(1, Ordering::Relaxed);
        let state = self.wait_for_generation(state, &self.narrow_gen_atomic, generation, |s| {
            s.narrow_generation
        });
        let result = if let Some(err) = &state.aborted {
            Err(err.clone())
        } else {
            Ok(state.narrow_decision.clone().unwrap())
        };
        self.wave_waiters.fetch_sub(1, Ordering::Relaxed);
        result
    }

    /// Reaches unanimous cross-rank admission and prefix-cache consensus during Narrow mode.
    pub fn agree_narrow_prefix(
        &self,
        rank: usize,
        local: std::result::Result<Option<u64>, crate::Error>,
    ) -> Result<NarrowPrefixConsensus> {
        if rank >= self.catalog.world_size {
            return Err("DP-EP rank index out of range".into());
        }
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(err) = &state.aborted {
            return Err(err.clone());
        }
        if state.prefix_entries[rank].is_some() {
            return Err(
                "DP-EP rank submitted duplicate narrow prefix proposal in one generation".into(),
            );
        }
        let generation = state.prefix_generation;
        state.prefix_entries[rank] = Some(local);
        state.prefix_arrived += 1;
        if state.prefix_arrived == self.catalog.world_size {
            let consensus = {
                let CoordState {
                    prefix_entries,
                    prefix_entries_scratch,
                    ..
                } = &mut *state;
                prefix_entries_scratch.clear();
                for slot in prefix_entries.iter_mut() {
                    prefix_entries_scratch.push(slot.take().unwrap());
                }
                let fatal = prefix_entries_scratch.iter().find_map(|entry| match entry {
                    Err(err)
                        if !matches!(
                            err,
                            crate::Error::Admission(crate::AdmissionError::Capacity(_))
                        ) =>
                    {
                        Some(err.clone())
                    }
                    _ => None,
                });
                let consensus = if let Some(err) = fatal {
                    NarrowPrefixConsensus::Rejected(err)
                } else if prefix_entries_scratch.iter().any(Result::is_err) {
                    NarrowPrefixConsensus::CapacityDeferred
                } else {
                    let first = prefix_entries_scratch
                        .first()
                        .and_then(|e| e.as_ref().ok().copied().flatten());
                    let use_prefix = first.is_some_and(|len| {
                        len > 0
                            && prefix_entries_scratch
                                .iter()
                                .all(|e| matches!(e, Ok(Some(consumed)) if *consumed == len))
                    });
                    NarrowPrefixConsensus::Admit { use_prefix }
                };
                prefix_entries_scratch.clear();
                consensus
            };
            state.prefix_consensus = Some(consensus.clone());
            state.prefix_arrived = 0;
            state.prefix_generation = generation.wrapping_add(1);
            self.notify_sleepers(&state);
            return Ok(consensus);
        }
        loop {
            if let Some(err) = &state.aborted {
                return Err(err.clone());
            }
            if state.prefix_generation != generation {
                return Ok(state.prefix_consensus.clone().unwrap());
            }
            state = self.condvar_wait(state);
        }
    }

    /// Reaches unanimous cross-rank agreement on committed `(slot, is_restore, consumed_tokens)`
    /// after local scheduler reservation during Narrow admission.
    #[cfg_attr(not(feature = "server"), allow(dead_code))]
    pub fn agree_narrow_commit(
        &self,
        rank: usize,
        local: std::result::Result<NarrowCommittedAdmission, crate::Error>,
    ) -> Result<NarrowCommitConsensus> {
        if rank >= self.catalog.world_size {
            return Err("DP-EP rank index out of range".into());
        }
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(err) = &state.aborted {
            return Err(err.clone());
        }
        if state.commit_entries[rank].is_some() {
            return Err(
                "DP-EP rank submitted duplicate narrow commit status in one generation".into(),
            );
        }
        let generation = state.commit_generation;
        state.commit_entries[rank] = Some(local);
        state.commit_arrived += 1;
        if state.commit_arrived == self.catalog.world_size {
            let consensus = {
                let CoordState {
                    commit_entries,
                    commit_entries_scratch,
                    ..
                } = &mut *state;
                commit_entries_scratch.clear();
                for slot in commit_entries.iter_mut() {
                    commit_entries_scratch.push(slot.take().unwrap());
                }
                let fatal = commit_entries_scratch.iter().find_map(|entry| match entry {
                    Err(err)
                        if !matches!(
                            err,
                            crate::Error::Admission(crate::AdmissionError::Capacity(_))
                        ) =>
                    {
                        Some(err.clone())
                    }
                    _ => None,
                });
                let consensus = if let Some(err) = fatal {
                    NarrowCommitConsensus::Rejected(err)
                } else if commit_entries_scratch.iter().any(Result::is_err) {
                    NarrowCommitConsensus::CapacityDeferred
                } else {
                    let first = *commit_entries_scratch[0].as_ref().unwrap();
                    if let Some((bad_rank, bad)) = commit_entries_scratch
                        .iter()
                        .enumerate()
                        .skip(1)
                        .find_map(|(r, e)| {
                            e.as_ref()
                                .ok()
                                .filter(|c| c.slot != first.slot)
                                .map(|c| (r, *c))
                        })
                    {
                        NarrowCommitConsensus::Diverged(format!(
                            "DP-EP narrow rank {bad_rank} committed slot {} instead of rank 0 slot {}",
                            bad.slot, first.slot
                        ))
                    } else if commit_entries_scratch.iter().skip(1).any(|e| {
                        let c = e.as_ref().unwrap();
                        c.is_restore != first.is_restore
                            || c.consumed_tokens != first.consumed_tokens
                    }) {
                        NarrowCommitConsensus::RetryCold
                    } else {
                        NarrowCommitConsensus::Committed(first)
                    }
                };
                commit_entries_scratch.clear();
                consensus
            };
            state.commit_consensus = Some(consensus.clone());
            state.commit_arrived = 0;
            state.commit_generation = generation.wrapping_add(1);
            self.notify_sleepers(&state);
            return Ok(consensus);
        }
        loop {
            if let Some(err) = &state.aborted {
                return Err(err.clone());
            }
            if state.commit_generation != generation {
                return Ok(state.commit_consensus.clone().unwrap());
            }
            state = self.condvar_wait(state);
        }
    }

    /// Confirms all `W` ranks completed pre-submit staging for a lockstep Narrow step before any
    /// rank submits to its backend.
    #[cfg_attr(not(feature = "server"), allow(dead_code))]
    pub fn agree_narrow_prepare(&self, rank: usize, local: Result<()>) -> Result<()> {
        if rank >= self.catalog.world_size {
            return Err("DP-EP rank index out of range".into());
        }
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(err) = &state.aborted {
            return Err(err.clone());
        }
        if state.prepare_arrived_ranks[rank] {
            return Err(
                "DP-EP rank submitted duplicate narrow prepare status in one generation".into(),
            );
        }
        let generation = state.prepare_generation;
        if let Err(err) = local {
            state.aborted.get_or_insert_with(|| err.clone());
            self.aborted.store(true, Ordering::Release);
            state.prepare_arrived = 0;
            state.prepare_arrived_ranks.fill(false);
            let next_gen = generation.wrapping_add(1);
            state.prepare_generation = next_gen;
            self.prepare_gen_atomic.store(next_gen, Ordering::Release);
            self.notify_sleepers(&state);
            return Err(err);
        }
        state.prepare_arrived_ranks[rank] = true;
        state.prepare_arrived += 1;
        if state.prepare_arrived == self.catalog.world_size {
            state.prepare_arrived = 0;
            state.prepare_arrived_ranks.fill(false);
            let next_gen = generation.wrapping_add(1);
            state.prepare_generation = next_gen;
            self.prepare_gen_atomic.store(next_gen, Ordering::Release);
            self.notify_sleepers(&state);
            return Ok(());
        }
        self.wait_for_generation_unit(state, &self.prepare_gen_atomic, generation, |s| {
            s.prepare_generation
        })
    }

    /// Cooperatively waits after an `Idle` wave until either `wake_epoch` advances
    /// (new request arrival or shutdown), the coordinator aborts, or `timeout` elapses.
    pub fn wait_idle(&self, seen_epoch: u64, stop: &AtomicBool, timeout: Duration) -> Result<()> {
        let state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(err) = &state.aborted {
            return Err(err.clone());
        }
        if state.wake_epoch != seen_epoch || stop.load(Ordering::Acquire) {
            return Ok(());
        }
        let state = self.condvar_wait_timeout(state, timeout);
        if let Some(err) = &state.aborted {
            return Err(err.clone());
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::execution::{GraphDescriptor, SamplingMode};

    fn graph(
        name: &str,
        kind: GraphKind,
        batch: usize,
        tokens: usize,
        packed: usize,
        drafts: usize,
    ) -> GraphDescriptor {
        GraphDescriptor {
            name: name.into(),
            kind,
            sampling_mode: SamplingMode::General,
            handle: 1,
            batch_capacity: batch,
            token_capacity: tokens,
            prefill_capacity: 0,
            packed_token_capacity: packed,
            draft_tokens: drafts,
            confidence_width: 0,
            estimated_duration_ns: 1000,
            input_bindings: Vec::new(),
            tuned_bindings: Vec::new(),
        }
    }

    fn dp_ep_manifest() -> ExecutionManifest {
        ExecutionManifest {
            abi_version: 6,
            context: 1,
            device: 0,
            max_active: 4,
            graphs: vec![
                graph("init", GraphKind::Init, 1, 1, 0, 0),
                graph("prefill256", GraphKind::Prefill, 1, 256, 0, 0),
                graph("terminal_prefill256", GraphKind::TerminalPrefill, 1, 256, 0, 0),
                graph("prefill4096", GraphKind::Prefill, 1, 4096, 0, 0),
                graph("terminal_prefill4096", GraphKind::TerminalPrefill, 1, 4096, 0, 0),
                graph("prefill8192", GraphKind::Prefill, 1, 8192, 0, 0),
                graph("terminal_prefill8192", GraphKind::TerminalPrefill, 1, 8192, 0, 0),
                graph("speculative1x1", GraphKind::Speculative, 1, 1, 1, 0),
                graph("speculative4x1", GraphKind::Speculative, 4, 1, 4, 0),
                graph("speculative1x8", GraphKind::Speculative, 1, 8, 8, 7),
                graph("speculative4x8", GraphKind::Speculative, 4, 8, 32, 7),
                graph("packed_prefill4x256", GraphKind::TerminalPrefill, 4, 256, 256, 0),
            ],
            peer_copy_graphs: Vec::new(),
            tuning_graphs: Vec::new(),
            buffers: Vec::new(),
            input_frame_bytes: 0,
            async_transfer_channels: 0,
            queued_upload_module: None,
            completion_token_capacity: 8,
            cache: None,
            collectives: None,
            async_transfers: None,
            engram: None,
            offload: None,
            persistent_workers: Vec::new(),
        }
    }

    #[test]
    fn dp_ep_catalog_classifies_zero_live_anchors_and_single_strip() {
        let manifest = dp_ep_manifest();
        let catalog = DpEpCatalog::from_manifest(
            &manifest,
            ParallelismContract::DpEp {
                world_size: 4,
                ep_hetero_recv_tokens: 8192,
                ep_max_local_tokens: 4096,
                dp_ep_narrow_max_fleet_concurrency: 0,
            },
        )
        .unwrap();
        assert_eq!(catalog.zero_live_full_main, Some(7)); // speculative1x1
        assert_eq!(catalog.zero_live_encoder, Some(1)); // prefill256
        assert!(!catalog.has_standalone_packed_prefill);
        assert!(catalog.graph(4).single_strip); // 4096 <= 4096
        assert!(!catalog.graph(6).single_strip); // 8192 > 4096
        assert!(catalog.graph(11).packed_prefill);
        assert_eq!(catalog.smallest_width_one_for(1), Some(7));
        assert_eq!(catalog.smallest_width_one_for(3), Some(8));

        // Smaller declared strip capacity (2048) reclassifies 4096 as multi-strip.
        let narrow_strip = DpEpCatalog::from_manifest(
            &manifest,
            ParallelismContract::DpEp {
                world_size: 4,
                ep_hetero_recv_tokens: 8192,
                ep_max_local_tokens: 2048,
                dp_ep_narrow_max_fleet_concurrency: 0,
            },
        )
        .unwrap();
        assert!(narrow_strip.graph(2).single_strip); // 256 <= 2048
        assert!(!narrow_strip.graph(4).single_strip); // 4096 > 2048
        assert_eq!(narrow_strip.zero_live_full_main, Some(7));
        assert_eq!(narrow_strip.zero_live_encoder, Some(1));

        // Undeclared strip capacity (0) fails closed: no single-strip graphs or hetero anchors.
        let undeclared = DpEpCatalog::from_manifest(
            &manifest,
            ParallelismContract::DpEp {
                world_size: 4,
                ep_hetero_recv_tokens: 8192,
                ep_max_local_tokens: 0,
                dp_ep_narrow_max_fleet_concurrency: 0,
            },
        )
        .unwrap();
        assert!(undeclared.graphs.iter().all(|g| !g.single_strip));
        assert_eq!(undeclared.zero_live_full_main, None);
        assert_eq!(undeclared.zero_live_encoder, None);
    }

    #[test]
    fn router_preserves_prefix_affinity_until_skew_threshold_and_releases_on_drop() {
        let router = Arc::new(DpRouter::new(4, 64));
        let prefix = vec![10u32, 20, 30, 40];
        let (r0, g0) = router.route(&prefix);
        let (r1, g1) = router.route(&prefix);
        let (r2, g2) = router.route(&prefix);
        assert_eq!((r0, r1, r2), (r0, r0, r0));
        // Fourth identical request exceeds ROUTER_MAX_SKEW (= 2) -> spills to least-loaded peer.
        let (r3, g3) = router.route(&prefix);
        assert_ne!(r3, r0);
        drop((g0, g1, g2, g3));
        assert_eq!(router.loads(), vec![0, 0, 0, 0]);

        // Group routing reserves all items on one rank and releases each guard independently.
        let (rg, mut guards) = router.route_group(&prefix, 3);
        assert_eq!(router.loads()[rg], 3);
        guards.pop();
        assert_eq!(router.loads()[rg], 2);
        drop(guards);
        assert_eq!(router.loads(), vec![0, 0, 0, 0]);
    }

    #[test]
    fn router_spill_path_respects_cap_with_headroom_and_balances_past_saturation() {
        let cap = 4usize;
        let router = Arc::new(DpRouter::new(4, cap));
        let prefix = vec![99u32, 88, 77, 66];
        let (preferred, probe) = router.route(&prefix);
        drop(probe);

        // Preload preferred rank up to the cap while peers retain headroom (0, 0, 0).
        // Spill path must stay within `cap` on every rank for both single and group routes.
        let mut held = Vec::new();
        let (r_fill, g_fill) = router.route_group(&prefix, cap);
        assert_eq!(r_fill, preferred);
        held.extend(g_fill);
        let (r_spill_single, g_spill_single) = router.route(&prefix);
        assert_ne!(r_spill_single, preferred);
        assert!(router.loads().iter().all(|&load| load <= cap));
        held.push(g_spill_single);
        // Same-prefix group fits on warm `r_spill_single` (1 + 2 = 3 <= cap); a subsequent
        // 2-item group exceeds both warm ranks' capacity and spills to a third idle peer.
        let (r_spill_group, g_spill_group) = router.route_group(&prefix, 2);
        assert_ne!(r_spill_group, preferred);
        assert!(router.loads().iter().all(|&load| load <= cap));
        held.extend(g_spill_group);
        let (r_spill_third, g_spill_third) = router.route_group(&prefix, 2);
        assert_ne!(r_spill_third, preferred);
        assert_ne!(r_spill_third, r_spill_single);
        assert!(router.loads().iter().all(|&load| load <= cap));
        held.extend(g_spill_third);
        drop(held);
        assert_eq!(router.loads(), vec![0, 0, 0, 0]);

        // Saturate all four ranks evenly at [4, 4, 4, 4]. ModelRuntime intentionally allows
        // queuing past fleet_slots up to ingress queue_capacity; verify the spill fallback
        // spreads follow-on multi-item groups and single requests across least-loaded ranks
        // instead of piling repeatedly onto `preferred`.
        let mut sat = Vec::new();
        for _ in 0..4 {
            let (_, g) = router.route_group(&prefix, cap);
            sat.extend(g);
        }
        assert_eq!(router.loads(), vec![cap, cap, cap, cap]);

        let mut overflow_ranks = Vec::new();
        for _ in 0..4 {
            let (r, g) = router.route_group(&prefix, 2);
            overflow_ranks.push(r);
            sat.extend(g);
        }
        overflow_ranks.sort_unstable();
        assert_eq!(overflow_ranks, vec![0, 1, 2, 3]);
        assert_eq!(router.loads(), vec![cap + 2; 4]);

        let (r_next_a, ga) = router.route(&prefix);
        let (r_next_b, gb) = router.route(&prefix);
        assert_ne!(r_next_a, r_next_b);
        sat.push(ga);
        sat.push(gb);
        drop(sat);
        assert_eq!(router.loads(), vec![0, 0, 0, 0]);
    }

    #[test]
    fn router_tracks_deep_multi_turn_prefix_and_balances_shared_system_prompt_without_skew() {
        let router = Arc::new(DpRouter::new(4, 64));
        let system_prompt: Vec<u32> = (1000u32..1256).collect(); // 256 shared leading tokens

        // 1. After Narrow-mode warmup (`route_replicated`), 64 distinct Turn-0 prompts sharing
        //    the identical 256-token system prompt must balance with ZERO skew ([16, 16, 16, 16])
        //    instead of piling +ROUTER_MAX_SKEW onto one colliding rank.
        let (_, warm_guard) = router.route_replicated(&system_prompt);
        drop(warm_guard);
        let mut turn0_prompts = Vec::new();
        let mut turn0_ranks = Vec::new();
        let mut turn0_guards = Vec::new();
        for conv in 0u32..64 {
            let mut prompt = system_prompt.clone();
            prompt.extend((0u32..128).map(|i| 50_000 + conv * 1000 + i));
            let (rank, guard) = router.route(&prompt);
            turn0_prompts.push(prompt);
            turn0_ranks.push(rank);
            turn0_guards.push(guard);
        }
        assert_eq!(router.loads(), vec![16, 16, 16, 16]);
        drop(turn0_guards);
        assert_eq!(router.loads(), vec![0, 0, 0, 0]);

        // 2. Same check at C128 (32 per rank): zero skew across all 4 ranks.
        let mut c128_guards = Vec::new();
        for conv in 100u32..228 {
            let mut prompt = system_prompt.clone();
            prompt.extend((0u32..128).map(|i| 200_000 + conv * 1000 + i));
            let (_, guard) = router.route(&prompt);
            c128_guards.push(guard);
        }
        assert_eq!(router.loads(), vec![32, 32, 32, 32]);
        drop(c128_guards);

        // 3. Multi-turn continuations (Turn 1 extends each Turn-0 prompt beyond its unique
        //    64-token block boundary) must route 100% back to the exact Turn-0 owner rank.
        let mut turn1_hits = 0usize;
        let mut turn1_guards = Vec::new();
        for (conv, (base_prompt, &expected_rank)) in
            turn0_prompts.iter().zip(&turn0_ranks).enumerate()
        {
            let mut turn1 = base_prompt.clone();
            turn1.extend((0u32..128).map(|i| 900_000 + (conv as u32) * 1000 + i));
            let (rank, guard) = router.route(&turn1);
            if rank == expected_rank {
                turn1_hits += 1;
            }
            turn1_guards.push(guard);
        }
        assert_eq!(turn1_hits, 64, "all 64 multi-turn continuations must hit their Turn-0 rank");
        assert_eq!(router.loads(), vec![16, 16, 16, 16]);
        drop(turn1_guards);

        // 4. Cold-start (no replicated warmup) burst of 64 distinct prompts sharing a 256-token
        //    system prompt still converges to exact [16, 16, 16, 16] balance once all ranks warm.
        let cold_router = Arc::new(DpRouter::new(4, 64));
        let mut cold_guards = Vec::new();
        for conv in 0u32..64 {
            let mut prompt = system_prompt.clone();
            prompt.extend((0u32..128).map(|i| 500_000 + conv * 1000 + i));
            let (_, guard) = cold_router.route(&prompt);
            cold_guards.push(guard);
        }
        assert_eq!(cold_router.loads(), vec![16, 16, 16, 16]);
        drop(cold_guards);

        // 5. C512 (128 lanes/rank) shared-system-prompt burst balances [128, 128, 128, 128]
        //    with zero skew and retains 512/512 Turn-1 multi-turn rank affinity.
        let c512_router = Arc::new(DpRouter::new(4, 128));
        let (_, c512_warm) = c512_router.route_group_replicated(&system_prompt, 2);
        drop(c512_warm);
        let mut c512_prompts = Vec::with_capacity(512);
        let mut c512_ranks = Vec::with_capacity(512);
        let mut c512_guards = Vec::with_capacity(512);
        for conv in 0u32..512 {
            let mut prompt = system_prompt.clone();
            prompt.extend((0u32..128).map(|i| 1_500_000 + conv * 1000 + i));
            let (rank, guard) = c512_router.route(&prompt);
            c512_prompts.push(prompt);
            c512_ranks.push(rank);
            c512_guards.push(guard);
        }
        assert_eq!(c512_router.loads(), vec![128, 128, 128, 128]);
        drop(c512_guards);
        let mut c512_turn1_hits = 0usize;
        let mut c512_turn1_guards = Vec::with_capacity(512);
        for (conv, (base_prompt, &expected_rank)) in
            c512_prompts.iter().zip(&c512_ranks).enumerate()
        {
            let mut turn1 = base_prompt.clone();
            turn1.extend((0u32..128).map(|i| 2_500_000 + (conv as u32) * 1000 + i));
            let (rank, guard) = c512_router.route(&turn1);
            if rank == expected_rank {
                c512_turn1_hits += 1;
            }
            c512_turn1_guards.push(guard);
        }
        assert_eq!(c512_turn1_hits, 512);
        assert_eq!(c512_router.loads(), vec![128, 128, 128, 128]);
        drop(c512_turn1_guards);

        // 6. Directory stays strictly bounded under eviction when exceeding configured cap.
        let bounded = Arc::new(DpRouter::with_directory_cap(4, 64, Vec::new(), 4_096));
        for i in 0u32..1_500 {
            let prompt: Vec<u32> = (0u32..256).map(|j| i * 1024 + j).collect();
            let (_, g) = bounded.route(&prompt);
            drop(g);
        }
        assert!(
            bounded.directory_len() <= 4_096,
            "directory_len={} exceeded cap 4096",
            bounded.directory_len(),
        );

        // 7. High-concurrency C256/C512 routing preserves warm prefix affinity across +/-8 lane
        //    jitter inside the same decode bucket, avoids tripping a top-tier B=64 -> B=128 cliff
        //    when peers have headroom in B=64, and retains 512 concurrent 20k-token sessions
        //    without directory eviction.
        let wide_buckets = vec![1, 2, 4, 8, 16, 24, 32, 64, 96, 128];
        let high_router = Arc::new(DpRouter::with_batch_capacities(4, 128, wide_buckets));
        let mut warm_prompts = Vec::with_capacity(200);
        let mut warm_owners = Vec::with_capacity(200);
        let mut held_guards = Vec::new();
        // Warm 200 distinct sessions balanced [50, 50, 50, 50] (fleet_bucket = 64).
        for conv in 0u32..200 {
            let prompt: Vec<u32> = (0u32..128).map(|i| 10_000_000 + conv * 1000 + i).collect();
            let (rank, guard) = high_router.route(&prompt);
            warm_prompts.push(prompt);
            warm_owners.push(rank);
            held_guards.push(guard);
        }
        assert_eq!(high_router.loads(), vec![50, 50, 50, 50]);
        // Pick one rank (say rank 0), release 8 guards on peers so loads become [50, 42, 50, 50]
        // (skew = 8 > old ROUTER_MAX_SKEW=2, still well within B=64 and dynamic skew=10).
        let mut released_r1 = 0usize;
        let mut kept = Vec::new();
        for g in held_guards {
            if g.rank == 1 && released_r1 < 8 {
                released_r1 += 1;
                drop(g);
            } else {
                kept.push(g);
            }
        }
        assert_eq!(high_router.loads()[0], 50);
        assert_eq!(high_router.loads()[1], 42);
        // Continuation of a rank-0 session must STILL hit rank 0 despite +8 skew.
        let r0_idx = warm_owners.iter().position(|&r| r == 0).unwrap();
        let mut r0_turn2 = warm_prompts[r0_idx].clone();
        r0_turn2.extend(0u32..64);
        let (r0_hit, g_r0_hit) = high_router.route(&r0_turn2);
        assert_eq!(r0_hit, 0, "high-load continuation must preserve affinity under +8 skew");
        kept.push(g_r0_hit);

        // Now bring the fleet to C256 near the B=64 ceiling ([64, 60, 62, 62]) where rank 0
        // sits at exactly 64 while rank 1 has headroom in B=64 (60 < 64) and skew (4 <= 15)
        // would otherwise allow affinity. Bucket-cliff protection must spill rank 0's continuation
        // to a peer inside B=64 instead of widening the fleet to B=128.
        drop(kept);
        let mut cliff_guards = Vec::new();
        for conv in 0u32..248 {
            let prompt: Vec<u32> = (0u32..128).map(|i| 20_000_000 + conv * 1000 + i).collect();
            let (_, g) = high_router.route(&prompt);
            cliff_guards.push(g);
        }
        assert_eq!(high_router.loads(), vec![62, 62, 62, 62]);
        // Route two continuations onto rank 0 to put rank 0 at exactly 64 while peers stay at 62.
        for extra in 0u32..2 {
            let mut p = warm_prompts[r0_idx].clone();
            p.push(1000 + extra);
            let (r, g) = high_router.route(&p);
            assert_eq!(r, 0);
            cliff_guards.push(g);
        }
        assert_eq!(high_router.loads(), vec![64, 62, 62, 62]);
        let (cliff_rank, g_cliff) = high_router.route(&r0_turn2);
        assert_ne!(
            cliff_rank, 0,
            "router must avoid crossing B=64 -> B=128 cliff when peers fit in B=64"
        );
        cliff_guards.push(g_cliff);
        drop(cliff_guards);

        // Also guard C64 (`B=16 -> B=24`) on a 128-slot/rank package: loads [16, 14, 14, 14]
        // must spill a rank-0 continuation to a peer inside B=16 instead of triggering B=24.
        // Pick a fresh rank-0 session whose prefix was not re-homed by the B=64 spill above.
        let r0_c64_idx = warm_owners
            .iter()
            .enumerate()
            .find_map(|(i, &r)| (r == 0 && i != r0_idx).then_some(i))
            .unwrap();
        let mut r0_c64_turn2 = warm_prompts[r0_c64_idx].clone();
        r0_c64_turn2.extend(0u32..64);
        let mut c64_guards = Vec::new();
        for conv in 0u32..56 {
            let prompt: Vec<u32> = (0u32..128).map(|i| 30_000_000 + conv * 1000 + i).collect();
            let (_, g) = high_router.route(&prompt);
            c64_guards.push(g);
        }
        assert_eq!(high_router.loads(), vec![14, 14, 14, 14]);
        for extra in 0u32..2 {
            let mut p = warm_prompts[r0_c64_idx].clone();
            p.push(2000 + extra);
            let (r, g) = high_router.route(&p);
            assert_eq!(r, 0);
            c64_guards.push(g);
        }
        assert_eq!(high_router.loads(), vec![16, 14, 14, 14]);
        let (c64_cliff_rank, g_c64_cliff) = high_router.route(&r0_c64_turn2);
        assert_ne!(
            c64_cliff_rank, 0,
            "router must avoid crossing C64 B=16 -> B=24 cliff on 128-slot/rank packages"
        );
        c64_guards.push(g_c64_cliff);
        drop(c64_guards);

        // 512 simultaneous 20k-token sessions must fit well under ROUTER_MAX_DIRECTORY_ENTRIES
        // at full 64-token stride without eviction, and a Turn-0 prompt ending in an odd
        // 64-token block above 1024 past a 4-rank-shared even system preamble (e.g. shared
        // 17,792 = 278*64, unique Turn-0 ending at 17,915 covering 17,856 = 279*64) must pin
        // Turn 1 back to the Turn-0 rank even when a peer has slightly lower load.
        let deep_router = Arc::new(DpRouter::new(4, 128));
        for conv in 0u32..512 {
            let prompt: Vec<u32> = (0u32..20_000).map(|i| conv * 100_000 + i).collect();
            let (_, g) = deep_router.route(&prompt);
            drop(g);
        }
        assert!(
            deep_router.directory_len() < ROUTER_MAX_DIRECTORY_ENTRIES,
            "512 20k-token sessions ({} entries) must fit without eviction (< {})",
            deep_router.directory_len(),
            ROUTER_MAX_DIRECTORY_ENTRIES,
        );

        let odd_router = Arc::new(DpRouter::new(4, 128));
        let shared_preamble: Vec<u32> = (1u32..=17_797).collect();
        // Seed the shared 17,797-token preamble (even block 17,792 = 278 * 64) on all 4 ranks.
        let mut seed_guards = Vec::new();
        for r in 0u32..4 {
            let mut p = shared_preamble.clone();
            p.extend((0u32..32).map(|i| 900_000 + r * 100 + i));
            let (_, g) = odd_router.route(&p);
            seed_guards.push(g);
        }
        drop(seed_guards);
        // Route Turn 0 ending at 17,915 tokens (past odd block 17,856 = 279 * 64, before 17,920).
        let mut turn0_odd = shared_preamble.clone();
        turn0_odd.extend((0u32..118).map(|i| 5_000_000 + i));
        assert_eq!(turn0_odd.len(), 17_915);
        let (owner_rank, g_turn0) = odd_router.route(&turn0_odd);
        // Keep owner_rank slightly busier (+1 load) than peers so a fallback to the 4-rank-shared
        // 17,792 entry would misroute Turn 1 onto a peer instead of owner_rank.
        let mut turn1_odd = turn0_odd.clone();
        turn1_odd.extend((0u32..713).map(|i| 6_000_000 + i));
        assert_eq!(turn1_odd.len(), 18_628);
        let (turn1_rank, g_turn1) = odd_router.route(&turn1_odd);
        assert_eq!(
            turn1_rank, owner_rank,
            "Turn 1 past odd 64-token boundary (17,856) must preserve Turn-0 rank affinity"
        );
        drop((g_turn0, g_turn1));
    }

    #[test]
    fn router_preserves_deep_unique_prefix_across_bucket_cliffs_by_scaled_gain() {
        let wide_buckets = vec![1, 2, 4, 6, 8, 12, 16, 24, 32, 64, 96, 128];
        let router = Arc::new(DpRouter::with_batch_capacities(4, 128, wide_buckets));
        let shared_preamble: Vec<u32> = (1u32..=2_048).collect();

        // Warm the 2,048-token shared preamble across all 4 ranks.
        let (_, warm_guard) = router.route_replicated(&shared_preamble);
        drop(warm_guard);

        // Warm one medium (1,536 unique tok) and one deep (4,608 unique tok) conversation.
        let mut med_conv = shared_preamble.clone();
        med_conv.extend((0u32..1_536).map(|i| 200_000 + i));
        let (med_owner, g_med) = router.route(&med_conv);
        drop(g_med);

        let mut deep_conv = shared_preamble.clone();
        deep_conv.extend((0u32..4_608).map(|i| 300_000 + i));
        let (deep_owner, g_deep) = router.route(&deep_conv);
        drop(g_deep);

        // Case 1: C256 (`B=64 -> B=96`, required gain = 1,024 tokens).
        // Put `med_owner` at exactly 64 while peers sit at 62/63 (`guard_bucket_cliff = true`).
        let mut guards = Vec::new();
        for idx in 0u32..252 {
            let mut p = shared_preamble.clone();
            p.extend((0u32..64).map(|i| 1_000_000 + idx * 100 + i));
            let (_, g) = router.route(&p);
            guards.push(g);
        }
        assert_eq!(router.loads(), vec![63, 63, 63, 63]);
        // Push `med_owner` to 64 and release one slot on a peer so loads have 64 vs 62.
        let mut bump_med = med_conv.clone();
        bump_med.push(99);
        let (r_bump, g_bump) = router.route(&bump_med);
        assert_eq!(r_bump, med_owner);
        guards.push(g_bump);
        assert_eq!(router.loads()[med_owner], 64);

        // A continuation saving 1,536 unique tokens (>= 1,024) must stay on `med_owner`.
        let mut med_next = med_conv.clone();
        med_next.extend(0u32..128);
        let (r_hit, g_hit) = router.route(&med_next);
        assert_eq!(
            r_hit, med_owner,
            "deep continuation (1,536 unique tokens) must bypass B=64 -> B=96 cliff"
        );
        drop(g_hit);

        // Short unique tail (256 tokens < 1,024) on `med_owner` must still spill inside B=64.
        let mut short_conv = shared_preamble.clone();
        short_conv.extend((0u32..256).map(|i| 400_000 + i));
        drop(guards);
        let (short_owner, g_short) = router.route(&short_conv);
        drop(g_short);
        let mut c256_guards = Vec::new();
        for idx in 0u32..252 {
            let mut p = shared_preamble.clone();
            p.extend((0u32..64).map(|i| 2_000_000 + idx * 100 + i));
            let (_, g) = router.route(&p);
            c256_guards.push(g);
        }
        let mut bump_short = short_conv.clone();
        bump_short.push(77);
        let (r_sb, g_sb) = router.route(&bump_short);
        assert_eq!(r_sb, short_owner);
        c256_guards.push(g_sb);
        assert_eq!(router.loads()[short_owner], 64);
        let mut short_next = short_conv.clone();
        short_next.extend(0u32..64);
        let (r_spill, g_spill) = router.route(&short_next);
        assert_ne!(
            r_spill, short_owner,
            "short unique tail (256 tokens < 1,024) must still honor B=64 -> B=96 bucket cliff"
        );
        drop(g_spill);
        drop(c256_guards);

        // Case 2: C128 (`B=32 -> B=64` 2x jump, required gain = 4,096 tokens).
        // `med_conv` (1,536 < 4,096) spills to stay in B=32, while `deep_conv` (4,608 >= 4,096)
        // stays on `deep_owner`.
        let mut c128_guards = Vec::new();
        for idx in 0u32..124 {
            let mut p = shared_preamble.clone();
            p.extend((0u32..64).map(|i| 3_000_000 + idx * 100 + i));
            let (_, g) = router.route(&p);
            c128_guards.push(g);
        }
        assert_eq!(router.loads(), vec![31, 31, 31, 31]);
        // Push both `med_owner` and `deep_owner` to 32 (if distinct; handle same owner too).
        let mut bm = med_conv.clone();
        bm.push(55);
        let (rm, gm) = router.route(&bm);
        assert_eq!(rm, med_owner);
        c128_guards.push(gm);
        if deep_owner != med_owner {
            let mut bd = deep_conv.clone();
            bd.push(55);
            let (rd, gd) = router.route(&bd);
            assert_eq!(rd, deep_owner);
            c128_guards.push(gd);
        }
        assert_eq!(router.loads()[med_owner], 32);
        assert_eq!(router.loads()[deep_owner], 32);

        let mut med_c128 = med_conv.clone();
        med_c128.extend(0u32..64);
        let (r_med_c128, g_med_c128) = router.route(&med_c128);
        assert_ne!(
            r_med_c128, med_owner,
            "1,536-token unique prefix (< 4,096) must not trip 2x B=32 -> B=64 cliff"
        );
        drop(g_med_c128);

        let mut deep_c128 = deep_conv.clone();
        deep_c128.extend(0u32..64);
        let (r_deep_c128, g_deep_c128) = router.route(&deep_c128);
        assert_eq!(
            r_deep_c128, deep_owner,
            "4,608-token unique prefix (>= 4,096) must preserve affinity across B=32 -> B=64 cliff"
        );
        drop(g_deep_c128);
        drop(c128_guards);
    }

    #[test]
    fn router_queues_deep_prefix_at_saturated_top_bucket_within_bounded_slack() {
        let wide_buckets = vec![1, 2, 4, 6, 8, 12, 16, 24, 32, 64, 96, 128];
        let router = Arc::new(DpRouter::with_batch_capacities(4, 128, wide_buckets));
        let shared_preamble: Vec<u32> = (1u32..=2_048).collect();

        // Warm preamble on all 4 ranks.
        let (_, warm_guard) = router.route_replicated(&shared_preamble);
        drop(warm_guard);

        // Warm one deep conversation (1,024 unique tok) and one short conversation (192 unique tok).
        let mut deep_conv = shared_preamble.clone();
        deep_conv.extend((0u32..1_024).map(|i| 500_000 + i));
        let (deep_owner, g0) = router.route(&deep_conv);
        drop(g0);

        let mut short_conv = shared_preamble.clone();
        short_conv.extend((0u32..192).map(|i| 600_000 + i));
        let (short_owner, g1) = router.route(&short_conv);
        drop(g1);

        // Fill all 4 ranks to [128, 128, 128, 128], then free 1 slot on a peer != deep_owner
        // and != short_owner if possible, else one peer != deep_owner.
        let mut fill = Vec::new();
        for idx in 0u32..512 {
            let mut p = shared_preamble.clone();
            p.extend((0u32..64).map(|i| 4_000_000 + idx * 100 + i));
            let (_, g) = router.route(&p);
            fill.push(g);
        }
        assert_eq!(router.loads(), vec![128, 128, 128, 128]);
        let peer = (deep_owner + 1) % 4;
        let peer_pos = fill.iter().position(|g| g.rank == peer).unwrap();
        drop(fill.remove(peer_pos));
        assert_eq!(router.loads()[deep_owner], 128);
        assert_eq!(router.loads()[peer], 127);

        // Deep continuations (>= 512 unique tok) queue onto saturated `deep_owner` up to
        // `max_active + 8` (`136`), then spill to the peer with headroom (`127`).
        let mut queued = Vec::new();
        for step in 0u32..8 {
            let mut cont = deep_conv.clone();
            cont.extend((0u32..64).map(|i| 7_000_000 + step * 100 + i));
            let (r, g) = router.route(&cont);
            assert_eq!(
                r, deep_owner,
                "deep continuation {step} within +8 slack must stay on saturated owner rank"
            );
            queued.push(g);
        }
        assert_eq!(router.loads()[deep_owner], 136);

        let mut overflow = deep_conv.clone();
        overflow.extend(0u32..64);
        let (r_over, g_over) = router.route(&overflow);
        assert_eq!(
            r_over, peer,
            "once owner reaches max_active + queue_slack (136), follow-on must spill to peer"
        );
        drop(g_over);
        drop(queued);

        // Verify short tail (< 512 unique tok) still spills immediately when owner is at 128.
        let peer2 = (short_owner + 1) % 4;
        if router.loads()[peer2] == 128 {
            let p2_pos = fill.iter().position(|g| g.rank == peer2).unwrap();
            drop(fill.remove(p2_pos));
        }
        assert_eq!(router.loads()[short_owner], 128);
        let mut short_cont = short_conv.clone();
        short_cont.extend(0u32..64);
        let (r_short, g_short) = router.route(&short_cont);
        assert_ne!(
            r_short, short_owner,
            "short tail (< 512 unique tokens) must not queue above max_active_per_rank"
        );
        drop(g_short);
        drop(fill);
    }

    #[test]
    fn router_scales_directory_and_balances_c1024_fleet_with_bounded_slack() {
        assert_eq!(default_router_directory_entries(4, 128), 524_288);
        assert_eq!(default_router_directory_entries(4, 256), 1_048_576);
        assert_eq!(default_router_directory_entries(4, 512), 2_097_152);
        assert_eq!(default_router_directory_entries(8, 512), 2_097_152);

        let wide_buckets = vec![1, 2, 4, 6, 8, 12, 16, 24, 32, 64, 96, 128, 256];
        let router = Arc::new(DpRouter::with_batch_capacities(4, 256, wide_buckets));
        assert_eq!(router.state.lock().unwrap().max_directory_entries, 1_048_576);

        let shared_preamble: Vec<u32> = (1u32..=2_048).collect();
        let (_, warm_guard) = router.route_replicated(&shared_preamble);
        drop(warm_guard);

        let mut deep_conv = shared_preamble.clone();
        deep_conv.extend((0u32..1_024).map(|i| 500_000 + i));
        let (deep_owner, g0) = router.route(&deep_conv);
        drop(g0);

        // Fill all 1,024 fleet slots cleanly to [256, 256, 256, 256].
        let mut fill = Vec::with_capacity(1_024);
        for idx in 0u32..1_024 {
            let mut p = shared_preamble.clone();
            p.extend((0u32..64).map(|i| 8_000_000 + idx * 100 + i));
            let (_, g) = router.route(&p);
            fill.push(g);
        }
        assert_eq!(router.loads(), vec![256, 256, 256, 256]);

        // Free 1 slot on a sibling rank and verify deep-prefix slack remains bounded at +8 (264).
        let peer = (deep_owner + 1) % 4;
        let peer_pos = fill.iter().position(|g| g.rank == peer).unwrap();
        drop(fill.remove(peer_pos));
        let mut queued = Vec::new();
        for step in 0u32..8 {
            let mut cont = deep_conv.clone();
            cont.extend((0u32..64).map(|i| 9_000_000 + step * 100 + i));
            let (r, g) = router.route(&cont);
            assert_eq!(r, deep_owner);
            queued.push(g);
        }
        assert_eq!(router.loads()[deep_owner], 264);

        let mut overflow = deep_conv.clone();
        overflow.extend(0u32..64);
        let (r_over, g_over) = router.route(&overflow);
        assert_eq!(r_over, peer);
        drop(g_over);
        drop(queued);
        drop(fill);
        assert_eq!(router.loads(), vec![0, 0, 0, 0]);
    }

    #[test]
    fn router_balances_fresh_conversation_ownership_on_equal_load_ties() {
        let router = Arc::new(DpRouter::new(4, 128));
        let shared_preamble: Vec<u32> = (1u32..=1_024).collect();

        // Seed the shared preamble across all 4 ranks (as after Narrow warmup or a concurrent burst).
        let (_, warm_guard) = router.route_replicated(&shared_preamble);
        drop(warm_guard);

        // Route 656 fresh conversations sequentially at equal load (loads == [0, 0, 0, 0]).
        // Without fresh-assignment balancing, hash ties skew rank ownership; with `assigned_fresh`,
        // all 4 ranks receive an exact 164-conversation split.
        let mut owned = [0usize; 4];
        for conv in 0u32..656 {
            let mut p = shared_preamble.clone();
            p.extend((0u32..128).map(|i| 9_000_000 + conv * 1_000 + i));
            let (rank, guard) = router.route(&p);
            owned[rank] += 1;
            drop(guard);
        }
        assert_eq!(
            owned,
            [164, 164, 164, 164],
            "fresh conversations at equal load must balance ownership evenly across ranks"
        );
    }

    #[test]
    fn router_prefers_strict_peer_when_shallower_peer_narrows_saved_gain_below_threshold() {
        let wide_buckets = vec![1, 2, 4, 6, 8, 12, 16, 24, 32, 64, 96, 128];
        let router = Arc::new(DpRouter::with_batch_capacities(4, 128, wide_buckets));
        let shared_preamble: Vec<u32> = (1u32..=2_048).collect();

        let (_, warm_guard) = router.route_replicated(&shared_preamble);
        drop(warm_guard);

        // Warm base conversation (4,096 unique tok) on rank A, then force a copy up to 4,096
        // on rank B (by saturating rank A to 128 briefly or routing via `record_rank_prefix`),
        // and extend rank A by only 256 more tokens (4,352 unique tok).
        let mut base = shared_preamble.clone();
        base.extend((0u32..4_096).map(|i| 800_000 + i));
        let (rank_a, g_a) = router.route(&base);
        drop(g_a);
        let rank_b = (rank_a + 1) % 4;
        router.record_rank_prefix(rank_b, &base);

        let mut ext = base.clone();
        ext.extend((0u32..256).map(|i| 900_000 + i));
        router.record_rank_prefix(rank_a, &ext);

        // Put `rank_a` at B=64 cliff while `rank_b` sits at 63.
        let mut fill = Vec::new();
        for idx in 0u32..252 {
            let mut p = shared_preamble.clone();
            p.extend((0u32..64).map(|i| 5_000_000 + idx * 100 + i));
            let (_, g) = router.route(&p);
            fill.push(g);
        }
        assert_eq!(router.loads(), vec![63, 63, 63, 63]);
        // Bump rank_a to 64.
        let mut bump = ext.clone();
        bump.push(11);
        let (rb, gb) = router.route(&bump);
        assert_eq!(rb, rank_a);
        fill.push(gb);
        assert_eq!(router.loads()[rank_a], 64);
        assert_eq!(router.loads()[rank_b], 63);

        // Continuation of `ext`: `rank_a` is only 256 tokens deeper than strictly eligible
        // `rank_b` (< 1,024 cliff threshold), so router must choose `rank_b` inside B=64.
        let mut next = ext.clone();
        next.extend(0u32..32);
        let (chosen, g_next) = router.route(&next);
        assert_eq!(
            chosen, rank_b,
            "strictly eligible peer within 256 tokens of cliff-blocked owner must avoid B=64 -> B=96 cliff"
        );
        drop(g_next);
        drop(fill);
    }

    #[test]
    fn router_preserves_deep_warm_prefix_across_transient_skew_without_duplicating_kv() {
        let wide_buckets = vec![1, 2, 4, 6, 8, 12, 16, 24, 32, 64, 96, 128, 256];
        let router = Arc::new(DpRouter::with_batch_capacities(4, 256, wide_buckets));
        let shared_preamble: Vec<u32> = (1u32..=17_792).collect();

        // 1. Cold-ramp fan-out guard: starting from `[0, 0, 0, 0]`, 16 concurrent Turn-0 arrivals
        //    sharing a 17,792-token system prompt must spread across ALL 4 ranks (never letting
        //    deep-prefix skew relaxation monopolize rank 0 during boot/ramp).
        let mut boot_guards = Vec::new();
        for i in 0u32..16 {
            let mut p = shared_preamble.clone();
            p.extend((0u32..128).map(|j| 1_000_000 + i * 500 + j));
            let (_, g) = router.route(&p);
            boot_guards.push(g);
        }
        assert!(
            router.loads().iter().all(|&l| l >= 3),
            "cold shared-head ramp must warm all ranks evenly, got {:?}",
            router.loads()
        );
        drop(boot_guards);

        // 2. Warm one deep session (8,192 unique tokens past shared preamble) and one shallow
        //    session (256 unique tokens < ROUTER_DEEP_PREFIX_MIN_GAIN_TOKENS = 512).
        let mut deep_conv = shared_preamble.clone();
        deep_conv.extend((0u32..8_192).map(|i| 10_000_000 + i));
        let (deep_owner, g_d) = router.route(&deep_conv);
        drop(g_d);

        let mut shallow_conv = shared_preamble.clone();
        shallow_conv.extend((0u32..256).map(|i| 20_000_000 + i));
        let (shallow_owner, g_s) = router.route(&shallow_conv);
        drop(g_s);

        // Create transient prime-pass / churn skew where `deep_owner` has 60 active lanes while
        // peers sit at 40 (`min_load = 40`, `max_affinity_load = 40 + 10 = 50`,
        // `max_deep_affinity_load = 50 + 10 = 60`, `excess_skew = 10 => skew_gain = 5,120`).
        let mut fill = Vec::new();
        for i in 0u32..60 {
            let mut p = shared_preamble.clone();
            p.extend((0u32..64).map(|j| 30_000_000 + i * 100 + j));
            let (_, g) = router.reserve_among(&[deep_owner], &p);
            fill.push(g);
        }
        for r in 0..4 {
            if r == deep_owner {
                continue;
            }
            for i in 0u32..40 {
                let mut p = shared_preamble.clone();
                p.extend((0u32..64).map(|j| 40_000_000 + (r as u32) * 10_000 + i * 100 + j));
                let (_, g) = router.reserve_among(&[r], &p);
                fill.push(g);
            }
        }
        assert_eq!(router.loads()[deep_owner], 60);

        // Deep warm session (8,192 unique tokens >= 5,120) must stay on `deep_owner` inside B=64
        // instead of duplicating 26k tokens of KV onto a cold peer.
        let mut deep_next = deep_conv.clone();
        deep_next.extend(0u32..128);
        let (r_deep, g_deep) = router.route(&deep_next);
        assert_eq!(
            r_deep, deep_owner,
            "deep warm session must survive transient load skew without duplicating KV"
        );
        drop(g_deep);

        // Extreme skew past `max_deep_affinity_load` (61 > 60) must still spill to protect balance.
        let (_, extra_g) = router.reserve_among(&[deep_owner], &shared_preamble);
        assert_eq!(router.loads()[deep_owner], 61);
        let (r_extreme, g_extreme) = router.route(&deep_next);
        assert_ne!(
            r_extreme, deep_owner,
            "skew beyond max_deep_affinity_load must still spill to prevent rank runaway"
        );
        drop(g_extreme);
        drop(extra_g);
        drop(fill);

        // 3. Shallow unique tail (256 tokens < 512) must still spill when its owner exceeds
        //    `max_affinity_load` (60 vs 40).
        let mut fill_shallow = Vec::new();
        for i in 0u32..60 {
            let mut p = shared_preamble.clone();
            p.extend((0u32..64).map(|j| 50_000_000 + i * 100 + j));
            let (_, g) = router.reserve_among(&[shallow_owner], &p);
            fill_shallow.push(g);
        }
        for r in 0..4 {
            if r == shallow_owner {
                continue;
            }
            for i in 0u32..40 {
                let mut p = shared_preamble.clone();
                p.extend((0u32..64).map(|j| 60_000_000 + (r as u32) * 10_000 + i * 100 + j));
                let (_, g) = router.reserve_among(&[r], &p);
                fill_shallow.push(g);
            }
        }
        let mut shallow_next = shallow_conv.clone();
        shallow_next.extend(0u32..64);
        let (r_shallow, g_shallow) = router.route(&shallow_next);
        assert_ne!(
            r_shallow, shallow_owner,
            "shallow prefix (< 512 unique tokens) must still respect affinity_max_skew"
        );
        drop(g_shallow);
        drop(fill_shallow);
        assert_eq!(router.loads(), vec![0, 0, 0, 0]);
    }

    #[test]
    fn router_spreads_heavy_cold_arrivals_by_inflight_uncached_prefill_backlog() {
        let wide_buckets = vec![1, 2, 4, 6, 8, 12, 16, 24, 32, 64, 96, 128];
        let router = Arc::new(DpRouter::with_batch_capacities(4, 128, wide_buckets));

        // 1. Heterogeneous cold ramp (`loads = [0,0,0,0] -> [2,2,2,2]`): four 32k prompts and
        //    four 2k prompts must balance total uncached tokens evenly across all 4 ranks
        //    (one 32k + one 2k per rank) instead of piling multiple 32k prompts onto one rank.
        let mut ramp_guards = Vec::new();
        let mut ramp_lens = vec![32_768usize, 2_048, 2_048, 2_048, 32_768, 32_768, 32_768, 2_048];
        for (idx, len) in ramp_lens.drain(..).enumerate() {
            let prompt: Vec<u32> = (0..len as u32)
                .map(|j| 100_000 + (idx as u32) * 50_000 + j)
                .collect();
            let (_, g) = router.route(&prompt);
            ramp_guards.push(g);
        }
        assert_eq!(router.loads(), vec![2, 2, 2, 2]);
        let tok_per_rank = router.inflight_uncached_tokens();
        assert_eq!(
            tok_per_rank,
            vec![34_816, 34_816, 34_816, 34_816],
            "heterogeneous cold ramp must pair heavy and light prompts evenly across ranks"
        );
        drop(ramp_guards);
        assert_eq!(router.loads(), vec![0, 0, 0, 0]);
        assert_eq!(router.inflight_uncached_tokens(), vec![0, 0, 0, 0]);

        // 2. Steady-state 15% churn inside `B=64`: fill ranks with warm (0-uncached) load to
        //    `[58, 62, 62, 62]`.
        //    - First 20k cold arrival: rank 0 is 4 lanes below peers (`> cold_load_slack = 3`),
        //      so it lands on rank 0 (`[59, 62, 62, 62]`, uncached `[20_480, 0, 0, 0]`).
        //    - Second 20k cold arrival: peers are now within `cold_load_slack = 3` (`62 <= 59+3`)
        //      and stay inside `B=64` (`63 <= 64`), so the router spreads the second 20k prompt
        //      onto a 0-cold peer instead of stacking 40k of cold prefill on rank 0.
        let mut steady_guards = Vec::new();
        let warm_seed: Vec<u32> = (1u32..=128).collect();
        router.record_replicated_prefix(&warm_seed);
        for (rank, target) in [58usize, 62, 62, 62].into_iter().enumerate() {
            for _ in 0..target {
                let (_, g) = router.reserve_among(&[rank], &warm_seed);
                steady_guards.push(g);
            }
        }
        let cold0: Vec<u32> = (0u32..20_480).map(|j| 5_000_000 + j).collect();
        let (r0, g0) = router.route(&cold0);
        assert_eq!(r0, 0, "rank 0 starts 4 lanes below peers (> cold_load_slack)");
        steady_guards.push(g0);
        assert_eq!(router.loads(), vec![59, 62, 62, 62]);
        assert_eq!(router.inflight_uncached_tokens(), vec![20_480, 0, 0, 0]);

        let cold1: Vec<u32> = (0u32..20_480).map(|j| 8_000_000 + j).collect();
        let (r1, g1) = router.route(&cold1);
        assert_ne!(
            r1, 0,
            "second heavy cold arrival must avoid rank 0's 20k prefill backlog within B=64 slack"
        );
        steady_guards.push(g1);
        assert_eq!(router.inflight_uncached_tokens()[0], 20_480);
        assert_eq!(router.inflight_uncached_tokens()[r1], 20_480);

        // 3. Bucket-cliff guard: if peers are at `B=64` (64 lanes) while rank 0 is at 62 with
        //    a cold prompt, adding a lane to peers would cross into `B=128` (`65 > 64`), so the
        //    bucket-cliff guard keeps the arrival on rank 0 instead of pushing the fleet cliff.
        drop(steady_guards);
        let mut cliff_guards = Vec::new();
        for (rank, target) in [61usize, 64, 64, 64].into_iter().enumerate() {
            for _ in 0..target {
                let (_, g) = router.reserve_among(&[rank], &warm_seed);
                cliff_guards.push(g);
            }
        }
        let cold_cliff0: Vec<u32> = (0u32..20_480).map(|j| 9_000_000 + j).collect();
        let (rc0, gc0) = router.route(&cold_cliff0);
        assert_eq!(rc0, 0);
        cliff_guards.push(gc0);
        let cold_cliff1: Vec<u32> = (0u32..20_480).map(|j| 9_100_000 + j).collect();
        let (rc1, gc1) = router.route(&cold_cliff1);
        assert_eq!(
            rc1, 0,
            "cold prefill slack must never push a peer across the B=64 -> B=128 bucket cliff"
        );
        cliff_guards.push(gc1);
        drop(cliff_guards);
        assert_eq!(router.loads(), vec![0, 0, 0, 0]);
        assert_eq!(router.inflight_uncached_tokens(), vec![0, 0, 0, 0]);
    }

    #[test]
    fn router_slru_directory_protects_warm_multiturn_sessions_under_heavy_cold_churn() {
        // Tight cap (16,384 entries). Warm 32 multi-turn sessions (20,480 tokens = 320 entries
        // each => 10,240 entries total, fitting inside 75% protected cap = 12,288) and advance
        // each through Turn 1 so their blocks promote into `DIR_TIER_PROTECTED`.
        let cap = 16_384usize;
        let router = Arc::new(DpRouter::with_directory_cap(4, 128, Vec::new(), cap));
        let mut warm_prompts = Vec::with_capacity(32);
        let mut warm_owners = Vec::with_capacity(32);
        for s in 0u32..32 {
            let turn0: Vec<u32> = (0u32..20_480)
                .map(|j| 100_000_000 + s * 100_000 + j)
                .collect();
            let (owner, g0) = router.route(&turn0);
            drop(g0);
            let mut turn1 = turn0.clone();
            turn1.extend((0u32..128).map(|j| 200_000_000 + s * 1000 + j));
            let (owner1, g1) = router.route(&turn1);
            assert_eq!(owner1, owner);
            drop(g1);
            warm_prompts.push(turn1);
            warm_owners.push(owner);
        }

        // Flood with 200 one-hit 20k-token cold-churn sessions (~64,000 new entries = 3.9x cap).
        // Under pure LRU, 0/32 warm sessions survive; under 2-tier SLRU, 32/32 must survive.
        for c in 0u32..200 {
            let cold: Vec<u32> = (0u32..20_480)
                .map(|j| 500_000_000 + c * 100_000 + j)
                .collect();
            let (_, g) = router.route(&cold);
            drop(g);
        }
        assert!(router.directory_len() <= cap);
        let (prob, prot) = router.directory_tier_lens();
        assert_eq!(prob + prot, router.directory_len());
        assert!(prot <= (cap * 3) / 4);

        // Now hold 1 extra lane on every non-owner rank (or equal load with shifted tie-break)
        // and verify all 32 warm Turn-2 continuations still resolve back to their exact owner.
        let mut hits = 0usize;
        for (s, (base, &expected_owner)) in warm_prompts.iter().zip(&warm_owners).enumerate() {
            // Put expected_owner at +1 load vs peers so a directory miss would route to a peer!
            let dummy: Vec<u32> = vec![999_000_000 + s as u32];
            let (_, bias) = router.reserve_among(&[expected_owner], &dummy);
            let mut turn2 = base.clone();
            turn2.extend((0u32..128).map(|j| 300_000_000 + (s as u32) * 1000 + j));
            let (rank, g2) = router.route(&turn2);
            if rank == expected_owner {
                hits += 1;
            }
            drop(g2);
            drop(bias);
        }
        assert_eq!(
            hits, 32,
            "all 32 warm multi-turn sessions must keep affinity across 3.9x-capacity cold churn"
        );
    }

    #[test]
    fn router_steers_fresh_cold_arrivals_away_from_kv_tight_and_heavy_kv_ranks() {
        let router = Arc::new(DpRouter::with_batch_capacities(
            4,
            128,
            vec![16, 32, 64, 128],
        ));
        let mut held = Vec::new();
        let seed: Vec<u32> = vec![1, 2, 3, 4];
        router.record_replicated_prefix(&seed);
        // Put rank 0 slightly lighter in active count (36) than ranks 1..3 (38), so
        // without KV telemetry a fresh request would land on rank 0.
        for r in 0..4usize {
            let count = if r == 0 { 36 } else { 38 };
            for _ in 0..count {
                let (_, g) = router.reserve_among(&[r], &seed);
                held.push(g);
            }
        }

        // Report rank 0 at critical KV pressure (5% free), rank 1 high (15% free),
        // rank 2 moderate (25% free), rank 3 healthy (60% free).
        router.update_rank_kv_state(0, 5_000, 100_000, 3_000_000);
        router.update_rank_kv_state(1, 15_000, 100_000, 2_000_000);
        router.update_rank_kv_state(2, 25_000, 100_000, 1_500_000);
        router.update_rank_kv_state(3, 60_000, 100_000, 500_000);

        // Fresh cold arrival must bypass KV-tight rank 0 (despite lower load 36 < 38)
        // and land on healthy rank 3 within same-bucket slack (38 <= 36 + 2, B=64).
        let fresh_a: Vec<u32> = (0u32..4096).map(|j| 610_000_000 + j).collect();
        let (chosen_a, guard_a) = router.route(&fresh_a);
        assert_eq!(
            chosen_a, 3,
            "fresh cold arrival should steer to healthy KV rank 3 instead of KV-tight rank 0"
        );
        drop(guard_a);

        // Dual-dimension KV-length tie-break: when all 4 ranks have identical load (40)
        // and identical moderate KV pressure tier (25% free, pressure == 1), steer to the
        // rank carrying the fewest active KV tokens (rank 2), even at a 32k-token spread
        // (`ROUTER_KV_LEN_QUANTUM_TOKENS = 16_384`).
        for _ in 0..4 {
            let (_, g) = router.reserve_among(&[0], &seed);
            held.push(g);
        }
        for r in 1..4usize {
            for _ in 0..2 {
                let (_, g) = router.reserve_among(&[r], &seed);
                held.push(g);
            }
        }
        assert_eq!(router.loads(), vec![40, 40, 40, 40]);
        router.update_rank_kv_state(0, 25_000, 100_000, 64_000);
        router.update_rank_kv_state(1, 25_000, 100_000, 48_000);
        router.update_rank_kv_state(2, 25_000, 100_000, 16_000);
        router.update_rank_kv_state(3, 25_000, 100_000, 32_000);

        let fresh_b: Vec<u32> = (0u32..4096).map(|j| 620_000_000 + j).collect();
        let (chosen_b, guard_b) = router.route(&fresh_b);
        assert_eq!(
            chosen_b, 2,
            "on equal load and KV pressure tier, fresh arrival should steer to lowest active KV length"
        );
        drop(guard_b);

        // Bucket-cliff guard still holds under KV skew: put rank 3 at B=64 edge (64) and
        // rank 0..2 at 60 (critical KV). Rank 3 would spill B=64 -> B=128, so fresh cold
        // arrival must NOT break the fleet decode bucket cliff onto rank 3.
        held.clear();
        for r in 0..4usize {
            let count = if r == 3 { 64 } else { 60 };
            for _ in 0..count {
                let (_, g) = router.reserve_among(&[r], &seed);
                held.push(g);
            }
        }
        router.update_rank_kv_state(0, 5_000, 100_000, 3_000_000);
        router.update_rank_kv_state(1, 5_000, 100_000, 3_000_000);
        router.update_rank_kv_state(2, 5_000, 100_000, 3_000_000);
        router.update_rank_kv_state(3, 80_000, 100_000, 200_000);
        let fresh_c: Vec<u32> = (0u32..4096).map(|j| 630_000_000 + j).collect();
        let (chosen_c, guard_c) = router.route(&fresh_c);
        assert_ne!(
            chosen_c, 3,
            "KV-pressure steering must not cross a decode bucket cliff onto rank 3 (64 -> 65)"
        );
        drop(guard_c);

        // Critical-KV deep-skew guard: warm owner rank 0 at skewed load (58 vs 40) with
        // critical KV (<10% free) while rank 1..3 are healthy (>=50% free) must NOT relax
        // skew past `max_affinity_load` (50).
        held.clear();
        let deep_prompt: Vec<u32> = (0u32..8192).map(|j| 640_000_000 + j).collect();
        router.record_rank_prefix(0, &deep_prompt);
        for r in 0..4usize {
            let count = if r == 0 { 58 } else { 40 };
            for _ in 0..count {
                let (_, g) = router.reserve_among(&[r], &seed);
                held.push(g);
            }
        }
        router.update_rank_kv_state(0, 4_000, 100_000, 3_500_000);
        router.update_rank_kv_state(1, 60_000, 100_000, 500_000);
        router.update_rank_kv_state(2, 60_000, 100_000, 500_000);
        router.update_rank_kv_state(3, 60_000, 100_000, 500_000);
        let (chosen_d, guard_d) = router.route(&deep_prompt);
        assert_ne!(
            chosen_d, 0,
            "deep-prefix skew relaxation must not overload a rank under critical KV pressure (<10% free)"
        );
        drop(guard_d);
        drop(held);
    }

    #[test]
    fn router_kv_len_quantum_suppresses_sub_quantum_jitter_and_balances_long_context() {
        let router = Arc::new(DpRouter::with_batch_capacities(
            4,
            128,
            vec![16, 32, 64, 128],
        ));
        let seed: Vec<u32> = vec![1, 2, 3, 4];
        router.record_replicated_prefix(&seed);
        let mut held = Vec::new();
        for r in 0..4usize {
            for _ in 0..32 {
                let (_, g) = router.reserve_among(&[r], &seed);
                held.push(g);
            }
        }
        assert_eq!(router.loads(), vec![32, 32, 32, 32]);

        // 1. Sub-quantum jitter suppression (< ROUTER_KV_LEN_QUANTUM_TOKENS = 16_384):
        //    all four ranks sit in moderate pressure (25% free, pressure == 1) and inside
        //    the same KV-length bucket (`16_384..32_768`, bucket == 1) despite a 12,000-token
        //    spread across ranks. Four fresh arrivals must fan out evenly across all 4 ranks
        //    (1 each via `assigned_fresh`) instead of piling onto the single slightly smaller
        //    rank on small turn-length jitter.
        router.update_rank_kv_state(0, 25_000, 100_000, 29_000);
        router.update_rank_kv_state(1, 25_000, 100_000, 25_000);
        router.update_rank_kv_state(2, 25_000, 100_000, 21_000);
        router.update_rank_kv_state(3, 25_000, 100_000, 17_000);
        let mut sub_quantum_counts = [0usize; 4];
        for i in 0..4usize {
            let prompt: Vec<u32> = (0u32..512)
                .map(|j| 650_000_000 + (i as u32) * 10_000 + j)
                .collect();
            let (r, g) = router.route(&prompt);
            sub_quantum_counts[r] += 1;
            drop(g);
        }
        assert_eq!(
            sub_quantum_counts, [1, 1, 1, 1],
            "sub-quantum KV spread within one 16,384-token bucket must preserve even fresh distribution"
        );

        // 2. Cross-quantum long-context balancing (>= 16,384 tokens, < 65,536 tokens):
        //    ranks 0..2 each carry one 24k-32k long-context session (buckets 1-2) while rank 3
        //    sits in bucket 0 (`8_000` tokens). Even though the spread (24k tokens) would still
        //    collapse into bucket 0 under a 65,536-token quantum, the 16,384-token quantum
        //    immediately steers the next fresh arrival onto rank 3.
        router.update_rank_kv_state(0, 25_000, 100_000, 32_768);
        router.update_rank_kv_state(1, 25_000, 100_000, 24_576);
        router.update_rank_kv_state(2, 25_000, 100_000, 20_480);
        router.update_rank_kv_state(3, 25_000, 100_000, 8_000);
        let long_probe: Vec<u32> = (0u32..512).map(|j| 660_000_000 + j).collect();
        let (chosen, guard) = router.route(&long_probe);
        assert_eq!(
            chosen, 3,
            "16,384-token quantum must steer fresh arrivals to rank 3 on a 24k-token spread"
        );
        drop(guard);
        drop(held);
    }

    #[test]
    fn router_kv_len_quantum_sensitivity_sweep_balances_spread_without_jitter() {
        // Reproducible in-tree 4-rank sensitivity sweep across real `DpRouter::route`
        // comparing `quantum = 1`, `4_096`, `ROUTER_KV_LEN_QUANTUM_TOKENS (16_384)`,
        // and `65_536`:
        // 1. Mixed cold-arrival spread (200 arrivals: 25% long-context 20k..49k tokens,
        //    75% short 2k..6k tokens, balanced per-rank baseline load under moderate KV
        //    pressure `25% free`): measures peak max-min occupied KV token spread.
        // 2. Sub-quantum jitter flips (99 steps where ranks oscillate +/- 4k tokens within
        //    one 16,384-token bucket): counts how many steps collapse fresh routing onto
        //    a single slightly smaller rank instead of preserving balanced round-robin.
        let run_sweep = |quantum: u64| -> (u64, usize) {
            let router = Arc::new(DpRouter::with_kv_len_quantum(
                4,
                256,
                vec![16, 32, 64, 128, 256],
                quantum,
            ));
            let seed: Vec<u32> = vec![1, 2, 3, 4];
            router.record_replicated_prefix(&seed);
            let mut held = Vec::new();
            for r in 0..4usize {
                for _ in 0..32 {
                    let (_, g) = router.reserve_among(&[r], &seed);
                    held.push(g);
                }
            }

            // Phase 1: 200 mixed cold arrivals (deterministic xorshift64*).
            let mut rng: u64 = 0x5EED_C0DE_2620_0001;
            let mut next_u64 = || -> u64 {
                rng ^= rng >> 12;
                rng ^= rng << 25;
                rng ^= rng >> 27;
                rng.wrapping_mul(0x2545_F491_4F6C_DD1D)
            };
            let mut rank_kv = [200_000u64; 4];
            let mut peak_spread = 0u64;
            for step in 0..200usize {
                for r in 0..4usize {
                    // Moderate KV pressure (25% free -> pressure bucket 1) so KV-len
                    // bucketing drives long-context balancing.
                    router.update_rank_kv_state(r, 25_000, 100_000, rank_kv[r]);
                }
                let is_long = (next_u64() % 4) == 0;
                let req_kv = if is_long {
                    20_000 + (next_u64() % 29_001)
                } else {
                    2_000 + (next_u64() % 4_001)
                };
                let prompt: Vec<u32> = (0u32..512)
                    .map(|j| 800_000_000 + (step as u32) * 1_000 + j)
                    .collect();
                let (chosen, guard) = router.route(&prompt);
                drop(guard);
                rank_kv[chosen] = rank_kv[chosen].saturating_add(req_kv);
                let spread = *rank_kv.iter().max().unwrap() - *rank_kv.iter().min().unwrap();
                peak_spread = peak_spread.max(spread);
            }

            // Phase 2: 99 sub-quantum jitter probes on a fresh balanced router within
            // `[17_000, 29_000]` (all inside bucket 1 of `ROUTER_KV_LEN_QUANTUM_TOKENS = 16_384`).
            // A step counts as a jitter flip if 4 consecutive fresh arrivals fail to fan out
            // `[1, 1, 1, 1]`.
            drop(held);
            let jitter_router = Arc::new(DpRouter::with_kv_len_quantum(
                4,
                256,
                vec![16, 32, 64, 128, 256],
                quantum,
            ));
            jitter_router.record_replicated_prefix(&seed);
            let mut jitter_held = Vec::new();
            for r in 0..4usize {
                for _ in 0..32 {
                    let (_, g) = jitter_router.reserve_among(&[r], &seed);
                    jitter_held.push(g);
                }
            }
            let mut jitter_flips = 0usize;
            for step in 0..99usize {
                let jitter = ((step * 397) % 4_096) as u64;
                jitter_router.update_rank_kv_state(0, 25_000, 100_000, 29_000 - jitter);
                jitter_router.update_rank_kv_state(1, 25_000, 100_000, 25_000 + (jitter / 2));
                jitter_router.update_rank_kv_state(2, 25_000, 100_000, 21_000 + (jitter / 3));
                jitter_router.update_rank_kv_state(3, 25_000, 100_000, 17_000 + (jitter / 4));
                let mut counts = [0usize; 4];
                for k in 0..4usize {
                    let prompt: Vec<u32> = (0u32..512)
                        .map(|j| 850_000_000 + ((step * 4 + k) as u32) * 1_000 + j)
                        .collect();
                    let (r, g) = jitter_router.route(&prompt);
                    counts[r] += 1;
                    drop(g);
                }
                if counts != [1, 1, 1, 1] {
                    jitter_flips += 1;
                }
            }
            drop(jitter_held);
            (peak_spread, jitter_flips)
        };

        let (spread_1, flips_1) = run_sweep(1);
        let (spread_4k, flips_4k) = run_sweep(4_096);
        let (spread_16k, flips_16k) = run_sweep(ROUTER_KV_LEN_QUANTUM_TOKENS);
        let (spread_64k, flips_64k) = run_sweep(65_536);

        assert!(
            flips_1 > 0 && flips_4k > 0,
            "fine quanta (1, 4096) must exhibit sub-quantum jitter flips (got flips_1={flips_1}, flips_4k={flips_4k})"
        );
        assert_eq!(
            flips_16k, 0,
            "ROUTER_KV_LEN_QUANTUM_TOKENS=16384 must suppress all 99 sub-quantum jitter flips"
        );
        assert_eq!(flips_64k, 0);
        assert!(
            spread_16k * 100 <= spread_64k * 65,
            "16,384-token quantum must reduce peak mixed-context KV spread by >=35% vs 65,536 \
             (spread_1={spread_1}, spread_4k={spread_4k}, spread_16k={spread_16k}, spread_64k={spread_64k})"
        );
        assert!(
            spread_16k <= spread_1 + 2 * ROUTER_KV_LEN_QUANTUM_TOKENS,
            "16,384-token quantum peak spread ({spread_16k}) must remain tightly bounded near quantum=1 ({spread_1})"
        );
    }

    #[test]
    fn router_narrow_primer_warms_all_four_ranks_for_c225_wide_burst() {
        // Verifies the 4-rank DP-EP Narrow-primer -> C=225 Wide-burst contract:
        // 1. A single Narrow-mode primer (`route_narrow` + post-publish
        //    `record_replicated_prefix`) warms the 1,280-token shared system head
        //    across ALL 4 DP ranks (unlike 1-rank Wide-only priming where 3/4 ranks
        //    stay cold and ~75% of C=225 burst cases miss the shared head).
        // 2. Repeating 4 concurrent identical Narrow primers preserves all-4-rank
        //    residency without skewing `inflight_uncached_tokens`.
        const SHARED_HEAD_LEN: usize = 1_280;
        const BURST_CASES: usize = 225;

        let shared_head: Vec<u32> = (0..SHARED_HEAD_LEN as u32).map(|t| 10_000 + t).collect();
        let mut primer = shared_head.clone();
        primer.extend((0u32..64).map(|t| 50_000 + t));

        // Build 225 distinct coding-agent cases sharing `shared_head` + unique suffixes
        // of 1,280..=3,840 tokens (total prompt 2,560..=5,120 tokens).
        let cases: Vec<(Vec<u32>, u64)> = (0..BURST_CASES)
            .map(|i| {
                let suffix_len = 1_280 + ((i % 21) * 128);
                let mut tok = shared_head.clone();
                tok.extend((0..suffix_len as u32).map(|t| 1_000_000 + (i as u32) * 10_000 + t));
                (tok, suffix_len as u64)
            })
            .collect();
        let total_unique_suffix_tokens: u64 = cases.iter().map(|(_, s)| *s).sum();

        // Arm A: Narrow-mode single primer (`p2`) + 4-primer (`p3`) -> C=225 Wide burst.
        for primer_count in [1usize, 4usize] {
            let router = Arc::new(DpRouter::with_batch_capacities(
                4,
                256,
                vec![16, 32, 64, 128, 256],
            ));
            let mut primer_guards = Vec::with_capacity(primer_count);
            for _ in 0..primer_count {
                let (_, g) = router.route_narrow(&primer);
                primer_guards.push(g);
            }
            assert_eq!(
                router.inflight_uncached_tokens(),
                vec![0, 0, 0, 0],
                "Narrow lockstep primers must not skew single-rank uncached backlog"
            );
            // Narrow checkpoint publication completes across all 4 ranks.
            router.record_replicated_prefix(&primer);
            drop(primer_guards);
            assert_eq!(router.loads(), vec![0, 0, 0, 0]);

            // Wide C=225 burst fans out evenly across all 4 DP ranks with 0 uncached
            // shared-head tokens (225/225 cases hit `shared_head` on their chosen rank).
            let mut burst_guards = Vec::with_capacity(BURST_CASES);
            for (prompt, _) in &cases {
                let (_, g) = router.route(prompt);
                burst_guards.push(g);
            }
            let loads = router.loads();
            assert_eq!(loads.iter().sum::<usize>(), BURST_CASES);
            let min_load = *loads.iter().min().unwrap();
            let max_load = *loads.iter().max().unwrap();
            assert!(
                max_load - min_load <= ROUTER_COLD_PREFILL_MAX_LOAD_SLACK && min_load >= 54,
                "C=225 Wide burst after {primer_count} Narrow primer(s) must balance tightly across all 4 ranks (within cold-prefill slack), got {loads:?}"
            );
            let uncached_per_rank = router.inflight_uncached_tokens();
            let uncached_min = *uncached_per_rank.iter().min().unwrap();
            let uncached_max = *uncached_per_rank.iter().max().unwrap();
            assert!(
                uncached_max - uncached_min <= 4_096,
                "C=225 Wide burst uncached prefill tokens must balance tightly across all 4 ranks, got {uncached_per_rank:?}"
            );
            let uncached_sum: u64 = uncached_per_rank.iter().sum();
            assert_eq!(
                uncached_sum, total_unique_suffix_tokens,
                "all 225/225 burst cases must match the 1,280-token Narrow-primed shared head across all 4 ranks"
            );
            drop(burst_guards);
        }

        // Arm B (control): Wide-only single-rank priming (`route` instead of Narrow
        // replicated publish) warms only 1 of 4 DP ranks, leaving ~3/4 of C=225 burst
        // cases cold on the 1,280-token shared head during fan-out.
        let wide_only_router = Arc::new(DpRouter::with_batch_capacities(
            4,
            256,
            vec![16, 32, 64, 128, 256],
        ));
        let (_, primer_g) = wide_only_router.route(&primer);
        drop(primer_g);
        let mut wide_burst_guards = Vec::with_capacity(BURST_CASES);
        for (prompt, _) in &cases {
            let (_, g) = wide_only_router.route(prompt);
            wide_burst_guards.push(g);
        }
        let wide_uncached_sum: u64 = wide_only_router.inflight_uncached_tokens().iter().sum();
        assert!(
            wide_uncached_sum >= total_unique_suffix_tokens + (3 * SHARED_HEAD_LEN as u64),
            "1-rank Wide-only primer control must incur shared-head cold misses on the 3 cold ranks"
        );
        drop(wide_burst_guards);
    }

    #[test]
    fn router_tracks_uncached_backlog_on_narrow_and_reserve_among_without_replicated_skew() {
        let router = Arc::new(DpRouter::with_batch_capacities(
            4,
            128,
            vec![16, 32, 64, 128],
        ));
        let prompt: Vec<u32> = (0u32..8192).map(|j| 700_000_000 + j).collect();

        // 1. `route_replicated` must not skew a single rank's uncached backlog since all
        //    ranks execute the replicated prefill identically.
        let (rep_rank, rep_guard) = router.route_replicated(&prompt);
        assert_eq!(
            router.inflight_uncached_tokens(),
            vec![0, 0, 0, 0],
            "replicated admission on rank {rep_rank} must not skew single-rank uncached backlog"
        );
        drop(rep_guard);

        // 2. `route_narrow` executes identical prefill across every rank (shadow replicas
        //    carry no router load guard), so differential per-rank uncached backlog stays 0.
        let narrow_prompt: Vec<u32> = (0u32..4096).map(|j| 710_000_000 + j).collect();
        let (narrow_rank, narrow_guard) = router.route_narrow(&narrow_prompt);
        assert_eq!(
            router.inflight_uncached_tokens(),
            vec![0, 0, 0, 0],
            "Narrow admission on owner rank {narrow_rank} must not skew per-rank uncached backlog"
        );
        assert_eq!(router.loads()[narrow_rank], 1);
        drop(narrow_guard);
        assert_eq!(router.loads(), vec![0, 0, 0, 0]);
        assert_eq!(router.inflight_uncached_tokens(), vec![0, 0, 0, 0]);

        // 3. `route_group_narrow` likewise keeps differential backlog at 0 across all guards.
        let (grp_rank, grp_guards) = router.route_group_narrow(&narrow_prompt, 3);
        assert_eq!(router.loads()[grp_rank], 3);
        assert_eq!(router.inflight_uncached_tokens(), vec![0, 0, 0, 0]);
        drop(grp_guards);
        assert_eq!(router.loads(), vec![0, 0, 0, 0]);
        assert_eq!(router.inflight_uncached_tokens(), vec![0, 0, 0, 0]);

        // 4. `reserve_among` accounts only for uncached suffix tokens past verified residency.
        let prefix: Vec<u32> = (0u32..2048).map(|j| 720_000_000 + j).collect();
        router.record_rank_prefix(2, &prefix);
        let mut extended = prefix;
        extended.extend((0u32..1024).map(|j| 730_000_000 + j));
        let (res_rank, res_guard) = router.reserve_among(&[2], &extended);
        assert_eq!(res_rank, 2);
        assert_eq!(router.inflight_uncached_tokens(), vec![0, 0, 1024, 0]);
        drop(res_guard);
        assert_eq!(router.inflight_uncached_tokens(), vec![0, 0, 0, 0]);
    }

    #[test]
    fn router_prefix_directory_enforces_cap_on_shrink_and_hit_trim() {
        let router = Arc::new(DpRouter::with_directory_cap(4, 32, vec![16, 32], 12));
        let first_prompt: Vec<u32> = (0u32..128).map(|j| 800_000_000 + j).collect();
        for i in 0..12u32 {
            let p: Vec<u32> = (0u32..128).map(|j| 800_000_000 + i * 1_000 + j).collect();
            router.record_rank_prefix((i as usize) % 4, &p);
        }
        assert_eq!(router.state.lock().unwrap().directory.len(), 12);

        // Shrinking the directory cap immediately trims entries down to the new cap.
        router.set_directory_cap(5);
        assert!(router.state.lock().unwrap().directory.len() <= 5);

        // Even if `max_directory_entries` shrinks without pre-trimming, a hit in
        // `touch_or_insert` trims back down to `max_entries` immediately.
        router.record_rank_prefix(0, &first_prompt);
        router.state.lock().unwrap().max_directory_entries = 3;
        router.record_rank_prefix(0, &first_prompt);
        assert!(router.state.lock().unwrap().directory.len() <= 3);

        // Zero cap clears the directory completely on hit or miss.
        router.set_directory_cap(0);
        assert_eq!(router.state.lock().unwrap().directory.len(), 0);
        router.record_rank_prefix(0, &first_prompt);
        assert_eq!(router.state.lock().unwrap().directory.len(), 0);
    }

    #[test]
    fn wave_election_mixes_same_class_within_hetero_budget_and_falls_back_above_budget() {
        let manifest = dp_ep_manifest();
        let catalog = DpEpCatalog::from_manifest(
            &manifest,
            ParallelismContract::DpEp {
                world_size: 4,
                ep_hetero_recv_tokens: 8192,
                ep_max_local_tokens: 4096,
                dp_ep_narrow_max_fleet_concurrency: 0,
            },
        )
        .unwrap();

        // Rank 0 offers terminal_prefill4096 (FullMainOnly, 4096), rank 1 offers width-one
        // speculative4x1 (FullMainOnly, 4), rank 2 offers EncoderOnly prefill256 (different class ->
        // ZeroLive FullMainOnly), rank 3 is idle (-> ZeroLive FullMainOnly). Total = 4102 <= 8192.
        let proposals = vec![
            DpEpRankProposal {
                prefill: Some(PrefillProposal {
                    graph_index: 4,
                    lanes: 1,
                    work_tokens: 4096,
                    packed: false,
                }),
                ..Default::default()
            },
            DpEpRankProposal {
                decode: Some(DecodeProposal {
                    graph_index: 10,
                    lanes: 4,
                }),
                width_one_decode: Some(DecodeProposal {
                    graph_index: 8,
                    lanes: 4,
                }),
                ..Default::default()
            },
            DpEpRankProposal {
                prefill: Some(PrefillProposal {
                    graph_index: 1,
                    lanes: 1,
                    work_tokens: 256,
                    packed: false,
                }),
                ..Default::default()
            },
            DpEpRankProposal::default(),
        ];
        assert_eq!(
            decide_dp_ep_wave(&catalog, &proposals, false),
            DpEpWaveDecision::Hetero {
                class: CollectiveClass::FullMainOnly,
                actions: vec![
                    DpEpRankAction::Prefill {
                        graph_index: 4,
                        packed: false,
                    },
                    DpEpRankAction::SpecWidthOne { graph_index: 8 },
                    DpEpRankAction::ZeroLive { graph_index: 7 },
                    DpEpRankAction::ZeroLive { graph_index: 7 },
                ],
            }
        );

        // Multi-strip 8192-token prefill cannot mix heterogeneously -> Homogeneous.
        let multi_strip = vec![
            DpEpRankProposal {
                prefill: Some(PrefillProposal {
                    graph_index: 6,
                    lanes: 1,
                    work_tokens: 8192,
                    packed: false,
                }),
                ..Default::default()
            },
            DpEpRankProposal::default(),
            DpEpRankProposal::default(),
            DpEpRankProposal::default(),
        ];
        assert_eq!(
            decide_dp_ep_wave(&catalog, &multi_strip, false),
            DpEpWaveDecision::Homogeneous { graph_index: 6 }
        );

        // Tight hetero budget (2048) forces fallback to Homogeneous for 4096-token prefill.
        let tight = DpEpCatalog::from_manifest(
            &manifest,
            ParallelismContract::DpEp {
                world_size: 4,
                ep_hetero_recv_tokens: 2048,
                ep_max_local_tokens: 4096,
                dp_ep_narrow_max_fleet_concurrency: 0,
            },
        )
        .unwrap();
        assert_eq!(
            decide_dp_ep_wave(&tight, &proposals, false),
            DpEpWaveDecision::Homogeneous { graph_index: 4 }
        );

        // Smaller declared strip capacity (2048) forces 4096-token prefill to Homogeneous even
        // when ep_hetero_recv_tokens (8192) would otherwise cover the fleet sum.
        let smaller_strip = DpEpCatalog::from_manifest(
            &manifest,
            ParallelismContract::DpEp {
                world_size: 4,
                ep_hetero_recv_tokens: 8192,
                ep_max_local_tokens: 2048,
                dp_ep_narrow_max_fleet_concurrency: 0,
            },
        )
        .unwrap();
        assert_eq!(
            decide_dp_ep_wave(&smaller_strip, &proposals, false),
            DpEpWaveDecision::Homogeneous { graph_index: 4 }
        );

        // Undeclared strip capacity (0) fails closed to Homogeneous even for 256-token prefill.
        let undeclared_strip = DpEpCatalog::from_manifest(
            &manifest,
            ParallelismContract::DpEp {
                world_size: 4,
                ep_hetero_recv_tokens: 8192,
                ep_max_local_tokens: 0,
                dp_ep_narrow_max_fleet_concurrency: 0,
            },
        )
        .unwrap();
        let small_prefill = vec![
            DpEpRankProposal {
                prefill: Some(PrefillProposal {
                    graph_index: 2,
                    lanes: 1,
                    work_tokens: 256,
                    packed: false,
                }),
                ..Default::default()
            },
            DpEpRankProposal::default(),
            DpEpRankProposal::default(),
            DpEpRankProposal::default(),
        ];
        assert_eq!(
            decide_dp_ep_wave(&undeclared_strip, &small_prefill, false),
            DpEpWaveDecision::Homogeneous { graph_index: 2 }
        );
        // Same 256-token prefill mixes heterogeneously when strip capacity 2048 is declared.
        assert_eq!(
            decide_dp_ep_wave(&smaller_strip, &small_prefill, false),
            DpEpWaveDecision::Hetero {
                class: CollectiveClass::FullMainOnly,
                actions: vec![
                    DpEpRankAction::Prefill {
                        graph_index: 2,
                        packed: false,
                    },
                    DpEpRankAction::ZeroLive { graph_index: 7 },
                    DpEpRankAction::ZeroLive { graph_index: 7 },
                    DpEpRankAction::ZeroLive { graph_index: 7 },
                ],
            }
        );
    }

    #[test]
    fn wave_election_honors_decode_starvation_guard_and_stop() {
        let manifest = dp_ep_manifest();
        let catalog = DpEpCatalog::from_manifest(
            &manifest,
            ParallelismContract::DpEp {
                world_size: 4,
                ep_hetero_recv_tokens: 8192,
                ep_max_local_tokens: 4096,
                dp_ep_narrow_max_fleet_concurrency: 0,
            },
        )
        .unwrap();
        let proposals = vec![
            DpEpRankProposal {
                prefill: Some(PrefillProposal {
                    graph_index: 2,
                    lanes: 1,
                    work_tokens: 256,
                    packed: false,
                }),
                decode: Some(DecodeProposal {
                    graph_index: 10,
                    lanes: 4,
                }),
                decode_wait_waves: MAX_DECODE_WAIT_WAVES,
                ..Default::default()
            },
            DpEpRankProposal::default(),
            DpEpRankProposal::default(),
            DpEpRankProposal::default(),
        ];
        assert_eq!(
            decide_dp_ep_wave(&catalog, &proposals, false),
            DpEpWaveDecision::Homogeneous { graph_index: 10 }
        );
        assert_eq!(
            decide_dp_ep_wave(&catalog, &proposals, true),
            DpEpWaveDecision::Stop
        );
    }

    #[test]
    fn coordinator_propagates_abort_across_waiting_ranks() {
        let manifest = dp_ep_manifest();
        let catalog = DpEpCatalog::from_manifest(
            &manifest,
            ParallelismContract::DpEp {
                world_size: 4,
                ep_hetero_recv_tokens: 8192,
                ep_max_local_tokens: 4096,
                dp_ep_narrow_max_fleet_concurrency: 0,
            },
        )
        .unwrap();
        let coord = Arc::new(DpEpCoordinator::new(catalog));
        let stop = Arc::new(AtomicBool::new(false));
        let mut handles = Vec::new();
        for rank in 0..3 {
            let c = coord.clone();
            let s = stop.clone();
            handles.push(std::thread::spawn(move || {
                c.agree_wave(rank, DpEpRankProposal::default(), &s)
            }));
        }
        while !coord.any_waiting_at_wave() {
            std::thread::yield_now();
        }
        coord.abort("injected peer fault".into());
        for handle in handles {
            assert!(handle.join().unwrap().is_err());
        }
        assert!(coord.is_aborted().is_some());
    }

    #[test]
    fn catalog_excludes_scored_prefill_from_zero_live_anchors() {
        let mut manifest = dp_ep_manifest();
        // Insert a 1-token ScoredPrefill ahead of speculative1x1 so it would win the
        // smallest effective_tokens tie-break unless ScoredPrefill is excluded.
        manifest
            .graphs
            .insert(1, graph("scored_prefill1", GraphKind::ScoredPrefill, 1, 1, 0, 0));
        let catalog = DpEpCatalog::from_manifest(
            &manifest,
            ParallelismContract::DpEp {
                world_size: 4,
                ep_hetero_recv_tokens: 8192,
                ep_max_local_tokens: 4096,
                dp_ep_narrow_max_fleet_concurrency: 0,
            },
        )
        .unwrap();
        let anchor = catalog
            .zero_live_for_class(CollectiveClass::FullMainOnly)
            .expect("FullMainOnly still has speculative1x1 anchor");
        assert_ne!(catalog.graph(anchor).kind, GraphKind::ScoredPrefill);
        assert_eq!(catalog.graph(anchor).kind, GraphKind::Speculative);
    }

    #[test]
    fn wave_election_prevents_prefill_and_decode_starvation() {
        let manifest = dp_ep_manifest();
        let catalog = DpEpCatalog::from_manifest(
            &manifest,
            ParallelismContract::DpEp {
                world_size: 4,
                ep_hetero_recv_tokens: 8192,
                ep_max_local_tokens: 4096,
                dp_ep_narrow_max_fleet_concurrency: 0,
            },
        )
        .unwrap();

        // Exact reproducer: Rank 0 holds a packed FullMainOnly 256-tok prefill (graph 11) +
        // starved decode (wait=100); Rank 1 holds a multi-strip 8192-tok prefill (graph 6,
        // wait=100) + starved decode (wait=100). Neither Rank 1's prefill nor fleet decode
        // may be bypassed in favor of Rank 0's non-starved packed prefill.
        let both_starved = vec![
            DpEpRankProposal {
                prefill: Some(PrefillProposal {
                    graph_index: 11,
                    lanes: 2,
                    work_tokens: 256,
                    packed: true,
                }),
                decode: Some(DecodeProposal {
                    graph_index: 10,
                    lanes: 4,
                }),
                width_one_decode: Some(DecodeProposal {
                    graph_index: 8,
                    lanes: 4,
                }),
                prefill_wait_waves: 0,
                decode_wait_waves: 100,
            },
            DpEpRankProposal {
                prefill: Some(PrefillProposal {
                    graph_index: 6,
                    lanes: 1,
                    work_tokens: 8192,
                    packed: false,
                }),
                decode: Some(DecodeProposal {
                    graph_index: 10,
                    lanes: 4,
                }),
                width_one_decode: Some(DecodeProposal {
                    graph_index: 8,
                    lanes: 4,
                }),
                prefill_wait_waves: 100,
                decode_wait_waves: 100,
            },
            DpEpRankProposal::default(),
            DpEpRankProposal::default(),
        ];
        assert_eq!(
            decide_dp_ep_wave(&catalog, &both_starved, false),
            DpEpWaveDecision::Homogeneous { graph_index: 10 },
            "decode excess wait (100 - 2) >= prefill excess wait (100 - 3) must elect decode"
        );

        // Once decode ran (decode_wait_waves = 0), Rank 1's starved multi-strip prefill
        // (wait=101) must beat Rank 0's non-starved packed prefill (graph 11).
        let mut prefill_turn = both_starved.clone();
        prefill_turn[0].prefill_wait_waves = 1;
        prefill_turn[0].decode_wait_waves = 0;
        prefill_turn[1].prefill_wait_waves = 101;
        prefill_turn[1].decode_wait_waves = 0;
        assert_eq!(
            decide_dp_ep_wave(&catalog, &prefill_turn, false),
            DpEpWaveDecision::Homogeneous { graph_index: 6 },
            "starved multi-strip prefill must win over non-starved packed prefill"
        );

        // Multi-wave simulation with continuous incompatible prefills on Rank 0 (packed 256,
        // FullMainOnly), Rank 1 (multi-strip 8192, FullMainOnly), and Rank 2 (256, EncoderOnly)
        // plus continuous decode on all three ranks: every rank advances with bounded waits.
        let mut pf_wait = [0usize; 4];
        let mut dec_wait = [0usize; 4];
        let mut pf_runs = [0usize; 4];
        let mut dec_runs = [0usize; 4];
        let mut max_pf_wait = 0usize;
        let mut max_dec_wait = 0usize;
        for _ in 0..60 {
            let props = vec![
                DpEpRankProposal {
                    prefill: Some(PrefillProposal {
                        graph_index: 11,
                        lanes: 2,
                        work_tokens: 256,
                        packed: true,
                    }),
                    decode: Some(DecodeProposal {
                        graph_index: 10,
                        lanes: 4,
                    }),
                    width_one_decode: Some(DecodeProposal {
                        graph_index: 8,
                        lanes: 4,
                    }),
                    prefill_wait_waves: pf_wait[0],
                    decode_wait_waves: dec_wait[0],
                },
                DpEpRankProposal {
                    prefill: Some(PrefillProposal {
                        graph_index: 6,
                        lanes: 1,
                        work_tokens: 8192,
                        packed: false,
                    }),
                    decode: Some(DecodeProposal {
                        graph_index: 10,
                        lanes: 4,
                    }),
                    width_one_decode: Some(DecodeProposal {
                        graph_index: 8,
                        lanes: 4,
                    }),
                    prefill_wait_waves: pf_wait[1],
                    decode_wait_waves: dec_wait[1],
                },
                DpEpRankProposal {
                    prefill: Some(PrefillProposal {
                        graph_index: 1,
                        lanes: 1,
                        work_tokens: 256,
                        packed: false,
                    }),
                    decode: Some(DecodeProposal {
                        graph_index: 10,
                        lanes: 4,
                    }),
                    width_one_decode: Some(DecodeProposal {
                        graph_index: 8,
                        lanes: 4,
                    }),
                    prefill_wait_waves: pf_wait[2],
                    decode_wait_waves: dec_wait[2],
                },
                DpEpRankProposal::default(),
            ];
            let decision = decide_dp_ep_wave(&catalog, &props, false);
            for r in 0..3 {
                let (did_pf, did_dec) = match &decision {
                    DpEpWaveDecision::Hetero { actions, .. } => match actions[r] {
                        DpEpRankAction::Prefill { .. } => (true, false),
                        DpEpRankAction::SpecWidthOne { .. } => (false, true),
                        DpEpRankAction::ZeroLive { .. } => (false, false),
                    },
                    DpEpWaveDecision::Homogeneous { graph_index } => match *graph_index {
                        10 => (false, true),
                        6 => (r == 1, false),
                        1 => (r == 2, false),
                        11 => (r == 0, false),
                        _ => (false, false),
                    },
                    other => panic!("unexpected wave decision: {other:?}"),
                };
                if did_pf {
                    pf_runs[r] += 1;
                    pf_wait[r] = 0;
                } else {
                    pf_wait[r] += 1;
                    max_pf_wait = max_pf_wait.max(pf_wait[r]);
                }
                if did_dec {
                    dec_runs[r] += 1;
                    dec_wait[r] = 0;
                } else {
                    dec_wait[r] += 1;
                    max_dec_wait = max_dec_wait.max(dec_wait[r]);
                }
            }
        }
        assert!(pf_runs[0] >= 10 && pf_runs[1] >= 10 && pf_runs[2] >= 10, "pf_runs={pf_runs:?}");
        assert!(dec_runs[0] >= 10 && dec_runs[1] >= 10 && dec_runs[2] >= 10, "dec_runs={dec_runs:?}");
        assert!(max_pf_wait <= 6, "max_pf_wait={max_pf_wait}");
        assert!(max_dec_wait <= 4, "max_dec_wait={max_dec_wait}");

        // Exact width_one_decode = None case from review reproducer: when Rank 1 lacks
        // width-one decode too, decode still wins when decode excess >= prefill excess,
        // and Rank 1's starved multi-strip prefill wins when decode is unstarved.
        let mut no_w1 = both_starved;
        no_w1[0].width_one_decode = None;
        no_w1[1].width_one_decode = None;
        assert_eq!(
            decide_dp_ep_wave(&catalog, &no_w1, false),
            DpEpWaveDecision::Homogeneous { graph_index: 10 }
        );
        no_w1[0].decode_wait_waves = 0;
        no_w1[1].decode_wait_waves = 0;
        assert_eq!(
            decide_dp_ep_wave(&catalog, &no_w1, false),
            DpEpWaveDecision::Homogeneous { graph_index: 6 }
        );
    }

    #[test]
    fn dp_ep_coordinator_and_wave_bounded_model_invariants() {
        let mut manifest = dp_ep_manifest();
        manifest.graphs.insert(
            1,
            graph("scored_prefill1", GraphKind::ScoredPrefill, 1, 1, 0, 0),
        );
        for &(hetero_budget, max_local) in &[(0, 0), (8192, 0), (0, 4096), (512, 4096), (8192, 4096)]
        {
            let catalog = DpEpCatalog::from_manifest(
                &manifest,
                ParallelismContract::DpEp {
                    world_size: 3,
                    ep_hetero_recv_tokens: hetero_budget,
                    ep_max_local_tokens: max_local,
                dp_ep_narrow_max_fleet_concurrency: 0,
                },
            )
            .unwrap();
            // Sample domain of representative single-rank proposals across 3 ranks (exhaustive
            // Cartesian product = 6^3 = 216 states per catalog configuration x stop in {false, true}).
            let samples = [
                DpEpRankProposal::default(),
                DpEpRankProposal {
                    prefill: Some(PrefillProposal {
                        graph_index: 2, // prefill256 (EncoderOnly, single-strip at 4096)
                        lanes: 1,
                        work_tokens: 256,
                        packed: false,
                    }),
                    prefill_wait_waves: 0,
                    ..Default::default()
                },
                DpEpRankProposal {
                    prefill: Some(PrefillProposal {
                        graph_index: 7, // terminal_prefill8192 (FullMainOnly, multi-strip)
                        lanes: 1,
                        work_tokens: 8192,
                        packed: false,
                    }),
                    prefill_wait_waves: MAX_PREFILL_WAIT_WAVES + 2,
                    ..Default::default()
                },
                DpEpRankProposal {
                    prefill: Some(PrefillProposal {
                        graph_index: 12, // packed_prefill4x256 (FullMainOnly, single-strip)
                        lanes: 2,
                        work_tokens: 256,
                        packed: true,
                    }),
                    decode: Some(DecodeProposal {
                        graph_index: 11, // speculative4x8
                        lanes: 4,
                    }),
                    width_one_decode: Some(DecodeProposal {
                        graph_index: 9, // speculative4x1
                        lanes: 4,
                    }),
                    decode_wait_waves: MAX_DECODE_WAIT_WAVES,
                    ..Default::default()
                },
                DpEpRankProposal {
                    decode: Some(DecodeProposal {
                        graph_index: 10, // speculative1x8
                        lanes: 1,
                    }),
                    width_one_decode: Some(DecodeProposal {
                        graph_index: 8, // speculative1x1
                        lanes: 1,
                    }),
                    decode_wait_waves: MAX_DECODE_WAIT_WAVES + 4,
                    ..Default::default()
                },
                DpEpRankProposal {
                    prefill: Some(PrefillProposal {
                        graph_index: 3, // terminal_prefill256 (FullMainOnly, single-strip)
                        lanes: 1,
                        work_tokens: 256,
                        packed: false,
                    }),
                    prefill_wait_waves: MAX_PREFILL_WAIT_WAVES,
                    decode: Some(DecodeProposal {
                        graph_index: 11,
                        lanes: 4,
                    }),
                    decode_wait_waves: MAX_DECODE_WAIT_WAVES,
                    ..Default::default()
                },
            ];
            for a in &samples {
                for b in &samples {
                    for c in &samples {
                        let props = [a.clone(), b.clone(), c.clone()];
                        assert_eq!(
                            decide_dp_ep_wave(&catalog, &props, true),
                            DpEpWaveDecision::Stop
                        );
                        let decision = decide_dp_ep_wave(&catalog, &props, false);
                        let any_work = props
                            .iter()
                            .any(|p| p.prefill.is_some() || p.decode.is_some());
                        if !any_work {
                            assert_eq!(decision, DpEpWaveDecision::Idle);
                            continue;
                        }
                        match decision {
                            DpEpWaveDecision::Hetero { class, actions } => {
                                assert!(hetero_budget > 0 && max_local > 0);
                                assert_eq!(actions.len(), 3);
                                assert!(matches!(
                                    class,
                                    CollectiveClass::FullMainOnly | CollectiveClass::EncoderOnly
                                ));
                                let mut total = 0usize;
                                for action in &actions {
                                    let info = catalog.graph(action.graph_index());
                                    assert_eq!(info.collective_class, class);
                                    assert!(info.single_strip);
                                    assert_ne!(info.kind, GraphKind::ScoredPrefill);
                                    total += info.effective_tokens;
                                }
                                assert!(total <= hetero_budget);
                            }
                            DpEpWaveDecision::Homogeneous { graph_index } => {
                                let _ = catalog.graph(graph_index);
                            }
                            other => panic!("unexpected decision with live work: {other:?}"),
                        }
                    }
                }
            }
        }

        // Coordinator invariants: out-of-range rank rejected, duplicate arrival rejected without
        // advancing generation, on_release runs exactly once before any peer exits, abort unwinds
        // every partial arrival count (1..world_size) and stays sticky.
        let catalog = DpEpCatalog::from_manifest(
            &manifest,
            ParallelismContract::DpEp {
                world_size: 3,
                ep_hetero_recv_tokens: 8192,
                ep_max_local_tokens: 4096,
                dp_ep_narrow_max_fleet_concurrency: 0,
            },
        )
        .unwrap();
        let coord = Arc::new(DpEpCoordinator::new(catalog.clone()));
        let stop = Arc::new(AtomicBool::new(false));
        assert!(coord.startup_barrier(3).is_err());
        assert!(coord.agree_wave(3, DpEpRankProposal::default(), &stop).is_err());

        let release_calls = Arc::new(AtomicUsize::new(0));
        let observed_before_exit = Arc::new(AtomicUsize::new(0));
        std::thread::scope(|scope| {
            for r in 0..3 {
                let c = Arc::clone(&coord);
                let rel = Arc::clone(&release_calls);
                let obs = Arc::clone(&observed_before_exit);
                scope.spawn(move || {
                    c.startup_barrier_with_release(r, || {
                        rel.fetch_add(1, Ordering::AcqRel);
                    })
                    .unwrap();
                    if rel.load(Ordering::Acquire) == 1 {
                        obs.fetch_add(1, Ordering::AcqRel);
                    }
                });
            }
        });
        assert_eq!(release_calls.load(Ordering::Acquire), 1);
        assert_eq!(observed_before_exit.load(Ordering::Acquire), 3);
        assert_eq!(coord.startup_generation(), 1);

        // Duplicate startup barrier arrival from rank 0 while rank 0 is already waiting fails
        // cleanly without releasing the generation.
        let c_dup = Arc::clone(&coord);
        let h0 = std::thread::spawn(move || c_dup.startup_barrier(0));
        loop {
            let arrived = coord.state.lock().unwrap().startup_arrived;
            if arrived == 1 {
                break;
            }
            std::thread::yield_now();
        }
        assert!(coord.startup_barrier(0).is_err());
        assert_eq!(coord.startup_generation(), 1);
        coord.abort("first fault".into());
        coord.abort("second fault".into());
        assert!(h0.join().unwrap().is_err());
        assert!(coord.is_aborted().unwrap().to_string().contains("first fault"));
        assert!(coord.startup_barrier(1).is_err());
        assert!(coord.agree_wave(1, DpEpRankProposal::default(), &stop).is_err());
        assert!(coord.wait_idle(0, &stop, Duration::from_millis(1)).is_err());

        // Duplicate wave proposal rejection and partial-arrival abort cleanup of wave_waiters.
        for partial in 1..3 {
            let c = Arc::new(DpEpCoordinator::new(catalog.clone()));
            let mut hs = Vec::new();
            for r in 0..partial {
                let cc = Arc::clone(&c);
                let ss = Arc::clone(&stop);
                hs.push(std::thread::spawn(move || {
                    cc.agree_wave(r, DpEpRankProposal::default(), &ss)
                }));
            }
            while c.wave_waiters.load(Ordering::Acquire) < partial {
                std::thread::yield_now();
            }
            assert!(c.agree_wave(0, DpEpRankProposal::default(), &stop).is_err());
            c.abort("wave abort".into());
            for h in hs {
                assert!(h.join().unwrap().is_err());
            }
            assert_eq!(c.wave_waiters.load(Ordering::Acquire), 0);
        }
    }

    #[test]
    fn dual_catalog_partitions_narrow_and_wide_graphs_and_keeps_zero_live_anchors_wide() {
        let mut manifest = dp_ep_manifest();
        // Pure DP-EP rejects narrow-* graphs when dp_ep_narrow_max_fleet_concurrency == 0.
        let mut with_narrow = manifest.clone();
        with_narrow.graphs.push(graph("narrow-prefill256", GraphKind::Prefill, 1, 256, 0, 0));
        with_narrow.graphs.push(graph(
            "narrow-terminal_prefill256",
            GraphKind::TerminalPrefill,
            1,
            256,
            0,
            0,
        ));
        with_narrow
            .graphs
            .push(graph("narrow-resume1", GraphKind::Resume, 1, 1, 0, 0));
        with_narrow
            .graphs
            .push(graph("narrow-speculative1x1", GraphKind::Speculative, 1, 1, 1, 0));
        assert!(
            DpEpCatalog::from_manifest(
                &with_narrow,
                ParallelismContract::DpEp {
                    world_size: 4,
                    ep_hetero_recv_tokens: 8192,
                ep_max_local_tokens: 4096,
                    dp_ep_narrow_max_fleet_concurrency: 0,
                }
            )
            .is_err()
        );
        // Dual-catalog contract without narrow-* graphs is rejected.
        assert!(
            DpEpCatalog::from_manifest(
                &manifest,
                ParallelismContract::DpEp {
                    world_size: 4,
                    ep_hetero_recv_tokens: 8192,
                ep_max_local_tokens: 4096,
                    dp_ep_narrow_max_fleet_concurrency: 4,
                }
            )
            .is_err()
        );

        let catalog = DpEpCatalog::from_manifest(
            &with_narrow,
            ParallelismContract::DpEp {
                world_size: 4,
                ep_hetero_recv_tokens: 8192,
                ep_max_local_tokens: 4096,
                dp_ep_narrow_max_fleet_concurrency: 4,
            },
        )
        .unwrap();
        assert!(catalog.is_dual_catalog());
        assert_eq!(catalog.wide_indices.len(), manifest.graphs.len());
        assert_eq!(catalog.narrow_indices.len(), 4);
        // Wide zero-live anchors and width-1 lookup remain strictly wide.
        assert_eq!(catalog.zero_live_full_main, Some(7));
        assert_eq!(catalog.zero_live_encoder, Some(1));
        assert!(!catalog.graph(catalog.zero_live_full_main.unwrap()).is_narrow);
        assert!(!catalog.graph(catalog.zero_live_encoder.unwrap()).is_narrow);
        assert_eq!(catalog.smallest_width_one_for(1), Some(7));
        for slice in [
            &catalog.single_prefill_indices,
            &catalog.single_terminal_prefill_indices,
            &catalog.packed_prefill_indices,
            &catalog.packed_terminal_prefill_indices,
            &catalog.decode_indices,
            &catalog.speculative_indices,
            &catalog.width_one_speculative_indices,
        ] {
            assert!(
                slice.iter().all(|&idx| !catalog.graph(idx).is_narrow),
                "precomputed wide index slice leaked narrow graph: {slice:?}"
            );
        }
        // Narrow lookups find the narrow family and classify narrow-resume as collective FullMainOnly.
        let narrow_resume = catalog.narrow_resume_for(1).unwrap();
        assert_eq!(catalog.graph(narrow_resume).collective_class, CollectiveClass::FullMainOnly);
        let narrow_prefill = catalog
            .narrow_indices
            .iter()
            .copied()
            .find(|&idx| catalog.graph(idx).kind == GraphKind::Prefill)
            .unwrap();
        assert_eq!(
            catalog.graph(narrow_prefill).collective_class,
            CollectiveClass::EncoderOnly
        );
        assert!(catalog.narrow_speculative_width_one_for(1).is_some());
        manifest.graphs.push(graph("narrow-prefill128", GraphKind::Prefill, 1, 128, 0, 0));
        // A narrow prefill without a narrow terminal twin is FullMainOnly even if a wide terminal twin existed.
        manifest
            .graphs
            .push(graph("terminal_prefill128", GraphKind::TerminalPrefill, 1, 128, 0, 0));
        let narrow_unpaired = manifest.graphs.iter().find(|g| g.name == "narrow-prefill128").unwrap();
        assert_eq!(
            manifest.collective_class(narrow_unpaired),
            CollectiveClass::FullMainOnly
        );
    }

    #[test]
    fn coordinator_dual_mode_transitions_and_cross_rank_prefix_consensus() {
        let mut manifest = dp_ep_manifest();
        manifest
            .graphs
            .push(graph("narrow-prefill256", GraphKind::Prefill, 1, 256, 0, 0));
        manifest
            .graphs
            .push(graph("narrow-resume1", GraphKind::Resume, 1, 1, 0, 0));
        manifest
            .graphs
            .push(graph("narrow-speculative1x1", GraphKind::Speculative, 1, 1, 1, 0));
        let catalog = DpEpCatalog::from_manifest(
            &manifest,
            ParallelismContract::DpEp {
                world_size: 4,
                ep_hetero_recv_tokens: 8192,
                ep_max_local_tokens: 4096,
                dp_ep_narrow_max_fleet_concurrency: 4,
            },
        )
        .unwrap();
        let coord = Arc::new(DpEpCoordinator::new(catalog));
        assert_eq!(coord.mode(), ExecutionMode::Narrow);
        let stop = Arc::new(AtomicBool::new(false));

        // 1. Prefix consensus succeeds only on unanimous identical nonzero consumed length,
        //    prefers non-capacity errors over CapacityDeferred, and reports CapacityDeferred.
        let run_prefix =
            |entries: [std::result::Result<Option<u64>, crate::Error>; 4]| -> NarrowPrefixConsensus {
                let mut handles = Vec::new();
                for (rank, entry) in entries.into_iter().enumerate() {
                    let c = coord.clone();
                    handles.push(std::thread::spawn(move || {
                        c.agree_narrow_prefix(rank, entry).unwrap()
                    }));
                }
                let out: Vec<_> = handles.into_iter().map(|h| h.join().unwrap()).collect();
                let tag = |x: &NarrowPrefixConsensus| match x {
                    NarrowPrefixConsensus::Admit { use_prefix } => (0u8, *use_prefix, String::new()),
                    NarrowPrefixConsensus::CapacityDeferred => (1, false, String::new()),
                    NarrowPrefixConsensus::Rejected(e) => (2, false, e.to_string()),
                };
                assert!(out.windows(2).all(|w| tag(&w[0]) == tag(&w[1])));
                out.into_iter().next().unwrap()
            };
        assert!(matches!(
            run_prefix([Ok(Some(512)), Ok(Some(512)), Ok(Some(512)), Ok(Some(512))]),
            NarrowPrefixConsensus::Admit { use_prefix: true }
        ));
        assert!(matches!(
            run_prefix([Ok(None), Ok(Some(512)), Ok(None), Ok(None)]),
            NarrowPrefixConsensus::Admit { use_prefix: false }
        ));
        assert!(matches!(
            run_prefix([Ok(Some(256)), Ok(Some(512)), Ok(Some(512)), Ok(Some(512))]),
            NarrowPrefixConsensus::Admit { use_prefix: false }
        ));
        assert!(matches!(
            run_prefix([
                Ok(Some(512)),
                Err(crate::Error::admission(crate::AdmissionError::Capacity, "full")),
                Ok(Some(512)),
                Ok(Some(512)),
            ]),
            NarrowPrefixConsensus::CapacityDeferred
        ));
        assert!(matches!(
            run_prefix([
                Ok(Some(512)),
                Err(crate::Error::admission(crate::AdmissionError::Capacity, "full")),
                Err(crate::Error::admission(crate::AdmissionError::Invalid, "bad")),
                Ok(Some(512)),
            ]),
            NarrowPrefixConsensus::Rejected(crate::Error::Admission(crate::AdmissionError::Invalid(_)))
        ));

        // 2. Narrow -> Wide transition flips mode atomically and ORs cancel masks.
        let mut handles = Vec::new();
        for rank in 0..4 {
            let c = coord.clone();
            let s = stop.clone();
            handles.push(std::thread::spawn(move || {
                let status = NarrowRankStatus {
                    active_count: 3,
                    parked_count: 1,
                    pending_count: 1,
                    cancels: NarrowCancelMasks::from_u64(
                        if rank == 2 { 1 << 1 } else { 0 },
                        if rank == 1 { 1 } else { 0 },
                        if rank == 3 { 1 } else { 0 },
                    ),
                    retry_deferred: false,
                    proposed_step: Some(NarrowStep::Idle),
                    ..Default::default()
                };
                c.agree_narrow_cycle(rank, status, &s, |surviving, cancels, pressure, retry, _| {
                    assert!(pressure.is_none());
                    assert!(!retry);
                    assert_eq!(surviving.active, 2);
                    assert_eq!(surviving.parked, 0);
                    assert_eq!(surviving.pending, 0);
                    NarrowCycleDecision::TransitionToWide { cancels }
                })
                .unwrap()
                .1
            }));
        }
        let expected_cancels = NarrowCancelMasks::from_u64(1 << 1, 1, 1);
        for h in handles {
            assert_eq!(
                h.join().unwrap(),
                NarrowCycleDecision::TransitionToWide {
                    cancels: expected_cancels.clone(),
                }
            );
        }
        assert_eq!(coord.mode(), ExecutionMode::Wide);

        // 3. Wide -> Narrow re-entry happens only when all ranks are idle and can_reenter_narrow is true.
        let mut handles = Vec::new();
        for rank in 0..4 {
            let c = coord.clone();
            let s = stop.clone();
            handles.push(std::thread::spawn(move || {
                c.agree_wave_with_reentry(rank, DpEpRankProposal::default(), true, &s, || true)
                    .unwrap()
                    .1
            }));
        }
        for h in handles {
            assert_eq!(h.join().unwrap(), DpEpRankWave::ReturnToNarrow);
        }
        assert_eq!(coord.mode(), ExecutionMode::Narrow);
    }

    #[test]
    fn narrow_barriers_reject_duplicate_rank_and_abort_on_leader_panic() {
        let mut manifest = dp_ep_manifest();
        manifest
            .graphs
            .push(graph("narrow-prefill256", GraphKind::Prefill, 1, 256, 0, 0));
        manifest
            .graphs
            .push(graph("narrow-resume1", GraphKind::Resume, 1, 1, 0, 0));
        manifest
            .graphs
            .push(graph("narrow-speculative1x1", GraphKind::Speculative, 1, 1, 1, 0));
        let catalog = DpEpCatalog::from_manifest(
            &manifest,
            ParallelismContract::DpEp {
                world_size: 2,
                ep_hetero_recv_tokens: 8192,
                ep_max_local_tokens: 4096,
                dp_ep_narrow_max_fleet_concurrency: 2,
            },
        )
        .unwrap();

        // 1. Duplicate rank arrival rejected in agree_narrow_cycle.
        {
            let coord = Arc::new(DpEpCoordinator::new(catalog.clone()));
            let stop = Arc::new(AtomicBool::new(false));
            let c0 = coord.clone();
            let s0 = stop.clone();
            let t0 = std::thread::spawn(move || {
                c0.agree_narrow_cycle(0, NarrowRankStatus::default(), &s0, |_, cancels, _, _, step| {
                    NarrowCycleDecision::Step { cancels, step }
                })
            });
            for _ in 0..200 {
                if coord.any_waiting_at_wave() {
                    break;
                }
                std::thread::sleep(Duration::from_millis(1));
            }
            let dup = coord.agree_narrow_cycle(
                0,
                NarrowRankStatus::default(),
                &stop,
                |_, cancels, _, _, step| NarrowCycleDecision::Step { cancels, step },
            );
            assert!(dup.is_err(), "duplicate agree_narrow_cycle must fail");
            // Rank 1 can still arrive and complete the generation cleanly.
            let r1 = coord.agree_narrow_cycle(
                1,
                NarrowRankStatus::default(),
                &stop,
                |_, cancels, _, _, step| NarrowCycleDecision::Step { cancels, step },
            );
            assert!(r1.is_ok());
            assert!(t0.join().unwrap().is_ok());
        }

        // 2. Duplicate rank arrival rejected in agree_narrow_prefix.
        {
            let coord = Arc::new(DpEpCoordinator::new(catalog.clone()));
            let c0 = coord.clone();
            let t0 = std::thread::spawn(move || c0.agree_narrow_prefix(0, Ok(Some(64))));
            for _ in 0..200 {
                if coord.state.lock().unwrap().prefix_arrived == 1 {
                    break;
                }
                std::thread::sleep(Duration::from_millis(1));
            }
            assert!(
                coord.agree_narrow_prefix(0, Ok(Some(64))).is_err(),
                "duplicate agree_narrow_prefix must fail"
            );
            assert!(matches!(
                coord.agree_narrow_prefix(1, Ok(Some(64))).unwrap(),
                NarrowPrefixConsensus::Admit { use_prefix: true }
            ));
            assert!(t0.join().unwrap().is_ok());
        }

        // 3. Cross-rank queue count divergence aborts coordinator and wakes peers.
        {
            let coord = Arc::new(DpEpCoordinator::new(catalog.clone()));
            let stop = Arc::new(AtomicBool::new(false));
            let c0 = coord.clone();
            let s0 = stop.clone();
            let t0 = std::thread::spawn(move || {
                c0.agree_narrow_cycle(
                    0,
                    NarrowRankStatus {
                        active_count: 1,
                        ..Default::default()
                    },
                    &s0,
                    |_, cancels, _, _, step| NarrowCycleDecision::Step { cancels, step },
                )
            });
            let r1 = coord.agree_narrow_cycle(
                1,
                NarrowRankStatus {
                    active_count: 2,
                    ..Default::default()
                },
                &stop,
                |_, cancels, _, _, step| NarrowCycleDecision::Step { cancels, step },
            );
            assert!(r1.is_err());
            assert!(t0.join().unwrap().is_err());
            assert!(coord.is_aborted().is_some());
        }

        // 4. Panic inside on_leader aborts coordinator and unblocks waiting peer immediately.
        {
            let coord = Arc::new(DpEpCoordinator::new(catalog.clone()));
            let stop = Arc::new(AtomicBool::new(false));
            let c0 = coord.clone();
            let s0 = stop.clone();
            let (tx, rx) = std::sync::mpsc::channel();
            let t0 = std::thread::spawn(move || {
                let res = c0.agree_narrow_cycle(
                    0,
                    NarrowRankStatus::default(),
                    &s0,
                    |_, cancels, _, _, step| NarrowCycleDecision::Step { cancels, step },
                );
                let _ = tx.send(res.is_err());
            });
            for _ in 0..200 {
                if coord.any_waiting_at_wave() {
                    break;
                }
                std::thread::sleep(Duration::from_millis(1));
            }
            let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let _ = coord.agree_narrow_cycle(
                    1,
                    NarrowRankStatus::default(),
                    &stop,
                    |_, _, _, _, _| -> NarrowCycleDecision { panic!("injected leader panic") },
                );
            }));
            assert!(panicked.is_err());
            assert_eq!(rx.recv_timeout(Duration::from_millis(500)), Ok(true));
            t0.join().unwrap();
            assert!(coord.is_aborted().is_some());
        }

        // 5. Panic inside can_reenter_narrow aborts coordinator and unblocks waiting peer immediately.
        {
            let coord = Arc::new(DpEpCoordinator::new(catalog));
            coord.mode.store(ExecutionMode::Wide as u8, Ordering::Release);
            let stop = Arc::new(AtomicBool::new(false));
            let c0 = coord.clone();
            let s0 = stop.clone();
            let (tx, rx) = std::sync::mpsc::channel();
            let t0 = std::thread::spawn(move || {
                let res = c0.agree_wave_with_reentry(
                    0,
                    DpEpRankProposal::default(),
                    true,
                    &s0,
                    || false,
                );
                let _ = tx.send(res.is_err());
            });
            for _ in 0..200 {
                if coord.any_waiting_at_wave() {
                    break;
                }
                std::thread::sleep(Duration::from_millis(1));
            }
            let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let _ = coord.agree_wave_with_reentry(
                    1,
                    DpEpRankProposal::default(),
                    true,
                    &stop,
                    || -> bool { panic!("injected reentry panic") },
                );
            }));
            assert!(panicked.is_err());
            assert_eq!(rx.recv_timeout(Duration::from_millis(500)), Ok(true));
            t0.join().unwrap();
            assert!(coord.is_aborted().is_some());
        }
    }

    #[test]
    fn dp_ep_dual_mode_coordinator_bounded_invariants() {
        // Bounded exhaustive state sweep over 3-rank prefix consensus outcomes and
        // Narrow <-> Wide mode transitions across 24 cycles.
        let mut manifest = dp_ep_manifest();
        manifest
            .graphs
            .push(graph("narrow-prefill256", GraphKind::Prefill, 1, 256, 0, 0));
        manifest
            .graphs
            .push(graph("narrow-resume1", GraphKind::Resume, 1, 1, 0, 0));
        manifest
            .graphs
            .push(graph("narrow-speculative1x1", GraphKind::Speculative, 1, 1, 1, 0));
        let catalog = DpEpCatalog::from_manifest(
            &manifest,
            ParallelismContract::DpEp {
                world_size: 3,
                ep_hetero_recv_tokens: 8192,
                ep_max_local_tokens: 4096,
                dp_ep_narrow_max_fleet_concurrency: 2,
            },
        )
        .unwrap();
        let coord = Arc::new(DpEpCoordinator::new(catalog));
        let outcomes = [0u8, 1, 2, 3, 4]; // None, Some(0), Some(64), Some(128), Capacity, plus Invalid below
        let mk = |code: u8| -> std::result::Result<Option<u64>, crate::Error> {
            match code {
                0 => Ok(None),
                1 => Ok(Some(0)),
                2 => Ok(Some(64)),
                3 => Ok(Some(128)),
                4 => Err(crate::Error::admission(crate::AdmissionError::Capacity, "cap")),
                _ => Err(crate::Error::admission(crate::AdmissionError::Invalid, "inv")),
            }
        };
        let mut checked_prefix = 0usize;
        for &a in &[0u8, 1, 2, 3, 4, 5] {
            for &b in &outcomes {
                for &c in &[0u8, 2, 4, 5] {
                    let triplet = [a, b, c];
                    let handles: Vec<_> = triplet
                        .into_iter()
                        .enumerate()
                        .map(|(r, code)| {
                            let cc = coord.clone();
                            std::thread::spawn(move || cc.agree_narrow_prefix(r, mk(code)).unwrap())
                        })
                        .collect();
                    let res: Vec<_> = handles.into_iter().map(|h| h.join().unwrap()).collect();
                    let expect_reject = triplet.contains(&5);
                    let expect_cap = !expect_reject && triplet.contains(&4);
                    let expect_hit = !expect_reject
                        && !expect_cap
                        && triplet[0] == triplet[1]
                        && triplet[1] == triplet[2]
                        && matches!(triplet[0], 2 | 3);
                    for item in &res {
                        match item {
                            NarrowPrefixConsensus::Rejected(_) => assert!(expect_reject),
                            NarrowPrefixConsensus::CapacityDeferred => assert!(expect_cap),
                            NarrowPrefixConsensus::Admit { use_prefix } => {
                                assert!(!expect_reject && !expect_cap);
                                assert_eq!(*use_prefix, expect_hit);
                            }
                        }
                    }
                    checked_prefix += 1;
                }
            }
        }
        assert_eq!(checked_prefix, 120);

        // Mode-transition round trips: Narrow -> Wide -> stay Wide (non-idle or !can_reenter) -> Narrow.
        let stop = Arc::new(AtomicBool::new(false));
        for round in 0..8usize {
            assert_eq!(coord.mode(), ExecutionMode::Narrow);
            let burst = round % 2 == 0;
            let handles: Vec<_> = (0..3)
                .map(|r| {
                    let cc = coord.clone();
                    let ss = stop.clone();
                    std::thread::spawn(move || {
                        let status = NarrowRankStatus {
                            active_count: 2,
                            parked_count: 1,
                            pending_count: 0,
                            cancels: NarrowCancelMasks::from_u64(
                                if r == (round % 3) { 1 } else { 0 },
                                0,
                                0,
                            ),
                            retry_deferred: false,
                            proposed_step: Some(NarrowStep::Idle),
                            ..Default::default()
                        };
                        cc.agree_narrow_cycle(r, status, &ss, |surv, cancels, pressure, retry, step| {
                            assert!(pressure.is_none());
                            assert!(!retry);
                            assert_eq!(surv.total(), 2);
                            if burst {
                                NarrowCycleDecision::TransitionToWide { cancels }
                            } else {
                                NarrowCycleDecision::Step { cancels, step }
                            }
                        })
                        .unwrap()
                        .1
                    })
                })
                .collect();
            let outs: Vec<_> = handles.into_iter().map(|h| h.join().unwrap()).collect();
            assert!(outs.windows(2).all(|w| w[0] == w[1]));
            if !burst {
                assert_eq!(coord.mode(), ExecutionMode::Narrow);
                continue;
            }
            assert_eq!(coord.mode(), ExecutionMode::Wide);
            // Non-idle rank blocks ReturnToNarrow.
            let stay_handles: Vec<_> = (0..3)
                .map(|r| {
                    let cc = coord.clone();
                    let ss = stop.clone();
                    std::thread::spawn(move || {
                        cc.agree_wave_with_reentry(r, DpEpRankProposal::default(), r != 1, &ss, || true)
                            .unwrap()
                            .1
                    })
                })
                .collect();
            for h in stay_handles {
                assert_eq!(h.join().unwrap(), DpEpRankWave::Idle);
            }
            assert_eq!(coord.mode(), ExecutionMode::Wide);
            // All idle + can_reenter=false stays Wide.
            let deny_handles: Vec<_> = (0..3)
                .map(|r| {
                    let cc = coord.clone();
                    let ss = stop.clone();
                    std::thread::spawn(move || {
                        cc.agree_wave_with_reentry(r, DpEpRankProposal::default(), true, &ss, || false)
                            .unwrap()
                            .1
                    })
                })
                .collect();
            for h in deny_handles {
                assert_eq!(h.join().unwrap(), DpEpRankWave::Idle);
            }
            assert_eq!(coord.mode(), ExecutionMode::Wide);
            // All idle + can_reenter=true returns to Narrow atomically across all 3 ranks.
            let ret_handles: Vec<_> = (0..3)
                .map(|r| {
                    let cc = coord.clone();
                    let ss = stop.clone();
                    std::thread::spawn(move || {
                        cc.agree_wave_with_reentry(r, DpEpRankProposal::default(), true, &ss, || true)
                            .unwrap()
                            .1
                    })
                })
                .collect();
            for h in ret_handles {
                assert_eq!(h.join().unwrap(), DpEpRankWave::ReturnToNarrow);
            }
            assert_eq!(coord.mode(), ExecutionMode::Narrow);
        }
        assert_eq!(coord.wave_waiters.load(Ordering::Acquire), 0);
    }

    #[test]
    fn narrow_cycle_ors_retry_deferred_and_commit_consensus_classifies_outcomes() {
        let mut manifest = dp_ep_manifest();
        manifest
            .graphs
            .push(graph("narrow-prefill256", GraphKind::Prefill, 1, 256, 0, 0));
        manifest
            .graphs
            .push(graph("narrow-resume1", GraphKind::Resume, 1, 1, 0, 0));
        manifest
            .graphs
            .push(graph("narrow-speculative1x1", GraphKind::Speculative, 1, 1, 1, 0));
        let catalog = DpEpCatalog::from_manifest(
            &manifest,
            ParallelismContract::DpEp {
                world_size: 3,
                ep_hetero_recv_tokens: 8192,
                ep_max_local_tokens: 4096,
                dp_ep_narrow_max_fleet_concurrency: 2,
            },
        )
        .unwrap();
        let coord = Arc::new(DpEpCoordinator::new(catalog));
        let stop = Arc::new(AtomicBool::new(false));

        // Any single rank requesting `retry_deferred` produces a unanimous `RetryDeferred` cycle.
        for trigger_rank in [None, Some(0usize), Some(2usize)] {
            let handles: Vec<_> = (0..3)
                .map(|r| {
                    let c = coord.clone();
                    let s = stop.clone();
                    std::thread::spawn(move || {
                        let status = NarrowRankStatus {
                            active_count: 1,
                            pending_count: 1,
                            retry_deferred: trigger_rank == Some(r),
                            proposed_step: Some(NarrowStep::Idle),
                            ..Default::default()
                        };
                        c.agree_narrow_cycle(r, status, &s, |_, cancels, pressure, retry, step| {
                            assert!(pressure.is_none());
                            if retry {
                                NarrowCycleDecision::RetryDeferred { cancels }
                            } else {
                                NarrowCycleDecision::Step { cancels, step }
                            }
                        })
                        .unwrap()
                        .1
                    })
                })
                .collect();
            let expected = if trigger_rank.is_some() {
                NarrowCycleDecision::RetryDeferred {
                    cancels: NarrowCancelMasks::default(),
                }
            } else {
                NarrowCycleDecision::Step {
                    cancels: NarrowCancelMasks::default(),
                    step: NarrowStep::Idle,
                }
            };
            for h in handles {
                assert_eq!(h.join().unwrap(), expected);
            }
        }

        let run_commit =
            |entries: [std::result::Result<NarrowCommittedAdmission, crate::Error>; 3]| {
                let handles: Vec<_> = entries
                    .into_iter()
                    .enumerate()
                    .map(|(r, entry)| {
                        let c = coord.clone();
                        std::thread::spawn(move || c.agree_narrow_commit(r, entry).unwrap())
                    })
                    .collect();
                handles
                    .into_iter()
                    .map(|h| h.join().unwrap())
                    .collect::<Vec<_>>()
            };
        let restore70 = NarrowCommittedAdmission {
            slot: 0,
            is_restore: true,
            consumed_tokens: 70,
        };
        let restore128 = NarrowCommittedAdmission {
            slot: 0,
            is_restore: true,
            consumed_tokens: 128,
        };
        let cold0 = NarrowCommittedAdmission {
            slot: 0,
            is_restore: false,
            consumed_tokens: 0,
        };
        let slot1 = NarrowCommittedAdmission {
            slot: 1,
            is_restore: true,
            consumed_tokens: 70,
        };
        assert!(run_commit([Ok(restore70), Ok(restore70), Ok(restore70)])
            .iter()
            .all(|c| matches!(c, NarrowCommitConsensus::Committed(v) if *v == restore70)));
        assert!(run_commit([Ok(cold0), Ok(restore70), Ok(restore70)])
            .iter()
            .all(|c| matches!(c, NarrowCommitConsensus::RetryCold)));
        assert!(run_commit([Ok(restore70), Ok(restore128), Ok(restore70)])
            .iter()
            .all(|c| matches!(c, NarrowCommitConsensus::RetryCold)));
        assert!(run_commit([Ok(restore70), Ok(slot1), Ok(restore70)])
            .iter()
            .all(|c| matches!(c, NarrowCommitConsensus::Diverged(_))));
        assert!(run_commit([
            Ok(restore70),
            Err(crate::Error::admission(crate::AdmissionError::Capacity, "full")),
            Ok(cold0),
        ])
        .iter()
        .all(|c| matches!(c, NarrowCommitConsensus::CapacityDeferred)));
        assert!(run_commit([
            Err(crate::Error::admission(crate::AdmissionError::Capacity, "full")),
            Err(crate::Error::admission(crate::AdmissionError::Invalid, "bad")),
            Ok(restore70),
        ])
        .iter()
        .all(|c| matches!(
            c,
            NarrowCommitConsensus::Rejected(crate::Error::Admission(
                crate::AdmissionError::Invalid(_)
            ))
        )));

        // Duplicate rank arrival within one commit generation fails without poisoning waiting peers.
        let c0 = coord.clone();
        let t0 = std::thread::spawn(move || c0.agree_narrow_commit(0, Ok(cold0)));
        for _ in 0..200 {
            if coord.state.lock().unwrap().commit_arrived == 1 {
                break;
            }
            std::thread::sleep(Duration::from_millis(1));
        }
        assert!(coord.agree_narrow_commit(0, Ok(cold0)).is_err());
        let c1 = coord.clone();
        let t1 = std::thread::spawn(move || c1.agree_narrow_commit(1, Ok(cold0)));
        assert!(matches!(
            coord.agree_narrow_commit(2, Ok(cold0)).unwrap(),
            NarrowCommitConsensus::Committed(v) if v == cold0
        ));
        assert!(t0.join().unwrap().is_ok());
        assert!(t1.join().unwrap().is_ok());
    }

    #[test]
    fn narrow_cycle_validates_fingerprint_aggregates_pressure_and_gates_prepare() {
        let mut manifest = dp_ep_manifest();
        manifest
            .graphs
            .push(graph("narrow-prefill256", GraphKind::Prefill, 1, 256, 0, 0));
        manifest
            .graphs
            .push(graph("narrow-resume1", GraphKind::Resume, 1, 1, 0, 0));
        manifest
            .graphs
            .push(graph("narrow-speculative1x1", GraphKind::Speculative, 1, 1, 1, 0));
        let catalog = DpEpCatalog::from_manifest(
            &manifest,
            ParallelismContract::DpEp {
                world_size: 3,
                ep_hetero_recv_tokens: 8192,
                ep_max_local_tokens: 4096,
                dp_ep_narrow_max_fleet_concurrency: 2,
            },
        )
        .unwrap();

        // Single-rank starvation resolves unanimously to PreemptSlot; FinishEarly takes priority.
        let coord = Arc::new(DpEpCoordinator::new(catalog.clone()));
        let stop = Arc::new(AtomicBool::new(false));
        let run_pressure = |pressures: [NarrowReservationPressure; 3], victim: Option<u32>| {
            let handles: Vec<_> = (0..3)
                .map(|r| {
                    let c = coord.clone();
                    let s = stop.clone();
                    let status = NarrowRankStatus {
                        active_count: 2,
                        queue_fingerprint: 0x1234_5678_9abc_def0,
                        newest_decode_slot: victim,
                        pressure: pressures[r],
                        proposed_step: Some(NarrowStep::Idle),
                        ..Default::default()
                    };
                    std::thread::spawn(move || {
                        c.agree_narrow_cycle(r, status, &s, |_, cancels, pressure, _, step| {
                            match pressure {
                                Some(action) => NarrowCycleDecision::RelievePressure { action },
                                None => NarrowCycleDecision::Step { cancels, step },
                            }
                        })
                    })
                })
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect::<Vec<_>>()
        };
        let none = NarrowReservationPressure::default();
        let starved = NarrowReservationPressure {
            finish_early_mask: LaneMask::default(),
            starved: true,
        };
        let finish0 = NarrowReservationPressure {
            finish_early_mask: LaneMask::default().with(0),
            starved: false,
        };
        let finish130 = NarrowReservationPressure {
            finish_early_mask: LaneMask::default().with(130),
            starved: false,
        };
        let finish255 = NarrowReservationPressure {
            finish_early_mask: LaneMask::default().with(255),
            starved: true,
        };
        for out in run_pressure([none, starved, none], Some(1)) {
            assert_eq!(
                out.unwrap().1,
                NarrowCycleDecision::RelievePressure {
                    action: NarrowPressureAction::PreemptSlot(1),
                }
            );
        }
        for out in run_pressure([none, starved, finish0], Some(1)) {
            assert_eq!(
                out.unwrap().1,
                NarrowCycleDecision::RelievePressure {
                    action: NarrowPressureAction::FinishEarly(LaneMask::default().with(0)),
                }
            );
        }
        for out in run_pressure([finish130, none, finish255], Some(1)) {
            assert_eq!(
                out.unwrap().1,
                NarrowCycleDecision::RelievePressure {
                    action: NarrowPressureAction::FinishEarly(
                        LaneMask::default().with(130).with(255),
                    ),
                }
            );
        }

        // Queue fingerprint mismatch aborts fail-closed with ExecutionError::State.
        let fp_coord = Arc::new(DpEpCoordinator::new(catalog.clone()));
        let fp_handles: Vec<_> = (0..3)
            .map(|r| {
                let c = fp_coord.clone();
                let s = stop.clone();
                let status = NarrowRankStatus {
                    parked_count: 2,
                    queue_fingerprint: if r == 0 { 0xaaaa } else { 0xbbbb },
                    ..Default::default()
                };
                std::thread::spawn(move || {
                    c.agree_narrow_cycle(r, status, &s, |_, cancels, _, _, step| {
                        NarrowCycleDecision::Step { cancels, step }
                    })
                })
            })
            .collect();
        for h in fp_handles {
            assert!(matches!(
                h.join().unwrap(),
                Err(crate::Error::Execution(crate::ExecutionError::State(_)))
            ));
        }
        assert!(fp_coord.is_aborted().is_some());

        // Mismatched newest_decode_slot aborts fail-closed.
        let victim_coord = Arc::new(DpEpCoordinator::new(catalog.clone()));
        let victim_handles: Vec<_> = (0..3)
            .map(|r| {
                let c = victim_coord.clone();
                let s = stop.clone();
                let status = NarrowRankStatus {
                    active_count: 2,
                    newest_decode_slot: Some(if r == 2 { 0 } else { 1 }),
                    ..Default::default()
                };
                std::thread::spawn(move || {
                    c.agree_narrow_cycle(r, status, &s, |_, cancels, _, _, step| {
                        NarrowCycleDecision::Step { cancels, step }
                    })
                })
            })
            .collect();
        for h in victim_handles {
            assert!(matches!(
                h.join().unwrap(),
                Err(crate::Error::Execution(crate::ExecutionError::State(_)))
            ));
        }

        // Starvation reported with no preemptable decode slot fails closed.
        let no_victim = run_pressure([starved, none, none], None);
        for out in no_victim {
            assert!(matches!(
                out,
                Err(crate::Error::Execution(crate::ExecutionError::State(_)))
            ));
        }

        // agree_narrow_prepare releases on unanimous Ok, rejects duplicates, and aborts on peer Err.
        let prep_coord = Arc::new(DpEpCoordinator::new(catalog));
        let p0 = prep_coord.clone();
        let t0 = std::thread::spawn(move || p0.agree_narrow_prepare(0, Ok(())));
        for _ in 0..200 {
            if prep_coord.state.lock().unwrap().prepare_arrived == 1 {
                break;
            }
            std::thread::sleep(Duration::from_millis(1));
        }
        assert!(prep_coord.agree_narrow_prepare(0, Ok(())).is_err());
        let p1 = prep_coord.clone();
        let t1 = std::thread::spawn(move || p1.agree_narrow_prepare(1, Ok(())));
        assert!(prep_coord.agree_narrow_prepare(2, Ok(())).is_ok());
        assert!(t0.join().unwrap().is_ok());
        assert!(t1.join().unwrap().is_ok());

        let w0 = prep_coord.clone();
        let (tx, rx) = std::sync::mpsc::channel();
        let waiter = std::thread::spawn(move || {
            let _ = tx.send(w0.agree_narrow_prepare(0, Ok(())));
        });
        for _ in 0..200 {
            if prep_coord.state.lock().unwrap().prepare_arrived == 1 {
                break;
            }
            std::thread::sleep(Duration::from_millis(1));
        }
        let err = crate::Error::execution(
            crate::ExecutionError::State,
            "prompt slice exceeds admission",
        );
        assert!(prep_coord.agree_narrow_prepare(1, Err(err)).is_err());
        assert!(rx.recv_timeout(Duration::from_millis(500)).unwrap().is_err());
        waiter.join().unwrap();
        assert!(prep_coord.is_aborted().is_some());
    }

    #[test]
    fn narrow_cancel_masks_preserve_indices_above_64_without_empty_alloc() {
        let empty = NarrowCancelMasks::default();
        assert!(!empty.any());
        assert_eq!(empty.active.capacity(), 0);
        assert_eq!(empty.parked.capacity(), 0);
        assert_eq!(empty.pending.capacity(), 0);

        let mut m0 = NarrowCancelMasks::default();
        NarrowCancelMasks::set_word_bit(&mut m0.active, 130);
        let mut m1 = NarrowCancelMasks::default();
        NarrowCancelMasks::set_word_bit(&mut m1.parked, 70);
        NarrowCancelMasks::set_word_bit(&mut m1.pending, 520);
        let merged = m0.bit_or(&m1);
        assert!(merged.any());
        assert!(NarrowCancelMasks::has_word_bit(&merged.active, 130));
        assert!(NarrowCancelMasks::has_word_bit(&merged.parked, 70));
        assert!(NarrowCancelMasks::has_word_bit(&merged.pending, 520));
        assert!(!NarrowCancelMasks::has_word_bit(&merged.active, 2));
        assert_eq!(NarrowCancelMasks::count_words(&merged.active), 1);
        assert_eq!(NarrowCancelMasks::count_words(&merged.parked), 1);
        assert_eq!(NarrowCancelMasks::count_words(&merged.pending), 1);
    }

    /// Reference pre-change streaming `XxHash3_64::with_seed` fingerprinter for bit-exact
    /// differential verification and A/B benchmarking.
    fn ref_prefix_fingerprints_streaming(tokens: &[u32]) -> (Vec<(usize, u64)>, u64) {
        let full_blocks = tokens.len() / ROUTER_PREFIX_BLOCK_TOKENS;
        let rem = tokens.len() % ROUTER_PREFIX_BLOCK_TOKENS;
        let mut out = Vec::with_capacity(full_blocks + usize::from(rem > 0));
        let mut prev = 0u64;
        let mut block_bytes = [0u8; ROUTER_PREFIX_BLOCK_TOKENS * 4];
        for (idx, chunk) in tokens.chunks_exact(ROUTER_PREFIX_BLOCK_TOKENS).enumerate() {
            for (dst, &tok) in block_bytes.chunks_exact_mut(4).zip(chunk) {
                dst.copy_from_slice(&tok.to_le_bytes());
            }
            let len = (idx + 1) * ROUTER_PREFIX_BLOCK_TOKENS;
            let mut h = XxHash3_64::with_seed(prev);
            h.write(&(len as u64).to_le_bytes());
            h.write(&block_bytes);
            prev = h.finish();
            out.push((len, prev));
        }
        if rem > 0 {
            let tail = &tokens[full_blocks * ROUTER_PREFIX_BLOCK_TOKENS..];
            let mut h = XxHash3_64::with_seed(prev);
            h.write(&(tokens.len() as u64).to_le_bytes());
            let byte_len = rem * 4;
            for (dst, &tok) in block_bytes[..byte_len].chunks_exact_mut(4).zip(tail) {
                dst.copy_from_slice(&tok.to_le_bytes());
            }
            h.write(&block_bytes[..byte_len]);
            let full_hash = h.finish();
            out.push((tokens.len(), full_hash));
            (out, full_hash)
        } else if tokens.is_empty() {
            let mut h = XxHash3_64::with_seed(0);
            h.write(&0u64.to_le_bytes());
            (out, h.finish())
        } else {
            (out, prev)
        }
    }

    #[test]
    fn prefix_fingerprints_oneshot_matches_streaming_xxh3_bit_for_bit() {
        let mut scratch = Vec::new();
        // Sweep every length 0..=160 (covering every tail mod 64, including the 32-token /
        // 128-byte and 58..61-token / 240-byte `twox-hash` XXH3 cutoff boundaries) plus a
        // multi-block grid up to 8,255 tokens.
        let mut lengths: Vec<usize> = (0..=160).collect();
        for blocks in [3usize, 4, 7, 16, 64, 128] {
            for tail in [0usize, 1, 31, 32, 33, 58, 59, 60, 63] {
                lengths.push(blocks * 64 + tail);
            }
        }
        for len in lengths {
            let tokens: Vec<u32> = (0..len)
                .map(|i| ((i as u32).wrapping_mul(2654435761)) ^ 0x5a5a_1234)
                .collect();
            let (ref_fps, ref_full) = ref_prefix_fingerprints_streaming(&tokens);
            let got_full = prefix_fingerprints_into(&tokens, &mut scratch);
            assert_eq!(got_full, ref_full, "full hash mismatch at len={len}");
            assert_eq!(scratch, ref_fps, "fingerprint vector mismatch at len={len}");

            with_prefix_fingerprints(&tokens, |fps, full| {
                assert_eq!(full, ref_full, "scratch full hash mismatch at len={len}");
                assert_eq!(fps, ref_fps.as_slice(), "scratch slice mismatch at len={len}");
            });
        }
        // Prompts between `RETAIN_CAP` and `MAX_CAP` keep their buffer without thrashing;
        // prompts above `MAX_CAP` shrink back to `RETAIN_CAP` so outliers do not pin memory.
        let mid: Vec<u32> = vec![5u32; (ROUTER_FINGERPRINTS_SCRATCH_RETAIN_CAP + 32) * 64];
        with_prefix_fingerprints(&mid, |fps, _| {
            assert_eq!(fps.len(), ROUTER_FINGERPRINTS_SCRATCH_RETAIN_CAP + 32);
        });
        ROUTER_FINGERPRINTS_SCRATCH.with(|cell| {
            let g = cell.borrow();
            assert!(g.is_empty());
            assert!(g.capacity() >= ROUTER_FINGERPRINTS_SCRATCH_RETAIN_CAP + 32);
            assert!(g.capacity() <= ROUTER_FINGERPRINTS_SCRATCH_MAX_CAP);
        });
        let huge: Vec<u32> = vec![7u32; (ROUTER_FINGERPRINTS_SCRATCH_MAX_CAP + 32) * 64];
        with_prefix_fingerprints(&huge, |fps, _| {
            assert_eq!(fps.len(), ROUTER_FINGERPRINTS_SCRATCH_MAX_CAP + 32);
        });
        ROUTER_FINGERPRINTS_SCRATCH.with(|cell| {
            let g = cell.borrow();
            assert!(g.is_empty());
            assert!(g.capacity() <= ROUTER_FINGERPRINTS_SCRATCH_RETAIN_CAP);
        });
    }

    #[test]
    fn prefix_directory_compact_32b_slot_and_wide_world_parity() {
        // Compact layout guard: 32 bytes (exact half cache line, down from 64 bytes).
        assert_eq!(std::mem::size_of::<PrefixDirSlot>(), 32);

        // Exercise protected-hit MRU head no-op, promotion/demotion, and wide_ranks overflow
        // cleanup across `world_size = 4`, `64`, and `72` (> 64 ranks).
        for &world_size in &[4usize, 64, 72] {
            let mut dir = PrefixDirectory::new();
            let cap = 8usize; // protected_cap = 6, probationary = 2
            let keys: Vec<(usize, u64)> = (1..=12).map(|i| (i * 64, i as u64 * 17 + 3)).collect();

            // First insert enters probationary.
            dir.record_rank(world_size, &keys[..4], 0, cap);
            assert_eq!(dir.len(), 4);
            assert_eq!(dir.tier_len[DIR_TIER_PROBATIONARY as usize], 4);
            assert_eq!(dir.tier_len[DIR_TIER_PROTECTED as usize], 0);
            assert_eq!(dir.wide_ranks.is_empty(), world_size <= 64);

            // Second touch promotes to protected; repeated touch of MRU head is a clean no-op
            // that still updates the rank bitmask.
            dir.record_rank(world_size, &keys[..4], world_size - 1, cap);
            assert_eq!(dir.tier_len[DIR_TIER_PROTECTED as usize], 4);
            let head_key = keys[3];
            dir.record_rank(world_size, &[head_key], 1, cap);
            let ranks = dir.get_ranks(&head_key).unwrap();
            assert!(ranks.contains(0));
            assert!(ranks.contains(1));
            assert!(ranks.contains(world_size - 1));
            assert_eq!(ranks.len(), 3);

            // Record all ranks on a new entry and verify exact rank count == world_size.
            dir.record_all_ranks(world_size, &[keys[4]], cap);
            let all_ranks = dir.get_ranks(&keys[4]).unwrap();
            assert_eq!(all_ranks.len(), world_size);
            assert!(all_ranks.contains(0));
            assert!(all_ranks.contains(world_size - 1));

            // Flood beyond cap to force eviction + slot reuse; verify no stale wide_ranks leak.
            dir.record_rank(world_size, &keys[5..], 2, cap);
            assert!(dir.len() <= cap);
            let reused_key = keys[11];
            let reused_ranks = dir.get_ranks(&reused_key).unwrap();
            assert!(reused_ranks.contains(2));
            assert_eq!(reused_ranks.len(), 1);
            assert!(!reused_ranks.contains(world_size - 1));
            if world_size > 64 {
                assert_eq!(dir.wide_ranks.len(), dir.len());
            } else {
                assert!(dir.wide_ranks.is_empty());
            }
        }
    }


    #[test]
    fn coordinator_cache_line_padding_and_unit_barrier_fast_exit_and_sleepers() {
        assert_eq!(std::mem::align_of::<CachePadded<AtomicU64>>(), 64);
        assert_eq!(std::mem::align_of::<CachePadded<AtomicBool>>(), 64);

        let mut manifest = dp_ep_manifest();
        manifest
            .graphs
            .push(graph("narrow-prefill256", GraphKind::Prefill, 1, 256, 0, 0));
        manifest.graphs.push(graph(
            "narrow-terminal_prefill256",
            GraphKind::TerminalPrefill,
            1,
            256,
            0,
            0,
        ));
        manifest
            .graphs
            .push(graph("narrow-resume1", GraphKind::Resume, 1, 1, 0, 0));
        manifest.graphs.push(graph(
            "narrow-speculative1x1",
            GraphKind::Speculative,
            1,
            1,
            1,
            0,
        ));
        let catalog = DpEpCatalog::from_manifest(
            &manifest,
            ParallelismContract::DpEp {
                world_size: 4,
                ep_hetero_recv_tokens: 8192,
                ep_max_local_tokens: 4096,
                dp_ep_narrow_max_fleet_concurrency: 4,
            },
        )
        .unwrap();
        let coord = Arc::new(DpEpCoordinator::new(catalog));

        // Verify hot atomics sit on distinct 64-byte cache lines.
        let addrs = [
            std::ptr::addr_of!(coord.mode) as usize,
            std::ptr::addr_of!(coord.state) as usize,
            std::ptr::addr_of!(coord.aborted) as usize,
            std::ptr::addr_of!(coord.wave_waiters) as usize,
            std::ptr::addr_of!(coord.wave_gen_atomic) as usize,
            std::ptr::addr_of!(coord.narrow_gen_atomic) as usize,
            std::ptr::addr_of!(coord.prepare_gen_atomic) as usize,
        ];
        let lines: std::collections::HashSet<usize> = addrs.iter().map(|a| a / 64).collect();
        assert_eq!(
            lines.len(),
            addrs.len(),
            "coordinator hot fields must occupy distinct cache lines"
        );

        // Exercise 32 rounds of unit-returning `agree_narrow_prepare` across 4 threads.
        std::thread::scope(|s| {
            for r in 0..4 {
                let c = coord.clone();
                s.spawn(move || {
                    for _ in 0..32 {
                        c.agree_narrow_prepare(r, Ok(())).unwrap();
                    }
                });
            }
        });
        assert_eq!(coord.state.lock().unwrap().condvar_sleepers, 0);

        // Exercise condvar sleeper wakeup via `wait_idle` + `wake_all`.
        let stop = Arc::new(AtomicBool::new(false));
        let seen_epoch = coord.state.lock().unwrap().wake_epoch;
        let sleeper = {
            let c = coord.clone();
            let stop = stop.clone();
            std::thread::spawn(move || c.wait_idle(seen_epoch, &stop, Duration::from_secs(2)))
        };
        let wait_start = Instant::now();
        while coord.state.lock().unwrap().condvar_sleepers == 0
            && wait_start.elapsed() < Duration::from_millis(200)
        {
            std::thread::yield_now();
        }
        coord.wake_all();
        sleeper.join().unwrap().unwrap();
        assert_eq!(coord.state.lock().unwrap().condvar_sleepers, 0);

        // Verify unit barrier error aborts peers cleanly even if they sleep past spin limit.
        let err_res = std::thread::scope(|s| {
            let h0 = s.spawn(|| {
                std::thread::sleep(Duration::from_millis(1));
                coord.agree_narrow_prepare(0, Err("boom".into()))
            });
            let h1 = s.spawn(|| coord.agree_narrow_prepare(1, Ok(())));
            (h0.join().unwrap(), h1.join().unwrap())
        });
        assert!(err_res.0.is_err());
        assert!(err_res.1.is_err());
        assert_eq!(coord.state.lock().unwrap().condvar_sleepers, 0);
    }

    #[test]
    #[ignore = "CPU A/B microbenchmark; run with --release -- --ignored --nocapture --test-threads=1"]
    fn bench_dp_ep_oneshot_xxh3_and_slru_router_ab() {
        use std::hint::black_box;

        // 1. 32,768-token prompt fingerprinting (512 blocks): streaming `XxHash3_64::with_seed`
        //    vs zero-alloc `prefix_fingerprints_into` (`XxHash3_64::oneshot_with_seed` + scratch).
        let prompt_32k: Vec<u32> = (0..32_768u32)
            .map(|i| i.wrapping_mul(1_664_525).wrapping_add(1_013_904_223))
            .collect();
        const FP_ITERS: usize = 2_000;
        let mut fp_base_ms = [0.0f64; 3];
        let mut fp_opt_ms = [0.0f64; 3];
        let mut fp_opt_chk = 0u64;
        let mut scratch = Vec::new();
        for run in 0..3 {
            let mut bchk = 0u64;
            let t0 = Instant::now();
            for iter in 0..FP_ITERS {
                let (fps, full) = ref_prefix_fingerprints_streaming(black_box(&prompt_32k));
                bchk = bchk.wrapping_add(full ^ (fps.len() as u64) ^ (iter as u64));
            }
            fp_base_ms[run] = t0.elapsed().as_secs_f64() * 1e3;

            let mut ochk = 0u64;
            let t1 = Instant::now();
            for iter in 0..FP_ITERS {
                let full = prefix_fingerprints_into(black_box(&prompt_32k), &mut scratch);
                ochk = ochk.wrapping_add(full ^ (scratch.len() as u64) ^ (iter as u64));
            }
            fp_opt_ms[run] = t1.elapsed().as_secs_f64() * 1e3;
            fp_opt_chk = ochk;
            assert_ne!(fp_opt_chk, 0, "fingerprint checksum must be non-degenerate");
            assert_eq!(fp_opt_chk, bchk);
        }
        fp_base_ms.sort_by(f64::total_cmp);
        fp_opt_ms.sort_by(f64::total_cmp);

        // 2. 32B SLRU `DpRouter` vs legacy 64-token FNV-1a router baseline across
        //    10,000 multi-turn 4k-token requests sharing a 1,024-token system prompt
        //    across 256 sessions (concurrent in-flight batch of 32 requests so skew
        //    and session affinity are both exercised).
        let router = Arc::new(DpRouter::with_batch_capacities(4, 256, vec![1, 4, 16, 64, 128, 256]));
        let prompts: Vec<Vec<u32>> = (0..256u32)
            .map(|s| {
                let mut v: Vec<u32> = (0..1024u32).map(|i| i + 1).collect();
                v.extend((0..3072u32).map(|i| (s + 1) * 100_000 + i));
                v
            })
            .collect();
        const ROUTE_ITERS: usize = 10_000;
        let fnv64_route = |tokens: &[u32], loads: &[usize; 4], max_active: usize| -> usize {
            let mut h: u64 = 0xcbf29ce484222325;
            for &t in tokens.iter().take(64) {
                h ^= t as u64;
                h = h.wrapping_mul(0x100000001b3);
            }
            let pref = (h as usize) % 4;
            let min_load = *loads.iter().min().unwrap();
            if loads[pref] < max_active && loads[pref] <= min_load + 2 {
                pref
            } else {
                loads
                    .iter()
                    .enumerate()
                    .min_by_key(|&(r, &l)| (l, r))
                    .map(|(r, _)| r)
                    .unwrap()
            }
        };
        let mut fnv_ms = [0.0f64; 3];
        let mut fnv_chk = 0u64;
        let mut fnv_repeat_hits = 0usize;
        let mut fnv_repeat_total = 0usize;
        let mut fnv_rank_counts = [0usize; 4];
        for run in 0..3 {
            let mut chk = 0u64;
            let mut loads = [0usize; 4];
            let mut ring: std::collections::VecDeque<usize> = std::collections::VecDeque::with_capacity(32);
            let mut last_rank = [usize::MAX; 256];
            let mut hits = 0usize;
            let mut total = 0usize;
            let mut counts = [0usize; 4];
            let t0 = Instant::now();
            for i in 0..ROUTE_ITERS {
                if ring.len() == 32 {
                    let done = ring.pop_front().unwrap();
                    loads[done] -= 1;
                }
                let sid = i & 255;
                let rank = fnv64_route(black_box(&prompts[sid]), &loads, 256);
                loads[rank] += 1;
                ring.push_back(rank);
                counts[rank] += 1;
                if last_rank[sid] != usize::MAX {
                    total += 1;
                    if last_rank[sid] == rank {
                        hits += 1;
                    }
                }
                last_rank[sid] = rank;
                chk = chk.wrapping_add((rank as u64).wrapping_mul(31).wrapping_add(i as u64));
            }
            fnv_ms[run] = t0.elapsed().as_secs_f64() * 1e3;
            fnv_chk = chk;
            fnv_repeat_hits = hits;
            fnv_repeat_total = total;
            fnv_rank_counts = counts;
        }
        fnv_ms.sort_by(f64::total_cmp);

        let mut route_ms = [0.0f64; 3];
        let mut route_chk = 0u64;
        let mut slru_repeat_hits = 0usize;
        let mut slru_repeat_total = 0usize;
        let mut slru_rank_counts = [0usize; 4];
        for run in 0..3 {
            let r_inst = Arc::new(DpRouter::with_batch_capacities(4, 256, vec![1, 4, 16, 64, 128, 256]));
            let mut chk = 0u64;
            let mut ring = std::collections::VecDeque::with_capacity(32);
            let mut last_rank = [usize::MAX; 256];
            let mut hits = 0usize;
            let mut total = 0usize;
            let mut counts = [0usize; 4];
            let t0 = Instant::now();
            for i in 0..ROUTE_ITERS {
                if ring.len() == 32 {
                    let _ = ring.pop_front();
                }
                let sid = i & 255;
                let p = &prompts[sid];
                let (rank, guard) = r_inst.route(black_box(p));
                counts[rank] += 1;
                if last_rank[sid] != usize::MAX {
                    total += 1;
                    if last_rank[sid] == rank {
                        hits += 1;
                    }
                }
                last_rank[sid] = rank;
                ring.push_back(guard);
                chk = chk.wrapping_add((rank as u64).wrapping_mul(31).wrapping_add(i as u64));
            }
            route_ms[run] = t0.elapsed().as_secs_f64() * 1e3;
            route_chk = chk;
            slru_repeat_hits = hits;
            slru_repeat_total = total;
            slru_rank_counts = counts;
        }
        let _ = router;
        route_ms.sort_by(f64::total_cmp);

        println!(
            "BENCH_DP_EP_FINGERPRINT_32K base_med_ms={:.2} ({:.2},{:.2},{:.2}) opt_med_ms={:.2} ({:.2},{:.2},{:.2}) speedup={:.2}x chk={}",
            fp_base_ms[1],
            fp_base_ms[0],
            fp_base_ms[1],
            fp_base_ms[2],
            fp_opt_ms[1],
            fp_opt_ms[0],
            fp_opt_ms[1],
            fp_opt_ms[2],
            fp_base_ms[1] / fp_opt_ms[1],
            fp_opt_chk
        );
        println!(
            "BENCH_DP_EP_ROUTER_FNV64_BASELINE_4K_10K med_ms={:.2} ({:.2},{:.2},{:.2}) us_per_route={:.2} session_affinity={}/{} ({:.1}%) ranks={:?} chk={}",
            fnv_ms[1],
            fnv_ms[0],
            fnv_ms[1],
            fnv_ms[2],
            fnv_ms[1] * 1e3 / ROUTE_ITERS as f64,
            fnv_repeat_hits,
            fnv_repeat_total,
            100.0 * fnv_repeat_hits as f64 / fnv_repeat_total.max(1) as f64,
            fnv_rank_counts,
            fnv_chk
        );
        println!(
            "BENCH_DP_EP_ROUTER_SLRU_4K_10K med_ms={:.2} ({:.2},{:.2},{:.2}) us_per_route={:.2} session_affinity={}/{} ({:.1}%) ranks={:?} slot_bytes={} chk={}",
            route_ms[1],
            route_ms[0],
            route_ms[1],
            route_ms[2],
            route_ms[1] * 1e3 / ROUTE_ITERS as f64,
            slru_repeat_hits,
            slru_repeat_total,
            100.0 * slru_repeat_hits as f64 / slru_repeat_total.max(1) as f64,
            slru_rank_counts,
            std::mem::size_of::<PrefixDirSlot>(),
            route_chk
        );
    }
}
