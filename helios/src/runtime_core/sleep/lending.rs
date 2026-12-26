/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Transfer whole device handles between two reserved address ranges at a replay boundary.

use super::{RankVmmState, WAKE_TUNING_TIMEOUT};
use crate::{
    Result,
    runtime_core::{
        Core, NativeResources, UnreadyAccessSet,
        cache_memory::{ChunkTier, Layout},
        format::{Allocation, Node, invalid},
        node_unready_usage, payload,
        peer_access::grant_mappings,
        protobuf, referenced_tuning_graph_names,
    },
};
use flare_selene::CacheGeometry;
use std::{
    sync::{
        Arc, Mutex, Weak,
        atomic::{AtomicU64, Ordering},
    },
    time::Instant,
};

#[cfg(test)]
mod tests;

pub(crate) const BLOCK: u64 = 2 << 20;

impl NativeResources {
    pub(in crate::runtime_core) fn validate_pool_initializer(
        &self,
        files: &impl payload::Files,
        core: &Core,
    ) -> Result<()> {
        let exec = core
            .execution
            .as_ref()
            .ok_or_else(|| invalid("missing execution contract"))?;
        let tuners = referenced_tuning_graph_names(exec);
        let [name] = tuners.as_slice() else {
            return Err(invalid("KV lending requires exactly one pool initializer"));
        };
        let graph = core
            .graphs
            .iter()
            .find(|g| &g.name == name)
            .ok_or_else(|| invalid("missing pool initializer"))?;
        let channel = &exec.async_transfers[0];
        let control = channel
            .control
            .as_ref()
            .ok_or_else(|| invalid("missing control buffer"))?;
        let address = (self.allocation(&control.allocation)?.address as u64)
            .checked_add(control.offset)
            .ok_or_else(|| invalid("pool control address overflow"))?;
        let cache = self
            .shared_cache_plan
            .as_ref()
            .ok_or_else(|| invalid("missing KV backing"))?;
        let mut kv = UnreadyAccessSet::default();
        for name in &cache.allocation_names {
            let storage = self.allocation(name)?;
            kv.allocations.insert(name.clone());
            let base = storage.address as u64;
            let end = base
                .checked_add(storage.nbytes as u64)
                .ok_or_else(|| invalid("KV address overflow"))?;
            kv.intervals.push((base, end));
        }
        kv.intervals.sort_unstable();
        let mut records = files.records(core, &graph.resource)?;
        let mut controls_pool = false;
        for _ in 0..graph.node_count {
            let node = protobuf::node(records.read()?)?;
            if node_unready_usage(
                &node,
                &Default::default(),
                &self.allocations,
                &kv,
                &Default::default(),
            ) {
                return Err(invalid("pool initializer references live KV storage"));
            }
            if let Node::Kernel { arguments, .. } = node {
                controls_pool |= arguments.iter().any(|arg| {
                    arg.relocations.iter().any(|rel| {
                        rel.target.allocation == control.allocation
                            && rel.target.offset as u64 == control.offset
                    }) || (arg.relocations.is_empty() && arg.data == address.to_le_bytes())
                });
            }
        }
        if !controls_pool {
            return Err(invalid(
                "pool initializer must bind the async transfer control header",
            ));
        }
        Ok(())
    }
}

pub(crate) struct Plan {
    pub(crate) pool: String,
    ranks: usize,
    base: u64,
    bytes: u64,
    // Descending first conflicting page, index into the shared physical cache plan.
    blocks: Vec<(u32, usize)>,
    pub(crate) reserve: u32,
    pub(crate) pages: u32,
    pub(crate) resizing: std::sync::atomic::AtomicBool,
    lent: AtomicU64,
    lends: AtomicU64,
    reclaims: AtomicU64,
}

#[cfg(any(test, feature = "server"))]
pub(crate) enum Resize {
    Startup,
    Idle,
    Demand,
    Restore,
}

/// Check the suffix at most once per uninterrupted idle interval. A resize
/// can replay the entire device pool, even for a single extra block.
#[cfg(any(test, feature = "server"))]
#[derive(Default)]
pub(crate) enum IdleLoan {
    #[default]
    Busy,
    Waiting(Instant),
    Checked,
}

#[cfg(any(test, feature = "server"))]
impl IdleLoan {
    pub(crate) fn due(&mut self, now: Instant) -> bool {
        match self {
            Self::Busy => *self = Self::Waiting(now),
            Self::Waiting(start) if now.duration_since(*start).as_secs() >= 2 => {
                *self = Self::Checked;
                return true;
            }
            _ => {}
        }
        false
    }
}

impl Plan {
    pub(in crate::runtime_core) fn new(
        pool: &Allocation,
        geometry: &CacheGeometry,
        layout: &mut Layout,
        reserve: u64,
        ceiling: u64,
    ) -> Result<Self> {
        let base = pool
            .address
            .ok_or_else(|| invalid("KV lending requires a fixed pool VA"))?;
        let bytes = pool.nbytes as u64;
        if bytes == 0
            || base % BLOCK != 0
            || bytes % BLOCK != 0
            || pool.alignment == 0
            || BLOCK % pool.alignment as u64 != 0
        {
            return Err(invalid("KV lending requires a 2 MiB aligned device pool"));
        }
        let end = ceiling.min(pool.extent() as u64);
        base.checked_add(end)
            .ok_or_else(|| invalid("device pool VA overflow"))?;
        let pages = geometry
            .page_capacity
            .try_into()
            .map_err(|_| invalid("KV page count overflow"))?;
        let blocks = layout.split_for_lending(
            geometry,
            reserve,
            (end.saturating_sub(bytes) / BLOCK) as usize,
        )?;
        Ok(Self {
            pool: pool.name.clone(),
            ranks: 1,
            base,
            bytes,
            blocks,
            reserve: reserve as u32,
            pages,
            resizing: std::sync::atomic::AtomicBool::new(false),
            lent: AtomicU64::new(0),
            lends: AtomicU64::new(0),
            reclaims: AtomicU64::new(0),
        })
    }

    pub(crate) fn metrics(&self) -> (u64, u64, u64) {
        (
            self.lent.load(Ordering::Acquire),
            self.lends.load(Ordering::Relaxed),
            self.reclaims.load(Ordering::Relaxed),
        )
    }

    fn limit(&self, count: usize) -> u32 {
        count
            .checked_sub(1)
            .map_or(self.pages, |i| self.blocks[i].0)
    }

    pub(crate) fn target(&self, keep: u32) -> (usize, u32) {
        let count = self.blocks.partition_point(|&(first, _)| first >= keep);
        (count, self.limit(count))
    }

    /// Grow only before readiness or after an idle interval. Neither path
    /// displaces a cached prefix or an aliased snapshot.
    #[cfg(any(test, feature = "server"))]
    pub(crate) fn resize_target(
        &self,
        scheduler: &crate::scheduler::RequestScheduler,
        reason: Resize,
    ) -> Option<(usize, u32)> {
        const BATCH_BLOCKS: usize = 64;
        const SPARE_PAGES: u32 = 512;
        let keep = match reason {
            Resize::Startup => scheduler.free_suffix().max(self.reserve),
            Resize::Idle => {
                let old = (self.lent.load(Ordering::Acquire) / BLOCK) as usize;
                if old == self.blocks.len()
                    || scheduler.pending_backing() != 0
                    || scheduler.active_request_count() != 0
                {
                    return None;
                }
                let keep = scheduler.free_suffix().saturating_add(SPARE_PAGES);
                let (count, limit) = self.target(keep.max(self.reserve));
                // Allow a short final batch after a reset or wake.
                return (count > old && (count == self.blocks.len() || count - old >= BATCH_BLOCKS))
                    .then_some((count, limit));
            }
            Resize::Demand => {
                let demand = scheduler.pending_backing();
                if demand == 0 {
                    return None;
                }
                // Amortize a restart over at least one batch of physical
                // handles. The startup reserve is not a refill allowance.
                let old = (self.lent.load(Ordering::Acquire) / BLOCK) as usize;
                let count = self
                    .target(demand)
                    .0
                    .min(old.saturating_sub(BATCH_BLOCKS));
                return Some((count, self.limit(count)));
            }
            Resize::Restore => self.pages,
        };
        Some(self.target(keep))
    }

    #[cfg(feature = "server")]
    pub(crate) fn pool_bytes(&self) -> u64 {
        self.bytes + self.lent.load(Ordering::Acquire)
    }

    /// Match the loan length, retaining each rank's local chunk indices. A page
    /// is unavailable if any rank needs its backing for the pool.
    pub(in crate::runtime_core) fn agree(plans: &mut [Self]) -> Result<()> {
        let ranks = plans.len();
        let first = plans
            .first()
            .ok_or_else(|| invalid("missing KV lending rank"))?;
        if plans.iter().any(|p| {
            p.pages != first.pages
                || p.reserve != first.reserve
                || p.pool != first.pool
                || p.bytes != first.bytes
        }) {
            return Err(invalid("incompatible KV lending plans"));
        }
        let count = plans.iter().map(|p| p.blocks.len()).min().unwrap();
        for i in 0..count {
            let page = plans.iter().map(|p| p.blocks[i].0).min().unwrap();
            for plan in &mut *plans {
                plan.blocks[i].0 = page;
            }
        }
        for plan in plans {
            plan.ranks = ranks;
            plan.blocks.truncate(count);
        }
        Ok(())
    }

    #[cfg(test)]
    fn transfer(&self, count: usize, perform: impl FnMut(Action) -> Result<()>) -> Result<()> {
        Self::transfer_all(&[self], count, perform)
    }

    fn transfer_all(
        plans: &[&Self],
        count: usize,
        mut perform: impl FnMut(Action) -> Result<()>,
    ) -> Result<()> {
        let first = plans
            .first()
            .ok_or_else(|| invalid("missing KV lending rank"))?;
        let old = (first.lent.load(Ordering::Acquire) / BLOCK) as usize;
        if plans.iter().any(|p| {
            p.ranks != plans.len()
                || count > p.blocks.len()
                || p.lent.load(Ordering::Acquire) != old as u64 * BLOCK
        }) {
            return Err(invalid("inconsistent KV lending ranks or pool extent"));
        }
        if old == count {
            return Ok(());
        }
        let bytes = first.bytes + count as u64 * BLOCK;
        perform(Action::Drain)?;
        if count < old {
            // No rank may return a handle before every smaller directory is live.
            perform(Action::Rebuild(bytes))?;
            perform(Action::Return(count..old))?;
        } else {
            perform(Action::Lend(old..count))?;
            perform(Action::Rebuild(bytes))?;
        }
        for plan in plans {
            plan.lends
                .fetch_add(count.saturating_sub(old) as u64, Ordering::Relaxed);
            plan.reclaims
                .fetch_add(old.saturating_sub(count) as u64, Ordering::Relaxed);
            plan.lent.store(count as u64 * BLOCK, Ordering::Release);
        }
        Ok(())
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum Action {
    Drain,
    Rebuild(u64),
    Lend(std::ops::Range<usize>),
    Return(std::ops::Range<usize>),
}

impl RankVmmState {
    fn rebuild_pool(&mut self, bytes: u64) -> Result<()> {
        let channel = &self.async_transfers[0];
        if let Some((address, len)) = channel.device_completions_span() {
            // SAFETY: All channel work drained before the generation reset.
            unsafe {
                self.driver.check(
                    "cuMemsetD8_v2(pool completions)",
                    (self.driver.zero)(address, 0, len),
                )?;
            }
        }
        self.sync_context()?;
        channel.reset_control(bytes)?;
        channel.start()?;
        let graph = self.wake_tuning_graphs[0].clone();
        self.replay_wake_tuning_graph(&graph, Instant::now() + WAKE_TUNING_TIMEOUT)?;
        self.sync_context()
    }

    fn move_block(&mut self, plan: &Plan, index: usize, lend: bool) -> Result<()> {
        let cache = self
            .shared_cache
            .as_ref()
            .ok_or_else(|| invalid("missing KV backing"))?;
        let chunk = cache
            .chunks
            .get(plan.blocks[index].1)
            .ok_or_else(|| invalid("KV lending block is missing from the physical cache plan"))?;
        if chunk.tier != ChunkTier::Device
            || chunk.read_only
            || chunk.bytes != BLOCK
            || chunk.mappings.is_empty()
            || chunk.mappings.iter().any(|(_, _, len)| *len != BLOCK)
        {
            return Err(invalid(
                "KV lending requires complete writable device handles",
            ));
        }
        let pool = [(
            plan.pool.clone(),
            plan.base + plan.bytes + index as u64 * BLOCK,
            BLOCK,
        )];
        let (src, dst) = if lend {
            (&chunk.mappings[..], &pool[..])
        } else {
            (&pool[..], &chunk.mappings[..])
        };
        for (name, _, _) in src.iter().chain(dst) {
            if !self.active_mappings.contains_key(name) {
                return Err(invalid("KV lending requires fixed VMM mappings"));
            }
        }
        let driver = &self.driver;
        let local = [(self.rank, self.device)];
        let mut handle = 0;
        // SAFETY: Both VAs remain reserved. Hold the whole physical allocation across
        // the gap between mappings; teardown owns each successful map immediately.
        unsafe {
            driver.check(
                "cuMemRetainAllocationHandle(KV)",
                (driver.physical_retain)(&mut handle, src[0].1 as *mut _),
            )?;
            let result = (|| {
                for (name, va, len) in src {
                    let ranges = self.active_mappings.get_mut(name).unwrap();
                    let pos = ranges
                        .iter()
                        .position(|r| *r == (*va, *len as usize))
                        .ok_or_else(|| invalid("missing KV lending source mapping"))?;
                    driver.check("cuMemUnmap(KV)", (driver.unmap)(*va, *len as usize))?;
                    ranges.swap_remove(pos);
                }
                for (name, va, len) in dst {
                    driver.check(
                        "cuMemMap(KV)",
                        (driver.map)(*va, *len as usize, 0, handle, 0),
                    )?;
                    self.active_mappings
                        .get_mut(name)
                        .unwrap()
                        .push((*va, *len as usize));
                    let base = self
                        .allocation_bases
                        .get(name)
                        .ok_or_else(|| invalid("missing KV lending allocation base"))?;
                    let readers = self
                        .peer_readers
                        .get(base)
                        .map_or(local.as_slice(), Vec::as_slice);
                    grant_mappings(
                        self.rank,
                        name,
                        &[(*va, *len as usize)],
                        readers,
                        |operation, address, len, access| {
                            driver.check(
                                operation,
                                (driver.access)(address, len, access.as_ptr(), access.len()),
                            )
                        },
                    )?;
                }
                driver.check(
                    "cuMemsetD8_v2(KV)",
                    (driver.zero)(dst[0].1, 0, BLOCK as usize),
                )
            })();
            let release = driver.check("cuMemRelease(KV)", (driver.physical_release)(handle));
            result.and(release)
        }
    }
}

#[derive(Clone)]
pub(crate) struct Binding {
    pub(crate) plan: Arc<Plan>,
    rank: Weak<Mutex<RankVmmState>>,
}

impl Binding {
    pub(in crate::runtime_core) fn new(plan: Arc<Plan>, rank: &Arc<Mutex<RankVmmState>>) -> Self {
        Self {
            plan,
            rank: Arc::downgrade(rank),
        }
    }

    /// The model worker owns all submissions and has retired the final graph fence.
    pub(crate) fn resize(bindings: &[&Self], count: usize) -> Result<()> {
        let owners = bindings
            .iter()
            .map(|b| {
                b.rank
                    .upgrade()
                    .ok_or_else(|| invalid("KV lending rank is closed"))
            })
            .collect::<Result<Vec<_>>>()?;
        let mut ranks = Vec::with_capacity(owners.len());
        for (i, owner) in owners.iter().enumerate() {
            if owners[..i].iter().any(|other| Arc::ptr_eq(owner, other)) {
                return Err(invalid("duplicate KV lending rank"));
            }
            let rank = owner.lock().unwrap_or_else(|e| e.into_inner());
            if rank.rank != i || rank.poisoned || rank.sleeping_level.is_some() {
                return Err(invalid("invalid KV lending transition"));
            }
            ranks.push(rank);
        }
        for rank in &mut ranks {
            rank.poisoned = true;
        }
        let plans: Vec<_> = bindings.iter().map(|b| b.plan.as_ref()).collect();
        Plan::transfer_all(&plans, count, |action| {
            // Join every rank between phases and preserve the model worker's CUDA context.
            super::run_across_ranks(&mut ranks, |rank| {
                // SAFETY: The locked rank owns this context for the entire transition.
                unsafe {
                    rank.driver
                        .check("cuCtxSetCurrent", (rank.driver.context_set)(rank.context))?;
                }
                let plan = plans[rank.rank];
                match &action {
                    Action::Drain => rank.pause_workers()?,
                    Action::Rebuild(bytes) => return rank.rebuild_pool(*bytes),
                    Action::Lend(blocks) => {
                        for i in blocks.clone() {
                            rank.move_block(plan, i, true)?;
                        }
                    }
                    Action::Return(blocks) => {
                        for i in blocks.clone().rev() {
                            rank.move_block(plan, i, false)?;
                        }
                    }
                }
                rank.sync_context()
            })
        })?;
        for rank in &mut ranks {
            rank.poisoned = false;
        }
        Ok(())
    }
}
