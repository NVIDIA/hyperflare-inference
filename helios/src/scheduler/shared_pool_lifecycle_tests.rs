/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

use super::*;
use std::collections::{BTreeSet, VecDeque};

type Projection = [u64; 22];
type Action = [u64; 3];

const PAGES: u32 = 6;
const PERM_PAGES: u32 = 4;
const ELASTIC_PAGES: u32 = 2;
const ALIASED_PAGE: PageId = PageId(3);
const MAX_DEPTH: usize = 22;

struct Fixture {
    scheduler: RequestScheduler,
    owner: u64,
    cp: CheckpointId,
    elastic_cp: Option<CheckpointId>,
    cold_cp: Option<CheckpointId>,
    cp_prompt: Vec<u32>,
    ext_pin: bool,
    s0: Option<RequestHandle>,
    s1: Option<RequestHandle>,
    pt_valid: [bool; 2],
    in_flight_evac: Option<ElasticEvacuationPlan>,
    leaked: BTreeSet<PageId>,
    prefill_wait: u64,
    active_prefill: bool,
    bad_exec: bool,
}

impl Fixture {
    fn new() -> Self {
        let mut s = tests::scheduler(2, PAGES, 4);
        let make_desc = |name: &str, kind: GraphKind, tokens: usize, ns: u64| {
            crate::execution::GraphDescriptor {
                confidence_width: 0,
                draft_tokens: 0,
                name: name.into(),
                kind,
                sampling_mode: crate::execution::SamplingMode::General,
                handle: 0,
                batch_capacity: 1,
                token_capacity: tokens,
                packed_token_capacity: 0,
                prefill_capacity: 0,
                estimated_duration_ns: ns,
                input_bindings: Vec::new(),
                tuned_bindings: Vec::new(),
                grammar_delivery: false,
                output_bindings: Vec::new(),
            }
        };
        let graphs = vec![
            make_desc("init", GraphKind::Init, 1, 100_000),
            make_desc("prefill", GraphKind::Prefill, 64, 500_000),
            make_desc("decode", GraphKind::Decode, 1, 200_000),
        ];
        // Snapshot 0 aliases permanent page 3 (`ALIASED_PAGE`); snapshots 1..4 are unaliased.
        s.share_snapshot_pages(&[3..4, 0..0, 0..0, 0..0]).unwrap();
        s.configure_shared_pool(PERM_PAGES, ELASTIC_PAGES, &graphs, &[false, true, false])
            .unwrap();

        // Publish shared permanent checkpoint `cp` owning page 0 and snapshot 0 (aliasing page 3).
        let cp_prompt: Vec<u32> = (10..74).collect();
        let mut cp_history = PrefixHistory::new(s.identity);
        cp_history.append(&cp_prompt, &[]).unwrap();
        s.reserve_snapshot_id(SnapshotId(0));
        assert!(s.remove_free_page(PageId(0)));
        let cp = s
            .cache
            .publish(
                &cp_history,
                &Publication {
                    parent: None,
                    consumed_tokens: 64,
                    tail_pages: vec![PageId(0)],
                    snapshot: StateSnapshot {
                        id: SnapshotId(0),
                        consumed_tokens: 64,
                    },
                    ready_after: Fence(0),
                },
            )
            .unwrap()
            .id();
        // Hold one direct pin on root permanent checkpoint `cp` so cache compaction never
        // drops `SnapshotId(0)` (which aliases `ALIASED_PAGE = PageId(3)`). Because `cp`
        // owns only permanent `PageId(0)`, this never affects `has_external_elastic_pins()`.
        s.cache.pin(cp).unwrap();

        // Temporarily hold page 2 aside while setting up slot 0 so `s0` starts with private=[1],
        // reserved=[], and `cold_cp` sits unpinned on page 2.
        assert!(s.remove_free_page(PageId(2)));
        assert_eq!(s.free_pages.iter().copied().collect::<Vec<_>>(), vec![PageId(1)]);

        // Admit slot 0 as a growable decoder hitting `cp` (`shared_pages = [0]`, `reserved = [1]`).
        let mut sp0 = tests::spec(64, 256);
        sp0.prompt = cp_prompt.clone();
        sp0.growable_output = true;
        let s0 = s.admit(sp0).unwrap();
        assert_eq!(s0.slot, 0);

        // Advance slot 0 through Restore -> Resume -> 1 Decode token so PageId(1) moves into
        // `private_pages` and `reserved_pages` becomes empty.
        let mut fence = 1u64;
        while s.request(s0).unwrap().private_pages.is_empty() {
            let step = s.plan().unwrap();
            s.commit(&step, Fence(fence)).unwrap();
            let mut recs = vec![CompletionRecord::default(); 2];
            for lane in &step.lanes {
                let req = s.request(lane.request).unwrap();
                let (c, g, t) = match step.kind {
                    GraphKind::Restore => (req.consumed_tokens as i64, 0, -1),
                    GraphKind::Resume | GraphKind::Decode => (
                        (lane.start_position + lane.tokens as u64) as i64,
                        req.generated_tokens as i64 + 1,
                        21,
                    ),
                    other => panic!("unexpected setup step {other:?}"),
                };
                recs[lane.request.slot as usize] = CompletionRecord {
                    generation: lane.request.generation as i64,
                    submission_sequence: fence as i64,
                    consumed_tokens: c,
                    generated_tokens: g,
                    status: 1,
                    token_id: t,
                    ..Default::default()
                };
            }
            s.complete(Fence(fence), &recs, Default::default()).unwrap();
            fence += 1;
        }
        // Setup decode step may have latched `elastic_expand_needed` because page 2 was held aside;
        // clear it and publish unpinned `cold_cp` on page 2 to match `Initial`.
        s.clear_elastic_expand_needed();
        let cold_prompt: Vec<u32> = (500..564).collect();
        let mut cold_history = PrefixHistory::new(s.identity);
        cold_history.append(&cold_prompt, &[]).unwrap();
        s.reserve_snapshot_id(SnapshotId(1));
        let cold_cp = s
            .cache
            .publish(
                &cold_history,
                &Publication {
                    parent: None,
                    consumed_tokens: 64,
                    tail_pages: vec![PageId(2)],
                    snapshot: StateSnapshot {
                        id: SnapshotId(1),
                        consumed_tokens: 64,
                    },
                    ready_after: Fence(0),
                },
            )
            .unwrap()
            .id();

        let req0 = s.request(s0).unwrap();
        assert_eq!(req0.shared_pages, vec![PageId(0)]);
        assert_eq!(req0.private_pages, vec![PageId(1)]);
        assert!(req0.reserved_pages.is_empty());
        assert!(s.free_pages.is_empty());
        assert_eq!(s.page_snapshot_refs[ALIASED_PAGE.0 as usize], 1);

        Self {
            scheduler: s,
            owner: 0,
            cp,
            elastic_cp: None,
            cold_cp: Some(cold_cp),
            cp_prompt,
            ext_pin: false,
            s0: Some(s0),
            s1: None,
            pt_valid: [true, true],
            in_flight_evac: None,
            leaked: BTreeSet::new(),
            prefill_wait: 0,
            active_prefill: false,
            bad_exec: false,
        }
    }

    fn mask(pages: impl IntoIterator<Item = PageId>) -> u64 {
        pages.into_iter().map(|p| 1u64 << p.0).sum()
    }

    fn active_cp(&self) -> CheckpointId {
        self.elastic_cp.unwrap_or(self.cp)
    }

    fn cp_pages(&self) -> Vec<PageId> {
        self.scheduler.cache.page_chain(self.active_cp()).unwrap()
    }

    fn cold_pages(&self) -> Vec<PageId> {
        self.cold_cp
            .and_then(|id| self.scheduler.cache.checkpoint(id).ok())
            .map(|cp| cp.tail_pages().to_vec())
            .unwrap_or_default()
    }

    fn slot_pages(&self, handle: Option<RequestHandle>) -> (u64, u64) {
        match handle {
            Some(h) => {
                let req = self.scheduler.request(h).unwrap();
                (
                    Self::mask(req.private_pages.iter().copied()),
                    Self::mask(req.reserved_pages.iter().copied()),
                )
            }
            None => (0, 0),
        }
    }

    fn projection(&self) -> Projection {
        let (s0_priv, s0_res) = self.slot_pages(self.s0);
        let (s1_priv, s1_res) = self.slot_pages(self.s1);
        let evac_dst_mask = match &self.in_flight_evac {
            Some(plan) => Self::mask(plan.all_pairs.iter().map(|&(_, dst)| dst)),
            None => 0,
        };
        [
            self.owner,
            u64::from(self.scheduler.elastic_band_withheld()),
            u64::from(self.scheduler.mask_shared_pool_graphs()),
            u64::from(self.scheduler.wants_elastic_expand()),
            u64::from(self.scheduler.elastic_expand_permitted()),
            Self::mask(self.cold_pages()),
            Self::mask(self.cp_pages()),
            u64::from(self.ext_pin),
            u64::from(self.s0.is_some()),
            s0_priv,
            s0_res,
            u64::from(self.pt_valid[0]),
            u64::from(self.s1.is_some()),
            s1_priv,
            s1_res,
            u64::from(self.pt_valid[1]),
            evac_dst_mask,
            Self::mask(self.leaked.iter().copied()),
            self.prefill_wait,
            u64::from(self.active_prefill),
            Self::mask(self.scheduler.free_pages.iter().copied()),
            u64::from(self.bad_exec),
        ]
    }

    fn free_perm_count(&self) -> usize {
        self.scheduler.free_permanent_page_count()
    }

    fn elastic_res_count(&self) -> usize {
        let mut count = 0usize;
        for handle in [self.s0, self.s1].into_iter().flatten() {
            count += self
                .scheduler
                .request(handle)
                .unwrap()
                .reserved_pages
                .iter()
                .filter(|p| p.0 >= PERM_PAGES && p.0 < PAGES)
                .count();
        }
        count
    }

    fn elastic_written_count(&self) -> usize {
        let mut count = self
            .cp_pages()
            .into_iter()
            .filter(|p| p.0 >= PERM_PAGES && p.0 < PAGES)
            .count();
        for handle in [self.s0, self.s1].into_iter().flatten() {
            count += self
                .scheduler
                .request(handle)
                .unwrap()
                .private_pages
                .iter()
                .filter(|p| p.0 >= PERM_PAGES && p.0 < PAGES)
                .count();
        }
        count
    }

    fn assert_invariants_and_rejections(&self) {
        // Incremental permanent and elastic free counters must exactly match `free_pages`.
        assert_eq!(
            self.scheduler.free_permanent_page_count(),
            self.scheduler.free_pages.range(..PageId(PERM_PAGES)).count(),
            "free_permanent_pages drifted from free_pages"
        );
        assert_eq!(
            self.scheduler.free_elastic_page_count(),
            self.scheduler
                .free_pages
                .range(PageId(PERM_PAGES)..PageId(PAGES))
                .count(),
            "free_elastic_pages drifted from free_pages"
        );
        assert_eq!(self.scheduler.page_snapshot_refs[ALIASED_PAGE.0 as usize], 1);
        assert!(!self.scheduler.free_pages.contains(&ALIASED_PAGE));

        // Exact physical page partition across every owner set.
        let mut sets: Vec<BTreeSet<PageId>> = Vec::new();
        sets.push(self.scheduler.free_pages.iter().copied().collect());
        sets.push(if self.scheduler.elastic_band_withheld() {
            (PERM_PAGES..PAGES).map(PageId).collect()
        } else {
            BTreeSet::new()
        });
        sets.push(BTreeSet::from([ALIASED_PAGE]));
        sets.push(self.cold_pages().into_iter().collect());
        sets.push(self.cp_pages().into_iter().collect());
        for handle in [self.s0, self.s1] {
            if let Some(h) = handle {
                let req = self.scheduler.request(h).unwrap();
                sets.push(req.private_pages.iter().copied().collect());
                sets.push(req.reserved_pages.iter().copied().collect());
                // Active request's `shared_pages` must always match `cache.page_chain(prefix)`.
                assert_eq!(
                    req.shared_pages,
                    self.scheduler.cache.page_chain(req.prefix.unwrap()).unwrap(),
                    "active request shared_pages desynchronized from cache"
                );
            }
        }
        sets.push(
            self.in_flight_evac
                .iter()
                .flat_map(|p| p.all_pairs.iter().map(|&(_, dst)| dst))
                .collect(),
        );
        sets.push(self.leaked.clone());
        let mut union = BTreeSet::new();
        for (i, a) in sets.iter().enumerate() {
            for b in &sets[i + 1..] {
                assert!(a.is_disjoint(b), "page ownership overlap: {a:?} vs {b:?}");
            }
            union.extend(a.iter().copied());
        }
        let expected_all: BTreeSet<PageId> = (0..PAGES).map(PageId).collect();
        assert_eq!(union, expected_all, "physical page conservation violated");

        // External elastic pin guard must accurately detect external pins on elastic checkpoints.
        let cp_is_elastic = self.cp_pages().iter().any(|p| p.0 >= PERM_PAGES);
        assert_eq!(
            self.scheduler.has_external_elastic_pins(),
            self.owner == 1 && self.ext_pin && cp_is_elastic,
            "has_external_elastic_pins mismatch"
        );
        // Single-owner safety & fail-closed rejections.
        if self.owner == 0 {
            assert!(self.scheduler.elastic_band_withheld());
            assert!(self.scheduler.elastic_band_unreferenced());
        }
        if self.active_prefill {
            assert_eq!(self.owner, 0);
        }
        assert!(!self.bad_exec, "executed active slot with stale page table");
    }

    fn actions(&self) -> Vec<Action> {
        let mut out = Vec::new();
        let evac_active = self.in_flight_evac.is_some();
        let reclaiming = self.scheduler.mask_shared_pool_graphs();
        let cold_alive = !self.cold_pages().is_empty();
        let free_perm = self.free_perm_count();
        let res_el = self.elastic_res_count();
        let written_el = self.elastic_written_count();
        let total_el = res_el + written_el;

        let s0_res_nonempty = self
            .s0
            .is_some_and(|h| !self.scheduler.request(h).unwrap().reserved_pages.is_empty());
        let s1_res_nonempty = self
            .s1
            .is_some_and(|h| !self.scheduler.request(h).unwrap().reserved_pages.is_empty());

        // 1: EvictColdPerm (permanent-evict-first in PrefillScratch)
        if self.owner == 0
            && cold_alive
            && free_perm == 0
            && self.s0.is_some()
            && !s0_res_nonempty
            && !evac_active
        {
            out.push([1, 0, 0]);
        }
        // 2: CommitDecodePage(slot)
        if !evac_active && !reclaiming {
            if s0_res_nonempty {
                out.push([2, 0, 0]);
            }
            if s1_res_nonempty {
                out.push([2, 1, 0]);
            }
        }
        // 3: RequestExpand
        if self.owner == 0
            && self.scheduler.elastic_band_withheld()
            && !cold_alive
            && free_perm == 0
            && self.scheduler.elastic_expand_permitted()
            && !self.scheduler.wants_elastic_expand()
            && self.s0.is_some()
            && !s0_res_nonempty
            && !self.active_prefill
            && self.prefill_wait != 1
            && !evac_active
        {
            out.push([3, 0, 0]);
        }
        // 4: ExpandToKvBand
        if self.owner == 0
            && self.scheduler.elastic_band_withheld()
            && self.scheduler.wants_elastic_expand()
            && self.scheduler.elastic_expand_permitted()
            && !self.active_prefill
            && self.prefill_wait != 1
            && !evac_active
        {
            out.push([4, 0, 0]);
        }
        // 5: PreemptInPrefillScratch (deadlock immunity when expandPermitted == false)
        if self.owner == 0
            && !cold_alive
            && free_perm == 0
            && !self.scheduler.elastic_expand_permitted()
            && !evac_active
            && ((self.s0.is_some() && !s0_res_nonempty)
                || (self.s1.is_some() && !s1_res_nonempty))
        {
            out.push([5, 0, 0]);
        }
        // 6: AllocElasticReserve(slot)
        if self.owner == 1
            && !reclaiming
            && !evac_active
            && !self.scheduler.free_pages.is_empty()
        {
            if self.s0.is_some() && !s0_res_nonempty {
                out.push([6, 0, 0]);
            }
            if self.s1.is_some() && !s1_res_nonempty {
                out.push([6, 1, 0]);
            }
        }
        // 7: AdmitSlot1Resident (FIFO full GPU hit in PrefillScratch or KvBand)
        if self.s1.is_none()
            && !reclaiming
            && !evac_active
            && !self.active_prefill
            && !self.scheduler.free_pages.is_empty()
        {
            out.push([7, 0, 0]);
        }
        // 8: PublishElasticToSharedCp
        let s0_has_el_priv = self.s0.is_some_and(|h| {
            self.scheduler
                .request(h)
                .unwrap()
                .private_pages
                .iter()
                .any(|p| p.0 >= PERM_PAGES)
        });
        let cp_has_el = self.cp_pages().iter().any(|p| p.0 >= PERM_PAGES);
        if self.owner == 1
            && !reclaiming
            && !evac_active
            && !self.ext_pin
            && s0_has_el_priv
            && !cp_has_el
        {
            out.push([8, 0, 0]);
        }
        // 9 / 10: External Selene pin acquire & release
        if !self.ext_pin && !evac_active && !reclaiming {
            out.push([9, 0, 0]);
        }
        if self.ext_pin {
            out.push([10, 0, 0]);
        }
        // 11: PrefillArrive (mode 1 = Admissible, mode 2 = CapacityBlocked)
        if self.prefill_wait == 0 && !self.active_prefill && !evac_active {
            if self.s0.is_none() || self.s1.is_none() {
                out.push([11, 1, 0]);
            }
            if self.s0.is_some() || self.s1.is_some() {
                out.push([11, 2, 0]);
            }
        }
        // 12: StartReclaim (ONLY for Admissible prefillWait == 1, never CapacityBlocked == 2)
        if self.owner == 1 && !reclaiming && self.prefill_wait == 1 {
            out.push([12, 0, 0]);
        }
        // 13: EvacPreemptOverflow
        if self.owner == 1
            && reclaiming
            && !self.ext_pin
            && !evac_active
            && free_perm < total_el
            && (cold_alive || self.s1.is_some() || self.s0.is_some())
        {
            out.push([13, 0, 0]);
        }
        // 14: SwapReservedZeroCopy
        if self.owner == 1
            && reclaiming
            && !self.ext_pin
            && !evac_active
            && res_el > 0
            && written_el == 0
            && free_perm >= res_el
        {
            out.push([14, 0, 0]);
        }
        // 15: BeginEvacuation
        if self.owner == 1
            && reclaiming
            && !self.ext_pin
            && !evac_active
            && written_el > 0
            && free_perm >= total_el
        {
            out.push([15, 0, 0]);
        }
        // 16 / 18 / 19: Commit / AbortDrained / AbortUnconfirmed
        if evac_active {
            if !self.ext_pin {
                out.push([16, 0, 0]);
            }
            out.push([18, 0, 0]);
            out.push([19, 0, 0]);
        }
        // 17: InvalidatePageTables
        if !self.pt_valid[0] || !self.pt_valid[1] {
            out.push([17, 0, 0]);
        }
        // 20: FinishReclaim
        if self.owner == 1
            && reclaiming
            && !self.ext_pin
            && !evac_active
            && self.scheduler.elastic_band_unreferenced()
            && self.pt_valid[0]
            && self.pt_valid[1]
        {
            out.push([20, 0, 0]);
        }
        // 21 / 22: StartPrefill / FinishPrefill
        if self.owner == 0
            && self.prefill_wait == 1
            && !self.active_prefill
            && (self.s0.is_none() || self.s1.is_none())
            && !evac_active
        {
            out.push([21, 0, 0]);
        }
        if self.active_prefill {
            out.push([22, 0, 0]);
        }
        // 23: RetireSlot
        if !evac_active {
            if self.s1.is_some() && (self.s0.is_some() || !cp_has_el) {
                out.push([23, 1, 0]);
            }
            if self.s0.is_some() && (self.s1.is_some() || !cp_has_el) {
                out.push([23, 0, 0]);
            }
        }
        out
    }

    fn apply(&mut self, action: Action) {
        match action[0] {
            1 => {
                // Real permanent-evict-first `refill_reservations()`.
                self.scheduler.refill_reservations().unwrap();
                assert!(
                    !self.scheduler.wants_elastic_expand(),
                    "permanent cache eviction must run before latching elastic_expand_needed"
                );
                if let Some(id) = self.cold_cp
                    && self.scheduler.cache.checkpoint(id).is_err()
                {
                    self.cold_cp = None;
                }
            }
            2 => {
                let slot = action[1] as usize;
                let handle = if slot == 0 {
                    self.s0.unwrap()
                } else {
                    self.s1.unwrap()
                };
                if !self.pt_valid[slot] {
                    self.bad_exec = true;
                }
                let req = self.scheduler.request_mut(handle).unwrap();
                // Pop the lowest-ID reserved page into `private_pages` and advance consumed
                // across one page boundary so the next `refill_reservations()` demands 1 page.
                let min_pos = req
                    .reserved_pages
                    .iter()
                    .enumerate()
                    .min_by_key(|&(_, p)| p.0)
                    .unwrap()
                    .0;
                let page = req.reserved_pages.remove(min_pos);
                req.private_pages.push(page);
                let next_consumed =
                    (req.prefix_tokens as usize / 64 + req.private_pages.len() - 1) as u64 * 64 + 1;
                req.consumed_tokens = req.consumed_tokens.max(next_consumed);
                req.scheduled_consumed = req.consumed_tokens;
                req.phase = RequestPhase::Decode;
            }
            3 => {
                self.scheduler.refill_reservations().unwrap();
                assert!(self.scheduler.wants_elastic_expand());
            }
            4 => {
                self.scheduler.unwithhold_elastic_band().unwrap();
                self.owner = 1;
            }
            5 => {
                // Advance an active slot with zero reserved pages to the end of its last
                // allocated page so `fits_next_rounds == false` (genuinely starved) when
                // `refill_reservations()` runs with `elastic_expand_permitted == false`.
                let mut saved_consumed = Vec::new();
                for handle in [self.s0, self.s1].into_iter().flatten() {
                    let req = self.scheduler.request_mut(handle).unwrap();
                    req.phase = RequestPhase::Decode;
                    if req.reserved_pages.is_empty() {
                        saved_consumed.push((handle, req.consumed_tokens));
                        let page_end = (req.prefix_tokens as usize / 64 + req.private_pages.len())
                            as u64
                            * 64;
                        req.consumed_tokens = req.consumed_tokens.max(page_end);
                        req.scheduled_consumed = req.consumed_tokens;
                    }
                }
                let before_preemptions = self.scheduler.stats().preemptions;
                self.scheduler.refill_reservations().unwrap();
                for (handle, prev) in saved_consumed {
                    if let Ok(req) = self.scheduler.request_mut(handle) {
                        req.consumed_tokens = prev;
                        req.scheduled_consumed = prev;
                    }
                }
                assert!(
                    !self.scheduler.wants_elastic_expand(),
                    "must not latch elastic_expand_needed when expansion is disallowed"
                );
                assert!(
                    self.scheduler.stats().preemptions > before_preemptions,
                    "disallowed expansion under permanent exhaustion must fall through to preempt_newest"
                );
                // Retire the preempted newest victim cleanly (`s1` before `s0`).
                let victim = if let Some(h) = self.s1
                    && self.scheduler.request(h).unwrap().preempted()
                {
                    self.s1 = None;
                    self.pt_valid[1] = true;
                    h
                } else {
                    let h = self.s0.take().unwrap();
                    assert!(self.scheduler.request(h).unwrap().preempted());
                    self.pt_valid[0] = true;
                    h
                };
                self.scheduler.cancel(victim).unwrap();
                if self.prefill_wait == 2 {
                    self.prefill_wait = 1;
                }
            }
            6 => {
                let slot = action[1] as usize;
                let handle = if slot == 0 {
                    self.s0.unwrap()
                } else {
                    self.s1.unwrap()
                };
                // Ensure the target slot demands exactly 1 reservation page (`want == 1`) and
                // invoke real `refill_reservations()` when the other slot needs no refill.
                let req = self.scheduler.request_mut(handle).unwrap();
                req.phase = RequestPhase::Decode;
                let page_start_plus_one =
                    (req.prefix_tokens as usize / 64 + req.private_pages.len().saturating_sub(1))
                        as u64
                        * 64
                        + 1;
                req.consumed_tokens = page_start_plus_one;
                req.scheduled_consumed = page_start_plus_one;
                // Only refill the target slot when the other slot already has a reservation or
                // is inactive (matching the model's per-slot action).
                let other = if slot == 0 { self.s1 } else { self.s0 };
                let other_needs_res = other.is_some_and(|h| {
                    self.scheduler
                        .request(h)
                        .unwrap()
                        .reserved_pages
                        .is_empty()
                });
                if !other_needs_res {
                    self.scheduler.refill_reservations().unwrap();
                } else {
                    let p = self.scheduler.pop_free_writable_page().unwrap();
                    self.scheduler
                        .request_mut(handle)
                        .unwrap()
                        .reserved_pages
                        .push(p);
                }
            }
            7 => {
                let cp_id = self.active_cp();
                let prompt_tokens = self
                    .scheduler
                    .cache
                    .checkpoint(cp_id)
                    .unwrap()
                    .prefix()
                    .consumed_tokens as usize;
                let mut prompt = self.cp_prompt.clone();
                if prompt_tokens > prompt.len() {
                    prompt.extend(200u32..(200 + (prompt_tokens - prompt.len()) as u32));
                }
                let mut sp = tests::spec(prompt.len(), 256);
                sp.prompt = prompt;
                sp.growable_output = true;
                let h = self.scheduler.admit(sp).unwrap();
                self.s1 = Some(h);
                self.pt_valid[1] = true;
            }
            8 => {
                // Publish an elastic child checkpoint owning slot 0's lowest elastic private page,
                // and attach both active slots to it so both slots share the elastic checkpoint.
                let s0 = self.s0.unwrap();
                let elastic_page = {
                    let req0 = self.scheduler.request_mut(s0).unwrap();
                    let pos = req0
                        .private_pages
                        .iter()
                        .enumerate()
                        .filter(|&(_, p)| p.0 >= PERM_PAGES)
                        .min_by_key(|&(_, p)| p.0)
                        .unwrap()
                        .0;
                    req0.private_pages.remove(pos)
                };
                let mut hist = PrefixHistory::new(self.scheduler.identity);
                let mut full_prompt = self.cp_prompt.clone();
                full_prompt.extend(200u32..264u32);
                hist.append(&full_prompt, &[]).unwrap();
                let snap = SnapshotId(2);
                self.scheduler.reserve_snapshot_id(snap);
                let child = self
                    .scheduler
                    .cache
                    .publish(
                        &hist,
                        &Publication {
                            parent: Some(self.cp),
                            consumed_tokens: 128,
                            tail_pages: vec![elastic_page],
                            snapshot: StateSnapshot {
                                id: snap,
                                consumed_tokens: 128,
                            },
                            ready_after: Fence(0),
                        },
                    )
                    .unwrap()
                    .id();
                self.elastic_cp = Some(child);
                let new_chain = self.scheduler.cache.page_chain(child).unwrap();
                for handle in [self.s0, self.s1].into_iter().flatten() {
                    let old_prefix = self.scheduler.request(handle).unwrap().prefix.unwrap();
                    self.scheduler.cache.pin(child).unwrap();
                    self.scheduler.cache.unpin(old_prefix).unwrap();
                    let req = self.scheduler.request_mut(handle).unwrap();
                    req.prefix = Some(child);
                    req.prefix_tokens = 128;
                    req.shared_pages = new_chain.clone();
                }
                self.scheduler.bump_prefix_topology();
            }
            9 => {
                let target = self.active_cp();
                self.scheduler.pin_checkpoint(target).unwrap();
                self.ext_pin = true;
            }
            10 => {
                let target = self.active_cp();
                self.scheduler.unpin_checkpoint(target).unwrap();
                self.ext_pin = false;
            }
            11 => {
                let mode = action[1];
                self.prefill_wait = mode;
                if mode == 1 {
                    self.scheduler.set_elastic_expand_permitted(false);
                }
            }
            12 => {
                self.scheduler.set_mask_shared_pool_graphs(true);
                self.scheduler.set_elastic_expand_permitted(false);
            }
            13 => {
                if !self.cold_pages().is_empty() {
                    let _ = self
                        .scheduler
                        .reclaim_permanent_for_elastic_evacuation()
                        .unwrap();
                    if let Some(id) = self.cold_cp
                        && self.scheduler.cache.checkpoint(id).is_err()
                    {
                        self.cold_cp = None;
                    }
                } else {
                    let victim = self
                        .scheduler
                        .preempt_newest_for_elastic_evacuation()
                        .unwrap()
                        .expect("expected active victim for overflow preemption");
                    self.scheduler.finish(victim).unwrap();
                    if self.s1 == Some(victim) {
                        self.s1 = None;
                        self.pt_valid[1] = true;
                    } else if self.s0 == Some(victim) {
                        self.s0 = None;
                        self.pt_valid[0] = true;
                    }
                    let _ = self.scheduler.evict_elastic_checkpoints().unwrap();
                    if let Some(id) = self.elastic_cp
                        && self.scheduler.cache.checkpoint(id).is_err()
                    {
                        self.elastic_cp = None;
                    }
                }
            }
            14 => {
                let plan = self.scheduler.begin_elastic_evacuation().unwrap();
                assert!(
                    plan.is_none(),
                    "zero-copy reserved_pages swap must return Ok(None) with 0 GPU copies"
                );
            }
            15 => {
                let plan = self
                    .scheduler
                    .begin_elastic_evacuation()
                    .unwrap()
                    .expect("written elastic pages must yield ElasticEvacuationPlan");
                assert!(
                    plan.all_pairs
                        .iter()
                        .all(|&(src, dst)| src.0 >= PERM_PAGES && dst.0 < PERM_PAGES && dst != ALIASED_PAGE)
                );
                self.in_flight_evac = Some(plan);
            }
            16 => {
                let plan = self.in_flight_evac.take().unwrap();
                let cp_touched = !plan.checkpoint_swaps.is_empty();
                let s0_touched = self.s0.is_some_and(|h| {
                    cp_touched || plan.request_swaps.iter().any(|(rh, _)| *rh == h)
                });
                let s1_touched = self.s1.is_some_and(|h| {
                    cp_touched || plan.request_swaps.iter().any(|(rh, _)| *rh == h)
                });
                let moved = self.scheduler.commit_elastic_evacuation(plan).unwrap();
                assert!(moved > 0);
                if s0_touched {
                    self.pt_valid[0] = false;
                }
                if s1_touched {
                    self.pt_valid[1] = false;
                }
            }
            17 => {
                self.pt_valid = [true, true];
            }
            18 => {
                let plan = self.in_flight_evac.take().unwrap();
                self.scheduler.abort_elastic_evacuation(plan, true);
            }
            19 => {
                let plan = self.in_flight_evac.take().unwrap();
                for &(_, dst) in &plan.all_pairs {
                    self.leaked.insert(dst);
                }
                self.scheduler.abort_elastic_evacuation(plan, false);
            }
            20 => {
                self.scheduler.withhold_elastic_band().unwrap();
                self.scheduler.set_mask_shared_pool_graphs(false);
                self.owner = 0;
            }
            21 => {
                self.prefill_wait = 0;
                self.active_prefill = true;
                self.scheduler.set_elastic_expand_permitted(false);
            }
            22 => {
                self.active_prefill = false;
                self.scheduler
                    .set_elastic_expand_permitted(self.prefill_wait != 1);
            }
            23 => {
                let slot = action[1] as usize;
                let handle = if slot == 1 {
                    self.pt_valid[1] = true;
                    self.s1.take().unwrap()
                } else {
                    self.pt_valid[0] = true;
                    self.s0.take().unwrap()
                };
                // Cancel directly (keeping `refill_reservations` deterministic by masking only
                // if `s0`/`s1` isn't supposed to auto-allocate during retirement in the TLA step).
                let prev_mask = self.scheduler.mask_shared_pool_graphs();
                if self.owner == 1 {
                    self.scheduler.set_mask_shared_pool_graphs(true);
                }
                self.scheduler.cancel(handle).unwrap();
                self.scheduler.set_mask_shared_pool_graphs(prev_mask);
                if let Some(id) = self.elastic_cp
                    && self.scheduler.cache.checkpoint(id).is_err()
                {
                    self.elastic_cp = None;
                }
                if self.prefill_wait == 2 {
                    self.prefill_wait = 1;
                    self.scheduler.set_elastic_expand_permitted(false);
                }
            }
            other => panic!("unexpected action {other}"),
        }
    }
}

fn replay(path: &[Action]) -> Fixture {
    let mut fixture = Fixture::new();
    for &action in path {
        fixture.apply(action);
    }
    fixture
}

#[test]
fn shared_pool_matches_model() {
    let root = Fixture::new();
    root.assert_invariants_and_rejections();
    let initial = root.projection();

    let mut visited = BTreeSet::from([initial]);
    let mut edges: BTreeSet<(Projection, Action, Projection)> = BTreeSet::new();
    let mut queue: VecDeque<Vec<Action>> = VecDeque::from([Vec::new()]);

    let mut cold_evicts = 0usize;
    let mut expands = 0usize;
    let mut prefill_preempts = 0usize;
    let mut overflow_preempts = 0usize;
    let mut zero_copy_swaps = 0usize;
    let mut evac_commits = 0usize;
    let mut pt_invalidations = 0usize;
    let mut drained_aborts = 0usize;
    let mut unconfirmed_aborts = 0usize;
    let mut finish_reclaims = 0usize;
    let mut ext_pin_blocks = 0usize;

    while let Some(path) = queue.pop_front() {
        let fixture = replay(&path);
        let before = fixture.projection();
        edges.insert((before, [24, 0, 0], before));
        if fixture.owner == 1
            && fixture.scheduler.mask_shared_pool_graphs()
            && fixture.ext_pin
            && fixture.scheduler.has_external_elastic_pins()
        {
            // Confirm fail-closed rejection when an external Selene pin holds an elastic page.
            let mut probe = replay(&path);
            assert!(
                probe.scheduler.begin_elastic_evacuation().is_err(),
                "begin_elastic_evacuation must fail closed while external elastic pin is held"
            );
            ext_pin_blocks += 1;
        }
        if path.len() == MAX_DEPTH {
            continue;
        }
        for action in fixture.actions() {
            let mut next = replay(&path);
            next.apply(action);
            next.assert_invariants_and_rejections();
            let after = next.projection();
            match action[0] {
                1 => cold_evicts += 1,
                4 => expands += 1,
                5 => prefill_preempts += 1,
                13 => overflow_preempts += 1,
                14 => zero_copy_swaps += 1,
                16 => evac_commits += 1,
                17 => pt_invalidations += 1,
                18 => drained_aborts += 1,
                19 => unconfirmed_aborts += 1,
                20 => finish_reclaims += 1,
                _ => {}
            }
            edges.insert((before, action, after));
            if visited.insert(after) {
                let mut extended = path.clone();
                extended.push(action);
                queue.push_back(extended);
            }
        }
    }

    assert!(cold_evicts > 0, "no permanent-evict-first transitions observed");
    assert!(expands > 0, "no PrefillScratch -> KvBand expansions observed");
    assert!(prefill_preempts > 0, "no PrefillScratch disallowed-expand preemptions observed");
    assert!(overflow_preempts > 0, "no KvBand overflow preemptions observed");
    assert!(zero_copy_swaps > 0, "no zero-copy reserved_pages swaps observed");
    assert!(evac_commits > 0, "no D2D elastic evacuation commits observed");
    assert!(pt_invalidations > 0, "no Inputs page-table invalidations observed");
    assert!(drained_aborts > 0, "no drained evacuation aborts observed");
    assert!(unconfirmed_aborts > 0, "no unconfirmed-drain evacuation aborts observed");
    assert!(finish_reclaims > 0, "no KvBand -> PrefillScratch reclaims observed");
    assert!(ext_pin_blocks > 0, "no external-Selene-pin evacuation blocks observed");

    for (before, action, after) in &edges {
        println!(
            "SHARED_POOL_EDGE [{:?},{:?},{:?}]",
            before.as_slice(),
            action.as_slice(),
            after.as_slice()
        );
    }
    println!(
        "SHARED_POOL_COVERAGE states={} edges={} cold_evicts={} expands={} prefill_preempts={} overflow_preempts={} zero_copy_swaps={} evac_commits={} pt_invalidations={} drained_aborts={} unconfirmed_aborts={} finish_reclaims={} ext_pin_blocks={}",
        visited.len(),
        edges.len(),
        cold_evicts,
        expands,
        prefill_preempts,
        overflow_preempts,
        zero_copy_swaps,
        evac_commits,
        pt_invalidations,
        drained_aborts,
        unconfirmed_aborts,
        finish_reclaims,
        ext_pin_blocks
    );
}
