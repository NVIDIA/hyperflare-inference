/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

use super::*;
use std::collections::{BTreeSet, VecDeque};

type Projection = [u64; 13];
type Action = [u64; 3];

const PAGES: u32 = 5;
const DEVICE_PAGES: u32 = 2;
const ALIASED_PAGE: PageId = PageId(4);
const MAX_DEPTH: usize = 16;

#[derive(Clone)]
enum InFlightMigration {
    Idle(u64, KvPageMigrationPlan),
    Active(ActivePrefixMigrationPlan),
}

impl InFlightMigration {
    fn dir(&self) -> u64 {
        match self {
            Self::Idle(dir, _) => *dir,
            Self::Active(_) => 3,
        }
    }

    fn pairs(&self) -> &[(PageId, PageId)] {
        match self {
            Self::Idle(_, plan) => &plan.pairs,
            Self::Active(plan) => &plan.pairs,
        }
    }
}

struct Fixture {
    scheduler: RequestScheduler,
    cp: CheckpointId,
    fence_origin: u64,
    reader_pin: bool,
    active_handle: Option<RequestHandle>,
    in_flight: Option<InFlightMigration>,
    leaked: BTreeSet<PageId>,
}

impl Fixture {
    fn new() -> Self {
        let mut s = tests::scheduler(2, PAGES, 2);
        s.set_device_pages(DEVICE_PAGES);
        // Alias snapshot slots onto host page 4 so migration must skip page 4.
        s.share_snapshot_pages(&[4..5, 4..5]).unwrap();

        let h = s.admit(tests::spec(64, 1)).unwrap();
        let init = s.plan().unwrap();
        assert_eq!(init.kind, GraphKind::Init);
        s.commit(&init, Fence(1)).unwrap();
        s.complete(
            Fence(1),
            &tests::state_records(&s, &init, 1),
            Default::default(),
        )
        .unwrap();
        let prefill = s.plan().unwrap();
        assert_eq!(prefill.kind, GraphKind::Prefill);
        s.commit(&prefill, Fence(2)).unwrap();
        for out in s
            .complete(
                Fence(2),
                &tests::records(h, 2, 64, 1, 42, 1),
                Default::default(),
            )
            .unwrap()
        {
            s.published_output(out.request, Fence(2)).unwrap();
        }
        let snap = s.plan().unwrap();
        assert_eq!(snap.kind, GraphKind::Snapshot);
        s.commit(&snap, Fence(3)).unwrap();
        s.complete(
            Fence(3),
            &tests::state_records(&s, &snap, 3),
            Default::default(),
        )
        .unwrap();
        let cp = s.finish(h).unwrap().unwrap();
        assert_eq!(s.cache.checkpoint(cp).unwrap().tail_pages(), &[PageId(0)]);
        assert_eq!(s.page_snapshot_refs[ALIASED_PAGE.0 as usize], 1);
        let fence_origin = s.completed().0;
        Self {
            scheduler: s,
            cp,
            fence_origin,
            reader_pin: false,
            active_handle: None,
            in_flight: None,
            leaked: BTreeSet::new(),
        }
    }

    fn logical_fence(&self, fence: Fence) -> u64 {
        fence.0.saturating_sub(self.fence_origin)
    }

    fn cp_page(&self) -> PageId {
        let tail = self.scheduler.cache.checkpoint(self.cp).unwrap().tail_pages();
        assert_eq!(tail.len(), 1);
        tail[0]
    }

    fn active_pages(&self) -> Option<(PageId, PageId)> {
        let handle = self.active_handle?;
        let req = self.scheduler.request(handle).unwrap();
        assert_eq!(req.reserved_pages.len(), 1);
        assert_eq!(req.shared_pages.len(), 1);
        Some((req.reserved_pages[0], req.shared_pages[0]))
    }

    fn mask(pages: impl IntoIterator<Item = PageId>) -> u64 {
        pages.into_iter().map(|p| 1u64 << p.0).sum()
    }

    fn projection(&self) -> Projection {
        let cp = self.scheduler.cache.checkpoint(self.cp).unwrap();
        let (active_pin, active_res_page, active_shared_page) = match self.active_pages() {
            Some((res, shared)) => (1, res.0 as u64, shared.0 as u64),
            None => (0, 0, 0),
        };
        let (mig_dir, mig_src, mig_dst) = match &self.in_flight {
            Some(flight) => {
                let pairs = flight.pairs();
                assert_eq!(pairs.len(), 1);
                (flight.dir(), pairs[0].0.0 as u64, pairs[0].1.0 as u64)
            }
            None => (0, 0, 0),
        };
        [
            self.logical_fence(self.scheduler.cache.completed()),
            self.logical_fence(cp.last_use_fence()),
            self.cp_page().0 as u64,
            cp.pin_count(),
            u64::from(self.reader_pin),
            active_pin,
            active_res_page,
            active_shared_page,
            mig_dir,
            mig_src,
            mig_dst,
            Self::mask(self.scheduler.free_pages.iter().copied()),
            Self::mask(self.leaked.iter().copied()),
        ]
    }

    fn assert_invariants_and_rejections(&self, path: &[Action]) {
        assert_eq!(
            self.scheduler.free_device_page_count(),
            self.scheduler
                .free_pages
                .range(..PageId(self.scheduler.device_page_capacity()))
                .count(),
            "incremental free_device_pages counter drifted from free_pages"
        );
        let cp_page = self.cp_page();
        let cp = self.scheduler.cache.checkpoint(self.cp).unwrap();
        let done = self.scheduler.cache.completed();
        let last_use = cp.last_use_fence();
        let free: BTreeSet<PageId> = self.scheduler.free_pages.iter().copied().collect();
        let reserved: BTreeSet<PageId> = self
            .in_flight
            .iter()
            .flat_map(|flight| flight.pairs().iter().map(|&(_, dst)| dst))
            .collect();
        let active_res: BTreeSet<PageId> = self
            .active_pages()
            .into_iter()
            .map(|(res, shared)| {
                assert_eq!(
                    shared, cp_page,
                    "active slot shared_pages diverged from checkpoint tail_pages"
                );
                res
            })
            .collect();

        // Partition check: every physical page belongs to exactly one owner set
        // (checkpoint, snapshot-aliased page 4, active slot reserved page, free_pages,
        // reserved migration dst, or leaked).
        assert!(!free.contains(&ALIASED_PAGE), "snapshot-aliased page returned to free_pages");
        assert!(!active_res.contains(&ALIASED_PAGE), "active slot allocated aliased page");
        assert!(!free.contains(&cp_page), "checkpoint page also in free_pages");
        assert!(!active_res.contains(&cp_page), "checkpoint page also active reserved");
        assert!(!reserved.contains(&cp_page), "checkpoint page also reserved");
        assert!(!self.leaked.contains(&cp_page), "checkpoint page also leaked");
        assert!(free.is_disjoint(&active_res), "active reserved page also in free_pages");
        assert!(reserved.is_disjoint(&active_res), "reserved destination overlaps active reserved");
        assert!(self.leaked.is_disjoint(&active_res), "leaked destination overlaps active reserved");
        assert!(free.is_disjoint(&reserved), "reserved destination still in free_pages");
        assert!(free.is_disjoint(&self.leaked), "leaked destination returned to free_pages");
        assert!(reserved.is_disjoint(&self.leaked), "reserved destination overlaps leaked");
        let mut union = BTreeSet::new();
        union.insert(cp_page);
        union.insert(ALIASED_PAGE);
        union.extend(&active_res);
        union.extend(&free);
        union.extend(&reserved);
        union.extend(&self.leaked);
        let expected_all: BTreeSet<PageId> = (0..PAGES).map(PageId).collect();
        assert_eq!(union, expected_all, "page conservation violated");

        // Snapshot-aliased page 4 must never hold migrated checkpoint data or be leaked.
        assert_eq!(self.scheduler.page_snapshot_refs[ALIASED_PAGE.0 as usize], 1);
        assert_ne!(cp_page, ALIASED_PAGE, "checkpoint remapped onto aliased page");
        assert!(!reserved.contains(&ALIASED_PAGE), "aliased page reserved as migration destination");
        assert!(!self.leaked.contains(&ALIASED_PAGE), "aliased page leaked");

        // Check direct cache.remap_tail_pages and remap_tail_pages_with_pins rejections transactionally.
        let mut cloned_cache = self.scheduler.cache.clone();
        assert!(cloned_cache.remap_tail_pages(self.cp, &[(cp_page, cp_page)]).is_err());
        assert!(cloned_cache.remap_tail_pages(self.cp, &[(cp_page, PageId(PAGES))]).is_err());
        if cp.pin_count() > 0 || last_use > done {
            if let Some(&dst) = free.iter().find(|&&p| p != ALIASED_PAGE) {
                assert!(
                    cloned_cache.remap_tail_pages(self.cp, &[(cp_page, dst)]).is_err(),
                    "remap_tail_pages accepted pinned or non-quiescent checkpoint"
                );
            }
        }
        let expected_active_pins = u64::from(self.active_handle.is_some());
        if cp.pin_count() != expected_active_pins || last_use > done {
            if let Some(&dst) = free.iter().find(|&&p| p != ALIASED_PAGE) {
                assert!(
                    cloned_cache
                        .remap_tail_pages_with_pins(self.cp, &[(cp_page, dst)], expected_active_pins)
                        .is_err(),
                    "remap_tail_pages_with_pins accepted mismatched-pin or non-quiescent checkpoint"
                );
            }
        }
        assert_eq!(
            cloned_cache.checkpoint(self.cp).unwrap().tail_pages(),
            cp.tail_pages(),
            "rejected remap_tail_pages mutated checkpoint"
        );

        // Verify begin_device_demotion/promotion and begin_active_prefix_promotion never return
        // a plan when their pin/quiescence/tier/free-page preconditions are unmet.
        if cp.pin_count() > 0
            || last_use > done
            || cp_page.0 >= DEVICE_PAGES
            || !free.iter().any(|&p| p.0 >= DEVICE_PAGES && p != ALIASED_PAGE)
        {
            let mut probe_demote = replay(path);
            assert!(
                probe_demote.scheduler.begin_device_demotion(1).unwrap().is_none(),
                "begin_device_demotion illegally offered a plan (aliased/pinned/non-quiescent)"
            );
        }
        if cp.pin_count() > 0
            || last_use > done
            || cp_page.0 < DEVICE_PAGES
            || !free.iter().any(|&p| p.0 < DEVICE_PAGES && p != ALIASED_PAGE)
        {
            let mut probe_promote = replay(path);
            assert!(
                probe_promote.scheduler.begin_device_promotion(self.cp, 1).unwrap().is_none(),
                "begin_device_promotion illegally offered a plan"
            );
        }
        if self.active_handle.is_none()
            || self.reader_pin
            || self.in_flight.is_some()
            || last_use > done
            || cp_page.0 < DEVICE_PAGES
            || !free.iter().any(|&p| p.0 < DEVICE_PAGES && p != ALIASED_PAGE)
        {
            let mut probe_active = replay(path);
            assert!(
                probe_active
                    .scheduler
                    .begin_active_prefix_promotion(1)
                    .unwrap()
                    .is_none(),
                "begin_active_prefix_promotion illegally offered a plan"
            );
        }
    }

    fn actions(&self) -> Vec<Action> {
        let mut out = Vec::new();
        let cp = self.scheduler.cache.checkpoint(self.cp).unwrap();
        let done = self.logical_fence(self.scheduler.cache.completed());
        let last_use = self.logical_fence(cp.last_use_fence());
        assert_eq!(
            self.scheduler.free_device_page_count(),
            self.scheduler
                .free_pages
                .range(..PageId(self.scheduler.device_page_capacity()))
                .count(),
            "incremental free_device_pages counter drifted from free_pages"
        );
        let cp_page = self.cp_page();
        let has_any_free = self
            .scheduler
            .free_pages
            .iter()
            .any(|&p| p != ALIASED_PAGE);
        let has_host_free = self
            .scheduler
            .free_pages
            .iter()
            .any(|&p| p.0 >= DEVICE_PAGES && p != ALIASED_PAGE);
        let has_device_free = self
            .scheduler
            .free_pages
            .iter()
            .any(|&p| p.0 < DEVICE_PAGES && p != ALIASED_PAGE);

        match &self.in_flight {
            None => {
                if cp.pin_count() == 0 && last_use <= done {
                    if cp_page.0 < DEVICE_PAGES && has_host_free {
                        out.push([1, 0, 0]);
                    }
                    if cp_page.0 >= DEVICE_PAGES && has_device_free {
                        out.push([3, 0, 0]);
                    }
                }
                if self.active_handle.is_some()
                    && !self.reader_pin
                    && last_use <= done
                    && cp_page.0 >= DEVICE_PAGES
                    && has_device_free
                {
                    out.push([14, 0, 0]);
                }
                if !self.reader_pin {
                    out.push([7, 0, 0]);
                }
                if self.active_handle.is_none() && has_any_free {
                    out.push([12, 0, 0]);
                }
                if self.active_handle.is_some() {
                    out.push([13, 0, 0]);
                }
            }
            Some(InFlightMigration::Idle(1, _)) => {
                out.push([2, 0, 0]);
                out.push([5, 0, 0]);
                out.push([6, 0, 0]);
            }
            Some(InFlightMigration::Idle(2, _)) => {
                out.push([4, 0, 0]);
                out.push([5, 0, 0]);
                out.push([6, 0, 0]);
            }
            Some(InFlightMigration::Active(_)) => {
                out.push([15, 0, 0]);
                out.push([5, 0, 0]);
                out.push([6, 0, 0]);
            }
            _ => unreachable!(),
        }
        if self.reader_pin {
            for fence in (last_use + 1)..=2 {
                out.push([8, 0, fence]);
            }
            out.push([9, 0, 0]);
        }
        for fence in (done + 1)..=2 {
            out.push([10, 0, fence]);
        }
        out
    }

    fn apply(&mut self, action: Action) {
        match action[0] {
            1 => {
                let plan = self
                    .scheduler
                    .begin_device_demotion(1)
                    .unwrap()
                    .expect("expected demotion plan");
                assert_eq!(plan.checkpoint, self.cp);
                assert_eq!(plan.pairs.len(), 1);
                assert_ne!(plan.pairs[0].1, ALIASED_PAGE);
                self.in_flight = Some(InFlightMigration::Idle(1, plan));
            }
            2 => {
                let Some(InFlightMigration::Idle(1, plan)) = self.in_flight.take() else {
                    panic!("expected in-flight demotion");
                };
                assert_eq!(self.scheduler.commit_device_demotion(plan).unwrap(), 1);
            }
            3 => {
                let plan = self
                    .scheduler
                    .begin_device_promotion(self.cp, 1)
                    .unwrap()
                    .expect("expected promotion plan");
                assert_eq!(plan.checkpoint, self.cp);
                assert_eq!(plan.pairs.len(), 1);
                assert_ne!(plan.pairs[0].1, ALIASED_PAGE);
                self.in_flight = Some(InFlightMigration::Idle(2, plan));
            }
            4 => {
                let Some(InFlightMigration::Idle(2, plan)) = self.in_flight.take() else {
                    panic!("expected in-flight idle promotion");
                };
                assert_eq!(self.scheduler.commit_device_promotion(plan).unwrap(), 1);
            }
            5 => match self.in_flight.take().unwrap() {
                InFlightMigration::Idle(_, plan) => {
                    let dst = plan.pairs[0].1;
                    self.scheduler.abort_kv_migration(plan, true).unwrap();
                    assert!(
                        self.scheduler.free_pages.contains(&dst),
                        "confirmed-drain abort must return destination page to free_pages"
                    );
                }
                InFlightMigration::Active(plan) => {
                    let dst = plan.pairs[0].1;
                    self.scheduler
                        .abort_active_prefix_promotion(plan, true)
                        .unwrap();
                    assert!(
                        self.scheduler.free_pages.contains(&dst),
                        "confirmed-drain active prefix abort must return destination page to free_pages"
                    );
                }
            },
            6 => match self.in_flight.take().unwrap() {
                InFlightMigration::Idle(_, plan) => {
                    let dst = plan.pairs[0].1;
                    self.scheduler.abort_kv_migration(plan, false).unwrap();
                    assert!(
                        !self.scheduler.free_pages.contains(&dst),
                        "unconfirmed-drain abort must not return destination page to free_pages"
                    );
                    self.leaked.insert(dst);
                }
                InFlightMigration::Active(plan) => {
                    let dst = plan.pairs[0].1;
                    self.scheduler
                        .abort_active_prefix_promotion(plan, false)
                        .unwrap();
                    assert!(
                        !self.scheduler.free_pages.contains(&dst),
                        "unconfirmed-drain active prefix abort must not return destination page to free_pages"
                    );
                    self.leaked.insert(dst);
                }
            },
            7 => {
                assert!(!self.reader_pin);
                self.scheduler.cache.pin(self.cp).unwrap();
                self.reader_pin = true;
            }
            8 => {
                assert!(self.reader_pin);
                self.scheduler
                    .cache
                    .mark_used(self.cp, Fence(self.fence_origin + action[2]))
                    .unwrap();
            }
            9 => {
                assert!(self.reader_pin);
                self.scheduler.cache.unpin(self.cp).unwrap();
                self.reader_pin = false;
            }
            10 => {
                let completed = Fence(self.fence_origin + action[2]);
                self.scheduler.completed = completed;
                let _ = self.scheduler.cache.advance_completed(completed).unwrap();
            }
            12 => {
                assert!(self.active_handle.is_none());
                let mut req_spec = tests::spec(64, MIN_PROMOTE_DECODE_TOKENS);
                req_spec.growable_output = true;
                let h = self.scheduler.admit(req_spec).unwrap();
                let req = self.scheduler.request(h).unwrap();
                assert_eq!(req.prefix, Some(self.cp));
                assert_eq!(req.shared_pages, vec![self.cp_page()]);
                assert_eq!(req.reserved_pages.len(), 1);
                assert_ne!(req.reserved_pages[0], ALIASED_PAGE);
                self.active_handle = Some(h);
            }
            13 => {
                let h = self.active_handle.take().unwrap();
                self.scheduler.cancel(h).unwrap();
            }
            14 => {
                let plan = self
                    .scheduler
                    .begin_active_prefix_promotion(1)
                    .unwrap()
                    .expect("expected active prefix promotion plan");
                assert_eq!(plan.checkpoint, self.cp);
                assert_eq!(plan.pairs.len(), 1);
                assert_ne!(plan.pairs[0].1, ALIASED_PAGE);
                self.in_flight = Some(InFlightMigration::Active(plan));
            }
            15 => {
                let Some(InFlightMigration::Active(plan)) = self.in_flight.take() else {
                    panic!("expected in-flight active prefix promotion");
                };
                let (moved, remapped_slots) = self
                    .scheduler
                    .commit_active_prefix_promotion(plan)
                    .unwrap();
                assert_eq!(moved, 1);
                assert_eq!(
                    remapped_slots,
                    vec![self.active_handle.unwrap().slot as usize]
                );
            }
            _ => unreachable!(),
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
fn kv_migration_matches_model() {
    let initial = Fixture::new();
    let mut queue = VecDeque::from([Vec::<Action>::new()]);
    let mut visited = BTreeSet::from([initial.projection()]);
    let mut edges = BTreeSet::new();
    let mut demotions = 0usize;
    let mut promotions = 0usize;
    let mut active_promotions = 0usize;
    let mut drained_aborts = 0usize;
    let mut unconfirmed_aborts = 0usize;
    let mut active_drained_aborts = 0usize;
    let mut active_unconfirmed_aborts = 0usize;
    let mut aliased_exhaustion_states = 0usize;

    while let Some(path) = queue.pop_front() {
        let fixture = replay(&path);
        fixture.assert_invariants_and_rejections(&path);
        let before = fixture.projection();
        edges.insert((before, [11, 0, 0], before));
        if fixture.in_flight.is_none()
            && fixture.cp_page().0 < DEVICE_PAGES
            && !fixture
                .scheduler
                .free_pages
                .iter()
                .any(|&p| p.0 >= DEVICE_PAGES && p != ALIASED_PAGE)
        {
            aliased_exhaustion_states += 1;
        }
        if path.len() == MAX_DEPTH {
            continue;
        }
        for action in fixture.actions() {
            let was_active_flight = matches!(fixture.in_flight, Some(InFlightMigration::Active(_)));
            let mut next_path = path.clone();
            next_path.push(action);
            let mut next = replay(&path);
            next.apply(action);
            next.assert_invariants_and_rejections(&next_path);
            let after = next.projection();
            match action[0] {
                2 => demotions += 1,
                4 => promotions += 1,
                15 => active_promotions += 1,
                5 => {
                    drained_aborts += 1;
                    if was_active_flight {
                        active_drained_aborts += 1;
                    }
                }
                6 => {
                    unconfirmed_aborts += 1;
                    if was_active_flight {
                        active_unconfirmed_aborts += 1;
                    }
                }
                _ => {}
            }
            edges.insert((before, action, after));
            if visited.insert(after) {
                queue.push_back(next_path);
            }
        }
    }

    assert!(demotions > 0, "no demotion commits observed");
    assert!(promotions > 0, "no promotion commits observed");
    assert!(
        active_promotions > 0,
        "no active-slot-pinned promotion commits observed"
    );
    assert!(drained_aborts > 0, "no drained aborts observed");
    assert!(unconfirmed_aborts > 0, "no unconfirmed-drain aborts observed");
    assert!(
        active_drained_aborts > 0,
        "no active-slot-pinned drained aborts observed"
    );
    assert!(
        active_unconfirmed_aborts > 0,
        "no active-slot-pinned unconfirmed aborts observed"
    );
    assert!(
        aliased_exhaustion_states > 0,
        "never reached state where only aliased host page remained free"
    );

    for (before, action, after) in &edges {
        println!(
            "KV_MIGRATION_EDGE [{:?},{:?},{:?}]",
            before.as_slice(),
            action.as_slice(),
            after.as_slice()
        );
    }
    println!(
        "KV_MIGRATION_COVERAGE states={} edges={} demotions={} promotions={} active_promotions={} drained_aborts={} unconfirmed_aborts={} active_drained_aborts={} active_unconfirmed_aborts={} aliased_exhaustion_states={}",
        visited.len(),
        edges.len(),
        demotions,
        promotions,
        active_promotions,
        drained_aborts,
        unconfirmed_aborts,
        active_drained_aborts,
        active_unconfirmed_aborts,
        aliased_exhaustion_states
    );
}

#[test]
fn active_private_and_reserved_kv_migration_invariants() {
    const TOTAL_PAGES: u32 = 10;
    const DEV_PAGES: u32 = 4;

    let mut s = tests::scheduler(3, TOTAL_PAGES, 2);
    s.set_device_pages(DEV_PAGES);
    s.scored_prefill_graphs(tests::STANDARD_PREFILL_CAPACITIES).unwrap();
    s.share_snapshot_pages(&[9..10, 9..10]).unwrap();

    let assert_conservation = |s: &RequestScheduler,
                               handles: &[RequestHandle],
                               reserved_dst: &[PageId],
                               leaked: &[PageId]| {
        assert_eq!(
            s.free_device_page_count(),
            s.free_pages.range(..PageId(DEV_PAGES)).count(),
            "free_device_pages drifted from free_pages"
        );
        let mut seen = BTreeSet::new();
        for &p in &s.free_pages {
            assert!(seen.insert(p), "duplicate free page {p:?}");
        }
        for &h in handles {
            let req = s.request(h).unwrap();
            for &p in req
                .shared_pages
                .iter()
                .chain(&req.private_pages)
                .chain(&req.reserved_pages)
            {
                assert!(seen.insert(p), "page {p:?} owned twice");
            }
        }
        for &p in reserved_dst {
            assert!(seen.insert(p), "reserved dst {p:?} overlaps existing owner");
        }
        for &p in leaked {
            assert!(seen.insert(p), "leaked page {p:?} returned to free_pages or reused");
        }
        for p in 0..TOTAL_PAGES {
            if s.page_snapshot_refs[p as usize] > 0 {
                assert!(
                    seen.insert(PageId(p)),
                    "snapshot-aliased page {p} overlapped free/active/reserved/leaked"
                );
            }
        }
        let expected: BTreeSet<PageId> = (0..TOTAL_PAGES).map(PageId).collect();
        assert_eq!(seen, expected, "page conservation violated across active private/reserved ops");
    };

    // Fill all 4 device pages with request A (192 prompt + 64 output = 4 pages).
    let mut spec_a = tests::spec(192, 64);
    spec_a.prompt = (0..192).map(|i| 1000 + i).collect();
    let a = s.admit(spec_a).unwrap();
    assert_eq!(s.free_device_page_count(), 0);

    // Admit decode-bound request B (128 prompt + 128 output, growable -> 3 host pages) and a
    // prompt_logprobs request P (64 prompt + 64 output -> 2 host pages). Both land on host VMM.
    let mut spec_b = tests::spec(128, 128);
    spec_b.prompt = (0..128).map(|i| 2000 + i).collect();
    spec_b.growable_output = true;
    let b = s.admit(spec_b).unwrap();

    let mut spec_p = tests::spec(64, 64);
    spec_p.prompt = (0..64).map(|i| 3000 + i).collect();
    spec_p.prompt_logprobs = true;
    let p = s.admit(spec_p).unwrap();

    // Advance B through Init + Prefill so B holds host-VMM private_pages AND reserved_pages.
    let mut f = 1u64;
    let mut b_prefilled = false;
    while !b_prefilled {
        let step = s.plan().unwrap();
        s.commit(&step, Fence(f)).unwrap();
        match step.kind {
            GraphKind::Init | GraphKind::Restore => {
                s.complete(Fence(f), &tests::state_records(&s, &step, f), Default::default())
                    .unwrap();
            }
            GraphKind::Prefill | GraphKind::ScoredPrefill => {
                let target = step.lanes[0].request;
                let end_tok = if target == a {
                    192
                } else if target == b {
                    128
                } else {
                    64
                };
                for out in s
                    .complete(Fence(f), &tests::records(target, f, end_tok, 1, 7, 1), Default::default())
                    .unwrap()
                {
                    s.published_output(out.request, Fence(f)).unwrap();
                }
                if target == b {
                    b_prefilled = true;
                }
            }
            GraphKind::Decode => {
                let mut recs = vec![CompletionRecord::default(); 4];
                for lane in &step.lanes {
                    let req = s.request(lane.request).unwrap();
                    recs[lane.request.slot as usize] = CompletionRecord {
                        generation: lane.request.generation as i64,
                        submission_sequence: f as i64,
                        consumed_tokens: req.consumed_tokens as i64 + 1,
                        generated_tokens: req.generated_tokens as i64 + 1,
                        token_id: 9,
                        status: 1,
                        ..Default::default()
                    };
                }
                for out in s.complete(Fence(f), &recs, Default::default()).unwrap() {
                    s.published_output(out.request, Fence(f)).unwrap();
                }
            }
            other => panic!("unexpected step {other:?}"),
        }
        f += 1;
    }

    // Cancel A to free all 4 device pages while B holds host private/reserved pages and P holds
    // host pages.
    s.cancel(a).unwrap();
    assert_eq!(s.free_device_page_count(), 4);
    assert_conservation(&s, &[b, p], &[], &[]);

    // 1. Confirmed-drain abort of active private promotion restores free_device_page_count().
    let plan_drained = s.begin_active_private_promotion(2).unwrap();
    assert_eq!(plan_drained.pairs.len(), 2);
    assert_eq!(s.free_device_page_count(), 2);
    let dsts: Vec<PageId> = plan_drained.pairs.iter().map(|&(_, d)| d).collect();
    assert_conservation(&s, &[b, p], &dsts, &[]);
    s.abort_active_private_promotion(plan_drained, true);
    assert_eq!(s.free_device_page_count(), 4);
    assert_conservation(&s, &[b, p], &[], &[]);

    // 2. Unconfirmed-drain abort quarantines the destination page out of free_pages.
    let plan_unconfirmed = s.begin_active_private_promotion(1).unwrap();
    let quarantined = plan_unconfirmed.pairs[0].1;
    assert_eq!(s.free_device_page_count(), 3);
    s.abort_active_private_promotion(plan_unconfirmed, false);
    assert!(
        !s.free_pages.contains(&quarantined),
        "unconfirmed-drain active private abort must not return destination page to free_pages"
    );
    assert_eq!(s.free_device_page_count(), 3);
    assert_conservation(&s, &[b, p], &[], &[quarantined]);

    // 3. Stale commit_active_private_promotion (wrong PageId or stale RequestHandle generation)
    // rejects atomically without mutating B and releases its reserved destination page back to free_pages.
    let free_dev_before_stale = s.free_device_page_count();
    let mut stale_page_plan = s.begin_active_private_promotion(1).unwrap();
    assert_eq!(s.free_device_page_count(), free_dev_before_stale - 1);
    stale_page_plan.entries[0].2 = PageId(TOTAL_PAGES);
    let b_private_before_stale = s.request(b).unwrap().private_pages.clone();
    assert!(s.commit_active_private_promotion(stale_page_plan).is_err());
    assert_eq!(s.free_device_page_count(), free_dev_before_stale);
    assert_eq!(s.request(b).unwrap().private_pages, b_private_before_stale);
    assert_conservation(&s, &[b, p], &[], &[quarantined]);

    let mut stale_gen_plan = s.begin_active_private_promotion(1).unwrap();
    stale_gen_plan.entries[0].0.generation = stale_gen_plan.entries[0].0.generation.wrapping_add(1);
    assert!(s.commit_active_private_promotion(stale_gen_plan).is_err());
    assert_eq!(s.free_device_page_count(), free_dev_before_stale);
    assert_eq!(s.request(b).unwrap().private_pages, b_private_before_stale);
    assert_conservation(&s, &[b, p], &[], &[quarantined]);

    // 4. Commit active private promotion moves B's host private_pages onto VRAM atomically.
    let plan_commit = s.begin_active_private_promotion(4).unwrap();
    let (moved, remapped_slots) = s.commit_active_private_promotion(plan_commit).unwrap();
    assert_eq!(moved, 2);
    assert_eq!(remapped_slots, vec![b.slot as usize]);
    assert!(s.request(b).unwrap().private_pages.iter().all(|p| p.0 < DEV_PAGES));
    assert_conservation(&s, &[b, p], &[], &[quarantined]);

    // 5. Rehome active reserved pages moves only decode-bound B, never prompt_logprobs P.
    let p_reserved_before = s.request(p).unwrap().reserved_pages.clone();
    let rehomed = s.rehome_active_reserved_pages_to_device();
    assert_eq!(rehomed, 1);
    assert!(s.request(b).unwrap().reserved_pages.iter().all(|p| p.0 < DEV_PAGES));
    assert_eq!(
        s.request(p).unwrap().reserved_pages,
        p_reserved_before,
        "prompt_logprobs request must not steal device VRAM via rehome"
    );
    assert_conservation(&s, &[b, p], &[], &[quarantined]);

    s.cancel(b).unwrap();
    s.cancel(p).unwrap();
}
