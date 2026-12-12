/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

use super::*;
use std::collections::{BTreeSet, VecDeque};

type Projection = [u64; 10];
type Action = [u64; 3];

const PAGES: u32 = 3;
const DEVICE_PAGES: u32 = 2;
const NONE_PAGE: u64 = 3;
const MAX_DEPTH: usize = 12;

enum ActiveMigration {
    Demote(KvPageMigrationBatch),
    Promote(KvPageMigrationPlan),
}

struct Fixture {
    scheduler: RequestScheduler,
    cp: CheckpointId,
    next_fence: u64,
    active_req: Option<(RequestHandle, PageId)>,
    restore: Option<(PageId, bool)>,
    migration: Option<ActiveMigration>,
    last_cleared: u64,
}

impl Fixture {
    fn new() -> Self {
        let mut s = tests::scheduler(2, PAGES, 4);
        s.set_device_pages(DEVICE_PAGES);
        // Snapshot 0 aliases onto device page 1; snapshot 1 aliases onto host page 2;
        // snapshots 2 and 3 alias no pages (0..0), backing quiescent checkpoint `cp` on page 0
        // plus one spare unaliased snapshot slot so request admission never evicts `cp`.
        s.share_snapshot_pages(&[1..2, 2..3, 0..0, 0..0]).unwrap();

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
        s.reserve_snapshot_id(SnapshotId(0));
        s.reserve_snapshot_id(SnapshotId(1));
        assert_eq!(s.cache.checkpoint(cp).unwrap().tail_pages(), &[PageId(0)]);
        assert_eq!(s.page_snapshot_refs[0], 0);
        assert_eq!(s.page_snapshot_refs[1], 1);
        assert_eq!(s.page_snapshot_refs[2], 1);
        assert!(s.free_pages.is_empty());
        assert!(s.page_holds_row_bytes.iter().all(|&dirty| !dirty));

        Self {
            scheduler: s,
            cp,
            next_fence: 4,
            active_req: None,
            restore: None,
            migration: None,
            last_cleared: NONE_PAGE,
        }
    }

    fn cp_page(&self) -> PageId {
        let tail = self.scheduler.cache.checkpoint(self.cp).unwrap().tail_pages();
        assert_eq!(tail.len(), 1);
        tail[0]
    }

    fn mask(pages: impl IntoIterator<Item = PageId>) -> u64 {
        pages.into_iter().map(|p| 1u64 << p.0).sum()
    }

    fn dirty_mask(&self) -> u64 {
        self.scheduler
            .page_holds_row_bytes
            .iter()
            .enumerate()
            .filter_map(|(p, &dirty)| dirty.then_some(1u64 << p))
            .sum()
    }

    fn aliased_mask(&self) -> u64 {
        self.scheduler
            .page_snapshot_refs
            .iter()
            .enumerate()
            .filter_map(|(p, &refs)| (refs > 0).then_some(1u64 << p))
            .sum()
    }

    fn projection(&self) -> Projection {
        let req_page = self.active_req.map_or(NONE_PAGE, |(_, p)| p.0 as u64);
        let (restore_page, restore_fetching) = match self.restore {
            Some((p, fetching)) => (p.0 as u64, u64::from(fetching)),
            None => (NONE_PAGE, 0),
        };
        let (mig_dir, mig_dst) = match &self.migration {
            Some(ActiveMigration::Demote(batch)) => {
                assert_eq!(batch.pairs.len(), 1);
                (1, batch.pairs[0].1.0 as u64)
            }
            Some(ActiveMigration::Promote(plan)) => {
                assert_eq!(plan.pairs.len(), 1);
                (2, plan.pairs[0].1.0 as u64)
            }
            None => (0, NONE_PAGE),
        };
        [
            self.cp_page().0 as u64,
            self.aliased_mask(),
            Self::mask(self.scheduler.free_pages.iter().copied()),
            self.dirty_mask(),
            req_page,
            restore_page,
            restore_fetching,
            mig_dir,
            mig_dst,
            self.last_cleared,
        ]
    }

    fn assert_invariants(&self) {
        let cp_page = self.cp_page();
        assert!(
            !self.scheduler.page_holds_row_bytes[cp_page.0 as usize],
            "checkpoint page {} must never remain dirty",
            cp_page.0
        );
        if let Some((_, req_page)) = self.active_req {
            assert!(
                !self.scheduler.page_holds_row_bytes[req_page.0 as usize],
                "active request page {} must never remain dirty after commit()",
                req_page.0
            );
            assert!(
                self.scheduler.dirty_reclaimed_pages(&[req_page]).is_empty(),
                "dirty_reclaimed_pages must be empty for committed request page"
            );
        }
        if let Some((restore_page, true)) = self.restore {
            assert!(
                !self.scheduler.page_holds_row_bytes[restore_page.0 as usize],
                "HostStore::fetch target page {} must be zeroed before fetch starts",
                restore_page.0
            );
        }
        if self.last_cleared != NONE_PAGE {
            let req_page = self.active_req.expect("last_cleared requires active request").1;
            assert_eq!(self.last_cleared, req_page.0 as u64);
            assert!(!self.scheduler.page_holds_row_bytes[req_page.0 as usize]);
        }
    }

    fn actions(&self) -> Vec<Action> {
        let mut out = Vec::new();
        // 1: ReleaseSnapshot(p)
        for p in [1u64, 2] {
            if self.scheduler.page_snapshot_refs[p as usize] > 0 {
                out.push([1, p, 0]);
            }
        }
        // 2: ReserveSnapshot(p)
        for p in [1u64, 2] {
            if self.scheduler.free_pages.contains(&PageId(p as u32)) {
                out.push([2, p, 0]);
            }
        }
        // 3: CommitReuse(p, wasDirty) — RequestScheduler pops the lowest free page on admit()
        if self.active_req.is_none()
            && let Some(&first_free) = self.scheduler.free_pages.first()
        {
            let was_dirty = u64::from(self.scheduler.page_holds_row_bytes[first_free.0 as usize]);
            out.push([3, first_free.0 as u64, was_dirty]);
        }
        // 4: FinishRequest
        if self.active_req.is_some() {
            out.push([4, 0, 0]);
        }
        // 5: BeginHostRestore(p)
        if self.restore.is_none() {
            for &p in &self.scheduler.free_pages {
                out.push([5, p.0 as u64, 0]);
            }
        }
        // 6/7/8/9: Host restore zeroing / fetch / rollback / finish
        match self.restore {
            Some((p, false)) => {
                if self.scheduler.page_holds_row_bytes[p.0 as usize] {
                    out.push([6, 0, 0]); // ZeroRestoreOk
                    out.push([8, 0, 0]); // ZeroRestoreErr
                } else {
                    out.push([7, 0, 0]); // StartFetchClean
                }
            }
            Some((_, true)) => {
                out.push([9, 0, 0]); // FinishHostRestore
            }
            None => {}
        }
        // 10/11/12/13/14/15: Two-tier KV migration
        match &self.migration {
            None => {
                if self.cp_page().0 < DEVICE_PAGES {
                    if self.scheduler.free_pages.contains(&PageId(2)) {
                        out.push([10, 2, 0]); // BeginDemote(2)
                    }
                } else if let Some(&dst) = self
                    .scheduler
                    .free_pages
                    .range(..PageId(DEVICE_PAGES))
                    .next()
                {
                    out.push([13, dst.0 as u64, 0]); // BeginPromote(dst)
                }
            }
            Some(ActiveMigration::Demote(_)) => {
                out.push([11, 0, 0]); // CommitDemote
                out.push([12, 0, 0]); // AbortDemote
            }
            Some(ActiveMigration::Promote(_)) => {
                out.push([14, 0, 0]); // CommitPromote
                out.push([15, 0, 0]); // AbortPromote
            }
        }
        out
    }

    fn apply(&mut self, action: Action) {
        self.last_cleared = NONE_PAGE;
        match action[0] {
            1 => {
                let p = action[1] as u32;
                let snap = SnapshotId(p - 1);
                self.scheduler.release_snapshot(snap);
            }
            2 => {
                let p = action[1] as u32;
                let snap = SnapshotId(p - 1);
                self.scheduler.reserve_snapshot_id(snap);
            }
            3 => {
                let expected_page = PageId(action[1] as u32);
                let expected_dirty = action[2] == 1;
                let handle = self.scheduler.admit(tests::spec(1, 1)).unwrap();
                let init_fence = self.next_fence;
                self.next_fence += 1;
                tests::init(&mut self.scheduler, init_fence);
                let plan = self.scheduler.plan().unwrap();
                assert_eq!(plan.kind, GraphKind::Prefill);
                let prefill_fence = self.next_fence;
                self.next_fence += 1;
                self.scheduler.commit(&plan, Fence(prefill_fence)).unwrap();
                let cleared = self
                    .scheduler
                    .cleared_pages(Fence(prefill_fence))
                    .unwrap()
                    .to_vec();
                let req_pages: Vec<PageId> = self
                    .scheduler
                    .request(handle)
                    .unwrap()
                    .private_pages
                    .clone();
                assert_eq!(req_pages, vec![expected_page]);
                if expected_dirty {
                    assert_eq!(cleared, vec![expected_page]);
                    self.last_cleared = expected_page.0 as u64;
                } else {
                    assert!(cleared.is_empty());
                }
                // Complete the prefill step (still active) so FinishRequest can cleanly retire.
                for out in self
                    .scheduler
                    .complete(
                        Fence(prefill_fence),
                        &tests::records(handle, prefill_fence, 1, 1, 7, 1),
                        Default::default(),
                    )
                    .unwrap()
                {
                    self.scheduler
                        .published_output(out.request, Fence(prefill_fence))
                        .unwrap();
                }
                self.active_req = Some((handle, expected_page));
            }
            4 => {
                let (handle, page) = self.active_req.take().unwrap();
                self.scheduler.cancel(handle).unwrap();
                assert!(self.scheduler.free_pages.contains(&page));
            }
            5 => {
                let p = PageId(action[1] as u32);
                assert!(self.scheduler.remove_free_page(p));
                self.restore = Some((p, false));
            }
            6 => {
                let (p, fetching) = self.restore.unwrap();
                assert!(!fetching);
                let dirty = self.scheduler.dirty_reclaimed_pages(&[p]);
                assert_eq!(dirty, vec![p.0]);
                self.scheduler.clear_dirty_reclaimed_pages(&dirty);
                self.restore = Some((p, true));
            }
            7 => {
                let (p, fetching) = self.restore.unwrap();
                assert!(!fetching);
                assert!(self.scheduler.dirty_reclaimed_pages(&[p]).is_empty());
                self.restore = Some((p, true));
            }
            8 => {
                let (p, fetching) = self.restore.take().unwrap();
                assert!(!fetching);
                let dirty = self.scheduler.dirty_reclaimed_pages(&[p]);
                assert_eq!(dirty, vec![p.0]);
                // Failed GPU zeroing leaves dirty bit intact and returns page to free_pages.
                assert!(self.scheduler.insert_free_page(p));
            }
            9 => {
                let (p, fetching) = self.restore.take().unwrap();
                assert!(fetching);
                assert!(self.scheduler.insert_free_page(p));
            }
            10 => {
                let expected_dst = PageId(action[1] as u32);
                let batch = self
                    .scheduler
                    .begin_device_demotion_batch_excluding(1, None)
                    .unwrap()
                    .expect("expected demotion batch");
                assert_eq!(batch.pairs.len(), 1);
                assert_eq!(batch.pairs[0].1, expected_dst);
                self.migration = Some(ActiveMigration::Demote(batch));
            }
            11 => {
                let Some(ActiveMigration::Demote(batch)) = self.migration.take() else {
                    panic!("expected active demotion");
                };
                assert_eq!(self.scheduler.commit_device_demotion_batch(batch).unwrap(), 1);
            }
            12 => {
                let Some(ActiveMigration::Demote(batch)) = self.migration.take() else {
                    panic!("expected active demotion");
                };
                self.scheduler.abort_kv_migration_batch(batch, true).unwrap();
            }
            13 => {
                let expected_dst = PageId(action[1] as u32);
                let plan = self
                    .scheduler
                    .begin_device_promotion(self.cp, 1)
                    .unwrap()
                    .expect("expected promotion plan");
                assert_eq!(plan.pairs.len(), 1);
                assert_eq!(plan.pairs[0].1, expected_dst);
                self.migration = Some(ActiveMigration::Promote(plan));
            }
            14 => {
                let Some(ActiveMigration::Promote(plan)) = self.migration.take() else {
                    panic!("expected active promotion");
                };
                assert_eq!(self.scheduler.commit_device_promotion(plan).unwrap(), 1);
            }
            15 => {
                let Some(ActiveMigration::Promote(plan)) = self.migration.take() else {
                    panic!("expected active promotion");
                };
                self.scheduler.abort_kv_migration(plan, true).unwrap();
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
fn reclaimed_page_zeroing_matches_model() {
    let initial = Fixture::new();
    let mut queue = VecDeque::from([Vec::<Action>::new()]);
    let mut visited = BTreeSet::from([initial.projection()]);
    let mut edges = BTreeSet::new();
    let mut dirty_commit_reuses = 0usize;
    let mut dirty_restore_zeros = 0usize;
    let mut dirty_restore_rollbacks = 0usize;
    let mut dirty_demote_commits = 0usize;
    let mut dirty_promote_commits = 0usize;

    while let Some(path) = queue.pop_front() {
        let fixture = replay(&path);
        fixture.assert_invariants();
        let before = fixture.projection();
        edges.insert((before, [16, 0, 0], before));
        if path.len() == MAX_DEPTH {
            continue;
        }
        for action in fixture.actions() {
            let mut next = replay(&path);
            let before_dirty = next.dirty_mask();
            let mig_dst = match &next.migration {
                Some(ActiveMigration::Demote(b)) => Some(b.pairs[0].1.0),
                Some(ActiveMigration::Promote(p)) => Some(p.pairs[0].1.0),
                None => None,
            };
            next.apply(action);
            next.assert_invariants();
            let after = next.projection();
            match action[0] {
                3 if action[2] == 1 => dirty_commit_reuses += 1,
                6 => dirty_restore_zeros += 1,
                8 => dirty_restore_rollbacks += 1,
                11 if mig_dst.is_some_and(|d| (before_dirty & (1u64 << d)) != 0) => {
                    dirty_demote_commits += 1
                }
                14 if mig_dst.is_some_and(|d| (before_dirty & (1u64 << d)) != 0) => {
                    dirty_promote_commits += 1
                }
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

    assert!(dirty_commit_reuses > 0, "must observe dirty page cleared via commit()");
    assert!(dirty_restore_zeros > 0, "must observe dirty page zeroed before host restore");
    assert!(dirty_restore_rollbacks > 0, "must observe dirty bit preserved on restore zero error");
    assert!(dirty_demote_commits > 0, "must observe dirty host destination cleared on demotion commit");
    assert!(dirty_promote_commits > 0, "must observe dirty device destination cleared on promotion commit");

    for (before, action, after) in &edges {
        println!(
            "RECLAIMED_ZEROING_EDGE [{:?},{:?},{:?}]",
            before.as_slice(),
            action.as_slice(),
            after.as_slice()
        );
    }
    println!(
        "RECLAIMED_ZEROING_COVERAGE states={} edges={} commit_reuses={} restore_zeros={} restore_rollbacks={} dirty_demotes={} dirty_promotes={}",
        visited.len(),
        edges.len(),
        dirty_commit_reuses,
        dirty_restore_zeros,
        dirty_restore_rollbacks,
        dirty_demote_commits,
        dirty_promote_commits,
    );
}
