/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

use super::*;
use crate::runtime_core::{format::Memory, protobuf::wire::Sizing};
use crate::scheduler::tests::{scheduler, spec};
use flare_selene::Plane;

fn pool() -> Allocation {
    Allocation {
        name: "pool".into(),
        nbytes: BLOCK as usize * 2,
        alignment: BLOCK as usize,
        address: Some(1 << 44),
        memory: Memory::Device,
        file: None,
        data_spans: vec![],
        sources: vec![],
        relocations: vec![],
        sizing: Some(Sizing {
            capacity: 2,
            unit_bytes: BLOCK,
            minimum: 2,
            maximum: 4096,
            ..Default::default()
        }),
    }
}

fn geometry(pages: u64, units: &[u64], snapshots: u64) -> CacheGeometry {
    CacheGeometry {
        page_tokens: 64,
        page_capacity: pages,
        row_capacity: 2 + snapshots,
        row: Plane {
            name: "row".into(),
            address: 1 << 42,
            unit_bytes: BLOCK + 256,
        },
        planes: units
            .iter()
            .enumerate()
            .map(|(i, &unit_bytes)| Plane {
                name: format!("p{i}"),
                address: (i as u64 + 1) << 36,
                unit_bytes,
            })
            .collect(),
        placement: Default::default(),
        codec_fields: vec![],
        snapshot_pages: vec![],
    }
}

fn layout(g: &CacheGeometry) -> Layout {
    Layout::new(g, 2, &vec![BLOCK; g.planes.len()], BLOCK).unwrap()
}

#[test]
fn lending_preserves_alias_conflicts_and_all_page_prefixes() {
    for pages in 33..=65 {
        for snapshots in 0..=4 {
            let g = geometry(pages, &[BLOCK / 4, BLOCK / 8 + 512], snapshots);
            let mut layout = layout(&g);
            let aliases = layout.aliases.clone();
            let bytes = layout.tier_bytes();
            let plan = Plan::new(&pool(), &g, &mut layout, 3, u64::MAX).unwrap();
            layout.verify_physical_invariants(&g, 2);
            assert_eq!(layout.tier_bytes(), bytes);
            assert_eq!(layout.aliases, aliases);
            let physical = layout.physical_plan(&g, &[], None);
            for keep in 0..=plan.pages {
                let (count, limit) = plan.target(keep);
                assert!(limit >= keep.max(plan.reserve));
                let mut moved = std::collections::HashSet::new();
                for &(_, index) in &plan.blocks[..count] {
                    assert!(moved.insert(index));
                    let block = &physical.chunks[index];
                    assert_eq!(block.bytes, BLOCK);
                    let (name, va, len) = &block.mappings[0];
                    let p = g.planes.iter().find(|p| p.name == *name).unwrap();
                    assert!(*va >= p.address + u64::from(limit) * p.unit_bytes);
                    assert_eq!(*len, BLOCK);
                    if let Some((_, row, size)) = block.mappings.get(1) {
                        let offset = row - g.row.address;
                        let first = offset / g.row.unit_bytes;
                        let last = (offset + size).div_ceil(g.row.unit_bytes);
                        for id in first..last.min(g.row_capacity) {
                            assert!(id >= 2);
                            assert!(aliases[(id - 2) as usize].end > limit);
                        }
                    }
                }
                let expected: u64 = g
                    .planes
                    .iter()
                    .map(|p| {
                        (g.page_capacity * p.unit_bytes / BLOCK).saturating_sub(
                            (u64::from(keep.max(plan.reserve)) * p.unit_bytes).div_ceil(BLOCK),
                        )
                    })
                    .sum();
                assert!(count as u64 >= expected);
            }
        }
    }
}

#[test]
fn limits_reject_unbackable_geometry_and_bound_pool_extension() {
    let g = geometry(128, &[BLOCK / 4], 2);
    let mut p = pool();
    let base = p.nbytes as u64;
    assert!(Plan::new(&p, &g, &mut layout(&g), 128, u64::MAX).is_err());
    assert!(Plan::new(&p, &g, &mut layout(&g), 0, base + BLOCK - 1).is_err());
    let plan = Plan::new(&p, &g, &mut layout(&g), 4, base + BLOCK).unwrap();
    assert_eq!(plan.target(4).0, 1);
    p.address = Some(1);
    assert!(Plan::new(&p, &g, &mut layout(&g), 4, u64::MAX).is_err());
}

#[test]
fn a_failed_fence_never_returns_a_page() {
    let g = geometry(64, &[BLOCK / 4], 0);
    let plan = Plan::new(&pool(), &g, &mut layout(&g), 4, u64::MAX).unwrap();
    let mut s = scheduler(1, 64, 0);
    let (blocks, limit) = plan.target(4);
    let err = s.resize_backing(limit, || {
        plan.transfer(blocks, |action| {
            assert!(matches!(action, Action::Drain));
            Err("unconfirmed DMA drain".into())
        })
    });
    assert!(err.is_err());
    assert_eq!(s.free_page_count(), limit as usize);
    assert_eq!(plan.metrics(), (0, 0, 0));
    assert!(s.admit(spec(512, 1)).is_err());
    assert!(s.pending_backing() > limit);
}

#[test]
fn lending_churn_with_concurrent_admissions_and_abrupt_retirement() {
    use crate::cache::Fence;
    use crate::execution::{CompletionRecord, GraphKind};
    use crate::scheduler::RequestSpec;

    const PAGES: u32 = 512;
    let g = geometry(PAGES.into(), &[BLOCK / 4, BLOCK / 16], 0);
    let plan = Plan::new(&pool(), &g, &mut layout(&g), 8, u64::MAX).unwrap();
    let mut s = scheduler(64, PAGES, 0);
    let mut pool = Vec::new();
    let mut active = 0;
    let mut transitions = 0;
    let mut move_to = |count| {
        let mut drained = false;
        plan.transfer(count, |action| {
            match action {
                Action::Drain => {
                    assert!(!drained);
                    transitions += 1;
                    drained = true;
                }
                Action::Rebuild(bytes) => {
                    assert!(drained);
                    assert!(bytes <= plan.bytes + pool.len() as u64 * BLOCK);
                    active = ((bytes - plan.bytes) / BLOCK) as usize;
                }
                Action::Lend(blocks) => {
                    for i in blocks {
                        assert!(drained && !pool.contains(&plan.blocks[i].1));
                        assert_eq!(pool.len(), i);
                        pool.push(plan.blocks[i].1);
                    }
                }
                Action::Return(blocks) => {
                    for i in blocks.rev() {
                        assert!(drained && i >= active);
                        assert_eq!(pool.pop(), Some(plan.blocks[i].1));
                    }
                }
            }
            Ok(())
        })?;
        assert_eq!(pool.len(), active);
        assert_eq!(plan.metrics().0, active as u64 * BLOCK);
        Ok(())
    };
    let mut tokens = 0;
    let mut retired = 0;
    let mut fence = 0;
    let mut spikes = 0;
    for cycle in 0..512 {
        let (blocks, limit) = plan.target(s.free_suffix().max(plan.reserve));
        s.resize_backing(limit, || move_to(blocks)).unwrap();
        let pages = 1 + cycle % 8;
        let prompt = pages * 64 - 1;
        let prefill_only = cycle < 72;
        let mut handles = Vec::new();
        for _ in 0..64 {
            loop {
                match s.admit(RequestSpec {
                    prefill_only,
                    ..spec(prompt, u32::from(!prefill_only))
                }) {
                    Ok(handle) => {
                        handles.push(handle);
                        tokens += prompt;
                        break;
                    }
                    Err(crate::Error::Admission(crate::AdmissionError::Capacity(_))) => {
                        let need = s.pending_backing();
                        assert!(need > 0);
                        let (count, limit) = plan.target(need.saturating_add(plan.reserve));
                        s.resize_backing(limit, || move_to(count)).unwrap();
                        spikes += 1;
                    }
                    Err(err) => panic!("{err}"),
                }
            }
        }
        assert_eq!(s.active_request_count(), 64);
        assert_eq!(s.free_suffix() as usize, pages * 64);
        assert!(s.admit(spec(1, 1)).is_err());
        if prefill_only {
            while let Some(step) = s.plan() {
                fence += 1;
                s.commit(&step, Fence(fence)).unwrap();
                let mut records = vec![CompletionRecord::default(); 64];
                for lane in &step.lanes {
                    let end = if step.kind == GraphKind::Init {
                        0
                    } else {
                        assert!(step.kind.is_prefill());
                        lane.start_position + lane.tokens as u64
                    };
                    records[lane.request.slot as usize] = CompletionRecord {
                        generation: lane.request.generation as i64,
                        submission_sequence: fence as i64,
                        consumed_tokens: end as i64,
                        token_id: -1,
                        status: 2,
                        ..Default::default()
                    };
                }
                s.complete(Fence(fence), &records, Default::default())
                    .unwrap();
            }
            for handle in handles {
                let consumed = s.request(handle).unwrap().consumed_tokens;
                assert_eq!(consumed, prompt as u64);
                s.finish(handle).unwrap();
                retired += consumed;
            }
        } else {
            for handle in handles.into_iter().rev() {
                s.cancel(handle).unwrap();
            }
        }
        assert_eq!(s.free_suffix(), 0);
    }
    s.resize_backing(PAGES, || move_to(0)).unwrap();
    assert!(pool.is_empty());
    assert_eq!(s.free_device_page_count(), PAGES as usize);
    let (bytes, lends, reclaims) = plan.metrics();
    assert_eq!((bytes, lends), (0, reclaims));
    assert!(retired >= 1_200_000 && spikes >= 500 && transitions >= 1_000);
    eprintln!(
        "cycles=512 concurrent=64 prompt_tokens={tokens} retired_prompt_tokens={retired} fences={fence} spikes={spikes} transitions={transitions} blocks_lent={lends} blocks_reclaimed={reclaims} final_lent_bytes={bytes}"
    );
}

#[test]
fn lending_stops_reclaim_on_a_failed_directory_rebuild() {
    let g = geometry(64, &[BLOCK / 4], 0);
    let plan = Plan::new(&pool(), &g, &mut layout(&g), 4, u64::MAX).unwrap();
    let mut s = scheduler(1, 64, 0);
    let (blocks, limit) = plan.target(4);
    let mut owned = 0;
    s.resize_backing(limit, || {
        plan.transfer(blocks, |action| {
            if let Action::Lend(indices) = action {
                assert_eq!(indices, 0..blocks);
                owned = indices.len();
            }
            Ok(())
        })
    })
    .unwrap();
    let mut drained = false;
    let err = s.resize_backing(64, || {
        plan.transfer(0, |action| match action {
            Action::Drain => {
                drained = true;
                Ok(())
            }
            Action::Rebuild(bytes) => {
                assert!(drained);
                assert_eq!(bytes, plan.bytes);
                Err("pool rebuild failed".into())
            }
            _ => panic!("released a live directory slot"),
        })
    });
    assert!(err.is_err());
    assert_eq!(s.free_page_count(), limit as usize);
    assert_eq!(plan.metrics(), (owned as u64 * BLOCK, blocks as u64, 0));
}

#[test]
fn lending_retains_long_prefixes_across_decode_bursts() {
    use crate::cache::Fence;
    use crate::execution::{CompletionRecord, GraphKind};
    use crate::scheduler::tests::long_context_scheduler;

    let units = [18432, 4352, 18432, 4352, 18432, 4352, 36864, 8704];
    let execution = 17;
    let mut g = geometry(32768, &units, 4608);
    g.row_capacity = execution + 4608;
    g.page_tokens = 128;
    g.row.unit_bytes = BLOCK / 8;
    let prompts: Vec<_> = (0..16)
        .map(|i| {
            let mut r = spec((922 + usize::from(i < 13)) * 128 - 1, 0);
            r.prompt[0] = 120000 + i;
            r.prefill_only = true;
            r
        })
        .collect();
    for reserve in [16384, 19456, 24576] {
        let mut layout = Layout::new(&g, execution, &[BLOCK; 8], BLOCK).unwrap();
        let plan = Plan::new(&pool(), &g, &mut layout, reserve, u64::MAX).unwrap();
        let mut s = long_context_scheduler(layout.aliases.len() as u32);
        s.share_snapshot_pages(&layout.aliases).unwrap();
        let mut rebuilds = Vec::new();
        let mut resize = |s: &mut crate::scheduler::RequestScheduler, reason| {
            let Some((count, limit)) = plan.resize_target(s, reason) else {
                return;
            };
            s.resize_backing(limit, || {
                plan.transfer(count, |action| {
                    if let Action::Rebuild(bytes) = action {
                        assert_eq!(bytes, plan.bytes + count as u64 * BLOCK);
                        rebuilds.push((limit, bytes - plan.bytes));
                    }
                    Ok(())
                })
            })
            .unwrap();
        };
        resize(&mut s, Resize::Startup);
        let mut fence = 0;
        for (i, prompt) in prompts.iter().enumerate() {
            let handle = match s.admit(prompt.clone()) {
                Ok(handle) => handle,
                Err(crate::Error::Admission(crate::AdmissionError::Capacity(_))) => {
                    assert!(s.pending_backing() > 0);
                    assert_eq!(s.stats().snapshot_evictions, 0);
                    resize(&mut s, Resize::Demand);
                    s.admit(prompt.clone()).unwrap()
                }
                Err(error) => panic!("{error}"),
            };
            while let Some(step) = s.plan() {
                let lane = &step.lanes[0];
                let end = match step.kind {
                    GraphKind::Init => 0,
                    GraphKind::Snapshot => s.request(handle).unwrap().consumed_tokens,
                    kind if kind.is_prefill() => lane.start_position + lane.tokens as u64,
                    kind => panic!("{kind:?}"),
                };
                fence += 1;
                s.commit(&step, Fence(fence)).unwrap();
                let mut records = vec![CompletionRecord::default(); 16];
                records[handle.slot as usize] = CompletionRecord {
                    generation: handle.generation as i64,
                    submission_sequence: fence as i64,
                    consumed_tokens: end as i64,
                    token_id: -1,
                    status: 2,
                    ..Default::default()
                };
                s.complete(Fence(fence), &records, Default::default())
                    .unwrap();
            }
            s.finish(handle).unwrap();
            assert_eq!(s.stats().cached_checkpoints, i + 1);
            resize(&mut s, Resize::Demand);
        }
        if reserve == 19456 {
            // Returning all backing must not prevent a later loan or lose
            // the 16 cached prefixes and their aliased continuation rows.
            resize(&mut s, Resize::Restore);
            let first_free = s.free_suffix();
            resize(&mut s, Resize::Idle);
            assert!(plan.metrics().0 > 0);
            assert!(s.free_page_count() >= 512);
            assert_eq!(s.free_suffix(), first_free);
        }
        let before = plan.metrics();
        for _ in 0..10 {
            let mut handles = Vec::new();
            for prompt in &prompts {
                let mut decode = prompt.clone();
                decode.prefill_only = false;
                decode.max_new_tokens = 1024;
                let h = s.admit(decode).unwrap();
                assert_eq!(
                    s.request(h).unwrap().reused_prompt_tokens(),
                    prompt.prompt.len() as u64
                );
                handles.push(h);
            }
            for h in handles {
                s.cancel(h).unwrap();
            }
            resize(&mut s, Resize::Demand);
            assert_eq!(plan.metrics(), before);
        }
        let stats = s.stats();
        eprintln!(
            "reserve={reserve} rebuilds={rebuilds:?} free={} aliases={} cached={} hits={} evicted={}",
            s.free_page_count(),
            stats.snapshot_backing_pages,
            stats.cached_checkpoints,
            stats.cache_hits,
            stats.snapshot_evictions
        );
        assert_eq!(stats.snapshot_evictions, 0);
        assert_eq!(stats.cache_hits, 160);
        assert_eq!(stats.cached_checkpoints, 16);
        assert_eq!(rebuilds.len(), if reserve == 19456 { 3 } else { 1 });
        if reserve == 19456 {
            assert_eq!(rebuilds[0], (19456, 721 * BLOCK));
            assert_eq!(rebuilds[1], (32768, 0));
        }
        if reserve == 16384 {
            assert_eq!(rebuilds[0], (16384, 890 * BLOCK));
        }
    }
}

#[test]
fn lending_two_ranks_share_a_page_limit_and_commit_after_both_fences() {
    let make = |units: &[u64]| {
        let g = geometry(128, units, 2);
        Plan::new(&pool(), &g, &mut layout(&g), 8, u64::MAX).unwrap()
    };
    let mut plans = [make(&[BLOCK, BLOCK]), make(&[BLOCK])];
    let individual: Vec<_> = plans.iter().map(|p| p.blocks.clone()).collect();
    Plan::agree(&mut plans).unwrap();
    let refs = [&plans[0], &plans[1]];
    for keep in 8..=128 {
        let expected = individual
            .iter()
            .map(|blocks| blocks.partition_point(|b| b.0 >= keep))
            .min()
            .unwrap();
        for plan in refs {
            assert_eq!(plan.target(keep), (expected, keep));
        }
    }
    assert!(Plan::transfer_all(&refs[..1], 1, |_| panic!("partial group")).is_err());
    let mut scheduler = scheduler(1, 128, 2);
    let mut mapped = [Vec::new(), Vec::new()];
    let mut resize = |reason, scheduler: &mut crate::scheduler::RequestScheduler| {
        let (count, limit) = plans[0].resize_target(scheduler, reason).unwrap();
        let mut drained = false;
        let mut rebuilt = false;
        scheduler
            .resize_backing(limit, || {
                Plan::transfer_all(&refs, count, |action| {
                    match action {
                        Action::Drain => drained = true,
                        Action::Rebuild(bytes) => {
                            assert!(drained);
                            assert!(mapped.iter().all(|v| v.len() >= count));
                            assert_eq!(bytes, plans[0].bytes + count as u64 * BLOCK);
                            rebuilt = true;
                        }
                        Action::Lend(blocks) => {
                            assert!(drained && !rebuilt);
                            for (rank, v) in mapped.iter_mut().enumerate() {
                                for i in blocks.clone() {
                                    assert!(individual[rank][i].0 >= limit);
                                    v.push(plans[rank].blocks[i].1);
                                }
                            }
                        }
                        Action::Return(blocks) => {
                            assert!(drained && rebuilt);
                            for (rank, v) in mapped.iter_mut().enumerate() {
                                for i in blocks.clone().rev() {
                                    assert_eq!(v.pop(), Some(individual[rank][i].1));
                                }
                            }
                        }
                    }
                    Ok(())
                })
            })
            .unwrap();
        assert!(drained && rebuilt);
        assert_eq!(plans[0].metrics(), plans[1].metrics());
        assert_eq!(scheduler.free_page_count(), limit as usize);
    };
    resize(Resize::Startup, &mut scheduler);
    let request = spec(9 * 64 - 1, 1);
    assert!(scheduler.admit(request.clone()).is_err());
    resize(Resize::Demand, &mut scheduler);
    let handle = scheduler.admit(request).unwrap();
    scheduler.cancel(handle).unwrap();
    resize(Resize::Restore, &mut scheduler);
    assert_eq!(plans[0].metrics(), (0, 120, 120));
    assert!(mapped.iter().all(Vec::is_empty));
}

#[test]
fn lending_failed_group_rebuild_withholds_the_entire_suffix() {
    let g = geometry(64, &[BLOCK / 4], 0);
    let mut plans = [0, 1].map(|_| Plan::new(&pool(), &g, &mut layout(&g), 4, u64::MAX).unwrap());
    Plan::agree(&mut plans).unwrap();
    let refs = [&plans[0], &plans[1]];
    let mut scheduler = scheduler(1, 64, 0);
    let (count, limit) = plans[0].target(4);
    scheduler
        .resize_backing(limit, || {
            Plan::transfer_all(&refs, count, |action| {
                if let Action::Lend(blocks) = action {
                    assert_eq!(blocks, 0..count);
                }
                Ok(())
            })
        })
        .unwrap();
    let result = scheduler.resize_backing(64, || {
        Plan::transfer_all(&refs, 0, |action| match action {
            Action::Rebuild(_) => Err("peer directory fence failed".into()),
            Action::Return(_) => panic!("unmapped before peer fence"),
            _ => Ok(()),
        })
    });
    assert!(result.is_err());
    assert_eq!(scheduler.free_page_count(), limit as usize);
    for plan in refs {
        assert_eq!(plan.metrics(), (count as u64 * BLOCK, count as u64, 0));
    }
}

#[test]
fn lending_rejects_mismatched_rank_geometry_and_progress() {
    let make = |pages, reserve| {
        let g = geometry(pages, &[BLOCK / 4], 0);
        Plan::new(&pool(), &g, &mut layout(&g), reserve, u64::MAX).unwrap()
    };
    assert!(Plan::agree(&mut [make(64, 4), make(63, 4)]).is_err());
    assert!(Plan::agree(&mut [make(64, 4), make(64, 8)]).is_err());
    let mut plans = [make(64, 4), make(64, 4)];
    plans[0]
        .transfer(1, |action| {
            if let Action::Lend(blocks) = action {
                assert_eq!(blocks, 0..1);
            }
            Ok(())
        })
        .unwrap();
    Plan::agree(&mut plans).unwrap();
    let refs = [&plans[0], &plans[1]];
    assert!(Plan::transfer_all(&refs, 0, |_| panic!("divergent ranks")).is_err());
    assert_eq!(plans[0].metrics(), (BLOCK, 1, 0));
    assert_eq!(plans[1].metrics(), (0, 0, 0));
}

#[test]
fn lending_returns_one_batch_or_the_actual_shortfall() {
    // Four blocks per page. A one-page miss gets a batch, a 24-page
    // miss gets exactly 96 handles, and neither wipes the remaining pool.
    let g = geometry(64, &[BLOCK; 4], 0);
    for (pages, returned) in [(9, 64), (32, 96)] {
        let plan = Plan::new(&pool(), &g, &mut layout(&g), 8, u64::MAX).unwrap();
        let mut s = scheduler(1, 64, 0);
        let (old, backed) = plan.resize_target(&s, Resize::Startup).unwrap();
        s.resize_backing(backed, || plan.transfer(old, |_| Ok(())))
            .unwrap();
        assert_eq!((old, backed), (224, 8));
        let request = spec(pages * 64 - 1, 1);
        assert!(s.admit(request.clone()).is_err());
        assert_eq!(s.pending_backing(), pages as u32);
        let (count, limit) = plan.resize_target(&s, Resize::Demand).unwrap();
        s.resize_backing(limit, || plan.transfer(count, |_| Ok(())))
            .unwrap();
        assert_eq!(plan.metrics(), ((224 - returned) * BLOCK, 224, returned));
        let handle = s.admit(request).unwrap();
        s.cancel(handle).unwrap();
        assert!(plan.resize_target(&s, Resize::Demand).is_none());
    }
}

#[test]
fn lending_checks_once_after_two_seconds_of_continuous_idle() {
    use std::time::Duration;

    let now = Instant::now();
    let mut idle = IdleLoan::default();
    assert!(!idle.due(now));
    assert!(!idle.due(now + Duration::from_millis(1999)));
    // New work discards the interval, including an admin command or wake.
    idle = IdleLoan::default();
    assert!(!idle.due(now + Duration::from_secs(2)));
    assert!(idle.due(now + Duration::from_secs(4)));
    assert!(!idle.due(now + Duration::from_secs(40)));
}

#[test]
fn lending_resumes_after_demand_cancellation_and_restore() {
    use crate::scheduler::tests::long_context_scheduler;

    let g = geometry(32768, &[BLOCK / 16], 0);
    let plan = Plan::new(&pool(), &g, &mut layout(&g), 512, u64::MAX).unwrap();
    let mut s = long_context_scheduler(0);
    let resize = |s: &mut crate::scheduler::RequestScheduler, reason| {
        let (count, limit) = plan.resize_target(s, reason).unwrap();
        s.resize_backing(limit, || plan.transfer(count, |_| Ok(())))
            .unwrap();
    };
    resize(&mut s, Resize::Startup);
    assert_eq!(s.free_page_count(), 512);
    let request = spec(513 * 128 - 1, 1);
    assert!(s.admit(request.clone()).is_err());
    assert!(s.pending_backing() > 0);
    assert!(plan.resize_target(&s, Resize::Idle).is_none());
    resize(&mut s, Resize::Demand);
    assert_eq!(s.free_page_count(), 512 + 64 * 16);
    let handle = s.admit(request).unwrap();
    assert!(plan.resize_target(&s, Resize::Idle).is_none());
    s.cancel(handle).unwrap();
    resize(&mut s, Resize::Idle);
    assert_eq!(s.free_page_count(), 512);
    assert!(plan.resize_target(&s, Resize::Idle).is_none());
    resize(&mut s, Resize::Restore);
    assert_eq!(s.free_page_count(), 32768);
    resize(&mut s, Resize::Idle);
    assert_eq!(s.free_page_count(), 512);
    assert_eq!(plan.metrics(), (2016 * BLOCK, 4096, 2080));
}

#[test]
fn lending_rounds_each_plane_up_at_the_page_watermark() {
    let units = [18432, 4352, 18432, 4352, 18432, 4352, 36864, 8704];
    let g = geometry(32768, &units, 0);
    let plan = Plan::new(&pool(), &g, &mut layout(&g), 8192, u64::MAX).unwrap();
    for keep in [0, 1024, 8192, 8193, 16384, 24576, 32767, 32768] {
        let (count, limit) = plan.target(keep);
        let expected: u64 = units
            .iter()
            .map(|unit| {
                (g.page_capacity * unit).div_ceil(BLOCK)
                    - (u64::from(keep.max(plan.reserve)) * unit).div_ceil(BLOCK)
            })
            .sum();
        assert_eq!(count as u64, expected);
        assert!(limit >= keep.max(plan.reserve));
        eprintln!(
            "keep={keep} limit={limit} lent_bytes={}",
            count as u64 * BLOCK
        );
    }
}

#[test]
#[ignore = "requires an assigned CUDA_VISIBLE_DEVICES GPU with 2 MiB VMM granularity"]
fn cuda_lending_rebinds_physical_kv_handles_and_restores_all_aliases() {
    use crate::runtime_core::{Storage, driver::Driver};
    let driver = Driver::load().unwrap();
    let mut device = 0;
    let mut architecture = [0; 2];
    // SAFETY: This test owns the CUDA context and all reserved ranges until owner drops.
    unsafe {
        driver.check("cuInit", (driver.init)(0)).unwrap();
        driver
            .check("cuDeviceGet", (driver.device)(&mut device, 0))
            .unwrap();
        for (value, attribute) in architecture.iter_mut().zip([75, 76]) {
            driver
                .check(
                    "cuDeviceGetAttribute",
                    (driver.device_attribute)(value, attribute, device),
                )
                .unwrap();
        }
        let mut core = Core {
            architecture,
            resources: Default::default(),
            events: vec![],
            modules: vec![],
            functions: vec![],
            graphs: vec![],
            reservations: vec![],
            execution: None,
            context: Default::default(),
            allocations: vec![],
            strided_initializers: vec![],
            external_extents: vec![],
        };
        let mut owner = NativeResources::initialize(&core, 0).unwrap();
        let mut reserve = |bytes: usize| {
            let mut va = 0;
            driver
                .check(
                    "cuMemAddressReserve",
                    (driver.reserve)(&mut va, bytes, BLOCK as usize, 0, 0),
                )
                .unwrap();
            owner.reservations.push((va, bytes));
            va
        };
        let mut g = geometry(64, &[BLOCK / 4], 6);
        for plane in std::iter::once(&mut g.row).chain(&mut g.planes) {
            let units = if plane.name == "row" {
                g.row_capacity
            } else {
                g.page_capacity
            };
            let nbytes = ((units * plane.unit_bytes).div_ceil(BLOCK) * BLOCK) as usize;
            plane.address = reserve(nbytes);
            core.allocations.push(Allocation {
                name: plane.name.clone(),
                nbytes,
                address: Some(plane.address),
                sizing: None,
                ..pool()
            });
        }
        let mut pool = pool();
        pool.sizing.as_mut().unwrap().maximum = 18;
        let base = reserve(pool.extent());
        pool.address = Some(base);
        owner.allocations.insert(
            pool.name.clone(),
            Storage {
                base: 0,
                address: base,
                nbytes: 0,
                memory: Memory::Device,
                fixed: true,
                mappings: Vec::new(),
            },
        );
        let mut layout = layout(&g);
        let plan = Plan::new(&pool, &g, &mut layout, 4, u64::MAX).unwrap();
        owner.map_device_pool(&pool, pool.nbytes).unwrap();
        owner.allocate_shared_cache(&core, &g, &layout).unwrap();
        let empty = std::collections::HashSet::new();
        let mut rank = RankVmmState::from_rank(&owner, false, &empty, &empty, &empty, vec![], None);
        let original = rank.active_mappings.clone();
        let read = |va| {
            let mut bytes = vec![0u8; BLOCK as usize];
            driver
                .check(
                    "cuMemcpyDtoH_v2",
                    (driver.download)(bytes.as_mut_ptr().cast(), va, bytes.len()),
                )
                .unwrap();
            bytes
        };
        let retained = g.planes[0].address;
        driver
            .check(
                "cuMemsetD8_v2",
                (driver.zero)(retained, 0x5a, BLOCK as usize),
            )
            .unwrap();
        rank.sync_context().unwrap();
        let mut checked_alias = false;
        for (i, &(_, chunk)) in plan.blocks.iter().enumerate() {
            let mappings = rank.shared_cache.as_ref().unwrap().chunks[chunk]
                .mappings
                .clone();
            checked_alias |= mappings.len() > 1;
            rank.move_block(&plan, i, true).unwrap();
            let va = base + plan.bytes + i as u64 * BLOCK;
            driver
                .check("cuMemsetD8_v2", (driver.zero)(va, 0xa5, BLOCK as usize))
                .unwrap();
            rank.sync_context().unwrap();
            assert!(read(va).iter().all(|&b| b == 0xa5));
            rank.move_block(&plan, i, false).unwrap();
            rank.sync_context().unwrap();
            for (_, addr, _) in mappings {
                assert!(read(addr).iter().all(|&b| b == 0));
            }
            assert!(read(retained).iter().all(|&b| b == 0x5a));
        }
        assert!(checked_alias);
        for (name, mut before) in original {
            let after = rank.active_mappings.get_mut(&name).unwrap();
            after.sort_unstable();
            before.sort_unstable();
            assert_eq!(*after, before);
        }
    }
}
