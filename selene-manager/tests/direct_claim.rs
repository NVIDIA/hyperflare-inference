/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Direct manager Claims (`SourceId::Manager`) without a prior `Lookup` across
//! full chains, partial delta restores, 0-page row-only records, and shared
//! records claimed with `consume_ephemeral = true`.

mod support;

use selene_manager::{
    Key,
    pool::key_to,
    proto::v2,
};
use support::{
    Host, PutOptions, descriptor, key,
    pool::{self, Ident, PAGE_BYTES, Pool, Session},
    put::{self, Outcome},
};

async fn open(pool: &mut Pool, name: &str) -> Session {
    let mut session = pool.open(&Ident::new(name)).await;
    session.snapshot(vec![]).await;
    session
}

async fn direct_claim(
    reader: &mut Session,
    claim_id: u64,
    endpoint: Key,
    begin_tokens: u64,
    consume_ephemeral: bool,
) -> (v2::ClaimGranted, Vec<u8>) {
    reader
        .claim(v2::Claim {
            claim_id,
            source: Some(v2::SourceRef {
                instance_id: Vec::new(),
                session_incarnation: 0,
            }),
            tier: v2::Tier::Dram as i32,
            key: Some(key_to(endpoint)),
            begin_tokens,
            want_row: true,
            mode: v2::CopyMode::SharedWindows as i32,
            deadline_ms: 0,
            consume_ephemeral,
        })
        .await;
    let granted = reader.claim_granted(claim_id).await;
    let mut got = Vec::new();
    let mut pages_seen = 0u64;
    let mut saw_row = false;
    while pages_seen < granted.total_pages || (granted.row && !saw_row) {
        let ready = reader.window_ready(claim_id).await;
        let window = ready.window.unwrap();
        let data = reader.shm.as_ref().unwrap().read(&window);
        for (page, sum) in ready.page_xxh3.iter().enumerate() {
            let start = page * PAGE_BYTES as usize;
            assert_eq!(*sum, pool::xxh3(&data[start..start + PAGE_BYTES as usize]));
        }
        if ready.has_row {
            let row_start = window.page_count as usize * PAGE_BYTES as usize;
            assert_eq!(ready.row_xxh3, pool::xxh3(&data[row_start..]));
            saw_row = true;
        }
        got.extend_from_slice(&data);
        pages_seen += u64::from(window.page_count);
        reader.released(claim_id, window.index).await;
    }
    reader.barrier().await;
    reader.copy_result(claim_id, v2::CopyOutcome::CopyOk).await;
    let terminal = reader.claim_terminal(claim_id).await;
    assert_eq!(
        terminal.state,
        v2::ClaimState::Copied as i32,
        "{terminal:?}"
    );
    reader.fence(claim_id, v2::FenceOutcome::Drained).await;
    (granted, got)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn direct_manager_claim_handles_full_delta_and_zero_page_row_only_records() {
    let mut host = Host::dram_only(4 << 20);
    host.run();
    let mut pool = Pool::connect(&host.config.socket).await;
    let mut writer = open(&mut pool, "prefill").await;
    let mut reader = open(&mut pool, "decode").await;

    // 1. Short prompt (< page_tokens = 64): 0-page row-only record.
    let short_key = key(12);
    let short_payload = match put::put(
        &mut writer,
        &descriptor(),
        1,
        short_key,
        None,
        PutOptions {
            handoff_lease_ms: 15_000,
            ..Default::default()
        },
        None,
        None,
    )
    .await
    {
        Outcome::Stored { payload, .. } => payload,
        other => panic!("short put failed: {other:?}"),
    };
    assert_eq!(short_payload.len(), 4096);

    // Direct Claim without any prior Lookup succeeds with 0 pages + row.
    let (granted, got) = direct_claim(&mut reader, 1, short_key, 0, false).await;
    assert_eq!(granted.total_pages, 0);
    assert!(granted.row);
    assert_eq!(granted.records.len(), 1);
    assert_eq!(granted.records[0].pages, 0);
    assert!(granted.records[0].row);
    assert_eq!(got, short_payload);

    // 2. Multi-turn chain: turn 1 (128 tokens = 2 pages) -> turn 2 (256 tokens = 4 pages).
    let turn1 = key(128);
    let turn2 = key(256);
    let turn1_payload = match put::put(
        &mut writer,
        &descriptor(),
        2,
        turn1,
        None,
        PutOptions {
            handoff_lease_ms: 15_000,
            ..Default::default()
        },
        None,
        None,
    )
    .await
    {
        Outcome::Stored { payload, .. } => payload,
        other => panic!("turn1 put failed: {other:?}"),
    };
    let turn2_payload = match put::put(
        &mut writer,
        &descriptor(),
        3,
        turn2,
        Some(turn1),
        PutOptions {
            handoff_lease_ms: 15_000,
            ..Default::default()
        },
        None,
        None,
    )
    .await
    {
        Outcome::Stored { payload, .. } => payload,
        other => panic!("turn2 put failed: {other:?}"),
    };

    // Full-chain direct Claim from begin_tokens = 0 restores all 4 pages + turn2 row.
    let (granted_full, got_full) = direct_claim(&mut reader, 2, turn2, 0, false).await;
    assert_eq!(granted_full.total_pages, 4);
    assert!(granted_full.row);
    assert_eq!(granted_full.records.len(), 2);
    let mut expected_full = turn1_payload[..2 * PAGE_BYTES as usize].to_vec();
    expected_full.extend_from_slice(&turn2_payload);
    assert_eq!(got_full, expected_full);

    // Partial delta direct Claim from begin_tokens = 128 transfers only turn 2's 2 pages + row.
    let (granted_delta, got_delta) = direct_claim(&mut reader, 3, turn2, 128, false).await;
    assert_eq!(granted_delta.total_pages, 2);
    assert!(granted_delta.row);
    assert_eq!(granted_delta.records.len(), 1);
    assert_eq!(got_delta, turn2_payload);

    // Mid-record delta from begin_tokens = 192 (3 pages) skips 1 page of turn2.
    let (granted_mid, got_mid) = direct_claim(&mut reader, 4, turn2, 192, false).await;
    assert_eq!(granted_mid.total_pages, 1);
    assert!(granted_mid.row);
    assert_eq!(granted_mid.records[0].first_page, 1);
    assert_eq!(got_mid, turn2_payload[PAGE_BYTES as usize..]);

    // Claiming a non-ephemeral shared record with consume_ephemeral = true succeeds
    // AND preserves the shared record for subsequent claims.
    let (granted_shared, got_shared) = direct_claim(&mut reader, 5, turn2, 128, true).await;
    assert_eq!(granted_shared.total_pages, 2);
    assert_eq!(got_shared, turn2_payload);

    let (granted_again, got_again) = direct_claim(&mut reader, 6, turn2, 128, false).await;
    assert_eq!(granted_again.total_pages, 2);
    assert_eq!(got_again, turn2_payload);
}

#[test]
fn pooled_store_handoff_and_direct_manager_hit_roundtrip_end_to_end() {
    use flare_selene::{
        CheckpointId, HandoffPutOptions, History, HostStore, InboundTicket, Layout, PageId,
        PublishedCheckpoint, StateSlotId, StoreEvent, StoreOutcome,
        geometry::fingerprint,
        memory::MemoryStore,
        pool::{PoolAddress, PoolConfig, PoolStatus, PooledStore},
        shared::{Geometry, RankPlanes, Scope},
        slab::SlabPool,
        testing::{IdentityRegistrar, SimulatedGpu, TestHistory, geometry},
    };
    use std::sync::Arc;
    use std::time::{Duration, Instant};

    let host = Host::start();
    let geo = vec![geometry(64, &[("k", 4096)], 4096)];
    let layout = Layout::new(&geo).unwrap();
    let scope = Scope {
        model_identity: [7; 32],
        layout_fingerprint: fingerprint(&geo),
        geometry: Geometry {
            page_tokens: 64,
            ranks: vec![RankPlanes {
                plane_bytes: vec![4096],
                row_bytes: 4096,
            }],
            page_record_bytes: layout.page_record_bytes,
            row_record_bytes: layout.row_record_bytes,
        },
    };

    let connect = |gpu_byte: u8| {
        let (copier, gpu) = SimulatedGpu::shared(&geo).unwrap();
        let (local_transfers, _) = SimulatedGpu::shared_mapped(&geo).unwrap();
        let intake = flare_selene::offload::intake_slots(&layout, 1);
        let slab = SlabPool::new(layout.page_record_bytes, intake + 2, intake).unwrap();
        let local = MemoryStore::new([7; 32], slab, local_transfers).unwrap();
        let config = PoolConfig {
            address: PoolAddress::Unix(host.config.socket.clone()),
            ca: None,
            cert: None,
            key: None,
            token_file: None,
            scope: scope.clone(),
            gpu_uuids: vec![[gpu_byte; 16]],
            export_slots: 2,
            claim_slots: 16,
            registration_context: 0,
            approve: None,
        };
        let store =
            PooledStore::connect(local, config, copier, Arc::new(IdentityRegistrar)).unwrap();
        support::wait(|| store.pool().status() == PoolStatus::Ready);
        (store, gpu)
    };

    let (mut prefill, prefill_gpu) = connect(1);
    let (mut decode, decode_gpu) = connect(2);

    assert!(prefill.pool_ready());
    assert!(decode.pool_ready());
    assert_eq!(prefill.pool_scope_id(), decode.pool_scope_id());
    assert!(prefill.pool_scope_id().is_some());

    let mut history = TestHistory::new([7; 32]);
    history
        .append(&(1..=200u32).collect::<Vec<_>>(), &[])
        .unwrap();
    let history = Arc::new(history);

    // 1. Ephemeral handoff of a 2-page + row checkpoint (128 tokens).
    let k128 = history.key_at(128).unwrap();
    let p0 = vec![0x11u8; layout.page_record_bytes as usize];
    let p1 = vec![0x22u8; layout.page_record_bytes as usize];
    let r5 = vec![0x33u8; layout.row_record_bytes as usize];
    prefill_gpu.pages.lock().unwrap().insert(0, p0.clone());
    prefill_gpu.pages.lock().unwrap().insert(1, p1.clone());
    prefill_gpu.rows.lock().unwrap().insert(5, r5.clone());
    let cp128 = PublishedCheckpoint {
        capture_role: flare_selene::CaptureRole::Anchor,
        id: CheckpointId::new(1),
        key: k128,
        ancestors: Vec::new(),
        bucket: history.bucket_at(128).unwrap(),
        chain_pages: vec![PageId(0), PageId(1)],
        tail_pages: 2,
        slot: StateSlotId(5),
        prefill_saved_ns: 0,
    };
    assert_eq!(
        prefill
            .store_handoff(
                &cp128,
                HandoffPutOptions {
                    lease_ms: 15_000,
                    ephemeral: true,
                },
            )
            .unwrap(),
        StoreOutcome::Queued
    );
    let deadline = Instant::now() + Duration::from_secs(10);
    let mut stored = false;
    while !stored && Instant::now() < deadline {
        let mut events = Vec::new();
        prefill.poll(&mut events).unwrap();
        for ev in events {
            if let StoreEvent::HandoffStored { key, result, .. } = ev
                && key == k128
            {
                assert!(result.is_ok(), "store_handoff failed: {result:?}");
                stored = true;
            }
        }
        std::thread::sleep(Duration::from_millis(5));
    }
    assert!(stored, "prefill store_handoff did not emit HandoffStored");

    // Decode performs direct_manager_hit (bypassing Lookup) with consume_ephemeral = true.
    let hit = decode
        .direct_manager_hit(history.clone(), k128, 0, true)
        .expect("direct_manager_hit");
    assert_eq!(hit.pages, 2);
    decode
        .fetch(
            hit,
            InboundTicket {
                key: k128,
                pages: vec![PageId(10), PageId(11)],
                slot: StateSlotId(6),
            },
        )
        .unwrap();
    let mut fetched = false;
    while !fetched && Instant::now() < deadline {
        let mut events = Vec::new();
        decode.poll(&mut events).unwrap();
        for ev in events {
            if let StoreEvent::Fetched { key, result } = ev
                && key == k128
            {
                assert!(result.is_ok(), "direct fetch failed: {result:?}");
                fetched = true;
            }
        }
        std::thread::sleep(Duration::from_millis(5));
    }
    assert!(fetched, "decode direct fetch did not emit Fetched");
    assert_eq!(decode_gpu.pages.lock().unwrap().get(&10), Some(&p0));
    assert_eq!(decode_gpu.pages.lock().unwrap().get(&11), Some(&p1));
    assert_eq!(decode_gpu.rows.lock().unwrap().get(&6), Some(&r5));

    // 2. 0-page row-only short prompt (< 64 tokens -> 12 tokens) via direct handoff.
    let k12 = history.key_at(12).unwrap();
    let r7 = vec![0x44u8; layout.row_record_bytes as usize];
    prefill_gpu.rows.lock().unwrap().insert(7, r7.clone());
    let cp12 = PublishedCheckpoint {
        capture_role: flare_selene::CaptureRole::Anchor,
        id: CheckpointId::new(2),
        key: k12,
        ancestors: Vec::new(),
        bucket: history.bucket_at(12).unwrap(),
        chain_pages: Vec::new(),
        tail_pages: 0,
        slot: StateSlotId(7),
        prefill_saved_ns: 0,
    };
    assert_eq!(
        prefill
            .store_handoff(
                &cp12,
                HandoffPutOptions {
                    lease_ms: 15_000,
                    ephemeral: false,
                },
            )
            .unwrap(),
        StoreOutcome::Queued
    );
    let mut stored_short = false;
    while !stored_short && Instant::now() < deadline {
        let mut events = Vec::new();
        prefill.poll(&mut events).unwrap();
        for ev in events {
            if let StoreEvent::HandoffStored { key, result, .. } = ev
                && key == k12
            {
                assert!(result.is_ok(), "short store_handoff failed: {result:?}");
                stored_short = true;
            }
        }
        std::thread::sleep(Duration::from_millis(5));
    }
    assert!(stored_short);

    let short_hit = decode
        .direct_manager_hit(history.clone(), k12, 0, false)
        .expect("short direct_manager_hit");
    assert_eq!(short_hit.pages, 0);
    decode
        .fetch(
            short_hit,
            InboundTicket {
                key: k12,
                pages: Vec::new(),
                slot: StateSlotId(8),
            },
        )
        .unwrap();
    let mut fetched_short = false;
    while !fetched_short && Instant::now() < deadline {
        let mut events = Vec::new();
        decode.poll(&mut events).unwrap();
        for ev in events {
            if let StoreEvent::Fetched { key, result } = ev
                && key == k12
            {
                assert!(result.is_ok(), "short direct fetch failed: {result:?}");
                fetched_short = true;
            }
        }
        std::thread::sleep(Duration::from_millis(5));
    }
    assert!(fetched_short);
    assert_eq!(decode_gpu.rows.lock().unwrap().get(&8), Some(&r7));

    prefill.close().unwrap();
    decode.close().unwrap();
}
