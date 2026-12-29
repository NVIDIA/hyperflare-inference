/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Handoff leases protect newly committed DRAM records from arena eviction until
//! the first Decode consumer finishes reading them or the bounded TTL expires.

mod support;

use selene_manager::{
    Key,
    pool::key_to,
    proto::v2::{self, client_message as c},
};
use std::time::Duration;
use support::{
    Host, PutOptions, content_for, descriptor, key,
    pool::{Ident, PAGE_BYTES, Pool, Session},
    put::{self, Outcome},
};

async fn open(pool: &mut Pool, name: &str) -> Session {
    let mut session = pool.open(&Ident::new(name)).await;
    session.snapshot(vec![]).await;
    session
}

async fn claim_manager_record(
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
    let mut bytes = Vec::new();
    let mut pages_seen = 0u64;
    let mut saw_row = false;
    while pages_seen < granted.total_pages || (granted.row && !saw_row) {
        let ready = reader.window_ready(claim_id).await;
        let window = ready.window.unwrap();
        let data = reader.shm.as_ref().unwrap().read(&window);
        for (page, sum) in ready.page_xxh3.iter().enumerate() {
            let start = page * PAGE_BYTES as usize;
            assert_eq!(
                *sum,
                support::pool::xxh3(&data[start..start + PAGE_BYTES as usize])
            );
        }
        if ready.has_row {
            let row_start = window.page_count as usize * PAGE_BYTES as usize;
            assert_eq!(ready.row_xxh3, support::pool::xxh3(&data[row_start..]));
            saw_row = true;
        }
        bytes.extend_from_slice(&data);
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
    (granted, bytes)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn handoff_lease_protects_record_under_eviction_pressure_until_claimed() {
    // 1 MiB arena: each 32-page + row record uses a 256 KiB buddy block, so the
    // arena holds at most 4 records and the 80% lease cap allows 3 leased records.
    let mut host = Host::dram_only(1 << 20);
    host.run();
    let mut pool = Pool::connect(&host.config.socket).await;
    let mut writer = open(&mut pool, "prefill").await;
    let mut reader = open(&mut pool, "decode").await;

    // Verify raised default limits are advertised on Hello.
    assert_eq!(pool.hello.limits.as_ref().unwrap().max_open_puts, 16);
    assert_eq!(pool.hello.limits.as_ref().unwrap().max_claims_in_flight, 16);

    let leased_key = key(2048); // 32 pages + row -> 256 KiB buddy extent.
    let leased_payload = match put::put(
        &mut writer,
        &descriptor(),
        1,
        leased_key,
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
        Outcome::Refused(r) => panic!("leased put refused: {r:?}"),
        _ => panic!("unexpected leased put outcome"),
    };

    host.wait(|h| h.gauge("handoff_leases_active") == 1);
    assert!(host.gauge("handoff_leases_bytes") > 0);

    // Fill and churn the arena with 6 unleased 256 KiB records to force eviction.
    for i in 0..6u64 {
        let churn_key = Key {
            consumed_tokens: 2048,
            digest: (10_000u128 + u128::from(i)).to_le_bytes(),
        };
        match put::put(
            &mut writer,
            &descriptor(),
            2 + i,
            churn_key,
            None,
            PutOptions::default(),
            None,
            None,
        )
        .await
        {
            Outcome::Stored { .. } => {}
            Outcome::Refused(r) => panic!("churn put {i} refused: {r:?}"),
            _ => panic!("unexpected churn outcome"),
        }
    }

    // The leased record survived arena eviction pressure and serves exact bytes.
    assert_eq!(host.gauge("handoff_leases_active"), 1);
    let (_granted, got) = claim_manager_record(&mut reader, 1, leased_key, 0, false).await;
    assert_eq!(got, leased_payload);

    // Completing the claim clears the handoff lease immediately.
    host.wait(|h| h.gauge("handoff_leases_active") == 0);
    assert_eq!(host.gauge("handoff_leases_bytes"), 0);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn handoff_lease_expires_on_tick_even_without_max_age() {
    let mut host = Host::dram_only(2 << 20);
    assert!(host.config.max_age.is_zero());
    host.run();
    let mut pool = Pool::connect(&host.config.socket).await;
    let mut writer = open(&mut pool, "prefill").await;

    let k = key(1024);
    match put::put(
        &mut writer,
        &descriptor(),
        1,
        k,
        None,
        PutOptions {
            handoff_lease_ms: 80,
            ..Default::default()
        },
        None,
        None,
    )
    .await
    {
        Outcome::Stored { .. } => {}
        Outcome::Refused(r) => panic!("put refused: {r:?}"),
        _ => panic!("unexpected outcome"),
    }

    // Wait for the 80 ms handoff lease to expire on the manager's 10 ms tick.
    host.wait(|h| {
        h.gauge("handoff_leases_expired_total") >= 1 && h.gauge("handoff_leases_active") == 0
    });
    assert_eq!(host.gauge("handoff_leases_bytes"), 0);

    // Re-putting the same key with a lease returns PRESENT and re-attaches a lease.
    match put::put(
        &mut writer,
        &descriptor(),
        2,
        k,
        None,
        PutOptions {
            handoff_lease_ms: 5_000,
            ..Default::default()
        },
        None,
        None,
    )
    .await
    {
        Outcome::Refused(r) => assert_eq!(r.reason, v2::Reason::Present as i32),
        _ => panic!("expected PRESENT on duplicate handoff put"),
    }
    host.wait(|h| h.gauge("handoff_leases_active") == 1);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn handoff_lease_cap_refuses_overflow_with_budget_while_preserving_best_effort_headroom() {
    // 1 MiB arena -> 80% lease cap is 819 KiB (three 256 KiB buddy blocks = 768 KiB).
    // The 4th leased put would reach 1024 KiB > 819 KiB and must fail cleanly with Budget
    // instead of silently dropping protection, while an unleased best-effort cache put
    // still fits in the remaining 20% headroom.
    let mut host = Host::dram_only(1 << 20);
    host.run();
    let mut pool = Pool::connect(&host.config.socket).await;
    let mut writer = open(&mut pool, "prefill").await;

    for i in 0..3u64 {
        let k = Key {
            consumed_tokens: 2048, // 256 KiB buddy block.
            digest: (20_000u128 + u128::from(i)).to_le_bytes(),
        };
        match put::put(
            &mut writer,
            &descriptor(),
            1 + i,
            k,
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
            Outcome::Stored { .. } => {}
            Outcome::Refused(r) => panic!("put {i} refused: {r:?}"),
            _ => panic!("unexpected outcome"),
        }
    }

    host.wait(|h| h.gauge("handoff_leases_active") == 3);
    assert!(host.gauge("handoff_leases_bytes") <= ((1 << 20) * 8) / 10);

    // 4th leased put hits the 80% lease cap cleanly with Budget.
    let overflow_key = Key {
        consumed_tokens: 2048,
        digest: 20_003u128.to_le_bytes(),
    };
    match put::put(
        &mut writer,
        &descriptor(),
        10,
        overflow_key,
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
        Outcome::Refused(r) => assert_eq!(r.reason, v2::Reason::Budget as i32),
        other => panic!("expected Budget refusal when lease cap reached, got {other:?}"),
    }

    // Unleased best-effort cache put still succeeds in the reserved 20% headroom.
    let best_effort_key = Key {
        consumed_tokens: 2048,
        digest: 20_004u128.to_le_bytes(),
    };
    match put::put(
        &mut writer,
        &descriptor(),
        11,
        best_effort_key,
        None,
        PutOptions::default(),
        None,
        None,
    )
    .await
    {
        Outcome::Stored { .. } => {}
        other => panic!("expected best-effort cache put to succeed, got {other:?}"),
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn handoff_lease_reference_counts_concurrent_consumers() {
    let mut host = Host::dram_only(1 << 20);
    host.run();
    let mut pool = Pool::connect(&host.config.socket).await;
    let mut writer = open(&mut pool, "prefill").await;
    let mut reader = open(&mut pool, "decode").await;

    let shared_key = Key {
        consumed_tokens: 2048, // 256 KiB buddy block.
        digest: 30_000u128.to_le_bytes(),
    };
    let payload = match put::put(
        &mut writer,
        &descriptor(),
        1,
        shared_key,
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
        other => panic!("expected Stored, got {other:?}"),
    };

    // Second concurrent consumer hits Present and increments the handoff lease refcount to 2.
    match put::put(
        &mut writer,
        &descriptor(),
        2,
        shared_key,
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
        Outcome::Refused(r) => assert_eq!(r.reason, v2::Reason::Present as i32),
        other => panic!("expected Present, got {other:?}"),
    }
    host.wait(|h| h.gauge("handoff_leases_active") == 1);

    // First consumer finishes claiming: lease stays active (refcount 2 -> 1).
    let (_g1, got1) = claim_manager_record(&mut reader, 1, shared_key, 0, false).await;
    assert_eq!(got1, payload);

    // Churn arena heavily with unleased puts: shared_key must remain protected for consumer #2.
    for i in 0..6u64 {
        let churn = Key {
            consumed_tokens: 2048,
            digest: (31_000u128 + u128::from(i)).to_le_bytes(),
        };
        match put::put(
            &mut writer,
            &descriptor(),
            10 + i,
            churn,
            None,
            PutOptions::default(),
            None,
            None,
        )
        .await
        {
            Outcome::Stored { .. } => {}
            other => panic!("churn put {i} failed: {other:?}"),
        }
    }
    assert_eq!(host.gauge("handoff_leases_active"), 1);

    // Second consumer claims successfully and releases the final refcount (1 -> 0).
    let (_g2, got2) = claim_manager_record(&mut reader, 2, shared_key, 0, false).await;
    assert_eq!(got2, payload);
    host.wait(|h| h.gauge("handoff_leases_active") == 0);
    assert_eq!(host.gauge("handoff_leases_bytes"), 0);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn packed_put_with_handoff_lease_is_rejected_as_invalid() {
    let mut host = Host::dram_only(2 << 20);
    host.run();
    let mut pool = Pool::connect(&host.config.socket).await;
    let mut writer = open(&mut pool, "prefill").await;

    let k = key(64);
    let (_header, _bytes, _) = content_for(&descriptor(), k, None, 0);
    writer
        .send(c::M::PutBegin(v2::PutBegin {
            put_id: 1,
            key: Some(key_to(k)),
            chain_pages: 1,
            row: true,
            has_published_parent: false,
            published_parent: None,
            bucket: support::BUCKET.to_vec(),
            published_tail_pages: 1,
            mode: v2::CopyMode::SharedWindows as i32,
            packed: Some(v2::PackedOffer {
                first_page: 0,
                units: Vec::new(),
            }),
            handoff_lease_ms: 5_000,
            ephemeral: false,
            ..Default::default()
        }))
        .await;
    let refused = writer
        .take_within(Duration::from_secs(5), &mut |m| match m {
            v2::server_message::M::PutRefused(r) if r.put_id == 1 => Some(r.clone()),
            _ => None,
        })
        .await
        .expect("PutRefused");
    assert_eq!(refused.reason, v2::Reason::Invalid as i32);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn claiming_child_chain_preserves_ancestor_handoff_lease() {
    let mut host = Host::dram_only(4 << 20);
    host.run();
    let mut pool = Pool::connect(&host.config.socket).await;
    let mut writer = open(&mut pool, "prefill").await;
    let mut reader = open(&mut pool, "decode").await;

    let ancestor = key(1024); // 16 pages
    let child = key(2048); // 32 pages

    // Put leased Anchor ancestor (so pruning does not strip its row when child attaches).
    let ancestor_payload = match put::put(
        &mut writer,
        &descriptor(),
        1,
        ancestor,
        None,
        PutOptions {
            role: flare_selene::CaptureRole::Anchor,
            handoff_lease_ms: 15_000,
            ..Default::default()
        },
        None,
        None,
    )
    .await
    {
        Outcome::Stored { payload, .. } => payload,
        other => panic!("ancestor leased put failed: {other:?}"),
    };
    // Put leased child extending ancestor.
    match put::put(
        &mut writer,
        &descriptor(),
        2,
        child,
        Some(ancestor),
        PutOptions {
            handoff_lease_ms: 15_000,
            ..Default::default()
        },
        None,
        None,
    )
    .await
    {
        Outcome::Stored { .. } => {}
        other => panic!("child leased put failed: {other:?}"),
    }
    assert_eq!(host.gauge("handoff_leases_active"), 2);

    // Claiming child from begin_tokens = 0 reads [ancestor, child] but must release
    // ONLY child's lease, leaving ancestor's handoff lease active.
    let (_g_child, _got_child) = claim_manager_record(&mut reader, 1, child, 0, false).await;
    host.wait(|h| h.gauge("handoff_leases_active") == 1);

    // Now claim ancestor directly and verify its lease releases cleanly to 0.
    let (_g_anc, got_anc) = claim_manager_record(&mut reader, 2, ancestor, 0, false).await;
    assert_eq!(got_anc, ancestor_payload);
    host.wait(|h| h.gauge("handoff_leases_active") == 0);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn aborted_claim_immediately_releases_non_ephemeral_handoff_lease() {
    let mut host = Host::dram_only(2 << 20);
    host.run();
    let mut pool = Pool::connect(&host.config.socket).await;
    let mut writer = open(&mut pool, "prefill").await;
    let mut reader = open(&mut pool, "decode").await;

    let k = key(2048); // 32 pages + row -> 256 KiB buddy block.
    match put::put(
        &mut writer,
        &descriptor(),
        1,
        k,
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
        Outcome::Stored { .. } => {}
        other => panic!("leased put failed: {other:?}"),
    }
    host.wait(|h| h.gauge("handoff_leases_active") == 1 && h.gauge("handoff_leases_bytes") > 0);

    reader
        .claim(v2::Claim {
            claim_id: 1,
            source: Some(v2::SourceRef {
                instance_id: Vec::new(),
                session_incarnation: 0,
            }),
            tier: v2::Tier::Dram as i32,
            key: Some(key_to(k)),
            begin_tokens: 0,
            want_row: true,
            mode: v2::CopyMode::SharedWindows as i32,
            deadline_ms: 0,
            consume_ephemeral: false,
        })
        .await;
    let _granted = reader.claim_granted(1).await;
    reader
        .copy_result(1, v2::CopyOutcome::CopyAbandoned)
        .await;
    let terminal = reader.claim_terminal(1).await;
    assert_eq!(terminal.state, v2::ClaimState::Failed as i32);
    reader.fence(1, v2::FenceOutcome::Drained).await;

    // Aborting a granted handoff claim must immediately release the handoff lease
    // while keeping the non-ephemeral record cached as an ordinary unleased entry.
    host.wait(|h| h.gauge("handoff_leases_active") == 0 && h.gauge("handoff_leases_bytes") == 0);
    assert!(host.gauge("memory_allocated_bytes") > 0);
}
