/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Ephemeral handoff records stay DRAM-only, are hidden from general Lookups,
//! require `consume_ephemeral = true` on direct manager Claims, and are deleted
//! immediately on consumption or TTL expiry.

mod support;

use selene_manager::{
    Key,
    pool::key_to,
    proto::v2::{self, client_message as c},
};
use std::time::Duration;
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

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn ephemeral_record_is_dram_only_hidden_from_lookup_and_consumed_once() {
    // Enable NVMe storage to verify ephemeral records are never written to disk.
    let mut host = Host::with_storage(2 << 20, 8 << 20);
    host.run();
    let mut pool = Pool::connect(&host.config.socket).await;
    let mut writer = open(&mut pool, "prefill").await;
    let mut reader = open(&mut pool, "decode").await;

    let k = key(1024);
    let expected = match put::put(
        &mut writer,
        &descriptor(),
        1,
        k,
        None,
        PutOptions {
            handoff_lease_ms: 15_000,
            ephemeral: true,
            ..Default::default()
        },
        None,
        None,
    )
    .await
    {
        Outcome::Stored { payload, .. } => payload,
        Outcome::Refused(r) => panic!("ephemeral put refused: {r:?}"),
        _ => panic!("unexpected outcome"),
    };

    host.wait(|h| h.gauge("ephemeral_records") == 1);

    // General Lookup must never expose ephemeral records.
    let reply = reader
        .lookup_request(v2::LookupRequest {
            lookup_id: 1,
            boundaries: vec![v2::PrefixKey {
                consumed_tokens: 0,
                digest: support::BUCKET.to_vec(),
            }],
            before_tokens: 2048,
            resident_tokens: 0,
        })
        .await;
    assert_eq!(reply.status, v2::LookupStatus::LookupOk as i32);
    assert!(
        reply.candidates.is_empty(),
        "ephemeral record leaked into LookupReply: {:?}",
        reply.candidates
    );

    // Non-ephemeral Claim on an ephemeral record is refused with UNKNOWN_SOURCE.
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
    let refused = reader.claim_terminal(1).await;
    assert_eq!(refused.state, v2::ClaimState::Failed as i32);
    assert_eq!(refused.reason, v2::ClaimReason::UnknownSource as i32);

    // Direct Claim with consume_ephemeral = true succeeds and returns exact bytes.
    reader
        .claim(v2::Claim {
            claim_id: 2,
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
            consume_ephemeral: true,
        })
        .await;
    let granted = reader.claim_granted(2).await;
    assert_eq!(granted.total_pages, 16);
    assert!(granted.row);

    let mut got = Vec::new();
    let mut pages_seen = 0u64;
    let mut saw_row = false;
    while pages_seen < granted.total_pages || !saw_row {
        let ready = reader.window_ready(2).await;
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
        reader.released(2, window.index).await;
    }
    assert_eq!(got, expected);
    reader.barrier().await;
    reader.copy_result(2, v2::CopyOutcome::CopyOk).await;
    let terminal = reader.claim_terminal(2).await;
    assert_eq!(terminal.state, v2::ClaimState::Copied as i32);
    reader.fence(2, v2::FenceOutcome::Drained).await;

    // Consumption removes the ephemeral record and frees all arena bytes without NVMe writes.
    host.wait(|h| {
        h.gauge("ephemeral_consumed_total") == 1
            && h.gauge("ephemeral_records") == 0
            && h.gauge("memory_allocated_bytes") == 0
    });
    assert_eq!(host.gauge("nvme_bytes_total"), 0);

    // A second Claim for the consumed ephemeral record fails with UNKNOWN_SOURCE.
    reader
        .claim(v2::Claim {
            claim_id: 3,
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
            consume_ephemeral: true,
        })
        .await;
    let second = reader.claim_terminal(3).await;
    assert_eq!(second.state, v2::ClaimState::Failed as i32);
    assert_eq!(second.reason, v2::ClaimReason::UnknownSource as i32);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn unclaimed_ephemeral_record_expires_and_frees_arena() {
    let mut host = Host::dram_only(2 << 20);
    host.run();
    let mut pool = Pool::connect(&host.config.socket).await;
    let mut writer = open(&mut pool, "prefill").await;
    let mut reader = open(&mut pool, "decode").await;

    let k = key(1024);
    match put::put(
        &mut writer,
        &descriptor(),
        1,
        k,
        None,
        PutOptions {
            handoff_lease_ms: 80,
            ephemeral: true,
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

    host.wait(|h| {
        h.gauge("ephemeral_expired_total") == 1
            && h.gauge("ephemeral_records") == 0
            && h.gauge("memory_allocated_bytes") == 0
    });

    // Claiming after expiry fails with UNKNOWN_SOURCE.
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
            consume_ephemeral: true,
        })
        .await;
    let terminal = reader.claim_terminal(1).await;
    assert_eq!(terminal.state, v2::ClaimState::Failed as i32);
    assert_eq!(terminal.reason, v2::ClaimReason::UnknownSource as i32);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn consume_ephemeral_on_non_manager_source_and_invalid_ephemeral_puts_are_rejected() {
    let mut host = Host::dram_only(2 << 20);
    host.run();
    let mut pool = Pool::connect(&host.config.socket).await;
    let source_ident = Ident::new("source");
    let mut source = pool.open(&source_ident).await;
    source.snapshot(vec![]).await;
    let mut reader = open(&mut pool, "reader").await;

    // Non-manager Claim with consume_ephemeral = true fails with INVALID_CLAIM.
    source
        .notices(vec![pool::saved(pool::entry(1024, None, v2::Tier::Dram))])
        .await;
    reader
        .claim(v2::Claim {
            claim_id: 1,
            source: Some(v2::SourceRef {
                instance_id: source_ident.instance_id.to_vec(),
                session_incarnation: source.sid,
            }),
            tier: v2::Tier::Dram as i32,
            key: Some(pool::pkey(1024)),
            begin_tokens: 0,
            want_row: true,
            mode: v2::CopyMode::SharedWindows as i32,
            deadline_ms: 0,
            consume_ephemeral: true,
        })
        .await;
    let terminal = reader.claim_terminal(1).await;
    assert_eq!(terminal.state, v2::ClaimState::Failed as i32);
    assert_eq!(terminal.reason, v2::ClaimReason::InvalidClaim as i32);

    // Ephemeral put without a row is refused INVALID.
    source
        .send(c::M::PutBegin(v2::PutBegin {
            put_id: 1,
            key: Some(key_to(key(64))),
            chain_pages: 1,
            row: false,
            bucket: support::BUCKET.to_vec(),
            published_tail_pages: 1,
            mode: v2::CopyMode::SharedWindows as i32,
            handoff_lease_ms: 5_000,
            ephemeral: true,
            ..Default::default()
        }))
        .await;
    let refused = source
        .take_within(Duration::from_secs(5), &mut |m| match m {
            v2::server_message::M::PutRefused(r) if r.put_id == 1 => Some(r.clone()),
            _ => None,
        })
        .await
        .expect("PutRefused");
    assert_eq!(refused.reason, v2::Reason::Invalid as i32);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn ephemeral_child_never_becomes_parent_and_preserves_shared_trunk_row() {
    let mut host = Host::dram_only(4 << 20);
    host.run();
    let mut pool = Pool::connect(&host.config.socket).await;
    let mut writer = open(&mut pool, "prefill").await;
    let mut reader = open(&mut pool, "decode").await;

    let trunk = key(1024);
    let fork = key(2048);
    let grandchild = Key {
        consumed_tokens: 3072,
        digest: (99_999u128).to_le_bytes(),
    };

    // Store shared non-ephemeral trunk as an Endpoint.
    match put::put(
        &mut writer,
        &descriptor(),
        1,
        trunk,
        None,
        PutOptions {
            role: flare_selene::CaptureRole::Endpoint,
            ..Default::default()
        },
        None,
        None,
    )
    .await
    {
        Outcome::Stored { .. } => {}
        other => panic!("trunk put failed: {other:?}"),
    }

    // Store ephemeral child under the shared trunk.
    match put::put(
        &mut writer,
        &descriptor(),
        2,
        fork,
        Some(trunk),
        PutOptions {
            role: flare_selene::CaptureRole::Endpoint,
            handoff_lease_ms: 15_000,
            ephemeral: true,
            ..Default::default()
        },
        None,
        None,
    )
    .await
    {
        Outcome::Stored { .. } => {}
        other => panic!("ephemeral fork put failed: {other:?}"),
    }

    // A non-ephemeral put listing the ephemeral fork as its published parent must
    // skip the ephemeral node and link to the root (or shared ancestor) instead.
    writer
        .send(c::M::PutBegin(v2::PutBegin {
            put_id: 3,
            key: Some(key_to(grandchild)),
            chain_pages: 48,
            row: true,
            has_published_parent: true,
            published_parent: Some(key_to(fork)),
            ancestor_keys: vec![key_to(fork), key_to(trunk)],
            bucket: support::BUCKET.to_vec(),
            published_tail_pages: 16,
            mode: v2::CopyMode::SharedWindows as i32,
            ..Default::default()
        }))
        .await;
    let accept = writer
        .take_within(Duration::from_secs(5), &mut |m| match m {
            v2::server_message::M::PutAccept(a) if a.put_id == 3 => Some(a.clone()),
            _ => None,
        })
        .await
        .expect("PutAccept");
    assert!(accept.has_parent);
    assert_eq!(accept.parent, Some(key_to(trunk)));
    writer
        .send(c::M::PutCancel(v2::PutCancel { put_id: 3 }))
        .await;
    put::fence(&writer, 3).await;

    // The shared trunk still retains its own endpoint row even after an ephemeral
    // child attached to it.
    reader
        .claim(v2::Claim {
            claim_id: 1,
            source: Some(v2::SourceRef {
                instance_id: Vec::new(),
                session_incarnation: 0,
            }),
            tier: v2::Tier::Dram as i32,
            key: Some(key_to(trunk)),
            begin_tokens: 0,
            want_row: true,
            mode: v2::CopyMode::SharedWindows as i32,
            deadline_ms: 0,
            consume_ephemeral: false,
        })
        .await;
    let granted = reader.claim_granted(1).await;
    assert!(granted.row);
    assert_eq!(granted.total_pages, 16);
}

async fn claim_manager_record(
    reader: &mut Session,
    claim_id: u64,
    endpoint: Key,
    consume_ephemeral: bool,
) -> Vec<u8> {
    reader
        .claim(v2::Claim {
            claim_id,
            source: Some(v2::SourceRef {
                instance_id: Vec::new(),
                session_incarnation: 0,
            }),
            tier: v2::Tier::Dram as i32,
            key: Some(key_to(endpoint)),
            begin_tokens: 0,
            want_row: true,
            mode: v2::CopyMode::SharedWindows as i32,
            deadline_ms: 0,
            consume_ephemeral,
        })
        .await;
    let granted = reader.claim_granted(claim_id).await;
    let mut got = Vec::new();
    let mut pages_seen = 0u64;
    let mut saw_row = !granted.row;
    while pages_seen < granted.total_pages || !saw_row {
        let ready = reader.window_ready(claim_id).await;
        let window = ready.window.unwrap();
        let data = reader.shm.as_ref().unwrap().read(&window);
        if ready.has_row {
            saw_row = true;
        }
        got.extend_from_slice(&data);
        pages_seen += u64::from(window.page_count);
        reader.released(claim_id, window.index).await;
    }
    reader.barrier().await;
    reader.copy_result(claim_id, v2::CopyOutcome::CopyOk).await;
    let terminal = reader.claim_terminal(claim_id).await;
    assert_eq!(terminal.state, v2::ClaimState::Copied as i32);
    reader.fence(claim_id, v2::FenceOutcome::Drained).await;
    got
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn ephemeral_put_cannot_replace_live_non_ephemeral_interior_node() {
    let mut host = Host::dram_only(4 << 20);
    host.run();
    let mut pool = Pool::connect(&host.config.socket).await;
    let mut writer = open(&mut pool, "prefill").await;
    let mut reader = open(&mut pool, "decode").await;

    let grandparent = key(512); // 8 pages (root)
    let parent = key(1024); // 16 pages (non-root Endpoint -> pruned to page-only)
    let child = key(2048); // 32 pages (Endpoint child)

    // Publish root -> Endpoint parent -> Endpoint child, so `prune_former_tip`
    // strips parent's row leaving a live non-ephemeral page-only interior node.
    assert!(matches!(
        put::put(
            &mut writer,
            &descriptor(),
            1,
            grandparent,
            None,
            PutOptions {
                role: flare_selene::CaptureRole::Endpoint,
                ..Default::default()
            },
            None,
            None,
        )
        .await,
        Outcome::Stored { .. }
    ));
    assert!(matches!(
        put::put(
            &mut writer,
            &descriptor(),
            2,
            parent,
            Some(grandparent),
            PutOptions {
                role: flare_selene::CaptureRole::Endpoint,
                ..Default::default()
            },
            None,
            None,
        )
        .await,
        Outcome::Stored { .. }
    ));
    let child_payload = match put::put(
        &mut writer,
        &descriptor(),
        3,
        child,
        Some(parent),
        PutOptions {
            role: flare_selene::CaptureRole::Endpoint,
            ..Default::default()
        },
        None,
        None,
    )
    .await
    {
        Outcome::Stored { payload, .. } => payload,
        other => panic!("child put failed: {other:?}"),
    };

    // An ephemeral put targeting the live non-ephemeral page-only interior parent
    // must be rejected as Invalid rather than overwriting the interior node in place.
    writer
        .send(c::M::PutBegin(v2::PutBegin {
            put_id: 4,
            key: Some(key_to(parent)),
            chain_pages: 16,
            row: true,
            has_published_parent: true,
            published_parent: Some(key_to(grandparent)),
            ancestor_keys: vec![key_to(grandparent)],
            bucket: support::BUCKET.to_vec(),
            published_tail_pages: 8,
            mode: v2::CopyMode::SharedWindows as i32,
            handoff_lease_ms: 10_000,
            ephemeral: true,
            ..Default::default()
        }))
        .await;
    let refused = writer
        .take_within(Duration::from_secs(5), &mut |m| match m {
            v2::server_message::M::PutRefused(r) if r.put_id == 4 => Some(r.clone()),
            _ => None,
        })
        .await
        .expect("PutRefused");
    assert_eq!(refused.reason, v2::Reason::Invalid as i32);

    // Non-ephemeral descendant child remains fully intact and claimable across the
    // full [grandparent, parent, child] chain.
    let got = claim_manager_record(&mut reader, 1, child, false).await;
    assert_eq!(got.len(), 33 * PAGE_BYTES as usize);
    assert!(got.ends_with(&child_payload));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn aborted_claim_releases_lease_and_consumes_ephemeral_record() {
    let mut host = Host::dram_only(4 << 20);
    host.run();
    let mut pool = Pool::connect(&host.config.socket).await;
    let mut writer = open(&mut pool, "prefill").await;
    let mut reader1 = open(&mut pool, "decode-1").await;
    let mut reader2 = open(&mut pool, "decode-2").await;

    let eph = key(64); // 1 page + row (fits in <= 2 windows)
    match put::put(
        &mut writer,
        &descriptor(),
        1,
        eph,
        None,
        PutOptions {
            handoff_lease_ms: 15_000,
            ephemeral: true,
            ..Default::default()
        },
        None,
        None,
    )
    .await
    {
        Outcome::Stored { .. } => {}
        other => panic!("ephemeral put failed: {other:?}"),
    }
    host.wait(|h| h.gauge("ephemeral_records") == 1 && h.gauge("handoff_leases_active") == 1);

    // Reader 1 claims and receives ClaimGranted, then aborts before COPIED.
    reader1
        .claim(v2::Claim {
            claim_id: 1,
            source: Some(v2::SourceRef {
                instance_id: Vec::new(),
                session_incarnation: 0,
            }),
            tier: v2::Tier::Dram as i32,
            key: Some(key_to(eph)),
            begin_tokens: 0,
            want_row: true,
            mode: v2::CopyMode::SharedWindows as i32,
            deadline_ms: 0,
            consume_ephemeral: true,
        })
        .await;
    let _granted = reader1.claim_granted(1).await;
    reader1
        .copy_result(1, v2::CopyOutcome::CopyAbandoned)
        .await;
    let terminal = reader1.claim_terminal(1).await;
    assert_eq!(terminal.state, v2::ClaimState::Failed as i32);
    reader1.fence(1, v2::FenceOutcome::Drained).await;

    // Abnormal claim termination must immediately release the handoff lease and
    // consume/delete the no-store ephemeral record so it neither leaks lease
    // capacity nor stays re-claimable in /dev/shm until TTL expiry.
    host.wait(|h| {
        h.gauge("ephemeral_consumed_total") == 1
            && h.gauge("ephemeral_records") == 0
            && h.gauge("handoff_leases_active") == 0
            && h.gauge("handoff_leases_bytes") == 0
            && h.gauge("memory_allocated_bytes") == 0
    });

    // Reader 2 cannot re-claim the aborted ephemeral record.
    reader2
        .claim(v2::Claim {
            claim_id: 2,
            source: Some(v2::SourceRef {
                instance_id: Vec::new(),
                session_incarnation: 0,
            }),
            tier: v2::Tier::Dram as i32,
            key: Some(key_to(eph)),
            begin_tokens: 0,
            want_row: true,
            mode: v2::CopyMode::SharedWindows as i32,
            deadline_ms: 0,
            consume_ephemeral: true,
        })
        .await;
    let second = reader2.claim_terminal(2).await;
    assert_eq!(second.state, v2::ClaimState::Failed as i32);
    assert_eq!(second.reason, v2::ClaimReason::UnknownSource as i32);
}
