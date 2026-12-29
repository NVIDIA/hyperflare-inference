/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! A scripted instance on the RDMA carrier: it registers staging, makes a queue pair for
//! each transfer and lends private slots to a claim, as the client does.

use super::{
    content_with_payload, descriptor,
    pool::Session,
    store_client::BUCKET,
};
use flare_selene::pool::rdma;
use flare_selene::shared::frame::{Carrier, NO_SLOT, ToInstance, ToManager, Window};
use selene_manager::{
    Key,
    arena::Arena,
    pool::key_to,
    proto::v2::{self, client_message as c, server_message::M},
};
use std::time::Duration;
use tokio::{io::AsyncWriteExt, net::TcpStream, time::timeout};

const MAX_PAGES: u32 = 64;
const SLOT: usize = 1 << 20;

pub struct Instance {
    staging: Arena,
}

pub struct Dialed {
    pub stream: TcpStream,
    pub pair: rdma::Pair,
}

pub struct Received {
    pub window: Window,
    pub payload: Vec<u8>,
}

impl Instance {
    pub fn new() -> Self {
        let staging = Arena::new(4 * SLOT).unwrap();
        Self { staging }
    }

    #[allow(clippy::mut_from_ref)]
    pub fn bytes(&self, offset: usize, length: usize) -> &mut [u8] {
        let (base, len) = self.staging.mapping();
        assert!(offset + length <= len);
        // SAFETY: inside the mapping; the test drives one transfer at a time.
        unsafe { std::slice::from_raw_parts_mut(base.add(offset), length) }
    }

    /// Connect, say hello for RDMA and bring the queue pair up.
    pub async fn dial(&self, reference: &v2::DataChannelRef) -> Dialed {
        use tokio::io::AsyncWriteExt;
        let mut stream = TcpStream::connect(&reference.address).await.unwrap();
        stream.write_all(&reference.token).await.unwrap();
        let (base, len) = self.staging.mapping();
        // SAFETY: `staging` keeps the mapping live while owned by `device`.
        let device = unsafe {
            rdma::Device::open_owned(
                base,
                len,
                std::sync::Arc::new(self.staging.clone()),
                stream.local_addr().unwrap().ip(),
            )
        }
        .expect("an RDMA device on the data connection's route");
        let pair = rdma::Pair::new(&device).unwrap();
        ToManager::Hello(Carrier::Rdma(pair.handshake().encode().to_vec()))
            .write(&mut stream)
            .await
            .unwrap();
        let ToInstance::Accept(theirs) = ToInstance::read(&mut stream, MAX_PAGES).await.unwrap()
        else {
            panic!("expected the manager's end of the pair");
        };
        pair.connect(&rdma::Handshake::decode(&theirs).unwrap())
            .unwrap();
        Dialed { stream, pair }
    }

    /// Lend two slots, read windows as they are named, and lend a slot back for each.
    pub async fn read_windows(&self, dialed: &mut Dialed) -> (Vec<Received>, bool) {
        let mut received = Vec::new();
        let mut next = 0usize;
        for _ in 0..2 {
            lend(&mut dialed.stream, next).await;
            next += 1;
        }
        loop {
            let frame = match timeout(
                Duration::from_secs(10),
                ToInstance::read(&mut dialed.stream, MAX_PAGES),
            )
            .await
            {
                Ok(Ok(frame)) => frame,
                _ => return (received, false),
            };
            match frame {
                ToInstance::Window(window) => {
                    assert_ne!(window.slot, NO_SLOT);
                    let payload = self
                        .bytes(window.slot as usize, window.shape.length as usize)
                        .to_vec();
                    received.push(Received { window, payload });
                    lend(&mut dialed.stream, next).await;
                    next += 1;
                }
                ToInstance::End => return (received, true),
                _ => return (received, false),
            }
        }
    }

    /// Put one record over the RDMA carrier using `FILLED_RDMA` / `RELEASED`.
    pub async fn put_record(
        &self,
        session: &mut Session,
        put_id: u64,
        key: Key,
        parent: Option<Key>,
    ) -> u64 {
        let desc = descriptor();
        let chain_pages = key.consumed_tokens / desc.page_tokens;
        session
            .send(c::M::PutBegin(v2::PutBegin {
                ancestor_keys: Vec::new(),
                put_id,
                key: Some(key_to(key)),
                chain_pages,
                capture_role: 0,
                child_paths: 0,
                descendant_row: false,
                next_child: None,
                row: true,
                has_published_parent: parent.is_some(),
                published_parent: parent.map(key_to),
                bucket: BUCKET.to_vec(),
                published_tail_pages: chain_pages
                    - parent.map_or(0, |p| p.consumed_tokens / desc.page_tokens),
                mode: v2::CopyMode::DataChannel as i32,
                packed: None,
                handoff_lease_ms: 0,
                ephemeral: false,
            }))
            .await;
        let accept = session
            .take_within(Duration::from_secs(30), &mut |m| match m {
                M::PutAccept(a) if a.put_id == put_id => Some(a.clone()),
                _ => None,
            })
            .await
            .expect("PutAccept");
        let reference = accept.channel.as_ref().expect("data channel");
        assert_eq!(reference.transport, v2::DataTransport::Rdma as i32);
        let mut dialed = self.dial(reference).await;
        let first = accept.first_page as u32;
        let resolved_parent = accept.has_parent.then(|| {
            let p = accept.parent.as_ref().unwrap();
            Key {
                consumed_tokens: p.consumed_tokens,
                digest: p.digest.as_slice().try_into().unwrap(),
            }
        });
        let (header, bytes, _) = content_with_payload(&desc, key, resolved_parent, first, None);
        let payload = accept.record_bytes - header.page_segment;
        let page_bytes = header.page_record_bytes() as usize;
        let mut covered = 0u64;
        let mut free_slots: std::collections::VecDeque<usize> = (0..4).collect();
        let mut pending_grants: std::collections::VecDeque<flare_selene::shared::frame::Shape> =
            std::collections::VecDeque::new();
        let mut in_flight: std::collections::HashMap<u32, (usize, u64)> =
            std::collections::HashMap::new();
        while covered < payload || !in_flight.is_empty() {
            while let (Some(shape), Some(slot_idx)) =
                (pending_grants.front().copied(), free_slots.front().copied())
            {
                pending_grants.pop_front();
                free_slots.pop_front();
                let start = if shape.page_count > 0 {
                    header.page_segment as usize + shape.first_page as usize * page_bytes
                } else {
                    header.row_segment as usize
                };
                let mut hashes = Vec::new();
                for position in 0..shape.page_count as usize {
                    let relative = shape.first_page as usize + position;
                    let page = header.page_segment as usize + relative * page_bytes;
                    hashes.push(flare_selene::shared::record::checksum(
                        &bytes[page..page + page_bytes],
                    ));
                }
                let row = shape.row.then(|| {
                    flare_selene::shared::record::checksum(&bytes[header.row_segment as usize..])
                });
                let data = &bytes[start..start + shape.length as usize];
                let slot_offset = (slot_idx * SLOT) as u64;
                self.bytes(slot_offset as usize, data.len())
                    .copy_from_slice(data);
                ToManager::FilledRdma {
                    index: shape.index,
                    slot: slot_offset,
                    row_xxh3: row,
                    page_xxh3: hashes,
                }
                .write(&mut dialed.stream)
                .await
                .unwrap();
                dialed.stream.flush().await.unwrap();
                in_flight.insert(shape.index, (slot_idx, shape.length));
            }
            if covered >= payload && in_flight.is_empty() {
                break;
            }
            match timeout(
                Duration::from_secs(10),
                ToInstance::read(&mut dialed.stream, MAX_PAGES),
            )
            .await
            .expect("frame in time")
            .unwrap()
            {
                ToInstance::Grant(shape) => pending_grants.push_back(shape),
                ToInstance::Released(index) => {
                    let (slot_idx, len) = in_flight
                        .remove(&index)
                        .unwrap_or_else(|| panic!("released unknown window {index}"));
                    free_slots.push_back(slot_idx);
                    covered += len;
                }
                other => panic!("unexpected frame on RDMA put: {other:?}"),
            }
        }
        session
            .send(c::M::PutCommit(v2::PutCommit {
                put_id,
                metadata_offset: 0,
                metadata: bytes[..header.page_segment as usize].to_vec(),
            }))
            .await;
        let stored = session
            .take_within(Duration::from_secs(30), &mut |m| match m {
                M::Stored(s) if s.put_id == put_id => Some(s.bytes),
                _ => None,
            })
            .await
            .expect("Stored");
        drop(dialed);
        stored
    }
}

async fn lend(stream: &mut TcpStream, n: usize) {
    ToManager::Credit {
        offset: ((n % 4) * SLOT) as u64,
        length: SLOT as u64,
    }
    .write(stream)
    .await
    .unwrap();
}
