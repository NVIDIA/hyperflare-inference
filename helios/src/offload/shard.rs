/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Rank-stream glue for Selene's record agreement and service.
mod pool;
use super::Shared;
use crate::{
    Result,
    execution::{RankStream, rendezvous},
};
pub use flare_selene::{offload::sharded::Service, shard::Sharded};
pub use pool::{PoolOffer, PoolPeers, pool_peer, pool_rank_zero};
use std::net::SocketAddr;

pub fn join_rank_zero(store: Option<&Shared>, peers: &mut [RankStream]) -> Result<Option<String>> {
    let addresses = peers
        .iter()
        .map(|peer| peer.tcp_peer_and_local_addr())
        .collect::<std::io::Result<Vec<(SocketAddr, SocketAddr)>>>()
        .map_err(|error| {
            flare_selene::record::io_failure("inspect a rendezvous connection", error)
        })?;
    Ok(flare_selene::offload::sharded::join_rank_zero(
        store,
        &addresses,
        |offers| Ok(rendezvous::share_records_each(peers, offers)?),
    )?)
}

#[derive(Default)]
pub struct PeerOffload<'a> {
    pub gpu_cubins: Vec<std::sync::Arc<Vec<u8>>>,
    pub copy_gate: Option<std::sync::Arc<super::CopyEngineGate>>,
    pub gpu_codecs: Option<&'a super::GpuCodecSleepHandle>,
    pub hub: std::sync::Arc<super::transfer::RankHub>,
}

pub fn join_peer(
    store: Option<&Shared>,
    offload: PeerOffload<'_>,
    stream: &mut RankStream,
    rank: usize,
    world: usize,
) -> Result<Option<Service>> {
    let copiers = match offload.gpu_codecs {
        Some(codecs) => super::transfer::Copiers::with_shared_gpu_codecs_and_hub(
            offload.gpu_cubins,
            codecs.shared(),
            offload.copy_gate,
            offload.hub,
        ),
        None => super::transfer::Copiers::with_gate_and_hub(
            offload.gpu_cubins,
            offload.copy_gate,
            offload.hub,
        ),
    };
    Ok(flare_selene::offload::sharded::join_peer(
        store,
        rank,
        &copiers,
        |record| Ok(rendezvous::exchange_record(stream, record, world)?),
    )?)
}

#[cfg(test)]
use std::net::{TcpListener, TcpStream};
#[cfg(test)]
mod tests;
