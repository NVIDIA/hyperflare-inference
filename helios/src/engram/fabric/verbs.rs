/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! RDMA READ lanes of the Engram store data path. Selene's RDMA layer
//! (`flare_selene::shared::rdma`) owns the device, memory registrations and the queue pair's
//! verbs; a lane adds the READ depth and in-flight accounting of one queue pair and classifies
//! failed completions.

use super::{Failure, plan::Read, protocol::QueuePair};
use flare_selene::shared::rdma::{self, Device, Failed, Handshake, Path, Qp, ffi};
use std::{io, sync::Arc};

fn invalid(message: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message.to_owned())
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Role {
    /// Posts RDMA READs; needs no remote access to its own memory.
    Requester,
    /// Serves RDMA READs of its registered planes and posts nothing.
    Responder,
}

/// How a work completion failed. A retry or flush follows a lost peer or link and may succeed
/// on a new connection; every other status means local or remote state disagrees.
fn classify(Failed { status, vendor }: Failed) -> Failure {
    let name = match status {
        ffi::ibv_wc_status::IBV_WC_RETRY_EXC_ERR => {
            return Failure::Transient("RDMA READ retries exhausted; the store did not answer".into());
        }
        ffi::ibv_wc_status::IBV_WC_RNR_RETRY_EXC_ERR => {
            return Failure::Transient("RDMA receiver-not-ready retries exhausted".into());
        }
        ffi::ibv_wc_status::IBV_WC_WR_FLUSH_ERR => {
            return Failure::Transient("RDMA READ flushed by a failed queue pair".into());
        }
        ffi::ibv_wc_status::IBV_WC_REM_ACCESS_ERR => "remote access error (invalid rkey or range)",
        ffi::ibv_wc_status::IBV_WC_LOC_PROT_ERR => "local protection error (unregistered destination)",
        ffi::ibv_wc_status::IBV_WC_LOC_LEN_ERR => "local length error",
        ffi::ibv_wc_status::IBV_WC_REM_INV_REQ_ERR => "remote invalid request",
        ffi::ibv_wc_status::IBV_WC_REM_OP_ERR => "remote operation error",
        _ => "RDMA work completion failed",
    };
    Failure::Fatal(format!("{name} (status {status}, vendor {vendor:#x})"))
}

/// One reliable-connected queue pair, with the READ accounting of its requester.
pub(crate) struct Lane {
    // Selene's pair destroys the queue pair before its completion queue, and quarantines its
    // device if destruction fails, when it drops.
    qp: Qp,
    role: Role,
    /// Confirmed RDMA READ depth after connection; the requester never exceeds it.
    depth: usize,
    outstanding: usize,
}

impl Lane {
    /// Create a queue pair in INIT for `role`, sized for `depth` READs in flight.
    pub(crate) fn new(device: &Arc<Device>, role: Role, depth: u8) -> io::Result<Self> {
        let send_wr = match role {
            Role::Requester => u32::from(depth.max(1)).min(device.limits().max_wr),
            Role::Responder => 1,
        };
        let access = match role {
            Role::Requester => 0,
            Role::Responder => ffi::ibv_access_flags::IBV_ACCESS_REMOTE_READ.0,
        };
        let cqe = (send_wr as i32).saturating_mul(2).max(16);
        Ok(Self {
            qp: Qp::new(device, send_wr, cqe, access)?,
            role,
            depth: send_wr as usize,
            outstanding: 0,
        })
    }

    pub(crate) fn local(&self) -> QueuePair {
        let handshake = self.qp.handshake(0, 0);
        QueuePair {
            gid: handshake.gid,
            qpn: handshake.qpn,
            psn: handshake.psn,
        }
    }

    /// Move to RTS against `peer`. A requester reads with at most `depth` READs in flight; a
    /// responder accepts that many. Returns the depth the device confirmed.
    pub(crate) fn connect(&mut self, peer: &QueuePair, mtu: u32, depth: u8) -> io::Result<usize> {
        let depth = depth.max(1);
        let (max_rd_atomic, max_dest_rd_atomic) = match self.role {
            Role::Requester => (depth, 1),
            Role::Responder => (1, depth),
        };
        self.qp.connect_path(
            &Handshake {
                qpn: peer.qpn,
                psn: peer.psn,
                gid: peer.gid,
                lid: 0,
                rkey_staging: 0,
                staging_base: 0,
            },
            Path {
                mtu,
                max_rd_atomic,
                max_dest_rd_atomic,
            },
        )?;
        let (initiator, responder) = self.qp.read_depths()?;
        let confirmed = match self.role {
            Role::Requester => initiator,
            Role::Responder => responder,
        };
        if confirmed == 0 {
            return Err(invalid("the device confirmed no RDMA READ depth"));
        }
        if self.role == Role::Requester {
            self.depth = self.depth.min(usize::from(confirmed));
        }
        Ok(usize::from(confirmed))
    }

    pub(crate) fn outstanding(&self) -> usize {
        self.outstanding
    }

    pub(crate) fn credit(&self) -> usize {
        self.depth - self.outstanding
    }

    /// Post `reads` into the region at `base` under `lkey`. Returns how many were posted, which
    /// is fewer than requested only with an error; the posted ones complete or flush. The caller
    /// keeps `reads.len()` within [`Lane::credit`].
    pub(crate) fn post(&mut self, reads: &[Read], base: u64, lkey: u32) -> (usize, Option<io::Error>) {
        if reads.len() > self.credit() {
            return (0, Some(invalid("RDMA READ posting exceeds the confirmed depth")));
        }
        let (posted, error) = self.qp.post_reads(reads.iter().map(|read| rdma::Read {
            local: base + read.local as u64,
            lkey,
            remote: read.remote,
            rkey: read.rkey,
            length: read.nbytes,
        }));
        self.outstanding += posted;
        (posted, error)
    }

    /// Take available completions. Returns the number completed and the first failure.
    pub(crate) fn poll(&mut self) -> io::Result<(usize, Option<Failure>)> {
        if self.outstanding == 0 {
            return Ok((0, None));
        }
        let (count, failed) = self.qp.poll()?;
        self.outstanding = self.outstanding.saturating_sub(count);
        Ok((count, failed.map(classify)))
    }

    /// Move the queue pair to ERR so every posted READ completes, normally or flushed.
    pub(crate) fn fail(&mut self) -> io::Result<()> {
        self.qp.to_error()
    }
}
