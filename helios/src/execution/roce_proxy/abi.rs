/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Kernel-visible shared-memory ABIs (`ROCE_ABI_VERSION_V14 = 14` for legacy
//! 32-bit sequence cores at ABIs 9, 10, 11, and 14 over a 4 KiB control page;
//! `ROCE_ABI_VERSION_V15 = 15` for 64-bit sequence cores with compile-time rail
//! stride over an 8 KiB control page; `ROCE_ABI_VERSION = 16` for rail-agnostic
//! 64-bit sequence cores using fixed `ROCE_MAX_RAILS` flag stride and runtime
//! `CTRL16_ACTIVE_RAILS`), layout geometry, and wire blob types shared between
//! Helios's RoCE proxy and captured GPU kernels.

pub const ROCE_MAX_PEERS: usize = 16;
pub const ROCE_MAX_HCAS: usize = 4;
pub const ROCE_MAX_RAILS: usize = 2;
pub const ROCE_MAX_LANES: usize = 4;
pub const ROCE_SLOTS: usize = 2;
pub const ROCE_FLAG_STRIDE: u64 = 128;
pub const ROCE_PORT: u8 = 1;
pub const ROCE_SEND_DEPTH: u32 = 512;

// Signaled-op ceilings per (HCA, peer, lane) QP. Direct stripes chain two WRs
// and ring relay packets chain three. Keeping local origin writes strictly
// below the relay forwarding cap preserves lane-0 priority for inbound relays
// while leaving room for up to ROCE_MAX_PEERS * RING_WINDOW unreserved
// per-origin ACKs plus provider SQE overhead.
pub const ROCE_RELAY_OPS: u32 = ROCE_SEND_DEPTH / 8;
pub const ROCE_RESERVE_OPS: u32 = 48;

pub const ROCE_ABI_VERSION_V14: u32 = 14;
pub const ROCE_ABI_VERSION_V15: u32 = 15;
pub const ROCE_ABI_VERSION: u32 = 16;
pub const ROCE_DEFAULT_LANES: usize = 4;
pub const ROCE_MAX_CHUNKS: usize = 64;
pub const ROCE_VARLEN_MAX_CHUNKS: usize = 512;
pub const ROCE_CTRL_BYTES_V14: u64 = 4096;
pub const ROCE_CTRL_BYTES_V15: u64 = 8192;
pub const ROCE_CTRL_BYTES: u64 = ROCE_CTRL_BYTES_V15;

/// Sequence width and control-page layout variant shared between captured GPU
/// kernels and the native Rust RoCE proxy.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RoceSeqAbi {
    /// Legacy 32-bit sequences over a 4 KiB control page (core proxy ABIs 9, 10, 11, and 14).
    V14U32,
    /// Legacy 64-bit sequences over an 8 KiB control page with baked rail stride (core proxy ABI 15).
    V15U64,
    /// Rail-agnostic 64-bit sequences over an 8 KiB control page with fixed `ROCE_MAX_RAILS`
    /// flag stride and runtime `CTRL16_ACTIVE_RAILS` (core proxy ABI 16).
    V16U64,
}

impl RoceSeqAbi {
    /// Map a core's recorded `proxy_abi` to the corresponding shared-memory ABI.
    ///
    /// ABI 9, 10, 11, and 14 share the 32-bit sequence and 4 KiB control-page layout.
    /// ABI 15 widens sequences, readiness flags, and credits to 64-bit over an 8 KiB
    /// control page. ABI 16 preserves the 8 KiB layout while decoupling flag stride
    /// from active rail count via `CTRL16_ACTIVE_RAILS`. ABI 12, 13, and versions above
    /// 16 are unsupported.
    #[inline]
    pub const fn from_core_abi(abi: u32) -> Option<Self> {
        match abi {
            9 | 10 | 11 | 14 => Some(Self::V14U32),
            15 => Some(Self::V15U64),
            16 => Some(Self::V16U64),
            _ => None,
        }
    }

    /// Normalized wire ABI tag carried in queue-pair rendezvous records.
    #[inline]
    pub const fn wire_abi(self) -> u32 {
        match self {
            Self::V14U32 => ROCE_ABI_VERSION_V14,
            Self::V15U64 => ROCE_ABI_VERSION_V15,
            Self::V16U64 => ROCE_ABI_VERSION,
        }
    }

    /// Size in bytes of the control page at `ctrl_off`.
    #[inline]
    pub const fn ctrl_bytes(self) -> u64 {
        match self {
            Self::V14U32 => ROCE_CTRL_BYTES_V14,
            Self::V15U64 | Self::V16U64 => ROCE_CTRL_BYTES_V15,
        }
    }

    /// Byte width of inline RDMA readiness and credit writes (`4` for V14, `8` for V15/V16).
    #[inline]
    pub const fn flag_bytes(self) -> u32 {
        match self {
            Self::V14U32 => 4,
            Self::V15U64 | Self::V16U64 => 8,
        }
    }

    /// Highest valid collective sequence before exhaustion (`i32::MAX` for V14, `i64::MAX` for V15/V16).
    #[inline]
    pub const fn max_seq(self) -> u64 {
        match self {
            Self::V14U32 => i32::MAX as u64,
            Self::V15U64 | Self::V16U64 => i64::MAX as u64,
        }
    }

    /// Control-page byte offsets for this ABI.
    #[cfg(feature = "roce")]
    #[inline]
    pub(crate) const fn ctrl_offsets(self) -> &'static RoceCtrlOffsets {
        match self {
            Self::V14U32 => &CTRL_OFFSETS_V14,
            Self::V15U64 | Self::V16U64 => &CTRL_OFFSETS_V15,
        }
    }
}

/// Byte offsets of control-page fields for a given [`RoceSeqAbi`].
#[cfg(feature = "roce")]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct RoceCtrlOffsets {
    pub seq: usize,
    pub error: usize,
    pub error_peer: usize,
    pub error_hca: usize,
    pub error_kind: usize,
    pub pipe_done: usize,
    pub slot_nbytes: usize,
    pub slot_kind: usize,
    pub slot_chunk_packs: usize,
    pub slot_chunks: usize,
    pub ready_rs: usize,
    pub ready_ag: usize,
    pub ready_vl: usize,
    pub credit: usize,
}

#[cfg(feature = "roce")]
const CTRL_OFFSETS_V14: RoceCtrlOffsets = RoceCtrlOffsets {
    seq: CTRL_SEQ * 4,
    error: CTRL_ERROR * 4,
    error_peer: CTRL_ERROR_PEER * 4,
    error_hca: CTRL_ERROR_HCA * 4,
    error_kind: CTRL_ERROR_KIND * 4,
    pipe_done: CTRL_PIPE_DONE * 4,
    slot_nbytes: CTRL_SLOT_NBYTES * 4,
    slot_kind: CTRL_SLOT_KIND * 4,
    slot_chunk_packs: CTRL_SLOT_CHUNK_PACKS * 4,
    slot_chunks: CTRL_SLOT_CHUNKS * 4,
    ready_rs: CTRL_READY_RS * 4,
    ready_ag: CTRL_READY_AG * 4,
    ready_vl: CTRL_READY_VL * 4,
    credit: CTRL_CREDIT * 4,
};

#[cfg(feature = "roce")]
const CTRL_OFFSETS_V15: RoceCtrlOffsets = RoceCtrlOffsets {
    seq: CTRL15_SEQ,
    error: CTRL15_ERROR,
    error_peer: CTRL15_ERROR_PEER,
    error_hca: CTRL15_ERROR_HCA,
    error_kind: CTRL15_ERROR_KIND,
    pipe_done: CTRL15_PIPE_DONE,
    slot_nbytes: CTRL15_SLOT_NBYTES,
    slot_kind: CTRL15_SLOT_KIND,
    slot_chunk_packs: CTRL15_SLOT_CHUNK_PACKS,
    slot_chunks: CTRL15_SLOT_CHUNKS,
    ready_rs: CTRL15_READY_RS,
    ready_ag: CTRL15_READY_AG,
    ready_vl: CTRL15_READY_VL,
    credit: CTRL15_CREDIT,
};

// Legacy ABI 9/10/11/14 control-page u32 word offsets (`ROCE_CTRL_BYTES_V14 = 4096`).
pub const CTRL_SEQ: usize = 0;
pub const CTRL_ERROR: usize = 2;
pub const CTRL_ERROR_PEER: usize = 3;
pub const CTRL_SLOT_NBYTES: usize = 4;
pub const CTRL_ERROR_HCA: usize = 6;
pub const CTRL_ERROR_KIND: usize = 7;
pub const CTRL_SLOT_KIND: usize = 8;
pub const CTRL_SLOT_CHUNK_PACKS: usize = 10;
pub const CTRL_SLOT_CHUNKS: usize = 12;
pub const CTRL_PIPE_DONE: usize = 48;
pub const CTRL_READY_RS: usize = 64;
pub const CTRL_READY_AG: usize = 128;
pub const CTRL_READY_VL: usize = 256;
pub const CTRL_CREDIT: usize = 768;

// ABI 15/16 control-page byte offsets (`ROCE_CTRL_BYTES_V15 = 8192`).
// Sequence words are u64; per-slot descriptors, error diagnostics, and ABI 16 active rail count
// are u32.
pub const CTRL15_SEQ: usize = 0x0000;
pub const CTRL15_ERROR: usize = 0x0008;
pub const CTRL15_SLOT_NBYTES: usize = 0x0010;
pub const CTRL15_SLOT_KIND: usize = 0x0018;
pub const CTRL15_SLOT_CHUNK_PACKS: usize = 0x0020;
pub const CTRL15_SLOT_CHUNKS: usize = 0x0028;
pub const CTRL15_ERROR_PEER: usize = 0x0030;
pub const CTRL15_ERROR_HCA: usize = 0x0034;
pub const CTRL15_ERROR_KIND: usize = 0x0038;
/// Immutable `u32` active rail count (`1..=ROCE_MAX_RAILS`) written by `RoceProxy::connect()`
/// before `start()` for ABI 16 (`RoceSeqAbi::V16U64`) transports.
pub const CTRL16_ACTIVE_RAILS: usize = 0x003C;
pub const CTRL15_PIPE_DONE: usize = 0x0080;
pub const CTRL15_READY_RS: usize = 0x0100;
pub const CTRL15_READY_AG: usize = 0x0300;
pub const CTRL15_READY_VL: usize = 0x0500;
pub const CTRL15_CREDIT: usize = 0x1500;

// Start-of-op credit phase masks.
pub const CREDIT_RS: u32 = 1;
pub const CREDIT_AG: u32 = 2;

// Operation kinds written by captured GPU kernels into ctrl[CTRL_SLOT_KIND + slot].
pub const KIND_ONESHOT: u32 = 0;
pub const KIND_TWOSHOT: u32 = 1;
pub const KIND_VARLEN: u32 = 2;
pub const KIND_REDUCE_SCATTER: u32 = 3;
pub const KIND_GATHER_SHARDS: u32 = 4;
pub const KIND_RING2_STEP1: u32 = 5;
pub const KIND_RING2_STEP2: u32 = 6;
pub const KIND_RING_RS: u32 = 7;
pub const KIND_RING_AG: u32 = 8;
pub const KIND_RING_RSAG: u32 = 9;

// Two-step 4-rank closed-ring batched signaling bounds.
pub const RING2_SIGNAL_STRIDE: u8 = 16;
pub const RING2_MAX_OUTSTANDING: u32 = 6;

// Hardware-hairpin multi-hop transit pacing (128 KiB per egress HCA across all
// multi-hop peers and lanes, bounded below ConnectX-7's 512 KiB hairpin RQ SRAM).
pub const HAIRPIN_SEG_BYTES: u32 = 64 * 1024;
pub const HAIRPIN_MAX_INFLIGHT_SEGS: u32 = 2;

// Pipelined phase masks.
pub const PIPE_PHASE_RS: u32 = 1;
pub const PIPE_PHASE_AG: u32 = 2;

// Idle spin iterations before sleeping 20 us between doorbell polls.
pub const ROCE_IDLE_SPINS: u64 = 20_000_000;
// Idle doorbell parks in WFET (FEAT_WFxT cores, mesh transports) before the proxy naps like the
// polling loop does after ROCE_IDLE_SPINS: at most this many 1 ms park budgets.
pub const ROCE_WFE_IDLE_PARKS: u64 = 8192;

// While parking, the proxy drains completions every 8 parks instead of every 64 polls. Every post
// on a parking (non-ring) transport waits in reserve(), so each (HCA, peer, lane) queue pair owes
// at most ROCE_RESERVE_OPS signaled ops of at most three work requests each (shared-QP legacy
// dual-flag folding chains `[data, flag_0, flag_1]`); an error flushes each work request with its
// own completion. Each QP's send queue holds ROCE_SEND_DEPTH WRs and each HCA's CQ holds
// ROCE_SEND_DEPTH * ROCE_MAX_PEERS completions per lane, so neither can overrun between drains.
const _: () = assert!(3 * ROCE_RESERVE_OPS <= ROCE_SEND_DEPTH);
const _: () = assert!(
    3 * ROCE_RESERVE_OPS * (ROCE_MAX_PEERS as u32 - 1) <= ROCE_SEND_DEPTH * ROCE_MAX_PEERS as u32
);

// Experimental CPU ring relay mailbox geometry.
pub const RING_CHUNK_BYTES: usize = 65_536;
pub const RING_WINDOW: usize = 16;
pub const RING_COMPLETION: u64 = 1u64 << 63;

const _: () = assert!(ROCE_RESERVE_OPS < ROCE_RELAY_OPS);
const _: () = assert!(
    CTRL_CREDIT >= CTRL_READY_VL + ROCE_VARLEN_MAX_CHUNKS
        && ((CTRL_CREDIT + ROCE_MAX_PEERS) as u64) * 4
            + ((ROCE_MAX_RAILS - 1) as u64) * ROCE_FLAG_STRIDE
            <= ROCE_CTRL_BYTES_V14
);
const _: () = assert!(CTRL15_SEQ % 8 == 0 && CTRL15_SEQ + 8 <= CTRL15_ERROR);
const _: () = assert!(CTRL15_ERROR % 8 == 0 && CTRL15_ERROR + 8 <= CTRL15_SLOT_NBYTES);
const _: () = assert!(CTRL15_SLOT_NBYTES % 4 == 0 && CTRL15_SLOT_NBYTES + 8 <= CTRL15_SLOT_KIND);
const _: () =
    assert!(CTRL15_SLOT_KIND % 4 == 0 && CTRL15_SLOT_KIND + 8 <= CTRL15_SLOT_CHUNK_PACKS);
const _: () =
    assert!(CTRL15_SLOT_CHUNK_PACKS % 4 == 0 && CTRL15_SLOT_CHUNK_PACKS + 8 <= CTRL15_SLOT_CHUNKS);
const _: () = assert!(CTRL15_SLOT_CHUNKS % 4 == 0 && CTRL15_SLOT_CHUNKS + 8 <= CTRL15_ERROR_PEER);
const _: () = assert!(CTRL15_ERROR_PEER % 4 == 0 && CTRL15_ERROR_PEER + 4 <= CTRL15_ERROR_HCA);
const _: () = assert!(CTRL15_ERROR_HCA % 4 == 0 && CTRL15_ERROR_HCA + 4 <= CTRL15_ERROR_KIND);
const _: () =
    assert!(CTRL15_ERROR_KIND % 4 == 0 && CTRL15_ERROR_KIND + 4 <= CTRL16_ACTIVE_RAILS);
const _: () =
    assert!(CTRL16_ACTIVE_RAILS % 4 == 0 && CTRL16_ACTIVE_RAILS + 4 <= CTRL15_PIPE_DONE);
const _: () = assert!(
    CTRL15_PIPE_DONE % (ROCE_FLAG_STRIDE as usize) == 0
        && CTRL15_PIPE_DONE + (ROCE_FLAG_STRIDE as usize) <= CTRL15_READY_RS
);
const _: () = assert!(
    CTRL15_READY_RS % 8 == 0 && CTRL15_READY_RS + ROCE_MAX_CHUNKS * 8 <= CTRL15_READY_AG
);
const _: () = assert!(
    CTRL15_READY_AG % 8 == 0 && CTRL15_READY_AG + ROCE_MAX_CHUNKS * 8 <= CTRL15_READY_VL
);
const _: () = assert!(
    CTRL15_READY_VL % 8 == 0 && CTRL15_READY_VL + ROCE_VARLEN_MAX_CHUNKS * 8 <= CTRL15_CREDIT
);
const _: () = assert!(
    ROCE_FLAG_STRIDE % 8 == 0 && (ROCE_MAX_PEERS as u64) * 8 <= ROCE_FLAG_STRIDE
);
const _: () = assert!(
    CTRL15_CREDIT % 8 == 0
        && (CTRL15_CREDIT as u64)
            + (ROCE_MAX_PEERS as u64) * 8
            + ((ROCE_MAX_RAILS - 1) as u64) * ROCE_FLAG_STRIDE
            <= ROCE_CTRL_BYTES_V15
);
const _: () = assert!((RING2_SIGNAL_STRIDE & (RING2_SIGNAL_STRIDE - 1)) == 0);
const _: () = assert!(HAIRPIN_MAX_INFLIGHT_SEGS < ROCE_RESERVE_OPS);
const _: () = assert!(
    ROCE_RELAY_OPS * 3 + (ROCE_MAX_PEERS * RING_WINDOW) as u32 <= ROCE_SEND_DEPTH
);
const _: () = assert!(
    RING2_MAX_OUTSTANDING * (RING2_SIGNAL_STRIDE as u32) * 2
        + ((RING2_SIGNAL_STRIDE as u32) - 1) * 2
        + 1
        + ROCE_RELAY_OPS * 3
        + 4 * (RING_WINDOW as u32)
        <= ROCE_SEND_DEPTH
);

/// Descriptor prepended to every CPU ring relay mailbox slot (128 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct RingDescriptor {
    pub serial: u64,
    pub target: u64,
    pub offset: u64,
    pub flag_offset: u64,
    pub flag_value: u64,
    pub nbytes: u64,
    pub previous: u64,
    pub padding: [u8; 72],
}

const _: () = assert!(std::mem::size_of::<RingDescriptor>() == 128);

impl Default for RingDescriptor {
    fn default() -> Self {
        Self {
            serial: 0,
            target: 0,
            offset: 0,
            flag_offset: 0,
            flag_value: 0,
            nbytes: 0,
            previous: 0,
            padding: [0; 72],
        }
    }
}

/// One ring relay mailbox slot (128-byte descriptor followed by 64 KiB payload).
#[repr(C)]
pub struct RingMailbox {
    pub descriptor: RingDescriptor,
    pub data: [u8; RING_CHUNK_BYTES],
}

const _: () = assert!(std::mem::size_of::<RingMailbox>() == 128 + RING_CHUNK_BYTES);
const _: () = assert!(std::mem::offset_of!(RingMailbox, data) == 128);

/// Queue-pair and memory registration record exchanged between ranks (2,232 bytes).
///
/// `rkey` covers only the receive and flag region (`0..send_off`), `credit_rkey` covers only the
/// control-page credit array (`ctrl_off + credit_off..ctrl_off + ctrl_bytes`), `tail_rkey` covers
/// only the pipelined and variable-length receive/flag tail (`pipe_recv_off..total_bytes`, zero
/// when neither region is allocated), and `ring_rkey` covers only the ring inbox and ack prefix
/// (`0..ring_outgoing_offset(world, 0)`). Send buffers, the control-page header, and outgoing ring
/// descriptors are never backed by any exported `rkey`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RoceBlob {
    pub region_addr: u64,
    pub ring_addr: u64,
    pub ring_rkey: [u32; ROCE_MAX_HCAS],
    pub rkey: [u32; ROCE_MAX_HCAS],
    pub lid: [u16; ROCE_MAX_HCAS],
    pub gid: [[u8; 16]; ROCE_MAX_HCAS],
    pub mtu: [u32; ROCE_MAX_HCAS],
    pub qp_num: [[[u32; ROCE_MAX_LANES]; ROCE_MAX_PEERS]; ROCE_MAX_HCAS],
    pub lanes: u32,
    pub ring_window: u32,
    pub ring_bytes: u64,
    pub credit_rkey: [u32; ROCE_MAX_HCAS],
    pub tail_rkey: [u32; ROCE_MAX_HCAS],
    pub sq_psn: [[[u32; ROCE_MAX_LANES]; ROCE_MAX_PEERS]; ROCE_MAX_HCAS],
}

pub const ROCE_BLOB_BYTES: usize = std::mem::size_of::<RoceBlob>();
const _: () = assert!(ROCE_BLOB_BYTES == 2232);

impl Default for RoceBlob {
    fn default() -> Self {
        Self {
            region_addr: 0,
            ring_addr: 0,
            ring_rkey: [0; ROCE_MAX_HCAS],
            rkey: [0; ROCE_MAX_HCAS],
            lid: [0; ROCE_MAX_HCAS],
            gid: [[0; 16]; ROCE_MAX_HCAS],
            mtu: [0; ROCE_MAX_HCAS],
            qp_num: [[[0; ROCE_MAX_LANES]; ROCE_MAX_PEERS]; ROCE_MAX_HCAS],
            lanes: 0,
            ring_window: 0,
            ring_bytes: 0,
            credit_rkey: [0; ROCE_MAX_HCAS],
            tail_rkey: [0; ROCE_MAX_HCAS],
            sq_psn: [[[0; ROCE_MAX_LANES]; ROCE_MAX_PEERS]; ROCE_MAX_HCAS],
        }
    }
}

impl RoceBlob {
    pub fn to_bytes(&self) -> [u8; ROCE_BLOB_BYTES] {
        // SAFETY: `RoceBlob` is `#[repr(C)]` with no padding bytes (verified by size == 2232).
        unsafe { std::mem::transmute::<RoceBlob, [u8; ROCE_BLOB_BYTES]>(*self) }
    }

    pub fn from_bytes(bytes: &[u8]) -> Option<Self> {
        let arr: [u8; ROCE_BLOB_BYTES] = bytes.try_into().ok()?;
        // SAFETY: Any bit pattern of length `ROCE_BLOB_BYTES` is valid for `RoceBlob`.
        Some(unsafe { std::mem::transmute::<[u8; ROCE_BLOB_BYTES], RoceBlob>(arr) })
    }
}

#[inline]
pub const fn ring_slot(origin: usize, rail: usize, slot: usize) -> usize {
    (origin * ROCE_MAX_RAILS + rail) * RING_WINDOW + slot
}

#[inline]
pub const fn ring_slots(world: usize) -> usize {
    world * ROCE_MAX_RAILS * RING_WINDOW
}

#[inline]
pub const fn ring_inbox_offset(index: usize) -> usize {
    index * std::mem::size_of::<RingMailbox>()
}

#[inline]
pub const fn ring_ack_offset(world: usize, index: usize) -> usize {
    ring_slots(world) * std::mem::size_of::<RingMailbox>() + index * std::mem::size_of::<u64>()
}

#[inline]
pub const fn ring_outgoing_offset(world: usize, index: usize) -> usize {
    ring_slots(world) * (std::mem::size_of::<RingMailbox>() + std::mem::size_of::<u64>())
        + index * std::mem::size_of::<RingDescriptor>()
}

#[inline]
pub const fn ring_bytes(world: usize) -> usize {
    ring_slots(world)
        * (std::mem::size_of::<RingMailbox>()
            + std::mem::size_of::<u64>()
            + std::mem::size_of::<RingDescriptor>())
}

/// Computed pinned-region layout offsets for a RoCE transport geometry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RoceLayout {
    pub recv_off: u64,
    pub flag_off: u64,
    pub send_off: u64,
    pub ctrl_off: u64,
    pub total_bytes: u64,
    pub flag_stride: u64,
    pub slots: u64,
    pub pipe_send_off: u64,
    pub pipe_recv_off: u64,
    pub pipe_flag_off: u64,
    pub shard_cap: u64,
    pub max_chunks: u64,
    pub pipe_bytes: u64,
    pub varlen_recv_off: u64,
    pub varlen_flag_off: u64,
    pub varlen_bytes: u64,
    pub varlen_max_chunks: u64,
}

impl RoceLayout {
    pub fn to_array(&self) -> [u64; 17] {
        [
            self.recv_off,
            self.flag_off,
            self.send_off,
            self.ctrl_off,
            self.total_bytes,
            self.flag_stride,
            self.slots,
            self.pipe_send_off,
            self.pipe_recv_off,
            self.pipe_flag_off,
            self.shard_cap,
            self.max_chunks,
            self.pipe_bytes,
            self.varlen_recv_off,
            self.varlen_flag_off,
            self.varlen_bytes,
            self.varlen_max_chunks,
        ]
    }
}

/// Compute the 17-word pinned-region layout matching GPU kernels for `abi`.
pub fn roce_layout_for_abi(
    abi: RoceSeqAbi,
    world: usize,
    slot_bytes: u64,
    pipe_bytes: u64,
    varlen_bytes: u64,
) -> Option<RoceLayout> {
    if !(2..=ROCE_MAX_PEERS).contains(&world)
        || slot_bytes == 0
        || slot_bytes % 4096 != 0
        || pipe_bytes % 4096 != 0
        || varlen_bytes % 4096 != 0
        || slot_bytes > (1u64 << 40)
        || pipe_bytes > (1u64 << 32)
        || varlen_bytes > (1u64 << 32)
    {
        return None;
    }
    let world_u64 = world as u64;
    let slots_u64 = ROCE_SLOTS as u64;
    let max_rails_u64 = ROCE_MAX_RAILS as u64;
    let recv_bytes = (world_u64 * slots_u64).checked_mul(slot_bytes)?;
    let flag_bytes = (world_u64 * slots_u64 * max_rails_u64).checked_mul(ROCE_FLAG_STRIDE)?;
    let send_bytes = slots_u64.checked_mul(slot_bytes)?;
    let send_off = recv_bytes.checked_add(flag_bytes)?;
    let ctrl_off = send_off.checked_add(send_bytes)?;
    let pipe_send_off = ctrl_off.checked_add(abi.ctrl_bytes())?;

    let shard_packs = (pipe_bytes / 16)
        .checked_add(world_u64 - 1)?
        / world_u64;
    let shard_cap = shard_packs
        .checked_mul(16)?
        .checked_add(4095)?
        / 4096
        * 4096;
    let pipe_recv_off = pipe_send_off.checked_add(pipe_bytes)?;
    let pipe_recv_bytes = world_u64.checked_mul(2)?.checked_mul(shard_cap)?;
    let pipe_flag_off = pipe_recv_off.checked_add(pipe_recv_bytes)?;
    let pipe_flag_bytes = if pipe_bytes == 0 {
        0
    } else {
        2u64 * world_u64 * (ROCE_MAX_CHUNKS as u64) * max_rails_u64 * ROCE_FLAG_STRIDE
    };
    let varlen_recv_off = pipe_flag_off.checked_add(pipe_flag_bytes)?;
    let varlen_recv_bytes = slots_u64.checked_mul(world_u64)?.checked_mul(varlen_bytes)?;
    let varlen_flag_off = varlen_recv_off.checked_add(varlen_recv_bytes)?;
    let varlen_flag_bytes = if varlen_bytes == 0 {
        0
    } else {
        slots_u64 * world_u64 * (ROCE_VARLEN_MAX_CHUNKS as u64) * max_rails_u64 * ROCE_FLAG_STRIDE
    };
    let total_bytes = varlen_flag_off.checked_add(varlen_flag_bytes)?;

    Some(RoceLayout {
        recv_off: 0,
        flag_off: recv_bytes,
        send_off,
        ctrl_off,
        total_bytes,
        flag_stride: ROCE_FLAG_STRIDE,
        slots: slots_u64,
        pipe_send_off,
        pipe_recv_off,
        pipe_flag_off,
        shard_cap,
        max_chunks: ROCE_MAX_CHUNKS as u64,
        pipe_bytes,
        varlen_recv_off,
        varlen_flag_off,
        varlen_bytes,
        varlen_max_chunks: ROCE_VARLEN_MAX_CHUNKS as u64,
    })
}

#[inline]
pub const fn kind_phases(kind: u32) -> u32 {
    match kind {
        KIND_TWOSHOT | KIND_RING_RSAG => PIPE_PHASE_RS | PIPE_PHASE_AG,
        KIND_REDUCE_SCATTER | KIND_RING_RS => PIPE_PHASE_RS,
        KIND_GATHER_SHARDS | KIND_RING_AG => PIPE_PHASE_AG,
        _ => 0,
    }
}

#[inline]
pub const fn kind_1hop(kind: u32) -> bool {
    kind >= KIND_RING_RS && kind <= KIND_RING_RSAG
}

/// Phases of an op of `kind` following `prev` that must wait for every peer's
/// start-of-op credit before posting.
#[inline]
pub const fn credit_phases(prev: u32, kind: u32) -> u32 {
    let prev_p = kind_phases(prev);
    let cur_p = kind_phases(kind);
    if prev_p == 0 || cur_p == 0 {
        return 0;
    }
    if kind_1hop(prev) != kind_1hop(kind) {
        return if (cur_p & PIPE_PHASE_RS) != 0 {
            CREDIT_RS
        } else {
            CREDIT_AG
        };
    }
    let mut need = 0u32;
    if prev_p == PIPE_PHASE_RS && (cur_p & PIPE_PHASE_RS) != 0 {
        need |= CREDIT_RS;
    }
    if (prev_p & PIPE_PHASE_AG) != 0 && cur_p == PIPE_PHASE_AG {
        need |= CREDIT_AG;
    }
    need
}

#[inline]
pub const fn rail_stripe_packs(packs: u32, rail: usize, n_rail: usize) -> u32 {
    let n = n_rail as u32;
    packs / n + if (rail as u32) < (packs % n) { 1 } else { 0 }
}

#[inline]
pub const fn shard_start(world: usize, total: u32, shard: usize) -> u32 {
    ((shard as u64 * total as u64) / world as u64) as u32
}

#[inline]
pub const fn ring_dir_shard_bounds(
    world: usize,
    dir: usize,
    shard: usize,
    total: u32,
) -> (u32, u32) {
    let half_p = total / 2;
    let base = if dir == 0 { 0 } else { half_p };
    let len = if dir == 0 { half_p } else { total - half_p };
    let first = base + ((shard as u64 * len as u64) / world as u64) as u32;
    let end = base + (((shard + 1) as u64 * len as u64) / world as u64) as u32;
    (first, end)
}

const ENGINE_ROCE_CUTE_PREFIXES: &[&str] = &[
    "kernel_cutlass_kernel_ignitioncomponentsroce",
    "kernel_cutlass_kernel_b12xcommroce",
    "kernel_cutlass_kernel_flashinferexperimentalb12xcommroce",
];

/// Priority of a captured engine-owned two-slot legacy ABI <= 15 RoCE collective symbol
/// (`ignition.components.roce` or `b12x.comm.roce`) for load-time baked-rail detection.
///
/// Anchors on both the engine-owned CuTe namespace prefix and the exact class-boundary
/// suffix so only generic RoCEnante two-slot collective kernels whose flag index is
/// `((peer * 2 + (seq & 1)) * hca_count + hca) * ROCE_FLAG_STRIDE` and whose final kernel
/// parameter is `spin_limit: u32` can match. Priority 2 kernels are never runtime-gated;
/// priority 1 (`_RoceAllGatherLaunch`) may carry a runtime gate pointer. External recipe
/// symbols and fused subclasses/wrappers embedding those names are never matched.
pub fn legacy_roce_2slot_probe_priority(symbol: &str) -> u8 {
    let Some(rest) = ENGINE_ROCE_CUTE_PREFIXES
        .iter()
        .find_map(|prefix| symbol.strip_prefix(prefix))
    else {
        return 0;
    };
    if rest.starts_with("_oneshot_cute_RoceOneshotLaunch_object_at_")
        || rest.starts_with("_ring2_cuteRoceRing2AllReduceLaunch_object_at_")
    {
        2
    } else if rest.starts_with("_allgather_cute_RoceAllGatherLaunch_object_at_") {
        1
    } else {
        0
    }
}

/// Zero `region` and populate only the 2-rail `hca = 0` slot-1 flags (`seq = 1`) for every peer.
///
/// In a two-slot layout with `seq = 1` (`slot = 1`):
/// - 1-rail legacy kernels poll odd index `(peer * 2 + 1) * 1 = 2 * peer + 1` (`hca = 0`).
/// - 2-rail legacy kernels poll even index `(peer * 2 + 1) * 2 = 4 * peer + 2` (`hca = 0`,
///   pre-filled with `1`, so it matches immediately) and odd index `4 * peer + 3` (`hca = 1`,
///   left `0`, so it times out).
///
/// Because even and odd indices are disjoint for every `world >= 2` and every `rank`, both
/// 1-rail and 2-rail legacy kernels deterministically time out on `spin_limit = 1` (skipping
/// output stores and epoch updates) and write `hca_count - 1` into `CTRL_ERROR_HCA`.
pub fn write_legacy_rail_probe_flags(
    region: &mut [u8],
    seq_abi: RoceSeqAbi,
    layout: &RoceLayout,
    world: usize,
    rank: usize,
) {
    region.fill(0);
    for peer in 0..world {
        if peer == rank {
            continue;
        }
        let flag_idx = (peer * ROCE_SLOTS + 1) * ROCE_MAX_RAILS;
        let byte_off = (layout.flag_off + (flag_idx as u64) * ROCE_FLAG_STRIDE) as usize;
        match seq_abi {
            RoceSeqAbi::V14U32 => {
                region[byte_off..byte_off + 4].copy_from_slice(&1u32.to_ne_bytes());
            }
            RoceSeqAbi::V15U64 => {
                region[byte_off..byte_off + 8].copy_from_slice(&1u64.to_ne_bytes());
            }
            RoceSeqAbi::V16U64 => {}
        }
    }
}

/// Decode the baked rail count (`1` or `2`) from the control page written by a legacy
/// parity-timeout probe, returning a concrete diagnostic string on unexpected control words.
pub fn decode_legacy_rail_probe_result(
    ctrl_page: &[u8],
    seq_abi: RoceSeqAbi,
) -> Result<usize, String> {
    let (err_seq, err_hca) = match seq_abi {
        RoceSeqAbi::V14U32 => {
            let seq_bytes: [u8; 4] = ctrl_page
                .get(CTRL_ERROR * 4..CTRL_ERROR * 4 + 4)
                .and_then(|s| s.try_into().ok())
                .ok_or_else(|| {
                    format!(
                        "legacy ABI 14 probe control page truncated ({} bytes)",
                        ctrl_page.len()
                    )
                })?;
            let hca_bytes: [u8; 4] = ctrl_page
                .get(CTRL_ERROR_HCA * 4..CTRL_ERROR_HCA * 4 + 4)
                .and_then(|s| s.try_into().ok())
                .ok_or_else(|| {
                    format!(
                        "legacy ABI 14 probe control page truncated ({} bytes)",
                        ctrl_page.len()
                    )
                })?;
            (
                u32::from_ne_bytes(seq_bytes) as u64,
                u32::from_ne_bytes(hca_bytes),
            )
        }
        RoceSeqAbi::V15U64 => {
            let seq_bytes: [u8; 8] = ctrl_page
                .get(CTRL15_ERROR..CTRL15_ERROR + 8)
                .and_then(|s| s.try_into().ok())
                .ok_or_else(|| {
                    format!(
                        "legacy ABI 15 probe control page truncated ({} bytes)",
                        ctrl_page.len()
                    )
                })?;
            let hca_bytes: [u8; 4] = ctrl_page
                .get(CTRL15_ERROR_HCA..CTRL15_ERROR_HCA + 4)
                .and_then(|s| s.try_into().ok())
                .ok_or_else(|| {
                    format!(
                        "legacy ABI 15 probe control page truncated ({} bytes)",
                        ctrl_page.len()
                    )
                })?;
            (
                u64::from_ne_bytes(seq_bytes),
                u32::from_ne_bytes(hca_bytes),
            )
        }
        RoceSeqAbi::V16U64 => {
            return Err("legacy rail probe is not applicable to ABI 16".into());
        }
    };
    if err_seq != 1 {
        return Err(format!(
            "unexpected probe timeout sequence for {seq_abi:?}: err_seq={err_seq}, err_hca={err_hca}"
        ));
    }
    match err_hca {
        0 => Ok(1),
        1 => Ok(2),
        _ => Err(format!(
            "unexpected probe timeout rail index for {seq_abi:?}: err_seq={err_seq}, err_hca={err_hca}"
        )),
    }
}

/// Verify that bound kernel arguments target the given RoCE region/counters layout and end with a
/// 4-byte `spin_limit: u32` parameter.
pub fn probe_arguments_match_roce_layout(
    arguments: &[Vec<u8>],
    region_address: u64,
    counters_address: u64,
    layout: &RoceLayout,
) -> bool {
    if arguments.last().is_none_or(|last| last.len() != 4) {
        return false;
    }
    let has_u64 = |needle: u64| {
        let bytes = needle.to_ne_bytes();
        arguments.iter().any(|arg| arg.as_slice() == bytes)
    };
    has_u64(region_address + layout.flag_off)
        && has_u64(region_address + layout.ctrl_off)
        && has_u64(counters_address)
}

/// For `RoceAllGatherLaunch` (priority 1), return true only when the penultimate `gate_ptr: i64`
/// argument is null (`0`) so a runtime-gated all-gather node does not shadow an ungated node.
pub fn is_ungated_allgather_probe_args(arguments: &[Vec<u8>]) -> bool {
    arguments.len() >= 2
        && arguments[arguments.len() - 2].as_slice() == 0u64.to_ne_bytes()
}

#[cfg(test)]
mod abi_probe_tests {
    use super::*;

    #[test]
    fn legacy_roce_rail_probe_parity_disjoint_and_decodes_abi14_and_abi15() {
        for prefix in ENGINE_ROCE_CUTE_PREFIXES {
            assert_eq!(
                legacy_roce_2slot_probe_priority(&format!(
                    "{prefix}_oneshot_cute_RoceOneshotLaunch_object_at__0"
                )),
                2
            );
            assert_eq!(
                legacy_roce_2slot_probe_priority(&format!(
                    "{prefix}_ring2_cuteRoceRing2AllReduceLaunch_object_at__0"
                )),
                2
            );
            assert_eq!(
                legacy_roce_2slot_probe_priority(&format!(
                    "{prefix}_allgather_cute_RoceAllGatherLaunch_object_at__0"
                )),
                1
            );
        }
        // External/fused recipe symbols and non-2-slot collectives are never matched, even when
        // they embed `RoceOneshotLaunch`, `RoceRing2AllReduceLaunch`, or `RoceAllGatherLaunch`.
        for rejected in [
            "kernel_cutlass_kernel_external_custom_roce_fused_norm_object_at__0",
            "kernel_cutlass_kernel_externalpkgcomponents_roce_mhc_post_y_norm_cute_RoceOneshotLaunch_object_at__0",
            "kernel_cutlass_kernel_externalpkgcomponents_FusedRoceOneshotLaunch_object_at__0",
            "kernel_cutlass_kernel_externalpkgcomponents_RoceRing2AllReduceLaunch_object_at__0",
            "kernel_cutlass_kernel_externalpkgcomponents_RoceAllGatherLaunch_object_at__0",
            "kernel_cutlass_kernel_b12xcommroce_oneshot_cute_RoceOneshotLaunchPostNorm_object_at__0",
            "kernel_cutlass_kernel_b12xcommroce_oneshot_cute_FusedRoceOneshotLaunch_object_at__0",
            "kernel_cutlass_kernel_b12xcommroce_ring2_cuteFusedRoceRing2AllReduceLaunch_object_at__0",
            "kernel_cutlass_kernel_b12xcommroce_ring2_cuteRoceRing2AllReduceLaunchPostNorm_object_at__0",
            "kernel_cutlass_kernel_b12xcommroce_allgather_cute_RoceAllGatherLaunchWrapper_object_at__0",
            "kernel_cutlass_kernel_ignitioncomponentsroce_extra_oneshot_cute_RoceOneshotLaunch_object_at__0",
            "kernel_cutlass_kernel_b12xcommroce_twoshot_cute_RoceTwoshotLaunch_object_at__0",
            "RoceOneshotLaunch_object_at__0",
        ] {
            assert_eq!(
                legacy_roce_2slot_probe_priority(rejected),
                0,
                "must reject non-canonical symbol {rejected}"
            );
        }

        for seq_abi in [RoceSeqAbi::V14U32, RoceSeqAbi::V15U64] {
            for world in [2usize, 4, 8, 16] {
                for rank in [0usize, world - 1] {
                    let layout = roce_layout_for_abi(seq_abi, world, 4096, 0, 0).unwrap();
                    let mut region = vec![0xaa; layout.total_bytes as usize];
                    write_legacy_rail_probe_flags(&mut region, seq_abi, &layout, world, rank);

                    let read_flag = |idx: usize| -> u64 {
                        let off = (layout.flag_off + (idx as u64) * ROCE_FLAG_STRIDE) as usize;
                        match seq_abi {
                            RoceSeqAbi::V14U32 => {
                                u32::from_ne_bytes(region[off..off + 4].try_into().unwrap()) as u64
                            }
                            RoceSeqAbi::V15U64 => {
                                u64::from_ne_bytes(region[off..off + 8].try_into().unwrap())
                            }
                            RoceSeqAbi::V16U64 => unreachable!(),
                        }
                    };

                    for peer in 0..world {
                        if peer == rank {
                            continue;
                        }
                        let idx_1rail = peer * ROCE_SLOTS + 1;
                        assert_eq!(read_flag(idx_1rail), 0, "1-rail must time out");
                        let idx_2rail_hca0 = (peer * ROCE_SLOTS + 1) * 2;
                        let idx_2rail_hca1 = idx_2rail_hca0 + 1;
                        assert_eq!(read_flag(idx_2rail_hca0), 1, "2-rail hca=0 must match");
                        assert_eq!(read_flag(idx_2rail_hca1), 0, "2-rail hca=1 must time out");
                    }
                }
            }

            let mut ctrl = vec![0u8; seq_abi.ctrl_bytes() as usize];
            let err = decode_legacy_rail_probe_result(&ctrl, seq_abi).unwrap_err();
            assert!(err.contains("err_seq=0"), "{err}");
            for (hca, expected) in [(0u32, Ok(1)), (1u32, Ok(2))] {
                ctrl.fill(0);
                match seq_abi {
                    RoceSeqAbi::V14U32 => {
                        ctrl[CTRL_ERROR * 4..CTRL_ERROR * 4 + 4]
                            .copy_from_slice(&1u32.to_ne_bytes());
                        ctrl[CTRL_ERROR_HCA * 4..CTRL_ERROR_HCA * 4 + 4]
                            .copy_from_slice(&hca.to_ne_bytes());
                    }
                    RoceSeqAbi::V15U64 => {
                        ctrl[CTRL15_ERROR..CTRL15_ERROR + 8].copy_from_slice(&1u64.to_ne_bytes());
                        ctrl[CTRL15_ERROR_HCA..CTRL15_ERROR_HCA + 4]
                            .copy_from_slice(&hca.to_ne_bytes());
                    }
                    RoceSeqAbi::V16U64 => unreachable!(),
                }
                assert_eq!(decode_legacy_rail_probe_result(&ctrl, seq_abi), expected);
            }
            ctrl.fill(0);
            match seq_abi {
                RoceSeqAbi::V14U32 => {
                    ctrl[CTRL_ERROR * 4..CTRL_ERROR * 4 + 4].copy_from_slice(&1u32.to_ne_bytes());
                    ctrl[CTRL_ERROR_HCA * 4..CTRL_ERROR_HCA * 4 + 4]
                        .copy_from_slice(&2u32.to_ne_bytes());
                }
                RoceSeqAbi::V15U64 => {
                    ctrl[CTRL15_ERROR..CTRL15_ERROR + 8].copy_from_slice(&1u64.to_ne_bytes());
                    ctrl[CTRL15_ERROR_HCA..CTRL15_ERROR_HCA + 4]
                        .copy_from_slice(&2u32.to_ne_bytes());
                }
                RoceSeqAbi::V16U64 => unreachable!(),
            }
            let err = decode_legacy_rail_probe_result(&ctrl, seq_abi).unwrap_err();
            assert!(err.contains("err_hca=2"), "{err}");
        }
        assert!(decode_legacy_rail_probe_result(&vec![0u8; 8192], RoceSeqAbi::V16U64).is_err());
        assert!(is_ungated_allgather_probe_args(&[
            0u64.to_ne_bytes().to_vec(),
            100u32.to_ne_bytes().to_vec(),
        ]));
        assert!(!is_ungated_allgather_probe_args(&[
            0x1000u64.to_ne_bytes().to_vec(),
            100u32.to_ne_bytes().to_vec(),
        ]));
    }
}
