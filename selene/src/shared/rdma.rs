/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! RDMA handshake and libibverbs device, memory-registration and queue-pair lifecycle
//! (experimental).
use std::io;
#[cfg(any(feature = "rdma", test))]
use std::net::IpAddr;

/// Version, qpn, psn, gid, lid, staging rkey and base address.
pub const HANDSHAKE_BYTES: usize = 4 + 4 + 4 + 16 + 2 + 4 + 8;
pub const HANDSHAKE_VERSION: u32 = 2;

/// One end of a queue pair and the registered memory the other end may address.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Handshake {
    pub qpn: u32,
    pub psn: u32,
    pub gid: [u8; 16],
    pub lid: u16,
    pub rkey_staging: u32,
    pub staging_base: u64,
}

impl Handshake {
    pub fn encode(&self) -> [u8; HANDSHAKE_BYTES] {
        let mut out = [0u8; HANDSHAKE_BYTES];
        let mut at = 0;
        let mut put = |bytes: &[u8]| {
            out[at..at + bytes.len()].copy_from_slice(bytes);
            at += bytes.len();
        };
        put(&HANDSHAKE_VERSION.to_le_bytes());
        put(&self.qpn.to_le_bytes());
        put(&self.psn.to_le_bytes());
        put(&self.gid);
        put(&self.lid.to_le_bytes());
        put(&self.rkey_staging.to_le_bytes());
        put(&self.staging_base.to_le_bytes());
        out
    }

    pub fn decode(bytes: &[u8]) -> io::Result<Self> {
        if bytes.len() != HANDSHAKE_BYTES {
            return Err(invalid("an RDMA handshake has the wrong length"));
        }
        if u32::from_le_bytes(bytes[0..4].try_into().unwrap()) != HANDSHAKE_VERSION {
            return Err(invalid("an unsupported RDMA handshake version"));
        }
        let mut gid = [0u8; 16];
        gid.copy_from_slice(&bytes[12..28]);
        Ok(Self {
            qpn: u32::from_le_bytes(bytes[4..8].try_into().unwrap()),
            psn: u32::from_le_bytes(bytes[8..12].try_into().unwrap()),
            gid,
            lid: u16::from_le_bytes(bytes[28..30].try_into().unwrap()),
            rkey_staging: u32::from_le_bytes(bytes[30..34].try_into().unwrap()),
            staging_base: u64::from_le_bytes(bytes[34..42].try_into().unwrap()),
        })
    }
}

fn invalid(message: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message.to_string())
}

#[cfg(any(feature = "rdma", test))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct GidEntry {
    device: usize,
    port: u8,
    gid_index: u32,
    gid: [u8; 16],
    roce_v2: bool,
    lid: u16,
}

#[cfg(any(feature = "rdma", test))]
fn no_gid(local_address: IpAddr) -> io::Error {
    invalid(&format!(
        "no RDMA device has a RoCE v2 GID for {local_address}; RDMA needs the data connection on a RoCE interface"
    ))
}

#[cfg(any(feature = "rdma", test))]
fn select_gid(local_address: IpAddr, entries: &[GidEntry]) -> io::Result<GidEntry> {
    let gid = match local_address {
        IpAddr::V4(address) => address.to_ipv6_mapped().octets(),
        IpAddr::V6(address) => address.octets(),
    };
    entries
        .iter()
        .find(|entry| entry.roce_v2 && entry.gid == gid)
        .copied()
        .ok_or_else(|| no_gid(local_address))
}

#[cfg(feature = "rdma")]
mod verbs {
    use super::*;
    pub use ibverbs_sys as ffi;
    use std::{ffi::CStr, mem, ptr, sync::Arc};

    const PSN: u32 = 0x1234_5678;
    /// RoCE path MTUs in bytes, with their libibverbs values.
    static MTUS: [(u32, ffi::ibv_mtu); 5] = [
        (256, ffi::IBV_MTU_256),
        (512, ffi::IBV_MTU_512),
        (1024, ffi::IBV_MTU_1024),
        (2048, ffi::IBV_MTU_2048),
        (4096, ffi::IBV_MTU_4096),
    ];
    /// Work requests chained per post call.
    const POST_BATCH: usize = 16;
    /// Completions taken per poll call.
    const POLL_BATCH: usize = 32;

    /// Whether `bytes` is a RoCE path MTU: 256, 512, 1024, 2048 or 4096.
    pub fn valid_mtu(bytes: u32) -> bool {
        MTUS.iter().any(|&(size, _)| size == bytes)
    }

    /// Queue-pair limits of a device and the active MTU of its selected port, read at open.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct Limits {
        /// The port's active path MTU in bytes; `None` for a value outside the RoCE MTUs.
        pub mtu: Option<u32>,
        /// RDMA READs one queue pair may have in flight as requester (`max_qp_init_rd_atom`).
        pub initiator_depth: u8,
        /// RDMA READs one queue pair may serve concurrently as responder (`max_qp_rd_atom`).
        pub responder_depth: u8,
        /// Work requests one queue pair may hold (`max_qp_wr`).
        pub max_wr: u32,
    }

    impl Limits {
        /// The port's active path MTU in bytes, or an error for a port whose MTU is outside
        /// the RoCE MTUs.
        pub fn active_mtu(&self) -> io::Result<u32> {
            self.mtu.ok_or_else(|| {
                io::Error::new(io::ErrorKind::InvalidData, "the RoCE port reports no supported active MTU")
            })
        }
    }

    fn depth(value: i32) -> u8 {
        value.clamp(1, i32::from(u8::MAX)) as u8
    }

    /// An active device and its protection domain.
    pub struct Device {
        pub context: *mut ffi::ibv_context,
        pub pd: *mut ffi::ibv_pd,
        port: u8,
        lid: u16,
        gid: [u8; 16],
        /// The kernel rebuilds the GID table when the interface or its address changes;
        /// [`Device::refresh`] finds the address again.
        gid_index: std::sync::atomic::AtomicU32,
        limits: Limits,
        name: String,
    }

    // SAFETY: libibverbs handles allow concurrent use and stay live until the last owner drops.
    unsafe impl Send for Device {}
    // SAFETY: the handles are immutable after open.
    unsafe impl Sync for Device {}

    impl Device {
        pub fn open(local_address: IpAddr) -> io::Result<Arc<Self>> {
            let mut count = 0;
            // SAFETY: libibverbs owns the returned list until it is freed below.
            let list = unsafe { ffi::ibv_get_device_list(&mut count) };
            if list.is_null() {
                return Err(io::Error::last_os_error());
            }
            let result = (|| {
                for index in 0..count as usize {
                    // SAFETY: the list has `count` entries.
                    let device = unsafe { *list.add(index) };
                    if device.is_null() {
                        continue;
                    }
                    // SAFETY: device belongs to the live libibverbs list.
                    let context = unsafe { ffi::ibv_open_device(device) };
                    if context.is_null() {
                        continue;
                    }
                    let mut attr = ffi::ibv_device_attr::default();
                    // SAFETY: the context is open and attr is writable.
                    let status = unsafe { ffi::ibv_query_device(context, &mut attr) };
                    let mut entries = Vec::new();
                    let mut mtus = Vec::new();
                    if status == 0 {
                        for port in 1..=attr.phys_port_cnt {
                            let mut attr = ffi::ibv_port_attr::default();
                            // SAFETY: the compat cast matches libibverbs' inline wrapper.
                            let status = unsafe {
                                ffi::ibv_query_port(
                                    context,
                                    port,
                                    &mut attr as *mut ffi::ibv_port_attr
                                        as *mut ffi::_compat_ibv_port_attr,
                                )
                            };
                            if status != 0 || attr.state != ffi::ibv_port_state::IBV_PORT_ACTIVE {
                                continue;
                            }
                            mtus.push((port, attr.active_mtu));
                            for gid_index in 0..attr.gid_tbl_len as u32 {
                                let mut entry = unsafe { std::mem::zeroed::<ffi::ibv_gid_entry>() };
                                // SAFETY: context is open and entry has the supplied size.
                                let status = unsafe {
                                    ffi::_ibv_query_gid_ex(
                                        context,
                                        u32::from(port),
                                        gid_index,
                                        &mut entry,
                                        0,
                                        std::mem::size_of::<ffi::ibv_gid_entry>(),
                                    )
                                };
                                if status == 0 {
                                    entries.push(GidEntry {
                                        device: index,
                                        port,
                                        gid_index,
                                        // SAFETY: libibverbs filled the union.
                                        gid: unsafe { entry.gid.raw },
                                        roce_v2: entry.gid_type == ffi::IBV_GID_TYPE_ROCE_V2,
                                        lid: attr.lid,
                                    });
                                }
                            }
                        }
                    }
                    if let Ok(entry) = select_gid(local_address, &entries) {
                        // SAFETY: the context is open.
                        let pd = unsafe { ffi::ibv_alloc_pd(context) };
                        if pd.is_null() {
                            let error = io::Error::last_os_error();
                            unsafe { ffi::ibv_close_device(context) };
                            return Err(error);
                        }
                        let mtu = mtus
                            .iter()
                            .find(|&&(port, _)| port == entry.port)
                            .and_then(|&(_, mtu)| MTUS.iter().find(|&&(_, value)| value == mtu))
                            .map(|&(bytes, _)| bytes);
                        // SAFETY: the device belongs to the live list; libibverbs owns its name.
                        let name = unsafe { CStr::from_ptr(ffi::ibv_get_device_name(device)) }
                            .to_string_lossy()
                            .into_owned();
                        return Ok(Arc::new(Self {
                            context,
                            pd,
                            port: entry.port,
                            lid: entry.lid,
                            gid: entry.gid,
                            gid_index: std::sync::atomic::AtomicU32::new(entry.gid_index),
                            limits: Limits {
                                mtu,
                                initiator_depth: depth(attr.max_qp_init_rd_atom),
                                responder_depth: depth(attr.max_qp_rd_atom),
                                max_wr: attr.max_qp_wr.max(1) as u32,
                            },
                            name,
                        }));
                    }
                    // SAFETY: no PD or registration uses this context.
                    unsafe { ffi::ibv_close_device(context) };
                }
                Err(no_gid(local_address))
            })();
            // SAFETY: all contexts were opened before freeing the list.
            unsafe { ffi::ibv_free_device_list(list) };
            result
        }
    }

    impl Device {
        pub fn limits(&self) -> Limits {
            self.limits
        }

        /// The libibverbs device name, such as `mlx5_0` or `rxe0`.
        pub fn name(&self) -> &str {
            &self.name
        }

        /// Look the selected address up in the port's GID table again. Fails while the port
        /// is down or no longer holds the address.
        pub fn refresh(&self) -> io::Result<()> {
            let mut attr = ffi::ibv_port_attr::default();
            // SAFETY: the compat cast matches libibverbs' inline wrapper; the context is open.
            let status = unsafe {
                ffi::ibv_query_port(
                    self.context,
                    self.port,
                    &mut attr as *mut ffi::ibv_port_attr as *mut ffi::_compat_ibv_port_attr,
                )
            };
            if status != 0 {
                return Err(io::Error::from_raw_os_error(status));
            }
            if attr.state != ffi::ibv_port_state::IBV_PORT_ACTIVE {
                return Err(io::Error::other("the RDMA port is not active"));
            }
            for gid_index in 0..attr.gid_tbl_len.max(0) as u32 {
                let mut entry = unsafe { std::mem::zeroed::<ffi::ibv_gid_entry>() };
                // SAFETY: the context is open and entry has the supplied size.
                let status = unsafe {
                    ffi::_ibv_query_gid_ex(
                        self.context,
                        u32::from(self.port),
                        gid_index,
                        &mut entry,
                        0,
                        std::mem::size_of::<ffi::ibv_gid_entry>(),
                    )
                };
                // SAFETY: libibverbs filled the union.
                if status == 0
                    && entry.gid_type == ffi::IBV_GID_TYPE_ROCE_V2
                    && unsafe { entry.gid.raw } == self.gid
                {
                    self.gid_index
                        .store(gid_index, std::sync::atomic::Ordering::Release);
                    return Ok(());
                }
            }
            Err(io::Error::other("the RDMA port no longer holds the address's GID"))
        }
    }

    impl Drop for Device {
        fn drop(&mut self) {
            // SAFETY: registrations and pairs release their handles before their device owner.
            unsafe {
                ffi::ibv_dealloc_pd(self.pd);
                ffi::ibv_close_device(self.context);
            }
        }
    }

    /// A memory range registered with a device's protection domain. It keeps the device open,
    /// and its owner keeps the memory mapped until it drops.
    pub struct Region {
        mr: *mut ffi::ibv_mr,
        _device: Arc<Device>,
    }

    // SAFETY: the registration is immutable after creation and released once.
    unsafe impl Send for Region {}
    // SAFETY: as above.
    unsafe impl Sync for Region {}

    impl Region {
        /// Register `address..address + len` with `access` (`ibv_access_flags`).
        ///
        /// # Safety
        /// The range must stay mapped, and writable when `access` permits writes, until the
        /// returned region drops.
        pub unsafe fn register(
            device: &Arc<Device>,
            address: *const u8,
            len: usize,
            access: u32,
        ) -> io::Result<Self> {
            if len == 0 || address.is_null() {
                return Err(invalid("an RDMA registration needs a nonempty mapped range"));
            }
            // SAFETY: the caller keeps the range mapped for this registration.
            let mr = unsafe { ffi::ibv_reg_mr(device.pd, address as *mut _, len, access as i32) };
            if mr.is_null() {
                return Err(io::Error::last_os_error());
            }
            Ok(Self {
                mr,
                _device: device.clone(),
            })
        }

        pub fn address(&self) -> u64 {
            // SAFETY: the registration is live.
            unsafe { (*self.mr).addr as u64 }
        }

        pub fn len(&self) -> usize {
            // SAFETY: as above.
            unsafe { (*self.mr).length }
        }

        pub fn is_empty(&self) -> bool {
            self.len() == 0
        }

        pub fn lkey(&self) -> u32 {
            // SAFETY: as above.
            unsafe { (*self.mr).lkey }
        }

        pub fn rkey(&self) -> u32 {
            // SAFETY: as above.
            unsafe { (*self.mr).rkey }
        }
    }

    impl Drop for Region {
        fn drop(&mut self) {
            // SAFETY: the registration is live and released once, before its device.
            unsafe { ffi::ibv_dereg_mr(self.mr) };
        }
    }

    /// Path MTU and RDMA READ depths of a connection: `max_rd_atomic` READs this end may have
    /// in flight, `max_dest_rd_atomic` it serves for the peer.
    #[derive(Clone, Copy, Debug)]
    pub struct Path {
        /// Path MTU in bytes; [`valid_mtu`] lists the accepted values.
        pub mtu: u32,
        pub max_rd_atomic: u8,
        pub max_dest_rd_atomic: u8,
    }

    impl Default for Path {
        /// The pool's RDMA WRITE channel: a 1024-byte MTU and one READ each way.
        fn default() -> Self {
            Self {
                mtu: 1024,
                max_rd_atomic: 1,
                max_dest_rd_atomic: 1,
            }
        }
    }

    /// One RDMA READ: `length` bytes at `remote` under the peer's `rkey`, into `local` under
    /// `lkey`.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct Read {
        pub local: u64,
        pub lkey: u32,
        pub remote: u64,
        pub rkey: u32,
        pub length: u32,
    }

    /// A failed work completion: its libibverbs status and the provider's syndrome.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct Failed {
        pub status: ffi::ibv_wc_status::Type,
        pub vendor: u32,
    }

    /// A queue pair for one transfer, in INIT until connected.
    pub struct Qp {
        pub cq: *mut ffi::ibv_cq,
        pub qp: *mut ffi::ibv_qp,
        device: Arc<Device>,
    }

    // SAFETY: a pair is moved into one task and used there.
    unsafe impl Send for Qp {}
    // SAFETY: its methods take `&self` and libibverbs allows concurrent use of a queue pair.
    unsafe impl Sync for Qp {}

    impl Qp {
        pub fn new(
            device: &Arc<Device>,
            send_wr: u32,
            cq_entries: i32,
            access: u32,
        ) -> io::Result<Self> {
            // SAFETY: the context is open; no completion channel is used.
            let cq = unsafe {
                ffi::ibv_create_cq(
                    device.context,
                    cq_entries,
                    ptr::null_mut(),
                    ptr::null_mut(),
                    0,
                )
            };
            if cq.is_null() {
                return Err(io::Error::last_os_error());
            }
            let mut init = ffi::ibv_qp_init_attr {
                send_cq: cq,
                recv_cq: cq,
                cap: ffi::ibv_qp_cap {
                    max_send_wr: send_wr,
                    max_recv_wr: 1,
                    max_send_sge: 1,
                    max_recv_sge: 1,
                    ..Default::default()
                },
                qp_type: ffi::ibv_qp_type::IBV_QPT_RC,
                sq_sig_all: 0,
                ..Default::default()
            };
            // SAFETY: the PD is live and `init` describes a valid RC queue pair.
            let qp = unsafe { ffi::ibv_create_qp(device.pd, &mut init) };
            if qp.is_null() {
                let error = io::Error::last_os_error();
                let mut pair = Self {
                    cq,
                    qp,
                    device: device.clone(),
                };
                let _ = pair.close();
                return Err(error);
            }
            let pair = Self {
                cq,
                qp,
                device: device.clone(),
            };
            let mut attr = ffi::ibv_qp_attr {
                qp_state: ffi::ibv_qp_state::IBV_QPS_INIT,
                pkey_index: 0,
                port_num: device.port,
                qp_access_flags: access,
                ..Default::default()
            };
            let mask = ffi::ibv_qp_attr_mask::IBV_QP_STATE.0
                | ffi::ibv_qp_attr_mask::IBV_QP_PKEY_INDEX.0
                | ffi::ibv_qp_attr_mask::IBV_QP_PORT.0
                | ffi::ibv_qp_attr_mask::IBV_QP_ACCESS_FLAGS.0;
            // SAFETY: the pair is in RESET and the attributes are valid for INIT.
            if unsafe { ffi::ibv_modify_qp(pair.qp, &mut attr, mask as i32) } != 0 {
                return Err(io::Error::last_os_error());
            }
            Ok(pair)
        }

        /// This end's description: the queue pair and the registered staging.
        pub fn handshake(&self, rkey_staging: u32, staging_base: u64) -> Handshake {
            Handshake {
                qpn: unsafe { (*self.qp).qp_num },
                psn: PSN,
                gid: self.device.gid,
                lid: self.device.lid,
                rkey_staging,
                staging_base,
            }
        }

        /// Bring the pair up against the manager's description.
        pub fn connect(&self, peer: &Handshake) -> io::Result<()> {
            self.connect_path(peer, Path::default())
        }

        /// Bring the pair up with an explicit path MTU and RDMA READ depths.
        pub fn connect_path(&self, peer: &Handshake, path: Path) -> io::Result<()> {
            let mtu = MTUS
                .iter()
                .find(|&&(bytes, _)| bytes == path.mtu)
                .map(|&(_, value)| value)
                .ok_or_else(|| invalid("a RoCE path MTU is 256, 512, 1024, 2048 or 4096 bytes"))?;
            let mut attr = ffi::ibv_qp_attr {
                qp_state: ffi::ibv_qp_state::IBV_QPS_RTR,
                path_mtu: mtu,
                dest_qp_num: peer.qpn,
                rq_psn: peer.psn,
                max_dest_rd_atomic: path.max_dest_rd_atomic,
                min_rnr_timer: 12,
                ah_attr: ffi::ibv_ah_attr {
                    dlid: peer.lid,
                    port_num: self.device.port,
                    is_global: u8::from(peer.gid != [0; 16]),
                    grh: ffi::ibv_global_route {
                        dgid: ffi::ibv_gid { raw: peer.gid },
                        sgid_index: self
                            .device
                            .gid_index
                            .load(std::sync::atomic::Ordering::Acquire)
                            as u8,
                        hop_limit: 64,
                        ..Default::default()
                    },
                    ..Default::default()
                },
                ..Default::default()
            };
            let mask = ffi::ibv_qp_attr_mask::IBV_QP_STATE.0
                | ffi::ibv_qp_attr_mask::IBV_QP_AV.0
                | ffi::ibv_qp_attr_mask::IBV_QP_PATH_MTU.0
                | ffi::ibv_qp_attr_mask::IBV_QP_DEST_QPN.0
                | ffi::ibv_qp_attr_mask::IBV_QP_RQ_PSN.0
                | ffi::ibv_qp_attr_mask::IBV_QP_MAX_DEST_RD_ATOMIC.0
                | ffi::ibv_qp_attr_mask::IBV_QP_MIN_RNR_TIMER.0;
            // SAFETY: the pair is in INIT and the RTR attributes are valid.
            if unsafe { ffi::ibv_modify_qp(self.qp, &mut attr, mask as i32) } != 0 {
                return Err(io::Error::last_os_error());
            }
            let mut attr = ffi::ibv_qp_attr {
                qp_state: ffi::ibv_qp_state::IBV_QPS_RTS,
                timeout: 14,
                retry_cnt: 7,
                rnr_retry: 7,
                sq_psn: PSN,
                max_rd_atomic: path.max_rd_atomic,
                ..Default::default()
            };
            let mask = ffi::ibv_qp_attr_mask::IBV_QP_STATE.0
                | ffi::ibv_qp_attr_mask::IBV_QP_TIMEOUT.0
                | ffi::ibv_qp_attr_mask::IBV_QP_RETRY_CNT.0
                | ffi::ibv_qp_attr_mask::IBV_QP_RNR_RETRY.0
                | ffi::ibv_qp_attr_mask::IBV_QP_SQ_PSN.0
                | ffi::ibv_qp_attr_mask::IBV_QP_MAX_QP_RD_ATOMIC.0;
            // SAFETY: the pair is in RTR and the RTS attributes are valid.
            if unsafe { ffi::ibv_modify_qp(self.qp, &mut attr, mask as i32) } != 0 {
                return Err(io::Error::last_os_error());
            }
            Ok(())
        }

        /// The RDMA READ depths the device granted the connected pair: READs this end may have
        /// in flight (`max_rd_atomic`) and READs it serves for the peer (`max_dest_rd_atomic`).
        pub fn read_depths(&self) -> io::Result<(u8, u8)> {
            let mut attr = ffi::ibv_qp_attr::default();
            let mut init = ffi::ibv_qp_init_attr::default();
            let mask = ffi::ibv_qp_attr_mask::IBV_QP_MAX_QP_RD_ATOMIC.0
                | ffi::ibv_qp_attr_mask::IBV_QP_MAX_DEST_RD_ATOMIC.0;
            // SAFETY: the queue pair is live and both outputs are writable.
            let status = unsafe { ffi::ibv_query_qp(self.qp, &mut attr, mask as i32, &mut init) };
            if status != 0 {
                return Err(io::Error::from_raw_os_error(status));
            }
            Ok((attr.max_rd_atomic, attr.max_dest_rd_atomic))
        }

        /// Post `reads` as signalled RDMA READs, chained [`POST_BATCH`] at a time. Returns how
        /// many the provider accepted, fewer than `reads` only together with the error; each
        /// accepted READ completes or flushes. The caller keeps the READs in flight within the
        /// send queue and the confirmed READ depth, and each destination registered under its
        /// `lkey` until the READ completes.
        pub fn post_reads(&self, reads: impl IntoIterator<Item = Read>) -> (usize, Option<io::Error>) {
            // SAFETY: the context is open.
            let Some(post) = (unsafe { (*self.device.context).ops.post_send }) else {
                return (0, Some(invalid("libibverbs has no post_send")));
            };
            let mut reads = reads.into_iter().peekable();
            let mut posted = 0;
            while reads.peek().is_some() {
                // SAFETY: work requests and scatter entries are plain C records for which
                // all-zero bytes are valid; each one posted is filled below.
                let mut wrs: [ffi::ibv_send_wr; POST_BATCH] = unsafe { mem::zeroed() };
                let mut sges: [ffi::ibv_sge; POST_BATCH] = unsafe { mem::zeroed() };
                let mut count = 0;
                for read in reads.by_ref().take(POST_BATCH) {
                    sges[count] = ffi::ibv_sge {
                        addr: read.local,
                        length: read.length,
                        lkey: read.lkey,
                    };
                    let wr = &mut wrs[count];
                    wr.wr_id = (posted + count) as u64;
                    wr.num_sge = 1;
                    wr.opcode = ffi::ibv_wr_opcode::IBV_WR_RDMA_READ;
                    wr.send_flags = ffi::ibv_send_flags::IBV_SEND_SIGNALED.0;
                    wr.wr.rdma = ffi::ibv_send_wr__bindgen_ty_2__bindgen_ty_1 {
                        remote_addr: read.remote,
                        rkey: read.rkey,
                    };
                    count += 1;
                }
                let (chain, entries) = (wrs.as_mut_ptr(), sges.as_mut_ptr());
                for index in 0..count {
                    // SAFETY: both arrays hold `count` filled entries. Providers copy a chain
                    // into the send queue during the post call, so the arrays need not
                    // outlive it.
                    unsafe {
                        (*chain.add(index)).sg_list = entries.add(index);
                        (*chain.add(index)).next = if index + 1 < count {
                            chain.add(index + 1)
                        } else {
                            ptr::null_mut()
                        };
                    }
                }
                let mut bad: *mut ffi::ibv_send_wr = ptr::null_mut();
                // SAFETY: the pair is connected and the caller keeps every destination
                // registered under its `lkey` until completion.
                let status = unsafe { post(self.qp, chain, &mut bad) };
                if status != 0 {
                    // The provider accepted the requests before the first rejected one.
                    let accepted = if bad.is_null() {
                        0
                    } else {
                        // SAFETY: `bad` points into the posted chain.
                        unsafe { bad.offset_from(chain) }.clamp(0, count as isize) as usize
                    };
                    return (posted + accepted, Some(io::Error::from_raw_os_error(status)));
                }
                posted += count;
            }
            (posted, None)
        }

        /// Take up to [`POLL_BATCH`] completions from the pair's completion queue. Returns how
        /// many were taken and the first that failed.
        pub fn poll(&self) -> io::Result<(usize, Option<Failed>)> {
            // SAFETY: work completions are plain C records for which all-zero bytes are valid.
            let mut completions: [ffi::ibv_wc; POLL_BATCH] = unsafe { mem::zeroed() };
            // SAFETY: the context is open, the completion queue is live, and `completions`
            // holds POLL_BATCH entries.
            let count = unsafe {
                let poll = (*self.device.context)
                    .ops
                    .poll_cq
                    .ok_or_else(|| invalid("libibverbs has no poll_cq"))?;
                poll(self.cq, POLL_BATCH as i32, completions.as_mut_ptr())
            };
            if count < 0 {
                return Err(io::Error::other("polling the RDMA completion queue failed"));
            }
            let count = count as usize;
            let failed = completions[..count]
                .iter()
                .find_map(|completion| completion.error())
                .map(|(status, vendor)| Failed { status, vendor });
            Ok((count, failed))
        }

        /// Move the pair to ERR, so every posted request completes, normally or flushed.
        pub fn to_error(&self) -> io::Result<()> {
            let mut attr = ffi::ibv_qp_attr {
                qp_state: ffi::ibv_qp_state::IBV_QPS_ERR,
                ..Default::default()
            };
            // SAFETY: the QP is live and owned by this pair.
            let status = unsafe {
                ffi::ibv_modify_qp(
                    self.qp,
                    &mut attr,
                    ffi::ibv_qp_attr_mask::IBV_QP_STATE.0 as i32,
                )
            };
            if status != 0 {
                return Err(io::Error::from_raw_os_error(status));
            }
            Ok(())
        }
    }

    impl Qp {
        /// Destroy the QP before its credited slots can be reused.
        pub fn close(&mut self) -> io::Result<()> {
            if !self.qp.is_null() {
                self.to_error()?;
                // SAFETY: owned here; success fences all remote access through this QP.
                let status = unsafe { ffi::ibv_destroy_qp(self.qp) };
                if status != 0 {
                    return Err(io::Error::from_raw_os_error(status));
                }
                self.qp = ptr::null_mut();
            }
            if !self.cq.is_null() {
                // SAFETY: its QP has been destroyed.
                let status = unsafe { ffi::ibv_destroy_cq(self.cq) };
                if status != 0 {
                    return Err(io::Error::from_raw_os_error(status));
                }
                self.cq = ptr::null_mut();
            }
            Ok(())
        }
    }

    impl Drop for Qp {
        fn drop(&mut self) {
            if let Err(error) = self.close() {
                eprintln!("warning: quarantining an unfenced RDMA pair: {error}");
                std::mem::forget(self.device.clone());
            }
        }
    }
}

/// A local address whose interface has an active RoCE v2 GID, for RDMA tests of this crate
/// and its dependents; `None` on a host without one.
#[cfg(all(feature = "rdma", feature = "test-support"))]
pub fn test_address() -> Option<IpAddr> {
    use std::ptr;
    let mut interfaces = ptr::null_mut();
    // SAFETY: getifaddrs initializes a list released below.
    if unsafe { libc::getifaddrs(&mut interfaces) } != 0 {
        return None;
    }
    let mut current = interfaces;
    let mut found = None;
    while !current.is_null() {
        // SAFETY: current belongs to the live getifaddrs list.
        let interface = unsafe { &*current };
        let address = interface.ifa_addr;
        if !address.is_null() {
            // SAFETY: the family determines the sockaddr layout.
            let ip = unsafe {
                match i32::from((*address).sa_family) {
                    libc::AF_INET => Some(IpAddr::V4(std::net::Ipv4Addr::from(
                        (*(address as *const libc::sockaddr_in))
                            .sin_addr
                            .s_addr
                            .to_ne_bytes(),
                    ))),
                    libc::AF_INET6 => Some(IpAddr::V6(std::net::Ipv6Addr::from(
                        (*(address as *const libc::sockaddr_in6)).sin6_addr.s6_addr,
                    ))),
                    _ => None,
                }
            };
            // A link-local IPv6 address cannot be bound without its scope id.
            let bindable =
                |ip: &IpAddr| !matches!(ip, IpAddr::V6(v6) if v6.is_unicast_link_local());
            if let Some(ip) = ip.filter(bindable)
                && Device::open(ip).is_ok()
            {
                found = Some(ip);
                break;
            }
        }
        current = interface.ifa_next;
    }
    // SAFETY: the list was allocated by getifaddrs and is no longer used.
    unsafe { libc::freeifaddrs(interfaces) };
    found
}

#[cfg(feature = "rdma")]
pub use verbs::{Device, Failed, Limits, Path, Qp, Read, Region, ffi, valid_mtu};
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gid_selection_follows_the_local_address_across_devices_and_ports() {
        let ipv4: IpAddr = "172.16.1.6".parse().unwrap();
        let ipv6: IpAddr = "2001:db8::6".parse().unwrap();
        let mapped = "::ffff:172.16.1.6"
            .parse::<std::net::Ipv6Addr>()
            .unwrap()
            .octets();
        let entries = [
            GidEntry {
                device: 0,
                port: 1,
                gid_index: 0,
                gid: mapped,
                roce_v2: false,
                lid: 0,
            },
            GidEntry {
                device: 0,
                port: 1,
                gid_index: 1,
                gid: "2001:db8::6"
                    .parse::<std::net::Ipv6Addr>()
                    .unwrap()
                    .octets(),
                roce_v2: true,
                lid: 0,
            },
            GidEntry {
                device: 1,
                port: 2,
                gid_index: 3,
                gid: mapped,
                roce_v2: true,
                lid: 0,
            },
        ];
        assert_eq!(select_gid(ipv4, &entries).unwrap(), entries[2]);
        assert_eq!(select_gid(ipv6, &entries).unwrap(), entries[1]);
        assert_eq!(
            select_gid("::ffff:172.16.1.6".parse().unwrap(), &entries).unwrap(),
            entries[2]
        );
        let error = select_gid(ipv4, &entries[..2]).unwrap_err();
        assert_eq!(
            error.to_string(),
            "no RDMA device has a RoCE v2 GID for 172.16.1.6; RDMA needs the data connection on a RoCE interface"
        );
        assert!(select_gid("172.16.1.7".parse().unwrap(), &entries).is_err());
    }

    #[test]
    fn a_handshake_round_trips_and_refuses_the_wrong_length_or_version() {
        let value = Handshake {
            qpn: 17,
            psn: 0x1234_5678,
            gid: [0xab; 16],
            lid: 0x0102,
            rkey_staging: 0x3333_4444,
            staging_base: 0x7f00_1000_0000,
        };
        let bytes = value.encode();
        assert_eq!(Handshake::decode(&bytes).unwrap(), value);
        assert!(Handshake::decode(&bytes[..HANDSHAKE_BYTES - 1]).is_err());
        let mut other = bytes;
        other[..4].copy_from_slice(&1u32.to_le_bytes());
        assert!(Handshake::decode(&other).is_err());
    }
}
