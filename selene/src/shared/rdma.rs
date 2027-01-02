/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! RDMA handshake and libibverbs device and queue-pair lifecycle (experimental).
use std::{io, net::IpAddr};

/// Converts an IP address to its canonical 16-byte RoCE v2 GID representation
/// (`::ffff:a.b.c.d` for IPv4, exact 16 octets for IPv6).
pub fn ip_to_gid(address: IpAddr) -> [u8; 16] {
    match address.to_canonical() {
        IpAddr::V4(v4) => v4.to_ipv6_mapped().octets(),
        IpAddr::V6(v6) => v6.octets(),
    }
}

/// Verifies that `gid` matches the TCP peer address `peer_ip` in canonical RoCE v2 form.
pub fn verify_peer_gid(gid: [u8; 16], peer_ip: IpAddr) -> io::Result<()> {
    if gid != ip_to_gid(peer_ip) {
        return Err(invalid(
            "RDMA peer GID does not match the data connection peer address",
        ));
    }
    Ok(())
}

/// Generates a cryptographically random 24-bit initial Packet Sequence Number.
pub fn random_psn() -> io::Result<u32> {
    let bytes = crate::shared::identity::random_bytes::<4>()?;
    Ok(u32::from_le_bytes(bytes) & 0x00ff_ffff)
}

/// Version, qpn, psn, gid, lid, staging rkey, base address, and responder RDMA READ depth.
pub const HANDSHAKE_BYTES: usize = 4 + 4 + 4 + 16 + 2 + 4 + 8 + 1;
pub const HANDSHAKE_VERSION: u32 = 3;
/// Target outstanding RDMA READ/atomic operations per QP, clamped to device limits.
pub const TARGET_RD_ATOMIC: u8 = 16;

#[cfg(any(feature = "rdma", test))]
fn clamp_rd_atomic(hw_limit: i32) -> u8 {
    hw_limit.clamp(0, i32::from(TARGET_RD_ATOMIC)) as u8
}

/// Negotiate a QP's initiator `max_rd_atomic` so it never exceeds either the local HCA's
/// initiator limit or the peer QP's advertised `max_dest_rd_atomic` responder limit.
#[cfg(any(feature = "rdma", test))]
pub fn negotiated_rd_atomic(local_init_limit: u8, peer_dest_limit: u8) -> u8 {
    local_init_limit.min(peer_dest_limit)
}

/// One end of a queue pair and the registered memory the other end may address.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Handshake {
    pub qpn: u32,
    pub psn: u32,
    pub gid: [u8; 16],
    pub lid: u16,
    pub rkey_staging: u32,
    pub staging_base: u64,
    /// Maximum incoming RDMA READ/atomic operations this QP accepts as responder (`0` when this
    /// end does not grant remote-read access, such as the manager).
    pub max_dest_rd_atomic: u8,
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
        put(&[self.max_dest_rd_atomic]);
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
            max_dest_rd_atomic: bytes[42],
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
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct SelectedGid {
    #[cfg_attr(not(test), allow(dead_code))]
    device: usize,
    port: u8,
    gid_index: u8,
    gid: [u8; 16],
    lid: u16,
}

#[cfg(any(feature = "rdma", test))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum GidSelection {
    Selected(SelectedGid),
    OutOfRange(u32),
    Missing,
}

#[cfg(any(feature = "rdma", test))]
fn gid_index_out_of_range(local_address: IpAddr, gid_index: u32) -> io::Error {
    invalid(&format!(
        "RoCE v2 GID for {local_address} has index {gid_index}, which exceeds libibverbs sgid_index limit {}",
        u8::MAX
    ))
}

#[cfg(any(feature = "rdma", test))]
fn find_gid(local_address: IpAddr, entries: &[GidEntry]) -> GidSelection {
    let gid = ip_to_gid(local_address);
    let mut out_of_range = None;
    for entry in entries {
        if !entry.roce_v2 || entry.gid != gid {
            continue;
        }
        if let Ok(gid_index) = u8::try_from(entry.gid_index) {
            return GidSelection::Selected(SelectedGid {
                device: entry.device,
                port: entry.port,
                gid_index,
                gid: entry.gid,
                lid: entry.lid,
            });
        }
        out_of_range.get_or_insert(entry.gid_index);
    }
    match out_of_range {
        Some(gid_index) => GidSelection::OutOfRange(gid_index),
        None => GidSelection::Missing,
    }
}

#[cfg(test)]
fn select_gid(local_address: IpAddr, entries: &[GidEntry]) -> io::Result<SelectedGid> {
    match find_gid(local_address, entries) {
        GidSelection::Selected(selected) => Ok(selected),
        GidSelection::OutOfRange(gid_index) => Err(gid_index_out_of_range(local_address, gid_index)),
        GidSelection::Missing => Err(no_gid(local_address)),
    }
}

#[cfg(feature = "rdma")]
mod verbs {
    use super::*;
    pub use ibverbs_sys as ffi;
    use std::{ptr, sync::Arc};

    /// An active device and its protection domain.
    pub struct Device {
        pub context: *mut ffi::ibv_context,
        pub pd: *mut ffi::ibv_pd,
        port: u8,
        lid: u16,
        gid: [u8; 16],
        gid_index: u8,
        max_qp_wr: u32,
        max_qp_rd_atom: u8,
        max_qp_init_rd_atom: u8,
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
                let mut out_of_range_error = None;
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
                            for gid_index in 0..u32::try_from(attr.gid_tbl_len).unwrap_or(0) {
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
                    match find_gid(local_address, &entries) {
                        GidSelection::Selected(entry) => {
                            // SAFETY: the context is open.
                            let pd = unsafe { ffi::ibv_alloc_pd(context) };
                            if pd.is_null() {
                                let error = io::Error::last_os_error();
                                unsafe { ffi::ibv_close_device(context) };
                                return Err(error);
                            }
                            return Ok(Arc::new(Self {
                                context,
                                pd,
                                port: entry.port,
                                lid: entry.lid,
                                gid: entry.gid,
                                gid_index: entry.gid_index,
                                max_qp_wr: u32::try_from(attr.max_qp_wr).unwrap_or(1).max(1),
                                max_qp_rd_atom: clamp_rd_atomic(attr.max_qp_rd_atom),
                                max_qp_init_rd_atom: clamp_rd_atomic(attr.max_qp_init_rd_atom),
                            }));
                        }
                        GidSelection::OutOfRange(gid_index) => {
                            out_of_range_error.get_or_insert(gid_index);
                        }
                        GidSelection::Missing => {}
                    }
                    // SAFETY: no PD or registration uses this context.
                    unsafe { ffi::ibv_close_device(context) };
                }
                Err(match out_of_range_error {
                    Some(gid_index) => gid_index_out_of_range(local_address, gid_index),
                    None => no_gid(local_address),
                })
            })();
            // SAFETY: all contexts were opened before freeing the list.
            unsafe { ffi::ibv_free_device_list(list) };
            result
        }

        pub fn max_qp_wr(&self) -> u32 {
            self.max_qp_wr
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

    /// A queue pair for one transfer, in INIT until connected.
    pub struct Qp {
        pub cq: *mut ffi::ibv_cq,
        pub qp: *mut ffi::ibv_qp,
        psn: u32,
        max_dest_rd_atomic: u8,
        device: Arc<Device>,
    }

    // SAFETY: a pair is moved into one task and used there.
    unsafe impl Send for Qp {}
    // SAFETY: its methods take `&self` and libibverbs allows concurrent use of a queue pair.
    unsafe impl Sync for Qp {}

    /// Destroy uninitialized handles created inside `Qp::new` without attempting
    /// an illegal `IBV_QPS_RESET -> IBV_QPS_ERR` transition.
    fn destroy_reset_handles(
        device: &Arc<Device>,
        qp: *mut ffi::ibv_qp,
        cq: *mut ffi::ibv_cq,
    ) {
        let mut failed = false;
        if !qp.is_null() {
            // SAFETY: the QP is still in RESET and owned locally, so no remote peer
            // or posted work can reference it.
            let status = unsafe { ffi::ibv_destroy_qp(qp) };
            if status != 0 {
                eprintln!(
                    "warning: failed to destroy RESET RDMA pair: {}",
                    io::Error::from_raw_os_error(status)
                );
                failed = true;
            }
        }
        if !failed && !cq.is_null() {
            // SAFETY: no QP references this CQ.
            let status = unsafe { ffi::ibv_destroy_cq(cq) };
            if status != 0 {
                eprintln!(
                    "warning: failed to destroy RDMA completion queue: {}",
                    io::Error::from_raw_os_error(status)
                );
                failed = true;
            }
        }
        if failed {
            std::mem::forget(device.clone());
        }
    }

    impl Qp {
        pub fn new(
            device: &Arc<Device>,
            send_wr: u32,
            cq_entries: i32,
            access: u32,
        ) -> io::Result<Self> {
            let psn = random_psn()?;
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
                destroy_reset_handles(device, ptr::null_mut(), cq);
                return Err(error);
            }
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
            let status = unsafe { ffi::ibv_modify_qp(qp, &mut attr, mask as i32) };
            if status != 0 {
                destroy_reset_handles(device, qp, cq);
                return Err(io::Error::from_raw_os_error(status));
            }
            let max_dest_rd_atomic =
                if (access & ffi::ibv_access_flags::IBV_ACCESS_REMOTE_READ.0) != 0 {
                    device.max_qp_rd_atom
                } else {
                    0
                };
            Ok(Self {
                cq,
                qp,
                psn,
                max_dest_rd_atomic,
                device: device.clone(),
            })
        }

        /// This end's description: the queue pair and the registered staging.
        pub fn handshake(&self, rkey_staging: u32, staging_base: u64) -> Handshake {
            Handshake {
                qpn: unsafe { (*self.qp).qp_num },
                psn: self.psn,
                gid: self.device.gid,
                lid: self.device.lid,
                rkey_staging,
                staging_base,
                max_dest_rd_atomic: self.max_dest_rd_atomic,
            }
        }

        /// Negotiated initiator `max_rd_atomic` against `peer`'s responder limit.
        pub fn negotiated_max_rd_atomic(&self, peer: &Handshake) -> u8 {
            negotiated_rd_atomic(self.device.max_qp_init_rd_atom, peer.max_dest_rd_atomic)
        }

        /// Bring the pair up against the peer's description.
        pub fn connect(&self, peer: &Handshake) -> io::Result<()> {
            let max_rd_atomic = self.negotiated_max_rd_atomic(peer);
            let mut attr = ffi::ibv_qp_attr {
                qp_state: ffi::ibv_qp_state::IBV_QPS_RTR,
                path_mtu: ffi::IBV_MTU_1024,
                dest_qp_num: peer.qpn,
                rq_psn: peer.psn,
                max_dest_rd_atomic: self.max_dest_rd_atomic,
                min_rnr_timer: 12,
                ah_attr: ffi::ibv_ah_attr {
                    dlid: peer.lid,
                    port_num: self.device.port,
                    is_global: u8::from(peer.gid != [0; 16]),
                    grh: ffi::ibv_global_route {
                        dgid: ffi::ibv_gid { raw: peer.gid },
                        sgid_index: self.device.gid_index,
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
            let status = unsafe { ffi::ibv_modify_qp(self.qp, &mut attr, mask as i32) };
            if status != 0 {
                return Err(io::Error::from_raw_os_error(status));
            }
            let mut attr = ffi::ibv_qp_attr {
                qp_state: ffi::ibv_qp_state::IBV_QPS_RTS,
                timeout: 14,
                retry_cnt: 7,
                rnr_retry: 7,
                sq_psn: self.psn,
                max_rd_atomic,
                ..Default::default()
            };
            let mask = ffi::ibv_qp_attr_mask::IBV_QP_STATE.0
                | ffi::ibv_qp_attr_mask::IBV_QP_TIMEOUT.0
                | ffi::ibv_qp_attr_mask::IBV_QP_RETRY_CNT.0
                | ffi::ibv_qp_attr_mask::IBV_QP_RNR_RETRY.0
                | ffi::ibv_qp_attr_mask::IBV_QP_SQ_PSN.0
                | ffi::ibv_qp_attr_mask::IBV_QP_MAX_QP_RD_ATOMIC.0;
            // SAFETY: the pair is in RTR and the RTS attributes are valid.
            let status = unsafe { ffi::ibv_modify_qp(self.qp, &mut attr, mask as i32) };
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

#[cfg(feature = "rdma")]
pub use verbs::{Device, Qp, ffi};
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
        let selected_2 = SelectedGid {
            device: entries[2].device,
            port: entries[2].port,
            gid_index: entries[2].gid_index as u8,
            gid: entries[2].gid,
            lid: entries[2].lid,
        };
        let selected_1 = SelectedGid {
            device: entries[1].device,
            port: entries[1].port,
            gid_index: entries[1].gid_index as u8,
            gid: entries[1].gid,
            lid: entries[1].lid,
        };
        assert_eq!(select_gid(ipv4, &entries).unwrap(), selected_2);
        assert_eq!(select_gid(ipv6, &entries).unwrap(), selected_1);
        assert_eq!(
            select_gid("::ffff:172.16.1.6".parse().unwrap(), &entries).unwrap(),
            selected_2
        );
        let error = select_gid(ipv4, &entries[..2]).unwrap_err();
        assert_eq!(
            error.to_string(),
            "no RDMA device has a RoCE v2 GID for 172.16.1.6; RDMA needs the data connection on a RoCE interface"
        );
        assert!(select_gid("172.16.1.7".parse().unwrap(), &entries).is_err());
    }

    #[test]
    fn gid_selection_skips_and_rejects_indices_above_u8_max() {
        let ipv4: IpAddr = "172.16.1.6".parse().unwrap();
        let mapped = ip_to_gid(ipv4);
        let out_of_range = GidEntry {
            device: 0,
            port: 1,
            gid_index: u32::from(u8::MAX) + 1,
            gid: mapped,
            roce_v2: true,
            lid: 0,
        };
        let boundary = GidEntry {
            device: 0,
            port: 1,
            gid_index: u32::from(u8::MAX),
            gid: mapped,
            roce_v2: true,
            lid: 0,
        };

        let error = select_gid(ipv4, &[out_of_range]).unwrap_err();
        assert_eq!(error.kind(), io::ErrorKind::InvalidData);
        assert!(
            error.to_string().contains("exceeds libibverbs sgid_index limit"),
            "unexpected error: {error}"
        );

        assert_eq!(
            select_gid(ipv4, &[out_of_range, boundary]).unwrap(),
            SelectedGid {
                device: boundary.device,
                port: boundary.port,
                gid_index: u8::MAX,
                gid: boundary.gid,
                lid: boundary.lid,
            }
        );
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
            max_dest_rd_atomic: 16,
        };
        let bytes = value.encode();
        assert_eq!(bytes.len(), HANDSHAKE_BYTES);
        assert_eq!(Handshake::decode(&bytes).unwrap(), value);
        assert!(Handshake::decode(&bytes[..HANDSHAKE_BYTES - 1]).is_err());
        for old_version in [1u32, 2u32] {
            let mut other = bytes;
            other[..4].copy_from_slice(&old_version.to_le_bytes());
            assert!(Handshake::decode(&other).is_err());
        }
    }

    #[test]
    fn verify_peer_gid_rejects_mismatched_peer_ip_and_accepts_canonical_matches() {
        let v4: IpAddr = "10.0.0.42".parse().unwrap();
        let v4_mapped: IpAddr = "::ffff:10.0.0.42".parse().unwrap();
        let v4_gid = ip_to_gid(v4);
        assert!(verify_peer_gid(v4_gid, v4).is_ok());
        assert!(verify_peer_gid(v4_gid, v4_mapped).is_ok());
        assert!(verify_peer_gid(v4_gid, "10.0.0.43".parse().unwrap()).is_err());

        let v6: IpAddr = "2001:db8::42".parse().unwrap();
        let v6_gid = ip_to_gid(v6);
        assert!(verify_peer_gid(v6_gid, v6).is_ok());
        assert!(verify_peer_gid(v6_gid, "2001:db8::43".parse().unwrap()).is_err());
    }

    #[test]
    fn random_psn_returns_distinct_24_bit_values() {
        let first = random_psn().unwrap();
        let second = random_psn().unwrap();
        let third = random_psn().unwrap();
        assert!(first <= 0x00ff_ffff);
        assert!(second <= 0x00ff_ffff);
        assert!(third <= 0x00ff_ffff);
        assert!(first != second || second != third);
    }

    #[test]
    fn clamp_and_negotiate_rd_atomic_respects_local_and_peer_limits() {
        assert_eq!(clamp_rd_atomic(0), 0);
        assert_eq!(clamp_rd_atomic(-4), 0);
        assert_eq!(clamp_rd_atomic(4), 4);
        assert_eq!(
            clamp_rd_atomic(i32::from(TARGET_RD_ATOMIC)),
            TARGET_RD_ATOMIC
        );
        assert_eq!(clamp_rd_atomic(128), TARGET_RD_ATOMIC);

        // Heterogeneous NICs: initiator clamps to min(local_init, peer_dest).
        assert_eq!(negotiated_rd_atomic(16, 4), 4);
        assert_eq!(negotiated_rd_atomic(4, 16), 4);
        assert_eq!(negotiated_rd_atomic(16, 16), 16);
        // Peer that does not grant remote-read access (for example, the manager) yields 0.
        assert_eq!(negotiated_rd_atomic(16, 0), 0);
        assert_eq!(negotiated_rd_atomic(0, 16), 0);
    }
}
