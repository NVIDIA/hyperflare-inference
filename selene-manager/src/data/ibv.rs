/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Registered manager regions and signalled RDMA writes and reads (experimental).

use super::channel::{Pair, Rdma, RdmaSlice};
use super::{Region, invalid};
use crate::regions::LocalRegions;
use flare_selene::shared::rdma::{self, Handshake, Qp, ffi};
use std::{io, mem, net::IpAddr, ptr, sync::Arc};

/// Send-queue depth for pipelined multi-rank RDMA transfers, clamped to device limits.
const SEND_WR_DEPTH: u32 = 64;

/// One transfer's queue pair and the registrations it keeps alive.
pub struct LocalRdma {
    pair: Qp,
    device: Arc<Device>,
    peer: Option<Handshake>,
    max_send_wr: usize,
    max_rd_atomic: u8,
}

/// The device context, protection domain and both registered regions. Shared by every
/// queue pair made from it, and closed when the last of them is gone.
pub struct Device {
    /// Keeps the mappings alive while the memory regions refer to them.
    _regions: Arc<LocalRegions>,
    device: Arc<rdma::Device>,
    arena: *mut ffi::ibv_mr,
    staging: *mut ffi::ibv_mr,
}

// SAFETY: libibverbs objects may be used from any thread; the handles are never changed after
// `open` and are released once, when the last queue pair and the device itself are gone.
unsafe impl Send for Device {}
// SAFETY: as above.
unsafe impl Sync for Device {}

impl Device {
    /// Open the device matching the data listener address and register both regions.
    ///
    /// The device retains `regions` for its whole lifetime, so the mappings stay alive while the
    /// memory regions refer to them, and every bound is taken from the registered lengths rather
    /// than from a caller-supplied size.
    pub fn open(regions: Arc<LocalRegions>, local_address: IpAddr) -> io::Result<Arc<Self>> {
        let arena = regions.mapping(Region::Arena);
        let staging = regions.mapping(Region::Staging);
        if arena.1 == 0 || staging.1 == 0 || arena.0.is_null() || staging.0.is_null() {
            return Err(invalid("both RDMA regions must be mapped"));
        }
        let device = rdma::Device::open(local_address)?;
        let pd = device.pd;
        let access = ffi::ibv_access_flags::IBV_ACCESS_LOCAL_WRITE.0 as i32;
        // SAFETY: both ranges are mapped by `regions`, which this value retains.
        let arena_mr = unsafe { ffi::ibv_reg_mr(pd, arena.0.cast(), arena.1, access) };
        if arena_mr.is_null() {
            return Err(io::Error::last_os_error());
        }
        // SAFETY: as above for the staging range.
        let staging_mr = unsafe { ffi::ibv_reg_mr(pd, staging.0.cast(), staging.1, access) };
        if staging_mr.is_null() {
            let error = io::Error::last_os_error();
            release_mrs(arena_mr, ptr::null_mut());
            return Err(error);
        }
        Ok(Arc::new(Self {
            _regions: regions,
            device,
            arena: arena_mr,
            staging: staging_mr,
        }))
    }

    /// A queue pair for one transfer, in INIT.
    pub fn pair(self: &Arc<Self>) -> io::Result<LocalRdma> {
        let send_wr = self.device.max_qp_wr().clamp(1, SEND_WR_DEPTH);
        let cq_entries = (send_wr as i32).max(16);
        Ok(LocalRdma {
            pair: Qp::new(&self.device, send_wr, cq_entries, 0)?,
            device: self.clone(),
            peer: None,
            max_send_wr: send_wr as usize,
            max_rd_atomic: 0,
        })
    }
}

impl Rdma for Arc<Device> {
    fn pair(&self) -> io::Result<Box<dyn Pair>> {
        Ok(Box::new(Device::pair(self)?))
    }
}

fn ensure_open(qp: *mut ffi::ibv_qp, cq: *mut ffi::ibv_cq) -> io::Result<()> {
    if qp.is_null() || cq.is_null() {
        return Err(io::Error::new(
            io::ErrorKind::BrokenPipe,
            "RDMA pair is closed",
        ));
    }
    Ok(())
}

fn interpret_poll_result(
    rc: i32,
    completion_error: Option<(ffi::ibv_wc_status::Type, u32)>,
) -> io::Result<bool> {
    match rc {
        0 => Ok(false),
        1 => match completion_error {
            None => Ok(true),
            Some((status, vendor_err)) => Err(io::Error::other(format!(
                "RDMA work completion failed (status={status}, vendor_err={vendor_err:#x})"
            ))),
        },
        rc if rc < 0 => Err(io::Error::other(format!("ibv_poll_cq failed (rc={rc})"))),
        rc => Err(io::Error::other(format!(
            "ibv_poll_cq returned unexpected completion count {rc} for requested 1"
        ))),
    }
}

fn interpret_poll_completion(rc: i32, completion: &ffi::ibv_wc) -> io::Result<bool> {
    interpret_poll_result(rc, completion.error())
}

/// Link `count` initialized work requests and scatter-gather entries into a singly linked
/// libibverbs batch chain using raw base pointers only, avoiding intervening `&mut` reborrows
/// that would invalidate stored `sg_list` / `next` pointer provenance.
///
/// # Safety
/// `wrs_ptr` and `sges_ptr` must each point to at least `count > 0` valid, initialized elements
/// within single allocations that remain live and unaliased through `ibv_post_send`.
unsafe fn link_rdma_batch(
    wrs_ptr: *mut ffi::ibv_send_wr,
    sges_ptr: *mut ffi::ibv_sge,
    count: usize,
) {
    debug_assert!(count > 0);
    // Only the final WR in an RC batch requests a completion; its CQE proves every earlier
    // unsignalled WR in the batch has finished in order and released its send-queue entry.
    for index in 0..count {
        // SAFETY: `index < count`, and all pointers derive directly from `wrs_ptr`/`sges_ptr`.
        unsafe {
            let wr = wrs_ptr.add(index);
            (*wr).sg_list = sges_ptr.add(index);
            (*wr).next = if index + 1 < count {
                wrs_ptr.add(index + 1)
            } else {
                ptr::null_mut()
            };
            if index + 1 == count {
                (*wr).send_flags = ffi::ibv_send_flags::IBV_SEND_SIGNALED.0;
            }
        }
    }
}

impl LocalRdma {
    fn post_rdma_batch(
        &mut self,
        opcode: ffi::ibv_wr_opcode::Type,
        slices: &[RdmaSlice],
    ) -> io::Result<()> {
        ensure_open(self.pair.qp, self.pair.cq)?;
        let peer = self
            .peer
            .as_ref()
            .ok_or_else(|| invalid("RDMA pair is not connected"))?;
        if opcode == ffi::ibv_wr_opcode::IBV_WR_RDMA_READ && self.max_rd_atomic == 0 {
            return Err(invalid(
                "this RDMA pair does not support RDMA reads (negotiated max_rd_atomic == 0)",
            ));
        }
        if slices.is_empty() {
            return Err(invalid("RDMA batch must contain at least one slice"));
        }
        if slices.len() > self.max_send_wr {
            return Err(invalid(format!(
                "RDMA batch of {} slices exceeds QP send_wr capacity {}",
                slices.len(),
                self.max_send_wr
            )));
        }
        let mut sges = Vec::with_capacity(slices.len());
        let mut wrs = Vec::with_capacity(slices.len());
        for slice in slices {
            // Local packed windows and multi-rank gathered/scattered runs may carry arbitrary
            // byte lengths and byte offsets within the 4096-aligned remote staging slot validated
            // by the caller.
            if slice.len == 0 {
                return Err(invalid("RDMA range length must be non-zero"));
            }
            let mr = match slice.region {
                Region::Arena => self.device.arena,
                Region::Staging => self.device.staging,
            };
            // SAFETY: this pair retains the registration and its mappings.
            let mr = unsafe { &*mr };
            if slice
                .offset
                .checked_add(slice.len)
                .is_none_or(|end| end > mr.length as u64)
            {
                return Err(invalid("local range is outside the region"));
            }
            let addr = (mr.addr as u64)
                .checked_add(slice.offset)
                .ok_or_else(|| invalid("local address overflow"))?;
            addr.checked_add(slice.len)
                .ok_or_else(|| invalid("local address end overflow"))?;
            let remote_addr = peer
                .staging_base
                .checked_add(slice.remote_offset)
                .ok_or_else(|| invalid("remote address overflow"))?;
            remote_addr
                .checked_add(slice.len)
                .ok_or_else(|| invalid("remote address end overflow"))?;
            sges.push(ffi::ibv_sge {
                addr,
                length: u32::try_from(slice.len)
                    .map_err(|_| invalid("RDMA transfer is too large"))?,
                lkey: mr.lkey,
            });
            let mut wr = unsafe { mem::zeroed::<ffi::ibv_send_wr>() };
            wr.num_sge = 1;
            wr.opcode = opcode;
            wr.wr.rdma = ffi::ibv_send_wr__bindgen_ty_2__bindgen_ty_1 {
                remote_addr,
                rkey: peer.rkey_staging,
            };
            wrs.push(wr);
        }
        let count = wrs.len();
        let wrs_ptr = wrs.as_mut_ptr();
        let sges_ptr = sges.as_mut_ptr();
        let mut bad: *mut ffi::ibv_send_wr = ptr::null_mut();
        // SAFETY: `self.pair.qp` is live and RTS, `sges` and `wrs` stay alive and unborrowed
        // until after `post_send` returns, all `sg_list`/`next` pointers derive from
        // `wrs_ptr`/`sges_ptr`, and every SGE refers to registered memory.
        let errno = unsafe {
            link_rdma_batch(wrs_ptr, sges_ptr, count);
            let context = (*self.pair.qp)
                .context
                .as_ref()
                .ok_or_else(|| invalid("libibverbs QP has no device context"))?;
            let post_send = context
                .ops
                .post_send
                .ok_or_else(|| invalid("libibverbs has no post_send"))?;
            post_send(self.pair.qp, wrs_ptr, &mut bad)
        };
        if errno != 0 {
            return Err(io::Error::from_raw_os_error(errno));
        }
        Ok(())
    }
}

impl Pair for LocalRdma {
    fn max_batch(&self) -> usize {
        self.max_send_wr
    }

    fn handshake(&self) -> Vec<u8> {
        assert!(
            ensure_open(self.pair.qp, self.pair.cq).is_ok(),
            "RDMA pair is closed"
        );
        self.pair.handshake(0, 0).encode().to_vec()
    }

    fn connect(&mut self, peer: &[u8], peer_ip: IpAddr) -> io::Result<()> {
        ensure_open(self.pair.qp, self.pair.cq)?;
        let peer = Handshake::decode(peer)?;
        if peer.rkey_staging == 0 {
            return Err(invalid("the instance registered no staging"));
        }
        rdma::verify_peer_gid(peer.gid, peer_ip)?;
        let negotiated = self.pair.negotiated_max_rd_atomic(&peer);
        self.pair.connect(&peer)?;
        self.max_rd_atomic = negotiated;
        self.peer = Some(peer);
        Ok(())
    }

    fn write(
        &mut self,
        region: Region,
        offset: u64,
        len: u64,
        remote_offset: u64,
    ) -> io::Result<()> {
        self.write_batch(&[RdmaSlice {
            region,
            offset,
            len,
            remote_offset,
        }])
    }

    fn write_batch(&mut self, slices: &[RdmaSlice]) -> io::Result<()> {
        self.post_rdma_batch(ffi::ibv_wr_opcode::IBV_WR_RDMA_WRITE, slices)
    }

    fn read(
        &mut self,
        region: Region,
        offset: u64,
        len: u64,
        remote_offset: u64,
    ) -> io::Result<()> {
        self.read_batch(&[RdmaSlice {
            region,
            offset,
            len,
            remote_offset,
        }])
    }

    fn read_batch(&mut self, slices: &[RdmaSlice]) -> io::Result<()> {
        self.post_rdma_batch(ffi::ibv_wr_opcode::IBV_WR_RDMA_READ, slices)
    }

    fn poll_done(&mut self) -> io::Result<bool> {
        ensure_open(self.pair.qp, self.pair.cq)?;
        // SAFETY: `self.pair.qp` and `self.pair.cq` are non-null live handles until `close`.
        let poll = unsafe {
            (*self.pair.qp)
                .context
                .as_ref()
                .ok_or_else(|| invalid("libibverbs QP has no device context"))?
                .ops
                .poll_cq
        }
        .ok_or_else(|| invalid("libibverbs has no poll_cq"))?;
        let mut completion = ffi::ibv_wc::default();
        // SAFETY: the CQ is live and `completion` holds one entry.
        let rc = unsafe { poll(self.pair.cq, 1, &mut completion) };
        interpret_poll_completion(rc, &completion)
    }

    fn close(&mut self) -> io::Result<()> {
        self.peer = None;
        self.max_rd_atomic = 0;
        self.pair.close()
    }
}

impl Drop for LocalRdma {
    fn drop(&mut self) {
        if let Err(error) = self.close() {
            eprintln!("warning: quarantining an unfenced RDMA channel: {error}");
            mem::forget(self.device.clone());
        }
    }
}

impl Drop for Device {
    fn drop(&mut self) {
        release_mrs(self.arena, self.staging);
    }
}

fn release_mrs(arena: *mut ffi::ibv_mr, staging: *mut ffi::ibv_mr) {
    // SAFETY: each MR is either null or a live registration released once.
    unsafe {
        if !arena.is_null() {
            ffi::ibv_dereg_mr(arena);
        }
        if !staging.is_null() {
            ffi::ibv_dereg_mr(staging);
        }
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::arena::Arena;
    use std::time::{Duration, Instant};

    const BYTES: usize = 4 << 20;

    fn regions() -> Arc<LocalRegions> {
        Arc::new(LocalRegions::new(
            Arena::new(BYTES).unwrap(),
            Arena::new(BYTES).unwrap(),
        ))
    }

    #[test]
    fn a_loopback_pair_writes_only_the_private_destination() {
        let regions_a = regions();
        let regions_b = regions();
        let Some(local_address) = crate::testing::rdma_address() else {
            assert!(
                std::env::var_os("SELENE_RDMA_REQUIRED").is_none(),
                "no local address has an active RoCE v2 GID"
            );
            eprintln!("skipping: no local address has an active RoCE v2 GID");
            return;
        };
        let device_a = Device::open(regions_a.clone(), local_address).unwrap();
        let mut a = device_a.pair().unwrap();
        // SAFETY: `regions_b` owns this private destination mapping until `device_b` drops.
        let device_b = unsafe {
            flare_selene::pool::rdma::Device::open_owned(
                regions_b.mapping(Region::Staging).0,
                BYTES,
                regions_b.clone(),
                local_address,
            )
        }
        .unwrap();
        let b = flare_selene::pool::rdma::Pair::new(&device_b).unwrap();
        let handshake_a = Handshake::decode(&a.handshake()).unwrap();
        let handshake_b = b.handshake();
        assert_eq!(handshake_a.rkey_staging, 0);
        assert_eq!(handshake_a.staging_base, 0);
        assert_eq!(handshake_a.max_dest_rd_atomic, 0);
        assert!(handshake_b.max_dest_rd_atomic >= 1);
        a.connect(&handshake_b.encode(), local_address).unwrap();
        assert!(a.max_rd_atomic >= 1);
        assert!(a.max_rd_atomic <= handshake_b.max_dest_rd_atomic);
        b.connect(&handshake_a).unwrap();
        // SAFETY: the test owns both allocations.
        unsafe {
            for index in 0..4096 {
                *regions_a.mapping(Region::Arena).0.add(index) = (index % 251) as u8;
            }
        }
        for (offset, len, remote) in [
            (BYTES as u64, 4096, 0),
            (BYTES as u64 - 10, 11, 0),
            (0, 0, 0),
        ] {
            assert!(a.write(Region::Arena, offset, len, remote).is_err());
            assert!(a.read(Region::Staging, offset, len, remote).is_err());
        }
        a.write(Region::Arena, 0, 4096, 0).unwrap();
        wait(&mut a);
        assert_eq!(
            unsafe { regions_b.bytes(Region::Staging, 0, 4096).unwrap() },
            unsafe { regions_a.bytes(Region::Arena, 0, 4096).unwrap() }
        );
        // Exercise RDMA READ back from the instance's private staging into the manager's staging.
        unsafe {
            for index in 0..4096 {
                *regions_b.mapping(Region::Staging).0.add(8192 + index) =
                    ((index * 13 + 5) % 251) as u8;
            }
        }
        a.read(Region::Staging, 4096, 4096, 8192).unwrap();
        wait(&mut a);
        assert_eq!(
            unsafe { regions_a.bytes(Region::Staging, 4096, 4096).unwrap() },
            unsafe { regions_b.bytes(Region::Staging, 8192, 4096).unwrap() }
        );
        // Packed compressed windows carry arbitrary byte lengths and local arena offsets.
        let unaligned_off = 17usize;
        let unaligned_len = 4133usize;
        unsafe {
            for index in 0..unaligned_len {
                *regions_a.mapping(Region::Arena).0.add(unaligned_off + index) =
                    ((index * 7 + 3) % 251) as u8;
            }
        }
        a.write(
            Region::Arena,
            unaligned_off as u64,
            unaligned_len as u64,
            4096,
        )
        .unwrap();
        wait(&mut a);
        assert_eq!(
            unsafe { regions_b.bytes(Region::Staging, 4096, unaligned_len as u64).unwrap() },
            unsafe {
                regions_a
                    .bytes(Region::Arena, unaligned_off as u64, unaligned_len as u64)
                    .unwrap()
            }
        );
        // Exercise a write larger than the old piece size.
        let len = 2 * (1 << 20) + 4096;
        unsafe {
            for index in 0..len {
                *regions_a.mapping(Region::Arena).0.add(index) = (index % 251) as u8;
            }
        }
        a.write(Region::Arena, 0, len as u64, 0).unwrap();
        wait(&mut a);
        assert_eq!(
            unsafe { regions_b.bytes(Region::Staging, 0, len as u64).unwrap() },
            unsafe { regions_a.bytes(Region::Arena, 0, len as u64).unwrap() }
        );
        a.close().unwrap();
        assert!(a.peer.is_none());
        assert_eq!(
            a.write(Region::Arena, 0, 4096, 0).unwrap_err().kind(),
            io::ErrorKind::BrokenPipe
        );
        assert_eq!(a.poll_done().unwrap_err().kind(), io::ErrorKind::BrokenPipe);
        assert_eq!(
            a.connect(&b.handshake().encode(), local_address)
                .unwrap_err()
                .kind(),
            io::ErrorKind::BrokenPipe
        );
        assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| a.handshake())).is_err());
        a.close().unwrap();
    }

    #[test]
    fn poll_completion_reports_status_vendor_err_and_negative_rc() {
        // Zeroed ibv_wc has status == IBV_WC_SUCCESS (0).
        let ok_wc = unsafe { mem::zeroed::<ffi::ibv_wc>() };
        assert!(!interpret_poll_completion(0, &ok_wc).unwrap());
        assert!(interpret_poll_completion(1, &ok_wc).unwrap());

        // Default ibv_wc carries IBV_WC_GENERAL_ERR.
        let default_err_wc = ffi::ibv_wc::default();
        let err = interpret_poll_completion(1, &default_err_wc).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::Other);
        assert!(
            err.to_string().contains(&format!(
                "status={}, vendor_err=0x0",
                ffi::ibv_wc_status::IBV_WC_GENERAL_ERR
            )),
            "unexpected completion error: {err}"
        );

        let rnr_err = interpret_poll_result(
            1,
            Some((ffi::ibv_wc_status::IBV_WC_RNR_RETRY_EXC_ERR, 0x81)),
        )
        .unwrap_err();
        assert!(
            rnr_err.to_string().contains(&format!(
                "status={}, vendor_err=0x81",
                ffi::ibv_wc_status::IBV_WC_RNR_RETRY_EXC_ERR
            )),
            "unexpected RNR completion error: {rnr_err}"
        );

        let neg = interpret_poll_completion(-5, &ok_wc).unwrap_err();
        assert_eq!(neg.kind(), io::ErrorKind::Other);
        assert!(
            neg.to_string().contains("ibv_poll_cq failed (rc=-5)"),
            "unexpected negative poll error: {neg}"
        );

        let extra = interpret_poll_completion(2, &ok_wc).unwrap_err();
        assert_eq!(extra.kind(), io::ErrorKind::Other);
        assert!(
            extra
                .to_string()
                .contains("unexpected completion count 2 for requested 1"),
            "unexpected count error: {extra}"
        );
    }

    #[test]
    fn ensure_open_rejects_null_qp_or_cq() {
        let mut dummy_qp = 0u8;
        let mut dummy_cq = 0u8;
        let qp = (&mut dummy_qp as *mut u8).cast::<ffi::ibv_qp>();
        let cq = (&mut dummy_cq as *mut u8).cast::<ffi::ibv_cq>();

        assert!(ensure_open(qp, cq).is_ok());
        assert_eq!(
            ensure_open(ptr::null_mut(), cq).unwrap_err().kind(),
            io::ErrorKind::BrokenPipe
        );
        assert_eq!(
            ensure_open(qp, ptr::null_mut()).unwrap_err().kind(),
            io::ErrorKind::BrokenPipe
        );
        assert_eq!(
            ensure_open(ptr::null_mut(), ptr::null_mut())
                .unwrap_err()
                .kind(),
            io::ErrorKind::BrokenPipe
        );
    }

    #[test]
    fn link_rdma_batch_chains_wrs_and_sges_via_raw_pointers_and_signals_last() {
        let mut sges = vec![
            ffi::ibv_sge {
                addr: 0x1000,
                length: 64,
                lkey: 1,
            },
            ffi::ibv_sge {
                addr: 0x2000,
                length: 128,
                lkey: 2,
            },
            ffi::ibv_sge {
                addr: 0x3000,
                length: 256,
                lkey: 3,
            },
        ];
        let mut wrs = vec![unsafe { mem::zeroed::<ffi::ibv_send_wr>() }; sges.len()];
        let count = wrs.len();
        let wrs_ptr = wrs.as_mut_ptr();
        let sges_ptr = sges.as_mut_ptr();
        // SAFETY: `wrs_ptr` and `sges_ptr` have `count` initialized entries and are only
        // traversed via raw pointers derived from those base pointers.
        unsafe {
            link_rdma_batch(wrs_ptr, sges_ptr, count);
            let mut cur = wrs_ptr;
            for i in 0..count {
                assert_eq!(cur, wrs_ptr.add(i));
                assert_eq!((*cur).sg_list, sges_ptr.add(i));
                assert_eq!((*(*cur).sg_list).addr, (i as u64 + 1) * 0x1000);
                let expected_flags = if i + 1 == count {
                    ffi::ibv_send_flags::IBV_SEND_SIGNALED.0
                } else {
                    0
                };
                assert_eq!((*cur).send_flags, expected_flags);
                cur = (*cur).next;
            }
            assert!(cur.is_null());
        }
    }

    #[test]
    fn a_loopback_pair_pipelines_multi_slice_write_and_read_batches() {
        let regions_a = regions();
        let regions_b = regions();
        let Some(local_address) = crate::testing::rdma_address() else {
            assert!(
                std::env::var_os("SELENE_RDMA_REQUIRED").is_none(),
                "no local address has an active RoCE v2 GID"
            );
            eprintln!("skipping: no local address has an active RoCE v2 GID");
            return;
        };
        let device_a = Device::open(regions_a.clone(), local_address).unwrap();
        let mut a = device_a.pair().unwrap();
        let max_batch = a.max_batch();
        assert!(max_batch >= 1);
        // SAFETY: `regions_b` owns this private destination mapping until `device_b` drops.
        let device_b = unsafe {
            flare_selene::pool::rdma::Device::open_owned(
                regions_b.mapping(Region::Staging).0,
                BYTES,
                regions_b.clone(),
                local_address,
            )
        }
        .unwrap();
        let b = flare_selene::pool::rdma::Pair::new(&device_b).unwrap();
        let handshake_a = Handshake::decode(&a.handshake()).unwrap();
        let mut peer_hs = b.handshake();
        // Exercise heterogeneous responder clamping by advertising a smaller responder limit
        // than ConnectX-7's 16 while pipelining 65 RDMA READ WRs.
        let clamped_responder = peer_hs.max_dest_rd_atomic.min(4);
        peer_hs.max_dest_rd_atomic = clamped_responder;
        a.connect(&peer_hs.encode(), local_address).unwrap();
        assert_eq!(a.max_rd_atomic, clamped_responder);
        b.connect(&handshake_a).unwrap();

        // 65 strided 4 KiB slices (64 pages + 1 row) exercise multi-WR pipelining and
        // multi-batch chunking on both RDMA WRITE and RDMA READ.
        const SLICES: usize = 65;
        const SLICE_LEN: usize = 4096;
        const STRIDE: usize = 8192;
        let mut write_slices = Vec::with_capacity(SLICES);
        let mut read_slices = Vec::with_capacity(SLICES);
        // SAFETY: the test owns both allocations within `BYTES` (4 MiB > 65 * 8 KiB).
        unsafe {
            let arena_a = regions_a.mapping(Region::Arena).0;
            let staging_a = regions_a.mapping(Region::Staging).0;
            let staging_b = regions_b.mapping(Region::Staging).0;
            ptr::write_bytes(arena_a, 0, BYTES);
            ptr::write_bytes(staging_a, 0, BYTES);
            ptr::write_bytes(staging_b, 0, BYTES);
            for i in 0..SLICES {
                let local_off = i * STRIDE;
                let remote_off = i * SLICE_LEN;
                ptr::write_bytes(arena_a.add(local_off), (i as u8).wrapping_add(17), SLICE_LEN);
                write_slices.push(RdmaSlice {
                    region: Region::Arena,
                    offset: local_off as u64,
                    len: SLICE_LEN as u64,
                    remote_offset: remote_off as u64,
                });
                read_slices.push(RdmaSlice {
                    region: Region::Staging,
                    offset: local_off as u64,
                    len: SLICE_LEN as u64,
                    remote_offset: remote_off as u64,
                });
            }
        }
        for chunk in write_slices.chunks(max_batch) {
            a.write_batch(chunk).unwrap();
            wait(&mut a);
        }
        for chunk in read_slices.chunks(max_batch) {
            a.read_batch(chunk).unwrap();
            wait(&mut a);
        }
        // SAFETY: both batched transfers completed and no RDMA work remains in flight.
        unsafe {
            let staging_a = regions_a.mapping(Region::Staging).0;
            let staging_b = regions_b.mapping(Region::Staging).0;
            for i in 0..SLICES {
                let expected = (i as u8).wrapping_add(17);
                let got_b = std::slice::from_raw_parts(staging_b.add(i * SLICE_LEN), SLICE_LEN);
                let got_a = std::slice::from_raw_parts(staging_a.add(i * STRIDE), SLICE_LEN);
                assert!(got_b.iter().all(|&byte| byte == expected), "write slice {i}");
                assert!(got_a.iter().all(|&byte| byte == expected), "read slice {i}");
                // Untouched gap between strided local slices stays zeroed.
                let gap =
                    std::slice::from_raw_parts(staging_a.add(i * STRIDE + SLICE_LEN), SLICE_LEN);
                assert!(gap.iter().all(|&byte| byte == 0), "gap after slice {i}");
            }
        }
        a.close().unwrap();

        // A peer advertising `max_dest_rd_atomic == 0` still permits RDMA WRITE but rejects READ.
        let mut write_only = device_a.pair().unwrap();
        let b_write_only = flare_selene::pool::rdma::Pair::new(&device_b).unwrap();
        let hs_wo = Handshake::decode(&write_only.handshake()).unwrap();
        let mut peer_zero = b_write_only.handshake();
        peer_zero.max_dest_rd_atomic = 0;
        write_only
            .connect(&peer_zero.encode(), local_address)
            .unwrap();
        b_write_only.connect(&hs_wo).unwrap();
        assert_eq!(write_only.max_rd_atomic, 0);
        assert_eq!(
            write_only.read(Region::Staging, 0, 4096, 0).unwrap_err().kind(),
            io::ErrorKind::InvalidInput
        );
        write_only.write(Region::Arena, 0, 4096, 0).unwrap();
        wait(&mut write_only);
        write_only.close().unwrap();
    }

    fn wait(channel: &mut LocalRdma) {
        let deadline = Instant::now() + Duration::from_secs(5);
        while !channel.poll_done().unwrap() {
            assert!(Instant::now() < deadline, "RDMA transfer timed out");
            std::thread::sleep(Duration::from_millis(1));
        }
    }
}
