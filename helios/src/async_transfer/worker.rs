/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Runtime worker thread, pinned host byte pool, Copy Engine stream, and bounded shutdown drain
//! for `AsyncTransfer`.

use std::{
    collections::VecDeque,
    ptr::null_mut,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering},
    },
    thread::{self, JoinHandle},
    time::{Duration, Instant},
};

use crate::{
    Error, ExecutionError, Result,
    runtime_core::driver::{
        CU_DEVICE_ATTRIBUTE_CAN_USE_64_BIT_STREAM_MEM_OPS, CU_MEMHOSTREGISTER_PORTABLE,
        CU_STREAM_NON_BLOCKING, CU_STREAM_WRITE_VALUE_DEFAULT, CUDA_ERROR_NOT_READY, Driver,
        Handle,
    },
};

use super::{
    io_backend::{IoBackend, IoCompletion},
    ring::{
        ABI_VERSION, ChannelState, ControlHeader, ErrorCode, ExtentEntry,
        FLAG_DEVICE_COMPLETIONS, FLAG_STREAM_WRITE_VALUE64, HEADER_BYTES, TransferCommand,
        host_completions_offset, validate_command,
    },
    scheduler::{CompletionNotice, OpId, TransferScheduler},
};

const DRAIN_TIMEOUT: Duration = Duration::from_secs(5);
const BUSY_SPIN_LIMIT: u32 = 512;
const IDLE_SPIN_LIMIT: u32 = 4096;
const BUSY_PARK_INTERVAL: Duration = Duration::from_micros(50);
const IDLE_PARK_INTERVAL: Duration = Duration::from_micros(200);
const DEFAULT_MAX_TOTAL_IO: usize = 32;
const DEFAULT_MAX_BG_IO: usize = 8;
const DEFAULT_MAX_TOTAL_DMA: usize = 16;
const DEFAULT_MAX_BG_DMA: usize = 4;
const DEFAULT_BOUNCE_SLOTS: usize = 16;
pub(crate) const MAX_BOUNCE_SLOT_BYTES: u64 = 32 << 20;
/// Maximum pinned host bounce buffer registered by one channel (`DEFAULT_BOUNCE_SLOTS * MAX_BOUNCE_SLOT_BYTES`).
pub(crate) const MAX_BOUNCE_POOL_BYTES: u64 = (DEFAULT_BOUNCE_SLOTS as u64) * MAX_BOUNCE_SLOT_BYTES;

/// Upper bound on pinned bounce bytes registered by one channel with the given direct-I/O
/// alignment. Returns `0` when `alignment` itself exceeds [`MAX_BOUNCE_SLOT_BYTES`] (or is not a
/// positive power of two), because bounce staging is disabled in that configuration.
pub(crate) fn max_bounce_pool_bytes(alignment: u32) -> u64 {
    let align = u64::from(alignment);
    if align == 0 || !align.is_power_of_two() || align > MAX_BOUNCE_SLOT_BYTES {
        return 0;
    }
    MAX_BOUNCE_POOL_BYTES
}

/// Compute `(bounce_slots, bounce_slot_bytes)` for a channel's maximum extent size and
/// direct-I/O alignment.
///
/// Rounds `max_extent_bytes` up to `alignment` before applying [`MAX_BOUNCE_SLOT_BYTES`]; if the
/// aligned slot exceeds [`MAX_BOUNCE_SLOT_BYTES`], bounce staging is disabled (`(0, 0)`) so
/// registered bounce memory never exceeds [`max_bounce_pool_bytes`].
pub(crate) fn bounce_pool_geometry(max_extent_bytes: u64, alignment: u32) -> (usize, u64) {
    let align = u64::from(alignment);
    if max_extent_bytes == 0
        || align == 0
        || !align.is_power_of_two()
        || align > MAX_BOUNCE_SLOT_BYTES
    {
        return (0, 0);
    }
    let Some(slot_bytes) = max_extent_bytes.checked_next_multiple_of(align) else {
        return (0, 0);
    };
    if slot_bytes > MAX_BOUNCE_SLOT_BYTES {
        return (0, 0);
    }
    (DEFAULT_BOUNCE_SLOTS, slot_bytes)
}

/// Immutable configuration passed to [`AsyncTransferRuntime::new`].
#[derive(Clone, Debug)]
pub struct ChannelConfig {
    pub name: String,
    pub device_pool_base: u64,
    pub device_pool_bytes: u64,
    pub host_pool_bytes: u64,
    pub control_address: usize,
    pub control_bytes: usize,
    pub device_completions_base: u64,
    pub completion_slots: u32,
    pub ring_capacity: u32,
    pub alignment: u32,
    pub extents: Vec<ExtentEntry>,
}

/// Lock-free telemetry snapshot from one `AsyncTransfer` channel.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AsyncTransferSnapshot {
    pub name: String,
    pub state: ChannelState,
    pub device_pool_bytes: u64,
    pub host_pool_bytes: u64,
    pub extent_count: u32,
    pub submitted_cmds: u64,
    pub completed_cmds: u64,
    pub canceled_cmds: u64,
    pub rejected_cmds: u64,
    pub bytes_disk_to_host: u64,
    pub bytes_host_to_dev: u64,
    pub bytes_disk_to_dev: u64,
    pub last_error: u32,
}

/// Page-aligned, CUDA-pinned host memory region owned by [`AsyncTransferRuntime`].
struct PinnedHostRegion {
    ptr: *mut u8,
    nbytes: usize,
    cuda_registered: bool,
}

// SAFETY: Ownership transfers only to the channel owner / worker and is released after drain.
unsafe impl Send for PinnedHostRegion {}
unsafe impl Sync for PinnedHostRegion {}

impl PinnedHostRegion {
    unsafe fn allocate(driver: &Driver, context: Handle, nbytes: usize) -> Result<Self> {
        if nbytes == 0 {
            return Ok(Self {
                ptr: null_mut(),
                nbytes: 0,
                cuda_registered: false,
            });
        }
        let address = crate::os::map_host(nbytes).map_err(|err| {
            format!("map {nbytes} bytes for async transfer host pool failed: {err}")
        })?;
        let ptr = address as *mut u8;
        let mut region = Self {
            ptr,
            nbytes,
            cuda_registered: false,
        };
        // Register with CUDA for full-speed Copy Engine DMA over PCIe.
        unsafe {
            let mut prev = null_mut();
            let had_prev = (driver.context_get)(&mut prev) == 0;
            if let Err(err) = driver.check("cuCtxSetCurrent", (driver.context_set)(context)) {
                region.release_unregistered();
                return Err(err);
            }
            let status = (driver.host_register)(ptr.cast(), nbytes, CU_MEMHOSTREGISTER_PORTABLE);
            if had_prev && prev != context {
                let _ = (driver.context_set)(prev);
            }
            if let Err(err) = driver.check("cuMemHostRegister_v2(host_pool)", status) {
                region.release_unregistered();
                return Err(err);
            }
        }
        region.cuda_registered = true;
        Ok(region)
    }

    unsafe fn release_unregistered(&mut self) {
        if self.ptr.is_null() || self.nbytes == 0 {
            return;
        }
        unsafe {
            crate::os::unmap_host(self.ptr as usize, self.nbytes);
        }
        self.ptr = null_mut();
        self.nbytes = 0;
    }

    unsafe fn release(&mut self, driver: &Driver, context: Handle) {
        if self.ptr.is_null() || self.nbytes == 0 {
            return;
        }
        if self.cuda_registered {
            unsafe {
                let mut prev = null_mut();
                let had_prev = (driver.context_get)(&mut prev) == 0;
                if (driver.context_set)(context) == 0 {
                    let _ = (driver.host_unregister)(self.ptr.cast());
                }
                if had_prev && prev != context {
                    let _ = (driver.context_set)(prev);
                }
            }
            self.cuda_registered = false;
        }
        unsafe { self.release_unregistered() };
    }
}

enum EventCompletionAction {
    None,
    HostOnly(u32, u64),
    HostAndDevice(u32, u64),
}

struct PendingEventDma {
    op_id: OpId,
    event: Handle,
    completion_action: EventCompletionAction,
}

struct WorkerStateInner {
    state: ChannelState,
    stop_requested: Arc<AtomicBool>,
    join_handle: Option<JoinHandle<bool>>,
    io_backend: Option<Box<dyn IoBackend>>,
    copy_stream: Handle,
    signal_stream: Handle,
    host_pool: PinnedHostRegion,
    bounce_pool: PinnedHostRegion,
    bounce_slot_bytes: u64,
    bounce_slots: usize,
    use_write_value64: bool,
    released: bool,
}

// SAFETY: Access to CUDA handles and worker thread handle is serialized by `AsyncTransferRuntime`'s mutex.
unsafe impl Send for WorkerStateInner {}

/// Thread-safe runtime owner for one stateless `AsyncTransfer` channel.
pub struct AsyncTransferRuntime {
    config: ChannelConfig,
    driver: Arc<Driver>,
    context: Handle,
    atomic_state: Arc<AtomicU32>,
    inner: Mutex<WorkerStateInner>,
}

// SAFETY: State transitions are serialized by `self.inner`; telemetry reads use atomics.
unsafe impl Send for AsyncTransferRuntime {}
unsafe impl Sync for AsyncTransferRuntime {}

impl AsyncTransferRuntime {
    /// Allocate pinned host and bounce pools, create the non-blocking Copy Engine stream,
    /// populate the mapped-host startup geometry header, and prepare the channel in `Idle`.
    ///
    /// # Safety
    /// `config.control_address..control_address + control_bytes` must be live mapped-host
    /// storage and `config.device_pool_base..+device_pool_bytes` must be mapped in `context`.
    pub unsafe fn new(
        config: ChannelConfig,
        driver: Arc<Driver>,
        context: Handle,
        device: i32,
        io_backend: Box<dyn IoBackend>,
    ) -> Result<Arc<Self>> {
        // Query v2 64-bit stream memory op capability (attribute 122, NOT deprecated _V1).
        let use_write_value64 = unsafe {
            let mut cap = 0i32;
            let ok = (driver.device_attribute)(
                &mut cap,
                CU_DEVICE_ATTRIBUTE_CAN_USE_64_BIT_STREAM_MEM_OPS,
                device,
            ) == 0;
            ok && cap != 0 && driver.stream_write_value64.is_some()
        };

        let host_pool_usize = usize::try_from(config.host_pool_bytes)
            .map_err(|_| Error::execution(ExecutionError::Manifest, "host pool exceeds usize"))?;
        let host_pool = unsafe { PinnedHostRegion::allocate(&driver, context, host_pool_usize)? };

        let max_extent = config.extents.iter().map(|e| e.nbytes).max().unwrap_or(0);
        let (bounce_slots, bounce_slot_bytes) = bounce_pool_geometry(max_extent, config.alignment);
        let bounce_total = usize::try_from(bounce_slot_bytes.saturating_mul(bounce_slots as u64))
            .map_err(|_| Error::execution(ExecutionError::Manifest, "bounce pool exceeds usize"))?;
        let bounce_pool = match unsafe { PinnedHostRegion::allocate(&driver, context, bounce_total) }
        {
            Ok(pool) => pool,
            Err(err) => {
                let mut hp = host_pool;
                unsafe { hp.release(&driver, context) };
                return Err(err);
            }
        };

        let mut copy_stream = null_mut();
        let mut signal_stream = null_mut();
        let stream_result = unsafe {
            let mut prev = null_mut();
            let had_prev = (driver.context_get)(&mut prev) == 0;
            let res = driver
                .check("cuCtxSetCurrent", (driver.context_set)(context))
                .and_then(|()| {
                    driver.check(
                        "cuStreamCreate(async_transfer)",
                        (driver.stream_create)(&mut copy_stream, CU_STREAM_NON_BLOCKING),
                    )
                })
                .and_then(|()| {
                    driver.check(
                        "cuStreamCreate(async_transfer_signal)",
                        (driver.stream_create)(&mut signal_stream, CU_STREAM_NON_BLOCKING),
                    )
                });
            if res.is_err() {
                if !signal_stream.is_null() {
                    let _ = (driver.stream_destroy)(signal_stream);
                    signal_stream = null_mut();
                }
                if !copy_stream.is_null() {
                    let _ = (driver.stream_destroy)(copy_stream);
                    copy_stream = null_mut();
                }
            }
            if had_prev && prev != context {
                let _ = (driver.context_set)(prev);
            }
            res
        };
        if let Err(err) = stream_result {
            let mut hp = host_pool;
            let mut bp = bounce_pool;
            unsafe {
                bp.release(&driver, context);
                hp.release(&driver, context);
            }
            return Err(err);
        }

        // Zero control region and publish immutable startup geometry BEFORE tuning graphs launch.
        unsafe {
            std::ptr::write_bytes(config.control_address as *mut u8, 0, config.control_bytes);
            let header = &mut *(config.control_address as *mut ControlHeader);
            let mut flags = 0u32;
            if config.device_completions_base != 0 {
                flags |= FLAG_DEVICE_COMPLETIONS;
            }
            if use_write_value64 {
                flags |= FLAG_STREAM_WRITE_VALUE64;
            }
            header.abi_version = ABI_VERSION;
            header.flags = flags;
            header.ring_capacity = config.ring_capacity;
            header.completion_slots = config.completion_slots;
            header.extent_count = config.extents.len() as u32;
            header.alignment = config.alignment;
            header.device_pool_base = config.device_pool_base;
            header.device_pool_bytes = config.device_pool_bytes;
            header.host_pool_bytes = config.host_pool_bytes;
            header.device_completions_base = config.device_completions_base;
            header
                .worker_state
                .store(ChannelState::Idle as u32, Ordering::Release);
        }

        Ok(Arc::new(Self {
            config,
            driver,
            context,
            atomic_state: Arc::new(AtomicU32::new(ChannelState::Idle as u32)),
            inner: Mutex::new(WorkerStateInner {
                state: ChannelState::Idle,
                stop_requested: Arc::new(AtomicBool::new(false)),
                join_handle: None,
                io_backend: Some(io_backend),
                copy_stream,
                signal_stream,
                host_pool,
                bounce_pool,
                bounce_slot_bytes,
                bounce_slots,
                use_write_value64,
                released: false,
            }),
        }))
    }

    pub fn name(&self) -> &str {
        &self.config.name
    }

    pub fn state(&self) -> ChannelState {
        ChannelState::from_u32(self.atomic_state.load(Ordering::Acquire))
    }

    pub fn host_pool_bytes(&self) -> u64 {
        self.config.host_pool_bytes
    }

    pub fn device_pool_bytes(&self) -> u64 {
        self.config.device_pool_bytes
    }

    /// Start the background host polling & transfer thread (`Idle -> Running`).
    /// Idempotent when already `Running`.
    pub fn start(&self) -> Result<()> {
        let mut inner = self
            .inner
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        match inner.state {
            ChannelState::Running => return Ok(()),
            ChannelState::Idle => {}
            ChannelState::Draining => {
                return Err(Error::execution(
                    ExecutionError::Manifest,
                    "async transfer channel is draining",
                ));
            }
            ChannelState::Stopped => {
                return Err(Error::execution(
                    ExecutionError::Manifest,
                    "async transfer channel has already been stopped",
                ));
            }
            ChannelState::FailedDrain => {
                return Err(Error::execution(
                    ExecutionError::Drain,
                    "async transfer channel failed to drain",
                ));
            }
        }

        let io_backend = inner.io_backend.take().ok_or_else(|| {
            Error::execution(
                ExecutionError::Manifest,
                "async transfer I/O backend missing",
            )
        })?;
        inner.stop_requested.store(false, Ordering::Release);

        let args = WorkerThreadArgs {
            config: self.config.clone(),
            driver: self.driver.clone(),
            context: self.context as usize,
            copy_stream: inner.copy_stream as usize,
            signal_stream: inner.signal_stream as usize,
            host_pool_ptr: inner.host_pool.ptr as usize,
            bounce_pool_ptr: inner.bounce_pool.ptr as usize,
            bounce_slot_bytes: inner.bounce_slot_bytes,
            bounce_slots: inner.bounce_slots,
            use_write_value64: inner.use_write_value64,
            stop_requested: inner.stop_requested.clone(),
            atomic_state: self.atomic_state.clone(),
            io_backend,
        };

        let thread_name = format!("flare-xfer-{}", self.config.name);
        let handle = thread::Builder::new()
            .name(thread_name)
            .spawn(move || worker_main(args))
            .map_err(|e| {
                Error::execution(
                    ExecutionError::Manifest,
                    format!("spawn async transfer worker: {e}"),
                )
            })?;

        inner.state = ChannelState::Running;
        self.atomic_state
            .store(ChannelState::Running as u32, Ordering::Release);
        inner.join_handle = Some(handle);
        Ok(())
    }

    /// Signal the worker to stop, drain all in-flight storage I/O and Copy Engine work within a
    /// bounded deadline, join the thread, and destroy the copy stream and pinned host pools.
    ///
    /// If drain fails or times out, transitions to `FailedDrain` and retains pinned host memory
    /// and CUDA handles until process exit so in-flight DMA/IO cannot hit unmapped pages.
    pub fn stop(&self) -> Result<()> {
        let mut inner = self
            .inner
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        match inner.state {
            ChannelState::Idle => {
                inner.state = ChannelState::Stopped;
                self.atomic_state
                    .store(ChannelState::Stopped as u32, Ordering::Release);
                unsafe {
                    let header = &*(self.config.control_address as *const ControlHeader);
                    header
                        .worker_state
                        .store(ChannelState::Stopped as u32, Ordering::Release);
                }
                self.release_owned_resources_locked(&mut inner);
                return Ok(());
            }
            ChannelState::Stopped => {
                self.release_owned_resources_locked(&mut inner);
                return Ok(());
            }
            ChannelState::FailedDrain => {
                return Err(Error::execution(
                    ExecutionError::Drain,
                    "async transfer channel failed to drain",
                ));
            }
            ChannelState::Running | ChannelState::Draining => {}
        }

        inner.state = ChannelState::Draining;
        self.atomic_state
            .store(ChannelState::Draining as u32, Ordering::Release);
        inner.stop_requested.store(true, Ordering::Release);

        let drained = match inner.join_handle.take() {
            Some(handle) => match handle.join() {
                Ok(ok) => ok,
                Err(_) => false,
            },
            None => true,
        };

        if drained {
            inner.state = ChannelState::Stopped;
            self.atomic_state
                .store(ChannelState::Stopped as u32, Ordering::Release);
            unsafe {
                let header = &*(self.config.control_address as *const ControlHeader);
                header
                    .worker_state
                    .store(ChannelState::Stopped as u32, Ordering::Release);
            }
            self.release_owned_resources_locked(&mut inner);
            Ok(())
        } else {
            inner.state = ChannelState::FailedDrain;
            self.atomic_state
                .store(ChannelState::FailedDrain as u32, Ordering::Release);
            unsafe {
                let header = &*(self.config.control_address as *const ControlHeader);
                header
                    .worker_state
                    .store(ChannelState::FailedDrain as u32, Ordering::Release);
            }
            // Retain driver and pinned memory until process termination so in-flight hardware
            // operations never access unmapped addresses.
            std::mem::forget(self.driver.clone());
            Err(Error::execution(
                ExecutionError::Drain,
                format!(
                    "async transfer channel {:?} did not confirm hardware drain within {} ms",
                    self.config.name,
                    DRAIN_TIMEOUT.as_millis()
                ),
            ))
        }
    }

    fn release_owned_resources_locked(&self, inner: &mut WorkerStateInner) {
        if inner.released {
            return;
        }
        inner.released = true;
        inner.io_backend = None;
        unsafe {
            let mut prev = null_mut();
            let had_prev = (self.driver.context_get)(&mut prev) == 0;
            if (self.driver.context_set)(self.context) == 0 {
                if !inner.copy_stream.is_null() {
                    let _ = (self.driver.stream_destroy)(inner.copy_stream);
                    inner.copy_stream = null_mut();
                }
                if !inner.signal_stream.is_null() {
                    let _ = (self.driver.stream_destroy)(inner.signal_stream);
                    inner.signal_stream = null_mut();
                }
            }
            if had_prev && prev != self.context {
                let _ = (self.driver.context_set)(prev);
            }
            inner.bounce_pool.release(&self.driver, self.context);
            inner.host_pool.release(&self.driver, self.context);
        }
    }

    /// Lock-free telemetry read from the mapped-host control header.
    pub fn snapshot(&self) -> AsyncTransferSnapshot {
        // SAFETY: Validated mapped-host control header stays alive until `NativeResources` teardown.
        let header = unsafe { &*(self.config.control_address as *const ControlHeader) };
        AsyncTransferSnapshot {
            name: self.config.name.clone(),
            state: self.state(),
            device_pool_bytes: self.config.device_pool_bytes,
            host_pool_bytes: self.config.host_pool_bytes,
            extent_count: self.config.extents.len() as u32,
            submitted_cmds: header.submitted_cmds.load(Ordering::Relaxed),
            completed_cmds: header.completed_cmds.load(Ordering::Relaxed),
            canceled_cmds: header.canceled_cmds.load(Ordering::Relaxed),
            rejected_cmds: header.rejected_cmds.load(Ordering::Relaxed),
            bytes_disk_to_host: header.bytes_disk_to_host.load(Ordering::Relaxed),
            bytes_host_to_dev: header.bytes_host_to_dev.load(Ordering::Relaxed),
            bytes_disk_to_dev: header.bytes_disk_to_dev.load(Ordering::Relaxed),
            last_error: header.last_error.load(Ordering::Relaxed),
        }
    }
}

impl Drop for AsyncTransferRuntime {
    fn drop(&mut self) {
        let _ = self.stop();
    }
}

struct WorkerThreadArgs {
    config: ChannelConfig,
    driver: Arc<Driver>,
    context: usize,
    copy_stream: usize,
    signal_stream: usize,
    host_pool_ptr: usize,
    bounce_pool_ptr: usize,
    bounce_slot_bytes: u64,
    bounce_slots: usize,
    use_write_value64: bool,
    stop_requested: Arc<AtomicBool>,
    atomic_state: Arc<AtomicU32>,
    io_backend: Box<dyn IoBackend>,
}

fn worker_main(mut args: WorkerThreadArgs) -> bool {
    let context = args.context as Handle;
    let copy_stream = args.copy_stream as Handle;
    let signal_stream = args.signal_stream as Handle;
    let driver = &args.driver;
    // SAFETY: The worker binds the channel's CUDA context once for its entire lifetime.
    if unsafe { (driver.context_set)(context) } != 0 {
        return false;
    }

    let header = unsafe { &*(args.config.control_address as *const ControlHeader) };
    let ring_base = (args.config.control_address + HEADER_BYTES) as *const TransferCommand;
    let ring_mask = (args.config.ring_capacity as u64) - 1;
    let host_comp_offset = host_completions_offset(args.config.ring_capacity).unwrap() as usize;
    let host_comp_base = (args.config.control_address + host_comp_offset) as *const AtomicU64;

    let mut scheduler = TransferScheduler::new(
        DEFAULT_MAX_TOTAL_IO,
        DEFAULT_MAX_BG_IO,
        DEFAULT_MAX_TOTAL_DMA,
        DEFAULT_MAX_BG_DMA,
        args.bounce_slots,
    );
    let _ = scheduler.start();
    header
        .worker_state
        .store(ChannelState::Running as u32, Ordering::Release);

    // Pre-create a bounded pool of CUDA events (CU_EVENT_DISABLE_TIMING = 0x2) to track
    // Copy Engine completion for bounce-slot reclamation and non-WriteValue64 fallback.
    let mut free_events: Vec<Handle> = Vec::with_capacity(DEFAULT_MAX_TOTAL_DMA);
    for _ in 0..DEFAULT_MAX_TOTAL_DMA {
        let mut ev = null_mut();
        if unsafe { (driver.event_create)(&mut ev, 0x2) } == 0 {
            free_events.push(ev);
        }
    }
    let mut pending_dma_events: VecDeque<PendingEventDma> =
        VecDeque::with_capacity(DEFAULT_MAX_TOTAL_DMA);
    let mut io_completions: Vec<IoCompletion> = Vec::with_capacity(32);

    let mut head = header.cmd_head.load(Ordering::Relaxed);
    let mut idle_spins: u32 = 0;

    let signal_completion_slot = |slot: u32, value: u64| {
        // SAFETY: `slot < completion_slots` was validated before enqueue; `host_comp_base` is
        // pinned mapped-host memory owned for the entire `NativeResources` lifetime.
        unsafe {
            (&*host_comp_base.add(slot as usize)).store(value, Ordering::Release);
            if args.config.device_completions_base != 0 {
                let dev_addr = args.config.device_completions_base + u64::from(slot) * 8;
                if args.use_write_value64 {
                    let write_fn = driver.stream_write_value64.unwrap();
                    let _ = write_fn(
                        signal_stream,
                        dev_addr,
                        value,
                        CU_STREAM_WRITE_VALUE_DEFAULT,
                    );
                } else {
                    let host_ptr = host_comp_base.add(slot as usize) as *const std::ffi::c_void;
                    let _ = (driver.upload_async)(dev_addr, host_ptr, 8, signal_stream);
                }
            }
        }
    };

    let publish_notice = |notice: CompletionNotice, write_slot: bool| {
        if notice.error != ErrorCode::Ok {
            header
                .last_error
                .store(notice.error as u32, Ordering::Release);
        }
        if notice.bytes_disk_to_host != 0 {
            header
                .bytes_disk_to_host
                .fetch_add(notice.bytes_disk_to_host, Ordering::Relaxed);
        }
        if notice.bytes_host_to_dev != 0 {
            header
                .bytes_host_to_dev
                .fetch_add(notice.bytes_host_to_dev, Ordering::Relaxed);
        }
        if notice.bytes_disk_to_dev != 0 {
            header
                .bytes_disk_to_dev
                .fetch_add(notice.bytes_disk_to_dev, Ordering::Relaxed);
        }
        if write_slot {
            if let Some(slot) = notice.completion_slot {
                signal_completion_slot(slot, notice.signal_value);
            }
        }
    };

    let sync_telemetry = |sched: &TransferScheduler| {
        header
            .submitted_cmds
            .store(sched.submitted_cmds, Ordering::Relaxed);
        header
            .completed_cmds
            .store(sched.completed_cmds, Ordering::Relaxed);
        header
            .canceled_cmds
            .store(sched.canceled_cmds, Ordering::Relaxed);
        header
            .rejected_cmds
            .store(sched.rejected_cmds, Ordering::Relaxed);
        header.active_inflight.store(
            (sched.inflight_io_count()
                + sched.inflight_dma_count()
                + sched.queued_io_count()
                + sched.queued_dma_count()) as u64,
            Ordering::Relaxed,
        );
    };

    while !args.stop_requested.load(Ordering::Acquire) {
        let mut did_work = false;

        // 1. Observe out-of-band GPU epoch advancement before dispatching queued work.
        let gpu_epoch = header.active_epoch.load(Ordering::Acquire);
        if gpu_epoch > scheduler.active_epoch() {
            scheduler.advance_epoch(gpu_epoch);
            did_work = true;
        }

        // 2. Drain all newly published ring commands into the preemptible priority queues.
        let tail = header.cmd_tail.load(Ordering::Acquire);
        let pending = tail.wrapping_sub(head);
        if pending > u64::from(args.config.ring_capacity) {
            // Producer overran the command ring before the worker consumed older slots;
            // skip the overwritten span explicitly instead of executing corrupted entries.
            for _ in 0..pending.min(u64::from(args.config.ring_capacity)) {
                scheduler.record_rejected();
            }
            header
                .last_error
                .store(ErrorCode::RingOverrun as u32, Ordering::Release);
            head = tail;
            did_work = true;
        } else {
            while head < tail {
                let slot_idx = (head & ring_mask) as usize;
                // SAFETY: Producer wrote command before Release-storing `cmd_tail > head`.
                let cmd = unsafe { std::ptr::read_volatile(ring_base.add(slot_idx)) };
                head = head.wrapping_add(1);
                did_work = true;
                match validate_command(
                    &cmd,
                    &args.config.extents,
                    args.config.host_pool_bytes,
                    args.config.device_pool_bytes,
                    args.config.completion_slots,
                    args.config.alignment,
                    args.bounce_slot_bytes,
                ) {
                    Ok(validated) => {
                        if let Some(immediate) = scheduler.enqueue(validated) {
                            publish_notice(immediate, true);
                        }
                    }
                    Err(code) => {
                        scheduler.record_rejected();
                        header.last_error.store(code as u32, Ordering::Release);
                    }
                }
            }
        }
        if did_work {
            header.cmd_head.store(head, Ordering::Release);
        }

        // 3. Harvest completed storage reads and advance fused DiskToDev ops to DMA queue.
        io_completions.clear();
        if args.io_backend.poll_completions(&mut io_completions).is_ok() && !io_completions.is_empty()
        {
            did_work = true;
            for c in io_completions.drain(..) {
                if let Some(notice) = scheduler.complete_io(c.op_id, c.ok) {
                    publish_notice(notice, true);
                }
            }
        }

        // 4. Harvest completed Copy Engine DMA events (in FIFO stream order).
        while let Some(front) = pending_dma_events.front() {
            let status = unsafe { (driver.event_query)(front.event) };
            if status == CUDA_ERROR_NOT_READY {
                break;
            }
            let done = pending_dma_events.pop_front().unwrap();
            free_events.push(done.event);
            did_work = true;
            let ok = status == 0;
            match done.completion_action {
                EventCompletionAction::None => {}
                EventCompletionAction::HostOnly(slot, val) => {
                    // Device word was already written in-order via cuStreamWriteValue64_v2;
                    // mirror the host completion word idempotently so host consumers observe it too.
                    unsafe {
                        (&*host_comp_base.add(slot as usize)).store(val, Ordering::Release);
                    }
                }
                EventCompletionAction::HostAndDevice(slot, val) => {
                    signal_completion_slot(slot, val);
                }
            }
            if let Some(notice) = scheduler.complete_dma(done.op_id, ok) {
                publish_notice(notice, false);
            }
        }

        // 5. Submit highest-priority eligible Copy Engine DMAs (DEMAND jumps ahead of background).
        while !free_events.is_empty() {
            let Some(dma) = scheduler.pop_next_dma() else {
                break;
            };
            did_work = true;
            let ev = free_events.pop().unwrap();
            let src_ptr = match (dma.host_offset, dma.bounce_slot) {
                (Some(off), _) => (args.host_pool_ptr + off as usize) as *const std::ffi::c_void,
                (None, Some(slot)) => {
                    (args.bounce_pool_ptr + slot * args.bounce_slot_bytes as usize)
                        as *const std::ffi::c_void
                }
                (None, None) => {
                    free_events.push(ev);
                    if let Some(notice) = scheduler.complete_dma(dma.op_id, false) {
                        publish_notice(notice, true);
                    }
                    continue;
                }
            };
            let dst_addr = args.config.device_pool_base + dma.device_offset;
            let copy_status = unsafe {
                (driver.upload_async)(dst_addr, src_ptr, dma.nbytes as usize, copy_stream)
            };
            let mut completion_action = EventCompletionAction::None;
            let mut signal_status = 0;
            if copy_status == 0 {
                if let Some(slot) = dma.completion_slot {
                    if args.use_write_value64 {
                        let writes_device_word = args.config.device_completions_base != 0;
                        let target_addr = if writes_device_word {
                            args.config.device_completions_base + u64::from(slot) * 8
                        } else {
                            // Mapped host completion word address equals host pointer under UVA.
                            let mut gpu_ptr = 0u64;
                            let host_ptr = unsafe { host_comp_base.add(slot as usize) } as Handle;
                            if unsafe { (driver.host_device)(&mut gpu_ptr, host_ptr, 0) } == 0 {
                                gpu_ptr
                            } else {
                                0
                            }
                        };
                        if target_addr != 0 {
                            let write_fn = driver.stream_write_value64.unwrap();
                            signal_status = unsafe {
                                write_fn(
                                    copy_stream,
                                    target_addr,
                                    dma.signal_value,
                                    CU_STREAM_WRITE_VALUE_DEFAULT,
                                )
                            };
                            if signal_status == 0 && writes_device_word {
                                completion_action =
                                    EventCompletionAction::HostOnly(slot, dma.signal_value);
                            }
                        } else {
                            completion_action =
                                EventCompletionAction::HostAndDevice(slot, dma.signal_value);
                        }
                    } else {
                        completion_action =
                            EventCompletionAction::HostAndDevice(slot, dma.signal_value);
                    }
                }
            }
            let rec_status = if copy_status == 0 && signal_status == 0 {
                unsafe { (driver.event_record)(ev, copy_stream) }
            } else {
                -1
            };
            if copy_status == 0 && signal_status == 0 && rec_status == 0 {
                pending_dma_events.push_back(PendingEventDma {
                    op_id: dma.op_id,
                    event: ev,
                    completion_action,
                });
            } else {
                free_events.push(ev);
                if let Some(notice) = scheduler.complete_dma(dma.op_id, false) {
                    publish_notice(notice, true);
                }
            }
        }

        // 6. Submit highest-priority eligible storage reads (DEMAND jumps ahead of background).
        let mut submitted_io = false;
        while let Some(io_op) = scheduler.pop_next_io() {
            did_work = true;
            let dst_ptr = match (io_op.host_offset, io_op.bounce_slot) {
                (Some(off), _) => (args.host_pool_ptr + off as usize) as *mut u8,
                (None, Some(slot)) => {
                    (args.bounce_pool_ptr + slot * args.bounce_slot_bytes as usize) as *mut u8
                }
                (None, None) => {
                    if let Some(notice) = scheduler.complete_io(io_op.op_id, false) {
                        publish_notice(notice, true);
                    }
                    continue;
                }
            };
            let res = unsafe {
                args.io_backend.submit_read(
                    io_op.op_id,
                    io_op.extent.file_index,
                    io_op.extent.offset,
                    dst_ptr,
                    io_op.extent.nbytes,
                )
            };
            if res.is_ok() {
                submitted_io = true;
            } else if let Some(notice) = scheduler.complete_io(io_op.op_id, false) {
                publish_notice(notice, true);
            }
        }
        if submitted_io {
            if args.io_backend.flush().is_err() {
                header
                    .last_error
                    .store(ErrorCode::IoFailure as u32, Ordering::Release);
            }
        }

        if did_work {
            sync_telemetry(&scheduler);
            idle_spins = 0;
        } else {
            idle_spins = idle_spins.saturating_add(1);
            let has_inflight =
                scheduler.inflight_io_count() > 0 || scheduler.inflight_dma_count() > 0;
            if has_inflight {
                if idle_spins < BUSY_SPIN_LIMIT {
                    std::hint::spin_loop();
                } else if idle_spins < IDLE_SPIN_LIMIT {
                    thread::yield_now();
                } else {
                    thread::sleep(BUSY_PARK_INTERVAL);
                }
            } else if idle_spins < IDLE_SPIN_LIMIT {
                std::hint::spin_loop();
            } else {
                thread::sleep(IDLE_PARK_INTERVAL);
            }
        }
    }

    // Shutdown drain sequence: drop queued work, cancel/drain storage I/O, drain Copy Engine stream.
    let _ = scheduler.begin_drain();
    header
        .worker_state
        .store(ChannelState::Draining as u32, Ordering::Release);
    args.atomic_state
        .store(ChannelState::Draining as u32, Ordering::Release);

    io_completions.clear();
    let io_drained = args
        .io_backend
        .cancel_and_drain(DRAIN_TIMEOUT, &mut io_completions);
    let _ = args.io_backend.poll_completions(&mut io_completions);
    for c in io_completions.drain(..) {
        let _ = scheduler.complete_io(c.op_id, c.ok);
    }

    let deadline = Instant::now() + DRAIN_TIMEOUT;
    let mut stream_drained = false;
    loop {
        let copy_status = unsafe { (driver.stream_query)(copy_stream) };
        let sig_status = unsafe { (driver.stream_query)(signal_stream) };
        if copy_status == 0 && sig_status == 0 {
            stream_drained = true;
            break;
        }
        let copy_ok = copy_status == 0 || copy_status == CUDA_ERROR_NOT_READY;
        let sig_ok = sig_status == 0 || sig_status == CUDA_ERROR_NOT_READY;
        if !copy_ok || !sig_ok || Instant::now() >= deadline {
            break;
        }
        thread::sleep(Duration::from_millis(1));
    }
    if stream_drained {
        while let Some(done) = pending_dma_events.pop_front() {
            let _ = scheduler.complete_dma(done.op_id, true);
            free_events.push(done.event);
        }
        for ev in free_events.drain(..) {
            unsafe {
                let _ = (driver.event_destroy)(ev);
            }
        }
    }

    let ok = scheduler.finish_drain(io_drained && stream_drained).is_ok();
    sync_telemetry(&scheduler);
    ok
}

#[cfg(test)]
mod cuda_tests {
    use super::*;
    use crate::{
        async_transfer::ring::{
            BOUNCE_HOST_OFFSET, NO_COMPLETION_SLOT, Opcode, Priority, required_control_bytes,
        },
        runtime_core::driver::CU_MEMHOSTREGISTER_DEVICEMAP,
    };
    use std::io::Write;

    #[test]
    fn live_cuda_async_transfer_end_to_end() {
        if std::env::var_os("FLARE_RUN_CUDA_TESTS").as_deref() != Some(std::ffi::OsStr::new("1")) {
            return;
        }
        let driver = Arc::new(Driver::load().expect("load CUDA driver"));
        unsafe {
            driver.check("cuInit", (driver.init)(0)).unwrap();
        }
        let mut device = 0;
        let mut context = null_mut();
        unsafe {
            driver.check("cuDeviceGet", (driver.device)(&mut device, 0)).unwrap();
            driver
                .check("cuCtxCreate_v2", (driver.context_create)(&mut context, 0, device))
                .unwrap();
        }

        // Create a real O_DIRECT-compatible file with 4 distinct 64 KiB extents.
        let dir = std::env::temp_dir().join(format!(
            "flare-async-xfer-cuda-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let file_path = dir.join("extents.bin");
        let extent_bytes: usize = 64 * 1024;
        let mut patterns: Vec<Vec<u8>> = Vec::new();
        {
            let mut f = std::fs::File::create(&file_path).unwrap();
            for ext in 0..4u8 {
                let buf: Vec<u8> = (0..extent_bytes)
                    .map(|i| ext.wrapping_mul(53).wrapping_add((i & 0xff) as u8))
                    .collect();
                f.write_all(&buf).unwrap();
                patterns.push(buf);
            }
            f.sync_all().unwrap();
        }

        let open_direct_file = || -> std::fs::File {
            #[cfg(target_os = "linux")]
            {
                use std::os::unix::fs::OpenOptionsExt;
                std::fs::OpenOptions::new()
                    .read(true)
                    .custom_flags(libc::O_DIRECT)
                    .open(&file_path)
                    .unwrap()
            }
            #[cfg(not(target_os = "linux"))]
            {
                std::fs::File::open(&file_path).unwrap()
            }
        };

        let make_backend = |f: std::fs::File| -> Box<dyn IoBackend> {
            #[cfg(target_os = "linux")]
            {
                Box::new(
                    crate::async_transfer::io_backend::linux_uring::IoUringBackend::new(vec![f])
                        .unwrap(),
                )
            }
            #[cfg(not(target_os = "linux"))]
            {
                Box::new(crate::async_transfer::io_backend::PreadBackend::new(vec![f]))
            }
        };

        let extents: Vec<ExtentEntry> = (0..4u64)
            .map(|i| ExtentEntry {
                file_index: 0,
                offset: i * extent_bytes as u64,
                nbytes: extent_bytes as u64,
            })
            .collect();

        // Allocate device pool, device completion array, and mapped-host control region.
        let dev_pool_bytes = 2usize << 20;
        let completion_slots = 32u32;
        let ring_capacity = 64u32;
        let ctrl_bytes = required_control_bytes(ring_capacity, completion_slots).unwrap() as usize;
        let ctrl_alloc_bytes = ctrl_bytes.div_ceil(4096) * 4096;

        let mut dev_pool = 0u64;
        let mut dev_comp = 0u64;
        let ctrl_ptr = unsafe {
            driver
                .check("cuMemAlloc_v2(pool)", (driver.allocate)(&mut dev_pool, dev_pool_bytes))
                .unwrap();
            driver
                .check(
                    "cuMemAlloc_v2(comp)",
                    (driver.allocate)(&mut dev_comp, completion_slots as usize * 8),
                )
                .unwrap();
            driver
                .check("cuMemsetD8_v2(pool)", (driver.zero)(dev_pool, 0, dev_pool_bytes))
                .unwrap();
            driver
                .check(
                    "cuMemsetD8_v2(comp)",
                    (driver.zero)(dev_comp, 0, completion_slots as usize * 8),
                )
                .unwrap();
            let p = libc::mmap(
                null_mut(),
                ctrl_alloc_bytes,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                -1,
                0,
            );
            assert_ne!(p, libc::MAP_FAILED);
            driver
                .check(
                    "cuMemHostRegister_v2(ctrl)",
                    (driver.host_register)(
                        p,
                        ctrl_alloc_bytes,
                        CU_MEMHOSTREGISTER_PORTABLE | CU_MEMHOSTREGISTER_DEVICEMAP,
                    ),
                )
                .unwrap();
            p
        };

        let push_cmd = |ctrl_addr: usize, cmd: TransferCommand| {
            let header = unsafe { &*(ctrl_addr as *const ControlHeader) };
            let ring_base = (ctrl_addr + HEADER_BYTES) as *mut TransferCommand;
            let tail = header.cmd_tail.load(Ordering::Relaxed);
            let idx = (tail & (ring_capacity as u64 - 1)) as usize;
            unsafe {
                std::ptr::write_volatile(ring_base.add(idx), cmd);
            }
            header.cmd_tail.store(tail + 1, Ordering::Release);
        };

        let wait_host_comp = |ctrl_addr: usize, slot: u32, expected: u64| {
            let off = host_completions_offset(ring_capacity).unwrap() as usize;
            let ptr = (ctrl_addr + off) as *const AtomicU64;
            let start = Instant::now();
            while start.elapsed() < Duration::from_secs(5) {
                if unsafe { (&*ptr.add(slot as usize)).load(Ordering::Acquire) } == expected {
                    return;
                }
                thread::sleep(Duration::from_micros(50));
            }
            panic!("timed out waiting for host completion slot {slot} == {expected}");
        };

        let wait_dev_comp = |slot: u32, expected: u64| {
            let start = Instant::now();
            let mut val = 0u64;
            while start.elapsed() < Duration::from_secs(5) {
                unsafe {
                    driver
                        .check(
                            "cuMemcpyDtoH_v2(comp)",
                            (driver.download)(
                                (&mut val as *mut u64).cast(),
                                dev_comp + u64::from(slot) * 8,
                                8,
                            ),
                        )
                        .unwrap();
                }
                if val == expected {
                    return;
                }
                thread::sleep(Duration::from_micros(50));
            }
            panic!("timed out waiting for device completion slot {slot} == {expected} (got {val})");
        };

        // 1. Test 3-tier path: DISK_TO_HOST -> HOST_TO_DEV -> cuStreamWriteValue64_v2 + invalid cmd rejection.
        {
            let cfg = ChannelConfig {
                name: "cuda-3tier".into(),
                device_pool_base: dev_pool,
                device_pool_bytes: dev_pool_bytes as u64,
                host_pool_bytes: 2 << 20,
                control_address: ctrl_ptr as usize,
                control_bytes: ctrl_alloc_bytes,
                device_completions_base: dev_comp,
                completion_slots,
                ring_capacity,
                alignment: 4096,
                extents: extents.clone(),
            };
            let rt = unsafe {
                AsyncTransferRuntime::new(
                    cfg,
                    driver.clone(),
                    context,
                    device,
                    make_backend(open_direct_file()),
                )
                .unwrap()
            };
            let header = unsafe { &*(ctrl_ptr as *const ControlHeader) };
            assert_eq!(header.abi_version, ABI_VERSION);
            assert_eq!(header.device_pool_bytes, dev_pool_bytes as u64);
            assert_eq!(header.host_pool_bytes, 2 << 20);
            assert_eq!(header.extent_count, 4);
            assert_ne!(header.flags & FLAG_DEVICE_COMPLETIONS, 0);
            assert_ne!(header.flags & FLAG_STREAM_WRITE_VALUE64, 0);

            rt.start().unwrap();

            // DISK_TO_HOST extent 1 -> host_offset 0.
            push_cmd(
                ctrl_ptr as usize,
                TransferCommand {
                    opcode: Opcode::DiskToHost as u32,
                    priority: Priority::Warm as u32,
                    extent_id: 1,
                    completion_slot: 0,
                    host_offset: 0,
                    device_offset: 0,
                    nbytes: extent_bytes as u64,
                    epoch: 1,
                    signal_value: 1001,
                    _reserved: 0,
                },
            );
            wait_host_comp(ctrl_ptr as usize, 0, 1001);
            wait_dev_comp(0, 1001);

            // HOST_TO_DEV host_offset 0 -> device_offset 64 KiB, signaled via cuStreamWriteValue64_v2.
            push_cmd(
                ctrl_ptr as usize,
                TransferCommand {
                    opcode: Opcode::HostToDev as u32,
                    priority: Priority::Demand as u32,
                    extent_id: 0,
                    completion_slot: 1,
                    host_offset: 0,
                    device_offset: extent_bytes as u64,
                    nbytes: extent_bytes as u64,
                    epoch: 1,
                    signal_value: 2002,
                    _reserved: 0,
                },
            );
            wait_dev_comp(1, 2002);
            wait_host_comp(ctrl_ptr as usize, 1, 2002);

            let mut readback = vec![0u8; extent_bytes];
            unsafe {
                driver
                    .check(
                        "cuMemcpyDtoH_v2(ext1)",
                        (driver.download)(
                            readback.as_mut_ptr().cast(),
                            dev_pool + extent_bytes as u64,
                            extent_bytes,
                        ),
                    )
                    .unwrap();
            }
            assert_eq!(readback, patterns[1]);

            // Fused DISK_TO_DEV with caller host_offset (extent 2 -> host 64 KiB -> dev 128 KiB).
            push_cmd(
                ctrl_ptr as usize,
                TransferCommand {
                    opcode: Opcode::DiskToDev as u32,
                    priority: Priority::Demand as u32,
                    extent_id: 2,
                    completion_slot: 2,
                    host_offset: extent_bytes as u64,
                    device_offset: 2 * extent_bytes as u64,
                    nbytes: extent_bytes as u64,
                    epoch: 2,
                    signal_value: 3003,
                    _reserved: 0,
                },
            );
            wait_dev_comp(2, 3003);
            wait_host_comp(ctrl_ptr as usize, 2, 3003);
            unsafe {
                driver
                    .check(
                        "cuMemcpyDtoH_v2(ext2)",
                        (driver.download)(
                            readback.as_mut_ptr().cast(),
                            dev_pool + 2 * extent_bytes as u64,
                            extent_bytes,
                        ),
                    )
                    .unwrap();
            }
            assert_eq!(readback, patterns[2]);

            // Out-of-range extent is rejected cleanly without harming the channel.
            push_cmd(
                ctrl_ptr as usize,
                TransferCommand {
                    opcode: Opcode::DiskToHost as u32,
                    priority: Priority::Warm as u32,
                    extent_id: 99,
                    completion_slot: NO_COMPLETION_SLOT,
                    host_offset: 0,
                    device_offset: 0,
                    nbytes: extent_bytes as u64,
                    epoch: 2,
                    signal_value: 0,
                    _reserved: 0,
                },
            );
            // Follow with CancelEpoch so we have a deterministic barrier after the invalid command.
            push_cmd(
                ctrl_ptr as usize,
                TransferCommand {
                    opcode: Opcode::CancelEpoch as u32,
                    priority: Priority::Demand as u32,
                    extent_id: 0,
                    completion_slot: 3,
                    host_offset: 0,
                    device_offset: 0,
                    nbytes: 0,
                    epoch: 5,
                    signal_value: 5005,
                    _reserved: 0,
                },
            );
            wait_host_comp(ctrl_ptr as usize, 3, 5005);
            wait_dev_comp(3, 5005);

            let snap = rt.snapshot();
            assert_eq!(snap.rejected_cmds, 1);
            assert_eq!(snap.last_error, ErrorCode::ExtentOutOfRange as u32);
            assert_eq!(snap.bytes_disk_to_host, extent_bytes as u64);
            assert_eq!(snap.bytes_host_to_dev, extent_bytes as u64);
            assert_eq!(snap.bytes_disk_to_dev, extent_bytes as u64);

            rt.stop().unwrap();
            assert_eq!(rt.state(), ChannelState::Stopped);
            assert_eq!(header.active_inflight.load(Ordering::Acquire), 0);
        }

        // 2. Test RAM=0 fused DISK_TO_DEV using internal pinned bounce pool (BOUNCE_HOST_OFFSET).
        {
            unsafe {
                driver
                    .check("cuMemsetD8_v2(comp)", (driver.zero)(dev_comp, 0, completion_slots as usize * 8))
                    .unwrap();
            }
            let cfg = ChannelConfig {
                name: "cuda-ram0-bounce".into(),
                device_pool_base: dev_pool,
                device_pool_bytes: dev_pool_bytes as u64,
                host_pool_bytes: 0,
                control_address: ctrl_ptr as usize,
                control_bytes: ctrl_alloc_bytes,
                device_completions_base: dev_comp,
                completion_slots,
                ring_capacity,
                alignment: 4096,
                extents: extents.clone(),
            };
            let rt = unsafe {
                AsyncTransferRuntime::new(
                    cfg,
                    driver.clone(),
                    context,
                    device,
                    make_backend(open_direct_file()),
                )
                .unwrap()
            };
            assert_eq!(rt.host_pool_bytes(), 0);
            rt.start().unwrap();

            push_cmd(
                ctrl_ptr as usize,
                TransferCommand {
                    opcode: Opcode::DiskToDev as u32,
                    priority: Priority::Demand as u32,
                    extent_id: 3,
                    completion_slot: 4,
                    host_offset: BOUNCE_HOST_OFFSET,
                    device_offset: 3 * extent_bytes as u64,
                    nbytes: extent_bytes as u64,
                    epoch: 1,
                    signal_value: 4004,
                    _reserved: 0,
                },
            );
            wait_dev_comp(4, 4004);
            wait_host_comp(ctrl_ptr as usize, 4, 4004);

            let mut readback = vec![0u8; extent_bytes];
            unsafe {
                driver
                    .check(
                        "cuMemcpyDtoH_v2(ext3)",
                        (driver.download)(
                            readback.as_mut_ptr().cast(),
                            dev_pool + 3 * extent_bytes as u64,
                            extent_bytes,
                        ),
                    )
                    .unwrap();
            }
            assert_eq!(readback, patterns[3]);
            rt.stop().unwrap();
            assert_eq!(rt.state(), ChannelState::Stopped);
            let header = unsafe { &*(ctrl_ptr as *const ControlHeader) };
            assert_eq!(header.active_inflight.load(Ordering::Acquire), 0);
        }

        unsafe {
            let _ = (driver.host_unregister)(ctrl_ptr);
            libc::munmap(ctrl_ptr, ctrl_alloc_bytes);
            let _ = (driver.free)(dev_comp);
            let _ = (driver.free)(dev_pool);
            let _ = (driver.context_destroy)(context);
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
}

#[cfg(test)]
mod unit_tests {
    use super::*;

    #[test]
    fn bounce_pool_geometry_rounds_before_capping_and_never_exceeds_reserve() {
        // Normal 4 KiB alignment with 16 MiB extent stays bounded below 512 MiB.
        assert_eq!(
            bounce_pool_geometry(16 << 20, 4096),
            (DEFAULT_BOUNCE_SLOTS, 16 << 20)
        );
        assert_eq!(max_bounce_pool_bytes(4096), MAX_BOUNCE_POOL_BYTES);

        // Extent larger than MAX_BOUNCE_SLOT_BYTES disables bounce staging instead of truncating.
        assert_eq!(bounce_pool_geometry((32 << 20) + 4096, 4096), (0, 0));

        // Large alignment (> 32 MiB) disables bounce staging in both allocator and VRAM reserve.
        assert_eq!(bounce_pool_geometry(4096, 64 << 20), (0, 0));
        assert_eq!(max_bounce_pool_bytes(64 << 20), 0);
        assert_eq!(bounce_pool_geometry(4096, 1 << 30), (0, 0));
        assert_eq!(max_bounce_pool_bytes(1 << 30), 0);

        // Zero extent or invalid alignment disables bounce staging.
        assert_eq!(bounce_pool_geometry(0, 4096), (0, 0));
        assert_eq!(bounce_pool_geometry(4096, 0), (0, 0));
        assert_eq!(bounce_pool_geometry(4096, 6000), (0, 0));
    }
}
