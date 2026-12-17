/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Bounded, direct-I/O row gathering into the same buffers used by resident tables.

use super::{GatherOutcome, Stats, cache::RowCache};
use crate::{Result, os::ThpAdvice, startup::Phase};
#[cfg(unix)]
use io_uring::{EnterFlags, IoUring, opcode, types};
use std::{
    fs::File,
    sync::{Arc, atomic::Ordering},
    time::Instant,
};

#[cfg(unix)]
use std::os::fd::{AsRawFd, FromRawFd};

#[cfg(test)]
use std::path::Path;

#[cfg(windows)]
mod windows;

const BLOCK: usize = 4096;
const CHUNK: usize = 64 << 10;
const DEPTH: usize = 128;
const LOAD_CHUNK: usize = 8 << 20;
pub(crate) const MAX_LOAD_READERS: usize = 16;
/// Upper bound on preallocated uncached coalesced disk gather scratch bytes per table.
const DISK_BATCH_SCRATCH_MAX_BYTES: usize = 8 << 20;
#[cfg(test)]
const PARALLEL_GATHER_MIN_ROWS: usize = 2048;
const MAX_GATHER_THREADS: usize = 36;
const PREFETCH_DISTANCE: usize = 8;
const LOOKUP_PREFETCH_DISTANCE: usize = 16;
const GATHER_BYTES_PER_THREAD: usize = 128 << 10;
/// Target bytes per persistent `GatherPool` worker for cached hit copies and miss scatters.
const CACHED_HIT_BYTES_PER_THREAD: usize = 64 << 10;
/// Minimum staged row count to activate x86_64 non-temporal weight stores.
const NT_STORE_MIN_ROWS: usize = 256;
/// Minimum unique cache misses required to scatter `miss_output` in destination order on `GatherPool`.
const MISS_SCATTER_PARALLEL_MIN_MISSES: usize = 256;
/// Sentinel in `row_sources` indicating a destination row is skipped during the current pass.
const ROW_SOURCE_SKIP: usize = usize::MAX;
/// Sentinel in `row_sources` indicating a `-1` padding row that must be zero-filled.
const ROW_SOURCE_ZERO: usize = usize::MAX - 1;

/// Aggregate concurrency limiter shared across all Engram startup loader groups, tables, and
/// planes so concurrent direct-I/O worker threads and multi-segment bounce buffers stay bounded
/// at `<= max_active` (`MAX_LOAD_READERS`).
pub(crate) struct LoaderBudget {
    state: std::sync::Mutex<usize>,
    ready: std::sync::Condvar,
    max_active: usize,
    #[cfg(test)]
    peak_active: std::sync::atomic::AtomicUsize,
}

pub(crate) struct LoaderPermit<'a> {
    budget: &'a LoaderBudget,
}

impl LoaderBudget {
    pub(crate) fn new(max_active: usize) -> Self {
        Self {
            state: std::sync::Mutex::new(0),
            ready: std::sync::Condvar::new(),
            max_active: max_active.max(1),
            #[cfg(test)]
            peak_active: std::sync::atomic::AtomicUsize::new(0),
        }
    }

    pub(crate) fn acquire(&self) -> LoaderPermit<'_> {
        let mut active = self
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        while *active >= self.max_active {
            active = self
                .ready
                .wait(active)
                .unwrap_or_else(|poisoned| poisoned.into_inner());
        }
        *active += 1;
        #[cfg(test)]
        self.peak_active.fetch_max(*active, Ordering::Relaxed);
        LoaderPermit { budget: self }
    }

    #[cfg(test)]
    pub(crate) fn peak_active(&self) -> usize {
        self.peak_active.load(Ordering::Relaxed)
    }
}

impl Drop for LoaderPermit<'_> {
    fn drop(&mut self) {
        let mut active = self
            .budget
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        *active = active.saturating_sub(1);
        self.budget.ready.notify_one();
    }
}

/// Default cap on CPU threads one RAM-resident gather fans out across.
pub fn default_gather_threads() -> usize {
    static THREADS: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *THREADS.get_or_init(|| {
        std::thread::available_parallelism()
            .map(usize::from)
            .unwrap_or(1)
            .clamp(1, MAX_GATHER_THREADS)
    })
}

/// Returns `(active_lanes, reads_per_lane)` when a read batch exceeds one lane's queue depth.
/// Each worker owns `DEPTH / lanes` slots, so fanning out once `reads > lane_depth` preserves
/// full multi-worker queue depth for batches up to `DEPTH` reads.
fn lane_fanout(reads: usize, lanes: usize) -> Option<(usize, usize)> {
    if lanes <= 1 {
        return None;
    }
    let lane_depth = DEPTH / lanes;
    if reads <= lane_depth {
        return None;
    }
    let active_lanes = reads.div_ceil(lane_depth).min(lanes);
    Some((active_lanes, reads.div_ceil(active_lanes)))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PlaneSegment {
    pub file: usize,
    pub offset: u64,
    pub nbytes: usize,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Plane {
    pub segments: Vec<PlaneSegment>,
    pub nbytes: usize,
    pub row_bytes: usize,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Planes {
    pub weights: Plane,
    pub scales: Option<Plane>,
}

impl Planes {
    #[cfg(test)]
    pub(crate) fn single(weights: Plane) -> Self {
        Self {
            weights,
            scales: None,
        }
    }

    #[cfg(test)]
    pub(crate) fn two(weights: Plane, scales: Plane) -> Self {
        Self {
            weights,
            scales: Some(scales),
        }
    }

    pub(crate) fn row_bytes(&self) -> usize {
        self.weights.row_bytes + self.scales.as_ref().map_or(0, |plane| plane.row_bytes)
    }

    pub(crate) fn scale_row_bytes(&self) -> usize {
        self.scales.as_ref().map_or(0, |plane| plane.row_bytes)
    }

    pub(crate) fn total_nbytes(&self) -> u128 {
        self.weights.nbytes as u128 + self.scales.as_ref().map_or(0, |plane| plane.nbytes as u128)
    }

    pub(crate) fn iter(&self) -> impl Iterator<Item = &Plane> {
        std::iter::once(&self.weights).chain(self.scales.as_ref())
    }

    pub(crate) fn iter_mut(&mut self) -> impl Iterator<Item = &mut Plane> {
        std::iter::once(&mut self.weights).chain(self.scales.as_mut())
    }
}

impl Plane {
    pub(crate) fn single(file: usize, offset: u64, nbytes: usize, row_bytes: usize) -> Self {
        Self {
            segments: vec![PlaneSegment {
                file,
                offset,
                nbytes,
            }],
            nbytes,
            row_bytes,
        }
    }

    pub(crate) fn from_segments(segments: Vec<PlaneSegment>, row_bytes: usize) -> Result<Self> {
        if segments.is_empty() || row_bytes == 0 {
            return Err("embedding plane requires at least one non-empty row segment".into());
        }
        let mut nbytes = 0usize;
        for seg in &segments {
            if seg.nbytes == 0 || seg.nbytes % row_bytes != 0 {
                return Err("embedding plane segment length must be a positive multiple of row width".into());
            }
            nbytes = nbytes
                .checked_add(seg.nbytes)
                .ok_or("embedding plane exceeds host range")?;
        }
        Ok(Self {
            segments,
            nbytes,
            row_bytes,
        })
    }

    pub(crate) fn resident_skip(&self) -> usize {
        if let [seg] = self.segments.as_slice() {
            (seg.offset % BLOCK as u64) as usize
        } else {
            0
        }
    }

    pub(crate) fn locate_row(&self, id: u64) -> Option<(usize, u64)> {
        let mut byte_offset = id.checked_mul(self.row_bytes as u64)?;
        if let [seg] = self.segments.as_slice() {
            if byte_offset.checked_add(self.row_bytes as u64)? > seg.nbytes as u64 {
                return None;
            }
            return Some((seg.file, seg.offset.checked_add(byte_offset)?));
        }
        for seg in &self.segments {
            if byte_offset < seg.nbytes as u64 {
                if byte_offset.checked_add(self.row_bytes as u64)? > seg.nbytes as u64 {
                    return None;
                }
                return Some((seg.file, seg.offset.checked_add(byte_offset)?));
            }
            byte_offset -= seg.nbytes as u64;
        }
        None
    }

    pub(crate) fn resident_bytes(&self) -> Result<usize> {
        self.resident_skip()
            .checked_add(self.nbytes)
            .and_then(|n| n.checked_add(BLOCK - 1))
            .map(|n| (n / BLOCK * BLOCK).max(BLOCK))
            .ok_or_else(|| "resident embedding allocation exceeds host range".into())
    }
}

#[derive(Clone, Copy)]
struct Fragment {
    file: usize,
    source: u64,
    destination: usize,
    nbytes: usize,
}

struct Read {
    file: usize,
    offset: u64,
    nbytes: usize,
    required: usize,
    fragments: std::ops::Range<usize>,
}

struct Aligned(usize, usize);
impl Aligned {
    fn new(nbytes: usize) -> Result<Self> {
        Ok(Self(
            crate::os::allocate_aligned(nbytes).map_err(|e| format!("Engram allocation: {e}"))?,
            nbytes,
        ))
    }
    fn at(&self, slot: usize) -> *mut u8 {
        (self.0 + slot * CHUNK) as *mut u8
    }
}

#[cfg(test)]
pub(super) fn open_file(path: &Path) -> Result<File> {
    crate::os::direct_file(path, false).map_err(|e| format!("open Engram core: {e}").into())
}

pub(crate) struct Resident {
    #[cfg(unix)]
    storage: ResidentMapping,
    #[cfg(windows)]
    storage: Aligned,
    /// The sealed memfd backing a shareable resident plane (`None` for process-private tables).
    #[cfg(unix)]
    file: Option<File>,
    skip: usize,
    nbytes: usize,
}

#[cfg(unix)]
struct ResidentMapping {
    address: usize,
    nbytes: usize,
}

#[cfg(unix)]
impl ResidentMapping {
    #[cfg(target_os = "linux")]
    fn open_readonly_view(file: &File) -> std::io::Result<File> {
        File::open(format!("/proc/self/fd/{}", file.as_raw_fd()))
    }

    fn map_fd(fd: std::os::fd::RawFd, nbytes: usize, protection: i32) -> std::io::Result<usize> {
        let address = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                nbytes,
                protection,
                libc::MAP_SHARED,
                fd,
                0,
            )
        };
        if address == libc::MAP_FAILED {
            Err(std::io::Error::last_os_error())
        } else {
            Ok(address as usize)
        }
    }

    fn new(file: &File, nbytes: usize, writable: bool, thp: ThpAdvice) -> Result<Self> {
        let protection = libc::PROT_READ | if writable { libc::PROT_WRITE } else { 0 };
        // Linux kernels prior to 6.7 refuse `MAP_SHARED | PROT_READ` on a write-sealed
        // memfd through an `O_RDWR` descriptor because the VMA retains `VM_MAYWRITE`.
        // Reopening `/proc/self/fd/<fd>` read-only yields a file description without
        // write permission so the mapping succeeds on every kernel while referencing
        // the same sealed backing pages.
        #[cfg(target_os = "linux")]
        let (readonly_view, reopen_error) = if !writable {
            match Self::open_readonly_view(file) {
                Ok(ro) => (Some(ro), None),
                Err(error) => (None, Some(error)),
            }
        } else {
            (None, None)
        };
        #[cfg(target_os = "linux")]
        let map_fd = readonly_view
            .as_ref()
            .map_or(file.as_raw_fd(), |ro| ro.as_raw_fd());
        #[cfg(not(target_os = "linux"))]
        let map_fd = file.as_raw_fd();

        let address = Self::map_fd(map_fd, nbytes, protection).map_err(|error| {
            #[cfg(target_os = "linux")]
            if !writable && error.raw_os_error() == Some(libc::EPERM) {
                return match &reopen_error {
                    Some(reopen) => format!(
                        "map resident embedding table: {error} (/proc/self/fd reopen failed: {reopen}; kernels older than 6.7 require a read-only fd to map a write-sealed memfd)"
                    ),
                    None => format!(
                        "map resident embedding table: {error} (kernels older than 6.7 require /proc/self/fd to map a write-sealed memfd read-only)"
                    ),
                };
            }
            format!("map resident embedding table: {error}")
        })?;
        let mapping = Self { address, nbytes };
        if writable {
            mapping.apply_thp_advice(thp)?;
        }
        // The sealed read-only remap has its own page tables, even after loading
        // populated the backing RAM. Prepare them before row delivery starts.
        if !writable
            && unsafe {
                libc::madvise(
                    address as *mut libc::c_void,
                    nbytes,
                    libc::MADV_POPULATE_READ,
                )
            } != 0
        {
            let error = std::io::Error::last_os_error();
            return Err(format!("populate resident embedding page tables: {error}").into());
        }
        Ok(mapping)
    }

    /// Process-private anonymous memory of `nbytes`, applying the requested `thp` advice.
    /// Avoids memfd shmem page-fault lock contention across parallel reader threads during
    /// single-process loading while preserving host-probed THP policy.
    fn anonymous(nbytes: usize, thp: ThpAdvice) -> Result<Self> {
        if nbytes == 0 {
            return Err("map private embedding table: mapping length must be non-zero".into());
        }
        let nbytes = nbytes
            .checked_next_multiple_of(crate::os::page_size())
            .ok_or("map private embedding table: size overflows host range")?;
        let address = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                nbytes,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                -1,
                0,
            )
        };
        if address == libc::MAP_FAILED {
            return Err(format!(
                "map private embedding table: {}",
                std::io::Error::last_os_error()
            )
            .into());
        }
        let mapping = Self {
            address: address as usize,
            nbytes,
        };
        mapping.apply_thp_advice(thp)?;
        Ok(mapping)
    }

    fn apply_thp_advice(&self, thp: ThpAdvice) -> Result<()> {
        #[cfg(target_os = "linux")]
        {
            let advice = match thp {
                ThpAdvice::Default => None,
                ThpAdvice::Huge => Some(libc::MADV_HUGEPAGE),
                ThpAdvice::NoHuge => Some(libc::MADV_NOHUGEPAGE),
            };
            if let Some(advice) = advice
                && unsafe { libc::madvise(self.address as *mut libc::c_void, self.nbytes, advice) }
                    != 0
            {
                let error = std::io::Error::last_os_error();
                if !matches!(error.raw_os_error(), Some(libc::EINVAL) | Some(libc::EPERM)) {
                    return Err(format!(
                        "apply transparent hugepage advice for embedding table: {error}"
                    )
                    .into());
                }
            }
        }
        #[cfg(not(target_os = "linux"))]
        let _ = thp;
        Ok(())
    }

    fn make_read_only(&self) -> Result<()> {
        if unsafe {
            libc::mprotect(
                self.address as *mut libc::c_void,
                self.nbytes,
                libc::PROT_READ,
            )
        } != 0
        {
            return Err(format!(
                "make resident embedding table read-only: {}",
                std::io::Error::last_os_error()
            )
            .into());
        }
        Ok(())
    }
}

#[cfg(unix)]
impl Drop for ResidentMapping {
    fn drop(&mut self) {
        unsafe { libc::munmap(self.address as *mut libc::c_void, self.nbytes) };
    }
}

#[cfg(unix)]
const RESIDENT_SEALS: i32 =
    libc::F_SEAL_WRITE | libc::F_SEAL_GROW | libc::F_SEAL_SHRINK | libc::F_SEAL_SEAL;

// F_SEAL_FUTURE_WRITE requires Linux 5.1+. The read-only resident mapping also
// uses MADV_POPULATE_READ (Linux 5.14), so this does not raise the existing
// minimum kernel dependency.
#[cfg(target_os = "linux")]
const RESIDENT_FUTURE_SEALS: i32 =
    libc::F_SEAL_FUTURE_WRITE | libc::F_SEAL_GROW | libc::F_SEAL_SHRINK | libc::F_SEAL_SEAL;

#[cfg(unix)]
fn seal_resident_seals(file: &File, seals: i32) -> Result<()> {
    // Kernel-held page references can still make the write seal temporarily busy.
    // Publish only after every required seal succeeds; persistent busy state fails.
    for attempt in 0..4 {
        if unsafe { libc::fcntl(file.as_raw_fd(), libc::F_ADD_SEALS, seals) } == 0 {
            return Ok(());
        }
        let error = std::io::Error::last_os_error();
        if error.raw_os_error() != Some(libc::EBUSY) || attempt == 3 {
            return Err(format!("seal resident embedding table: {error}").into());
        }
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    unreachable!()
}

#[cfg(all(unix, any(test, not(target_os = "linux"))))]
fn seal_resident(file: &File) -> Result<()> {
    seal_resident_seals(file, RESIDENT_SEALS)
}

#[cfg(unix)]
fn has_resident_seals(seals: i32) -> bool {
    if seals & RESIDENT_SEALS == RESIDENT_SEALS {
        return true;
    }
    #[cfg(target_os = "linux")]
    {
        seals & RESIDENT_FUTURE_SEALS == RESIDENT_FUTURE_SEALS
    }
    #[cfg(not(target_os = "linux"))]
    {
        false
    }
}

impl Resident {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn load_plane_cancel(
        files: &[Arc<File>],
        plane: &Plane,
        thp: ThpAdvice,
        readers: usize,
        budget: Option<&LoaderBudget>,
        progress_phase: Option<&Phase>,
        progress_bytes: Option<&std::sync::atomic::AtomicU64>,
        cancel: Option<&std::sync::atomic::AtomicBool>,
    ) -> Result<Self> {
        let readers = readers.clamp(1, MAX_LOAD_READERS);
        let fill = |address: usize, extent: usize, required: usize| -> Result<()> {
            if let [seg] = plane.segments.as_slice() {
                Self::read_single_segment(
                    &files[seg.file],
                    seg.offset,
                    address,
                    extent,
                    required,
                    readers,
                    budget,
                    progress_phase,
                    progress_bytes,
                    cancel,
                )
            } else {
                Self::read_multi_segment(
                    files,
                    plane,
                    address,
                    readers,
                    budget,
                    progress_phase,
                    progress_bytes,
                    cancel,
                )
            }
        };
        Self::initialize_private(plane, thp, fill)
    }

    #[allow(clippy::too_many_arguments)]
    fn read_multi_segment(
        files: &[Arc<File>],
        plane: &Plane,
        address: usize,
        readers: usize,
        budget: Option<&LoaderBudget>,
        progress_phase: Option<&Phase>,
        progress_bytes: Option<&std::sync::atomic::AtomicU64>,
        cancel: Option<&std::sync::atomic::AtomicBool>,
    ) -> Result<()> {
        let readers = readers.clamp(1, MAX_LOAD_READERS);
        let mut destination = 0usize;
        for seg in &plane.segments {
            let end = destination
                .checked_add(seg.nbytes)
                .filter(|end| *end <= plane.nbytes)
                .ok_or("embedding plane segments exceed plane length")?;
            let file = &files[seg.file];
            let seg_offset = seg.offset;
            let seg_nbytes = seg.nbytes;
            let seg_dst = address + destination;
            let worker_count = readers.min(seg_nbytes.div_ceil(LOAD_CHUNK)).max(1);
            let run_worker = |reader: usize| -> Result<()> {
                let _permit = budget.map(LoaderBudget::acquire);
                if cancel.is_some_and(|c| c.load(Ordering::Acquire)) {
                    return Err("resident Engram load cancelled".into());
                }
                // Direct I/O requires BLOCK-aligned buffers, offsets, and read lengths.
                let bounce = Aligned::new(LOAD_CHUNK + 2 * BLOCK)?;
                for begin in
                    (reader * LOAD_CHUNK..seg_nbytes).step_by(worker_count * LOAD_CHUNK)
                {
                    if cancel.is_some_and(|c| c.load(Ordering::Acquire)) {
                        return Err("resident Engram load cancelled".into());
                    }
                    let needed = LOAD_CHUNK.min(seg_nbytes - begin);
                    let raw_start = seg_offset
                        .checked_add(begin as u64)
                        .ok_or("resident Engram file offset exceeds range")?;
                    let lead = (raw_start % BLOCK as u64) as usize;
                    let aligned_start = raw_start - lead as u64;
                    let aligned_len = (lead + needed).div_ceil(BLOCK) * BLOCK;
                    // SAFETY: `bounce` is BLOCK-aligned with length >= LOAD_CHUNK + 2 * BLOCK >= aligned_len.
                    let count = unsafe {
                        crate::os::read_at_raw(
                            file,
                            bounce.0 as *mut u8,
                            aligned_len,
                            aligned_start,
                        )
                    }
                    .map_err(|e| {
                        format!("resident Engram read at {aligned_start}: {e}")
                    })?;
                    let required_bytes = lead + needed;
                    if count < required_bytes {
                        return Err(format!(
                            "resident Engram read at {aligned_start} returned {count}, requires {required_bytes} bytes"
                        )
                        .into());
                    }
                    // SAFETY: Each worker writes a disjoint `[seg_dst + begin .. + needed]` range.
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            (bounce.0 + lead) as *const u8,
                            (seg_dst + begin) as *mut u8,
                            needed,
                        );
                    }
                    if let Some(phase) = progress_phase {
                        phase.advance_bytes(needed as u64);
                    }
                    if let Some(bytes) = progress_bytes {
                        bytes.fetch_add(needed as u64, Ordering::Relaxed);
                    }
                }
                Ok(())
            };
            if worker_count == 1 {
                run_worker(0)?;
            } else {
                std::thread::scope(|scope| -> Result<()> {
                    let mut workers = Vec::with_capacity(worker_count);
                    for reader in 0..worker_count {
                        workers.push(
                            std::thread::Builder::new()
                                .name(format!("flare-table-loader-{reader}"))
                                .spawn_scoped(scope, move || run_worker(reader))
                                .map_err(|e| format!("start resident Engram loader: {e}"))?,
                        );
                    }
                    let mut first_err: Option<crate::Error> = None;
                    for worker in workers {
                        match worker.join() {
                            Ok(Ok(())) => {}
                            Ok(Err(err)) => {
                                if let Some(c) = cancel {
                                    c.store(true, Ordering::Release);
                                }
                                if first_err.is_none() {
                                    first_err = Some(err);
                                }
                            }
                            Err(_) => {
                                if let Some(c) = cancel {
                                    c.store(true, Ordering::Release);
                                }
                                if first_err.is_none() {
                                    first_err = Some("resident Engram loader panicked".into());
                                }
                            }
                        }
                    }
                    if let Some(err) = first_err {
                        return Err(err);
                    }
                    Ok(())
                })?;
            }
            destination = end;
        }
        if destination != plane.nbytes {
            return Err("embedding plane segments do not fill their plane".into());
        }
        Ok(())
    }

    #[cfg(test)]
    pub(super) fn load(file: &File, plane: &Plane) -> Result<Self> {
        let [seg] = plane.segments.as_slice() else {
            return Err("single-file resident load requires a single-segment plane".into());
        };
        Self::initialize(plane, ThpAdvice::Default, |address, extent, required| {
            Self::read_single_segment(
                file,
                seg.offset,
                address,
                extent,
                required,
                MAX_LOAD_READERS,
                None,
                None,
                None,
                None,
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn read_single_segment(
        file: &File,
        seg_offset: u64,
        address: usize,
        extent: usize,
        required: usize,
        readers: usize,
        budget: Option<&LoaderBudget>,
        progress_phase: Option<&Phase>,
        progress_bytes: Option<&std::sync::atomic::AtomicU64>,
        cancel: Option<&std::sync::atomic::AtomicBool>,
    ) -> Result<()> {
        let skip = (seg_offset % BLOCK as u64) as usize;
        let offset = seg_offset - skip as u64;
        let worker_count = readers
            .clamp(1, MAX_LOAD_READERS)
            .min(extent.div_ceil(LOAD_CHUNK))
            .max(1);
        let run_worker = |reader: usize| -> Result<()> {
            let _permit = budget.map(LoaderBudget::acquire);
            for begin in (reader * LOAD_CHUNK..extent).step_by(worker_count * LOAD_CHUNK) {
                if cancel.is_some_and(|c| c.load(Ordering::Acquire)) {
                    return Err("resident Engram load cancelled".into());
                }
                let nbytes = LOAD_CHUNK.min(extent - begin);
                let source = offset
                    .checked_add(begin as u64)
                    .ok_or("resident Engram file offset exceeds range")?;
                // SAFETY: Each reader initializes a disjoint aligned allocation range.
                let count = unsafe {
                    crate::os::read_at_raw(file, (address + begin) as *mut u8, nbytes, source)
                }
                .map_err(|e| format!("resident Engram read at {source}: {e}"))?;
                let needed = nbytes.min(required - begin);
                if count < needed {
                    return Err(format!(
                        "resident Engram read at {source} returned {count}, requires {needed} bytes"
                    )
                    .into());
                }
                if let Some(phase) = progress_phase {
                    phase.advance_bytes(nbytes as u64);
                }
                if let Some(bytes) = progress_bytes {
                    bytes.fetch_add(nbytes as u64, Ordering::Relaxed);
                }
            }
            Ok(())
        };
        if worker_count == 1 {
            return run_worker(0);
        }
        std::thread::scope(|scope| -> Result<()> {
            let mut workers = Vec::with_capacity(worker_count);
            for reader in 0..worker_count {
                workers.push(
                    std::thread::Builder::new()
                        .name(format!("flare-table-loader-{reader}"))
                        .spawn_scoped(scope, move || run_worker(reader))
                        .map_err(|e| format!("start resident Engram loader: {e}"))?,
                );
            }
            let mut first_err: Option<crate::Error> = None;
            for worker in workers {
                match worker.join() {
                    Ok(Ok(())) => {}
                    Ok(Err(err)) => {
                        if let Some(c) = cancel {
                            c.store(true, Ordering::Release);
                        }
                        if first_err.is_none() {
                            first_err = Some(err);
                        }
                    }
                    Err(_) => {
                        if let Some(c) = cancel {
                            c.store(true, Ordering::Release);
                        }
                        if first_err.is_none() {
                            first_err = Some("resident Engram loader panicked".into());
                        }
                    }
                }
            }
            if let Some(err) = first_err {
                return Err(err);
            }
            Ok(())
        })
    }

    #[cfg(unix)]
    pub(super) fn load_segments(plane: &Plane, segments: &[(File, u64, usize)]) -> Result<Self> {
        if plane.resident_skip() != 0 {
            return Err("assembled embedding planes must start at offset zero".into());
        }
        Self::initialize(plane, ThpAdvice::Default, |address, _, _| {
            let mut destination = 0usize;
            for (file, offset, nbytes) in segments {
                let end = destination
                    .checked_add(*nbytes)
                    .filter(|end| *end <= plane.nbytes)
                    .ok_or("embedding source segments exceed their plane")?;
                let mut copied = 0;
                while copied < *nbytes {
                    let count = (*nbytes - copied).min(LOAD_CHUNK);
                    // SAFETY: Source segments initialize consecutive, disjoint ranges
                    // inside the resident allocation before it becomes immutable.
                    let read = unsafe {
                        crate::os::read_at_raw(
                            file,
                            (address + destination + copied) as *mut u8,
                            count,
                            offset + copied as u64,
                        )
                    }
                    .map_err(|error| format!("read embedding source segment: {error}"))?;
                    if read == 0 {
                        return Err(
                            "embedding source segment ended before its declared size".into()
                        );
                    }
                    copied += read;
                }
                destination = end;
            }
            if destination != plane.nbytes {
                return Err("embedding source segments do not fill their plane".into());
            }
            Ok(())
        })
    }

    fn initialize(
        plane: &Plane,
        thp: ThpAdvice,
        fill: impl FnOnce(usize, usize, usize) -> Result<()>,
    ) -> Result<Self> {
        Self::initialize_with_backing(plane, thp, false, fill)
    }

    /// Initialize a process-private resident plane backed by anonymous memory honoring `thp`.
    fn initialize_private(
        plane: &Plane,
        thp: ThpAdvice,
        fill: impl FnOnce(usize, usize, usize) -> Result<()>,
    ) -> Result<Self> {
        Self::initialize_with_backing(plane, thp, true, fill)
    }

    fn initialize_with_backing(
        plane: &Plane,
        thp: ThpAdvice,
        private: bool,
        fill: impl FnOnce(usize, usize, usize) -> Result<()>,
    ) -> Result<Self> {
        #[cfg(windows)]
        let _ = (thp, private);
        let skip = plane.resident_skip();
        let required = skip
            .checked_add(plane.nbytes)
            .ok_or("resident Engram plane exceeds host range")?;
        let extent = plane.resident_bytes()?;
        #[cfg(unix)]
        let (storage, backing) = if private {
            (ResidentMapping::anonymous(extent, thp)?, None)
        } else {
            let descriptor = unsafe {
                libc::memfd_create(
                    c"flare-embedding-table".as_ptr(),
                    libc::MFD_CLOEXEC | libc::MFD_ALLOW_SEALING,
                )
            };
            if descriptor < 0 {
                return Err(format!(
                    "create resident embedding table: {}",
                    std::io::Error::last_os_error()
                )
                .into());
            }
            // The descriptor is newly created and owned exclusively until published.
            let backing = unsafe { File::from_raw_fd(descriptor) };
            backing
                .set_len(extent as u64)
                .map_err(|e| format!("size resident embedding table: {e}"))?;
            let storage = ResidentMapping::new(&backing, extent, true, thp)?;
            (storage, Some(backing))
        };
        #[cfg(unix)]
        let address = storage.address;
        #[cfg(windows)]
        let storage = Aligned::new(extent)?;
        #[cfg(windows)]
        let address = storage.0;
        fill(address, extent, required)?;
        #[cfg(unix)]
        match backing {
            None => {
                storage.make_read_only()?;
                Ok(Self {
                    storage,
                    file: None,
                    skip,
                    nbytes: plane.nbytes,
                })
            }
            Some(backing) => {
                #[cfg(target_os = "linux")]
                {
                    // Keep the populated mapping and make it read-only before sealing.
                    // Remapping a sealed file would discard every populated page table,
                    // requiring a second full populate pass over the resident tables.
                    storage.make_read_only()?;
                    seal_resident_seals(&backing, RESIDENT_FUTURE_SEALS)?;
                    Ok(Self {
                        storage,
                        file: Some(backing),
                        skip,
                        nbytes: plane.nbytes,
                    })
                }
                #[cfg(not(target_os = "linux"))]
                {
                    drop(storage);
                    seal_resident(&backing)?;
                    Self::from_shared(backing, plane)
                }
            }
        }
        #[cfg(windows)]
        {
            Ok(Self {
                storage,
                skip,
                nbytes: plane.nbytes,
            })
        }
    }

    #[cfg(unix)]
    pub(super) fn from_shared(file: File, plane: &Plane) -> Result<Self> {
        let seals = unsafe { libc::fcntl(file.as_raw_fd(), libc::F_GET_SEALS) };
        if seals < 0 || !has_resident_seals(seals) {
            return Err("resident embedding table must have immutable size and contents".into());
        }
        let skip = plane.resident_skip();
        let extent = plane.resident_bytes()?;
        if file
            .metadata()
            .map_err(|e| format!("inspect resident embedding table: {e}"))?
            .len()
            != extent as u64
        {
            return Err("shared resident embedding table extent differs from its plane".into());
        }
        Ok(Self {
            storage: ResidentMapping::new(&file, extent, false, ThpAdvice::Default)?,
            file: Some(file),
            skip,
            nbytes: plane.nbytes,
        })
    }

    /// The shareable memfd of this plane, or `None` for a process-private plane.
    #[cfg(unix)]
    pub(super) fn descriptor(&self) -> Option<i32> {
        self.file.as_ref().map(AsRawFd::as_raw_fd)
    }

    fn bytes(&self) -> &[u8] {
        #[cfg(unix)]
        let address = self.storage.address;
        #[cfg(windows)]
        let address = self.storage.0;
        // SAFETY: Every logical byte was initialized by successful reads, and
        // scoped readers joined before this immutable view becomes available.
        unsafe { std::slice::from_raw_parts((address + self.skip) as *const u8, self.nbytes) }
    }
}
impl Drop for Aligned {
    fn drop(&mut self) {
        unsafe { crate::os::free_aligned(self.0, self.1) };
    }
}

#[cfg(unix)]
struct UnixLane {
    // Drop the ring before releasing the registered staging allocation.
    ring: IoUring,
    staging: Aligned,
    free_slots: Vec<u16>,
    slot_read: Vec<usize>,
    in_flight: usize,
    /// Set after a hard `io_uring_enter` failure or a panic inside `read`. A
    /// broken lane is never reused, keeping unconsumed or kernel-held slots
    /// quarantined until `ring` drops before `staging`.
    broken: Option<String>,
}

#[cfg(unix)]
#[derive(Clone, Copy)]
struct UnixOutput {
    address: usize,
    len: usize,
}

#[cfg(unix)]
impl UnixOutput {
    // SAFETY: The planner assigns each destination byte to exactly one fragment,
    // and each read (with its fragments) belongs to one worker lane. The scoped
    // join finishes every worker before the caller accesses or releases output.
    unsafe fn copy(self, fragment: &Fragment, source: *const u8) {
        assert!(fragment.destination <= self.len);
        assert!(fragment.nbytes <= self.len - fragment.destination);
        unsafe {
            std::ptr::copy_nonoverlapping(
                source,
                (self.address as *mut u8).add(fragment.destination),
                fragment.nbytes,
            );
        }
    }
}

#[cfg(unix)]
impl Drop for UnixLane {
    fn drop(&mut self) {
        // Synchronously release registered fixed-buffer memlock accounting before
        // closing the ring fd so teardown does not queue locked pages behind
        // deferred io_uring exit work under RLIMIT_MEMLOCK.
        let _ = self.ring.submitter().unregister_buffers();
    }
}

#[cfg(unix)]
impl UnixLane {
    fn new(depth: usize, files: &[Arc<File>]) -> Result<Self> {
        let staging = Aligned::new(depth * CHUNK)?;
        // Cooperative task_run avoids kernel IPI storms on NVMe completions while staying
        // safe across thread migrations; fall back cleanly on kernels prior to Linux 5.19.
        let ring = {
            let mut builder = IoUring::builder();
            builder.setup_coop_taskrun();
            match builder.build(depth as u32) {
                Ok(ring) => ring,
                Err(error) if error.raw_os_error() == Some(libc::EINVAL) => {
                    IoUring::new(depth as u32).map_err(|e| format!("Engram io_uring: {e}"))?
                }
                Err(error) => return Err(format!("Engram io_uring: {error}").into()),
            }
        };
        let buffers: Vec<_> = (0..depth)
            .map(|i| libc::iovec {
                iov_base: staging.at(i).cast(),
                iov_len: CHUNK,
            })
            .collect();
        // SAFETY: Each descriptor addresses `CHUNK` bytes inside `staging`, which
        // is declared after `ring` so the kernel releases registered buffers first.
        unsafe { ring.submitter().register_buffers(&buffers) }
            .map_err(|e| format!("register Engram staging: {e}"))?;
        let raw_fds: Vec<_> = files.iter().map(|file| file.as_raw_fd()).collect();
        ring.submitter()
            .register_files(&raw_fds)
            .map_err(|e| format!("register Engram files: {e}"))?;
        Ok(Self {
            ring,
            staging,
            free_slots: (0..depth as u16).rev().collect(),
            slot_read: vec![0; depth],
            in_flight: 0,
            broken: None,
        })
    }

    fn gather(
        &mut self,
        reads: &[Read],
        fragments: &[Fragment],
        output: UnixOutput,
        stats: &Stats,
    ) -> Result<()> {
        self.gather_with_overlap::<fn()>(reads, fragments, output, stats, None)
    }

    /// Execute `reads` on this lane, optionally running `overlap` on CPU immediately after
    /// submitting the initial SQE batch so NVMe hardware transfers overlap with CPU work
    /// (such as gathering resident scales into a disjoint output slice).
    fn gather_with_overlap<F: FnOnce()>(
        &mut self,
        reads: &[Read],
        fragments: &[Fragment],
        output: UnixOutput,
        stats: &Stats,
        overlap: Option<F>,
    ) -> Result<()> {
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            self.read_with_overlap(reads, fragments, output, stats, overlap)
        }))
        .unwrap_or_else(|_| {
            let reason = "embedding read worker panicked".to_string();
            self.broken.get_or_insert_with(|| reason.clone());
            Err(reason.into())
        });
        if self.broken.is_some() {
            self.drain_held();
        }
        result
    }

    /// Wait for every completion already consumed by the kernel without
    /// resubmitting entries still sitting in the submission queue.
    fn drain_held(&mut self) {
        let unconsumed = self.ring.submission().len();
        let mut held = self.in_flight.saturating_sub(unconsumed);
        while held > 0 {
            let mut completed = 0usize;
            for entry in self.ring.completion() {
                self.in_flight = self.in_flight.saturating_sub(1);
                self.free_slots.push(entry.user_data() as u16);
                completed += 1;
            }
            held = held.saturating_sub(completed);
            if held == 0 {
                break;
            }
            // SAFETY: Submits nothing and passes no pointer; waits for one CQE.
            let waited = unsafe {
                self.ring.submitter().enter::<libc::sigset_t>(
                    0,
                    1,
                    EnterFlags::GETEVENTS.bits(),
                    None,
                )
            };
            if let Err(error) = waited {
                if matches!(
                    error.raw_os_error(),
                    Some(libc::EINTR | libc::EAGAIN | libc::EBUSY)
                ) {
                    std::thread::yield_now();
                } else {
                    break;
                }
            }
        }
    }

    fn push_reads(
        &mut self,
        reads: &[Read],
        next_read: &mut usize,
        queued_reads: &mut u64,
        queued_bytes: &mut u64,
        failure: &mut Option<String>,
    ) {
        let mut sq = self.ring.submission();
        while *next_read < reads.len() && !sq.is_full() {
            let Some(slot) = self.free_slots.pop() else {
                break;
            };
            let read = &reads[*next_read];
            let entry = opcode::ReadFixed::new(
                types::Fixed(read.file as u32),
                self.staging.at(slot as usize),
                read.nbytes as u32,
                slot,
            )
            .offset(read.offset)
            .build()
            .user_data(slot as u64);
            // SAFETY: `slot` came from `free_slots`, so no in-flight read
            // references its registered buffer.
            if unsafe { sq.push(&entry) }.is_err() {
                self.free_slots.push(slot);
                *failure = Some("Engram submission queue full".to_string());
                break;
            }
            self.slot_read[slot as usize] = *next_read;
            *next_read += 1;
            self.in_flight += 1;
            *queued_reads += 1;
            *queued_bytes += read.nbytes as u64;
        }
    }

    fn read_with_overlap<F: FnOnce()>(
        &mut self,
        reads: &[Read],
        fragments: &[Fragment],
        output: UnixOutput,
        stats: &Stats,
        overlap: Option<F>,
    ) -> Result<()> {
        if let Some(reason) = &self.broken {
            return Err(format!("Engram io_uring lane failed earlier: {reason}").into());
        }
        let mut timing = DiskTimings {
            stats,
            plan: 0,
            submit: 0,
            wait: 0,
            complete: 0,
        };
        let mut next_read = 0usize;
        let mut queued_reads = 0u64;
        let mut queued_bytes = 0u64;
        let mut failure: Option<String> = None;

        // When CPU overlap work is supplied, push and submit the initial NVMe batch before
        // running the overlap closure so storage reads execute concurrently with CPU work.
        if let Some(overlap_fn) = overlap {
            if !reads.is_empty() && !self.free_slots.is_empty() {
                let start_submit = Instant::now();
                self.push_reads(
                    reads,
                    &mut next_read,
                    &mut queued_reads,
                    &mut queued_bytes,
                    &mut failure,
                );
                if self.in_flight > 0 {
                    loop {
                        match self.ring.submit() {
                            Ok(_) => break,
                            Err(error) if error.raw_os_error() == Some(libc::EINTR) => continue,
                            Err(error)
                                if matches!(
                                    error.raw_os_error(),
                                    Some(libc::EAGAIN | libc::EBUSY)
                                ) =>
                            {
                                // Leave remaining SQEs in the ring; the main loop submits them.
                                break;
                            }
                            Err(error) => {
                                let reason = format!("submit Engram reads: {error}");
                                self.broken = Some(reason.clone());
                                stats.disk_reads.fetch_add(queued_reads, Ordering::Relaxed);
                                stats.disk_bytes.fetch_add(queued_bytes, Ordering::Relaxed);
                                return Err(reason.into());
                            }
                        }
                    }
                }
                timing.submit += start_submit.elapsed().as_nanos() as u64;
            }
            overlap_fn();
        }

        while (failure.is_none() && next_read < reads.len()) || self.in_flight > 0 {
            let mut now = Instant::now();
            if failure.is_none() && next_read < reads.len() && !self.free_slots.is_empty() {
                self.push_reads(
                    reads,
                    &mut next_read,
                    &mut queued_reads,
                    &mut queued_bytes,
                    &mut failure,
                );
                let after_submit = Instant::now();
                timing.submit += after_submit.duration_since(now).as_nanos() as u64;
                now = after_submit;
            }
            if self.in_flight == 0 {
                break;
            }
            let result = self.ring.submit_and_wait(1);
            let after_wait = Instant::now();
            timing.wait += after_wait.duration_since(now).as_nanos() as u64;
            match result {
                Ok(_) => {}
                Err(error)
                    if matches!(
                        error.raw_os_error(),
                        Some(libc::EINTR | libc::EAGAIN | libc::EBUSY)
                    ) =>
                {
                    std::thread::yield_now();
                    continue;
                }
                Err(error) => {
                    let reason = format!("submit Engram reads: {error}");
                    self.broken = Some(reason.clone());
                    stats.disk_reads.fetch_add(queued_reads, Ordering::Relaxed);
                    stats.disk_bytes.fetch_add(queued_bytes, Ordering::Relaxed);
                    return Err(reason.into());
                }
            }
            for entry in self.ring.completion() {
                self.in_flight -= 1;
                let slot = entry.user_data() as usize;
                let read = &reads[self.slot_read[slot]];
                let count = entry.result();
                if count < 0 || (count as usize) < read.required {
                    failure.get_or_insert_with(|| {
                        format!(
                            "Engram read at {} returned {count}, requires {} bytes",
                            read.offset, read.required
                        )
                    });
                } else if failure.is_none() {
                    for fragment in &fragments[read.fragments.clone()] {
                        // SAFETY: This lane exclusively owns each fragment; the
                        // staging slot stays untouched until returned to `free_slots`.
                        unsafe {
                            output.copy(
                                fragment,
                                self.staging
                                    .at(slot)
                                    .add((fragment.source - read.offset) as usize),
                            );
                        }
                    }
                }
                self.free_slots.push(slot as u16);
            }
            timing.complete += after_wait.elapsed().as_nanos() as u64;
        }
        // Flush once per lane to avoid cross-worker atomic contention while keeping
        // the metric aligned with armed direct-I/O requests.
        stats.disk_reads.fetch_add(queued_reads, Ordering::Relaxed);
        stats.disk_bytes.fetch_add(queued_bytes, Ordering::Relaxed);
        if let Some(error) = failure {
            return Err(error.into());
        }
        Ok(())
    }
}

pub(crate) struct DiskReader {
    // Destroying each lane drops its io_uring before its registered staging buffer
    // and backing file descriptors.
    #[cfg(unix)]
    lanes: Vec<UnixLane>,
    #[cfg(windows)]
    windows: windows::Readers,
    #[cfg(unix)]
    _files: Vec<Arc<File>>,
    fragments: Vec<Fragment>,
    reads: Vec<Read>,
    resident_scales: Option<Resident>,
    /// Bounded coalesced multi-lane batch capacity and reusable scratch buffers
    /// (populated only for uncached `Data::Disk`; zero-sized when owned by `CachedReader`).
    max_batch_rows: usize,
    batch_reqs: Vec<(i64, usize)>,
    batch_unique_ids: Vec<i64>,
    batch_groups: Vec<(usize, usize)>,
    batch_scratch: Vec<u8>,
    stats: Arc<Stats>,
}

// Accumulate locally so timing does not add atomic operations to each completion.
// Drop also records completed phases when a gather exits with an I/O error.
struct DiskTimings<'a> {
    stats: &'a Stats,
    plan: u64,
    submit: u64,
    wait: u64,
    complete: u64,
}

impl Drop for DiskTimings<'_> {
    fn drop(&mut self) {
        for (counter, value) in [
            (&self.stats.disk_plan_ns, self.plan),
            (&self.stats.disk_submit_ns, self.submit),
            (&self.stats.disk_wait_ns, self.wait),
            (&self.stats.disk_complete_ns, self.complete),
        ] {
            counter.fetch_add(value, Ordering::Relaxed);
        }
    }
}

impl DiskReader {
    #[cfg(test)]
    fn test_stub(stats: Arc<Stats>) -> Self {
        Self {
            #[cfg(unix)]
            lanes: Vec::new(),
            #[cfg(windows)]
            windows: windows::Readers::empty(),
            #[cfg(unix)]
            _files: Vec::new(),
            fragments: Vec::new(),
            reads: Vec::new(),
            resident_scales: None,
            max_batch_rows: 0,
            batch_reqs: Vec::new(),
            batch_unique_ids: Vec::new(),
            batch_groups: Vec::new(),
            batch_scratch: Vec::new(),
            stats,
        }
    }

    fn from_files_with_depth(
        files: &[Arc<File>],
        stats: Arc<Stats>,
        workers: usize,
        #[cfg_attr(windows, allow(unused_variables))] total_depth: usize,
    ) -> Result<Self> {
        if !matches!(workers, 1 | 2 | 4 | 8) {
            return Err("embedding table workers must be 1, 2, 4, or 8".into());
        }
        #[cfg(unix)]
        let lanes = {
            let depth = (total_depth / workers).max(1);
            let mut lanes = Vec::with_capacity(workers);
            for _ in 0..workers {
                lanes.push(UnixLane::new(depth, files)?);
            }
            lanes
        };
        #[cfg(windows)]
        let windows = windows::Readers::new(files, workers)?;
        Ok(Self {
            #[cfg(windows)]
            windows,
            #[cfg(unix)]
            lanes,
            #[cfg(unix)]
            _files: files.to_vec(),
            fragments: Vec::new(),
            reads: Vec::new(),
            resident_scales: None,
            max_batch_rows: 0,
            batch_reqs: Vec::new(),
            batch_unique_ids: Vec::new(),
            batch_groups: Vec::new(),
            batch_scratch: Vec::new(),
            stats,
        })
    }

    /// Preallocate bounded scratch buffers for uncached coalesced multi-lane disk gathers
    /// (`Data::Disk`) so hot-path batches perform zero heap allocations and stay memory-bounded.
    fn enable_batch_scratch(&mut self, max_rows: usize, row_bytes: usize) -> Result<()> {
        if max_rows == 0 || row_bytes == 0 {
            self.max_batch_rows = 0;
            return Ok(());
        }
        let capped = max_rows.min((DISK_BATCH_SCRATCH_MAX_BYTES / row_bytes).max(1));
        let scratch_bytes = capped
            .checked_mul(row_bytes)
            .ok_or("uncached Engram batch scratch size overflow")?;
        self.batch_reqs
            .try_reserve_exact(capped)
            .map_err(|e| format!("uncached Engram batch workspace: {e}"))?;
        self.batch_unique_ids
            .try_reserve_exact(capped)
            .map_err(|e| format!("uncached Engram batch workspace: {e}"))?;
        self.batch_groups
            .try_reserve_exact(capped)
            .map_err(|e| format!("uncached Engram batch workspace: {e}"))?;
        self.batch_scratch
            .try_reserve_exact(scratch_bytes)
            .map_err(|e| format!("uncached Engram batch scratch: {e}"))?;
        self.batch_scratch.resize(scratch_bytes, 0);
        self.max_batch_rows = capped;
        Ok(())
    }

    pub(super) fn is_poisoned(&self) -> bool {
        #[cfg(unix)]
        {
            self.lanes.iter().any(|lane| lane.broken.is_some())
        }
        #[cfg(not(unix))]
        {
            false
        }
    }

    fn gather(
        &mut self,
        planes: &Planes,
        ids: &[i64],
        output: &mut [u8],
        priority: GatherPriority,
        preemptible: bool,
    ) -> Result<()> {
        let mut timing = DiskTimings {
            stats: &self.stats,
            plan: 0,
            submit: 0,
            wait: 0,
            complete: 0,
        };
        let begin = Instant::now();
        self.fragments.clear();
        let has_resident_scales = self.resident_scales.is_some() && planes.scales.is_some();
        let mut base = 0;
        for (ordinal, plane) in planes.iter().enumerate() {
            if ordinal == 1 && has_resident_scales {
                base += ids.len() * plane.row_bytes;
                continue;
            }
            for (row, id) in ids.iter().copied().enumerate() {
                let destination = base + row * plane.row_bytes;
                if id < 0 {
                    output[destination..destination + plane.row_bytes].fill(0);
                    continue;
                }
                let (file, source) = plane
                    .locate_row(id as u64)
                    .ok_or("Engram row exceeds its table")?;
                let mut copied = 0;
                while copied < plane.row_bytes {
                    let address = source + copied as u64;
                    let nbytes = (plane.row_bytes - copied).min(BLOCK - address as usize % BLOCK);
                    self.fragments.push(Fragment {
                        file,
                        source: address,
                        destination: destination + copied,
                        nbytes,
                    });
                    copied += nbytes;
                }
            }
            base += ids.len() * plane.row_bytes;
        }
        self.fragments.sort_unstable_by_key(|f| (f.file, f.source));
        self.reads.clear();
        for (i, fragment) in self.fragments.iter().enumerate() {
            let block = fragment.source / BLOCK as u64 * BLOCK as u64;
            if let Some(read) = self.reads.last_mut().filter(|r| {
                r.file == fragment.file
                    && block <= r.offset + r.nbytes as u64
                    && block + BLOCK as u64 <= r.offset + CHUNK as u64
            }) {
                read.nbytes = (block - read.offset) as usize + BLOCK;
                read.required = read
                    .required
                    .max((fragment.source - read.offset) as usize + fragment.nbytes);
                read.fragments.end = i + 1;
            } else {
                self.reads.push(Read {
                    file: fragment.file,
                    offset: block,
                    nbytes: BLOCK,
                    required: (fragment.source - block) as usize + fragment.nbytes,
                    fragments: i..i + 1,
                });
            }
        }
        timing.plan = begin.elapsed().as_nanos() as u64;

        let scale_base = ids.len() * planes.weights.row_bytes;
        let (disk_slice, scale_slice) = if has_resident_scales {
            // Weights plane `[0..scale_base)` and scales plane `[scale_base..)` are strictly
            // disjoint, allowing NVMe weight reads and resident scale gathers to overlap.
            output.split_at_mut(scale_base)
        } else {
            (output, &mut [][..])
        };
        let resident_scales = self.resident_scales.as_ref();
        let scale_row_bytes = planes.scale_row_bytes();

        if self.reads.is_empty() {
            if let Some(scales) = resident_scales
                && has_resident_scales
            {
                gather_resident_with_priority(
                    scales,
                    scale_row_bytes,
                    ids,
                    scale_slice,
                    default_gather_threads(),
                    priority,
                    preemptible,
                );
            }
            return Ok(());
        }

        #[cfg(unix)]
        {
            let disk_output = UnixOutput {
                address: disk_slice.as_mut_ptr() as usize,
                len: disk_slice.len(),
            };
            let gather_scales = resident_scales.filter(|_| has_resident_scales).map(|scales| {
                move || {
                    gather_resident_with_priority(
                        scales,
                        scale_row_bytes,
                        ids,
                        scale_slice,
                        default_gather_threads(),
                        priority,
                        preemptible,
                    );
                }
            });
            if let Some((active_lanes, chunk)) = lane_fanout(self.reads.len(), self.lanes.len()) {
                let fragments = &self.fragments;
                let stats = &self.stats;
                std::thread::scope(|scope| {
                    let (local, helpers) = self.lanes[..active_lanes].split_first_mut().unwrap();
                    let mut jobs = self.reads.chunks(chunk);
                    let first = jobs.next().unwrap();
                    let mut joins = Vec::with_capacity(helpers.len());
                    for (index, (lane, reads)) in helpers.iter_mut().zip(jobs).enumerate() {
                        joins.push(
                            std::thread::Builder::new()
                                .name(format!("flare-table-io-{}", index + 1))
                                .spawn_scoped(scope, move || {
                                    crate::os::unpin_current_thread();
                                    lane.gather(reads, fragments, disk_output, stats)
                                })
                                .map_err(|e| format!("start embedding read worker: {e}"))?,
                        );
                    }
                    let mut result = local.gather_with_overlap(
                        first,
                        fragments,
                        disk_output,
                        stats,
                        gather_scales,
                    );
                    for worker in joins {
                        let next = worker
                            .join()
                            .unwrap_or_else(|_| Err("embedding read worker panicked".into()));
                        if result.is_ok() {
                            result = next;
                        }
                    }
                    result
                })?;
            } else {
                self.lanes[0].gather_with_overlap(
                    &self.reads,
                    &self.fragments,
                    disk_output,
                    &self.stats,
                    gather_scales,
                )?;
            }
        }
        #[cfg(windows)]
        {
            self.windows
                .gather(&self.reads, &self.fragments, disk_slice, &self.stats)?;
            if let Some(scales) = resident_scales
                && has_resident_scales
            {
                gather_resident_with_priority(
                    scales,
                    scale_row_bytes,
                    ids,
                    scale_slice,
                    default_gather_threads(),
                    priority,
                    preemptible,
                );
            }
        }

        Ok(())
    }
}

#[inline]
pub(super) fn prefetch_read(ptr: *const u8) {
    #[cfg(target_arch = "aarch64")]
    unsafe {
        std::arch::asm!(
            "prfm pldl1keep, [{ptr}]",
            ptr = in(reg) ptr,
            options(nostack, readonly, preserves_flags)
        );
    }
    #[cfg(target_arch = "x86_64")]
    unsafe {
        std::arch::x86_64::_mm_prefetch(ptr.cast::<i8>(), std::arch::x86_64::_MM_HINT_T0);
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    let _ = ptr;
}

#[inline]
fn prefetch_row(ptr: *const u8, bytes: usize) {
    let mut offset = 0usize;
    while offset < bytes {
        prefetch_read(ptr.wrapping_add(offset));
        offset += 64;
    }
}

/// Maximum number of sibling TP lanes coalesced into one batched disk gather.
pub(super) const MAX_COALESCED_LANES: usize = u32::BITS as usize;

/// Per-lane destination slices for coalesced multi-rank Engram gathers.
pub(super) struct LaneOutput<'a> {
    pub(super) weights: &'a mut [u8],
    pub(super) scales: Option<&'a mut [u8]>,
}

#[derive(Clone, Copy)]
struct LaneDest {
    weights: *mut u8,
    scales: *mut u8,
}

#[inline]
fn locate_lane_row(offsets: &[usize], flat_row: usize) -> (usize, usize) {
    for lane in 0..offsets.len() - 1 {
        if flat_row < offsets[lane + 1] {
            return (lane, flat_row - offsets[lane]);
        }
    }
    unreachable!("flat_row out of lane offset bounds")
}

/// Persistent `GatherPool` thread count for cached hit copies and miss scatters.
/// Uses a lower byte-per-thread threshold than OS thread spawning so medium decode
/// batches (e.g. 512-1,536 rows = 135-405 KiB) fan out across 2-6 persistent workers.
#[inline]
fn cached_hit_gather_threads(rows: usize, row_bytes: usize, max_threads: usize) -> usize {
    let bytes = rows.saturating_mul(row_bytes);
    (bytes / CACHED_HIT_BYTES_PER_THREAD).clamp(1, max_threads.max(1))
}

#[inline]
fn row_alignment_for_scales(scale_row_bytes: usize) -> usize {
    if scale_row_bytes > 0 && scale_row_bytes < 64 {
        64usize.div_ceil(scale_row_bytes)
    } else {
        1
    }
}

#[cfg(target_arch = "x86_64")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum NtStoreIsa {
    None,
    Avx2,
    Avx512,
}

#[cfg(target_arch = "x86_64")]
#[inline]
fn nt_store_isa() -> NtStoreIsa {
    static ISA: std::sync::OnceLock<NtStoreIsa> = std::sync::OnceLock::new();
    *ISA.get_or_init(|| {
        if std::arch::is_x86_feature_detected!("avx512f") {
            NtStoreIsa::Avx512
        } else if std::arch::is_x86_feature_detected!("avx2") {
            NtStoreIsa::Avx2
        } else {
            NtStoreIsa::None
        }
    })
}

#[inline(always)]
unsafe fn prefetch_row_bytes(ptr: *const u8, row_bytes: usize) {
    if row_bytes == 264 {
        prefetch_read(ptr);
        prefetch_read(unsafe { ptr.add(64) });
        prefetch_read(unsafe { ptr.add(128) });
        prefetch_read(unsafe { ptr.add(192) });
        prefetch_read(unsafe { ptr.add(256) });
    } else if row_bytes == 256 {
        prefetch_read(ptr);
        prefetch_read(unsafe { ptr.add(64) });
        prefetch_read(unsafe { ptr.add(128) });
        prefetch_read(unsafe { ptr.add(192) });
    } else {
        let mut offset = 0usize;
        while offset < row_bytes {
            prefetch_read(unsafe { ptr.add(offset) });
            offset += 64;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[allow(clippy::too_many_arguments)]
unsafe fn copy_indexed_interleaved_avx512(
    payload: &[u8],
    row_sources: &[usize],
    dst_w_base: *mut u8,
    dst_s_base: *mut u8,
    weight_row_bytes: usize,
    scale_row_bytes: usize,
) {
    use std::arch::x86_64::{_mm512_loadu_si512, _mm512_setzero_si512, _mm512_stream_si512};
    let stride = weight_row_bytes + scale_row_bytes;
    let payload_ptr = payload.as_ptr();
    let payload_len = payload.len();
    let zero = _mm512_setzero_si512();
    let init = row_sources.len().min(PREFETCH_DISTANCE);
    for &slot in &row_sources[..init] {
        if slot < ROW_SOURCE_ZERO {
            let start = slot * stride;
            if start + stride <= payload_len {
                unsafe { prefetch_row_bytes(payload_ptr.add(start), stride) };
            }
        }
    }
    for (i, &slot) in row_sources.iter().enumerate() {
        if let Some(&next) = row_sources.get(i + PREFETCH_DISTANCE)
            && next < ROW_SOURCE_ZERO
        {
            let start = next * stride;
            if start + stride <= payload_len {
                unsafe { prefetch_row_bytes(payload_ptr.add(start), stride) };
            }
        }
        if slot == ROW_SOURCE_SKIP {
            continue;
        }
        let dst_w = unsafe { dst_w_base.add(i * weight_row_bytes) };
        if slot == ROW_SOURCE_ZERO {
            let mut off = 0usize;
            while off < weight_row_bytes {
                unsafe { _mm512_stream_si512(dst_w.add(off).cast(), zero) };
                off += 64;
            }
            if scale_row_bytes > 0 {
                unsafe {
                    std::ptr::write_bytes(dst_s_base.add(i * scale_row_bytes), 0, scale_row_bytes);
                }
            }
        } else {
            let start = slot * stride;
            let row = &payload[start..start + stride];
            let src = row.as_ptr();
            let mut off = 0usize;
            while off < weight_row_bytes {
                let v = unsafe { _mm512_loadu_si512(src.add(off).cast()) };
                unsafe { _mm512_stream_si512(dst_w.add(off).cast(), v) };
                off += 64;
            }
            if scale_row_bytes > 0 {
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        src.add(weight_row_bytes),
                        dst_s_base.add(i * scale_row_bytes),
                        scale_row_bytes,
                    );
                }
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn copy_indexed_interleaved_avx2(
    payload: &[u8],
    row_sources: &[usize],
    dst_w_base: *mut u8,
    dst_s_base: *mut u8,
    weight_row_bytes: usize,
    scale_row_bytes: usize,
) {
    use std::arch::x86_64::{_mm256_loadu_si256, _mm256_setzero_si256, _mm256_stream_si256};
    let stride = weight_row_bytes + scale_row_bytes;
    let payload_ptr = payload.as_ptr();
    let payload_len = payload.len();
    let zero = _mm256_setzero_si256();
    let init = row_sources.len().min(PREFETCH_DISTANCE);
    for &slot in &row_sources[..init] {
        if slot < ROW_SOURCE_ZERO {
            let start = slot * stride;
            if start + stride <= payload_len {
                unsafe { prefetch_row_bytes(payload_ptr.add(start), stride) };
            }
        }
    }
    for (i, &slot) in row_sources.iter().enumerate() {
        if let Some(&next) = row_sources.get(i + PREFETCH_DISTANCE)
            && next < ROW_SOURCE_ZERO
        {
            let start = next * stride;
            if start + stride <= payload_len {
                unsafe { prefetch_row_bytes(payload_ptr.add(start), stride) };
            }
        }
        if slot == ROW_SOURCE_SKIP {
            continue;
        }
        let dst_w = unsafe { dst_w_base.add(i * weight_row_bytes) };
        if slot == ROW_SOURCE_ZERO {
            let mut off = 0usize;
            while off < weight_row_bytes {
                unsafe { _mm256_stream_si256(dst_w.add(off).cast(), zero) };
                off += 32;
            }
            if scale_row_bytes > 0 {
                unsafe {
                    std::ptr::write_bytes(dst_s_base.add(i * scale_row_bytes), 0, scale_row_bytes);
                }
            }
        } else {
            let start = slot * stride;
            let row = &payload[start..start + stride];
            let src = row.as_ptr();
            let mut off = 0usize;
            while off < weight_row_bytes {
                let v = unsafe { _mm256_loadu_si256(src.add(off).cast()) };
                unsafe { _mm256_stream_si256(dst_w.add(off).cast(), v) };
                off += 32;
            }
            if scale_row_bytes > 0 {
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        src.add(weight_row_bytes),
                        dst_s_base.add(i * scale_row_bytes),
                        scale_row_bytes,
                    );
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
unsafe fn copy_indexed_interleaved_scalar(
    payload: &[u8],
    row_sources: &[usize],
    dst_w_base: *mut u8,
    dst_s_base: *mut u8,
    weight_row_bytes: usize,
    scale_row_bytes: usize,
) {
    let stride = weight_row_bytes + scale_row_bytes;
    let payload_ptr = payload.as_ptr();
    let payload_len = payload.len();
    let init = row_sources.len().min(PREFETCH_DISTANCE);
    for &slot in &row_sources[..init] {
        if slot < ROW_SOURCE_ZERO {
            let start = slot * stride;
            if start + stride <= payload_len {
                unsafe { prefetch_row_bytes(payload_ptr.add(start), stride) };
            }
        }
    }
    for (i, &slot) in row_sources.iter().enumerate() {
        if let Some(&next) = row_sources.get(i + PREFETCH_DISTANCE)
            && next < ROW_SOURCE_ZERO
        {
            let start = next * stride;
            if start + stride <= payload_len {
                unsafe { prefetch_row_bytes(payload_ptr.add(start), stride) };
            }
        }
        if slot == ROW_SOURCE_SKIP {
            continue;
        }
        let dst_w = unsafe { dst_w_base.add(i * weight_row_bytes) };
        if slot == ROW_SOURCE_ZERO {
            unsafe {
                std::ptr::write_bytes(dst_w, 0, weight_row_bytes);
                if scale_row_bytes > 0 {
                    std::ptr::write_bytes(dst_s_base.add(i * scale_row_bytes), 0, scale_row_bytes);
                }
            }
        } else {
            let start = slot * stride;
            let row = &payload[start..start + stride];
            unsafe {
                std::ptr::copy_nonoverlapping(row.as_ptr(), dst_w, weight_row_bytes);
                if scale_row_bytes > 0 {
                    std::ptr::copy_nonoverlapping(
                        row.as_ptr().add(weight_row_bytes),
                        dst_s_base.add(i * scale_row_bytes),
                        scale_row_bytes,
                    );
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
unsafe fn copy_indexed_interleaved_chunk(
    payload: &[u8],
    row_sources: &[usize],
    lane_descs: &[LaneDest],
    lane_offsets: &[usize],
    chunk_start: usize,
    chunk_end: usize,
    weight_row_bytes: usize,
    scale_row_bytes: usize,
    allow_nt: bool,
) {
    let mut flat = chunk_start;
    let mut lane = 0usize;
    while lane + 1 < lane_offsets.len() && lane_offsets[lane + 1] <= flat {
        lane += 1;
    }
    #[cfg(target_arch = "x86_64")]
    let mut used_nt = false;
    #[cfg(not(target_arch = "x86_64"))]
    let _ = allow_nt;
    while flat < chunk_end {
        let lane_start = lane_offsets[lane];
        let lane_end = lane_offsets[lane + 1].min(chunk_end);
        let count = lane_end - flat;
        if count > 0 {
            let local_start = flat - lane_start;
            let dst_w = unsafe { lane_descs[lane].weights.add(local_start * weight_row_bytes) };
            let dst_s = if scale_row_bytes > 0 {
                unsafe { lane_descs[lane].scales.add(local_start * scale_row_bytes) }
            } else {
                std::ptr::null_mut()
            };
            let sources = &row_sources[flat..lane_end];
            #[cfg(target_arch = "x86_64")]
            if allow_nt && weight_row_bytes >= 64 && weight_row_bytes % 64 == 0 {
                match nt_store_isa() {
                    NtStoreIsa::Avx512 if (dst_w as usize) % 64 == 0 => {
                        unsafe {
                            copy_indexed_interleaved_avx512(
                                payload,
                                sources,
                                dst_w,
                                dst_s,
                                weight_row_bytes,
                                scale_row_bytes,
                            );
                        }
                        used_nt = true;
                        flat = lane_end;
                        lane += 1;
                        continue;
                    }
                    NtStoreIsa::Avx512 | NtStoreIsa::Avx2 if (dst_w as usize) % 32 == 0 => {
                        unsafe {
                            copy_indexed_interleaved_avx2(
                                payload,
                                sources,
                                dst_w,
                                dst_s,
                                weight_row_bytes,
                                scale_row_bytes,
                            );
                        }
                        used_nt = true;
                        flat = lane_end;
                        lane += 1;
                        continue;
                    }
                    _ => {}
                }
            }
            unsafe {
                copy_indexed_interleaved_scalar(
                    payload,
                    sources,
                    dst_w,
                    dst_s,
                    weight_row_bytes,
                    scale_row_bytes,
                );
            }
        }
        flat = lane_end;
        lane += 1;
    }
    #[cfg(target_arch = "x86_64")]
    if used_nt {
        // Flush write-combining buffers on this core before signaling completion
        // (`remaining.fetch_sub` or `Staging::signal`) so GPU DMA and other cores
        // observe every non-temporal store.
        unsafe { std::arch::x86_64::_mm_sfence() };
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[allow(clippy::too_many_arguments)]
unsafe fn copy_indexed_planar_avx512(
    src_weights: &[u8],
    src_scales: &[u8],
    row_sources: &[usize],
    dst_w_base: *mut u8,
    dst_s_base: *mut u8,
    weight_row_bytes: usize,
    scale_row_bytes: usize,
) {
    use std::arch::x86_64::{_mm512_loadu_si512, _mm512_setzero_si512, _mm512_stream_si512};
    let w_ptr = src_weights.as_ptr();
    let w_len = src_weights.len();
    let zero = _mm512_setzero_si512();
    let init = row_sources.len().min(PREFETCH_DISTANCE);
    for &idx in &row_sources[..init] {
        if idx < ROW_SOURCE_ZERO {
            let start = idx * weight_row_bytes;
            if start + weight_row_bytes <= w_len {
                unsafe { prefetch_row_bytes(w_ptr.add(start), weight_row_bytes) };
            }
        }
    }
    for (i, &idx) in row_sources.iter().enumerate() {
        if let Some(&next) = row_sources.get(i + PREFETCH_DISTANCE)
            && next < ROW_SOURCE_ZERO
        {
            let start = next * weight_row_bytes;
            if start + weight_row_bytes <= w_len {
                unsafe { prefetch_row_bytes(w_ptr.add(start), weight_row_bytes) };
            }
        }
        if idx == ROW_SOURCE_SKIP {
            continue;
        }
        let dst_w = unsafe { dst_w_base.add(i * weight_row_bytes) };
        if idx == ROW_SOURCE_ZERO {
            let mut off = 0usize;
            while off < weight_row_bytes {
                unsafe { _mm512_stream_si512(dst_w.add(off).cast(), zero) };
                off += 64;
            }
            if scale_row_bytes > 0 {
                unsafe {
                    std::ptr::write_bytes(dst_s_base.add(i * scale_row_bytes), 0, scale_row_bytes);
                }
            }
        } else {
            let w_start = idx * weight_row_bytes;
            let w_slice = &src_weights[w_start..w_start + weight_row_bytes];
            let src_w = w_slice.as_ptr();
            let mut off = 0usize;
            while off < weight_row_bytes {
                let v = unsafe { _mm512_loadu_si512(src_w.add(off).cast()) };
                unsafe { _mm512_stream_si512(dst_w.add(off).cast(), v) };
                off += 64;
            }
            if scale_row_bytes > 0 {
                let s_start = idx * scale_row_bytes;
                let s_slice = &src_scales[s_start..s_start + scale_row_bytes];
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        s_slice.as_ptr(),
                        dst_s_base.add(i * scale_row_bytes),
                        scale_row_bytes,
                    );
                }
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn copy_indexed_planar_avx2(
    src_weights: &[u8],
    src_scales: &[u8],
    row_sources: &[usize],
    dst_w_base: *mut u8,
    dst_s_base: *mut u8,
    weight_row_bytes: usize,
    scale_row_bytes: usize,
) {
    use std::arch::x86_64::{_mm256_loadu_si256, _mm256_setzero_si256, _mm256_stream_si256};
    let w_ptr = src_weights.as_ptr();
    let w_len = src_weights.len();
    let zero = _mm256_setzero_si256();
    let init = row_sources.len().min(PREFETCH_DISTANCE);
    for &idx in &row_sources[..init] {
        if idx < ROW_SOURCE_ZERO {
            let start = idx * weight_row_bytes;
            if start + weight_row_bytes <= w_len {
                unsafe { prefetch_row_bytes(w_ptr.add(start), weight_row_bytes) };
            }
        }
    }
    for (i, &idx) in row_sources.iter().enumerate() {
        if let Some(&next) = row_sources.get(i + PREFETCH_DISTANCE)
            && next < ROW_SOURCE_ZERO
        {
            let start = next * weight_row_bytes;
            if start + weight_row_bytes <= w_len {
                unsafe { prefetch_row_bytes(w_ptr.add(start), weight_row_bytes) };
            }
        }
        if idx == ROW_SOURCE_SKIP {
            continue;
        }
        let dst_w = unsafe { dst_w_base.add(i * weight_row_bytes) };
        if idx == ROW_SOURCE_ZERO {
            let mut off = 0usize;
            while off < weight_row_bytes {
                unsafe { _mm256_stream_si256(dst_w.add(off).cast(), zero) };
                off += 32;
            }
            if scale_row_bytes > 0 {
                unsafe {
                    std::ptr::write_bytes(dst_s_base.add(i * scale_row_bytes), 0, scale_row_bytes);
                }
            }
        } else {
            let w_start = idx * weight_row_bytes;
            let w_slice = &src_weights[w_start..w_start + weight_row_bytes];
            let src_w = w_slice.as_ptr();
            let mut off = 0usize;
            while off < weight_row_bytes {
                let v = unsafe { _mm256_loadu_si256(src_w.add(off).cast()) };
                unsafe { _mm256_stream_si256(dst_w.add(off).cast(), v) };
                off += 32;
            }
            if scale_row_bytes > 0 {
                let s_start = idx * scale_row_bytes;
                let s_slice = &src_scales[s_start..s_start + scale_row_bytes];
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        s_slice.as_ptr(),
                        dst_s_base.add(i * scale_row_bytes),
                        scale_row_bytes,
                    );
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
unsafe fn copy_indexed_planar_scalar(
    src_weights: &[u8],
    src_scales: &[u8],
    row_sources: &[usize],
    dst_w_base: *mut u8,
    dst_s_base: *mut u8,
    weight_row_bytes: usize,
    scale_row_bytes: usize,
) {
    let w_ptr = src_weights.as_ptr();
    let w_len = src_weights.len();
    let init = row_sources.len().min(PREFETCH_DISTANCE);
    for &idx in &row_sources[..init] {
        if idx < ROW_SOURCE_ZERO {
            let start = idx * weight_row_bytes;
            if start + weight_row_bytes <= w_len {
                unsafe { prefetch_row_bytes(w_ptr.add(start), weight_row_bytes) };
            }
        }
    }
    for (i, &idx) in row_sources.iter().enumerate() {
        if let Some(&next) = row_sources.get(i + PREFETCH_DISTANCE)
            && next < ROW_SOURCE_ZERO
        {
            let start = next * weight_row_bytes;
            if start + weight_row_bytes <= w_len {
                unsafe { prefetch_row_bytes(w_ptr.add(start), weight_row_bytes) };
            }
        }
        if idx == ROW_SOURCE_SKIP {
            continue;
        }
        let dst_w = unsafe { dst_w_base.add(i * weight_row_bytes) };
        if idx == ROW_SOURCE_ZERO {
            unsafe {
                std::ptr::write_bytes(dst_w, 0, weight_row_bytes);
                if scale_row_bytes > 0 {
                    std::ptr::write_bytes(dst_s_base.add(i * scale_row_bytes), 0, scale_row_bytes);
                }
            }
        } else {
            let w_start = idx * weight_row_bytes;
            let w_slice = &src_weights[w_start..w_start + weight_row_bytes];
            unsafe {
                std::ptr::copy_nonoverlapping(w_slice.as_ptr(), dst_w, weight_row_bytes);
                if scale_row_bytes > 0 {
                    let s_start = idx * scale_row_bytes;
                    let s_slice = &src_scales[s_start..s_start + scale_row_bytes];
                    std::ptr::copy_nonoverlapping(
                        s_slice.as_ptr(),
                        dst_s_base.add(i * scale_row_bytes),
                        scale_row_bytes,
                    );
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
unsafe fn copy_indexed_planar_chunk(
    src_weights: &[u8],
    src_scales: &[u8],
    row_sources: &[usize],
    lane_descs: &[LaneDest],
    lane_offsets: &[usize],
    chunk_start: usize,
    chunk_end: usize,
    weight_row_bytes: usize,
    scale_row_bytes: usize,
    allow_nt: bool,
) {
    let mut flat = chunk_start;
    let mut lane = 0usize;
    while lane + 1 < lane_offsets.len() && lane_offsets[lane + 1] <= flat {
        lane += 1;
    }
    #[cfg(target_arch = "x86_64")]
    let mut used_nt = false;
    #[cfg(not(target_arch = "x86_64"))]
    let _ = allow_nt;
    while flat < chunk_end {
        let lane_start = lane_offsets[lane];
        let lane_end = lane_offsets[lane + 1].min(chunk_end);
        let count = lane_end - flat;
        if count > 0 {
            let local_start = flat - lane_start;
            let dst_w = unsafe { lane_descs[lane].weights.add(local_start * weight_row_bytes) };
            let dst_s = if scale_row_bytes > 0 {
                unsafe { lane_descs[lane].scales.add(local_start * scale_row_bytes) }
            } else {
                std::ptr::null_mut()
            };
            let sources = &row_sources[flat..lane_end];
            #[cfg(target_arch = "x86_64")]
            if allow_nt && weight_row_bytes >= 64 && weight_row_bytes % 64 == 0 {
                match nt_store_isa() {
                    NtStoreIsa::Avx512 if (dst_w as usize) % 64 == 0 => {
                        unsafe {
                            copy_indexed_planar_avx512(
                                src_weights,
                                src_scales,
                                sources,
                                dst_w,
                                dst_s,
                                weight_row_bytes,
                                scale_row_bytes,
                            );
                        }
                        used_nt = true;
                        flat = lane_end;
                        lane += 1;
                        continue;
                    }
                    NtStoreIsa::Avx512 | NtStoreIsa::Avx2 if (dst_w as usize) % 32 == 0 => {
                        unsafe {
                            copy_indexed_planar_avx2(
                                src_weights,
                                src_scales,
                                sources,
                                dst_w,
                                dst_s,
                                weight_row_bytes,
                                scale_row_bytes,
                            );
                        }
                        used_nt = true;
                        flat = lane_end;
                        lane += 1;
                        continue;
                    }
                    _ => {}
                }
            }
            unsafe {
                copy_indexed_planar_scalar(
                    src_weights,
                    src_scales,
                    sources,
                    dst_w,
                    dst_s,
                    weight_row_bytes,
                    scale_row_bytes,
                );
            }
        }
        flat = lane_end;
        lane += 1;
    }
    #[cfg(target_arch = "x86_64")]
    if used_nt {
        unsafe { std::arch::x86_64::_mm_sfence() };
    }
}

/// The first miss starts a serial disk phase after all cache hits are staged.
/// Keep one timestamp for the batch, not the sum of parallel reader durations.
#[derive(Default)]
struct CachedGatherTiming {
    fetch: Option<(Instant, bool)>,
}

impl CachedGatherTiming {
    fn start_fetch(&mut self, mixed: bool) {
        self.fetch = Some((Instant::now(), mixed));
    }

    fn record(self, stats: &Stats, count: u64, begin: Instant, succeeded: bool) {
        if !succeeded && self.fetch.is_none() {
            return;
        }
        let elapsed = duration_ns_u64(begin.elapsed());
        if let Some((start, mixed)) = self.fetch {
            let outcome = if mixed {
                GatherOutcome::Mixed
            } else {
                GatherOutcome::Disk
            };
            let cache = duration_ns_u64(start.saturating_duration_since(begin)).min(elapsed);
            stats.record_gather(count, outcome, 0, cache, elapsed - cache);
        } else {
            stats.record_gather(count, GatherOutcome::Cache, 0, elapsed, 0);
        }
    }
}

#[inline]
fn duration_ns_u64(duration: std::time::Duration) -> u64 {
    duration.as_nanos().min(u64::MAX as u128) as u64
}

pub(super) struct CachedReader {
    disk: DiskReader,
    cache: RowCache,
    requests: Vec<(i64, usize)>,
    miss_ids: Vec<i64>,
    miss_groups: Vec<(usize, usize)>,
    /// Flat destination-ordered source table indexed by output row (`0..total_rows`):
    /// holds a cache slot (or miss index), `ROW_SOURCE_ZERO` for `-1` padding, or
    /// `ROW_SOURCE_SKIP` for rows left untouched in the current pass.
    row_sources: Vec<usize>,
    miss_output: Vec<u8>,
    pending_commit: Option<[usize; 2]>,
    max_rows: usize,
}

impl CachedReader {
    pub(crate) fn workspace_bytes(planes: &Planes, max_rows: usize) -> Result<usize> {
        if max_rows == 0 {
            return Err("embedding row cache requires a nonzero gather capacity".into());
        }
        let row_bytes = planes.row_bytes();
        max_rows
            .checked_mul(
                size_of::<(i64, usize)>()
                    + size_of::<i64>()
                    + size_of::<(usize, usize)>()
                    + size_of::<usize>()
                    + row_bytes,
            )
            .and_then(|n| n.checked_add(size_of::<Self>()))
            .ok_or_else(|| "embedding row cache workspace size overflow".into())
    }

    pub(crate) fn supports_budget(planes: &Planes, budget: usize, max_rows: usize) -> bool {
        let Ok(workspace) = Self::workspace_bytes(planes, max_rows) else {
            return false;
        };
        let Some(payload_budget) = budget.checked_sub(workspace) else {
            return false;
        };
        let Some(rows) = planes.weights.nbytes.checked_div(planes.weights.row_bytes) else {
            return false;
        };
        RowCache::check_budget(payload_budget, rows, planes.row_bytes()).is_ok()
    }

    fn new(disk: DiskReader, planes: &Planes, budget: usize, max_rows: usize) -> Result<Self> {
        let row_bytes = planes.row_bytes();
        let workspace = Self::workspace_bytes(planes, max_rows)?;
        let payload_budget = budget
            .checked_sub(workspace)
            .ok_or("embedding row cache budget cannot hold its bounded miss workspace")?;
        fn allocated<T: Copy>(len: usize, value: T) -> Result<Vec<T>> {
            let mut data = Vec::new();
            data.try_reserve_exact(len)
                .map_err(|e| format!("embedding row cache workspace: {e}"))?;
            data.resize(len, value);
            // Touch the entire workspace at startup, including vectors whose length
            // is cleared after allocation.
            for index in (0..len).step_by((4096 / size_of::<T>()).max(1)) {
                unsafe { data.as_mut_ptr().add(index).write_volatile(data[index]) };
            }
            Ok(data)
        }
        let mut requests = allocated(max_rows, (0i64, 0usize))?;
        let mut miss_ids = allocated(max_rows, 0i64)?;
        let mut miss_groups = allocated(max_rows, (0usize, 0usize))?;
        let mut row_sources = allocated(max_rows, ROW_SOURCE_SKIP)?;
        requests.clear();
        miss_ids.clear();
        miss_groups.clear();
        row_sources.clear();
        let miss_output = allocated(max_rows * row_bytes, 0u8)?;
        let cache = RowCache::new(
            payload_budget,
            planes.weights.nbytes / planes.weights.row_bytes,
            row_bytes,
        )?;
        let bytes = cache.bytes() + workspace;
        disk.stats
            .capacity_rows
            .fetch_add(cache.capacity() as u64, Ordering::Relaxed);
        disk.stats
            .cache_bytes
            .fetch_add(bytes as u64, Ordering::Relaxed);
        Ok(Self {
            disk,
            cache,
            requests,
            miss_ids,
            miss_groups,
            row_sources,
            miss_output,
            pending_commit: None,
            max_rows,
        })
    }

    fn clear_pending_commit(&mut self) {
        self.pending_commit = None;
        self.miss_ids.clear();
    }

    fn record_lookup(&mut self, id: i64, hash: u64, begin: usize, end: usize) -> (u64, usize) {
        if let Some(slot) = self.cache.get_slot_hashed(id, hash) {
            for &(_, row) in &self.requests[begin..end] {
                self.row_sources[row] = slot;
            }
            (1, end - begin)
        } else {
            self.miss_ids.push(id);
            self.miss_groups.push((begin, end));
            (0, 0)
        }
    }

    /// Resolve unique runs in sorted `requests` into destination-ordered `row_sources` hits
    /// and miss groups while prefetching candidate cache sets and updating cache usage counters
    /// in ascending ID order. Returns `(unique_hit_ids, total_hit_rows)`.
    fn lookup_sorted_requests(&mut self) -> (u64, usize) {
        let len = self.requests.len();
        let mut ring = [(0i64, 0u64, 0usize, 0usize); LOOKUP_PREFETCH_DISTANCE];
        let mut head = 0usize;
        let mut pending = 0usize;
        let mut hits = 0u64;
        let mut hit_rows = 0usize;
        let mut begin = 0usize;
        while begin < len {
            let id = self.requests[begin].0;
            let mut end = begin + 1;
            while end < len && self.requests[end].0 == id {
                end += 1;
            }
            let hash = RowCache::hash(id);
            self.cache.prefetch_lookup(hash);
            if pending == LOOKUP_PREFETCH_DISTANCE {
                let (old_id, old_hash, old_begin, old_end) = ring[head];
                head = (head + 1) % LOOKUP_PREFETCH_DISTANCE;
                pending -= 1;
                let (h, rows) = self.record_lookup(old_id, old_hash, old_begin, old_end);
                hits += h;
                hit_rows += rows;
            }
            let tail = (head + pending) % LOOKUP_PREFETCH_DISTANCE;
            ring[tail] = (id, hash, begin, end);
            pending += 1;
            begin = end;
        }
        while pending > 0 {
            let (old_id, old_hash, old_begin, old_end) = ring[head];
            head = (head + 1) % LOOKUP_PREFETCH_DISTANCE;
            pending -= 1;
            let (h, rows) = self.record_lookup(old_id, old_hash, old_begin, old_end);
            hits += h;
            hit_rows += rows;
        }
        (hits, hit_rows)
    }

    /// Populate `output` from cached hits and direct-I/O misses without inserting
    /// misses into the row cache yet. Returns `true` when [`Self::commit_misses`]
    /// must insert the fetched misses after the caller signals the consumer.
    #[allow(clippy::too_many_arguments)]
    fn gather_into_output(
        &mut self,
        planes: &Planes,
        ids: &[i64],
        output: &mut [u8],
        gather_threads: usize,
        priority: GatherPriority,
        preemptible: bool,
        allow_nt: bool,
        timing: &mut CachedGatherTiming,
    ) -> Result<bool> {
        self.gather_into_output_with_pool(
            planes,
            ids,
            output,
            gather_threads,
            priority,
            preemptible,
            allow_nt,
            GatherPool::global(),
            timing,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn gather_into_output_with_pool(
        &mut self,
        planes: &Planes,
        ids: &[i64],
        output: &mut [u8],
        gather_threads: usize,
        priority: GatherPriority,
        preemptible: bool,
        allow_nt: bool,
        pool: &GatherPool,
        timing: &mut CachedGatherTiming,
    ) -> Result<bool> {
        self.clear_pending_commit();
        if ids.len() > self.max_rows {
            return Err("embedding gather exceeds the row cache workspace capacity".into());
        }
        let weights = planes.weights.row_bytes;
        let scales = planes.scale_row_bytes();
        let row_bytes = weights + scales;
        let total_rows = ids.len();
        let scale_base = total_rows * weights;
        self.requests.clear();
        self.miss_groups.clear();
        self.row_sources.clear();
        self.row_sources.resize(total_rows, ROW_SOURCE_SKIP);
        let mut staged_rows = 0usize;
        for (row, &id) in ids.iter().enumerate() {
            if id < 0 {
                self.row_sources[row] = ROW_SOURCE_ZERO;
                staged_rows += 1;
            } else {
                self.requests.push((id, row));
            }
        }
        self.requests.sort_unstable_by_key(|&(id, _)| id);
        let (hits, hit_rows) = self.lookup_sorted_requests();
        staged_rows += hit_rows;
        if staged_rows > 0 {
            let lane_offsets = [0usize, total_rows];
            let lane_descs = [LaneDest {
                weights: output.as_mut_ptr(),
                scales: if scales > 0 {
                    // SAFETY: `output.len() == total_rows * (weights + scales)`.
                    unsafe { output.as_mut_ptr().add(scale_base) }
                } else {
                    std::ptr::null_mut()
                },
            }];
            let threads = cached_hit_gather_threads(staged_rows, row_bytes, gather_threads);
            let use_nt = allow_nt && staged_rows >= NT_STORE_MIN_ROWS;
            pool.run_indexed_interleaved(
                self.cache.payload(),
                &self.row_sources,
                &lane_descs,
                &lane_offsets,
                weights,
                scales,
                threads,
                priority,
                preemptible,
                use_nt,
            );
        }
        self.disk.stats.hits.fetch_add(hits, Ordering::Relaxed);
        self.disk
            .stats
            .misses
            .fetch_add(self.miss_ids.len() as u64, Ordering::Relaxed);
        if self.miss_ids.is_empty() {
            return Ok(false);
        }
        timing.start_fetch(hits > 0);
        let count = self.miss_ids.len();
        if let Err(error) = self.disk.gather(
            planes,
            &self.miss_ids,
            &mut self.miss_output[..count * row_bytes],
            priority,
            preemptible,
        ) {
            self.clear_pending_commit();
            return Err(error);
        }
        if count >= MISS_SCATTER_PARALLEL_MIN_MISSES {
            self.row_sources.fill(ROW_SOURCE_SKIP);
            let mut miss_dest_rows = 0usize;
            for (miss_idx, &(begin, end)) in self.miss_groups.iter().enumerate() {
                for &(_, row) in &self.requests[begin..end] {
                    self.row_sources[row] = miss_idx;
                    miss_dest_rows += 1;
                }
            }
            let lane_offsets = [0usize, total_rows];
            let lane_descs = [LaneDest {
                weights: output.as_mut_ptr(),
                scales: if scales > 0 {
                    unsafe { output.as_mut_ptr().add(scale_base) }
                } else {
                    std::ptr::null_mut()
                },
            }];
            let (src_weights, src_scales) =
                self.miss_output[..count * row_bytes].split_at(count * weights);
            let threads = cached_hit_gather_threads(miss_dest_rows, row_bytes, gather_threads);
            let use_nt = allow_nt && miss_dest_rows >= NT_STORE_MIN_ROWS;
            pool.run_indexed_planar(
                src_weights,
                src_scales,
                &self.row_sources,
                &lane_descs,
                &lane_offsets,
                weights,
                scales,
                threads,
                priority,
                preemptible,
                use_nt,
            );
        } else {
            for (index, &(begin, end)) in self.miss_groups.iter().enumerate() {
                let w = &self.miss_output[index * weights..(index + 1) * weights];
                let s = &self.miss_output
                    [count * weights + index * scales..count * weights + (index + 1) * scales];
                for &(_, row) in &self.requests[begin..end] {
                    output[row * weights..(row + 1) * weights].copy_from_slice(w);
                    if scales > 0 {
                        output[scale_base + row * scales..scale_base + (row + 1) * scales]
                            .copy_from_slice(s);
                    }
                }
            }
        }
        self.pending_commit = Some([weights, scales]);
        Ok(true)
    }

    /// Coalesced multi-lane gather: merge all collected TP ranks' unique cache misses into
    /// one `DiskReader::gather` (`io_uring` submission), scatter cache hits and misses
    /// directly into each lane's `(weights, scales)` output slices, and defer
    /// [`Self::commit_misses`] until after the caller signals all collected ranks together.
    #[allow(clippy::too_many_arguments)]
    fn gather_batch_into_lanes(
        &mut self,
        planes: &Planes,
        lane_ids: &[&[i64]],
        lane_outputs: &mut [LaneOutput<'_>],
        gather_threads: usize,
        priority: GatherPriority,
        preemptible: bool,
        allow_nt: bool,
        timing: &mut CachedGatherTiming,
    ) -> Result<bool> {
        self.gather_batch_into_lanes_with_pool(
            planes,
            lane_ids,
            lane_outputs,
            gather_threads,
            priority,
            preemptible,
            allow_nt,
            GatherPool::global(),
            timing,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn gather_batch_into_lanes_with_pool(
        &mut self,
        planes: &Planes,
        lane_ids: &[&[i64]],
        lane_outputs: &mut [LaneOutput<'_>],
        gather_threads: usize,
        priority: GatherPriority,
        preemptible: bool,
        allow_nt: bool,
        pool: &GatherPool,
        timing: &mut CachedGatherTiming,
    ) -> Result<bool> {
        self.clear_pending_commit();
        if lane_ids.len() != lane_outputs.len()
            || lane_ids.is_empty()
            || lane_ids.len() > MAX_COALESCED_LANES
        {
            return Err("invalid coalesced Engram batch lane count".into());
        }
        let weights = planes.weights.row_bytes;
        let scales = planes.scale_row_bytes();
        let row_bytes = weights + scales;
        let has_scales = planes.scales.is_some();
        let mut offsets = [0usize; MAX_COALESCED_LANES + 1];
        let mut total_rows = 0usize;
        for (lane, (ids, out)) in lane_ids.iter().zip(lane_outputs.iter()).enumerate() {
            let expected_w = ids
                .len()
                .checked_mul(weights)
                .ok_or("Engram host delivery size overflow")?;
            if out.weights.len() != expected_w {
                return Err("Engram staging size differs from row count".into());
            }
            match (has_scales, out.scales.as_deref()) {
                (true, Some(out_s)) => {
                    let expected_s = ids
                        .len()
                        .checked_mul(scales)
                        .ok_or("Engram host delivery size overflow")?;
                    if out_s.len() != expected_s {
                        return Err("Engram staging size differs from row count".into());
                    }
                }
                (false, None) => {}
                _ => return Err("Engram scale plane differs from destination".into()),
            }
            total_rows = total_rows
                .checked_add(ids.len())
                .ok_or("Engram coalesced batch row count overflow")?;
            offsets[lane + 1] = total_rows;
        }
        if total_rows > self.max_rows {
            return Err("embedding gather exceeds the row cache workspace capacity".into());
        }
        let lane_count = lane_ids.len();
        let lane_offsets = &offsets[..=lane_count];
        self.requests.clear();
        self.miss_groups.clear();
        self.row_sources.clear();
        self.row_sources.resize(total_rows, ROW_SOURCE_SKIP);
        let mut staged_rows = 0usize;
        for (lane, ids) in lane_ids.iter().enumerate() {
            let base = lane_offsets[lane];
            for (row, &id) in ids.iter().enumerate() {
                if id < 0 {
                    self.row_sources[base + row] = ROW_SOURCE_ZERO;
                    staged_rows += 1;
                } else {
                    self.requests.push((id, base + row));
                }
            }
        }
        self.requests.sort_unstable_by_key(|&(id, _)| id);
        let (hits, hit_rows) = self.lookup_sorted_requests();
        staged_rows += hit_rows;
        if staged_rows > 0 {
            let mut lane_descs = [LaneDest {
                weights: std::ptr::null_mut(),
                scales: std::ptr::null_mut(),
            }; MAX_COALESCED_LANES];
            for (lane, out) in lane_outputs.iter_mut().enumerate() {
                lane_descs[lane] = LaneDest {
                    weights: out.weights.as_mut_ptr(),
                    scales: out
                        .scales
                        .as_deref_mut()
                        .map_or(std::ptr::null_mut(), <[u8]>::as_mut_ptr),
                };
            }
            let threads = cached_hit_gather_threads(staged_rows, row_bytes, gather_threads);
            let use_nt = allow_nt && staged_rows >= NT_STORE_MIN_ROWS;
            pool.run_indexed_interleaved(
                self.cache.payload(),
                &self.row_sources,
                &lane_descs[..lane_count],
                lane_offsets,
                weights,
                scales,
                threads,
                priority,
                preemptible,
                use_nt,
            );
        }
        self.disk.stats.hits.fetch_add(hits, Ordering::Relaxed);
        self.disk
            .stats
            .misses
            .fetch_add(self.miss_ids.len() as u64, Ordering::Relaxed);
        if self.miss_ids.is_empty() {
            return Ok(false);
        }
        timing.start_fetch(hits > 0);
        let count = self.miss_ids.len();
        if let Err(error) = self.disk.gather(
            planes,
            &self.miss_ids,
            &mut self.miss_output[..count * row_bytes],
            priority,
            preemptible,
        ) {
            self.clear_pending_commit();
            return Err(error);
        }
        if count >= MISS_SCATTER_PARALLEL_MIN_MISSES {
            self.row_sources.fill(ROW_SOURCE_SKIP);
            let mut miss_dest_rows = 0usize;
            for (miss_idx, &(begin, end)) in self.miss_groups.iter().enumerate() {
                for &(_, flat_row) in &self.requests[begin..end] {
                    self.row_sources[flat_row] = miss_idx;
                    miss_dest_rows += 1;
                }
            }
            let mut lane_descs = [LaneDest {
                weights: std::ptr::null_mut(),
                scales: std::ptr::null_mut(),
            }; MAX_COALESCED_LANES];
            for (lane, out) in lane_outputs.iter_mut().enumerate() {
                lane_descs[lane] = LaneDest {
                    weights: out.weights.as_mut_ptr(),
                    scales: out
                        .scales
                        .as_deref_mut()
                        .map_or(std::ptr::null_mut(), <[u8]>::as_mut_ptr),
                };
            }
            let (src_weights, src_scales) =
                self.miss_output[..count * row_bytes].split_at(count * weights);
            let threads = cached_hit_gather_threads(miss_dest_rows, row_bytes, gather_threads);
            let use_nt = allow_nt && miss_dest_rows >= NT_STORE_MIN_ROWS;
            pool.run_indexed_planar(
                src_weights,
                src_scales,
                &self.row_sources,
                &lane_descs[..lane_count],
                lane_offsets,
                weights,
                scales,
                threads,
                priority,
                preemptible,
                use_nt,
            );
        } else {
            for (index, &(begin, end)) in self.miss_groups.iter().enumerate() {
                let w = &self.miss_output[index * weights..(index + 1) * weights];
                let s = &self.miss_output
                    [count * weights + index * scales..count * weights + (index + 1) * scales];
                for &(_, flat_row) in &self.requests[begin..end] {
                    let (lane, row) = locate_lane_row(lane_offsets, flat_row);
                    lane_outputs[lane].weights[row * weights..(row + 1) * weights]
                        .copy_from_slice(w);
                    if scales > 0
                        && let Some(dst_s) = lane_outputs[lane].scales.as_deref_mut()
                    {
                        dst_s[row * scales..(row + 1) * scales].copy_from_slice(s);
                    }
                }
            }
        }
        self.pending_commit = Some([weights, scales]);
        Ok(true)
    }

    /// Insert misses fetched by the preceding successful [`Self::gather_into_output`]
    /// into the row cache after the staging frame has been signaled.
    fn commit_misses(&mut self) {
        let Some([weights, scales]) = self.pending_commit.take() else {
            self.miss_ids.clear();
            return;
        };
        let count = self.miss_ids.len();
        if count == 0 {
            return;
        }
        let mut added = 0u64;
        let mut evicted = 0u64;
        let mut upcoming = [(0i64, 0u64); LOOKUP_PREFETCH_DISTANCE];
        for index in 0..count.min(LOOKUP_PREFETCH_DISTANCE) {
            let id = self.miss_ids[index];
            let hash = RowCache::hash(id);
            self.cache.prefetch_sets(hash);
            upcoming[index] = (id, hash);
        }
        for index in 0..count {
            let slot = index % LOOKUP_PREFETCH_DISTANCE;
            let (id, hash) = upcoming[slot];
            let next_index = index + LOOKUP_PREFETCH_DISTANCE;
            if next_index < count {
                let next_id = self.miss_ids[next_index];
                let next_hash = RowCache::hash(next_id);
                self.cache.prefetch_sets(next_hash);
                upcoming[slot] = (next_id, next_hash);
            }
            let w = &self.miss_output[index * weights..(index + 1) * weights];
            let s = &self.miss_output
                [count * weights + index * scales..count * weights + (index + 1) * scales];
            // Only complete successful disk gathers enter the immutable cache.
            let inserted = self.cache.insert_hashed(id, hash, w, s);
            added += u64::from(inserted.added);
            evicted += u64::from(inserted.evicted);
        }
        self.miss_ids.clear();
        self.disk
            .stats
            .resident_rows
            .fetch_add(added, Ordering::Relaxed);
        self.disk
            .stats
            .evictions
            .fetch_add(evicted, Ordering::Relaxed);
    }

    fn warm(&mut self, planes: &Planes, ids: &[i64]) -> Result<usize> {
        self.clear_pending_commit();
        let weights = planes.weights.row_bytes;
        let scales = planes.scale_row_bytes();
        let limit = planes.weights.nbytes / weights;
        let mut total_loaded = 0usize;
        for chunk in ids.chunks(self.max_rows) {
            self.miss_ids.clear();
            for &id in chunk {
                if id >= 0 && (id as usize) < limit {
                    self.miss_ids.push(id);
                }
            }
            if self.miss_ids.is_empty() {
                continue;
            }
            self.miss_ids.sort_unstable();
            self.miss_ids.dedup();
            let mut misses = 0usize;
            for index in 0..self.miss_ids.len() {
                let id = self.miss_ids[index];
                if !self.cache.pin_if_present(id) {
                    self.miss_ids[misses] = id;
                    misses += 1;
                }
            }
            self.miss_ids.truncate(misses);
            if self.miss_ids.is_empty() {
                continue;
            }
            let count = self.miss_ids.len();
            if let Err(error) = self.disk.gather(
                planes,
                &self.miss_ids,
                &mut self.miss_output[..count * (weights + scales)],
                GatherPriority {
                    sequence: u64::MAX,
                    layer: u32::MAX,
                },
                true,
            ) {
                self.miss_ids.clear();
                return Err(error);
            }
            let mut added = 0u64;
            let mut evicted = 0u64;
            for (index, &id) in self.miss_ids.iter().enumerate() {
                let w = &self.miss_output[index * weights..(index + 1) * weights];
                let s = &self.miss_output
                    [count * weights + index * scales..count * weights + (index + 1) * scales];
                let inserted = self.cache.insert_advisory(id, w, s);
                added += u64::from(inserted.added);
                evicted += u64::from(inserted.evicted);
            }
            self.miss_ids.clear();
            self.disk
                .stats
                .resident_rows
                .fetch_add(added, Ordering::Relaxed);
            self.disk
                .stats
                .evictions
                .fetch_add(evicted, Ordering::Relaxed);
            self.disk
                .stats
                .prefetch_rows_loaded
                .fetch_add(count as u64, Ordering::Relaxed);
            total_loaded += count;
        }
        Ok(total_loaded)
    }

    fn is_poisoned(&self) -> bool {
        self.disk.is_poisoned()
    }
}

enum Data {
    Disk(DiskReader),
    Ram(Arc<Resident>, Option<Arc<Resident>>),
    Cached(Box<CachedReader>),
}

/// Threads a gather of `bytes` may use, capped by the configured `max_threads`.
fn gather_threads(bytes: usize, max_threads: usize) -> usize {
    (bytes / GATHER_BYTES_PER_THREAD).clamp(1, max_threads.max(1))
}

/// Chronological urgency key for CPU gather dispatch across Engram layers and TP ranks.
/// Lower `(sequence, layer)` always preempts higher `(sequence, layer)`.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Ord, PartialOrd)]
struct GatherPriority {
    sequence: u64,
    layer: u32,
}

const PREEMPT_SLICE_ROWS: usize = 24_576;

struct PriorityDispatchState {
    held: bool,
    next_ticket: u64,
    waiters: Vec<(GatherPriority, u64)>,
    #[cfg(test)]
    acquired_order: Vec<GatherPriority>,
}

struct PriorityDispatchLock {
    state: std::sync::Mutex<PriorityDispatchState>,
    wake: std::sync::Condvar,
    waiter_count: std::sync::atomic::AtomicUsize,
}

struct PriorityDispatchGuard<'a> {
    lock: &'a PriorityDispatchLock,
}

impl Drop for PriorityDispatchGuard<'_> {
    fn drop(&mut self) {
        let mut state = self.lock.state.lock().unwrap_or_else(|e| e.into_inner());
        state.held = false;
        if !state.waiters.is_empty() {
            self.lock.wake.notify_all();
        }
    }
}

impl PriorityDispatchLock {
    fn new() -> Self {
        Self {
            state: std::sync::Mutex::new(PriorityDispatchState {
                held: false,
                next_ticket: 0,
                waiters: Vec::with_capacity(8),
                #[cfg(test)]
                acquired_order: Vec::new(),
            }),
            wake: std::sync::Condvar::new(),
            waiter_count: std::sync::atomic::AtomicUsize::new(0),
        }
    }

    #[cfg(test)]
    fn acquired_order(&self) -> Vec<GatherPriority> {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .acquired_order
            .clone()
    }

    fn acquire(&self, priority: GatherPriority) -> PriorityDispatchGuard<'_> {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if !state.held && state.waiters.is_empty() {
            state.held = true;
            #[cfg(test)]
            state.acquired_order.push(priority);
            return PriorityDispatchGuard { lock: self };
        }
        let ticket = state.next_ticket;
        state.next_ticket = state.next_ticket.wrapping_add(1);
        let me = (priority, ticket);
        state.waiters.push(me);
        self.waiter_count
            .store(state.waiters.len(), Ordering::Release);
        while state.held || state.waiters.iter().copied().min() != Some(me) {
            state = self.wake.wait(state).unwrap_or_else(|e| e.into_inner());
        }
        if let Some(pos) = state.waiters.iter().position(|&entry| entry == me) {
            state.waiters.swap_remove(pos);
        }
        self.waiter_count
            .store(state.waiters.len(), Ordering::Release);
        state.held = true;
        #[cfg(test)]
        state.acquired_order.push(priority);
        PriorityDispatchGuard { lock: self }
    }

    #[inline]
    fn has_higher_priority_waiter(&self, priority: GatherPriority) -> bool {
        if self.waiter_count.load(Ordering::Acquire) == 0 {
            return false;
        }
        let state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        state.waiters.iter().any(|&(waiter, _)| waiter < priority)
    }
}

#[derive(Clone, Copy)]
enum GatherOp {
    ResidentSingle {
        data: *const u8,
        data_len: usize,
        ids: *const i64,
        output: *mut u8,
        row_bytes: usize,
    },
    ResidentFused {
        weights: *const u8,
        weights_len: usize,
        scales: *const u8,
        scales_len: usize,
        ids: *const i64,
        out_weights: *mut u8,
        out_scales: *mut u8,
        weight_row_bytes: usize,
        scale_row_bytes: usize,
    },
    IndexedInterleaved {
        payload: *const u8,
        payload_len: usize,
        row_sources: *const usize,
        row_sources_len: usize,
        lane_descs: *const LaneDest,
        lane_offsets: *const usize,
        lane_count: usize,
        weight_row_bytes: usize,
        scale_row_bytes: usize,
        allow_nt: bool,
    },
    IndexedPlanar {
        src_weights: *const u8,
        src_weights_len: usize,
        src_scales: *const u8,
        src_scales_len: usize,
        row_sources: *const usize,
        row_sources_len: usize,
        lane_descs: *const LaneDest,
        lane_offsets: *const usize,
        lane_count: usize,
        weight_row_bytes: usize,
        scale_row_bytes: usize,
        allow_nt: bool,
    },
}

#[derive(Clone, Copy)]
struct GatherJob {
    op: GatherOp,
    start_row: usize,
    slice_end: usize,
    rows_per_chunk: usize,
}

impl GatherJob {
    fn empty() -> Self {
        Self {
            op: GatherOp::ResidentSingle {
                data: std::ptr::null(),
                data_len: 0,
                ids: std::ptr::null(),
                output: std::ptr::null_mut(),
                row_bytes: 0,
            },
            start_row: 0,
            slice_end: 0,
            rows_per_chunk: 0,
        }
    }

    unsafe fn execute_chunk(self, chunk_idx: usize) {
        let chunk_start = self
            .start_row
            .saturating_add(chunk_idx.saturating_mul(self.rows_per_chunk));
        if chunk_start >= self.slice_end {
            return;
        }
        let chunk_end = (chunk_start + self.rows_per_chunk).min(self.slice_end);
        let count = chunk_end - chunk_start;
        match self.op {
            GatherOp::ResidentSingle {
                data,
                data_len,
                ids,
                output,
                row_bytes,
            } => unsafe {
                let data_slice = std::slice::from_raw_parts(data, data_len);
                let ids_slice = std::slice::from_raw_parts(ids.add(chunk_start), count);
                let out_slice = std::slice::from_raw_parts_mut(
                    output.add(chunk_start * row_bytes),
                    count * row_bytes,
                );
                copy_rows(data_slice, row_bytes, ids_slice, out_slice);
            },
            GatherOp::ResidentFused {
                weights,
                weights_len,
                scales,
                scales_len,
                ids,
                out_weights,
                out_scales,
                weight_row_bytes,
                scale_row_bytes,
            } => unsafe {
                let weights_slice = std::slice::from_raw_parts(weights, weights_len);
                let scales_slice = std::slice::from_raw_parts(scales, scales_len);
                let ids_slice = std::slice::from_raw_parts(ids.add(chunk_start), count);
                let out_w = std::slice::from_raw_parts_mut(
                    out_weights.add(chunk_start * weight_row_bytes),
                    count * weight_row_bytes,
                );
                let out_s = std::slice::from_raw_parts_mut(
                    out_scales.add(chunk_start * scale_row_bytes),
                    count * scale_row_bytes,
                );
                copy_rows_fused(
                    weights_slice,
                    weight_row_bytes,
                    scales_slice,
                    scale_row_bytes,
                    ids_slice,
                    out_w,
                    out_s,
                );
            },
            GatherOp::IndexedInterleaved {
                payload,
                payload_len,
                row_sources,
                row_sources_len,
                lane_descs,
                lane_offsets,
                lane_count,
                weight_row_bytes,
                scale_row_bytes,
                allow_nt,
            } => unsafe {
                let payload_slice = std::slice::from_raw_parts(payload, payload_len);
                let sources_slice = std::slice::from_raw_parts(row_sources, row_sources_len);
                let descs_slice = std::slice::from_raw_parts(lane_descs, lane_count);
                let offsets_slice = std::slice::from_raw_parts(lane_offsets, lane_count + 1);
                copy_indexed_interleaved_chunk(
                    payload_slice,
                    sources_slice,
                    descs_slice,
                    offsets_slice,
                    chunk_start,
                    chunk_end,
                    weight_row_bytes,
                    scale_row_bytes,
                    allow_nt,
                );
            },
            GatherOp::IndexedPlanar {
                src_weights,
                src_weights_len,
                src_scales,
                src_scales_len,
                row_sources,
                row_sources_len,
                lane_descs,
                lane_offsets,
                lane_count,
                weight_row_bytes,
                scale_row_bytes,
                allow_nt,
            } => unsafe {
                let w_slice = std::slice::from_raw_parts(src_weights, src_weights_len);
                let s_slice = std::slice::from_raw_parts(src_scales, src_scales_len);
                let sources_slice = std::slice::from_raw_parts(row_sources, row_sources_len);
                let descs_slice = std::slice::from_raw_parts(lane_descs, lane_count);
                let offsets_slice = std::slice::from_raw_parts(lane_offsets, lane_count + 1);
                copy_indexed_planar_chunk(
                    w_slice,
                    s_slice,
                    sources_slice,
                    descs_slice,
                    offsets_slice,
                    chunk_start,
                    chunk_end,
                    weight_row_bytes,
                    scale_row_bytes,
                    allow_nt,
                );
            },
        }
    }
}

struct WorkerSignal {
    generation: u64,
    shutdown: bool,
}

/// Per-worker wakeup slot aligned to a cache line so dispatching `k` workers wakes
/// only workers `0..k` without waking idle threads or contending on a shared mutex.
#[repr(align(64))]
struct WorkerWake {
    state: std::sync::Mutex<WorkerSignal>,
    cv: std::sync::Condvar,
}

struct GatherShared {
    job: std::cell::UnsafeCell<GatherJob>,
    wakes: Vec<WorkerWake>,
    remaining: std::sync::atomic::AtomicUsize,
    panicked: std::sync::atomic::AtomicBool,
}

// SAFETY: `GatherPool::dispatch_lock` serializes writes to `job`, which happen only when
// `remaining == 0`. Each dispatched worker synchronizes-with the write via its private
// `WorkerWake::state` mutex before reading `job`, and publishes completion via
// `remaining.fetch_sub(1, Ordering::Release)` before the caller observes `remaining == 0`.
// Raw pointers inside `GatherJob` reference caller-owned buffers live across the barrier.
unsafe impl Send for GatherShared {}
unsafe impl Sync for GatherShared {}

struct GatherPool {
    dispatch_lock: PriorityDispatchLock,
    shared: Arc<GatherShared>,
    workers: usize,
    handles: Vec<std::thread::JoinHandle<()>>,
}

impl Drop for GatherPool {
    fn drop(&mut self) {
        if self.handles.is_empty() {
            return;
        }
        for wake in &self.shared.wakes[..self.workers] {
            let mut sig = wake.state.lock().unwrap_or_else(|e| e.into_inner());
            sig.shutdown = true;
            wake.cv.notify_one();
        }
        for handle in self.handles.drain(..) {
            let _ = handle.join();
        }
    }
}

impl GatherPool {
    fn global() -> &'static Self {
        static POOL: std::sync::OnceLock<GatherPool> = std::sync::OnceLock::new();
        POOL.get_or_init(|| Self::new_with_workers(default_gather_threads().saturating_sub(1)))
    }

    fn new_with_workers(workers: usize) -> Self {
        let mut wakes = Vec::with_capacity(workers);
        for _ in 0..workers {
            wakes.push(WorkerWake {
                state: std::sync::Mutex::new(WorkerSignal {
                    generation: 0,
                    shutdown: false,
                }),
                cv: std::sync::Condvar::new(),
            });
        }
        let shared = Arc::new(GatherShared {
            job: std::cell::UnsafeCell::new(GatherJob::empty()),
            wakes,
            remaining: std::sync::atomic::AtomicUsize::new(0),
            panicked: std::sync::atomic::AtomicBool::new(false),
        });
        let mut handles = Vec::with_capacity(workers);
        for worker_id in 0..workers {
            let s = shared.clone();
            let Ok(handle) = std::thread::Builder::new()
                .name(format!("flare-gather-{}", worker_id + 1))
                .spawn(move || {
                    crate::os::unpin_current_thread();
                    let wake = &s.wakes[worker_id];
                    let mut seen = 0u64;
                    loop {
                        {
                            let mut sig = wake.state.lock().unwrap_or_else(|e| e.into_inner());
                            while sig.generation == seen && !sig.shutdown {
                                sig = wake.cv.wait(sig).unwrap_or_else(|e| e.into_inner());
                            }
                            if sig.shutdown {
                                break;
                            }
                            seen = sig.generation;
                        }
                        // SAFETY: Acquiring `wake.state` and observing the incremented
                        // `generation` happens-after the dispatcher wrote `s.job`.
                        let job = unsafe { *s.job.get() };
                        let chunk_idx = worker_id + 1;
                        let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                            unsafe { job.execute_chunk(chunk_idx) };
                        }));
                        if res.is_err() {
                            s.panicked.store(true, Ordering::Release);
                        }
                        s.remaining.fetch_sub(1, Ordering::Release);
                    }
                })
            else {
                break;
            };
            handles.push(handle);
        }
        let spawned = handles.len();
        GatherPool {
            dispatch_lock: PriorityDispatchLock::new(),
            shared,
            workers: spawned,
            handles,
        }
    }

    #[cfg(test)]
    fn worker_wake_counts(&self) -> Vec<u64> {
        self.shared.wakes[..self.workers]
            .iter()
            .map(|wake| wake.state.lock().unwrap_or_else(|e| e.into_inner()).generation)
            .collect()
    }

    /// Dispatch a single contiguous row slice `[start_row..slice_end)` across up to `threads`
    /// threads (caller + `worker_chunks` woken workers). Must be called while holding
    /// `self.dispatch_lock`.
    fn dispatch_slice_locked(
        &self,
        op: GatherOp,
        start_row: usize,
        slice_end: usize,
        threads: usize,
        align_rows: usize,
    ) {
        let slice_len = slice_end - start_row;
        if slice_len == 0 {
            return;
        }
        let mut rows_per = slice_len.div_ceil(threads);
        if align_rows > 1 && rows_per > align_rows {
            rows_per = rows_per.next_multiple_of(align_rows);
        }
        let active_chunks = slice_len.div_ceil(rows_per);
        let job = GatherJob {
            op,
            start_row,
            slice_end,
            rows_per_chunk: rows_per,
        };
        if active_chunks <= 1 {
            // SAFETY: Single-chunk execution owns the entire slice directly.
            unsafe { job.execute_chunk(0) };
            return;
        }
        let worker_chunks = active_chunks - 1;
        debug_assert!(worker_chunks <= self.workers);
        // SAFETY: Caller holds `self.dispatch_lock` and previous dispatch finished with
        // `remaining == 0`, so no worker is reading `self.shared.job`.
        unsafe { *self.shared.job.get() = job };
        self.shared.panicked.store(false, Ordering::Relaxed);
        self.shared.remaining.store(worker_chunks, Ordering::Release);
        // Wake only the `worker_chunks` workers assigned to this slice.
        for wake in &self.shared.wakes[..worker_chunks] {
            let mut sig = wake.state.lock().unwrap_or_else(|e| e.into_inner());
            sig.generation = sig.generation.wrapping_add(1);
            wake.cv.notify_one();
        }
        let local_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            unsafe { job.execute_chunk(0) };
        }));
        let mut spins = 0u32;
        while self.shared.remaining.load(Ordering::Acquire) != 0 {
            if spins < 4096 {
                std::hint::spin_loop();
                spins += 1;
            } else {
                std::thread::yield_now();
            }
        }
        if let Err(payload) = local_res {
            std::panic::resume_unwind(payload);
        }
        if self.shared.panicked.load(Ordering::Acquire) {
            panic!("engram gather worker panicked");
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn run_op(
        &self,
        op: GatherOp,
        total_rows: usize,
        threads: usize,
        priority: GatherPriority,
        preemptible: bool,
        align_rows: usize,
    ) {
        if total_rows == 0 {
            return;
        }
        let threads = threads.min(self.workers + 1);
        if threads <= 1 || total_rows <= 1 {
            let job = GatherJob {
                op,
                start_row: 0,
                slice_end: total_rows,
                rows_per_chunk: total_rows,
            };
            unsafe { job.execute_chunk(0) };
            return;
        }
        let slice_rows = if preemptible && total_rows > PREEMPT_SLICE_ROWS {
            PREEMPT_SLICE_ROWS
        } else {
            total_rows
        };
        let mut dispatch = self.dispatch_lock.acquire(priority);
        let mut offset = 0usize;
        while offset < total_rows {
            if offset > 0 && self.dispatch_lock.has_higher_priority_waiter(priority) {
                drop(dispatch);
                dispatch = self.dispatch_lock.acquire(priority);
            }
            let end = (offset + slice_rows).min(total_rows);
            self.dispatch_slice_locked(op, offset, end, threads, align_rows);
            offset = end;
        }
        drop(dispatch);
    }

    #[allow(clippy::too_many_arguments)]
    fn run(
        &self,
        data: &[u8],
        row_bytes: usize,
        ids: &[i64],
        output: &mut [u8],
        threads: usize,
        priority: GatherPriority,
        preemptible: bool,
    ) {
        let op = GatherOp::ResidentSingle {
            data: data.as_ptr(),
            data_len: data.len(),
            ids: ids.as_ptr(),
            output: output.as_mut_ptr(),
            row_bytes,
        };
        self.run_op(op, ids.len(), threads, priority, preemptible, 1);
    }

    #[allow(clippy::too_many_arguments)]
    fn run_fused(
        &self,
        weights: &[u8],
        weight_row_bytes: usize,
        scales: &[u8],
        scale_row_bytes: usize,
        ids: &[i64],
        out_weights: &mut [u8],
        out_scales: &mut [u8],
        threads: usize,
        priority: GatherPriority,
        preemptible: bool,
    ) {
        let op = GatherOp::ResidentFused {
            weights: weights.as_ptr(),
            weights_len: weights.len(),
            scales: scales.as_ptr(),
            scales_len: scales.len(),
            ids: ids.as_ptr(),
            out_weights: out_weights.as_mut_ptr(),
            out_scales: out_scales.as_mut_ptr(),
            weight_row_bytes,
            scale_row_bytes,
        };
        self.run_op(
            op,
            ids.len(),
            threads,
            priority,
            preemptible,
            row_alignment_for_scales(scale_row_bytes),
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn run_indexed_interleaved(
        &self,
        payload: &[u8],
        row_sources: &[usize],
        lane_descs: &[LaneDest],
        lane_offsets: &[usize],
        weight_row_bytes: usize,
        scale_row_bytes: usize,
        threads: usize,
        priority: GatherPriority,
        preemptible: bool,
        allow_nt: bool,
    ) {
        debug_assert_eq!(lane_offsets.len(), lane_descs.len() + 1);
        let op = GatherOp::IndexedInterleaved {
            payload: payload.as_ptr(),
            payload_len: payload.len(),
            row_sources: row_sources.as_ptr(),
            row_sources_len: row_sources.len(),
            lane_descs: lane_descs.as_ptr(),
            lane_offsets: lane_offsets.as_ptr(),
            lane_count: lane_descs.len(),
            weight_row_bytes,
            scale_row_bytes,
            allow_nt,
        };
        self.run_op(
            op,
            row_sources.len(),
            threads,
            priority,
            preemptible,
            row_alignment_for_scales(scale_row_bytes),
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn run_indexed_planar(
        &self,
        src_weights: &[u8],
        src_scales: &[u8],
        row_sources: &[usize],
        lane_descs: &[LaneDest],
        lane_offsets: &[usize],
        weight_row_bytes: usize,
        scale_row_bytes: usize,
        threads: usize,
        priority: GatherPriority,
        preemptible: bool,
        allow_nt: bool,
    ) {
        debug_assert_eq!(lane_offsets.len(), lane_descs.len() + 1);
        let op = GatherOp::IndexedPlanar {
            src_weights: src_weights.as_ptr(),
            src_weights_len: src_weights.len(),
            src_scales: src_scales.as_ptr(),
            src_scales_len: src_scales.len(),
            row_sources: row_sources.as_ptr(),
            row_sources_len: row_sources.len(),
            lane_descs: lane_descs.as_ptr(),
            lane_offsets: lane_offsets.as_ptr(),
            lane_count: lane_descs.len(),
            weight_row_bytes,
            scale_row_bytes,
            allow_nt,
        };
        self.run_op(
            op,
            row_sources.len(),
            threads,
            priority,
            preemptible,
            row_alignment_for_scales(scale_row_bytes),
        );
    }
}

#[inline(always)]
unsafe fn prefetch_id_row(base: *const u8, row_bytes: usize, id: i64) {
    if id >= 0 {
        let ptr = unsafe { base.add(id as usize * row_bytes) };
        if row_bytes == 256 {
            prefetch_read(ptr);
            prefetch_read(unsafe { ptr.add(64) });
            prefetch_read(unsafe { ptr.add(128) });
            prefetch_read(unsafe { ptr.add(192) });
        } else {
            prefetch_row(ptr, row_bytes);
        }
    }
}

fn copy_rows(data: &[u8], row_bytes: usize, ids: &[i64], output: &mut [u8]) {
    let base = data.as_ptr();
    let prefetch_init = ids.len().min(PREFETCH_DISTANCE);
    for &id in &ids[..prefetch_init] {
        // SAFETY: Every nonnegative ID in `ids` was validated against the plane extent.
        unsafe { prefetch_id_row(base, row_bytes, id) };
    }
    for (row, &id) in ids.iter().enumerate() {
        if let Some(&next_id) = ids.get(row + PREFETCH_DISTANCE) {
            // SAFETY: Every nonnegative ID in `ids` was validated against the plane extent.
            unsafe { prefetch_id_row(base, row_bytes, next_id) };
        }
        let target = &mut output[row * row_bytes..(row + 1) * row_bytes];
        if id < 0 {
            target.fill(0);
        } else {
            let start = id as usize * row_bytes;
            target.copy_from_slice(&data[start..start + row_bytes]);
        }
    }
}

fn copy_rows_fused(
    weights: &[u8],
    weight_row_bytes: usize,
    scales: &[u8],
    scale_row_bytes: usize,
    ids: &[i64],
    out_weights: &mut [u8],
    out_scales: &mut [u8],
) {
    let w_base = weights.as_ptr();
    let s_base = scales.as_ptr();
    let prefetch_init = ids.len().min(PREFETCH_DISTANCE);
    for &id in &ids[..prefetch_init] {
        // SAFETY: Every nonnegative ID in `ids` was validated against both plane extents.
        unsafe {
            prefetch_id_row(w_base, weight_row_bytes, id);
            prefetch_id_row(s_base, scale_row_bytes, id);
        }
    }
    for (row, &id) in ids.iter().enumerate() {
        if let Some(&next_id) = ids.get(row + PREFETCH_DISTANCE) {
            // SAFETY: Every nonnegative ID in `ids` was validated against both plane extents.
            unsafe {
                prefetch_id_row(w_base, weight_row_bytes, next_id);
                prefetch_id_row(s_base, scale_row_bytes, next_id);
            }
        }
        let w_target = &mut out_weights[row * weight_row_bytes..(row + 1) * weight_row_bytes];
        let s_target = &mut out_scales[row * scale_row_bytes..(row + 1) * scale_row_bytes];
        if id < 0 {
            w_target.fill(0);
            s_target.fill(0);
        } else {
            let idx = id as usize;
            let w_start = idx * weight_row_bytes;
            let s_start = idx * scale_row_bytes;
            w_target.copy_from_slice(&weights[w_start..w_start + weight_row_bytes]);
            s_target.copy_from_slice(&scales[s_start..s_start + scale_row_bytes]);
        }
    }
}

#[cfg(test)]
fn gather_resident_slice(data: &[u8], row_bytes: usize, ids: &[i64], output: &mut [u8]) {
    copy_rows(data, row_bytes, ids, output);
}

fn gather_resident_with_priority(
    data: &Resident,
    row_bytes: usize,
    ids: &[i64],
    output: &mut [u8],
    max_threads: usize,
    priority: GatherPriority,
    preemptible: bool,
) {
    let data = data.bytes();
    let output = &mut output[..ids.len() * row_bytes];
    let threads = gather_threads(output.len(), max_threads);
    if threads > 1 {
        GatherPool::global().run(data, row_bytes, ids, output, threads, priority, preemptible);
        return;
    }
    copy_rows(data, row_bytes, ids, output);
}

#[allow(clippy::too_many_arguments)]
fn gather_resident_pair_slices(
    weights: &Resident,
    weight_row_bytes: usize,
    scales: &Resident,
    scale_row_bytes: usize,
    ids: &[i64],
    out_weights: &mut [u8],
    out_scales: &mut [u8],
    max_threads: usize,
    priority: GatherPriority,
    preemptible: bool,
) {
    let threads = gather_threads(out_weights.len() + out_scales.len(), max_threads);
    if threads > 1 {
        GatherPool::global().run_fused(
            weights.bytes(),
            weight_row_bytes,
            scales.bytes(),
            scale_row_bytes,
            ids,
            out_weights,
            out_scales,
            threads,
            priority,
            preemptible,
        );
        return;
    }
    copy_rows_fused(
        weights.bytes(),
        weight_row_bytes,
        scales.bytes(),
        scale_row_bytes,
        ids,
        out_weights,
        out_scales,
    );
}

#[allow(clippy::too_many_arguments)]
fn gather_resident_pair(
    weights: &Resident,
    weight_row_bytes: usize,
    scales: &Resident,
    scale_row_bytes: usize,
    ids: &[i64],
    output: &mut [u8],
    max_threads: usize,
    priority: GatherPriority,
    preemptible: bool,
) {
    let weight_bytes = ids.len() * weight_row_bytes;
    let scale_bytes = ids.len() * scale_row_bytes;
    let (out_weights, rest) = output.split_at_mut(weight_bytes);
    let out_scales = &mut rest[..scale_bytes];
    gather_resident_pair_slices(
        weights,
        weight_row_bytes,
        scales,
        scale_row_bytes,
        ids,
        out_weights,
        out_scales,
        max_threads,
        priority,
        preemptible,
    );
}

pub(super) fn validate_row_ids(planes: &Planes, ids: &[i64]) -> Result<()> {
    for plane in planes.iter() {
        if ids
            .iter()
            .any(|id| *id < -1 || (*id >= 0 && *id as usize >= plane.nbytes / plane.row_bytes))
        {
            return Err("Engram row exceeds its table".into());
        }
    }
    Ok(())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum RowCacheInit {
    Disabled,
    Immediate(usize),
    Deferred,
}

#[cfg(test)]
impl RowCacheInit {
    fn from_budget(cache_bytes: usize) -> Self {
        if cache_bytes == 0 {
            Self::Disabled
        } else {
            Self::Immediate(cache_bytes)
        }
    }
}

pub(crate) struct Reader {
    data: Data,
    stats: Arc<Stats>,
    gather_threads: usize,
    priority_layer: u32,
    preemptible: bool,
}
impl Reader {
    #[cfg(test)]
    pub(super) fn open(
        path: &Path,
        planes: &Planes,
        resident: bool,
        cache_bytes: usize,
        max_rows: usize,
        stats: Arc<Stats>,
    ) -> Result<Self> {
        Self::from_files(
            &[Arc::new(open_file(path)?)],
            planes,
            resident,
            cache_bytes,
            max_rows,
            stats,
            1,
            false,
        )
        .map(|reader| reader.with_gather_threads(4))
    }
    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub fn from_files(
        files: &[Arc<File>],
        planes: &Planes,
        resident: bool,
        cache_bytes: usize,
        max_rows: usize,
        stats: Arc<Stats>,
        workers: usize,
        resident_scales: bool,
    ) -> Result<Self> {
        Self::from_files_impl(
            files,
            planes,
            resident,
            RowCacheInit::from_budget(cache_bytes),
            max_rows,
            stats,
            workers,
            resident_scales,
            DEPTH,
            ThpAdvice::Default,
            MAX_LOAD_READERS,
            None,
            None,
            None,
            None,
        )
    }

    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn from_files_with_depth(
        files: &[Arc<File>],
        planes: &Planes,
        resident: bool,
        cache_bytes: usize,
        max_rows: usize,
        stats: Arc<Stats>,
        workers: usize,
        resident_scales: bool,
        total_depth: usize,
    ) -> Result<Self> {
        Self::from_files_impl(
            files,
            planes,
            resident,
            RowCacheInit::from_budget(cache_bytes),
            max_rows,
            stats,
            workers,
            resident_scales,
            total_depth,
            ThpAdvice::Default,
            MAX_LOAD_READERS,
            None,
            None,
            None,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn from_files_with_progress_cancel(
        files: &[Arc<File>],
        planes: &Planes,
        resident: bool,
        row_cache: RowCacheInit,
        max_rows: usize,
        stats: Arc<Stats>,
        workers: usize,
        resident_scales: bool,
        thp: ThpAdvice,
        load_readers: usize,
        budget: Option<&LoaderBudget>,
        progress_phase: Option<&Phase>,
        progress_bytes: Option<&std::sync::atomic::AtomicU64>,
        cancel: Option<&std::sync::atomic::AtomicBool>,
    ) -> Result<Self> {
        Self::from_files_impl(
            files,
            planes,
            resident,
            row_cache,
            max_rows,
            stats,
            workers,
            resident_scales,
            DEPTH,
            thp,
            load_readers,
            budget,
            progress_phase,
            progress_bytes,
            cancel,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn from_files_impl(
        files: &[Arc<File>],
        planes: &Planes,
        resident: bool,
        row_cache: RowCacheInit,
        max_rows: usize,
        stats: Arc<Stats>,
        workers: usize,
        resident_scales: bool,
        total_depth: usize,
        thp: ThpAdvice,
        load_readers: usize,
        budget: Option<&LoaderBudget>,
        progress_phase: Option<&Phase>,
        progress_bytes: Option<&std::sync::atomic::AtomicU64>,
        cancel: Option<&std::sync::atomic::AtomicBool>,
    ) -> Result<Self> {
        if resident && !matches!(row_cache, RowCacheInit::Disabled) {
            return Err("embedding row cache requires disk table storage".into());
        }
        if planes
            .iter()
            .flat_map(|plane| &plane.segments)
            .any(|seg| seg.file >= files.len())
        {
            return Err("embedding plane references an unknown file".into());
        }
        let load_readers = load_readers.clamp(1, MAX_LOAD_READERS);
        let data = if resident {
            if let Some(scale_plane) = &planes.scales {
                // Load weights and scales planes concurrently while respecting the shared
                // aggregate loader concurrency budget.
                let plane_readers = (load_readers / 2).max(1);
                let (weights, scales) =
                    std::thread::scope(|scope| -> Result<(Resident, Resident)> {
                        let scale_handle = std::thread::Builder::new()
                            .name("flare-table-scales".into())
                            .spawn_scoped(scope, move || {
                                Resident::load_plane_cancel(
                                    files,
                                    scale_plane,
                                    thp,
                                    plane_readers,
                                    budget,
                                    progress_phase,
                                    progress_bytes,
                                    cancel,
                                )
                            })
                            .map_err(|e| format!("start resident Engram scales loader: {e}"))?;
                        let weights = Resident::load_plane_cancel(
                            files,
                            &planes.weights,
                            thp,
                            plane_readers,
                            budget,
                            progress_phase,
                            progress_bytes,
                            cancel,
                        );
                        let scales = scale_handle
                            .join()
                            .map_err(|_| "resident Engram scales loader panicked")?;
                        Ok((weights?, scales?))
                    })?;
                Data::Ram(Arc::new(weights), Some(Arc::new(scales)))
            } else {
                let weights = Resident::load_plane_cancel(
                    files,
                    &planes.weights,
                    thp,
                    load_readers,
                    budget,
                    progress_phase,
                    progress_bytes,
                    cancel,
                )?;
                Data::Ram(Arc::new(weights), None)
            }
        } else {
            let mut disk =
                DiskReader::from_files_with_depth(files, stats.clone(), workers, total_depth)?;
            if resident_scales {
                if let Some(scale_plane) = &planes.scales {
                    disk.resident_scales = Some(Resident::load_plane_cancel(
                        files,
                        scale_plane,
                        thp,
                        load_readers,
                        budget,
                        progress_phase,
                        progress_bytes,
                        cancel,
                    )?);
                    stats.resident_scale_bytes.fetch_add(
                        scale_plane.resident_bytes()? as u64,
                        Ordering::Relaxed,
                    );
                }
            }
            match row_cache {
                RowCacheInit::Immediate(cache_bytes) => Data::Cached(Box::new(CachedReader::new(
                    disk,
                    planes,
                    cache_bytes,
                    max_rows,
                )?)),
                RowCacheInit::Deferred => Data::Disk(disk),
                RowCacheInit::Disabled => {
                    disk.enable_batch_scratch(max_rows, planes.row_bytes())?;
                    Data::Disk(disk)
                }
            }
        };
        Ok(Self {
            data,
            stats,
            gather_threads: default_gather_threads(),
            priority_layer: 0,
            preemptible: false,
        })
    }

    pub(super) fn into_cached(
        self,
        planes: &Planes,
        budget: usize,
        max_rows: usize,
    ) -> Result<Self> {
        let Self {
            data,
            stats,
            gather_threads,
            priority_layer,
            preemptible,
        } = self;
        let Data::Disk(disk) = data else {
            return Err(match data {
                Data::Ram(_, _) => "embedding row cache requires disk table storage".into(),
                Data::Cached(_) => "embedding row cache is already installed".into(),
                Data::Disk(_) => unreachable!(),
            });
        };
        if budget == 0 {
            return Err("embedding row cache requires a nonzero budget".into());
        }
        let cached = CachedReader::new(disk, planes, budget, max_rows)?;
        Ok(Self {
            data: Data::Cached(Box::new(cached)),
            stats,
            gather_threads,
            priority_layer,
            preemptible,
        })
    }

    pub fn with_gather_threads(mut self, threads: usize) -> Self {
        self.gather_threads = threads.max(1);
        self
    }

    pub fn with_priority_layer(mut self, layer: u32, preemptible: bool) -> Self {
        self.priority_layer = layer;
        self.preemptible = preemptible;
        self
    }

    pub(super) fn gather_threads(&self) -> usize {
        self.gather_threads
    }

    pub(super) fn ram_planes(&self) -> Option<(&Arc<Resident>, Option<&Arc<Resident>>)> {
        match &self.data {
            Data::Ram(weights, scales) => Some((weights, scales.as_ref())),
            Data::Disk(_) | Data::Cached(_) => None,
        }
    }

    pub(super) fn has_row_cache(&self) -> bool {
        matches!(self.data, Data::Cached(_))
    }

    pub(super) fn resident(
        weights: Arc<Resident>,
        scales: Option<Arc<Resident>>,
        stats: Arc<Stats>,
    ) -> Self {
        Self {
            data: Data::Ram(weights, scales),
            stats,
            gather_threads: default_gather_threads(),
            priority_layer: 0,
            preemptible: false,
        }
    }

    pub(super) fn is_poisoned(&self) -> bool {
        match &self.data {
            Data::Disk(reader) => reader.is_poisoned(),
            Data::Cached(reader) => reader.is_poisoned(),
            Data::Ram(_, _) => false,
        }
    }

    pub(super) fn max_warm_rows(&self) -> usize {
        match &self.data {
            Data::Cached(reader) => reader.max_rows,
            Data::Disk(_) | Data::Ram(_, _) => usize::MAX,
        }
    }

    /// Maximum total rows across all lanes in one coalesced multi-rank gather batch.
    pub(super) fn max_batch_rows(&self) -> usize {
        match &self.data {
            Data::Cached(reader) => reader.max_rows,
            Data::Disk(reader) => reader.max_batch_rows,
            Data::Ram(_, _) => usize::MAX,
        }
    }

    #[cfg(test)]
    pub fn gather(&mut self, planes: &Planes, ids: &[i64], output: &mut [u8]) -> Result<()> {
        if self.gather_into_output(planes, ids, output)? {
            self.commit_misses();
        }
        Ok(())
    }

    /// Gather rows into `output` without inserting row-cache misses yet.
    /// Records pre-signal staging duration in `flare_engram_gather_nanoseconds_total`;
    /// call [`Self::commit_misses`] after signaling the consumer when this returns `Ok(true)`.
    #[cfg_attr(not(test), allow(dead_code))]
    pub fn gather_into_output(
        &mut self,
        planes: &Planes,
        ids: &[i64],
        output: &mut [u8],
    ) -> Result<bool> {
        self.gather_into_output_with_sequence(planes, ids, output, 0)
    }

    /// Gather rows for execution step `sequence`, prioritizing lower `(sequence, layer)`
    /// requests when multiple TP ranks / layers contend on `GatherPool`.
    #[cfg_attr(not(test), allow(dead_code))]
    pub fn gather_into_output_with_sequence(
        &mut self,
        planes: &Planes,
        ids: &[i64],
        output: &mut [u8],
        sequence: u64,
    ) -> Result<bool> {
        self.gather_into_output_with_sequence_nt(planes, ids, output, sequence, true)
    }

    /// Gather rows for execution step `sequence`, enabling x86_64 non-temporal weight stores
    /// when `allow_nt` is true (destination is read by GPU DMA rather than immediately CPU-copied).
    pub(super) fn gather_into_output_with_sequence_nt(
        &mut self,
        planes: &Planes,
        ids: &[i64],
        output: &mut [u8],
        sequence: u64,
        allow_nt: bool,
    ) -> Result<bool> {
        self.clear_pending_commit();
        if ids.len().checked_mul(planes.row_bytes()) != Some(output.len()) {
            return Err("Engram staging size differs from row count".into());
        }
        validate_row_ids(planes, ids)?;
        let begin = Instant::now();
        let priority = GatherPriority {
            sequence,
            layer: self.priority_layer,
        };
        match &mut self.data {
            Data::Disk(reader) => {
                let result = reader
                    .gather(planes, ids, output, priority, self.preemptible)
                    .map(|()| false);
                let has_disk_rows = !reader.fragments.is_empty();
                let elapsed = duration_ns_u64(begin.elapsed());
                if has_disk_rows {
                    self.stats
                        .record_gather(1, GatherOutcome::Disk, 0, 0, elapsed);
                } else {
                    self.stats
                        .record_gather(1, GatherOutcome::Ram, elapsed, 0, 0);
                }
                result
            }
            Data::Cached(reader) => {
                let mut timing = CachedGatherTiming::default();
                let result = reader.gather_into_output(
                    planes,
                    ids,
                    output,
                    self.gather_threads,
                    priority,
                    self.preemptible,
                    allow_nt,
                    &mut timing,
                );
                timing.record(&self.stats, 1, begin, result.is_ok());
                result
            }
            Data::Ram(weights, scales) => {
                if planes.scales.is_some() != scales.is_some() {
                    return Err("Engram scale plane differs from resident storage".into());
                }
                if let (Some(scale_plane), Some(scale_data)) = (&planes.scales, scales) {
                    gather_resident_pair(
                        weights,
                        planes.weights.row_bytes,
                        scale_data,
                        scale_plane.row_bytes,
                        ids,
                        output,
                        self.gather_threads,
                        priority,
                        self.preemptible,
                    );
                } else {
                    gather_resident_with_priority(
                        weights,
                        planes.weights.row_bytes,
                        ids,
                        output,
                        self.gather_threads,
                        priority,
                        self.preemptible,
                    );
                }
                let elapsed = duration_ns_u64(begin.elapsed());
                self.stats
                    .record_gather(1, GatherOutcome::Ram, elapsed, 0, 0);
                Ok(false)
            }
        }
    }

    /// Gather RAM-resident rows directly into separate `(out_weights, out_scales)` destinations
    /// (zero-double-copy `MAPPED_HOST` fast path).
    pub(super) fn gather_resident_split_with_sequence(
        &mut self,
        planes: &Planes,
        ids: &[i64],
        out_weights: &mut [u8],
        out_scales: Option<&mut [u8]>,
        sequence: u64,
    ) -> Result<bool> {
        self.clear_pending_commit();
        let Data::Ram(weights, scales) = &self.data else {
            return Err("direct split Engram gather requires RAM-resident tables".into());
        };
        let expected_w = ids
            .len()
            .checked_mul(planes.weights.row_bytes)
            .ok_or("Engram host delivery size overflow")?;
        if out_weights.len() != expected_w {
            return Err("Engram staging size differs from row count".into());
        }
        validate_row_ids(planes, ids)?;
        let begin = Instant::now();
        let priority = GatherPriority {
            sequence,
            layer: self.priority_layer,
        };
        match (&planes.scales, scales, out_scales) {
            (Some(scale_plane), Some(scale_data), Some(out_s)) => {
                let expected_s = ids
                    .len()
                    .checked_mul(scale_plane.row_bytes)
                    .ok_or("Engram host delivery size overflow")?;
                if out_s.len() != expected_s {
                    return Err("Engram staging size differs from row count".into());
                }
                gather_resident_pair_slices(
                    weights,
                    planes.weights.row_bytes,
                    scale_data,
                    scale_plane.row_bytes,
                    ids,
                    out_weights,
                    out_s,
                    self.gather_threads,
                    priority,
                    self.preemptible,
                );
            }
            (None, None, None) => {
                gather_resident_with_priority(
                    weights,
                    planes.weights.row_bytes,
                    ids,
                    out_weights,
                    self.gather_threads,
                    priority,
                    self.preemptible,
                );
            }
            _ => {
                return Err("Engram scale plane differs from resident storage".into());
            }
        }
        let elapsed = duration_ns_u64(begin.elapsed());
        self.stats
            .record_gather(1, GatherOutcome::Ram, elapsed, 0, 0);
        Ok(false)
    }

    /// Coalesced multi-lane gather: merge all collected TP ranks' unique disk misses into
    /// one `DiskReader::gather` (`io_uring` submission) and scatter directly into each
    /// rank's `(weights, scales)` output slices.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(super) fn gather_batch_into_lanes(
        &mut self,
        planes: &Planes,
        lane_ids: &[&[i64]],
        lane_outputs: &mut [LaneOutput<'_>],
        sequence: u64,
    ) -> Result<bool> {
        self.gather_batch_into_lanes_nt(planes, lane_ids, lane_outputs, sequence, true)
    }

    pub(super) fn gather_batch_into_lanes_nt(
        &mut self,
        planes: &Planes,
        lane_ids: &[&[i64]],
        lane_outputs: &mut [LaneOutput<'_>],
        sequence: u64,
        allow_nt: bool,
    ) -> Result<bool> {
        self.clear_pending_commit();
        if lane_ids.len() != lane_outputs.len()
            || lane_ids.is_empty()
            || lane_ids.len() > MAX_COALESCED_LANES
        {
            return Err("invalid coalesced Engram batch lane count".into());
        }
        for ids in lane_ids {
            validate_row_ids(planes, ids)?;
        }
        let lanes = lane_ids.len() as u64;
        let begin = Instant::now();
        let priority = GatherPriority {
            sequence,
            layer: self.priority_layer,
        };
        match &mut self.data {
            Data::Cached(reader) => {
                let mut timing = CachedGatherTiming::default();
                let result = reader.gather_batch_into_lanes(
                    planes,
                    lane_ids,
                    lane_outputs,
                    self.gather_threads,
                    priority,
                    self.preemptible,
                    allow_nt,
                    &mut timing,
                );
                timing.record(&self.stats, lanes, begin, result.is_ok());
                result
            }
            Data::Disk(disk) => {
                let weights = planes.weights.row_bytes;
                let scales = planes.scale_row_bytes();
                let has_scales = planes.scales.is_some();
                let mut offsets = [0usize; MAX_COALESCED_LANES + 1];
                let mut total_rows = 0usize;
                for (lane, (ids, out)) in lane_ids.iter().zip(lane_outputs.iter()).enumerate() {
                    let expected_w = ids
                        .len()
                        .checked_mul(weights)
                        .ok_or("Engram host delivery size overflow")?;
                    if out.weights.len() != expected_w {
                        return Err("Engram staging size differs from row count".into());
                    }
                    match (has_scales, out.scales.as_deref()) {
                        (true, Some(out_s)) => {
                            let expected_s = ids
                                .len()
                                .checked_mul(scales)
                                .ok_or("Engram host delivery size overflow")?;
                            if out_s.len() != expected_s {
                                return Err("Engram staging size differs from row count".into());
                            }
                        }
                        (false, None) => {}
                        _ => return Err("Engram scale plane differs from destination".into()),
                    }
                    total_rows = total_rows
                        .checked_add(ids.len())
                        .ok_or("Engram coalesced batch row count overflow")?;
                    offsets[lane + 1] = total_rows;
                }
                if total_rows > disk.max_batch_rows {
                    return Err(
                        "Engram coalesced batch exceeds bounded disk scratch capacity".into(),
                    );
                }
                let lane_offsets = &offsets[..=lane_ids.len()];
                disk.batch_reqs.clear();
                for (lane, (ids, out)) in lane_ids.iter().zip(lane_outputs.iter_mut()).enumerate()
                {
                    let base = lane_offsets[lane];
                    for (row, &id) in ids.iter().enumerate() {
                        if id < 0 {
                            out.weights[row * weights..(row + 1) * weights].fill(0);
                            if let Some(out_s) = out.scales.as_deref_mut() {
                                out_s[row * scales..(row + 1) * scales].fill(0);
                            }
                        } else {
                            disk.batch_reqs.push((id, base + row));
                        }
                    }
                }
                let has_disk_rows = !disk.batch_reqs.is_empty();
                let result = if has_disk_rows {
                    disk.batch_reqs.sort_unstable_by_key(|&(id, _)| id);
                    disk.batch_unique_ids.clear();
                    disk.batch_groups.clear();
                    let mut start = 0;
                    while start < disk.batch_reqs.len() {
                        let id = disk.batch_reqs[start].0;
                        let end = start
                            + disk.batch_reqs[start..]
                                .partition_point(|&(next, _)| next == id);
                        disk.batch_unique_ids.push(id);
                        disk.batch_groups.push((start, end));
                        start = end;
                    }
                    let count = disk.batch_unique_ids.len();
                    let needed = count * (weights + scales);
                    // Take scratch buffers out temporarily so `disk.gather` can borrow `&mut DiskReader`,
                    // then restore them before returning so their preallocated capacity is preserved.
                    let unique_ids = std::mem::take(&mut disk.batch_unique_ids);
                    let mut scratch = std::mem::take(&mut disk.batch_scratch);
                    let gather_res = disk.gather(
                        planes,
                        &unique_ids,
                        &mut scratch[..needed],
                        priority,
                        self.preemptible,
                    );
                    disk.batch_unique_ids = unique_ids;
                    let res = gather_res.map(|()| {
                        for (index, &(g_start, g_end)) in disk.batch_groups.iter().enumerate() {
                            let w = &scratch[index * weights..(index + 1) * weights];
                            let s = &scratch[count * weights + index * scales
                                ..count * weights + (index + 1) * scales];
                            for &(_, flat_row) in &disk.batch_reqs[g_start..g_end] {
                                let (lane, row) = locate_lane_row(lane_offsets, flat_row);
                                lane_outputs[lane].weights[row * weights..(row + 1) * weights]
                                    .copy_from_slice(w);
                                if scales > 0
                                    && let Some(dst_s) = lane_outputs[lane].scales.as_deref_mut()
                                {
                                    dst_s[row * scales..(row + 1) * scales].copy_from_slice(s);
                                }
                            }
                        }
                    });
                    disk.batch_scratch = scratch;
                    res.map(|()| false)
                } else {
                    Ok(false)
                };
                let elapsed = duration_ns_u64(begin.elapsed());
                if has_disk_rows {
                    self.stats
                        .record_gather(lanes, GatherOutcome::Disk, 0, 0, elapsed);
                } else {
                    self.stats
                        .record_gather(lanes, GatherOutcome::Ram, elapsed, 0, 0);
                }
                result
            }
            Data::Ram(weights_data, scales_data) => {
                if planes.scales.is_some() != scales_data.is_some() {
                    return Err("Engram scale plane differs from resident storage".into());
                }
                let weights = planes.weights.row_bytes;
                for (ids, out) in lane_ids.iter().zip(lane_outputs.iter_mut()) {
                    let expected_w = ids
                        .len()
                        .checked_mul(weights)
                        .ok_or("Engram host delivery size overflow")?;
                    if out.weights.len() != expected_w {
                        return Err("Engram staging size differs from row count".into());
                    }
                    match (&planes.scales, scales_data.as_ref(), out.scales.as_deref_mut()) {
                        (Some(scale_plane), Some(scale_data), Some(out_s)) => {
                            let expected_s = ids
                                .len()
                                .checked_mul(scale_plane.row_bytes)
                                .ok_or("Engram host delivery size overflow")?;
                            if out_s.len() != expected_s {
                                return Err("Engram staging size differs from row count".into());
                            }
                            gather_resident_pair_slices(
                                weights_data,
                                weights,
                                scale_data,
                                scale_plane.row_bytes,
                                ids,
                                out.weights,
                                out_s,
                                self.gather_threads,
                                priority,
                                self.preemptible,
                            );
                        }
                        (None, None, None) => {
                            gather_resident_with_priority(
                                weights_data,
                                weights,
                                ids,
                                out.weights,
                                self.gather_threads,
                                priority,
                                self.preemptible,
                            );
                        }
                        _ => {
                            return Err("Engram scale plane differs from resident storage".into());
                        }
                    }
                }
                let elapsed = duration_ns_u64(begin.elapsed());
                self.stats
                    .record_gather(lanes, GatherOutcome::Ram, elapsed, 0, 0);
                Ok(false)
            }
        }
    }

    /// Fetch missing advisory row IDs into the host row cache without staging GPU output.
    pub fn warm(&mut self, planes: &Planes, ids: &[i64]) -> Result<usize> {
        let Data::Cached(reader) = &mut self.data else {
            return Ok(0);
        };
        match reader.warm(planes, ids) {
            Ok(loaded) => Ok(loaded),
            Err(error) => {
                self.stats.prefetch_errors.fetch_add(1, Ordering::Relaxed);
                Err(error)
            }
        }
    }

    pub fn clear_pending_commit(&mut self) {
        if let Data::Cached(reader) = &mut self.data {
            reader.clear_pending_commit();
        }
    }

    /// Insert misses fetched by the preceding successful [`Self::gather_into_output`]
    /// into the host row cache without adding to `flare_engram_gather_nanoseconds_total`.
    pub fn commit_misses(&mut self) {
        if let Data::Cached(reader) = &mut self.data {
            reader.commit_misses();
        }
    }

    #[cfg(test)]
    pub(super) fn truncate_cache_payload_for_test(&mut self) {
        if let Data::Cached(reader) = &mut self.data {
            reader.cache.truncate_payload_for_test();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs::OpenOptions;

    #[test]
    fn resident_scales_preserve_bytes_and_cache_hits_without_reading_the_scale_file() {
        for (weight_row_bytes, scale_row_bytes) in [(256, 8), (80, 10)] {
            check_resident_scale_rows(weight_row_bytes, scale_row_bytes);
        }
    }

    fn check_resident_scale_rows(weight_row_bytes: usize, scale_row_bytes: usize) {
        let root = std::env::temp_dir().join(format!("helios-engram-scales-{}", std::process::id()));
        std::fs::create_dir_all(&root).unwrap();
        let rows = 4097;
        let planes = Planes::two(
            Plane::single(0, 4093, rows * weight_row_bytes, weight_row_bytes),
            Plane::single(1, 4093, rows * scale_row_bytes, scale_row_bytes),
        );
        let row_bytes = weight_row_bytes + scale_row_bytes;
        let data: Vec<Vec<u8>> = planes.iter().map(|plane| {
            (0..plane.segments[0].offset as usize + plane.nbytes).map(|i| (i * 19 + i / 257) as u8).collect()
        }).collect();
        for cache in [0, 65536] {
            let mut files = Vec::new();
            for (i, bytes) in data.iter().enumerate() {
                let path = root.join(i.to_string());
                std::fs::write(&path, bytes).unwrap();
                files.push(Arc::new(open_file(&path).unwrap()));
            }
            let stats = Arc::new(Stats::default());
            let mut reader = Reader::from_files(&files, &planes, false, cache, 8, stats.clone(), 1, true).unwrap();
            assert_eq!(stats.resident_scale_bytes.load(Ordering::Relaxed), planes.scales.as_ref().unwrap().resident_bytes().unwrap() as u64);
            OpenOptions::new().write(true).open(root.join("1")).unwrap().set_len(0).unwrap();
            for ids in [vec![0, 4096, -1, 0], vec![4096, 0, -1, 0], vec![17, -1, 19]] {
                let mut expected = Vec::new();
                for (plane, bytes) in planes.iter().zip(&data) {
                    for &id in &ids {
                        if id < 0 {
                            expected.extend(std::iter::repeat_n(0, plane.row_bytes));
                        } else {
                            let start = plane.segments[0].offset as usize + id as usize * plane.row_bytes;
                            expected.extend_from_slice(&bytes[start..start + plane.row_bytes]);
                        }
                    }
                }
                let mut output = vec![0xa5; expected.len()];
                reader.gather(&planes, &ids, &mut output).unwrap();
                assert_eq!(output, expected);
            }
            assert!(stats.disk_reads.load(Ordering::Relaxed) > 0);
            if cache > 0 {
                assert_eq!(stats.hits.load(Ordering::Relaxed), 2);
                assert_eq!(stats.misses.load(Ordering::Relaxed), 4);
                let reads = stats.disk_reads.load(Ordering::Relaxed);
                reader.gather(&planes, &[17, 19], &mut vec![0; row_bytes * 2]).unwrap();
                assert_eq!(stats.disk_reads.load(Ordering::Relaxed), reads);
            }
            assert!(reader.gather(&planes, &[rows as i64], &mut vec![0; row_bytes]).is_err());
            assert!(reader.gather(&planes, &[-2], &mut vec![0; row_bytes]).is_err());
        }
        std::fs::remove_dir_all(root).unwrap();
    }

    #[cfg(target_os = "linux")]
    fn unsealed_resident_file() -> File {
        let descriptor = unsafe {
            libc::memfd_create(
                c"helios-resident-seal-test".as_ptr(),
                libc::MFD_CLOEXEC | libc::MFD_ALLOW_SEALING,
            )
        };
        assert!(descriptor >= 0);
        let file = unsafe { File::from_raw_fd(descriptor) };
        file.set_len(BLOCK as u64).unwrap();
        file
    }

    #[test]
    #[cfg(target_os = "linux")]
    fn resident_sealing_waits_for_unmapped_pages_held_by_io() {
        use std::io::Read;
        use std::sync::mpsc::{self, RecvTimeoutError};
        use std::time::Duration;

        let file = unsealed_resident_file();
        let mapping = ResidentMapping::new(&file, BLOCK, true, ThpAdvice::Default).unwrap();
        unsafe { std::ptr::write_bytes(mapping.address as *mut u8, 0x39, BLOCK) };
        let mut descriptors = [-1; 2];
        assert_eq!(
            unsafe { libc::pipe2(descriptors.as_mut_ptr(), libc::O_CLOEXEC) },
            0
        );
        let mut reader = unsafe { File::from_raw_fd(descriptors[0]) };
        let writer = unsafe { File::from_raw_fd(descriptors[1]) };
        let vector = libc::iovec {
            iov_base: mapping.address as *mut libc::c_void,
            iov_len: BLOCK,
        };
        assert_eq!(
            unsafe { libc::vmsplice(writer.as_raw_fd(), &vector, 1, 0) },
            BLOCK as isize
        );
        drop(mapping);
        assert_eq!(
            unsafe { libc::fcntl(file.as_raw_fd(), libc::F_ADD_SEALS, RESIDENT_SEALS) },
            -1
        );
        assert_eq!(
            std::io::Error::last_os_error().raw_os_error(),
            Some(libc::EBUSY)
        );

        std::thread::scope(|scope| {
            let (send, receive) = mpsc::channel();
            let file = &file;
            scope.spawn(move || send.send(seal_resident(file)).unwrap());
            // The I/O reference remains live beyond the kernel's initial pin wait.
            assert!(matches!(
                receive.recv_timeout(Duration::from_millis(250)),
                Err(RecvTimeoutError::Timeout)
            ));
            let mut bytes = [0; BLOCK];
            reader.read_exact(&mut bytes).unwrap();
            assert_eq!(bytes, [0x39; BLOCK]);
            receive.recv_timeout(Duration::from_secs(2)).unwrap().unwrap();
        });
        assert_eq!(
            unsafe { libc::fcntl(file.as_raw_fd(), libc::F_GET_SEALS) } & RESIDENT_SEALS,
            RESIDENT_SEALS
        );
        assert!(file.set_len(1).is_err());
        let value = 0u8;
        assert_eq!(
            unsafe { libc::pwrite(file.as_raw_fd(), (&value as *const u8).cast(), 1, 0) },
            -1
        );
        assert_eq!(
            std::io::Error::last_os_error().raw_os_error(),
            Some(libc::EPERM)
        );
    }

    #[test]
    #[cfg(target_os = "linux")]
    fn resident_sealing_rejects_a_retained_writable_mapping() {
        let file = unsealed_resident_file();
        let initial_seals = unsafe { libc::fcntl(file.as_raw_fd(), libc::F_GET_SEALS) };
        let mapping = ResidentMapping::new(&file, BLOCK, true, ThpAdvice::Default).unwrap();
        assert!(seal_resident(&file).is_err());
        assert_eq!(
            unsafe { libc::fcntl(file.as_raw_fd(), libc::F_GET_SEALS) },
            initial_seals
        );
        drop(mapping);
        seal_resident(&file).unwrap();
    }

    #[test]
    #[cfg(unix)]
    fn shared_resident_rows_are_readable_without_first_access_page_faults() {
        let path = std::env::temp_dir().join(format!(
            "helios-engram-populated-{}.bin",
            std::process::id()
        ));
        let rows = 65536;
        let second = rows * 256;
        let bytes: Vec<_> = (0..second + rows * 8)
            .map(|i| (i * 19 + i / 7) as u8)
            .collect();
        std::fs::write(&path, &bytes).unwrap();
        let planes = Planes::two(
            Plane::single(0, 0, second, 256),
            Plane::single(0, second as u64, rows * 8, 8),
        );
        let file = open_file(&path).unwrap();
        let original = (
            Arc::new(Resident::load(&file, &planes.weights).unwrap()),
            Some(Arc::new(
                Resident::load(&file, planes.scales.as_ref().unwrap()).unwrap(),
            )),
        );
        let shared = (
            Arc::new(
                Resident::from_shared(
                    original
                        .0
                        .file
                        .as_ref()
                        .unwrap()
                        .try_clone()
                        .unwrap(),
                    &planes.weights,
                )
                .unwrap(),
            ),
            Some(Arc::new(
                Resident::from_shared(
                    original
                        .1
                        .as_ref()
                        .unwrap()
                        .file
                        .as_ref()
                        .unwrap()
                        .try_clone()
                        .unwrap(),
                    planes.scales.as_ref().unwrap(),
                )
                .unwrap(),
            )),
        );
        std::fs::remove_file(path).unwrap();
        let ids: Vec<_> = (0..128).map(|i| ((i * 509 + 17) % rows) as i64).collect();
        let mut output = vec![0; ids.len() * 264];
        let mut expected = Vec::with_capacity(output.len());
        for plane in planes.iter() {
            for &id in &ids {
                let first = plane.segments[0].offset as usize + id as usize * plane.row_bytes;
                expected.extend_from_slice(&bytes[first..first + plane.row_bytes]);
            }
        }
        for (weights, scales) in [original, shared] {
            let mut reader = Reader::resident(weights, scales, Arc::default());
            // Prime the copy code and output storage without touching the selected table pages.
            reader.gather(&planes, &[0], &mut output[..264]).unwrap();
            output.fill(0xA5);
            let mut before = unsafe { std::mem::zeroed::<libc::rusage>() };
            let mut after = unsafe { std::mem::zeroed::<libc::rusage>() };
            assert_eq!(
                unsafe { libc::getrusage(libc::RUSAGE_THREAD, &mut before) },
                0
            );
            reader.gather(&planes, &ids, &mut output).unwrap();
            assert_eq!(
                unsafe { libc::getrusage(libc::RUSAGE_THREAD, &mut after) },
                0
            );
            assert_eq!(
                after.ru_minflt, before.ru_minflt,
                "row gathering faulted resident pages"
            );
            assert_eq!(after.ru_majflt, before.ru_majflt);
            assert_eq!(output, expected);
        }
    }

    #[test]
    #[cfg(unix)]
    fn shared_resident_plane_outlives_source_and_loader_and_rejects_mutation() {
        let path =
            std::env::temp_dir().join(format!("helios-engram-shared-{}.bin", std::process::id()));
        let bytes: Vec<_> = (0..12345).map(|i| (i * 19 + i / 7) as u8).collect();
        std::fs::write(&path, &bytes).unwrap();
        let plane = Plane::single(0, 97, 8192, 128);
        let original = Resident::load(&open_file(&path).unwrap(), &plane).unwrap();
        let original_file = original.file.as_ref().expect("memfd-backed plane");
        let peer = Resident::from_shared(original_file.try_clone().unwrap(), &plane).unwrap();
        let peer_file = peer.file.as_ref().expect("shared memfd-backed plane");
        use std::os::unix::fs::MetadataExt;
        assert_eq!(
            original_file.metadata().unwrap().ino(),
            peer_file.metadata().unwrap().ino()
        );
        assert!(original_file.set_len(1).is_err());
        let value = 255u8;
        assert_eq!(
            unsafe {
                libc::pwrite(
                    original.descriptor().expect("memfd descriptor"),
                    (&value as *const u8).cast(),
                    1,
                    97,
                )
            },
            -1
        );
        let wrong = Plane::single(0, 97, plane.nbytes + BLOCK, 128);
        assert!(Resident::from_shared(original_file.try_clone().unwrap(), &wrong).is_err());
        std::fs::remove_file(path).unwrap();
        drop(original);
        assert_eq!(peer.bytes(), &bytes[97..97 + 8192]);
    }

    #[test]
    fn resident_load_covers_parallel_chunks_and_rejects_truncated_planes() {
        let path =
            std::env::temp_dir().join(format!("helios-engram-bulk-{}.bin", std::process::id()));
        let rows = LOAD_CHUNK * 5 / 80 + 1;
        let first = 123;
        let second = first + rows * 80 + 37;
        let bytes: Vec<_> = (0..second + rows * 10)
            .map(|i| (i * 13 + i / 257) as u8)
            .collect();
        std::fs::write(&path, &bytes).unwrap();
        let planes = Planes::two(
            Plane::single(0, first as u64, rows * 80, 80),
            Plane::single(0, second as u64, rows * 10, 10),
        );
        let file = open_file(&path).unwrap();
        for plane in planes.iter() {
            let data = Resident::load(&file, plane).unwrap();
            let begin = plane.segments[0].offset as usize;
            assert_eq!(data.bytes(), &bytes[begin..begin + plane.nbytes]);
        }
        OpenOptions::new()
            .write(true)
            .open(&path)
            .unwrap()
            .set_len((first + LOAD_CHUNK + 17) as u64)
            .unwrap();
        assert!(
            Resident::load(&file, &planes.weights)
                .err()
                .unwrap()
                .to_string()
                .contains("requires")
        );
        std::fs::remove_file(&path).unwrap();
    }

    #[test]
    fn warm_rows_avoid_disk_and_failed_misses_never_enter_the_cache() {
        let path =
            std::env::temp_dir().join(format!("helios-engram-cache-{}.bin", std::process::id()));
        let rows = 128;
        let first = 4093;
        let second = first + rows * 80 + 7;
        let bytes: Vec<u8> = (0..second + rows * 10)
            .map(|i| (i * 13 + i / 257) as u8)
            .collect();
        std::fs::write(&path, &bytes).unwrap();
        let planes = Planes::two(
            Plane::single(0, first as u64, rows * 80, 80),
            Plane::single(0, second as u64, rows * 10, 10),
        );
        let stats = Arc::new(Stats::default());
        let mut reader = Reader::open(&path, &planes, false, 65536, 32, stats.clone()).unwrap();
        assert!(stats.cache_bytes.load(Ordering::Relaxed) <= 65536);
        fn check(reader: &mut Reader, planes: &Planes, bytes: &[u8], ids: &[i64]) {
            let mut expected = Vec::new();
            for plane in planes.iter() {
                for &id in ids {
                    if id < 0 {
                        expected.extend(std::iter::repeat_n(0, plane.row_bytes));
                    } else {
                        let start = plane.segments[0].offset as usize + id as usize * plane.row_bytes;
                        expected.extend_from_slice(&bytes[start..start + plane.row_bytes]);
                    }
                }
            }
            let mut output = vec![0xa5; ids.len() * 90];
            reader.gather(planes, ids, &mut output).unwrap();
            assert_eq!(output, expected);
        }
        check(&mut reader, &planes, &bytes, &[2, 9, 2, -1, 17]);
        assert_eq!(stats.misses.load(Ordering::Relaxed), 3);
        assert_eq!(stats.resident_rows.load(Ordering::Relaxed), 3);
        let reads = stats.disk_reads.load(Ordering::Relaxed);
        assert!(reads > 0);
        check(&mut reader, &planes, &bytes, &[17, 9, -1, 2, 17]);
        assert_eq!(stats.hits.load(Ordering::Relaxed), 3);
        assert_eq!(stats.disk_reads.load(Ordering::Relaxed), reads);
        assert!(reader.gather(&planes, &[128], &mut [0; 90]).is_err());
        assert!(reader.gather(&planes, &[-2], &mut [0; 90]).is_err());
        assert!(reader.gather(&planes, &[2; 33], &mut [0; 33 * 90]).is_err());
        OpenOptions::new()
            .write(true)
            .open(&path)
            .unwrap()
            .set_len(0)
            .unwrap();
        check(&mut reader, &planes, &bytes, &[9, 2]);
        assert!(reader.gather(&planes, &[20], &mut [0; 90]).is_err());
        assert_eq!(stats.resident_rows.load(Ordering::Relaxed), 3);
        std::fs::write(&path, &bytes).unwrap();
        check(&mut reader, &planes, &bytes, &[20]);
        assert_eq!(stats.resident_rows.load(Ordering::Relaxed), 4);
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn disk_and_ram_gather_identical_rows_across_unaligned_planes() {
        let path = std::env::temp_dir().join(format!("helios-engram-{}.bin", std::process::id()));
        let rows = 4097;
        let first = 4093;
        let second = first + rows * 256 + 7;
        let bytes: Vec<_> = (0..second + rows * 8)
            .map(|i| (i * 13 + i / 257) as u8)
            .collect();
        std::fs::write(&path, &bytes).unwrap();
        let planes = Planes::two(
            Plane::single(0, first as u64, rows * 256, 256),
            Plane::single(0, second as u64, rows * 8, 8),
        );
        let ids: Vec<_> = (0..8192)
            .map(|i| {
                if i % 19 == 0 {
                    -1
                } else {
                    (i * 101 % rows) as i64
                }
            })
            .collect();
        let mut expected = Vec::new();
        for plane in planes.iter() {
            for id in &ids {
                if *id == -1 {
                    expected.extend(std::iter::repeat_n(0, plane.row_bytes));
                } else {
                    let offset = plane.segments[0].offset as usize + *id as usize * plane.row_bytes;
                    expected.extend_from_slice(&bytes[offset..offset + plane.row_bytes]);
                }
            }
        }
        for (resident, cache_bytes) in [(false, 0), (true, 0), (false, 3 << 20)] {
            let mut reader = Reader::open(
                &path,
                &planes,
                resident,
                cache_bytes,
                ids.len(),
                Arc::default(),
            )
            .unwrap();
            for _ in 0..3 {
                let mut actual = vec![0xA5; expected.len()];
                reader.gather(&planes, &ids, &mut actual).unwrap();
                assert_eq!(actual, expected);
            }
            assert!(
                reader
                    .gather(&planes, &[rows as i64], &mut [0; 264])
                    .is_err()
            );
        }
        let mut reader = Reader::open(&path, &planes, false, 0, ids.len(), Arc::default()).unwrap();
        OpenOptions::new()
            .write(true)
            .open(&path)
            .unwrap()
            .set_len(4096)
            .unwrap();
        assert!(reader.gather(&planes, &[100], &mut [0; 264]).is_err());
        std::fs::remove_file(&path).unwrap();
    }
    #[test]
    fn equal_offsets_in_separate_files_never_coalesce() {
        let root = std::env::temp_dir().join(format!("helios-engram-files-{}", std::process::id()));
        std::fs::create_dir_all(&root).unwrap();
        let planes = Planes::two(
            Plane::single(0, 4093, 80 * 128, 80),
            Plane::single(1, 4093, 10 * 128, 10),
        );
        let mut files = Vec::new();
        for (i, plane) in planes.iter().enumerate() {
            let path = root.join(i.to_string());
            std::fs::write(
                &path,
                vec![i as u8 + 1; plane.segments[0].offset as usize + plane.nbytes],
            )
            .unwrap();
            files.push(Arc::new(open_file(&path).unwrap()));
        }
        for (resident, cache) in [(false, 0), (false, 65536), (true, 0)] {
            let mut reader =
                Reader::from_files(&files, &planes, resident, cache, 16, Arc::default(), 1, false).unwrap();
            for _ in 0..3 {
                let mut output = vec![0xa5; 4 * 90];
                reader
                    .gather(&planes, &[17, 2, -1, 17], &mut output)
                    .unwrap();
                assert_eq!(&output[..80], &[1; 80]);
                assert_eq!(&output[160..240], &[0; 80]);
                assert_eq!(&output[320..340], &[2; 20]);
                assert_eq!(&output[340..350], &[0; 10]);
                assert_eq!(&output[350..360], &[2; 10]);
            }
        }
        drop(files);
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn parallel_resident_gather_matches_sequential_with_padding_rows() {
        let path = std::env::temp_dir().join(format!(
            "helios-engram-parallel-ram-{}.bin",
            std::process::id()
        ));
        let rows = 8192;
        let first = 123;
        let second = first + rows * 256 + 17;
        let bytes: Vec<u8> = (0..second + rows * 8)
            .map(|i| (i * 31 + i / 127) as u8)
            .collect();
        std::fs::write(&path, &bytes).unwrap();
        let planes = Planes::two(
            Plane::single(0, first as u64, rows * 256, 256),
            Plane::single(0, second as u64, rows * 8, 8),
        );
        let ids: Vec<i64> = (0..PARALLEL_GATHER_MIN_ROWS * 3 + 77)
            .map(|i| {
                if i % 23 == 0 {
                    -1
                } else {
                    ((i * 197 + 13) % rows) as i64
                }
            })
            .collect();
        let mut expected = vec![0u8; ids.len() * 264];
        let file = open_file(&path).unwrap();
        let resident = [
            Arc::new(Resident::load(&file, &planes.weights).unwrap()),
            Arc::new(Resident::load(&file, planes.scales.as_ref().unwrap()).unwrap()),
        ];
        gather_resident_slice(
            resident[0].bytes(),
            256,
            &ids,
            &mut expected[..ids.len() * 256],
        );
        gather_resident_slice(
            resident[1].bytes(),
            8,
            &ids,
            &mut expected[ids.len() * 256..],
        );
        let mut reader = Reader::open(&path, &planes, true, 0, ids.len(), Arc::default()).unwrap();
        let mut actual = vec![0xA5u8; expected.len()];
        reader.gather(&planes, &ids, &mut actual).unwrap();
        assert_eq!(actual, expected);
        std::fs::remove_file(&path).unwrap();
    }

    #[test]
    fn parallel_cached_hit_gather_matches_disk_across_padding_and_duplicates() {
        let path = std::env::temp_dir().join(format!(
            "helios-engram-parallel-cache-{}.bin",
            std::process::id()
        ));
        let rows = 4096;
        let first = 4093;
        let second = first + rows * 256 + 11;
        let bytes: Vec<u8> = (0..second + rows * 8)
            .map(|i| (i * 17 + i / 131) as u8)
            .collect();
        std::fs::write(&path, &bytes).unwrap();
        let planes = Planes::two(
            Plane::single(0, first as u64, rows * 256, 256),
            Plane::single(0, second as u64, rows * 8, 8),
        );
        // Exceed PARALLEL_GATHER_MIN_ROWS unique cached hits with duplicates and -1 padding.
        let ids: Vec<i64> = (0..PARALLEL_GATHER_MIN_ROWS * 2 + 113)
            .map(|i| {
                if i % 29 == 0 {
                    -1
                } else {
                    ((i * 37) % 3072) as i64
                }
            })
            .collect();
        let mut expected = Vec::with_capacity(ids.len() * 264);
        for plane in planes.iter() {
            for &id in &ids {
                if id < 0 {
                    expected.extend(std::iter::repeat_n(0, plane.row_bytes));
                } else {
                    let start = plane.segments[0].offset as usize + id as usize * plane.row_bytes;
                    expected.extend_from_slice(&bytes[start..start + plane.row_bytes]);
                }
            }
        }
        let stats = Arc::new(Stats::default());
        let mut reader =
            Reader::open(&path, &planes, false, 64 << 20, ids.len(), stats.clone()).unwrap();
        // Warm cache on first pass so the follow-up gather exercises parallel copy_cached_hits.
        let mut warm = vec![0u8; expected.len()];
        reader.gather(&planes, &ids, &mut warm).unwrap();
        assert_eq!(warm, expected);
        let hits_before = stats.hits.load(Ordering::Relaxed);
        let mut actual = vec![0x5Au8; expected.len()];
        reader.gather(&planes, &ids, &mut actual).unwrap();
        assert_eq!(actual, expected);
        assert!(
            stats.hits.load(Ordering::Relaxed) - hits_before >= PARALLEL_GATHER_MIN_ROWS as u64
        );
        std::fs::remove_file(&path).unwrap();
    }

    #[test]
    #[cfg(unix)]
    fn parallel_unix_disk_workers_preserve_rows_and_propagate_truncation() {
        let path = std::env::temp_dir().join(format!(
            "helios-engram-unix-workers-{}.bin",
            std::process::id()
        ));
        // Space rows more than CHUNK (64 KiB) apart so reads cannot coalesce below DEPTH (128).
        let rows = 48000;
        let first = 4093;
        let second = first + rows * 256 + 7;
        let bytes: Vec<u8> = (0..second + rows * 8)
            .map(|i| (i * 19 + i / 257) as u8)
            .collect();
        std::fs::write(&path, &bytes).unwrap();
        let planes = Planes::two(
            Plane::single(0, first as u64, rows * 256, 256),
            Plane::single(0, second as u64, rows * 8, 8),
        );
        // Stride 300 rows = 76.8 KiB (> 64 KiB CHUNK), producing 150+ distinct disk reads (> DEPTH).
        let ids: Vec<i64> = (0..160)
            .flat_map(|i| {
                let row = (i * 300) as i64;
                if i % 13 == 0 {
                    vec![-1, row, row]
                } else {
                    vec![row]
                }
            })
            .collect();
        let mut expected = Vec::with_capacity(ids.len() * 264);
        for plane in planes.iter() {
            for &id in &ids {
                if id < 0 {
                    expected.extend(std::iter::repeat_n(0, plane.row_bytes));
                } else {
                    let start = plane.segments[0].offset as usize + id as usize * plane.row_bytes;
                    expected.extend_from_slice(&bytes[start..start + plane.row_bytes]);
                }
            }
        }
        let files = [Arc::new(open_file(&path).unwrap())];
        for workers in [1, 2, 4, 8] {
            let stats = Arc::new(Stats::default());
            let mut reader = Reader::from_files(
                &files,
                &planes,
                false,
                0,
                ids.len(),
                stats.clone(),
                workers,
                false,
            )
            .unwrap();
            let mut actual = vec![0xA5u8; expected.len()];
            reader.gather(&planes, &ids, &mut actual).unwrap();
            assert_eq!(actual, expected, "worker count {workers} corrupted rows");
            assert!(stats.disk_reads.load(Ordering::Relaxed) > DEPTH as u64);
        }
        assert!(Reader::from_files(&files, &planes, false, 0, ids.len(), Arc::default(), 3, false).is_err());
        let mut reader =
            Reader::from_files(&files, &planes, false, 0, ids.len(), Arc::default(), 4, false)
                .unwrap();
        OpenOptions::new()
            .write(true)
            .open(&path)
            .unwrap()
            .set_len(4096)
            .unwrap();
        assert!(reader.gather(&planes, &ids, &mut vec![0u8; expected.len()]).is_err());
        // A gather after the truncation error must return correct rows, exercising
        // slot reuse after the error drain.
        std::fs::write(&path, &bytes).unwrap();
        let mut recovered = vec![0xA5u8; expected.len()];
        reader.gather(&planes, &ids, &mut recovered).unwrap();
        assert_eq!(recovered, expected);
        reader.gather(&planes, &[], &mut []).unwrap();
        std::fs::remove_file(&path).unwrap();
    }

    #[test]
    #[cfg(unix)]
    fn unix_lane_fixed_files_and_mid_window_panic_drain_and_poison() {
        let root = std::env::temp_dir().join(format!(
            "helios-engram-unix-drain-{}",
            std::process::id()
        ));
        std::fs::create_dir_all(&root).unwrap();
        let paths: Vec<_> = (0..2).map(|i| root.join(format!("{i}.bin"))).collect();
        let data: Vec<Vec<u8>> = (0..2)
            .map(|file| {
                (0..64 * BLOCK)
                    .map(|i| ((i * 17 + file * 53) % 251) as u8)
                    .collect()
            })
            .collect();
        for (path, bytes) in paths.iter().zip(&data) {
            std::fs::write(path, bytes).unwrap();
        }
        let files: Vec<_> = paths
            .iter()
            .map(|p| Arc::new(open_file(p).unwrap()))
            .collect();
        let stats = Arc::new(Stats::default());
        let mut lane = UnixLane::new(8, &files).unwrap();
        let reads: Vec<Read> = (0..64)
            .map(|i| Read {
                file: i % 2,
                offset: (i * BLOCK) as u64,
                nbytes: BLOCK,
                required: BLOCK,
                fragments: i..i + 1,
            })
            .collect();
        let fragments: Vec<Fragment> = (0..64)
            .map(|i| Fragment {
                file: i % 2,
                source: (i * BLOCK) as u64,
                destination: i * BLOCK,
                nbytes: BLOCK,
            })
            .collect();

        // First verify multi-file registered `types::Fixed` indices across > depth reads.
        let mut ok_out = vec![0u8; 64 * BLOCK];
        let output = UnixOutput {
            address: ok_out.as_mut_ptr() as usize,
            len: ok_out.len(),
        };
        lane.gather(&reads, &fragments, output, &stats).unwrap();
        for i in 0..64 {
            assert_eq!(
                &ok_out[i * BLOCK..(i + 1) * BLOCK],
                &data[i % 2][i * BLOCK..(i + 1) * BLOCK]
            );
        }
        assert_eq!(lane.in_flight, 0);
        assert_eq!(lane.free_slots.len(), 8);
        assert!(lane.broken.is_none());

        // Trigger a panic inside `output.copy` on the first completion while the
        // remaining 7 slots of the depth-8 window are still in flight in the kernel.
        let bad_output = UnixOutput {
            address: ok_out.as_mut_ptr() as usize,
            len: 0,
        };
        assert!(lane.gather(&reads, &fragments, bad_output, &stats).is_err());
        assert!(lane.broken.is_some());
        assert_eq!(lane.in_flight, 0);
        // A poisoned lane must refuse subsequent gathers instead of reusing slots.
        assert!(lane.gather(&reads, &fragments, output, &stats).is_err());

        // An unconsumed SQE left behind after a hard submit failure must not block
        // `drain_held` waiting for a completion the kernel never received.
        let entry = opcode::Nop::new().build().user_data(0);
        unsafe { lane.ring.submission().push(&entry) }.unwrap();
        lane.in_flight += 1;
        lane.drain_held();
        assert_eq!(lane.in_flight, 1);
        assert!(lane.gather(&reads, &fragments, output, &stats).is_err());
        std::fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn advisory_warm_populates_row_cache_and_swallows_disk_errors_without_poisoning() {
        let path = std::env::temp_dir().join(format!(
            "helios-engram-warm-{}.bin",
            std::process::id()
        ));
        let rows = 128;
        let first = 4093;
        let second = first + rows * 80 + 7;
        let bytes: Vec<u8> = (0..second + rows * 10)
            .map(|i| (i * 23 + i / 97) as u8)
            .collect();
        std::fs::write(&path, &bytes).unwrap();
        let planes = Planes::two(
            Plane::single(0, first as u64, rows * 80, 80),
            Plane::single(0, second as u64, rows * 10, 10),
        );
        let stats = Arc::new(Stats::default());
        let mut reader = Reader::open(&path, &planes, false, 65536, 32, stats.clone()).unwrap();
        // Warm deduplicates, ignores out-of-range/negative sentinels, and loads misses into cache.
        let loaded = reader.warm(&planes, &[-1, 5, 19, 5, 999, 42]).unwrap();
        assert_eq!(loaded, 3);
        assert_eq!(stats.prefetch_rows_loaded.load(Ordering::Relaxed), 3);
        let reads_after_warm = stats.disk_reads.load(Ordering::Relaxed);
        assert!(reads_after_warm > 0);
        // Subsequent real gather hits 100% in RowCache with zero additional disk reads.
        let ids = [42, -1, 5, 19, 5];
        let mut expected = Vec::new();
        for plane in planes.iter() {
            for &id in &ids {
                if id < 0 {
                    expected.extend(std::iter::repeat_n(0, plane.row_bytes));
                } else {
                    let start = plane.segments[0].offset as usize + id as usize * plane.row_bytes;
                    expected.extend_from_slice(&bytes[start..start + plane.row_bytes]);
                }
            }
        }
        let mut actual = vec![0x5Au8; expected.len()];
        reader.gather(&planes, &ids, &mut actual).unwrap();
        assert_eq!(actual, expected);
        assert_eq!(stats.disk_reads.load(Ordering::Relaxed), reads_after_warm);
        assert_eq!(stats.hits.load(Ordering::Relaxed), 3);
        // A truncated file fails warm and bumps prefetch_errors without dropping warmed rows.
        OpenOptions::new()
            .write(true)
            .open(&path)
            .unwrap()
            .set_len(0)
            .unwrap();
        assert!(reader.warm(&planes, &[77]).is_err());
        assert_eq!(stats.prefetch_errors.load(Ordering::Relaxed), 1);
        let mut still_warm = vec![0u8; expected.len()];
        reader.gather(&planes, &ids, &mut still_warm).unwrap();
        assert_eq!(still_warm, expected);
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn advisory_warm_chunks_ids_exceeding_workspace_max_rows() {
        let path = std::env::temp_dir().join(format!(
            "helios-engram-warm-chunked-{}.bin",
            std::process::id()
        ));
        let rows = 64;
        let first = 4096;
        let second = first + rows * 80;
        let bytes: Vec<u8> = (0..second + rows * 10)
            .map(|i| (i * 29 + i / 61) as u8)
            .collect();
        std::fs::write(&path, &bytes).unwrap();
        let planes = Planes::two(
            Plane::single(0, first as u64, rows * 80, 80),
            Plane::single(0, second as u64, rows * 10, 10),
        );
        let stats = Arc::new(Stats::default());
        // Workspace max_rows = 8, but warm receives 24 unique IDs (3 workspace chunks).
        let mut reader = Reader::open(&path, &planes, false, 128 << 10, 8, stats.clone()).unwrap();
        let ids: Vec<i64> = (0..24).collect();
        let loaded = reader.warm(&planes, &ids).unwrap();
        assert_eq!(loaded, 24);
        assert_eq!(stats.prefetch_rows_loaded.load(Ordering::Relaxed), 24);
        let reads_after_warm = stats.disk_reads.load(Ordering::Relaxed);
        for chunk in ids.chunks(8) {
            let mut output = vec![0u8; chunk.len() * 90];
            reader.gather(&planes, chunk, &mut output).unwrap();
        }
        // Every chunk after the first 8 rows must hit the cache with zero extra disk reads.
        assert_eq!(stats.disk_reads.load(Ordering::Relaxed), reads_after_warm);
        assert_eq!(stats.hits.load(Ordering::Relaxed), 24);
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn lane_fanout_scales_workers_from_per_lane_depth() {
        assert_eq!(lane_fanout(0, 1), None);
        assert_eq!(lane_fanout(256, 1), None);
        assert_eq!(lane_fanout(64, 2), None);
        assert_eq!(lane_fanout(65, 2), Some((2, 33)));
        assert_eq!(lane_fanout(32, 4), None);
        assert_eq!(lane_fanout(33, 4), Some((2, 17)));
        assert_eq!(lane_fanout(65, 4), Some((3, 22)));
        assert_eq!(lane_fanout(128, 4), Some((4, 32)));
        assert_eq!(lane_fanout(16, 8), None);
        assert_eq!(lane_fanout(17, 8), Some((2, 9)));
        assert_eq!(lane_fanout(80, 8), Some((5, 16)));
        assert_eq!(lane_fanout(256, 8), Some((8, 32)));
    }

    #[test]
    #[cfg(unix)]
    fn unix_disk_reader_fans_out_when_reads_exceed_single_lane_depth_below_total_depth() {
        let path = std::env::temp_dir().join(format!(
            "helios-engram-qd-fanout-{}.bin",
            std::process::id()
        ));
        let rows = 28000;
        let first = 4096;
        let second = first + rows * 256;
        let bytes: Vec<u8> = (0..second + rows * 8)
            .map(|i| (i * 17 + i / 251) as u8)
            .collect();
        std::fs::write(&path, &bytes).unwrap();
        let planes = Planes::two(
            Plane::single(0, first as u64, rows * 256, 256),
            Plane::single(0, second as u64, rows * 8, 8),
        );
        // Stride 300 rows = 76.8 KiB (> 64 KiB CHUNK). With resident scales, 80 IDs
        // produce 80 reads: above lane_depth = 32 (workers = 4) and 16 (workers = 8),
        // yet <= DEPTH (128).
        let ids: Vec<i64> = (0..80).map(|i| (i * 300) as i64).collect();
        let mut expected = Vec::with_capacity(ids.len() * 264);
        for plane in planes.iter() {
            for &id in &ids {
                let start = plane.segments[0].offset as usize + id as usize * plane.row_bytes;
                expected.extend_from_slice(&bytes[start..start + plane.row_bytes]);
            }
        }
        let files = [Arc::new(open_file(&path).unwrap())];
        for workers in [2, 4, 8] {
            let stats = Arc::new(Stats::default());
            let mut reader = Reader::from_files(
                &files,
                &planes,
                false,
                0,
                ids.len(),
                stats.clone(),
                workers,
                true,
            )
            .unwrap();
            let mut actual = vec![0xA5u8; expected.len()];
            reader.gather(&planes, &ids, &mut actual).unwrap();
            assert_eq!(actual, expected, "worker count {workers} corrupted rows");
            assert_eq!(stats.disk_reads.load(Ordering::Relaxed), 80);
            // Helper lanes must have executed reads (their slot_read table was populated).
            if let Data::Disk(disk) = &reader.data {
                let used_lanes = disk
                    .lanes
                    .iter()
                    .filter(|lane| lane.slot_read.iter().any(|&idx| idx > 0))
                    .count();
                let lane_depth = DEPTH / workers;
                let expected_lanes = 80usize.div_ceil(lane_depth).min(workers);
                assert_eq!(
                    used_lanes, expected_lanes,
                    "workers={workers} should fan out across {expected_lanes} lanes for 80 reads"
                );
            }
        }
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    #[cfg(target_os = "linux")]
    fn retained_resident_mapping_is_read_only_and_future_seal_rejects_writable_mapping() {
        let file = unsealed_resident_file();
        let plane = Plane::single(0, 0, BLOCK, 64);
        let resident = Resident::load(&file, &plane).unwrap();
        let fd = resident.file.as_ref().unwrap().as_raw_fd();
        let seals = unsafe { libc::fcntl(fd, libc::F_GET_SEALS) };
        assert_eq!(seals & RESIDENT_FUTURE_SEALS, RESIDENT_FUTURE_SEALS);

        let writable = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                BLOCK,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_SHARED,
                fd,
                0,
            )
        };
        assert_eq!(writable, libc::MAP_FAILED);
        assert!(matches!(
            std::io::Error::last_os_error().raw_os_error(),
            Some(libc::EACCES | libc::EPERM)
        ));

        let maps = std::fs::read_to_string("/proc/self/maps").unwrap();
        let prefix = format!("{:x}-", resident.storage.address);
        let line = maps.lines().find(|line| line.starts_with(&prefix)).unwrap();
        let permissions = line.split_whitespace().nth(1).unwrap();
        assert!(permissions.starts_with("r--"), "{permissions}");
    }

    #[test]
    #[cfg(target_os = "linux")]
    fn sealed_resident_readonly_mapping_drops_write_capability_via_proc_reopen() {
        let file = unsealed_resident_file();
        {
            let writable = ResidentMapping::new(&file, BLOCK, true, ThpAdvice::Default).unwrap();
            unsafe { std::ptr::write_bytes(writable.address as *mut u8, 0x5C, BLOCK) };
        }
        seal_resident(&file).unwrap();

        let ro = ResidentMapping::open_readonly_view(&file).unwrap();
        let flags = unsafe { libc::fcntl(ro.as_raw_fd(), libc::F_GETFL) };
        assert_eq!(flags & libc::O_ACCMODE, libc::O_RDONLY);

        let mapping = ResidentMapping::new(&file, BLOCK, false, ThpAdvice::Default).unwrap();
        let slice = unsafe { std::slice::from_raw_parts(mapping.address as *const u8, BLOCK) };
        assert_eq!(slice, &[0x5C; BLOCK]);
        // Without VM_MAYWRITE, upgrading the mapping to PROT_WRITE fails with EACCES.
        let rc = unsafe {
            libc::mprotect(
                mapping.address as *mut libc::c_void,
                BLOCK,
                libc::PROT_READ | libc::PROT_WRITE,
            )
        };
        assert_eq!(rc, -1);
        assert_eq!(
            std::io::Error::last_os_error().raw_os_error(),
            Some(libc::EACCES)
        );
    }

    #[test]
    fn single_plane_bf16_gathers_across_disk_cache_ram_and_warm() {
        let path =
            std::env::temp_dir().join(format!("helios-engram-single-{}.bin", std::process::id()));
        let rows = 32;
        let row_bytes = 17920; // 8960 BF16 elements
        let offset = 4093usize;
        let bytes: Vec<u8> = (0..offset + rows * row_bytes)
            .map(|i| ((i * 29 + i / 251) & 0xFF) as u8)
            .collect();
        std::fs::write(&path, &bytes).unwrap();
        let planes = Planes::single(Plane::single(0, offset as u64, rows * row_bytes, row_bytes));
        let ids = [0i64, 31, -1, 7, 31, 0];
        let mut expected = Vec::with_capacity(ids.len() * row_bytes);
        for &id in &ids {
            if id < 0 {
                expected.extend(std::iter::repeat_n(0u8, row_bytes));
            } else {
                let start = offset + id as usize * row_bytes;
                expected.extend_from_slice(&bytes[start..start + row_bytes]);
            }
        }

        let files = [Arc::new(open_file(&path).unwrap())];
        for resident_scales in [false, true] {
            let stats = Arc::new(Stats::default());
            let mut reader =
                Reader::from_files(&files, &planes, false, 0, 8, stats.clone(), 2, resident_scales)
                    .unwrap();
            assert_eq!(stats.resident_scale_bytes.load(Ordering::Relaxed), 0);
            let mut actual = vec![0xA5u8; expected.len()];
            reader.gather(&planes, &ids, &mut actual).unwrap();
            assert_eq!(actual, expected);
            assert!(reader.gather(&planes, &[rows as i64], &mut vec![0; row_bytes]).is_err());
            assert!(reader.gather(&planes, &[-2], &mut vec![0; row_bytes]).is_err());
        }

        let stats = Arc::new(Stats::default());
        let mut cached =
            Reader::from_files(&files, &planes, false, 2 << 20, 8, stats.clone(), 1, false)
                .unwrap();
        assert_eq!(cached.warm(&planes, &[-1, 7, 31, 999]).unwrap(), 2);
        let mut actual = vec![0xA5u8; expected.len()];
        cached.gather(&planes, &ids, &mut actual).unwrap();
        assert_eq!(actual, expected);
        assert_eq!(stats.hits.load(Ordering::Relaxed), 2);
        assert_eq!(stats.misses.load(Ordering::Relaxed), 1);
        let misses_before = stats.misses.load(Ordering::Relaxed);
        cached.gather(&planes, &ids, &mut actual).unwrap();
        assert_eq!(actual, expected);
        assert_eq!(stats.misses.load(Ordering::Relaxed), misses_before);

        let mut ram =
            Reader::from_files(&files, &planes, true, 0, 8, Arc::default(), 1, false).unwrap();
        let mut actual = vec![0xA5u8; expected.len()];
        ram.gather(&planes, &ids, &mut actual).unwrap();
        assert_eq!(actual, expected);

        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn multi_segment_planes_gather_identically_across_disk_cache_ram_and_resident_scales() {
        let root = std::env::temp_dir().join(format!(
            "helios-engram-multiseg-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        // Four separate files with non-4 KiB offsets and unequal row counts, matching
        // TP1 reading four LCM canonical shard companions (weights + scales).
        let row_counts = [17usize, 31, 64, 29];
        let offsets = [112u64, 4093, 128, 8189];
        let total_rows: usize = row_counts.iter().sum();
        let mut files = Vec::new();
        let mut weight_segments = Vec::new();
        let mut scale_segments = Vec::new();
        let mut all_weights = Vec::with_capacity(total_rows * 256);
        let mut all_scales = Vec::with_capacity(total_rows * 8);
        for (i, (&rows, &off)) in row_counts.iter().zip(&offsets).enumerate() {
            let w_data: Vec<u8> = (0..rows * 256)
                .map(|j| ((i * 53 + j * 13 + j / 19) & 0xFF) as u8)
                .collect();
            let s_data: Vec<u8> = (0..rows * 8)
                .map(|j| ((i * 97 + j * 7 + 3) & 0xFF) as u8)
                .collect();
            all_weights.extend_from_slice(&w_data);
            all_scales.extend_from_slice(&s_data);

            let mut w_file = vec![0xAAu8; off as usize];
            w_file.extend_from_slice(&w_data);
            let w_path = root.join(format!("w-{i}.bin"));
            std::fs::write(&w_path, &w_file).unwrap();
            let w_idx = files.len();
            files.push(Arc::new(open_file(&w_path).unwrap()));
            weight_segments.push(PlaneSegment {
                file: w_idx,
                offset: off,
                nbytes: w_data.len(),
            });

            let mut s_file = vec![0x55u8; off as usize];
            s_file.extend_from_slice(&s_data);
            let s_path = root.join(format!("s-{i}.bin"));
            std::fs::write(&s_path, &s_file).unwrap();
            let s_idx = files.len();
            files.push(Arc::new(open_file(&s_path).unwrap()));
            scale_segments.push(PlaneSegment {
                file: s_idx,
                offset: off,
                nbytes: s_data.len(),
            });
        }

        let planes = Planes::two(
            Plane::from_segments(weight_segments, 256).unwrap(),
            Plane::from_segments(scale_segments, 8).unwrap(),
        );
        // Probe every segment boundary (0, 16, 17, 47, 48, 111, 112, 140) plus -1 sentinels.
        let ids: Vec<i64> = vec![
            0, 16, 17, 18, -1, 47, 48, 49, 111, 112, 140, 17, -1, 0, 140, 80,
        ];
        let mut expected = Vec::with_capacity(ids.len() * (256 + 8));
        for &id in &ids {
            if id < 0 {
                expected.extend(std::iter::repeat_n(0u8, 256));
            } else {
                let s = id as usize * 256;
                expected.extend_from_slice(&all_weights[s..s + 256]);
            }
        }
        for &id in &ids {
            if id < 0 {
                expected.extend(std::iter::repeat_n(0u8, 8));
            } else {
                let s = id as usize * 8;
                expected.extend_from_slice(&all_scales[s..s + 8]);
            }
        }

        for (resident, cache_bytes, resident_scales, workers) in [
            (false, 0, false, 1),
            (false, 0, true, 2),
            (false, 256 << 10, true, 2),
            (false, 256 << 10, false, 1),
            (true, 0, false, 1),
        ] {
            let mut reader = Reader::from_files(
                &files,
                &planes,
                resident,
                cache_bytes,
                ids.len(),
                Arc::default(),
                workers,
                resident_scales,
            )
            .unwrap();
            for _ in 0..2 {
                let mut actual = vec![0xA5u8; expected.len()];
                reader.gather(&planes, &ids, &mut actual).unwrap();
                assert_eq!(
                    actual, expected,
                    "mismatch for resident={resident} cache={cache_bytes} resident_scales={resident_scales}"
                );
            }
            assert!(
                reader
                    .gather(&planes, &[total_rows as i64], &mut [0; 264])
                    .is_err()
            );
        }
        // Plane::locate_row returns None on out-of-range and overflowing row IDs for both
        // single-segment and multi-segment planes instead of panicking or advancing past end.
        assert_eq!(planes.weights.locate_row(total_rows as u64), None);
        assert_eq!(planes.weights.locate_row(u64::MAX), None);
        let single_plane = Plane::single(0, 4096, 8 * 256, 256);
        assert_eq!(single_plane.locate_row(0), Some((0, 4096)));
        assert_eq!(single_plane.locate_row(7), Some((0, 4096 + 7 * 256)));
        assert_eq!(single_plane.locate_row(8), None);
        assert_eq!(single_plane.locate_row(u64::MAX), None);
        std::fs::remove_dir_all(&root).unwrap();
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn pinned_caller_disk_gather_and_cached_hits_unpin_scoped_helpers() {
        // Run from a freshly spawned thread pinned to a single CPU so we exercise both
        // `DiskReader::gather` (`workers = 2` scoped `flare-table-io-*` helpers) and
        // `copy_cached_hits` (`hits.len() >= 2048` scoped fan-out helpers) with
        // `crate::os::unpin_current_thread()` on worker entry.
        let rows = 2304usize;
        let row_bytes = 2048usize;
        let data: Vec<u8> = (0..rows * row_bytes)
            .map(|i| ((i * 31 + 7) & 0xff) as u8)
            .collect();
        let path = std::env::temp_dir().join(format!(
            "helios-engram-pinned-helpers-{}-{:?}.bin",
            std::process::id(),
            std::thread::current().id()
        ));
        std::fs::write(&path, &data).unwrap();
        let file = Arc::new(open_file(&path).unwrap());
        let planes = Planes::single(Plane::single(0, 0, rows * row_bytes, row_bytes));
        // 2304 unique rows * 2048 B = 4.5 MiB = 72 64 KiB chunks (> lane_depth 64),
        // exercising both `DiskReader::gather` (`flare-table-io-1` fan-out) and
        // `copy_cached_hits` (`hit_groups.len() == 2304 >= PARALLEL_GATHER_MIN_ROWS`).
        let ids: Vec<i64> = (0..rows).map(|i| i as i64).collect();
        let mut expected = vec![0u8; ids.len() * row_bytes];
        for (slot, &id) in ids.iter().enumerate() {
            let r = id as usize;
            expected[slot * row_bytes..(slot + 1) * row_bytes]
                .copy_from_slice(&data[r * row_bytes..(r + 1) * row_bytes]);
        }

        let handle = std::thread::spawn(move || {
            crate::os::pin_current_thread(0);
            let mut reader = Reader::from_files(
                std::slice::from_ref(&file),
                &planes,
                false,
                8 << 20,
                ids.len(),
                Arc::default(),
                2,
                false,
            )
            .unwrap();
            // First gather spans 72 64 KiB reads (`lane_fanout(72, 2) == Some((2, 36))`) -> spawns `flare-table-io-1`.
            let mut out1 = vec![0xAAu8; expected.len()];
            reader.gather(&planes, &ids, &mut out1).unwrap();
            assert_eq!(out1, expected);
            // Second gather hits the row cache for all 2304 unique rows (`>= 2048` -> `copy_cached_hits` fan-out).
            let mut out2 = vec![0xBBu8; expected.len()];
            reader.gather(&planes, &ids, &mut out2).unwrap();
            assert_eq!(out2, expected);
            crate::os::unpin_current_thread();
        });
        handle.join().unwrap();
        let _ = std::fs::remove_file(&path);
    }

    #[cfg(unix)]
    struct TempFileGuard(std::path::PathBuf);

    #[cfg(unix)]
    impl TempFileGuard {
        fn new(prefix: &str, bytes: &[u8]) -> Self {
            static NEXT_ID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            let id = NEXT_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "{prefix}-{}-{id}.bin",
                std::process::id(),
            ));
            std::fs::write(&path, bytes).unwrap();
            Self(path)
        }
    }

    #[cfg(unix)]
    impl Drop for TempFileGuard {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }

    #[cfg(unix)]
    #[test]
    fn private_anonymous_resident_plane_matches_memfd_bytes_without_descriptor() {
        let bytes: Vec<u8> = (0..16_384)
            .map(|i| ((i * 29 + i / 13) & 0xff) as u8)
            .collect();
        let guard = TempFileGuard::new("helios-engram-private-anon", &bytes);
        let file = Arc::new(open_file(&guard.0).unwrap());
        let plane = Plane::single(0, 113, 8192, 128);
        let shared = Resident::load(&file, &plane).unwrap();
        assert!(shared.descriptor().is_some());
        let private = Resident::load_plane_cancel(
            std::slice::from_ref(&file),
            &plane,
            ThpAdvice::Default,
            2,
            None,
            None,
            None,
            None,
        )
        .unwrap();
        assert!(
            private.descriptor().is_none(),
            "local non-IPC resident table must use process-private anonymous mapping"
        );
        assert_eq!(private.bytes(), shared.bytes());
        assert_eq!(private.bytes(), &bytes[113..113 + 8192]);
        #[cfg(target_os = "linux")]
        {
            let maps = std::fs::read_to_string("/proc/self/maps").unwrap();
            let prefix = format!("{:x}-", private.storage.address);
            let line = maps.lines().find(|line| line.starts_with(&prefix)).unwrap();
            let permissions = line.split_whitespace().nth(1).unwrap();
            assert_eq!(permissions, "r--p", "{line}");
        }
    }

    #[cfg(unix)]
    #[test]
    fn private_anonymous_resident_plane_supports_multi_segment_and_thp_advice() {
        let bytes_a: Vec<u8> = (0..12_288)
            .map(|i| ((i * 31 + 7) & 0xff) as u8)
            .collect();
        let bytes_b: Vec<u8> = (0..12_288)
            .map(|i| ((i * 17 + 193) & 0xff) as u8)
            .collect();
        let guard_a = TempFileGuard::new("helios-engram-private-seg-a", &bytes_a);
        let guard_b = TempFileGuard::new("helios-engram-private-seg-b", &bytes_b);
        let files = vec![
            Arc::new(open_file(&guard_a.0).unwrap()),
            Arc::new(open_file(&guard_b.0).unwrap()),
        ];
        let plane = Plane::from_segments(
            vec![
                PlaneSegment {
                    file: 0,
                    offset: 64,
                    nbytes: 4096,
                },
                PlaneSegment {
                    file: 1,
                    offset: 128,
                    nbytes: 4096,
                },
            ],
            128,
        )
        .unwrap();
        let mut expected = Vec::with_capacity(8192);
        expected.extend_from_slice(&bytes_a[64..64 + 4096]);
        expected.extend_from_slice(&bytes_b[128..128 + 4096]);

        for advice in [ThpAdvice::Default, ThpAdvice::Huge, ThpAdvice::NoHuge] {
            let private = Resident::load_plane_cancel(
                &files,
                &plane,
                advice,
                2,
                None,
                None,
                None,
                None,
            )
            .unwrap();
            assert!(private.descriptor().is_none());
            assert_eq!(private.bytes(), expected.as_slice());

            #[cfg(target_os = "linux")]
            {
                let smaps =
                    std::fs::read_to_string("/proc/self/smaps").expect("read /proc/self/smaps");
                let addr = private.storage.address;
                let end = addr + private.storage.nbytes;
                let mut in_vma = false;
                let mut vm_flags = None;
                for line in smaps.lines() {
                    if let Some((start_hex, end_hex)) =
                        line.split_whitespace().next().and_then(|r| r.split_once('-'))
                        && let (Ok(vma_start), Ok(vma_end)) = (
                            usize::from_str_radix(start_hex, 16),
                            usize::from_str_radix(end_hex, 16),
                        )
                    {
                        in_vma = vma_start <= addr && end <= vma_end;
                        continue;
                    }
                    if in_vma && let Some(flags_line) = line.strip_prefix("VmFlags:") {
                        vm_flags = Some(flags_line);
                        break;
                    }
                }
                let vm_flags = vm_flags.unwrap_or_else(|| {
                    panic!(
                        "missing VmFlags entry in /proc/self/smaps for [{addr:#x}, {end:#x})"
                    )
                });
                let flags: Vec<&str> = vm_flags.split_whitespace().collect();
                match advice {
                    ThpAdvice::Default => {
                        assert!(!flags.contains(&"hg"), "unexpected hg flag: {vm_flags}");
                        assert!(!flags.contains(&"nh"), "unexpected nh flag: {vm_flags}");
                    }
                    ThpAdvice::Huge => {
                        assert!(flags.contains(&"hg"), "expected hg flag: {vm_flags}");
                        assert!(!flags.contains(&"nh"), "unexpected nh flag: {vm_flags}");
                    }
                    ThpAdvice::NoHuge => {
                        assert!(flags.contains(&"nh"), "expected nh flag: {vm_flags}");
                        assert!(!flags.contains(&"hg"), "unexpected hg flag: {vm_flags}");
                    }
                }
            }
        }
    }

    #[cfg(unix)]
    #[test]
    fn anonymous_resident_mapping_rejects_zero_and_overflow_lengths() {
        assert!(ResidentMapping::anonymous(0, ThpAdvice::Default).is_err());
        assert!(ResidentMapping::anonymous(usize::MAX, ThpAdvice::Default).is_err());
    }

    fn cached_reader_without_disk(
        planes: &Planes,
        cache_budget: usize,
        max_rows: usize,
    ) -> CachedReader {
        CachedReader::new(
            DiskReader::test_stub(Arc::<Stats>::default()),
            planes,
            cache_budget,
            max_rows,
        )
        .unwrap()
    }

    fn staged_row_bytes(planes: &Planes, id: i64) -> (Vec<u8>, Vec<u8>) {
        let weights: Vec<u8> = (0..planes.weights.row_bytes)
            .map(|index| (id as u8).wrapping_add((index * 31) as u8))
            .collect();
        let scales: Vec<u8> = planes
            .scales
            .as_ref()
            .map(|plane| {
                (0..plane.row_bytes)
                    .map(|index| (id as u8).wrapping_add((index * 17 + 5) as u8))
                    .collect()
            })
            .unwrap_or_default();
        (weights, scales)
    }

    fn expected_lookup_groups(
        requests: &[(i64, usize)],
        is_hit: impl Fn(i64) -> bool,
    ) -> (Vec<(usize, usize)>, Vec<i64>, Vec<(usize, usize)>) {
        let mut hit_groups = Vec::new();
        let mut miss_ids = Vec::new();
        let mut miss_groups = Vec::new();
        let mut begin = 0usize;
        while begin < requests.len() {
            let id = requests[begin].0;
            let mut end = begin + 1;
            while end < requests.len() && requests[end].0 == id {
                end += 1;
            }
            if is_hit(id) {
                hit_groups.push((begin, end));
            } else {
                miss_ids.push(id);
                miss_groups.push((begin, end));
            }
            begin = end;
        }
        (hit_groups, miss_ids, miss_groups)
    }

    #[test]
    fn lookup_sorted_requests_preserves_ring_grouping_and_staging() {
        let weights_row_bytes = 8usize;
        let scales_row_bytes = 4usize;
        let rows = 1024usize;
        let planes = Planes::two(
            Plane::single(0, 0, rows * weights_row_bytes, weights_row_bytes),
            Plane::single(1, 0, rows * scales_row_bytes, scales_row_bytes),
        );
        let weights = planes.weights.row_bytes;
        let scales = planes.scale_row_bytes();
        let mut cached = cached_reader_without_disk(&planes, 4 << 20, 1024);
        for id in (0i64..512).step_by(2) {
            let (w, s) = staged_row_bytes(&planes, id);
            let inserted = cached.cache.insert_advisory(id, &w, &s);
            assert!(inserted.added && !inserted.evicted);
        }
        for unique_count in [0usize, 1, 15, 16, 17, 100] {
            cached.requests.clear();
            cached.miss_ids.clear();
            cached.miss_groups.clear();
            let mut next_row = 0usize;
            for id in 0..unique_count as i64 {
                for _ in 0..1 + (id as usize % 3) {
                    cached.requests.push((id, next_row));
                    next_row += 1;
                }
            }
            let total_rows = cached.requests.len();
            cached.row_sources.clear();
            cached.row_sources.resize(total_rows, ROW_SOURCE_SKIP);
            cached.requests.sort_unstable_by_key(|&(id, _)| id);
            let (expected_hits, expected_miss_ids, expected_miss_groups) =
                expected_lookup_groups(&cached.requests, |id| id % 2 == 0);
            let expected_hit_rows: usize = expected_hits.iter().map(|&(b, e)| e - b).sum();
            let (hits, hit_rows) = cached.lookup_sorted_requests();
            assert_eq!(hits, expected_hits.len() as u64);
            assert_eq!(hit_rows, expected_hit_rows);
            assert_eq!(cached.miss_ids, expected_miss_ids);
            assert_eq!(cached.miss_groups, expected_miss_groups);
            for &(id, row) in &cached.requests {
                if id % 2 == 0 {
                    assert!(cached.row_sources[row] < ROW_SOURCE_ZERO);
                } else {
                    assert_eq!(cached.row_sources[row], ROW_SOURCE_SKIP);
                }
            }
            let mut output = vec![0xA5u8; total_rows * (weights + scales)];
            let scale_base = total_rows * weights;
            if total_rows > 0 {
                let lane_offsets = [0usize, total_rows];
                let lane_descs = [LaneDest {
                    weights: output.as_mut_ptr(),
                    scales: unsafe { output.as_mut_ptr().add(scale_base) },
                }];
                GatherPool::global().run_indexed_interleaved(
                    cached.cache.payload(),
                    &cached.row_sources,
                    &lane_descs,
                    &lane_offsets,
                    weights,
                    scales,
                    2,
                    GatherPriority::default(),
                    false,
                    false,
                );
            }
            let mut expected_output = vec![0xA5u8; output.len()];
            for &(id, row) in &cached.requests {
                if id % 2 == 0 {
                    let (w, s) = staged_row_bytes(&planes, id);
                    expected_output[row * weights..(row + 1) * weights].copy_from_slice(&w);
                    expected_output[scale_base + row * scales..scale_base + (row + 1) * scales]
                        .copy_from_slice(&s);
                }
            }
            assert_eq!(
                output, expected_output,
                "single-lane staging mismatch for {unique_count} unique IDs"
            );
        }
    }

    #[test]
    fn commit_misses_prefetches_and_inserts_hashed_rows_in_order() {
        let weights_row_bytes = 8usize;
        let scales_row_bytes = 4usize;
        let rows = 4300usize;
        let planes = Planes::two(
            Plane::single(0, 0, rows * weights_row_bytes, weights_row_bytes),
            Plane::single(1, 0, rows * scales_row_bytes, scales_row_bytes),
        );
        let weights = planes.weights.row_bytes;
        let scales = planes.scale_row_bytes();
        let mut cached = cached_reader_without_disk(&planes, 4 << 20, 512);
        for count in [1usize, 15, 16, 17, 40] {
            cached.requests.clear();
            cached.miss_ids.clear();
            cached.miss_groups.clear();
            cached.row_sources.clear();
            let ids: Vec<i64> = (0..count as i64)
                .map(|id| id * 7 + count as i64 * 100)
                .collect();
            cached.miss_ids.extend_from_slice(&ids);
            for (index, &id) in ids.iter().enumerate() {
                let (w, s) = staged_row_bytes(&planes, id);
                cached.miss_output[index * weights..(index + 1) * weights].copy_from_slice(&w);
                cached.miss_output
                    [count * weights + index * scales..count * weights + (index + 1) * scales]
                    .copy_from_slice(&s);
            }
            cached.pending_commit = Some([weights, scales]);
            cached.commit_misses();
            assert!(cached.miss_ids.is_empty());
            for &id in &ids {
                let (w, s) = staged_row_bytes(&planes, id);
                let mut expected = w;
                expected.extend_from_slice(&s);
                assert_eq!(cached.cache.get(id), Some(expected.as_slice()));
            }
        }
    }

    #[test]
    fn cached_reader_parallel_multi_lane_hits_cover_scales_padding_empty_lane_and_single_plane() {
        // 1. Two-plane (weights + scales) gather above PARALLEL_GATHER_MIN_ROWS across three
        //    lanes, including an empty lane, cross-lane duplicates, and `-1` padding rows.
        let weights = 64usize;
        let scales = 8usize;
        let plane_rows = 16_384usize;
        let planes = Planes::two(
            Plane::single(0, 0, plane_rows * weights, weights),
            Plane::single(1, 0, plane_rows * scales, scales),
        );
        let unique_rows = PARALLEL_GATHER_MIN_ROWS + 512;
        let mut reader = Reader {
            data: Data::Cached(Box::new(cached_reader_without_disk(
                &planes,
                4 << 20,
                unique_rows * 2,
            ))),
            stats: Arc::default(),
            gather_threads: 4,
            priority_layer: 0,
            preemptible: false,
        };
        if let Data::Cached(cached) = &mut reader.data {
            for id in 0..unique_rows as i64 {
                let (w, s) = staged_row_bytes(&planes, id);
                let inserted = cached.cache.insert_advisory(id, &w, &s);
                assert!(inserted.added && !inserted.evicted);
            }
        }
        let mut lane0_ids: Vec<i64> = (0..unique_rows as i64).step_by(2).collect();
        lane0_ids.push(-1);
        lane0_ids.push(0);
        let lane1_ids: Vec<i64> = Vec::new();
        let mut lane2_ids: Vec<i64> = (1..unique_rows as i64).step_by(2).collect();
        lane2_ids.push(0);
        lane2_ids.push(-1);
        let mut lane0_w = vec![0xA5u8; lane0_ids.len() * weights];
        let mut lane0_s = vec![0xA5u8; lane0_ids.len() * scales];
        let mut lane1_w = Vec::new();
        let mut lane1_s = Vec::new();
        let mut lane2_w = vec![0xA5u8; lane2_ids.len() * weights];
        let mut lane2_s = vec![0xA5u8; lane2_ids.len() * scales];
        let pending = {
            let lane_ids: [&[i64]; 3] = [&lane0_ids, &lane1_ids, &lane2_ids];
            let mut lane_outputs = [
                LaneOutput {
                    weights: &mut lane0_w,
                    scales: Some(&mut lane0_s),
                },
                LaneOutput {
                    weights: &mut lane1_w,
                    scales: Some(&mut lane1_s),
                },
                LaneOutput {
                    weights: &mut lane2_w,
                    scales: Some(&mut lane2_s),
                },
            ];
            reader
                .gather_batch_into_lanes(&planes, &lane_ids, &mut lane_outputs, 1)
                .unwrap()
        };
        assert!(!pending);
        for (ids, got_w, got_s) in [
            (&lane0_ids, &lane0_w, &lane0_s),
            (&lane1_ids, &lane1_w, &lane1_s),
            (&lane2_ids, &lane2_w, &lane2_s),
        ] {
            for (row_idx, &id) in ids.iter().enumerate() {
                let got_w_row = &got_w[row_idx * weights..(row_idx + 1) * weights];
                let got_s_row = &got_s[row_idx * scales..(row_idx + 1) * scales];
                if id < 0 {
                    assert!(got_w_row.iter().all(|&b| b == 0));
                    assert!(got_s_row.iter().all(|&b| b == 0));
                } else {
                    let (exp_w, exp_s) = staged_row_bytes(&planes, id);
                    assert_eq!(got_w_row, exp_w.as_slice());
                    assert_eq!(got_s_row, exp_s.as_slice());
                }
            }
        }

        // 2. Single-plane (`scales: None`) gather above PARALLEL_GATHER_MIN_ROWS.
        let single_planes = Planes::single(Plane::single(0, 0, plane_rows * weights, weights));
        let mut single_reader = Reader {
            data: Data::Cached(Box::new(cached_reader_without_disk(
                &single_planes,
                4 << 20,
                unique_rows * 2,
            ))),
            stats: Arc::default(),
            gather_threads: 4,
            priority_layer: 0,
            preemptible: false,
        };
        if let Data::Cached(cached) = &mut single_reader.data {
            for id in 0..unique_rows as i64 {
                let (w, s) = staged_row_bytes(&single_planes, id);
                assert!(s.is_empty());
                let inserted = cached.cache.insert_advisory(id, &w, &[]);
                assert!(inserted.added && !inserted.evicted);
            }
        }
        let mut s_lane0_w = vec![0xA5u8; lane0_ids.len() * weights];
        let mut s_lane2_w = vec![0xA5u8; lane2_ids.len() * weights];
        let pending = {
            let lane_ids: [&[i64]; 2] = [&lane0_ids, &lane2_ids];
            let mut lane_outputs = [
                LaneOutput {
                    weights: &mut s_lane0_w,
                    scales: None,
                },
                LaneOutput {
                    weights: &mut s_lane2_w,
                    scales: None,
                },
            ];
            single_reader
                .gather_batch_into_lanes(&single_planes, &lane_ids, &mut lane_outputs, 2)
                .unwrap()
        };
        assert!(!pending);
        for (ids, got_w) in [(&lane0_ids, &s_lane0_w), (&lane2_ids, &s_lane2_w)] {
            for (row_idx, &id) in ids.iter().enumerate() {
                let got_w_row = &got_w[row_idx * weights..(row_idx + 1) * weights];
                if id < 0 {
                    assert!(got_w_row.iter().all(|&b| b == 0));
                } else {
                    let (exp_w, _) = staged_row_bytes(&single_planes, id);
                    assert_eq!(got_w_row, exp_w.as_slice());
                }
            }
        }
    }

    #[test]
    #[ignore = "microbenchmark"]
    fn benchmark_sorted_row_cache_lookup_and_hit_copy() {
        const ITERATIONS: usize = 16;
        const POPULATED_ROWS: usize = 1_500_000;
        const ROWS: usize = 65_536;
        const WEIGHT_BYTES: usize = 256;
        const SCALE_BYTES: usize = 8;
        const ROW_BYTES: usize = WEIGHT_BYTES + SCALE_BYTES;
        const CACHE_BUDGET: usize = 768 << 20;
        let plane_rows = 2_000_000usize;
        let planes = Planes::two(
            Plane::single(0, 0, plane_rows * WEIGHT_BYTES, WEIGHT_BYTES),
            Plane::single(0, 0, plane_rows * SCALE_BYTES, SCALE_BYTES),
        );
        let max_rows = ROWS;
        let cache_bytes = CACHE_BUDGET + CachedReader::workspace_bytes(&planes, max_rows).unwrap();
        let mut reader = Reader {
            data: Data::Cached(Box::new(
                CachedReader::new(
                    DiskReader::test_stub(Arc::<Stats>::default()),
                    &planes,
                    cache_bytes,
                    max_rows,
                )
                .unwrap(),
            )),
            stats: Arc::default(),
            gather_threads: default_gather_threads(),
            priority_layer: 0,
            preemptible: false,
        };
        let weights_row = vec![0x5Au8; WEIGHT_BYTES];
        let scales_row = vec![0x3Cu8; SCALE_BYTES];
        let resident_ids: Vec<i64> = if let Data::Cached(cached) = &mut reader.data {
            assert!(
                cached.cache.capacity() >= POPULATED_ROWS,
                "RowCache capacity {} is below {POPULATED_ROWS}",
                cached.cache.capacity()
            );
            assert!(cached.cache.bytes() <= CACHE_BUDGET);
            for id in 0..POPULATED_ROWS as i64 {
                cached.cache.insert(id, &weights_row, &scales_row);
            }
            (0..POPULATED_ROWS as i64)
                .filter(|&id| cached.cache.get(id).is_some())
                .collect()
        } else {
            unreachable!()
        };
        assert!(
            resident_ids.len() >= 1_400_000,
            "expected DRAM-resident working set, got {} rows",
            resident_ids.len()
        );
        // Generate independent pseudo-random unsorted draws with replacement across the
        // DRAM-resident working set.
        let batches: Vec<Vec<i64>> = (0..ITERATIONS)
            .map(|iter| {
                let mut x = (iter as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15);
                (0..ROWS)
                    .map(|_| {
                        x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
                        let mut z = x;
                        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
                        z ^= z >> 31;
                        resident_ids[(z as usize) % resident_ids.len()]
                    })
                    .collect()
            })
            .collect();

        let mut output = vec![0xA5u8; ROWS * ROW_BYTES];
        let mut single_durations = Vec::with_capacity(ITERATIONS);
        for ids in &batches {
            let start = Instant::now();
            let pending = reader
                .gather_into_output(&planes, ids, &mut output)
                .unwrap();
            assert!(!pending);
            single_durations.push(start.elapsed().as_nanos());
        }
        single_durations.sort_unstable();
        let single_median = single_durations[single_durations.len() / 2];

        let half = ROWS / 2;
        let mut lane0_w = vec![0xA5u8; half * WEIGHT_BYTES];
        let mut lane0_s = vec![0xA5u8; half * SCALE_BYTES];
        let mut lane1_w = vec![0xA5u8; half * WEIGHT_BYTES];
        let mut lane1_s = vec![0xA5u8; half * SCALE_BYTES];
        let mut lane_durations = Vec::with_capacity(ITERATIONS);
        for (seq, ids) in batches.iter().enumerate() {
            let lane_ids: [&[i64]; 2] = [&ids[..half], &ids[half..]];
            let start = Instant::now();
            let pending = {
                let mut lane_outputs = [
                    LaneOutput {
                        weights: &mut lane0_w,
                        scales: Some(&mut lane0_s),
                    },
                    LaneOutput {
                        weights: &mut lane1_w,
                        scales: Some(&mut lane1_s),
                    },
                ];
                reader
                    .gather_batch_into_lanes(&planes, &lane_ids, &mut lane_outputs, seq as u64 + 1)
                    .unwrap()
            };
            assert!(!pending);
            lane_durations.push(start.elapsed().as_nanos());
        }
        lane_durations.sort_unstable();
        let lane_median = lane_durations[lane_durations.len() / 2];

        println!(
            "engram row cache microbenchmark (resident={}, query={ROWS}, row_bytes={ROW_BYTES}, iters={ITERATIONS}):\n  \
             single-lane: median={:.3} ms ({:.2} ns/row)\n  \
             2-lane coalesced: median={:.3} ms ({:.2} ns/row)",
            resident_ids.len(),
            single_median as f64 / 1e6,
            single_median as f64 / ROWS as f64,
            lane_median as f64 / 1e6,
            lane_median as f64 / ROWS as f64,
        );
    }

    #[test]
    fn gather_pool_wakes_only_assigned_workers_without_thundering_herd() {
        let pool = GatherPool::new_with_workers(6);
        assert_eq!(pool.workers, 6);
        let rows = 512usize;
        let row_bytes = 256usize;
        let data: Vec<u8> = (0..rows * row_bytes)
            .map(|i| ((i * 37 + 11) & 0xff) as u8)
            .collect();
        let ids: Vec<i64> = (0..rows as i64).rev().collect();
        let mut expected = vec![0u8; rows * row_bytes];
        copy_rows(&data, row_bytes, &ids, &mut expected);

        // Request 2 threads (caller + 1 worker): only worker 0 must wake.
        let mut out = vec![0xA5u8; rows * row_bytes];
        pool.run(
            &data,
            row_bytes,
            &ids,
            &mut out,
            2,
            GatherPriority::default(),
            false,
        );
        assert_eq!(out, expected);
        assert_eq!(pool.worker_wake_counts(), vec![1, 0, 0, 0, 0, 0]);

        // Request 4 threads (caller + 3 workers): only workers 0..3 wake.
        out.fill(0x5A);
        pool.run(
            &data,
            row_bytes,
            &ids,
            &mut out,
            4,
            GatherPriority::default(),
            false,
        );
        assert_eq!(out, expected);
        assert_eq!(pool.worker_wake_counts(), vec![2, 1, 1, 0, 0, 0]);
    }

    #[test]
    fn gather_pool_indexed_hit_copy_matches_reference_across_alignments_nt_and_lanes() {
        let pool = GatherPool::new_with_workers(4);
        let table_rows = 1024usize;
        let total_rows = 1024usize;
        for (weights, scales) in [(256usize, 8usize), (256usize, 0usize), (80usize, 10usize)] {
            let stride = weights + scales;
            // Size cache to 4x table_rows (25% load) so all 1024 IDs insert with zero evictions.
            let mut cache = RowCache::new(4 << 20, table_rows * 4, stride).unwrap();
            let mut table_w = vec![0u8; table_rows * weights];
            let mut table_s = vec![0u8; table_rows * scales];
            for (i, b) in table_w.iter_mut().enumerate() {
                *b = ((i * 17 + i / 251) & 0xff) as u8;
            }
            for (i, b) in table_s.iter_mut().enumerate() {
                *b = ((i * 29 + 7) & 0xff) as u8;
            }
            for id in 0..table_rows as i64 {
                let w = &table_w[id as usize * weights..(id as usize + 1) * weights];
                let s = &table_s[id as usize * scales..(id as usize + 1) * scales];
                let ins = cache.insert(id, w, s);
                assert!(ins.added);
            }

            // Mix hits, duplicates, -1 padding, and untouched skip rows.
            let ids: Vec<i64> = (0..total_rows)
                .map(|i| {
                    if i % 19 == 0 {
                        -1
                    } else if i % 13 == 0 {
                        77
                    } else {
                        ((i * 131 + 5) % table_rows) as i64
                    }
                })
                .collect();
            let mut row_sources = vec![ROW_SOURCE_SKIP; total_rows];
            let mut planar_sources = vec![ROW_SOURCE_SKIP; total_rows];
            let mut expected_w = vec![0xCCu8; total_rows * weights];
            let mut expected_s = vec![0xDDu8; total_rows * scales];
            for (row, &id) in ids.iter().enumerate() {
                if row % 37 == 0 {
                    // Leave untouched (`ROW_SOURCE_SKIP`) to verify sentinel bytes are preserved.
                    continue;
                }
                if id < 0 {
                    row_sources[row] = ROW_SOURCE_ZERO;
                    planar_sources[row] = ROW_SOURCE_ZERO;
                    expected_w[row * weights..(row + 1) * weights].fill(0);
                    if scales > 0 {
                        expected_s[row * scales..(row + 1) * scales].fill(0);
                    }
                } else {
                    let slot = cache.get_slot(id).unwrap();
                    row_sources[row] = slot;
                    planar_sources[row] = id as usize;
                    expected_w[row * weights..(row + 1) * weights]
                        .copy_from_slice(&table_w[id as usize * weights..(id as usize + 1) * weights]);
                    if scales > 0 {
                        expected_s[row * scales..(row + 1) * scales].copy_from_slice(
                            &table_s[id as usize * scales..(id as usize + 1) * scales],
                        );
                    }
                }
            }

            // Exercise 64B-aligned (AVX-512 NT), 32B-aligned (AVX2 NT), 16B-misaligned (scalar),
            // and `allow_nt = false` across both single-lane and 3-lane (including empty lane 1)
            // for BOTH interleaved hit copies and planar miss scatters.
            let aligned_backing = Aligned::new(total_rows * stride + 4096).unwrap();
            for (align_offset, allow_nt) in [(0usize, true), (32, true), (16, true), (0, false)] {
                let dst_slice = unsafe {
                    std::slice::from_raw_parts_mut(
                        (aligned_backing.0 + align_offset) as *mut u8,
                        total_rows * stride,
                    )
                };
                let (dst_w, dst_s) = dst_slice.split_at_mut(total_rows * weights);
                let lane_offsets = [0usize, total_rows];
                let lane_descs = [LaneDest {
                    weights: dst_w.as_mut_ptr(),
                    scales: if scales > 0 {
                        dst_s.as_mut_ptr()
                    } else {
                        std::ptr::null_mut()
                    },
                }];
                dst_w.fill(0xCC);
                dst_s.fill(0xDD);
                pool.run_indexed_interleaved(
                    cache.payload(),
                    &row_sources,
                    &lane_descs,
                    &lane_offsets,
                    weights,
                    scales,
                    4,
                    GatherPriority::default(),
                    false,
                    allow_nt,
                );
                assert_eq!(
                    dst_w,
                    expected_w.as_slice(),
                    "single-lane interleaved weights mismatch (w={weights} s={scales} off={align_offset} nt={allow_nt})"
                );
                assert_eq!(
                    dst_s,
                    expected_s.as_slice(),
                    "single-lane interleaved scales mismatch (w={weights} s={scales} off={align_offset} nt={allow_nt})"
                );

                // Planar miss-scatter kernel with the exact same destinations & alignments.
                dst_w.fill(0xCC);
                dst_s.fill(0xDD);
                pool.run_indexed_planar(
                    &table_w,
                    &table_s,
                    &planar_sources,
                    &lane_descs,
                    &lane_offsets,
                    weights,
                    scales,
                    4,
                    GatherPriority::default(),
                    false,
                    allow_nt,
                );
                assert_eq!(
                    dst_w,
                    expected_w.as_slice(),
                    "single-lane planar weights mismatch (w={weights} s={scales} off={align_offset} nt={allow_nt})"
                );
                assert_eq!(
                    dst_s,
                    expected_s.as_slice(),
                    "single-lane planar scales mismatch (w={weights} s={scales} off={align_offset} nt={allow_nt})"
                );

                // Multi-lane split: lane 0 = 384 rows, lane 1 = 0 rows (empty), lane 2 = 640 rows.
                let lane_offsets = [0usize, 384, 384, total_rows];
                let mut l0_w = vec![0xCCu8; 384 * weights];
                let mut l0_s = vec![0xDDu8; 384 * scales];
                let mut l2_w_aligned = Aligned::new(640 * weights + 4096).unwrap();
                let l2_w = unsafe {
                    std::slice::from_raw_parts_mut(
                        (l2_w_aligned.0 + align_offset) as *mut u8,
                        640 * weights,
                    )
                };
                l2_w.fill(0xCC);
                let mut l2_s = vec![0xDDu8; 640 * scales];
                let lane_descs = [
                    LaneDest {
                        weights: l0_w.as_mut_ptr(),
                        scales: if scales > 0 {
                            l0_s.as_mut_ptr()
                        } else {
                            std::ptr::null_mut()
                        },
                    },
                    LaneDest {
                        weights: std::ptr::null_mut(),
                        scales: std::ptr::null_mut(),
                    },
                    LaneDest {
                        weights: l2_w.as_mut_ptr(),
                        scales: if scales > 0 {
                            l2_s.as_mut_ptr()
                        } else {
                            std::ptr::null_mut()
                        },
                    },
                ];
                pool.run_indexed_interleaved(
                    cache.payload(),
                    &row_sources,
                    &lane_descs,
                    &lane_offsets,
                    weights,
                    scales,
                    4,
                    GatherPriority::default(),
                    false,
                    allow_nt,
                );
                assert_eq!(l0_w, &expected_w[..384 * weights]);
                assert_eq!(l2_w, &expected_w[384 * weights..]);
                if scales > 0 {
                    assert_eq!(l0_s, &expected_s[..384 * scales]);
                    assert_eq!(l2_s, &expected_s[384 * scales..]);
                }

                l0_w.fill(0xCC);
                l0_s.fill(0xDD);
                l2_w.fill(0xCC);
                l2_s.fill(0xDD);
                pool.run_indexed_planar(
                    &table_w,
                    &table_s,
                    &planar_sources,
                    &lane_descs,
                    &lane_offsets,
                    weights,
                    scales,
                    4,
                    GatherPriority::default(),
                    false,
                    allow_nt,
                );
                assert_eq!(l0_w, &expected_w[..384 * weights]);
                assert_eq!(l2_w, &expected_w[384 * weights..]);
                if scales > 0 {
                    assert_eq!(l0_s, &expected_s[..384 * scales]);
                    assert_eq!(l2_s, &expected_s[384 * scales..]);
                }
                let _ = &mut l2_w_aligned;
            }
        }
    }

    #[cfg(unix)]
    #[test]
    fn cached_reader_honors_priority_dispatch_lock_ordering() {
        let rows = 1024usize;
        let weights = 256usize;
        let scales = 8usize;
        let stride = weights + scales;
        let table_w: Vec<u8> = (0..rows * weights)
            .map(|i| ((i * 23 + i / 97) & 0xff) as u8)
            .collect();
        let table_s: Vec<u8> = (0..rows * scales)
            .map(|i| ((i * 41 + 5) & 0xff) as u8)
            .collect();
        // Size planes to 4x rows so RowCache holds all 1024 rows at 25% load (zero evictions).
        let planes = Planes::two(
            Plane::single(0, 0, rows * 4 * weights, weights),
            Plane::single(0, (rows * 4 * weights) as u64, rows * 4 * scales, scales),
        );
        let ids: Vec<i64> = (0..rows)
            .map(|i| {
                if i % 31 == 0 {
                    -1
                } else if i % 17 == 0 {
                    42
                } else {
                    i as i64
                }
            })
            .collect();
        let mut expected_w = Vec::with_capacity(rows * weights);
        let mut expected_s = Vec::with_capacity(rows * scales);
        for &id in &ids {
            if id < 0 {
                expected_w.extend(std::iter::repeat_n(0u8, weights));
                expected_s.extend(std::iter::repeat_n(0u8, scales));
            } else {
                let idx = id as usize;
                expected_w.extend_from_slice(&table_w[idx * weights..(idx + 1) * weights]);
                expected_s.extend_from_slice(&table_s[idx * scales..(idx + 1) * scales]);
            }
        }
        let mut expected = Vec::with_capacity(rows * stride);
        expected.extend_from_slice(&expected_w);
        expected.extend_from_slice(&expected_s);

        // Pre-populate three CachedReaders directly without io_uring memlock requirements
        // so this test runs reliably even under strict 8 MiB shell RLIMIT_MEMLOCK.
        let make_warmed = || -> CachedReader {
            let disk = DiskReader::test_stub(Arc::default());
            let mut cached = CachedReader::new(disk, &planes, 8 << 20, rows).unwrap();
            for id in 0..rows as i64 {
                let idx = id as usize;
                let ins = cached.cache.insert(
                    id,
                    &table_w[idx * weights..(idx + 1) * weights],
                    &table_s[idx * scales..(idx + 1) * scales],
                );
                assert!(ins.added);
            }
            cached
        };
        let mut r_seq1_l1 = make_warmed();
        let mut r_seq1_l0 = make_warmed();
        let mut r_seq2_l0 = make_warmed();

        let pool = Arc::new(GatherPool::new_with_workers(2));
        // Hold the dispatch lock so all three CachedReader threads queue as waiters.
        let blocker = pool.dispatch_lock.acquire(GatherPriority {
            sequence: 0,
            layer: 0,
        });

        let wait_for_waiters = |expected_waiters: usize| {
            let deadline = Instant::now() + std::time::Duration::from_secs(5);
            while pool.dispatch_lock.waiter_count.load(Ordering::Acquire) < expected_waiters {
                assert!(
                    Instant::now() < deadline,
                    "timed out waiting for {expected_waiters} dispatch waiters"
                );
                std::thread::yield_now();
            }
        };

        std::thread::scope(|scope| {
            let p1 = Arc::clone(&pool);
            let p2 = Arc::clone(&pool);
            let p3 = Arc::clone(&pool);
            let planes_ref = &planes;
            let ids_ref = &ids;
            let expected_ref = &expected;
            let expected_w_ref = &expected_w;
            let expected_s_ref = &expected_s;

            // Queue lower-priority Layer 1 first (single-lane), then urgent Layer 0 (2-lane
            // coalesced), then Sequence 2 Layer 0 (single-lane).
            let t_l1 = scope.spawn(move || {
                let mut out = vec![0xA5u8; rows * stride];
                let mut timing = CachedGatherTiming::default();
                let pending = r_seq1_l1
                    .gather_into_output_with_pool(
                        planes_ref,
                        ids_ref,
                        &mut out,
                        3,
                        GatherPriority {
                            sequence: 1,
                            layer: 1,
                        },
                        true,
                        true,
                        &p1,
                        &mut timing,
                    )
                    .unwrap();
                assert!(!pending);
                assert_eq!(&out, expected_ref);
            });
            wait_for_waiters(1);

            let t_l0 = scope.spawn(move || {
                let (l0_ids, l1_ids) = ids_ref.split_at(512);
                let mut l0_w = vec![0xA5u8; 512 * weights];
                let mut l0_s = vec![0xA5u8; 512 * scales];
                let mut l1_w = vec![0xA5u8; 512 * weights];
                let mut l1_s = vec![0xA5u8; 512 * scales];
                let mut lanes = [
                    LaneOutput {
                        weights: &mut l0_w,
                        scales: Some(&mut l0_s),
                    },
                    LaneOutput {
                        weights: &mut l1_w,
                        scales: Some(&mut l1_s),
                    },
                ];
                let mut timing = CachedGatherTiming::default();
                let pending = r_seq1_l0
                    .gather_batch_into_lanes_with_pool(
                        planes_ref,
                        &[l0_ids, l1_ids],
                        &mut lanes,
                        3,
                        GatherPriority {
                            sequence: 1,
                            layer: 0,
                        },
                        false,
                        true,
                        &p2,
                        &mut timing,
                    )
                    .unwrap();
                assert!(!pending);
                assert_eq!(&l0_w, &expected_w_ref[..512 * weights]);
                assert_eq!(&l1_w, &expected_w_ref[512 * weights..]);
                assert_eq!(&l0_s, &expected_s_ref[..512 * scales]);
                assert_eq!(&l1_s, &expected_s_ref[512 * scales..]);
            });
            wait_for_waiters(2);

            let t_s2 = scope.spawn(move || {
                let mut out = vec![0xA5u8; rows * stride];
                let mut timing = CachedGatherTiming::default();
                let pending = r_seq2_l0
                    .gather_into_output_with_pool(
                        planes_ref,
                        ids_ref,
                        &mut out,
                        3,
                        GatherPriority {
                            sequence: 2,
                            layer: 0,
                        },
                        false,
                        false,
                        &p3,
                        &mut timing,
                    )
                    .unwrap();
                assert!(!pending);
                assert_eq!(&out, expected_ref);
            });
            wait_for_waiters(3);

            drop(blocker);
            t_l1.join().unwrap();
            t_l0.join().unwrap();
            t_s2.join().unwrap();
        });

        assert_eq!(
            pool.dispatch_lock.acquired_order(),
            vec![
                GatherPriority {
                    sequence: 0,
                    layer: 0,
                },
                GatherPriority {
                    sequence: 1,
                    layer: 0,
                },
                GatherPriority {
                    sequence: 1,
                    layer: 1,
                },
                GatherPriority {
                    sequence: 2,
                    layer: 0,
                },
            ]
        );
    }

    #[test]
    fn cached_reader_parallel_miss_scatter_and_overlapped_resident_scales_match_reference() {
        let rows = 1024usize;
        let weights = 256usize;
        let scales = 8usize;
        let stride = weights + scales;
        let w_offset = 4096usize;
        let s_offset = w_offset + rows * weights;
        let bytes: Vec<u8> = (0..s_offset + rows * scales)
            .map(|i| ((i * 31 + i / 127 + 3) & 0xff) as u8)
            .collect();
        let path = std::env::temp_dir().join(format!(
            "helios-engram-miss-scatter-{}-{:?}.bin",
            std::process::id(),
            std::thread::current().id()
        ));
        std::fs::write(&path, &bytes).unwrap();
        let file = Arc::new(open_file(&path).unwrap());
        let planes = Planes::two(
            Plane::single(0, w_offset as u64, rows * weights, weights),
            Plane::single(0, s_offset as u64, rows * scales, scales),
        );

        // Request 600 rows containing >= 320 unique misses (> MISS_SCATTER_PARALLEL_MIN_MISSES=256),
        // cached hits, duplicates, and -1 padding.
        let warm_ids: Vec<i64> = (0..128).collect();
        let query_ids: Vec<i64> = (0..600)
            .map(|i| {
                if i % 23 == 0 {
                    -1
                } else if i % 11 == 0 {
                    (i % 128) as i64 // cache hit
                } else if i % 7 == 0 {
                    300 // duplicate miss
                } else {
                    (128 + (i % 400)) as i64 // unique misses
                }
            })
            .collect();
        let mut expected_w = Vec::with_capacity(query_ids.len() * weights);
        let mut expected_s = Vec::with_capacity(query_ids.len() * scales);
        for &id in &query_ids {
            if id < 0 {
                expected_w.extend(std::iter::repeat_n(0u8, weights));
                expected_s.extend(std::iter::repeat_n(0u8, scales));
            } else {
                let ws = w_offset + id as usize * weights;
                let ss = s_offset + id as usize * scales;
                expected_w.extend_from_slice(&bytes[ws..ws + weights]);
                expected_s.extend_from_slice(&bytes[ss..ss + scales]);
            }
        }
        let mut expected = Vec::with_capacity(query_ids.len() * stride);
        expected.extend_from_slice(&expected_w);
        expected.extend_from_slice(&expected_s);

        // Test both single-lane and 2-lane coalesced cached gathers with resident_scales=true
        // (exercising io_uring + resident_scales overlap and parallel miss_output scatter).
        for workers in [1usize, 2usize] {
            let mut reader = Reader::from_files_with_depth(
                std::slice::from_ref(&file),
                &planes,
                false,
                4 << 20,
                query_ids.len(),
                Arc::default(),
                workers,
                true,
                8,
            )
            .unwrap()
            .with_gather_threads(4);

            // Warm initial subset so follow-up gather is mixed hit + >=256 parallel miss scatter.
            assert_eq!(reader.warm(&planes, &warm_ids).unwrap(), warm_ids.len());

            // Single-lane mixed gather.
            let mut actual = vec![0xA5u8; expected.len()];
            reader.gather(&planes, &query_ids, &mut actual).unwrap();
            assert_eq!(actual, expected, "single-lane mixed mismatch (workers={workers})");

            // Second single-lane gather hits 100% cache on GatherPool.
            let mut actual_hit = vec![0x5Au8; expected.len()];
            reader.gather(&planes, &query_ids, &mut actual_hit).unwrap();
            assert_eq!(
                actual_hit, expected,
                "single-lane cached hit mismatch (workers={workers})"
            );

            // All-padding gather with resident_scales=true must zero scales cleanly.
            let mut pad_out = vec![0xEEu8; 4 * stride];
            reader
                .gather(&planes, &[-1, -1, -1, -1], &mut pad_out)
                .unwrap();
            assert!(pad_out.iter().all(|&b| b == 0));
        }

        // Coalesced 2-lane mixed gather with >= 256 unique misses across lanes.
        let mut reader = Reader::from_files_with_depth(
            std::slice::from_ref(&file),
            &planes,
            false,
            4 << 20,
            query_ids.len(),
            Arc::default(),
            2,
            true,
            8,
        )
        .unwrap()
        .with_gather_threads(4);
        assert_eq!(reader.warm(&planes, &warm_ids).unwrap(), warm_ids.len());
        let (l0_ids, l1_ids) = query_ids.split_at(300);
        let mut l0_w = vec![0xA5u8; l0_ids.len() * weights];
        let mut l0_s = vec![0xA5u8; l0_ids.len() * scales];
        let mut l1_w = vec![0xA5u8; l1_ids.len() * weights];
        let mut l1_s = vec![0xA5u8; l1_ids.len() * scales];
        {
            let mut lanes = [
                LaneOutput {
                    weights: &mut l0_w,
                    scales: Some(&mut l0_s),
                },
                LaneOutput {
                    weights: &mut l1_w,
                    scales: Some(&mut l1_s),
                },
            ];
            let pending = reader
                .gather_batch_into_lanes(&planes, &[l0_ids, l1_ids], &mut lanes, 1)
                .unwrap();
            assert!(pending);
        }
        reader.commit_misses();
        assert_eq!(l0_w, &expected_w[..300 * weights]);
        assert_eq!(l0_s, &expected_s[..300 * scales]);
        assert_eq!(l1_w, &expected_w[300 * weights..]);
        assert_eq!(l1_s, &expected_s[300 * scales..]);

        // Repeat 2-lane gather on 100% cache hits.
        l0_w.fill(0x5A);
        l0_s.fill(0x5A);
        l1_w.fill(0x5A);
        l1_s.fill(0x5A);
        {
            let mut lanes = [
                LaneOutput {
                    weights: &mut l0_w,
                    scales: Some(&mut l0_s),
                },
                LaneOutput {
                    weights: &mut l1_w,
                    scales: Some(&mut l1_s),
                },
            ];
            let pending = reader
                .gather_batch_into_lanes(&planes, &[l0_ids, l1_ids], &mut lanes, 2)
                .unwrap();
            assert!(!pending);
        }
        assert_eq!(l0_w, &expected_w[..300 * weights]);
        assert_eq!(l0_s, &expected_s[..300 * scales]);
        assert_eq!(l1_w, &expected_w[300 * weights..]);
        assert_eq!(l1_s, &expected_s[300 * scales..]);

        let _ = std::fs::remove_file(&path);
    }

    /// Release CPU microbenchmark measuring transparent-hugepage `RowCache` lookup
    /// throughput and `GatherPool` destination-ordered hit copy (single-lane & 2-lane,
    /// with and without x86_64 non-temporal weight stores).
    #[test]
    #[ignore = "release CPU microbenchmark; run explicitly with --release -- --ignored --nocapture"]
    fn bench_engram_cached_gather_thp_and_gatherpool() {
        let budget = 512usize << 20;
        let weights = 256usize;
        let scales = 8usize;
        let stride = weights + scales;
        let table_rows = 2_000_000usize;
        let mut cache = RowCache::new(budget, table_rows, stride).unwrap();
        let cap = cache.capacity();
        let populate = (cap * 7 / 10).min(1_000_000);
        let mut w_buf = [0u8; 256];
        let mut s_buf = [0u8; 8];
        for id in 0..populate as i64 {
            w_buf[0] = (id & 0xff) as u8;
            w_buf[255] = ((id >> 8) & 0xff) as u8;
            s_buf[0] = ((id >> 16) & 0xff) as u8;
            let _ = cache.insert(id, &w_buf, &s_buf);
        }

        #[cfg(target_os = "linux")]
        {
            fn read_vma_thp(addr: usize, len: usize) -> (u64, String) {
                let end = addr + len;
                let smaps = std::fs::read_to_string("/proc/self/smaps").unwrap();
                let mut in_vma = false;
                let mut anon_huge_kb = 0u64;
                let mut vm_flags = String::new();
                for line in smaps.lines() {
                    if let Some((start_hex, end_hex)) =
                        line.split_whitespace().next().and_then(|r| r.split_once('-'))
                        && let (Ok(vma_start), Ok(vma_end)) = (
                            usize::from_str_radix(start_hex, 16),
                            usize::from_str_radix(end_hex, 16),
                        )
                    {
                        in_vma = (vma_start <= addr && addr < vma_end)
                            || (vma_start >= addr && vma_start < end);
                        continue;
                    }
                    if in_vma {
                        if let Some(rest) = line.strip_prefix("AnonHugePages:")
                            && let Some(kb) = rest
                                .split_whitespace()
                                .next()
                                .and_then(|s| s.parse::<u64>().ok())
                        {
                            anon_huge_kb += kb;
                        } else if let Some(rest) = line.strip_prefix("VmFlags:") {
                            vm_flags = rest.trim().to_string();
                        }
                    }
                }
                (anon_huge_kb, vm_flags)
            }

            // Probe an 8 MiB mapped RowCache so THP allocation is exercised even when a live
            // host has fragmented buddyinfo with few order-9 blocks free.
            let probe = RowCache::new(8 << 20, 64_000, stride).unwrap();
            let (probe_huge_kb, probe_flags) =
                read_vma_thp(probe.payload().as_ptr() as usize, probe.payload().len());
            println!(
                "RowCache 8 MiB probe: payload={:.1} MiB AnonHugePages={} kB ({:.1} MiB) VmFlags=[{}]",
                probe.payload().len() as f64 / (1024.0 * 1024.0),
                probe_huge_kb,
                probe_huge_kb as f64 / 1024.0,
                probe_flags,
            );
            drop(probe);

            let (anon_huge_kb, vm_flags) =
                read_vma_thp(cache.payload().as_ptr() as usize, cache.payload().len());
            println!(
                "RowCache 512 MiB bench: payload={:.1} MiB capacity={cap} populated={populate} AnonHugePages={} kB ({:.1} MiB) VmFlags=[{}]",
                cache.payload().len() as f64 / (1024.0 * 1024.0),
                anon_huge_kb,
                anon_huge_kb as f64 / 1024.0,
                vm_flags,
            );
        }

        let queries = 65_536usize;
        let mut rng = 0x9E37_79B9_7F4A_7C15u64;
        let query_ids: Vec<i64> = (0..queries)
            .map(|_| {
                rng ^= rng << 13;
                rng ^= rng >> 7;
                rng ^= rng << 17;
                (rng as usize % populate) as i64
            })
            .collect();
        let mut row_sources = vec![ROW_SOURCE_SKIP; queries];

        // 1. Measure RowCache::get_slot lookup throughput.
        let lookup_iters = 20usize;
        let mut hit_count = 0usize;
        let t0 = Instant::now();
        for _ in 0..lookup_iters {
            hit_count = 0;
            for (row, &id) in query_ids.iter().enumerate() {
                if let Some(slot) = cache.get_slot(id) {
                    row_sources[row] = slot;
                    hit_count += 1;
                } else {
                    row_sources[row] = ROW_SOURCE_SKIP;
                }
            }
        }
        let lookup_ns = t0.elapsed().as_nanos() as f64 / (lookup_iters * queries) as f64;
        println!(
            "lookup: queries={queries} hits={hit_count} ({:.1}%) {:.2} ns/row",
            hit_count as f64 * 100.0 / queries as f64,
            lookup_ns,
        );

        let pool = GatherPool::global();
        let max_threads = default_gather_threads();
        let copy_iters = 30usize;
        let aligned_out = Aligned::new(queries * stride + 4096).unwrap();
        let out_slice =
            unsafe { std::slice::from_raw_parts_mut(aligned_out.0 as *mut u8, queries * stride) };
        let (out_w, out_s) = out_slice.split_at_mut(queries * weights);
        let lane_offsets_1 = [0usize, queries];
        let lane_descs_1 = [LaneDest {
            weights: out_w.as_mut_ptr(),
            scales: out_s.as_mut_ptr(),
        }];

        // Warm pool threads.
        pool.run_indexed_interleaved(
            cache.payload(),
            &row_sources,
            &lane_descs_1,
            &lane_offsets_1,
            weights,
            scales,
            max_threads,
            GatherPriority::default(),
            false,
            true,
        );

        for allow_nt in [false, true] {
            let t = Instant::now();
            for _ in 0..copy_iters {
                pool.run_indexed_interleaved(
                    cache.payload(),
                    &row_sources,
                    &lane_descs_1,
                    &lane_offsets_1,
                    weights,
                    scales,
                    max_threads,
                    GatherPriority::default(),
                    false,
                    allow_nt,
                );
            }
            let elapsed = t.elapsed();
            let ns_per_row = elapsed.as_nanos() as f64 / (copy_iters * queries) as f64;
            let gb_per_s = (copy_iters * hit_count * stride) as f64 / elapsed.as_secs_f64() / 1e9;
            println!(
                "single-lane copy (threads={max_threads}, nt={allow_nt}): {:.2} ns/row, {:.2} GB/s",
                ns_per_row, gb_per_s,
            );
        }

        // 2-lane coalesced copy (32,768 rows per lane = 65,536 total).
        let half = queries / 2;
        let aligned_l0 = Aligned::new(half * stride + 4096).unwrap();
        let aligned_l1 = Aligned::new(half * stride + 4096).unwrap();
        let l0 = unsafe { std::slice::from_raw_parts_mut(aligned_l0.0 as *mut u8, half * stride) };
        let l1 = unsafe { std::slice::from_raw_parts_mut(aligned_l1.0 as *mut u8, half * stride) };
        let (l0_w, l0_s) = l0.split_at_mut(half * weights);
        let (l1_w, l1_s) = l1.split_at_mut(half * weights);
        let lane_offsets_2 = [0usize, half, queries];
        let lane_descs_2 = [
            LaneDest {
                weights: l0_w.as_mut_ptr(),
                scales: l0_s.as_mut_ptr(),
            },
            LaneDest {
                weights: l1_w.as_mut_ptr(),
                scales: l1_s.as_mut_ptr(),
            },
        ];
        let t = Instant::now();
        for _ in 0..copy_iters {
            pool.run_indexed_interleaved(
                cache.payload(),
                &row_sources,
                &lane_descs_2,
                &lane_offsets_2,
                weights,
                scales,
                max_threads,
                GatherPriority::default(),
                false,
                true,
            );
        }
        let elapsed = t.elapsed();
        let ns_per_row = elapsed.as_nanos() as f64 / (copy_iters * queries) as f64;
        let gb_per_s = (copy_iters * hit_count * stride) as f64 / elapsed.as_secs_f64() / 1e9;
        println!(
            "2-lane copy (threads={max_threads}, nt=true): {:.2} ns/row, {:.2} GB/s",
            ns_per_row, gb_per_s,
        );

        // Medium decode batches (512 and 1,536 rows).
        for batch_rows in [512usize, 1536usize] {
            let batch_threads = cached_hit_gather_threads(batch_rows, stride, max_threads);
            let offsets = [0usize, batch_rows];
            let descs = [LaneDest {
                weights: out_w.as_mut_ptr(),
                scales: out_s.as_mut_ptr(),
            }];
            let iters = 200usize;
            let t = Instant::now();
            for _ in 0..iters {
                pool.run_indexed_interleaved(
                    cache.payload(),
                    &row_sources[..batch_rows],
                    &descs,
                    &offsets,
                    weights,
                    scales,
                    batch_threads,
                    GatherPriority::default(),
                    false,
                    true,
                );
            }
            let elapsed = t.elapsed();
            let us_per_batch = elapsed.as_secs_f64() * 1e6 / iters as f64;
            let ns_per_row = elapsed.as_nanos() as f64 / (iters * batch_rows) as f64;
            println!(
                "decode batch rows={batch_rows} (threads={batch_threads}): {:.2} us/batch ({:.2} ns/row)",
                us_per_batch, ns_per_row,
            );
        }
    }
}
