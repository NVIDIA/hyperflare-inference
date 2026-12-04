/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Bounded pinned staging overlaps direct file reads with asynchronous GPU uploads.

use crate::os::FileReadAt;
use std::{
    collections::VecDeque,
    fs::File,
    io,
    path::Path,
    ptr::null_mut,
    sync::{
        Arc, Condvar, Mutex,
        atomic::{AtomicBool, AtomicUsize, Ordering},
        mpsc,
    },
    thread,
};

use super::{
    NativeResources,
    archive::PayloadFile,
    driver::{Driver, Handle},
    format::{Memory, Core, invalid},
    protobuf::wire,
};
use crate::{Result, startup::Phase};

/// Graph-body record stream. Concrete variants keep the loader statically dispatched: the legacy
/// archive reader and a payload slice reader share one length-prefixed framing.
pub(super) enum RecordReader<'a> {
    Archive(super::archive::Records),
    Slice {
        bytes: Vec<u8>,
        position: usize,
    },
    /// Streaming plaintext, used for graph bodies that may be far larger than one buffer.
    Stream(Box<dyn std::io::Read + 'a>),
}

impl RecordReader<'_> {
    pub fn read<T: prost::Message + Default>(&mut self) -> crate::Result<T> {
        match self {
            RecordReader::Archive(records) => records.read(),
            RecordReader::Stream(reader) => {
                use std::io::Read as _;
                let mut prefix = [0u8; 4];
                reader
                    .read_exact(&mut prefix)
                    .map_err(|e| invalid(format!("truncated graph record: {e}")))?;
                let size = u32::from_le_bytes(prefix) as usize;
                if size > MAX_RECORD {
                    return Err(invalid("invalid graph record size"));
                }
                let mut body = vec![0u8; size];
                reader
                    .read_exact(&mut body)
                    .map_err(|e| invalid(format!("truncated graph record: {e}")))?;
                T::decode(body.as_slice()).map_err(|_| invalid("invalid graph record"))
            }
            RecordReader::Slice { bytes, position } => {
                let start = *position;
                let prefix = bytes
                    .get(start..start + 4)
                    .ok_or_else(|| invalid("truncated graph record"))?;
                let size = u32::from_le_bytes(prefix.try_into().unwrap()) as usize;
                if size > MAX_RECORD {
                    return Err(invalid("invalid graph record size"));
                }
                let body = bytes
                    .get(start + 4..start + 4 + size)
                    .ok_or_else(|| invalid("truncated graph record"))?;
                *position = start + 4 + size;
                T::decode(body).map_err(|_| invalid("invalid graph record"))
            }
        }
    }
    pub fn finish(mut self) -> crate::Result<()> {
        match self {
            RecordReader::Archive(records) => records.finish(),
            RecordReader::Stream(ref mut reader) => {
                use std::io::Read as _;
                let mut extra = [0u8; 1];
                match reader.read(&mut extra) {
                    Ok(0) => Ok(()),
                    Ok(_) => Err(invalid("trailing graph record bytes")),
                    Err(error) => Err(invalid(format!("read graph record: {error}"))),
                }
            }
            RecordReader::Slice { bytes, position } => {
                if position == bytes.len() {
                    Ok(())
                } else {
                    Err(invalid("trailing graph record bytes"))
                }
            }
        }
    }
}

/// The read surface the loader needs from whatever opened a core: the legacy archive or a
/// payload-format source over pinned reader files. Both resolve a resource key to one container
/// range, so the upload path is shared.
pub(super) trait Files: Sync {
    fn span<'a>(&self, core: &'a Core, key: &str) -> crate::Result<&'a wire::Span>;
    fn source(&self, span: &wire::Span) -> crate::Result<(&PayloadFile, u64)>;
    fn read(&self, core: &Core, key: &str) -> crate::Result<Vec<u8>>;
    fn records<'a>(&'a self, core: &Core, key: &str) -> crate::Result<RecordReader<'a>>;
    fn path(&self) -> &std::path::Path;
    /// Index of the container holding `span` in this source's pinned-file order.
    fn source_index(&self, span: &wire::Span) -> crate::Result<usize>;
    /// A filesystem path a child process or Windows API can open for this resource.
    fn asset_path(&self, span: &wire::Span) -> crate::Result<std::path::PathBuf>;
    fn release_page_cache(&self);
    /// Files whose unbuffered read exclusion must outlive the model.
    fn retained_files(&self) -> crate::Result<Vec<std::sync::Arc<std::fs::File>>>;
    /// Direct-I/O handles for this source's containers, used by embedding readers.
    fn direct_files(
        &self,
    ) -> Box<dyn Iterator<Item = crate::Result<std::sync::Arc<std::fs::File>>> + '_>;
    /// Direct-I/O handle for one container by `source_index`, avoiding opening unrelated files.
    fn direct_file(&self, index: usize) -> crate::Result<std::sync::Arc<std::fs::File>> {
        self.direct_files()
            .nth(index)
            .transpose()?
            .ok_or_else(|| invalid("payload container index out of range"))
    }
    fn validate(&self, core: &Core) -> crate::Result<()>;
    /// Streaming plaintext of one resource: decompressed for executables, direct for stored bytes.
    /// Inspection digests through this so a resource is never materialized.
    #[cfg_attr(not(any(test, feature = "test-tools")), allow(dead_code))]
    fn resource_reader<'a>(
        &'a self,
        core: &Core,
        key: &str,
    ) -> crate::Result<Box<dyn std::io::Read + 'a>>;
}

const MAX_CHUNK: usize = 8 << 20;
const MIN_CHUNK: usize = 1 << 20;
const MAX_RECORD: usize = 1 << 20;
const MIN_READERS: usize = 4;
pub(super) const READERS: usize = 8;
const MAX_STAGING_BYTES: usize = 128 << 20;
const MIN_STAGING_BYTES: usize = 16 << 20;
const BLOCK: usize = 4096;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct IoPlan {
    chunk_bytes: usize,
    readers: usize,
    slots: usize,
}

#[cfg(target_os = "linux")]
fn detect_optimal_io_size(file: &File) -> usize {
    use std::os::unix::fs::MetadataExt as _;

    let Ok(meta) = file.metadata() else {
        return 0;
    };
    let dev = meta.dev();
    let major = libc::major(dev);
    let minor = libc::minor(dev);
    for suffix in ["queue/optimal_io_size", "../queue/optimal_io_size"] {
        let path = format!("/sys/dev/block/{major}:{minor}/{suffix}");
        if let Ok(text) = std::fs::read_to_string(path)
            && let Ok(bytes) = text.trim().parse::<usize>()
            && bytes >= BLOCK
            && bytes <= MAX_CHUNK
            && bytes % BLOCK == 0
        {
            return bytes;
        }
    }
    0
}

#[cfg(not(target_os = "linux"))]
fn detect_optimal_io_size(_file: &File) -> usize {
    0
}

#[cfg(target_os = "linux")]
fn available_host_memory_bytes() -> Option<u64> {
    let info = std::fs::read_to_string("/proc/meminfo").ok()?;
    for line in info.lines() {
        if let Some(rest) = line.strip_prefix("MemAvailable:") {
            let kib = rest.split_whitespace().next()?.parse::<u64>().ok()?;
            return kib.checked_mul(1024);
        }
    }
    None
}

#[cfg(not(target_os = "linux"))]
fn available_host_memory_bytes() -> Option<u64> {
    None
}

fn choose_io_plan(
    ranks: usize,
    cpus: usize,
    optimal_io_size: usize,
    available_host_ram: Option<u64>,
    payload_bytes: u64,
    needs_staging: bool,
) -> IoPlan {
    let ranks = ranks.max(1);
    let cpus = cpus.max(1);
    let readers = (cpus / ranks).clamp(MIN_READERS, READERS);

    let mut chunk_bytes = if ranks == 1 {
        MAX_CHUNK
    } else {
        (MAX_CHUNK / ranks).clamp(MIN_CHUNK, MAX_CHUNK)
    };
    if optimal_io_size >= BLOCK && optimal_io_size <= MAX_CHUNK && optimal_io_size % BLOCK == 0 {
        chunk_bytes = chunk_bytes
            .next_multiple_of(optimal_io_size)
            .min(MAX_CHUNK);
    }
    chunk_bytes = chunk_bytes.next_multiple_of(BLOCK);
    if payload_bytes > 0 && (payload_bytes as usize) < chunk_bytes {
        chunk_bytes = (payload_bytes as usize)
            .next_multiple_of(BLOCK)
            .clamp(BLOCK, chunk_bytes);
    }

    let slots = if !needs_staging {
        0
    } else {
        let total_budget = available_host_ram
            .map(|ram| ((ram / 200) as usize).clamp(MIN_STAGING_BYTES, MAX_STAGING_BYTES))
            .unwrap_or(MAX_STAGING_BYTES);
        let per_rank_budget = (total_budget / ranks).max(chunk_bytes.saturating_mul(2));
        let staging_slot_bytes = chunk_bytes.saturating_add(2 * BLOCK);
        let budget_slots = (per_rank_budget / staging_slot_bytes).max(2);
        readers.saturating_mul(2).min(budget_slots)
    };

    IoPlan {
        chunk_bytes,
        readers,
        slots,
    }
}

struct AlignedBuffer {
    address: usize,
    len: usize,
}

impl AlignedBuffer {
    fn new(len: usize) -> Result<Self> {
        let len = len.max(BLOCK).next_multiple_of(BLOCK);
        let address = crate::os::allocate_aligned(len)
            .map_err(|error| invalid(format!("allocate aligned I/O buffer: {error}")))?;
        Ok(Self { address, len })
    }

    fn as_mut_slice(&mut self) -> &mut [u8] {
        // SAFETY: `address` owns `len` writable bytes until Drop.
        unsafe { std::slice::from_raw_parts_mut(self.address as *mut u8, self.len) }
    }
}

impl Drop for AlignedBuffer {
    fn drop(&mut self) {
        // SAFETY: Matches `allocate_aligned(self.len)`.
        unsafe { crate::os::free_aligned(self.address, self.len) };
    }
}

struct Staging<'a> {
    driver: &'a Driver,
    buffers: Vec<Handle>,
    events: Vec<Handle>,
    stream: Handle,
}

impl<'a> Staging<'a> {
    unsafe fn new(driver: &'a Driver, count: usize, chunk: usize) -> Result<Self> {
        let mut result = Self {
            driver,
            buffers: vec![],
            events: vec![],
            stream: null_mut(),
        };
        // SAFETY: The caller has made the owning CUDA context current. Partial
        // construction retains every allocated resource for Drop.
        unsafe {
            driver.check(
                "cuStreamCreate",
                (driver.stream_create)(&mut result.stream, 1),
            )?;
            for _ in 0..count {
                let mut buffer = null_mut();
                driver.check(
                    "cuMemHostAlloc",
                    (driver.host_allocate)(&mut buffer, chunk, 0),
                )?;
                result.buffers.push(buffer);
                let mut event = null_mut();
                driver.check("cuEventCreate", (driver.event_create)(&mut event, 2))?;
                result.events.push(event);
            }
        }
        Ok(result)
    }
}
impl Drop for Staging<'_> {
    fn drop(&mut self) {
        // SAFETY: Readers have joined before staging is dropped. A failed drain
        // retains the buffers because an upload may still reference them.
        unsafe {
            if !self.stream.is_null() && (self.driver.stream_sync)(self.stream) != 0 {
                return;
            }
            for event in &self.events {
                (self.driver.event_destroy)(*event);
            }
            for buffer in &self.buffers {
                (self.driver.host_free)(*buffer);
            }
            if !self.stream.is_null() {
                (self.driver.stream_destroy)(self.stream);
            }
        }
    }
}

pub(super) struct Chunk {
    file: Arc<File>,
    file_offset: u64,
    destination: u64,
    nbytes: usize,
    memory: Memory,
}

impl Chunk {
    fn read_range(&self) -> (u64, usize, usize) {
        let skip = self.file_offset as usize % BLOCK;
        (
            self.file_offset - skip as u64,
            skip,
            (skip + self.nbytes).next_multiple_of(BLOCK),
        )
    }

    fn can_read_direct_into_host(&self) -> bool {
        matches!(self.memory, Memory::MappedHost)
            && self.nbytes > 0
            && self.file_offset % BLOCK as u64 == 0
            && self.destination % BLOCK as u64 == 0
            && self.nbytes % BLOCK == 0
    }

    fn read<'a>(&self, file: &File, buffer: &'a mut [u8]) -> io::Result<&'a [u8]> {
        let (offset, skip, nbytes) = self.read_range();
        let required = skip + self.nbytes;
        let mut done = 0usize;
        while done < required {
            match file.read_at(&mut buffer[done..nbytes], offset + done as u64) {
                Ok(0) => {
                    return Err(io::Error::new(
                        io::ErrorKind::UnexpectedEof,
                        "short model payload read",
                    ));
                }
                Ok(n) => {
                    done += n;
                    if done < required && done % BLOCK != 0 {
                        return Err(io::Error::new(
                            io::ErrorKind::UnexpectedEof,
                            "short model payload read",
                        ));
                    }
                }
                Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
                Err(error) => return Err(error),
            }
        }
        Ok(&buffer[skip..skip + self.nbytes])
    }

    /// Read a `BLOCK`-aligned `MappedHost` chunk directly into its mapped destination.
    ///
    /// # Safety
    /// `self.destination..self.destination + self.nbytes` must be live, writable,
    /// `BLOCK`-aligned host memory disjoint from every concurrent reader.
    unsafe fn read_direct_into_host(&self, file: &File) -> io::Result<()> {
        let dst =
            unsafe { std::slice::from_raw_parts_mut(self.destination as *mut u8, self.nbytes) };
        let mut done = 0usize;
        while done < self.nbytes {
            match file.read_at(&mut dst[done..], self.file_offset + done as u64) {
                Ok(0) => {
                    return Err(io::Error::new(
                        io::ErrorKind::UnexpectedEof,
                        "short model payload read",
                    ));
                }
                Ok(n) => {
                    done += n;
                    if done < self.nbytes && done % BLOCK != 0 {
                        return Err(io::Error::new(
                            io::ErrorKind::UnexpectedEof,
                            "short model payload read",
                        ));
                    }
                }
                Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
                Err(error) => return Err(error),
            }
        }
        Ok(())
    }
}

fn push_span_chunks(
    chunks: &mut Vec<Chunk>,
    file: &Arc<File>,
    mut file_offset: u64,
    mut destination: u64,
    mut remaining: usize,
    chunk_bytes: usize,
    memory: Memory,
) {
    if matches!(memory, Memory::MappedHost)
        && remaining >= BLOCK
        && file_offset % BLOCK as u64 == destination % BLOCK as u64
    {
        let head = ((BLOCK as u64 - (file_offset % BLOCK as u64)) % BLOCK as u64) as usize;
        if head > 0 && head < remaining {
            chunks.push(Chunk {
                file: file.clone(),
                file_offset,
                destination,
                nbytes: head,
                memory,
            });
            file_offset += head as u64;
            destination += head as u64;
            remaining -= head;
        }
        let aligned_body = remaining - (remaining % BLOCK);
        let mut start = 0;
        while start < aligned_body {
            let nbytes = chunk_bytes.min(aligned_body - start);
            chunks.push(Chunk {
                file: file.clone(),
                file_offset: file_offset + start as u64,
                destination: destination + start as u64,
                nbytes,
                memory,
            });
            start += nbytes;
        }
        file_offset += aligned_body as u64;
        destination += aligned_body as u64;
        remaining -= aligned_body;
    }
    let mut start = 0;
    while start < remaining {
        let nbytes = chunk_bytes.min(remaining - start);
        chunks.push(Chunk {
            file: file.clone(),
            file_offset: file_offset + start as u64,
            destination: destination + start as u64,
            nbytes,
            memory,
        });
        start += nbytes;
    }
}

fn tier_io_plan<F: Files>(
    files: &F,
    core: &Core,
    ranks: usize,
    memory_filter: Memory,
) -> Result<(IoPlan, u64)> {
    let mut payload_bytes = 0u64;
    let mut first_file: Option<Arc<File>> = None;
    for allocation in &core.allocations {
        if allocation.memory != memory_filter {
            continue;
        }
        let stored = allocation.stored_bytes() as u64;
        if stored == 0 {
            continue;
        }
        payload_bytes += stored;
        if first_file.is_none() {
            if let Some(source) = allocation.sources.first() {
                let span = files.span(core, &source.resource)?;
                first_file = Some(files.source(span)?.0.file.clone());
            } else if let Some(file) = &allocation.file {
                let span = files.span(core, file)?;
                first_file = Some(files.source(span)?.0.file.clone());
            }
        }
    }
    let cpus = thread::available_parallelism().map_or(READERS, usize::from);
    let optimal_io_size = first_file
        .as_deref()
        .map_or(0, detect_optimal_io_size);
    let plan = choose_io_plan(
        ranks,
        cpus,
        optimal_io_size,
        available_host_memory_bytes(),
        payload_bytes,
        matches!(memory_filter, Memory::Device),
    );
    Ok((plan, payload_bytes))
}

fn collect_tier_chunks<F: Files>(
    owner: &NativeResources,
    files: &F,
    core: &Core,
    chunk_bytes: usize,
    memory_filter: Memory,
) -> Result<Vec<Chunk>> {
    let mut chunks = Vec::new();
    for allocation in &core.allocations {
        if allocation.memory != memory_filter {
            continue;
        }
        if allocation.is_payload_bound() {
            // Every span names the payload resource that supplies it, so initializations that draw
            // from several payloads stay exact: no ordering or contiguity is assumed across spans.
            for (source, [offset, nbytes]) in allocation.sources.iter().zip(allocation.spans()) {
                let span = files.span(core, &source.resource)?;
                let (file, base) = files.source(span)?;
                let file_offset = base
                    .checked_add(source.offset)
                    .ok_or_else(|| invalid("allocation source offset overflow"))?;
                let destination = owner.allocations[&allocation.name].address + offset as u64;
                push_span_chunks(
                    &mut chunks,
                    &file.file,
                    file_offset,
                    destination,
                    nbytes,
                    chunk_bytes,
                    allocation.memory,
                );
            }
            continue;
        }
        let Some(file) = &allocation.file else {
            continue;
        };
        let span = files.span(core, file)?;
        let (source, mut file_offset) = files.source(span)?;
        for [offset, nbytes] in allocation.spans() {
            let destination = owner.allocations[&allocation.name].address + offset as u64;
            push_span_chunks(
                &mut chunks,
                &source.file,
                file_offset,
                destination,
                nbytes,
                chunk_bytes,
                allocation.memory,
            );
            file_offset += nbytes as u64;
        }
    }
    Ok(chunks)
}

/// Coordinates pipelined `cuMemHostRegister_v2` chunks with `MappedHost` `O_DIRECT` readers so
/// readers never issue DMA into an unregistered chunk while avoiding CUDA context lock stalls
/// during `Device` weight uploads.
pub(super) struct RegistrationGate {
    state: Mutex<(usize, bool)>,
    ready: Condvar,
    chunk_ends: Vec<u64>,
}

impl RegistrationGate {
    pub(super) fn new(chunk_ends: Vec<u64>) -> Self {
        Self {
            state: Mutex::new((0, false)),
            ready: Condvar::new(),
            chunk_ends,
        }
    }

    pub(super) fn required_index(&self, destination: u64, nbytes: usize) -> usize {
        if self.chunk_ends.is_empty() || nbytes == 0 {
            return 0;
        }
        let last_byte = destination.saturating_add((nbytes - 1) as u64);
        self.chunk_ends
            .partition_point(|&end| end <= last_byte)
            .min(self.chunk_ends.len() - 1)
    }

    pub(super) fn advance(&self) {
        let mut state = self.state.lock().unwrap();
        state.0 += 1;
        self.ready.notify_all();
    }

    pub(super) fn close(&self) {
        let mut state = self.state.lock().unwrap();
        state.1 = true;
        self.ready.notify_all();
    }

    fn wait_for(&self, required: usize, cancel: &AtomicBool) -> bool {
        if self.chunk_ends.is_empty() {
            return !cancel.load(Ordering::Relaxed);
        }
        let mut state = self.state.lock().unwrap();
        while state.0 <= required && !state.1 && !cancel.load(Ordering::Relaxed) {
            state = self.ready.wait(state).unwrap();
        }
        state.0 > required && !cancel.load(Ordering::Relaxed)
    }
}

/// Collect `MappedHost` payload chunks and their runtime I/O plan for background loading.
pub(super) fn collect_mapped_host_chunks<F: Files>(
    owner: &NativeResources,
    files: &F,
    core: &Core,
    ranks: usize,
    gate: Option<&RegistrationGate>,
) -> Result<(Vec<Chunk>, usize)> {
    let (plan, _) = tier_io_plan(files, core, ranks, Memory::MappedHost)?;
    let mut chunks = collect_tier_chunks(owner, files, core, plan.chunk_bytes, Memory::MappedHost)?;
    if let Some(gate) = gate {
        // Stable sort by registration chunk index so O_DIRECT readers stream chunks in the
        // exact order cuMemHostRegister_v2 publishes them, while preserving sequential file
        // order within each registration chunk.
        chunks.sort_by_key(|chunk| gate.required_index(chunk.destination, chunk.nbytes));
    }
    Ok((chunks, plan.readers))
}

/// Load `MappedHost` payload chunks without touching CUDA contexts or GPU staging.
///
/// # Safety
/// Every chunk destination must reference live, writable, disjoint mapped host memory
/// that remains mapped until this function returns.
pub(super) unsafe fn load_mapped_host_chunks(
    chunks: &[Chunk],
    path: &Path,
    phase: &Phase,
    readers: usize,
    cancel: &AtomicBool,
    gate: Option<&RegistrationGate>,
) -> Result<()> {
    if chunks.is_empty() {
        return Ok(());
    }
    let worker_count = readers.min(chunks.len()).max(1);
    let next = AtomicUsize::new(0);
    let first_error: Mutex<Option<crate::Error>> = Mutex::new(None);
    thread::scope(|scope| -> Result<()> {
        let mut workers = Vec::with_capacity(worker_count);
        for index in 0..worker_count {
            let next = &next;
            let first_error = &first_error;
            let path = path.to_path_buf();
            workers.push(
                thread::Builder::new()
                    .name(format!("flare-host-reader-{index}"))
                    .spawn_scoped(scope, move || {
                        let mut direct: Option<(usize, File)> = None;
                        let mut bounce: Option<AlignedBuffer> = None;
                        loop {
                            if cancel.load(Ordering::Relaxed) {
                                break;
                            }
                            let idx = next.fetch_add(1, Ordering::Relaxed);
                            if idx >= chunks.len() {
                                break;
                            }
                            let chunk = &chunks[idx];
                            if let Some(gate) = gate {
                                let required = gate.required_index(chunk.destination, chunk.nbytes);
                                if !gate.wait_for(required, cancel) {
                                    break;
                                }
                            }
                            let result = (|| -> Result<()> {
                                let key = Arc::as_ptr(&chunk.file) as usize;
                                if !matches!(direct, Some((cached, _)) if cached == key) {
                                    direct = None;
                                    let reopened = crate::os::direct_reopen(&chunk.file).map_err(
                                        |error| {
                                            invalid(format!(
                                                "open core payload for direct I/O: {error}"
                                            ))
                                        },
                                    )?;
                                    direct = Some((key, reopened));
                                }
                                let file = &direct.as_ref().unwrap().1;
                                if chunk.can_read_direct_into_host() {
                                    // SAFETY: Caller guarantees destination is live, writable,
                                    // BLOCK-aligned, and disjoint across chunks.
                                    unsafe { chunk.read_direct_into_host(file) }.map_err(
                                        |error| {
                                            invalid(format!(
                                                "read {} at {}: {error}",
                                                path.display(),
                                                chunk.file_offset
                                            ))
                                        },
                                    )?;
                                } else {
                                    let (_, _, nbytes) = chunk.read_range();
                                    let needs_alloc = bounce
                                        .as_ref()
                                        .is_none_or(|buf| buf.len < nbytes);
                                    if needs_alloc {
                                        bounce = Some(AlignedBuffer::new(nbytes)?);
                                    }
                                    let buf = bounce.as_mut().unwrap().as_mut_slice();
                                    let bytes = chunk.read(file, &mut buf[..nbytes]).map_err(
                                        |error| {
                                            invalid(format!(
                                                "read {} at {}: {error}",
                                                path.display(),
                                                chunk.file_offset
                                            ))
                                        },
                                    )?;
                                    // SAFETY: Caller guarantees destination is live, writable,
                                    // and disjoint across chunks.
                                    unsafe {
                                        std::ptr::copy_nonoverlapping(
                                            bytes.as_ptr(),
                                            chunk.destination as *mut u8,
                                            chunk.nbytes,
                                        );
                                    }
                                }
                                phase.advance_bytes(chunk.nbytes as u64);
                                Ok(())
                            })();
                            if let Err(error) = result {
                                cancel.store(true, Ordering::Relaxed);
                                let mut slot = first_error.lock().unwrap();
                                if slot.is_none() {
                                    *slot = Some(error);
                                }
                                break;
                            }
                        }
                    })
                    .map_err(|e| e.to_string())?,
            );
        }
        for worker in workers {
            worker
                .join()
                .map_err(|_| invalid("host payload reader panicked"))?;
        }
        Ok(())
    })?;
    if let Some(error) = first_error.into_inner().unwrap() {
        return Err(error);
    }
    Ok(())
}

/// Load `Device` payload chunks using double-buffered pinned staging and async GPU uploads.
///
/// # Safety
/// The owner's mapped device allocations must be live and unused by graph execution,
/// and the owner's CUDA context must be current on the calling thread.
pub(super) unsafe fn load_device<F: Files>(
    owner: &NativeResources,
    files: &F,
    core: &Core,
    phase: &Phase,
    ranks: usize,
) -> Result<()> {
    let (plan, _) = tier_io_plan(files, core, ranks, Memory::Device)?;
    let chunks = collect_tier_chunks(owner, files, core, plan.chunk_bytes, Memory::Device)?;
    if chunks.is_empty() {
        return Ok(());
    }
    let count = plan.slots.min(chunks.len()).max(1);
    let readers = plan.readers.min(count).max(1);
    let chunk_size = chunks
        .iter()
        .map(|chunk| chunk.read_range().2)
        .max()
        .unwrap();
    // SAFETY: The owning context is current throughout loading and cleanup.
    let staging = unsafe { Staging::new(&owner.driver, count, chunk_size)? };
    let buffers: Vec<_> = staging
        .buffers
        .iter()
        .map(|buffer| *buffer as usize)
        .collect();
    thread::scope(|scope| -> Result<()> {
        let (work, available) = mpsc::sync_channel::<(usize, usize)>(count);
        let available = Arc::new(Mutex::new(available));
        let (ready, finished) = mpsc::sync_channel(count);
        for index in 0..readers {
            let (available, chunks, buffers, ready, path) = (
                available.clone(),
                &chunks,
                &buffers,
                ready.clone(),
                files.path().to_path_buf(),
            );
            thread::Builder::new()
                .name(format!("flare-reader-{index}"))
                .spawn_scoped(scope, move || {
                    // Each reader thread holds at most one O_DIRECT descriptor at a time,
                    // reopened from the already-pinned handle without pathname lookup.
                    let mut direct: Option<(usize, File)> = None;
                    loop {
                        let Ok((slot, index)) = available.lock().unwrap().recv() else {
                            break;
                        };
                        let chunk = &chunks[index];
                        let result = (|| -> Result<()> {
                            let key = Arc::as_ptr(&chunk.file) as usize;
                            if !matches!(direct, Some((cached, _)) if cached == key) {
                                direct = None;
                                let reopened =
                                    crate::os::direct_reopen(&chunk.file).map_err(|error| {
                                        invalid(format!(
                                            "open core payload for direct I/O: {error}"
                                        ))
                                    })?;
                                direct = Some((key, reopened));
                            }
                            let file = &direct.as_ref().unwrap().1;
                            let (_, _, nbytes) = chunk.read_range();
                            // SAFETY: A slot has one reader and is returned only after
                            // its upload event completes.
                            let destination = unsafe {
                                std::slice::from_raw_parts_mut(buffers[slot] as *mut u8, nbytes)
                            };
                            chunk.read(file, destination).map_err(|error| {
                                invalid(format!(
                                    "read {} at {}: {error}",
                                    path.display(),
                                    chunk.file_offset
                                ))
                            })?;
                            Ok(())
                        })();
                        if ready.send((slot, index, result)).is_err() {
                            break;
                        }
                    }
                })
                .map_err(|e| e.to_string())?;
        }
        drop(ready);
        let mut next = 0;
        for slot in 0..count {
            work.send((slot, next)).map_err(|e| e.to_string())?;
            next += 1;
        }
        let mut inflight = VecDeque::new();
        let mut completed = 0;
        while completed < chunks.len() {
            let read = match finished.try_recv() {
                Ok(read) => Some(read),
                Err(mpsc::TryRecvError::Empty) if !inflight.is_empty() => None,
                Err(mpsc::TryRecvError::Empty) => Some(finished.recv().map_err(|e| e.to_string())?),
                Err(mpsc::TryRecvError::Disconnected) => {
                    return Err(invalid("payload readers stopped"));
                }
            };
            let (slot, index) = if let Some((slot, index, result)) = read {
                result?;
                let chunk = &chunks[index];
                // SAFETY: This slot remains unavailable to readers until its
                // event has completed; the owner retains the destination.
                unsafe {
                    owner.driver.check(
                        "cuMemcpyHtoDAsync_v2",
                        (owner.driver.upload_async)(
                            chunk.destination,
                            staging.buffers[slot].byte_add(chunk.read_range().1),
                            chunk.nbytes,
                            staging.stream,
                        ),
                    )?;
                    owner.driver.check(
                        "cuEventRecord",
                        (owner.driver.event_record)(staging.events[slot], staging.stream),
                    )?;
                }
                inflight.push_back((slot, index));
                continue;
            } else {
                let (slot, index) = inflight.pop_front().unwrap();
                // SAFETY: Each event follows the upload that owns this slot.
                unsafe {
                    owner.driver.check(
                        "cuEventSynchronize",
                        (owner.driver.event_sync)(staging.events[slot]),
                    )?;
                }
                (slot, index)
            };
            completed += 1;
            phase.advance_bytes(chunks[index].nbytes as u64);
            if next < chunks.len() {
                work.send((slot, next)).map_err(|e| e.to_string())?;
                next += 1;
            }
        }
        drop(work);
        Ok(())
    })
}

/// The owner's mapped allocations must be live and unused by graph execution.
pub(super) unsafe fn load<F: Files>(
    owner: &NativeResources,
    files: &F,
    core: &Core,
    phase: &Phase,
    ranks: usize,
) -> Result<()> {
    unsafe { load_device(owner, files, core, phase, ranks)? };
    let (host_chunks, readers) = collect_mapped_host_chunks(owner, files, core, ranks, None)?;
    let cancel = AtomicBool::new(false);
    unsafe { load_mapped_host_chunks(&host_chunks, files.path(), phase, readers, &cancel, None) }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::startup::StartupProgress;
    use std::fs::OpenOptions;
    use std::io::{Seek, SeekFrom, Write};

    #[repr(align(4096))]
    struct Aligned([u8; 3 * BLOCK]);

    #[test]
    fn direct_reads_preserve_unaligned_payloads_and_accept_partial_final_blocks() {
        let path = std::env::temp_dir().join(format!("helios-direct-read-{}", std::process::id()));
        let mut file = OpenOptions::new()
            .write(true)
            .read(true)
            .create_new(true)
            .open(&path)
            .unwrap();
        let reader = crate::os::direct_file(&path, false).unwrap();
        std::fs::remove_file(path).unwrap();
        let payload: Vec<_> = (0..BLOCK + 37).map(|i| (i % 251) as u8).collect();
        for offset in [0, 7, BLOCK as u64 - 1, BLOCK as u64, (1u64 << 32) + 7] {
            file.set_len(0).unwrap();
            file.seek(SeekFrom::Start(offset)).unwrap();
            file.write_all(&payload).unwrap();
            let chunk = Chunk {
                file: Arc::new(reader.try_clone().unwrap()),
                file_offset: offset,
                destination: 0,
                nbytes: payload.len(),
                memory: Memory::Device,
            };
            let mut buffer = Aligned([0xa5; 3 * BLOCK]);
            assert_eq!(chunk.read(&reader, &mut buffer.0).unwrap(), payload);
            file.set_len(offset + payload.len() as u64 - 1).unwrap();
            assert_eq!(
                chunk.read(&reader, &mut buffer.0).unwrap_err().kind(),
                io::ErrorKind::UnexpectedEof
            );
        }
    }

    #[test]
    fn io_plan_double_buffers_and_respects_memory_and_rank_bounds() {
        let big = choose_io_plan(1, 72, 1 << 20, Some(512 << 30), 240 << 30, true);
        assert_eq!(big.chunk_bytes, 8 << 20);
        assert_eq!(big.readers, 8);
        assert_eq!(big.slots, 15); // 128 MiB cap / (8 MiB + 8 KiB) = 15

        let tp4 = choose_io_plan(4, 32, 1 << 20, Some(128 << 30), 60 << 30, true);
        assert_eq!(tp4.chunk_bytes, 2 << 20);
        assert_eq!(tp4.readers, 8);
        assert!(tp4.slots >= 8 && tp4.slots <= 16);

        let tight = choose_io_plan(1, 16, 0, Some(1 << 30), 10 << 30, true);
        assert_eq!(tight.chunk_bytes, 8 << 20);
        assert!(tight.slots >= 2);

        let host_only = choose_io_plan(1, 72, 1 << 20, Some(512 << 30), 300 << 30, false);
        assert_eq!(host_only.slots, 0);
        assert_eq!(host_only.readers, 8);

        let tiny = choose_io_plan(1, 16, 0, Some(64 << 30), 12 * 1024, true);
        assert_eq!(tiny.chunk_bytes, 12 * 1024);
    }

    #[test]
    fn mapped_host_loader_uses_zero_copy_when_aligned_and_preserves_unaligned_edges() {
        let path = std::env::temp_dir().join(format!(
            "helios-mapped-host-load-{}",
            std::process::id()
        ));
        let mut file = OpenOptions::new()
            .write(true)
            .read(true)
            .create_new(true)
            .open(&path)
            .unwrap();
        let total = 4 * BLOCK + 513;
        let data: Vec<u8> = (0..total).map(|i| ((i * 31 + 7) % 251) as u8).collect();
        file.write_all(&data).unwrap();
        file.sync_all().unwrap();
        let pinned = Arc::new(File::open(&path).unwrap());
        std::fs::remove_file(&path).unwrap();

        let cases = [
            // Perfectly aligned: 100% zero-copy direct read.
            (0u64, 0usize, 3 * BLOCK, true),
            // Matching non-zero mod 4096: staged head + zero-copy body + staged tail.
            (137u64, 137usize, 3 * BLOCK + 111, true),
            // Mismatched mod 4096: clean staged fallback.
            (137u64, 19usize, 2 * BLOCK + 73, false),
        ];

        let phase = StartupProgress::silent().phase("Load weights", None);
        for (file_off, dst_off, len, expect_direct_body) in cases {
            let mut dest = AlignedBuffer::new(dst_off + len + BLOCK).unwrap();
            dest.as_mut_slice().fill(0x5a);
            let dst_addr = dest.address as u64 + dst_off as u64;
            let mut chunks = Vec::new();
            push_span_chunks(
                &mut chunks,
                &pinned,
                file_off,
                dst_addr,
                len,
                2 * BLOCK,
                Memory::MappedHost,
            );
            assert_eq!(
                chunks.iter().any(Chunk::can_read_direct_into_host),
                expect_direct_body
            );
            let cancel = AtomicBool::new(false);
            unsafe {
                load_mapped_host_chunks(&chunks, Path::new("fixture"), &phase, 4, &cancel, None)
            }
            .unwrap();
            let got = &dest.as_mut_slice()[dst_off..dst_off + len];
            let expected = &data[file_off as usize..file_off as usize + len];
            assert_eq!(got, expected);
        }
    }

    #[test]
    fn registration_gate_orders_chunk_indices_and_wakes_on_advance_and_close() {
        let gate = RegistrationGate::new(vec![0x2000_0000, 0x4000_0000, 0x6000_0000]);
        assert_eq!(gate.required_index(0x1000_0000, 4096), 0);
        // Spans boundary between chunk 0 and chunk 1 -> requires chunk 1.
        assert_eq!(gate.required_index(0x1FFF_F000, 8192), 1);
        assert_eq!(gate.required_index(0x4000_0000, 4096), 2);

        let cancel = AtomicBool::new(false);
        thread::scope(|scope| {
            let waiter = scope.spawn(|| {
                assert!(gate.wait_for(0, &cancel));
                assert!(gate.wait_for(1, &cancel));
                // Chunk 2 will be closed before advancing -> returns false.
                assert!(!gate.wait_for(2, &cancel));
            });
            gate.advance();
            gate.advance();
            gate.close();
            waiter.join().unwrap();
        });
    }
}
