/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Bounded pinned staging overlaps direct file reads with asynchronous GPU uploads.

use crate::os::FileReadAt;
use std::{
    collections::{HashSet, VecDeque},
    fs::File,
    io,
    ptr::null_mut,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
        mpsc,
    },
    thread,
};

use super::{
    NativeResources,
    archive::PayloadFile,
    driver::{CU_MEMORYTYPE_DEVICE, CU_MEMORYTYPE_HOST, Copy2D, Driver, Handle},
    format::{Core, Memory, invalid},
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

const CHUNK: usize = 4 << 20;
const LARGE_STAGING_CHUNK_BYTES: usize = 8 << 20;
const MAX_STRIDED_WHOLE_RECORD: usize = 16 << 20;
const MAX_RECORD: usize = 1 << 20;
const SLOTS: usize = 4;
pub(super) const READERS: usize = 4;
const BLOCK: usize = 4096;

/// Pinned staging slot count for the reader-upload pipeline, capped at two slots (`<= 32 MiB`)
/// when any chunk exceeds 8 MiB so 8 GiB unified-memory hosts stay within pinned-RAM budget.
fn staging_slot_count(chunk_size: usize, chunk_count: usize) -> usize {
    let cap = if chunk_size > LARGE_STAGING_CHUNK_BYTES {
        2
    } else {
        SLOTS
    };
    cap.min(chunk_count)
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

#[derive(Clone)]
struct StridedChunkField {
    destination_base: u64,
    destination_stride: usize,
    source_offset: usize,
    nbytes: usize,
    inner_count: usize,
    inner_source_stride: usize,
    inner_destination_stride: usize,
    memory: Memory,
    alloc_index: usize,
    alloc_offset_base: usize,
}

/// Build a host-to-device `Copy2D` descriptor for `cuMemcpy2DAsync_v2`.
fn strided_copy_2d(
    src_host: *const std::ffi::c_void,
    src_pitch: usize,
    dst_device: u64,
    dst_pitch: usize,
    width_in_bytes: usize,
    height: usize,
) -> Copy2D {
    Copy2D {
        src_x_in_bytes: 0,
        src_y: 0,
        src_memory_type: CU_MEMORYTYPE_HOST,
        src_host,
        src_device: 0,
        src_array: null_mut(),
        src_pitch,
        dst_x_in_bytes: 0,
        dst_y: 0,
        dst_memory_type: CU_MEMORYTYPE_DEVICE,
        dst_host: null_mut(),
        dst_device,
        dst_array: null_mut(),
        dst_pitch,
        width_in_bytes,
        height,
    }
}

enum ChunkTarget {
    Contiguous {
        destination: u64,
        memory: Memory,
        alloc_index: usize,
        alloc_offset: usize,
    },
    Strided {
        record_stride: usize,
        record_count: usize,
        fields: Vec<StridedChunkField>,
    },
}

struct Chunk {
    file: Arc<File>,
    file_offset: u64,
    nbytes: usize,
    target: ChunkTarget,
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

    fn read<'a>(&self, file: &File, buffer: &'a mut [u8]) -> io::Result<&'a [u8]> {
        let (offset, skip, nbytes) = self.read_range();
        let read = loop {
            match file.read_at(&mut buffer[..nbytes], offset) {
                Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
                result => break result?,
            }
        };
        if read < skip + self.nbytes {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "short model payload read",
            ));
        }
        Ok(&buffer[skip..skip + self.nbytes])
    }
}

/// Plan contiguous and strided payload read chunks for `core` against mapped allocation base
/// addresses returned by `alloc_address`.
fn plan_chunks<F: Files>(
    alloc_address: impl Fn(&str) -> u64,
    files: &F,
    core: &Core,
    ranks: usize,
) -> Result<Vec<Chunk>> {
    let chunk_bytes = ((CHUNK / ranks) & !7).max(8);
    let mut chunks = Vec::new();
    for (alloc_index, allocation) in core.allocations.iter().enumerate() {
        if allocation.is_payload_bound() {
            let base_address = alloc_address(&allocation.name);
            // Every span names the payload resource that supplies it, so initializations that draw
            // from several payloads stay exact: no ordering or contiguity is assumed across spans.
            for (source, [offset, nbytes]) in allocation.sources.iter().zip(allocation.spans()) {
                let span = files.span(core, &source.resource)?;
                let (file, base) = files.source(span)?;
                let mut file_offset = base
                    .checked_add(source.offset)
                    .ok_or_else(|| invalid("allocation source offset overflow"))?;
                for start in (0..nbytes).step_by(chunk_bytes) {
                    let nbytes = chunk_bytes.min(nbytes - start);
                    chunks.push(Chunk {
                        file: file.file.clone(),
                        file_offset,
                        nbytes,
                        target: ChunkTarget::Contiguous {
                            destination: base_address + (offset + start) as u64,
                            memory: allocation.memory,
                            alloc_index,
                            alloc_offset: offset + start,
                        },
                    });
                    file_offset += nbytes as u64;
                }
            }
            continue;
        }
        let Some(file) = &allocation.file else {
            continue;
        };
        let base_address = alloc_address(&allocation.name);
        let span = files.span(core, file)?;
        let (source, mut file_offset) = files.source(span)?;
        for [offset, nbytes] in allocation.spans() {
            for start in (0..nbytes).step_by(chunk_bytes) {
                let nbytes = chunk_bytes.min(nbytes - start);
                chunks.push(Chunk {
                    file: source.file.clone(),
                    file_offset,
                    nbytes,
                    target: ChunkTarget::Contiguous {
                        destination: base_address + (offset + start) as u64,
                        memory: allocation.memory,
                        alloc_index,
                        alloc_offset: offset + start,
                    },
                });
                file_offset += nbytes as u64;
            }
        }
    }
    for strided in &core.strided_initializers {
        let span = files.span(core, &strided.resource)?;
        let (file, base) = files.source(span)?;
        let base_offset = base
            .checked_add(strided.offset)
            .ok_or_else(|| invalid("strided initializer source offset overflow"))?;
        let mut resolved_fields = Vec::with_capacity(strided.fields.len());
        for field in &strided.fields {
            let alloc_index = core
                .allocations
                .iter()
                .position(|a| a.name == field.allocation)
                .ok_or_else(|| invalid("strided initializer names an absent allocation"))?;
            let allocation = &core.allocations[alloc_index];
            let destination_base = alloc_address(&field.allocation)
                .checked_add(field.destination_offset as u64)
                .ok_or_else(|| invalid("strided initializer destination address overflow"))?;
            resolved_fields.push(StridedChunkField {
                destination_base,
                destination_stride: field.destination_stride,
                source_offset: field.source_offset,
                nbytes: field.nbytes,
                inner_count: field.inner_count.max(1),
                inner_source_stride: field.inner_source_stride,
                inner_destination_stride: field.inner_destination_stride,
                memory: allocation.memory,
                alloc_index,
                alloc_offset_base: field.destination_offset,
            });
        }
        if strided.record_stride <= MAX_STRIDED_WHOLE_RECORD {
            let records_per_chunk = (chunk_bytes / strided.record_stride).max(1);
            for first_record in (0..strided.record_count).step_by(records_per_chunk) {
                let count = records_per_chunk.min(strided.record_count - first_record);
                let file_offset = base_offset
                    .checked_add((first_record as u64) * (strided.record_stride as u64))
                    .ok_or_else(|| invalid("strided initializer file offset overflow"))?;
                let fields: Vec<StridedChunkField> = resolved_fields
                    .iter()
                    .map(|field| {
                        let advance = first_record * field.destination_stride;
                        StridedChunkField {
                            destination_base: field.destination_base + advance as u64,
                            alloc_offset_base: field.alloc_offset_base + advance,
                            ..*field
                        }
                    })
                    .collect();
                chunks.push(Chunk {
                    file: file.file.clone(),
                    file_offset,
                    nbytes: count * strided.record_stride,
                    target: ChunkTarget::Strided {
                        record_stride: strided.record_stride,
                        record_count: count,
                        fields,
                    },
                });
            }
        } else {
            // Strip-mine records wider than `MAX_STRIDED_WHOLE_RECORD` so staging memory stays bounded.
            for record in 0..strided.record_count {
                let record_file_offset = base_offset
                    .checked_add((record as u64) * (strided.record_stride as u64))
                    .ok_or_else(|| invalid("strided initializer file offset overflow"))?;
                for field in &resolved_fields {
                    let advance = record * field.destination_stride;
                    let rec_src_base = record_file_offset
                        .checked_add(field.source_offset as u64)
                        .ok_or_else(|| invalid("strided initializer file offset overflow"))?;
                    let rec_dst_base = field.destination_base + advance as u64;
                    let rec_alloc_base = field.alloc_offset_base + advance;
                    if field.inner_count > 1 && field.inner_source_stride <= chunk_bytes {
                        let inners_per_chunk = (chunk_bytes / field.inner_source_stride).max(1);
                        for first_inner in (0..field.inner_count).step_by(inners_per_chunk) {
                            let inner_batch = inners_per_chunk.min(field.inner_count - first_inner);
                            let file_offset = rec_src_base
                                .checked_add(
                                    (first_inner as u64) * (field.inner_source_stride as u64),
                                )
                                .ok_or_else(|| {
                                    invalid("strided initializer file offset overflow")
                                })?;
                            let inner_dst_advance = first_inner * field.inner_destination_stride;
                            // Bound the read to the last inner run's exact byte end so trailing
                            // padding between inner runs cannot read past the source slice.
                            let span_nbytes =
                                (inner_batch - 1) * field.inner_source_stride + field.nbytes;
                            chunks.push(Chunk {
                                file: file.file.clone(),
                                file_offset,
                                nbytes: span_nbytes,
                                target: ChunkTarget::Strided {
                                    record_stride: field.inner_source_stride,
                                    record_count: inner_batch,
                                    fields: vec![StridedChunkField {
                                        destination_base: rec_dst_base + inner_dst_advance as u64,
                                        destination_stride: field.inner_destination_stride,
                                        source_offset: 0,
                                        nbytes: field.nbytes,
                                        inner_count: 1,
                                        inner_source_stride: 0,
                                        inner_destination_stride: 0,
                                        memory: field.memory,
                                        alloc_index: field.alloc_index,
                                        alloc_offset_base: rec_alloc_base + inner_dst_advance,
                                    }],
                                },
                            });
                        }
                    } else {
                        for inner in 0..field.inner_count {
                            let inner_src_base = rec_src_base
                                .checked_add((inner as u64) * (field.inner_source_stride as u64))
                                .ok_or_else(|| {
                                    invalid("strided initializer file offset overflow")
                                })?;
                            let inner_dst_advance = inner * field.inner_destination_stride;
                            for start in (0..field.nbytes).step_by(chunk_bytes) {
                                let nbytes = chunk_bytes.min(field.nbytes - start);
                                chunks.push(Chunk {
                                    file: file.file.clone(),
                                    file_offset: inner_src_base + start as u64,
                                    nbytes,
                                    target: ChunkTarget::Contiguous {
                                        destination: rec_dst_base
                                            + (inner_dst_advance + start) as u64,
                                        memory: field.memory,
                                        alloc_index: field.alloc_index,
                                        alloc_offset: rec_alloc_base + inner_dst_advance + start,
                                    },
                                });
                            }
                        }
                    }
                }
            }
        }
    }
    Ok(chunks)
}

/// Scan a loaded chunk for peer-address words and copy `MappedHost` targets on the CPU.
///
/// # Safety
/// Every `MappedHost` destination in `chunk` must address live, disjoint writable host memory
/// covering the validated range for the duration of this call.
unsafe fn apply_chunk_cpu(
    chunk: &Chunk,
    bytes: &[u8],
    peer_intervals: &[(u64, u64)],
    peer_flagged: &[AtomicBool],
) {
    match &chunk.target {
        ChunkTarget::Contiguous {
            destination,
            memory,
            alloc_index,
            alloc_offset,
        } => {
            if !peer_intervals.is_empty()
                && !peer_flagged[*alloc_index].load(Ordering::Relaxed)
                && super::contains_interval_address(bytes, peer_intervals, Some(*alloc_offset))
            {
                peer_flagged[*alloc_index].store(true, Ordering::Relaxed);
            }
            if matches!(memory, Memory::MappedHost) {
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        bytes.as_ptr(),
                        *destination as *mut u8,
                        chunk.nbytes,
                    );
                }
            }
        }
        ChunkTarget::Strided {
            record_stride,
            record_count,
            fields,
        } => {
            for record in 0..*record_count {
                let rec_base = record * *record_stride;
                for field in fields {
                    for inner in 0..field.inner_count {
                        let src_off =
                            rec_base + field.source_offset + inner * field.inner_source_stride;
                        let dst_off = record * field.destination_stride
                            + inner * field.inner_destination_stride;
                        let src = &bytes[src_off..src_off + field.nbytes];
                        if !peer_intervals.is_empty()
                            && !peer_flagged[field.alloc_index].load(Ordering::Relaxed)
                            && super::contains_interval_address(
                                src,
                                peer_intervals,
                                Some(field.alloc_offset_base + dst_off),
                            )
                        {
                            peer_flagged[field.alloc_index].store(true, Ordering::Relaxed);
                        }
                        if matches!(field.memory, Memory::MappedHost) {
                            let dst = field.destination_base + dst_off as u64;
                            unsafe {
                                std::ptr::copy_nonoverlapping(
                                    src.as_ptr(),
                                    dst as *mut u8,
                                    field.nbytes,
                                );
                            }
                        }
                    }
                }
            }
        }
    }
}

/// The owner's mapped allocations must be live and unused by graph execution.
///
/// When `peer_intervals` is nonempty, scans loaded 8-byte aligned payload words and returns the
/// names of allocations whose stored bytes contain an address within a `Memory::Peer` interval
/// (such as kernel-P2P pointer tables).
pub(super) unsafe fn load<F: Files>(
    owner: &NativeResources,
    files: &F,
    core: &Core,
    phase: &Phase,
    ranks: usize,
    peer_intervals: &[(u64, u64)],
) -> Result<HashSet<String>> {
    let chunks = plan_chunks(|name| owner.allocations[name].address, files, core, ranks)?;
    if chunks.is_empty() {
        return Ok(HashSet::new());
    }
    let peer_flagged: Vec<AtomicBool> = (0..core.allocations.len())
        .map(|_| AtomicBool::new(false))
        .collect();
    let chunk_size = chunks
        .iter()
        .map(|chunk| chunk.read_range().2)
        .max()
        .unwrap();
    let count = staging_slot_count(chunk_size, chunks.len());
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
        for index in 0..READERS.min(count) {
            let (available, chunks, buffers, ready, path, peer_flagged) = (
                available.clone(),
                &chunks,
                &buffers,
                ready.clone(),
                files.path().to_path_buf(),
                &peer_flagged,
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
                            // its upload event completes. Host chunks are disjoint
                            // validated ranges in mappings retained until scope exit.
                            let destination = unsafe {
                                std::slice::from_raw_parts_mut(buffers[slot] as *mut u8, nbytes)
                            };
                            let bytes = chunk.read(file, destination).map_err(|error| {
                                invalid(format!(
                                    "read {} at {}: {error}",
                                    path.display(),
                                    chunk.file_offset
                                ))
                            })?;
                            // SAFETY: Host chunks are disjoint validated ranges in mappings
                            // retained until scope exit.
                            unsafe {
                                apply_chunk_cpu(chunk, bytes, peer_intervals, peer_flagged);
                            }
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
                match &chunk.target {
                    ChunkTarget::Contiguous {
                        destination,
                        memory: Memory::Device,
                        ..
                    } => {
                        // SAFETY: This slot remains unavailable to readers until its
                        // event has completed; the owner retains the destination.
                        unsafe {
                            owner.driver.check(
                                "cuMemcpyHtoDAsync_v2",
                                (owner.driver.upload_async)(
                                    *destination,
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
                    }
                    ChunkTarget::Strided {
                        record_stride,
                        record_count,
                        fields,
                    } if fields.iter().any(|field| matches!(field.memory, Memory::Device)) => {
                        let skip = chunk.read_range().1;
                        // SAFETY: This slot remains unavailable to readers until its
                        // event has completed; the owner retains every destination allocation.
                        unsafe {
                            for field in fields {
                                if !matches!(field.memory, Memory::Device) {
                                    continue;
                                }
                                if field.inner_count == 1 {
                                    let copy = strided_copy_2d(
                                        staging.buffers[slot]
                                            .byte_add(skip + field.source_offset)
                                            .cast_const(),
                                        *record_stride,
                                        field.destination_base,
                                        field.destination_stride,
                                        field.nbytes,
                                        *record_count,
                                    );
                                    owner.driver.check(
                                        "cuMemcpy2DAsync_v2",
                                        (owner.driver.upload_2d_async)(&copy, staging.stream),
                                    )?;
                                } else {
                                    for record in 0..*record_count {
                                        let rec_base = skip + record * *record_stride;
                                        let copy = strided_copy_2d(
                                            staging.buffers[slot]
                                                .byte_add(rec_base + field.source_offset)
                                                .cast_const(),
                                            field.inner_source_stride,
                                            field.destination_base
                                                + (record * field.destination_stride) as u64,
                                            field.inner_destination_stride,
                                            field.nbytes,
                                            field.inner_count,
                                        );
                                        owner.driver.check(
                                            "cuMemcpy2DAsync_v2",
                                            (owner.driver.upload_2d_async)(&copy, staging.stream),
                                        )?;
                                    }
                                }
                            }
                            owner.driver.check(
                                "cuEventRecord",
                                (owner.driver.event_record)(staging.events[slot], staging.stream),
                            )?;
                        }
                        inflight.push_back((slot, index));
                        continue;
                    }
                    ChunkTarget::Contiguous { .. } | ChunkTarget::Strided { .. } => {}
                }
                (slot, index)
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
    })?;
    let mut peer_tables = HashSet::new();
    for (alloc_index, flag) in peer_flagged.into_iter().enumerate() {
        if flag.into_inner() {
            peer_tables.insert(core.allocations[alloc_index].name.clone());
        }
    }
    Ok(peer_tables)
}

#[cfg(test)]
mod tests {
    use super::*;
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
                nbytes: payload.len(),
                target: ChunkTarget::Contiguous {
                    destination: 0,
                    memory: Memory::Device,
                    alloc_index: 0,
                    alloc_offset: 0,
                },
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
    fn strided_initializer_scatters_records_into_device_and_host_allocations() {
        if std::env::var_os("FLARE_RUN_CUDA_TESTS").as_deref() != Some(std::ffi::OsStr::new("1")) {
            return;
        }
        use super::super::format::{
            Allocation, Context, StridedField, StridedInitializer,
        };
        use std::collections::HashMap;
        use std::path::PathBuf;

        struct SingleFile {
            path: PathBuf,
            payload: PayloadFile,
        }
        impl Files for SingleFile {
            fn span<'a>(&self, core: &'a Core, key: &str) -> Result<&'a wire::Span> {
                core.resources
                    .get(key)
                    .ok_or_else(|| invalid(format!("missing resource {key}")))
            }
            fn source(&self, span: &wire::Span) -> Result<(&PayloadFile, u64)> {
                Ok((&self.payload, self.payload.start + span.offset))
            }
            fn read(&self, _core: &Core, _key: &str) -> Result<Vec<u8>> {
                unreachable!()
            }
            fn records<'a>(&'a self, _core: &Core, _key: &str) -> Result<RecordReader<'a>> {
                unreachable!()
            }
            fn path(&self) -> &std::path::Path {
                &self.path
            }
            fn source_index(&self, _span: &wire::Span) -> Result<usize> {
                Ok(0)
            }
            fn asset_path(&self, _span: &wire::Span) -> Result<PathBuf> {
                Ok(self.path.clone())
            }
            fn release_page_cache(&self) {}
            fn retained_files(&self) -> Result<Vec<Arc<File>>> {
                Ok(vec![])
            }
            fn direct_files(&self) -> Box<dyn Iterator<Item = Result<Arc<File>>> + '_> {
                Box::new(std::iter::empty())
            }
            fn validate(&self, _core: &Core) -> Result<()> {
                Ok(())
            }
            fn resource_reader<'a>(
                &'a self,
                _core: &Core,
                _key: &str,
            ) -> Result<Box<dyn std::io::Read + 'a>> {
                unreachable!()
            }
        }

        // Build a synthetic file containing:
        // 1) 4 KiB leading header
        // 2) 5 small slabs (each 44 KiB = 32 KiB f0 + 8 KiB f1 + 2 KiB f2 + 2 KiB 0xEE tail pad)
        // 3) 1 oversized slab (> MAX_STRIDED_WHOLE_RECORD: 16 MiB + 4 KiB stride) with 8 KiB f3
        //    to exercise the large-record field-chunk fallback.
        let small_stride = 44 * 1024usize;
        let small_count = 5usize;
        let f0_len = 32 * 1024usize;
        let f1_len = 8 * 1024usize;
        let f2_len = 2 * 1024usize;
        let small_offset = 4096usize;
        let large_offset = small_offset + small_stride * small_count;
        let large_stride = MAX_STRIDED_WHOLE_RECORD + 4096;
        let f3_len = 8 * 1024usize;
        let total_len = large_offset + large_stride;

        let mut blob = vec![0xEEu8; total_len];
        for r in 0..small_count {
            let base = small_offset + r * small_stride;
            for i in 0..f0_len {
                blob[base + i] = ((r * 37 + i * 3 + 1) & 0xff) as u8;
            }
            for i in 0..f1_len {
                blob[base + f0_len + i] = ((r * 53 + i * 5 + 2) & 0xff) as u8;
            }
            for i in 0..f2_len {
                blob[base + f0_len + f1_len + i] = ((r * 71 + i * 7 + 3) & 0xff) as u8;
            }
        }
        for i in 0..f3_len {
            blob[large_offset + 4096 + i] = ((i * 11 + 9) & 0xff) as u8;
        }

        let path = std::env::temp_dir().join(format!(
            "helios-strided-load-{}.bin",
            std::process::id()
        ));
        std::fs::write(&path, &blob).unwrap();
        let file = File::open(&path).unwrap();
        let files = SingleFile {
            path: path.clone(),
            payload: PayloadFile::new(Arc::new(file), 0, total_len as u64),
        };

        let driver = Driver::load().unwrap();
        let (major, minor) = unsafe {
            driver.check("cuInit", (driver.init)(0)).unwrap();
            let mut dev = 0;
            driver.check("cuDeviceGet", (driver.device)(&mut dev, 0)).unwrap();
            let mut maj = 0;
            let mut min = 0;
            driver
                .check("cuDeviceGetAttribute", (driver.device_attribute)(&mut maj, 75, dev))
                .unwrap();
            driver
                .check("cuDeviceGetAttribute", (driver.device_attribute)(&mut min, 76, dev))
                .unwrap();
            (maj, min)
        };

        // Allocate w0 (Device: 5 * f0_len + 256 leading gap), w1 (Device: 5 * f1_len + f3_len),
        // and h2 (MappedHost: 4 KiB-aligned containing 5 * f2_len).
        let w0_gap = 256usize;
        let w0_bytes = w0_gap + small_count * f0_len;
        let w1_bytes = small_count * f1_len + f3_len;
        let h2_bytes = (small_count * f2_len).next_multiple_of(4096);

        let mut resources = HashMap::new();
        resources.insert(
            "strided/0".to_string(),
            wire::Span {
                filename: String::new(),
                offset: small_offset as u64,
                nbytes: (small_stride * small_count) as u64,
            },
        );
        resources.insert(
            "strided/1".to_string(),
            wire::Span {
                filename: String::new(),
                offset: large_offset as u64,
                nbytes: large_stride as u64,
            },
        );
        let core = Core {
            resources,
            events: vec![],
            architecture: [major, minor],
            allocations: vec![
                Allocation {
                    name: "w0".into(),
                    nbytes: w0_bytes,
                    alignment: 256,
                    file: None,
                    data_spans: vec![],
                    sources: vec![],
                    relocations: vec![],
                    address: None,
                    memory: Memory::Device,
                    sizing: None,
                },
                Allocation {
                    name: "w1".into(),
                    nbytes: w1_bytes,
                    alignment: 256,
                    file: None,
                    data_spans: vec![],
                    sources: vec![],
                    relocations: vec![],
                    address: None,
                    memory: Memory::Device,
                    sizing: None,
                },
                Allocation {
                    name: "h2".into(),
                    nbytes: h2_bytes,
                    alignment: 4096,
                    file: None,
                    data_spans: vec![],
                    sources: vec![],
                    relocations: vec![],
                    address: Some(0x1000_0000_0000),
                    memory: Memory::MappedHost,
                    sizing: None,
                },
            ],
            strided_initializers: vec![
                StridedInitializer {
                    resource: "strided/0".into(),
                    offset: 0,
                    record_stride: small_stride,
                    record_count: small_count,
                    fields: vec![
                        StridedField {
                            allocation: "w0".into(),
                            destination_offset: w0_gap,
                            destination_stride: f0_len,
                            source_offset: 0,
                            nbytes: f0_len,
                            inner_count: 1,
                            inner_source_stride: 0,
                            inner_destination_stride: 0,
                        },
                        StridedField {
                            allocation: "w1".into(),
                            destination_offset: 0,
                            destination_stride: f1_len,
                            source_offset: f0_len,
                            nbytes: f1_len,
                            inner_count: 1,
                            inner_source_stride: 0,
                            inner_destination_stride: 0,
                        },
                        StridedField {
                            allocation: "h2".into(),
                            destination_offset: 0,
                            destination_stride: f2_len,
                            source_offset: f0_len + f1_len,
                            nbytes: f2_len,
                            inner_count: 1,
                            inner_source_stride: 0,
                            inner_destination_stride: 0,
                        },
                    ],
                },
                StridedInitializer {
                    resource: "strided/1".into(),
                    offset: 0,
                    record_stride: large_stride,
                    record_count: 1,
                    fields: vec![StridedField {
                        allocation: "w1".into(),
                        destination_offset: small_count * f1_len,
                        destination_stride: f3_len,
                        source_offset: 4096,
                        nbytes: f3_len,
                        inner_count: 1,
                        inner_source_stride: 0,
                        inner_destination_stride: 0,
                    }],
                },
            ],
            modules: vec![],
            functions: vec![],
            graphs: vec![super::super::format::Graph {
                name: "dummy".into(),
                flags: 0,
                resource: "dummy".into(),
                node_count: 1,
                edge_count: 0,
                functions: vec![],
                min_compute_sms: 0,
                max_cluster_size: 0,
            }],
            reservations: vec![],
            execution: None,
            context: Context::default(),
            external_extents: vec![],
        };
        core.validate().unwrap();

        let mut owner = unsafe { NativeResources::initialize(&core, 0).unwrap() };
        let progress = crate::startup::StartupProgress::silent();
        let phase = progress.phase("Load strided test", None);
        unsafe {
            owner.allocate(&core, &phase).unwrap();
            load(&owner, &files, &core, &phase, 1, &[]).unwrap();
            let mut got_w0 = vec![0x5Au8; w0_bytes];
            owner
                .driver
                .check(
                    "cuMemcpyDtoH_v2",
                    (owner.driver.download)(
                        got_w0.as_mut_ptr().cast(),
                        owner.allocations["w0"].address,
                        w0_bytes,
                    ),
                )
                .unwrap();
            // Leading gap was zero-filled because w0 was not 100% covered by initializers.
            assert!(got_w0[..w0_gap].iter().all(|&b| b == 0));
            for r in 0..small_count {
                let expected = &blob[small_offset + r * small_stride..][..f0_len];
                assert_eq!(&got_w0[w0_gap + r * f0_len..][..f0_len], expected);
            }

            let mut got_w1 = vec![0x5Au8; w1_bytes];
            owner
                .driver
                .check(
                    "cuMemcpyDtoH_v2",
                    (owner.driver.download)(
                        got_w1.as_mut_ptr().cast(),
                        owner.allocations["w1"].address,
                        w1_bytes,
                    ),
                )
                .unwrap();
            for r in 0..small_count {
                let expected = &blob[small_offset + r * small_stride + f0_len..][..f1_len];
                assert_eq!(&got_w1[r * f1_len..][..f1_len], expected);
            }
            assert_eq!(
                &got_w1[small_count * f1_len..][..f3_len],
                &blob[large_offset + 4096..][..f3_len]
            );

            let got_h2 = std::slice::from_raw_parts(
                owner.allocations["h2"].address as *const u8,
                h2_bytes,
            );
            for r in 0..small_count {
                let expected = &blob[small_offset + r * small_stride + f0_len + f1_len..][..f2_len];
                assert_eq!(&got_h2[r * f2_len..][..f2_len], expected);
            }
            assert!(got_h2[small_count * f2_len..].iter().all(|&b| b == 0));
        }
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn staging_slot_count_caps_large_chunks_to_two_slots() {
        assert_eq!(staging_slot_count(4 << 20, 10), SLOTS);
        assert_eq!(staging_slot_count(8 << 20, 10), SLOTS);
        assert_eq!(staging_slot_count((8 << 20) + 4096, 10), 2);
        assert_eq!(staging_slot_count(16 << 20, 10), 2);
        assert_eq!(staging_slot_count(16 << 20, 1), 1);
        assert_eq!(staging_slot_count(4 << 20, 2), 2);
        assert_eq!(staging_slot_count(4 << 20, 0), 0);
    }

    #[test]
    fn strided_2d_and_3d_interleaved_shards_load_exact_bytes_into_mapped_host() {
        use super::super::format::{Allocation, Context, Graph, StridedField, StridedInitializer};
        use std::collections::HashMap;
        use std::path::PathBuf;

        struct PageAlignedBuf {
            storage: Vec<u8>,
            offset: usize,
            len: usize,
        }
        impl PageAlignedBuf {
            fn zeroed(len: usize) -> Self {
                assert_eq!(len % BLOCK, 0);
                let storage = vec![0u8; len + BLOCK];
                let raw = storage.as_ptr() as usize;
                let aligned = (raw + BLOCK - 1) & !(BLOCK - 1);
                Self {
                    storage,
                    offset: aligned - raw,
                    len,
                }
            }
            fn addr(&mut self) -> u64 {
                // SAFETY: `offset + len <= storage.len()`.
                unsafe { self.storage.as_mut_ptr().add(self.offset) as u64 }
            }
            fn as_slice(&self) -> &[u8] {
                &self.storage[self.offset..self.offset + self.len]
            }
        }

        struct MultiFiles {
            root: PathBuf,
            payloads: HashMap<String, PayloadFile>,
        }
        impl Files for MultiFiles {
            fn span<'a>(&self, core: &'a Core, key: &str) -> Result<&'a wire::Span> {
                core.resources
                    .get(key)
                    .ok_or_else(|| invalid(format!("missing resource {key}")))
            }
            fn source(&self, span: &wire::Span) -> Result<(&PayloadFile, u64)> {
                let payload = self
                    .payloads
                    .get(&span.filename)
                    .ok_or_else(|| invalid(format!("missing payload {}", span.filename)))?;
                Ok((payload, payload.start + span.offset))
            }
            fn read(&self, _core: &Core, _key: &str) -> Result<Vec<u8>> {
                unreachable!()
            }
            fn records<'a>(&'a self, _core: &Core, _key: &str) -> Result<RecordReader<'a>> {
                unreachable!()
            }
            fn path(&self) -> &std::path::Path {
                &self.root
            }
            fn source_index(&self, _span: &wire::Span) -> Result<usize> {
                Ok(0)
            }
            fn asset_path(&self, _span: &wire::Span) -> Result<PathBuf> {
                Ok(self.root.clone())
            }
            fn release_page_cache(&self) {}
            fn retained_files(&self) -> Result<Vec<Arc<File>>> {
                Ok(vec![])
            }
            fn direct_files(&self) -> Box<dyn Iterator<Item = Result<Arc<File>>> + '_> {
                Box::new(std::iter::empty())
            }
            fn validate(&self, _core: &Core) -> Result<()> {
                Ok(())
            }
            fn resource_reader<'a>(
                &'a self,
                _core: &Core,
                _key: &str,
            ) -> Result<Box<dyn std::io::Read + 'a>> {
                unreachable!()
            }
        }

        let pid = std::process::id();
        let path_2d = std::env::temp_dir().join(format!("helios-strided-cpu-2d-{pid}.bin"));
        let path_s0 = std::env::temp_dir().join(format!("helios-strided-cpu-s0-{pid}.bin"));
        let path_s1 = std::env::temp_dir().join(format!("helios-strided-cpu-s1-{pid}.bin"));
        let path_big = std::env::temp_dir().join(format!("helios-strided-cpu-big-{pid}.bin"));

        // 1) 2D strided payload: 4 records of 96 bytes (32-byte field A + 16-byte gap + 48-byte field B).
        let mut blob_2d = vec![0xAAu8; 4 * 96];
        for r in 0..4 {
            for i in 0..32 {
                blob_2d[r * 96 + i] = ((r * 19 + i + 1) & 0xff) as u8;
            }
            for i in 0..48 {
                blob_2d[r * 96 + 48 + i] = ((r * 29 + i + 7) & 0xff) as u8;
            }
        }
        std::fs::write(&path_2d, &blob_2d).unwrap();

        // 2) Two 3D interleaved column shards populating [4 experts, 8 rows, 64 bytes/row].
        //    Each shard stores 4 records of 8 rows * 32 bytes/row = 256 bytes/record.
        let mut blob_s0 = vec![0u8; 4 * 256];
        let mut blob_s1 = vec![0u8; 4 * 256];
        for e in 0..4 {
            for row in 0..8 {
                for b in 0..32 {
                    blob_s0[e * 256 + row * 32 + b] = ((e * 41 + row * 13 + b + 3) & 0xff) as u8;
                    blob_s1[e * 256 + row * 32 + b] =
                        ((e * 59 + row * 17 + b + 129) & 0xff) as u8;
                }
            }
        }
        std::fs::write(&path_s0, &blob_s0).unwrap();
        std::fs::write(&path_s1, &blob_s1).unwrap();

        // 3) Oversized 3D record (> MAX_STRIDED_WHOLE_RECORD) with trailing inner-stride gap
        //    so `inner_count * inner_source_stride > record_stride` on the final inner row.
        //    1 record of stride 16 MiB + 4 KiB; field at source_offset 0 has 6 inner rows of
        //    32 bytes at inner_source_stride 64 (last row ends at 5 * 64 + 32 = 352 <= stride).
        let big_stride = MAX_STRIDED_WHOLE_RECORD + 4096;
        let big_src_off = big_stride - (5 * 64 + 32);
        let mut blob_big = vec![0xCCu8; big_stride];
        for inner in 0..6 {
            for b in 0..32 {
                blob_big[big_src_off + inner * 64 + b] = ((inner * 31 + b + 5) & 0xff) as u8;
            }
        }
        std::fs::write(&path_big, &blob_big).unwrap();

        let mut payloads = HashMap::new();
        for (name, path, len) in [
            ("2d.bin", &path_2d, blob_2d.len()),
            ("s0.bin", &path_s0, blob_s0.len()),
            ("s1.bin", &path_s1, blob_s1.len()),
            ("big.bin", &path_big, blob_big.len()),
        ] {
            let file = Arc::new(File::open(path).unwrap());
            payloads.insert(name.to_string(), PayloadFile::new(file, 0, len as u64));
        }
        let files = MultiFiles {
            root: std::env::temp_dir(),
            payloads,
        };

        let mut buf_2d_a = PageAlignedBuf::zeroed(4096);
        let mut buf_2d_b = PageAlignedBuf::zeroed(4096);
        let mut buf_3d = PageAlignedBuf::zeroed(4096);
        let mut buf_big = PageAlignedBuf::zeroed(4096);

        let addr_2d_a = buf_2d_a.addr();
        let addr_2d_b = buf_2d_b.addr();
        let addr_3d = buf_3d.addr();
        let addr_big = buf_big.addr();

        let mut resources = HashMap::new();
        resources.insert(
            "strided/2d".into(),
            wire::Span {
                filename: "2d.bin".into(),
                offset: 0,
                nbytes: blob_2d.len() as u64,
            },
        );
        resources.insert(
            "strided/s0".into(),
            wire::Span {
                filename: "s0.bin".into(),
                offset: 0,
                nbytes: blob_s0.len() as u64,
            },
        );
        resources.insert(
            "strided/s1".into(),
            wire::Span {
                filename: "s1.bin".into(),
                offset: 0,
                nbytes: blob_s1.len() as u64,
            },
        );
        resources.insert(
            "strided/big".into(),
            wire::Span {
                filename: "big.bin".into(),
                offset: 0,
                nbytes: blob_big.len() as u64,
            },
        );

        let core = Core {
            resources,
            events: vec![],
            architecture: [12, 0],
            allocations: vec![
                Allocation {
                    name: "h2d_a".into(),
                    nbytes: 4096,
                    alignment: 4096,
                    file: None,
                    data_spans: vec![],
                    sources: vec![],
                    relocations: vec![],
                    address: Some(addr_2d_a),
                    memory: Memory::MappedHost,
                    sizing: None,
                },
                Allocation {
                    name: "h2d_b".into(),
                    nbytes: 4096,
                    alignment: 4096,
                    file: None,
                    data_spans: vec![],
                    sources: vec![],
                    relocations: vec![],
                    address: Some(addr_2d_b),
                    memory: Memory::MappedHost,
                    sizing: None,
                },
                Allocation {
                    name: "h3d".into(),
                    nbytes: 4096,
                    alignment: 4096,
                    file: None,
                    data_spans: vec![],
                    sources: vec![],
                    relocations: vec![],
                    address: Some(addr_3d),
                    memory: Memory::MappedHost,
                    sizing: None,
                },
                Allocation {
                    name: "hbig".into(),
                    nbytes: 4096,
                    alignment: 4096,
                    file: None,
                    data_spans: vec![],
                    sources: vec![],
                    relocations: vec![],
                    address: Some(addr_big),
                    memory: Memory::MappedHost,
                    sizing: None,
                },
            ],
            strided_initializers: vec![
                StridedInitializer {
                    resource: "strided/2d".into(),
                    offset: 0,
                    record_stride: 96,
                    record_count: 4,
                    fields: vec![
                        StridedField {
                            allocation: "h2d_a".into(),
                            destination_offset: 64,
                            destination_stride: 32,
                            source_offset: 0,
                            nbytes: 32,
                            inner_count: 1,
                            inner_source_stride: 0,
                            inner_destination_stride: 0,
                        },
                        StridedField {
                            allocation: "h2d_b".into(),
                            destination_offset: 0,
                            destination_stride: 64,
                            source_offset: 48,
                            nbytes: 48,
                            inner_count: 1,
                            inner_source_stride: 0,
                            inner_destination_stride: 0,
                        },
                    ],
                },
                StridedInitializer {
                    resource: "strided/s0".into(),
                    offset: 0,
                    record_stride: 256,
                    record_count: 4,
                    fields: vec![StridedField {
                        allocation: "h3d".into(),
                        destination_offset: 0,
                        destination_stride: 512,
                        source_offset: 0,
                        nbytes: 32,
                        inner_count: 8,
                        inner_source_stride: 32,
                        inner_destination_stride: 64,
                    }],
                },
                StridedInitializer {
                    resource: "strided/s1".into(),
                    offset: 0,
                    record_stride: 256,
                    record_count: 4,
                    fields: vec![StridedField {
                        allocation: "h3d".into(),
                        destination_offset: 32,
                        destination_stride: 512,
                        source_offset: 0,
                        nbytes: 32,
                        inner_count: 8,
                        inner_source_stride: 32,
                        inner_destination_stride: 64,
                    }],
                },
                StridedInitializer {
                    resource: "strided/big".into(),
                    offset: 0,
                    record_stride: big_stride,
                    record_count: 1,
                    fields: vec![StridedField {
                        allocation: "hbig".into(),
                        destination_offset: 128,
                        destination_stride: 6 * 128,
                        source_offset: big_src_off,
                        nbytes: 32,
                        inner_count: 6,
                        inner_source_stride: 64,
                        inner_destination_stride: 128,
                    }],
                },
            ],
            modules: vec![],
            functions: vec![],
            graphs: vec![Graph {
                name: "dummy".into(),
                flags: 0,
                resource: "dummy".into(),
                node_count: 1,
                edge_count: 0,
                functions: vec![],
                min_compute_sms: 0,
                max_cluster_size: 0,
            }],
            reservations: vec![],
            execution: None,
            context: Context::default(),
            external_extents: vec![],
        };
        core.validate().unwrap();
        assert_eq!(core.strided_destination_bytes("h3d"), 2048);

        let addrs: HashMap<&str, u64> = [
            ("h2d_a", addr_2d_a),
            ("h2d_b", addr_2d_b),
            ("h3d", addr_3d),
            ("hbig", addr_big),
        ]
        .into_iter()
        .collect();
        let chunks = plan_chunks(|name| addrs[name], &files, &core, 1).unwrap();
        // Strip-mined oversized record stays within CHUNK bytes rather than reading the 16 MiB slab.
        assert!(chunks.iter().all(|c| c.nbytes <= CHUNK));

        let peer_flagged: Vec<AtomicBool> = (0..core.allocations.len())
            .map(|_| AtomicBool::new(false))
            .collect();
        let max_buf = chunks.iter().map(|c| c.read_range().2).max().unwrap();
        let mut scratch = vec![0u8; max_buf];
        for chunk in &chunks {
            let bytes = chunk.read(&chunk.file, &mut scratch).unwrap();
            unsafe {
                apply_chunk_cpu(chunk, bytes, &[], &peer_flagged);
            }
        }

        // Verify 2D scatter output.
        let got_a = buf_2d_a.as_slice();
        assert!(got_a[..64].iter().all(|&b| b == 0));
        for r in 0..4 {
            assert_eq!(&got_a[64 + r * 32..][..32], &blob_2d[r * 96..][..32]);
        }
        let got_b = buf_2d_b.as_slice();
        for r in 0..4 {
            assert_eq!(&got_b[r * 64..][..48], &blob_2d[r * 96 + 48..][..48]);
            assert!(got_b[r * 64 + 48..][..16].iter().all(|&b| b == 0));
        }

        // Verify 3D interleaved column-sharded output: [4 experts, 8 rows, 64 bytes/row].
        let got_3d = buf_3d.as_slice();
        for e in 0..4 {
            for row in 0..8 {
                let row_dst = e * 512 + row * 64;
                assert_eq!(
                    &got_3d[row_dst..row_dst + 32],
                    &blob_s0[e * 256 + row * 32..][..32]
                );
                assert_eq!(
                    &got_3d[row_dst + 32..row_dst + 64],
                    &blob_s1[e * 256 + row * 32..][..32]
                );
            }
        }
        assert!(got_3d[2048..].iter().all(|&b| b == 0));

        // Verify strip-mined oversized 3D record output.
        let got_big = buf_big.as_slice();
        assert!(got_big[..128].iter().all(|&b| b == 0));
        for inner in 0..6 {
            let dst = 128 + inner * 128;
            assert_eq!(
                &got_big[dst..dst + 32],
                &blob_big[big_src_off + inner * 64..][..32]
            );
            assert!(got_big[dst + 32..dst + 128].iter().all(|&b| b == 0));
        }

        // Verify Copy2D descriptor construction invariants.
        let copy = strided_copy_2d(0x1000 as *const std::ffi::c_void, 64, 0x2000, 128, 32, 8);
        assert_eq!(copy.src_memory_type, CU_MEMORYTYPE_HOST);
        assert_eq!(copy.dst_memory_type, CU_MEMORYTYPE_DEVICE);
        assert_eq!(copy.src_x_in_bytes, 0);
        assert_eq!(copy.src_y, 0);
        assert_eq!(copy.dst_x_in_bytes, 0);
        assert_eq!(copy.dst_y, 0);
        assert_eq!(copy.src_pitch, 64);
        assert_eq!(copy.dst_pitch, 128);
        assert_eq!(copy.width_in_bytes, 32);
        assert_eq!(copy.height, 8);

        for path in [path_2d, path_s0, path_s1, path_big] {
            let _ = std::fs::remove_file(path);
        }
    }

    struct TempFileGuard(Vec<std::path::PathBuf>);
    impl Drop for TempFileGuard {
        fn drop(&mut self) {
            for path in &self.0 {
                let _ = std::fs::remove_file(path);
            }
        }
    }

    struct TestMultiFiles {
        root: std::path::PathBuf,
        payloads: std::collections::HashMap<String, PayloadFile>,
    }

    impl Files for TestMultiFiles {
        fn span<'a>(&self, core: &'a Core, key: &str) -> Result<&'a wire::Span> {
            core.resources
                .get(key)
                .ok_or_else(|| invalid(format!("missing resource {key}")))
        }
        fn source(&self, span: &wire::Span) -> Result<(&PayloadFile, u64)> {
            let payload = self
                .payloads
                .get(&span.filename)
                .ok_or_else(|| invalid(format!("missing payload {}", span.filename)))?;
            Ok((payload, payload.start + span.offset))
        }
        fn read(&self, _core: &Core, _key: &str) -> Result<Vec<u8>> {
            unreachable!()
        }
        fn records<'a>(&'a self, _core: &Core, _key: &str) -> Result<RecordReader<'a>> {
            unreachable!()
        }
        fn path(&self) -> &std::path::Path {
            &self.root
        }
        fn source_index(&self, _span: &wire::Span) -> Result<usize> {
            Ok(0)
        }
        fn asset_path(&self, _span: &wire::Span) -> Result<std::path::PathBuf> {
            Ok(self.root.clone())
        }
        fn release_page_cache(&self) {}
        fn retained_files(&self) -> Result<Vec<Arc<File>>> {
            Ok(vec![])
        }
        fn direct_files(&self) -> Box<dyn Iterator<Item = Result<Arc<File>>> + '_> {
            Box::new(std::iter::empty())
        }
        fn validate(&self, _core: &Core) -> Result<()> {
            Ok(())
        }
        fn resource_reader<'a>(
            &'a self,
            _core: &Core,
            _key: &str,
        ) -> Result<Box<dyn std::io::Read + 'a>> {
            unreachable!()
        }
    }

    fn cuda_driver_arch() -> (i32, i32) {
        let driver = Driver::load().unwrap();
        unsafe {
            driver.check("cuInit", (driver.init)(0)).unwrap();
            let mut dev = 0;
            driver.check("cuDeviceGet", (driver.device)(&mut dev, 0)).unwrap();
            let mut maj = 0;
            let mut min = 0;
            driver
                .check("cuDeviceGetAttribute", (driver.device_attribute)(&mut maj, 75, dev))
                .unwrap();
            driver
                .check("cuDeviceGetAttribute", (driver.device_attribute)(&mut min, 76, dev))
                .unwrap();
            (maj, min)
        }
    }

    #[test]
    fn strided_3d_cpu_strip_mining_covers_multi_batch_multi_record_wide_stride_and_wide_field_at_4_ranks() {
        use super::super::format::{Allocation, Context, Graph, StridedField, StridedInitializer};
        use std::collections::HashMap;

        // Under ranks = 4, chunk_bytes = ((4 MiB / 4) & !7) = 1 MiB.
        let ranks = 4usize;
        let chunk_bytes = ((CHUNK / ranks) & !7).max(8);
        assert_eq!(chunk_bytes, 1 << 20);

        let record_stride = MAX_STRIDED_WHOLE_RECORD + 4096;
        let record_count = 2usize;
        let total_len = record_stride * record_count;

        // Three distinct oversized-record fields inside the same 2-record slab:
        //  A) Batched inner strip-mining (`inner_count > inners_per_chunk`, `first_inner > 0`):
        //     inner_count = 10, inner_source_stride = 384 KiB (<= 1 MiB -> inners_per_chunk = 2 -> 5 batches/record),
        //     nbytes = 4 KiB. Spans 10 * 384 KiB = 3.75 MiB per record at source_offset 0.
        let a_src_off = 0usize;
        let a_inner_count = 10usize;
        let a_inner_src_stride = 384 * 1024usize;
        let a_nbytes = 4096usize;
        let a_inner_dst_stride = 8192usize;
        let a_dst_stride = a_inner_count * a_inner_dst_stride;

        //  B) Wide inner stride fallback (`inner_source_stride > chunk_bytes`, `nbytes <= chunk_bytes`):
        //     inner_count = 3, inner_source_stride = 1.5 MiB (> 1 MiB), nbytes = 8 KiB.
        //     At source_offset = 4 MiB -> ends at 4 MiB + 3 MiB + 8 KiB < 8 MiB.
        let b_src_off = 4 << 20;
        let b_inner_count = 3usize;
        let b_inner_src_stride = (3 << 19) + 4096; // 1.5 MiB + 4 KiB > 1 MiB
        let b_nbytes = 8192usize;
        let b_inner_dst_stride = 16384usize;
        let b_dst_stride = b_inner_count * b_inner_dst_stride;

        //  C) Wide field fallback (`field.nbytes > chunk_bytes`):
        //     inner_count = 2, nbytes = 1.5 MiB + 4 KiB (> 1 MiB), inner_source_stride = 2 MiB.
        //     At source_offset = 10 MiB -> ends at 10 MiB + 2 MiB + 1.5 MiB + 4 KiB < 14 MiB.
        let c_src_off = 10 << 20;
        let c_inner_count = 2usize;
        let c_nbytes = (3 << 19) + 4096;
        let c_inner_src_stride = 2 << 20;
        let c_inner_dst_stride = c_nbytes + 4096;
        let c_dst_stride = c_inner_count * c_inner_dst_stride;

        let mut blob = vec![0xD5u8; total_len];
        for r in 0..record_count {
            let rec = r * record_stride;
            for i in 0..a_inner_count {
                let start = rec + a_src_off + i * a_inner_src_stride;
                for k in 0..a_nbytes {
                    blob[start + k] = ((r * 73 + i * 19 + (k % 251) + 1) & 0xff) as u8;
                }
            }
            for i in 0..b_inner_count {
                let start = rec + b_src_off + i * b_inner_src_stride;
                for k in 0..b_nbytes {
                    blob[start + k] = ((r * 89 + i * 29 + (k % 241) + 2) & 0xff) as u8;
                }
            }
            for i in 0..c_inner_count {
                let start = rec + c_src_off + i * c_inner_src_stride;
                for k in 0..c_nbytes {
                    blob[start + k] = ((r * 97 + i * 43 + (k / 1024) + (k % 199) + 3) & 0xff) as u8;
                }
            }
        }

        let path = std::env::temp_dir().join(format!(
            "helios-strided-cpu-stripmine-4r-{}.bin",
            std::process::id()
        ));
        let _guard = TempFileGuard(vec![path.clone()]);
        std::fs::write(&path, &blob).unwrap();
        let file = Arc::new(File::open(&path).unwrap());

        let mut payloads = HashMap::new();
        payloads.insert(
            "big.bin".to_owned(),
            PayloadFile::new(file, 0, total_len as u64),
        );
        let files = TestMultiFiles {
            root: std::env::temp_dir(),
            payloads,
        };

        struct PageAlignedBuf {
            storage: Vec<u8>,
            offset: usize,
            len: usize,
        }
        impl PageAlignedBuf {
            fn zeroed(len: usize) -> Self {
                assert_eq!(len % BLOCK, 0);
                let storage = vec![0u8; len + BLOCK];
                let raw = storage.as_ptr() as usize;
                let aligned = (raw + BLOCK - 1) & !(BLOCK - 1);
                Self {
                    storage,
                    offset: aligned - raw,
                    len,
                }
            }
            fn addr(&mut self) -> u64 {
                unsafe { self.storage.as_mut_ptr().add(self.offset) as u64 }
            }
            fn len(&self) -> usize {
                self.len
            }
            fn as_slice(&self) -> &[u8] {
                &self.storage[self.offset..self.offset + self.len]
            }
        }

        let mut dst_a = PageAlignedBuf::zeroed(4096 + record_count * a_dst_stride);
        let mut dst_b = PageAlignedBuf::zeroed(4096 + record_count * b_dst_stride);
        let mut dst_c = PageAlignedBuf::zeroed(4096 + record_count * c_dst_stride);
        let addr_a = dst_a.addr();
        let addr_b = dst_b.addr();
        let addr_c = dst_c.addr();

        let mut resources = HashMap::new();
        resources.insert(
            "strided/big".into(),
            wire::Span {
                filename: "big.bin".into(),
                offset: 0,
                nbytes: total_len as u64,
            },
        );
        let core = Core {
            resources,
            events: vec![],
            architecture: [12, 0],
            allocations: vec![
                Allocation {
                    name: "a".into(),
                    nbytes: dst_a.len(),
                    alignment: 4096,
                    file: None,
                    data_spans: vec![],
                    sources: vec![],
                    relocations: vec![],
                    address: Some(addr_a),
                    memory: Memory::MappedHost,
                    sizing: None,
                },
                Allocation {
                    name: "b".into(),
                    nbytes: dst_b.len(),
                    alignment: 4096,
                    file: None,
                    data_spans: vec![],
                    sources: vec![],
                    relocations: vec![],
                    address: Some(addr_b),
                    memory: Memory::MappedHost,
                    sizing: None,
                },
                Allocation {
                    name: "c".into(),
                    nbytes: dst_c.len(),
                    alignment: 4096,
                    file: None,
                    data_spans: vec![],
                    sources: vec![],
                    relocations: vec![],
                    address: Some(addr_c),
                    memory: Memory::MappedHost,
                    sizing: None,
                },
            ],
            strided_initializers: vec![StridedInitializer {
                resource: "strided/big".into(),
                offset: 0,
                record_stride,
                record_count,
                fields: vec![
                    StridedField {
                        allocation: "a".into(),
                        destination_offset: 4096,
                        destination_stride: a_dst_stride,
                        source_offset: a_src_off,
                        nbytes: a_nbytes,
                        inner_count: a_inner_count,
                        inner_source_stride: a_inner_src_stride,
                        inner_destination_stride: a_inner_dst_stride,
                    },
                    StridedField {
                        allocation: "b".into(),
                        destination_offset: 4096,
                        destination_stride: b_dst_stride,
                        source_offset: b_src_off,
                        nbytes: b_nbytes,
                        inner_count: b_inner_count,
                        inner_source_stride: b_inner_src_stride,
                        inner_destination_stride: b_inner_dst_stride,
                    },
                    StridedField {
                        allocation: "c".into(),
                        destination_offset: 4096,
                        destination_stride: c_dst_stride,
                        source_offset: c_src_off,
                        nbytes: c_nbytes,
                        inner_count: c_inner_count,
                        inner_source_stride: c_inner_src_stride,
                        inner_destination_stride: c_inner_dst_stride,
                    },
                ],
            }],
            modules: vec![],
            functions: vec![],
            graphs: vec![Graph {
                name: "dummy".into(),
                flags: 0,
                resource: "dummy".into(),
                node_count: 1,
                edge_count: 0,
                functions: vec![],
                min_compute_sms: 0,
                max_cluster_size: 0,
            }],
            reservations: vec![],
            execution: None,
            context: Context::default(),
            external_extents: vec![],
        };
        core.validate().unwrap();

        let addrs: HashMap<&str, u64> = [("a", addr_a), ("b", addr_b), ("c", addr_c)]
            .into_iter()
            .collect();
        let chunks = plan_chunks(|name| addrs[name], &files, &core, ranks).unwrap();
        // Every strip-mined chunk must stay within chunk_bytes (1 MiB).
        assert!(chunks.iter().all(|c| c.nbytes <= chunk_bytes));
        // Field A must emit 2 records * 5 batched inner chunks = 10 Strided chunks.
        let strided_chunks = chunks
            .iter()
            .filter(|c| matches!(c.target, ChunkTarget::Strided { .. }))
            .count();
        assert_eq!(strided_chunks, 10);
        // Fields B (2*3*1 = 6) and C (2*2*2 = 8) must emit 14 Contiguous chunks.
        let contiguous_chunks = chunks
            .iter()
            .filter(|c| matches!(c.target, ChunkTarget::Contiguous { .. }))
            .count();
        assert_eq!(contiguous_chunks, 14);

        let peer_flagged: Vec<AtomicBool> = (0..core.allocations.len())
            .map(|_| AtomicBool::new(false))
            .collect();
        let max_buf = chunks.iter().map(|c| c.read_range().2).max().unwrap();
        let mut scratch = vec![0u8; max_buf];
        for chunk in &chunks {
            let bytes = chunk.read(&chunk.file, &mut scratch).unwrap();
            unsafe {
                apply_chunk_cpu(chunk, bytes, &[], &peer_flagged);
            }
        }

        // Verify A, B, and C outputs and untouched zero gaps.
        let dst_a = dst_a.as_slice();
        let dst_b = dst_b.as_slice();
        let dst_c = dst_c.as_slice();
        assert!(dst_a[..4096].iter().all(|&b| b == 0));
        assert!(dst_b[..4096].iter().all(|&b| b == 0));
        assert!(dst_c[..4096].iter().all(|&b| b == 0));
        for r in 0..record_count {
            let rec = r * record_stride;
            for i in 0..a_inner_count {
                let dst = 4096 + r * a_dst_stride + i * a_inner_dst_stride;
                let src = rec + a_src_off + i * a_inner_src_stride;
                assert_eq!(&dst_a[dst..dst + a_nbytes], &blob[src..src + a_nbytes]);
                assert!(dst_a[dst + a_nbytes..dst + a_inner_dst_stride].iter().all(|&b| b == 0));
            }
            for i in 0..b_inner_count {
                let dst = 4096 + r * b_dst_stride + i * b_inner_dst_stride;
                let src = rec + b_src_off + i * b_inner_src_stride;
                assert_eq!(&dst_b[dst..dst + b_nbytes], &blob[src..src + b_nbytes]);
                assert!(dst_b[dst + b_nbytes..dst + b_inner_dst_stride].iter().all(|&b| b == 0));
            }
            for i in 0..c_inner_count {
                let dst = 4096 + r * c_dst_stride + i * c_inner_dst_stride;
                let src = rec + c_src_off + i * c_inner_src_stride;
                assert_eq!(&dst_c[dst..dst + c_nbytes], &blob[src..src + c_nbytes]);
                assert!(dst_c[dst + c_nbytes..dst + c_inner_dst_stride].iter().all(|&b| b == 0));
            }
        }
    }

    #[test]
    fn strided_3d_interleaved_column_shards_cuda_unaligned_file_offset() {
        if std::env::var_os("FLARE_RUN_CUDA_TESTS").as_deref() != Some(std::ffi::OsStr::new("1")) {
            return;
        }
        use super::super::format::{Allocation, Context, Graph, StridedField, StridedInitializer};
        use std::collections::HashMap;

        let (major, minor) = cuda_driver_arch();
        let pid = std::process::id();
        let path_s0 = std::env::temp_dir().join(format!("helios-cuda-3d-s0-{pid}.bin"));
        let path_s1 = std::env::temp_dir().join(format!("helios-cuda-3d-s1-{pid}.bin"));
        let _guard = TempFileGuard(vec![path_s0.clone(), path_s1.clone()]);

        // Unaligned file offsets so `skip = file_offset % 4096` is nonzero for both shards.
        let s0_file_off = 137usize;
        let s1_file_off = 4096 + 513;
        let record_count = 6usize;
        let inner_count = 16usize;
        let col_nbytes = 64usize;
        let shard_inner_src_stride = 80usize; // includes 16B intra-row padding in source
        let shard_record_stride = inner_count * shard_inner_src_stride + 32; // extra tail pad
        let dst_row_stride = 128usize; // two 64B interleaved column shards per row
        let dst_record_stride = inner_count * dst_row_stride;
        let dst_gap = 256usize;
        let dst_total = dst_gap + record_count * dst_record_stride;

        let mut blob_s0 = vec![0xE1u8; s0_file_off + record_count * shard_record_stride];
        let mut blob_s1 = vec![0xE2u8; s1_file_off + record_count * shard_record_stride];
        for r in 0..record_count {
            for row in 0..inner_count {
                for b in 0..col_nbytes {
                    blob_s0[s0_file_off + r * shard_record_stride + row * shard_inner_src_stride + b] =
                        ((r * 41 + row * 13 + b + 5) & 0xff) as u8;
                    blob_s1[s1_file_off + r * shard_record_stride + row * shard_inner_src_stride + b] =
                        ((r * 59 + row * 17 + b + 131) & 0xff) as u8;
                }
            }
        }
        std::fs::write(&path_s0, &blob_s0).unwrap();
        std::fs::write(&path_s1, &blob_s1).unwrap();

        let mut payloads = HashMap::new();
        payloads.insert(
            "s0.bin".into(),
            PayloadFile::new(Arc::new(File::open(&path_s0).unwrap()), 0, blob_s0.len() as u64),
        );
        payloads.insert(
            "s1.bin".into(),
            PayloadFile::new(Arc::new(File::open(&path_s1).unwrap()), 0, blob_s1.len() as u64),
        );
        let files = TestMultiFiles {
            root: std::env::temp_dir(),
            payloads,
        };

        let mut resources = HashMap::new();
        resources.insert(
            "strided/s0".into(),
            wire::Span {
                filename: "s0.bin".into(),
                offset: s0_file_off as u64,
                nbytes: (record_count * shard_record_stride) as u64,
            },
        );
        resources.insert(
            "strided/s1".into(),
            wire::Span {
                filename: "s1.bin".into(),
                offset: s1_file_off as u64,
                nbytes: (record_count * shard_record_stride) as u64,
            },
        );
        let core = Core {
            resources,
            events: vec![],
            architecture: [major, minor],
            allocations: vec![Allocation {
                name: "w3d".into(),
                nbytes: dst_total,
                alignment: 256,
                file: None,
                data_spans: vec![],
                sources: vec![],
                relocations: vec![],
                address: None,
                memory: Memory::Device,
                sizing: None,
            }],
            strided_initializers: vec![
                StridedInitializer {
                    resource: "strided/s0".into(),
                    offset: 0,
                    record_stride: shard_record_stride,
                    record_count,
                    fields: vec![StridedField {
                        allocation: "w3d".into(),
                        destination_offset: dst_gap,
                        destination_stride: dst_record_stride,
                        source_offset: 0,
                        nbytes: col_nbytes,
                        inner_count,
                        inner_source_stride: shard_inner_src_stride,
                        inner_destination_stride: dst_row_stride,
                    }],
                },
                StridedInitializer {
                    resource: "strided/s1".into(),
                    offset: 0,
                    record_stride: shard_record_stride,
                    record_count,
                    fields: vec![StridedField {
                        allocation: "w3d".into(),
                        destination_offset: dst_gap + col_nbytes,
                        destination_stride: dst_record_stride,
                        source_offset: 0,
                        nbytes: col_nbytes,
                        inner_count,
                        inner_source_stride: shard_inner_src_stride,
                        inner_destination_stride: dst_row_stride,
                    }],
                },
            ],
            modules: vec![],
            functions: vec![],
            graphs: vec![Graph {
                name: "dummy".into(),
                flags: 0,
                resource: "dummy".into(),
                node_count: 1,
                edge_count: 0,
                functions: vec![],
                min_compute_sms: 0,
                max_cluster_size: 0,
            }],
            reservations: vec![],
            execution: None,
            context: Context::default(),
            external_extents: vec![],
        };
        core.validate().unwrap();

        let mut owner = unsafe { NativeResources::initialize(&core, 0).unwrap() };
        let progress = crate::startup::StartupProgress::silent();
        let phase = progress.phase("CUDA 3D interleaved shards", None);
        unsafe {
            owner.allocate(&core, &phase).unwrap();
            load(&owner, &files, &core, &phase, 1, &[]).unwrap();
            let mut got = vec![0x5Au8; dst_total];
            owner
                .driver
                .check(
                    "cuMemcpyDtoH_v2",
                    (owner.driver.download)(
                        got.as_mut_ptr().cast(),
                        owner.allocations["w3d"].address,
                        dst_total,
                    ),
                )
                .unwrap();
            assert!(got[..dst_gap].iter().all(|&b| b == 0));
            for r in 0..record_count {
                for row in 0..inner_count {
                    let row_dst = dst_gap + r * dst_record_stride + row * dst_row_stride;
                    let s0_src = s0_file_off + r * shard_record_stride + row * shard_inner_src_stride;
                    let s1_src = s1_file_off + r * shard_record_stride + row * shard_inner_src_stride;
                    assert_eq!(&got[row_dst..row_dst + col_nbytes], &blob_s0[s0_src..s0_src + col_nbytes]);
                    assert_eq!(
                        &got[row_dst + col_nbytes..row_dst + dst_row_stride],
                        &blob_s1[s1_src..s1_src + col_nbytes]
                    );
                }
            }
        }
    }

    #[test]
    fn strided_3d_oversized_record_cuda_exercises_batched_inner_and_wide_stride_fallbacks() {
        if std::env::var_os("FLARE_RUN_CUDA_TESTS").as_deref() != Some(std::ffi::OsStr::new("1")) {
            return;
        }
        use super::super::format::{Allocation, Context, Graph, StridedField, StridedInitializer};
        use std::collections::HashMap;

        let (major, minor) = cuda_driver_arch();
        let pid = std::process::id();
        let path = std::env::temp_dir().join(format!("helios-cuda-3d-oversized-{pid}.bin"));
        let _guard = TempFileGuard(vec![path.clone()]);

        // ranks = 4 -> chunk_bytes = 1 MiB.
        let ranks = 4usize;
        let record_stride = MAX_STRIDED_WHOLE_RECORD + 4096;
        let record_count = 2usize;
        let lead_unaligned = 257usize;
        let total_len = lead_unaligned + record_stride * record_count;

        // Field 0: batched inner strip-mining (`first_inner > 0`), 10 inner rows at 384 KiB stride (<= 1 MiB).
        let f0_src_off = 0usize;
        let f0_inner_count = 10usize;
        let f0_inner_src_stride = 384 * 1024usize;
        let f0_nbytes = 4096usize;
        let f0_inner_dst_stride = 8192usize;
        let f0_dst_stride = f0_inner_count * f0_inner_dst_stride;

        // Field 1: wide inner stride fallback (`inner_source_stride > chunk_bytes`), 3 inner rows at 1.5 MiB stride.
        let f1_src_off = 5 << 20;
        let f1_inner_count = 3usize;
        let f1_inner_src_stride = (3 << 19) + 4096;
        let f1_nbytes = 8192usize;
        let f1_inner_dst_stride = 16384usize;
        let f1_dst_stride = f1_inner_count * f1_inner_dst_stride;

        let mut blob = vec![0xB4u8; total_len];
        for r in 0..record_count {
            let rec = lead_unaligned + r * record_stride;
            for i in 0..f0_inner_count {
                let start = rec + f0_src_off + i * f0_inner_src_stride;
                for k in 0..f0_nbytes {
                    blob[start + k] = ((r * 67 + i * 23 + (k % 239) + 11) & 0xff) as u8;
                }
            }
            for i in 0..f1_inner_count {
                let start = rec + f1_src_off + i * f1_inner_src_stride;
                for k in 0..f1_nbytes {
                    blob[start + k] = ((r * 83 + i * 37 + (k % 229) + 19) & 0xff) as u8;
                }
            }
        }
        std::fs::write(&path, &blob).unwrap();

        let mut payloads = HashMap::new();
        payloads.insert(
            "big.bin".into(),
            PayloadFile::new(Arc::new(File::open(&path).unwrap()), 0, blob.len() as u64),
        );
        let files = TestMultiFiles {
            root: std::env::temp_dir(),
            payloads,
        };

        let w0_bytes = 256 + record_count * f0_dst_stride;
        let w1_bytes = 256 + record_count * f1_dst_stride;
        let mut resources = HashMap::new();
        resources.insert(
            "strided/big".into(),
            wire::Span {
                filename: "big.bin".into(),
                offset: lead_unaligned as u64,
                nbytes: (record_stride * record_count) as u64,
            },
        );
        let core = Core {
            resources,
            events: vec![],
            architecture: [major, minor],
            allocations: vec![
                Allocation {
                    name: "w_batched".into(),
                    nbytes: w0_bytes,
                    alignment: 256,
                    file: None,
                    data_spans: vec![],
                    sources: vec![],
                    relocations: vec![],
                    address: None,
                    memory: Memory::Device,
                    sizing: None,
                },
                Allocation {
                    name: "w_wide".into(),
                    nbytes: w1_bytes,
                    alignment: 256,
                    file: None,
                    data_spans: vec![],
                    sources: vec![],
                    relocations: vec![],
                    address: None,
                    memory: Memory::Device,
                    sizing: None,
                },
            ],
            strided_initializers: vec![StridedInitializer {
                resource: "strided/big".into(),
                offset: 0,
                record_stride,
                record_count,
                fields: vec![
                    StridedField {
                        allocation: "w_batched".into(),
                        destination_offset: 256,
                        destination_stride: f0_dst_stride,
                        source_offset: f0_src_off,
                        nbytes: f0_nbytes,
                        inner_count: f0_inner_count,
                        inner_source_stride: f0_inner_src_stride,
                        inner_destination_stride: f0_inner_dst_stride,
                    },
                    StridedField {
                        allocation: "w_wide".into(),
                        destination_offset: 256,
                        destination_stride: f1_dst_stride,
                        source_offset: f1_src_off,
                        nbytes: f1_nbytes,
                        inner_count: f1_inner_count,
                        inner_source_stride: f1_inner_src_stride,
                        inner_destination_stride: f1_inner_dst_stride,
                    },
                ],
            }],
            modules: vec![],
            functions: vec![],
            graphs: vec![Graph {
                name: "dummy".into(),
                flags: 0,
                resource: "dummy".into(),
                node_count: 1,
                edge_count: 0,
                functions: vec![],
                min_compute_sms: 0,
                max_cluster_size: 0,
            }],
            reservations: vec![],
            execution: None,
            context: Context::default(),
            external_extents: vec![],
        };
        core.validate().unwrap();

        let mut owner = unsafe { NativeResources::initialize(&core, 0).unwrap() };
        let progress = crate::startup::StartupProgress::silent();
        let phase = progress.phase("CUDA 3D oversized strip-mining", None);
        unsafe {
            owner.allocate(&core, &phase).unwrap();
            load(&owner, &files, &core, &phase, ranks, &[]).unwrap();

            let mut got_w0 = vec![0x5Au8; w0_bytes];
            owner
                .driver
                .check(
                    "cuMemcpyDtoH_v2",
                    (owner.driver.download)(
                        got_w0.as_mut_ptr().cast(),
                        owner.allocations["w_batched"].address,
                        w0_bytes,
                    ),
                )
                .unwrap();
            assert!(got_w0[..256].iter().all(|&b| b == 0));
            for r in 0..record_count {
                let rec = lead_unaligned + r * record_stride;
                for i in 0..f0_inner_count {
                    let dst = 256 + r * f0_dst_stride + i * f0_inner_dst_stride;
                    let src = rec + f0_src_off + i * f0_inner_src_stride;
                    assert_eq!(&got_w0[dst..dst + f0_nbytes], &blob[src..src + f0_nbytes]);
                    assert!(
                        got_w0[dst + f0_nbytes..dst + f0_inner_dst_stride]
                            .iter()
                            .all(|&b| b == 0)
                    );
                }
            }

            let mut got_w1 = vec![0x5Au8; w1_bytes];
            owner
                .driver
                .check(
                    "cuMemcpyDtoH_v2",
                    (owner.driver.download)(
                        got_w1.as_mut_ptr().cast(),
                        owner.allocations["w_wide"].address,
                        w1_bytes,
                    ),
                )
                .unwrap();
            assert!(got_w1[..256].iter().all(|&b| b == 0));
            for r in 0..record_count {
                let rec = lead_unaligned + r * record_stride;
                for i in 0..f1_inner_count {
                    let dst = 256 + r * f1_dst_stride + i * f1_inner_dst_stride;
                    let src = rec + f1_src_off + i * f1_inner_src_stride;
                    assert_eq!(&got_w1[dst..dst + f1_nbytes], &blob[src..src + f1_nbytes]);
                    assert!(
                        got_w1[dst + f1_nbytes..dst + f1_inner_dst_stride]
                            .iter()
                            .all(|&b| b == 0)
                    );
                }
            }
        }
    }

    #[test]
    fn strided_3d_mixed_device_and_mapped_host_cuda_recycles_staging_slots_across_ranks() {
        if std::env::var_os("FLARE_RUN_CUDA_TESTS").as_deref() != Some(std::ffi::OsStr::new("1")) {
            return;
        }
        use super::super::format::{Allocation, Context, Graph, StridedField, StridedInitializer};
        use std::collections::HashMap;

        let (major, minor) = cuda_driver_arch();
        let pid = std::process::id();
        let path = std::env::temp_dir().join(format!("helios-cuda-3d-mixed-{pid}.bin"));
        let _guard = TempFileGuard(vec![path.clone()]);

        // ranks = 4 -> chunk_bytes = 1 MiB.
        // record_stride = 600 KiB -> records_per_chunk = 1 -> 8 records produce 8 chunks (> SLOTS = 4),
        // exercising full staging-slot recycling across both Device and MappedHost fields in one 3D initializer.
        let ranks = 4usize;
        let record_count = 8usize;
        let inner_count = 4usize;
        let dev_nbytes = 64 * 1024usize;
        let dev_inner_src_stride = 100 * 1024usize;
        let dev_inner_dst_stride = 80 * 1024usize;
        let dev_dst_stride = inner_count * dev_inner_dst_stride;

        let host_src_off = 400 * 1024usize;
        let host_nbytes = 32 * 1024usize;
        let host_inner_src_stride = 48 * 1024usize;
        let host_inner_dst_stride = 40 * 1024usize;
        let host_dst_stride = inner_count * host_inner_dst_stride;
        let record_stride = 600 * 1024usize;
        let lead = 77usize;

        let mut blob = vec![0xA3u8; lead + record_count * record_stride];
        for r in 0..record_count {
            let rec = lead + r * record_stride;
            for i in 0..inner_count {
                let d_start = rec + i * dev_inner_src_stride;
                for k in 0..dev_nbytes {
                    blob[d_start + k] = ((r * 31 + i * 7 + (k / 512) + (k % 211) + 1) & 0xff) as u8;
                }
                let h_start = rec + host_src_off + i * host_inner_src_stride;
                for k in 0..host_nbytes {
                    blob[h_start + k] = ((r * 47 + i * 11 + (k / 512) + (k % 197) + 9) & 0xff) as u8;
                }
            }
        }
        std::fs::write(&path, &blob).unwrap();

        let mut payloads = HashMap::new();
        payloads.insert(
            "mixed.bin".into(),
            PayloadFile::new(Arc::new(File::open(&path).unwrap()), 0, blob.len() as u64),
        );
        let files = TestMultiFiles {
            root: std::env::temp_dir(),
            payloads,
        };

        let dev_bytes = 256 + record_count * dev_dst_stride;
        let host_bytes = (4096 + record_count * host_dst_stride).next_multiple_of(4096);
        let mut resources = HashMap::new();
        resources.insert(
            "strided/mixed".into(),
            wire::Span {
                filename: "mixed.bin".into(),
                offset: lead as u64,
                nbytes: (record_count * record_stride) as u64,
            },
        );
        let core = Core {
            resources,
            events: vec![],
            architecture: [major, minor],
            allocations: vec![
                Allocation {
                    name: "dev3d".into(),
                    nbytes: dev_bytes,
                    alignment: 256,
                    file: None,
                    data_spans: vec![],
                    sources: vec![],
                    relocations: vec![],
                    address: None,
                    memory: Memory::Device,
                    sizing: None,
                },
                Allocation {
                    name: "host3d".into(),
                    nbytes: host_bytes,
                    alignment: 4096,
                    file: None,
                    data_spans: vec![],
                    sources: vec![],
                    relocations: vec![],
                    address: Some(0x1001_0000_0000),
                    memory: Memory::MappedHost,
                    sizing: None,
                },
            ],
            strided_initializers: vec![StridedInitializer {
                resource: "strided/mixed".into(),
                offset: 0,
                record_stride,
                record_count,
                fields: vec![
                    StridedField {
                        allocation: "dev3d".into(),
                        destination_offset: 256,
                        destination_stride: dev_dst_stride,
                        source_offset: 0,
                        nbytes: dev_nbytes,
                        inner_count,
                        inner_source_stride: dev_inner_src_stride,
                        inner_destination_stride: dev_inner_dst_stride,
                    },
                    StridedField {
                        allocation: "host3d".into(),
                        destination_offset: 4096,
                        destination_stride: host_dst_stride,
                        source_offset: host_src_off,
                        nbytes: host_nbytes,
                        inner_count,
                        inner_source_stride: host_inner_src_stride,
                        inner_destination_stride: host_inner_dst_stride,
                    },
                ],
            }],
            modules: vec![],
            functions: vec![],
            graphs: vec![Graph {
                name: "dummy".into(),
                flags: 0,
                resource: "dummy".into(),
                node_count: 1,
                edge_count: 0,
                functions: vec![],
                min_compute_sms: 0,
                max_cluster_size: 0,
            }],
            reservations: vec![],
            execution: None,
            context: Context::default(),
            external_extents: vec![],
        };
        core.validate().unwrap();

        let planned = plan_chunks(|_| 0, &files, &core, ranks).unwrap();
        assert!(
            planned.len() > SLOTS,
            "expected chunks.len() > SLOTS ({SLOTS}), got {}",
            planned.len()
        );

        let mut owner = unsafe { NativeResources::initialize(&core, 0).unwrap() };
        let progress = crate::startup::StartupProgress::silent();
        let phase = progress.phase("CUDA 3D mixed Device+MappedHost", None);
        unsafe {
            owner.allocate(&core, &phase).unwrap();
            load(&owner, &files, &core, &phase, ranks, &[]).unwrap();

            let mut got_dev = vec![0x5Au8; dev_bytes];
            owner
                .driver
                .check(
                    "cuMemcpyDtoH_v2",
                    (owner.driver.download)(
                        got_dev.as_mut_ptr().cast(),
                        owner.allocations["dev3d"].address,
                        dev_bytes,
                    ),
                )
                .unwrap();
            assert!(got_dev[..256].iter().all(|&b| b == 0));

            let got_host = std::slice::from_raw_parts(
                owner.allocations["host3d"].address as *const u8,
                host_bytes,
            );
            assert!(got_host[..4096].iter().all(|&b| b == 0));

            for r in 0..record_count {
                let rec = lead + r * record_stride;
                for i in 0..inner_count {
                    let d_dst = 256 + r * dev_dst_stride + i * dev_inner_dst_stride;
                    let d_src = rec + i * dev_inner_src_stride;
                    assert_eq!(&got_dev[d_dst..d_dst + dev_nbytes], &blob[d_src..d_src + dev_nbytes]);
                    assert!(
                        got_dev[d_dst + dev_nbytes..d_dst + dev_inner_dst_stride]
                            .iter()
                            .all(|&b| b == 0)
                    );

                    let h_dst = 4096 + r * host_dst_stride + i * host_inner_dst_stride;
                    let h_src = rec + host_src_off + i * host_inner_src_stride;
                    assert_eq!(&got_host[h_dst..h_dst + host_nbytes], &blob[h_src..h_src + host_nbytes]);
                    assert!(
                        got_host[h_dst + host_nbytes..h_dst + host_inner_dst_stride]
                            .iter()
                            .all(|&b| b == 0)
                    );
                }
            }
        }
    }
}
