# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Adapt b12x's exact routed reads to an owned network checkpoint source."""

from array import array
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, suppress
import ctypes
import errno
import os
import time

from b12x.loader import DirectWeightSession, TensorRange

from .checkpoint_source import BLOCK_BYTES, HeldFile, row_extent, tensor_dtype

_MFD_CLOEXEC = 1


def _create_memfd(name: str) -> int:
    """Create an anonymous close-on-exec memory descriptor, falling back to libc.

    Standalone Linux Python builds (such as uv-managed python-build-standalone
    interpreters built against pre-2.27 glibc headers) omit ``os.memfd_create``
    and ``os.MFD_CLOEXEC`` even when the running kernel and C library provide
    ``memfd_create(2)``.
    """
    memfd_create = getattr(os, "memfd_create", None)
    mfd_cloexec = getattr(os, "MFD_CLOEXEC", None)
    if memfd_create is not None and mfd_cloexec is not None:
        return memfd_create(name, mfd_cloexec)
    libc = ctypes.CDLL(None, use_errno=True)
    native = getattr(libc, "memfd_create", None)
    if native is None:
        raise OSError(errno.ENOSYS, os.strerror(errno.ENOSYS), name)
    native.argtypes = (ctypes.c_char_p, ctypes.c_uint)
    native.restype = ctypes.c_int
    fd = native(os.fsencode(name), _MFD_CLOEXEC)
    if fd < 0:
        code = ctypes.get_errno()
        raise OSError(code, os.strerror(code), name)
    return fd


def _validate_routed_geometry(offset, width, rows, source_stride, destination, destination_stride, expand):
    """Validate signed bounds, expansion parity, and intra-record destination layout."""
    if any(type(value) is not int or value < 0 or value >= 1 << 63
           for value in (offset, width, rows, source_stride, destination, destination_stride)):
        raise ValueError("invalid routed checkpoint geometry")
    if rows < 1 or expand not in (0, 1) or (expand and width % 2):
        raise ValueError("invalid routed checkpoint expansion")
    if (offset + (rows - 1) * source_stride + width >= 1 << 63 or
            destination + (rows - 1) * destination_stride + width * (1 + expand) >= 1 << 63):
        raise ValueError("routed checkpoint extent overflows signed bounds")
    if rows > 1 and destination_stride < width * (1 + expand):
        raise ValueError("routed checkpoint destinations overlap")


def chunks(offset, width, rows, source_stride, destination, destination_stride, expand):
    """Partition rows without transferring source gaps or changing destination offsets."""
    _validate_routed_geometry(offset, width, rows, source_stride, destination, destination_stride, expand)
    for column in range(0, width, BLOCK_BYTES):
        take = min(BLOCK_BYTES, width - column)
        count = 0
        while count < rows:
            capacity = min(BLOCK_BYTES // take,
                           (BLOCK_BYTES - take) // source_stride + 1 if source_stride else rows)
            batch = min(rows - count, capacity)
            yield (offset + count * source_stride + column, take, batch, source_stride,
                   destination + count * destination_stride + column * (1 + expand), destination_stride)
            count += batch


def destinations_overlap(left, right):
    """Intersect routed row bytes without treating strided holes as writes."""
    a, aw, ac, ast = left
    b, bw, bc, bst = right
    i = j = 0
    while i < ac and j < bc:
        start_a, start_b = a + i * ast, b + j * bst
        if start_a + aw <= start_b:
            if not ast:
                return False
            i = max(i + 1, (start_b - a - aw) // ast + 1)
        elif start_b + bw <= start_a:
            if not bst:
                return False
            j = max(j + 1, (start_a - b - bw) // bst + 1)
        else:
            return True
    return False


class RemoteWeightSession(DirectWeightSession):
    """Keep b12x routing and native copies while replacing only checkpoint reads.

    Source IDs identify authenticated files in rank zero's catalog. Admitted local
    safetensors shards are opened with session-private O_DIRECT descriptors and read
    through b12x's native batch reader with before/after identity checks; all other
    shards stream through bounded memory-backed buffers private to this session.
    """

    def __init__(self, source, manifest, *, device, io_threads=None):
        local_files = getattr(source, "local_files", None) or {}
        names = tuple(source.name(manifest.snapshot / shard.path) for shard in manifest.shards)
        has_local = any(name in local_files for name in names)
        threads = (8 if has_local else 1) if io_threads is None else io_threads
        super().__init__(device=device, io_threads=threads, read_mode="bounce")
        self.source, self.checkpoint = source, manifest
        self.names = names
        self.ids = {name: index for index, name in enumerate(self.names)}
        self.shards = {name: shard.path for name, shard in zip(self.names, manifest.shards, strict=True)}
        self.local_fds = {}
        self.buffer_write = None
        self.buffer_read = None
        self._closed = False
        self._executor = None
        self._executor_workers = 0
        self._reuse_executor = True
        needs_remote_staging = any(name not in local_files for name in self.names)
        try:
            if needs_remote_staging:
                self._open_staging_buffers()
            for identifier, name in enumerate(self.names):
                admitted = local_files.get(name)
                if admitted is None:
                    continue
                fd = os.open(
                    admitted.path,
                    os.O_RDONLY | os.O_DIRECT | os.O_CLOEXEC | getattr(os, "O_NONBLOCK", 0),
                )
                try:
                    held = HeldFile(admitted.path, fd, admitted.identity, name)
                    held.validate()
                except BaseException:
                    os.close(fd)
                    raise
                self.local_fds[identifier] = held
        except BaseException:
            try:
                try:
                    self._close_local_fds()
                finally:
                    with suppress(OSError):
                        self._close_staging_buffers()
            finally:
                super()._close()
            raise

    def _open_staging_buffers(self):
        if self.buffer_read is not None and self.buffer_write is not None:
            return
        write_fd = _create_memfd("flare-checkpoint-read")
        try:
            # Keep b12x's bounded bounce reader without writing every network block to NVMe.
            read_fd = os.open(f"/proc/self/fd/{write_fd}", os.O_RDONLY | os.O_DIRECT | os.O_CLOEXEC)
        except BaseException:
            with suppress(OSError):
                os.close(write_fd)
            raise
        self.buffer_write = write_fd
        self.buffer_read = read_fd

    def manifest(self, path):
        name = self.source.name(path)
        identifier = self.ids[name]
        return [TensorRange(tensor.name, identifier, tensor.offset, tensor.nbytes,
                            tensor.shape, tensor_dtype(tensor.dtype))
                for tensor in self.checkpoint.tensors.values() if tensor.shard == self.shards[name]]

    def _metadata_values(self, entries):
        import math
        import torch

        values = {}
        def requests():
            for entry in entries:
                self.metadata_bytes += entry.nbytes
                if self.metadata_bytes > 64 << 20:
                    raise ValueError("declared metadata spans exceed the 64 MiB session budget")
                if not entry.nbytes:
                    yield None, (entry, True)
                for offset in range(0, entry.nbytes, BLOCK_BYTES):
                    count = min(BLOCK_BYTES, entry.nbytes - offset)
                    yield ((self.names[entry.fd], entry.offset + offset, count),
                           (entry, offset + count == entry.nbytes))
        content = bytearray()
        with closing(self._prefetch(requests())) as received:
            for (entry, last), block in received:
                if block is not None:
                    content.extend(block)
                if last:
                    values[entry.name] = (torch.frombuffer(content, dtype=entry.dtype, count=math.prod(entry.shape))
                                          .reshape(entry.shape) if entry.nbytes
                                          else torch.empty(entry.shape, dtype=entry.dtype))
                    content = bytearray()
        return values

    def _execute(self, records):
        if getattr(self, "_closed", False):
            raise RuntimeError("checkpoint weight session is already closed")
        if getattr(self.source, "finished", False):
            raise RuntimeError("checkpoint reader has already drained")
        if len(records) % 8:
            raise ValueError("invalid b12x checkpoint descriptor size")
        destinations = []
        for index in range(0, len(records), 8):
            identifier, offset, width, pointer, transform, rows, source_stride, stride = records[index:index + 8]
            if transform not in (0, 1, 2) or rows < 1:
                raise ValueError("unsupported b12x checkpoint transform")
            if transform == 2:
                if any(type(value) is not int or value < 0 or value >= 1 << 63
                       for value in (width, rows, pointer, stride)):
                    raise ValueError("invalid routed checkpoint geometry")
                if pointer + (rows - 1) * stride + width >= 1 << 63:
                    raise ValueError("routed checkpoint extent overflows signed bounds")
                if width:
                    if rows > 1 and stride < width:
                        raise ValueError("routed checkpoint destinations overlap")
                    destinations.append((pointer, width, rows, stride))
                continue
            _validate_routed_geometry(offset, width, rows, source_stride, pointer, stride, transform)
            if type(identifier) is not int or identifier < 0 or identifier >= len(self.names):
                raise ValueError("unknown remote checkpoint source ID")
            size = self.source.files[self.names[identifier]]["bytes"]
            if offset + (rows - 1) * source_stride + width > size:
                raise ValueError("routed checkpoint view exceeds its source file")
            if width:
                destinations.append((pointer, width * (1 + transform), rows, stride))
        destinations.sort()
        for index, previous in enumerate(destinations):
            end = previous[0] + previous[1] + (previous[2] - 1) * previous[3]
            for following in destinations[index + 1:]:
                if following[0] >= end:
                    break
                if destinations_overlap(previous, following):
                    raise ValueError("overlapping checkpoint destinations require an explicit dependency")
        local_fds = getattr(self, "local_fds", None) or {}
        local_records = array("Q")
        local_ids = set()
        local_bytes = 0
        local_count = 0
        remote_indices = []
        for index in range(0, len(records), 8):
            identifier, offset, width, pointer, transform, rows, source_stride, destination_stride = records[index:index + 8]
            if transform != 2 and identifier in local_fds:
                if width == 0:
                    continue
                held = local_fds[identifier]
                local_ids.add(identifier)
                local_bytes += width * rows
                local_count += 1
                local_records.extend((held.descriptor, offset, width, pointer, transform, rows,
                                      source_stride, destination_stride))
            else:
                remote_indices.append(index)

        if any(records[index + 4] != 2 for index in remote_indices) and getattr(self, "buffer_read", None) is None:
            self._open_staging_buffers()

        if local_records:
            for identifier in sorted(local_ids):
                local_fds[identifier].validate()
            started = time.monotonic()
            super()._execute(local_records)
            finished = time.monotonic()
            for identifier in sorted(local_ids):
                local_fds[identifier].validate()
            self.source.record_local_read(local_bytes, requests=local_count, started=started, finished=finished)

        if not remote_indices:
            return

        def requests():
            for index in remote_indices:
                identifier, offset, width, pointer, transform, rows, source_stride, destination_stride = records[index:index + 8]
                if transform == 2:
                    # These records name owned CPU scalar storage, not a checkpoint source ID.
                    yield None, array("Q", records[index:index + 8])
                    continue
                name = self.names[identifier]
                for start, count, batch, stride, target, target_stride in chunks(
                        offset, width, rows, source_stride, pointer, destination_stride, transform):
                    row_extent(self.source.files[name]["bytes"], start, count, batch, stride)
                    yield ((name, start, count, batch, stride),
                           array("Q", (self.buffer_read, 0, count, target, transform, batch, count, target_stride)))

        with closing(self._prefetch(requests())) as received:
            for record, content in received:
                if content is None:
                    super()._execute(record)
                    continue
                os.ftruncate(self.buffer_write, len(content))
                view = memoryview(content)
                written = 0
                while written < len(view):
                    size = os.pwrite(self.buffer_write, view[written:], written)
                    if size <= 0:
                        raise OSError("checkpoint transfer buffer write did not advance")
                    written += size
                # The synchronous native reader owns all destination and buffer access until it returns.
                super()._execute(record)

    def _acquire_executor(self, workers):
        if getattr(self, "_reuse_executor", False):
            existing = getattr(self, "_executor", None)
            if existing is None or getattr(self, "_executor_workers", 0) != workers:
                self._release_executor()
                self._executor = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="flare-checkpoint-read")
                self._executor_workers = workers
            return self._executor, False
        return ThreadPoolExecutor(max_workers=workers, thread_name_prefix="flare-checkpoint-read"), True

    def _release_executor(self, *, cancel_futures=False):
        executor = getattr(self, "_executor", None)
        self._executor = None
        self._executor_workers = 0
        if executor is not None:
            executor.shutdown(wait=True, cancel_futures=cancel_futures)

    def _prefetch(self, requests):
        """Hold at most one bounded read per channel; native destination writes stay serial."""
        workers = self.source.streams
        if workers == 1:
            for request, record in requests:
                yield record, None if request is None else self.source.read(*request)
            return
        pending = deque()
        executor, owns_executor = self._acquire_executor(workers)
        try:
            exhausted = False
            while pending or not exhausted:
                while len(pending) < workers and not exhausted:
                    item = next(requests, None)
                    if item is None:
                        exhausted = True
                    else:
                        request, record = item
                        pending.append((record, None if request is None else executor.submit(self.source.read, *request)))
                if pending:
                    record, future = pending[0]
                    content = None if future is None else future.result()
                    yield record, content
                    # Retain the slot through the synchronous GPU copy before replacing its buffer.
                    pending.popleft()
                    del content, future
        finally:
            if pending:
                self.source.abort_reads()
                if not owns_executor and getattr(self, "_executor", None) is executor:
                    self._executor = None
                    self._executor_workers = 0
                    owns_executor = True
            if owns_executor:
                executor.shutdown(wait=True, cancel_futures=bool(pending))

    def stats(self, *, flush=True):
        result = super().stats(flush=flush)
        result["remote_source"] = self.source.report()
        return result

    def _close_local_fds(self):
        local_fds = getattr(self, "local_fds", None)
        if not local_fds:
            return
        for held in local_fds.values():
            try:
                os.close(held.descriptor)
            except OSError:
                pass
        local_fds.clear()

    def _close_staging_buffers(self):
        buffer_read = getattr(self, "buffer_read", None)
        buffer_write = getattr(self, "buffer_write", None)
        self.buffer_read = None
        self.buffer_write = None
        try:
            if buffer_read is not None:
                os.close(buffer_read)
        finally:
            if buffer_write is not None:
                os.close(buffer_write)

    def _close(self):
        self._closed = True
        try:
            self._reuse_executor = False
            self._release_executor()
            super()._close()
        finally:
            try:
                self._close_local_fds()
            finally:
                self._close_staging_buffers()
