# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Trace and compile prepared forwards in workers without model storage."""

import multiprocessing
import os
import queue
import threading
from concurrent.futures import Future, ProcessPoolExecutor
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass

import torch

from ignition import runtime_patches

from . import host_memory
from .compilation import _OPTIONS, _compile_options, _defer_full_collection
from .host_memory import cpu_workers, device_memory_info

# Device memory one compiler worker can hold: its CUDA context plus Inductor's constant folding.
_WORKER_DEVICE_BYTES = 2 << 30
# A discrete GPU's worker holds only device memory, about 0.7 GiB for Kimi K3's 93-layer forwards.
_DISCRETE_WORKER_DEVICE_BYTES = 1 << 30
_WORKER_DEVICE_BYTES_OVERRIDE: ContextVar[int | None] = ContextVar(
    "flare_worker_device_bytes_override", default=None
)
_IN_PROCESS_COMPILE_OVERRIDE: ContextVar[bool | None] = ContextVar(
    "flare_in_process_compile_override", default=None
)
# Linux integrated SoCs with <= 16 GiB DRAM: measured 120 MiB CUDA context and 930 MiB MemAvailable
# delta (1000 MiB VmHWM) for one spawned Inductor worker on 8 GiB Orin Nano. Concurrent workers
# require 2 GiB each (total shared DRAM, including device storage); the single-worker floor admits
# one worker down to 256 MiB free beyond headroom, relying on swap or page reclamation on tight
# 8 GiB exports such as Gemma 4 E4B (~520 MiB free).
_SMALL_INTEGRATED_WORKER_DEVICE_BYTES = 256 << 20
_SMALL_INTEGRATED_FORWARD_WORKER_BYTES = 2 << 30
_SMALL_INTEGRATED_MIN_FORWARD_WORKER_BYTES = 256 << 20
_DEFAULT_MAX_WORKERS = 8


def _default_worker_device_bytes(*, shared: bool) -> int:
    override = _WORKER_DEVICE_BYTES_OVERRIDE.get()
    if override is not None:
        return override
    return _WORKER_DEVICE_BYTES if shared else _DISCRETE_WORKER_DEVICE_BYTES


def _default_discrete_worker_device_bytes() -> int:
    return _default_worker_device_bytes(shared=False)


@contextmanager
def worker_device_bytes_override(nbytes: int | None):
    """Temporarily scope the default worker device-memory estimate for a forward-compile block."""
    if nbytes is not None and (type(nbytes) is not int or nbytes < 1):
        raise ValueError("worker_device_bytes_override must be None or a positive integer")
    if nbytes is None:
        yield
        return
    token = _WORKER_DEVICE_BYTES_OVERRIDE.set(nbytes)
    try:
        yield
    finally:
        _WORKER_DEVICE_BYTES_OVERRIDE.reset(token)


@contextmanager
def in_process_compile_override(enabled: bool | None):
    """Temporarily run forward compilation in-process to avoid spawning a second CUDA context."""
    if enabled is not None and type(enabled) is not bool:
        raise ValueError("in_process_compile_override must be None or a boolean")
    if enabled is None:
        yield
        return
    token = _IN_PROCESS_COMPILE_OVERRIDE.set(enabled)
    try:
        yield
    finally:
        _IN_PROCESS_COMPILE_OVERRIDE.reset(token)


@dataclass(frozen=True)
class CompilerResources:
    capacity: int
    available: int
    limit: int
    worker_bytes: int
    headroom: int
    min_worker_bytes: int | None = None

    def __post_init__(self):
        if self.min_worker_bytes is None:
            if self.worker_bytes < host_memory.FORWARD_WORKER_BYTES:
                raise ValueError("min_worker_bytes is required when worker_bytes is below FORWARD_WORKER_BYTES")
            object.__setattr__(
                self,
                "min_worker_bytes",
                self.worker_bytes - host_memory.FORWARD_WORKER_BYTES + host_memory._WORKER_BYTES,
            )
        elif self.min_worker_bytes <= 0:
            raise ValueError("min_worker_bytes must be positive")


def compiler_resources(device, *, headroom_bytes=0, options=None, compile_workers=None):
    """Sample a rank's device capacity and its host's compiler memory budget."""
    if type(headroom_bytes) is not int or headroom_bytes < 0:
        raise ValueError("headroom_bytes must be a nonnegative byte count")
    options = _compile_options(options)
    limit = min(cpu_workers(compile_workers), cpu_workers())
    if compile_workers is None:
        limit = min(limit, options['compile_threads'])
    shared = torch.cuda.get_device_properties(device).is_integrated
    free, total = device_memory_info(device)
    small_integrated = shared and host_memory.is_small_integrated_memory(total)
    headroom = (
        max(host_memory._integrated_headroom_bytes(small=small_integrated), headroom_bytes)
        if shared
        else host_memory._HEADROOM_BYTES
    )
    available = host_memory.available_bytes()
    if shared:
        available = min(available, free)
    reserve = headroom if shared else headroom_bytes
    budget = available if shared else free
    if _IN_PROCESS_COMPILE_OVERRIDE.get():
        # In-process compilation reuses the parent's CUDA primary context and Python process.
        in_process_bytes = _SMALL_INTEGRATED_WORKER_DEVICE_BYTES
        if budget - reserve < in_process_bytes:
            torch.cuda.empty_cache()
            free = device_memory_info(device)[0]
            available = host_memory.available_bytes()
            if shared:
                available = min(available, free)
            budget = available if shared else free
        capacity = 1 if budget - reserve >= in_process_bytes else 0
        return CompilerResources(capacity, available, 1, in_process_bytes, headroom, in_process_bytes)
    if small_integrated:
        device_bytes = _SMALL_INTEGRATED_WORKER_DEVICE_BYTES
        worker_bytes = _SMALL_INTEGRATED_FORWARD_WORKER_BYTES
        min_worker_bytes = _SMALL_INTEGRATED_MIN_FORWARD_WORKER_BYTES
    else:
        device_bytes = _default_worker_device_bytes(shared=shared)
        worker_bytes = host_memory.FORWARD_WORKER_BYTES + (device_bytes if shared else 0)
        min_worker_bytes = host_memory._WORKER_BYTES + (device_bytes if shared else 0)
    max_workers = limit if compile_workers is not None else min(limit, _DEFAULT_MAX_WORKERS)
    if budget - reserve < max_workers * (worker_bytes if shared else device_bytes):
        torch.cuda.empty_cache()
        free = device_memory_info(device)[0]
        if shared:
            available = min(host_memory.available_bytes(), free)
        budget = available if shared else free
    capacity = max(0, (budget - reserve) // device_bytes)
    if compile_workers is None:
        capacity = min(_DEFAULT_MAX_WORKERS, capacity)
    return CompilerResources(capacity, available, limit, worker_bytes, headroom, min_worker_bytes)


def allocate_workers(resources, counts, hosts):
    """Admit forward compiler workers once per host, including zero-worker owners."""
    workers = [0] * len(resources)
    for host in dict.fromkeys(hosts):
        members = [rank for rank, name in enumerate(hosts) if name == host]
        jobs = sum(counts[rank] for rank in members)
        if not jobs:
            continue
        available = min(resources[rank].available for rank in members)
        headroom = max(resources[rank].headroom for rank in members)
        limit = min(jobs, min(resources[rank].limit for rank in members))
        remaining = available - headroom
        for _ in range(limit):
            able = [rank for rank in members if workers[rank] < resources[rank].capacity
                    and resources[rank].worker_bytes <= remaining]
            if not able:
                break
            rank = min(able, key=lambda rank: (workers[rank], rank))
            workers[rank] += 1
            remaining -= resources[rank].worker_bytes
        if not any(workers[rank] for rank in members):
            # Small forwards can fit below the concurrency estimate. Preserve one worker per host
            # under the minimum allowance without multiplying that allowance by the rank count.
            able = [rank for rank in members if resources[rank].capacity
                    and resources[rank].min_worker_bytes <= remaining]
            if able:
                workers[able[0]] = 1
            else:
                raise MemoryError(f"host {host!r} has {jobs} missing forwards but no capacity for a forward compiler "
                                  f"({available >> 20} MiB available host memory, {headroom >> 20} MiB headroom)")
    return workers


@_defer_full_collection()
def _compile_forward(
    payload,
    device,
    options,
    path,
    num_threads,
    grad_enabled,
    extra_roots=(),
    sm_budget=(None, None),
):
    runtime_patches.apply()
    from .aot import _StageCompilePayload, _save_compiled_function, aot_forward
    from .device_binding import bind_device
    from .forward_metadata import loads
    from .kv_codec import bind_active_sm_budget
    from .source_identity import source_roots as bind_source_roots

    torch.set_num_threads(num_threads)
    torch.set_grad_enabled(grad_enabled)
    torch.cuda.set_device(device)
    # Propagate bound source roots and active SM budgets into spawned workers so
    # guard pickling and active-SM queries match the parent rank.
    with bind_source_roots(extra_roots), bind_active_sm_budget(device, sm_budget):
        # A lent forward's metadata names its owner's GPU; it loads bound to this worker's.
        with bind_device(device):
            loaded = loads(payload)
        if isinstance(loaded, _StageCompilePayload):
            stage_options = dict(options)
            if loaded.isolate_outputs and stage_options.get("memory_pool") == "combined":
                # Keep returned stage carry tensors out of the expandable intermediate pool so
                # downstream stages do not pin upstream intermediate pools in the CUDA graph pool.
                stage_options["memory_pool"] = "intermediates"
            artifact = aot_forward(loaded.forward, options=stage_options, example_args=loaded.example_args)
        else:
            artifact = aot_forward(loaded, options=options)
    _save_compiled_function(artifact, path)


@contextmanager
def _preserve_kernel_side_table():
    """Keep Triton kernel_side_table entries intact while an in-process Dynamo reset runs."""
    from torch._higher_order_ops.triton_kernel_wrap import kernel_side_table

    # Hold the table lock only for the reset window so add_kernel() stays serialized while
    # lock-free get_kernel() lookups of live forwards keep resolving against the live tables.
    with kernel_side_table.lock:
        instance = kernel_side_table.__dict__
        had_reset = "reset_table" in instance
        previous_reset = instance.get("reset_table")
        kernel_side_table.reset_table = lambda: None
        try:
            yield
        finally:
            if had_reset:
                instance["reset_table"] = previous_reset
            else:
                del instance["reset_table"]


def _compile_forward_in_process(payload, device, *rest):
    try:
        try:
            _compile_forward(payload, device, *rest)
        finally:
            with _preserve_kernel_side_table():
                torch._dynamo.reset()
    finally:
        host_memory.release_unused(generation=0)
        if device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.empty_cache()


class _DaemonCompileExecutor:
    """Run serial compile work on a daemon thread so a stalled compile cannot pin process exit."""

    def __init__(self):
        self._tasks: queue.SimpleQueue = queue.SimpleQueue()
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._closed = False

    def submit(self, fn, /, *args, **kwargs):
        future = Future()
        with self._lock:
            if self._closed:
                raise RuntimeError("cannot submit to a closed in-process compiler")
            if self._thread is None:
                self._thread = threading.Thread(
                    target=self._run, name="flare-in-process-compiler", daemon=True
                )
                self._thread.start()
            self._tasks.put((future, fn, args, kwargs))
        return future

    def _run(self):
        while True:
            task = self._tasks.get()
            if task is None:
                return
            future, fn, args, kwargs = task
            if not future.set_running_or_notify_cancel():
                continue
            try:
                result = fn(*args, **kwargs)
            except BaseException as error:  # noqa: BLE001 - deliver compile failures through the Future.
                future.set_exception(error)
            else:
                future.set_result(result)

    def shutdown(self, wait=True):
        with self._lock:
            if not self._closed:
                self._closed = True
                self._tasks.put(None)
            thread = self._thread
        if wait and thread is not None:
            thread.join()


class CompilePool:
    def __init__(self, device, *, headroom_bytes=0, options=None, compile_workers=None, workers=None):
        """Use admitted workers, or size one rank's pool from its host and device resources."""
        self.device = torch.device(device)
        self.pool = None
        options = _compile_options(options)
        if workers is None:
            resources = compiler_resources(self.device, headroom_bytes=headroom_bytes, options=options,
                                           compile_workers=compile_workers)
            workers = allocate_workers([resources], [resources.limit], ["local"])[0]
        if type(workers) is not int or workers < 1:
            raise ValueError("forward compiler pool requires a positive admitted worker count")
        self._in_process = bool(_IN_PROCESS_COMPILE_OVERRIDE.get())
        self.workers = 1 if self._in_process else workers
        # Nested Inductor pools would escape the host's admitted process budget.
        self.options = dict(options, compile_threads=1)

    @staticmethod
    def compile_payload(forward, *, example_args=None, isolate_outputs=False):
        from .aot import _StageCompilePayload

        if example_args is None and not isolate_outputs:
            return forward
        return _StageCompilePayload(
            forward,
            None if example_args is None else tuple(example_args),
            isolate_outputs=isolate_outputs,
        )

    def submit(self, forward, path, *, example_args=None, isolate_outputs=False):
        from .forward_metadata import dumps

        target = self.compile_payload(
            forward, example_args=example_args, isolate_outputs=isolate_outputs,
        )
        return self.submit_payload(dumps(target), path)

    def submit_payload(self, payload, path):
        """Compile a forward serialized by `forward_metadata.dumps`, possibly on another rank, into `path`."""
        from .kv_codec import snapshot_active_sm_budget
        from .source_identity import current_source_roots

        extra_roots = tuple((label, str(root)) for label, root in current_source_roots())
        sm_budget = snapshot_active_sm_budget(self.device)
        args = (
            payload,
            self.device,
            self.options,
            str(path),
            torch.get_num_threads(),
            torch.is_grad_enabled(),
            extra_roots,
            sm_budget,
        )
        if self._in_process:
            if self.pool is None:
                # Run on a daemon background thread so the main thread keeps servicing
                # _CompilationHeartbeat polls without spawning a second CUDA primary context.
                self.pool = _DaemonCompileExecutor()
            return self.pool.submit(_compile_forward_in_process, *args)
        if self.pool is None:
            runtime_patches.apply()
            if os.name == "nt":
                self.pool = ProcessPoolExecutor(self.workers, mp_context=multiprocessing.get_context("spawn"))
            else:
                from torch._inductor.compile_worker.subproc_pool import SubprocKind, SubprocPool

                self.pool = SubprocPool(self.workers, kind=SubprocKind.SPAWN)
        return self.pool.submit(_compile_forward, *args)

    def __enter__(self):
        return self

    def __exit__(self, kind, value, traceback):
        if self.pool is not None:
            self.pool.shutdown()
