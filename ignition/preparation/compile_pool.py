# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Trace and compile prepared forwards in workers without model storage."""

import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass

import torch

from ignition import runtime_patches

from . import host_memory
from .compilation import _OPTIONS, _compile_options, _defer_full_collection
from .host_memory import COMPILE_HEADROOM_BYTES, cpu_workers, device_memory_info

# Device memory one compiler worker can hold: its CUDA context plus Inductor's constant folding.
_WORKER_DEVICE_BYTES = 2 << 30
# A discrete GPU worker holds only device memory (~672 MiB measured for CUDA context and Inductor constant folding).
_DISCRETE_WORKER_DEVICE_BYTES = 704 << 20
_DISCRETE_SIZED_DEVICE_HEADROOM_BYTES = 256 << 20
_DISCRETE_MAX_DEVICE_HEADROOM_BYTES = 1024 << 20
_WORKER_DEVICE_BYTES_OVERRIDE: ContextVar[int | None] = ContextVar(
    "flare_worker_device_bytes_override", default=None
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


def _default_discrete_worker_device_bytes() -> int:
    override = _WORKER_DEVICE_BYTES_OVERRIDE.get()
    return _DISCRETE_WORKER_DEVICE_BYTES if override is None else override


@contextmanager
def worker_device_bytes_override(nbytes: int | None):
    """Temporarily scope the default discrete worker device-memory estimate for a forward-compile block."""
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


@dataclass(frozen=True)
class CompilerResources:
    capacity: int
    available: int
    limit: int
    worker_bytes: int
    headroom: int
    min_worker_bytes: int | None = None
    # The forward-compiler part of worker_bytes; None: host_memory.FORWARD_WORKER_BYTES.
    forward_bytes: int | None = None
    # Admission sample (reported only): device free bytes and the per-worker device estimate.
    free: int | None = None
    device_bytes: int | None = None

    def __post_init__(self):
        if self.min_worker_bytes is None:
            forward = host_memory.FORWARD_WORKER_BYTES if self.forward_bytes is None else self.forward_bytes
            if self.worker_bytes < forward:
                raise ValueError("min_worker_bytes is required when worker_bytes is below FORWARD_WORKER_BYTES")
            object.__setattr__(
                self,
                "min_worker_bytes",
                self.worker_bytes - forward + host_memory._WORKER_BYTES,
            )
        elif self.min_worker_bytes <= 0:
            raise ValueError("min_worker_bytes must be positive")


def compiler_resources(device, *, headroom_bytes=0, options=None, compile_workers=None,
                       compile_headroom_bytes: int | None = None, forward_worker_bytes=None,
                       forward_worker_device_bytes=None):
    """Sample a rank's device capacity and its host's compiler memory budget.

    Host admission leaves the greater of the resolved `compile_headroom_bytes` (defaulting to
    128 MiB on <= 16 GiB Linux integrated SoCs and `COMPILE_HEADROOM_BYTES` elsewhere when
    `None`) and, on integrated GPUs, `headroom_bytes` free. `forward_worker_bytes` replaces
    the per-worker host estimate `host_memory.FORWARD_WORKER_BYTES`;
    `forward_worker_device_bytes` replaces a discrete GPU's per-worker device estimate.
    Integrated GPUs keep their estimate.
    """
    for name, value in (("forward_worker_bytes", forward_worker_bytes),
                        ("forward_worker_device_bytes", forward_worker_device_bytes)):
        if value is not None and (type(value) is not int or value < 1):
            raise ValueError(f"{name} must be a positive byte count")
    if type(headroom_bytes) is not int or headroom_bytes < 0:
        raise ValueError("headroom_bytes must be a nonnegative byte count")
    if compile_headroom_bytes is not None and (
        type(compile_headroom_bytes) is not int or compile_headroom_bytes < 0
    ):
        raise ValueError("compile_headroom_bytes must be None or a nonnegative byte count")
    options = _compile_options(options)
    limit = min(cpu_workers(compile_workers), cpu_workers())
    if compile_workers is None:
        limit = min(limit, options['compile_threads'])
    shared = torch.cuda.get_device_properties(device).is_integrated
    free, total = device_memory_info(device)
    small_integrated = shared and host_memory.is_small_integrated_memory(total)
    if small_integrated:
        device_bytes = _SMALL_INTEGRATED_WORKER_DEVICE_BYTES
        device_headroom = headroom_bytes
        worker_bytes = _SMALL_INTEGRATED_FORWARD_WORKER_BYTES
        min_worker_bytes = _SMALL_INTEGRATED_MIN_FORWARD_WORKER_BYTES
        os_headroom = (
            host_memory._SMALL_INTEGRATED_HEADROOM_BYTES
            if compile_headroom_bytes is None
            else compile_headroom_bytes
        )
        headroom = max(os_headroom, headroom_bytes)
    else:
        explicit_device_bytes = (
            forward_worker_device_bytes is not None or _WORKER_DEVICE_BYTES_OVERRIDE.get() is not None
        )
        device_bytes = _WORKER_DEVICE_BYTES if shared else (
            _default_discrete_worker_device_bytes()
            if forward_worker_device_bytes is None
            else forward_worker_device_bytes
        )
        # Integrated GPUs share physical memory with the host; discrete compile workers exit before
        # runtime allocations, so cap their device-side reserve at 1 GiB (or 256 MiB when worker
        # VRAM is explicitly sized via argument or worker_device_bytes_override).
        if shared:
            device_headroom = headroom_bytes
        elif explicit_device_bytes:
            device_headroom = min(headroom_bytes, _DISCRETE_SIZED_DEVICE_HEADROOM_BYTES)
        else:
            device_headroom = min(headroom_bytes, _DISCRETE_MAX_DEVICE_HEADROOM_BYTES)
        forward = host_memory.FORWARD_WORKER_BYTES if forward_worker_bytes is None else forward_worker_bytes
        worker_bytes = forward + (device_bytes if shared else 0)
        min_worker_bytes = host_memory._WORKER_BYTES + (device_bytes if shared else 0)
        os_headroom = COMPILE_HEADROOM_BYTES if compile_headroom_bytes is None else compile_headroom_bytes
        headroom = max(os_headroom, headroom_bytes if shared else 0)
    max_workers = limit if compile_workers is not None else min(limit, _DEFAULT_MAX_WORKERS)
    available = host_memory.available_bytes()
    if shared:
        available = min(available, free)
    if (available - headroom < max_workers * worker_bytes if shared
            else free - device_headroom < max_workers * device_bytes):
        torch.cuda.empty_cache()
        free = device_memory_info(device)[0]
        if shared:
            available = min(host_memory.available_bytes(), free)
    capacity = max(0, (free - device_headroom) // device_bytes)
    if compile_workers is None:
        capacity = min(_DEFAULT_MAX_WORKERS, capacity)
    return CompilerResources(
        capacity,
        available,
        limit,
        worker_bytes,
        headroom,
        min_worker_bytes,
        forward_bytes=forward_worker_bytes,
        free=free,
        device_bytes=device_bytes,
    )


def admission_report(resources, counts, workers):
    """One line: per-rank free device memory at the admission sample, estimates, and the admitted count."""
    mib = lambda value: "?" if value is None else str(value >> 20)
    ranks = "; ".join(f"rank {rank} free {mib(item.free)} MiB, capacity {item.capacity}, missing {count}, "
                      f"admitted {admitted}" for rank, (item, count, admitted)
                      in enumerate(zip(resources, counts, workers)))
    first = resources[0] if resources else None
    estimate = "" if first is None else (f" (per worker {mib(first.device_bytes)} MiB device, "
                                         f"{mib(first.worker_bytes)} MiB host; "
                                         f"host available {mib(first.available)} MiB)")
    return f"Forward compiler admission: {sum(workers)} workers{estimate}: {ranks}"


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
def _compile_forward(payload, device, options, path, num_threads, grad_enabled, extra_roots=()):
    runtime_patches.apply()
    from .aot import _StageCompilePayload, _save_compiled_function, aot_forward
    from .device_binding import bind_device
    from .forward_metadata import loads
    from .source_identity import source_roots as bind_source_roots

    torch.set_num_threads(num_threads)
    torch.set_grad_enabled(grad_enabled)
    torch.cuda.set_device(device)
    # Propagate bound source roots into spawned workers so guard pickling strips
    # unguarded attributes on external recipe objects identically to the parent.
    with bind_source_roots(extra_roots):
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


class CompilePool:
    def __init__(self, device, *, headroom_bytes=0, options=None, compile_workers=None, workers=None,
                 compile_headroom_bytes: int | None = None, forward_worker_bytes=None,
                 forward_worker_device_bytes=None):
        """Use admitted workers, or size one rank's pool from its host and device resources."""
        self.device = torch.device(device)
        self.pool = None
        options = _compile_options(options)
        if workers is None:
            resources = compiler_resources(
                self.device,
                headroom_bytes=headroom_bytes,
                options=options,
                compile_workers=compile_workers,
                compile_headroom_bytes=compile_headroom_bytes,
                forward_worker_bytes=forward_worker_bytes,
                forward_worker_device_bytes=forward_worker_device_bytes,
            )
            workers = allocate_workers([resources], [resources.limit], ["local"])[0]
        if type(workers) is not int or workers < 1:
            raise ValueError("forward compiler pool requires a positive admitted worker count")
        self.workers = workers
        # Keep compile_threads=1 inside spawned CompilePool workers so nested Inductor
        # subprocesses never escape the host's admitted CPU and RSS budgets.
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
        from torch._inductor.compile_worker.subproc_pool import SubprocKind, SubprocPool
        from .source_identity import current_source_roots

        if self.pool is None:
            runtime_patches.apply()
            if os.name == "nt":
                self.pool = ProcessPoolExecutor(self.workers, mp_context=multiprocessing.get_context("spawn"))
            else:
                self.pool = SubprocPool(self.workers, kind=SubprocKind.SPAWN)
        extra_roots = tuple((label, str(root)) for label, root in current_source_roots())
        return self.pool.submit(_compile_forward, payload, self.device, self.options, str(path),
                                torch.get_num_threads(), torch.is_grad_enabled(), extra_roots)

    def __enter__(self):
        return self

    def __exit__(self, kind, value, traceback):
        pool = self.pool
        if pool is not None:
            self.pool = None
            try:
                pool.shutdown()
            finally:
                for attr in ("read_thread", "health_thread"):
                    thread = getattr(pool, attr, None)
                    if thread is not None and thread.is_alive():
                        thread.join(timeout=5.0)
