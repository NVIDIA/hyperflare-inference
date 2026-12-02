# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Trace and compile prepared forwards in workers without model storage."""

import multiprocessing
import os
import tempfile
import warnings
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import torch

from ignition import runtime_patches

from . import host_memory
from .compilation import _OPTIONS, _compile_options, _defer_full_collection
from .host_memory import cpu_workers, device_memory_info

# Device memory one compiler worker can hold: its CUDA context plus Inductor's constant folding.
_WORKER_DEVICE_BYTES = 2 << 30
# A discrete GPU's worker holds only device memory, about 0.7 GiB for Kimi K3's 93-layer forwards.
_DISCRETE_WORKER_DEVICE_BYTES = 1 << 30
_DEFAULT_MAX_WORKERS = 8
_LOGIND_REMOVE_IPC_WARNED = False


def _parse_logind_remove_ipc(paths: list[Path]) -> bool:
    """Return effective systemd-logind RemoveIPC setting (defaults to True when unset)."""
    remove_ipc = True
    for path in paths:
        try:
            text = path.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        in_login = False
        for raw in text.splitlines():
            line = raw.strip()
            if not line or line.startswith(("#", ";")):
                continue
            if line.startswith("[") and line.endswith("]"):
                in_login = line[1:-1].strip().lower() == "login"
                continue
            if not in_login or "=" not in line:
                continue
            key, value = line.split("=", 1)
            if key.strip().lower() != "removeipc":
                continue
            val = value.strip().lower()
            if val in ("no", "false", "0", "off"):
                remove_ipc = False
            elif val in ("yes", "true", "1", "on"):
                remove_ipc = True
    return remove_ipc


def _systemd_logind_remove_ipc_risk(
    *,
    systemd_run_dir: Path = Path("/run/systemd/system"),
    logind_conf: Path = Path("/etc/systemd/logind.conf"),
    logind_conf_dir: Path = Path("/etc/systemd/logind.conf.d"),
    linger_dir: Path = Path("/var/lib/systemd/linger"),
    euid: int | None = None,
    username: str | None = None,
) -> str | None:
    """Return a warning message if systemd-logind may delete /dev/shm POSIX semaphores on SSH logout."""
    if os.name != "posix" or not systemd_run_dir.exists():
        return None
    uid = os.geteuid() if euid is None else euid
    if uid < 1000:
        return None
    conf_paths = [logind_conf]
    if logind_conf_dir.is_dir():
        conf_paths.extend(sorted(logind_conf_dir.glob("*.conf")))
    if not _parse_logind_remove_ipc(conf_paths):
        return None
    if username is None:
        try:
            import pwd

            username = pwd.getpwuid(uid).pw_name
        except Exception:
            return None
    if (linger_dir / username).exists():
        return None
    return (
        f"systemd-logind has RemoveIPC=yes and linger disabled for user {username!r}; "
        f"disconnecting an SSH session during export will remove /dev/shm/sem.mp-* POSIX "
        f"semaphores and crash compiler workers (SemLock FileNotFoundError). "
        f"Enable lingering with `sudo loginctl enable-linger {username}` or set "
        f"`RemoveIPC=no` in /etc/systemd/logind.conf."
    )


def _warn_if_logind_remove_ipc() -> None:
    global _LOGIND_REMOVE_IPC_WARNED
    if _LOGIND_REMOVE_IPC_WARNED:
        return
    _LOGIND_REMOVE_IPC_WARNED = True
    message = _systemd_logind_remove_ipc_risk()
    if message is not None:
        warnings.warn(message, RuntimeWarning, stacklevel=2)


@dataclass(frozen=True)
class CompilerResources:
    capacity: int
    available: int
    limit: int
    worker_bytes: int
    headroom: int


def compiler_resources(device, *, headroom_bytes=0, options=None, compile_workers=None):
    """Sample a rank's device capacity and its host's compiler memory budget."""
    if type(headroom_bytes) is not int or headroom_bytes < 0:
        raise ValueError("headroom_bytes must be a nonnegative byte count")
    options = _compile_options(options)
    limit = min(cpu_workers(compile_workers), cpu_workers())
    if compile_workers is None:
        limit = min(limit, options['compile_threads'])
    shared = torch.cuda.get_device_properties(device).is_integrated
    device_bytes = _WORKER_DEVICE_BYTES if shared else _DISCRETE_WORKER_DEVICE_BYTES
    worker_bytes = host_memory.FORWARD_WORKER_BYTES + (device_bytes if shared else 0)
    headroom = max(host_memory._HEADROOM_BYTES, headroom_bytes if shared else 0)
    max_workers = limit if compile_workers is not None else min(limit, _DEFAULT_MAX_WORKERS)
    available = host_memory.available_bytes()
    free = device_memory_info(device)[0]
    if shared:
        available = min(available, free)
    if (available - headroom < max_workers * worker_bytes if shared
            else free - headroom_bytes < max_workers * device_bytes):
        torch.cuda.empty_cache()
        free = device_memory_info(device)[0]
        if shared:
            available = min(host_memory.available_bytes(), free)
    capacity = max(0, (free - headroom_bytes) // device_bytes)
    if compile_workers is None:
        capacity = min(_DEFAULT_MAX_WORKERS, capacity)
    return CompilerResources(capacity, available, limit, worker_bytes, headroom)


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
                    and resources[rank].worker_bytes - host_memory.FORWARD_WORKER_BYTES
                    + host_memory._WORKER_BYTES <= remaining]
            if able:
                workers[able[0]] = 1
            else:
                raise MemoryError(f"host {host!r} has {jobs} missing forwards but no capacity for a forward compiler "
                                  f"({available >> 20} MiB available host memory, {headroom >> 20} MiB headroom)")
    return workers


@_defer_full_collection()
def _compile_forward(payload, device, options, path, num_threads, grad_enabled):
    runtime_patches.apply()
    from .aot import aot_forward
    from .device_binding import bind_device
    from .forward_metadata import loads

    torch.set_num_threads(num_threads)
    torch.set_grad_enabled(grad_enabled)
    torch.cuda.set_device(device)
    # A lent forward's metadata names its owner's GPU; it loads bound to this worker's.
    with bind_device(device):
        forward = loads(payload)
    artifact = aot_forward(forward, options=options)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix='.tmp', delete=False) as file:
        temporary = Path(file.name)
    try:
        artifact.save_compiled_function(str(temporary))
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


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
        self.workers = workers
        # Nested Inductor pools would escape the host's admitted process budget.
        self.options = dict(options, compile_threads=1)

    def submit(self, forward, path):
        from .forward_metadata import dumps

        return self.submit_payload(dumps(forward), path)

    def submit_payload(self, payload, path):
        """Compile a forward serialized by `forward_metadata.dumps`, possibly on another rank, into `path`."""
        from torch._inductor.compile_worker.subproc_pool import SubprocKind, SubprocPool

        if self.pool is None:
            runtime_patches.apply()
            if os.name == "nt":
                self.pool = ProcessPoolExecutor(self.workers, mp_context=multiprocessing.get_context("spawn"))
            else:
                _warn_if_logind_remove_ipc()
                self.pool = SubprocPool(self.workers, kind=SubprocKind.SPAWN)
        return self.pool.submit(_compile_forward, payload, self.device, self.options, str(path),
                                torch.get_num_threads(), torch.is_grad_enabled())

    def __enter__(self):
        return self

    def __exit__(self, kind, value, traceback):
        if self.pool is not None:
            self.pool.shutdown()
