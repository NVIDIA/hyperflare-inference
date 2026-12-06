# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Trace and compile prepared forwards in workers without model storage."""

import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor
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
# Linux integrated SoCs with <= 16 GiB DRAM: measured 120 MiB CUDA context and 930 MiB MemAvailable
# delta (1000 MiB VmHWM) for one spawned Inductor worker on 8 GiB Orin Nano. Concurrent workers
# require 2 GiB each (total shared DRAM, including device storage); the single-worker floor admits
# one worker down to 256 MiB free beyond headroom, relying on swap or page reclamation on tight
# 8 GiB exports such as Gemma 4 E4B (~520 MiB free).
_SMALL_INTEGRATED_WORKER_DEVICE_BYTES = 256 << 20
_SMALL_INTEGRATED_FORWARD_WORKER_BYTES = 2 << 30
_SMALL_INTEGRATED_MIN_FORWARD_WORKER_BYTES = 256 << 20
_DEFAULT_MAX_WORKERS = 8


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
    if small_integrated:
        device_bytes = _SMALL_INTEGRATED_WORKER_DEVICE_BYTES
        worker_bytes = _SMALL_INTEGRATED_FORWARD_WORKER_BYTES
        min_worker_bytes = _SMALL_INTEGRATED_MIN_FORWARD_WORKER_BYTES
        headroom = max(host_memory._SMALL_INTEGRATED_HEADROOM_BYTES, headroom_bytes)
    else:
        device_bytes = _WORKER_DEVICE_BYTES if shared else _DISCRETE_WORKER_DEVICE_BYTES
        worker_bytes = host_memory.FORWARD_WORKER_BYTES + (device_bytes if shared else 0)
        min_worker_bytes = host_memory._WORKER_BYTES + (device_bytes if shared else 0)
        headroom = max(host_memory._HEADROOM_BYTES, headroom_bytes if shared else 0)
    max_workers = limit if compile_workers is not None else min(limit, _DEFAULT_MAX_WORKERS)
    available = host_memory.available_bytes()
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
    return CompilerResources(capacity, available, limit, worker_bytes, headroom, min_worker_bytes)


def _admit_host_workers(members, resources, workers, remaining, slots, *, host_has_worker=False):
    """Admit up to `slots` additional workers across `members`, returning `(remaining, added)`."""
    added = 0
    for _ in range(slots):
        able = [rank for rank in members if workers[rank] < resources[rank].capacity
                and resources[rank].worker_bytes <= remaining]
        if not able:
            break
        rank = min(able, key=lambda rank: (workers[rank], resources[rank].worker_bytes, rank))
        workers[rank] += 1
        remaining -= resources[rank].worker_bytes
        added += 1
    if not host_has_worker and not any(workers[rank] for rank in members):
        # Small forwards can fit below the concurrency estimate. Preserve one worker per host
        # under the minimum allowance without multiplying that allowance by the rank count.
        able = [rank for rank in members if resources[rank].capacity
                and resources[rank].min_worker_bytes <= remaining]
        if able:
            rank = min(able, key=lambda rank: (resources[rank].min_worker_bytes, rank))
            workers[rank] = 1
            # A minimum-allowance placement already operates below the concurrency estimate, so
            # it consumes the host's remaining admission capacity against concurrent workers.
            remaining = 0
            added += 1
    return remaining, added


def _can_admit_one_worker(eligible, resources, workers, remaining, free_slots, *, host_has_worker):
    """Return whether one additional worker can be admitted on `eligible` under host budgets."""
    if free_slots <= 0 or not eligible:
        return False
    if any(workers[rank] < resources[rank].capacity and resources[rank].worker_bytes <= remaining
           for rank in eligible):
        return True
    if not host_has_worker:
        return any(resources[rank].capacity and resources[rank].min_worker_bytes <= remaining
                   for rank in eligible)
    return False


def allocate_workers(resources, counts, hosts, *, scopes=None, allow_cross_host=False):
    """Admit forward compiler workers per `(host, scope)`, optionally lending across compatible hosts."""
    if len(counts) != len(resources) or len(hosts) != len(resources):
        raise ValueError("resources, counts, and hosts must have the same length")
    if scopes is not None and len(scopes) != len(resources):
        raise ValueError("scopes must have the same length as resources")
    rank_scopes = [None] * len(resources) if scopes is None else list(scopes)
    workers = [0] * len(resources)
    host_states = []
    local_demand = []
    stranded = []

    for host in dict.fromkeys(hosts):
        members = [rank for rank, name in enumerate(hosts) if name == host]
        available = min(resources[rank].available for rank in members)
        headroom = max(resources[rank].headroom for rank in members)
        host_limit = min(resources[rank].limit for rank in members)
        remaining = available - headroom
        host_idx = len(host_states)
        host_states.append([host, members, host_limit, remaining, available, headroom])
        # Phase 1a: reserve one worker per demanded `(host, scope)` before expanding concurrency,
        # so an earlier scope on a multi-scope host cannot starve a sibling scope of its only slot.
        scope_groups = []
        for scope in dict.fromkeys(rank_scopes[rank] for rank in members):
            scope_members = [rank for rank in members if rank_scopes[rank] == scope]
            scope_jobs = sum(counts[rank] for rank in scope_members)
            if not scope_jobs:
                continue
            scope_groups.append((scope, scope_members, scope_jobs))
            used_slots = sum(workers[rank] for rank in members)
            if host_limit - used_slots > 0:
                remaining, _ = _admit_host_workers(
                    scope_members, resources, workers, remaining, 1,
                    host_has_worker=used_slots > 0,
                )
            if not any(workers[rank] for rank in scope_members):
                stranded.append((host, scope, scope_jobs, available, headroom))
        # Phase 1b: expand remaining local demand within this host's remaining slots and RAM.
        for scope, scope_members, scope_jobs in scope_groups:
            local_demand.append((host_idx, scope, scope_members, scope_jobs))
            admitted = sum(workers[rank] for rank in scope_members)
            if not admitted or admitted >= scope_jobs:
                continue
            used_slots = sum(workers[rank] for rank in members)
            free_slots = host_limit - used_slots
            if free_slots > 0:
                remaining, _ = _admit_host_workers(
                    scope_members, resources, workers, remaining, min(scope_jobs - admitted, free_slots),
                    host_has_worker=True,
                )
        host_states[host_idx][3] = remaining

    if not stranded:
        return workers
    if not allow_cross_host:
        host, _scope, jobs, available, headroom = stranded[0]
        raise MemoryError(f"host {host!r} has {jobs} missing forwards but no capacity for a forward compiler "
                          f"({available >> 20} MiB available host memory, {headroom >> 20} MiB headroom)")

    def _reserve_scopes(pending_scopes, state_list, worker_list, reserved_out):
        def _candidates_for(scope):
            result = []
            for idx, (_host, members, host_limit, remaining, _avail, _head) in enumerate(state_list):
                eligible = [rank for rank in members if rank_scopes[rank] == scope]
                used_slots = sum(worker_list[rank] for rank in members)
                if _can_admit_one_worker(
                    eligible, resources, worker_list, remaining, host_limit - used_slots,
                    host_has_worker=used_slots > 0,
                ):
                    result.append(idx)
            return result

        def _search(remaining_scopes):
            if not remaining_scopes:
                return True
            options = {scope: _candidates_for(scope) for scope in remaining_scopes}
            scope = min(remaining_scopes, key=lambda s: (len(options[s]), remaining_scopes.index(s)))
            candidates = options[scope]
            if not candidates:
                return False
            rest = [s for s in remaining_scopes if s != scope]
            ordered = sorted(
                candidates,
                key=lambda idx: (
                    sum(1 for other in rest if idx in options[other]),
                    0 if any(counts[r] for r in state_list[idx][1] if rank_scopes[r] == scope) else 1,
                    idx,
                ),
            )
            for idx in ordered:
                _host, members, _host_limit, prev_remaining, _avail, _head = state_list[idx]
                eligible = [rank for rank in members if rank_scopes[rank] == scope]
                used_slots = sum(worker_list[rank] for rank in members)
                prev_workers = list(worker_list)
                new_remaining, added = _admit_host_workers(
                    eligible, resources, worker_list, prev_remaining, 1,
                    host_has_worker=used_slots > 0,
                )
                if added:
                    state_list[idx][3] = new_remaining
                    reserved_out[scope] = reserved_out.get(scope, 0) + added
                    if _search(rest):
                        return True
                    reserved_out[scope] -= added
                    state_list[idx][3] = prev_remaining
                    worker_list[:] = prev_workers
            return False

        return _search(list(pending_scopes))

    # Phase 2a: reserve at least one compiler worker for every uncovered stranded scope via MRV
    # backtracking. If Phase 1 local placement blocked a feasible multi-scope placement (for
    # example host A spent its only slot on scope X when host B could cover X and only A can
    # cover Y), retry global scope reservation from a fresh state across all demanded scopes.
    stranded_jobs_by_scope = {}
    for _host, scope, jobs, _available, _headroom in stranded:
        stranded_jobs_by_scope[scope] = stranded_jobs_by_scope.get(scope, 0) + jobs
    uncovered_scopes = [
        scope for scope in stranded_jobs_by_scope
        if not any(workers[rank] for rank, rank_scope in enumerate(rank_scopes) if rank_scope == scope)
    ]
    reserved_by_scope = {}
    if uncovered_scopes and not _reserve_scopes(uncovered_scopes, host_states, workers, reserved_by_scope):
        all_demanded_scopes = list(dict.fromkeys(
            rank_scopes[rank] for rank, count in enumerate(counts) if count
        ))
        fresh_workers = [0] * len(resources)
        fresh_states = [
            [host, members, host_limit, avail - head, avail, head]
            for host, members, host_limit, _rem, avail, head in host_states
        ]
        fresh_reserved = {}
        if not _reserve_scopes(all_demanded_scopes, fresh_states, fresh_workers, fresh_reserved):
            for host, scope, jobs, available, headroom in stranded:
                if not any(workers[rank] for rank, rank_scope in enumerate(rank_scopes) if rank_scope == scope):
                    raise MemoryError(f"host {host!r} has {jobs} missing forwards but no capacity for a forward compiler "
                                      f"({available >> 20} MiB available host memory, {headroom >> 20} MiB headroom)")
        workers = fresh_workers
        host_states = fresh_states
        reserved_by_scope = fresh_reserved
        # Expand remaining local demand on hosts that received workers in global reservation.
        for host_idx, _scope, scope_members, scope_jobs in local_demand:
            admitted = sum(workers[rank] for rank in scope_members)
            if not admitted or admitted >= scope_jobs:
                continue
            members = host_states[host_idx][1]
            host_limit = host_states[host_idx][2]
            free_slots = host_limit - sum(workers[rank] for rank in members)
            if free_slots > 0:
                host_states[host_idx][3], _ = _admit_host_workers(
                    scope_members, resources, workers, host_states[host_idx][3],
                    min(scope_jobs - admitted, free_slots),
                    host_has_worker=True,
                )
        # Recompute stranded demand after global reservation.
        stranded_jobs_by_scope = {}
        for host_idx, scope, scope_members, scope_jobs in local_demand:
            if not any(workers[rank] for rank in scope_members):
                stranded_jobs_by_scope[scope] = stranded_jobs_by_scope.get(scope, 0) + scope_jobs

    # Phase 2b: expand additional workers across capable peer hosts up to remaining stranded demand.
    for scope, extra_jobs in stranded_jobs_by_scope.items():
        remaining_extra = max(0, extra_jobs - reserved_by_scope.get(scope, 0))
        for state in host_states:
            if remaining_extra <= 0:
                break
            _host, members, host_limit, remaining, _avail, _head = state
            eligible = [rank for rank in members if rank_scopes[rank] == scope]
            if not eligible:
                continue
            used_slots = sum(workers[rank] for rank in members)
            free_slots = host_limit - used_slots
            if free_slots <= 0:
                continue
            remaining, added = _admit_host_workers(
                eligible, resources, workers, remaining, min(remaining_extra, free_slots),
                host_has_worker=used_slots > 0,
            )
            state[3] = remaining
            remaining_extra -= added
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
        if self.pool is not None:
            self.pool.shutdown()
