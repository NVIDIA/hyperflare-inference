# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Declare operators, prepare one kernel batch, then bind serving storage.

Importing this module applies `ignition.runtime_patches` and binds
`TRITON_LIBDEVICE_PATH` from the active `CUDA_HOME` so every Triton compile in
the process uses the CUDA toolkit's libdevice identity. Callers configuring
`[paths] cuda` must invoke `ignition.cli.environment.apply()` before importing
this module.
"""

from __future__ import annotations

import gc
from collections import Counter
from collections.abc import Hashable
from contextlib import ExitStack, contextmanager, nullcontext
from dataclasses import replace
from functools import wraps
from threading import get_ident
from typing import NamedTuple

import torch
from b12x.preparation import (
    AutotuneEffort, FrozenMapping, MemoryRequirements, PreparationDisplay, PreparationSession,
    autotune_effort as b12x_autotune_effort,
    declaration_key, iter_plans,
)

from . import host_memory
from .scratch import ScratchArena
from .tuning_shards import component_key, local_components, materialization_key, portable_declaration
from .host_memory import candidate_scratch_limit, cpu_workers, release_unused, tuning_limits
from .kv_codec import effective_device_sm_count


# Requests per tuning job on a <= 16 GiB Linux integrated GPU: collective declarations
# with a coordinator, otherwise all requests. Larger unified-memory hosts keep one
# persistent compiler pool per session and rely on per-job program eviction.
_COLLECTIVES_PER_JOB = 96
_REQUESTS_PER_JOB = 192


def _local_tuning_catalog(requests):
    # Include the producer of each local dependency even if it is collective.
    # Independent collectives may legitimately have different subgroups.
    by_name = {r.name: r for r in requests}
    needed = set()
    pending = [r.name for r in requests if r.collective is None]
    while pending:
        name = pending.pop()
        if name in needed or name not in by_name:
            continue
        needed.add(name)
        pending.extend(by_name[name].dependencies)
    return tuple((r.name, portable_declaration(r.plan), r.dependencies,
                  None if r.collective is None else r.collective.ranks)
                 for r in requests if r.name in needed)


def _nvml_enforced_power_limit_mw(uuid: str | None) -> int | None:
    """Return NVML enforced power limit in milliwatts, or None when unavailable."""
    if not uuid:
        return None
    try:
        from cuda.bindings import nvml

        nvml.init_v2()
    except Exception:  # noqa: BLE001 - CPU/test environments may lack NVML.
        return None
    try:
        handle = nvml.device_get_handle_by_uuid(uuid)
        limit = int(nvml.device_get_enforced_power_limit(handle))
        return limit if limit > 0 else None
    except Exception:  # noqa: BLE001 - Integrated GPUs and some drivers omit power limits.
        return None
    finally:
        try:
            nvml.shutdown()
        except Exception:  # noqa: BLE001
            pass


class _TuningHardwareKey(NamedTuple):
    """Hardware-geometry and power-envelope identity for cross-rank tuning parity."""

    silicon: tuple[object, ...]
    power: tuple[str, object]


def _tuning_hardware_key(
    device,
    *,
    is_integrated: bool | None = None,
    power_limit_mw: int | None = None,
    query_power_limit: bool = True,
) -> _TuningHardwareKey | None:
    """Identify a tuning device by silicon geometry and power envelope rather than display branding.

    Matches identical silicon across OEM/form-factor display names (for example
    RTX PRO 6000 Blackwell Workstation Edition and Max-Q Workstation Edition)
    when their enforced power limits match, while separating devices that differ
    in vendor, compute capability, effective or physical SM count, shared-memory
    limits, L2 cache size, integrated memory topology, or enforced TDP cap (which
    would bias cross-rank latency comparisons).
    """
    identity = getattr(device, "identity", None)
    if identity is None:
        return None
    physical_sm_count = getattr(device, "physical_sm_count", None)
    if physical_sm_count is None:
        physical_sm_count = identity.sm_count
    if is_integrated is None:
        ordinal = getattr(device, "ordinal", None)
        if ordinal is not None:
            is_integrated = bool(
                getattr(torch.cuda.get_device_properties(ordinal), "is_integrated", False)
            )
    if power_limit_mw is None and query_power_limit:
        power_limit_mw = _nvml_enforced_power_limit_mw(getattr(device, "uuid", None))
    # Fail closed across differing product names when NVML power limit is unavailable
    # (for example, restricted containers or drivers omitting enforced power limits).
    power_or_product = (
        ("power_mw", power_limit_mw)
        if power_limit_mw is not None
        else ("product", identity.product_name)
    )
    return _TuningHardwareKey(
        silicon=(
            identity.vendor,
            identity.compute_capability,
            identity.sm_count,
            physical_sm_count,
            getattr(device, "max_shared_memory_per_block", None),
            getattr(device, "max_shared_memory_per_multiprocessor", None),
            getattr(device, "l2_cache_size", None),
            None if is_integrated is None else bool(is_integrated),
        ),
        power=power_or_product,
    )


def _prepare_compiler_toolchain():
    """Select the CUDA toolkit's libdevice before any Triton program identity is recorded."""
    from ignition import runtime_patches

    runtime_patches.apply()
    from torch._inductor import config
    from torch._inductor.runtime.compile_tasks import _set_triton_libdevice_path

    from .compilation import _OPTIONS

    # Inductor selects the CUDA toolkit's libdevice for eager precision. Every
    # Triton compile in the process must see that same library identity: Triton
    # memoizes compiled kernels per specialization without the library path, so
    # a kernel compiled against the bundled library before the switch would be
    # reused with a program identity that native discovery never declared.
    with config.patch(emulate_precision_casts=_OPTIONS["emulate_precision_casts"]):
        _set_triton_libdevice_path()


_prepare_compiler_toolchain()


def with_autotune_effort(prepare):
    """Apply the rank's tuning effort and bind its recipe architectures to captured bundles."""
    from .graphs import capture_capabilities

    @wraps(prepare)
    def scoped(snapshot, config, *args, **kwargs):
        with b12x_autotune_effort(config.autotune_effort), capture_capabilities(
            getattr(config, "preparation_capabilities", None)
        ):
            return prepare(snapshot, config, *args, **kwargs)

    return scoped


class RecordedPreparationSession(PreparationSession):
    """Retain declarations, tune them together, and refresh selected bindings.

    Construction records requests without compiling or launching their kernels.
    All kernels prepare in one batch using b12x's declaration coalescing and
    compiler pool. Finalizers bind the selected plans after the shared scratch
    arena has its serving capacity.

    Selected plans materialize without per-operation priming. Complete forwards
    warm their execution paths before capture; tuning candidates still prime.
    """

    def __init__(self, *, device, checkpoint: str, workload_schema: str,
                 numerical_policy: str, search_limits=None, namespace=None, forward_namespace=None,
                 race_budget=None, coordinator=None, headroom_bytes=0, benchmark_storage=None,
                 compile_workers=None, compile_gpus=None, tuning_replica=None, autotune_effort="default",
                 native_dense_activations=False, lock_gpu_clocks=False):
        if not isinstance(checkpoint, str) or not checkpoint:
            raise ValueError("tuning requires an exact checkpoint revision")
        if any(not isinstance(value, str) or not value for value in (workload_schema, numerical_policy)):
            raise ValueError("tuning requires a workload schema and numerical policy")
        identity = dict(namespace or {})
        reserved = {"checkpoint", "workload_schema", "numerical_policy"}
        if reserved.intersection(identity):
            raise ValueError("tuning namespace cannot override its workload identity")
        identity.update(checkpoint=checkpoint, workload_schema=workload_schema,
                        numerical_policy=numerical_policy)
        forward_extra = dict(forward_namespace or {})
        if reserved.intersection(forward_extra):
            raise ValueError("forward namespace cannot override its workload identity")
        self.forward_namespace = FrozenMapping({**identity, **forward_extra})
        self.autotune_effort = AutotuneEffort(autotune_effort).value
        self.native_dense_activations = native_dense_activations
        self.lock_gpu_clocks = lock_gpu_clocks
        with b12x_autotune_effort(self.autotune_effort):
            super().__init__(device=device, autotune=self.autotune_effort != "off", compile_workers=0,
                             namespace=identity, race_budget=race_budget, prime=False,
                             collective_barrier=None if coordinator is None else coordinator.barrier)
        if type(headroom_bytes) is not int or headroom_bytes < 0:
            raise ValueError("headroom_bytes must be a nonnegative byte count")
        self.headroom_bytes = headroom_bytes
        cpu_workers(compile_workers)
        self.requested_compile_workers = compile_workers
        self.compile_gpus = compile_gpus
        self.tuning_replica = tuning_replica
        self._replica_coordinator = None
        self._coordinator = coordinator
        self._recorded_requests = {}
        self._finalizers = []
        self._scratch_arena = None
        self._benchmark_resources = {}
        self.benchmark_storage = benchmark_storage
        self._benchmark_restorers = {}
        self._preparation_thread = get_ident()
        self._tune_status = "collecting"
        self._terminal_collected = False
        self._sharded = False
        self._hardware_matches = True
        self._workload_schema = workload_schema
        self._search_limits = dict(search_limits or {})
        self._extra_auxiliary_streams = []
        self._skip_arena_aux_cublas_seed = False
        self.tuning_report = None

    def set_skip_arena_aux_cublas_seed(self, skip: bool = True) -> None:
        """Control whether ``_scratch_arena._auxiliary_stream`` is seeded with a cuBLAS workspace."""
        if not isinstance(skip, bool):
            raise TypeError(f"skip must be a bool, got {type(skip).__name__}")
        self._skip_arena_aux_cublas_seed = skip

    def add_auxiliary_streams(self, streams) -> None:
        """Register auxiliary CUDA streams whose cuBLAS workspaces stay outside transient pools."""
        extra = getattr(self, "_extra_auxiliary_streams", None)
        if extra is None:
            extra = []
            self._extra_auxiliary_streams = extra
        if isinstance(streams, (list, tuple, set)):
            items = streams
        elif hasattr(streams, "__iter__") and not isinstance(streams, (str, bytes)):
            items = tuple(streams)
        else:
            items = (streams,)
        for stream in items:
            if stream is None:
                continue
            handle = getattr(stream, "cuda_stream", None)
            if type(handle) is not int or not callable(getattr(stream, "synchronize", None)):
                raise TypeError(f"auxiliary stream must be a CUDA stream object, got {type(stream).__name__}")
            if handle <= 0:
                raise ValueError(f"auxiliary stream requires a non-default positive CUDA stream handle, got {handle}")
            if stream not in extra:
                extra.append(stream)

    def _require_collecting(self):
        self.check_thread()
        if self._tune_status != "collecting":
            raise RuntimeError("preparation declarations are closed after tuning begins")

    def declare(self, requests, *, coordinator=None):
        self._require_collecting()
        requests = tuple(requests)
        if coordinator is not None and coordinator is not self._coordinator:
            raise ValueError("collective declarations must use the session's bootstrap coordinator")
        names = [request.name for request in requests]
        if len(set(names)) != len(names) or any(name in self._recorded_requests for name in names):
            raise ValueError("preparation request names must be unique across the model")
        if any(request.retain_benchmark_call for request in requests):
            raise ValueError("serving preparation cannot retain benchmark calls after tuning")
        self._recorded_requests.update(zip(names, requests))

    @property
    def _integrated(self):
        import torch

        return torch.cuda.get_device_properties(self.device.ordinal).is_integrated

    @property
    def _split_tuning_jobs(self):
        if not self._integrated:
            return False
        _, total_bytes = host_memory.device_memory_info(self.device.ordinal)
        return host_memory.is_small_integrated_memory(int(total_bytes))

    def _jobs(self, requests, *, split=None):
        """Split tuning into jobs on <= 16 GiB Linux integrated GPUs sharing tight system RAM.

        On discrete GPUs and > 16 GiB unified-memory hosts (such as 128 GiB GB10), b12x's
        offline compiler workers evict each program after compilation and plateau well within
        the host worker budget, so keeping one job avoids repeated CompilePool respawns and
        job-boundary barriers. Jobs keep dependency groups whole. With a coordinator, every
        job ends after the same collective declarations on every rank, so ranks enter
        matching jobs together.
        """
        if split is None:
            split = self._split_tuning_jobs if hasattr(self, "_split_tuning_jobs") else self._integrated
        if not split:
            return (requests,)
        names = {request.name: index for index, request in enumerate(requests)}
        parent = list(range(len(requests)))

        def root(index):
            while parent[index] != index:
                parent[index] = parent[parent[index]]
                index = parent[index]
            return index

        for index, request in enumerate(requests):
            for dependency in request.dependencies:
                parent[root(names[dependency])] = root(index)
        collective = self._coordinator is not None
        total = sum(request.collective is not None for request in requests) if collective else len(requests)
        per_job = _COLLECTIVES_PER_JOB if collective else _REQUESTS_PER_JOB
        last = max(0, (total - 1) // per_job)
        counted, chunk = 0, []
        for request in requests:
            chunk.append(min(last, counted // per_job))
            counted += not collective or request.collective is not None
        group_chunk = {}
        for index in range(len(requests)):
            group_chunk[root(index)] = max(group_chunk.get(root(index), 0), chunk[index])
        jobs = [[] for _ in range(last + 1)]
        for index, request in enumerate(requests):
            jobs[group_chunk[root(index)]].append(request)
        return tuple(tuple(job) for job in jobs if job)

    @contextmanager
    def _tuning_clocks(self):
        if not self.lock_gpu_clocks or not self.autotune:
            yield
            return
        from ignition.errors import PreparationError
        from .clocks import locked_gpu_clocks, max_graphics_clock_mhz

        target_clock = None
        if self._replica_coordinator is not None or self._coordinator is not None:
            local_max = None
            query_error = None
            try:
                local_max = max_graphics_clock_mhz(self.device.uuid)
            except Exception as error:
                query_error = error
            if self._replica_coordinator is not None:
                clocks = self._replica_coordinator.gather(local_max)
            else:
                import torch.distributed as dist

                clocks = [None] * len(self._coordinator.ranks)
                dist.all_gather_object(clocks, local_max, group=self._coordinator.group)
            if query_error is not None:
                raise query_error
            if any(clock is None for clock in clocks):
                raise PreparationError("GPU clock locking failed on another preparation rank")
            target_clock = min(clocks)

        with ExitStack() as stack:
            failure = None
            try:
                stack.enter_context(locked_gpu_clocks(self.device.uuid, clock_mhz=target_clock))
            except Exception as error:
                failure = error
            ready = failure is None
            if self._replica_coordinator is not None:
                ready = all(self._replica_coordinator.gather(ready))
            elif self._coordinator is not None:
                ready = self._coordinator.same_on_every_rank(ready) and ready
            if failure is not None:
                raise failure
            if not ready:
                raise PreparationError("GPU clock locking failed on another preparation rank")
            yield

    def _prepare_job(self, requests, *, progress, autotune):
        autotune = autotune and self.autotune
        if self._replica_coordinator is not None:
            return self._replica_coordinator.prepare(self, requests, progress=progress, autotune=autotune)
        if self._coordinator is None or not self._sharded and not any(
                request.collective is not None for request in requests):
            return super().prepare(requests, progress=progress, autotune=autotune)
        return self._coordinator.prepare(self, requests, progress=progress, autotune=autotune)

    def _mixed_tuning_batches(self, requests):
        """Partition one existing job without separating collective participants or dependent plans."""
        groups = {}
        def describe():
            groups.update((group[0].name, group) for group in local_components(requests))
            return ({name: component_key(group) for name, group in groups.items()},
                    any(request.collective is not None for request in requests), len(requests))

        control = self._coordinator
        reports = control.gather_tuning_metadata(describe)
        catalogs = [catalog for catalog, _, _ in reports]
        has_collectives = any(collective for _, collective, _ in reports)
        names = sorted(name for name, key in catalogs[0].items() if all(c.get(name) == key for c in catalogs[1:]))
        common = []
        if names:
            keys = control.gather_tuning_metadata(lambda: {
                name: materialization_key(self, groups[name]) for name in names})
            common = [name for name in names if all(k[name] == keys[0][name] for k in keys[1:])]
        if not common:
            return ((requests, "collective" if has_collectives else "ordinary"),)
        shared = tuple(request for name in common for request in groups[name])
        batches = [(shared, "sharded")]
        if any(size != len(shared) for _, _, size in reports):
            selected = {r.name for r in shared}
            remainder = tuple(r for r in requests if r.name not in selected)
            batches.append((remainder, "collective" if has_collectives else "independent"))
        return batches

    def _prepare_mixed_batch(self, requests, coordination, progress):
        control = self._coordinator
        if coordination == "sharded":
            self.configure_tuning_shard(control._global_rank(), control.ranks)
            try:
                return control.prepare(self, requests, progress=progress, autotune=self.autotune)
            finally:
                self.configure_tuning_shard(0, (0,))
        if coordination == "collective":
            # An empty rank still relays its peers' collective readiness.
            return control.prepare(self, requests, progress=progress, autotune=self.autotune)
        if coordination == "independent":
            # Relay completion and exceptions before anyone enters the next distributed job.
            result = None
            def prepare_local():
                nonlocal result
                if requests:
                    result = self._prepare_job(requests, progress=progress, autotune=self.autotune)
            try:
                control.gather_tuning_metadata(prepare_local)
            except BaseException:
                if result is not None:
                    result.close()
                raise
            return result
        if not requests:
            return None
        return self._prepare_job(requests, progress=progress, autotune=self.autotune)

    def register_finalizer(self, callback):
        self._require_collecting()
        if not callable(callback):
            raise TypeError("binding finalizer must be callable")
        self._finalizers.append(callback)

    def register_scratch(self, arena):
        self._require_collecting()
        if not isinstance(arena, ScratchArena):
            raise TypeError("planned operator scratch requires a ScratchArena")
        if self._scratch_arena is not None:
            raise ValueError("operator scratch arena is already registered")
        self._scratch_arena = arena

    def benchmark_resource(self, key: Hashable, factory):
        self.check_thread()
        if self._tune_status != "tuning":
            raise RuntimeError("shared benchmark resources exist only during candidate tuning")
        if key not in self._benchmark_resources:
            # Calls own their operands until their trials drain. Cache only the active
            # fixture; keeping every completed shape's inputs can exhaust GPU memory.
            self.release_benchmark_cache()
            # Retired pools release fixture segments once their final trial owner drops them.
            with (nullcontext() if self.benchmark_storage is None
                  else self.benchmark_storage.transient(allow_pinned=True)):
                self._benchmark_resources[key] = factory()
        return self._benchmark_resources[key]

    def release_benchmark_cache(self):
        """Drop cached fixtures; live trial calls and borrowed state retain their owners."""
        self.check_thread()
        if self._tune_status != "tuning":
            raise RuntimeError("benchmark fixtures can only be retired during tuning")
        self._benchmark_resources = {key: value for key, value in self._benchmark_resources.items()
                                     if key in self._benchmark_restorers}
        torch.accelerator.memory.empty_host_cache()

    def register_benchmark_resource(self, key: Hashable, resource, *, restore):
        """Borrow preparation-only storage until trial cleanup and restoration finish."""
        self._require_collecting()
        if key in self._benchmark_resources:
            raise ValueError("benchmark resource keys must be unique")
        if not callable(restore):
            raise TypeError("borrowed benchmark resources require a restore callback")
        self._benchmark_resources[key] = resource
        self._benchmark_restorers[key] = restore

    def _restore_benchmark_resources(self):
        if not self._benchmark_restorers:
            return
        self.synchronize()
        failures = []
        for restore in self._benchmark_restorers.values():
            try:
                restore()
            except BaseException as error:
                failures.append(error)
        try:
            self.synchronize()
        except BaseException as error:
            failures.append(error)
        if failures:
            # Keep callbacks and their state owners for a subsequent close attempt.
            if len(failures) == 1:
                raise failures[0]
            raise BaseExceptionGroup("benchmark state restoration failed", failures)
        self._benchmark_restorers.clear()

    def _reserve_scratch(self, requests):
        any_have_arena = getattr(self, "_any_have_scratch_arena", self._scratch_arena is not None)
        if self._scratch_arena is None:
            if self.autotune and any_have_arena:
                if self._replica_coordinator is not None:
                    all_local_ok = all(self._replica_coordinator.gather(True))
                elif self._coordinator is not None:
                    all_local_ok = self._coordinator.same_on_every_rank(True)
                else:
                    all_local_ok = True
                if not all_local_ok:
                    raise MemoryError(
                        "concurrent kernel scratch exceeded the tuning budget on another preparation rank"
                    )
            return {}
        arena = self._scratch_arena
        groups, keys, envelopes = {}, {}, {}
        for request in requests:
            key = declaration_key(request.plan)
            keys[id(request.plan)] = key
            # Memory bounds are independent of execution order. Each subset must
            # stand alone while the tuning batch retains its dependency graph.
            if request.dependencies:
                request = replace(request, dependencies=())
            groups.setdefault(key, []).append(request)

        def scratch_bytes(plan):
            key = keys.get(id(plan))
            if key is None:
                return plan.memory_requirements().scratch_nbytes
            if key not in envelopes:
                # Bound every binding in the group while enumerating configs once.
                envelopes[key] = self.candidate_memory_envelope(groups[key])
            return envelopes[key].scratch_nbytes

        def requirements():
            parallel = arena.parallel_nbytes(scratch_bytes)
            remaining = [request for key, group in groups.items() if key not in envelopes for request in group]
            values = list(envelopes.values())
            if remaining:
                values.append(self.candidate_memory_envelope(remaining))
            return MemoryRequirements.sequential(values), parallel

        envelope, parallel = requirements()
        before = arena.nbytes
        required = max(envelope.scratch_nbytes, parallel)
        if self.autotune:
            pools = 1 if self._coordinator is None else self._coordinator.local_ranks
            if self.tuning_replica is not None:
                pools = self.tuning_replica.processes
            local_limit = candidate_scratch_limit(
                self.device.ordinal,
                pools=pools,
                headroom_bytes=self.headroom_bytes,
                pending_persistent_bytes=envelope.pending_persistent_nbytes,
            )
            def apply_limit(target_limit, *, force=False):
                nonlocal envelope, parallel, required
                self.configure_scratch_limit(target_limit)
                if force or required > target_limit:
                    envelopes.clear()
                    envelope, parallel = requirements()
                    required = max(envelope.scratch_nbytes, parallel)

            limit = local_limit
            all_have_arena = getattr(self, "_all_have_scratch_arena", True)
            if self._replica_coordinator is not None and all_have_arena:
                limits = self._replica_coordinator.gather(local_limit)
                tp = self.tuning_replica.tensor_parallel
                slot_limit = min(limits[self._replica_coordinator.rank::tp])
                if getattr(self, "_hardware_matches", True) and tp > 1:
                    common_limit = min(limits)
                    apply_limit(common_limit)
                    fits_common = required <= common_limit
                    if all(self._replica_coordinator.gather(fits_common)):
                        limit = common_limit
                    else:
                        self._replica_coordinator.share_across_ranks = False
                        self._hardware_matches = False
                        limit = slot_limit
                        apply_limit(limit, force=True)
                else:
                    limit = slot_limit
                    apply_limit(limit)
            elif (
                self._replica_coordinator is None
                and self._coordinator is not None
                and getattr(self, "_hardware_matches", True)
                and all_have_arena
            ):
                from .rank_group import minimum_across_ranks

                common_limit = minimum_across_ranks(local_limit, self._coordinator.group)
                apply_limit(common_limit)
                fits_common = required <= common_limit
                if self._coordinator.same_on_every_rank(fits_common) and fits_common:
                    limit = common_limit
                else:
                    self._hardware_matches = False
                    limit = local_limit
                    apply_limit(limit, force=True)
            else:
                apply_limit(limit)
            local_ok = required <= limit
            all_local_ok = local_ok
            if any_have_arena:
                if self._replica_coordinator is not None:
                    all_local_ok = all(self._replica_coordinator.gather(local_ok))
                elif self._coordinator is not None:
                    all_local_ok = self._coordinator.same_on_every_rank(local_ok) and local_ok
            if not local_ok:
                raise MemoryError(
                    f"concurrent kernel scratch requires {required} bytes; "
                    f"the local tuning budget is {limit} bytes"
                )
            if not all_local_ok:
                raise MemoryError(
                    "concurrent kernel scratch exceeded the tuning budget on another preparation rank"
                )
        arena.reserve(required)
        return {"initial_bytes": before, "candidate_scratch_bytes": required,
                "parallel_candidate_scratch_bytes": parallel,
                "candidate_reserved_bytes": arena.nbytes,
                "pending_persistent_bytes": envelope.pending_persistent_nbytes}

    def _tuning_hardware_key(self, *, include_scratch=True):
        device = self.device
        base = _tuning_hardware_key(device, query_power_limit=self.autotune)
        if base is None:
            return None
        identity = getattr(device, "identity", None)
        sm_count = getattr(identity, "sm_count", None)
        ordinal = getattr(device, "ordinal", None)
        if (
            isinstance(sm_count, int)
            and not isinstance(sm_count, bool)
            and sm_count >= 1
            and ordinal is not None
        ):
            effective_sms = effective_device_sm_count(ordinal, sm_count)
        else:
            effective_sms = sm_count
        silicon = (*base.silicon, effective_sms)
        if include_scratch:
            silicon = (*silicon, getattr(self, "scratch_limit", None))
        return _TuningHardwareKey(silicon=silicon, power=base.power)

    def tune(self, *, progress=None, show_progress=False, console=None):
        self._require_collecting()
        if not self._recorded_requests:
            raise RuntimeError("tuning requires recorded preparation requests")
        self._tune_status = "tuning"
        results = []
        try:
            if self.is_cancelled():
                raise RuntimeError("full serving preparation requires enabled, uncancelled b12x tuning")
            requests = tuple(self._recorded_requests.values())
            partial_shards = False
            self._sharded = False
            self._hardware_matches = True
            self._all_have_scratch_arena = self._scratch_arena is not None
            shard_rank = None
            shard_ranks = None
            hardware_key = None
            if self.tuning_replica is not None:
                import torch.distributed as dist
                from .tuning_replicas import ReplicaPreparation

                if self._coordinator is not None and self._coordinator.spans_hosts:
                    raise ValueError("local tuning replicas cannot replace multi-host sharding")
                hardware_key = _tuning_hardware_key(self.device, query_power_limit=self.autotune)
                ranks = (0,) if self._coordinator is None else self._coordinator.ranks
                rank = 0 if self._coordinator is None else ranks.index(dist.get_rank())
                self._replica_coordinator = ReplicaPreparation(self.tuning_replica, rank, ranks=ranks)
                reports = self._replica_coordinator.gather(
                    (self._tuning_hardware_key(include_scratch=False), _local_tuning_catalog(requests))
                )
                identities = [item[0] for item in reports]
                if any(identity is None for identity in identities):
                    raise ValueError("tuning replicas require a detected GPU hardware geometry")
                for pos in range(self.tuning_replica.tensor_parallel):
                    corresponding = identities[pos::self.tuning_replica.tensor_parallel]
                    ref = corresponding[0]
                    ref_silicon = ref.silicon if isinstance(ref, _TuningHardwareKey) else ref
                    ref_power = ref.power if isinstance(ref, _TuningHardwareKey) else None
                    for identity in corresponding[1:]:
                        silicon = identity.silicon if isinstance(identity, _TuningHardwareKey) else identity
                        power = identity.power if isinstance(identity, _TuningHardwareKey) else None
                        if silicon != ref_silicon:
                            raise ValueError("corresponding tuning GPUs must have identical hardware geometry")
                        if self.autotune and power != ref_power:
                            raise ValueError(
                                "corresponding tuning GPUs must have identical enforced power limits"
                            )
                arenas = self._replica_coordinator.gather(self._scratch_arena is not None)
                self._all_have_scratch_arena = all(arenas)
                self._any_have_scratch_arena = any(arenas)
                serving_identities = identities[:self.tuning_replica.tensor_parallel]
                self._hardware_matches = all(
                    identity == serving_identities[0] for identity in serving_identities[1:]
                )
                if self.autotune:
                    share_across_ranks = (
                        self.tuning_replica.tensor_parallel > 1
                        and all(item == reports[0] for item in reports[1:])
                    )
                    self._replica_coordinator.share_across_ranks = share_across_ranks
                scratch_arena = self._reserve_scratch(requests)
                if self._hardware_matches:
                    scratch_limits = self._replica_coordinator.gather(
                        getattr(self, "scratch_limit", None)
                    )
                    if any(limit != scratch_limits[0] for limit in scratch_limits[1:]):
                        self._hardware_matches = False
                        self._replica_coordinator.share_across_ranks = False
                if self.autotune:
                    share_across_ranks = self._replica_coordinator.share_across_ranks
                    if share_across_ranks:
                        self._sharded = True
                        shard_rank = self.tuning_replica.index * self.tuning_replica.tensor_parallel + rank
                        shard_ranks = tuple(range(self.tuning_replica.processes))
                    else:
                        shard_rank = self.tuning_replica.index
                        shard_ranks = tuple(range(self.tuning_replica.replicas))
                    self.configure_tuning_shard(shard_rank, shard_ranks)
            else:
                if self._coordinator is not None:
                    hardware_key = self._tuning_hardware_key(include_scratch=False)
                    self._hardware_matches = (
                        self._coordinator.same_on_every_rank(hardware_key)
                        and hardware_key is not None
                    )
                    has_arena = self._scratch_arena is not None
                    same_arena = self._coordinator.same_on_every_rank(has_arena)
                    self._all_have_scratch_arena = same_arena and has_arena
                    self._any_have_scratch_arena = (not same_arena) or has_arena
                scratch_arena = self._reserve_scratch(requests)
                if self._coordinator is not None:
                    if self._hardware_matches:
                        post_hardware_key = self._tuning_hardware_key()
                        self._hardware_matches = (
                            self._coordinator.same_on_every_rank(post_hardware_key)
                            and post_hardware_key is not None
                        )
                    if self.autotune and self._hardware_matches:
                        import torch.distributed as dist

                        # Candidate shards must cover the same local races on matching
                        # hardware geometry, effective SM count, and scratch budget.
                        self._sharded = self._coordinator.same_on_every_rank(
                            _local_tuning_catalog(requests)
                        )
                        # Seed every host with rank zero's cached selections before
                        # tuning, whether the catalog is fully sharded or partially
                        # sharded, so independent host caches cannot diverge on warm
                        # retries.
                        if self._coordinator.spans_hosts:
                            self._coordinator.share_selections(self.selection_cache(), device=self.device)
                        if self._sharded:
                            shard_rank = dist.get_rank()
                            shard_ranks = self._coordinator.ranks
                            self.configure_tuning_shard(shard_rank, shard_ranks)
                        else:
                            partial_shards = True
            release_unused()
            # Compiler pools share the memory and CPUs of ranks on this host only.
            pools = 1 if self._coordinator is None else self._coordinator.local_ranks
            if self.tuning_replica is not None:
                pools = self.tuning_replica.processes
            preserve_default = self.requested_compile_workers is None and self.tuning_replica is None
            self.configure_compile_workers(None if preserve_default else
                cpu_workers(self.requested_compile_workers, pools=pools))
            bounded, self.race_budget = tuning_limits(self.device.ordinal, self.compile_workers,
                pools=pools, headroom_bytes=self.headroom_bytes, race_budget=self.race_budget)
            if self._integrated and self.compile_workers:
                # Compiling in this process would keep every program it compiles through serving;
                # one compiler process returns its memory at the end of tuning.
                bounded = max(1, bounded)
            if bounded < self.compile_workers:
                self.configure_compile_workers(bounded)
            local_split = bool(self._split_tuning_jobs)
            split_jobs = local_split
            if self._replica_coordinator is not None:
                split_jobs = any(self._replica_coordinator.gather(local_split))
            elif self._coordinator is not None:
                same = self._coordinator.same_on_every_rank(local_split)
                split_jobs = local_split or not same
            jobs = self._jobs(requests) if split_jobs == local_split else self._jobs(requests, split=split_jobs)
            if split_jobs and (
                self._replica_coordinator is not None or self._coordinator is not None
            ):
                def describe_jobs():
                    collective_jobs = {}
                    for job_index, job in enumerate(jobs):
                        for request in job:
                            if request.collective is not None:
                                key = (request.collective.key, tuple(request.collective.ranks))
                                collective_jobs.setdefault(key, set()).add(job_index)
                    return (
                        len(jobs),
                        {key: tuple(sorted(indices)) for key, indices in collective_jobs.items()},
                    )

                if self._replica_coordinator is not None:
                    job_reports = self._replica_coordinator.gather(describe_jobs())
                else:
                    job_reports = self._coordinator.gather_tuning_metadata(describe_jobs)
                lengths = [length for length, _ in job_reports]
                seen_collectives = {}
                misaligned = False
                for _, collective_jobs in job_reports:
                    for key, indices in collective_jobs.items():
                        previous = seen_collectives.setdefault(key, indices)
                        if previous != indices:
                            misaligned = True
                            break
                    if misaligned:
                        break
                if misaligned or (
                    (self._replica_coordinator is not None or self._sharded)
                    and any(length != lengths[0] for length in lengths[1:])
                ):
                    jobs = (requests,)
                elif self._replica_coordinator is None and not self._sharded:
                    max_jobs = max(lengths)
                    if len(jobs) < max_jobs:
                        jobs = jobs + ((),) * (max_jobs - len(jobs))
            with self._tuning_clocks():
                for index, job in enumerate(jobs, 1):
                    if partial_shards:
                        batches = self._mixed_tuning_batches(job)
                    elif (
                        self._coordinator is not None
                        and self._replica_coordinator is None
                        and not self._sharded
                    ):
                        has_collectives = any(
                            self._coordinator.gather_tuning_metadata(
                                lambda: any(request.collective is not None for request in job)
                            )
                        )
                        batches = ((job, "collective" if has_collectives else "ordinary"),)
                    else:
                        batches = ((job, "ordinary"),)
                    for batch, coordination in batches:
                        if not batch and coordination == "ordinary" and not self._sharded:
                            continue
                        # A completed b12x job stops its live display.
                        with ExitStack() as display_stack:
                            update = progress
                            if show_progress:
                                title = "b12x / kernel autotuning"
                                if len(jobs) > 1:
                                    title += f" · job {index}/{len(jobs)}"
                                if len(batches) > 1:
                                    title += f" · {coordination}"
                                display = display_stack.enter_context(PreparationDisplay(
                                    global_rank=0, console=console, transient=True, title=title))

                                def update(status):
                                    display.update(status)
                                    if progress is not None:
                                        progress(status)

                            result = self._prepare_mixed_batch(batch, coordination, update)
                            if result is not None:
                                results.append(result)
            if self.is_cancelled():
                raise RuntimeError("b12x tuning was cancelled before serving preparation completed")
            if (self._coordinator is not None and len(self._coordinator.ranks) > 1
                    and self._hardware_matches
                    and (self.tuning_replica is None or self.tuning_replica.index == 0)):
                configs, changed = self._coordinator.reconcile_selections(requests)
                if changed:
                    if shard_ranks is not None:
                        self.configure_tuning_shard(0, (0,))
                    try:
                        for job in jobs:
                            plans = {plan for request in job for plan in iter_plans(request)}
                            results.append(self._coordinator.prepare(self, job, progress=progress,
                                autotune=self.autotune,
                                selected_configs={plan: config for plan, config in configs.items() if plan in plans}))
                    finally:
                        if shard_ranks is not None:
                            self.configure_tuning_shard(shard_rank, shard_ranks)
            selections = []
            coverage = {name: value for result in results for name, value in result.coverage.items()}
            for request in requests:
                selection = request.plan.selection
                if selection is None or (self.autotune and selection.source == "default"):
                    raise RuntimeError(f"request {request.name!r} has no completed tuning selection")
                selections.append({"name": request.name, "component": request.plan.component_id,
                    "source": selection.source,
                    "config": request.plan.contract.config_payload(selection.config).to_dict(),
                    "coverage": FrozenMapping(coverage.get(request.name, {})).to_dict()})
            if (self._coordinator is not None
                    and self._hardware_matches
                    and (self.tuning_replica is None or self.tuning_replica.index == 0)
                    and (self._sharded or self._coordinator.spans_hosts)):
                coord_ops = getattr(self._coordinator, "operation_ranks", None)
                if isinstance(coord_ops, dict):
                    replica_ops = getattr(self._replica_coordinator, "operation_ranks", None)
                    if replica_ops:
                        coord_ops.update(replica_ops)
                    for request in requests:
                        if request.collective is not None:
                            coord_ops.setdefault(request.name, tuple(request.collective.ranks))
                self._coordinator.agree_selections(selections)
            self._tune_status = "finalizing"
            from .persistent import active_core_storage

            storage = active_core_storage()
            finalizing_pool = nullcontext() if storage is None else storage.retained_storage()
            with finalizing_pool:
                if self._scratch_arena is not None:
                    if self._scratch_arena.nbytes != scratch_arena["candidate_reserved_bytes"]:
                        raise RuntimeError("candidate binding exceeded the planned scratch envelope")
                    self.synchronize()
                    selected = MemoryRequirements.sequential(request.plan.memory_requirements() for request in requests)
                    parallel = self._scratch_arena.parallel_nbytes(lambda plan:
                        plan.memory_requirements().scratch_nbytes)
                    required = max(selected.scratch_nbytes, parallel)
                    self._scratch_arena.trim(required, reallocate=storage is not None)
                    # Heterogeneous ranks retain distinct per-rank kernel selections
                    # and finalize their own scratch layouts locally.
                    finalize_group = (
                        self._coordinator.group
                        if self._coordinator is not None
                        and self._hardware_matches
                        and self._all_have_scratch_arena
                        else None
                    )
                    if finalize_group is None:
                        self._scratch_arena.freeze()
                    self._scratch_arena.finalize(group=finalize_group)
                    self._scratch_arena.freeze()
                    scratch_arena.update(selected_scratch_bytes=required,
                                         parallel_selected_scratch_bytes=parallel,
                                         reserved_bytes=self._scratch_arena.nbytes)
                for callback in self._finalizers:
                    callback()
            self.synchronize()
            self.tuning_report = {
                "workload_schema": self._workload_schema, "namespace": self.namespace.to_dict(),
                "autotune_effort": self.autotune_effort,
                "native_dense_activations": self.native_dense_activations,
                "requests": len(requests), "compile_workers": self.compile_workers,
                "tuning_replicas": 1 if self.tuning_replica is None else self.tuning_replica.replicas,
                "race_budget_bytes": self.race_budget, "headroom_bytes": self.headroom_bytes,
                "cache_hits": sum(result.cache_hits for result in results),
                "benchmarked_candidates": sum(result.benchmarked_candidates for result in results),
                "restored_candidates": sum(result.restored_candidates for result in results),
                "rejected_candidates": sum(result.rejected_candidates for result in results),
                "elapsed_seconds": sum(result.elapsed_seconds for result in results),
                "parent_cute_compilations": sum(result.parent_cute_compilations for result in results),
                "parent_triton_compilations": sum(result.parent_triton_compilations for result in results),
                "selection_counts": dict(Counter(item["source"] for item in selections)),
                "selections": selections, "scratch_arena": scratch_arena,
                "shared_benchmark_bytes": sum(int(getattr(value, "nbytes", 0))
                                              for value in self._benchmark_resources.values()),
                "borrowed_benchmark_bytes": sum(int(getattr(value, "borrowed_nbytes", 0))
                                                for value in self._benchmark_resources.values()),
                "allocated_shared_benchmark_bytes": sum(int(getattr(value, "allocated_nbytes",
                    getattr(value, "nbytes", 0))) for value in self._benchmark_resources.values()),
                "search_limits": dict(self._search_limits),
            }
            self._tune_status = "releasing"
            return self.tuning_report
        except BaseException:
            self._tune_status = "failed"
            raise
        finally:
            try:
                failures = []
                for result in reversed(results):
                    try:
                        result.close()
                    except BaseException as error:
                        failures.append(error)
                if len(failures) == 1:
                    raise failures[0]
                if failures:
                    raise BaseExceptionGroup("preparation result cleanup failed", failures)
            except BaseException:
                self._tune_status = "failed"
                raise
            finally:
                result = None
                results.clear()
                requests = batch = batches = job = jobs = ()
                request = None
                callback = None
                self._clear_tuning_owners()
                try:
                    gc.collect()
                    self._restore_benchmark_resources()
                except BaseException:
                    self._tune_status = "failed"
                    raise
            if self._tune_status == "releasing":
                try:
                    with torch.cuda.device(self.device.ordinal):
                        torch.cuda.empty_cache()
                        torch.accelerator.memory.empty_host_cache()
                    self._tune_status = "ready"
                except BaseException:
                    self._tune_status = "failed"
                    raise
            self._replica_coordinator = None
            if self._tune_status == "ready" and self.tuning_replica is not None and self.tuning_replica.index:
                from .tuning_replicas import TuningComplete

                if self._coordinator is not None:
                    self._coordinator.barrier("tuning_complete", self._coordinator.ranks)
                self.close()
                raise TuningComplete()

    @contextmanager
    def capture(self):
        if self._tune_status != "ready":
            raise RuntimeError("graph capture requires completed tuning and binding finalization")
        with super().capture():
            yield

    def freeze(self):
        if self._tune_status != "ready":
            raise RuntimeError("preparation freeze requires completed tuning and binding finalization")
        return super().freeze()

    def _clear_tuning_owners(self):
        self._benchmark_resources.clear()
        self._finalizers.clear()
        self._recorded_requests.clear()

    def reclaim_programs(self):
        terminal = self.state == "CLOSED"
        if terminal:
            # Include Ignition's tuning owners in b12x's terminal heap collection.
            self._clear_tuning_owners()
        super().reclaim_programs()
        if terminal:
            self._terminal_collected = True

    def close(self):
        if get_ident() != self._preparation_thread:
            raise RuntimeError("preparation cleanup requires the owning thread")
        if self._tune_status == "closed":
            return
        try:
            try:
                super().close()
            finally:
                self._clear_tuning_owners()
                if not self._terminal_collected:
                    gc.collect()
                    self._terminal_collected = True
                self._restore_benchmark_resources()
                self.synchronize()
                if self._scratch_arena is not None:
                    self._scratch_arena._finalizers.clear()
                self._scratch_arena = None
        except BaseException:
            self._tune_status = "failed"
            raise
        else:
            self._tune_status = "closed"


def declare(session, requests, *, coordinator=None):
    """Collect model requests, or prepare immediately in a standalone b12x session."""
    if isinstance(session, RecordedPreparationSession):
        session.declare(requests, coordinator=coordinator)
    else:
        options = {} if coordinator is None else {"coordinator": coordinator}
        session.prepare(requests, **options)


def register_finalizer(session, callback, *, workspace=None):
    """Bind after model tuning, or immediately after standalone preparation."""
    if not isinstance(session, RecordedPreparationSession):
        callback()
    if isinstance(workspace, ScratchArena):
        workspace.register_finalizer(callback)
    elif isinstance(session, RecordedPreparationSession):
        session.register_finalizer(callback)


def benchmark_resource(session, key, factory):
    if isinstance(session, RecordedPreparationSession):
        return session.benchmark_resource(key, factory)
    return factory()
