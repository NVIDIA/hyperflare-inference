# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Local tuning replicas with independent serving and candidate-sharding groups."""

from dataclasses import dataclass, fields, replace
from datetime import timedelta
import importlib
import multiprocessing
import os
from pathlib import Path
import pickle
import sys
from tempfile import TemporaryDirectory
import time

_REPLICA_JOIN_TIMEOUT_SECONDS = 60.0
_REPLICA_TERMINATE_TIMEOUT_SECONDS = 10.0


@dataclass(frozen=True)
class TuningReplica:
    rendezvous: str
    index: int
    replicas: int
    tensor_parallel: int

    @property
    def processes(self):
        return self.replicas * self.tensor_parallel


class TuningComplete(BaseException):
    """A preparation-only replica finished tuning and may release its model."""


def _cross_replica_diverted(peers):
    """True when cross-replica peers authorize cache/tuning or raise a finish error on this poll."""
    return (
        all(item[3] is not None for item in peers)
        or all(item[4] for item in peers)
        or (any(item[0] for item in peers) and any(item[3] is not None or item[4] for item in peers))
    )


def authorization(states, *, replica, rank, tensor_parallel, ranks, share_across_ranks=False):
    """Release replica-local subgroup collectives and local candidate exchanges across replicas or all ranks."""
    from .collectives import _authorize_collective_subgroup, _tuning_results

    peers = states if share_across_ranks else states[rank::tensor_parallel]
    if all(item[3] is not None for item in peers):
        return {"cache": tuple(item[3] for item in peers)}
    if all(item[4] for item in peers):
        keys = [sorted(value.key for value in item[4]) for item in peers]
        if any(value != keys[0] for value in keys[1:]):
            raise RuntimeError(
                "tuning ranks declared different candidate races"
                if share_across_ranks
                else "corresponding tuning ranks declared different candidate races"
            )
        results = _tuning_results(value for item in peers for value in item[4])
        return {"tuning": results[0] if len(results) == 1 else results}
    if any(item[0] for item in peers) and any(item[3] is not None or item[4] for item in peers):
        raise RuntimeError(
            "a tuning rank finished before its peers"
            if share_across_ranks
            else "a tuning replica finished before its corresponding rank"
        )
    group_ranks = tuple(ranks)
    local = states[replica * tensor_parallel:(replica + 1) * tensor_parallel]
    diverted_ranks = ()
    if not share_across_ranks:
        # Ranks taking cross-replica cache/tuning on this poll cannot simultaneously enter
        # replica-local subgroup collectives or collective-tuning exchanges.
        diverted_ranks = tuple(
            group_ranks[idx]
            for idx in range(tensor_parallel)
            if _cross_replica_diverted(states[idx::tensor_parallel])
        )
    return _authorize_collective_subgroup(
        local,
        group_ranks,
        group_ranks[rank],
        diverted_ranks=diverted_ranks,
        finish_error="a tuning rank finished before its replica's collective",
        conflict_error="collective declarations differ within a tuning replica",
    )


def _any_replica_can_advance(states, *, replicas, tensor_parallel, ranks, share_across_ranks=False):
    """True when at least one process across all replicas can advance without deadlocking."""
    from .collectives import _blocked_operation, _plan_subgroup_authorizations

    group_ranks = tuple(ranks)
    if share_across_ranks:
        if _cross_replica_diverted(states):
            return True
    else:
        for rank in range(tensor_parallel):
            if _cross_replica_diverted(states[rank::tensor_parallel]):
                return True
    for replica in range(replicas):
        local = states[replica * tensor_parallel:(replica + 1) * tensor_parallel]
        if any(not state[0] and _blocked_operation(state, group_ranks)[0] is None for state in local):
            return True
        if any(
            _plan_subgroup_authorizations(
                local,
                group_ranks,
                operations=(5, 1),
                conflict_error="collective declarations differ within a tuning replica",
            ).values()
        ):
            return True
    return False


class ReplicaPreparation:
    def __init__(self, role, rank, *, ranks, share_across_ranks=False):
        import torch.distributed as dist

        self.role, self.rank, self.ranks = role, rank, tuple(ranks)
        self.share_across_ranks = share_across_ranks
        self.operation_ranks = {}
        self.store = dist.FileStore(role.rendezvous, role.processes)
        # This group is independent of torch.distributed's default TP group.
        self.group = dist.ProcessGroupGloo(self.store, role.index * role.tensor_parallel + rank,
                                          role.processes, timedelta(minutes=5))

    def gather(self, value):
        import torch

        payload = pickle.dumps(value, protocol=5)
        size = torch.tensor([len(payload)], dtype=torch.int64)
        lengths = [torch.empty_like(size) for _ in range(self.role.processes)]
        self.group.allgather([lengths], [size]).wait()
        buffer = torch.zeros(max(item.item() for item in lengths), dtype=torch.uint8)
        buffer[:len(payload)] = torch.frombuffer(bytearray(payload), dtype=torch.uint8)
        buffers = [torch.empty_like(buffer) for _ in lengths]
        self.group.allgather([buffers], [buffer]).wait()
        return [pickle.loads(bytes(data[:length.item()].tolist()))
                for data, length in zip(buffers, lengths, strict=True)]

    def prepare(self, session, requests, *, progress, autotune):
        from .collectives import _format_deadlock, _remember_operation_ranks_for_rank

        job = state = None
        error = None
        allowed = {"collective_key": None}
        try:
            while True:
                try:
                    if job is None:
                        job = session.begin(requests, autotune=autotune)
                    if state is None or not state.done:
                        state = job.advance(**allowed)
                        if progress is not None:
                            progress(state)
                except Exception as failure:
                    error = failure
                pending = () if state is None else tuple((item.key, item.ranks) for item in state.ready_collectives)
                states = self.gather((state is not None and state.done, pending,
                    None if error is None else f"{type(error).__name__}: {error}",
                    None if state is None else state.ready_cache,
                    () if state is None else tuple(state.ready_tuning),
                    None if state is None else state.ready_collective_tuning))
                local_start = self.role.index * self.role.tensor_parallel
                local_states = states[local_start:local_start + self.role.tensor_parallel]
                _remember_operation_ranks_for_rank(
                    self.operation_ranks, local_states, self.ranks[self.rank]
                )
                if failures := [(index, item[2]) for index, item in enumerate(states) if item[2] is not None]:
                    raise RuntimeError(f"local tuning preparation failed: {failures}") from error
                if all(item[0] for item in states):
                    return job.result()
                allowed = authorization(states, replica=self.role.index, rank=self.rank,
                                        tensor_parallel=self.role.tensor_parallel, ranks=self.ranks,
                                        share_across_ranks=self.share_across_ranks)
                if allowed == {"collective_key": None} and not _any_replica_can_advance(
                    states,
                    replicas=self.role.replicas,
                    tensor_parallel=self.role.tensor_parallel,
                    ranks=self.ranks,
                    share_across_ranks=self.share_across_ranks,
                ):
                    raise RuntimeError(
                        "local tuning preparation deadlocked across replicas: "
                        f"{_format_deadlock(tuple(range(self.role.processes)), states)}"
                    )
        except BaseException as failure:
            if job is not None:
                try:
                    if state is not None and state.done:
                        job.result().close()
                    else:
                        job.close()
                except BaseException as cleanup:
                    failure.add_note(f"tuning cleanup failed: {cleanup!r}")
            raise


def _resolve_recipe(prepare, recipe_name):
    from ignition.declaration import Recipe
    from ignition.registry import current_recipes

    for recipe in current_recipes():
        if recipe.name == recipe_name:
            return recipe
    module = importlib.import_module(prepare.__module__)
    for value in vars(module).values():
        if isinstance(value, Recipe) and value.name == recipe_name:
            return value
    return module.RECIPE


def _replica(parent, prepare, recipe_name, snapshot, values, gpu_uuids, options, extra_source_roots,
             initial_options=None):
    os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(gpu_uuids)
    from ignition import runtime_patches

    runtime_patches.apply()
    import flare_heliopause

    flare_heliopause.bind_parent_lifetime(parent)
    import torch
    from ignition.planning import Plan
    from .core_snapshot import bind_export_options
    from .core_storage import CoreStorage
    from .source_identity import source_roots

    recipe = _resolve_recipe(prepare, recipe_name)
    with source_roots(extra_source_roots), bind_export_options(initial_options):
        plan = Plan(recipe=recipe, **values)
        torch.cuda.set_device(0)
        with CoreStorage(
            world=plan.world_size,
            worker_sm_count=plan.worker_sm_count,
        ) as storage:
            try:
                from .prepared_weights import PreparedCoreSource

                if isinstance(snapshot, PreparedCoreSource):
                    with snapshot.open() as importer:
                        prepare(importer, plan, compile_forwards=False, retain_graphs=False, progress=None,
                                core_storage=storage, **options)
                else:
                    prepare(snapshot, plan, compile_forwards=False, retain_graphs=False, progress=None,
                            core_storage=storage, **options)
            except TuningComplete:
                torch.cuda.synchronize()
            else:
                raise RuntimeError("a tuning replica continued beyond kernel preparation")


def _close_prepared(prepared) -> None:
    close = getattr(prepared, "close", None)
    if not callable(close):
        return
    active = sys.exc_info()[1]
    try:
        close()
    except Exception as close_error:
        if active is None:
            raise
        active.add_note(f"cleanup prepared.close() also failed: {close_error}")


def _shutdown_replicas(
    processes, *, timeout: float = _REPLICA_TERMINATE_TIMEOUT_SECONDS
) -> None:
    live = []
    for worker in processes:
        if worker.is_alive():
            live.append(worker)
        else:
            worker.join(timeout=0)
    if not live:
        return
    for worker in live:
        if worker.is_alive():
            try:
                worker.terminate()
            except ProcessLookupError:
                pass
    deadline = time.monotonic() + timeout
    for worker in live:
        if worker.is_alive():
            worker.join(timeout=max(0.0, deadline - time.monotonic()))
        else:
            worker.join(timeout=0)
    survivors = [worker for worker in live if worker.is_alive()]
    for worker in survivors:
        try:
            worker.kill()
        except ProcessLookupError:
            pass
    for worker in survivors:
        worker.join()


def prepare_recipe(prepare, snapshot, plan, **options):
    """Prepare serving ranks while optional replicas contribute kernel candidates."""
    from contextlib import nullcontext

    compile_gpus = getattr(plan, "compile_gpus", ())
    if compile_gpus:
        from .compile_pool import bind_compile_gpus

        compile_scope = bind_compile_gpus(compile_gpus)
    else:
        compile_scope = nullcontext()
    if not plan.tuning_gpus:
        with compile_scope:
            return prepare(snapshot, plan, **options)
    if options.get("ranks") is not None:
        raise ValueError("local tuning replicas cannot replace multi-host preparation")
    from .compile_pool import current_compile_gpus

    effective_compile_gpus = compile_gpus or current_compile_gpus()
    if effective_compile_gpus:
        non_serving_tuning = plan.tuning_gpus[plan.world_size:]
        tuning_indices = {gpu.index for gpu in non_serving_tuning}
        tuning_uuids = {gpu.uuid.strip().lower() for gpu in non_serving_tuning if getattr(gpu, "uuid", None)}
        for gpu in effective_compile_gpus:
            gpu_idx = getattr(gpu, "index", gpu if type(gpu) is int else None)
            gpu_uuid = getattr(gpu, "uuid", gpu if isinstance(gpu, str) else None)
            if (
                (gpu_idx is not None and gpu_idx in tuning_indices)
                or (isinstance(gpu_uuid, str) and gpu_uuid.strip().lower() in tuning_uuids)
            ):
                raise ValueError("compile_gpus cannot overlap non-serving tuning_gpus replicas")
    from .core_snapshot import _OPTIONS
    from .prepared_weights import PreparedWeightImporter
    from .source_identity import current_source_roots

    worker_snapshot = snapshot.source if isinstance(snapshot, PreparedWeightImporter) else snapshot
    extra_source_roots = current_source_roots()
    initial_options = _OPTIONS.get()
    replicas = len(plan.tuning_gpus) // plan.world_size
    processes = []
    context = multiprocessing.get_context("spawn")
    with TemporaryDirectory(prefix="flare-tuning-") as directory:
        role = TuningReplica(str(Path(directory) / "gloo"), 0, replicas, plan.world_size)
        root = replace(plan, tuning_replica=role)
        values = {field.name: getattr(root, field.name) for field in fields(root) if field.name != "recipe"}
        values["checkpoint"] = replace(plan.checkpoint,
            scale_compressed_device_bytes=dict(plan.checkpoint.scale_compressed_device_bytes),
            online_quantized_device_bytes=dict(plan.checkpoint.online_quantized_device_bytes))
        prepared = None
        completed = False
        try:
            for replica in range(1, replicas):
                gpus = plan.tuning_gpus[replica * plan.world_size:(replica + 1) * plan.world_size]
                peer = dict(values, gpus=gpus, tuning_replica=replace(role, index=replica), compile_gpus=())
                worker = context.Process(target=_replica,
                    args=(os.getpid(), prepare, plan.recipe.name, worker_snapshot, peer,
                          tuple(gpu.uuid for gpu in gpus),
                          {"kernel_cache": options.get("kernel_cache")},
                          extra_source_roots, initial_options), name=f"flare-tuning-{replica}")
                worker.start()
                processes.append(worker)
            with compile_scope:
                prepared = prepare(snapshot, root, **options)
            deadline = time.monotonic() + _REPLICA_JOIN_TIMEOUT_SECONDS
            for worker in processes:
                worker.join(timeout=max(0.0, deadline - time.monotonic()))
                if worker.exitcode != 0:
                    raise RuntimeError(f"tuning replica {worker.name} exited with {worker.exitcode}")
            completed = True
            return prepared
        finally:
            try:
                if not completed and prepared is not None:
                    _close_prepared(prepared)
            finally:
                _shutdown_replicas(processes, timeout=_REPLICA_TERMINATE_TIMEOUT_SECONDS)
