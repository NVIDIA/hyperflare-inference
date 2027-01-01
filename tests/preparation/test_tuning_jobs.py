# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Tuning on <= 16 GiB Linux unified-memory GPUs splits into jobs that ranks enter together."""

from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch

from ignition.preparation import host_memory, tuning
from ignition.preparation.tuning import RecordedPreparationSession


def request(name, *, collective=False, dependencies=()):
    return SimpleNamespace(name=name, collective=object() if collective else None, dependencies=dependencies)


def jobs(requests, *, coordinator=True, unified=True):
    session = SimpleNamespace(_integrated=unified, _coordinator=object() if coordinator else None)
    return [[item.name for item in job] for job in RecordedPreparationSession._jobs(session, tuple(requests))]


def test_one_job_without_unified_memory():
    assert jobs([request("a", collective=True), request("b")], unified=False) == [["a", "b"]]


def test_jobs_end_after_matching_collectives_and_keep_dependency_groups(monkeypatch):
    monkeypatch.setattr(tuning, "_COLLECTIVES_PER_JOB", 2)
    # Rank zero declares local sampling requests that a peer lacks; collectives match.
    rank_zero = [request("scale"), request("r0", collective=True), request("sample"), request("r1", collective=True),
                 request("moe", dependencies=("scale",)), request("r2", collective=True), request("tail")]
    peer = [request("scale"), request("r0", collective=True), request("r1", collective=True),
            request("moe", dependencies=("scale",)), request("r2", collective=True)]
    assert jobs(rank_zero) == [["r0", "sample", "r1"], ["scale", "moe", "r2", "tail"]]
    assert jobs(peer) == [["r0", "r1"], ["scale", "moe", "r2"]]


def test_single_rank_jobs_count_every_request(monkeypatch):
    monkeypatch.setattr(tuning, "_REQUESTS_PER_JOB", 2)
    assert jobs([request(name) for name in "abcde"], coordinator=False) == [["a", "b"], ["c", "d"], ["e"]]


@pytest.mark.parametrize(
    ("os_name", "integrated", "total_gib", "expected_split"),
    [
        ("posix", True, 128, False),
        ("posix", True, 64, False),
        ("posix", True, 16, True),
        ("posix", True, 8, True),
        ("posix", False, 16, False),
        ("nt", True, 16, False),
    ],
)
def test_split_tuning_jobs_only_splits_small_integrated_linux_socs(
    monkeypatch, os_name, integrated, total_gib, expected_split
):
    monkeypatch.setattr(tuning, "_REQUESTS_PER_JOB", 2)
    monkeypatch.setattr(host_memory.os, "name", os_name)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda ordinal: SimpleNamespace(is_integrated=integrated),
    )
    monkeypatch.setattr(
        host_memory,
        "device_memory_info",
        lambda ordinal: (total_gib << 29, total_gib << 30),
    )
    session = object.__new__(RecordedPreparationSession)
    session.device = SimpleNamespace(ordinal=0)
    session._coordinator = None

    assert session._split_tuning_jobs is expected_split
    reqs = tuple(request(name) for name in "abcde")
    grouped = [[item.name for item in job] for job in session._jobs(reqs)]
    if expected_split:
        assert grouped == [["a", "b"], ["c", "d"], ["e"]]
    else:
        assert grouped == [["a", "b", "c", "d", "e"]]
    # Explicit split= overrides the local device predicate without mutating session state.
    assert [[item.name for item in job] for job in session._jobs(reqs, split=not expected_split)] == (
        [["a", "b", "c", "d", "e"]] if expected_split else [["a", "b"], ["c", "d"], ["e"]]
    )


@pytest.mark.parametrize(
    ("local_gib", "same_across_ranks", "expected_local_split", "expected_job_sizes"),
    [
        (128, True, False, [4]),
        (128, False, False, [2, 2]),
        (16, True, True, [2, 2]),
        (16, False, True, [2, 2]),
    ],
)
def test_tune_synchronizes_job_splitting_and_reuses_jobs_on_reconcile(
    monkeypatch, local_gib, same_across_ranks, expected_local_split, expected_job_sizes
):
    import torch.distributed as dist

    monkeypatch.setattr(tuning, "_COLLECTIVES_PER_JOB", 2)
    monkeypatch.setattr(host_memory.os, "name", "posix")
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda ordinal: SimpleNamespace(name="NVIDIA GB10", is_integrated=True),
    )
    monkeypatch.setattr(
        host_memory,
        "device_memory_info",
        lambda ordinal: (local_gib << 29, local_gib << 30),
    )
    monkeypatch.setattr(torch.cuda, "device", lambda ordinal: nullcontext())
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(torch.accelerator.memory, "empty_host_cache", lambda: None)
    monkeypatch.setattr(tuning, "release_unused", lambda: None)
    monkeypatch.setattr(tuning, "tuning_limits", lambda *a, **kw: (4, 1 << 20))
    monkeypatch.setattr(tuning, "iter_plans", lambda req: (req.plan,))
    monkeypatch.setattr(dist, "get_rank", lambda: 0)

    class _Plan:
        def __init__(self, name):
            self.name = name
            self.component_id = "c"
            self.selection = SimpleNamespace(source="autotuned", config=1)
            self.contract = SimpleNamespace(config_payload=lambda cfg: SimpleNamespace(to_dict=lambda: {"cfg": cfg}))

    def make_req(name):
        return SimpleNamespace(
            name=name,
            collective=SimpleNamespace(key=name, ranks=(0, 1)),
            dependencies=(),
            plan=_Plan(name),
        )

    reqs = [make_req(f"c{i}") for i in range(4)]
    prepare_jobs = []
    reconcile_jobs = []
    same_checks = []
    jobs_calls = []

    class _FakeCoordinator:
        ranks = (0, 1)
        local_ranks = 1
        spans_hosts = False
        group = object()

        def same_on_every_rank(self, value):
            same_checks.append(value)
            if isinstance(value, bool):
                return same_across_ranks
            return True

        def gather_tuning_metadata(self, compute):
            return [compute()] * len(self.ranks)

        def prepare(self, session, job, *, progress=None, autotune=None, selected_configs=None):
            bucket = reconcile_jobs if selected_configs is not None else prepare_jobs
            bucket.append([item.name for item in job])
            return SimpleNamespace(
                coverage={}, cache_hits=0, benchmarked_candidates=0, restored_candidates=0,
                rejected_candidates=0, elapsed_seconds=0.0, parent_cute_compilations=0,
                parent_triton_compilations=0, close=lambda: None,
            )

        def reconcile_selections(self, requests):
            return {reqs[0].plan: 2}, True

        def agree_selections(self, selections):
            pass

    session = object.__new__(RecordedPreparationSession)
    session._require_collecting = lambda: None
    session._recorded_requests = {item.name: item for item in reqs}
    session.is_cancelled = lambda: False
    session.tuning_replica = None
    session._replica_coordinator = None
    session.autotune = True
    session._coordinator = _FakeCoordinator()
    session.device = SimpleNamespace(ordinal=0, identity=SimpleNamespace(vendor="nvidia", compute_capability=(12, 1), sm_count=48, product_name="NVIDIA GB10"))
    session._scratch_limit = None
    session.configure_tuning_shard = lambda rank, ranks: None
    session._reserve_scratch = lambda items: {}
    session.requested_compile_workers = None
    session.compile_workers = 4
    session.configure_compile_workers = lambda count: None
    session.headroom_bytes = 0
    session.race_budget = None
    session.lock_gpu_clocks = False
    session._scratch_arena = None
    session._finalizers = []
    session.synchronize = lambda: None
    session._workload_schema = 1
    session.namespace = SimpleNamespace(to_dict=lambda: {})
    session.autotune_effort = "default"
    session.native_dense_activations = False
    session._benchmark_resources = {}
    session._benchmark_restorers = {}
    session._restore_benchmark_resources = lambda: None
    session._search_limits = {}

    original_jobs = RecordedPreparationSession._jobs

    def counting_jobs(items, *, split=None):
        jobs_calls.append((len(items), split))
        return original_jobs(session, items, split=split)

    session._jobs = counting_jobs
    session.tune()

    # Every rank (including <= 16 GiB split_jobs=True ranks) must enter same_on_every_rank.
    assert expected_local_split in same_checks
    assert [len(job) for job in prepare_jobs] == expected_job_sizes
    assert reconcile_jobs == prepare_jobs
    assert len(jobs_calls) == 1
    assert jobs_calls[0][0] == 4


@pytest.mark.parametrize(
    ("gathered_splits", "expected_job_sizes"),
    [
        ([False, False], [4]),
        ([False, True], [2, 2]),
    ],
)
def test_tune_synchronizes_job_splitting_across_tuning_replicas(
    monkeypatch, gathered_splits, expected_job_sizes
):
    from ignition.preparation import tuning_replicas

    monkeypatch.setattr(tuning, "_REQUESTS_PER_JOB", 2)
    monkeypatch.setattr(host_memory.os, "name", "posix")
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda ordinal: SimpleNamespace(name="NVIDIA GB10", is_integrated=True),
    )
    monkeypatch.setattr(
        host_memory,
        "device_memory_info",
        lambda ordinal: (64 << 30, 128 << 30),
    )
    monkeypatch.setattr(torch.cuda, "device", lambda ordinal: nullcontext())
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(torch.accelerator.memory, "empty_host_cache", lambda: None)
    monkeypatch.setattr(tuning, "release_unused", lambda: None)
    monkeypatch.setattr(tuning, "tuning_limits", lambda *a, **kw: (2, 1 << 20))
    monkeypatch.setattr(tuning, "cpu_workers", lambda *a, **kw: 2)
    monkeypatch.setattr(tuning, "_local_tuning_catalog", lambda items: ())

    def make_req(name):
        plan = SimpleNamespace(
            component_id="c",
            selection=SimpleNamespace(source="autotuned", config=1),
            contract=SimpleNamespace(config_payload=lambda cfg: SimpleNamespace(to_dict=lambda: {"cfg": cfg})),
        )
        return SimpleNamespace(name=name, collective=None, dependencies=(), plan=plan)

    reqs = [make_req(f"r{i}") for i in range(4)]
    prepared_jobs = []

    from b12x.preparation import DetectedDevice, DeviceIdentity

    gb10_device = DetectedDevice(0, DeviceIdentity("nvidia", (12, 1), 48, "NVIDIA GB10"))

    class _FakeReplicaPreparation:
        def __init__(self, role, r, *, ranks, share_across_ranks=False):
            self.role = role
            self.share_across_ranks = share_across_ranks
            self._bool_gathers = 0

        def gather(self, value):
            if isinstance(value, bool):
                self._bool_gathers += 1
                # First bool gather checks _scratch_arena presence; second synchronizes _split_tuning_jobs.
                if self._bool_gathers == 1:
                    return [value, value]
                return list(gathered_splits)
            return [value, value]

        def prepare(self, session, job, *, progress=None, autotune=None):
            prepared_jobs.append([item.name for item in job])
            return SimpleNamespace(
                coverage={}, cache_hits=0, benchmarked_candidates=0, restored_candidates=0,
                rejected_candidates=0, elapsed_seconds=0.0, parent_cute_compilations=0,
                parent_triton_compilations=0, close=lambda: None,
            )

    monkeypatch.setattr(tuning_replicas, "ReplicaPreparation", _FakeReplicaPreparation)

    session = object.__new__(RecordedPreparationSession)
    session._require_collecting = lambda: None
    session._recorded_requests = {item.name: item for item in reqs}
    session.is_cancelled = lambda: False
    session.tuning_replica = SimpleNamespace(index=0, replicas=2, tensor_parallel=1, processes=2)
    session._replica_coordinator = None
    session.autotune = False
    session._coordinator = None
    session.device = gb10_device
    session._scratch_limit = None
    session.configure_tuning_shard = lambda rank, ranks: None
    session._reserve_scratch = lambda items: {}
    session.requested_compile_workers = None
    session.compile_workers = 2
    session.configure_compile_workers = lambda count: None
    session.headroom_bytes = 0
    session.race_budget = None
    session.lock_gpu_clocks = False
    session._scratch_arena = None
    session._finalizers = []
    session.synchronize = lambda: None
    session._workload_schema = 1
    session.namespace = SimpleNamespace(to_dict=lambda: {})
    session.autotune_effort = "off"
    session.native_dense_activations = False
    session._benchmark_resources = {}
    session._benchmark_restorers = {}
    session._restore_benchmark_resources = lambda: None
    session._search_limits = {}

    session.tune()
    assert [len(job) for job in prepared_jobs] == expected_job_sizes


def _gloo_mixed_tier_worker(rank, store_path, queue):
    from datetime import timedelta
    import torch.distributed as dist
    from ignition.preparation.collectives import CollectivePreparation

    dist.init_process_group(
        "gloo",
        init_method=f"file://{store_path}",
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=30),
    )
    try:
        # Rank 0 is a <= 16 GiB integrated SoC (split_jobs=True); rank 1 is 128 GiB GB10 (split_jobs=False).
        local_gib = 16 if rank == 0 else 128
        orig_collectives = tuning._COLLECTIVES_PER_JOB
        orig_os = host_memory.os.name
        orig_props = torch.cuda.get_device_properties
        orig_mem = host_memory.device_memory_info
        orig_dev = torch.cuda.device
        orig_empty = torch.cuda.empty_cache
        orig_host_empty = torch.accelerator.memory.empty_host_cache
        orig_release = tuning.release_unused
        orig_limits = tuning.tuning_limits
        orig_iter = tuning.iter_plans

        tuning._COLLECTIVES_PER_JOB = 2
        host_memory.os.name = "posix"
        torch.cuda.get_device_properties = lambda ordinal: SimpleNamespace(name="SoC", is_integrated=True)
        host_memory.device_memory_info = lambda ordinal: (local_gib << 29, local_gib << 30)
        torch.cuda.device = lambda ordinal: nullcontext()
        torch.cuda.empty_cache = lambda: None
        torch.accelerator.memory.empty_host_cache = lambda: None
        tuning.release_unused = lambda: None
        tuning.tuning_limits = lambda *a, **kw: (2, 1 << 20)
        tuning.iter_plans = lambda req: (req.plan,)
        try:
            coordinator = CollectivePreparation(dist.group.WORLD)
            prepared_jobs = []

            def fake_prepare(sess, job, *, progress=None, autotune=None, selected_configs=None):
                prepared_jobs.append([item.name for item in job])
                dist.barrier(group=coordinator.group)
                return SimpleNamespace(
                    coverage={}, cache_hits=0, benchmarked_candidates=0, restored_candidates=0,
                    rejected_candidates=0, elapsed_seconds=0.0, parent_cute_compilations=0,
                    parent_triton_compilations=0, close=lambda: None,
                )

            coordinator.prepare = fake_prepare
            coordinator.reconcile_selections = lambda reqs: ({}, False)
            coordinator.agree_selections = lambda selections: None

            def make_req(name):
                plan = SimpleNamespace(
                    component_id="c",
                    selection=SimpleNamespace(source="autotuned", config=1),
                    contract=SimpleNamespace(config_payload=lambda cfg: SimpleNamespace(to_dict=lambda: {"cfg": cfg})),
                )
                return SimpleNamespace(
                    name=name,
                    collective=SimpleNamespace(key=name, ranks=(0, 1)),
                    dependencies=(),
                    plan=plan,
                )

            reqs = [make_req(f"c{i}") for i in range(4)]
            session = object.__new__(RecordedPreparationSession)
            session._require_collecting = lambda: None
            session._recorded_requests = {item.name: item for item in reqs}
            session.is_cancelled = lambda: False
            session.tuning_replica = None
            session._replica_coordinator = None
            session.autotune = True
            session._coordinator = coordinator
            session.device = SimpleNamespace(ordinal=0, identity=None)
            session._scratch_limit = None
            session.configure_tuning_shard = lambda r, ranks: None
            session._reserve_scratch = lambda items: {}
            session.requested_compile_workers = None
            session.compile_workers = 2
            session.configure_compile_workers = lambda count: None
            session.headroom_bytes = 0
            session.race_budget = None
            session.lock_gpu_clocks = False
            session._scratch_arena = None
            session._finalizers = []
            session.synchronize = lambda: None
            session._workload_schema = 1
            session.namespace = SimpleNamespace(to_dict=lambda: {})
            session.autotune_effort = "default"
            session.native_dense_activations = False
            session._benchmark_resources = {}
            session._benchmark_restorers = {}
            session._restore_benchmark_resources = lambda: None
            session._search_limits = {}

            session.tune()
            queue.put((rank, prepared_jobs))
        finally:
            tuning._COLLECTIVES_PER_JOB = orig_collectives
            host_memory.os.name = orig_os
            torch.cuda.get_device_properties = orig_props
            host_memory.device_memory_info = orig_mem
            torch.cuda.device = orig_dev
            torch.cuda.empty_cache = orig_empty
            torch.accelerator.memory.empty_host_cache = orig_host_empty
            tuning.release_unused = orig_release
            tuning.tuning_limits = orig_limits
            tuning.iter_plans = orig_iter
    finally:
        dist.destroy_process_group()


def test_mixed_tier_gloo_ranks_synchronize_job_splitting_without_deadlock(tmp_path):
    import multiprocessing as mp

    ctx = mp.get_context("spawn")
    store_path = str(tmp_path / "gloo_store")
    queue = ctx.Queue()
    procs = [ctx.Process(target=_gloo_mixed_tier_worker, args=(rank, store_path, queue)) for rank in range(2)]
    for proc in procs:
        proc.start()
    for proc in procs:
        proc.join(timeout=30)
        assert proc.exitcode == 0, f"worker exited with {proc.exitcode}"
    results = dict([queue.get(timeout=5), queue.get(timeout=5)])
    assert results[0] == [["c0", "c1"], ["c2", "c3"]]
    assert results[1] == [["c0", "c1"], ["c2", "c3"]]


def test_jobs_explicit_split_overrides_local_integrated_flag(monkeypatch):
    monkeypatch.setattr(tuning, "_COLLECTIVES_PER_JOB", 2)
    reqs = tuple(request(f"c{i}", collective=True) for i in range(3))
    discrete = SimpleNamespace(_integrated=False, _coordinator=object())
    integrated = SimpleNamespace(_integrated=True, _coordinator=object())
    assert [[item.name for item in job] for job in RecordedPreparationSession._jobs(discrete, reqs, split=True)] == [
        ["c0", "c1"],
        ["c2"],
    ]
    assert [[item.name for item in job] for job in RecordedPreparationSession._jobs(integrated, reqs, split=False)] == [
        ["c0", "c1", "c2"],
    ]
