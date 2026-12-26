# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Ranks compile each forward variant once, and ranks on separate hosts receive the others by path."""

import multiprocessing
import os
from pathlib import Path

import pytest


def _rank(rank, world, store, home, owned, outcome):
    import torch.distributed as dist

    from ignition.preparation.aot import _share_artifacts

    # Each rank's working directory stands in for its host's disk; artifact paths are identical.
    os.chdir(home)
    try:
        dist.init_process_group("gloo", init_method=f"file://{store}", rank=rank, world_size=world)
        _share_artifacts(owned, dist.group.WORLD, tuple(range(world)))
        outcome.put((rank, {path: Path(path).read_bytes() for path in ("forwards/a.bin", "forwards/b.bin")}))
        dist.destroy_process_group()
    except Exception as error:  # noqa: BLE001 - The parent reports every rank's failure.
        outcome.put((rank, repr(error)))


def test_each_variant_compiles_on_the_least_loaded_rank_that_binds_it():
    from ignition.preparation.aot import _variant_compilers

    shared = [{name: "shared" for name in "abcdef"}] * 4
    assert list(_variant_compilers(shared).values()) == [0, 1, 2, 3, 0, 1]
    # Rank zero samples; its peers consume, so neither variant compiles on a rank that cannot bind it.
    sampled = [{"decode": "sample", "resume": "sample"}] + [{"decode": "consume", "resume": "consume"}] * 3
    assert _variant_compilers(sampled) == {("decode", "sample"): 0, ("decode", "consume"): 1,
                                           ("resume", "sample"): 0, ("resume", "consume"): 2}


def test_every_rank_receives_what_it_lacks_from_the_rank_that_compiled_it(tmp_path):
    context = multiprocessing.get_context("fork")
    homes = [tmp_path / f"host{rank}" for rank in range(3)]
    for home in homes:
        (home / "forwards").mkdir(parents=True)
    (homes[0] / "forwards/a.bin").write_bytes(b"compiled a")
    (homes[1] / "forwards/b.bin").write_bytes(b"compiled b")
    # Rank two compiled nothing, already holds a, and holds a stale b.
    (homes[2] / "forwards/a.bin").write_bytes(b"compiled a")
    (homes[2] / "forwards/b.bin").write_bytes(b"stale b")
    owned = [["forwards/a.bin"], ["forwards/b.bin"], []]
    outcome = context.Queue()
    processes = [context.Process(target=_rank, args=(rank, 3, tmp_path / "store", homes[rank], owned, outcome))
                 for rank in range(3)]
    for process in processes:
        process.start()
    results = dict(outcome.get(timeout=60) for _ in processes)
    for process in processes:
        process.join(timeout=60)
    expected = {"forwards/a.bin": b"compiled a", "forwards/b.bin": b"compiled b"}
    assert results == {rank: expected for rank in range(3)}


def _rank_distinct_roots(rank, world, store, cache_root, owned, outcome):
    import torch.distributed as dist

    from ignition.preparation.aot import _share_artifacts

    try:
        dist.init_process_group("gloo", init_method=f"file://{store}", rank=rank, world_size=world)
        _share_artifacts(owned, dist.group.WORLD, tuple(range(world)), root=cache_root)
        outcome.put((rank, {name: (cache_root / name).read_bytes() for name in ("a.bin", "b.bin")}))
        dist.destroy_process_group()
    except Exception as error:  # noqa: BLE001 - The parent reports every rank's failure.
        outcome.put((rank, repr(error)))


def test_share_artifacts_resolves_relative_paths_against_each_hosts_own_root(tmp_path):
    context = multiprocessing.get_context("fork")
    roots = [tmp_path / "alice_cache" / "forwards", tmp_path / "bob_cache" / "forwards"]
    for root in roots:
        root.mkdir(parents=True)
    (roots[0] / "a.bin").write_bytes(b"host-a")
    (roots[1] / "b.bin").write_bytes(b"host-b")
    owned = [["a.bin"], ["b.bin"]]
    outcome = context.Queue()
    processes = [context.Process(target=_rank_distinct_roots,
                                 args=(rank, 2, tmp_path / "store", roots[rank], owned, outcome))
                 for rank in range(2)]
    for process in processes:
        process.start()
    results = dict(outcome.get(timeout=60) for _ in processes)
    for process in processes:
        process.join(timeout=60)
        assert process.exitcode == 0
    expected = {"a.bin": b"host-a", "b.bin": b"host-b"}
    assert results == {0: expected, 1: expected}


def test_ranks_lend_missing_compilations_until_lending_finishes_no_sooner():
    from ignition.preparation.aot import _balance_compilations

    # Rank zero's sampling variants leave it most of a TP16 catalog; lending levels every rank at three waves.
    assigned = _balance_compilations([13] + [2] * 15, [1] * 16)
    assert max(map(len, assigned)) == 3 and len(assigned[0]) == 3
    assert sorted(job for jobs in assigned for job in jobs) == sorted(
        [(0, index) for index in range(13)] + [(rank, index) for rank in range(1, 16) for index in range(2)])
    # Ranks keep their own forwards, and a rank with two workers finishes two per wave.
    assigned = _balance_compilations([9, 0, 0], [2, 1, 1])
    assert [len(jobs) for jobs in assigned] == [5, 2, 2]
    assert all(owner == 0 for jobs in assigned for owner, _ in jobs)
    assert _balance_compilations([1, 1], [1, 1]) == [[(0, 0)], [(1, 0)]]
    # A rank whose GPU has no room for a compiler lends every forward it owns.
    assigned = _balance_compilations([13, 2, 2, 2], [1, 1, 0, 1])
    assert assigned[2] == [] and sorted(job for jobs in assigned for job in jobs) == sorted(
        [(0, index) for index in range(13)] + [(rank, index) for rank in (1, 2, 3) for index in range(2)])
    assert max(map(len, assigned)) == 7


class _Forward:
    def __init__(self, variant):
        self.compilation_variant = variant


class _CompilerMetadata:
    pass


class _Artifact:
    def __init__(self, execute, payload=b""):
        from inspect import signature
        from types import SimpleNamespace

        from ignition.preparation.aot import StorageBackend
        from torch._dynamo.guards import GuardManagerWrapper

        backend = StorageBackend.__new__(StorageBackend)
        backend.artifact = SimpleNamespace(inner_fn=SimpleNamespace(compiled_fn=execute))
        backend._serialized_artifact = b"portable backend"
        backend._cuda_allocation_sizes = ()
        backend._tuning_frozen = False
        guards = SimpleNamespace(check=lambda arguments: isinstance(arguments["forward"], _Forward),
                                 check_verbose=lambda arguments: "forward type differs")
        self._artifacts = SimpleNamespace(signature=signature(lambda forward: None),
            runtime_env=SimpleNamespace(closure=()), guard_manager=GuardManagerWrapper(root=guards),
            compiled_fn=backend, guards_state=b"portable guards", compiler_graph=_CompilerMetadata())
        self.fn = execute
        self.payload = payload

    def __call__(self, owner):
        self.fn(owner)

    def save_compiled_function(self, path):
        Path(path).write_bytes(self.payload)


def _replace_gpu_preparation():
    from types import SimpleNamespace
    import torch
    from ignition.preparation import compile_pool, inductor_tuning

    class Selections(inductor_tuning.InductorSelections):
        def register(self, bound):
            state = bound.artifact._artifacts
            self.forwards[id(bound)] = state.compiled_fn, state.compiler_graph, {}

        def freeze(self, bound):
            self.forwards[id(bound)][0]._tuning_frozen = True

    inductor_tuning.InductorSelections = Selections
    compile_pool.compiler_resources = lambda *args, **kwargs: compile_pool.CompilerResources(
        1, 128 << 30, 16, 32 << 30, 8 << 30)
    torch.cuda.current_stream = lambda device: SimpleNamespace(synchronize=lambda: None)


class _Pool:
    """Compiles by writing the artifact path with the compiling rank, as a worker would."""

    workers = 1

    def __init__(self, device, **kwargs):
        self.workers = kwargs.get("workers", 1)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass

    def submit(self, forward, path):
        from ignition.preparation.forward_metadata import dumps

        return self.submit_payload(dumps(forward), path)

    def submit_payload(self, payload, path):
        from concurrent.futures import Future
        import torch.distributed as dist

        from ignition.preparation.forward_metadata import loads

        forward = loads(payload)
        Path(path).write_text(f"{forward.compilation_variant} compiled by rank {dist.get_rank()}")
        future = Future()
        future.set_result(None)
        return future


def _lending_rank(rank, world, store, root, outcome, lifecycle=None, fail_shutdown=False, scenario=None):
    from contextlib import nullcontext
    from types import SimpleNamespace

    import torch.distributed as dist

    from ignition.preparation import aot, compile_pool

    messages = []
    try:
        class Pool(_Pool):
            def __exit__(self, *args):
                if lifecycle is not None:
                    started, closed, finished = lifecycle
                    if rank == 0:
                        assert started.wait(20), "borrowed compilation did not start"
                        assert not finished.is_set(), "borrowed compilation finished before owner shutdown"
                        closed.set()
                if fail_shutdown and rank == 0:
                    raise RuntimeError("compiler shutdown failed on rank 0")

            def submit_payload(self, payload, path):
                from ignition.preparation.forward_metadata import loads

                if scenario == "two_hosts":
                    assert hosts[loads(payload).rank] == hosts[rank], "forward metadata crossed hosts"
                if scenario == "worker_failure" and rank == 1:
                    from concurrent.futures import Future

                    future = Future()
                    future.set_exception(RuntimeError("forward worker failed on rank 1"))
                    return future
                if lifecycle is not None and rank == 1 and loads(payload).compilation_variant == "sample":
                    started, closed, finished = lifecycle
                    started.set()
                    assert closed.wait(20), "idle owner retained its compiler while borrowed work was running"
                    result = super().submit_payload(payload, path)
                    finished.set()
                    return result
                return super().submit_payload(payload, path)

        compile_pool.CompilePool = Pool
        _replace_gpu_preparation()
        hosts = ("a", "b", "a", "b") if scenario == "two_hosts" else ("host",) * world
        if scenario == "two_hosts":
            os.chdir(root / hosts[rank])
            root = Path("forwards")
        if scenario in ("two_hosts", "zero_owners", "no_capacity", "worker_failure"):
            capacity = (rank in (2, 3) if scenario == "two_hosts" else rank == 1)
            if scenario == "no_capacity":
                capacity = False
            compile_pool.compiler_resources = lambda *args, **kwargs: compile_pool.CompilerResources(
                int(capacity), 40 << 30, 16, 32 << 30, 8 << 30)
        aot.ForwardCache._load = lambda self, forward, path, required=False, before_run=None: aot.BoundForward(
            _Artifact(lambda owner: None, Path(path).read_bytes()), forward, True)
        aot.ForwardCache._allocation_sizes = lambda self, path: ()
        dist.init_process_group("gloo", init_method=f"file://{store}", rank=rank, world_size=world)
        cache = aot.ForwardCache.__new__(aot.ForwardCache)
        cache.root, cache.device, cache.headroom_bytes, cache.options = root, "cpu", 0, aot.MappingProxyType({})
        cache.compile_workers = None
        cache.lock_gpu_clocks = False
        variant = "sample" if rank == 0 else "consume"
        functions = {name: _Forward(variant) for name in "abcd"}
        for forward in functions.values():
            forward.rank = rank
        coordinator = SimpleNamespace(group=dist.group.WORLD, ranks=tuple(range(world)), hosts=hosts,
            spans_hosts=len(set(hosts)) > 1,
            local_ranks=world, barrier=lambda key, ranks: dist.monitored_barrier(group=dist.group.WORLD))
        selected = cache._prepare_ranks(functions, {name: name for name in functions}, coordinator,
                                        progress=messages.append,
                                        materialize=lambda: None, warmup=nullcontext, before_run=None)
        if scenario == "two_hosts":
            outcome.put((rank, (sorted(selected), sorted(path.read_text() for path in root.glob("*.bin")))))
        else:
            outcome.put((rank, sorted(selected)))
    except Exception:  # noqa: BLE001 - The parent reports every rank's failure.
        import traceback

        outcome.put((rank, (traceback.format_exc(), messages)))
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def test_one_host_lends_a_ranks_missing_compilations_to_idle_ranks(tmp_path):
    context = multiprocessing.get_context("fork")
    root = tmp_path / "forwards"
    root.mkdir()
    outcome = context.Queue()
    processes = [context.Process(target=_lending_rank, args=(rank, 3, tmp_path / "store", root, outcome))
                 for rank in range(3)]
    for process in processes:
        process.start()
    results = dict(outcome.get(timeout=120) for _ in processes)
    for process in processes:
        process.join(timeout=60)
    assert results == {rank: list("abcd") for rank in range(3)}
    # Rank zero owns four sampling variants and its peers two consuming variants each: rank zero lends one.
    compiled = sorted(path.read_text() for path in root.glob("*.bin"))
    assert compiled.count("sample compiled by rank 0") == 3
    assert compiled.count("sample compiled by rank 1") == 1
    assert len(compiled) == 8 and not list((root / "lent").iterdir())


def test_idle_compiler_closes_before_a_peer_finishes_borrowed_work(tmp_path):
    context = multiprocessing.get_context("fork")
    root = tmp_path / "forwards"
    root.mkdir()
    outcome = context.Queue()
    lifecycle = tuple(context.Event() for _ in range(3))
    processes = [context.Process(target=_lending_rank,
        args=(rank, 3, tmp_path / "store", root, outcome, lifecycle)) for rank in range(3)]
    try:
        for process in processes:
            process.start()
        results = dict(outcome.get(timeout=90) for _ in processes)
        for process in processes:
            process.join(timeout=30)
            assert process.exitcode == 0
        assert results == {rank: list("abcd") for rank in range(3)}
        assert all(event.is_set() for event in lifecycle)
        assert len(list(root.glob("*.bin"))) == 8
        assert not list((root / "lent").iterdir())
    finally:
        for process in processes:
            if process.is_alive():
                process.terminate()
                process.join(timeout=30)


def test_compiler_shutdown_failure_is_reported_to_every_rank(tmp_path):
    context = multiprocessing.get_context("fork")
    root = tmp_path / "forwards"
    root.mkdir()
    outcome = context.Queue()
    processes = [context.Process(target=_lending_rank,
        args=(rank, 3, tmp_path / "store", root, outcome, None, True)) for rank in range(3)]
    try:
        for process in processes:
            process.start()
        results = dict(outcome.get(timeout=90) for _ in processes)
        for process in processes:
            process.join(timeout=30)
            assert process.exitcode == 0
        assert set(results) == set(range(3))
        assert all("compiler shutdown failed on rank 0" in result[0] for result in results.values())
        assert len(list(root.glob("*.bin"))) == 8
        assert not list((root / "lent").iterdir())
    finally:
        for process in processes:
            if process.is_alive():
                process.terminate()
                process.join(timeout=30)


@pytest.mark.parametrize("scenario", ["zero_owners", "two_hosts", "no_capacity", "worker_failure"])
def test_host_admission_lends_to_local_workers_and_reports_failures_collectively(tmp_path, scenario):
    context = multiprocessing.get_context("fork")
    world = 4 if scenario == "two_hosts" else 3
    root = tmp_path / "forwards"
    root.mkdir()
    if scenario == "two_hosts":
        for host in ("a", "b"):
            (root / host / "forwards").mkdir(parents=True)
    outcome = context.Queue()
    processes = [context.Process(target=_lending_rank,
        args=(rank, world, tmp_path / "store", root, outcome, None, False, scenario)) for rank in range(world)]
    try:
        for process in processes:
            process.start()
        results = dict(outcome.get(timeout=120) for _ in processes)
        for process in processes:
            process.join(timeout=30)
            assert process.exitcode == 0
        if scenario == "two_hosts":
            for selected, compiled in results.values():
                assert selected == list("abcd")
                assert len(compiled) == 8
                assert compiled.count("sample compiled by rank 2") == 4
                assert all("rank 2" in item or "rank 3" in item for item in compiled)
            assert results[0] == results[1] == results[2] == results[3]
        elif scenario == "zero_owners":
            assert results == {rank: list("abcd") for rank in range(world)}
            assert all("rank 1" in path.read_text() for path in root.glob("*.bin"))
        else:
            reason = "no capacity for a forward compiler" if scenario == "no_capacity" else "forward worker failed on rank 1"
            for rank, result in results.items():
                assert isinstance(result, tuple), f"rank {rank} did not fail: {result}"
                failure, messages = result
                assert reason in failure
                # The phase must end as failed, not complete, before the error is raised.
                assert any(message.startswith("Compile model forwards failed in") for message in messages)
                assert not any(message.startswith("Compile model forwards complete in") for message in messages)
        assert not list(root.rglob("*.forward"))
        assert not list(root.rglob("*.tmp"))
    finally:
        for process in processes:
            if process.is_alive():
                process.terminate()
                process.join(timeout=30)


def _cached_rank(rank, world, store, root, deferred, outcome):
    import gc
    import weakref
    from contextlib import nullcontext
    from types import SimpleNamespace

    import torch.distributed as dist

    from ignition.preparation import aot, compile_pool

    try:
        compile_pool.CompilePool = _Pool
        _replace_gpu_preparation()
        restored, portable, warmed = [], [], []

        def load(self, forward, path, required=False, before_run=None):
            if required:
                gc.collect()
                assert all(reference() is None for reference in portable), "previous portable artifact is retained"
            artifact = _Artifact(warmed.append)
            bound = aot.BoundForward(artifact, forward, True)
            if not required:
                restored.append(weakref.ref(bound))
            else:
                portable.extend((weakref.ref(artifact), weakref.ref(artifact._artifacts.compiler_graph)))
            return bound

        def materialize():
            gc.collect()
            assert restored and all(reference() is None for reference in restored)

        aot.ForwardCache._load = load
        aot.ForwardCache._allocation_sizes = lambda self, path: ()
        dist.init_process_group("gloo", init_method=f"file://{store}", rank=rank, world_size=world)
        cache = aot.ForwardCache.__new__(aot.ForwardCache)
        cache.root, cache.device, cache.headroom_bytes, cache.options = root, "cpu", 0, aot.MappingProxyType({})
        cache.compile_workers = None
        cache.lock_gpu_clocks = False
        functions = {name: _Forward("shared") for name in "abcd"}
        signatures = {name: name for name in functions}
        for name, forward in functions.items():
            cache._path(forward, name=f"{name}.shared", signature=name).write_text("cached")
        dist.barrier()
        coordinator = SimpleNamespace(group=dist.group.WORLD, ranks=tuple(range(world)), spans_hosts=False,
            hosts=("host",) * world,
            local_ranks=world, barrier=lambda key, ranks: dist.monitored_barrier(group=dist.group.WORLD))
        selected = cache._prepare_ranks(functions, signatures, coordinator, progress=None,
            materialize=materialize if deferred else None, warmup=nullcontext, before_run=None)
        assert set(warmed) == set(functions.values())
        assert all(warmed.count(forward) == 2 for forward in functions.values())
        assert all(bound.cache_hit for bound in selected.values())
        gc.collect()
        assert all(reference() is None for reference in portable)
        for bound in selected.values():
            assert bound.prepare_capture() == 0
            bound()
        assert all(warmed.count(forward) == 3 for forward in functions.values())
        bound = selected["a"]
        owner, bound.owner = bound.owner, object()
        with pytest.raises(aot.BindingMismatch, match="compiled guards"):
            bound()
        bound.owner = owner
        assert all(warmed.count(forward) == 3 for forward in functions.values())
        outcome.put((rank, sorted(selected)))
        dist.destroy_process_group()
    except Exception:
        import traceback

        outcome.put((rank, traceback.format_exc()))


@pytest.mark.parametrize("deferred", [False, True])
def test_cached_catalog_releases_restoration_owners_before_rebinding(tmp_path, deferred):
    context = multiprocessing.get_context("fork")
    root = tmp_path / "forwards"
    root.mkdir()
    outcome = context.Queue()
    processes = [context.Process(target=_cached_rank,
        args=(rank, 3, tmp_path / "store", root, deferred, outcome)) for rank in range(3)]
    for process in processes:
        process.start()
    results = dict(outcome.get(timeout=120) for _ in processes)
    for process in processes:
        process.join(timeout=60)
        assert process.exitcode == 0
    assert results == {rank: list("abcd") for rank in range(3)}


def _probe_heartbeat_intervals(store, outcome):
    from datetime import timedelta

    import torch
    import torch.distributed as dist

    from ignition.preparation.aot import _compilation_timeouts, _group_timeout_seconds

    try:
        dist.init_process_group("gloo", init_method=f"file://{store}", rank=0, world_size=1,
                                timeout=timedelta(seconds=2))
        try:
            world_timeout = _group_timeout_seconds(dist.group.WORLD)
            world_pair = _compilation_timeouts(dist.group.WORLD)
            default_timeout = _group_timeout_seconds(None)
            default_pair = _compilation_timeouts(None)
            direct_backend = dist.group.WORLD._get_backend(torch.device("cpu"))
            direct_timeout = _group_timeout_seconds(direct_backend)
            direct_pair = _compilation_timeouts(direct_backend)
            long_group = dist.new_group([0], backend="gloo", timeout=timedelta(hours=2))
            long_timeout = _group_timeout_seconds(long_group)
            long_pair = _compilation_timeouts(long_group)
            outcome.put((
                "ok",
                world_timeout, world_pair,
                default_timeout, default_pair,
                direct_timeout, direct_pair,
                long_timeout, long_pair,
            ))
        finally:
            dist.destroy_process_group()
    except Exception:  # noqa: BLE001 - Report child probe failures to parent.
        import traceback

        outcome.put(("error", traceback.format_exc()))


def test_compilation_heartbeat_interval_tracks_gloo_timeout(tmp_path):
    from datetime import timedelta
    from types import SimpleNamespace

    from ignition.preparation.aot import (
        _COMPILATION_HEARTBEAT_SECONDS,
        _compilation_timeouts,
        _group_timeout_seconds,
    )
    from ignition.preparation.rank_group import _PREPARATION_TIMEOUT

    assert _group_timeout_seconds(object()) is None
    assert _compilation_timeouts(object()) == (_COMPILATION_HEARTBEAT_SECONDS, _PREPARATION_TIMEOUT.total_seconds())
    synthetic = SimpleNamespace(options=SimpleNamespace(_timeout=timedelta(seconds=8)))
    assert _compilation_timeouts(synthetic) == (pytest.approx(2.0), pytest.approx(8.0))
    synthetic_tiny = SimpleNamespace(options=SimpleNamespace(_timeout=timedelta(milliseconds=2)))
    assert _compilation_timeouts(synthetic_tiny) == (pytest.approx(0.0005), pytest.approx(0.002))

    context = multiprocessing.get_context("fork")
    outcome = context.Queue()
    process = context.Process(target=_probe_heartbeat_intervals, args=(tmp_path / "store", outcome))
    process.start()
    try:
        result = outcome.get(timeout=30)
        process.join(timeout=30)
        assert process.exitcode == 0
        assert result[0] == "ok", result
        (
            _,
            world_timeout, world_pair,
            default_timeout, default_pair,
            direct_timeout, direct_pair,
            long_timeout, long_pair,
        ) = result
        assert world_timeout == pytest.approx(2.0)
        assert world_pair == (pytest.approx(0.5), pytest.approx(2.0))
        assert default_timeout == pytest.approx(2.0)
        assert default_pair == (pytest.approx(0.5), pytest.approx(2.0))
        assert direct_timeout == pytest.approx(2.0)
        assert direct_pair == (pytest.approx(0.5), pytest.approx(2.0))
        assert long_timeout == pytest.approx(7200.0)
        assert long_pair == (_COMPILATION_HEARTBEAT_SECONDS, pytest.approx(7200.0))
    finally:
        if process.is_alive():
            process.terminate()
            process.join(timeout=30)


def _heartbeat_rank(rank, world, store, root, outcome, *, mode, timeout_seconds, release_peer=None):
    from concurrent.futures import Future, ThreadPoolExecutor
    from contextlib import nullcontext
    from datetime import timedelta
    import threading
    import time
    from types import SimpleNamespace

    import torch.distributed as dist

    from ignition.preparation import aot, compile_pool

    messages = []
    submitted = []
    closed_event = threading.Event()
    close_entered = None
    close_exited = None
    started = None
    try:
        real_compile_pool = compile_pool.CompilePool

        class HeartbeatPool(_Pool):
            def __init__(self, device, **kwargs):
                super().__init__(device, **kwargs)
                self._executor = ThreadPoolExecutor(max_workers=self.workers)
                self._real_pool = None
                if mode == "peer_failure_abort" and rank == 2:
                    from torch._inductor.compile_worker.subproc_pool import SubprocKind, SubprocPool

                    self._real_pool = real_compile_pool(device, workers=self.workers)
                    self._real_pool.pool = SubprocPool(self.workers, kind=SubprocKind.SPAWN)

            def __exit__(self, *args):
                nonlocal close_entered, close_exited
                close_entered = None if started is None else time.monotonic() - started
                if mode == "slow_shutdown_after_failure" and rank == 1:
                    time.sleep(2.8)
                if mode == "wedged_close_dead_peer" and rank in (0, 2):
                    threading.Event().wait(20)
                if mode in ("wedged_close_healthy", "wedged_close_after_failure") and rank == 1:
                    threading.Event().wait(20)
                closed_event.set()
                if self._real_pool is not None:
                    self._real_pool.__exit__(*args)
                self._executor.shutdown(wait=True)
                close_exited = None if started is None else time.monotonic() - started

            def submit_payload(self, payload, path):
                submitted.append(str(path))
                if mode == "slow_healthy" and rank in (1, 2):
                    # Steady per-forward progress: rank 1 finishes (~2.4 s) while rank 2 compiles past 3.0 s.
                    delay = 0.6 if rank == 1 else 1.2

                    def compile_slow():
                        time.sleep(delay)
                        super(HeartbeatPool, self).submit_payload(payload, path).result()

                    return self._executor.submit(compile_slow)
                if mode == "peer_failure_abort":
                    if rank == 1:
                        future = Future()
                        future.set_exception(RuntimeError("worker failure on rank 1"))
                        return future
                    if rank == 2:
                        return self._real_pool.pool.submit(time.sleep, 30)
                if mode == "slow_shutdown_after_failure":
                    if rank == 1:
                        future = Future()
                        future.set_exception(RuntimeError("worker failure on rank 1"))
                        return future
                    if rank == 2:
                        def wait_for_abort():
                            assert closed_event.wait(20), "busy rank did not close compiler after peer failure"
                            super(HeartbeatPool, self).submit_payload(payload, path).result()

                        return self._executor.submit(wait_for_abort)
                if mode == "wedged_close_after_failure" and rank == 1:
                    future = Future()
                    future.set_exception(RuntimeError("worker failure on rank 1"))
                    return future
                if mode == "dead_peer":
                    if rank == 1:
                        def crash_rank():
                            time.sleep(0.2)
                            os._exit(1)

                        return self._executor.submit(crash_rank)
                    if rank == 2:
                        def block_until_close():
                            closed_event.wait(20)

                        return self._executor.submit(block_until_close)
                if mode == "wedged_close_dead_peer":
                    if rank == 1:
                        def crash_rank():
                            time.sleep(0.2)
                            os._exit(1)

                        return self._executor.submit(crash_rank)
                    if rank == 2:
                        # Unresolved Future keeps rank 2 mid-compile without blocking ThreadPoolExecutor atexit.
                        return Future()
                if mode == "wedged_worker" and rank == 1:
                    return Future()
                if mode == "hung_peer" and rank == 1:
                    assert release_peer is not None
                    release_peer.wait(20)
                return super().submit_payload(payload, path)

        compile_pool.CompilePool = HeartbeatPool
        _replace_gpu_preparation()
        if mode in ("slow_healthy", "slow_shutdown_after_failure", "dead_peer"):
            capacity = int(rank in (1, 2))
        elif mode in ("hung_peer", "wedged_worker", "wedged_close_healthy", "wedged_close_after_failure"):
            capacity = int(rank == 1)
        else:
            capacity = 1
        compile_pool.compiler_resources = lambda *args, **kwargs: compile_pool.CompilerResources(
            capacity, 128 << 30, 16, 32 << 30, 8 << 30)
        aot.ForwardCache._load = lambda self, forward, path, required=False, before_run=None: aot.BoundForward(
            _Artifact(lambda owner: None, Path(path).read_bytes()), forward, True)
        aot.ForwardCache._allocation_sizes = lambda self, path: ()
        dist.init_process_group("gloo", init_method=f"file://{store}", rank=rank, world_size=world,
                                timeout=timedelta(seconds=timeout_seconds))
        cache = aot.ForwardCache.__new__(aot.ForwardCache)
        cache.root, cache.device, cache.headroom_bytes, cache.options = root, "cpu", 0, aot.MappingProxyType({})
        cache.compile_workers = None
        cache.lock_gpu_clocks = False
        variant = "sample" if rank == 0 else "consume"
        functions = {name: _Forward(variant) for name in "abcd"}
        for forward in functions.values():
            forward.rank = rank
        coordinator = SimpleNamespace(
            group=dist.group.WORLD, ranks=tuple(range(world)), hosts=("host",) * world,
            spans_hosts=False, local_ranks=world,
            barrier=lambda key, ranks: dist.monitored_barrier(group=dist.group.WORLD),
        )
        started = time.monotonic()
        selected = cache._prepare_ranks(functions, {name: name for name in functions}, coordinator,
                                        progress=messages.append,
                                        materialize=lambda: None, warmup=nullcontext, before_run=None)
        outcome.put((rank, ("ok", sorted(selected), time.monotonic() - started, len(submitted))))
    except Exception:  # noqa: BLE001 - The parent inspects every rank's failure.
        import traceback

        elapsed = 0.0 if started is None else time.monotonic() - started
        outcome.put((rank, ("error", traceback.format_exc(), messages, len(submitted),
                            closed_event.is_set(), elapsed, close_entered, close_exited)))
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def _run_heartbeat_ranks(tmp_path, *, world, mode, timeout_seconds, expected_results=None,
                         result_timeout=45, use_release_event=False):
    context = multiprocessing.get_context("fork")
    root = tmp_path / "forwards"
    root.mkdir()
    outcome = context.Queue()
    release_peer = context.Event() if use_release_event else None
    processes = [
        context.Process(
            target=_heartbeat_rank,
            args=(rank, world, tmp_path / "store", root, outcome),
            kwargs={"mode": mode, "timeout_seconds": timeout_seconds, "release_peer": release_peer},
        )
        for rank in range(world)
    ]
    count = world if expected_results is None else expected_results
    try:
        for process in processes:
            process.start()
        results = dict(outcome.get(timeout=result_timeout) for _ in range(count))
        if release_peer is not None:
            release_peer.set()
        for process in processes:
            process.join(timeout=30)
        exitcodes = [process.exitcode for process in processes]
        return root, results, exitcodes
    finally:
        if release_peer is not None:
            release_peer.set()
        for process in processes:
            if process.is_alive():
                process.terminate()
                process.join(timeout=30)


def test_long_healthy_compilation_exceeding_gloo_timeout_completes(tmp_path):
    root, results, exitcodes = _run_heartbeat_ranks(
        tmp_path, world=3, mode="slow_healthy", timeout_seconds=3.0,
    )
    assert exitcodes == [0, 0, 0]
    for rank in range(3):
        status, selected, elapsed, submitted_count = results[rank]
        assert status == "ok", results[rank]
        assert selected == list("abcd")
        assert elapsed >= 4.2
        assert (submitted_count == 0) if rank == 0 else (submitted_count > 0)
    assert len(list(root.glob("*.bin"))) == 8
    assert not list(root.rglob("*.forward"))
    assert not list(root.rglob("*.tmp"))


def test_peer_compiler_failure_aborts_busy_rank_and_propagates_collectively(tmp_path):
    root, results, exitcodes = _run_heartbeat_ranks(
        tmp_path, world=3, mode="peer_failure_abort", timeout_seconds=6.0,
    )
    assert exitcodes == [0, 0, 0]
    for rank in range(3):
        status, failure, messages, submitted_count, closed, elapsed, _, _ = results[rank]
        assert status == "error", results[rank]
        assert "forward compilation failed: [(1, 'RuntimeError: worker failure on rank 1')]" in failure
        assert "timed out" not in failure.lower()
        assert elapsed < 15.0
        assert any(message.startswith("Compile model forwards failed in") for message in messages)
        assert not any(message.startswith("Compile model forwards complete in") for message in messages)
        if rank == 2:
            # Real SubprocPool shutdown terminates the 30 s in-flight job without adding a spurious error.
            assert submitted_count == 1
            assert closed
    assert not list(root.rglob("*.forward"))
    assert not list(root.rglob("*.tmp"))


def test_slow_compiler_shutdown_after_failure_keeps_heartbeating_and_aborts_peers(tmp_path):
    root, results, exitcodes = _run_heartbeat_ranks(
        tmp_path, world=3, mode="slow_shutdown_after_failure", timeout_seconds=4.0,
    )
    assert exitcodes == [0, 0, 0]
    for rank in range(3):
        status, failure, messages, submitted_count, closed, elapsed, _, _ = results[rank]
        assert status == "error", results[rank]
        assert "forward compilation failed: [(1, 'RuntimeError: worker failure on rank 1')]" in failure
        assert "timed out" not in failure.lower()
        assert elapsed >= 2.5
        assert any(message.startswith("Compile model forwards failed in") for message in messages)
        assert not any(message.startswith("Compile model forwards complete in") for message in messages)
        if rank == 2:
            assert submitted_count == 1
            assert closed
    rank1_close_exited = results[1][7]
    rank2_close_entered = results[2][6]
    assert rank1_close_exited is not None and rank2_close_entered is not None
    # Rank two must observe failing status and begin closing well before rank one finishes shutting down.
    assert rank2_close_entered < rank1_close_exited - 1.0
    assert not list(root.rglob("*.forward"))
    assert not list(root.rglob("*.tmp"))


@pytest.mark.parametrize(
    ("mode", "expected_error"),
    [
        ("wedged_close_healthy", "TimeoutError: compiler shutdown timed out after 2.0s"),
        ("wedged_close_after_failure", "RuntimeError: worker failure on rank 1"),
    ],
)
def test_wedged_compiler_shutdown_times_out_and_fails_collectively(tmp_path, mode, expected_error):
    root, results, exitcodes = _run_heartbeat_ranks(
        tmp_path, world=2, mode=mode, timeout_seconds=2.0, result_timeout=20,
    )
    assert exitcodes == [0, 0]
    for rank in range(2):
        status, failure, messages, _, _, elapsed, _, _ = results[rank]
        assert status == "error", results[rank]
        assert f"forward compilation failed: [(1, '{expected_error}')]" in failure
        assert 1.8 <= elapsed < 10.0
        assert any(message.startswith("Compile model forwards failed in") for message in messages)
        assert not any(message.startswith("Compile model forwards complete in") for message in messages)
    assert not list(root.rglob("*.forward"))
    assert not list(root.rglob("*.tmp"))


def test_dead_peer_during_compilation_is_detected_by_idle_and_busy_ranks(tmp_path):
    root, results, exitcodes = _run_heartbeat_ranks(
        tmp_path, world=3, mode="dead_peer", timeout_seconds=6.0, expected_results=2, result_timeout=30,
    )
    assert set(results) == {0, 2}
    assert exitcodes == [0, 1, 0]
    for rank in (0, 2):
        status, failure, messages, _, closed, elapsed, _, _ = results[rank]
        assert status == "error", results[rank]
        assert "RuntimeError:" in failure
        assert "timed out" not in failure.lower()
        assert "compiler shutdown failed" not in failure
        assert elapsed < 4.5
        assert any(message.startswith("Compile model forwards failed in") for message in messages)
        assert not any(message.startswith("Compile model forwards complete in") for message in messages)
        if rank == 2:
            assert closed
    assert not list(root.rglob("*.forward"))
    assert not list(root.rglob("*.tmp"))


def test_dead_peer_during_wedged_compiler_close_bounds_join(tmp_path):
    root, results, exitcodes = _run_heartbeat_ranks(
        tmp_path, world=3, mode="wedged_close_dead_peer", timeout_seconds=6.0, expected_results=2, result_timeout=20,
    )
    assert set(results) == {0, 2}
    assert exitcodes == [0, 1, 0]
    # Rank 0 hits the dead peer during close heartbeats; rank 2 hits it during compilation.
    for rank in (0, 2):
        status, failure, messages, _, _, elapsed, _, _ = results[rank]
        assert status == "error", results[rank]
        assert "RuntimeError:" in failure
        assert "compiler shutdown still running" in failure
        assert elapsed < 5.5
        assert any(message.startswith("Compile model forwards failed in") for message in messages)
        assert not any(message.startswith("Compile model forwards complete in") for message in messages)
    assert not list(root.rglob("*.forward"))
    assert not list(root.rglob("*.tmp"))


def test_unresponsive_peer_still_hits_gloo_timeout(tmp_path):
    root, results, exitcodes = _run_heartbeat_ranks(
        tmp_path, world=2, mode="hung_peer", timeout_seconds=2.5,
        expected_results=1, result_timeout=15, use_release_event=True,
    )
    assert set(results) == {0}
    assert exitcodes == [0, 0]
    status, failure, messages, _, _, elapsed, _, _ = results[0]
    assert status == "error"
    assert "RuntimeError:" in failure
    assert "timed out" in failure.lower() or "timeout" in failure.lower()
    assert 2.0 <= elapsed < 10.0
    assert any(message.startswith("Compile model forwards failed in") for message in messages)
    assert not any(message.startswith("Compile model forwards complete in") for message in messages)
    assert not list(root.rglob("*.forward"))
    assert not list(root.rglob("*.tmp"))


def test_wedged_compiler_worker_fails_when_no_progress_exceeds_timeout(tmp_path):
    root, results, exitcodes = _run_heartbeat_ranks(
        tmp_path, world=2, mode="wedged_worker", timeout_seconds=2.0, result_timeout=20,
    )
    assert exitcodes == [0, 0]
    for rank in range(2):
        status, failure, messages, _, _, elapsed, _, _ = results[rank]
        assert status == "error", results[rank]
        assert "forward compilation failed: [(1, 'TimeoutError: forward compilation made no progress for 2.0s')]" in failure
        assert 1.8 <= elapsed < 10.0
        assert any(message.startswith("Compile model forwards failed in") for message in messages)
        assert not any(message.startswith("Compile model forwards complete in") for message in messages)
    assert not list(root.rglob("*.forward"))
    assert not list(root.rglob("*.tmp"))


def test_forward_cache_key_distinguishes_shared_memory_limits(monkeypatch, tmp_path):
    from types import SimpleNamespace
    import torch
    from ignition.preparation import aot

    props = SimpleNamespace(
        name="NVIDIA GB10",
        major=12,
        minor=1,
        multi_processor_count=48,
        shared_memory_per_block_optin=232448,
        shared_memory_per_multiprocessor=232448,
    )
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda device: props)
    base = aot.ForwardCache(namespace={"m": 1}, device="cuda:0", root=tmp_path)

    props_block = SimpleNamespace(**{**vars(props), "shared_memory_per_block_optin": 101376})
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda device: props_block)
    smaller_block = aot.ForwardCache(namespace={"m": 1}, device="cuda:0", root=tmp_path)

    props_mp = SimpleNamespace(**{**vars(props), "shared_memory_per_multiprocessor": 101376})
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda device: props_mp)
    smaller_mp = aot.ForwardCache(namespace={"m": 1}, device="cuda:0", root=tmp_path)

    assert len({base.root, smaller_block.root, smaller_mp.root}) == 3
    assert len({base._hardware_key, smaller_block._hardware_key, smaller_mp._hardware_key}) == 3


class _FakeTritonConfig:
    def __init__(self, block_m):
        self.block_m = block_m


class _FakeTritonKernel:
    def __init__(self, cubin_raw):
        self.cubin_raw = cubin_raw
        self.cubin_path = None


class _FakeStaticTritonResult:
    def __init__(self, block_m, cubin_raw, device=0):
        self.config = _FakeTritonConfig(block_m)
        self.kernel = _FakeTritonKernel(cubin_raw)
        self.compile_meta = {"device": device, "device_type": "cuda"}


class _FakeTritonTuner:
    def __init__(self, kernel_name, block_m, cubin_raw, device=0):
        self.inductor_meta = {"kernel_name": kernel_name}
        self.triton_meta = {"device": device}
        self.compile_results = [_FakeStaticTritonResult(block_m, cubin_raw, device=device)]
        self.launchers = [object()]
        self._cached_launcher = None
        self.installed = False

    def autotune_to_one_config(self, *args, **kwargs):
        pass

    def _combo_sequential_autotune(self, *args, **kwargs):
        pass

    def coordinate_descent_tuning(self, *args, **kwargs):
        pass

    def bench(self, *args, **kwargs):
        pass

    def _precompile_config(self, *args, **kwargs):
        return self.compile_results[0]

    def _prune_compile_results_to_launcher(self, launcher):
        pass

    def _make_launchers(self):
        self.launchers = [object()]
        self.installed = True


def _heterogeneous_aot_and_inductor_rank(rank, store, root, mode, outcome):
    from contextlib import nullcontext
    from types import SimpleNamespace
    import torch
    import torch.distributed as dist
    from ignition.preparation import aot, compile_pool, inductor_tuning

    try:
        dist.init_process_group("gloo", init_method=f"file://{store}", rank=rank, world_size=2)
        compiled_by = []
        share_calls = []

        class Pool(_Pool):
            def submit_payload(self, payload, path):
                from ignition.preparation.forward_metadata import loads

                fwd = loads(payload)
                compiled_by.append((fwd.rank, Path(path).name))
                Path(path).parent.mkdir(parents=True, exist_ok=True)
                Path(path).write_text(f"owner={fwd.rank}:sm={fwd.sm}")
                from concurrent.futures import Future

                fut = Future()
                fut.set_result(None)
                return fut

        observed_frozen = []

        class RealCohortSelections(inductor_tuning.InductorSelections):
            def register(self, bound):
                state = bound.artifact._artifacts
                tuner = _FakeTritonTuner(
                    kernel_name="triton_red_fused_0",
                    block_m=128 if rank == 0 else 64,
                    cubin_raw=b"cubin-48sm" if rank == 0 else b"cubin-40sm",
                    device=0,
                )
                # Rank 0 and rank 1 share the same kernel identity, plus rank 0 has an extra
                # kernel identity when hardware differs (proving inventory check does not fail).
                bindings = {"k0": ("shared_triton_id", None, tuner)}
                if rank == 0 and mode == "heterogeneous_multihost":
                    extra = _FakeTritonTuner("triton_extra_0", 256, b"cubin-extra", device=0)
                    bindings["k1"] = ("rank0_only_id", None, extra)
                for identity, _, t in bindings.values():
                    self.instances.setdefault(identity, {})[id(t)] = t
                self.forwards[id(bound)] = state.compiled_fn, state.compiler_graph, bindings

            def freeze(self, bound, *, update_serialized=True):
                backend, _, bindings = self.forwards[id(bound)]
                backend._tuning_frozen = True
                tuner = bindings["k0"][2]
                observed_frozen.append((
                    self.reconcile_across_ranks,
                    tuner.compile_results[0].config.block_m,
                    tuner.compile_results[0].kernel.cubin_raw,
                    tuner.installed,
                ))

        compile_pool.CompilePool = Pool
        compile_pool.compiler_resources = lambda *args, **kwargs: compile_pool.CompilerResources(
            1, 128 << 30, 16, 32 << 30, 8 << 30
        )
        inductor_tuning.InductorSelections = RealCohortSelections
        inductor_tuning._prune_static_compile_results = lambda tuner, *, require_single=True: tuner.compile_results[0]
        inductor_tuning._materialize_selected_cubin = lambda result: None
        torch.cuda.current_stream = lambda device: SimpleNamespace(synchronize=lambda: None)

        orig_share_artifacts = aot._share_artifacts

        def tracking_share(owned, group, ranks, root=None):
            share_calls.append(owned)
            return orig_share_artifacts(owned, group, ranks, root=root)

        aot._share_artifacts = tracking_share

        def strict_load(self, forward, path, required=False, before_run=None):
            text = Path(path).read_text()
            expected = f"owner={forward.rank}:sm={forward.sm}"
            if text != expected:
                raise aot.BindingMismatch(f"loaded foreign artifact {text!r}, expected {expected!r}")
            return aot.BoundForward(_Artifact(lambda owner: None, text.encode()), forward, True)

        aot.ForwardCache._load = strict_load
        aot.ForwardCache._allocation_sizes = lambda self, path: ()

        cache = aot.ForwardCache.__new__(aot.ForwardCache)
        if mode == "heterogeneous_multihost":
            host_root = root / f"host{rank}" / "forwards"
            sm = 48 if rank == 0 else 40
            cache._forwards_root = host_root
            cache.root = host_root / f"hw_{sm}sm"
            cache._hardware_key = ("NVIDIA GB10", 12, 1, 232448, 232448, sm)
            cache._shared_hardware = True
            hosts = ("host0", "host1")
        elif mode == "same_host_divergent_scratch":
            shared_root = root / "forwards"
            sm = 48
            cache._forwards_root = shared_root
            cache.root = shared_root / "hw_48sm"
            cache._hardware_key = ("NVIDIA GB10", 12, 1, 232448, 232448, 48)
            cache._shared_hardware = False
            hosts = ("host0", "host0")
        else:
            raise ValueError(mode)
        cache.root.mkdir(parents=True, exist_ok=True)
        cache.device = "cpu"
        cache.headroom_bytes = 0
        cache.options = aot.MappingProxyType({})
        cache.compile_workers = None
        cache.lock_gpu_clocks = False

        fwd = _Forward("shared")
        fwd.rank = rank
        fwd.sm = sm
        functions = {"decode1": fwd}
        coordinator = SimpleNamespace(
            group=dist.group.WORLD,
            ranks=(0, 1),
            hosts=hosts,
            spans_hosts=len(set(hosts)) > 1,
            local_ranks=1 if len(set(hosts)) > 1 else 2,
            barrier=lambda key, ranks: dist.monitored_barrier(group=dist.group.WORLD),
        )
        selected = cache._prepare_ranks(
            functions,
            {"decode1": "decode1"},
            coordinator,
            progress=lambda msg: None,
            materialize=lambda: None,
            warmup=nullcontext,
            before_run=None,
        )
        assert list(selected) == ["decode1"]
        assert len(observed_frozen) == 1
        reconcile_flag, final_block_m, final_cubin, installed = observed_frozen[0]
        assert reconcile_flag is False
        outcome.put((
            rank,
            (
                "ok",
                compiled_by,
                share_calls,
                final_block_m,
                final_cubin,
                installed,
                sorted(p.name for p in cache.root.glob("*.bin")),
            ),
        ))
    except BaseException:
        import traceback

        outcome.put((rank, ("err", traceback.format_exc())))
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


@pytest.mark.parametrize("mode", ["heterogeneous_multihost", "same_host_divergent_scratch"])
def test_heterogeneous_forward_cache_and_inductor_selections_isolate_per_rank(tmp_path, mode):
    context = multiprocessing.get_context("spawn")
    outcome = context.Queue()
    store = tmp_path / f"store_{mode}"
    procs = [
        context.Process(target=_heterogeneous_aot_and_inductor_rank, args=(rank, str(store), tmp_path, mode, outcome))
        for rank in range(2)
    ]
    for proc in procs:
        proc.start()
    results = dict(outcome.get(timeout=60) for _ in procs)
    for proc in procs:
        proc.join(timeout=30)
        assert proc.exitcode == 0
    for rank in range(2):
        status = results[rank][0]
        assert status == "ok", results[rank]
    _, compiled0, share0, block0, cubin0, installed0, files0 = results[0]
    _, compiled1, share1, block1, cubin1, installed1, files1 = results[1]
    # Each rank compiled its own forward locally; zero cross-host artifact transfers occurred.
    assert [owner for owner, _ in compiled0] == [0]
    assert [owner for owner, _ in compiled1] == [1]
    assert share0 == [] and share1 == []
    # Each rank retained its own Triton winner without rank 0 overwriting rank 1.
    assert (block0, cubin0) == (128, b"cubin-48sm")
    assert (block1, cubin1) == (64, b"cubin-40sm")
    assert installed0 is False and installed1 is False
    # Same-host divergent scratch_limit disambiguates on-disk filenames so ranks do not overwrite each other.
    if mode == "same_host_divergent_scratch":
        assert len(files0) == 2 and len(files1) == 2
    else:
        assert len(files0) == 1 and len(files1) == 1


def _same_host_heterogeneous_budget_rank(rank, store, root, scenario, outcome):
    from contextlib import nullcontext
    from types import SimpleNamespace
    import torch
    import torch.distributed as dist
    from ignition.preparation import aot, compile_pool, inductor_tuning

    try:
        dist.init_process_group("gloo", init_method=f"file://{store}", rank=rank, world_size=2)
        pool_entries = []
        compiled_by = []

        class Pool(_Pool):
            def __enter__(self):
                pool_entries.append((rank, self.workers))
                return self

            def submit_payload(self, payload, path):
                from concurrent.futures import Future
                from ignition.preparation.forward_metadata import loads

                fwd = loads(payload)
                compiled_by.append(fwd.rank)
                Path(path).parent.mkdir(parents=True, exist_ok=True)
                Path(path).write_text(f"owner={fwd.rank}:sm={fwd.sm}")
                fut = Future()
                fut.set_result(None)
                return fut

        class Selections(inductor_tuning.InductorSelections):
            def register(self, bound):
                state = bound.artifact._artifacts
                self.forwards[id(bound)] = state.compiled_fn, state.compiler_graph, {}

            def freeze(self, bound, *, update_serialized=True):
                self.forwards[id(bound)][0]._tuning_frozen = True

        compile_pool.CompilePool = Pool
        # Host memory fits exactly 1 compiler worker (40 GiB available, 8 GiB headroom, 32 GiB worker).
        compile_pool.compiler_resources = lambda *args, **kwargs: compile_pool.CompilerResources(
            2, 40 << 30, 16, 32 << 30, 8 << 30
        )
        inductor_tuning.InductorSelections = Selections
        torch.cuda.current_stream = lambda device: SimpleNamespace(synchronize=lambda: None)

        def strict_load(self, forward, path, required=False, before_run=None):
            if not Path(path).exists():
                if required:
                    raise FileNotFoundError(path)
                return None
            text = Path(path).read_text()
            expected = f"owner={forward.rank}:sm={forward.sm}"
            if text != expected:
                raise aot.BindingMismatch(f"loaded foreign artifact {text!r}, expected {expected!r}")
            return aot.BoundForward(_Artifact(lambda owner: None, text.encode()), forward, True)

        aot.ForwardCache._load = strict_load
        aot.ForwardCache._allocation_sizes = lambda self, path: ()

        sm = 48 if rank == 0 else 40
        cache = aot.ForwardCache.__new__(aot.ForwardCache)
        cache._forwards_root = root / "forwards"
        cache.root = cache._forwards_root / f"hw_{sm}sm"
        cache.root.mkdir(parents=True, exist_ok=True)
        cache._hardware_key = ("NVIDIA GB10", 12, 1, 232448, 232448, sm)
        cache._shared_hardware = True
        cache.device = "cpu"
        cache.headroom_bytes = 0
        cache.options = aot.MappingProxyType({})
        cache.compile_workers = None
        cache.lock_gpu_clocks = False

        fwd = _Forward("shared")
        fwd.rank = rank
        fwd.sm = sm
        if scenario == "warm_rank0_missing_rank1" and rank == 0:
            warm_path = cache._path(fwd, name="decode1.shared", signature="decode1")
            warm_path.write_text("owner=0:sm=48")

        coordinator = SimpleNamespace(
            group=dist.group.WORLD,
            ranks=(0, 1),
            hosts=("host0", "host0"),
            spans_hosts=False,
            local_ranks=2,
            barrier=lambda key, ranks: dist.monitored_barrier(group=dist.group.WORLD),
        )
        selected = cache._prepare_ranks(
            {"decode1": fwd},
            {"decode1": "decode1"},
            coordinator,
            progress=lambda msg: None,
            materialize=lambda: None,
            warmup=nullcontext,
            before_run=None,
        )
        outcome.put((rank, ("ok", list(selected), pool_entries, compiled_by)))
    except BaseException as exc:
        outcome.put((rank, ("err", f"{type(exc).__name__}: {exc}", pool_entries)))
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def test_same_host_heterogeneous_worker_allocation_and_starvation(tmp_path):
    context = multiprocessing.get_context("spawn")

    # Case 1: counts=[0, 1] on a single host with 1-worker RAM -> rank 1 gets the worker cleanly,
    # rank 0 starts no idle CompilePool, and both ranks bind their own artifacts.
    outcome = context.Queue()
    store = tmp_path / "store_warm0"
    procs = [
        context.Process(
            target=_same_host_heterogeneous_budget_rank,
            args=(rank, str(store), tmp_path / "warm0", "warm_rank0_missing_rank1", outcome),
        )
        for rank in range(2)
    ]
    for proc in procs:
        proc.start()
    results = dict(outcome.get(timeout=60) for _ in procs)
    for proc in procs:
        proc.join(timeout=30)
        assert proc.exitcode == 0
    assert results[0] == ("ok", ["decode1"], [], [])
    assert results[1] == ("ok", ["decode1"], [(1, 1)], [1])

    # Case 2: counts=[1, 1] on a single host with 1-worker RAM -> symmetric MemoryError on both
    # ranks before either rank enters CompilePool.
    outcome2 = context.Queue()
    store2 = tmp_path / "store_starved"
    procs2 = [
        context.Process(
            target=_same_host_heterogeneous_budget_rank,
            args=(rank, str(store2), tmp_path / "starved", "both_missing_starved", outcome2),
        )
        for rank in range(2)
    ]
    for proc in procs2:
        proc.start()
    results2 = dict(outcome2.get(timeout=60) for _ in procs2)
    for proc in procs2:
        proc.join(timeout=30)
        assert proc.exitcode == 0
    for rank in range(2):
        status, message, pool_entries = results2[rank]
        assert status == "err"
        assert "MemoryError: ranks [1] have missing forwards on heterogeneous hardware" in message
        assert pool_entries == []


class _FilteredForward(_Forward):
    compilation_namespace_exclude = ("tiered_moe_offload",)


def _same_host_filtered_root_isolation_rank(rank, store, root, outcome):
    from concurrent.futures import Future
    from contextlib import nullcontext
    from types import SimpleNamespace
    import torch
    import torch.distributed as dist
    from ignition.preparation import aot, compile_pool, inductor_tuning

    try:
        dist.init_process_group("gloo", init_method=f"file://{store}", rank=rank, world_size=2)
        compiled_paths = []

        class Pool(_Pool):
            def submit(self, forward, path, **kwargs):
                compiled_paths.append(str(path))
                Path(path).parent.mkdir(parents=True, exist_ok=True)
                Path(path).write_text(f"owner={forward.rank}")
                fut = Future()
                fut.set_result(None)
                return fut

        class Selections(inductor_tuning.InductorSelections):
            def register(self, bound):
                state = bound.artifact._artifacts
                self.forwards[id(bound)] = state.compiled_fn, state.compiler_graph, {}

            def freeze(self, bound, *, update_serialized=True):
                self.forwards[id(bound)][0]._tuning_frozen = True

        compile_pool.CompilePool = Pool
        compile_pool.compiler_resources = lambda *args, **kwargs: compile_pool.CompilerResources(
            4, 128 << 30, 16, 32 << 30, 8 << 30
        )
        inductor_tuning.InductorSelections = Selections
        torch.cuda.current_stream = lambda device: SimpleNamespace(synchronize=lambda: None)

        def strict_load(self, forward, path, required=False, before_run=None):
            if not Path(path).exists():
                if required:
                    raise FileNotFoundError(path)
                return None
            text = Path(path).read_text()
            expected = f"owner={forward.rank}"
            if text != expected:
                raise aot.BindingMismatch(f"loaded foreign artifact {text!r}, expected {expected!r}")
            return aot.BoundForward(_Artifact(lambda owner: None, text.encode()), forward, True)

        aot.ForwardCache._load = strict_load
        aot.ForwardCache._allocation_sizes = lambda self, path: ()

        cache = aot.ForwardCache.__new__(aot.ForwardCache)
        cache._forwards_root = root / "forwards"
        cache._namespace = {"model": "qwen38", "tiered_moe_offload": f"mode-{rank}"}
        cache._key_tail = ("tail",)
        cache._sources_digest = "00" * 32
        cache._excluded_roots = {}
        cache.root = cache._forwards_root / f"primary_rank{rank}"
        cache.root.mkdir(parents=True, exist_ok=True)
        cache._hardware_key = ("NVIDIA GB10", 12, 1, 232448, 232448, 48)
        cache._shared_hardware = False
        cache.device = "cpu"
        cache.headroom_bytes = 0
        cache.options = aot.MappingProxyType({})
        cache.compile_workers = None
        cache.lock_gpu_clocks = False

        fwd = _FilteredForward("shared")
        fwd.rank = rank
        filtered_root = cache._root_for(fwd.compilation_namespace_exclude)
        assert filtered_root != cache.root

        coordinator = SimpleNamespace(
            group=dist.group.WORLD,
            ranks=(0, 1),
            hosts=("host0", "host0"),
            spans_hosts=False,
            local_ranks=2,
            barrier=lambda key, ranks: dist.monitored_barrier(group=dist.group.WORLD),
        )
        selected = cache._prepare_ranks(
            {"vision": fwd},
            {"vision": "vision"},
            coordinator,
            progress=lambda msg: None,
            materialize=lambda: None,
            warmup=nullcontext,
            before_run=None,
        )
        outcome.put((rank, ("ok", list(selected), compiled_paths, str(filtered_root))))
    except BaseException as exc:
        outcome.put((rank, ("err", f"{type(exc).__name__}: {exc}")))
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def test_same_host_isolated_filtered_roots_do_not_collide_on_disk(tmp_path):
    context = multiprocessing.get_context("spawn")
    outcome = context.Queue()
    store = tmp_path / "filtered_root_store"
    procs = [
        context.Process(
            target=_same_host_filtered_root_isolation_rank,
            args=(rank, str(store), tmp_path, outcome),
        )
        for rank in range(2)
    ]
    for proc in procs:
        proc.start()
    results = dict(outcome.get(timeout=60) for _ in procs)
    for proc in procs:
        proc.join(timeout=30)
        assert proc.exitcode == 0
    assert results[0][0] == "ok" and results[1][0] == "ok"
    assert results[0][3] == results[1][3]
    assert len(results[0][2]) == 1 and len(results[1][2]) == 1
    assert Path(results[0][2][0]).parent == Path(results[0][3])
    assert Path(results[1][2][0]).parent == Path(results[1][3])
    assert results[0][2][0] != results[1][2][0]


def test_inductor_warm_bounds_skips_inventory_gather_when_reconcile_disabled(monkeypatch):
    from contextlib import nullcontext
    from types import SimpleNamespace
    import torch
    from ignition.preparation import inductor_tuning

    monkeypatch.setattr(torch.cuda, "current_stream", lambda _dev: SimpleNamespace(synchronize=lambda: None))
    gathered = []
    sel = inductor_tuning.InductorSelections("cuda:0", coordinator=SimpleNamespace(), reconcile_across_ranks=False)
    sel._gather = lambda value: (gathered.append(value), [value])[1]
    sel._check = lambda failure: None

    tuner = SimpleNamespace(
        compiled_kernels=[SimpleNamespace(config=SimpleNamespace(x=1), kernel=SimpleNamespace(cubin_raw=b"k"))],
        best_config=SimpleNamespace(x=1),
        compile_results=[SimpleNamespace(config=SimpleNamespace(x=1), kernel=SimpleNamespace(cubin_raw=b"k"))],
    )
    monkeypatch.setattr(inductor_tuning, "_selected", lambda _t: SimpleNamespace(
        config=SimpleNamespace(x=1), kernel=SimpleNamespace(cubin_raw=b"k")
    ))
    bound = SimpleNamespace()
    backend = SimpleNamespace(_tuning_frozen=True)
    sel.forwards[id(bound)] = (backend, None, {"k": ("kernel-id-0", None, tuner)})

    modified = sel._warm_bounds((bound,), lambda: None, nullcontext, variant_tag="shared")
    assert modified == frozenset()
    # Only the modified-flag exchange ran; the kernel inventory gather was skipped.
    assert gathered == [(False,)]
