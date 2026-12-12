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


class _StagedForward:
    def __init__(self, name, variant, rank, namespace_exclude=("excluded",)):
        self.name = name
        self.variant = variant
        self.rank = rank
        self.namespace_exclude = namespace_exclude

    def compiled_stages(self):
        from ignition.preparation.aot import CompiledStage

        stage_fwd = _Forward(self.variant)
        stage_fwd.rank = self.rank
        return (
            CompiledStage(
                key=f"{self.name}-stage",
                forward=stage_fwd,
                example_args=None,
                variant=self.variant,
                namespace_exclude=self.namespace_exclude,
                writes="out",
            ),
        )


def _cross_host_lending_rank(rank, world, store, base_root, outcome, scenario):
    from concurrent.futures import Future
    from contextlib import nullcontext
    from types import SimpleNamespace

    import torch.distributed as dist

    from ignition.preparation import aot, compile_pool, forward_metadata
    from ignition.preparation.forward_metadata import loads

    messages = []
    submitted_payloads = []
    seen_stage_isolate = []

    try:
        real_compile_pool = compile_pool.CompilePool

        class RemoteTestPool(_Pool):
            compile_payload = staticmethod(real_compile_pool.compile_payload)

            def submit(self, forward, path, *, example_args=None, isolate_outputs=False):
                target = self.compile_payload(
                    forward, example_args=example_args, isolate_outputs=isolate_outputs,
                )
                return self.submit_payload(forward_metadata.dumps(target), path)

            def submit_payload(self, payload, path):
                submitted_payloads.append(Path(path).name)
                loaded = loads(payload)
                if isinstance(loaded, aot._StageCompilePayload):
                    seen_stage_isolate.append(loaded.isolate_outputs)
                    loaded = loaded.forward
                    payload = forward_metadata.dumps(loaded)
                if scenario in ("remote_worker_failure", "remote_worker_cleanup_failure") and rank == 0:
                    if getattr(loaded, "compilation_variant", None) == "consume":
                        future = Future()
                        future.set_exception(RuntimeError("remote borrowed worker failed on rank 0"))
                        return future
                return super().submit_payload(payload, path)

        compile_pool.CompilePool = RemoteTestPool
        _replace_gpu_preparation()

        if scenario == "three_hosts_one_capable":
            hosts = ("spark-0", "spark-1", "spark-2")
            capacity = 1 if rank == 0 else 0
            available_gib = 13 if rank == 0 else 11
            worker_gib = 34
            scope_dir = "scope-gb10"
            # Force multi-chunk P2P transfer across hosts to cover chunked send/recv framing.
            aot._REMOTE_LOAN_CHUNK_BYTES = 16
        elif scenario == "three_hosts_rank0_stranded":
            # Exact Issue #242 Comment 1 direction: rank 0's host lacks compiler capacity while
            # rank 1's host has a worker (owner rank < borrower rank).
            hosts = ("spark-0", "spark-1", "spark-2")
            capacity = 1 if rank == 1 else 0
            available_gib = 13 if rank == 1 else 11
            worker_gib = 34
            scope_dir = "scope-gb10"
            aot._REMOTE_LOAN_CHUNK_BYTES = 16
        elif scenario == "cached_peer_helps_stranded":
            hosts = ("host-a", "host-b")
            capacity = 1 if rank == 0 else 0
            available_gib = 13 if rank == 0 else 11
            worker_gib = 34
            scope_dir = "scope-gb10"
        elif scenario == "disjoint_variant_scopes":
            hosts = ("host-a", "host-b")
            capacity = 1
            available_gib = 13
            worker_gib = 34
            scope_dir = f"scope-{rank}"
        elif scenario == "cross_scope_shared_variant":
            hosts = ("host-a", "host-b", "host-c")
            capacity = 1 if rank == 0 else 0
            available_gib = 13 if rank == 0 else 11
            worker_gib = 34
            # Ranks 0 and 2 select "consume" with incompatible cache scopes; rank 1 lends it to rank 0.
            scope_dir = "scope-gb10" if rank < 2 else "scope-other"
        elif scenario == "incompatible_scopes_fails_fast":
            hosts = ("host-a", "host-b")
            capacity = 1 if rank == 0 else 0
            available_gib = 13 if rank == 0 else 11
            worker_gib = 34
            scope_dir = f"scope-{rank}"
        elif scenario in (
            "remote_setup_failure",
            "remote_worker_failure",
            "remote_worker_cleanup_failure",
            "remote_cleanup_failure",
            "remote_serialization_failure",
            "remote_borrower_disk_failure",
            "remote_borrower_midstream_write_failure",
            "remote_staged_forward",
        ):
            hosts = ("host-a", "host-b")
            capacity = 1 if rank == 0 else 0
            available_gib = 13 if rank == 0 else 11
            worker_gib = 34
            scope_dir = "scope-gb10"
            if scenario == "remote_borrower_midstream_write_failure":
                aot._REMOTE_LOAN_CHUNK_BYTES = 16
        else:
            raise ValueError(f"unknown scenario: {scenario}")

        # Distinct absolute cache directories per host verify relative-path transfer.
        host_forwards_root = base_root / f"cache-{hosts[rank]}" / "forwards"
        cache_root = host_forwards_root / scope_dir
        cache_root.mkdir(parents=True, exist_ok=True)

        compile_pool.compiler_resources = lambda *args, **kwargs: compile_pool.CompilerResources(
            capacity, available_gib << 30, 8, worker_gib << 30, 8 << 30
        )
        if scenario == "remote_serialization_failure" and rank == 1:
            real_dumps = forward_metadata.dumps

            def failing_dumps(obj):
                if getattr(obj, "compilation_variant", None) == "consume":
                    raise TypeError("unserializable remote forward metadata on rank 1")
                return real_dumps(obj)

            forward_metadata.dumps = failing_dumps

        if scenario == "remote_borrower_disk_failure" and rank == 0:
            real_replace = aot.os.replace
            replaced = 0

            def failing_replace(src, dst):
                nonlocal replaced
                if str(dst).endswith(".forward"):
                    replaced += 1
                    if replaced == 2:
                        raise OSError("simulated borrower disk full on second remote job")
                return real_replace(src, dst)

            aot.os.replace = failing_replace

        if scenario == "remote_borrower_midstream_write_failure" and rank == 0:
            real_ntf = aot.tempfile.NamedTemporaryFile
            created = 0

            class _FailingMidstreamFile:
                def __init__(self, inner, fail_on_write):
                    self._inner = inner
                    self._fail_on_write = fail_on_write
                    self._writes = 0
                    self.name = inner.name

                def write(self, data):
                    if isinstance(data, memoryview):
                        self._writes += 1
                        if self._fail_on_write and self._writes == 2:
                            raise OSError("simulated borrower midstream write ENOSPC")
                    return self._inner.write(data)

                def close(self):
                    return self._inner.close()

                def __enter__(self):
                    self._inner.__enter__()
                    return self

                def __exit__(self, *args):
                    return self._inner.__exit__(*args)

                def __getattr__(self, item):
                    return getattr(self._inner, item)

            def wrapped_ntf(*args, **kwargs):
                nonlocal created
                inner = real_ntf(*args, **kwargs)
                if str(kwargs.get("dir", "")).endswith("lent"):
                    created += 1
                    return _FailingMidstreamFile(inner, fail_on_write=(created == 2))
                return inner

            aot.tempfile.NamedTemporaryFile = wrapped_ntf

        aot.ForwardCache._load = lambda self, forward, path, required=False, before_run=None: aot.BoundForward(
            _Artifact(lambda owner: None, Path(path).read_bytes()), forward, True
        )
        aot.ForwardCache._allocation_sizes = lambda self, path: ()

        dist.init_process_group("gloo", init_method=f"file://{store}", rank=rank, world_size=world)
        cache = aot.ForwardCache.__new__(aot.ForwardCache)
        cache._forwards_root = host_forwards_root
        cache._namespace = {"model": "test", "excluded": "yes", "other": "no"}
        cache._key_tail = (scope_dir,)
        cache._sources_digest = "00" * 32
        cache._excluded_roots = {}
        cache.root = cache_root
        cache.device = "cpu"
        cache.headroom_bytes = 0
        cache.options = aot.MappingProxyType({})
        cache.compile_workers = None
        cache.lock_gpu_clocks = False

        if scenario == "remote_setup_failure" and rank == 1:
            real_relative_to = Path.relative_to

            def failing_loan_relative_to(path, other, *args, **kwargs):
                if Path(other) == cache._share_root:
                    raise OSError("simulated remote loan setup failure on rank 1")
                return real_relative_to(path, other, *args, **kwargs)

            Path.relative_to = failing_loan_relative_to
        if scenario in ("remote_cleanup_failure", "remote_worker_cleanup_failure") and rank == 0:
            import warnings
            warnings.simplefilter("error", RuntimeWarning)
            real_unlink = Path.unlink
            cleanup_failed = False

            def failing_first_cleanup(path, *args, **kwargs):
                nonlocal cleanup_failed
                if (not cleanup_failed and path.parent == cache.root / "lent"
                        and path.name.startswith("remote-")):
                    cleanup_failed = True
                    messages.append("injected cleanup failure")
                    raise OSError("simulated lent job cleanup failure on rank 0")
                return real_unlink(path, *args, **kwargs)

            Path.unlink = failing_first_cleanup

        variant = "sample" if rank == 0 else "consume"
        if scenario == "remote_staged_forward":
            # Two staged forwards with identical stage key/signature under DIFFERENT namespace_exclude
            # subdirectories share the exact same .bin filename stem, verifying collision-free borrower
            # job naming and excluded-namespace subdir placement.
            functions = {
                "a": _StagedForward("same", variant, rank, namespace_exclude=("excluded",)),
                "b": _StagedForward("same", variant, rank, namespace_exclude=("other",)),
            }
            cache._load_stage = lambda stages, path, required=False, before_run=None: aot.BoundForward(
                _Artifact(lambda owner: None, Path(path).read_bytes()), stages[0].forward, True
            )
            cache._restore_stage = lambda entries, path, deferred=False, before_run=None: (
                (cache._load_stage([stage for _, stage in entries], path), path)
                if Path(path).is_file() else (None, path)
            )
        else:
            functions = {name: _Forward(variant) for name in "abcd"}
            for forward in functions.values():
                forward.rank = rank

        if scenario == "cached_peer_helps_stranded" and rank == 0:
            for name, forward in functions.items():
                cached_path = cache._path(forward, name=f"{name}.{variant}", signature=name)
                cached_path.parent.mkdir(parents=True, exist_ok=True)
                cached_path.write_text(f"{variant} cached on rank 0")
        if scenario == "cross_scope_shared_variant" and rank == 2:
            # The incompatible rank needs no compiler; it can only receive the other scope's artifacts.
            for name, forward in functions.items():
                cached_path = cache._path(forward, name=f"{name}.{variant}", signature=name)
                cached_path.parent.mkdir(parents=True, exist_ok=True)
                cached_path.write_text(f"{variant} cached on rank 2")

        coordinator = SimpleNamespace(
            group=dist.group.WORLD,
            ranks=tuple(range(world)),
            hosts=hosts,
            spans_hosts=True,
            local_ranks=1,
            barrier=lambda key, ranks: dist.monitored_barrier(group=dist.group.WORLD),
        )
        selected = cache._prepare_ranks(
            functions,
            {name: name for name in functions},
            coordinator,
            progress=messages.append,
            materialize=lambda: None,
            warmup=nullcontext,
            before_run=None,
        )
        artifacts = sorted(
            (path.relative_to(host_forwards_root).as_posix(), path.read_text())
            for path in host_forwards_root.rglob("*.bin")
        )
        cache_hits = {name: bound.cache_hit for name, bound in selected.items()}
        outcome.put((rank, ("ok", sorted(selected), artifacts, cache_hits, messages, submitted_payloads, seen_stage_isolate)))
    except Exception:  # noqa: BLE001 - Report child failures to parent.
        import traceback

        outcome.put((rank, ("error", traceback.format_exc(), messages, submitted_payloads)))
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


@pytest.mark.parametrize(
    "scenario",
    [
        "three_hosts_one_capable",
        "three_hosts_rank0_stranded",
        "cached_peer_helps_stranded",
        "disjoint_variant_scopes",
        "cross_scope_shared_variant",
        "incompatible_scopes_fails_fast",
        "remote_setup_failure",
        "remote_worker_failure",
        "remote_worker_cleanup_failure",
        "remote_cleanup_failure",
        "remote_serialization_failure",
        "remote_borrower_disk_failure",
        "remote_borrower_midstream_write_failure",
        "remote_staged_forward",
    ],
)
def test_cross_host_lending_when_peer_host_lacks_compiler_capacity(tmp_path, scenario):
    context = multiprocessing.get_context("fork")
    world = 3 if scenario in (
        "three_hosts_one_capable", "three_hosts_rank0_stranded", "cross_scope_shared_variant",
    ) else 2
    base_root = tmp_path / "hosts"
    base_root.mkdir()
    outcome = context.Queue()
    processes = [
        context.Process(
            target=_cross_host_lending_rank,
            args=(rank, world, tmp_path / "store", base_root, outcome, scenario),
        )
        for rank in range(world)
    ]
    try:
        for process in processes:
            process.start()
        results = dict(outcome.get(timeout=120) for _ in processes)
        for process in processes:
            process.join(timeout=30)
            assert process.exitcode == 0
        if scenario in ("three_hosts_one_capable", "three_hosts_rank0_stranded"):
            compiler_rank = 0 if scenario == "three_hosts_one_capable" else 1
            for rank in range(world):
                assert results[rank][0] == "ok", results[rank]
                _, selected, artifacts, cache_hits, messages, submitted, _ = results[rank]
                assert selected == list("abcd")
                assert len(artifacts) == 8
                assert [text for _, text in artifacts].count(f"sample compiled by rank {compiler_rank}") == 4
                assert [text for _, text in artifacts].count(f"consume compiled by rank {compiler_rank}") == 4
                assert all(hit is False for hit in cache_hits.values())
                assert any("cross-host lent" in msg for msg in messages)
                assert any(msg.startswith("Compile model forwards complete in") for msg in messages)
                if rank == compiler_rank:
                    assert len(submitted) == 8
                else:
                    assert submitted == []
            assert results[0][2] == results[1][2] == results[2][2]
        elif scenario == "cached_peer_helps_stranded":
            for rank in range(world):
                assert results[rank][0] == "ok", results[rank]
                _, selected, artifacts, cache_hits, messages, submitted, _ = results[rank]
                assert selected == list("abcd")
                assert [text for _, text in artifacts].count("sample cached on rank 0") == 4
                assert [text for _, text in artifacts].count("consume compiled by rank 0") == 4
                if rank == 0:
                    assert all(hit is True for hit in cache_hits.values())
                    assert len(submitted) == 4
                else:
                    assert all(hit is False for hit in cache_hits.values())
                    assert submitted == []
            assert results[0][2] == results[1][2]
        elif scenario in ("remote_cleanup_failure", "disjoint_variant_scopes"):
            for rank in range(world):
                status, selected, artifacts, cache_hits, messages, submitted, _ = results[rank]
                assert status == "ok", results[rank]
                assert selected == list("abcd")
                assert len(artifacts) == 8
                assert all(hit is False for hit in cache_hits.values())
                if scenario == "disjoint_variant_scopes":
                    assert [text for _, text in artifacts].count("sample compiled by rank 0") == 4
                    assert [text for _, text in artifacts].count("consume compiled by rank 1") == 4
                    assert len(submitted) == 4
                else:
                    assert [text for _, text in artifacts].count("sample compiled by rank 0") == 4
                    assert [text for _, text in artifacts].count("consume compiled by rank 0") == 4
                    assert len(submitted) == (8 if rank == 0 else 0)
                    if rank == 0:
                        assert messages.count("injected cleanup failure") == 1
            assert results[0][2] == results[1][2]
        elif scenario == "remote_staged_forward":
            for rank in range(world):
                assert results[rank][0] == "ok", results[rank]
                _, selected, artifacts, cache_hits, messages, submitted, seen_isolate = results[rank]
                assert selected == ["a", "b"]
                assert len(artifacts) == 4
                assert [text for _, text in artifacts].count("sample compiled by rank 0") == 2
                assert [text for _, text in artifacts].count("consume compiled by rank 0") == 2
                # Every staged artifact must live in its excluded-namespace directory (distinct from scope-gb10),
                # and the two excluded namespaces must be distinct directories sharing identical filenames.
                subdirs = {Path(rel).parent.as_posix() for rel, _ in artifacts}
                assert len(subdirs) == 2
                assert "scope-gb10" not in subdirs
                assert len({Path(rel).name for rel, _ in artifacts}) == 2
                assert all(hit is False for hit in cache_hits.values())
                if rank == 0:
                    assert len(submitted) == 4
                    assert seen_isolate == [True, True, True, True]
                else:
                    assert submitted == []
            assert results[0][2] == results[1][2]
        elif scenario == "cross_scope_shared_variant":
            for rank in range(world):
                assert results[rank][0] == "error", results[rank]
                status, failure, messages, submitted = results[rank]
                assert "incompatible forward cache scopes" in failure
                assert submitted == []
                assert any(msg.startswith("Compile model forwards failed in") for msg in messages)
                assert not any(msg.startswith("Compile model forwards complete in") for msg in messages)
            assert not list(base_root.rglob("scope-gb10/*.bin"))
        elif scenario == "incompatible_scopes_fails_fast":
            for rank in range(world):
                status, failure, messages, submitted = results[rank]
                assert status == "error", results[rank]
                assert "no capacity for a forward compiler" in failure
                assert submitted == []
                assert any(msg.startswith("Compile model forwards failed in") for msg in messages)
                assert not any(msg.startswith("Compile model forwards complete in") for msg in messages)
            assert not list(base_root.rglob("*.bin"))
        elif scenario in ("remote_worker_failure", "remote_worker_cleanup_failure"):
            for rank in range(world):
                status, failure, messages, _ = results[rank]
                assert status == "error", results[rank]
                assert "remote borrowed worker failed on rank 0" in failure
                assert "simulated lent job cleanup failure" not in failure
                assert any(msg.startswith("Compile model forwards failed in") for msg in messages)
                assert not any(msg.startswith("Compile model forwards complete in") for msg in messages)
                if scenario == "remote_worker_cleanup_failure" and rank == 0:
                    assert messages.count("injected cleanup failure") == 1
        elif scenario in ("remote_setup_failure", "remote_serialization_failure"):
            expected_err = (
                "simulated remote loan setup failure on rank 1"
                if scenario == "remote_setup_failure"
                else "unserializable remote forward metadata on rank 1"
            )
            for rank in range(world):
                status, failure, messages, submitted = results[rank]
                assert status == "error", results[rank]
                assert expected_err in failure
                assert submitted == []
                assert any(msg.startswith("Compile model forwards failed in") for msg in messages)
                assert not any(msg.startswith("Compile model forwards complete in") for msg in messages)
        elif scenario in ("remote_borrower_disk_failure", "remote_borrower_midstream_write_failure"):
            expected_err = (
                "simulated borrower disk full on second remote job"
                if scenario == "remote_borrower_disk_failure"
                else "simulated borrower midstream write ENOSPC"
            )
            for rank in range(world):
                status, failure, messages, submitted = results[rank]
                assert status == "error", results[rank]
                assert expected_err in failure
                assert submitted == []
                assert any(msg.startswith("Compile model forwards failed in") for msg in messages)
                assert not any(msg.startswith("Compile model forwards complete in") for msg in messages)
        assert not list(base_root.rglob("*.forward"))
        assert not list(base_root.rglob("*.tmp"))
    finally:
        for process in processes:
            if process.is_alive():
                process.terminate()
                process.join(timeout=30)
