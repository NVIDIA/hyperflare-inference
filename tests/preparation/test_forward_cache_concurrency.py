# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Concurrent model launches retain their compiled variant until binding finishes."""

from concurrent.futures import ThreadPoolExecutor, wait
from threading import Event
from types import SimpleNamespace

from ignition.preparation.aot import ForwardCache


def test_catalog_publication_waits_for_all_bindings(tmp_path, monkeypatch):
    published, release, attempted, second_entered = (Event() for _ in range(4))
    first, second = object.__new__(ForwardCache), object.__new__(ForwardCache)
    first.root = second.root = tmp_path
    artifact = tmp_path / 'forward.bin'

    def prepare(cache, functions, signatures, **kwargs):
        value = functions['pages']
        if value == 64:
            second_entered.set()
        artifact.write_text(str(value))
        if value == 32:
            published.set()
            assert release.wait(5)
        return int(artifact.read_text())

    def competing_launch():
        attempted.set()
        return second.prepare_many({'pages': 64}, {})

    monkeypatch.setattr(ForwardCache, '_prepare_many', prepare)
    with ThreadPoolExecutor(2) as pool:
        left = pool.submit(first.prepare_many, {'pages': 32}, {})
        try:
            assert published.wait(5)
            right = pool.submit(competing_launch)
            assert attempted.wait(5)
            assert not second_entered.wait(.1)
        finally:
            release.set()
        assert left.result(timeout=5) == 32
        assert right.result(timeout=5) == 64


def test_a_hosts_first_rank_holds_its_cache_lock_for_every_rank_there(tmp_path, monkeypatch):
    import torch.distributed as dist

    cache = object.__new__(ForwardCache)
    cache.root = tmp_path
    barriers = []
    monkeypatch.setattr(dist, 'get_rank', lambda: 1)
    monkeypatch.setattr(dist, 'barrier', lambda group: barriers.append(group))
    monkeypatch.setattr(
        dist,
        'all_gather_object',
        lambda output, local, *, group: output.__setitem__(
            slice(None), [(local[0], local[1]), local]
        ),
    )
    monkeypatch.setattr(ForwardCache, '_prepare_many', lambda *args, **kwargs: 'bound')
    # Rank one shares rank zero's host and cache, so rank zero's lock covers it.
    local = SimpleNamespace(ranks=(0, 1), hosts=('a', 'a'), group='ranks')
    with cache._publication_lock():
        assert cache.prepare_many({}, {}, coordinator=local) == 'bound'
    # Ranks hold every host's lock before compiling and until every rank has bound.
    assert barriers == ['ranks', 'ranks']
    # Alone on its host, rank one holds that host's lock itself, after host a's turn to lock.
    barriers.clear()
    remote = SimpleNamespace(ranks=(0, 1), hosts=('a', 'b'), group='ranks')
    monkeypatch.setattr(
        dist,
        'all_gather_object',
        lambda output, local, *, group: output.__setitem__(
            slice(None), [('a', local[1]), local]
        ),
    )
    with ThreadPoolExecutor(1) as pool:
        with cache._publication_lock():
            binding = pool.submit(cache.prepare_many, {}, {}, coordinator=remote)
            wait([binding], timeout=.1)
            assert not binding.done() and barriers == ['ranks']
        assert binding.result(timeout=5) == 'bound' and barriers == ['ranks'] * 3


def test_excluded_namespace_sibling_cache_root_is_locked_across_competing_launches(tmp_path, monkeypatch):
    published, release, attempted, second_entered = (Event() for _ in range(4))

    def make_cache(mode):
        cache = object.__new__(ForwardCache)
        cache._forwards_root = tmp_path / 'forwards'
        cache._namespace = {'model': 'qwen38', 'tiered_moe_offload': mode}
        cache._key_tail = ('tail',)
        cache._sources_digest = '00' * 32
        cache._excluded_roots = {}
        cache.root = cache._forwards_root / f'root_{mode}'
        return cache

    first, second = make_cache('resident'), make_cache('tiered')
    shared_root = first._root_for(('tiered_moe_offload',))
    assert shared_root == second._root_for(('tiered_moe_offload',))
    assert shared_root != first.root and shared_root != second.root

    class SharedForward:
        compilation_namespace_exclude = ('tiered_moe_offload',)

        def __init__(self, value):
            self.value = value

    shared_artifact = shared_root / 'vision.bin'

    def prepare(cache, functions, signatures, **kwargs):
        value = functions['vision'].value
        if value == 2:
            second_entered.set()
        shared_artifact.write_text(str(value))
        if value == 1:
            published.set()
            assert release.wait(5)
        return int(shared_artifact.read_text())

    def competing_launch():
        attempted.set()
        return second.prepare_many({'vision': SharedForward(2)}, {})

    monkeypatch.setattr(ForwardCache, '_prepare_many', prepare)
    with ThreadPoolExecutor(2) as pool:
        left = pool.submit(first.prepare_many, {'vision': SharedForward(1)}, {})
        try:
            assert published.wait(5)
            right = pool.submit(competing_launch)
            assert attempted.wait(5)
            assert not second_entered.wait(.1)
        finally:
            release.set()
        assert left.result(timeout=5) == 1
        assert right.result(timeout=5) == 2


def _same_host_union_lock_rank(rank, store, root0, root1, hold_event, release_event, outcome):
    import torch.distributed as dist

    try:
        dist.init_process_group('gloo', init_method=f'file://{store}', rank=rank, world_size=2)
        cache = object.__new__(ForwardCache)
        cache.root = root0 if rank == 0 else root1
        coordinator = SimpleNamespace(ranks=(0, 1), hosts=('host0', 'host0'), group=dist.group.WORLD)
        with cache._publication_lock(coordinator):
            if rank == 0:
                hold_event.set()
                assert release_event.wait(10)
            dist.barrier(group=dist.group.WORLD)
        outcome.put((rank, 'ok'))
    except BaseException as exc:
        outcome.put((rank, f'err: {exc!r}'))
        raise
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def test_same_host_heterogeneous_ranks_lock_union_of_distinct_cache_roots(tmp_path):
    import multiprocessing
    from filelock import FileLock, Timeout

    ctx = multiprocessing.get_context('spawn')
    hold_event = ctx.Event()
    release_event = ctx.Event()
    outcome = ctx.Queue()
    root0 = tmp_path / 'hw_48sm'
    root1 = tmp_path / 'hw_40sm'
    store = tmp_path / 'lock_store'
    procs = [
        ctx.Process(
            target=_same_host_union_lock_rank,
            args=(rank, str(store), root0, root1, hold_event, release_event, outcome),
        )
        for rank in range(2)
    ]
    for proc in procs:
        proc.start()
    try:
        assert hold_event.wait(30)
        # Rank 0 (host holder) must hold publication locks on BOTH root0 and rank 1's root1.
        for locked_root in (root0, root1):
            competing = FileLock(locked_root / 'publication.lock')
            try:
                competing.acquire(timeout=0.05)
            except Timeout:
                pass
            else:
                competing.release()
                raise AssertionError(f'expected {locked_root} to be locked by same-host holder')
    finally:
        release_event.set()
    results = dict(outcome.get(timeout=30) for _ in procs)
    for proc in procs:
        proc.join(timeout=30)
        assert proc.exitcode == 0
    assert results == {0: 'ok', 1: 'ok'}
