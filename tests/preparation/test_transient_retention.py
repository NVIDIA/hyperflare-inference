# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Physical backing retention spans compiled preparation and excludes capture."""
from contextlib import contextmanager, nullcontext
from types import SimpleNamespace

import pytest

from ignition.preparation.core_storage import CoreStorage
from ignition.preparation import capture


@pytest.mark.parametrize('fail', [False, True])
def test_retention_scope_completion_and_exception(fail):
    events = []
    def operation(name):
        events.append(name)
        return 0
    storage = CoreStorage.__new__(CoreStorage)
    storage._retention_scope = False
    storage._retention_pool = None
    storage.library = SimpleNamespace(
        flare_core_retention_begin=lambda: operation('begin'),
        flare_core_retention_finish=lambda: operation('finish'),
        flare_core_retention_abort=lambda: operation('abort'),
        flare_core_error=lambda: None)
    try:
        with storage.retain_transient_backing():
            assert storage._retention_scope
            with pytest.raises(RuntimeError, match='nested'):
                with storage.retain_transient_backing():
                    pass
            events.append('body')
            if fail:
                raise ValueError('preparation failed')
    except ValueError:
        assert fail
    assert not storage._retention_scope
    assert events == ['begin', 'body', 'abort' if fail else 'finish']


def test_retention_scope_preserves_sync_error_and_live_pool(monkeypatch):
    import torch

    events = []
    sync_error = RuntimeError('device synchronization failed')
    pool = object()
    storage = CoreStorage.__new__(CoreStorage)
    storage._retention_scope = False
    storage._retention_pool = pool
    storage.device = 0
    storage.library = SimpleNamespace(
        flare_core_retention_begin=lambda: events.append('begin') or 0,
        flare_core_retention_finish=lambda: events.append('finish') or 0,
        flare_core_retention_abort=lambda: events.append('abort'),
        flare_core_error=lambda: None)

    def synchronize(device):
        events.append('sync')
        raise sync_error

    monkeypatch.setattr(torch.cuda, 'synchronize', synchronize)
    monkeypatch.setattr(torch.cuda, 'empty_cache', lambda: events.append('empty_cache'))
    with pytest.raises(RuntimeError, match='device synchronization failed') as raised:
        with storage.retain_transient_backing():
            pass

    assert raised.value is sync_error
    assert storage._retention_pool is pool
    assert not storage._retention_scope
    assert events == ['begin', 'sync', 'sync', 'abort']
    assert any('transient pool synchronization failed' in note for note in raised.value.__notes__)


def test_retention_scope_preserves_body_error_when_pool_cleanup_fails(monkeypatch):
    import torch

    events = []
    body_error = ValueError('preparation failed')
    cleanup_error = RuntimeError('pool cache cleanup failed')
    storage = CoreStorage.__new__(CoreStorage)
    storage._retention_scope = False
    storage._retention_pool = object()
    storage.device = 0
    storage.library = SimpleNamespace(
        flare_core_retention_begin=lambda: events.append('begin') or 0,
        flare_core_retention_finish=lambda: events.append('finish') or 0,
        flare_core_retention_abort=lambda: events.append('abort'),
        flare_core_error=lambda: None)
    monkeypatch.setattr(torch.cuda, 'synchronize', lambda device: events.append('sync'))

    def empty_cache():
        events.append('empty_cache')
        raise cleanup_error

    monkeypatch.setattr(torch.cuda, 'empty_cache', empty_cache)
    with pytest.raises(ValueError, match='preparation failed') as raised:
        with storage.retain_transient_backing():
            raise body_error

    assert raised.value is body_error
    assert storage._retention_pool is None
    assert not storage._retention_scope
    assert events == ['begin', 'sync', 'empty_cache', 'abort']
    assert any('transient pool cleanup failed' in note for note in raised.value.__notes__)


def test_capture_drains_after_prepare_and_sync_before_capture(monkeypatch):
    events = []
    @contextmanager
    def retention():
        events.append('begin')
        yield
        events.append('finish')
    def forward():
        events.append('run')
    forward.prepare_capture = lambda: events.append('prepare_capture') or 0
    forward.capture_allocation_sizes = ()
    forward.retire_after_capture = lambda: None
    class Cache:
        def __init__(self, **kwargs):
            pass
        def prepare_many(self, functions, signatures, **kwargs):
            events.append('prepare_many')
            return functions
    stream = SimpleNamespace(wait_stream=lambda value: None,
                             synchronize=lambda: events.append('sync'))
    monkeypatch.setattr(capture, 'ForwardCache', Cache)
    monkeypatch.setattr(capture.torch.cuda, 'current_stream', lambda device: stream)
    monkeypatch.setattr(capture, "_warmup_stream", lambda device: stream)
    monkeypatch.setattr(capture, "_seed_warmup_workspaces", lambda stream, device: None)

    monkeypatch.setattr(capture.torch.cuda, 'stream', lambda stream: nullcontext())
    monkeypatch.setattr(capture.torch.cuda, 'synchronize', lambda device: None)
    monkeypatch.setattr(capture.torch.cuda, 'CUDAGraph', lambda: 'graph')
    monkeypatch.setattr(capture.torch.cuda, 'graph', lambda *args, **kwargs: nullcontext())
    capture.capture_forwards({'speculative': forward},
        {'speculative': SimpleNamespace(kind='speculative')},
        session=SimpleNamespace(namespace=SimpleNamespace(to_dict=lambda: {}), capture=nullcontext),
        device='cuda:0', stream=stream, pool=None,
        warmup_storage=SimpleNamespace(transient=nullcontext, retain_transient_backing=retention))
    assert events[:5] == ['begin', 'prepare_many', 'sync', 'finish', 'prepare_capture']


def test_uncompiled_warmup_retains_transient_backing_before_capture(monkeypatch):
    events = []

    @contextmanager
    def retention():
        events.append('retain_begin')
        yield
        events.append('retain_finish')

    def forward(label):
        def _run():
            events.append(f'run:{label}')
        return _run

    stream = SimpleNamespace(wait_stream=lambda value: None,
                             synchronize=lambda: events.append('sync'))
    monkeypatch.setattr(capture.torch.cuda, 'current_stream', lambda device: stream)
    monkeypatch.setattr(capture, '_warmup_stream', lambda device: stream)
    monkeypatch.setattr(capture, '_seed_warmup_workspaces', lambda stream, device: None)
    monkeypatch.setattr(capture, '_seed_auxiliary_workspaces', lambda *args, **kwargs: None)
    monkeypatch.setattr(capture, '_seed_library_device_caches', lambda *args, **kwargs: None)
    monkeypatch.setattr(capture, '_track_capture_min_compute_sms', lambda: nullcontext({}))
    monkeypatch.setattr(capture.torch.cuda, 'stream', lambda stream: nullcontext())
    monkeypatch.setattr(capture.torch.cuda, 'synchronize', lambda device: None)
    monkeypatch.setattr(capture.torch.cuda, 'CUDAGraph', lambda: 'graph')

    @contextmanager
    def record_graph(*args, **kwargs):
        events.append('capture_begin')
        yield
        events.append('capture_end')

    monkeypatch.setattr(capture.torch.cuda, 'graph', record_graph)
    capture.capture_forwards(
        {'decode1': forward('decode1'), 'spec1x6': forward('spec1x6')},
        {'decode1': SimpleNamespace(kind='decode'), 'spec1x6': SimpleNamespace(kind='speculative')},
        session=SimpleNamespace(capture=nullcontext),
        device='cuda:0', stream=stream, pool=None,
        warmup_storage=SimpleNamespace(transient=nullcontext, retain_transient_backing=retention),
        compile_decoder=False,
    )
    # Retention spans all uncompiled warmups and finishes before the first graph capture.
    assert events.index('retain_begin') < events.index('run:decode1') < events.index('run:spec1x6')
    assert events.index('run:spec1x6') < events.index('retain_finish') < events.index('capture_begin')


def test_seed_library_device_caches_clears_and_seeds_once(monkeypatch):
    import sys
    import types

    calls = []

    def _make_cached(name):
        def fn(*args):
            calls.append((name, args))
            return args
        fn.cache_clear = lambda: calls.append((f'{name}.clear', ()))
        return fn

    fake_contiguous = types.SimpleNamespace(_dummy_contiguous_k_tma_desc_ptrs=_make_cached('contig'))
    fake_kernel = types.SimpleNamespace(
        _dummy_paged_index_k_tma_desc_ptrs=_make_cached('paged'),
        _cached_int32_scalar=_make_cached('scalar'),
    )
    fake_impl = types.SimpleNamespace(_cached_width_cap_tensor=_make_cached('cap'))
    fake_pkg = types.ModuleType('b12x.attention.dsa_indexer')
    fake_pkg.contiguous_kernel = fake_contiguous
    fake_pkg.kernel = fake_kernel
    fake_pkg._impl = fake_impl
    monkeypatch.setitem(sys.modules, 'b12x', types.ModuleType('b12x'))
    monkeypatch.setitem(sys.modules, 'b12x.attention', types.ModuleType('b12x.attention'))
    monkeypatch.setitem(sys.modules, 'b12x.attention.dsa_indexer', fake_pkg)
    monkeypatch.setattr(capture.torch.cuda, 'device', lambda dev: nullcontext())
    monkeypatch.setattr(capture.torch.cuda, 'current_device', lambda: 0)

    storage = SimpleNamespace(pool=object())
    capture._seed_library_device_caches('cuda:0', warmup_storage=storage)
    assert storage._seeded_library_caches is True
    first_count = len(calls)
    assert ('contig.clear', ()) in calls and ('contig', (0,)) in calls
    assert ('paged.clear', ()) in calls and ('paged', (0,)) in calls
    assert ('scalar', (0, 0)) in calls and ('scalar', (1, 0)) in calls
    assert ('cap', (512, 'cuda', 0)) in calls and ('cap', (2048, 'cuda', 0)) in calls

    # Second call with the same storage is a no-op.
    capture._seed_library_device_caches('cuda:0', warmup_storage=storage)
    assert len(calls) == first_count
