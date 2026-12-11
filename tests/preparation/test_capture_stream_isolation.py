# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Warmup execution must run on the dedicated warmup stream, never on the
capture stream.

cuBLAS workspaces are cached per (handle, stream); a workspace-allocating
call on the capture stream before capture can seed that stream's cache
with transient-backed memory the first graph then records. These tests
distinguish the two streams and assert every stream context that wraps
warmup work — compiled preparation, serving warmups, and before_run —
enters the warmup stream, while graph capture keeps the capture stream.
"""

from contextlib import contextmanager, nullcontext
import sys
import types
from types import SimpleNamespace

import pytest

from ignition.preparation import capture


@pytest.fixture(autouse=True)
def _isolate_captured_cublas_pools(monkeypatch):
    # Earlier CUDA tests in the same process record real MemPool IDs in
    # capture._captured_cublas_pools, which can collide with the synthetic
    # pool IDs (e.g. (0, 9)) used by these mocked tests.
    monkeypatch.setattr(capture, "_captured_cublas_pools", {})


def _capture_streams(monkeypatch):
    """Install stream mocks that record which stream each context used.

    Returns (capture_stream, warm_stream, entered, captured_on):
    entered lists the stream passed to each torch.cuda.stream() context,
    captured_on the stream= argument of each torch.cuda.graph() call.
    """
    stream = SimpleNamespace(wait_stream=lambda value: None, synchronize=lambda: None)
    warm = SimpleNamespace(wait_stream=lambda value: None, synchronize=lambda: None)
    entered, captured_on = [], []

    @contextmanager
    def record_stream(value):
        entered.append(value)
        yield

    @contextmanager
    def record_graph(graph, *, stream, **kwargs):
        captured_on.append(stream)
        yield

    monkeypatch.setattr(capture, "_warmup_stream", lambda device: warm)
    monkeypatch.setattr(capture, "_seed_warmup_workspaces", lambda stream, device: None)
    monkeypatch.setattr(capture.torch.cuda, "current_stream", lambda device: stream)
    monkeypatch.setattr(capture.torch.cuda, "stream", record_stream)
    monkeypatch.setattr(capture.torch.cuda, "synchronize", lambda device: None)
    monkeypatch.setattr(capture.torch.cuda, "CUDAGraph", lambda: "graph")
    monkeypatch.setattr(capture.torch.cuda, "graph", record_graph)
    monkeypatch.setattr(capture.torch.distributed, "is_initialized", lambda: False)
    return stream, warm, entered, captured_on


class _Forward:
    cache_hit = False
    capture_allocation_sizes = ()

    def prepare_capture(self):
        return 0

    def retire_after_capture(self):
        pass

    def __call__(self):
        pass


def _session():
    return SimpleNamespace(
        namespace=SimpleNamespace(to_dict=lambda: {}), capture=nullcontext)


def test_compiled_preparation_and_before_run_enter_the_warmup_stream(monkeypatch):
    stream, warm, entered, captured_on = _capture_streams(monkeypatch)

    class Cache:
        def __init__(self, **kwargs):
            pass

        def prepare_many(self, functions, signatures, **kwargs):
            # The caller wraps this in a stream context; the assertion
            # below checks which one it was.
            return {name: _Forward() for name in functions}

    monkeypatch.setattr(capture, "ForwardCache", Cache)
    forward = _Forward()
    graphs, compiled = capture.capture_forwards(
        {"decode": forward}, {"decode": SimpleNamespace(kind="decode")},
        session=_session(), device="cuda:0", stream=stream, pool=None,
        before_run=lambda name: None)

    assert entered and all(value is warm for value in entered), (
        "warmup work entered the capture stream's context")
    assert captured_on and all(value is stream for value in captured_on), (
        "graph capture did not use the capture stream")


def test_serving_warmup_enters_the_warmup_stream_without_compilation(monkeypatch):
    stream, warm, entered, captured_on = _capture_streams(monkeypatch)
    forward = _Forward()
    capture.capture_forwards(
        {"decode": forward}, {"decode": SimpleNamespace(kind="decode")},
        session=_session(), device="cuda:0", stream=stream, pool=None,
        compile_decoder=False)

    assert entered and all(value is warm for value in entered), (
        "the serving warmup did not run entirely on the warmup stream")
    assert captured_on and all(value is stream for value in captured_on)


def test_seed_auxiliary_workspaces_uses_graph_pool_and_aux_stream(monkeypatch):
    events = []
    aux = SimpleNamespace(synchronize=lambda: events.append("sync"))
    graph_pool = object()

    @contextmanager
    def fake_device(dev):
        events.append(("device", dev))
        yield

    @contextmanager
    def fake_stream(stream):
        events.append(("stream", stream))
        yield

    @contextmanager
    def fake_pool(pool):
        events.append(("pool", pool))
        yield

    class FakeTensor:
        def view(self, *shape):
            return self

    monkeypatch.setattr(capture.torch.cuda, "device", fake_device)
    monkeypatch.setattr(capture.torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(capture.torch.cuda, "stream", fake_stream)
    monkeypatch.setattr(capture.torch.cuda, "use_mem_pool", fake_pool)
    monkeypatch.setattr(capture.torch, "empty", lambda *a, **k: FakeTensor())
    monkeypatch.setattr(capture.torch, "empty_like", lambda t: FakeTensor())
    monkeypatch.setattr(capture.torch, "mm", lambda *a, **k: events.append("mm"))
    monkeypatch.setattr(capture.torch, "addmm", lambda *a, **k: events.append("addmm"))
    monkeypatch.setattr(capture.torch, "bmm", lambda *a, **k: events.append("bmm"))

    capture._seed_auxiliary_workspaces(SimpleNamespace(), "cuda:0", warmup_storage=None)
    assert events == []

    session = SimpleNamespace(_scratch_arena=SimpleNamespace(_auxiliary_stream=aux))
    storage = SimpleNamespace(graph_pool=graph_pool)
    capture._seed_auxiliary_workspaces(session, "cuda:0", warmup_storage=storage)
    assert ("stream", aux) in events
    assert ("pool", graph_pool) in events
    assert ["mm", "addmm", "bmm", "sync"] == [e for e in events if isinstance(e, str)]


def test_clear_warmup_cublas_workspaces_skips_populated_graph_pool(monkeypatch):
    stream, warm, _, _ = _capture_streams(monkeypatch)
    graph_pool = SimpleNamespace(id=(0, 7))
    cleared = []
    emptied = []

    def fake_snapshot(*args, **kwargs):
        assert args == (), "must call unfiltered memory_snapshot() without mempool_id"
        assert kwargs == {"include_traces": False}
        return [
            {
                "device": 0,
                "segment_pool_id": (0, 7),
                "blocks": [{"state": "active_allocated"}],
            }
        ]

    monkeypatch.setattr(capture.torch.cuda, "memory_snapshot", fake_snapshot)
    monkeypatch.setattr(capture.torch._C, "_cuda_clearCublasWorkspaces", lambda: cleared.append(True))
    monkeypatch.setattr(capture.torch.cuda, "empty_cache", lambda: emptied.append(True))

    capture.capture_forwards(
        {"decode": _Forward()}, {"decode": SimpleNamespace(kind="decode")},
        session=_session(), device="cuda:0", stream=stream, pool=graph_pool,
        compile_decoder=False)

    assert not cleared
    assert not emptied, "empty_cache() must not run when workspaces were not cleared"


def test_trim_cublas_workspaces_seeds_capture_and_detected_side_streams_in_core_pool(monkeypatch):
    stream, warm, _, _ = _capture_streams(monkeypatch)
    stream.cuda_stream = 101
    warm.cuda_stream = 202
    side_handle = 303
    unrelated_handle = 606
    ws_size = 8 << 20
    graph_pool = SimpleNamespace(id=(0, 7))
    warmup_pool = SimpleNamespace(id=(0, 9))
    ws_pool = SimpleNamespace(id=(0, 11))
    storage = SimpleNamespace(
        graph_pool=graph_pool,
        warmup_pool=lambda: warmup_pool,
        _preparation_pools={warmup_pool.id, ws_pool.id},
        transient=nullcontext,
        retain_transient_backing=nullcontext,
        cublas_workspace_pool=lambda: ws_pool,
    )
    seeded = []
    events = []

    def fake_snapshot(*args, **kwargs):
        assert args == (), "must call unfiltered memory_snapshot() without mempool_id"
        assert kwargs == {"include_traces": False}
        return [
            {
                "device": 0,
                "segment_pool_id": warmup_pool.id,
                "stream": warm.cuda_stream,
                "blocks": [{"state": "active_allocated", "requested_size": ws_size}],
            },
            {
                "device": 0,
                "segment_pool_id": warmup_pool.id,
                "stream": side_handle,
                "blocks": [{"state": "active_allocated", "requested_size": ws_size}],
            },
            # Unrelated non-preparation pool holding a same-sized tensor must be ignored.
            {
                "device": 0,
                "segment_pool_id": (0, 999),
                "stream": unrelated_handle,
                "blocks": [{"state": "active_allocated", "requested_size": ws_size}],
            },
            {
                "device": 0,
                "segment_pool_id": warmup_pool.id,
                "stream": 404,
                "blocks": [{"state": "inactive", "requested_size": ws_size}],
            },
            {
                "device": 1,
                "segment_pool_id": warmup_pool.id,
                "stream": 505,
                "blocks": [{"state": "active_allocated", "requested_size": ws_size}],
            },
        ]

    monkeypatch.setattr(capture, "_cublas_workspace_sizes", lambda: {ws_size})
    monkeypatch.setattr(capture.torch.cuda, "memory_snapshot", fake_snapshot)
    monkeypatch.setattr(capture.torch.cuda, "synchronize", lambda device: events.append(("sync", device)))
    monkeypatch.setattr(capture.torch._C, "_cuda_clearCublasWorkspaces", lambda: events.append(("clear",)))
    monkeypatch.setattr(capture.torch.cuda, "empty_cache", lambda: events.append(("empty_cache",)))
    monkeypatch.setattr(capture, "_seed_warmup_workspaces", lambda s, device, pool=None: events.append(("seed_warm", s is warm)))
    monkeypatch.setattr(
        capture,
        "_seed_capture_cublas_workspaces",
        lambda cap_stream, side_handles, device, target_pool, **kw: (
            events.append(("seed_capture", cap_stream is stream, side_handles, target_pool is ws_pool)),
            seeded.append((cap_stream, side_handles, device, target_pool)),
        ),
    )

    capture.capture_forwards(
        {"decode": _Forward()}, {"decode": SimpleNamespace(kind="decode")},
        session=_session(), device="cuda:0", stream=stream, pool=graph_pool,
        warmup_storage=storage, compile_decoder=False)

    assert seeded == [(stream, (side_handle,), "cuda:0", ws_pool)]
    assert events.index(("clear",)) < events.index(("seed_capture", True, (side_handle,), True))
    assert events.index(("empty_cache",)) < events.index(("seed_capture", True, (side_handle,), True))


def test_trim_cublas_workspaces_explicit_aux_stream_and_populated_pool_new_stream_seeding(monkeypatch):
    stream, warm, _, _ = _capture_streams(monkeypatch)
    stream.cuda_stream = 101
    warm.cuda_stream = 202
    aux = SimpleNamespace(cuda_stream=303, synchronize=lambda: None)
    graph_pool = SimpleNamespace(id=(0, 7))
    warmup_pool = SimpleNamespace(id=(0, 9))
    ws_pool = SimpleNamespace(id=(0, 11))
    storage = SimpleNamespace(
        graph_pool=graph_pool,
        warmup_pool=lambda: warmup_pool,
        _preparation_pools={warmup_pool.id, ws_pool.id},
        _cublas_workspace_pool=None,
        transient=nullcontext,
        retain_transient_backing=nullcontext,
        cublas_workspace_pool=lambda: (
            setattr(storage, "_cublas_workspace_pool", ws_pool) or ws_pool
        ),
    )
    aux_pools = []
    seeded = []
    cleared = []
    monkeypatch.setattr(
        capture,
        "_seed_auxiliary_workspaces",
        lambda session, device, *, warmup_storage, pool=None: aux_pools.append(pool),
    )
    monkeypatch.setattr(capture, "_seed_warmup_workspaces", lambda *a, **kw: None)
    monkeypatch.setattr(
        capture,
        "_seed_capture_cublas_workspaces",
        lambda *a, **kw: seeded.append((a, kw)),
    )
    monkeypatch.setattr(capture.torch._C, "_cuda_clearCublasWorkspaces", lambda: cleared.append(True))
    monkeypatch.setattr(capture.torch.cuda, "empty_cache", lambda: None)
    # Even when _cublas_workspace_sizes() returns empty, explicit _auxiliary_stream is seeded.
    monkeypatch.setattr(capture, "_cublas_workspace_sizes", lambda: set())
    # Call 1 into empty storage (no segments in graph_pool or ws_pool yet).
    monkeypatch.setattr(
        capture.torch.cuda,
        "memory_snapshot",
        lambda include_traces=False: [],
    )

    session = SimpleNamespace(
        namespace=SimpleNamespace(to_dict=lambda: {}),
        capture=nullcontext,
        _scratch_arena=SimpleNamespace(_auxiliary_stream=aux),
    )
    capture.capture_forwards(
        {"decode": _Forward()}, {"decode": SimpleNamespace(kind="decode")},
        session=session, device="cuda:0", stream=stream, pool=graph_pool,
        warmup_storage=storage, compile_decoder=False)
    assert cleared == [True]
    assert aux_pools == [warmup_pool]
    assert len(seeded) == 1
    assert seeded[0][0] == (stream, (aux.cuda_stream,), "cuda:0", ws_pool)
    assert seeded[0][1] == {"scratch_pool": warmup_pool}

    # Call 2 into the same storage where graph_pool holds ONLY "inactive" graph-live temporaries
    # (no active_allocated blocks in graph_pool!) while ws_pool holds Call 1's live workspaces:
    # must NOT clear/unmap Call 1's workspaces, must seed aux into ws_pool, and must seed only
    # the new capture stream.
    aux_pools.clear()
    seeded.clear()
    cleared.clear()
    new_stream = SimpleNamespace(cuda_stream=707, wait_stream=lambda v: None, synchronize=lambda: None)
    monkeypatch.setattr(
        capture.torch.cuda,
        "memory_snapshot",
        lambda include_traces=False: [
            {
                "device": 0,
                "segment_pool_id": graph_pool.id,
                "stream": 101,
                "blocks": [{"state": "inactive", "requested_size": 4 << 20}],
            },
            {
                "device": 0,
                "segment_pool_id": ws_pool.id,
                "stream": 101,
                "blocks": [{"state": "active_allocated", "requested_size": 32 << 20}],
            },
            {
                "device": 0,
                "segment_pool_id": ws_pool.id,
                "stream": aux.cuda_stream,
                "blocks": [{"state": "active_allocated", "requested_size": 32 << 20}],
            },
        ],
    )
    capture.capture_forwards(
        {"decode": _Forward()}, {"decode": SimpleNamespace(kind="decode")},
        session=session, device="cuda:0", stream=new_stream, pool=graph_pool,
        warmup_storage=storage, compile_decoder=False)
    assert not cleared, "inactive graph_pool / populated ws_pool must never clear cached workspaces"
    assert aux_pools == [ws_pool], "populated storage must not strand aux stream in warmup_pool"
    assert len(seeded) == 1
    assert seeded[0][0] == (new_stream, (), "cuda:0", ws_pool)
    assert seeded[0][1] == {"scratch_pool": warmup_pool}

    # Call 3: pure-cuBLAS forward left ZERO segments in graph_pool, with live workspace only in
    # ws_pool -> STILL must not clear cached workspaces.
    aux_pools.clear()
    seeded.clear()
    cleared.clear()
    monkeypatch.setattr(
        capture.torch.cuda,
        "memory_snapshot",
        lambda include_traces=False: [
            {
                "device": 0,
                "segment_pool_id": ws_pool.id,
                "stream": 101,
                "blocks": [{"state": "active_allocated", "requested_size": 32 << 20}],
            },
            {
                "device": 0,
                "segment_pool_id": ws_pool.id,
                "stream": aux.cuda_stream,
                "blocks": [{"state": "active_allocated", "requested_size": 32 << 20}],
            },
        ],
    )
    capture.capture_forwards(
        {"decode": _Forward()}, {"decode": SimpleNamespace(kind="decode")},
        session=session, device="cuda:0", stream=stream, pool=graph_pool,
        warmup_storage=storage, compile_decoder=False)
    assert not cleared, "live ws_pool alone (0 segments in graph_pool) must forbid global clear"
    assert not seeded, "already-bound streams must not be re-seeded"

    # Non-trim caller capturing into a separate empty pool must NEVER run global workspace clear.
    cleared.clear()
    other_pool = SimpleNamespace(id=(0, 77))
    capture.capture_forwards(
        {"decode": _Forward()}, {"decode": SimpleNamespace(kind="decode")},
        session=session, device="cuda:0", stream=new_stream, pool=other_pool,
        warmup_storage=None, compile_decoder=False)
    assert not cleared, "non-trim callers must never invoke process-global cuBLAS clear"


def test_record_export_graph_and_export_zero_ranges_include_cublas_workspace_pool(monkeypatch):
    from ignition.preparation import runtime_core

    pool = SimpleNamespace(id=(0, 1))
    graph_pool = SimpleNamespace(id=(0, 2))
    ws_pool = SimpleNamespace(id=(0, 3))
    storage = SimpleNamespace(pool=pool, graph_pool=graph_pool, _cublas_workspace_pool=ws_pool)

    retained = []
    instantiated = []

    class _FakeGraph:
        def pools(self):
            return [ws_pool.id, graph_pool.id]

        def retain_object(self, obj, *, synchronize_before_release=False):
            retained.append((obj, synchronize_before_release))

        def instantiate(self):
            instantiated.append(True)

    graph = _FakeGraph()
    runtime_core.record_export_graph(graph, storage, owners=("owner-a",), instantiation_flags=None)
    assert instantiated == [True]
    assert retained == [(((pool, graph_pool, ws_pool), ("owner-a",)), True)]

    # Verify export_model marks live _cublas_workspace_pool segments in zero_ranges via unfiltered
    # torch.cuda.memory_snapshot(include_traces=False) (never passing mempool_id).
    captured_requests = []
    snapshot_calls = []

    def fake_snapshot(*args, **kwargs):
        assert args == (), "export_model must call unfiltered memory_snapshot() without mempool_id"
        snapshot_calls.append(kwargs)
        return [
            {"device": 0, "segment_pool_id": graph_pool.id, "address": 0x100000, "total_size": 0x20000},
            {"device": 0, "segment_pool_id": ws_pool.id, "address": 0x200000, "total_size": 0x30000},
            {"device": 0, "segment_pool_id": pool.id, "address": 0x300000, "total_size": 0x40000},
            {"device": 1, "segment_pool_id": ws_pool.id, "address": 0x400000, "total_size": 0x50000},
        ]

    import sys
    import torch
    from ignition.preparation import provenance, tensor_metadata, memory_inventory

    monkeypatch.setattr(torch.cuda, "memory_snapshot", fake_snapshot)
    monkeypatch.setitem(
        sys.modules,
        "flare_heliopause",
        SimpleNamespace(
            current_context=lambda: (123, 0),
            export_synchronize=lambda ctx, owners: None,
        ),
    )
    monkeypatch.setattr(provenance, "flush_finalizers", lambda: None)
    monkeypatch.setattr(tensor_metadata, "live_metadata", lambda *a, **kw: ({}, {}))
    monkeypatch.setattr(memory_inventory, "collect_inventory", lambda *a, **kw: None)
    monkeypatch.setattr(
        runtime_core.RuntimeCore,
        "_capture",
        lambda self, request, owners, native: (
            captured_requests.append(request),
            setattr(self, "external", ()),
        ),
    )

    export_storage = SimpleNamespace(
        error=None,
        device=0,
        rank=0,
        world=1,
        local_ranks=[0],
        granularity=2 << 20,
        integrated=False,
        EXTERNAL_FLOOR=0,
        graph_pool=graph_pool,
        _cublas_workspace_pool=ws_pool,
        dynamic_regions=(),
        unused_ranges=lambda: [(0x208000, 0x230000)],
        transports=(),
        mappings={},
        peer_storage=None,
        host_regions=(),
        numeric_storage={},
    )
    prepared = SimpleNamespace(
        _consumed=False,
        export_zero_ranges=(),
        buffers={},
        server_config={},
        graphs={},
        export_events={},
        export_manifest=lambda: {},
        core_data=None,
        async_transfers=(),
        strided_initializers=(),
    )
    images = SimpleNamespace(allocations={}, native=None)

    runtime_core.export_model(prepared, images, export_storage, "/tmp/unused", options={}, bundle_only=True)
    assert snapshot_calls == [{"include_traces": False}]
    assert len(captured_requests) == 1
    zero_ranges = captured_requests[0]["zero_ranges"]
    assert (0x100000, 0x20000) in zero_ranges
    assert (0x200000, 0x30000) in zero_ranges
    assert (0x208000, 0x28000) in zero_ranges
    assert (0x300000, 0x40000) not in zero_ranges
    assert (0x400000, 0x50000) not in zero_ranges


def test_compiled_capture_clears_once_and_discovers_lazy_retention_pool(monkeypatch):
    stream, warm, _, _ = _capture_streams(monkeypatch)
    stream.cuda_stream = 101
    warm.cuda_stream = 202
    lazy_side_handle = 808
    ws_size = 32 << 20
    graph_pool = SimpleNamespace(id=(0, 21))
    warmup_pool = SimpleNamespace(id=(0, 22))
    ws_pool = SimpleNamespace(id=(0, 23))
    retention_pool = SimpleNamespace(id=(0, 24))
    storage = SimpleNamespace(
        graph_pool=graph_pool,
        warmup_pool=lambda: warmup_pool,
        _preparation_pools={warmup_pool.id},
        _retention_pool=None,
        _cublas_workspace_pool=None,
        transient=nullcontext,
        retain_transient_backing=nullcontext,
        cublas_workspace_pool=lambda: (
            setattr(storage, "_cublas_workspace_pool", ws_pool) or ws_pool
        ),
    )

    class _CompiledForward:
        capture_allocation_sizes = ()
        carry_allocation_bytes = 0
        cache_hit = False

        def prepare_capture(self):
            return 0

        def retire_after_capture(self):
            pass

        def __call__(self):
            pass

    class _FakeForwardCache:
        def __init__(self, *a, **kw):
            pass

        def prepare_many(self, forwards, signatures, **kw):
            # Simulate CoreStorage lazily allocating _retention_pool during prepare_many.
            storage._retention_pool = retention_pool
            return {name: _CompiledForward() for name in forwards}

    snapshot_calls = 0
    cleared = []
    seeded = []

    def fake_snapshot(*args, **kwargs):
        nonlocal snapshot_calls
        snapshot_calls += 1
        assert args == () and kwargs == {"include_traces": False}
        if storage._retention_pool is None:
            return []
        return [
            {
                "device": 0,
                "segment_pool_id": retention_pool.id,
                "stream": lazy_side_handle,
                "blocks": [{"state": "active_allocated", "requested_size": ws_size}],
            },
        ]

    monkeypatch.setattr(capture, "ForwardCache", _FakeForwardCache)
    monkeypatch.setattr(capture, "release_unused", lambda: None)
    monkeypatch.setattr(capture, "_cublas_workspace_sizes", lambda: {ws_size})
    monkeypatch.setattr(capture.torch.cuda, "memory_snapshot", fake_snapshot)
    monkeypatch.setattr(capture.torch._C, "_cuda_clearCublasWorkspaces", lambda: cleared.append(True))
    monkeypatch.setattr(capture.torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(capture, "_seed_warmup_workspaces", lambda *a, **kw: None)
    monkeypatch.setattr(capture, "_seed_auxiliary_workspaces", lambda *a, **kw: None)
    monkeypatch.setattr(
        capture,
        "_seed_capture_cublas_workspaces",
        lambda cap_stream, side_handles, device, target_pool, **kw: seeded.append(
            (cap_stream, side_handles, target_pool)
        ),
    )

    session = SimpleNamespace(
        namespace=SimpleNamespace(to_dict=lambda: {}),
        capture=nullcontext,
        autotune=False,
    )
    capture.capture_forwards(
        {"decode": _Forward()},
        {"decode": SimpleNamespace(kind="decode")},
        session=session,
        device="cuda:0",
        stream=stream,
        pool=graph_pool,
        warmup_storage=storage,
        compile_decoder=True,
    )
    assert len(cleared) == 1, f"expected single workspace clear, got {len(cleared)}"
    assert seeded == [(stream, (lazy_side_handle,), ws_pool)]
    assert snapshot_calls == 2, f"expected 1 entry + 1 post-compile snapshot, got {snapshot_calls}"


def test_has_live_captured_workspaces_checks_inactive_graph_ws_and_tracked_pools():
    graph_pool = SimpleNamespace(id=(0, 51))
    ws_pool = SimpleNamespace(id=(0, 52))
    other_pool = SimpleNamespace(id=(0, 53))
    storage = SimpleNamespace(graph_pool=graph_pool, _cublas_workspace_pool=ws_pool)

    # Empty snapshot -> safe to clear.
    assert not capture._has_live_captured_workspaces("cuda:0", graph_pool, storage, snapshot=[])
    # Inactive segment in graph_pool alone -> must forbid clear.
    assert capture._has_live_captured_workspaces(
        "cuda:0", graph_pool, SimpleNamespace(graph_pool=graph_pool, _cublas_workspace_pool=None),
        snapshot=[{"device": 0, "segment_pool_id": graph_pool.id, "blocks": [{"state": "inactive"}]}],
    )
    # Segment in ws_pool alone (0 segments in graph_pool, untracked) -> must forbid clear.
    assert capture._has_live_captured_workspaces(
        "cuda:0", graph_pool, storage,
        snapshot=[{"device": 0, "segment_pool_id": ws_pool.id, "blocks": [{"state": "active_allocated"}]}],
    )
    # Segment in a storage trial_graph_pool() alone -> must forbid clear.
    trial_pool = SimpleNamespace(id=(0, 54))
    storage_with_trial = SimpleNamespace(
        graph_pool=graph_pool,
        _cublas_workspace_pool=None,
        _trial_graph_pools={trial_pool.id},
    )
    assert not capture._has_live_captured_workspaces("cuda:0", graph_pool, storage_with_trial, snapshot=[])
    assert capture._has_live_captured_workspaces(
        "cuda:0", graph_pool, storage_with_trial,
        snapshot=[{"device": 0, "segment_pool_id": trial_pool.id, "blocks": [{"state": "inactive"}]}],
    )
    # Another process-tracked capture pool still live -> must forbid clear on fresh pool.
    capture._record_captured_pool("cuda:0", other_pool)
    assert capture._has_live_captured_workspaces(
        "cuda:0", graph_pool, SimpleNamespace(graph_pool=graph_pool, _cublas_workspace_pool=None),
        snapshot=[{"device": 0, "segment_pool_id": other_pool.id, "blocks": [{"state": "inactive"}]}],
    )
    # Once the tracked pool has no live segments left, it is pruned and clearing is allowed again.
    assert not capture._has_live_captured_workspaces(
        "cuda:0", graph_pool, SimpleNamespace(graph_pool=graph_pool, _cublas_workspace_pool=None),
        snapshot=[],
    )


def _fake_cuda_driver(monkeypatch, *, create_status=0, destroy_status=0, handle_start=0x1000):
    events = []
    next_handle = [handle_start]

    class FakeStream:
        def __init__(self, handle, *, device):
            self.cuda_stream = handle
            self.device = device
            events.append(("external_stream", handle, device))

        def wait_stream(self, other):
            events.append(("wait_stream", self.cuda_stream, other.cuda_stream))

    def cu_stream_create(flags):
        handle = next_handle[0]
        next_handle[0] += 0x10
        events.append(("create", flags, handle))
        return (create_status, handle)

    def cu_stream_destroy(handle):
        events.append(("destroy", handle))
        return (destroy_status,)

    @contextmanager
    def fake_device(device):
        events.append(("device_enter", device))
        try:
            yield
        finally:
            events.append(("device_exit", device))

    driver = types.ModuleType("cuda.bindings.driver")
    driver.CUstream_flags = SimpleNamespace(CU_STREAM_NON_BLOCKING=1)
    driver.CUresult = SimpleNamespace(CUDA_SUCCESS=0)
    driver.cuStreamCreate = cu_stream_create
    driver.cuStreamDestroy = cu_stream_destroy
    bindings = types.ModuleType("cuda.bindings")
    bindings.driver = driver
    cuda_pkg = types.ModuleType("cuda")
    cuda_pkg.bindings = bindings
    monkeypatch.setitem(sys.modules, "cuda", cuda_pkg)
    monkeypatch.setitem(sys.modules, "cuda.bindings", bindings)
    monkeypatch.setitem(sys.modules, "cuda.bindings.driver", driver)
    monkeypatch.setattr(capture.torch.cuda, "device", fake_device)
    monkeypatch.setattr(capture.torch.cuda, "ExternalStream", FakeStream)
    return events


def test_isolated_capture_stream_noop_when_caller_stream_is_none():
    with capture.isolated_capture_stream("cuda:0", None) as (stream, release):
        assert stream is None
        assert release is None


def test_isolated_capture_stream_uses_non_pooled_stream_and_destroys_under_device(monkeypatch):
    events = _fake_cuda_driver(monkeypatch)
    caller = SimpleNamespace(cuda_stream=0x9000)
    caller.wait_stream = lambda other: events.append(("wait_stream", caller.cuda_stream, other.cuda_stream))

    with capture.isolated_capture_stream("cuda:1", caller) as (isolated, release):
        assert isolated is not caller
        assert isolated.cuda_stream == 0x1000
        assert isolated.device == capture.torch.device("cuda:1")
        events.append(("capture_body", isolated.cuda_stream))

    expected_dev = capture.torch.device("cuda:1")
    assert events == [
        ("device_enter", expected_dev),
        ("create", 1, 0x1000),
        ("external_stream", 0x1000, expected_dev),
        ("device_exit", expected_dev),
        ("wait_stream", 0x1000, 0x9000),
        ("capture_body", 0x1000),
        ("wait_stream", 0x9000, 0x1000),
    ]
    # Explicit release destroys under the owning device context once and is idempotent.
    release()
    release()
    assert events[-3:] == [
        ("device_enter", expected_dev),
        ("destroy", 0x1000),
        ("device_exit", expected_dev),
    ]
    assert events.count(("destroy", 0x1000)) == 1


def test_isolated_capture_stream_destroys_unused_handle_if_entry_wait_fails(monkeypatch):
    events = _fake_cuda_driver(monkeypatch)
    caller = SimpleNamespace(cuda_stream=0x9000)
    monkeypatch.setattr(
        capture.torch.cuda.ExternalStream,
        "wait_stream",
        lambda self, other: (_ for _ in ()).throw(RuntimeError("entry wait failed")),
    )
    with pytest.raises(RuntimeError, match="entry wait failed"):
        with capture.isolated_capture_stream("cuda:0", caller):
            pass
    assert ("destroy", 0x1000) in events


def test_isolated_capture_stream_retains_handle_on_capture_or_exit_wait_error(monkeypatch):
    events = _fake_cuda_driver(monkeypatch)
    caller = SimpleNamespace(cuda_stream=0x9000)
    caller.wait_stream = lambda other: events.append(("wait_stream", caller.cuda_stream, other.cuda_stream))

    # Capture body failure can leave partial CUDAGraph objects pinned in the traceback;
    # the stream handle must not be destroyed and recycled underneath them.
    with pytest.raises(RuntimeError, match="capture failed"):
        with capture.isolated_capture_stream("cuda:0", caller) as (isolated, _release):
            events.append(("capture_body", isolated.cuda_stream))
            raise RuntimeError("capture failed")
    assert ("wait_stream", 0x9000, 0x1000) in events
    assert ("destroy", 0x1000) not in events

    # If the unwind exit wait also fails, preserve the original capture exception and keep the handle.
    caller.wait_stream = lambda other: (_ for _ in ()).throw(RuntimeError("unwind wait failed"))
    with pytest.raises(RuntimeError, match="capture failed") as exc_info:
        with capture.isolated_capture_stream("cuda:0", caller):
            raise RuntimeError("capture failed")
    assert any("unwind wait failed" in note for note in exc_info.value.__notes__)
    assert ("destroy", 0x1010) not in events

    # Exit wait failure after capture returns must also retain the handle.
    caller.wait_stream = lambda other: (_ for _ in ()).throw(RuntimeError("exit wait failed"))
    with pytest.raises(RuntimeError, match="exit wait failed"):
        with capture.isolated_capture_stream("cuda:0", caller):
            pass
    assert ("destroy", 0x1020) not in events


def test_dedicated_capture_stream_checks_driver_status_on_create_wrap_and_destroy(monkeypatch):
    _fake_cuda_driver(monkeypatch, create_status=2)
    with pytest.raises(RuntimeError, match="cannot create capture stream"):
        capture._dedicated_capture_stream("cuda:0")

    events = _fake_cuda_driver(monkeypatch, create_status=0, handle_start=0x2000)
    monkeypatch.setattr(
        capture.torch.cuda,
        "ExternalStream",
        lambda handle, *, device: (_ for _ in ()).throw(RuntimeError("wrap failed")),
    )
    with pytest.raises(RuntimeError, match="wrap failed"):
        capture._dedicated_capture_stream("cuda:0")
    assert ("destroy", 0x2000) in events

    events = _fake_cuda_driver(monkeypatch, destroy_status=4, handle_start=0x3000)
    _, release = capture._dedicated_capture_stream("cuda:2")
    with pytest.raises(RuntimeError, match="cannot destroy capture stream"):
        release()
    # Handle stays retained when cuStreamDestroy fails so retry attempts destruction again.
    assert events.count(("destroy", 0x3000)) == 1
    with pytest.raises(RuntimeError, match="cannot destroy capture stream"):
        release()
    assert events.count(("destroy", 0x3000)) == 2


def test_warmup_stream_destroys_raw_handle_if_external_stream_wrap_fails(monkeypatch):
    events = _fake_cuda_driver(monkeypatch, create_status=0, handle_start=0x4000)
    monkeypatch.setattr(capture, "_warmup_streams", {})
    monkeypatch.setattr(capture.torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(
        capture.torch.cuda,
        "ExternalStream",
        lambda handle, *, device: (_ for _ in ()).throw(RuntimeError("warmup wrap failed")),
    )
    with pytest.raises(RuntimeError, match="warmup wrap failed"):
        capture._warmup_stream("cuda:0")
    assert ("destroy", 0x4000) in events
    assert capture._warmup_streams == {}


def test_dedicated_capture_stream_pins_unindexed_cuda_device_across_current_device_switch(monkeypatch):
    events = _fake_cuda_driver(monkeypatch, create_status=0, handle_start=0x5000)
    current = [0]
    monkeypatch.setattr(capture.torch.cuda, "current_device", lambda: current[0])

    stream, release = capture._dedicated_capture_stream("cuda")
    assert stream.device == capture.torch.device("cuda:0")

    current[0] = 1
    release()
    assert events[-3:] == [
        ("device_enter", capture.torch.device("cuda:0")),
        ("destroy", 0x5000),
        ("device_exit", capture.torch.device("cuda:0")),
    ]

    int_stream, int_release = capture._dedicated_capture_stream(0)
    assert int_stream.device == capture.torch.device("cuda:0")
    int_release()
    assert ("destroy", 0x5010) in events


def test_dedicated_capture_stream_does_not_double_destroy_if_device_exit_fails(monkeypatch):
    events = _fake_cuda_driver(monkeypatch, destroy_status=0, handle_start=0x6000)
    _, release = capture._dedicated_capture_stream("cuda:0")

    @contextmanager
    def flaky_exit_device(device):
        events.append(("device_enter", device))
        yield
        events.append(("device_exit_fail", device))
        raise RuntimeError("device restore failed")

    monkeypatch.setattr(capture.torch.cuda, "device", flaky_exit_device)
    with pytest.raises(RuntimeError, match="device restore failed"):
        release()
    assert events.count(("destroy", 0x6000)) == 1
    # Handle was consumed once cuStreamDestroy succeeded; retry must not destroy again.
    release()
    assert events.count(("destroy", 0x6000)) == 1


def test_capture_collectives_enters_sequence_once_per_unique_collective():
    events = []

    class FakeCollective:
        def __init__(self, label):
            self.label = label

        @contextmanager
        def capture(self, *, stream):
            events.append(("enter", self.label, stream))
            try:
                yield
            finally:
                events.append(("exit", self.label, stream))

    first = FakeCollective("tp")
    second = FakeCollective("ep")
    with capture._capture_collectives([first, None, second, first], stream="s0"):
        events.append(("body",))

    assert events == [
        ("enter", "tp", "s0"),
        ("enter", "ep", "s0"),
        ("body",),
        ("exit", "ep", "s0"),
        ("exit", "tp", "s0"),
    ]
