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
