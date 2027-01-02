# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Multi-GPU CUDA device scoping and operand parity tests for `ignition.components.engram`."""

from __future__ import annotations

from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode
from torch._subclasses.functional_tensor import FunctionalTensor, FunctionalTensorMode
from torch.fx.experimental.proxy_tensor import make_fx

from ignition.components import engram


class _MultiGpuHarness:
    def __init__(self, monkeypatch: pytest.MonkeyPatch, *, initial: int = 0) -> None:
        self.active = initial
        self.entered: list[int] = []

        @contextmanager
        def _fake_device(dev):
            prev = self.active
            target = (0 if dev.index is None else int(dev.index)) if isinstance(dev, torch.device) else int(dev)
            self.entered.append(target)
            self.active = target
            try:
                yield
            finally:
                self.active = prev

        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        monkeypatch.setattr(torch.cuda, "device", _fake_device)


class _ConcreteCudaStub:
    """Lightweight non-Fake concrete CUDA tensor stub safe on 0-GPU and 1-GPU hosts."""

    def __init__(self, device: str, shape: tuple[int, ...] = (2,)) -> None:
        self.device = torch.device(device)
        self.shape = shape
        self.is_meta = False

    def numel(self) -> int:
        total = 1
        for dim in self.shape:
            total *= dim
        return total

    def __getitem__(self, _key):
        return _ConcreteCudaStub(str(self.device), (1,))


def _make_staged_operands(
    device: str,
    *,
    tokens: int = 2,
    heads: int = 24,
    weight_width: int = 256,
    scale_width: int = 8,
    contiguous: bool = True,
):
    source = torch.empty((tokens, 16), dtype=torch.bfloat16, device=device)
    if contiguous:
        weight = torch.empty((tokens * heads, weight_width), dtype=torch.uint8, device=device)
    else:
        weight = torch.empty_strided((tokens * heads, weight_width), (weight_width * 2, 1), dtype=torch.uint8, device=device)
    scales = torch.empty((tokens * heads, scale_width), dtype=torch.uint8, device=device)
    hashes = torch.empty((tokens, heads), dtype=torch.int64, device=device)
    count = torch.empty((1,), dtype=torch.int32, device=device)
    out = torch.empty((tokens, heads * 256), dtype=torch.bfloat16, device=device)
    timings = torch.empty((0, 0), dtype=torch.int64, device=device)
    frame = torch.empty((1,), dtype=torch.int32, device=device)
    barrier_in = torch.empty((1,), dtype=torch.bfloat16, device=device)
    barrier_out = torch.empty((1,), dtype=torch.bfloat16, device=device)
    return source, weight, scales, hashes, count, out, timings, frame, barrier_in, barrier_out


def _make_compact_operands(device: str, *, tokens: int = 2, heads: int = 4, contiguous: bool = True):
    return _make_staged_operands(device, tokens=tokens, heads=heads, contiguous=contiguous)


@pytest.mark.parametrize("contiguous,expected_kernel", [(True, "vec"), (False, "scalar")])
def test_lookup_compact_scopes_readiness_and_triton_launch_to_operand_device(
    monkeypatch: pytest.MonkeyPatch,
    contiguous: bool,
    expected_kernel: str,
) -> None:
    harness = _MultiGpuHarness(monkeypatch)
    events: list[tuple[str, int]] = []

    def _fake_wait(*_args, **_kwargs):
        events.append(("wait", harness.active))

    class _FakeKernel:
        def __init__(self, label: str):
            self._label = label

        def __getitem__(self, _grid):
            def _runner(*_args, **_kwargs):
                events.append((self._label, harness.active))

            return _runner

    monkeypatch.setattr(engram, "wait_for_readiness", _fake_wait)
    monkeypatch.setattr(engram, "_compact_lookup_vec", _FakeKernel("vec"))
    monkeypatch.setattr(engram, "_compact_lookup", _FakeKernel("scalar"))

    with FakeTensorMode():
        operands = _make_compact_operands("cuda:1", contiguous=contiguous)
    # Invoke the real eager implementation directly (FakeTensorMode dispatches to register_fake).
    engram._lookup_compact._init_fn(*operands, 0, 0, 128, 0)

    assert harness.active == 0
    assert events == [("wait", 1), (expected_kernel, 1)]


def test_lookup_compact_scopes_zero_token_readiness_and_restores_ambient_on_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    harness = _MultiGpuHarness(monkeypatch)
    events: list[tuple[str, int]] = []

    def _fake_wait(*_args, **_kwargs):
        events.append(("wait", harness.active))

    class _FailingKernel:
        def __getitem__(self, _grid):
            def _runner(*_args, **_kwargs):
                events.append(("fail", harness.active))
                raise RuntimeError("kernel launch failed")

            return _runner

    monkeypatch.setattr(engram, "wait_for_readiness", _fake_wait)
    monkeypatch.setattr(engram, "_compact_lookup_vec", _FailingKernel())
    monkeypatch.setattr(engram, "_compact_lookup", _FailingKernel())

    with FakeTensorMode():
        zero_operands = _make_compact_operands("cuda:1", tokens=0)
        nonzero_operands = _make_compact_operands("cuda:1", tokens=2)

    engram._lookup_compact._init_fn(*zero_operands, 0, 0, 128, 0)
    assert harness.active == 0
    assert events == [("wait", 1)]

    events.clear()
    with pytest.raises(RuntimeError, match="kernel launch failed"):
        engram._lookup_compact._init_fn(*nonzero_operands, 0, 0, 128, 0)
    assert harness.active == 0
    assert events == [("wait", 1), ("fail", 1)]


def test_lookup_compact_rejects_mismatched_operand_devices_symmetrically(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _MultiGpuHarness(monkeypatch)
    monkeypatch.setattr(engram, "wait_for_readiness", lambda *_a, **_kw: pytest.fail("should validate first"))

    with FakeTensorMode():
        gpu1 = _make_compact_operands("cuda:1")
        gpu0 = _make_compact_operands("cuda:0")
        cpu = _make_compact_operands("cpu")

        # Verify both eager (_init_fn) and register_fake (FakeTensorMode custom_op dispatch) reject
        # mismatches across all 10 tensor operands.
        for idx in range(10):
            for base, other in ((gpu1, gpu0), (gpu1, cpu), (cpu, gpu1)):
                mixed = list(base)
                mixed[idx] = other[idx]
                with pytest.raises(ValueError, match="share one device"):
                    engram._lookup_compact._init_fn(*mixed, 0, 0, 128, 0)
                with pytest.raises(ValueError, match="share one device"):
                    engram._lookup_compact(*mixed, 0, 0, 128, 0)


@pytest.mark.parametrize("ambient,target", [(0, 1), (1, 0)])
@pytest.mark.parametrize("weight_width,expected_dtype", [(256, torch.float8_e4m3fn), (128, torch.uint8)])
def test_lookup_scopes_readiness_and_b12x_lookup_to_operand_device(
    monkeypatch: pytest.MonkeyPatch,
    ambient: int,
    target: int,
    weight_width: int,
    expected_dtype: torch.dtype,
) -> None:
    harness = _MultiGpuHarness(monkeypatch, initial=ambient)
    events: list[tuple[str, int, object]] = []

    def _fake_wait(*_args, **_kwargs):
        events.append(("wait", harness.active, None))

    def _fake_lookup_op(plan, weight, scales, hashes, count, out, prepared_tokens, clear_tail):
        events.append(("lookup", harness.active, (plan, weight.dtype, prepared_tokens, clear_tail)))

    monkeypatch.setattr(engram, "wait_for_readiness", _fake_wait)
    monkeypatch.setattr(engram, "lookup_op", _fake_lookup_op)

    with FakeTensorMode():
        operands = _make_staged_operands(f"cuda:{target}", heads=24, weight_width=weight_width)
    engram._lookup._init_fn(*operands, 0, 0, 77, 0)

    assert harness.active == ambient
    assert events == [
        ("wait", target, None),
        ("lookup", target, (77, expected_dtype, 2, True)),
    ]


@pytest.mark.parametrize("ambient,target", [(0, 1), (1, 0)])
@pytest.mark.parametrize("fail_stage", ["wait", "lookup"])
def test_lookup_restores_ambient_device_on_error(
    monkeypatch: pytest.MonkeyPatch,
    ambient: int,
    target: int,
    fail_stage: str,
) -> None:
    harness = _MultiGpuHarness(monkeypatch, initial=ambient)
    events: list[tuple[str, int]] = []

    def _fake_wait(*_args, **_kwargs):
        events.append(("wait", harness.active))
        if fail_stage == "wait":
            raise RuntimeError("wait failed")

    def _fake_lookup_op(*_args, **_kwargs):
        events.append(("lookup", harness.active))
        if fail_stage == "lookup":
            raise RuntimeError("lookup failed")

    monkeypatch.setattr(engram, "wait_for_readiness", _fake_wait)
    monkeypatch.setattr(engram, "lookup_op", _fake_lookup_op)

    with FakeTensorMode():
        operands = _make_staged_operands(f"cuda:{target}", heads=24)

    with pytest.raises(RuntimeError, match=f"{fail_stage} failed"):
        engram._lookup._init_fn(*operands, 0, 0, 77, 0)

    assert harness.active == ambient
    expected = [("wait", target)] if fail_stage == "wait" else [("wait", target), ("lookup", target)]
    assert events == expected


def test_lookup_rejects_mismatched_operand_devices_symmetrically(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _MultiGpuHarness(monkeypatch)
    monkeypatch.setattr(engram, "wait_for_readiness", lambda *_a, **_kw: pytest.fail("should validate first"))
    monkeypatch.setattr(engram, "lookup_op", lambda *_a, **_kw: pytest.fail("should validate first"))

    with FakeTensorMode():
        gpu1 = _make_staged_operands("cuda:1", heads=24)
        gpu0 = _make_staged_operands("cuda:0", heads=24)
        cpu = _make_staged_operands("cpu", heads=24)

        for idx in range(10):
            for base, other in ((gpu1, gpu0), (gpu1, cpu), (cpu, gpu1)):
                mixed = list(base)
                mixed[idx] = other[idx]
                with pytest.raises(ValueError, match="share one device"):
                    engram._lookup._init_fn(*mixed, 0, 0, 77, 0)
                with pytest.raises(ValueError, match="share one device"):
                    engram._lookup(*mixed, 0, 0, 77, 0)


@pytest.mark.parametrize(
    "ambient,target,device_arg",
    [
        (0, 1, "cuda:1"),
        (0, 1, torch.device("cuda", 1)),
        (0, 1, 1),
        (1, 0, "cuda:0"),
    ],
)
def test_engram_inputs_allocate_scopes_external_event_to_target_device(
    monkeypatch: pytest.MonkeyPatch,
    ambient: int,
    target: int,
    device_arg: object,
) -> None:
    harness = _MultiGpuHarness(monkeypatch, initial=ambient)
    events: list[tuple[str, int, object]] = []

    class _FakeEvent:
        def __init__(self, *, external: bool = False):
            events.append(("event_init", harness.active, external))
            self.cuda_event = 42

        def record(self, stream):
            events.append(("event_record", harness.active, stream))

    def _fake_current_stream(dev):
        events.append(("current_stream", harness.active, dev))
        return f"stream:{dev}"

    allocations: list[tuple[str, tuple[int, ...], object]] = []

    def _fake_zeros(shape, *, dtype=None, device=None):
        allocations.append(("zeros", tuple(shape), device))
        return torch.empty(shape, dtype=dtype, device="cpu")

    def _fake_full(shape, fill_value, *, dtype=None, device=None):
        allocations.append(("full", tuple(shape), device))
        return torch.empty(shape, dtype=dtype, device="cpu")

    monkeypatch.setattr(torch.cuda, "Event", _FakeEvent)
    monkeypatch.setattr(torch.cuda, "current_stream", _fake_current_stream)
    monkeypatch.setattr(torch, "zeros", _fake_zeros)
    monkeypatch.setattr(torch, "full", _fake_full)
    timings = SimpleNamespace()

    inputs = engram.EngramInputs.allocate(4, device_arg, timings=timings, heads=24)

    assert harness.active == ambient
    assert inputs.ready.cuda_event == 42
    assert events == [
        ("event_init", target, True),
        ("current_stream", target, device_arg),
        ("event_record", target, f"stream:{device_arg}"),
    ]
    assert allocations == [
        ("zeros", (96, 256), device_arg),
        ("zeros", (96, 8), device_arg),
        ("full", (4, 24), device_arg),
    ]


def test_engram_inputs_allocate_restores_device_on_record_error_and_skips_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    harness = _MultiGpuHarness(monkeypatch, initial=0)

    class _FailingEvent:
        def __init__(self, *, external: bool = False):
            self.external = external

        def record(self, _stream):
            raise RuntimeError("record failed")

    monkeypatch.setattr(torch.cuda, "Event", _FailingEvent)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda dev: f"stream:{dev}")
    timings = SimpleNamespace()

    with pytest.raises(RuntimeError, match="record failed"):
        engram.EngramInputs.allocate(4, "cuda:1", timings=timings, heads=24)
    assert harness.active == 0
    assert harness.entered == [1]

    harness.entered.clear()

    class _OkEvent:
        def __init__(self, *, external: bool = False):
            self.external = external

        def record(self, _stream):
            pass

    monkeypatch.setattr(torch.cuda, "Event", _OkEvent)
    cpu_inputs = engram.EngramInputs.allocate(4, "cpu", timings=timings, heads=24)
    assert cpu_inputs.weights.device == torch.device("cpu")
    assert harness.entered == []


def _make_bare_engram_requests(*, head_indices=None, row_mapping=None):
    req = object.__new__(engram.PreparedEngramRequests)
    req.plan = SimpleNamespace(handle=99)
    req.head_indices = head_indices
    req.row_mapping = row_mapping
    return req


@pytest.mark.parametrize("ambient,target", [(0, 1), (1, 0)])
def test_prepared_engram_requests_hash_window_scopes_eager_cuda_launch(
    monkeypatch: pytest.MonkeyPatch,
    ambient: int,
    target: int,
) -> None:
    harness = _MultiGpuHarness(monkeypatch, initial=ambient)
    seen: list[tuple[str, int, int]] = []

    def _fake_hash_op(handle, *args):
        seen.append(("hash_op", harness.active, handle))

    monkeypatch.setattr(engram, "hash_op", _fake_hash_op)
    req = _make_bare_engram_requests()
    dev = f"cuda:{target}"
    stubs = tuple(_ConcreteCudaStub(dev) for _ in range(10))
    args = (*stubs, 2)
    out = req._hash_window(None, None, None, None, args=args, full_hashes=stubs[7], dest=stubs[7])

    assert out is stubs[7]
    assert harness.active == ambient
    assert seen == [("hash_op", target, 99)]

    def _failing_hash_op(handle, *args):
        seen.append(("fail", harness.active, handle))
        raise RuntimeError("hash failed")

    seen.clear()
    monkeypatch.setattr(engram, "hash_op", _failing_hash_op)
    with pytest.raises(RuntimeError, match="hash failed"):
        req._hash_window(None, None, None, None, args=args, full_hashes=stubs[7], dest=stubs[7])
    assert harness.active == ambient
    assert seen == [("fail", target, 99)]


def test_prepared_engram_requests_hash_window_rejects_mismatched_devices_before_launch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _MultiGpuHarness(monkeypatch, initial=0)
    monkeypatch.setattr(engram, "hash_op", lambda *_a, **_kw: pytest.fail("should validate before hash_op"))

    # Pre-bound args path: mismatch on any of the 10 hash_op tensors, head_indices, row_mapping, or dest.
    gpu1 = [_ConcreteCudaStub("cuda:1") for _ in range(10)]
    gpu0 = [_ConcreteCudaStub("cuda:0") for _ in range(10)]
    cpu = [_ConcreteCudaStub("cpu") for _ in range(10)]
    for base, other in ((gpu1, gpu0), (gpu1, cpu), (cpu, gpu1)):
        for idx in range(10):
            mixed = list(base)
            mixed[idx] = other[idx]
            req = _make_bare_engram_requests()
            with pytest.raises(ValueError, match="share one device"):
                req._hash_window(
                    None, None, None, None,
                    args=(*mixed, 2), full_hashes=mixed[7], dest=mixed[7],
                )
        req_hi = _make_bare_engram_requests(head_indices=other[0])
        with pytest.raises(ValueError, match="share one device"):
            req_hi._hash_window(
                None, None, None, None,
                args=(*base, 2), full_hashes=base[7], dest=base[7],
            )
        req_rm = _make_bare_engram_requests(row_mapping=other[0])
        with pytest.raises(ValueError, match="share one device"):
            req_rm._hash_window(
                None, None, None, None,
                args=(*base, 2), full_hashes=base[7], dest=base[7],
            )
        req_dest = _make_bare_engram_requests()
        with pytest.raises(ValueError, match="share one device"):
            req_dest._hash_window(
                None, None, None, None,
                args=(*base, 2), full_hashes=base[7], dest=other[7],
            )

    # Functional path (args is None): mismatch on token_ids, starts, history, counts, or dest.
    with FakeTensorMode():
        for base_dev, other_dev in (("cuda:1", "cuda:0"), ("cuda:1", "cpu"), ("cpu", "cuda:1")):
            base_inputs = (
                torch.empty((2,), dtype=torch.int64, device=base_dev),
                torch.empty((2,), dtype=torch.int32, device=base_dev),
                torch.empty((1, 3), dtype=torch.int64, device=base_dev),
                torch.empty((2,), dtype=torch.int32, device=base_dev),
            )
            other_inputs = (
                torch.empty((2,), dtype=torch.int64, device=other_dev),
                torch.empty((2,), dtype=torch.int32, device=other_dev),
                torch.empty((1, 3), dtype=torch.int64, device=other_dev),
                torch.empty((2,), dtype=torch.int32, device=other_dev),
            )
            for idx in range(4):
                mixed_in = list(base_inputs)
                mixed_in[idx] = other_inputs[idx]
                req = _make_bare_engram_requests()
                with pytest.raises(ValueError, match="share one device"):
                    req._hash_window(*mixed_in)


def test_prepared_engram_requests_hash_window_skips_device_scope_during_tracing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _forbid_device(_dev):
        raise AssertionError("torch.cuda.device must not be entered during fake/meta/functional/FX tracing")

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device", _forbid_device)
    monkeypatch.setattr(engram, "hash_op", lambda *_a, **_kw: None)

    req = _make_bare_engram_requests()

    # 1. FakeTensorMode (cuda:0 keeps the test safe on physical 1-GPU CUDA hosts).
    with FakeTensorMode():
        fake_args = tuple(torch.empty((2,), dtype=torch.int64, device="cuda:0") for _ in range(10))
        req._hash_window(None, None, None, None, args=(*fake_args, 2), full_hashes=fake_args[7], dest=fake_args[7])

        # 2. FunctionalTensor wrapping a FakeTensor.
        with FunctionalTensorMode():
            func_args = tuple(FunctionalTensor.to_functional(t) for t in fake_args)
            req._hash_window(None, None, None, None, args=(*func_args, 2), full_hashes=func_args[7], dest=func_args[7])

    # 3. Meta tensors.
    meta_args = tuple(torch.empty((2,), dtype=torch.int64, device="meta") for _ in range(10))
    req._hash_window(None, None, None, None, args=(*meta_args, 2), full_hashes=meta_args[7], dest=meta_args[7])

    # 4. torch.compiler.is_compiling() active.
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    concrete_args = tuple(_ConcreteCudaStub("cuda:0") for _ in range(10))
    req._hash_window(
        None, None, None, None, args=(*concrete_args, 2), full_hashes=concrete_args[7], dest=concrete_args[7]
    )
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: False)

    # 5. ProxyTorchDispatchMode active (simulating proxy tracing on concrete CUDA stubs).
    import torch.fx.experimental.proxy_tensor as proxy_tensor

    monkeypatch.setattr(proxy_tensor, "get_proxy_mode", lambda: object())
    req._hash_window(
        None, None, None, None, args=(*concrete_args, 2), full_hashes=concrete_args[7], dest=concrete_args[7]
    )
    monkeypatch.undo()

    # 6. End-to-end make_fx tracing with real b12x::engram_hash custom_op (dispatches to _hash_fake).
    monkeypatch.setattr(torch.cuda, "device", _forbid_device)
    t_ids = torch.zeros((2,), dtype=torch.int64)
    starts = torch.tensor([0, 2], dtype=torch.int32)
    history = torch.zeros((1, 3), dtype=torch.int64)
    counts = torch.tensor([2, 1], dtype=torch.int32)
    gm = make_fx(lambda a, b, c, d: req._hash_window(a, b, c, d), tracing_mode="fake", _allow_non_fake_inputs=True)(
        t_ids, starts, history, counts
    )
    ops = [str(node.target) for node in gm.graph.nodes if node.op == "call_function"]
    assert any("engram_hash" in op for op in ops)
