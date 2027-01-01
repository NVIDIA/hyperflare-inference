# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Multi-GPU CUDA device scoping and operand parity tests for `flare::staged_engram_compact`."""

from __future__ import annotations

from contextlib import contextmanager

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode

from ignition.components import engram


class _MultiGpuHarness:
    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.active = 0

        @contextmanager
        def _fake_device(dev):
            prev = self.active
            target = (0 if dev.index is None else int(dev.index)) if isinstance(dev, torch.device) else int(dev)
            self.active = target
            try:
                yield
            finally:
                self.active = prev

        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        monkeypatch.setattr(torch.cuda, "device", _fake_device)


def _make_compact_operands(device: str, *, tokens: int = 2, heads: int = 4, contiguous: bool = True):
    source = torch.empty((tokens, 16), dtype=torch.bfloat16, device=device)
    if contiguous:
        weight = torch.empty((tokens * heads, 256), dtype=torch.uint8, device=device)
    else:
        weight = torch.empty_strided((tokens * heads, 256), (512, 1), dtype=torch.uint8, device=device)
    scales = torch.empty((tokens * heads, 8), dtype=torch.uint8, device=device)
    hashes = torch.empty((tokens, heads), dtype=torch.int64, device=device)
    count = torch.empty((1,), dtype=torch.int32, device=device)
    out = torch.empty((tokens, heads * 256), dtype=torch.bfloat16, device=device)
    timings = torch.empty((0, 0), dtype=torch.int64, device=device)
    frame = torch.empty((1,), dtype=torch.int32, device=device)
    barrier_in = torch.empty((1,), dtype=torch.bfloat16, device=device)
    barrier_out = torch.empty((1,), dtype=torch.bfloat16, device=device)
    return source, weight, scales, hashes, count, out, timings, frame, barrier_in, barrier_out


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
