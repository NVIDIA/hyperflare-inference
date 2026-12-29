# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Multi-GPU CUDA device scoping and operand parity tests for `ignition.preparation.triton`."""

from __future__ import annotations

from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode

from ignition.preparation.triton import launch_triton, prepare_triton, warmup_triton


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


def test_warmup_prepare_call_and_launch_scope_to_cuda_operand_device(monkeypatch: pytest.MonkeyPatch) -> None:
    harness = _MultiGpuHarness(monkeypatch)
    warmup_devices: list[int] = []
    launch_devices: list[tuple[str, int, tuple[int, ...]]] = []

    class _FakeCompiled:
        def __getitem__(self, grid):
            def _runner(*args):
                launch_devices.append(("compiled", harness.active, grid))
                return args

            return _runner

    compiled = _FakeCompiled()

    def _fake_warmup(*args, grid, **kwargs):
        del args, grid, kwargs
        warmup_devices.append(harness.active)
        return compiled

    kernel = SimpleNamespace(warmup=_fake_warmup)

    with FakeTensorMode():
        a = torch.empty((16,), dtype=torch.float32, device="cuda:1")
        b = torch.empty((16,), dtype=torch.float32, device="cuda:1")

        out = warmup_triton(kernel, (a, b, 16), (1, 1, 1), num_warps=4)
        assert out is compiled
        assert harness.active == 0
        assert warmup_devices == [1]

        prepared = prepare_triton(kernel, (a, b, 16), (2, 1, 1), num_warps=4)
        assert harness.active == 0
        assert warmup_devices == [1, 1]

        prepared()
        assert harness.active == 0
        assert launch_devices == [("compiled", 1, (2, 1, 1))]

        launch_triton(kernel, compiled, (a, b, 16), (3, 1, 1), num_warps=4)
        assert harness.active == 0
        assert launch_devices == [("compiled", 1, (2, 1, 1)), ("compiled", 1, (3, 1, 1))]


def test_triton_helpers_reject_mixed_device_tensors_symmetrically(monkeypatch: pytest.MonkeyPatch) -> None:
    _MultiGpuHarness(monkeypatch)
    compiled = SimpleNamespace(__getitem__=lambda self, grid: (lambda *args: None))
    kernel = SimpleNamespace(warmup=lambda *args, **kwargs: compiled)

    with FakeTensorMode():
        gpu0 = torch.empty((16,), dtype=torch.float32, device="cuda:0")
        gpu1 = torch.empty((16,), dtype=torch.float32, device="cuda:1")
        cpu = torch.empty((16,), dtype=torch.float32, device="cpu")

        for pair in ((gpu0, gpu1), (gpu1, gpu0), (gpu1, cpu), (cpu, gpu1)):
            with pytest.raises(ValueError, match="share one device"):
                warmup_triton(kernel, (*pair, 16), (1,))
            with pytest.raises(ValueError, match="share one device"):
                prepare_triton(kernel, (*pair, 16), (1,))
            with pytest.raises(ValueError, match="share one device"):
                launch_triton(kernel, compiled, (*pair, 16), (1,))
