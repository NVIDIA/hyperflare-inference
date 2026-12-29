# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for CUDA device scoping in readiness and grammar-delivery event waits."""

from __future__ import annotations

from contextlib import contextmanager
import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

from ignition.components import grammar_delivery, readiness


class _FakeDriver:
    def __init__(self, active_device_ref: list[int], *, status: int = 0) -> None:
        self._active = active_device_ref
        self._status = status
        self.wait_calls: list[tuple[int, int, int, int]] = []

    @staticmethod
    def CUstream(handle: int) -> int:
        return int(handle)

    @staticmethod
    def CUevent(handle: int) -> int:
        return int(handle)

    def cuStreamWaitEvent(self, stream: int, event: int, flags: int) -> tuple[int]:
        self.wait_calls.append((stream, event, flags, self._active[0]))
        return (self._status,)


def _install_fake_cuda_env(
    monkeypatch: pytest.MonkeyPatch,
    *,
    ambient_device: int,
    capturing_devices: set[int],
    driver_status: int = 0,
) -> tuple[list[int], _FakeDriver, list[tuple[int, int]]]:
    active = [ambient_device]
    fake_driver = _FakeDriver(active, status=driver_status)
    timestamp_launches: list[tuple[int, int]] = []

    cuda_pkg = ModuleType("cuda")
    bindings_pkg = ModuleType("cuda.bindings")
    bindings_pkg.driver = fake_driver
    cuda_pkg.bindings = bindings_pkg
    monkeypatch.setitem(sys.modules, "cuda", cuda_pkg)
    monkeypatch.setitem(sys.modules, "cuda.bindings", bindings_pkg)
    monkeypatch.setitem(sys.modules, "cuda.bindings.driver", fake_driver)

    @contextmanager
    def _fake_device(dev: torch.device):
        prev = active[0]
        active[0] = dev.index
        try:
            yield
        finally:
            active[0] = prev

    def _fake_current_stream(dev: torch.device | None = None):
        idx = active[0] if dev is None else dev.index
        return SimpleNamespace(cuda_stream=0x1000 + idx)

    def _fake_is_capturing() -> bool:
        return active[0] in capturing_devices

    class _FakeTimestampKernel:
        def __getitem__(self, _grid):
            def _launch(_timestamps, _frame, _write_next, _stride, slot, **_kwargs):
                timestamp_launches.append((slot, active[0]))

            return _launch

    monkeypatch.setattr(torch.cuda, "device", _fake_device)
    monkeypatch.setattr(torch.cuda, "current_stream", _fake_current_stream)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", _fake_is_capturing)
    monkeypatch.setattr(readiness, "_timestamp", _FakeTimestampKernel())
    return active, fake_driver, timestamp_launches


@pytest.mark.parametrize(
    ("ambient_device", "target_device", "capturing_devices", "expected_flags"),
    [
        # Target device is capturing while ambient device is idle -> must pass CU_EVENT_WAIT_EXTERNAL (1).
        (0, 1, {1}, 1),
        # Ambient device is capturing while target device is idle -> must pass CU_EVENT_WAIT_DEFAULT (0).
        (0, 1, {0}, 0),
    ],
)
def test_wait_for_readiness_scopes_capture_query_and_timestamps_to_source_device(
    monkeypatch: pytest.MonkeyPatch,
    ambient_device: int,
    target_device: int,
    capturing_devices: set[int],
    expected_flags: int,
) -> None:
    active, fake_driver, timestamp_launches = _install_fake_cuda_env(
        monkeypatch,
        ambient_device=ambient_device,
        capturing_devices=capturing_devices,
    )
    target = torch.device("cuda", target_device)
    source = SimpleNamespace(device=target)
    timings = SimpleNamespace(device=target, shape=(2, 6), numel=lambda: 12)
    frame = SimpleNamespace(device=target)
    barrier_devices: list[int] = []

    def _fake_barrier(_inp, _out):
        barrier_devices.append(active[0])

    handle = 999
    monkeypatch.setitem(readiness._BARRIERS, handle - 1, _fake_barrier)

    readiness.wait_for_readiness(source, 0xCAFE, timings, frame, 1, None, None, handle)

    assert active[0] == ambient_device
    assert fake_driver.wait_calls == [(0x1000 + target_device, 0xCAFE, expected_flags, target_device)]
    assert timestamp_launches == [(3, target_device), (4, target_device), (5, target_device)]
    assert barrier_devices == [target_device]


@pytest.mark.parametrize(
    ("ambient_device", "target_device", "capturing_devices", "expected_flags"),
    [
        (0, 1, {1}, 1),
        (0, 1, {0}, 0),
    ],
)
def test_wait_grammar_masks_scopes_capture_query_to_source_device(
    monkeypatch: pytest.MonkeyPatch,
    ambient_device: int,
    target_device: int,
    capturing_devices: set[int],
    expected_flags: int,
) -> None:
    active, fake_driver, _ = _install_fake_cuda_env(
        monkeypatch,
        ambient_device=ambient_device,
        capturing_devices=capturing_devices,
    )
    target = torch.device("cuda", target_device)
    source = SimpleNamespace(device=target)
    empty = SimpleNamespace(device=target, numel=lambda: 0)

    grammar_delivery._wait_grammar_masks._init_fn(
        source, empty, empty, empty, empty, empty, empty, empty, -1, 0, 0xBEEF
    )

    assert active[0] == ambient_device
    assert fake_driver.wait_calls == [(0x1000 + target_device, 0xBEEF, expected_flags, target_device)]


def test_wait_for_readiness_and_grammar_wait_raise_on_driver_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    active, _fake_driver, _ = _install_fake_cuda_env(
        monkeypatch,
        ambient_device=0,
        capturing_devices={1},
        driver_status=700,
    )
    target = torch.device("cuda", 1)
    source = SimpleNamespace(device=target)
    empty = SimpleNamespace(device=target, numel=lambda: 0)

    with pytest.raises(RuntimeError, match="embedding readiness wait failed: 700"):
        readiness.wait_for_readiness(source, 0xCAFE, empty, empty, 0, None, None, 0)
    assert active[0] == 0

    with pytest.raises(RuntimeError, match="grammar readiness wait failed: 700"):
        grammar_delivery._wait_grammar_masks._init_fn(
            source, empty, empty, empty, empty, empty, empty, empty, -1, 0, 0xBEEF
        )
    assert active[0] == 0


def test_record_timestamp_scopes_triton_launch_to_timestamps_device(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    active, _fake_driver, timestamp_launches = _install_fake_cuda_env(
        monkeypatch,
        ambient_device=0,
        capturing_devices=set(),
    )
    timings = SimpleNamespace(device=torch.device("cuda", 2), shape=(2, 3))
    frame = SimpleNamespace(device=torch.device("cuda", 2))

    readiness.record_timestamp(timings, frame, 1, write_next=1)

    assert active[0] == 0
    assert timestamp_launches == [(1, 2)]
