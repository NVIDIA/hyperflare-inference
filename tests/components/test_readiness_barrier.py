# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU unit tests for the decoupled readiness barrier protocol and sampler broadcast attachment."""

from types import SimpleNamespace

import pytest
import torch

from ignition.components import readiness
from ignition.components.readiness import BARRIER_DTYPE, BARRIER_SHAPE, PreparedReadinessWait


def _fake_timings(intervals=2):
    return SimpleNamespace(
        frame=torch.zeros(1, dtype=torch.int32),
        timestamps=torch.zeros((2, 3 * intervals), dtype=torch.int64),
    )


def test_readiness_wait_single_rank_and_no_barrier_register_no_handle():
    timings = _fake_timings(2)
    wait_none = PreparedReadinessWait(timings, 0)
    assert wait_none.handle == 0
    assert wait_none.input is None and wait_none.output is None
    none_in, none_out = wait_none.operands(torch.zeros(1))
    assert none_in.shape == (1,) and none_out.shape == (1,)
    assert none_in.dtype == BARRIER_DTYPE and none_out.dtype == BARRIER_DTYPE

    single_barrier = SimpleNamespace(single=True)
    wait_single = PreparedReadinessWait(timings, 1, barrier=single_barrier)
    assert wait_single.handle == 0
    assert wait_single.input is None and wait_single.output is None
    # Dummy operands are shared on the export-scoped timings instance.
    single_in, single_out = wait_single.operands(torch.zeros(1))
    assert single_in is none_in and single_out is none_out

    with pytest.raises(ValueError, match="outside its timestamp buffer"):
        PreparedReadinessWait(timings, 2)


def test_readiness_wait_registers_barrier_callable_and_forwards_functional():
    calls = []
    functional_sessions = []

    class FakeBarrier:
        single = False

        def functional(self, *, session):
            functional_sessions.append(session)
            return self

        def __call__(self, inp, out):
            calls.append((inp, out))
            out.copy_(inp + 1)
            return out

    timings = _fake_timings(1)
    barrier = FakeBarrier()
    wait = PreparedReadinessWait(timings, 0, barrier=barrier)
    assert wait.handle > 0
    assert readiness._BARRIERS[wait.handle - 1] is barrier

    inp, out = wait.operands(torch.zeros(1))
    readiness._BARRIERS[wait.handle - 1](inp, out)
    assert len(calls) == 1
    assert torch.all(out == 1)

    sentinel = object()
    wait.functional(session=sentinel)
    assert functional_sessions == [sentinel]
    assert wait.input is None and wait.output is None
    fresh_in, fresh_out = wait.operands(torch.zeros(1))
    assert fresh_in.shape == BARRIER_SHAPE and fresh_out.shape == BARRIER_SHAPE


def test_readiness_timings_defaults_disabled_and_opt_in_enabled(monkeypatch):
    fake_device = SimpleNamespace(type="cuda")
    fake_frame = SimpleNamespace(shape=(1,), dtype=torch.int32, device=fake_device)
    real_empty = torch.empty
    real_zeros = torch.zeros

    def cpu_empty(shape, *, dtype=None, device=None):
        assert device is fake_device
        return real_empty(shape, dtype=dtype, device="cpu")

    def cpu_zeros(shape, *, dtype=None, device=None):
        assert device is fake_device
        return real_zeros(shape, dtype=dtype, device="cpu")

    monkeypatch.setattr(torch, "empty", cpu_empty)
    monkeypatch.setattr(torch, "zeros", cpu_zeros)

    default_timings = readiness.ReadinessTimings.allocate(fake_frame, 2)
    assert default_timings.enabled is False
    assert default_timings.intervals == 2
    assert default_timings.timestamps.shape == (0, 0)
    assert default_timings.timestamps.numel() == 0
    assert default_timings.buffers() == {}

    enabled_timings = readiness.ReadinessTimings.allocate(fake_frame, 2, enabled=True)
    assert enabled_timings.enabled is True
    assert enabled_timings.intervals == 2
    assert enabled_timings.timestamps.shape == (2, 6)
    assert enabled_timings.buffers() == {"readiness_timestamps": enabled_timings.timestamps}

    # Wait validation uses timings.intervals even when timestamps are disabled (empty).
    fake_frame.device = torch.device("cpu")
    wait = PreparedReadinessWait(default_timings, 1)
    assert wait.handle == 0
    with pytest.raises(ValueError, match="outside its timestamp buffer"):
        PreparedReadinessWait(default_timings, 2)


def test_wait_for_readiness_skips_timestamps_when_disabled(monkeypatch):
    import cuda.bindings.driver as driver

    recorded = []
    waits = []
    monkeypatch.setattr(readiness, "record_timestamp", lambda *args, **kwargs: recorded.append((args, kwargs)))
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device=None: SimpleNamespace(cuda_stream=11))
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(driver, "CUstream", lambda s: s)
    monkeypatch.setattr(driver, "CUevent", lambda e: e)
    monkeypatch.setattr(driver, "cuStreamWaitEvent", lambda s, e, f: (waits.append((s, e, f)) or 0,))

    src = torch.zeros(1)
    frame = torch.zeros(1, dtype=torch.int32)
    empty_ts = torch.empty((0, 0), dtype=torch.int64)
    readiness.wait_for_readiness(src, 99, empty_ts, frame, 0, src, src, 0)
    assert waits == [(11, 99, 0)]
    assert recorded == []

    full_ts = torch.zeros((2, 3), dtype=torch.int64)
    readiness.wait_for_readiness(src, 99, full_ts, frame, 0, src, src, 0)
    assert len(waits) == 2
    assert len(recorded) == 2
