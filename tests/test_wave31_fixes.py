# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for Wave 31 local bug fixes in ignition."""

from types import SimpleNamespace

import pytest
import torch

from ignition.components import readiness, sampling
from ignition.preparation import examples as prep_examples
from ignition.preparation.scratch import _compatible_asymmetric_views
from ignition.runtime_patches import memory_planning


class _FakePool:
    def __init__(self, idx, events, *, fail_enter=False):
        self.idx = idx
        self.events = events
        self.released = False
        self.fail_enter = fail_enter

    def __enter__(self):
        if self.fail_enter:
            raise RuntimeError("pool enter failed")
        self.events.append(("enter", self.idx, self.released))
        assert not self.released, "allocated inside an already-released pool"
        return self

    def __exit__(self, *args):
        self.events.append(("exit", self.idx))

    def release_backing(self):
        self.released = True
        self.events.append(("release", self.idx))


def test_declaration_tensor_rotates_scratch_pool_before_allocating_and_clears_on_factory_error():
    """Wave 31 FC-H2: rotate to fresh pool BEFORE allocating storage; clear _POOL before release/factory."""
    events = []
    created = []

    def make_pool():
        pool = _FakePool(len(created), events)
        created.append(pool)
        return pool

    first = make_pool()
    cache = {
        prep_examples._POOL: first,
        prep_examples._POOL_FACTORY: make_pool,
        prep_examples._POOL_FLUSH_BYTES: 32,
        prep_examples._POOL_BYTES: 0,
    }

    # First 16-byte tensor fits in pool 0 (acc becomes 16).
    t1 = prep_examples.declaration_tensor(cache, "role_a", (4,), torch.float32, "cpu")
    assert t1.shape == (4,)
    assert cache[prep_examples._POOL] is first
    assert not first.released
    assert cache[prep_examples._POOL_BYTES] == 16

    # Second 24-byte tensor triggers rotation (16 + 24 >= 32): pool 0 MUST be released
    # BEFORE entering pool 1, and the allocation MUST run inside active pool 1 (never released pool 0).
    t2 = prep_examples.declaration_tensor(cache, "role_b", (6,), torch.float32, "cpu")
    assert t2.shape == (6,)
    assert first.released
    assert len(created) == 2
    assert cache[prep_examples._POOL] is created[1]
    assert not created[1].released
    assert cache[prep_examples._POOL_BYTES] == 24
    assert events == [
        ("enter", 0, False),
        ("exit", 0),
        ("release", 0),
        ("enter", 1, False),
        ("exit", 1),
    ]

    # If the pool factory raises during rotation, _POOL MUST already be popped (no stale released pool).
    def failing_factory():
        raise RuntimeError("factory boom")

    cache[prep_examples._POOL_FACTORY] = failing_factory
    with pytest.raises(RuntimeError, match="factory boom"):
        prep_examples.declaration_tensor(cache, "role_c", (6,), torch.float32, "cpu")
    assert prep_examples._POOL not in cache
    assert cache[prep_examples._POOL_BYTES] == 0
    assert created[1].released


def test_memory_planning_handles_degenerate_live_ranges_and_removes_dead_helper():
    """Wave 31 FC-H6: beg[i] >= end[i] live ranges never crash conflict/peak/pack."""
    assert not hasattr(memory_planning, "_greedy_place_above")

    # _build_conflict_graph rejects degenerate beg >= end explicitly, while _live_peak_and_max_active ignores them.
    beg = [0, 5, 5, 10, 2]
    end = [4, 5, 3, 15, 8]
    nb = [256, 512, 1024, 256, 512]
    with pytest.raises(ValueError, match="degenerate live range"):
        memory_planning._build_conflict_graph(beg, end)
    peak, _ = memory_planning._live_peak_and_max_active(range(len(beg)), nb, beg, end)
    assert peak == 768

    class _FakeBlock:
        def __init__(self, size, b, e):
            self.symbolic_size = size
            self.live_range = SimpleNamespace(begin=b, end=e)

        def get_earliest_available(self):
            return None

    blocks = [
        _FakeBlock(512, 0, 4),
        _FakeBlock(1024, 5, 5),  # empty range beg == end
        _FakeBlock(768, 8, 3),   # inverted range beg > end
        _FakeBlock(512, 2, 6),
    ]
    # Degenerate live ranges safely fall back to Inductor's default planner (return None).
    assert memory_planning._pack_flat_pool(blocks, compact=False) is None
    assert memory_planning._pack_flat_pool(blocks, compact=True, compact_min_bytes=0) is None


def test_scratch_compatible_asymmetric_views_narrows_relaxation():
    """Wave 31 FC-M6: allow per-rank shape asymmetry while rejecting dtype/ndim/count mismatches."""
    # Asymmetric row counts (e.g. PF30-1 13, 12, 11) with matching structure, ndim, and dtypes pass.
    r0 = [[((26, 5120), torch.bfloat16), ((13, 128), torch.float32)]]
    r1 = [[((24, 5120), torch.bfloat16), ((12, 128), torch.float32)]]
    r2 = [[((22, 5120), torch.bfloat16), ((11, 128), torch.float32)]]
    assert _compatible_asymmetric_views([r0, r1, r2])

    # Mismatched dtype rejected.
    r2_bad_dtype = [[((22, 5120), torch.float16), ((11, 128), torch.float32)]]
    assert not _compatible_asymmetric_views([r0, r1, r2_bad_dtype])

    # Mismatched ndim rejected.
    r2_bad_ndim = [[((22, 1, 5120), torch.bfloat16), ((11, 128), torch.float32)]]
    assert not _compatible_asymmetric_views([r0, r1, r2_bad_ndim])

    # Mismatched view count rejected.
    r2_bad_views = [[((22, 5120), torch.bfloat16)]]
    assert not _compatible_asymmetric_views([r0, r1, r2_bad_views])

    # Mismatched callback count rejected.
    assert not _compatible_asymmetric_views([r0, r1, [*r2, []]])


def test_sampling_histogram_host_does_not_leak_without_explicit_host_allocator(monkeypatch):
    """Wave 31 FC-H1: FLARE_DS41_HISTOGRAM_HOST=1 without host_allocator allocates cleanly without leaking."""
    monkeypatch.setenv("FLARE_DS41_HISTOGRAM_HOST", "1")
    assert sampling.histogram_host_enabled() is True
    # Without host_allocator, DeviceRequestState.allocate allocates a normal tensor on device and does NOT
    # attempt a discarded host allocation on active_core_storage().
    state = sampling.DeviceRequestState.allocate("cpu", vocab_size=64, capacity=2)
    assert state.histogram.shape == (2, 64)
    assert state.histogram.dtype == torch.int32

    # With explicit host_allocator, it allocates exactly once via host_allocator.
    calls = []

    def fake_host_allocator(name, shape, dtype):
        calls.append((name, shape, dtype))
        t = torch.ones(shape, dtype=dtype)
        return SimpleNamespace(host_view=t, device_view=t)

    state2 = sampling.DeviceRequestState.allocate(
        "cpu", vocab_size=64, capacity=2, host_allocator=fake_host_allocator
    )
    assert calls == [("request_histogram", (2, 64), torch.int32)]
    assert torch.all(state2.histogram == 0)

    # Default (unset) keeps histogram_host_enabled() False.
    monkeypatch.delenv("FLARE_DS41_HISTOGRAM_HOST", raising=False)
    assert sampling.histogram_host_enabled() is False


def test_readiness_timestamps_disabled_allocates_zero_elements(monkeypatch):
    """Wave 31 FC-M7: FLARE_READINESS_TIMESTAMPS=0 skips allocating timestamp buffer elements."""
    monkeypatch.setenv("FLARE_READINESS_TIMESTAMPS", "0")
    assert readiness.readiness_timestamps_enabled() is False

    # Stub device check for CPU test: inspect allocation branch directly via a fake CUDA frame.
    class _FakeCudaFrame:
        shape = (1,)
        dtype = torch.int32
        device = SimpleNamespace(type="cuda")

    empty_calls = []
    zeros_calls = []
    orig_empty = torch.empty
    orig_zeros = torch.zeros

    def spy_empty(shape, **kwargs):
        empty_calls.append((shape, kwargs.get("dtype")))
        return orig_empty(shape, dtype=kwargs.get("dtype"), device="cpu")

    def spy_zeros(shape, **kwargs):
        zeros_calls.append((shape, kwargs.get("dtype")))
        return orig_zeros(shape, dtype=kwargs.get("dtype"), device="cpu")

    monkeypatch.setattr(torch, "empty", spy_empty)
    monkeypatch.setattr(torch, "zeros", spy_zeros)

    timings = readiness.ReadinessTimings(_FakeCudaFrame(), 4)
    assert timings.timestamps.shape == (0, 0)
    assert timings.timestamps.numel() == 0
    assert timings.buffers() == {}
    assert empty_calls == [((0, 0), torch.int64)]
    assert zeros_calls == []

    monkeypatch.setenv("FLARE_READINESS_TIMESTAMPS", "1")
    assert readiness.readiness_timestamps_enabled() is True
    timings_on = readiness.ReadinessTimings(_FakeCudaFrame(), 4)
    assert timings_on.timestamps.shape == (2, 12)
    assert "readiness_timestamps" in timings_on.buffers()
    assert zeros_calls == [((2, 12), torch.int64)]
