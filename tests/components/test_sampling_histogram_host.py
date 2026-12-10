# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU-only unit tests for Wave 30 FC30-4 MappedHost DeviceRequestState.histogram."""

from types import SimpleNamespace

import torch

from ignition.components import sampling
from ignition.preparation import persistent


def test_histogram_host_flag_is_opt_in():
    assert sampling.histogram_host_enabled({}) is False
    assert sampling.histogram_host_enabled({"FLARE_DS41_HISTOGRAM_HOST": "0"}) is False
    assert sampling.histogram_host_enabled({"FLARE_DS41_HISTOGRAM_HOST": "false"}) is False
    assert sampling.histogram_host_enabled({"FLARE_DS41_HISTOGRAM_HOST": "1"}) is True
    assert sampling.histogram_host_enabled({"FLARE_DS41_HISTOGRAM_HOST": "true"}) is True


def test_device_request_state_histogram_host_allocator_keeps_int32_lossless(monkeypatch):
    monkeypatch.setenv("FLARE_DS41_HISTOGRAM_HOST", "1")
    allocated = []

    def fake_host_allocate(name, shape, dtype):
        buf = torch.full(shape, 7, dtype=dtype, device="cpu")
        region = SimpleNamespace(
            name=name,
            address=buf.data_ptr(),
            extent=buf.numel() * buf.element_size(),
            closed=False,
            host_view=buf,
            device_view=buf,
        )
        allocated.append(region)
        return region

    state = sampling.DeviceRequestState.allocate(
        "cpu",
        vocab_size=256,
        capacity=4,
        host_allocator=fake_host_allocate,
    )
    assert len(allocated) == 1
    assert allocated[0].name == "request_histogram"
    assert state.histogram.dtype is torch.int32
    assert state.histogram.shape == (4, 256)
    assert state.histogram.data_ptr() == allocated[0].device_view.data_ptr()
    assert int(state.histogram.abs().sum()) == 0

    # Verify >32K counts remain 100% lossless in int32 (no int16 truncation).
    state.histogram[0, 42] = 65_537
    assert int(state.histogram[0, 42]) == 65_537

    # Verify persistent_copy retains MappedHost tensors ONLY when preserve_host=True,
    # and otherwise materializes a fresh copy (preventing MappedHost table slices like
    # device_noise_row from accidentally staying in host memory).
    fake_storage = SimpleNamespace(host_regions=allocated, device=0, _persistent_arena=None)
    token = persistent._ACTIVE_STORAGE.set(fake_storage)
    try:
        copied = persistent.persistent_copy(state.histogram, preserve_host=True)
        copied_dev = persistent.persistent_copy(state.histogram)
    finally:
        persistent._ACTIVE_STORAGE.reset(token)
    assert copied is state.histogram
    assert copied.data_ptr() == state.histogram.data_ptr()
    assert copied_dev is not state.histogram
    assert torch.equal(copied_dev, state.histogram)


def test_device_request_state_default_does_not_use_host_allocator(monkeypatch):
    monkeypatch.delenv("FLARE_DS41_HISTOGRAM_HOST", raising=False)
    calls = []

    def fail_host_allocate(*args, **kwargs):
        calls.append(args)
        raise AssertionError("host_allocator must not be called when FLARE_DS41_HISTOGRAM_HOST is off")

    state = sampling.DeviceRequestState.allocate(
        "cpu",
        vocab_size=128,
        capacity=2,
        host_allocator=fail_host_allocate,
    )
    assert calls == []
    assert state.histogram.dtype is torch.int32
    assert state.histogram.shape == (2, 128)
