# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU unit tests for cuBLAS library scratch detection and reachability exclusion."""

from types import SimpleNamespace

from ignition.preparation import library_scratch


def test_enabled_defaults_on_and_disables_on_zero(monkeypatch):
    monkeypatch.delenv("FLARE_EXPORT_LIBRARY_SCRATCH", raising=False)
    assert library_scratch.enabled()
    monkeypatch.setenv("FLARE_EXPORT_LIBRARY_SCRATCH", "1")
    assert library_scratch.enabled()
    monkeypatch.setenv("FLARE_EXPORT_LIBRARY_SCRATCH", "0")
    assert not library_scratch.enabled()


def test_new_library_allocations_filters_preexisting_small_host_and_torch_segments():
    before = {0x1000: (16 << 20, "device")}
    after = {
        0x1000: (16 << 20, "device"),  # pre-existing
        0x2000_0000: (4 << 20, "device"),  # below 8 MiB threshold
        0x3000_0000: (16 << 20, "mapped_host"),  # not device
        0x4000_0000: (8 << 20, "device"),  # overlaps PyTorch segment
        0x5000_0000: (8 << 20, "device"),  # cuBLAS pool -> keep
        0x6000_0000: (64 << 20, "device"),  # cuBLAS pool -> keep
    }
    torch_segments = [(0x3FF0_0000, 16 << 20)]
    found = library_scratch.new_library_allocations(before, after, torch_segments)
    assert found == [(0x5000_0000, 8 << 20), (0x6000_0000, 64 << 20)]


def test_live_inactive_returns_only_still_recorded_matching_ranges():
    scratch = [(0x5000_0000, 8 << 20), (0x6000_0000, 64 << 20), (0x7000_0000, 8 << 20)]
    recorded = {
        0x5000_0000: (8 << 20, "device"),
        0x6000_0000: (16 << 20, "device"),  # resized / replaced
    }
    assert library_scratch.live_inactive(scratch, recorded) == [(0x5000_0000, 0x5000_0000 + (8 << 20))]


def test_prime_records_allocations_and_swallows_errors(monkeypatch):
    images = SimpleNamespace(library_scratch=[])
    monkeypatch.setattr(library_scratch, "_prime", lambda img, dev: [(0x5000_0000, 8 << 20)])
    assert library_scratch.prime(images, 0) == [(0x5000_0000, 8 << 20)]
    assert images.library_scratch == [(0x5000_0000, 8 << 20)]

    def boom(img, dev):
        raise RuntimeError("simulated driver failure")

    monkeypatch.setattr(library_scratch, "_prime", boom)
    assert library_scratch.prime(images, 0) == []
    assert images.library_scratch == [(0x5000_0000, 8 << 20)]
