# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Core storage keeps only requested allocator bytes and, on unified memory, library
allocations above the addresses a serving context occupies."""

import ctypes
import os
import struct

import pytest
import torch

from ignition.preparation.core_storage import CoreStorage


@pytest.mark.parametrize("local_ranks", [0, 4, True])
def test_local_export_rank_count_must_fit_the_global_group(local_ranks):
    with pytest.raises(ValueError, match="local preparation ranks"):
        CoreStorage(world=3, local_ranks=local_ranks)


@pytest.mark.parametrize("window", [
    (CoreStorage.EXTERNAL_FLOOR - (1 << 30), 1 << 36),
    (CoreStorage.EXTERNAL_FLOOR, 0),
])
def test_explicit_device_window_starts_at_the_floor_and_is_nonempty(window):
    with pytest.raises(ValueError, match="device window"):
        CoreStorage(device_window=window)


def test_cuda_access_descriptor_array_matches_driver_abi():
    from ignition.preparation.core_storage import _Access, _Location

    access = (_Access * 2)(_Access(_Location(3, 0), 3), _Access(_Location(1, 7), 3))
    assert bytes(access) == struct.pack("<6i", 3, 0, 3, 1, 7, 3)
    assert ctypes.sizeof(_Access) == 12


def test_unused_bytes_include_live_block_padding_and_retired_pools(monkeypatch):
    base = 0x200000000000
    storage = CoreStorage.__new__(CoreStorage)
    storage.device = 0
    storage._preparation_pools = {(0, 1), (0, 2)}
    storage._weight_arenas = []

    def block(offset, size, requested, state="active_allocated"):
        return dict(address=base + offset, size=size, requested_size=requested, state=state)

    def segment(device, pool, blocks):
        return dict(device=device, segment_pool_id=pool, blocks=blocks)

    def snapshot(*, include_traces):
        assert include_traces is False
        return [
            segment(0, (0, 1), [block(0, 64, 32), block(64, 32, 0, "inactive"), block(96, 32, 32)]),
            segment(0, (0, 2), [block(128, 64, 24, "active_awaiting_free")]),
            segment(0, (0, 3), [block(192, 64, 0, "inactive")]),
            segment(1, (0, 1), [block(256, 64, 0, "inactive")]),
        ]
    monkeypatch.setattr(torch.cuda, "memory_snapshot", snapshot)
    unused = storage.unused_ranges()
    assert unused == [(base + 32, base + 64), (base + 64, base + 96), (base + 152, base + 192)]

@pytest.mark.skipif(os.name == "nt", reason="Linux core address layout")
def test_linux_device_ranges_avoid_mimalloc_arena_hints():
    # mimalloc hints its aligned arena reservations into 2-6 TiB; PyTorch allocates CPU tensors there.
    hint_start, hint_end = 2 << 40, 6 << 40
    for rank in range(16):
        start = CoreStorage.DEVICE_BASE + rank * CoreStorage.RESERVATION_BYTES
        end = start + CoreStorage.RESERVATION_BYTES
        assert end <= hint_start or start >= hint_end


@pytest.mark.skipif(os.name != "nt", reason="Windows WDDM address layout")
def test_windows_host_range_stays_below_stalling_wddm_addresses():
    # RTX Spark's driver stalls on host-address hints at 16 TiB and 32 TiB.
    assert CoreStorage.DEVICE_BASE + CoreStorage.RESERVATION_BYTES <= CoreStorage.HOST_BASE
    assert CoreStorage.HOST_BASE + CoreStorage.HOST_RESERVATION_BYTES <= 16 << 40


@pytest.mark.parametrize("host_vmm,expected", [(True, "vmm"), (False, "register")])
def test_host_allocate_selects_region_by_host_vmm(monkeypatch, host_vmm, expected):
    from ignition.preparation import core_storage

    chosen = []
    closed = []

    class FakeRegion:
        def __init__(self, kind, cuda, address, extent, shape, dtype, device, *, lock=False, reserved=False, rounded=None):
            chosen.append((kind, address, extent, device, lock, reserved))
            self.extent = extent if rounded is None else rounded

        def close(self):
            closed.append(True)

    monkeypatch.setattr(core_storage, "HostVmmRegion", lambda *a, **k: FakeRegion("vmm", *a, **k))
    monkeypatch.setattr(core_storage, "HostRegion", lambda *a, **k: FakeRegion("register", *a, **k))
    storage = CoreStorage.__new__(CoreStorage)
    storage.cuda = None
    storage.device = 0
    storage.integrated = True
    storage._host_vmm = host_vmm
    storage._host_reserved = host_vmm
    storage._host_error = None
    storage.HOST_BASE = 0x0a_0000_0000
    storage.HOST_RESERVATION_BYTES = 8 << 30
    storage._host_cursor = storage.HOST_BASE
    storage.host_regions = []
    region = storage.host_allocate("mailbox", (64,), torch.int64)
    assert len(storage.host_regions) == 1
    assert chosen[0][0] == expected
    assert (chosen[0][1], chosen[0][3], chosen[0][4], chosen[0][5]) == (
        storage.HOST_BASE, 0, not host_vmm, host_vmm,
    )
    assert storage._host_cursor == storage.HOST_BASE + region.extent

    if host_vmm:
        # HostVmmRegion rounding up to host-NUMA granularity past HOST_RESERVATION_BYTES closes and fails.
        monkeypatch.setattr(
            core_storage, "HostVmmRegion",
            lambda *a, **k: FakeRegion("vmm", *a, rounded=2 << 20, **k),
        )
        overflow_cursor = storage.HOST_BASE + storage.HOST_RESERVATION_BYTES - (1 << 20)
        storage._host_cursor = overflow_cursor
        with pytest.raises(MemoryError, match="host-address range exhausted"):
            storage.host_allocate("overflow", (64,), torch.int64)
        assert closed == [True]
        assert len(storage.host_regions) == 1
        assert storage._host_cursor == overflow_cursor

        # Deferred host VMM probe error surfaces only on host_allocate().
        storage._host_error = "no reservable CUDA VMM address range (status 2)"
        with pytest.raises(RuntimeError, match="status 2"):
            storage.host_allocate("deferred_fail", (64,), torch.int64)


def test_host_vmm_region_requires_host_numa_vmm():
    from ignition.preparation.core_storage import HostVmmRegion

    class StubCuda:
        def call(self, name, out, attr, device):
            assert name == "cuDeviceGetAttribute" and attr.value == 141 and device.value == 0
            out._obj.value = 0

    with pytest.raises(RuntimeError, match="host-backed CUDA VMM"):
        HostVmmRegion(StubCuda(), 0x0a_0000_0000, 4096, (64,), torch.int64, 0)


@pytest.mark.parametrize("reserved", [False, True])
def test_host_vmm_region_respects_pre_reserved_flag(monkeypatch, reserved):
    import sys
    import types
    from ignition.preparation.core_storage import HostVmmRegion

    buf = ctypes.create_string_buffer(4096)
    address = ctypes.addressof(buf)
    calls = []

    class StubCuda:
        def call(self, name, *args):
            calls.append(name)
            if name == "cuDeviceGetAttribute":
                out, attr, _device = args
                out._obj.value = 1 if attr.value == 141 else 0
            elif name == "cuMemGetAllocationGranularity":
                args[0]._obj.value = 4096
            elif name == "cuMemAddressReserve":
                args[0]._obj.value = args[3].value
            elif name == "cuMemCreate":
                args[0]._obj.value = 7

    fake_seq = types.ModuleType("b12x.sequence")
    fake_seq.tensor_from_pointer = lambda ptr, **kw: (ptr, kw["device"].type)
    fake_b12x = types.ModuleType("b12x")
    fake_b12x.sequence = fake_seq
    monkeypatch.setitem(sys.modules, "b12x", fake_b12x)
    monkeypatch.setitem(sys.modules, "b12x.sequence", fake_seq)

    region = HostVmmRegion(StubCuda(), address, 4096, (64,), torch.int64, 0, reserved=reserved)
    region.close()
    assert ("cuMemAddressReserve" in calls) is (not reserved)
    assert ("cuMemAddressFree" in calls) is (not reserved)
    assert "cuMemMap" in calls and "cuMemUnmap" in calls


def test_ga10b_integrated_window_places_external_floor_above_curand_table(monkeypatch):
    from types import SimpleNamespace
    from ignition.preparation import core_storage

    recorded = {}

    class StopAfterWindow(RuntimeError):
        pass

    class FakeCuda:
        def __init__(self):
            recorded["called"] = True
            raise StopAfterWindow

    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda device: SimpleNamespace(is_integrated=True, major=8, minor=7, total_memory=8 << 30),
    )
    monkeypatch.setattr(core_storage, "_Cuda", FakeCuda)
    owner = CoreStorage.__new__(CoreStorage)
    with pytest.raises(StopAfterWindow):
        CoreStorage.__init__(owner, rank=0, world=1, device=0)
    assert recorded["called"]
    assert owner.integrated is True
    assert owner.EXTERNAL_FLOOR == 0x900000000
    assert owner.DEVICE_BASE == 0x0c00000000
    assert owner.RESERVATION_BYTES == 48 << 30


def test_device_request_state_vocab_ids_records_numeric_tensor():
    from ignition.components.sampling import DeviceRequestState
    from ignition.preparation.tensor_metadata import NumericStorage

    state = DeviceRequestState.allocate("cpu", vocab_size=16, capacity=1)
    with NumericStorage() as numeric:
        ids = state.vocab_ids
    assert numeric.ranges() == [(ids.data_ptr(), ids.data_ptr() + ids.nbytes)]
    assert ids.dtype == torch.int64
    assert torch.equal(ids, torch.arange(16, dtype=torch.int64))


def test_warmup_pool_reuses_one_core_allocator_pool(monkeypatch):
    from types import SimpleNamespace

    created = []

    class FakeMemPool:
        def __init__(self, allocator):
            self.allocator = allocator
            self.id = (0, 99 + len(created))
            created.append(self)

    sentinel_alloc = object()
    storage = CoreStorage.__new__(CoreStorage)
    storage._allocator = SimpleNamespace(allocator=lambda: sentinel_alloc)
    storage._preparation_pools = set()
    monkeypatch.setattr(torch.cuda, "MemPool", FakeMemPool)

    first = storage.warmup_pool()
    second = storage.warmup_pool()
    assert first is second
    assert len(created) == 1
    assert first.allocator is sentinel_alloc
    assert first.id in storage._preparation_pools


def test_transient_pin_check_snapshots_without_mempool_id_and_filters_pool(monkeypatch):
    from types import SimpleNamespace

    calls = []

    def snapshot(*args, **kwargs):
        calls.append((args, kwargs))
        assert args == ()
        assert kwargs == {"include_traces": False}
        return [
            {
                "device": 0,
                "segment_pool_id": (0, 610),
                "blocks": [{"address": 0x1000, "requested_size": 64, "state": "active_allocated"}],
            },
            {
                "device": 1,
                "segment_pool_id": (0, 611),
                "blocks": [{"address": 0x2000, "requested_size": 64, "state": "active_allocated"}],
            },
            {
                "device": 0,
                "segment_pool_id": (0, 611),
                "blocks": [{"address": 0x3000, "requested_size": 0, "state": "inactive"}],
            },
        ]

    storage = CoreStorage.__new__(CoreStorage)
    storage.device = 0
    monkeypatch.setattr(torch.cuda, "memory_snapshot", snapshot)

    storage._assert_no_pinned_transient_allocations(SimpleNamespace(id=(0, 611)))
    assert calls == [((), {"include_traces": False})]


def test_scratch_pool_release_backing_snapshots_without_mempool_id_and_filters_pool(monkeypatch):
    from types import SimpleNamespace
    from ignition.preparation.core_storage import ScratchPool

    calls = []
    unmapped = []

    def snapshot(*args, **kwargs):
        calls.append((args, kwargs))
        assert args == ()
        assert kwargs == {"include_traces": False}
        return [
            {"device": 0, "segment_pool_id": (0, 610), "address": 0x100000},
            {"device": 1, "segment_pool_id": (0, 611), "address": 0x200000},
            {"device": 0, "segment_pool_id": (0, 611), "address": 0x300000},
        ]

    class FakeCuda:
        def call(self, name, addr, size):
            assert name == "cuMemUnmap"
            unmapped.append((addr.value, size.value))

    scratch = ScratchPool.__new__(ScratchPool)
    scratch.pool_id = (0, 611)
    scratch.unbacked = []
    scratch.storage = SimpleNamespace(
        device=0,
        cuda=FakeCuda(),
        mappings={0x300000: SimpleNamespace(nbytes=0x200000)},
    )
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device: None)
    monkeypatch.setattr(torch.cuda, "memory_snapshot", snapshot)

    scratch.release_backing()
    assert calls == [((), {"include_traces": False})]
    assert unmapped == [(0x300000, 0x200000)]
    assert scratch.unbacked == [(0x300000, 0x200000)]
