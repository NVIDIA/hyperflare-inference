# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for PeerSlab and PeerSlabSlice suballocation and memory inventory accounting."""

import pickle
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist

from ignition.preparation.memory_inventory import Claim, attribute
from ignition.preparation.peer_storage import (
    DEFAULT_PEER_SLAB_BYTES,
    PeerSlab,
    PeerSlabSlice,
    PeerStorage,
)


def _fake_peer_storage(*, rank=0, world=3, base_address=0x10_0000_0000, granule=2 << 20):
    """Build a CPU-only PeerStorage test double backed by deterministic virtual addresses."""
    owner = object.__new__(PeerStorage)
    next_addr = [base_address + rank * 0x1000_0000]
    mappings = {}
    alloc_calls = []
    free_calls = []
    export_calls = []
    open_calls = []
    close_calls = []

    def fake_alloc(size, device, stream):
        nbytes = int(size.value)
        backed = ((nbytes + granule - 1) // granule) * granule
        ptr = next_addr[0]
        next_addr[0] += backed
        mappings[ptr] = SimpleNamespace(nbytes=backed)
        alloc_calls.append((ptr, nbytes, backed))
        return ptr

    def fake_free(ptr, size, device, stream):
        addr = int(ptr.value)
        free_calls.append(addr)
        mappings.pop(addr, None)

    owner.storage = SimpleNamespace(
        rank=rank,
        world=world,
        device=rank,
        error=None,
        cuda=SimpleNamespace(call=lambda *args: None),
        library=SimpleNamespace(flare_core_allocate=fake_alloc, flare_core_free=fake_free),
        mappings=mappings,
    )
    owner._export_ranks = tuple(range(world))
    owner.owned = {}
    owner.imported = {}
    owner.imported_mappings = {}
    owner.dynamic = {}
    owner.lib = None
    owner.funcs = None

    def fake_get_handle(pointer, *, ranks=None):
        ptr = int(pointer)
        export_calls.append(ptr)
        return pickle.dumps(("fake-vmm", rank, ptr, owner.owned[ptr]))

    def fake_open_handle(data):
        tag, src_rank, ptr, extent = pickle.loads(data)
        assert tag == "fake-vmm"
        open_calls.append((src_rank, ptr, extent))
        owner.imported[ptr] = extent
        owner.imported_mappings[ptr] = [(ptr, extent)]
        return ptr

    def fake_close_handle(pointer):
        ptr = int(pointer)
        close_calls.append(ptr)
        owner.imported_mappings.pop(ptr, None)
        owner.imported.pop(ptr, None)

    owner.cudaIpcGetMemHandleBytes = fake_get_handle
    owner.cudaIpcOpenMemHandleBytes = fake_open_handle
    owner.cudaIpcCloseMemHandle = fake_close_handle
    owner._trace = SimpleNamespace(
        alloc_calls=alloc_calls,
        free_calls=free_calls,
        export_calls=export_calls,
        open_calls=open_calls,
        close_calls=close_calls,
    )
    return owner


def test_peer_slab_suballocates_from_one_vmm_buffer_without_double_counting():
    ps = _fake_peer_storage(rank=0, world=1)
    slab = PeerSlab(ps, capacity_bytes=DEFAULT_PEER_SLAB_BYTES)

    assert len(ps._trace.alloc_calls) == 1
    assert ps.owned == {slab.device_ptr: DEFAULT_PEER_SLAB_BYTES}
    assert slab.owned is ps.owned
    assert slab.peers == (slab.device_ptr,)
    assert slab.used_bytes == 0
    assert slab.remaining_bytes == DEFAULT_PEER_SLAB_BYTES

    s0 = slab.suballocate(100)
    s1 = slab.suballocate(300)
    s2 = slab.suballocate(64, alignment=4096)

    assert isinstance(s0, PeerSlabSlice)
    assert s0.byte_offset == 0 and s0.nbytes == 100
    assert s0.device_ptr == slab.device_ptr
    assert s0.peers == (slab.device_ptr,)

    assert s1.byte_offset == 256 and s1.nbytes == 300
    assert s1.device_ptr == slab.device_ptr + 256
    assert s1.peers == (slab.device_ptr + 256,)

    assert s2.byte_offset == 4096 and s2.nbytes == 64
    assert s2.device_ptr == slab.device_ptr + 4096
    assert slab.used_bytes == 4096 + 64
    assert slab.remaining_bytes == DEFAULT_PEER_SLAB_BYTES - (4096 + 64)

    # Parent PeerStorage.owned still has exactly ONE 2 MiB entry -> no double counting!
    assert len(ps._trace.alloc_calls) == 1
    assert ps.owned == {slab.device_ptr: DEFAULT_PEER_SLAB_BYTES}
    assert s0.owned is ps.owned and s1.owned is ps.owned and s2.owned is ps.owned

    # Verify memory_inventory attribution counts the backing slab exactly once.
    backing = [(slab.device_ptr, slab.device_ptr + DEFAULT_PEER_SLAB_BYTES)]
    claims = [
        Claim(addr, addr + size, "TP communication", "PeerStorage.owned", "peer_storage.py", 110)
        for addr, size in ps.owned.items()
    ]
    rows = attribute(backing, claims)
    assert sum(row["nbytes"] for row in rows) == DEFAULT_PEER_SLAB_BYTES
    assert len(rows) == 1 and rows[0]["nbytes"] == DEFAULT_PEER_SLAB_BYTES

    slab.close()
    assert slab.closed
    assert ps.owned == {}
    assert ps._trace.free_calls == [slab.device_ptr]
    # Idempotent close.
    slab.close()
    assert ps._trace.free_calls == [slab.device_ptr]


def test_peer_slab_tp3_ipc_drop_in_shares_one_descriptor_across_collectives(monkeypatch):
    world = 3
    storages = [_fake_peer_storage(rank=r, world=world) for r in range(world)]
    group = object()

    # Construct slabs across 3 simulated ranks sharing one initial all_gather_object.
    slabs = []
    initial_payloads = []
    for r in range(world):
        ps = storages[r]
        # Pre-compute handles by running the 3 ranks in two phases through a simulated all_gather.
        ptr = ps.cudaMalloc(DEFAULT_PEER_SLAB_BYTES)
        initial_payloads.append((77, DEFAULT_PEER_SLAB_BYTES, ps.cudaIpcGetMemHandleBytes(ptr)))
        ps.cudaFree(ptr)
    # Reset traces and fake addresses so PeerSlab allocates cleanly from scratch.
    storages = [_fake_peer_storage(rank=r, world=world) for r in range(world)]
    expected_bases = [0x10_0000_0000 + r * 0x1000_0000 for r in range(world)]
    expected_handles = [
        (1, DEFAULT_PEER_SLAB_BYTES, pickle.dumps(("fake-vmm", r, expected_bases[r], DEFAULT_PEER_SLAB_BYTES)))
        for r in range(world)
    ]

    for r in range(world):
        monkeypatch.setattr(dist, "get_rank", lambda group=None, _r=r: _r)
        monkeypatch.setattr(dist, "get_world_size", lambda group=None: world)
        monkeypatch.setattr(
            dist,
            "all_gather_object",
            lambda out, obj, group=None: out.__setitem__(slice(None), list(expected_handles)),
        )
        slabs.append(PeerSlab(storages[r], group=group, capacity_bytes=DEFAULT_PEER_SLAB_BYTES, slab_id=1))

    for r, slab in enumerate(slabs):
        assert slab.device_ptr == expected_bases[r]
        assert slab.peers == tuple(expected_bases)
        assert len(storages[r]._trace.alloc_calls) == 1
        assert len(storages[r]._trace.export_calls) == 1
        assert len(storages[r]._trace.open_calls) == world - 1

    # Simulate 4 tiny b12x collectives using `ipc=slab` directly: zero extra VMM allocations or IPC exports!
    for collective_idx, nbytes in enumerate((4096, 8192, 16384, 512)):
        ptrs = [slab.cudaMalloc(nbytes) for slab in slabs]
        handles = [slab.cudaIpcGetMemHandleBytes(ptrs[r]) for r, slab in enumerate(slabs)]
        for r, slab in enumerate(slabs):
            opened = [
                ptrs[r] if peer == r else slab.cudaIpcOpenMemHandleBytes(handles[peer])
                for peer in range(world)
            ]
            byte_offset = ptrs[r] - expected_bases[r]
            assert opened == [expected_bases[peer] + byte_offset for peer in range(world)]
            for peer in range(world):
                if peer != r:
                    slab.cudaIpcCloseMemHandle(opened[peer])
            slab.cudaFree(ptrs[r])

    for r, ps in enumerate(storages):
        assert len(ps._trace.alloc_calls) == 1
        assert len(ps._trace.export_calls) == 1
        assert len(ps._trace.open_calls) == world - 1
        assert len(ps._trace.close_calls) == 0
        assert ps.owned == {expected_bases[r]: DEFAULT_PEER_SLAB_BYTES}

    # Closing the slabs releases all remote mappings and frees the single VMM buffer once per rank.
    for r, slab in enumerate(slabs):
        slab.close()
        assert storages[r].owned == {}
        assert storages[r].imported == {}
        assert len(storages[r]._trace.close_calls) == world - 1
        assert storages[r]._trace.free_calls == [expected_bases[r]]


def test_peer_slab_fallback_and_exhaustion_and_slice_tensor_validation(monkeypatch):
    ps = _fake_peer_storage(rank=0, world=1)
    with PeerSlab(ps, capacity_bytes=1024, alignment=256, fallback=True) as slab:
        s0 = slab.suballocate(512)
        assert slab.remaining_bytes == 512

        # Direct suballocate raises MemoryError when exceeding remaining slab space.
        with pytest.raises(MemoryError):
            slab.suballocate(600)

        # cudaMalloc falls back to parent PeerStorage when fallback=True.
        big_ptr = slab.cudaMalloc(4096)
        assert big_ptr in ps.owned
        assert len(ps._trace.alloc_calls) == 2
        slab.cudaFree(big_ptr)
        assert big_ptr not in ps.owned

        # Slice .tensor() validates bounds and builds a zero-copy byte view for any dtype (incl. bf16).
        captured = {}

        def fake_as_tensor(obj, *, device=None):
            iface = obj.__cuda_array_interface__
            captured["iface"] = iface
            captured["device"] = device
            return torch.empty(iface["shape"], dtype=torch.uint8)

        monkeypatch.setattr(torch, "as_tensor", fake_as_tensor)
        view = s0.tensor((8, 16), torch.bfloat16)
        assert view.shape == (8, 16)
        assert view.dtype == torch.bfloat16
        assert captured["iface"]["data"] == (s0.device_ptr, False)
        assert captured["iface"]["shape"] == (256,)
        assert captured["iface"]["typestr"] == "|u1"
        assert captured["device"] == torch.device("cuda", 0)

        with pytest.raises(ValueError, match="exceeds slice size"):
            s0.tensor((512,), torch.float16)

    # Strict mode (fallback=False) raises MemoryError on cudaMalloc overflow.
    ps2 = _fake_peer_storage(rank=0, world=1)
    with PeerSlab(ps2, capacity_bytes=512, fallback=False) as strict_slab:
        with pytest.raises(MemoryError):
            strict_slab.cudaMalloc(1024)


def test_peer_slab_rejects_invalid_arguments_and_mismatched_handles():
    ps = _fake_peer_storage(rank=0, world=1)
    with pytest.raises(ValueError, match="capacity_bytes"):
        PeerSlab(ps, capacity_bytes=0)
    with pytest.raises(ValueError, match="power of two"):
        PeerSlab(ps, capacity_bytes=1024, alignment=300)

    with PeerSlab(ps, capacity_bytes=1024, slab_id=10) as slab_a:
        with PeerSlab(ps, capacity_bytes=1024, slab_id=20) as slab_b:
            ptr_a = slab_a.cudaMalloc(256)
            handle_a = slab_a.cudaIpcGetMemHandleBytes(ptr_a)
            with pytest.raises(ValueError, match="slab 10 != 20"):
                slab_b.cudaIpcOpenMemHandleBytes(handle_a)
            with pytest.raises(ValueError, match="power of two"):
                slab_a.suballocate(64, alignment=12)
            with pytest.raises(ValueError, match="nbytes"):
                slab_a.suballocate(0)

    with pytest.raises(RuntimeError, match="closed"):
        slab_a.suballocate(64)


def test_peer_slab_and_slice_are_unavailable_to_forward_pickler():
    from ignition.preparation.forward_metadata import _Unavailable, dumps, loads

    ps = _fake_peer_storage(rank=0, world=1)
    with PeerSlab(ps, capacity_bytes=1024) as slab:
        sl = slab.suballocate(256)
        restored = loads(dumps((slab, sl)))
        assert isinstance(restored[0], _Unavailable)
        assert isinstance(restored[1], _Unavailable)
