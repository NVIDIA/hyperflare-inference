# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""RoCE preparation passes per-HCA GID indices and fails loudly when legacy b12x cannot."""

import sys
from types import ModuleType, SimpleNamespace

import pytest

from ignition.preparation.collectives import create_roce_runtime


def _install_stubs(monkeypatch, *, devices, all_reduce_cls):
    heliopause = ModuleType("flare_heliopause")
    heliopause.roce_devices = lambda: list(devices)
    heliopause.roce_gid_index = lambda: devices[0][1]
    roce_mod = ModuleType("b12x.comm.roce")
    roce_mod.AllReduce = all_reduce_cls
    comm_mod = ModuleType("b12x.comm")
    comm_mod.roce = roce_mod
    b12x_mod = ModuleType("b12x")
    b12x_mod.comm = comm_mod
    monkeypatch.setitem(sys.modules, "flare_heliopause", heliopause)
    monkeypatch.setitem(sys.modules, "b12x", b12x_mod)
    monkeypatch.setitem(sys.modules, "b12x.comm", comm_mod)
    monkeypatch.setitem(sys.modules, "b12x.comm.roce", roce_mod)


def test_roce_runtime_passes_per_hca_gids_when_supported(monkeypatch):
    seen = {}

    class ModernAllReduce:
        def __init__(self, *, exchange_group, device, max_size, max_gather_bytes, pipe_bytes,
                     region_allocator, hca_names=None, gid_indices=None, ring=False, **extra):
            seen["hca_names"] = hca_names
            seen["gid_indices"] = gid_indices

    _install_stubs(
        monkeypatch,
        devices=[("roceP2p1s0f0", 3), ("rocep1s0f0", 5)],
        all_reduce_cls=ModernAllReduce,
    )
    runtime = create_roce_runtime(
        group=SimpleNamespace(), device="cuda:0",
        max_tokens=16, pipe_tokens=16, hidden_size=128, gather_bytes=128,
    )
    assert isinstance(runtime, ModernAllReduce)
    assert seen == {"hca_names": ["roceP2p1s0f0", "rocep1s0f0"], "gid_indices": [3, 5]}


def test_roce_runtime_legacy_b12x_allows_uniform_gids(monkeypatch):
    seen = {}

    class LegacyAllReduce:
        def __init__(self, *, exchange_group, device, max_size, max_gather_bytes, pipe_bytes,
                     region_allocator, gid_index=3, ring=False, **extra):
            seen["gid_index"] = gid_index

    _install_stubs(
        monkeypatch,
        devices=[("roceP2p1s0f0", 5), ("rocep1s0f0", 5)],
        all_reduce_cls=LegacyAllReduce,
    )
    runtime = create_roce_runtime(
        group=SimpleNamespace(), device="cuda:0",
        max_tokens=16, pipe_tokens=16, hidden_size=128, gather_bytes=128,
    )
    assert isinstance(runtime, LegacyAllReduce)
    assert seen == {"gid_index": 5}


def test_roce_runtime_legacy_b12x_rejects_mixed_per_hca_gids(monkeypatch):
    class LegacyAllReduce:
        def __init__(self, *, exchange_group, device, max_size, max_gather_bytes, pipe_bytes,
                     region_allocator, gid_index=3, ring=False, **extra):
            raise AssertionError("AllReduce should not be constructed for mixed GIDs on legacy b12x")

    _install_stubs(
        monkeypatch,
        devices=[("roceP2p1s0f0", 3), ("rocep1s0f0", 5)],
        all_reduce_cls=LegacyAllReduce,
    )
    with pytest.raises(RuntimeError, match="distinct RoCEv2 IPv4 GID indices"):
        create_roce_runtime(
            group=SimpleNamespace(), device="cuda:0",
            max_tokens=16, pipe_tokens=16, hidden_size=128, gather_bytes=128,
        )
