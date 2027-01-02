# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU unit tests for PackedWeights CUDA device scoping during pool creation."""

from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import torch

from ignition.preparation.core_storage import CoreStorage
from ignition.preparation.packed_weights import PackedWeights


def _install_device_switcher(monkeypatch, initial_device):
    active = [initial_device]

    @contextmanager
    def fake_device(device):
        previous = active[0]
        active[0] = device
        try:
            yield
        finally:
            active[0] = previous

    monkeypatch.setattr(torch.cuda, "device", fake_device)
    return active


@pytest.mark.parametrize("ambient,target", [(0, 1), (1, 0)])
def test_packed_weights_init_binds_storage_device_for_mempool(monkeypatch, ambient, target):
    active = _install_device_switcher(monkeypatch, ambient)
    created = []
    alloc_token = object()

    class FakeMemPool:
        def __init__(self, allocator):
            self.allocator = allocator
            self.id = (target, 300 + len(created))
            created.append((allocator, active[0]))

    monkeypatch.setattr(torch.cuda, "MemPool", FakeMemPool)

    storage = CoreStorage.__new__(CoreStorage)
    storage.device = target
    storage.granularity = 2 << 20
    storage._allocator = SimpleNamespace(allocator=lambda: alloc_token)
    storage._preparation_pools = set()
    storage._weight_arenas = []

    packed = storage.packed_weights()
    assert isinstance(packed, PackedWeights)
    assert packed.device == torch.device("cuda", target)
    assert created == [(alloc_token, target)]
    assert packed.pool.id in storage._preparation_pools
    assert active[0] == ambient

    # Ambient device is restored even if MemPool creation raises.
    monkeypatch.setattr(
        torch.cuda,
        "MemPool",
        lambda _alloc: (_ for _ in ()).throw(RuntimeError("mempool failed")),
    )
    with pytest.raises(RuntimeError, match="mempool failed"):
        PackedWeights(storage)
    assert active[0] == ambient
