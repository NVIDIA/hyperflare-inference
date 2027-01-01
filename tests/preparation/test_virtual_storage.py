# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU unit tests for VirtualStorage device normalization, context scoping, and close teardown."""

from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import torch

from ignition.preparation import persistent as persistent_mod
from ignition.preparation import virtual_storage as virtual_storage_mod
from ignition.preparation.virtual_storage import VirtualStorage


class _FakeCudaEnv:
    """Deterministic fake CUDA driver and torch.cuda device-context harness."""

    def __init__(self, *, initial_device=0, granularity=4096):
        self.active_device = initial_device
        self.granularity = granularity
        self.next_address = 0x10_0000
        self.next_handle = 1
        self.calls = []
        self.fail_on = {}

    @contextmanager
    def device_context(self, device):
        previous = self.active_device
        self.active_device = device
        try:
            yield
        finally:
            self.active_device = previous

    def current_device(self):
        return self.active_device

    def current_stream(self, device):
        assert device == self.active_device
        return SimpleNamespace(cuda_stream=0xCAFE + device)

    def call(self, name, *args):
        record = (name, self.active_device, self._decode_args(name, args))
        self.calls.append(record)
        hook = self.fail_on.get(name)
        if hook is not None:
            error = hook(record[2])
            if error is not None:
                raise error

        if name == "cuMemGetAllocationGranularity":
            out_gran, _props, _option = args
            out_gran._obj.value = self.granularity
        elif name == "cuMemAddressReserve":
            out_addr, extent, _align, _hint, _flags = args
            out_addr._obj.value = self.next_address
            self.next_address += max(extent.value, self.granularity)
        elif name == "cuMemCreate":
            out_handle, _size, _props, _flags = args
            out_handle._obj.value = self.next_handle
            self.next_handle += 1

    @staticmethod
    def _decode_args(name, args):
        if name == "cuMemGetAllocationGranularity":
            props = args[1]._obj
            return (props.location.kind, props.location.device)
        if name == "cuMemAddressReserve":
            return (args[1].value, args[2].value)
        if name in ("cuMemUnmap", "cuMemAddressFree"):
            return (args[0].value, args[1].value)
        if name == "cuMemCreate":
            return (args[1].value, args[2]._obj.location.device)
        if name == "cuMemMap":
            return (args[0].value, args[1].value)
        if name == "cuMemsetD8Async":
            return (args[0].value, args[2].value, args[3].value)
        return ()


def _install_fake_cuda(monkeypatch, env, *, tensor_hook=None):
    monkeypatch.setattr(virtual_storage_mod, "_Cuda", lambda: env)
    monkeypatch.setattr(torch.cuda, "device", env.device_context)
    monkeypatch.setattr(torch.cuda, "current_device", env.current_device)
    monkeypatch.setattr(torch.cuda, "current_stream", env.current_stream)

    def fake_tensor_from_pointer(address, *, shape, dtype, device, nbytes):
        if tensor_hook is not None:
            tensor_hook(address, shape, dtype, device, nbytes)
        return SimpleNamespace(
            address=address,
            shape=shape,
            dtype=dtype,
            device=device,
            nbytes=nbytes,
        )

    monkeypatch.setattr(persistent_mod, "tensor_from_pointer", fake_tensor_from_pointer)


def test_init_resolves_default_cuda_device_and_rejects_non_cuda(monkeypatch):
    env = _FakeCudaEnv(initial_device=2, granularity=8192)
    _install_fake_cuda(monkeypatch, env)

    storage = VirtualStorage("cuda")
    assert storage.device == 2
    assert storage.granularity == 8192
    assert env.calls == [("cuMemGetAllocationGranularity", 2, (1, 2))]

    storage_obj = VirtualStorage(torch.device("cuda"))
    assert storage_obj.device == 2

    storage_explicit = VirtualStorage("cuda:3")
    assert storage_explicit.device == 3
    assert env.calls[-1] == ("cuMemGetAllocationGranularity", 3, (1, 3))
    assert env.active_device == 2

    storage_int = VirtualStorage(1)
    assert storage_int.device == 1
    assert env.calls[-1] == ("cuMemGetAllocationGranularity", 1, (1, 1))
    assert env.active_device == 2

    for invalid_device in ("cpu", torch.device("meta"), True, False):
        with pytest.raises(ValueError, match="CUDA device"):
            VirtualStorage(invalid_device)


def test_allocate_grow_and_close_scope_cuda_device_and_validate_grow_atomically(monkeypatch):
    env = _FakeCudaEnv(initial_device=0, granularity=4096)
    _install_fake_cuda(monkeypatch, env)

    storage = VirtualStorage("cuda:2")
    assert env.active_device == 0

    t0 = storage.device_allocate("kv", (16, 1024), torch.uint8, group="KV_PAGES", maximum=16, units=4)
    t1 = storage.device_allocate("idx", (8, 1024), torch.uint8, group="KV_PAGES", maximum=8, units=4)
    assert t0.device == torch.device("cuda", 2)
    assert t1.device == torch.device("cuda", 2)
    assert env.active_device == 0

    # Invalid grow exceeding one region's maximum must not partially grow earlier regions.
    nbytes_before = [r.nbytes for r in storage.dynamic_regions]
    mappings_before = [list(r.mappings) for r in storage.dynamic_regions]
    with pytest.raises(ValueError, match="exceeds its virtual extent"):
        storage.grow("KV_PAGES", 12)
    assert [r.nbytes for r in storage.dynamic_regions] == nbytes_before
    assert [list(r.mappings) for r in storage.dynamic_regions] == mappings_before

    storage.grow("KV_PAGES", 8)
    assert env.active_device == 0
    assert storage.nbytes == 8192 + 8192

    # Shrink check with mixed initial units: growing group MIXED to 8 units would grow r_small (4 -> 8,
    # 4096 -> 8192 B) and shrink r_large (12 -> 8, 12288 -> 8192 B); pre-validation must reject with zero
    # mutation on r_small.
    storage.device_allocate("small", (16, 1024), torch.uint8, group="MIXED", maximum=16, units=4)
    storage.device_allocate("large", (16, 1024), torch.uint8, group="MIXED", maximum=16, units=12)
    r_small, r_large = storage.dynamic_regions[2], storage.dynamic_regions[3]
    small_nbytes_before, small_mappings_before = r_small.nbytes, list(r_small.mappings)
    with pytest.raises(ValueError, match="cannot shrink"):
        storage.grow("MIXED", 8)
    assert r_small.nbytes == small_nbytes_before
    assert r_small.mappings == small_mappings_before
    assert r_large.nbytes == 12288

    # Closed-region check must also reject before mutating earlier open regions.
    r_large.closed = True
    try:
        with pytest.raises(RuntimeError, match="device mapping is closed"):
            storage.grow("MIXED", 16)
        assert r_small.nbytes == small_nbytes_before
        assert r_small.mappings == small_mappings_before
    finally:
        r_large.closed = False

    storage.close()
    assert storage.closed is True
    assert storage.dynamic_regions == []
    assert env.active_device == 0

    # Every CUDA driver call ran while bound to device 2, not ambient device 0.
    assert env.calls
    assert all(active_dev == 2 for _, active_dev, _ in env.calls)


def test_device_allocate_rollback_on_region_and_tensor_errors(monkeypatch):
    env = _FakeCudaEnv(initial_device=0, granularity=4096)
    _install_fake_cuda(monkeypatch, env)
    storage = VirtualStorage("cuda:1")
    env.calls.clear()

    # Failure during DeviceRegion creation frees the reserved virtual address.
    env.fail_on["cuMemCreate"] = lambda _args: RuntimeError("oom")
    with pytest.raises(RuntimeError, match="oom"):
        storage.device_allocate("a", (8, 1024), torch.uint8, group="KV_PAGES", maximum=8, units=4)
    assert storage.dynamic_regions == []
    assert env.active_device == 0
    assert [name for name, _, _ in env.calls] == [
        "cuMemAddressReserve",
        "cuMemCreate",
        "cuMemAddressFree",
    ]
    assert all(dev == 1 for _, dev, _ in env.calls)

    # Failure in tensor_from_pointer after DeviceRegion creation drains, unmaps, and frees address.
    env.fail_on.clear()
    env.calls.clear()
    _install_fake_cuda(
        monkeypatch,
        env,
        tensor_hook=lambda *_: (_ for _ in ()).throw(RuntimeError("wrap failed")),
    )
    with pytest.raises(RuntimeError, match="wrap failed"):
        storage.device_allocate("b", (8, 1024), torch.uint8, group="KV_PAGES", maximum=8, units=4)
    assert storage.dynamic_regions == []
    assert env.active_device == 0
    names = [name for name, _, _ in env.calls]
    assert names[-3:] == ["cuCtxSynchronize", "cuMemUnmap", "cuMemAddressFree"]
    assert all(dev == 1 for _, dev, _ in env.calls)

    # If rollback cuCtxSynchronize fails, fail closed: do not unmap or free address space.
    env.calls.clear()
    env.fail_on["cuCtxSynchronize"] = lambda _args: RuntimeError("sync failed")
    with pytest.raises(RuntimeError, match="wrap failed") as exc_info:
        storage.device_allocate("c", (8, 1024), torch.uint8, group="KV_PAGES", maximum=8, units=4)
    assert storage.dynamic_regions == []
    assert any("sync failed" in note for note in getattr(exc_info.value, "__notes__", ()))
    names = [name for name, _, _ in env.calls]
    assert "cuMemUnmap" not in names
    assert "cuMemAddressFree" not in names


def test_close_fails_closed_on_sync_error_and_allows_retry(monkeypatch):
    env = _FakeCudaEnv(initial_device=0, granularity=4096)
    _install_fake_cuda(monkeypatch, env)

    storage = VirtualStorage("cuda:1")
    storage.device_allocate("r0", (8, 1024), torch.uint8, group="KV_PAGES", maximum=8, units=4)
    storage.device_allocate("r1", (8, 1024), torch.uint8, group="OTHER", maximum=8, units=4)
    initial_nbytes = storage.nbytes
    env.calls.clear()

    env.fail_on["cuCtxSynchronize"] = lambda _args: RuntimeError("sticky cuda error")
    with pytest.raises(RuntimeError, match="sticky cuda error"):
        storage.close()

    assert storage.closed is False
    assert len(storage.dynamic_regions) == 2
    assert storage.nbytes == initial_nbytes
    assert env.active_device == 0
    assert [name for name, _, _ in env.calls] == ["cuCtxSynchronize"]

    # Retry succeeds once synchronization recovers.
    env.fail_on.clear()
    env.calls.clear()
    storage.close()
    assert storage.closed is True
    assert storage.dynamic_regions == []
    assert storage.nbytes == 0
    assert env.active_device == 0
    assert [name for name, _, _ in env.calls].count("cuMemUnmap") == 2
    assert [name for name, _, _ in env.calls].count("cuMemAddressFree") == 2

    # Subsequent close is an idempotent no-op.
    env.calls.clear()
    storage.close()
    assert env.calls == []


def test_close_releases_remaining_regions_on_partial_errors_and_retries_without_double_release(monkeypatch):
    env = _FakeCudaEnv(initial_device=0, granularity=4096)
    _install_fake_cuda(monkeypatch, env)

    storage = VirtualStorage("cuda:2")
    storage.device_allocate("r0", (8, 1024), torch.uint8, group="A", maximum=8, units=4)
    storage.device_allocate("r1", (16, 1024), torch.uint8, group="B", maximum=16, units=4)
    storage.grow("B", 12)  # Adds a second mapping to r1.

    r0, r1 = storage.dynamic_regions
    assert len(r0.mappings) == 1
    assert len(r1.mappings) == 2
    r1_m0, r1_m1 = r1.mappings
    r0_m0 = r0.mappings[0]

    # Fail unmapping r1's second mapping AND freeing r0's virtual address.
    env.calls.clear()
    env.fail_on["cuMemUnmap"] = (
        lambda args: RuntimeError("unmap r1.m1 failed") if args == r1_m1 else None
    )
    env.fail_on["cuMemAddressFree"] = (
        lambda args: RuntimeError("free r0 failed") if args == (r0.address, r0.extent) else None
    )

    with pytest.raises(RuntimeError, match="unmap r1.m1 failed") as exc_info:
        storage.close()

    # Secondary failure from r0 is attached via add_note rather than lost.
    assert any("free r0 failed" in note for note in getattr(exc_info.value, "__notes__", ()))
    assert storage.closed is False
    assert env.active_device == 0

    # r1.m0 and r0.m0 were unmapped; r1.address was NOT freed while r1.m1 remained mapped.
    unmapped = [args for name, _, args in env.calls if name == "cuMemUnmap"]
    freed = [args for name, _, args in env.calls if name == "cuMemAddressFree"]
    assert unmapped == [r1_m1, r1_m0, r0_m0]
    assert freed == [(r0.address, r0.extent)]

    assert storage.dynamic_regions == [r0, r1]
    assert r0.mappings == [] and r0.nbytes == 0 and r0.closed is True
    assert r1.mappings == [r1_m1] and r1.nbytes == r1_m1[1] and r1.closed is False
    assert storage.nbytes == r1_m1[1]

    # Allocation and grow fail closed while storage is partially torn down.
    with pytest.raises(RuntimeError, match="virtual storage is closed"):
        storage.device_allocate("r2", (8, 1024), torch.uint8, group="C", maximum=8, units=4)
    with pytest.raises(RuntimeError, match="virtual storage is closed"):
        storage.grow("B", 16)

    # Retry closes only the remaining mapping and unfreed addresses (zero double-unmap/double-free).
    env.fail_on.clear()
    env.calls.clear()
    storage.close()
    assert storage.closed is True
    assert storage.dynamic_regions == []
    assert storage.nbytes == 0
    assert [args for name, _, args in env.calls if name == "cuMemUnmap"] == [r1_m1]
    assert [args for name, _, args in env.calls if name == "cuMemAddressFree"] == [
        (r1.address, r1.extent),
        (r0.address, r0.extent),
    ]
    assert all(dev == 2 for _, dev, _ in env.calls)


def test_close_empty_storage_marks_closed_and_blocks_later_use(monkeypatch):
    env = _FakeCudaEnv(initial_device=0, granularity=4096)
    _install_fake_cuda(monkeypatch, env)

    storage = VirtualStorage("cuda:0")
    env.calls.clear()
    storage.close()
    assert storage.closed is True
    assert env.calls == []

    with pytest.raises(RuntimeError, match="virtual storage is closed"):
        storage.device_allocate("x", (8, 1024), torch.uint8, group="KV_PAGES", maximum=8, units=4)
    with pytest.raises(RuntimeError, match="virtual storage is closed"):
        storage.grow("KV_PAGES", 8)


def test_close_preserves_unreleased_regions_on_keyboard_interrupt_and_retries(monkeypatch):
    env = _FakeCudaEnv(initial_device=0, granularity=4096)
    _install_fake_cuda(monkeypatch, env)

    storage = VirtualStorage("cuda:1")
    storage.device_allocate("r0", (8, 1024), torch.uint8, group="A", maximum=8, units=4)
    storage.device_allocate("r1", (16, 1024), torch.uint8, group="B", maximum=16, units=4)
    storage.grow("B", 12)
    r0, r1 = storage.dynamic_regions
    r1_m0, r1_m1 = r1.mappings

    env.calls.clear()
    env.fail_on["cuMemUnmap"] = lambda args: KeyboardInterrupt() if args == r1_m1 else None
    with pytest.raises(KeyboardInterrupt):
        storage.close()

    assert storage.closed is False
    assert storage.dynamic_regions == [r0, r1]
    assert r1.mappings == [r1_m0, r1_m1]

    env.fail_on.clear()
    env.calls.clear()
    storage.close()
    assert storage.closed is True
    assert storage.dynamic_regions == []
    assert [args for name, _, args in env.calls if name == "cuMemUnmap"] == [r1_m1, r1_m0, (r0.address, 4096)]
    assert [args for name, _, args in env.calls if name == "cuMemAddressFree"] == [
        (r1.address, r1.extent),
        (r0.address, r0.extent),
    ]
