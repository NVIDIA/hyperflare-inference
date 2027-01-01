# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for ``MappedHostAllocation`` device-context scoping and cleanup."""

from __future__ import annotations

from contextlib import contextmanager
import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

from ignition.preparation import storage_views
from ignition.preparation.storage_views import MappedHostAllocation


class _FakeCudaRuntime:
    cudaError_t = SimpleNamespace(cudaSuccess=0, cudaErrorInvalidValue=1)
    cudaHostAllocMapped = 0x02
    cudaHostAllocWriteCombined = 0x04

    def __init__(
        self,
        active_device_ref: list[int],
        *,
        host_ptr: int = 0x1000,
        device_ptr: int = 0x2000,
        get_device_ptr_exc: BaseException | None = None,
        free_error: int | None = None,
    ) -> None:
        self._active = active_device_ref
        self._host_ptr = host_ptr
        self._device_ptr = device_ptr
        self._get_device_ptr_exc = get_device_ptr_exc
        self._free_error = self.cudaError_t.cudaSuccess if free_error is None else free_error
        self.alloc_calls: list[tuple[int, int, int]] = []
        self.get_ptr_calls: list[tuple[int, int]] = []
        self.free_calls: list[tuple[int, int]] = []

    def cudaHostAlloc(self, nbytes: int, flags: int) -> tuple[int, int]:
        self.alloc_calls.append((nbytes, flags, self._active[0]))
        return (self.cudaError_t.cudaSuccess, self._host_ptr)

    def cudaHostGetDevicePointer(self, pointer: int, flags: int) -> tuple[int, int]:
        self.get_ptr_calls.append((int(pointer), self._active[0]))
        if self._get_device_ptr_exc is not None:
            raise self._get_device_ptr_exc
        return (self.cudaError_t.cudaSuccess, self._device_ptr)

    def cudaFreeHost(self, pointer: int) -> tuple[int]:
        self.free_calls.append((int(pointer), self._active[0]))
        return (self._free_error,)


def _install_fake_cudart(
    monkeypatch: pytest.MonkeyPatch,
    fake_runtime: _FakeCudaRuntime,
    active_device_ref: list[int],
    *,
    sync_calls: list[tuple[torch.device, int]] | None = None,
    sync_exc: BaseException | None = None,
    device_exit_exc: BaseException | None = None,
    view_exc_on_call: tuple[int, BaseException] | None = None,
) -> None:
    cuda_pkg = ModuleType("cuda")
    bindings_pkg = ModuleType("cuda.bindings")
    bindings_pkg.runtime = fake_runtime
    cuda_pkg.bindings = bindings_pkg
    monkeypatch.setitem(sys.modules, "cuda", cuda_pkg)
    monkeypatch.setitem(sys.modules, "cuda.bindings", bindings_pkg)
    monkeypatch.setitem(sys.modules, "cuda.bindings.runtime", fake_runtime)

    @contextmanager
    def _fake_cuda_device(dev: torch.device):
        prev = active_device_ref[0]
        active_device_ref[0] = dev.index
        try:
            yield
        finally:
            active_device_ref[0] = prev
            if device_exit_exc is not None:
                raise device_exit_exc

    def _fake_synchronize(dev: torch.device) -> None:
        if sync_calls is not None:
            sync_calls.append((dev, active_device_ref[0]))
        if sync_exc is not None:
            raise sync_exc

    view_counter = [0]

    def _fake_tensor_from_pointer(
        pointer: int,
        *,
        shape: tuple[int, ...],
        dtype: torch.dtype,
        device: torch.device,
        nbytes: int,
    ):
        view_counter[0] += 1
        if view_exc_on_call is not None and view_counter[0] == view_exc_on_call[0]:
            raise view_exc_on_call[1]
        return SimpleNamespace(
            pointer=pointer,
            shape=shape,
            dtype=dtype,
            device=device,
            nbytes=nbytes,
        )

    monkeypatch.setattr(torch.cuda, "device", _fake_cuda_device)
    monkeypatch.setattr(torch.cuda, "synchronize", _fake_synchronize)
    monkeypatch.setattr(storage_views, "tensor_from_pointer", _fake_tensor_from_pointer)


def test_close_scopes_cuda_free_host_to_owning_device_and_clears_views(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    active_device = [0]
    sync_calls: list[tuple[torch.device, int]] = []
    fake_rt = _FakeCudaRuntime(active_device, host_ptr=0x4000, device_ptr=0x8000)
    _install_fake_cudart(monkeypatch, fake_rt, active_device, sync_calls=sync_calls)

    alloc = MappedHostAllocation((4,), torch.int32, torch.device("cuda", 1))
    assert active_device[0] == 0
    assert fake_rt.alloc_calls == [
        (16, fake_rt.cudaHostAllocMapped | fake_rt.cudaHostAllocWriteCombined, 1)
    ]
    assert alloc.host_view is not None
    assert alloc.device_view is not None

    # Close while ambient CUDA device is 0: synchronize and cudaFreeHost must run on device 1.
    alloc.close()
    assert active_device[0] == 0
    assert sync_calls == [(torch.device("cuda", 1), 1)]
    assert fake_rt.free_calls == [(0x4000, 1)]
    assert alloc._closed is True
    assert alloc._host_pointer == 0
    assert alloc.host_view is None
    assert alloc.device_view is None

    # Second close is a no-op.
    alloc.close()
    assert len(fake_rt.free_calls) == 1
    assert len(sync_calls) == 1


def test_init_frees_host_pointer_on_keyboard_interrupt_in_owning_device_context(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    active_device = [0]
    fake_rt = _FakeCudaRuntime(
        active_device,
        host_ptr=0x5000,
        device_ptr=0x9000,
    )
    _install_fake_cudart(
        monkeypatch,
        fake_rt,
        active_device,
        view_exc_on_call=(2, KeyboardInterrupt("interrupted during device_view")),
    )

    with pytest.raises(KeyboardInterrupt, match="interrupted during device_view"):
        MappedHostAllocation((4,), torch.int32, torch.device("cuda", 2))

    assert active_device[0] == 0
    assert fake_rt.free_calls == [(0x5000, 2)]


def test_close_does_not_free_when_synchronize_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    active_device = [0]
    fake_rt = _FakeCudaRuntime(active_device, host_ptr=0x6000, device_ptr=0xA000)
    _install_fake_cudart(
        monkeypatch,
        fake_rt,
        active_device,
        sync_exc=RuntimeError("sticky cuda error"),
    )

    alloc = MappedHostAllocation((2,), torch.int64, torch.device("cuda", 1))
    with pytest.raises(RuntimeError, match="sticky cuda error"):
        alloc.close()

    assert active_device[0] == 0
    assert fake_rt.free_calls == []
    assert alloc._closed is False
    assert alloc._host_pointer == 0x6000
    assert alloc.host_view is not None
    assert alloc.device_view is not None

    # Disarm synthetic instance before GC.
    alloc._closed = True
    alloc._host_pointer = 0


def test_close_marks_closed_before_device_context_exit_cannot_double_free(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    active_device = [0]
    fake_rt = _FakeCudaRuntime(active_device, host_ptr=0x7000, device_ptr=0xB000)
    _install_fake_cudart(monkeypatch, fake_rt, active_device)
    alloc = MappedHostAllocation((2,), torch.int32, torch.device("cuda", 1))

    # Inject a failure when restoring the caller's CUDA device after cudaFreeHost succeeds.
    _install_fake_cudart(
        monkeypatch,
        fake_rt,
        active_device,
        device_exit_exc=RuntimeError("device restore failed"),
    )
    with pytest.raises(RuntimeError, match="device restore failed"):
        alloc.close()

    assert fake_rt.free_calls == [(0x7000, 1)]
    assert alloc._closed is True
    assert alloc._host_pointer == 0
    assert alloc.host_view is None
    assert alloc.device_view is None

    # Retry close must not double-free the already-released host pointer.
    alloc.close()
    assert fake_rt.free_calls == [(0x7000, 1)]


def test_close_preserves_state_when_cuda_free_host_returns_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    active_device = [0]
    fake_rt = _FakeCudaRuntime(
        active_device,
        host_ptr=0x7500,
        device_ptr=0xB500,
        free_error=_FakeCudaRuntime.cudaError_t.cudaErrorInvalidValue,
    )
    _install_fake_cudart(monkeypatch, fake_rt, active_device)
    alloc = MappedHostAllocation((2,), torch.int32, torch.device("cuda", 1))

    with pytest.raises(RuntimeError, match="cudaFreeHost failed"):
        alloc.close()

    assert fake_rt.free_calls == [(0x7500, 1)]
    assert alloc._closed is False
    assert alloc._host_pointer == 0x7500

    # Disarm synthetic instance before GC.
    alloc._closed = True
    alloc._host_pointer = 0
