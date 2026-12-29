# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""In-process device storage with a fixed virtual extent whose physical prefix grows."""

import ctypes as C
import math

from .core_storage import DeviceRegion, _Location, _Properties
from .runtime_core import _Cuda


class VirtualStorage:
    """Reserve each runtime-sized tensor's full extent and back only a measured prefix.

    Compiled forwards bind tensor shapes. A core therefore compiles against the
    full virtual extent and backs the measured working set afterwards; this gives an
    in-process preparation the same shapes, so its compiled forwards do not depend on
    the memory one launch happens to find free. It offers CoreStorage's
    `device_allocate` and `grow`; `close` unmaps everything after native replay drains.
    """

    closed = False
    _tearing_down = False

    def __init__(self, device):
        import torch

        if isinstance(device, bool):
            raise ValueError(f"virtual storage requires a CUDA device, got {device!r}")
        resolved = torch.device(device)
        if resolved.type != "cuda":
            raise ValueError(f"virtual storage requires a CUDA device, got {device!r}")
        self.device = torch.cuda.current_device() if resolved.index is None else resolved.index
        self.cuda = _Cuda()
        granularity = C.c_size_t()
        properties = _Properties(1, 1, _Location(1, self.device), None, (C.c_ubyte * 8)())
        with torch.cuda.device(self.device):
            self.cuda.call(
                "cuMemGetAllocationGranularity",
                C.byref(granularity),
                C.byref(properties),
                C.c_int(0),
            )
        self.granularity = granularity.value
        self.dynamic_regions = []
        self._tearing_down = False
        self.closed = False

    def _round(self, nbytes):
        return -(-nbytes // self.granularity) * self.granularity

    def device_allocate(self, name, shape, dtype, *, group, maximum, units=None, minimum=0, pin_in_device=False):
        """Reserve `maximum` units of address space and back the first `units`."""
        import torch
        from .persistent import tensor_from_pointer

        if self.closed or self._tearing_down:
            raise RuntimeError("virtual storage is closed")
        units = shape[0] if units is None else units
        unit_bytes = math.prod(shape[1:]) * dtype.itemsize
        if not 0 < units <= maximum or shape[0] > maximum:
            raise ValueError("dynamic storage exceeds its virtual extent")
        if type(minimum) is not int or not 0 <= minimum <= maximum:
            raise ValueError("dynamic storage minimum must be an integer in [0, maximum]")
        if type(pin_in_device) is not bool:
            raise ValueError("dynamic storage pin_in_device must be a bool")
        if pin_in_device and group != "KV_PAGES":
            raise ValueError("dynamic storage pin_in_device is valid only for KV_PAGES")
        extent = self._round(maximum * unit_bytes)
        with torch.cuda.device(self.device):
            address = C.c_uint64()
            self.cuda.call(
                "cuMemAddressReserve",
                C.byref(address),
                C.c_size_t(extent),
                C.c_size_t(self.granularity),
                C.c_uint64(0),
                C.c_uint64(0),
            )
            region = None
            try:
                region = DeviceRegion(self.cuda, address.value, self._round(units * unit_bytes), self.device)
                tensor = tensor_from_pointer(
                    address.value,
                    shape=shape,
                    dtype=dtype,
                    device=torch.device("cuda", self.device),
                    nbytes=math.prod(shape) * dtype.itemsize,
                )
            except BaseException as error:
                can_free_address = region is None
                if region is not None:
                    try:
                        # Drain the async zero-fill enqueued by DeviceRegion before unmapping.
                        self.cuda.call("cuCtxSynchronize")
                        region.close()
                    except BaseException as cleanup_error:
                        error.add_note(f"failed to unmap virtual region during rollback: {cleanup_error!r}")
                    else:
                        can_free_address = True
                if can_free_address:
                    try:
                        self.cuda.call("cuMemAddressFree", C.c_uint64(address.value), C.c_size_t(extent))
                    except BaseException as cleanup_error:
                        error.add_note(f"failed to free virtual address during rollback: {cleanup_error!r}")
                raise
        region.name, region.group = name, group
        region.unit_bytes, region.maximum, region.minimum, region.extent = unit_bytes, maximum, minimum, extent
        region.pin_in_device = pin_in_device
        self.dynamic_regions.append(region)
        return tensor

    def grow(self, group, units):
        """Back additional units after compiler contexts have exited."""
        import torch

        if self.closed or self._tearing_down:
            raise RuntimeError("virtual storage is closed")
        targets = []
        for region in self.dynamic_regions:
            if region.group != group:
                continue
            if not 0 < units <= region.maximum:
                raise ValueError("dynamic storage exceeds its virtual extent")
            if region.closed:
                raise RuntimeError("device mapping is closed")
            target = self._round(units * region.unit_bytes)
            if target < region.nbytes:
                raise ValueError("preparation storage cannot shrink")
            targets.append((region, target))
        if not targets:
            return
        with torch.cuda.device(self.device):
            for region, target in targets:
                region.grow(target)

    @property
    def nbytes(self):
        return sum(region.nbytes for region in self.dynamic_regions)

    def close(self):
        if self.closed:
            return
        if not self.dynamic_regions:
            self.closed = True
            return
        import torch

        with torch.cuda.device(self.device):
            # Fail closed if device work cannot be drained: never unmap live
            # virtual mappings while GPU kernels may still reference them.
            self.cuda.call("cuCtxSynchronize")
            self._tearing_down = True

            first_error = None
            remaining = []
            try:
                while self.dynamic_regions:
                    region = self.dynamic_regions.pop()
                    unmapped_failed = []
                    released = False
                    try:
                        try:
                            while region.mappings:
                                address, size = region.mappings.pop()
                                try:
                                    self.cuda.call("cuMemUnmap", C.c_uint64(address), C.c_size_t(size))
                                except Exception as error:
                                    unmapped_failed.append((address, size))
                                    if first_error is None:
                                        first_error = error
                                    else:
                                        first_error.add_note(f"failed to unmap {address:#x} ({size} B): {error!r}")
                                except BaseException:
                                    unmapped_failed.append((address, size))
                                    raise
                                else:
                                    region.nbytes -= size
                        finally:
                            if unmapped_failed:
                                unmapped_failed.reverse()
                                region.mappings.extend(unmapped_failed)

                        if region.mappings:
                            continue

                        region.closed = True
                        try:
                            self.cuda.call("cuMemAddressFree", C.c_uint64(region.address), C.c_size_t(region.extent))
                        except Exception as error:
                            if first_error is None:
                                first_error = error
                            else:
                                first_error.add_note(
                                    f"failed to free virtual address {region.address:#x} ({region.extent} B): {error!r}"
                                )
                        else:
                            released = True
                    finally:
                        if not released:
                            remaining.append(region)
            finally:
                if remaining:
                    remaining.reverse()
                    self.dynamic_regions.extend(remaining)

            if first_error is not None:
                raise first_error
            self.closed = True
