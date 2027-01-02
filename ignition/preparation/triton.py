# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Prepared Triton launches that remain visible to whole-forward compilation."""

from contextlib import nullcontext
from dataclasses import dataclass

import torch
from torch.fx.experimental.proxy_tensor import get_proxy_mode


def _cuda_device_for_args(args):
    """Return the shared CUDA device for tensor arguments, or None when none are on CUDA."""
    target = None
    has_non_cuda_tensor = False
    for arg in args:
        if not isinstance(arg, torch.Tensor):
            continue
        if arg.device.type == "cuda":
            if has_non_cuda_tensor or (target is not None and arg.device != target):
                raise ValueError("Triton tensor arguments must share one device")
            target = arg.device
        else:
            if target is not None:
                raise ValueError("Triton tensor arguments must share one device")
            has_non_cuda_tensor = True
    return target


def _cuda_device_scope(device):
    if device is None or not torch.cuda.is_available():
        return nullcontext()
    return torch.cuda.device(device)


def _is_fake_or_meta_tensor(value):
    if not isinstance(value, torch.Tensor):
        return False
    if value.is_meta:
        return True
    try:
        from torch._subclasses.fake_tensor import is_fake
        from torch._subclasses.functional_tensor import FunctionalTensor
    except ImportError:
        return False
    tensor = value
    while True:
        if isinstance(tensor, FunctionalTensor):
            tensor = tensor.elem
            continue
        if torch._is_functional_tensor(tensor):
            tensor = torch._from_functional_tensor(tensor)
            continue
        break
    return bool(tensor.is_meta or is_fake(tensor))


def eager_triton_device_scope(*args):
    """Validate shared operand device and bind concrete CUDA launches outside tracing."""
    target = _cuda_device_for_args(args)
    if (
        target is None
        or torch.compiler.is_compiling()
        or get_proxy_mode() is not None
        or any(_is_fake_or_meta_tensor(arg) for arg in args)
    ):
        return nullcontext()
    return torch.cuda.device(target)


def _launch_options(options):
    """Match the one-Config launch produced by Torch's wrapped Triton call."""
    from triton.runtime.autotuner import Config

    # Ordinary constexpr and backend arguments precede the Config defaults,
    # matching Torch's wrapped launch. maxnreg/ir_override remain ordinary kwargs.
    fields = {"num_warps", "num_stages", "num_ctas"}
    selected = {name: value for name, value in options.items() if name in fields}
    if not selected:
        return dict(options)
    result = {name: value for name, value in options.items() if name not in fields}
    result.update(Config({}, **selected).all_kwargs())
    return result


@dataclass
class PreparedTriton:
    kernel: object
    compiled: object
    args: tuple
    grid: tuple
    options: dict

    def __call__(self):
        target = _cuda_device_for_args(self.args)
        if torch.compiler.is_compiling() or get_proxy_mode() is not None:
            torch.library.wrap_triton(self.kernel)[self.grid](*self.args, **self.options)
        else:
            with _cuda_device_scope(target):
                self.compiled[self.grid](*self.args)


def warmup_triton(kernel, args, grid, **options):
    """Prepare the same raw specialization as the later wrapped launch."""
    target = _cuda_device_for_args(args)
    with _cuda_device_scope(target):
        return kernel.warmup(*args, grid=grid, **_launch_options(options))


def prepare_triton(kernel, args, grid, **options):
    compiled = warmup_triton(kernel, args, grid, **options)
    # Torch's wrapped launch accepts caller options, not raw Config defaults.
    return PreparedTriton(kernel, compiled, args, grid, options)


def launch_triton(kernel, compiled, args, grid, **options):
    target = _cuda_device_for_args(args)
    if torch.compiler.is_compiling() or get_proxy_mode() is not None:
        torch.library.wrap_triton(kernel)[grid](*args, **options)
    else:
        with _cuda_device_scope(target):
            compiled[grid](*args)
