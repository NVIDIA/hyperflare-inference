# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Real multi-GPU forward compilation through `CompilePool` and `ForwardCache`."""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys

import pytest
import torch

from ignition.preparation.aot import ForwardCache
from ignition.preparation.compile_pool import CompilePool
from ignition.preparation.compilation import _OPTIONS
from ignition.preparation.device_binding import bind_device
from ignition.preparation.execution import GraphSignature

pytestmark = [
    pytest.mark.skipif(
        os.environ.get("FLARE_RUN_CUDA_TESTS") != "1",
        reason="requires explicitly assigned CUDA devices",
    ),
    pytest.mark.skipif(
        not torch.cuda.is_available() or torch.cuda.device_count() < 2,
        reason="requires at least 2 visible homogeneous CUDA devices",
    ),
]


class _DistinctForward:
    """Distinct arithmetic forward producing verifiable CUDA outputs."""

    def __init__(self, scale: float, dim: int, device: torch.device):
        self.scale = float(scale)
        self.x = torch.linspace(-1.0, 1.0, dim, dtype=torch.float32, device=device)
        self.w = torch.linspace(0.25, 1.25, dim, dtype=torch.float32, device=device)
        self.out = torch.empty(dim, dtype=torch.float32, device=device)

    def __call__(self):
        y = torch.sin(self.x * self.scale) * self.w + torch.cos(self.x + self.scale)
        self.out.copy_(y)


@torch.no_grad()
def test_forward_cache_compiles_across_helper_gpus_and_reuses_cache(tmp_path):
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    gpu_count = min(torch.cuda.device_count(), 4)
    helper_indices = tuple(range(gpu_count))

    functions = {
        f"fwd_{i}": _DistinctForward(scale=0.5 + 0.25 * i, dim=1024 + 128 * i, device=device)
        for i in range(6)
    }
    signatures = {name: GraphSignature("decode", 1, 1) for name in functions}
    expected = {}
    for name, fn in functions.items():
        fn()
        expected[name] = fn.out.clone()
        fn.out.zero_()
    torch.cuda.synchronize(device)

    options = dict(_OPTIONS, max_autotune=False, autotune_local_cache=False)
    cache = ForwardCache(
        namespace={"model": "multi-gpu-compile-test"},
        device=device,
        root=tmp_path,
        compile_workers=gpu_count,
        compile_gpus=helper_indices,
        options=options,
    )
    compiled = cache.prepare_many(functions, signatures)
    assert set(compiled) == set(functions)
    assert all(not item.cache_hit for item in compiled.values())
    for name, fn in functions.items():
        fn.out.zero_()
        compiled[name]()
        torch.cuda.synchronize(device)
        torch.testing.assert_close(fn.out, expected[name], atol=1e-5, rtol=1e-5)

    # A default single-GPU ForwardCache shares the exact same cache root and gets 100% cache hits.
    reloaded_cache = ForwardCache(
        namespace={"model": "multi-gpu-compile-test"},
        device=device,
        root=tmp_path,
        compile_workers=1,
        options=options,
    )
    assert reloaded_cache.root == cache.root
    reloaded = reloaded_cache.prepare_many(functions, signatures)
    assert all(item.cache_hit for item in reloaded.values())
    for name, fn in functions.items():
        fn.out.zero_()
        reloaded[name]()
        torch.cuda.synchronize(device)
        torch.testing.assert_close(fn.out, expected[name], atol=1e-5, rtol=1e-5)


@torch.no_grad()
def test_compile_pool_ordinal_padding_and_single_helper_fallback_for_rank1(tmp_path):
    device = torch.device("cuda:1")
    torch.cuda.set_device(device)
    fn_padded = _DistinctForward(scale=1.5, dim=1024, device=device)
    fn_fallback = _DistinctForward(scale=2.25, dim=1152, device=device)
    fn_padded()
    exp_padded = fn_padded.out.clone()
    fn_padded.out.zero_()
    fn_fallback()
    exp_fallback = fn_fallback.out.clone()
    fn_fallback.out.zero_()
    torch.cuda.synchronize(device)

    options = dict(_OPTIONS, max_autotune=False, autotune_local_cache=False)
    path_padded = tmp_path / "padded.bin"
    path_fallback = tmp_path / "fallback.bin"

    # Two helper GPUs allow exact ordinal-1 padding in spawned workers.
    with CompilePool(device, workers=2, compile_gpus=(0, 1), options=options) as pool:
        pool.submit(fn_padded, path_padded).result(timeout=180)
    assert path_padded.is_file()

    # Single helper GPU for cuda:1 falls back cleanly to ordinal 0 without duplicate CVD entries,
    # and bind_device(cuda:1) relocates the compiled artifact back onto cuda:1 on load.
    with CompilePool(device, workers=1, compile_gpus=(0,), options=options) as pool:
        pool.submit(fn_fallback, path_fallback).result(timeout=180)
    assert path_fallback.is_file()

    for fn, path, exp in ((fn_padded, path_padded, exp_padded), (fn_fallback, path_fallback, exp_fallback)):
        with path.open("rb") as f, bind_device(device):
            artifact = torch.compiler.load_compiled_function(f)
        fn.out.zero_()
        artifact(fn)
        torch.cuda.synchronize(device)
        torch.testing.assert_close(fn.out, exp, atol=1e-5, rtol=1e-5)


def test_masked_external_helper_gpu_compiles_via_uuid_after_parent_cvd_restriction(tmp_path):
    """Simulate CLI environment.apply() restricting parent CUDA_VISIBLE_DEVICES to serving GPU 0
    while CompilePool compiles on masked helper GPU 1 identified by its NVML UUID."""
    uuid0 = f"GPU-{torch.cuda.get_device_properties(0).uuid}"
    uuid1 = f"GPU-{torch.cuda.get_device_properties(1).uuid}"
    out_path = tmp_path / "masked_helper.bin"
    script = """
import sys
from pathlib import Path
import torch
from ignition.preparation.compile_pool import CompilePool
from ignition.preparation.compilation import _OPTIONS
from ignition.preparation.device_binding import bind_device
from tests.preparation.test_compile_pool_multi_gpu_cuda import _DistinctForward

helper_uuid = sys.argv[1]
out_path = Path(sys.argv[2])
assert torch.cuda.device_count() == 1
device = torch.device("cuda:0")
torch.cuda.set_device(device)
fn = _DistinctForward(scale=1.75, dim=1024, device=device)
fn()
expected = fn.out.clone()
fn.out.zero_()
torch.cuda.synchronize(device)

options = dict(_OPTIONS, max_autotune=False, autotune_local_cache=False)
with CompilePool(device, compile_workers=1, compile_gpus=(helper_uuid,), options=options) as pool:
    pool.submit(fn, out_path).result(timeout=180)

with out_path.open("rb") as f, bind_device(device):
    artifact = torch.compiler.load_compiled_function(f)
fn.out.zero_()
artifact(fn)
torch.cuda.synchronize(device)
torch.testing.assert_close(fn.out, expected, atol=1e-5, rtol=1e-5)
"""
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = uuid0
    repo_root = str(Path(__file__).resolve().parents[2])
    env["PYTHONPATH"] = os.pathsep.join([repo_root, env.get("PYTHONPATH", "")]).rstrip(os.pathsep)
    subprocess.run(
        [sys.executable, "-c", script, uuid1, str(out_path)],
        check=True,
        env=env,
        capture_output=True,
        text=True,
    )
    assert out_path.is_file()
