# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""ATen mean.dim and FP32 sigmoid write into compiler-planned temporary storage."""

import pickle

import pytest
import torch
from torch.fx.experimental.proxy_tensor import make_fx

from ignition import runtime_patches
from ignition.preparation import compilation


@pytest.mark.parametrize('dtype,out_dtype', [
    (torch.float32, None),
    (torch.bfloat16, None),
    (torch.bfloat16, torch.float32),
])
@pytest.mark.parametrize('dim,keepdim', [
    (-1, False),
    (-1, True),
    ((0, 1), False),
    (None, False),
])
@pytest.mark.parametrize('transposed', [False, True])
def test_mean_dim_uses_explicit_destination(dtype, out_dtype, dim, keepdim, transposed):
    source = torch.linspace(-5, 5, 96, dtype=dtype).reshape(4, 3, 8)
    if transposed:
        source = source.transpose(0, 1)

    def forward(x):
        return torch.mean(x, dim=dim, keepdim=keepdim, dtype=out_dtype)

    expected = forward(source)
    module = make_fx(forward)(source)
    calls = compilation._lower_storage(module)
    module.recompile()

    assert len(calls) == 1
    assert calls[0].target is torch.ops.aten.mean.out
    allocations = [node for node in module.graph.nodes
                   if node.target is torch.ops.aten.empty.memory_format]
    assert len(allocations) == 1
    writes = next(node for node in module.graph.nodes
                  if node.target is torch.ops.flare.storage_call.default).args[1]
    assert writes == allocations
    token = compilation._INVOCATIONS.set(calls)
    try:
        actual = module(source)
    finally:
        compilation._INVOCATIONS.reset(token)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert actual.shape == expected.shape
    assert actual.stride() == expected.stride()
    assert actual.dtype == expected.dtype
    assert actual.untyped_storage()._cdata != source.untyped_storage()._cdata


@pytest.mark.parametrize('transposed', [False, True])
def test_fp32_sigmoid_uses_explicit_destination(transposed):
    source = torch.linspace(-5, 5, 128, dtype=torch.float32).reshape(8, 16)
    if transposed:
        source = source.t()
    expected = torch.sigmoid(source)
    module = make_fx(torch.sigmoid)(source)
    calls = compilation._lower_storage(module)
    module.recompile()

    assert len(calls) == 1
    assert calls[0].target is torch.ops.aten.sigmoid.out
    allocations = [node for node in module.graph.nodes
                   if node.target is torch.ops.aten.empty_like.default]
    assert len(allocations) == 1
    writes = next(node for node in module.graph.nodes
                  if node.target is torch.ops.flare.storage_call.default).args[1]
    assert writes == allocations
    token = compilation._INVOCATIONS.set(calls)
    try:
        actual = module(source)
    finally:
        compilation._INVOCATIONS.reset(token)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert actual.stride() == expected.stride()
    assert actual.untyped_storage()._cdata != source.untyped_storage()._cdata


def test_bf16_sigmoid_remains_inductor_op():
    source = torch.linspace(-5, 5, 128, dtype=torch.bfloat16).reshape(8, 16)
    module = make_fx(torch.sigmoid)(source)
    calls = compilation._lower_storage(module)
    assert calls == []
    assert any(node.target is torch.ops.aten.sigmoid.default for node in module.graph.nodes)


@torch.library.custom_op('flare_test_mean_sigmoid::consume', mutates_args=('destination',))
def _consume(source: torch.Tensor, destination: torch.Tensor) -> None:
    destination.copy_(source)


@_consume.register_fake
def _fake_consume(source, destination):
    pass


def test_compiled_mean_reuses_storage_after_opaque_consumer():
    from torch._inductor import standalone_compile
    from torch._inductor.standalone_compile import AOTCompiledArtifact

    runtime_patches.apply()
    left = torch.randn(64, 32, dtype=torch.float32)
    right = torch.randn_like(left)
    output = torch.empty((2, 64), dtype=torch.float32)

    def forward(left, right, output):
        _consume(torch.mean(left, dim=-1), output[0])
        _consume(torch.mean(right, dim=-1), output[1])
        return (output,)

    module = make_fx(forward)(left, right, output)
    calls = compilation._lower_storage(module)
    module.recompile()
    addresses = []
    for call in calls:
        if call.target is torch.ops.aten.mean.out:
            def record(source, dim, keepdim=False, *, dtype=None, out):
                addresses.append(out.data_ptr())
                return torch.ops.aten.mean.out(source, dim, keepdim, dtype=dtype, out=out)
            call.target = record
    compiled = standalone_compile(
        module, [left, right, output],
        dynamic_shapes='from_example_inputs', aot=True,
        options={'config_patches': {'memory_planning': True, 'memory_pool': 'combined',
                                    'compile_threads': 1}},
    )
    token = compilation._INVOCATIONS.set(calls)
    try:
        serialized = compiled.serialize()
        entry, _, _ = pickle.loads(serialized)
        assert entry.compiled_fw.result._flare_pool_sizes == (('cpu', 64 * 4),)
        compiled = AOTCompiledArtifact.deserialize(serialized)
        compiled(left, right, output)
        assert len(addresses) == 2
        assert addresses[0] == addresses[1]
        for scale in (1.0, -2.0):
            left.mul_(scale)
            right.mul_(scale)
            compiled(left, right, output)
            expected = torch.stack((torch.mean(left, dim=-1), torch.mean(right, dim=-1)))
            torch.testing.assert_close(output, expected, rtol=0, atol=0)
    finally:
        compilation._INVOCATIONS.reset(token)


def test_compiled_sigmoid_reuses_storage_after_opaque_consumer():
    from torch._inductor import standalone_compile
    from torch._inductor.standalone_compile import AOTCompiledArtifact

    runtime_patches.apply()
    left = torch.randn(64, 32, dtype=torch.float32)
    right = torch.randn_like(left)
    output = torch.empty((2, *left.shape), dtype=torch.float32)

    def forward(left, right, output):
        _consume(torch.sigmoid(left), output[0])
        _consume(torch.sigmoid(right), output[1])
        return (output,)

    module = make_fx(forward)(left, right, output)
    calls = compilation._lower_storage(module)
    module.recompile()
    addresses = []
    for call in calls:
        if call.target is torch.ops.aten.sigmoid.out:
            def record(source, *, out):
                addresses.append(out.data_ptr())
                return torch.ops.aten.sigmoid.out(source, out=out)
            call.target = record
    compiled = standalone_compile(
        module, [left, right, output],
        dynamic_shapes='from_example_inputs', aot=True,
        options={'config_patches': {'memory_planning': True, 'memory_pool': 'combined',
                                    'compile_threads': 1}},
    )
    token = compilation._INVOCATIONS.set(calls)
    try:
        serialized = compiled.serialize()
        entry, _, _ = pickle.loads(serialized)
        assert entry.compiled_fw.result._flare_pool_sizes == (('cpu', left.numel() * left.element_size()),)
        compiled = AOTCompiledArtifact.deserialize(serialized)
        compiled(left, right, output)
        assert len(addresses) == 2
        assert addresses[0] == addresses[1]
        for scale in (1.0, -2.0):
            left.mul_(scale)
            right.mul_(scale)
            compiled(left, right, output)
            expected = torch.stack((torch.sigmoid(left), torch.sigmoid(right)))
            torch.testing.assert_close(output, expected, rtol=0, atol=0)
    finally:
        compilation._INVOCATIONS.reset(token)
