# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Programmatic dependent launch reaches captured and replayed CUDA graphs.

CUDA expresses PDL in a graph as an edge annotation (`CUgraphEdgeData` with the
programmatic source port and dependency type), not as a kernel node attribute.
These tests cover the three points where that annotation can be lost:

* Torch Inductor emits `griddepcontrol` waits and calls the kernel with
  `launch_pdl`, and the static launcher that Ignition installs must forward the
  attribute instead of falling back or rejecting the kernel;
* a prepared Triton launch must carry the same option through `prepare_triton`
  and `launch_triton`;
* a graph whose dependency carries the annotation must actually overlap the
  producer's tail, which is only observable after the graph is instantiated and
  replayed.
"""

import ctypes
import os

import pytest
import torch

from ignition import runtime_patches
from ignition.preparation.triton import launch_triton, prepare_triton


pytestmark = pytest.mark.skipif(
    os.environ.get('FLARE_RUN_CUDA_TESTS') != '1'
    or not torch.cuda.is_available()
    or torch.cuda.get_device_capability(0)[0] < 9,
    reason='requires explicitly assigned CC >= 9.0 CUDA device',
)

# `CU_KERNEL_NODE_ATTRIBUTE_*` has no PDL entry: a launch with
# `CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION` records these eight
# bytes on its dependency instead.
PROGRAMMATIC = bytes((1, 0, 1, 0, 0, 0, 0, 0))


def _cuda():
    return ctypes.CDLL('libcuda.so.1')


def _check(cuda, name, status):
    assert status == 0, f'{name}: CUDA status {status}'


def _edges(cuda, graph):
    count = ctypes.c_size_t()
    _check(cuda, 'cuGraphGetEdges_v2(count)',
           cuda.cuGraphGetEdges_v2(ctypes.c_void_p(graph), None, None, None, ctypes.byref(count)))
    sources = (ctypes.c_void_p * count.value)()
    destinations = (ctypes.c_void_p * count.value)()
    data = (ctypes.c_ubyte * 8 * count.value)()
    if count.value:
        _check(cuda, 'cuGraphGetEdges_v2(fill)',
               cuda.cuGraphGetEdges_v2(ctypes.c_void_p(graph), sources, destinations, data,
                                       ctypes.byref(count)))
    return [(sources[i], destinations[i], bytes(data[i])) for i in range(count.value)]


def _cuda_config(**values):
    """Set Inductor options globally; compile workers do not inherit thread-local patches."""

    from torch._inductor import config

    class _Scope:
        def __enter__(self):
            self.prior = {}
            for name, value in values.items():
                owner, _, field = name.rpartition('.')
                target = config
                for part in filter(None, owner.split('.')):
                    target = getattr(target, part)
                self.prior[name] = (target, field, getattr(target, field))
                setattr(target, field, value)

        def __exit__(self, *_):
            for target, field, value in self.prior.values():
                setattr(target, field, value)

    return _Scope()


@pytest.fixture(scope='module', autouse=True)
def patched():
    runtime_patches.apply()
    return True


def test_inductor_pdl_kernels_are_statically_launched_and_captured(tmp_path, monkeypatch):
    from torch._inductor import config

    monkeypatch.setenv('TORCHINDUCTOR_CACHE_DIR', str(tmp_path / 'inductor'))
    prior_enable_pdl = config.triton.enable_pdl

    def reduce_rows(value):
        return torch.sum(value, dim=-1, keepdim=True)

    def scale_rows(value):
        return torch.nn.functional.silu(value * 3.0)

    # Strict static launch turns a silently dropped launch attribute into an
    # error at compile time, so a captured annotation comes from the patched
    # static launcher rather than from Triton's own launcher.
    with _cuda_config(**{'triton.enable_pdl': True, 'triton.cudagraphs': False,
                         'use_static_triton_launcher': True,
                         'strict_static_triton_launcher': True}):
        token = torch.randn(32, 256, device='cuda')
        first = torch.compile(reduce_rows, dynamic=False)
        second = torch.compile(scale_rows, dynamic=False)
        from torch._inductor.utils import run_and_get_code
        _, codes = run_and_get_code(lambda value: second(first(value)), token)
        generated = '\n'.join(codes)
        assert 'gdc_wait' in generated and 'gdc_launch_dependents' in generated
        graph = torch.cuda.CUDAGraph(keep_graph=True)
        with torch.cuda.graph(graph):
            second(first(token))
        torch.cuda.synchronize()
    assert config.triton.enable_pdl == prior_enable_pdl

    edges = _edges(_cuda(), graph.raw_cuda_graph())
    graph.reset()
    assert [edge for edge in edges if edge[2] == PROGRAMMATIC], edges


def test_prepared_triton_pdl_launch_captures_programmatic_dependency(tmp_path, monkeypatch):
    import triton
    import triton.language as tl

    monkeypatch.setenv('TORCHINDUCTOR_CACHE_DIR', str(tmp_path / 'inductor'))

    @triton.jit
    def producer(out, BLOCK: tl.constexpr):
        offsets = tl.arange(0, BLOCK)
        tl.store(out + offsets, offsets)
        tl.extra.cuda.gdc_launch_dependents()

    @triton.jit
    def consumer(out, BLOCK: tl.constexpr):
        tl.extra.cuda.gdc_wait()
        offsets = tl.arange(0, BLOCK)
        tl.store(out + offsets, offsets + 1)

    out = torch.zeros(16, dtype=torch.int32, device='cuda')
    options = dict(BLOCK=16, launch_pdl=True)
    first = prepare_triton(producer, (out,), (1, 1, 1), **options)
    second = prepare_triton(consumer, (out,), (1, 1, 1), **options)
    assert getattr(first.compiled.metadata, 'launch_pdl', False)
    assert 'griddepcontrol' in first.compiled.asm['ptx']
    launch_triton(producer, first.compiled, (out,), (1, 1, 1), **options)
    launch_triton(consumer, second.compiled, (out,), (1, 1, 1), **options)
    torch.cuda.synchronize()
    assert out.tolist() == [index + 1 for index in range(16)]

    graph = torch.cuda.CUDAGraph(keep_graph=True)
    with torch.cuda.graph(graph):
        launch_triton(producer, first.compiled, (out,), (1, 1, 1), **options)
        launch_triton(consumer, second.compiled, (out,), (1, 1, 1), **options)
    torch.cuda.synchronize()
    edges = _edges(_cuda(), graph.raw_cuda_graph())
    graph.reset()
    assert [edge for edge in edges if edge[2] == PROGRAMMATIC], edges


def test_replayed_programmatic_dependency_overlaps_the_producer_tail():
    import triton
    import triton.language as tl

    cuda = _cuda()

    @triton.jit
    def timer():
        return tl.inline_asm_elementwise('mov.u64 $0, %globaltimer;', '=l', [], dtype=tl.int64,
                                         is_pure=False, pack=1)

    @triton.jit
    def producer(times, value, SPIN: tl.constexpr):
        start = timer()
        tl.store(times + 0, start)
        tl.extra.cuda.gdc_launch_dependents()
        while timer() - start < SPIN:
            pass
        tl.store(value, 7)
        tl.store(times + 1, timer())

    @triton.jit
    def consumer(times, value, result):
        tl.store(times + 2, timer())
        tl.extra.cuda.gdc_wait()
        tl.store(times + 3, timer())
        tl.store(result, tl.load(value))

    times = torch.zeros(4, dtype=torch.int64, device='cuda')
    value = torch.zeros(1, dtype=torch.int64, device='cuda')
    result = torch.zeros(1, dtype=torch.int64, device='cuda')
    spin = 300_000
    for _ in range(3):
        producer[(1, 1, 1)](times, value, SPIN=spin)
        consumer[(1, 1, 1)](times, value, result)
    torch.cuda.synchronize()

    captured = torch.cuda.CUDAGraph(keep_graph=True)
    with torch.cuda.graph(captured):
        producer[(1, 1, 1)](times, value, SPIN=spin)
        consumer[(1, 1, 1)](times, value, result)
    torch.cuda.synchronize()
    graph = captured.raw_cuda_graph()

    seen = _edges(cuda, graph)
    assert len(seen) == 1, seen
    source, destination, annotation = seen[0]
    sources = (ctypes.c_void_p * 1)(source)
    destinations = (ctypes.c_void_p * 1)(destination)

    def replay(annotated):
        if annotated:
            _check(cuda, 'cuGraphRemoveDependencies',
                   cuda.cuGraphRemoveDependencies(ctypes.c_void_p(graph), sources, destinations,
                                                 ctypes.c_size_t(1)))
            data = (ctypes.c_ubyte * 8)(*PROGRAMMATIC)
            _check(cuda, 'cuGraphAddDependencies_v2(programmatic)',
                   cuda.cuGraphAddDependencies_v2(ctypes.c_void_p(graph), sources, destinations,
                                                 data, ctypes.c_size_t(1)))
            assert _edges(cuda, graph)[0][2] == PROGRAMMATIC
        times.zero_()
        value.zero_()
        result.zero_()
        torch.cuda.synchronize()
        executable = ctypes.c_void_p()
        _check(cuda, 'cuGraphInstantiateWithFlags',
               cuda.cuGraphInstantiateWithFlags(ctypes.byref(executable), ctypes.c_void_p(graph),
                                                ctypes.c_uint64(1)))
        stream = ctypes.c_void_p()
        _check(cuda, 'cuStreamCreate', cuda.cuStreamCreate(ctypes.byref(stream), ctypes.c_uint(1)))
        try:
            _check(cuda, 'cuGraphUpload', cuda.cuGraphUpload(executable, stream))
            _check(cuda, 'cuGraphLaunch', cuda.cuGraphLaunch(executable, stream))
            _check(cuda, 'cuStreamSynchronize', cuda.cuStreamSynchronize(stream))
            return times.cpu().tolist(), value.item(), result.item()
        finally:
            cuda.cuStreamDestroy_v2(stream)
            cuda.cuGraphExecDestroy(executable)

    start, producer_end, consumer_start, after_wait = replay(False)[0]
    assert consumer_start > producer_end, (start, producer_end, consumer_start, after_wait)

    start, producer_end, consumer_start, after_wait = replay(True)[0]
    # The dependent blocks run while the producer still spins, and the
    # programmatic wait releases them only after the producer completes.
    assert consumer_start < producer_end, (start, producer_end, consumer_start, after_wait)
    assert after_wait >= producer_end
    assert (value.item(), result.item()) == (7, 7)
    captured.reset()
