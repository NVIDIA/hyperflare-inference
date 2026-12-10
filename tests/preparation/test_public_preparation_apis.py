# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU unit tests for public preparation API helpers consumed by external model recipes."""

from types import SimpleNamespace

import pytest

from ignition.preparation import compile_pool, core_storage, execution, host_memory, peer_storage, runtime_core, tuning


def test_preparation_session_auxiliary_streams_clear_owners_and_indexer_cap():
    session = object.__new__(tuning.RecordedPreparationSession)
    session._benchmark_resources = {"k": object()}
    session._finalizers = [lambda: None]
    session._recorded_requests = {"r": object()}

    assert session.indexer_bench_cap_bytes is None
    session.set_indexer_bench_cap_bytes(512 << 20)
    assert session.indexer_bench_cap_bytes == 512 << 20
    session.set_indexer_bench_cap_bytes(None)
    assert session.indexer_bench_cap_bytes is None
    with pytest.raises(ValueError, match="indexer_bench_cap_bytes"):
        session.set_indexer_bench_cap_bytes(-1)
    with pytest.raises(ValueError, match="indexer_bench_cap_bytes"):
        session.set_indexer_bench_cap_bytes(True)

    s1, s2 = SimpleNamespace(cuda_stream=101), SimpleNamespace(cuda_stream=202)
    session.add_auxiliary_streams([s1, None, s2, s1])
    assert session._extra_auxiliary_streams == [s1, s2]
    s3 = SimpleNamespace(cuda_stream=303)
    session.add_auxiliary_streams(s3)
    assert session._extra_auxiliary_streams == [s1, s2, s3]

    session.clear_tuning_owners()
    assert session._benchmark_resources == {}
    assert session._finalizers == []
    assert session._recorded_requests == {}


def test_tuning_growth_bytes_override_scopes_and_restores_on_exception(monkeypatch):
    import torch

    baseline = host_memory._TUNING_GROWTH_BYTES
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda dev: SimpleNamespace(is_integrated=False))
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda dev: (2 << 30, 24 << 30))

    with host_memory.tuning_growth_bytes_override(None):
        assert host_memory._TUNING_GROWTH_BYTES == baseline

    with host_memory.tuning_growth_bytes_override(256 << 20):
        assert host_memory._TUNING_GROWTH_BYTES == 256 << 20
        assert host_memory.candidate_scratch_limit("cuda:0") == (2 << 30) - (256 << 20)
        workers, race = host_memory.tuning_limits("cuda:0", 0)
        assert workers == 0
        assert race == ((2 << 30) - (256 << 20)) // 4
    assert host_memory._TUNING_GROWTH_BYTES == baseline

    with pytest.raises(RuntimeError, match="boom"):
        with host_memory.tuning_growth_bytes_override(128 << 20):
            assert host_memory._TUNING_GROWTH_BYTES == 128 << 20
            raise RuntimeError("boom")
    assert host_memory._TUNING_GROWTH_BYTES == baseline

    with pytest.raises(ValueError, match="tuning_growth_bytes_override"):
        with host_memory.tuning_growth_bytes_override(-1):
            pass


def test_worker_device_bytes_override_scopes_and_restores_on_exception(monkeypatch):
    import torch

    baseline = compile_pool._DISCRETE_WORKER_DEVICE_BYTES
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda dev: SimpleNamespace(is_integrated=False))
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda dev: (4 << 30, 24 << 30))
    monkeypatch.setattr(host_memory, "available_bytes", lambda: 128 << 30)

    with compile_pool.worker_device_bytes_override(None):
        assert compile_pool._DISCRETE_WORKER_DEVICE_BYTES == baseline

    with compile_pool.worker_device_bytes_override(512 << 20):
        assert compile_pool._DISCRETE_WORKER_DEVICE_BYTES == 512 << 20
        resources = compile_pool.compiler_resources("cuda:0", compile_workers=4)
        assert resources.device_bytes == 512 << 20
    assert compile_pool._DISCRETE_WORKER_DEVICE_BYTES == baseline

    with pytest.raises(RuntimeError, match="boom"):
        with compile_pool.worker_device_bytes_override(256 << 20):
            assert compile_pool._DISCRETE_WORKER_DEVICE_BYTES == 256 << 20
            raise RuntimeError("boom")
    assert compile_pool._DISCRETE_WORKER_DEVICE_BYTES == baseline

    with pytest.raises(ValueError, match="worker_device_bytes_override"):
        with compile_pool.worker_device_bytes_override(0):
            pass


def test_host_vmm_properties_on_regions_and_core_storage():
    vmm_region = object.__new__(core_storage.HostVmmRegion)
    host_region = object.__new__(core_storage.HostRegion)
    assert vmm_region.host_vmm is True
    assert host_region.host_vmm is False
    with pytest.raises(AttributeError):
        vmm_region.host_vmm = False  # type: ignore[misc]

    storage = object.__new__(core_storage.CoreStorage)
    storage._host_vmm = True
    assert storage.host_vmm is True
    storage._host_vmm = False
    assert storage.host_vmm is False


def test_cuda_byte_buffer_view_public_export():
    assert peer_storage.CudaByteBufferView is peer_storage._CudaByteBufferView
    view = peer_storage.CudaByteBufferView(0x12340000, 4096)
    assert view.__cuda_array_interface__ == {
        "shape": (4096,),
        "typestr": "|u1",
        "data": (0x12340000, False),
        "version": 3,
    }


def test_graph_instantiation_flags_helpers_and_export_integration():
    graph = SimpleNamespace(raw_cuda_graph=lambda: 0xDEAD)
    assert execution.graph_instantiation_flags(graph) == 0

    flags = runtime_core.CUDA_GRAPH_INSTANTIATE_FLAG_USE_NODE_PRIORITY
    execution.set_graph_instantiation_flags(graph, flags)
    assert execution.graph_instantiation_flags(graph) == flags
    exported = runtime_core._graphs({"decode": graph})
    assert exported == [{"name": "decode", "graph": 0xDEAD, "instantiate_flags": flags}]

    execution.set_graph_instantiation_flags(graph, 0)
    assert execution.graph_instantiation_flags(graph) == 0

    with pytest.raises(ValueError, match="graph instantiation flags"):
        execution.set_graph_instantiation_flags(graph, 4)
    with pytest.raises(ValueError, match="graph instantiation flags"):
        execution.set_graph_instantiation_flags(graph, -1)
    with pytest.raises(ValueError, match="graph instantiation flags"):
        execution.set_graph_instantiation_flags(graph, True)
