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

    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda dev: SimpleNamespace(is_integrated=False))
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda dev: (2 << 30, 24 << 30))

    baseline_scratch = host_memory.candidate_scratch_limit("cuda:0")
    with host_memory.tuning_growth_bytes_override(None):
        assert host_memory.candidate_scratch_limit("cuda:0") == baseline_scratch

    with host_memory.tuning_growth_bytes_override(256 << 20):
        assert host_memory.candidate_scratch_limit("cuda:0") == (2 << 30) - (256 << 20)
        workers, race = host_memory.tuning_limits("cuda:0", 0)
        assert workers == 0
        assert race == ((2 << 30) - (256 << 20)) // 4
    assert host_memory.candidate_scratch_limit("cuda:0") == baseline_scratch

    with pytest.raises(RuntimeError, match="boom"):
        with host_memory.tuning_growth_bytes_override(128 << 20):
            assert host_memory.candidate_scratch_limit("cuda:0") == (2 << 30) - (128 << 20)
            raise RuntimeError("boom")
    assert host_memory.candidate_scratch_limit("cuda:0") == baseline_scratch

    with pytest.raises(ValueError, match="tuning_growth_bytes_override"):
        with host_memory.tuning_growth_bytes_override(-1):
            pass


def test_worker_device_bytes_override_scopes_and_restores_on_exception(monkeypatch):
    import torch

    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda dev: SimpleNamespace(is_integrated=False))
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda dev: (4 << 30, 24 << 30))
    monkeypatch.setattr(host_memory, "available_bytes", lambda: 128 << 30)

    baseline = compile_pool.compiler_resources("cuda:0", compile_workers=4).device_bytes
    with compile_pool.worker_device_bytes_override(None):
        assert compile_pool.compiler_resources("cuda:0", compile_workers=4).device_bytes == baseline

    with compile_pool.worker_device_bytes_override(512 << 20):
        resources = compile_pool.compiler_resources("cuda:0", compile_workers=4)
        assert resources.device_bytes == 512 << 20
    assert compile_pool.compiler_resources("cuda:0", compile_workers=4).device_bytes == baseline

    with pytest.raises(RuntimeError, match="boom"):
        with compile_pool.worker_device_bytes_override(256 << 20):
            assert compile_pool.compiler_resources("cuda:0", compile_workers=4).device_bytes == 256 << 20
            raise RuntimeError("boom")
    assert compile_pool.compiler_resources("cuda:0", compile_workers=4).device_bytes == baseline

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


def test_write_sidecars_validates_filenames_and_writes_json(tmp_path):
    import json
    from ignition.preparation import model_core

    entry = tmp_path / "entry"
    entry.mkdir()
    result = SimpleNamespace(entry_path=entry)
    notes = []
    model_core._write_sidecars(
        SimpleNamespace(package_sidecars={"meta.json": {"b": 2, "a": 1}}),
        result,
        notes.append,
    )
    assert json.loads((entry / "meta.json").read_text()) == {"a": 1, "b": 2}
    assert len(notes) == 1

    for bad_name in ("", ".", "..", "model.safetensors", "../escape.json", "sub/a.json", "sub\\a.json"):
        with pytest.raises(ValueError, match="invalid sidecar filename"):
            model_core._write_sidecars(
                SimpleNamespace(package_sidecars={bad_name: {"k": 1}}),
                result,
                None,
            )


def test_direct_layout_terminal_prefill_window_matches_helios_without_128_cap():
    from ignition.direct.scheduler import Layout

    layout = object.__new__(Layout)
    object.__setattr__(
        layout,
        "graphs",
        {
            ("prefill", 1, 64): None,
            ("prefill", 1, 256): None,
            ("prefill", 1, 512): None,
            ("terminal_prefill", 1, 512): None,
        },
    )
    assert layout.terminal_prefill_window == 256


def test_tuning_growth_bytes_override_reaches_recorded_preparation_session(monkeypatch):
    import torch
    from ignition.preparation import host_memory, tuning

    seen_scratch_growth = []
    seen_limits_growth = []
    real_scratch = host_memory.candidate_scratch_limit
    real_limits = host_memory.tuning_limits

    def spy_scratch(*args, **kwargs):
        seen_scratch_growth.append((kwargs.get("tuning_growth_bytes"), host_memory._default_tuning_growth_bytes()))
        return real_scratch(*args, **kwargs)

    def spy_limits(*args, **kwargs):
        seen_limits_growth.append((kwargs.get("tuning_growth_bytes"), host_memory._default_tuning_growth_bytes()))
        return real_limits(*args, **kwargs)

    class _StopAfterLimits(Exception):
        pass

    monkeypatch.setattr(tuning, "candidate_scratch_limit", spy_scratch)
    monkeypatch.setattr(tuning, "tuning_limits", spy_limits)
    monkeypatch.setattr(tuning, "release_unused", lambda: None)
    monkeypatch.setattr(tuning, "declaration_key", lambda plan: "decl")
    monkeypatch.setattr(tuning, "_scratch_binding_key", lambda req: "bind")
    monkeypatch.setattr(
        tuning.MemoryRequirements,
        "sequential",
        staticmethod(lambda vals: SimpleNamespace(scratch_nbytes=64 << 20, pending_persistent_nbytes=0)),
    )
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda device: SimpleNamespace(is_integrated=False))
    monkeypatch.setattr(host_memory, "device_memory_info", lambda device: (1200 << 20, 24 << 30))
    monkeypatch.setattr(host_memory, "available_bytes", lambda: 64 << 30)

    session = object.__new__(tuning.RecordedPreparationSession)
    session.autotune = True
    session._coordinator = None
    session._replica_coordinator = None
    session.tuning_replica = None
    session.device = SimpleNamespace(ordinal=0)
    session.headroom_bytes = 512 << 20
    session.requested_compile_workers = None
    session.compile_workers = 0
    session.race_budget = None
    session._tune_status = "collecting"
    session._scratch_arena = SimpleNamespace(
        nbytes=0,
        parallel_nbytes=lambda fn: 0,
        reserve=lambda n: None,
    )
    req = SimpleNamespace(plan=object(), dependencies=())
    session._recorded_requests = {"req": req}
    session._require_collecting = lambda: None
    session.is_cancelled = lambda: False
    session.candidate_memory_envelope = lambda reqs: SimpleNamespace(scratch_nbytes=64 << 20, pending_persistent_nbytes=0)
    session.configure_scratch_limit = lambda limit: setattr(session, "_configured_limit", limit)
    session.configure_compile_workers = lambda workers: None
    session._jobs = lambda reqs: (_ for _ in ()).throw(_StopAfterLimits())
    session._restore_benchmark_state = lambda: None
    session._clear_tuning_owners = lambda: None
    session._benchmark_resources = {}
    session._benchmark_restorers = []
    session._finalizers = []

    assert not hasattr(host_memory, "_TUNING_GROWTH_BYTES")
    # With 1200 MiB free and 512 MiB headroom, default 1024 MiB growth yields usable < 0 (MemoryError),
    # whereas tuning_growth_bytes_override(128 MiB) must flow through BOTH _reserve_scratch and tune().
    with host_memory.tuning_growth_bytes_override(128 << 20):
        with pytest.raises(_StopAfterLimits):
            session.tune()
    assert seen_scratch_growth == [(None, 128 << 20)]
    assert seen_limits_growth == [(None, 128 << 20)]
    assert session._configured_limit == (1200 - 512 - 128) << 20
    assert session.race_budget == ((1200 - 512 - 128) << 20) // 4


def test_worker_device_bytes_override_uses_sized_discrete_headroom_clamp(monkeypatch):
    import torch
    from ignition.preparation import compile_pool, host_memory

    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda device: SimpleNamespace(is_integrated=False))
    monkeypatch.setattr(compile_pool, "device_memory_info", lambda device: (2 << 30, 96 << 30))
    monkeypatch.setattr(host_memory, "available_bytes", lambda: 128 << 30)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)

    explicit = compile_pool.compiler_resources(
        "cuda:0",
        headroom_bytes=2 << 30,
        compile_workers=8,
        forward_worker_device_bytes=512 << 20,
    )
    with compile_pool.worker_device_bytes_override(512 << 20):
        scoped = compile_pool.compiler_resources(
            "cuda:0",
            headroom_bytes=2 << 30,
            compile_workers=8,
        )
    # Both paths clamp discrete headroom to 256 MiB -> (2048 - 256) // 512 == 3 workers.
    assert explicit.capacity == 3
    assert scoped.capacity == explicit.capacity


def test_logprobs_tile_group_scales_with_batch_and_avoids_static_range():
    import inspect
    from ignition.components import logprobs

    # Single-request decode (batch=1, width=1, 256 tiles) must keep tile_group=1 to saturate SMs.
    assert logprobs._tile_group_size(1, 1, 256) == 1
    assert logprobs._tile_group_size(2, 1, 256) == 1
    assert logprobs._tile_group_size(4, 1, 256) == 2
    assert logprobs._tile_group_size(32, 1, 256) == 16
    assert logprobs._tile_group_size(1, 64, 256) == 16
    assert "static_range" not in inspect.getsource(logprobs._statistics.fn)
    assert "static_range" not in inspect.getsource(logprobs._candidates.fn)


def test_sharded_tuning_results_and_replica_authorization_honor_preference():
    from ignition.preparation.collectives import _tuning_results
    from ignition.preparation.scratch_preference import ScratchPreference
    from ignition.preparation.tuning_replicas import authorization

    fast_big = SimpleNamespace(key="k", assignment="fast", candidate_index=0, latency_us=100.0, scratch_nbytes=200 << 20)
    near_small = SimpleNamespace(key="k", assignment="lean", candidate_index=1, latency_us=101.0, scratch_nbytes=150 << 20)
    pref = ScratchPreference(tolerance=0.02, min_saving_bytes=16 << 20)

    # preference=None picks strictly fastest; explicit ScratchPreference picks leaner candidate within tolerance.
    assert _tuning_results([fast_big, near_small], preference=None) == (fast_big,)
    assert _tuning_results([fast_big, near_small], preference=pref) == (near_small,)

    states = [
        (False, (), None, None, (fast_big,), None),
        (False, (), None, None, (near_small,), None),
    ]
    assert authorization(states, replica=0, rank=0, tensor_parallel=1, ranks=(0,), preference=None) == {"tuning": fast_big}
    assert authorization(states, replica=0, rank=0, tensor_parallel=1, ranks=(0,), preference=pref) == {"tuning": near_small}


def test_peer_slab_frees_device_ptr_when_ipc_export_or_gather_fails(monkeypatch):
    import torch.distributed as dist
    from ignition.preparation.peer_storage import PeerSlab

    freed = []

    class FakePeerStorage:
        storage = None
        lib = None

        def cudaMalloc(self, nbytes):
            return 0xBEEF0000

        def cudaFree(self, ptr):
            freed.append(ptr)

        def cudaIpcGetMemHandleBytes(self, ptr):
            raise RuntimeError("ipc export failed")

    monkeypatch.setattr(dist, "get_rank", lambda group=None: 0)
    monkeypatch.setattr(dist, "get_world_size", lambda group=None: 2)
    with pytest.raises(RuntimeError, match="ipc export failed"):
        PeerSlab(FakePeerStorage(), object(), 4096, zero_init=False)
    assert freed == [0xBEEF0000]

