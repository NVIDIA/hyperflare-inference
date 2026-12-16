# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Export-time graph-pool partitioning, independent priming, and disposable-scratch candidates."""

from __future__ import annotations

from contextlib import contextmanager, nullcontext
from types import SimpleNamespace

import pytest
import torch

from ignition.preparation import capture, memory_inventory, runtime_core
from ignition.preparation.core_storage import CoreStorage, Mapping


def _make_fake_storage(*, with_prefill_factory=True):
    pool_calls = []

    class _FakeMemPool:
        def __init__(self, pid):
            self.id = pid

    storage = SimpleNamespace(
        device=0,
        rank=0,
        world=1,
        local_ranks=1,
        granularity=2 << 20,
        integrated=False,
        EXTERNAL_FLOOR=CoreStorage.EXTERNAL_FLOOR,
        error=None,
        pool=_FakeMemPool((0, 1)),
        graph_pool=_FakeMemPool((0, 2)),
        _preparation_pools={(0, 1)},
        _warmup_pool=None,
        _prefill_graph_pool=None,
        _cublas_workspace_pool=None,
        _retained_pool=None,
        _retention_pool=None,
        _retention_scope=False,
        transient=nullcontext,
        retain_transient_backing=nullcontext,
        dynamic_regions=[],
        persistent_regions=[],
        host_regions=[],
        transports=[],
        peer_storage=None,
        numeric_storage=SimpleNamespace(ranges=lambda: []),
        mappings={},
        unused_ranges=lambda *, snapshot=None: [],
    )
    if with_prefill_factory:
        def prefill_graph_pool():
            if storage._prefill_graph_pool is None:
                pool_calls.append("prefill_graph_pool")
                storage._prefill_graph_pool = _FakeMemPool((0, 3))
            return storage._prefill_graph_pool

        storage.prefill_graph_pool = prefill_graph_pool

    def cublas_workspace_pool():
        if storage._cublas_workspace_pool is None:
            storage._cublas_workspace_pool = _FakeMemPool((0, 4))
            storage._preparation_pools.add((0, 4))
        return storage._cublas_workspace_pool

    def warmup_pool():
        if storage._warmup_pool is None:
            storage._warmup_pool = _FakeMemPool((0, 5))
            storage._preparation_pools.add((0, 5))
        return storage._warmup_pool

    storage.cublas_workspace_pool = cublas_workspace_pool
    storage.warmup_pool = warmup_pool
    return storage, pool_calls


def _patch_cpu_capture(monkeypatch, *, recorded_pools, prime_allocs=None):
    stream = SimpleNamespace(cuda_stream=101, wait_stream=lambda other: None, synchronize=lambda: None)
    active_pool = [None]

    class _FakeGraph:
        def __init__(self, keep_graph=False):
            self._keep_graph = keep_graph
            self.captured_pool = None

        def reset(self):
            return None

        def replay(self):
            return None

        def instantiate(self):
            return None

        def raw_cuda_graph(self):
            return 11

        def raw_cuda_graph_exec(self):
            return 22

        def pools(self):
            pid = capture._pool_id(self.captured_pool)
            return [] if pid is None else [pid]

        def retain_object(self, obj, *, synchronize_before_release=False):
            self.retained = (obj, synchronize_before_release)

    @contextmanager
    def fake_graph(graph, *, pool=None, stream=None):
        graph.captured_pool = pool
        active_pool[0] = pool
        recorded_pools.append(pool)
        try:
            yield
        finally:
            active_pool[0] = None

    monkeypatch.setattr(torch.cuda, "CUDAGraph", _FakeGraph)
    monkeypatch.setattr(torch.cuda, "graph", fake_graph)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device=None: stream)
    monkeypatch.setattr(torch.cuda, "stream", lambda s: nullcontext())
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device=None: None)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device=None: (1 << 30, 2 << 30))
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda device=None: 0)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda device=None: 0)
    monkeypatch.setattr(capture, "_warmup_stream", lambda device: stream)
    monkeypatch.setattr(capture, "_seed_warmup_workspaces", lambda *args, **kwargs: None)
    monkeypatch.setattr(capture, "_seed_auxiliary_workspaces", lambda *args, **kwargs: None)
    monkeypatch.setattr(capture, "_seed_capture_cublas_workspaces", lambda *args, **kwargs: None)
    monkeypatch.setattr(capture, "_clear_warmup_cublas_workspaces", lambda *args, **kwargs: True)
    monkeypatch.setattr(capture, "_cuda_memory_snapshot", lambda device: [])
    monkeypatch.setattr(capture, "_track_capture_min_compute_sms", lambda: nullcontext({}))
    monkeypatch.setattr(capture, "_track_capture_cooperative_policies", lambda: nullcontext({}))
    monkeypatch.setattr(
        capture,
        "_track_capture_grammar_delivery",
        lambda: nullcontext(
            SimpleNamespace(
                freeze=lambda: SimpleNamespace(published_mailboxes=(), waited_events=())
            )
        ),
    )
    if prime_allocs is not None:
        real_empty = torch.empty

        def tracking_empty(size, *args, **kwargs):
            if active_pool[0] is not None and kwargs.get("dtype") is torch.uint8:
                prime_allocs.append((active_pool[0], int(size[0])))
                return real_empty((1,), dtype=torch.uint8, device="cpu")
            return real_empty(size, *args, **kwargs)

        monkeypatch.setattr(torch, "empty", tracking_empty)
    return stream


def test_core_storage_prefill_graph_pool_is_lazy_and_excluded_from_preparation_pools(monkeypatch):
    created = []

    class _FakeMemPool:
        def __init__(self, allocator):
            created.append(allocator)
            self.id = (0, 400 + len(created))

    monkeypatch.setattr(torch.cuda, "MemPool", _FakeMemPool)
    storage = CoreStorage.__new__(CoreStorage)
    storage.device = 0
    storage._allocator = SimpleNamespace(allocator=lambda: "core-allocator")
    storage._prefill_graph_pool = None
    storage._preparation_pools = {(0, 1)}
    storage._weight_arenas = []

    assert storage._prefill_graph_pool is None
    first = storage.prefill_graph_pool()
    second = storage.prefill_graph_pool()
    assert first is second
    assert created == ["core-allocator"]
    assert first.id not in storage._preparation_pools

    # unused_ranges() must ignore inactive blocks inside _prefill_graph_pool.
    snapshot = [
        {
            "device": 0,
            "segment_pool_id": first.id,
            "blocks": [{"address": 0x1000, "size": 4096, "requested_size": 0, "state": "inactive"}],
        }
    ]
    assert storage.unused_ranges(snapshot=snapshot) == []


def test_capture_forwards_supports_single_pool_opt_out(monkeypatch):
    recorded_pools = []
    prime_allocs = []
    stream = _patch_cpu_capture(monkeypatch, recorded_pools=recorded_pools, prime_allocs=prime_allocs)
    storage, pool_calls = _make_fake_storage()

    class _FakeCompiledForward:
        def __init__(self, sizes, carry):
            self.capture_allocation_sizes = sizes
            self.carry_allocation_bytes = carry
            self.cache_hit = True

        def prepare_capture(self):
            return 0

        def retire_after_capture(self):
            return None

        def __call__(self):
            return None

    fake_compiled = {
        "prefill": _FakeCompiledForward((800 << 20,), 32 << 20),
        "decode": _FakeCompiledForward((128 << 20,), 4 << 20),
        "vision": _FakeCompiledForward((256 << 20,), 16 << 20),
    }

    class _FakeForwardCache:
        def __init__(self, **kwargs):
            pass

        def prepare_many(self, forwards, signatures, **kwargs):
            return {name: fake_compiled[name] for name in forwards}

    monkeypatch.setattr(capture, "ForwardCache", _FakeForwardCache)
    functions = {name: (lambda: None) for name in fake_compiled}
    signatures = {name: SimpleNamespace(kind=name) for name in fake_compiled}

    graphs, _ = capture.capture_forwards(
        functions,
        signatures,
        session=SimpleNamespace(capture=nullcontext, namespace=SimpleNamespace(to_dict=lambda: {}), autotune=False),
        device="cpu",
        stream=stream,
        pool=storage.graph_pool.id,
        compile_decoder=True,
        warmup_storage=storage,
        split_phase_pools=False,
    )
    assert pool_calls == []
    assert storage._prefill_graph_pool is None
    assert all(graphs[name].captured_pool == storage.graph_pool.id for name in fake_compiled)
    # Single shared pool is primed once using the catalog-wide maxima (trim_cublas omits aux).
    assert prime_allocs == [
        (storage.graph_pool.id, 800 << 20),
        (storage.graph_pool.id, 32 << 20),
    ]

    # Default capture_forwards() splits mixed catalogs into graph_pool + prefill_graph_pool.
    split_storage, split_pool_calls = _make_fake_storage()
    split_graphs, _ = capture.capture_forwards(
        functions,
        signatures,
        session=SimpleNamespace(capture=nullcontext, namespace=SimpleNamespace(to_dict=lambda: {}), autotune=False),
        device="cpu",
        stream=stream,
        pool=split_storage.graph_pool.id,
        compile_decoder=True,
        warmup_storage=split_storage,
    )
    assert split_pool_calls == ["prefill_graph_pool"]
    assert split_storage._prefill_graph_pool is not None
    assert split_graphs["decode"].captured_pool == split_storage.graph_pool.id
    assert split_graphs["prefill"].captured_pool == split_storage._prefill_graph_pool.id
    assert split_graphs["vision"].captured_pool == split_storage._prefill_graph_pool.id


@pytest.mark.parametrize("pass_pool_id", [False, True])
def test_capture_forwards_partitions_all_graph_kinds_between_resident_and_prefill_pools(
    monkeypatch, pass_pool_id
):
    recorded_pools = []
    stream = _patch_cpu_capture(monkeypatch, recorded_pools=recorded_pools)
    storage, pool_calls = _make_fake_storage()

    resident_kinds = (
        "init",
        "restore",
        "snapshot",
        "decode",
        "speculative",
        "resume",
        "diffusion_denoise",
        "diffusion_decode",
        "unknown_custom_kind",
    )
    phase_exclusive_kinds = (
        "prefill",
        "terminal_prefill",
        "scored_prefill",
        "mixed",
        "vision",
        "audio_encode",
        "diffusion_encode",
    )
    from ignition.preparation import runtime_core_pb2

    proto_graph_kinds = {
        name.lower()
        for name, number in runtime_core_pb2.GraphOperation.items()
        if number != runtime_core_pb2.GRAPH_OPERATION_UNSPECIFIED
    }
    assert set(resident_kinds).isdisjoint(phase_exclusive_kinds)
    assert (
        (set(resident_kinds) - {"unknown_custom_kind"}) | set(phase_exclusive_kinds)
    ) == proto_graph_kinds
    all_kinds = resident_kinds + phase_exclusive_kinds
    functions = {kind: (lambda: None) for kind in all_kinds}
    signatures = {kind: SimpleNamespace(kind=kind) for kind in all_kinds}
    pool_arg = storage.graph_pool.id if pass_pool_id else storage.graph_pool

    graphs, _ = capture.capture_forwards(
        functions,
        signatures,
        session=SimpleNamespace(capture=nullcontext),
        device="cpu",
        stream=stream,
        pool=pool_arg,
        compile_decoder=False,
        warmup_storage=storage,
        split_phase_pools=True,
    )
    assert pool_calls == ["prefill_graph_pool"]
    expected_resident = storage.graph_pool.id if pass_pool_id else storage.graph_pool
    expected_prefill = (
        storage._prefill_graph_pool.id if pass_pool_id else storage._prefill_graph_pool
    )
    for kind in resident_kinds:
        assert graphs[kind].captured_pool == expected_resident, kind
    for kind in phase_exclusive_kinds:
        assert graphs[kind].captured_pool == expected_prefill, kind

    # A follow-up split capture targeting only a phase-exclusive graph reuses the
    # already-created _prefill_graph_pool rather than contaminating graph_pool.
    followup, _ = capture.capture_forwards(
        functions,
        signatures,
        session=SimpleNamespace(capture=nullcontext),
        device="cpu",
        stream=stream,
        pool=pool_arg,
        compile_decoder=False,
        warmup_storage=storage,
        capture_names=("vision",),
        split_phase_pools=True,
    )
    assert followup["vision"].captured_pool == expected_prefill

    # A minimal ("decode", "audio_encode") catalog must create prefill_graph_pool()
    # and route audio_encode away from the decode-resident graph_pool.
    audio_storage, audio_pool_calls = _make_fake_storage()
    audio_pool_arg = audio_storage.graph_pool.id if pass_pool_id else audio_storage.graph_pool
    audio_graphs, _ = capture.capture_forwards(
        {"decode": (lambda: None), "audio_encode": (lambda: None)},
        {
            "decode": SimpleNamespace(kind="decode"),
            "audio_encode": SimpleNamespace(kind="audio_encode"),
        },
        session=SimpleNamespace(capture=nullcontext),
        device="cpu",
        stream=stream,
        pool=audio_pool_arg,
        compile_decoder=False,
        warmup_storage=audio_storage,
        split_phase_pools=True,
    )
    assert audio_pool_calls == ["prefill_graph_pool"]
    assert audio_graphs["decode"].captured_pool == (
        audio_storage.graph_pool.id if pass_pool_id else audio_storage.graph_pool
    )
    assert audio_graphs["audio_encode"].captured_pool == (
        audio_storage._prefill_graph_pool.id if pass_pool_id else audio_storage._prefill_graph_pool
    )


@pytest.mark.parametrize(
    ("kinds", "custom_pool"),
    [
        (("decode", "speculative"), False),
        (("prefill", "vision"), False),
        (("decode", "prefill"), True),
    ],
)
def test_capture_forwards_does_not_split_single_kind_or_non_graph_pool(
    monkeypatch, kinds, custom_pool
):
    recorded_pools = []
    stream = _patch_cpu_capture(monkeypatch, recorded_pools=recorded_pools)
    storage, pool_calls = _make_fake_storage()
    pool_arg = (0, 999) if custom_pool else storage.graph_pool.id
    functions = {kind: (lambda: None) for kind in kinds}
    signatures = {kind: SimpleNamespace(kind=kind) for kind in kinds}

    graphs, _ = capture.capture_forwards(
        functions,
        signatures,
        session=SimpleNamespace(capture=nullcontext),
        device="cpu",
        stream=stream,
        pool=pool_arg,
        compile_decoder=False,
        warmup_storage=storage,
        split_phase_pools=True,
    )
    assert pool_calls == []
    assert storage._prefill_graph_pool is None
    assert all(graphs[kind].captured_pool == pool_arg for kind in kinds)


def test_capture_forwards_primes_resident_and_prefill_pools_independently(monkeypatch):
    recorded_pools = []
    prime_allocs = []
    stream = _patch_cpu_capture(monkeypatch, recorded_pools=recorded_pools, prime_allocs=prime_allocs)
    storage, _ = _make_fake_storage()

    class _FakeCompiledForward:
        def __init__(self, sizes, carry):
            self.capture_allocation_sizes = sizes
            self.carry_allocation_bytes = carry
            self.cache_hit = True

        def prepare_capture(self):
            return 0

        def retire_after_capture(self):
            return None

        def __call__(self):
            return None

    fake_compiled = {
        "prefill_4096": _FakeCompiledForward((800 << 20,), 32 << 20),
        "prefill_1024": _FakeCompiledForward((256 << 20,), 16 << 20),
        "decode_b4": _FakeCompiledForward((128 << 20,), 4 << 20),
        "decode_b1": _FakeCompiledForward((48 << 20,), 2 << 20),
    }

    class _FakeForwardCache:
        def __init__(self, **kwargs):
            pass

        def prepare_many(self, forwards, signatures, **kwargs):
            return {name: fake_compiled[name] for name in forwards}

    monkeypatch.setattr(capture, "ForwardCache", _FakeForwardCache)
    functions = {name: (lambda: None) for name in fake_compiled}
    signatures = {
        "prefill_4096": SimpleNamespace(kind="prefill"),
        "prefill_1024": SimpleNamespace(kind="terminal_prefill"),
        "decode_b4": SimpleNamespace(kind="decode"),
        "decode_b1": SimpleNamespace(kind="speculative"),
    }

    capture.capture_forwards(
        functions,
        signatures,
        session=SimpleNamespace(capture=nullcontext, namespace=SimpleNamespace(to_dict=lambda: {}), autotune=False),
        device="cpu",
        stream=stream,
        pool=storage.graph_pool.id,
        compile_decoder=True,
        warmup_storage=storage,
        split_phase_pools=True,
    )
    prefill_primes = [sz for pid, sz in prime_allocs if pid == storage._prefill_graph_pool.id]
    resident_primes = [sz for pid, sz in prime_allocs if pid == storage.graph_pool.id]
    # trim_cublas omits the obsolete 32 MiB aux segment and raises (1 MiB, 10 MiB) carries to 10 MiB.
    assert prefill_primes == [800 << 20, 32 << 20]
    assert resident_primes == [128 << 20, 10 << 20]

    # When only prefill is staged and decode is unstaged, resident pool receives zero primes.
    prime_allocs.clear()
    fake_compiled["decode_b4"] = _FakeCompiledForward((128 << 20,), 0)
    fake_compiled["decode_b1"] = _FakeCompiledForward((48 << 20,), 0)
    capture.capture_forwards(
        functions,
        signatures,
        session=SimpleNamespace(capture=nullcontext, namespace=SimpleNamespace(to_dict=lambda: {}), autotune=False),
        device="cpu",
        stream=stream,
        pool=storage.graph_pool.id,
        compile_decoder=True,
        warmup_storage=storage,
        split_phase_pools=True,
    )
    assert [sz for pid, sz in prime_allocs if pid == storage._prefill_graph_pool.id] == [
        800 << 20,
        32 << 20,
    ]
    assert [sz for pid, sz in prime_allocs if pid == storage.graph_pool.id] == []


def test_prefill_graph_pool_is_tracked_across_capture_record_export_and_inventory(monkeypatch):
    storage, _ = _make_fake_storage()
    prefill_pool = storage.prefill_graph_pool()
    ws_pool = storage.cublas_workspace_pool()

    assert capture._should_trim_cublas_workspaces(storage, storage.graph_pool)
    assert capture._should_trim_cublas_workspaces(storage, prefill_pool)
    assert capture._should_trim_cublas_workspaces(storage, prefill_pool.id)
    allowed = capture._allowed_cublas_scan_pools(storage, storage.graph_pool)
    assert storage.graph_pool.id in allowed
    assert prefill_pool.id in allowed
    assert ws_pool.id in allowed

    # _has_live_captured_workspaces returns True symmetrically when either _prefill_graph_pool
    # or graph_pool holds segments while capturing into the other pool.
    snapshot = [
        {"device": 0, "segment_pool_id": prefill_pool.id, "address": 0x8000_0000, "total_size": 2 << 20, "blocks": []}
    ]
    assert capture._has_live_captured_workspaces("cuda:0", storage.graph_pool, storage, snapshot=snapshot)
    graph_only_snapshot = [
        {"device": 0, "segment_pool_id": storage.graph_pool.id, "address": 0x7000_0000, "total_size": 2 << 20, "blocks": []}
    ]
    assert capture._has_live_captured_workspaces("cuda:0", prefill_pool, storage, snapshot=graph_only_snapshot)

    # record_export_graph accepts graphs using _prefill_graph_pool and retains it.
    retained = []

    class _FakeGraph:
        def raw_cuda_graph(self):
            return 11

        def raw_cuda_graph_exec(self):
            return 22

        def pools(self):
            return [prefill_pool.id]

        def retain_object(self, obj, *, synchronize_before_release=False):
            retained.append((obj, synchronize_before_release))

        def instantiate(self):
            return None

    monkeypatch.setattr(runtime_core, "_validated_executable_instantiation_flags", lambda graph: 0)
    runtime_core.record_export_graph(_FakeGraph(), storage, owners=("fn",))
    retained_pools = retained[0][0][0]
    assert prefill_pool in retained_pools
    assert storage.graph_pool in retained_pools

    # summarize_cuda_segments classifies both graph_pool and _prefill_graph_pool as graph capture pools.
    raw_segments = [
        {
            "device": 0,
            "address": 0x1000_0000,
            "total_size": 2 << 20,
            "segment_pool_id": storage.graph_pool.id,
            "blocks": [{"address": 0x1000_0000, "size": 2 << 20, "requested_size": 0, "state": "inactive"}],
        },
        {
            "device": 0,
            "address": 0x2000_0000,
            "total_size": 4 << 20,
            "segment_pool_id": prefill_pool.id,
            "blocks": [{"address": 0x2000_0000, "size": 4 << 20, "requested_size": 0, "state": "inactive"}],
        },
        {
            "device": 0,
            "address": 0x3000_0000,
            "total_size": 2 << 20,
            "segment_pool_id": ws_pool.id,
            "blocks": [{"address": 0x3000_0000, "size": 2 << 20, "requested_size": 0, "state": "inactive"}],
        },
    ]
    seg_spans, gp_spans, slack_spans = memory_inventory.summarize_cuda_segments(
        raw_segments,
        device=0,
        graph_pool_id=storage.graph_pool.id,
        extra_graph_pool_ids=(prefill_pool.id,),
    )
    assert gp_spans == [(0x1000_0000, 0x1020_0000), (0x2000_0000, 0x2040_0000)]
    assert slack_spans == [(0x3000_0000, 0x3020_0000)]
    assert len(seg_spans) == 3


def test_export_model_marks_only_graph_pool_mappings_as_disposable_scratch_candidates(monkeypatch, tmp_path):
    import flare_heliopause

    storage, _ = _make_fake_storage()
    prefill_pool = storage.prefill_graph_pool()
    ws_pool = storage.cublas_workspace_pool()

    weights_addr = 0x8000_0000
    decode_pool_addr = 0x8100_0000
    prefill_pool_addr = 0x8200_0000
    ws_pool_addr = 0x8800_0000
    persistent_addr = 0x8A00_0000

    storage.persistent_regions = [SimpleNamespace(address=persistent_addr, nbytes=2 << 20)]
    storage.mappings = {
        weights_addr: Mapping(weights_addr, 2 << 20, "device"),
        decode_pool_addr: Mapping(decode_pool_addr, 2 << 20, "device"),
        prefill_pool_addr: Mapping(prefill_pool_addr, 4 << 20, "device"),
        ws_pool_addr: Mapping(ws_pool_addr, 2 << 20, "device"),
        persistent_addr: Mapping(persistent_addr, 2 << 20, "device"),
    }
    snapshot = [
        {
            "device": 0,
            "address": weights_addr,
            "total_size": 2 << 20,
            "segment_pool_id": storage.pool.id,
            "blocks": [],
        },
        {
            "device": 0,
            "address": decode_pool_addr,
            "total_size": 2 << 20,
            "segment_pool_id": storage.graph_pool.id,
            "blocks": [],
        },
        {
            "device": 0,
            "address": prefill_pool_addr,
            "total_size": 4 << 20,
            "segment_pool_id": prefill_pool.id,
            "blocks": [],
        },
        {
            "device": 0,
            "address": ws_pool_addr,
            "total_size": 2 << 20,
            "segment_pool_id": ws_pool.id,
            "blocks": [],
        },
    ]

    captured_request = {}

    def fake_capture(self, request, owners, recorder):
        captured_request.update(request)
        self.allocations = ()
        self.module_globals = []
        self.external = []
        self.export_counts = {"kernels": 0, "modules": 0, "cubin_bytes": 0}

    monkeypatch.setattr(flare_heliopause, "current_context", lambda: (1, 0))
    monkeypatch.setattr(flare_heliopause, "export_synchronize", lambda ctx, owners: None)
    monkeypatch.setattr(torch.cuda, "memory_snapshot", lambda include_traces=False: snapshot)
    monkeypatch.setattr(runtime_core.RuntimeCore, "_capture", fake_capture)
    monkeypatch.setattr(memory_inventory, "collect_inventory", lambda *args, **kwargs: {})

    prepared = SimpleNamespace(
        _consumed=False,
        export_zero_ranges=(),
        buffers={},
        graphs={},
        export_events={},
        server_config={},
        core_data=None,
        export_manifest=lambda: {"buffers": [], "graphs": []},
    )
    images = SimpleNamespace(allocations={}, native=None)

    runtime_core.export_model(prepared, images, storage, tmp_path / "core", options={}, bundle_only=True)

    allocs_by_addr = {a["address"]: a for a in captured_request["allocations"]}
    assert allocs_by_addr[decode_pool_addr]["disposable_scratch"] is True
    assert allocs_by_addr[prefill_pool_addr]["disposable_scratch"] is True
    assert allocs_by_addr[weights_addr]["disposable_scratch"] is False
    assert allocs_by_addr[ws_pool_addr]["disposable_scratch"] is False
    assert allocs_by_addr[persistent_addr]["disposable_scratch"] is False

    zero_addrs = {addr for addr, _ in captured_request["zero_ranges"]}
    assert {decode_pool_addr, prefill_pool_addr, ws_pool_addr} <= zero_addrs
    assert weights_addr not in zero_addrs


def test_runtime_core_pb2_allocation_disposable_scratch_tag_and_default():
    from ignition.preparation import runtime_core_pb2 as pb

    default_alloc = pb.Allocation(name="weights", nbytes=4096)
    assert default_alloc.disposable_scratch is False
    field = pb.Allocation.DESCRIPTOR.fields_by_name["disposable_scratch"]
    assert field.number == 10

    scratch_alloc = pb.Allocation(name="scratch", nbytes=4096, disposable_scratch=True)
    wire_bytes = scratch_alloc.SerializeToString()
    assert b"\x50\x01" in wire_bytes
    restored = pb.Allocation()
    restored.ParseFromString(wire_bytes)
    assert restored.disposable_scratch is True
