# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU-only unit tests for export-speed optimizations (forward retention, inventory, prefetch, tuning sync)."""

from __future__ import annotations

from contextlib import nullcontext
import inspect
from pathlib import Path
import pickle
from types import SimpleNamespace
import zlib

import pytest
import torch

from ignition.preparation import (
    aot,
    capture,
    collectives,
    device_binding,
    export_speed,
    host_memory,
    inductor_tuning,
    memory_inventory,
    rank_group,
    source_identity,
    tuning,
)


class _PicklableResult:
    """Top-level picklable result object for C4 serialization tests."""

    def __init__(self, *, frozen=False):
        self.inductor_post_grad_graph_str = "graph"
        self.cache_linemap = {}
        self._triton_bundle = None
        self.source_code = ""
        if frozen:
            self._flare_tuning_frozen = True


class _PicklableEntry:
    def __init__(self, result):
        self.compiled_fw = SimpleNamespace(result=result)

    def __call__(self):
        return None


class _FakeKernel:
    def __init__(self, cubin: bytes):
        self.cubin_raw = cubin
        self.metadata = SimpleNamespace(name="k")


class _FakeResult:
    def __init__(self, cfg: dict, cubin: bytes):
        self.config = SimpleNamespace(**cfg)
        self.kernel = _FakeKernel(cubin)
        self.precompile_output = None


# ---------------------------------------------------------------------------
# C1: Adaptive retain_compiled_forwards & zero-leak retirement
# ---------------------------------------------------------------------------


def test_c1_retain_compiled_forwards_auto_threshold(monkeypatch):
    monkeypatch.setattr(host_memory, "available_bytes", lambda: 64 << 30)
    assert export_speed.retain_compiled_forwards() is True

    monkeypatch.setattr(host_memory, "available_bytes", lambda: 16 << 30)
    assert export_speed.retain_compiled_forwards() is False


def test_c1_retain_compiled_forwards_agrees_across_ranks(monkeypatch):
    monkeypatch.setattr(host_memory, "available_bytes", lambda: 64 << 30)
    seen_groups = []

    def fake_min(value, group):
        seen_groups.append((value, group))
        return 24 << 30  # Peer rank has only 24 GiB available.

    monkeypatch.setattr(rank_group, "minimum_across_ranks", fake_min)
    coord = SimpleNamespace(group="fake-group")
    assert export_speed.retain_compiled_forwards(coordinator=coord) is False
    assert seen_groups == [(64 << 30, "fake-group")]


def test_c1_capture_forwards_retains_without_leaking_retired_forwards(monkeypatch):
    stream = SimpleNamespace(wait_stream=lambda value: None, synchronize=lambda: None)
    monkeypatch.setattr(capture, "_warmup_stream", lambda device: stream)
    monkeypatch.setattr(capture, "_seed_warmup_workspaces", lambda stream, device: None)
    monkeypatch.setattr(capture.torch.cuda, "current_stream", lambda device: stream)
    monkeypatch.setattr(capture.torch.cuda, "stream", lambda value: nullcontext())
    monkeypatch.setattr(capture.torch.cuda, "synchronize", lambda device: None)
    monkeypatch.setattr(capture.torch.cuda, "CUDAGraph", lambda: "graph")
    monkeypatch.setattr(capture.torch.cuda, "graph", lambda graph, **kwargs: nullcontext())
    monkeypatch.setattr(capture.torch.distributed, "is_initialized", lambda: False)
    monkeypatch.setattr(host_memory, "available_bytes", lambda: 64 << 30)

    retired = []
    seen_kwargs = []

    class RetainedForward:
        def __init__(self, name):
            self.name = name
            self.cache_hit = True
            self.capture_allocation_sizes = (16,)
            self.prepared = False

        def prepare_capture(self):
            self.prepared = True
            return 0

        def __call__(self):
            return None

        def retire_after_capture(self):
            retired.append(self.name)

    class FakeCache:
        def __init__(self, **kwargs):
            pass

        def prepare_many(self, funcs, sigs, **kwargs):
            seen_kwargs.append(dict(kwargs))
            return {name: RetainedForward(name) for name in funcs}

    monkeypatch.setattr(capture, "ForwardCache", FakeCache)
    monkeypatch.setattr(capture, "retain_compiled_forwards", lambda **kwargs: True)
    session = SimpleNamespace(namespace=SimpleNamespace(to_dict=lambda: {}), capture=nullcontext, autotune=False)
    sigs = {"a": SimpleNamespace(kind="decode"), "b": SimpleNamespace(kind="prefill")}
    graphs, compiled = capture.capture_forwards(
        {"a": lambda: None, "b": lambda: None},
        sigs,
        session=session,
        device="cuda:0",
        stream=stream,
        pool=None,
        retain_forwards=False,
    )
    assert set(graphs) == {"a", "b"}
    assert "stream" not in seen_kwargs[0]
    assert set(retired) == {"a", "b"}
    assert all(compiled[name].prepared for name in ("a", "b"))


def test_c1_bound_prepare_and_retire_clear_transient_references(monkeypatch):
    from torch._inductor.runtime.triton_heuristics import CachingAutotuner, StaticTritonCompileResult

    kernel = SimpleNamespace(cubin_raw=b"raw", _flare_cubin_sha256=(b"raw", b"digest"))
    res = object.__new__(StaticTritonCompileResult)
    res.kernel = kernel
    tuner = object.__new__(CachingAutotuner)
    tuner.compile_results = [res]

    def _run():
        return tuner

    graph = SimpleNamespace(_flare_graph=None, current_callable=_run)
    monkeypatch.setattr(inductor_tuning, "_kernel_globals", lambda g: {"k": tuner})
    backend = object.__new__(aot.StorageBackend)
    backend.artifact = SimpleNamespace(
        inner_fn=SimpleNamespace(compiled_fn=graph),
        _flare_graph=graph,
        _flare_serialization_owners=(),
    )
    backend._serialized_artifact = b"compressed"
    backend._serialized_source_path = Path("/tmp/example.bin")
    backend._execution_identity = ("src", "abc123")
    backend._bound = None
    backend.inputs = ()
    backend.invocations = ()

    def _sig_fn(forward):
        return forward

    state = SimpleNamespace(
        signature=inspect.signature(_sig_fn),
        runtime_env=SimpleNamespace(closure=None),
        guard_manager=SimpleNamespace(
            cache_entry=None,
            extra_state=None,
            diff_guard_root="root",
            diff_guard_sources=["s"],
            code_parts=["p"],
            verbose_code_parts=["v"],
            check=lambda *a: True,
        ),
        compiled_fn=backend,
        guards_state=b"guards",
    )
    artifact = SimpleNamespace(_artifacts=state, fn=lambda forward: None)
    bound = aot.BoundForward(artifact=artifact, owner=lambda: None, cache_hit=True)
    backend._bound = bound
    assert bound.prepare_capture() == len(b"guards") + len(b"compressed")
    assert backend._bound is None
    assert backend._serialized_source_path is None
    assert backend._serialized_artifact is None

    backend.retire_after_capture()
    assert backend._execution_identity is None
    assert kernel.cubin_raw is None
    assert kernel._flare_cubin_sha256 is None
    assert backend.artifact is None


# ---------------------------------------------------------------------------
# C4: Fast-paths for Load/Warm, Hash-First Gloo, Freeze Identity, Prefetch, Barriers
# ---------------------------------------------------------------------------


def test_c4a_frozen_cache_hit_skips_serialized_retention_and_reloads_on_demand(tmp_path, monkeypatch):
    entry = _PicklableEntry(_PicklableResult(frozen=True))
    payload_bytes = pickle.dumps((entry, [], []))
    # Build a serialized compiled function archive matching _reload_serialized_inductor layout.
    cached_file = tmp_path / "fwd.bin"
    archive_state = {
        "compiled_fn": (
            aot.StorageBackend.deserialize_compile_artifacts,
            pickle.dumps((payload_bytes, "meta")),
        )
    }
    cached_file.write_bytes(pickle.dumps(archive_state))

    import functools
    import torch._functorch._aot_autograd.aot_autograd_result as aar
    from torch._functorch._aot_autograd.runtime_wrappers import SerializableCompiledFunction

    serializer = SerializableCompiledFunction(lambda: None, lambda: entry)

    @functools.wraps(serializer)
    def fake_fn():
        return None

    fake_fn.serialize = serializer.serialize
    fake_fn.serialize_fn = serializer.serialize_fn
    monkeypatch.setattr(aar, "deserialize_bundled_cache_entry", lambda e: fake_fn)
    monkeypatch.setattr(aot, "relocate_inductor", lambda e, orig, freeze_tuning=False: None)
    monkeypatch.setattr(device_binding, "relocate_inductor", lambda e, orig, freeze_tuning=False: None)
    monkeypatch.setattr(device_binding, "bind_device", lambda dev: nullcontext())
    monkeypatch.setattr(aot, "_filter_static_autotuners", lambda e, frozen=True: None)
    monkeypatch.setattr(aot, "_needs_relocate_or_freeze", lambda e, orig, freeze_tuning=False: False)

    token_retain = aot._RETAIN_SERIALIZED.set(True)
    token_frozen = aot._RETAIN_FROZEN_SERIALIZED.set(False)
    try:
        # _load_inductor skips zlib/pickle retention on frozen cache hits!
        compiled, retained = aot._load_inductor(payload_bytes, torch.device("cpu"), frozen=True)
    finally:
        aot._RETAIN_FROZEN_SERIALIZED.reset(token_frozen)
        aot._RETAIN_SERIALIZED.reset(token_retain)
    assert compiled is not None
    assert retained is None
    assert compiled._flare_execution_identity is None

    # Verify _reload_serialized_inductor recovers the original entry from disk when needed.
    backend = SimpleNamespace(_serialized_source_path=cached_file, _original_device="cpu")
    reloaded_entry, kernels, constants = inductor_tuning._reload_serialized_inductor(backend, device="cpu")
    assert isinstance(reloaded_entry, _PicklableEntry)
    assert reloaded_entry.compiled_fw.result._flare_tuning_frozen is True
    assert kernels == [] and constants == []


def test_c4b_hash_first_reconcile_skips_cubin_broadcast_on_agreement_and_broadcasts_only_diff(monkeypatch):
    import torch.distributed as dist

    class FakeTuner:
        def __init__(self, name: str, cfg: dict, cubin: bytes):
            self.name = name
            self.compile_results = [_FakeResult(cfg, cubin)]
            self.benchmarked_results = [self.compile_results[0]]
            self.launchers = [object()]
            self.fn = SimpleNamespace(base_name=name)

    # Verify _tuner_matches_winner handles both legacy 2-tuple and new 3-tuple sha256 keys.
    tuner_a = FakeTuner("k_match", {"bs": 64}, b"cubin-alpha")
    key_a = inductor_tuning._selection_key(tuner_a.compile_results[0])
    assert key_a[0] == "sha256"
    assert inductor_tuning._tuner_matches_winner(tuner_a, key_a) is True
    assert inductor_tuning._tuner_matches_winner(tuner_a, ({"bs": 64}, b"cubin-alpha")) is True
    assert inductor_tuning._tuner_matches_winner(tuner_a, ({"bs": 64}, b"cubin-other")) is False

    # Case 1: All ranks agree -> 0 broadcast_object_list calls!
    broadcasts = []
    t1 = FakeTuner("k1", {"bs": 64}, b"cubin-1")
    t2 = FakeTuner("k2", {"bs": 128}, b"cubin-2")

    def fake_all_gather(output, obj, group=None):
        output[:] = [obj, obj]

    def fake_broadcast(obj_list, src=0, group=None):
        broadcasts.append((src, list(obj_list)))

    monkeypatch.setattr(dist, "get_rank", lambda: 0)
    monkeypatch.setattr(dist, "all_gather_object", fake_all_gather)
    monkeypatch.setattr(dist, "broadcast_object_list", fake_broadcast)
    monkeypatch.setattr(inductor_tuning, "_materialize_selected_cubin", lambda r: None)
    monkeypatch.setattr(inductor_tuning, "_selected", lambda t: t.compile_results[0])
    monkeypatch.setattr(inductor_tuning, "_snapshot", lambda entry, tuner: entry)

    coord0 = SimpleNamespace(rank=0, ranks=(0, 1), group="g")
    sel = inductor_tuning.InductorSelections("cpu", coordinator=coord0, source_identity="src-id")
    installed = []
    monkeypatch.setattr(inductor_tuning, "_install", lambda tuner, encoded: installed.append((tuner.name, encoded)))

    bindings = {"k1": ("k1", None, t1), "k2": ("k2", None, t2)}
    modified = sel._reconcile_identities(bindings)
    assert modified == set()
    assert broadcasts == []
    assert installed == []
    assert len(sel.winners) == 2
    assert set(dict(sel.winners).keys()) == {"k1", "k2"}

    # Case 2: Rank 1 disagrees on k2 ONLY -> broadcasts ONLY k2, not k1!
    t2_rank1 = FakeTuner("k2", {"bs": 128}, b"cubin-2-different")
    ident1 = inductor_tuning._selection_key(t1.compile_results[0])
    ident2 = inductor_tuning._selection_key(t2.compile_results[0])
    ident2_r1 = inductor_tuning._selection_key(t2_rank1.compile_results[0])
    broadcast_calls = []

    def fake_all_gather_disagree(output, obj, group=None):
        if isinstance(obj, dict):
            output[:] = [
                {"k1": ident1, "k2": ident2},
                {"k1": ident1, "k2": ident2_r1},
            ]
        else:
            output[:] = [obj, obj]

    def fake_broadcast_disagree(obj_list, src=0, group=None):
        broadcast_calls.append((src, obj_list[0]))
        obj_list[0] = {"k2": pickle.dumps({"reconciled": "k2"})}

    monkeypatch.setattr(dist, "get_rank", lambda: 1)
    monkeypatch.setattr(dist, "all_gather_object", fake_all_gather_disagree)
    monkeypatch.setattr(dist, "broadcast_object_list", fake_broadcast_disagree)
    coord1 = SimpleNamespace(rank=1, ranks=(0, 1), group="g")
    sel_r1 = inductor_tuning.InductorSelections("cpu", coordinator=coord1, source_identity="src-id")
    sel_r1.instances["k1"] = {id(t1): t1}
    sel_r1.instances["k2"] = {id(t2_rank1): t2_rank1}
    modified_r1 = sel_r1._reconcile_identities({"k1": ("k1", None, t1), "k2": ("k2", None, t2_rank1)})
    assert modified_r1 == {"k2"}
    assert len(broadcast_calls) == 1 and broadcast_calls[0][0] == 0
    assert len(installed) == 1 and installed[0][0] == "k2"


def test_c4c_freeze_persists_and_reuses_execution_identity_and_skips_when_not_required(monkeypatch):
    entry = _PicklableEntry(_PicklableResult())
    serialized = zlib.compress(pickle.dumps((entry, [], [])), level=1)
    kernel = SimpleNamespace(cubin_raw=b"kernel-bytes", metadata=SimpleNamespace(name="k"))
    result_obj = SimpleNamespace(config=SimpleNamespace(bs=64), kernel=kernel)
    tuner = SimpleNamespace(compile_results=[result_obj], launchers=[object()])
    graph = SimpleNamespace(device_idxs=[0], source_code="generated-source", _triton_bundle=None)
    backend = SimpleNamespace(
        signature="sig",
        inputs=(),
        invocations=(),
        _serialized_artifact=serialized,
        _tuning_frozen=False,
        _execution_identity=None,
    )
    bound = SimpleNamespace(backend=backend, execution_identity=None)

    monkeypatch.setattr(inductor_tuning, "_selected", lambda t: t.compile_results[0])
    monkeypatch.setattr(inductor_tuning, "_snapshot", lambda entry, tuner: entry)

    sel = inductor_tuning.InductorSelections("cpu", source_identity="source-id-v1", require_identity=True)
    sel.forwards[id(bound)] = (backend, graph, {"k": ("k", None, tuner)})
    sel.freeze(bound, update_serialized=True)
    exec_id = bound.execution_identity
    assert isinstance(exec_id, str) and len(exec_id) == 64
    assert backend._execution_identity == ("source-id-v1", exec_id)

    # Verify _flare_execution_identity was persisted inside the frozen serialized payload.
    reloaded_entry, _, _ = pickle.loads(zlib.decompress(backend._serialized_artifact))
    assert reloaded_entry.compiled_fw.result._flare_execution_identity == ("source-id-v1", exec_id)

    # Subsequent freeze(update_serialized=False) reuses backend._execution_identity without re-hashing!
    monkeypatch.setattr(
        inductor_tuning,
        "_execution_identity_from_digests",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("should not re-hash!")),
    )
    bound2 = SimpleNamespace(backend=backend, execution_identity=None)
    sel.forwards[id(bound2)] = (backend, graph, {"k": ("k", None, tuner)})
    sel.freeze(bound2, update_serialized=False)
    assert bound2.execution_identity == exec_id

    # Pre-31.1 frozen backend with no persisted _execution_identity + require_identity=False skips hashing!
    legacy_backend = SimpleNamespace(
        signature="sig",
        inputs=(),
        invocations=(),
        _serialized_artifact=None,
        _tuning_frozen=True,
        _execution_identity=None,
    )
    legacy_bound = SimpleNamespace(backend=legacy_backend, execution_identity=None)
    sel_no_id = inductor_tuning.InductorSelections("cpu", source_identity="source-id-v1", require_identity=False)
    sel_no_id.forwards[id(legacy_bound)] = (legacy_backend, graph, {"k": ("k", None, tuner)})
    sel_no_id.freeze(legacy_bound, update_serialized=False)
    assert legacy_bound.execution_identity is None


def test_c4d_forward_prefetcher_pure_disk_io_and_main_thread_deserialize(tmp_path, monkeypatch):
    import threading

    main_tid = threading.get_ident()
    payload_bytes = b"compiled-forward-archive-bytes"
    valid_path = tmp_path / "valid.bin"
    valid_path.write_bytes(payload_bytes)
    missing_path = tmp_path / "missing.bin"

    # Background prefetch must NEVER call pickle.loads or AOTCompileUnpickler off the main thread.
    def forbid_worker_unpickle(*args, **kwargs):
        assert threading.get_ident() == main_tid, "unpickling must run strictly on the main thread"
        raise AssertionError("background prefetch must not invoke pickle.loads")

    monkeypatch.setattr(aot.pickle, "loads", forbid_worker_unpickle)

    with aot._ForwardPrefetcher(enabled=True) as prefetcher:
        prefetcher.prefetch(valid_path)
        prefetched = prefetcher.take(valid_path)
        assert isinstance(prefetched, aot._PrefetchedArtifact)
        assert prefetched.path == valid_path
        assert prefetched.error is None
        assert prefetched.raw_bytes == payload_bytes

        # Deserialization runs strictly on the main thread via torch.compiler.load_compiled_function.
        seen_loads = []

        def fake_load(buf):
            seen_loads.append((threading.get_ident(), buf.read()))
            return "deserialized-artifact"

        monkeypatch.setattr(aot.torch.compiler, "load_compiled_function", fake_load)
        assert aot._deserialize_prefetched_compiled_function(prefetched) == "deserialized-artifact"
        assert seen_loads == [(main_tid, payload_bytes)]

        # Taking an unsubmitted path returns None cleanly.
        assert prefetcher.take(tmp_path / "never.bin") is None

        # Missing file captures OSError on worker thread and re-raises cleanly on main thread.
        prefetcher.prefetch(missing_path)
        missing_result = prefetcher.take(missing_path)
        assert missing_result is not None
        assert isinstance(missing_result.error, FileNotFoundError)
        with pytest.raises(FileNotFoundError):
            aot._deserialize_prefetched_compiled_function(missing_result)


def test_c4e_warm_serving_graphs_skips_empty_barriers_when_all_compiled(monkeypatch):
    stream = SimpleNamespace(wait_stream=lambda value: None, synchronize=lambda: None)
    warm_syncs = []
    warm_stream = SimpleNamespace(
        wait_stream=lambda value: None,
        synchronize=lambda: warm_syncs.append("sync"),
    )
    monkeypatch.setattr(capture, "_warmup_stream", lambda device: warm_stream)
    monkeypatch.setattr(capture, "_seed_warmup_workspaces", lambda stream, device: None)
    monkeypatch.setattr(capture.torch.cuda, "current_stream", lambda device: stream)
    monkeypatch.setattr(capture.torch.cuda, "stream", lambda value: nullcontext())
    monkeypatch.setattr(capture.torch.cuda, "synchronize", lambda device: None)
    monkeypatch.setattr(capture.torch.cuda, "CUDAGraph", lambda: "graph")
    monkeypatch.setattr(capture.torch.cuda, "graph", lambda graph, **kwargs: nullcontext())
    monkeypatch.setattr(capture.torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(
        capture.torch.distributed,
        "all_gather_object",
        lambda out, obj, group=None: out.__setitem__(slice(None), [obj, obj]),
    )

    barriers = []

    class FakeCoordinator:
        rank = 0
        world = 2
        ranks = (0, 1)
        group = "fake-group"

        def barrier(self, label, ranks):
            barriers.append(label)

    class FakeCompiledForward:
        cache_hit = True
        capture_allocation_sizes = (8,)

        def prepare_capture(self):
            return 0

        def __call__(self):
            return None

        def retire_after_capture(self):
            pass

    class FakeCache:
        def __init__(self, **kwargs):
            pass

        def prepare_many(self, funcs, sigs, **kwargs):
            return {name: FakeCompiledForward() for name in funcs}

    monkeypatch.setattr(capture, "ForwardCache", FakeCache)
    monkeypatch.setattr(capture, "retain_compiled_forwards", lambda **kwargs: True)

    session = SimpleNamespace(namespace=SimpleNamespace(to_dict=lambda: {}), capture=nullcontext, autotune=False)
    sigs = {"a": SimpleNamespace(kind="decode"), "b": SimpleNamespace(kind="prefill")}
    capture.capture_forwards(
        {"a": lambda: None, "b": lambda: None},
        sigs,
        session=session,
        device="cuda:0",
        stream=stream,
        pool=None,
        coordinator=FakeCoordinator(),
    )
    # 1 sync from prepare_many + 0 from skipped Warm serving graphs, and ZERO warm barriers!
    assert len(warm_syncs) == 1
    assert all(not label.startswith("warm") for label in barriers)


# ---------------------------------------------------------------------------
# C5: Deduplicate tuning specs & hash-first collective syncs
# ---------------------------------------------------------------------------


def test_c5_local_tuning_catalog_digest_deduplicates_repeated_plans(monkeypatch):
    calls = []

    def fake_portable_declaration(plan):
        calls.append(plan._key)
        return ("comp", plan._key)

    monkeypatch.setattr(tuning, "portable_declaration", fake_portable_declaration)

    class FakePlan:
        def __init__(self, key):
            self._key = key

    p1 = FakePlan("attn")
    p2 = FakePlan("mlp")
    requests = [
        SimpleNamespace(name=f"layer{i}.attn", plan=p1, collective=None, dependencies=()) for i in range(25)
    ] + [
        SimpleNamespace(name=f"layer{i}.mlp", plan=p2, collective=None, dependencies=()) for i in range(25)
    ]
    d1 = tuning._local_tuning_catalog_digest(requests)
    assert len(d1) == 32
    assert len(calls) == 2  # Called once per unique plan, NOT 50 times!

    # Fresh instances with identical declarations must produce the exact same SHA-256 digest!
    requests2 = [
        SimpleNamespace(name=f"layer{i}.attn", plan=FakePlan("attn"), collective=None, dependencies=())
        for i in range(25)
    ] + [
        SimpleNamespace(name=f"layer{i}.mlp", plan=FakePlan("mlp"), collective=None, dependencies=())
        for i in range(25)
    ]
    d2 = tuning._local_tuning_catalog_digest(requests2)
    assert d1 == d2


def test_c5_reserve_scratch_deduplicates_plans_before_envelope(monkeypatch):
    seen_groups = []

    class FakeArena:
        nbytes = 0

        def reserve(self, size):
            self.nbytes = max(self.nbytes, size)
            return self.nbytes

        def parallel_nbytes(self, scratch_bytes):
            return max(scratch_bytes(plan_a), scratch_bytes(plan_b))

    def fake_envelope(group_requests, **kwargs):
        seen_groups.append(len(group_requests))
        return tuning.MemoryRequirements()

    monkeypatch.setattr(tuning, "declaration_key", lambda plan: ("op", plan.key))

    class DummyPlan:
        def __init__(self, key):
            self.key = key
            self._memory_requirements = None

    plan_a = DummyPlan("a")
    plan_b = DummyPlan("b")
    shared_cb = lambda cfg: None
    requests = [
        SimpleNamespace(
            name=f"r{i}",
            plan=plan_a,
            prepare_call=shared_cb,
            benchmark_call=None,
            dependencies=(),
            collective=None,
            finalist_policy=None,
        )
        for i in range(20)
    ] + [
        SimpleNamespace(
            name="rb",
            plan=plan_b,
            prepare_call=shared_cb,
            benchmark_call=None,
            dependencies=(),
            collective=None,
            finalist_policy=None,
        )
    ]

    recorded = object.__new__(tuning.RecordedPreparationSession)
    recorded._scratch_arena = FakeArena()
    recorded.candidate_memory_envelope = fake_envelope
    recorded.autotune = False
    recorded._scratch_limit = None
    recorded._scratch_preference = None
    result = recorded._reserve_scratch(requests)
    # 20 identical plan_a requests collapsed to 1 representative before candidate_memory_envelope!
    assert seen_groups == [1, 1]
    assert result["candidate_scratch_bytes"] == 0


class _FakePG:
    pass


def test_c5_agree_selections_hash_first_agreement_and_disagreement(monkeypatch):
    rounds = []
    selections = [
        {"name": "op_a", "component": "comp_a", "config": {"tile": 64}},
        {"name": "op_b", "component": "comp_b", "config": {"tile": 128}},
    ]

    def gather_agree(out, obj, group=None):
        rounds.append(obj)
        out[:] = [obj, obj]

    monkeypatch.setattr(collectives.dist, "ProcessGroup", _FakePG)
    monkeypatch.setattr(collectives.dist, "all_gather_object", gather_agree)
    prep = object.__new__(collectives.CollectivePreparation)
    prep.group = _FakePG()
    prep.rank = 0
    prep.ranks = (0, 1)
    prep.operation_ranks = {}
    prep.agree_selections(selections)
    assert len(rounds) == 1
    assert isinstance(rounds[0], tuple) and rounds[0][0] == "_flare_selection_digests_v1"

    # Disagreement: falls back to 2nd round and raises RuntimeError naming the disagreeing request.
    rounds.clear()

    def gather_disagree(out, obj, group=None):
        rounds.append(obj)
        if len(rounds) == 1:
            out[:] = [obj, ("_flare_selection_digests_v1", {(0, 1): b"x" * 32})]
        else:
            out[:] = [
                obj,
                {"op_a": ("comp_a", '{"tile": 32}'), "op_b": ("comp_b", '{"tile": 128}')},
            ]

    monkeypatch.setattr(collectives.dist, "all_gather_object", gather_disagree)
    with pytest.raises(RuntimeError, match="op_a"):
        prep.agree_selections(selections)
    assert len(rounds) == 2


# ---------------------------------------------------------------------------
# C6: Scoped forward_source_identity & _b12x_forward_env
# ---------------------------------------------------------------------------


def test_c6_forward_source_identity_applies_exclusions_to_extra_roots(tmp_path):
    ignition_root = tmp_path / "ignition"
    ignition_root.mkdir()
    (ignition_root / "mod.py").write_text("a = 1\n")
    fi_root = tmp_path / "flashinfer"
    (fi_root / "flashinfer").mkdir(parents=True)
    (fi_root / "flashinfer" / "__init__.py").write_text("")
    extra = tmp_path / "extra_pkg"
    extra.mkdir()
    (extra / "kept.py").write_text("x = 1\n")
    (extra / "excluded_file.py").write_text("y = 1\n")
    (extra / "excluded_dir").mkdir()
    (extra / "excluded_dir" / "nested.py").write_text("z = 1\n")

    id1 = source_identity.forward_source_identity(
        ignition_root,
        fi_root / "flashinfer",
        extra_roots=[("extra", extra)],
        excluded_files=[extra / "excluded_file.py"],
        excluded_directories=[extra / "excluded_dir"],
    )
    # Editing excluded file and excluded directory must NOT change identity.
    (extra / "excluded_file.py").write_text("y = 999\n")
    (extra / "excluded_dir" / "nested.py").write_text("z = 999\n")
    id2 = source_identity.forward_source_identity(
        ignition_root,
        fi_root / "flashinfer",
        extra_roots=[("extra", extra)],
        excluded_files=[extra / "excluded_file.py"],
        excluded_directories=[extra / "excluded_dir"],
    )
    assert id1 == id2

    # Editing an included file MUST change identity.
    (extra / "kept.py").write_text("x = 2\n")
    id3 = source_identity.forward_source_identity(
        ignition_root,
        fi_root / "flashinfer",
        extra_roots=[("extra", extra)],
        excluded_files=[extra / "excluded_file.py"],
        excluded_directories=[extra / "excluded_dir"],
    )
    assert id3 != id1


def test_c6_b12x_forward_env_excludes_orchestration_and_keeps_execution_flags(monkeypatch):
    for key in list(aot.os.environ):
        if key.startswith("B12X_"):
            monkeypatch.delenv(key, raising=False)

    base = aot._b12x_forward_env()
    monkeypatch.setenv("OTHER_EXPORT_OPTION", "1")
    monkeypatch.setenv("B12X_RECLAIM_THRESHOLD_MIB", "512")
    monkeypatch.setenv("B12X_COLLECTIVE_FAST_SYNC", "1")
    monkeypatch.setenv("B12X_LOG_LEVEL", "debug")
    monkeypatch.setenv("B12X_PREPARATION_WORKERS", "8")
    monkeypatch.setenv("B12X_TUNING_PROGRESS", "0")
    monkeypatch.setenv("B12X_COMPILE_SPEC_MEMO", "1")
    assert aot._b12x_forward_env() == base

    monkeypatch.setenv("B12X_RACE_FUZZ_DELAY", "42")
    monkeypatch.setenv("B12X_CUSTOM_KERNEL_MODE", "v2")
    with_exec = aot._b12x_forward_env()
    assert ("B12X_RACE_FUZZ_DELAY", "42") in with_exec
    assert ("B12X_CUSTOM_KERNEL_MODE", "v2") in with_exec


def test_c6_forward_cache_normalizes_mapping_namespace(tmp_path, monkeypatch):
    from b12x.preparation.types import FrozenMapping

    fake_props = SimpleNamespace(name="FakeGPU", major=12, minor=0, multi_processor_count=128)
    monkeypatch.setattr(aot.torch.cuda, "get_device_properties", lambda device: fake_props)
    monkeypatch.setattr(source_identity, "forward_source_identity", lambda *a, **kw: "ab" * 32)
    c1 = aot.ForwardCache(
        root=tmp_path,
        namespace={"a": 1, "b": "v1", "ignored": "x"},
        device="cuda:0",
    )
    c2 = aot.ForwardCache(
        root=tmp_path,
        namespace=FrozenMapping({"a": 1, "b": "v1", "ignored": "x"}),
        device="cuda:0",
    )
    c3 = aot.ForwardCache(
        root=tmp_path,
        namespace=FrozenMapping({"a": 1, "b": "v1", "ignored": "y"}),
        device="cuda:0",
    )
    assert c1.root == c2.root
    assert c1._root_for(("ignored",)) == c3._root_for(("ignored",))


# ---------------------------------------------------------------------------
# Fast owner_claims traversal & empty memory inventory printing
# ---------------------------------------------------------------------------


def test_c3_owner_claims_skips_metadata_and_composite_wrappers():
    class ExplosiveMetadata:
        def __getattr__(self, name):
            raise AssertionError(f"should never inspect metadata attribute {name!r}")

    cache = object.__new__(aot.ForwardCache)
    cache.__dict__["boom"] = ExplosiveMetadata()

    deferred = aot.DeferredCompiledForward(
        cache=cache,
        owner=SimpleNamespace(x=1),
        path=Path("/tmp/x.bin"),
        cache_hit=True,
        capture_allocation_sizes=(),
    )
    composite = aot.CompiledCompositeForward(
        owner=SimpleNamespace(y=2),
        stages=(ExplosiveMetadata(),),
        templates={"t": ExplosiveMetadata()},
        cache_hit=True,
        capture_allocation_sizes=(),
    )
    prepared = SimpleNamespace(
        device=0,
        resources=[
            deferred,
            composite,
            cache,
            Path("/tmp/foo"),
            torch.bfloat16,
            torch.device("cpu"),
        ],
        buffers={},
    )
    assert memory_inventory.owner_claims(prepared) == []


def test_c3_memory_inventory_none_print():
    printed = []
    console = SimpleNamespace(print=lambda *a, **kw: printed.append(a))
    memory_inventory.print_inventory([None, None], console=console)
    assert printed == []


# ---------------------------------------------------------------------------
# Forward prefetcher hardening, CompilePool joins, and capture priming
# ---------------------------------------------------------------------------


def test_forward_prefetcher_can_be_explicitly_disabled(tmp_path):
    path = tmp_path / "a.bin"
    path.write_bytes(b"abc")
    with aot._ForwardPrefetcher(enabled=False) as prefetcher:
        assert prefetcher._executor is None
        prefetcher.prefetch(path)
        assert prefetcher.take(path) is None


def test_w314_forward_prefetcher_joins_prior_future_on_mismatch(tmp_path, monkeypatch):
    import threading

    first = tmp_path / "first.bin"
    second = tmp_path / "second.bin"
    third = tmp_path / "third.bin"
    first.write_bytes(b"111")
    second.write_bytes(b"222")
    third.write_bytes(b"333")

    started = threading.Event()
    finished = threading.Event()
    orig_prefetch = aot._prefetch_artifact_from_disk

    def slow_first(path):
        if Path(path) == first:
            started.set()
            # Brief sleep so the future is actively running when take(second) is called.
            import time

            time.sleep(0.05)
            result = orig_prefetch(path)
            finished.set()
            return result
        return orig_prefetch(path)

    monkeypatch.setattr(aot, "_prefetch_artifact_from_disk", slow_first)

    with aot._ForwardPrefetcher(enabled=True) as prefetcher:
        prefetcher.prefetch(first)
        assert started.wait(timeout=2.0)
        # Mismatched take() must join the running prior future instead of abandoning it.
        assert prefetcher.take(second) is None
        assert finished.is_set()

        # Mismatched prefetch() must also join the running prior future before submitting next.
        started.clear()
        finished.clear()
        prefetcher.prefetch(first)
        assert started.wait(timeout=2.0)
        prefetcher.prefetch(third)
        assert finished.is_set()
        res = prefetcher.take(third)
        assert res is not None and res.raw_bytes == b"333"


def test_w314_compile_pool_exit_joins_threads_and_clears_pool():
    from ignition.preparation import compile_pool

    events = []

    class FakeThread:
        def __init__(self, name, *, alive=True):
            self.name = name
            self._alive = alive

        def is_alive(self):
            return self._alive

        def join(self, timeout=None):
            events.append(("join", self.name, timeout))
            self._alive = False

    class FakePool:
        def __init__(self, *, fail_shutdown=False):
            self.read_thread = FakeThread("read_thread", alive=True)
            self.health_thread = FakeThread("health_thread", alive=True)
            self._fail = fail_shutdown

        def shutdown(self):
            events.append(("shutdown",))
            if self._fail:
                raise RuntimeError("shutdown boom")

    cp = object.__new__(compile_pool.CompilePool)
    cp.pool = FakePool()
    cp.__exit__(None, None, None)
    assert cp.pool is None
    assert events == [
        ("shutdown",),
        ("join", "read_thread", 5.0),
        ("join", "health_thread", 5.0),
    ]

    # Even when shutdown raises, pool is cleared and threads are still joined.
    events.clear()
    cp.pool = FakePool(fail_shutdown=True)
    with pytest.raises(RuntimeError, match="shutdown boom"):
        cp.__exit__(None, None, None)
    assert cp.pool is None
    assert events == [
        ("shutdown",),
        ("join", "read_thread", 5.0),
        ("join", "health_thread", 5.0),
    ]


def test_w314_rank_group_enable_faulthandler_handles_closed_and_redirected_streams(tmp_path):
    import faulthandler
    import io

    # Redirected StringIO (no fileno) must return False safely without raising.
    assert rank_group._enable_faulthandler(stream=io.StringIO()) is False

    # Closed file must return False safely without raising.
    log_path = tmp_path / "fault.log"
    closed_file = log_path.open("w")
    closed_file.close()
    assert rank_group._enable_faulthandler(stream=closed_file) is False

    # Valid open file re-enables faulthandler cleanly even when already enabled.
    was_enabled = faulthandler.is_enabled()
    try:
        with log_path.open("w") as open_file:
            assert rank_group._enable_faulthandler(stream=open_file) is True
            assert faulthandler.is_enabled() is True
            # Second call exercises disable()+enable() re-registration path cleanly.
            assert rank_group._enable_faulthandler(stream=open_file) is True
            assert faulthandler.is_enabled() is True
    finally:
        if was_enabled:
            rank_group._enable_faulthandler()
        else:
            faulthandler.disable()


def test_w314_agree_selections_hits_json_cache_when_configs_shared(monkeypatch):
    import json as json_mod

    shared_cfg = {"tile": 64, "stages": 3}
    selections = [
        {"name": f"layer{i}.attn", "component": "comp_a", "config": shared_cfg}
        for i in range(50)
    ]
    dumps_calls = 0
    real_dumps = json_mod.dumps

    def counting_dumps(*args, **kwargs):
        nonlocal dumps_calls
        dumps_calls += 1
        return real_dumps(*args, **kwargs)

    monkeypatch.setattr(collectives.json, "dumps", counting_dumps)
    monkeypatch.setattr(
        collectives.dist,
        "all_gather_object",
        lambda out, obj, group=None: out.__setitem__(slice(None), [obj, obj]),
    )
    prep = object.__new__(collectives.CollectivePreparation)
    prep.group = "g"
    prep.rank = 0
    prep.ranks = (0, 1)
    prep.operation_ranks = {}
    prep.agree_selections(selections)
    assert dumps_calls == 1


def test_w314_capture_priming_uses_max_carry_across_asymmetric_staged_forwards(monkeypatch):
    stream = SimpleNamespace(wait_stream=lambda value: None, synchronize=lambda: None)
    primed_shapes = []

    def fake_empty(shape, *, dtype=None, device=None):
        primed_shapes.append(tuple(shape))
        return SimpleNamespace()

    monkeypatch.setattr(capture, "_warmup_stream", lambda device: stream)
    monkeypatch.setattr(capture, "_seed_warmup_workspaces", lambda stream, device: None)
    monkeypatch.setattr(capture.torch.cuda, "current_stream", lambda device: stream)
    monkeypatch.setattr(capture.torch.cuda, "stream", lambda value: nullcontext())
    monkeypatch.setattr(capture.torch.cuda, "synchronize", lambda device: None)
    monkeypatch.setattr(capture.torch.cuda, "memory_allocated", lambda device: 0)
    monkeypatch.setattr(capture.torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(capture.torch.cuda, "CUDAGraph", lambda: "graph")
    monkeypatch.setattr(capture.torch.cuda, "graph", lambda graph, **kwargs: nullcontext())
    monkeypatch.setattr(capture.torch.distributed, "is_initialized", lambda: False)
    monkeypatch.setattr(capture.torch, "empty", fake_empty)
    monkeypatch.setattr(host_memory, "available_bytes", lambda: 64 << 30)

    class StagedForward:
        def __init__(self, work_bytes, carry_bytes):
            self.cache_hit = True
            self.capture_allocation_sizes = (work_bytes,)
            self.carry_allocation_bytes = carry_bytes

        def prepare_capture(self):
            return 0

        def __call__(self):
            return None

        def retire_after_capture(self):
            pass

    # Asymmetric staged forwards: fwd_a has larger work+carry (1000+10 = 1010 MiB),
    # while fwd_b has larger carry (900+50 = 950 MiB, carry = 50 MiB).
    class FakeCache:
        def __init__(self, **kwargs):
            pass

        def prepare_many(self, funcs, sigs, **kwargs):
            return {
                "fwd_a": StagedForward(1000 << 20, 10 << 20),
                "fwd_b": StagedForward(900 << 20, 50 << 20),
            }

    monkeypatch.setattr(capture, "ForwardCache", FakeCache)
    monkeypatch.setattr(capture, "retain_compiled_forwards", lambda **kwargs: True)
    session = SimpleNamespace(namespace=SimpleNamespace(to_dict=lambda: {}), capture=nullcontext, autotune=False)
    sigs = {"fwd_a": SimpleNamespace(kind="prefill"), "fwd_b": SimpleNamespace(kind="prefill")}
    capture.capture_forwards(
        {"fwd_a": lambda: None, "fwd_b": lambda: None},
        sigs,
        session=session,
        device="cuda:0",
        stream=stream,
        pool=None,
    )
    # _work = 1000 MiB, _carry = 50 MiB (max across staged forwards, NOT 10 MiB!), _aux = 32 MiB.
    assert primed_shapes == [(1000 << 20,), (50 << 20,), (32 << 20,)]


def test_w314_warmup_phase_caps_compile_threads(tmp_path, monkeypatch):
    observed_warmup_threads = []

    class FakeSelections:
        def __init__(self, *args, **kwargs):
            pass

        def release(self, bound):
            pass

    class FakeBound:
        def __init__(self):
            self.cache_hit = True
            self.capture_allocation_sizes = (16,)
            self.execution_identity = None
            self.backend = SimpleNamespace(_tuning_frozen=True, artifact=None)

        def prepare_capture(self):
            return 0

    cache = object.__new__(aot.ForwardCache)
    cache.device = torch.device("cpu")
    cache.root = tmp_path
    cache.options = {}
    cache.headroom_bytes = 0
    cache.compile_workers = None
    cache.lock_gpu_clocks = False

    monkeypatch.setattr(host_memory.os, "sched_getaffinity", lambda _: set(range(64)), raising=False)
    monkeypatch.setattr(aot, "release_unused", lambda **kw: None)
    monkeypatch.setattr(aot.ForwardCache, "_restore", lambda self, *a, **kw: (FakeBound(), tmp_path / "f.bin"))
    monkeypatch.setattr(
        aot.ForwardCache,
        "_warm",
        lambda self, bound, path, **kw: (observed_warmup_threads.append(torch._inductor.config.compile_threads) or bound),
    )
    monkeypatch.setattr("ignition.preparation.inductor_tuning.InductorSelections", FakeSelections)

    cache.prepare_many({"f": lambda: None}, {"f": SimpleNamespace(kind="decode")}, _locked=True)
    # prepare_many enters with cpu_workers (capped at 24), and Warm compiled forwards caps it to <= 4.
    assert observed_warmup_threads == [4]

    # Explicit compile_workers=2 bounds warmup compile_threads to 2.
    observed_warmup_threads.clear()
    cache.compile_workers = 2
    cache.prepare_many({"f": lambda: None}, {"f": SimpleNamespace(kind="decode")}, _locked=True)
    assert observed_warmup_threads == [2]


def test_retain_compiled_forwards_scales_with_catalog_size_and_logs_decision(monkeypatch):
    notes = []
    # 300 forwards (~24 GiB retained * 1.5 + 8 GiB headroom = 44 GiB) streams on a 40 GiB host.
    monkeypatch.setattr(host_memory, "available_bytes", lambda: 40 << 30)
    assert export_speed.retain_compiled_forwards(forward_count=300, progress=notes.append) is False
    assert "streaming from disk" in notes[-1] and "300 forwards" in notes[-1]

    # 10 forwards (~800 MiB * 1.5 + 8 GiB headroom = 9.2 GiB) retains on a 31 GiB host.
    monkeypatch.setattr(host_memory, "available_bytes", lambda: 31 << 30)
    assert export_speed.retain_compiled_forwards(forward_count=10, progress=notes.append) is True
    assert "retained in host RAM" in notes[-1] and "10 forwards" in notes[-1]

    # 0 forwards requires only headroom without adding an 80 MiB floor.
    monkeypatch.setattr(host_memory, "available_bytes", lambda: 8 << 30)
    assert export_speed.retain_compiled_forwards(forward_count=0, headroom_bytes=8 << 30) is True

    # Negative or boolean byte/count parameters are rejected consistently.
    for bad in (-1, True, 1.5):
        with pytest.raises(ValueError, match="headroom_bytes"):
            export_speed.retain_compiled_forwards(headroom_bytes=bad)
        with pytest.raises(ValueError, match="min_available_bytes"):
            export_speed.retain_compiled_forwards(min_available_bytes=bad)
        with pytest.raises(ValueError, match="forward_count"):
            export_speed.retain_compiled_forwards(forward_count=bad)


def test_reconcile_selections_asymmetric_catalog_lengths_and_three_rank_fallback(monkeypatch):
    def _make_entries(count, prefix_cfg):
        return [
            (
                f"plan_{i}",
                ("decl", i),
                ("name", f"op_{i}"),
                f"payload_{prefix_cfg}_{i}",
                {"cfg": prefix_cfg, "i": i},
            )
            for i in range(count)
        ]

    # 1. Rank 0 has 36 entries (>= 32), Rank 1 has 4 entries (< 32): both must exchange
    # digest probe tuples cleanly and fall back to the 2nd full gather without crashing.
    entries_r0 = _make_entries(36, "r0")
    entries_r1 = _make_entries(4, "r1")
    local_r0 = [(d, n, p, c) for _, d, n, p, c in entries_r0]
    local_r1 = [(d, n, p, c) for _, d, n, p, c in entries_r1]

    sent_probes = {}
    gathered_rounds = []

    def run_rank(rank, entries, peer_probe, full_payloads):
        monkeypatch.setattr(collectives, "_selected_plan_catalog", lambda reqs: entries)
        calls = [0]

        def fake_gather(out, obj, group=None):
            calls[0] += 1
            if calls[0] == 1:
                sent_probes[rank] = obj
                out[:] = [obj, peer_probe] if rank == 0 else [peer_probe, obj]
            else:
                gathered_rounds.append((rank, len(obj)))
                out[:] = full_payloads

        monkeypatch.setattr(collectives.dist, "ProcessGroup", _FakePG)
        monkeypatch.setattr(collectives.dist, "all_gather_object", fake_gather)
        prep = object.__new__(collectives.CollectivePreparation)
        prep.group = _FakePG()
        prep.rank = rank
        prep.ranks = (0, 1)
        prep.operation_ranks = {}
        return prep.reconcile_selections([])

    configs_r0, changed_r0 = run_rank(0, entries_r0, ("_flare_reconcile_digest_v1", None), [local_r0, local_r1])
    configs_r1, changed_r1 = run_rank(1, entries_r1, sent_probes[0], [local_r0, local_r1])
    assert sent_probes[0][0] == "_flare_reconcile_digest_v1" and sent_probes[0][1] is not None
    assert sent_probes[1] == ("_flare_reconcile_digest_v1", None)
    assert changed_r0 is True and configs_r0 == {}
    assert changed_r1 is True and len(configs_r1) == 4
    assert all(cfg["cfg"] == "r0" for cfg in configs_r1.values())

    # 2. 3-rank fallback must NEVER overwrite rank 2 with rank 0's local entries.
    entries_a = _make_entries(2, "a")
    entries_b = _make_entries(2, "b")
    entries_c = [("c_only", ("decl", 99), ("name", "op_99"), "payload_c", {"cfg": "c"})]
    local_a = [(d, n, p, c) for _, d, n, p, c in entries_a]
    local_b = [(d, n, p, c) for _, d, n, p, c in entries_b]
    local_c = [(d, n, p, c) for _, d, n, p, c in entries_c]
    monkeypatch.setattr(collectives, "_selected_plan_catalog", lambda reqs: entries_c)
    gather_count = [0]

    def fake_three_rank_gather(out, obj, group=None):
        gather_count[0] += 1
        if gather_count[0] == 1:
            out[:] = [("_flare_reconcile_digest_v1", b"0" * 32), local_b, obj]
        else:
            out[:] = [local_a, local_b, local_c]

    monkeypatch.setattr(collectives.dist, "ProcessGroup", _FakePG)
    monkeypatch.setattr(collectives.dist, "all_gather_object", fake_three_rank_gather)
    prep3 = object.__new__(collectives.CollectivePreparation)
    prep3.group = _FakePG()
    prep3.rank = 2
    prep3.ranks = (0, 1, 2)
    prep3.operation_ranks = {}
    cfgs, chg = prep3.reconcile_selections([])
    assert gather_count[0] == 2
    assert chg is True and cfgs == {}

    # 3. Mock non-ProcessGroup groups skip the digest probe and go straight to one raw gather.
    raw_calls = []

    def fake_raw_gather(out, obj, group=None):
        raw_calls.append(obj)
        out[:] = [local_a, local_b]

    monkeypatch.setattr(collectives, "_selected_plan_catalog", lambda reqs: entries_a)
    monkeypatch.setattr(collectives.dist, "all_gather_object", fake_raw_gather)
    prep_mock = object.__new__(collectives.CollectivePreparation)
    prep_mock.group = object()
    prep_mock.rank = 0
    prep_mock.ranks = (0, 1)
    prep_mock.operation_ranks = {}
    prep_mock.reconcile_selections([])
    assert raw_calls == [local_a]


def test_capture_forwards_rebases_baseline_after_persistent_memory_step(monkeypatch):
    stream = SimpleNamespace(wait_stream=lambda value: None, synchronize=lambda: None)
    alloc_state = {"bytes": 0}
    empty_cache_calls = []

    monkeypatch.setattr(capture, "_warmup_stream", lambda device: stream)
    monkeypatch.setattr(capture, "_seed_warmup_workspaces", lambda stream, device: None)
    monkeypatch.setattr(capture.torch.cuda, "current_stream", lambda device: stream)
    monkeypatch.setattr(capture.torch.cuda, "stream", lambda value: nullcontext())
    monkeypatch.setattr(capture.torch.cuda, "synchronize", lambda device: None)
    monkeypatch.setattr(capture.torch.cuda, "memory_allocated", lambda device: alloc_state["bytes"])
    monkeypatch.setattr(capture.torch.cuda, "empty_cache", lambda: empty_cache_calls.append(True))
    monkeypatch.setattr(capture, "release_unused", lambda **kw: None)
    monkeypatch.setattr(capture.torch.cuda, "CUDAGraph", lambda: "graph")
    monkeypatch.setattr(capture.torch.cuda, "graph", lambda graph, **kwargs: nullcontext())
    monkeypatch.setattr(capture.torch.distributed, "is_initialized", lambda: False)

    calls = {"g0": 0}

    def first_graph():
        calls["g0"] += 1
        # Simulate a legitimate persistent 128 MiB allocation occurring during capture (2nd call,
        # after eager warmup) that cannot be reclaimed by empty_cache/release_unused.
        if calls["g0"] >= 2:
            alloc_state["bytes"] = 128 << 20

    def later_graph():
        pass

    session = SimpleNamespace(namespace=SimpleNamespace(to_dict=lambda: {}), capture=nullcontext, autotune=False)
    sigs = {f"g{i}": SimpleNamespace(kind="decode") for i in range(4)}
    funcs = {"g0": first_graph, "g1": later_graph, "g2": later_graph, "g3": later_graph}
    capture.capture_forwards(
        funcs,
        sigs,
        session=session,
        device="cuda:0",
        stream=stream,
        pool=None,
        compile_decoder=False,
    )
    # Cleanup must fire ONCE on g0, then rebase capture_baseline so g1..g3 do not repeatedly flush.
    assert len(empty_cache_calls) == 1
