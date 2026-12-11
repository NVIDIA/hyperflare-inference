# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for tight-VRAM preparation hooks and Recipe.host_offload_bytes."""

from __future__ import annotations

from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import torch

from ignition.declaration import Checkpoint, RankCosts, Recipe
from ignition.parameters import RecipeParameters
from ignition.preparation import capture, compile_pool, core_storage, examples, execution, host_memory, runtime_core
from ignition.preparation.runtime_core import (
    CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH,
    CUDA_GRAPH_INSTANTIATE_FLAG_USE_NODE_PRIORITY,
    PERMITTED_CUDA_GRAPH_INSTANTIATE_FLAGS,
    RecordedExportGraph,
)
from ignition.preparation.tuning import RecordedPreparationSession


def test_recipe_host_offload_bytes_subtracts_per_rank_and_validates():
    ckpt = Checkpoint(
        alias="test-model",
        repository="org/test-model",
        revision="a" * 40,
        architecture="TestForCausalLM",
        stored_bytes=300 << 30,
        device_bytes=240 << 30,
        draft_bytes=0,
    )
    ranks = {3: RankCosts(1024, 1024, 1 << 30), 4: RankCosts(1024, 1024, 1 << 30)}
    recipe = Recipe(
        name="test_offload",
        served_model_name="Test-Model",
        prepare=lambda *a, **kw: None,
        usage=lambda *a, **kw: (),
        checkpoints=(ckpt,),
        context=4096,
        page_tokens=128,
        parameters=RecipeParameters(),
        ranks=ranks,
        host_offload_bytes=lambda world: (4 << 30) if world == 3 else 0,
    )
    assert recipe.base_weights_bytes(ckpt, 3, None) == (80 << 30) - (4 << 30)
    assert recipe.base_weights_bytes(ckpt, 4, None) == (60 << 30)

    # Clamps at 0 when host_offload_bytes exceeds per-rank device bytes.
    clamped = Recipe(
        name="clamped",
        served_model_name="Test-Model",
        prepare=lambda *a, **kw: None,
        usage=lambda *a, **kw: (),
        checkpoints=(ckpt,),
        context=4096,
        page_tokens=128,
        parameters=RecipeParameters(),
        ranks=ranks,
        host_offload_bytes=lambda world: 100 << 30,
    )
    assert clamped.base_weights_bytes(ckpt, 3, None) == 0

    with pytest.raises(TypeError, match="callable"):
        Recipe(
            name="bad_cb",
            served_model_name="Test-Model",
            prepare=lambda *a, **kw: None,
            usage=lambda *a, **kw: (),
            checkpoints=(ckpt,),
            context=4096,
            page_tokens=128,
            parameters=RecipeParameters(),
            ranks=ranks,
            host_offload_bytes=123,  # type: ignore[arg-type]
        )

    for bad_value in (-1, True):
        bad_return = Recipe(
            name="bad_ret",
            served_model_name="Test-Model",
            prepare=lambda *a, **kw: None,
            usage=lambda *a, **kw: (),
            checkpoints=(ckpt,),
            context=4096,
            page_tokens=128,
            parameters=RecipeParameters(),
            ranks=ranks,
            host_offload_bytes=lambda world, v=bad_value: v,
        )
        with pytest.raises(ValueError, match="nonnegative int"):
            bad_return.base_weights_bytes(ckpt, 3, None)


def test_scratch_pool_retire_discard_unbacked_inactive_live_and_stale_va(monkeypatch):
    synced: list[object] = []
    emptied: list[bool] = []
    materialized: list[bool] = []

    monkeypatch.setattr(torch.cuda, "synchronize", lambda dev=None: synced.append(dev))
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: emptied.append(True))

    def _make_pool(block_state: str, *, unbacked=None, storage_error=None):
        pool = object.__new__(core_storage.ScratchPool)
        pool.storage = SimpleNamespace(
            device=torch.device("cpu"),
            gpudirect=False,
            cuda=None,
            mappings={},
            error=storage_error,
        )
        pool.pool = object()
        pool.pool_id = (1, 1)
        pool.unbacked = list([(0x1000, 4096)] if unbacked is None else unbacked)
        pool.materialize = lambda: (materialized.append(True), pool.unbacked.clear())
        monkeypatch.setattr(
            core_storage,
            "_pool_memory_snapshot",
            lambda device, pool_id: [{"address": 0x1000, "blocks": [{"state": block_state, "size": 4096}]}],
        )
        return pool

    # Retiring a backed pool works cleanly without touching unbacked paths.
    p_backed = _make_pool("inactive", unbacked=[])
    p_backed.retire()
    assert p_backed.pool is None

    # Default discard_unbacked=False refuses to retire unbacked pool.
    p_refuse = _make_pool("inactive")
    with pytest.raises(RuntimeError, match="materialize"):
        p_refuse.retire()

    # discard_unbacked=True with all blocks inactive skips materialize() and synchronizes.
    p_inactive = _make_pool("inactive")
    p_inactive.retire(discard_unbacked=True)
    assert p_inactive.unbacked == []
    assert p_inactive.pool is None
    assert materialized == []
    assert len(synced) == 1

    # discard_unbacked=True propagates sticky CoreStorage error after empty_cache().
    p_err = _make_pool("inactive", storage_error=RuntimeError("sticky unmap error"))
    with pytest.raises(RuntimeError, match="sticky unmap error"):
        p_err.retire(discard_unbacked=True)

    # discard_unbacked=True with any live block falls back to materialize().
    p_live = _make_pool("active_allocated")
    p_live.retire(discard_unbacked=True)
    assert p_live.unbacked == []
    assert p_live.pool is None
    assert materialized == [True]

    # materialize() reconciles against owned pool segments and storage.mappings so stale VAs are skipped.
    remapped_addrs: list[tuple[int, int, bool]] = []
    monkeypatch.setattr(
        core_storage,
        "DeviceRegion",
        lambda cuda, addr, size, dev, *, gpudirect=False: remapped_addrs.append((addr, size, gpudirect)),
    )
    p_reconcile = object.__new__(core_storage.ScratchPool)
    p_reconcile.storage = SimpleNamespace(
        device=torch.device("cpu"),
        gpudirect=True,
        cuda=object(),
        mappings={0x2000: SimpleNamespace(nbytes=8192)},
        error=None,
    )
    p_reconcile.pool = object()
    p_reconcile.pool_id = (1, 2)
    p_reconcile.unbacked = [(0x1000, 4096), (0x2000, 8192)]
    monkeypatch.setattr(
        core_storage,
        "_pool_memory_snapshot",
        lambda device, pool_id: [{"address": 0x2000, "blocks": [{"state": "active_allocated", "size": 8192}]}],
    )
    p_reconcile.materialize()
    assert remapped_addrs == [(0x2000, 8192, True)]
    assert p_reconcile.unbacked == []


def test_declaration_pool_explicit_flush_and_retire():
    events: list[str] = []

    class _FakePool:
        def __init__(self, idx: int):
            self.idx = idx
            self.unbacked: list[tuple[int, int]] = []

        def __enter__(self):
            events.append(f"enter:{self.idx}")
            return self

        def __exit__(self, *exc):
            events.append(f"exit:{self.idx}")

        def release_backing(self):
            events.append(f"release:{self.idx}")
            self.unbacked.append((self.idx, 128))

        def retire(self, *, discard_unbacked=False):
            events.append(f"retire:{self.idx}:{discard_unbacked}")
            self.unbacked.clear()

    ex: dict = {}
    with pytest.raises(TypeError, match="strings"):
        examples.set_declaration_pool(ex, _FakePool(0), exclude_prefixes=(123,))  # type: ignore[arg-type]

    p0 = _FakePool(0)
    p1 = _FakePool(1)
    examples.set_declaration_pool(ex, p0, exclude_prefixes=("keep.",))
    t1 = examples.declaration_tensor(ex, "a.buf", (25,), torch.float32, "cpu")
    t_keep = examples.declaration_tensor(ex, "keep.buf", (10,), torch.float32, "cpu")
    assert t1.shape == (25,)
    assert "enter:0" in events

    # Explicit phase-boundary flush releases p0 and installs p1 while keeping excluded tensors intact.
    flushed = examples.flush_declaration_pool(ex, next_pool=p1)
    assert flushed is p0
    assert "release:0" in events
    t2 = examples.declaration_tensor(ex, "b.buf", (25,), torch.float32, "cpu")
    assert t2.shape == (25,)
    assert "enter:1" in events

    # Excluded key returns the exact same storage; evicted key allocates fresh in p1.
    t_keep_again = examples.declaration_tensor(ex, "keep.buf", (10,), torch.float32, "cpu")
    assert t_keep_again.data_ptr() == t_keep.data_ptr()
    t1_again = examples.declaration_tensor(ex, "a.buf", (25,), torch.float32, "cpu")
    assert t1_again.data_ptr() != t1.data_ptr()

    # retire_declaration_pools retires both p0 (previously flushed) and active p1 cleanly.
    examples.retire_declaration_pools(ex)
    assert "retire:0:True" in events
    assert "retire:1:True" in events


def test_worker_device_bytes_override_and_tuning_growth_bytes_override(monkeypatch):
    with pytest.raises(ValueError):
        with compile_pool.worker_device_bytes_override(0):
            pass
    with pytest.raises(ValueError):
        with host_memory.tuning_growth_bytes_override(-1):
            pass
    with pytest.raises(ValueError):
        host_memory.candidate_scratch_limit("cuda:0", tuning_growth_bytes=-1)
    with pytest.raises(ValueError):
        host_memory.tuning_limits("cuda:0", 4, tuning_growth_bytes=True)  # type: ignore[arg-type]

    # None overrides are no-ops.
    with compile_pool.worker_device_bytes_override(None):
        assert compile_pool._default_discrete_worker_device_bytes() == compile_pool._DISCRETE_WORKER_DEVICE_BYTES
    with host_memory.tuning_growth_bytes_override(None):
        assert host_memory._default_tuning_growth_bytes() == host_memory._TUNING_GROWTH_BYTES

    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda dev: SimpleNamespace(is_integrated=False))
    monkeypatch.setattr(host_memory, "device_memory_info", lambda dev: (1200 << 20, 96 << 30))
    monkeypatch.setattr(compile_pool, "device_memory_info", lambda dev: (1200 << 20, 96 << 30))
    monkeypatch.setattr(host_memory, "available_bytes", lambda: 128 << 30)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)

    # Default _TUNING_GROWTH_BYTES (1 GiB) with 512 MiB headroom exceeds 1200 MiB free -> race floor 1.
    _, default_race = host_memory.tuning_limits("cuda:0", 4, headroom_bytes=512 << 20)
    assert default_race == 1

    # Override growth to 128 MiB -> leaves 560 MiB usable (140 MiB race budget) and restores on exit.
    with host_memory.tuning_growth_bytes_override(128 << 20):
        workers, race = host_memory.tuning_limits("cuda:0", 4, headroom_bytes=512 << 20)
        assert workers >= 1 and race == (560 << 20) // 4
        assert host_memory.candidate_scratch_limit("cuda:0", headroom_bytes=512 << 20) == (560 << 20)
    assert host_memory._default_tuning_growth_bytes() == host_memory._TUNING_GROWTH_BYTES

    # Small-SoC integrated GPU preserves explicit override > 128 MiB without silently clamping.
    _, growth_small_default, _ = host_memory._integrated_tuning_budget(8 << 30)
    assert growth_small_default == host_memory._SMALL_INTEGRATED_TUNING_GROWTH_BYTES
    _, growth_small_explicit, _ = host_memory._integrated_tuning_budget(8 << 30, tuning_growth_bytes=256 << 20)
    assert growth_small_explicit == 256 << 20

    # worker_device_bytes_override lowers discrete per-worker estimate while honoring explicit headroom_bytes.
    with compile_pool.worker_device_bytes_override(320 << 20):
        res = compile_pool.compiler_resources("cuda:0", headroom_bytes=512 << 20, compile_workers=4)
        assert res.capacity == (1200 - 512) // 320
    assert compile_pool._default_discrete_worker_device_bytes() == compile_pool._DISCRETE_WORKER_DEVICE_BYTES


def test_graph_instantiation_flags_validation_merge_and_roundtrip(monkeypatch):
    class _FakeGraph:
        def __init__(self, template=1234, executable=5678):
            self._template = template
            self._executable = executable

        def raw_cuda_graph(self):
            return self._template

        def raw_cuda_graph_exec(self):
            return self._executable

    monkeypatch.setattr(
        runtime_core,
        "_executable_instantiation_flags",
        lambda graph: CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH,
    )

    graph = _FakeGraph()
    assert execution.graph_instantiation_flags(graph) is None

    # Setting USE_NODE_PRIORITY preserves AUTO_FREE_ON_LAUNCH already on the live executable.
    combined = execution.set_graph_instantiation_flags(graph, CUDA_GRAPH_INSTANTIATE_FLAG_USE_NODE_PRIORITY)
    assert combined == (CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH | CUDA_GRAPH_INSTANTIATE_FLAG_USE_NODE_PRIORITY)
    assert execution.graph_instantiation_flags(graph) == combined

    # Explicit 0 stays distinct from None; passing None clears the override.
    execution.set_graph_instantiation_flags(graph, 0)
    assert execution.graph_instantiation_flags(graph) == CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH
    execution.set_graph_instantiation_flags(graph, None)
    assert execution.graph_instantiation_flags(graph) is None

    # Rejects invalid flag bitmasks, bool, RecordedExportGraph, metadata-wrapped, and non-retained templates.
    for bad in (-1, ~PERMITTED_CUDA_GRAPH_INSTANTIATE_FLAGS & 0xFF, True):
        with pytest.raises(ValueError):
            execution.set_graph_instantiation_flags(graph, bad)  # type: ignore[arg-type]

    recorded = object.__new__(RecordedExportGraph)
    with pytest.raises(ValueError, match="retained CUDA graph template"):
        execution.set_graph_instantiation_flags(recorded, CUDA_GRAPH_INSTANTIATE_FLAG_USE_NODE_PRIORITY)

    meta_graph = _FakeGraph()
    meta_graph._flare_graph_metadata = object()
    with pytest.raises(ValueError, match="retained CUDA graph template"):
        execution.set_graph_instantiation_flags(meta_graph, CUDA_GRAPH_INSTANTIATE_FLAG_USE_NODE_PRIORITY)

    released_graph = _FakeGraph(template=0)
    with pytest.raises(ValueError, match="retained CUDA graph template"):
        execution.set_graph_instantiation_flags(released_graph, CUDA_GRAPH_INSTANTIATE_FLAG_USE_NODE_PRIORITY)


def test_session_auxiliary_streams_and_multi_stream_seeding(monkeypatch):
    session = object.__new__(RecordedPreparationSession)
    synced: list[int] = []

    class _FakeStream:
        def __init__(self, handle: int):
            self.cuda_stream = handle

        def synchronize(self):
            synced.append(self.cuda_stream)

    s0 = _FakeStream(101)
    s1 = _FakeStream(202)
    s2 = _FakeStream(303)
    session._scratch_arena = SimpleNamespace(_auxiliary_stream=s0)
    session._extra_auxiliary_streams = []

    with pytest.raises(TypeError, match="CUDA stream"):
        session.add_auxiliary_streams("not-a-stream")

    session.add_auxiliary_streams((s1, s2, s1, None))
    assert capture._explicit_side_stream_handles(session) == (101, 202, 303)
    assert capture._explicit_side_stream_handles(session, exclude_streams=(s1,)) == (101, 303)

    # Single-use @contextmanager pool stub proves _seed_auxiliary_workspaces creates a fresh
    # torch.cuda.use_mem_pool context per stream (never re-entering a spent generator).
    pool_entries = 0
    stream_entries: list[int] = []

    @contextmanager
    def _single_use_pool(pool):
        nonlocal pool_entries
        pool_entries += 1
        yield

    @contextmanager
    def _fake_device(dev):
        yield

    @contextmanager
    def _fake_stream_ctx(s):
        stream_entries.append(s.cuda_stream)
        yield

    monkeypatch.setattr(torch.cuda, "device", _fake_device)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "stream", _fake_stream_ctx)
    monkeypatch.setattr(torch.cuda, "use_mem_pool", _single_use_pool)
    monkeypatch.setattr(torch, "empty", lambda shape, dtype=None, device=None: torch.zeros((4, 4) if len(shape) == 2 else (4,), dtype=torch.float32))
    monkeypatch.setattr(torch, "empty_like", lambda t: torch.zeros_like(t))
    monkeypatch.setattr(torch, "mm", lambda a, b, out=None: out)
    monkeypatch.setattr(torch, "addmm", lambda bias, a, b, out=None: out)
    monkeypatch.setattr(torch, "bmm", lambda a, b, out=None: out)
    monkeypatch.setattr(torch.Tensor, "view", lambda self, *s: self)

    capture._seed_auxiliary_workspaces(session, "cpu", warmup_storage=SimpleNamespace(graph_pool=object()))
    assert pool_entries == 3
    assert stream_entries == [101, 202, 303]
    assert synced == [101, 202, 303]
