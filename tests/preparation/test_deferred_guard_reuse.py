# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit and CUDA tests for stripped GuardManager reuse across DeferredCompiledForward."""

from __future__ import annotations

import gc
import os
import weakref
from types import SimpleNamespace

import pytest
import torch

from ignition.preparation import aot, host_memory


def _make_fake_guards():
    return SimpleNamespace(
        diff_guard_root=object(),
        diff_guard_sources={"a"},
        code_parts=["x == 1"],
        verbose_code_parts=["x == 1 # verbose"],
        cache_entry=None,
        extra_state=None,
    )


def test_extract_reusable_guard_manager_strips_metadata_and_pops_backend_id():
    class DummyObj:
        def __init__(self, **kw):
            self.__dict__.update(kw)

    backend = DummyObj()
    fn_globals = {"__compiled_fn_0": backend, "unrelated": 123}
    fn = DummyObj()
    fn.__globals__ = fn_globals
    guards = _make_fake_guards()
    state = DummyObj(
        guard_manager=guards,
        guards_state=b"serialized-guard-bytes",
        backend_id="__compiled_fn_0",
        compiled_fn=backend,
    )
    bound = DummyObj(artifact=DummyObj(_artifacts=state, fn=fn))

    w_backend = weakref.ref(backend)
    w_bound = weakref.ref(bound)

    extracted_gm, digest = aot._extract_reusable_guard_manager(bound)
    assert extracted_gm is guards
    assert digest == aot._guards_state_digest(b"serialized-guard-bytes")
    assert guards.diff_guard_root is None
    assert guards.diff_guard_sources == set()
    assert guards.code_parts == []
    assert guards.verbose_code_parts is None
    assert "__compiled_fn_0" not in fn_globals
    assert fn_globals["unrelated"] == 123

    # Dropping bound and backend must collect backend even while extracted_gm + fn_globals stay live.
    del bound, state, backend
    gc.collect()
    assert w_bound() is None
    assert w_backend() is None


def test_extract_reusable_guard_manager_rejects_non_standalone_guards():
    guards = _make_fake_guards()
    guards.cache_entry = object()
    state = SimpleNamespace(
        guard_manager=guards,
        guards_state=b"bytes",
        backend_id="__compiled_fn_0",
    )
    bound = SimpleNamespace(artifact=SimpleNamespace(_artifacts=state, fn=SimpleNamespace(__globals__={})))
    assert aot._extract_reusable_guard_manager(bound) == (None, None)


def test_can_retain_deferred_guards_enforces_budget_headroom_and_small_integrated(monkeypatch):
    monkeypatch.setattr(host_memory, "available_bytes", lambda: host_memory._HEADROOM_BYTES + (8 << 30))
    assert aot._can_retain_deferred_guards("cpu", retained_bytes=0) is True
    assert aot._can_retain_deferred_guards("cpu", retained_bytes=aot._DEFERRED_GUARD_BUDGET_BYTES) is False

    # Tight host headroom disables retention.
    monkeypatch.setattr(host_memory, "available_bytes", lambda: host_memory._HEADROOM_BYTES + (1 << 30))
    assert aot._can_retain_deferred_guards("cpu", retained_bytes=0) is False

    # Small integrated GPU (<= 16 GiB) disables retention even if host reports ample headroom.
    monkeypatch.setattr(host_memory, "available_bytes", lambda: 64 << 30)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda dev: SimpleNamespace(is_integrated=True))
    monkeypatch.setattr(host_memory, "device_memory_info", lambda dev: (10 << 30, 16 << 30))
    assert aot._can_retain_deferred_guards("cuda:0", retained_bytes=0) is False

    # Large integrated GPU (128 GiB GB10) with ample free RAM enables retention.
    monkeypatch.setattr(host_memory, "device_memory_info", lambda dev: (96 << 30, 128 << 30))
    assert aot._can_retain_deferred_guards("cuda:0", retained_bytes=0) is True

    # Large integrated GPU with tight free device memory disables retention.
    monkeypatch.setattr(host_memory, "device_memory_info", lambda dev: (host_memory._HEADROOM_BYTES + (1 << 30), 128 << 30))
    assert aot._can_retain_deferred_guards("cuda:0", retained_bytes=0) is False

    # Configured headroom_bytes > _HEADROOM_BYTES is honored on integrated unified-memory GPUs.
    monkeypatch.setattr(host_memory, "available_bytes", lambda: 18 << 30)
    monkeypatch.setattr(host_memory, "device_memory_info", lambda dev: (18 << 30, 128 << 30))
    assert aot._can_retain_deferred_guards("cuda:0", retained_bytes=0, headroom_bytes=16 << 30) is False
    assert aot._can_retain_deferred_guards("cuda:0", retained_bytes=0, headroom_bytes=12 << 30) is True

    # Configured override below/above the 8 GiB floor governs integrated guard retention.
    monkeypatch.setattr(host_memory, "available_bytes", lambda: 10 << 30)
    monkeypatch.setattr(host_memory, "device_memory_info", lambda dev: (10 << 30, 128 << 30))
    assert aot._can_retain_deferred_guards("cuda:0", retained_bytes=0) is False
    with host_memory.integrated_headroom_bytes_override(2 << 30):
        assert aot._can_retain_deferred_guards("cuda:0", retained_bytes=0) is True
        assert aot._can_retain_deferred_guards("cuda:0", retained_bytes=0, headroom_bytes=4 << 30) is True
    monkeypatch.setattr(host_memory, "available_bytes", lambda: 14 << 30)
    monkeypatch.setattr(host_memory, "device_memory_info", lambda dev: (14 << 30, 128 << 30))
    assert aot._can_retain_deferred_guards("cuda:0", retained_bytes=0) is True
    with host_memory.integrated_headroom_bytes_override(12 << 30):
        assert aot._can_retain_deferred_guards("cuda:0", retained_bytes=0) is False

    # Discrete GPU VRAM headroom_bytes does not falsely disable host-RAM guard retention,
    # and integrated_headroom_bytes_override leaves the 8 GiB discrete floor unchanged.
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda dev: SimpleNamespace(is_integrated=False))
    monkeypatch.setattr(host_memory, "available_bytes", lambda: 18 << 30)
    assert aot._can_retain_deferred_guards("cuda:0", retained_bytes=0, headroom_bytes=16 << 30) is True
    with host_memory.integrated_headroom_bytes_override(2 << 30):
        monkeypatch.setattr(host_memory, "available_bytes", lambda: 10 << 30)
        assert aot._can_retain_deferred_guards("cuda:0", retained_bytes=0) is False
    with host_memory.integrated_headroom_bytes_override(32 << 30):
        monkeypatch.setattr(host_memory, "available_bytes", lambda: 18 << 30)
        assert aot._can_retain_deferred_guards("cuda:0", retained_bytes=0) is True


def test_deferred_compiled_forward_forwards_and_clears_guards_once(tmp_path):
    calls = []
    gm = _make_fake_guards()
    digest = aot._guards_state_digest(b"guards")
    fake_bound = SimpleNamespace(cache_hit=False, execution_identity=None, prepare_capture=lambda: 0)

    class FakeCache:
        root = tmp_path

        def _load(self, owner, path, *, required=False, before_run=None, guard_manager=None, guards_state_digest=None):
            calls.append((required, guard_manager, guards_state_digest))
            return fake_bound

    deferred = aot.DeferredCompiledForward(
        cache=FakeCache(),
        owner=object(),
        path=tmp_path / "fwd.bin",
        cache_hit=True,
        capture_allocation_sizes=(1024,),
        execution_identity="exec-1",
        _guard_manager=gm,
        _guards_state_digest=digest,
    )
    bound = deferred.materialize_for_capture()
    assert bound is fake_bound
    assert calls == [(True, gm, digest)]
    assert deferred._guard_manager is None
    assert deferred._guards_state_digest is None


def test_load_with_reused_guards_skips_rebuild_checks_digest_and_restores_verbose_on_mismatch(tmp_path, monkeypatch):
    """Exercise ForwardCache._load with matching digest, mismatched digest, and failing guard_check."""
    from torch._dynamo import package

    guard_state_loads = []
    guard_manager_loads = []

    class FakeGuardManager:
        def __init__(self, *, allow: bool, verbose_parts):
            self.allow = allow
            self.verbose_code_parts = verbose_parts
            self.checked_locals = []

        def check(self, f_locals):
            self.checked_locals.append(f_locals)
            return self.allow

        def check_verbose(self, f_locals):
            return f"verbose-mismatch:{sorted(f_locals)}"

    class FakeCompiledFn:
        def __call__(self, *args, **kwargs):
            if aot._CHECK_BINDINGS.get():
                raise aot._BindingsChecked()
            return "ran"

    disk_guards_state = b"guards-state-v1"

    def _orig_load_guards_state(raw):
        guard_state_loads.append(bytes(raw))
        return ("parsed-state", bytes(raw))

    def _orig_load_guard_manager(state, code, globs):
        guard_manager_loads.append(state)
        allow = state[1] == disk_guards_state and "mutated" not in str(globs.get("tag", ""))
        return FakeGuardManager(allow=allow, verbose_parts=["rebuilt"])

    monkeypatch.setattr(package, "load_guards_state", _orig_load_guards_state)
    monkeypatch.setattr(package, "load_guard_manager", _orig_load_guard_manager)

    class FakeAOTCompiledFunction:
        def __init__(self):
            compiled_fn = FakeCompiledFn()

            def _fn(forward):
                return compiled_fn(forward)

            self.fn = _fn
            self._artifacts = SimpleNamespace(
                compiled_fn=compiled_fn,
                original_code="code",
                backend_id="__compiled_fn_0",
                guards_state=disk_guards_state,
                guard_manager=None,
            )
            gs = package.load_guards_state(self._artifacts.guards_state)
            self._artifacts.guard_manager = package.load_guard_manager(
                gs, self._artifacts.original_code, self.fn.__globals__,
            )

        def prepare_f_locals(self, forward):
            return {"forward": forward}

        def guard_check(self, forward):
            return self._artifacts.guard_manager.check(self.prepare_f_locals(forward))

        def __call__(self, forward):
            return self.fn(forward)

    monkeypatch.setattr(torch.compiler, "load_compiled_function", lambda _file: FakeAOTCompiledFunction())
    monkeypatch.setattr(aot, "bind_device", lambda *a, **kw: aot.nullcontext())
    monkeypatch.setattr(aot, "release_unused", lambda **kw: None)

    cache = aot.ForwardCache.__new__(aot.ForwardCache)
    cache.root, cache.device, cache.options = tmp_path, torch.device("cpu"), {}
    bin_path = tmp_path / "entry.bin"
    bin_path.write_bytes(b"dummy")

    # 1. Matching digest reuses stripped GuardManager with 0 rebuild calls and still executes check().
    reused_gm = FakeGuardManager(allow=True, verbose_parts=None)
    bound = cache._load(
        "fwd-obj",
        bin_path,
        required=True,
        guard_manager=reused_gm,
        guards_state_digest=aot._guards_state_digest(disk_guards_state),
    )
    assert bound.artifact._artifacts.guard_manager is reused_gm
    assert guard_state_loads == []
    assert guard_manager_loads == []
    assert reused_gm.checked_locals == [{"forward": "fwd-obj"}]

    # 2. Mismatched on-disk guards_state digest falls back to rebuilding guards.
    bound_rebuilt = cache._load(
        "fwd-obj",
        bin_path,
        required=True,
        guard_manager=reused_gm,
        guards_state_digest=aot._guards_state_digest(b"different-guards-state"),
    )
    assert bound_rebuilt.artifact._artifacts.guard_manager is not reused_gm
    assert guard_state_loads == [disk_guards_state]
    assert len(guard_manager_loads) == 1

    # 3. Failing guard_check on reused stripped GuardManager reloads verbose guards for BindingMismatch.
    guard_state_loads.clear()
    guard_manager_loads.clear()
    failing_gm = FakeGuardManager(allow=False, verbose_parts=None)
    with pytest.raises(aot.BindingMismatch, match="verbose-mismatch"):
        cache._load(
            "mutated-fwd",
            bin_path,
            required=True,
            guard_manager=failing_gm,
            guards_state_digest=aot._guards_state_digest(disk_guards_state),
        )
    assert guard_state_loads == [disk_guards_state]
    assert len(guard_manager_loads) == 1


def test_prepare_many_and_prepare_ranks_stream_guard_retention_headroom_and_budget_cutoff(tmp_path, monkeypatch):
    """Exercise stream=True guard retention, headroom gating, and budget cutoff in _prepare_many and _prepare_ranks."""
    from contextlib import nullcontext
    from types import MappingProxyType

    import torch.distributed as dist

    from ignition.preparation import compile_pool, inductor_tuning

    def _make_bound(owner, tag: str):
        backend = SimpleNamespace(_cuda_allocation_sizes=(1024,), _tuning_frozen=False)

        def _fn(_owner):
            return None

        _fn.__globals__[f"__compiled_fn_{tag}"] = backend
        guards = _make_fake_guards()
        state = SimpleNamespace(
            guard_manager=guards,
            guards_state=f"guards-{tag}".encode(),
            backend_id=f"__compiled_fn_{tag}",
            compiled_fn=backend,
        )
        artifact = SimpleNamespace(_artifacts=state, fn=_fn)
        return aot.BoundForward(artifact, owner, True, execution_identity=f"exec-{tag}"), guards

    monkeypatch.setattr(aot, "_guard_code_cache", lambda _path: nullcontext())
    monkeypatch.setattr(aot, "release_unused", lambda *args, **kwargs: None)
    monkeypatch.setattr(aot, "_save_compiled_function", lambda _artifact, _path: None)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda _dev: SimpleNamespace(synchronize=lambda: None))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _dev: SimpleNamespace(is_integrated=True))
    monkeypatch.setattr(host_memory, "available_bytes", lambda: 20 << 30)
    monkeypatch.setattr(host_memory, "device_memory_info", lambda _dev: (20 << 30, 128 << 30))
    # Budget allows exactly 1 retained forward so the 2nd forward must hit the cutoff.
    monkeypatch.setattr(aot, "_DEFERRED_GUARD_BUDGET_BYTES", aot._DEFERRED_GUARD_ESTIMATE_BYTES)

    # 1. _prepare_many(..., stream=True): retains first forward's GuardManager, cuts off second by budget.
    cache_many = aot.ForwardCache.__new__(aot.ForwardCache)
    cache_many.root = tmp_path / "many"
    cache_many.root.mkdir()
    cache_many.device = torch.device("cuda:0")
    cache_many.headroom_bytes = 8 << 30
    cache_many.options = MappingProxyType({})
    cache_many.compile_workers = None
    cache_many.lock_gpu_clocks = False

    guards_by_name = {}
    fwds = {"a": SimpleNamespace(), "b": SimpleNamespace()}
    sigs = {"a": ("decode", 1, 1), "b": ("decode", 2, 2)}

    def _restore_many(forward, *, name, signature, deferred=False, before_run=None):
        return SimpleNamespace(cache_hit=True, capture_allocation_sizes=(1024,)), cache_many.root / f"{name}.bin"

    def _load_many(forward, path, *, required=False, before_run=None):
        bound, gm = _make_bound(forward, path.stem)
        guards_by_name[path.stem] = gm
        return bound

    monkeypatch.setattr(cache_many, "_restore", _restore_many)
    monkeypatch.setattr(cache_many, "_load", _load_many)
    monkeypatch.setattr(cache_many, "_warm", lambda bound, *a, **kw: bound)
    monkeypatch.setattr(
        inductor_tuning, "InductorSelections",
        lambda *a, **kw: SimpleNamespace(release=lambda _b: None),
    )

    result_many = cache_many._prepare_many(
        fwds, sigs, progress=None, coordinator=None, materialize=None,
        warmup=nullcontext, before_run=None, stream=True,
    )
    assert result_many["a"]._guard_manager is guards_by_name["a"]
    assert result_many["a"]._guards_state_digest == aot._guards_state_digest(b"guards-a")
    assert result_many["b"]._guard_manager is None
    assert result_many["b"]._guards_state_digest is None

    # Tight integrated self.headroom_bytes (18 GiB with 20 GiB available) disables retention on all forwards.
    cache_many.headroom_bytes = 18 << 30
    result_tight = cache_many._prepare_many(
        fwds, sigs, progress=None, coordinator=None, materialize=None,
        warmup=nullcontext, before_run=None, stream=True,
    )
    assert result_tight["a"]._guard_manager is None
    assert result_tight["b"]._guard_manager is None

    # 2. _prepare_ranks(..., stream=True): retains first forward, cuts off second, honors self.headroom_bytes.
    monkeypatch.setattr(dist, "get_rank", lambda group=None: 0)
    monkeypatch.setattr(dist, "barrier", lambda group=None: None)
    monkeypatch.setattr(dist, "all_gather_object", lambda out, obj, group=None: out.__setitem__(0, obj))
    monkeypatch.setattr(aot, "_share_artifacts", lambda *a, **kw: None)
    monkeypatch.setattr(
        compile_pool, "compiler_resources",
        lambda *a, **kw: compile_pool.CompilerResources(1, 20 << 30, 1, 34 << 30, 8 << 30),
    )
    monkeypatch.setattr(aot, "_CompilationHeartbeat", lambda group, size: SimpleNamespace(
        collective_error=None,
        poll=lambda: None,
        next_completed=lambda pending: pending.pop(0),
        close_compiler=lambda scope, _comp, closing_status=None: scope.close(),
        wait_for_peers=lambda _status: None,
    ))

    class FakeRankSelections:
        def __init__(self, *a, **kw):
            pass

        def register(self, _bound):
            pass

        def _check(self, failure):
            if failure is not None:
                raise RuntimeError(failure)

        def warm(self, _bound, _warmup, *, before_run=None):
            return False

        def freeze(self, _bound, *, update_serialized=True):
            pass

        def release(self, _bound):
            pass

    monkeypatch.setattr(inductor_tuning, "InductorSelections", FakeRankSelections)
    cache_ranks = aot.ForwardCache.__new__(aot.ForwardCache)
    cache_ranks.root = tmp_path / "ranks"
    cache_ranks.root.mkdir()
    cache_ranks.device = torch.device("cuda:0")
    cache_ranks.headroom_bytes = 8 << 30
    cache_ranks.options = MappingProxyType({})
    cache_ranks.compile_workers = None
    cache_ranks.lock_gpu_clocks = False

    rank_guards = {}

    def _restore_ranks(forward, *, name, signature, deferred=False, before_run=None):
        return SimpleNamespace(cache_hit=True, capture_allocation_sizes=(1024,)), cache_ranks.root / f"{name}.bin"

    def _load_ranks(forward, path, *, required=False, before_run=None):
        bound, gm = _make_bound(forward, path.stem)
        rank_guards[path.stem] = gm
        return bound

    monkeypatch.setattr(cache_ranks, "_restore", _restore_ranks)
    monkeypatch.setattr(cache_ranks, "_load", _load_ranks)
    monkeypatch.setattr(cache_ranks, "_allocation_sizes", lambda _p: (1024,))

    coordinator = SimpleNamespace(
        group=object(), ranks=(0,), hosts=("gb10-a",), spans_hosts=False,
        local_ranks=1, barrier=lambda _k, _r: None,
    )
    result_ranks = cache_ranks._prepare_ranks(
        fwds, sigs, coordinator, progress=lambda _msg: None,
        materialize=None, warmup=nullcontext, before_run=None, stream=True,
    )
    assert result_ranks["a"]._guard_manager is rank_guards["a.shared"]
    assert result_ranks["a"]._guards_state_digest == aot._guards_state_digest(b"guards-a.shared")
    assert result_ranks["b"]._guard_manager is None
    assert result_ranks["b"]._guards_state_digest is None

    cache_ranks.headroom_bytes = 18 << 30
    result_ranks_tight = cache_ranks._prepare_ranks(
        fwds, sigs, coordinator, progress=lambda _msg: None,
        materialize=None, warmup=nullcontext, before_run=None, stream=True,
    )
    assert result_ranks_tight["a"]._guard_manager is None
    assert result_ranks_tight["b"]._guard_manager is None


class _TinyCudaForward:
    def __init__(self, scale: int, device: torch.device):
        self.scale = scale
        self.x = torch.arange(64, dtype=torch.float32, device=device)
        self.out = torch.zeros(64, dtype=torch.float32, device=device)

    def __call__(self):
        self.out.copy_(self.x * float(self.scale) + 1.0)
        return self.out


@pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1" or not torch.cuda.is_available(),
    reason="requires FLARE_RUN_CUDA_TESTS=1 and a CUDA GPU",
)
def test_deferred_guard_reuse_real_aot_forward_cuda(tmp_path, monkeypatch):
    """End-to-end CUDA test: defer real aot_forward, verify backend release, zero guard rebuild, parity, and mutation rejection."""
    from torch._dynamo import package

    device = torch.device("cuda", torch.cuda.current_device())

    fwd = _TinyCudaForward(scale=3, device=device)
    cache = aot.ForwardCache(namespace={"test": "deferred_guard_reuse"}, device=device, root=tmp_path)
    path = tmp_path / "tiny.bin"
    artifact = aot.aot_forward(fwd, options=cache.options)
    aot._save_compiled_function(artifact, path)
    del artifact
    gc.collect()

    loaded = cache._load(fwd, path, required=True)
    w_backend = weakref.ref(loaded.backend)
    w_inductor = weakref.ref(loaded.backend.artifact)
    gm, digest = aot._extract_reusable_guard_manager(loaded)
    assert gm is not None and digest is not None

    deferred = aot.DeferredCompiledForward(
        cache=cache,
        owner=fwd,
        path=path,
        cache_hit=True,
        capture_allocation_sizes=loaded.capture_allocation_sizes,
        _guard_manager=gm,
        _guards_state_digest=digest,
    )
    del loaded, gm
    gc.collect()
    assert w_backend() is None
    assert w_inductor() is None

    # Materialize must NOT call load_guard_manager or load_guards_state on matching digest.
    guard_rebuild_calls = []
    orig_lgm = package.load_guard_manager

    def _spy_lgm(*args, **kwargs):
        guard_rebuild_calls.append(True)
        return orig_lgm(*args, **kwargs)

    monkeypatch.setattr(package, "load_guard_manager", _spy_lgm)
    materialized = deferred.materialize_for_capture()
    assert guard_rebuild_calls == []
    assert deferred._guard_manager is None
    fwd.out.zero_()
    materialized()
    torch.cuda.synchronize(device)
    torch.testing.assert_close(fwd.out, fwd.x * 3.0 + 1.0)

    # Mutating a guarded attribute on a fresh deferred reload must still fail closed with BindingMismatch
    # and fall back to verbose guard reconstruction for diagnostics.
    loaded2 = cache._load(fwd, path, required=True)
    gm2, digest2 = aot._extract_reusable_guard_manager(loaded2)
    del loaded2
    guard_rebuild_calls.clear()
    fwd.scale = 7
    with pytest.raises(aot.BindingMismatch):
        cache._load(fwd, path, required=True, guard_manager=gm2, guards_state_digest=digest2)
    assert len(guard_rebuild_calls) == 1
