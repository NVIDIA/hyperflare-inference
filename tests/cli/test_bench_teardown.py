# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Teardown isolation and fail-closed host-region release in `ignition.cli.bench._measure`."""

from __future__ import annotations

from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel

from ignition.bench import runner
from ignition.cli import bench
from ignition.errors import PreparationError
from ignition.preparation import core_storage, tuning_replicas
from ignition.preparation.selection import BenchmarkSelection


def _fixture_inputs(tmp_path):
    settings = bench.Settings(
        batches=(1,),
        contexts=(512,),
        width=8,
        warmup=1,
        repetitions=1,
        seeds=(0,),
    )
    selection = BenchmarkSelection(batches=(1,), contexts=(512,), width=8)
    plan = SimpleNamespace(
        gpus=(SimpleNamespace(name="GPU", uuid="GPU-0", capability=(12, 0), total_bytes=1),),
        world_size=1,
        concurrency=1,
        prefill_chunk=4096,
        parameter_context=None,
        parameters=SimpleNamespace(to_dict=lambda _context: {}),
        benchmark_selection=selection,
    )
    model = SimpleNamespace(
        model_id="fixture",
        snapshot=lambda _hub: tmp_path,
        checkpoint=SimpleNamespace(repository="example/fixture", revision="main"),
        recipe=SimpleNamespace(prepare=None),
    )
    configuration = SimpleNamespace(directory=lambda _name: tmp_path)
    return model, plan, configuration, settings


class _Region:
    def __init__(
        self,
        events,
        name,
        *,
        fail_with: BaseException | None = None,
        closed: bool = False,
        device_state: dict[str, int] | None = None,
    ):
        self._events = events
        self._name = name
        self._fail_with = fail_with
        self.closed = closed
        self._device_state = device_state

    def close(self):
        suffix = f"@{self._device_state['active']}" if self._device_state is not None else ""
        self._events.append(f"close:{self._name}{suffix}")
        if self._fail_with is not None:
            raise self._fail_with
        self.closed = True


class _Prepared:
    """Fake replicating `PreparedModel.__exit__` unwind-swallow and `closed` contracts."""

    def __init__(
        self,
        events,
        *,
        fail_enter: BaseException | None = None,
        fail_close: BaseException | None = None,
        swallow_on_unwind: bool = True,
        startup_undrained: bool = False,
        storage_ref=None,
    ):
        tokenizer = Tokenizer(WordLevel({"a": 0}, unk_token="a")).to_str()
        self.memory_report = {"rank": 0, "tuning": {"selections": {}}}
        self.server_config = {"assets": {"tokenizer": {"text": tokenizer}}}
        self._events = events
        self._fail_enter = fail_enter
        self._fail_close = fail_close
        self._swallow_on_unwind = swallow_on_unwind
        self._startup_undrained = startup_undrained
        self._storage_ref = storage_ref
        self.closed = False

    def __enter__(self):
        self._events.append("prepared:enter")
        if self._fail_enter is not None:
            raise self._fail_enter
        return self

    def __exit__(self, kind, value, traceback):
        self._events.append("prepared:exit")
        try:
            self.close()
        except BaseException as error:
            if value is None or not self._swallow_on_unwind:
                raise
            value.add_note(f"prepared model cleanup failed: {error!r}")
        return False

    def close(self):
        self._events.append("prepared:close")
        if self._fail_close is not None:
            raise self._fail_close
        if self._storage_ref is not None:
            self._storage_ref._persistent_closed = True
        self.closed = True


def _install_common(
    monkeypatch,
    events,
    storage_cls,
    prepare_fn,
    run_fn,
    *,
    sync_fn=None,
):
    device_state = {"active": 0}
    device_scopes: list[int] = []

    @contextmanager
    def _fake_device(idx):
        prev = device_state["active"]
        device_state["active"] = int(idx)
        device_scopes.append(int(idx))
        try:
            yield
        finally:
            device_state["active"] = prev

    monkeypatch.setattr(torch.cuda, "set_device", lambda idx: events.append(f"set_device:{idx}"))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device", _fake_device)
    if sync_fn is None:
        monkeypatch.setattr(
            torch.cuda,
            "synchronize",
            lambda: events.append(f"sync@{device_state['active']}"),
        )
    else:
        monkeypatch.setattr(torch.cuda, "synchronize", sync_fn)
    monkeypatch.setattr(core_storage, "CoreStorage", storage_cls)
    monkeypatch.setattr(tuning_replicas, "prepare_recipe", prepare_fn)
    monkeypatch.setattr(runner, "run_benchmark", run_fn)
    return device_scopes, device_state


def test_measure_closes_prepared_when_storage_exit_raises(monkeypatch, tmp_path):
    events: list[str] = []
    device_state: dict[str, int] = {"active": 0}

    class _FailingExitStorage:
        def __init__(self, **_kwargs):
            self.device = 1
            self.host_regions = (
                _Region(events, "r0", device_state=device_state),
                _Region(events, "r1", device_state=device_state),
            )

        def __enter__(self):
            events.append("storage:enter")
            return self

        def __exit__(self, *exc):
            events.append("storage:exit")
            raise RuntimeError("storage exit failed")

    prepared = _Prepared(events)
    device_scopes, state = _install_common(
        monkeypatch,
        events,
        _FailingExitStorage,
        lambda *_a, **_kw: prepared,
        lambda *_a, **_kw: pytest.fail("benchmark should not run"),
    )
    device_state.update(state)
    # Point regions to the active harness dict so they observe torch.cuda.device(storage.device).
    orig_init = _FailingExitStorage.__init__

    def _init_with_state(self, **kwargs):
        orig_init(self, **kwargs)
        for region in self.host_regions:
            region._device_state = state

    _FailingExitStorage.__init__ = _init_with_state
    model, plan, configuration, settings = _fixture_inputs(tmp_path)

    with pytest.raises(PreparationError, match="storage exit failed"):
        bench._measure(model, plan, configuration, settings, progress=None, compile_forwards=False)

    assert device_scopes == [1]
    assert state["active"] == 0
    assert events == [
        "set_device:0",
        "storage:enter",
        "storage:exit",
        "prepared:close",
        "sync@1",
        "close:r0@1",
        "close:r1@1",
    ]


def test_measure_closes_prepared_on_enter_error_and_retains_when_close_fails(monkeypatch, tmp_path):
    events: list[str] = []
    regions = (_Region(events, "r0"), _Region(events, "r1"))

    class _Storage:
        def __init__(self, **_kwargs):
            self.device = 0
            self.host_regions = regions

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    # Case 1: prepared.__enter__ fails, unentered close succeeds -> host regions close after sync.
    prepared = _Prepared(events, fail_enter=RuntimeError("enter failed"))
    _install_common(
        monkeypatch,
        events,
        _Storage,
        lambda *_a, **_kw: prepared,
        lambda *_a, **_kw: pytest.fail("benchmark should not run"),
    )
    model, plan, configuration, settings = _fixture_inputs(tmp_path)

    with pytest.raises(PreparationError, match="enter failed"):
        bench._measure(model, plan, configuration, settings, progress=None, compile_forwards=False)

    assert events == [
        "set_device:0",
        "prepared:enter",
        "prepared:close",
        "sync@0",
        "close:r0",
        "close:r1",
    ]

    # Case 2: prepared.__enter__ fails AND prepared.close() fails -> host regions retained (fail-closed).
    events.clear()
    regions2 = (_Region(events, "r0"),)

    class _Storage2(_Storage):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            self.host_regions = regions2

    prepared2 = _Prepared(
        events,
        fail_enter=RuntimeError("enter failed"),
        fail_close=RuntimeError("close failed"),
    )
    _install_common(
        monkeypatch,
        events,
        _Storage2,
        lambda *_a, **_kw: prepared2,
        lambda *_a, **_kw: pytest.fail("benchmark should not run"),
    )

    with pytest.raises(PreparationError, match="enter failed") as exc_info:
        bench._measure(model, plan, configuration, settings, progress=None, compile_forwards=False)

    assert events == ["set_device:0", "prepared:enter", "prepared:close"]
    assert any(
        "close failed" in note
        for note in getattr(exc_info.value.__cause__, "__notes__", ())
    )


def test_measure_retains_host_regions_when_exit_swallows_close_error_on_unwind(
    monkeypatch, tmp_path
):
    events: list[str] = []
    regions = (_Region(events, "r0"), _Region(events, "r1"))

    class _Storage:
        def __init__(self, **_kwargs):
            self.device = 0
            self.host_regions = regions

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    def _boom(*_args, **_kwargs):
        events.append("bench:boom")
        raise RuntimeError("benchmark failed")

    # Mirrors PreparedModel.__exit__: swallows close() failure on unwind via add_note, leaving closed=False.
    prepared = _Prepared(events, fail_close=RuntimeError("drain incomplete"), swallow_on_unwind=True)
    _install_common(monkeypatch, events, _Storage, lambda *_a, **_kw: prepared, _boom)
    model, plan, configuration, settings = _fixture_inputs(tmp_path)

    with pytest.raises(PreparationError, match="benchmark failed") as exc_info:
        bench._measure(model, plan, configuration, settings, progress=None, compile_forwards=False)

    assert not prepared.closed
    assert events == ["set_device:0", "prepared:enter", "bench:boom", "prepared:exit", "prepared:close"]
    assert any(
        "drain incomplete" in note
        for note in getattr(exc_info.value.__cause__, "__notes__", ())
    )


def test_measure_preserves_body_error_and_retains_regions_when_unwind_exit_raises(
    monkeypatch, tmp_path
):
    events: list[str] = []
    regions = (_Region(events, "r0"),)

    class _Storage:
        def __init__(self, **_kwargs):
            self.device = 0
            self.host_regions = regions

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    def _boom(*_args, **_kwargs):
        events.append("bench:boom")
        raise RuntimeError("benchmark failed")

    # Mirrors StudyModel.__exit__: raises from close() even during body unwind.
    prepared = _Prepared(events, fail_close=RuntimeError("study close failed"), swallow_on_unwind=False)
    _install_common(monkeypatch, events, _Storage, lambda *_a, **_kw: prepared, _boom)
    model, plan, configuration, settings = _fixture_inputs(tmp_path)

    with pytest.raises(PreparationError, match="benchmark failed") as exc_info:
        bench._measure(model, plan, configuration, settings, progress=None, compile_forwards=False)

    assert events == ["set_device:0", "prepared:enter", "bench:boom", "prepared:exit", "prepared:close"]
    assert any(
        "study close failed" in note
        for note in getattr(exc_info.value.__cause__, "__notes__", ())
    )


def test_measure_retains_host_regions_when_study_child_undrained(monkeypatch, tmp_path):
    events: list[str] = []
    regions = (_Region(events, "r0"),)

    class _Storage:
        def __init__(self, **_kwargs):
            self.device = 0
            self.host_regions = regions

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    class _StudyWrapper:
        def __init__(self, model):
            self.model = model
            self.studies = {8: SimpleNamespace(closed=True), 13: SimpleNamespace(closed=False)}

        def __enter__(self):
            events.append("wrapper:enter")
            return self

        def __exit__(self, *exc):
            events.append("wrapper:exit")
            self.model.close()
            return False

    wrapper = _StudyWrapper(_Prepared(events))
    _install_common(
        monkeypatch,
        events,
        _Storage,
        lambda *_a, **_kw: wrapper,
        lambda *_a, **_kw: {"status": "complete", "cases": []},
    )
    model, plan, configuration, settings = _fixture_inputs(tmp_path)

    bench._measure(model, plan, configuration, settings, progress=None, compile_forwards=False)

    assert events == ["set_device:0", "wrapper:enter", "wrapper:exit", "prepared:close"]


@pytest.mark.parametrize("persistent_closed", [False, True])
def test_measure_checks_storage_persistent_retention_when_prepare_recipe_fails(
    monkeypatch, tmp_path, persistent_closed
):
    events: list[str] = []
    regions = (_Region(events, "r0"),)

    class _Storage:
        def __init__(self, **_kwargs):
            self.device = 0
            self.host_regions = regions
            self._persistent_arena = object()
            self._persistent_model_owned = False
            self._persistent_closed = persistent_closed

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    def _fail_prepare(*_args, **_kwargs):
        events.append("prepare:fail")
        raise RuntimeError("prepare failed")

    _install_common(
        monkeypatch,
        events,
        _Storage,
        _fail_prepare,
        lambda *_a, **_kw: pytest.fail("benchmark should not run"),
    )
    model, plan, configuration, settings = _fixture_inputs(tmp_path)

    with pytest.raises(PreparationError, match="prepare failed"):
        bench._measure(model, plan, configuration, settings, progress=None, compile_forwards=False)

    if persistent_closed:
        assert events == ["set_device:0", "prepare:fail", "sync@0", "close:r0"]
    else:
        assert events == ["set_device:0", "prepare:fail"]


@pytest.mark.parametrize("error_cls", [RuntimeError, KeyboardInterrupt])
def test_measure_isolates_host_region_close_without_masking_benchmark_failure(
    monkeypatch, tmp_path, error_cls
):
    events: list[str] = []
    regions = (
        _Region(events, "r0", fail_with=OSError("r0 close failed")),
        _Region(events, "r1"),
    )

    class _Storage:
        def __init__(self, **_kwargs):
            self.device = 0
            self.host_regions = regions

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    def _boom(*_args, **_kwargs):
        events.append("bench:boom")
        raise error_cls("benchmark interrupted")

    prepared = _Prepared(events)
    _install_common(monkeypatch, events, _Storage, lambda *_a, **_kw: prepared, _boom)
    model, plan, configuration, settings = _fixture_inputs(tmp_path)

    expected = PreparationError if error_cls is RuntimeError else KeyboardInterrupt
    with pytest.raises(expected, match="benchmark interrupted"):
        bench._measure(model, plan, configuration, settings, progress=None, compile_forwards=False)

    assert events == [
        "set_device:0",
        "prepared:enter",
        "bench:boom",
        "prepared:exit",
        "prepared:close",
        "sync@0",
        "close:r0",
        "close:r1",
    ]


def test_measure_retains_host_regions_when_drain_or_sync_fails(monkeypatch, tmp_path):
    events: list[str] = []
    regions = (_Region(events, "r0"), _Region(events, "r1"))

    class _Storage:
        def __init__(self, **_kwargs):
            self.device = 0
            self.host_regions = regions

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    def _ok_bench(*_args, **_kwargs):
        events.append("bench:ok")
        return {"status": "complete", "cases": []}

    # Case 1: normal exit fails to drain -> sync and host_regions.close must not run (fail-closed).
    prepared = _Prepared(events, fail_close=RuntimeError("drain failed"))
    _install_common(monkeypatch, events, _Storage, lambda *_a, **_kw: prepared, _ok_bench)
    model, plan, configuration, settings = _fixture_inputs(tmp_path)

    with pytest.raises(PreparationError, match="drain failed"):
        bench._measure(model, plan, configuration, settings, progress=None, compile_forwards=False)

    assert events == ["set_device:0", "prepared:enter", "bench:ok", "prepared:exit", "prepared:close"]

    # Case 2: torch.cuda.synchronize fails -> host_regions.close must not run (fail-closed).
    events.clear()
    prepared2 = _Prepared(events)

    def _fail_sync():
        events.append("sync:fail")
        raise RuntimeError("sticky CUDA error")

    _install_common(
        monkeypatch,
        events,
        _Storage,
        lambda *_a, **_kw: prepared2,
        _ok_bench,
        sync_fn=_fail_sync,
    )

    with pytest.raises(RuntimeError, match="sticky CUDA error"):
        bench._measure(model, plan, configuration, settings, progress=None, compile_forwards=False)

    assert events == [
        "set_device:0",
        "prepared:enter",
        "bench:ok",
        "prepared:exit",
        "prepared:close",
        "sync:fail",
    ]


def test_measure_isolates_multiple_region_close_errors_on_normal_exit(monkeypatch, tmp_path):
    events: list[str] = []
    regions = (
        _Region(events, "already_closed", closed=True),
        _Region(events, "r0", fail_with=OSError("r0 failed")),
        _Region(events, "r1", fail_with=OSError("r1 failed")),
        _Region(events, "r2"),
    )

    class _Storage:
        def __init__(self, **_kwargs):
            self.device = 0
            self.host_regions = regions

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    prepared = _Prepared(events)
    _install_common(
        monkeypatch,
        events,
        _Storage,
        lambda *_a, **_kw: prepared,
        lambda *_a, **_kw: {"status": "complete", "cases": []},
    )
    model, plan, configuration, settings = _fixture_inputs(tmp_path)

    with pytest.raises(OSError, match="r0 failed") as exc_info:
        bench._measure(model, plan, configuration, settings, progress=None, compile_forwards=False)

    assert events == [
        "set_device:0",
        "prepared:enter",
        "prepared:exit",
        "prepared:close",
        "sync@0",
        "close:r0",
        "close:r1",
        "close:r2",
    ]
    assert any("r1 failed" in note for note in getattr(exc_info.value, "__notes__", ()))
