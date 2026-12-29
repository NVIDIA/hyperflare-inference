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
    def __init__(self, events, name, *, fail_with: BaseException | None = None):
        self._events = events
        self._name = name
        self._fail_with = fail_with

    def close(self):
        self._events.append(f"close:{self._name}")
        if self._fail_with is not None:
            raise self._fail_with


class _Prepared:
    def __init__(self, events, *, fail_exit: BaseException | None = None, fail_close: BaseException | None = None):
        tokenizer = Tokenizer(WordLevel({"a": 0}, unk_token="a")).to_str()
        self.memory_report = {"rank": 0, "tuning": {"selections": {}}}
        self.server_config = {"assets": {"tokenizer": {"text": tokenizer}}}
        self._events = events
        self._fail_exit = fail_exit
        self._fail_close = fail_close

    def __enter__(self):
        self._events.append("prepared:enter")
        return self

    def __exit__(self, *exc):
        self._events.append("prepared:exit")
        if self._fail_exit is not None:
            raise self._fail_exit
        return False

    def close(self):
        self._events.append("prepared:close")
        if self._fail_close is not None:
            raise self._fail_close


def _install_common(monkeypatch, events, storage_cls, prepared, run_fn, *, sync_fn=None):
    device_scopes: list[int] = []

    @contextmanager
    def _fake_device(idx):
        device_scopes.append(int(idx))
        yield

    monkeypatch.setattr(torch.cuda, "set_device", lambda idx: events.append(f"set_device:{idx}"))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device", _fake_device)
    if sync_fn is None:
        monkeypatch.setattr(torch.cuda, "synchronize", lambda: events.append("sync"))
    else:
        monkeypatch.setattr(torch.cuda, "synchronize", sync_fn)
    monkeypatch.setattr(core_storage, "CoreStorage", storage_cls)
    monkeypatch.setattr(tuning_replicas, "prepare_recipe", lambda *_a, **_kw: prepared)
    monkeypatch.setattr(runner, "run_benchmark", run_fn)
    return device_scopes


def test_measure_closes_prepared_when_storage_exit_raises(monkeypatch, tmp_path):
    events: list[str] = []
    regions = (_Region(events, "r0"), _Region(events, "r1"))

    class _FailingExitStorage:
        def __init__(self, **_kwargs):
            self.host_regions = regions

        def __enter__(self):
            events.append("storage:enter")
            return self

        def __exit__(self, *exc):
            events.append("storage:exit")
            raise RuntimeError("storage exit failed")

    prepared = _Prepared(events)
    device_scopes = _install_common(
        monkeypatch, events, _FailingExitStorage, prepared,
        lambda *_a, **_kw: pytest.fail("benchmark should not run"),
    )
    model, plan, configuration, settings = _fixture_inputs(tmp_path)

    with pytest.raises(PreparationError, match="storage exit failed"):
        bench._measure(model, plan, configuration, settings, progress=None, compile_forwards=False)

    assert device_scopes == [0]
    assert events == [
        "set_device:0",
        "storage:enter",
        "storage:exit",
        "prepared:close",
        "sync",
        "close:r0",
        "close:r1",
    ]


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
            self.host_regions = regions

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    def _boom(*_args, **_kwargs):
        events.append("bench:boom")
        raise error_cls("benchmark interrupted")

    prepared = _Prepared(events)
    _install_common(monkeypatch, events, _Storage, prepared, _boom)
    model, plan, configuration, settings = _fixture_inputs(tmp_path)

    expected = PreparationError if error_cls is RuntimeError else KeyboardInterrupt
    with pytest.raises(expected, match="benchmark interrupted"):
        bench._measure(model, plan, configuration, settings, progress=None, compile_forwards=False)

    assert events == [
        "set_device:0",
        "prepared:enter",
        "bench:boom",
        "prepared:exit",
        "sync",
        "close:r0",
        "close:r1",
    ]


def test_measure_retains_host_regions_when_drain_or_sync_fails(monkeypatch, tmp_path):
    events: list[str] = []
    regions = (_Region(events, "r0"), _Region(events, "r1"))

    class _Storage:
        def __init__(self, **_kwargs):
            self.host_regions = regions

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    def _ok_bench(*_args, **_kwargs):
        events.append("bench:ok")
        return {"status": "complete", "cases": []}

    # Case 1: prepared.__exit__ fails -> sync and host_regions.close must not run (fail-closed).
    prepared = _Prepared(events, fail_exit=RuntimeError("drain failed"))
    _install_common(monkeypatch, events, _Storage, prepared, _ok_bench)
    model, plan, configuration, settings = _fixture_inputs(tmp_path)

    with pytest.raises(PreparationError, match="drain failed"):
        bench._measure(model, plan, configuration, settings, progress=None, compile_forwards=False)

    assert events == ["set_device:0", "prepared:enter", "bench:ok", "prepared:exit"]

    # Case 2: torch.cuda.synchronize fails -> host_regions.close must not run (fail-closed).
    events.clear()
    prepared2 = _Prepared(events)

    def _fail_sync():
        events.append("sync:fail")
        raise RuntimeError("sticky CUDA error")

    _install_common(monkeypatch, events, _Storage, prepared2, _ok_bench, sync_fn=_fail_sync)

    with pytest.raises(RuntimeError, match="sticky CUDA error"):
        bench._measure(model, plan, configuration, settings, progress=None, compile_forwards=False)

    assert events == ["set_device:0", "prepared:enter", "bench:ok", "prepared:exit", "sync:fail"]


def test_measure_isolates_multiple_region_close_errors_on_normal_exit(monkeypatch, tmp_path):
    events: list[str] = []
    regions = (
        _Region(events, "r0", fail_with=OSError("r0 failed")),
        _Region(events, "r1", fail_with=OSError("r1 failed")),
        _Region(events, "r2"),
    )

    class _Storage:
        def __init__(self, **_kwargs):
            self.host_regions = regions

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    prepared = _Prepared(events)
    _install_common(
        monkeypatch, events, _Storage, prepared,
        lambda *_a, **_kw: {"status": "complete", "cases": []},
    )
    model, plan, configuration, settings = _fixture_inputs(tmp_path)

    with pytest.raises(OSError, match="r0 failed") as exc_info:
        bench._measure(model, plan, configuration, settings, progress=None, compile_forwards=False)

    assert events == ["set_device:0", "prepared:enter", "prepared:exit", "sync", "close:r0", "close:r1", "close:r2"]
    assert any("r1 failed" in note for note in getattr(exc_info.value, "__notes__", ()))
