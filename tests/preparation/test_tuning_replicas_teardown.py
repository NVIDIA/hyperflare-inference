# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for ``prepare_recipe`` replica teardown and resource cleanup."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, replace
from types import SimpleNamespace

import pytest

from ignition.preparation import compile_pool, tuning_replicas


@dataclass(frozen=True)
class _FakeGpu:
    index: int
    uuid: str


@dataclass(frozen=True)
class _FakeCheckpoint:
    scale_compressed_device_bytes: dict[str, int]
    online_quantized_device_bytes: dict[str, int]


@dataclass(frozen=True)
class _FakePlan:
    recipe: object
    world_size: int
    gpus: tuple[_FakeGpu, ...]
    tuning_gpus: tuple[_FakeGpu, ...]
    compile_gpus: tuple[_FakeGpu, ...]
    checkpoint: _FakeCheckpoint
    tuning_replica: object = None


def _make_plan(replicas: int = 3) -> _FakePlan:
    gpus = tuple(_FakeGpu(index=i, uuid=f"GPU-{i}") for i in range(replicas))
    return _FakePlan(
        recipe=SimpleNamespace(name="demo"),
        world_size=1,
        gpus=(gpus[0],),
        tuning_gpus=gpus,
        compile_gpus=(),
        checkpoint=_FakeCheckpoint(
            scale_compressed_device_bytes={},
            online_quantized_device_bytes={},
        ),
    )


def test_prepare_recipe_closes_prepared_on_join_interrupt_and_fans_out_terminate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[tuple[str, str]] = []
    join_calls = 0

    class _InterruptingProcess:
        def __init__(self, *, target, args, name):
            self.name = name
            self.exitcode = None
            self._alive = True

        def start(self):
            events.append(("start", self.name))

        def is_alive(self):
            return self._alive

        def join(self, timeout=None):
            nonlocal join_calls
            join_calls += 1
            events.append(("join", self.name))
            if join_calls == 1:
                raise KeyboardInterrupt("user cancelled during replica join")
            if not self._alive:
                return

        def terminate(self):
            events.append(("terminate", self.name))

        def kill(self):
            events.append(("kill", self.name))
            self._alive = False
            self.exitcode = -9

    monkeypatch.setattr(
        tuning_replicas.multiprocessing,
        "get_context",
        lambda _method: SimpleNamespace(Process=_InterruptingProcess),
    )
    now = [100.0]

    def _fake_monotonic():
        now[0] += 1.0
        return now[0]

    monkeypatch.setattr(tuning_replicas.time, "monotonic", _fake_monotonic)

    closed = []
    prepared = SimpleNamespace(close=lambda: closed.append("closed"))

    with pytest.raises(KeyboardInterrupt, match="user cancelled during replica join"):
        tuning_replicas.prepare_recipe(
            lambda _snapshot, _plan, **_opts: prepared,
            None,
            _make_plan(replicas=3),
        )

    assert closed == ["closed"]
    # Both live replicas must receive terminate() before waiting/joining or killing either,
    # then both survivors receive kill() before final reaping joins.
    assert events == [
        ("start", "flare-tuning-1"),
        ("start", "flare-tuning-2"),
        ("join", "flare-tuning-1"),
        ("terminate", "flare-tuning-1"),
        ("terminate", "flare-tuning-2"),
        ("join", "flare-tuning-1"),
        ("join", "flare-tuning-2"),
        ("kill", "flare-tuning-1"),
        ("kill", "flare-tuning-2"),
        ("join", "flare-tuning-1"),
        ("join", "flare-tuning-2"),
    ]


def test_prepare_recipe_preserves_replica_error_when_prepared_close_also_raises(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    terminated: list[str] = []

    class _CrashingAndHungProcess:
        def __init__(self, *, target, args, name):
            self.name = name
            self._alive = name != "flare-tuning-1"
            self.exitcode = 1 if name == "flare-tuning-1" else None

        def start(self):
            pass

        def is_alive(self):
            return self._alive

        def join(self, timeout=None):
            pass

        def terminate(self):
            terminated.append(self.name)
            self._alive = False
            self.exitcode = -15

        def kill(self):
            self._alive = False
            self.exitcode = -9

    monkeypatch.setattr(
        tuning_replicas.multiprocessing,
        "get_context",
        lambda _method: SimpleNamespace(Process=_CrashingAndHungProcess),
    )

    def _failing_close():
        raise OSError("device context already torn down")

    prepared = SimpleNamespace(close=_failing_close)

    with pytest.raises(
        RuntimeError, match="tuning replica flare-tuning-1 exited with 1"
    ) as exc_info:
        tuning_replicas.prepare_recipe(
            lambda _snapshot, _plan, **_opts: prepared,
            None,
            _make_plan(replicas=3),
        )

    assert terminated == ["flare-tuning-2"]
    assert any(
        "cleanup prepared.close() also failed: device context already torn down" in note
        for note in getattr(exc_info.value, "__notes__", ())
    )


def test_prepare_recipe_uses_shared_join_and_terminate_deadlines(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = [10.0]
    join_timeouts: list[tuple[str, float]] = []

    class _SlowThenHungProcess:
        def __init__(self, *, target, args, name):
            self.name = name
            self._alive = True
            self.exitcode = None
            self._terminated = False

        def start(self):
            pass

        def is_alive(self):
            return self._alive

        def join(self, timeout=None):
            if timeout is not None:
                join_timeouts.append((self.name, timeout))
            if not self._terminated:
                if self.name == "flare-tuning-1":
                    clock[0] += 45.0
                    self._alive = False
                    self.exitcode = 0
                else:
                    # Second replica exhausts the remaining shared join budget and times out.
                    clock[0] += timeout or 0.0
            else:
                # Simulate worker taking 7s of the shared 10s terminate budget.
                if self.name == "flare-tuning-2":
                    clock[0] += 7.0
                else:
                    clock[0] += timeout or 0.0

        def terminate(self):
            self._terminated = True

        def kill(self):
            self._alive = False
            self.exitcode = -9

    monkeypatch.setattr(
        tuning_replicas.multiprocessing,
        "get_context",
        lambda _method: SimpleNamespace(Process=_SlowThenHungProcess),
    )
    monkeypatch.setattr(tuning_replicas.time, "monotonic", lambda: clock[0])

    closed = []
    prepared = SimpleNamespace(close=lambda: closed.append("closed"))

    with pytest.raises(
        RuntimeError, match="tuning replica flare-tuning-2 exited with None"
    ):
        tuning_replicas.prepare_recipe(
            lambda _snapshot, _plan, **_opts: prepared,
            None,
            _make_plan(replicas=4),
        )

    assert closed == ["closed"]
    # First join got the full 60s budget; second join got only the remaining 15s (not 60s).
    assert join_timeouts[0] == ("flare-tuning-1", pytest.approx(60.0))
    assert join_timeouts[1] == ("flare-tuning-2", pytest.approx(15.0))
    # Shutdown joins for flare-tuning-2 and flare-tuning-3 share one 10s deadline (10s then 3s).
    shutdown_joins = [
        (name, t)
        for name, t in join_timeouts[2:]
        if name in ("flare-tuning-2", "flare-tuning-3")
    ]
    assert shutdown_joins == [
        ("flare-tuning-2", pytest.approx(10.0)),
        ("flare-tuning-3", pytest.approx(3.0)),
    ]


def test_prepare_recipe_closes_prepared_if_compile_scope_exit_raises(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    terminated: list[str] = []

    class _AliveProcess:
        def __init__(self, *, target, args, name):
            self.name = name
            self._alive = True
            self.exitcode = None

        def start(self):
            pass

        def is_alive(self):
            return self._alive

        def join(self, timeout=None):
            pass

        def terminate(self):
            terminated.append(self.name)
            self._alive = False
            self.exitcode = -15

        def kill(self):
            self._alive = False
            self.exitcode = -9

    @contextmanager
    def _failing_compile_scope(_gpus):
        try:
            yield
        finally:
            raise RuntimeError("compile scope exit failed")

    monkeypatch.setattr(
        tuning_replicas.multiprocessing,
        "get_context",
        lambda _method: SimpleNamespace(Process=_AliveProcess),
    )
    monkeypatch.setattr(compile_pool, "bind_compile_gpus", _failing_compile_scope)

    closed = []
    prepared = SimpleNamespace(close=lambda: closed.append("closed"))
    compile_gpu = _FakeGpu(index=9, uuid="GPU-9")
    plan = replace(_make_plan(replicas=2), compile_gpus=(compile_gpu,))

    with pytest.raises(RuntimeError, match="compile scope exit failed"):
        tuning_replicas.prepare_recipe(
            lambda _snapshot, _plan, **_opts: prepared,
            None,
            plan,
        )

    assert closed == ["closed"]
    assert terminated == ["flare-tuning-1"]
