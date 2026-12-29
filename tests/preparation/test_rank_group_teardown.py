# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for ``_prepare_local_group`` spawn rollback and ``TuningComplete`` teardown."""

from __future__ import annotations

import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch.distributed as dist

from ignition.preparation import compile_pool, rank_group
from ignition.preparation.tuning_replicas import TuningComplete


def _install_fake_heliopause(
    monkeypatch: pytest.MonkeyPatch,
    aborts: list[str],
    *,
    supervisor_calls: list[tuple[str, object]] | None = None,
) -> None:
    calls = [] if supervisor_calls is None else supervisor_calls

    class _FakeSupervisor:
        def __init__(self, pids):
            calls.append(("init", list(pids)))

        def begin_shutdown(self, timeout_ms):
            calls.append(("begin_shutdown", timeout_ms))

        def finish_shutdown(self):
            calls.append(("finish_shutdown", None))

        def abort(self, reason):
            calls.append(("abort", reason))
            aborts.append(reason)

    fake_mod = ModuleType("flare_heliopause")
    fake_mod.RankSupervisor = _FakeSupervisor
    monkeypatch.setitem(sys.modules, "flare_heliopause", fake_mod)


def _install_dist_stubs(
    monkeypatch: pytest.MonkeyPatch,
    *,
    destroy_calls: list[str] | None = None,
) -> None:
    monkeypatch.setattr(dist, "is_initialized", lambda: False)
    monkeypatch.setattr(dist, "init_process_group", lambda *a, **k: None)
    monkeypatch.setattr(
        dist,
        "destroy_process_group",
        lambda *a, **k: destroy_calls.append("destroy") if destroy_calls is not None else None,
    )
    monkeypatch.setattr(compile_pool, "current_compile_gpus", lambda: ())


def test_prepare_local_group_aborts_supervisor_when_tuning_complete_recv_raises_eof(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    aborts: list[str] = []
    supervisor_calls: list[tuple[str, object]] = []
    _install_fake_heliopause(monkeypatch, aborts, supervisor_calls=supervisor_calls)
    _install_dist_stubs(monkeypatch)

    class _FakeSocket:
        def __init__(self):
            self.closed = False

        def close(self):
            self.closed = True

    class _FakeControl:
        def __init__(self, *, fail_recv: bool):
            self._fail_recv = fail_recv
            self.closed = False

        def recv(self):
            if self._fail_recv:
                raise EOFError("peer crashed before sending tuning_complete")
            return "tuning_complete"

        def send(self, _msg):
            pass

        def close(self):
            self.closed = True

    class _FakeProcess:
        def __init__(self, *, target, args, name):
            self.name = name
            self.pid = 1000 + int(name.rsplit("-", 1)[1])

        def start(self):
            pass

        def join(self):
            pass

        def kill(self):
            pass

    pipe_idx = [0]

    def _fake_pipe():
        pipe_idx[0] += 1
        return _FakeControl(fail_recv=(pipe_idx[0] == 1)), _FakeControl(fail_recv=False)

    monkeypatch.setattr(
        rank_group.socket, "socketpair", lambda: (_FakeSocket(), _FakeSocket())
    )
    monkeypatch.setattr(
        rank_group.mp,
        "get_context",
        lambda _m: SimpleNamespace(Pipe=_fake_pipe, Process=_FakeProcess),
    )

    def _raise_tuning_complete(*_a, **_k):
        raise TuningComplete()

    config = SimpleNamespace(devices=(0, 1, 2), compile_gpus=())
    with pytest.raises(EOFError, match="peer crashed before sending tuning_complete"):
        rank_group._prepare_local_group(None, None, config, _raise_tuning_complete)

    assert aborts == ["tuning replica shutdown could not confirm drain"]
    assert ("begin_shutdown", 60000) in supervisor_calls
    assert ("finish_shutdown", None) not in supervisor_calls


def test_prepare_local_group_closes_peer_socket_when_pipe_fails_and_fans_out_kills(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    aborts: list[str] = []
    _install_fake_heliopause(monkeypatch, aborts)
    _install_dist_stubs(monkeypatch)

    events: list[tuple[str, str]] = []
    peer_sockets: list[object] = []
    root_sockets: list[object] = []
    parent_controls: list[object] = []
    child_controls: list[object] = []

    class _TrackedSocket:
        def __init__(self, role: str):
            self.role = role
            self.closed = False

        def close(self):
            self.closed = True

    class _TrackedControl:
        def __init__(self, role: str):
            self.role = role
            self.closed = False

        def close(self):
            self.closed = True

    class _TrackedProcess:
        def __init__(self, *, target, args, name):
            self.name = name
            self.pid = 2000 + int(name.rsplit("-", 1)[1])

        def start(self):
            events.append(("start", self.name))

        def kill(self):
            events.append(("kill", self.name))

        def join(self):
            events.append(("join", self.name))

    def _fake_socketpair():
        root, peer = _TrackedSocket("root"), _TrackedSocket("peer")
        root_sockets.append(root)
        peer_sockets.append(peer)
        return root, peer

    pipe_calls = [0]

    def _fake_pipe():
        pipe_calls[0] += 1
        if pipe_calls[0] == 3:
            raise OSError("too many open files")
        parent, child = _TrackedControl("parent"), _TrackedControl("child")
        parent_controls.append(parent)
        child_controls.append(child)
        return parent, child

    monkeypatch.setattr(rank_group.socket, "socketpair", _fake_socketpair)
    monkeypatch.setattr(
        rank_group.mp,
        "get_context",
        lambda _m: SimpleNamespace(Pipe=_fake_pipe, Process=_TrackedProcess),
    )

    config = SimpleNamespace(devices=(0, 1, 2, 3), compile_gpus=())
    with pytest.raises(OSError, match="too many open files"):
        rank_group._prepare_local_group(None, None, config, lambda *_a, **_k: None)

    # All 3 peer sockets (including rank 3's socket created right before Pipe() failed)
    # and all parent/child controls must be closed.
    assert len(peer_sockets) == 3
    assert all(sock.closed for sock in peer_sockets)
    assert all(sock.closed for sock in root_sockets)
    assert all(ctrl.closed for ctrl in parent_controls)
    assert all(ctrl.closed for ctrl in child_controls)
    # Started peers (ranks 1 and 2) must both receive kill() before either join().
    assert events == [
        ("start", "flare-rank-1"),
        ("start", "flare-rank-2"),
        ("kill", "flare-rank-1"),
        ("kill", "flare-rank-2"),
        ("join", "flare-rank-1"),
        ("join", "flare-rank-2"),
    ]


def test_prepare_local_group_closes_child_control_when_process_creation_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    aborts: list[str] = []
    _install_fake_heliopause(monkeypatch, aborts)
    _install_dist_stubs(monkeypatch)

    closed: list[str] = []

    class _Tracked:
        def __init__(self, label: str):
            self._label = label

        def close(self):
            closed.append(self._label)

    monkeypatch.setattr(
        rank_group.socket,
        "socketpair",
        lambda: (_Tracked("root"), _Tracked("peer")),
    )
    monkeypatch.setattr(
        rank_group.mp,
        "get_context",
        lambda _m: SimpleNamespace(
            Pipe=lambda: (_Tracked("parent_ctrl"), _Tracked("child_ctrl")),
            Process=lambda **_k: (_ for _ in ()).throw(RuntimeError("process init failed")),
        ),
    )

    config = SimpleNamespace(devices=(0, 1), compile_gpus=())
    with pytest.raises(RuntimeError, match="process init failed"):
        rank_group._prepare_local_group(None, None, config, lambda *_a, **_k: None)

    assert set(closed) == {"root", "peer", "parent_ctrl", "child_ctrl"}


def test_prepare_local_group_tuning_complete_clean_shutdown_reraises_without_abort(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    aborts: list[str] = []
    supervisor_calls: list[tuple[str, object]] = []
    destroy_calls: list[str] = []
    _install_fake_heliopause(monkeypatch, aborts, supervisor_calls=supervisor_calls)
    _install_dist_stubs(monkeypatch, destroy_calls=destroy_calls)

    sent: list[str] = []
    joined: list[str] = []

    class _Socket:
        def close(self):
            pass

    class _Control:
        def recv(self):
            return "tuning_complete"

        def send(self, msg):
            sent.append(msg)

        def close(self):
            pass

    class _Process:
        def __init__(self, *, target, args, name):
            self.name = name
            self.pid = 3000 + int(name.rsplit("-", 1)[1])

        def start(self):
            pass

        def join(self):
            joined.append(self.name)

        def kill(self):
            pass

    monkeypatch.setattr(rank_group.socket, "socketpair", lambda: (_Socket(), _Socket()))
    monkeypatch.setattr(
        rank_group.mp,
        "get_context",
        lambda _m: SimpleNamespace(Pipe=lambda: (_Control(), _Control()), Process=_Process),
    )

    config = SimpleNamespace(devices=(0, 1, 2), compile_gpus=())
    with pytest.raises(TuningComplete):
        rank_group._prepare_local_group(
            None, None, config, lambda *_a, **_k: (_ for _ in ()).throw(TuningComplete())
        )

    assert aborts == []
    assert sent == ["close", "close"]
    assert destroy_calls == ["destroy"]
    assert joined == ["flare-rank-1", "flare-rank-2"]
    assert ("begin_shutdown", 60000) in supervisor_calls
    assert ("finish_shutdown", None) in supervisor_calls


def test_prepare_local_group_startup_rollback_ignores_process_lookup_error_during_kill(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    aborts: list[str] = []
    _install_fake_heliopause(monkeypatch, aborts)
    _install_dist_stubs(monkeypatch)

    events: list[tuple[str, str]] = []

    class _TrackedResource:
        def close(self):
            pass

    class _TrackedProcess:
        def __init__(self, *, target, args, name):
            self.name = name
            self.pid = 4000 + int(name.rsplit("-", 1)[1])

        def start(self):
            events.append(("start", self.name))

        def kill(self):
            events.append(("kill", self.name))
            if self.name == "flare-rank-1":
                raise ProcessLookupError("already exited")

        def join(self):
            events.append(("join", self.name))

    pipe_calls = [0]

    def _fake_pipe():
        pipe_calls[0] += 1
        if pipe_calls[0] == 3:
            raise OSError("pipe limit reached")
        return _TrackedResource(), _TrackedResource()

    monkeypatch.setattr(
        rank_group.socket,
        "socketpair",
        lambda: (_TrackedResource(), _TrackedResource()),
    )
    monkeypatch.setattr(
        rank_group.mp,
        "get_context",
        lambda _m: SimpleNamespace(Pipe=_fake_pipe, Process=_TrackedProcess),
    )

    config = SimpleNamespace(devices=(0, 1, 2, 3), compile_gpus=())
    with pytest.raises(OSError, match="pipe limit reached"):
        rank_group._prepare_local_group(None, None, config, lambda *_a, **_k: None)

    assert events == [
        ("start", "flare-rank-1"),
        ("start", "flare-rank-2"),
        ("kill", "flare-rank-1"),
        ("kill", "flare-rank-2"),
        ("join", "flare-rank-1"),
        ("join", "flare-rank-2"),
    ]


def test_prepare_local_group_tuning_complete_unexpected_message_aborts_without_close(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    aborts: list[str] = []
    _install_fake_heliopause(monkeypatch, aborts)
    _install_dist_stubs(monkeypatch)

    sent: list[str] = []

    class _Socket:
        def close(self):
            pass

    class _Control:
        def recv(self):
            return "unexpected_status"

        def send(self, msg):
            sent.append(msg)

        def close(self):
            pass

    class _Process:
        def __init__(self, *, target, args, name):
            self.pid = 5001

        def start(self):
            pass

        def join(self):
            pass

        def kill(self):
            pass

    monkeypatch.setattr(rank_group.socket, "socketpair", lambda: (_Socket(), _Socket()))
    monkeypatch.setattr(
        rank_group.mp,
        "get_context",
        lambda _m: SimpleNamespace(Pipe=lambda: (_Control(), _Control()), Process=_Process),
    )

    config = SimpleNamespace(devices=(0, 1), compile_gpus=())
    with pytest.raises(RuntimeError, match="tuning replica did not confirm completion"):
        rank_group._prepare_local_group(
            None, None, config, lambda *_a, **_k: (_ for _ in ()).throw(TuningComplete())
        )

    assert aborts == ["tuning replica shutdown could not confirm drain"]
    assert sent == []

