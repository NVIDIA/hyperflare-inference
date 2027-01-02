# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Tests for checkpoint fabric helper configuration and loopback stream admission."""

import errno
import socket
import struct
import sys
import threading
import time

import pytest

from ignition.cli import environment
from ignition.preparation import checkpoint_fabric
from ignition.preparation.checkpoint_fabric import FabricSource, FabricTransport


def test_fabric_transport_sends_the_host_device_selection_to_its_helper(tmp_path, monkeypatch):
    # A stand-in helper that returns its configuration line as its endpoint and exits when its
    # standard input closes, as the native helper does.
    helper = tmp_path / "flare"
    helper.write_text(f"#!{sys.executable}\nimport sys\nsys.stdout.write(sys.stdin.readline())\n"
                      "sys.stdout.flush()\nsys.stdin.read()\n")
    helper.chmod(0o755)
    monkeypatch.setattr("ignition.cli.runtime.binary", lambda: helper)

    for selected in ((), ("rocep1s0f1", "roceP2p1s0f1")):
        monkeypatch.setattr(environment, "_roce_devices", selected)
        transport = FabricTransport(1, 4, ring=True, streams=8)
        try:
            assert transport.endpoint == {"rank": 1, "world": 4, "ring": True, "chain": False, "streams": 8,
                                          "source_port": 0, "devices": list(selected)}
        finally:
            transport.close()


@pytest.mark.parametrize("exhausted", [False, True])
def test_fabric_source_fails_fast_when_transport_helper_exits_early(tmp_path, monkeypatch, exhausted):
    """FabricSource.join() raises promptly if checkpoint-transport exits before all streams connect."""
    helper = tmp_path / "flare"
    helper.write_text(
        f"#!{sys.executable}\n"
        "import json, sys, time\n"
        "sys.stdin.readline()\n"
        'sys.stdout.write(json.dumps({"endpoint": "127.0.0.1:0"}) + "\\n")\n'
        "sys.stdout.flush()\n"
        "time.sleep(0.05)\n"
        "sys.exit(7)\n"
    )
    helper.chmod(0o755)
    monkeypatch.setattr("ignition.cli.runtime.binary", lambda: helper)
    monkeypatch.setattr(environment, "_roce_devices", ())

    if exhausted:
        def fail_accept(listener):
            raise OSError(errno.EMFILE, "too many open files")

        monkeypatch.setattr(socket.socket, "accept", fail_accept)

    fabric = FabricSource(object(), b"k" * 32, "id", world=2, ring=False, streams=2)
    try:
        started = time.monotonic()
        fabric.thread.join(timeout=5)
        assert not fabric.thread.is_alive()
        with pytest.raises(RuntimeError, match="checkpoint fabric admission failed") as exc_info:
            fabric.join()
        elapsed = time.monotonic() - started
        assert elapsed < 5.0
        assert isinstance(exc_info.value.__cause__, RuntimeError)
        assert "checkpoint fabric helper exited (7)" in str(exc_info.value.__cause__)
    finally:
        with pytest.raises(RuntimeError, match="checkpoint fabric helper failed \\(7\\)"):
            fabric.close()


def test_fabric_source_ignores_stray_probes_and_admits_legitimate_streams(tmp_path, monkeypatch):
    """Stray EOF, truncated, out-of-range, and duplicate probes do not abort FabricSource admission."""
    helper = tmp_path / "flare"
    helper.write_text(
        f"#!{sys.executable}\n"
        "import json, sys\n"
        "sys.stdin.readline()\n"
        'sys.stdout.write(json.dumps({"endpoint": "127.0.0.1:0"}) + "\\n")\n'
        "sys.stdout.flush()\n"
        "sys.stdin.read()\n"
    )
    helper.chmod(0o755)
    monkeypatch.setattr("ignition.cli.runtime.binary", lambda: helper)
    monkeypatch.setattr(environment, "_roce_devices", ())

    admitted = []

    class _FakeSourceServer:
        def __init__(self, source, connection, key, rank, identity):
            self.connection = connection
            self.rank = rank
            admitted.append(rank)
            self.thread = threading.Thread(target=lambda: None, daemon=True)

        def join(self):
            self.thread.join()

    fabric = FabricSource(
        object(), b"k" * 32, "id", world=2, ring=False, streams=2,
        server_factory=_FakeSourceServer,
    )
    port = fabric.listener.getsockname()[1]
    client_sockets = []
    try:
        # 1. Immediate EOF probe.
        with socket.create_connection(("127.0.0.1", port), timeout=5.0):
            pass

        # 2. Truncated header probe.
        with socket.create_connection(("127.0.0.1", port), timeout=5.0) as s:
            s.sendall(b"\x01\x00\x00")

        # 3. Out-of-range (rank=99, stream=0) probe.
        with socket.create_connection(("127.0.0.1", port), timeout=5.0) as s:
            s.settimeout(5.0)
            s.sendall(struct.pack("<II", 99, 0))
            assert s.recv(1) == b""

        # 4. Legitimate slot (1, 0).
        s0 = socket.create_connection(("127.0.0.1", port), timeout=5.0)
        client_sockets.append(s0)
        s0.sendall(struct.pack("<II", 1, 0))

        # 5. Duplicate slot (1, 0) probe after waiting for (1, 0) registration.
        deadline = time.monotonic() + 5.0
        while (1, 0) not in fabric.readers and time.monotonic() < deadline:
            time.sleep(0.01)
        assert (1, 0) in fabric.readers
        with socket.create_connection(("127.0.0.1", port), timeout=5.0) as dup:
            dup.settimeout(5.0)
            dup.sendall(struct.pack("<II", 1, 0))
            assert dup.recv(1) == b""

        # 6. Legitimate slot (1, 1) completes admission.
        s1 = socket.create_connection(("127.0.0.1", port), timeout=5.0)
        client_sockets.append(s1)
        s1.sendall(struct.pack("<II", 1, 1))

        fabric.join()
        assert set(fabric.readers) == {(1, 0), (1, 1)}
        assert admitted == [1, 1]
    finally:
        for sock in client_sockets:
            sock.close()
        fabric.close()


def test_fabric_source_normal_close_does_not_record_spurious_error(tmp_path, monkeypatch):
    """Closing FabricSource before peers connect exits cleanly without latching a helper-exit error."""
    helper = tmp_path / "flare"
    helper.write_text(
        f"#!{sys.executable}\n"
        "import json, sys\n"
        "sys.stdin.readline()\n"
        'sys.stdout.write(json.dumps({"endpoint": "127.0.0.1:0"}) + "\\n")\n'
        "sys.stdout.flush()\n"
        "sys.stdin.read()\n"
    )
    helper.chmod(0o755)
    monkeypatch.setattr("ignition.cli.runtime.binary", lambda: helper)
    monkeypatch.setattr(environment, "_roce_devices", ())

    fabric = FabricSource(object(), b"k" * 32, "id", world=2, ring=False, streams=1)
    fabric.close()
    assert fabric.error is None
