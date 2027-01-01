# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Rank timing reduction, snapshot ordering, and benchmark peer failure handling."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import os
import socket
import threading
from types import SimpleNamespace

import pytest

from ignition.bench import executor


class Rank:
    def __init__(self, nanos, value):
        self.nanos, self.value = nanos, value
        self.saved = None
        self.commands = []
        self.failure = None
        self.restore_gate = None
        self.restoring = threading.Event()
        self.benchmark_state = {"value": value}
        self.runner = SimpleNamespace(device="cpu", stream=None, records=lambda frame: frame)

    def execute(self, command):
        operation = command["operation"]
        self.commands.append(operation)
        if operation == "snapshot":
            self.saved = self.value
        elif operation == "restore":
            self.restoring.set()
            if self.restore_gate is not None:
                assert self.restore_gate.wait(timeout=5)
            self.value = self.saved
        elif operation == "run":
            if self.failure is not None:
                raise RuntimeError(self.failure)
            self.value += 1
            return {"graph_ns": self.nanos}
        elif operation in ("release", "close"):
            self.saved = None
        else:
            raise AssertionError(operation)
        return {}


@contextmanager
def rank_executor(monkeypatch, ranks):
    monkeypatch.setattr(executor, "_RankBenchmark", lambda model: model)
    connections, threads, errors = [], [], []

    def serve(rank, connection):
        try:
            executor.serve_peer(rank, connection)
        except BaseException as error:
            errors.append(error)

    for rank in ranks[1:]:
        root, peer = socket.socketpair()
        connections.extend((root, peer))
        thread = threading.Thread(target=serve, args=(rank, peer), daemon=True)
        thread.start()
        threads.append(thread)
    prepared = SimpleNamespace(model=ranks[0], start_benchmark=lambda: connections[::2])
    steps = executor.BenchmarkExecutor(prepared)
    try:
        yield steps
    finally:
        steps.close()
        for thread in threads:
            thread.join(timeout=5)
            assert not thread.is_alive()
        for connection in connections:
            connection.close()
        assert not errors


def test_every_rank_restores_before_replay_and_slowest_rank_sets_latency(monkeypatch):
    ranks = [Rank(7_000_000, 3), Rank(9_500_000, 5), Rank(8_000_000, 7)]
    with rank_executor(monkeypatch, ranks) as steps:
        steps.snapshot()
        for sequence in range(3):
            steps.restore()
            assert [rank.value for rank in ranks] == [3, 5, 7]
            assert steps.run(dict(graph="round", sequence=sequence)) == 9_500_000
            assert [rank.value for rank in ranks] == [4, 6, 8]
        ranks[1].nanos = 1
        assert steps.run(dict(graph="round", sequence=3)) == 8_000_000
        steps.restore()
        steps.release_snapshot()
        assert all(rank.saved is None for rank in ranks)
    assert all(rank.commands[-1] == "close" for rank in ranks)


def test_restore_waits_for_peer_completion_before_returning(monkeypatch):
    ranks = [Rank(1, 3), Rank(2, 5)]
    gate = ranks[1].restore_gate = threading.Event()
    with rank_executor(monkeypatch, ranks) as steps:
        steps.snapshot()
        ranks[1].value = 99
        with ThreadPoolExecutor(1) as pool:
            restore = pool.submit(steps.restore)
            try:
                assert ranks[1].restoring.wait(timeout=5)
                assert not restore.done()
                assert ranks[1].value == 99
            finally:
                gate.set()
            restore.result(timeout=5)
        assert ranks[1].value == 5


@pytest.mark.parametrize("rank", [0, 1, 2])
def test_rank_failure_identifies_rank_and_consumes_all_replies(monkeypatch, rank):
    ranks = [Rank(1, 3), Rank(2, 5), Rank(3, 7)]
    ranks[rank].failure = "captured benchmark replay changed allocated CUDA memory"
    with rank_executor(monkeypatch, ranks) as steps:
        with pytest.raises(RuntimeError, match=rf"\({rank}, .*changed allocated CUDA memory"):
            steps.run(dict(graph="round", sequence=1))
        ranks[rank].failure = None
        assert steps.run(dict(graph="round", sequence=2)) == 3


def test_local_rank_rejects_replay_allocations(monkeypatch):
    import torch

    rank = object.__new__(executor._RankBenchmark)
    rank.runner = SimpleNamespace(device="cuda:0", run=lambda step: 1)
    sizes = iter((1024, 2048))
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda device: next(sizes))
    with pytest.raises(RuntimeError, match="changed allocated CUDA memory"):
        rank.execute(dict(operation="run", step={}))


def test_two_device_graphs_restore_each_ranks_mutable_state():
    if os.environ.get("FLARE_RUN_CUDA_TESTS") != "1":
        pytest.skip("set FLARE_RUN_CUDA_TESTS=1 on two assigned CUDA devices")
    import torch

    if torch.cuda.device_count() < 2:
        pytest.skip("two assigned CUDA devices are required")
    from ignition.preparation.execution import GraphSignature

    models, values = [], []
    for device in range(2):
        with torch.cuda.device(device):
            value = torch.full((16,), device + 3, dtype=torch.int64, device=device)
            stream = torch.cuda.Stream(device=device)
            stream.wait_stream(torch.cuda.current_stream(device))
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                value.add_(device + 1)
            stream.synchronize()
            value.fill_(device + 3)
            torch.cuda.synchronize(device)
            buffers = dict(frame_index=torch.zeros(1, dtype=torch.int32, device=device),
                           submission_sequence=torch.zeros(1, dtype=torch.int64, device=device),
                           completion_records=torch.zeros((2, 1, 24), dtype=torch.int64, device=device))
            models.append(SimpleNamespace(device=device, resources=(), session=SimpleNamespace(),
                manifest=lambda: {"graphs": [{"name": "round"}], "buffers": []},
                signatures={"round": GraphSignature("speculative", 1, 8)}, graphs={"round": graph},
                benchmark_state={"value": value}, buffers=buffers))
            values.append(value)
    root, peer = socket.socketpair()
    errors = []

    def serve():
        try:
            executor.serve_peer(models[1], peer)
        except BaseException as error:
            errors.append(error)

    thread = threading.Thread(target=serve, daemon=True)
    thread.start()
    prepared = SimpleNamespace(model=models[0], start_benchmark=lambda: (root,))
    steps = executor.BenchmarkExecutor(prepared)
    try:
        steps.snapshot()
        for sequence in range(3):
            steps.restore()
            assert [value.cpu().tolist() for value in values] == [[3] * 16, [4] * 16]
            elapsed = steps.run(dict(graph="round", uploads=(), frame=sequence % 2, sequence=sequence + 1))
            assert elapsed > 0
            assert [value.cpu().tolist() for value in values] == [[4] * 16, [6] * 16]
        steps.restore()
        steps.release_snapshot()
    finally:
        steps.close()
        thread.join(timeout=10)
        root.close()
        peer.close()
        assert not thread.is_alive()
        assert not errors
        for model in models:
            model.graphs["round"].reset()


def test_close_notifies_surviving_peers_and_skips_local_sync_when_peer_send_fails(monkeypatch):
    monkeypatch.setattr(executor, "_RankBenchmark", lambda model: model)
    ranks = [Rank(1, 3), Rank(2, 5), Rank(3, 7)]
    root1, peer1 = socket.socketpair()
    root2, peer2 = socket.socketpair()
    peer2_errors = []

    def serve2():
        try:
            executor.serve_peer(ranks[2], peer2)
        except BaseException as error:
            peer2_errors.append(error)

    thread2 = threading.Thread(target=serve2, daemon=True)
    thread2.start()
    prepared = SimpleNamespace(model=ranks[0], start_benchmark=lambda: (root1, root2))
    steps = executor.BenchmarkExecutor(prepared)
    try:
        # Rank 1 dies before teardown; close() must still notify rank 2 and skip rank 0's local
        # CUDA sync so teardown never deadlocks on a stranded collective.
        root1.close()
        peer1.close()
        with pytest.raises(RuntimeError, match=r"operation 'close' failed: \[\(1, 'OSError:"):
            steps.close()
        # Repeated close() is an idempotent no-op.
        steps.close()
        thread2.join(timeout=5)
        assert not thread2.is_alive()
        assert not peer2_errors
        assert ranks[2].commands == ["close"]
        assert "close" not in ranks[0].commands
    finally:
        for sock in (root1, peer1, root2, peer2):
            sock.close()


def test_exchange_send_failure_aborts_before_remaining_peers_or_local_and_latches(monkeypatch):
    monkeypatch.setattr(executor, "_RankBenchmark", lambda model: model)
    ranks = [Rank(1, 3), Rank(2, 5), Rank(3, 7)]
    root1, peer1 = socket.socketpair()
    root2, peer2 = socket.socketpair()
    peer2_errors = []

    def serve2():
        try:
            executor.serve_peer(ranks[2], peer2)
        except BaseException as error:
            peer2_errors.append(error)

    thread2 = threading.Thread(target=serve2, daemon=True)
    thread2.start()
    prepared = SimpleNamespace(model=ranks[0], start_benchmark=lambda: (root1, root2))
    steps = executor.BenchmarkExecutor(prepared)
    try:
        root1.close()
        peer1.close()
        with pytest.raises(RuntimeError, match=r"operation 'run' failed: \[\(1, 'OSError:"):
            steps.run(dict(graph="round", sequence=1))
        assert ranks[0].commands == []
        assert ranks[2].commands == []

        # Subsequent non-close exchanges fail fast without sending to surviving peers.
        with pytest.raises(RuntimeError, match="aborted after prior peer transport failure"):
            steps.run(dict(graph="round", sequence=2))
        assert ranks[0].commands == []
        assert ranks[2].commands == []

        # close() still sends 'close' to surviving rank 2 and skips local CUDA sync.
        with pytest.raises(RuntimeError, match=r"operation 'close' failed: \[\(1, 'OSError:"):
            steps.close()
        thread2.join(timeout=5)
        assert not thread2.is_alive()
        assert not peer2_errors
        assert ranks[2].commands == ["close"]
        assert "close" not in ranks[0].commands
    finally:
        for sock in (root1, peer1, root2, peer2):
            sock.close()


def test_exchange_receive_transport_failure_latches_and_close_skips_local_sync(monkeypatch):
    from ignition.preparation.host_ranks import receive_structured

    monkeypatch.setattr(executor, "_RankBenchmark", lambda model: model)
    ranks = [Rank(1, 3), Rank(2, 5), Rank(3, 7)]
    root1, peer1 = socket.socketpair()
    root2, peer2 = socket.socketpair()
    peer2_errors = []

    def serve1_crash_after_recv():
        # Receive 'run' and close socket without replying to simulate mid-step peer crash.
        command = receive_structured(peer1)
        assert command["operation"] == "run"
        peer1.close()

    def serve2():
        try:
            executor.serve_peer(ranks[2], peer2)
        except BaseException as error:
            peer2_errors.append(error)

    thread1 = threading.Thread(target=serve1_crash_after_recv, daemon=True)
    thread2 = threading.Thread(target=serve2, daemon=True)
    thread1.start()
    thread2.start()
    prepared = SimpleNamespace(model=ranks[0], start_benchmark=lambda: (root1, root2))
    steps = executor.BenchmarkExecutor(prepared)
    try:
        with pytest.raises(RuntimeError, match=r"operation 'run' failed: \[\(1, 'ConnectionError:"):
            steps.run(dict(graph="round", sequence=1))
        thread1.join(timeout=5)
        assert not thread1.is_alive()
        assert ranks[2].commands == ["run"]

        # close() still sends 'close' to surviving rank 2 and skips local CUDA sync even if
        # send_structured(root1, close) buffers locally before raising.
        with pytest.raises(RuntimeError, match=r"operation 'close' (failed|aborted after prior peer transport failure)"):
            steps.close()
        thread2.join(timeout=5)
        assert not thread2.is_alive()
        assert not peer2_errors
        assert ranks[2].commands == ["run", "close"]
        assert "close" not in ranks[0].commands
    finally:
        for sock in (root1, peer1, root2, peer2):
            sock.close()


def test_close_consumes_all_peer_replies_when_local_close_fails_on_healthy_transport(monkeypatch):
    monkeypatch.setattr(executor, "_RankBenchmark", lambda model: model)
    ranks = [Rank(1, 3), Rank(2, 5), Rank(3, 7)]
    original_execute = ranks[0].execute

    def failing_local_close(command):
        if command["operation"] == "close":
            raise RuntimeError("injected local close failure")
        return original_execute(command)

    ranks[0].execute = failing_local_close
    root1, peer1 = socket.socketpair()
    root2, peer2 = socket.socketpair()
    peer_errors = []

    def serve(rank, sock):
        try:
            executor.serve_peer(rank, sock)
        except BaseException as error:
            peer_errors.append(error)

    t1 = threading.Thread(target=serve, args=(ranks[1], peer1), daemon=True)
    t2 = threading.Thread(target=serve, args=(ranks[2], peer2), daemon=True)
    t1.start()
    t2.start()
    prepared = SimpleNamespace(model=ranks[0], start_benchmark=lambda: (root1, root2))
    steps = executor.BenchmarkExecutor(prepared)
    try:
        with pytest.raises(
            RuntimeError,
            match=r"operation 'close' failed: \[\(0, 'RuntimeError: injected local close failure'\)\]",
        ):
            steps.close()
        t1.join(timeout=5)
        t2.join(timeout=5)
        assert not t1.is_alive() and not t2.is_alive()
        assert not peer_errors
        assert ranks[1].commands == ["close"]
        assert ranks[2].commands == ["close"]
    finally:
        for sock in (root1, peer1, root2, peer2):
            sock.close()


def test_close_preserves_keyboard_interrupt_and_notifies_remaining_peers(monkeypatch):
    monkeypatch.setattr(executor, "_RankBenchmark", lambda model: model)
    ranks = [Rank(1, 3), Rank(2, 5), Rank(3, 7)]
    root1, peer1 = socket.socketpair()
    root2, peer2 = socket.socketpair()
    peer2_errors = []

    def serve2():
        try:
            executor.serve_peer(ranks[2], peer2)
        except BaseException as error:
            peer2_errors.append(error)

    thread2 = threading.Thread(target=serve2, daemon=True)
    thread2.start()
    real_send = executor.send_structured
    injected = [0]

    def interrupting_send(peer, command):
        if peer is root1 and command["operation"] == "close":
            injected[0] += 1
            raise KeyboardInterrupt("injected ctrl-c")
        real_send(peer, command)

    monkeypatch.setattr(executor, "send_structured", interrupting_send)
    prepared = SimpleNamespace(model=ranks[0], start_benchmark=lambda: (root1, root2))
    steps = executor.BenchmarkExecutor(prepared)
    try:
        with pytest.raises(KeyboardInterrupt, match="injected ctrl-c"):
            steps.close()
        assert injected == [1]
        thread2.join(timeout=5)
        assert not thread2.is_alive()
        assert not peer2_errors
        assert ranks[2].commands == ["close"]
        assert "close" not in ranks[0].commands
    finally:
        for sock in (root1, peer1, root2, peer2):
            sock.close()


def test_exchange_keyboard_interrupt_during_local_latches_transport_failed(monkeypatch):
    monkeypatch.setattr(executor, "_RankBenchmark", lambda model: model)
    ranks = [Rank(1, 3), Rank(2, 5)]
    root1, peer1 = socket.socketpair()
    peer1_errors = []

    def serve1():
        try:
            executor.serve_peer(ranks[1], peer1)
        except BaseException as error:
            peer1_errors.append(error)

    thread1 = threading.Thread(target=serve1, daemon=True)
    thread1.start()

    def interrupting_local(command):
        if command["operation"] == "run":
            raise KeyboardInterrupt("injected mid-exchange interrupt")
        return {}

    ranks[0].execute = interrupting_local
    prepared = SimpleNamespace(model=ranks[0], start_benchmark=lambda: (root1,))
    steps = executor.BenchmarkExecutor(prepared)
    try:
        with pytest.raises(KeyboardInterrupt, match="injected mid-exchange interrupt"):
            steps.run(dict(graph="round", sequence=1))
        assert steps._transport_failed is True
        # close() still notifies peer 1 to exit without blocking on misaligned replies or local sync.
        with pytest.raises(RuntimeError, match="aborted after prior peer transport failure"):
            steps.close()
        thread1.join(timeout=5)
        assert not thread1.is_alive()
        assert not peer1_errors
        assert ranks[1].commands == ["run", "close"]
        assert "close" not in ranks[0].commands
    finally:
        for sock in (root1, peer1):
            sock.close()


def test_exchange_keyboard_interrupt_during_rank1_send_latches_transport_failed(monkeypatch):
    monkeypatch.setattr(executor, "_RankBenchmark", lambda model: model)
    ranks = [Rank(1, 3), Rank(2, 5)]
    root1, peer1 = socket.socketpair()
    peer1_errors = []

    def serve1():
        try:
            executor.serve_peer(ranks[1], peer1)
        except BaseException as error:
            peer1_errors.append(error)

    thread1 = threading.Thread(target=serve1, daemon=True)
    thread1.start()
    real_send = executor.send_structured
    injected = [0]

    def interrupting_rank1_send(peer, command):
        real_send(peer, command)
        if peer is root1 and command["operation"] == "run":
            injected[0] += 1
            raise KeyboardInterrupt("injected mid-send interrupt on rank 1")

    monkeypatch.setattr(executor, "send_structured", interrupting_rank1_send)
    prepared = SimpleNamespace(model=ranks[0], start_benchmark=lambda: (root1,))
    steps = executor.BenchmarkExecutor(prepared)
    try:
        with pytest.raises(KeyboardInterrupt, match="injected mid-send interrupt on rank 1"):
            steps.run(dict(graph="round", sequence=1))
        assert injected == [1]
        assert steps._transport_failed is True
        assert ranks[0].commands == []
        # close() sends 'close' to peer 1 and unwinds immediately without blocking in receive_json
        # or calling local CUDA sync.
        with pytest.raises(RuntimeError, match="aborted after prior peer transport failure"):
            steps.close()
        thread1.join(timeout=5)
        assert not thread1.is_alive()
        assert not peer1_errors
        assert ranks[1].commands == ["run", "close"]
        assert "close" not in ranks[0].commands
    finally:
        for sock in (root1, peer1):
            sock.close()
