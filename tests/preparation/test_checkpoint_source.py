# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Checkpoint peers receive authenticated requested bytes and never weight files."""

from array import array
from contextlib import contextmanager
import json
import hmac
import os
import queue
import socket
import struct
import threading
from types import SimpleNamespace
from unittest import mock

import pytest

from ignition.declaration import Checkpoint
from ignition.preparation import checkpoint_source as transport
from ignition.preparation.checkpoint import inspect_indexed_checkpoint
from ignition.preparation.runtime_core import FileSource


def checkpoint(directory):
    directory.mkdir()
    selected, unused = bytes(range(32)), b"unrequested-engram" * 8192
    header = json.dumps({"selected": {"dtype": "U8", "shape": [4, 8], "data_offsets": [0, 32]},
                         "engram": {"dtype": "U8", "shape": [len(unused)],
                                    "data_offsets": [32, 32 + len(unused)]}}).encode()
    (directory / "weights.safetensors").write_bytes(struct.pack("<Q", len(header)) + header + selected + unused)
    (directory / "config.json").write_text('{}')
    (directory / "model.safetensors.index.json").write_text(json.dumps({
        "metadata": {"total_size": 32 + len(unused)},
        "weight_map": {"selected": "weights.safetensors", "engram": "weights.safetensors"}}))
    return len(header) + 8


@contextmanager
def connected(tmp_path, streams=1):
    original = tmp_path / "original"
    offset = checkpoint(original)
    description = SimpleNamespace(repository=str(original), revision="immutable")
    root = transport.RootSource(original, description)
    sender, receiver = socket.socketpair()
    sender.settimeout(5)
    receiver.settimeout(5)
    server = transport.SourceServer(root, sender, b"k" * 32, 1, "code")
    server.thread.start()
    client = None
    channels = []
    try:
        client = transport.RemoteSource(receiver, b"k" * 32, 1, "code", description, directory=tmp_path)
        server.wait_ready()
        if streams > 1:
            client.control_stats = dict(client.stats)
            client.channels = queue.Queue()
            client.streams = streams
            for _ in range(streams):
                left, right = socket.socketpair()
                left.settimeout(5)
                right.settimeout(5)
                reader = transport.SourceServer(root, left, b"k" * 32, 1, "code")
                reader.thread.start()
                channels.append((reader, right))
                channel, _ = transport.authenticate(right, b"k" * 32, rank=1, identity="code")
                channel.receive("catalog")
                channel.send("ready")
                channel.receive("ready")
                stats = dict(payload_bytes=0, metadata_bytes=0, requests=0)
                client.channel_stats.append((channel, stats))
                client.channels.put((channel, stats))
        yield client, server, offset
        if not client.finished and server.error is None:
            client.finish()
        if server.error is None:
            server.join()
        for reader, _ in channels:
            reader.join()
        if client.finished:
            assert {field: server.stats[field] + sum(reader.stats[field] for reader, _ in channels)
                    for field in client.stats} == client.stats
    finally:
        for reader, connection in channels:
            connection.close()
            try:
                reader.connection.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            reader.thread.join(5)
            reader.connection.close()
        receiver.close()
        sender.shutdown(socket.SHUT_RDWR)
        server.thread.join(5)
        assert not server.thread.is_alive()
        sender.close()
        if client is not None:
            client.close()
        root.close()


def test_only_selected_row_bytes_cross_the_wire(tmp_path):
    with connected(tmp_path) as (client, server, start):
        before = dict(client.stats)
        assert client.read("weights.safetensors", start + 1, 2, 4, 8) == bytes((1, 2, 9, 10, 17, 18, 25, 26))
        assert client.stats["payload_bytes"] - before["payload_bytes"] == 8
        assert server.stats == client.stats
        assert not list(client.snapshot.rglob("*.safetensors"))
        assert client.stats["payload_bytes"] == 8
        client.finish()
        server.join()
        # The authenticated end marker leaves the socket exactly at the prepared report boundary.
        receiver = client.channel.connection
        transport._packet(receiver, b"prepared report")
        assert transport._receive(server.connection) == b"prepared report"


@pytest.mark.parametrize("width,rows,stride", [(1, 32, 1), (32, 1, 0), (4, 4, 8), (2, 4, 0)])
def test_row_geometry_preserves_requested_bytes(tmp_path, width, rows, stride):
    with connected(tmp_path) as (client, _, start):
        raw = bytes(range(32))
        expected = b"".join(raw[i * stride:i * stride + width] for i in range(rows))
        assert client.read("weights.safetensors", start, width, rows, stride) == expected


def test_receive_fragmented_checkpoint_block():
    payload = bytes(range(256)) * (transport.BLOCK_BYTES // 256)
    left, right = socket.socketpair()
    with left, right:
        sender = threading.Thread(target=left.sendall, args=(payload,))
        sender.start()
        try:
            assert transport._exact(right, len(payload)) == payload
        finally:
            right.close()
            sender.join(5)
        assert not sender.is_alive()


def test_full_checkpoint_frames_match_wire_format_and_keep_independent_storage():
    payload = bytes(range(256)) * (transport.BLOCK_BYTES // 256)
    key = b"k" * 32
    left, right = socket.socketpair()
    with left, right:
        root = transport.Channel(left, key, server=True)
        peer = transport.Channel(right, key, server=False)
        sender = threading.Thread(target=root.send, args=("data", payload))
        sender.start()
        try:
            header = transport._receive(right)
            assert json.loads(header) == {"kind": "data", "sequence": 0, "bytes": len(payload)}
            assert transport._exact(right, len(payload)) == payload
            assert transport._exact(right, 32) == hmac.digest(key, b"root" + header + payload, "sha256")
        finally:
            sender.join(5)
        assert not sender.is_alive()
        peer.received = 1
        root.send("data", b"first")
        _, first = peer.receive("data")
        root.send("data", b"later")
        _, second = peer.receive("data")
        assert first == b"first" and second == b"later"


def test_parallel_prefetch_is_bounded_and_drains_before_return(tmp_path):
    from contextlib import closing
    from ignition.preparation.remote_weights import RemoteWeightSession

    with connected(tmp_path, 4) as (client, server, start):
        adapter = RemoteWeightSession.__new__(RemoteWeightSession)
        adapter.source = client
        barrier = threading.Barrier(4, timeout=5)
        read = client.read
        def gated(*args):
            barrier.wait()
            return read(*args)
        client.read = gated
        requests = ((("weights.safetensors", start + index, 1, 1, 0), index) for index in range(12))
        with closing(adapter._prefetch(requests)) as received:
            first = next(received)
            assert first == (0, bytes([0]))
            # The consumer holds the first buffer; no fifth read can replace it yet.
            assert sum(stats["requests"] for _, stats in client.channel_stats) <= 4
            result = [first, *received]
        assert result == [(index, bytes([index])) for index in range(12)]
        assert client.stats["payload_bytes"] == 12
        assert server.stats["payload_bytes"] == 0


def test_failed_parallel_read_closes_and_joins_all_workers(tmp_path):
    from contextlib import closing
    from ignition.preparation.remote_weights import RemoteWeightSession

    with pytest.raises(RuntimeError, match="checkpoint source rejected access: interrupted source range"):
        with connected(tmp_path, 4) as (client, server, start):
            adapter = RemoteWeightSession.__new__(RemoteWeightSession)
            adapter.source = client
            original = server.source.read
            def failing(name, offset, *args, **kwargs):
                if offset == start + 2:
                    raise ConnectionError("interrupted source range")
                return original(name, offset, *args, **kwargs)
            server.source.read = failing
            requests = ((("weights.safetensors", start + index, 1, 1, 0), index) for index in range(12))
            try:
                with closing(adapter._prefetch(requests)) as received:
                    list(received)
            finally:
                assert not any(thread.name.startswith("flare-checkpoint-read") for thread in threading.enumerate())


@pytest.mark.parametrize("streams", [1, 4, 8])
def test_calibration_prefetch_preserves_values_empty_tensors_and_budget(tmp_path, streams):
    import torch
    from b12x.loader._checkpoint import TensorRange
    from ignition.preparation.remote_weights import RemoteWeightSession

    with connected(tmp_path, streams) as (client, _, start):
        adapter = RemoteWeightSession.__new__(RemoteWeightSession)
        adapter.source, adapter.names, adapter.metadata_bytes = client, ("weights.safetensors",), 0
        entries = [TensorRange(str(index), 0, start + index, 1, (1,), torch.uint8) for index in range(16)]
        entries.insert(4, TensorRange("empty", 0, start, 0, (0,), torch.uint8))
        values = adapter._metadata_values(entries)
        assert values["empty"].numel() == 0
        assert [values[str(index)].item() for index in range(16)] == list(range(16))
        assert adapter.metadata_bytes == client.stats["payload_bytes"] == 16
        adapter.metadata_bytes = 64 << 20
        with pytest.raises(ValueError, match="64 MiB"):
            adapter._metadata_values(entries[:1])


def test_source_disables_read_ahead_before_serving_selective_ranges(tmp_path, monkeypatch):
    advise, read = os.posix_fadvise, os.pread
    random_access = set()
    reads = []

    def fadvise(descriptor, offset, length, advice):
        if advice == os.POSIX_FADV_RANDOM:
            random_access.add(descriptor)
        return advise(descriptor, offset, length, advice)

    def pread(descriptor, length, offset):
        assert descriptor in random_access
        reads.append((descriptor, length, offset))
        return read(descriptor, length, offset)

    monkeypatch.setattr(os, "posix_fadvise", fadvise)
    monkeypatch.setattr(os, "pread", pread)
    with connected(tmp_path) as (client, server, start):
        assert {held.descriptor for held in server.source.files.values()} == random_access
        assert client.read("weights.safetensors", start, 8, 2, 16) == bytes((*range(8), *range(16, 24)))
        assert reads
        assert client.stats == server.stats


def test_headers_and_file_sources_require_the_scoped_owner(tmp_path):
    with connected(tmp_path) as (client, _, start):
        with pytest.raises(RuntimeError, match="active source owner"):
            inspect_indexed_checkpoint(client.snapshot)
        with client.activate():
            manifest = inspect_indexed_checkpoint(client.snapshot)
            assert manifest.tensors["selected"].offset == start
            source = FileSource(client.snapshot / "weights.safetensors", start + 32, 64)
            assert source.nbytes == 64
            assert client.stats["payload_bytes"] == 0
        with pytest.raises(RuntimeError, match="active source owner"):
            transport.source_size(source.path)


@pytest.mark.parametrize("offset,width,rows,stride", [(-1, 1, 1, 0), (0, 1, 0, 0),
    (0, transport.BLOCK_BYTES + 1, 1, 0), (0, 2, 2, transport.BLOCK_BYTES), (1 << 63, 1, 1, 0)])
def test_invalid_row_requests_fail_before_transfer(tmp_path, offset, width, rows, stride):
    with connected(tmp_path) as (client, server, _):
        before = dict(server.stats)
        with pytest.raises(ValueError):
            client.read("weights.safetensors", offset, width, rows, stride)
        assert server.stats == before


@pytest.mark.parametrize("name", ["../escape", "/absolute", "a/../b", "a\\b", "./weights.safetensors"])
def test_paths_cannot_escape_source(name):
    with pytest.raises(ValueError):
        transport.relative_name(name)


def test_source_mutation_aborts_the_same_reader(tmp_path):
    with connected(tmp_path) as (client, server, start):
        path = server.source.snapshot / "weights.safetensors"
        with path.open("r+b") as stream:
            stream.seek(start)
            stream.write(b"!")
        with pytest.raises(RuntimeError, match="checkpoint source changed after admission: weights.safetensors"):
            client.read("weights.safetensors", start, 1)
        server.thread.join(5)
        assert isinstance(server.error, RuntimeError)
        assert "changed" in str(server.error)


def test_disconnect_aborts_reader_and_private_metadata_is_removed(tmp_path):
    with connected(tmp_path) as (client, server, _):
        directory = client.snapshot
        client.channel.connection.shutdown(socket.SHUT_RDWR)
        server.thread.join(5)
        assert isinstance(server.error, ConnectionError)
        client.close()
        assert not directory.exists()


def test_channel_rejects_tamper_and_replay():
    sender, receiver = socket.socketpair()
    try:
        root = transport.Channel(sender, b"k" * 32, server=True)
        peer = transport.Channel(receiver, b"k" * 32, server=False)
        root.send("data", b"exact bytes")
        assert peer.receive("data")[1] == b"exact bytes"
        root.sent = 0
        root.send("data", b"replayed")
        with pytest.raises(ValueError, match="sequence"):
            peer.receive("data")
        bad = transport.Channel(sender, b"x" * 32, server=True)
        bad.send("data", b"modified")
        with pytest.raises(ValueError, match="authentication"):
            peer.receive("data")
    finally:
        sender.close()
        receiver.close()


def test_end_marker_byte_accounting_is_authenticated(tmp_path):
    with connected(tmp_path) as (client, server, _):
        client.stats["payload_bytes"] += 1
        with pytest.raises(RuntimeError, match="checkpoint source completion byte accounting differs"):
            client.finish()
        server.thread.join(5)
        assert "accounting" in str(server.error)


def test_finish_reports_checkpoint_identity_change(tmp_path, capsys):
    with connected(tmp_path) as (client, server, _):
        source = server.source.snapshot / "weights.safetensors"
        link = server.source.snapshot / "temporary-link"
        os.link(source, link)
        os.unlink(link)
        with pytest.raises(RuntimeError, match="checkpoint source changed after admission"):
            client.finish()
        server.thread.join(5)
        assert isinstance(server.error, RuntimeError)
        assert capsys.readouterr().out == ("flare: checkpoint source for rank 1 failed: "
                                           "checkpoint source changed after admission: weights.safetensors\n")


def test_channel_delivers_authenticated_error_when_expecting_data():
    sender, receiver = socket.socketpair()
    try:
        root = transport.Channel(sender, b"k" * 32, server=True)
        peer = transport.Channel(receiver, b"k" * 32, server=False)
        root.send("error", error="source changed")
        with pytest.raises(RuntimeError, match="source changed"):
            peer.receive("data")
    finally:
        sender.close()
        receiver.close()


def test_channel_rejects_unauthenticated_error():
    sender, receiver = socket.socketpair()
    try:
        root = transport.Channel(sender, b"x" * 32, server=True)
        peer = transport.Channel(receiver, b"k" * 32, server=False)
        root.send("error", error="forged")
        with pytest.raises(ValueError, match="authentication"):
            peer.receive("data")
    finally:
        sender.close()
        receiver.close()


@pytest.mark.parametrize("streams", [1, 4, 8])
def test_adapter_preserves_packed_rows_and_cpu_pointer_records(tmp_path, streams):
    from ignition.preparation.remote_weights import RemoteWeightSession

    with connected(tmp_path, streams) as (client, _, start), client.activate():
        manifest = inspect_indexed_checkpoint(client.snapshot)
        adapter = RemoteWeightSession.__new__(RemoteWeightSession)
        adapter.source, adapter.checkpoint = client, manifest
        adapter.names = ("weights.safetensors",)
        path = tmp_path / "bounded-buffer"
        adapter.buffer_write = os.open(path, os.O_RDWR | os.O_CREAT, 0o600)
        adapter.buffer_read = os.open(path, os.O_RDONLY)
        observed = []
        def execute(self, records):
            values = list(records)
            observed.append((values, None if values[4] == 2 else os.pread(values[0], values[2] * values[5], 0)))
        pwrite = os.pwrite
        writes = []

        def short_write(fd, view, offset):
            assert isinstance(view, memoryview)
            writes.append((offset, len(view), view.obj))
            return pwrite(fd, view[:3], offset)

        try:
            with mock.patch("b12x.loader._checkpoint.DirectWeightSession._execute", execute), \
                    mock.patch.object(os, "pwrite", short_write):
                adapter._execute(array("Q", (0, start + 1, 2, 1000, 0, 4, 8, 4,
                                               0, 9000, 4, 2000, 2, 1, 0, 0)))
            assert [(offset, size) for offset, size, _ in writes] == [(0, 8), (3, 5), (6, 2)]
            assert all(buf is writes[0][2] for _, _, buf in writes)
            assert observed[0][1] == bytes((1, 2, 9, 10, 17, 18, 25, 26))
            assert observed[0][0][2:] == [2, 1000, 0, 4, 2, 4]
            assert observed[1][0] == [0, 9000, 4, 2000, 2, 1, 0, 0]
            assert client.stats["payload_bytes"] == 8
            observed.clear()
            with mock.patch("b12x.loader._checkpoint.DirectWeightSession._execute", execute):
                adapter._execute(array("Q", (0, start, 2, 3000, 0, 3, 8, 8,
                                               0, start + 2, 2, 3002, 0, 3, 8, 8)))
            assert [value for _, value in observed] == [bytes((0, 1, 8, 9, 16, 17)),
                                                       bytes((2, 3, 10, 11, 18, 19))]
            with pytest.raises(ValueError, match="overlapping"), \
                    mock.patch("b12x.loader._checkpoint.DirectWeightSession._execute", execute):
                adapter._execute(array("Q", (0, start, 2, 3000, 0, 3, 8, 8,
                                               0, start + 2, 2, 3001, 0, 3, 8, 8)))
        finally:
            os.close(adapter.buffer_write)
            os.close(adapter.buffer_read)


def test_wide_rows_preserve_bf16_expansion_and_destination_stride():
    from ignition.preparation import remote_weights

    with mock.patch.object(remote_weights, "BLOCK_BYTES", 8):
        actual = list(remote_weights.chunks(100, 12, 2, 20, 1000, 32, 1))
    assert actual == [(100, 8, 1, 20, 1000, 32), (120, 8, 1, 20, 1032, 32),
                      (108, 4, 1, 20, 1016, 32), (128, 4, 1, 20, 1048, 32)]
    assert list(remote_weights.chunks(0, 0, 1, 0, 0, 0, 0)) == []


def test_strided_destination_intersection_matches_written_bytes():
    import random
    from ignition.preparation.remote_weights import destinations_overlap

    randomizer = random.Random(192)
    for _ in range(500):
        def descriptor():
            width = randomizer.randint(1, 12)
            return (randomizer.randint(0, 64), width, randomizer.randint(1, 12),
                    width + randomizer.randint(0, 16))
        left, right = descriptor(), descriptor()
        def touched(value):
            start, width, rows, stride = value
            return {start + row * stride + column for row in range(rows) for column in range(width)}
        assert destinations_overlap(left, right) == bool(touched(left) & touched(right))


def test_shared_cache_release_skips_virtual_tensor_files(tmp_path):
    from ignition.preparation.host_memory import release_page_cache

    with connected(tmp_path) as (client, _, _), client.activate():
        release_page_cache([client.snapshot / "weights.safetensors"])


def test_shared_scalar_read_uses_only_its_declared_bytes(tmp_path):
    import torch

    with connected(tmp_path) as (client, _, start), client.activate():
        manifest = inspect_indexed_checkpoint(client.snapshot)
        selected = transport.read_small_tensor(manifest, "selected", limit=32)
        assert torch.equal(selected, torch.arange(32, dtype=torch.uint8).reshape(4, 8))
        assert client.stats["payload_bytes"] == 32
        with pytest.raises(ValueError, match="budget"):
            transport.read_small_tensor(manifest, "engram", limit=1024)


def test_private_token_is_required(tmp_path):
    path = tmp_path / "credential"
    path.write_bytes(b"k" * 32)
    path.chmod(0o644)
    with pytest.raises(ValueError, match="private"):
        transport.token(path)
    path.chmod(0o600)
    assert transport.token(path) == b"k" * 32


def test_wrong_peer_credential_cannot_read_the_catalog(tmp_path):
    original = tmp_path / "original"
    checkpoint(original)
    description = SimpleNamespace(repository=str(original), revision="immutable")
    root = transport.RootSource(original, description)
    sender, receiver = socket.socketpair()
    sender.settimeout(5)
    receiver.settimeout(5)
    server = transport.SourceServer(root, sender, b"k" * 32, 1, "code")
    server.thread.start()
    try:
        with pytest.raises(ConnectionError):
            transport.RemoteSource(receiver, b"wrong" * 8, 1, "code", description, directory=tmp_path)
        server.thread.join(5)
        assert "authentication" in str(server.error)
        assert not list(tmp_path.glob("flare-checkpoint-*"))
    finally:
        sender.close()
        receiver.close()
        root.close()


def test_completed_root_reads_release_aligned_page_cache(tmp_path):
    with connected(tmp_path) as (client, server, start):
        with mock.patch.object(transport.os, "posix_fadvise") as advise:
            client.read("weights.safetensors", start + 1, 2, 4, 8)
        descriptor, offset, length, advice = advise.call_args.args
        page = os.sysconf("SC_PAGESIZE")
        assert descriptor == server.source.files["weights.safetensors"].descriptor
        assert offset % page == length % page == 0
        assert offset <= start + 1 and offset + length >= start + 27
        assert advice == os.POSIX_FADV_DONTNEED


@pytest.mark.parametrize("failed_send", [False, True])
def test_peer_export_keeps_the_remote_owner_for_cleanup(tmp_path, monkeypatch, failed_send):
    import contextlib
    import signal
    import flare_heliopause
    import torch.distributed as dist
    from ignition.preparation import host_ranks, runtime_core
    from ignition.preparation.core_file import read_sources
    from ignition.preparation.core_snapshot import ExportOptions

    events = []
    control_root, control_peer = socket.socketpair()
    data_root, data_peer = socket.socketpair()
    for connection in (control_root, control_peer, data_root, data_peer):
        connection.settimeout(5)
    root_channel = transport.Channel(data_root, b"k" * 32, server=True)
    peer_channel = transport.Channel(data_peer, b"k" * 32, server=False)
    destination = tmp_path / "received.json"
    receiver_errors = []
    def receive_export():
        try:
            request = dict(control_fd=control_root.fileno(),
                           channels=host_ranks._export_channels([root_channel]),
                           destination=str(destination))
            stage = flare_heliopause.NativeExportStage(None, None, tmp_path / "cache")
            try:
                flare_heliopause.export_receive_ranks(
                    json.dumps([request]), tmp_path / "cache", False,
                    (control_root, root_channel), stage)
            finally:
                stage.close()
        except BaseException as error:
            receiver_errors.append(error)
    receiver = None
    if failed_send:
        control_root.close()
    else:
        receiver = threading.Thread(target=receive_export)
        receiver.start()
    class Owner:
        stats = dict(payload_bytes=0, metadata_bytes=0, requests=0)
        channel_stats = [(peer_channel, {})]
        def report(self):
            return dict(self.stats)
        @contextlib.contextmanager
        def activate(self):
            yield tmp_path
        def finish(self, *, keep_transport=False):
            events.append("drained")
        def close_transport(self):
            events.append("transport-closed")
        def close(self):
            events.append("owner-closed")
    owner = Owner()
    def remote(*args, **kwargs):
        kwargs["on_created"](owner)
        return owner
    class Control:
        def getsockname(self):
            return "127.0.0.1", 0
        def fileno(self):
            assert "drained" in events and "owner-closed" not in events
            events.append("core-send-started")
            return control_peer.fileno()
        def close(self):
            control_peer.close()
    model = SimpleNamespace(memory_report={}, manifest=lambda: None, close=lambda: events.append("model-closed"))
    assignment = {"config": None, "prepare": lambda *args, **kwargs: model,
                  "store": ("127.0.0.1", 1234), "exporting": False}
    source = tmp_path / "weights.bin"
    source.write_bytes(b"synthetic weights")
    commands = iter((
        {"cmd": "checkpoint-source", "repository": "org/model", "revision": "rev"},
        {"cmd": "export", "options": {}, "settings": host_ranks._encode_export_options(ExportOptions(tmp_path))},
        {"cmd": "close"},
    ))
    def export(*args, **kwargs):
        from ignition.preparation.core_file import write_sources
        from ignition.preparation.runtime_core_pb2 import ModelIndex, BundleIndex, Span
        size = source.stat().st_size
        index = ModelIndex(version=4, ranks=[BundleIndex(resources={'weights': Span(nbytes=size)})])
        write_sources(args[3], index, [(0, source, 0, size)])
        return SimpleNamespace(memory_inventory={},
                               native_output=flare_heliopause.NativeRankOutput.from_sources(args[3]))
    monkeypatch.setattr(transport, "RemoteSource", remote)
    monkeypatch.setattr(transport, "token", lambda path: b"test" * 8)
    monkeypatch.setattr(host_ranks, "_watch_until_closed", lambda *args, **kwargs: None)
    monkeypatch.setattr(host_ranks, "_use_interface", lambda *args: None)
    monkeypatch.setattr(host_ranks, "receive_json", lambda *args: next(commands))
    monkeypatch.setattr(host_ranks, "receive_assignment", lambda *args: assignment)
    monkeypatch.setattr(host_ranks, "send_json", lambda *args: None)
    monkeypatch.setattr(runtime_core, "export_model", export)
    monkeypatch.setattr(dist, "TCPStore", lambda *args, **kwargs: None)
    monkeypatch.setattr(dist, "init_process_group", lambda *args, **kwargs: None)
    monkeypatch.setattr(dist, "destroy_process_group", lambda: None)
    def exit_process(code):
        raise SystemExit(code)
    monkeypatch.setattr(host_ranks.os, "_exit", exit_process)
    previous = signal.getsignal(signal.SIGINT)
    try:
        if failed_send:
            with pytest.raises(SystemExit):
                host_ranks.serve_peer(Control(), SimpleNamespace(close=lambda: None), 1, 2,
                                      hub_cache=tmp_path, export_staging=tmp_path, identity="test")
        else:
            host_ranks.serve_peer(Control(), SimpleNamespace(close=lambda: None), 1, 2,
                                  hub_cache=tmp_path, export_staging=tmp_path, identity="test")
    finally:
        signal.signal(signal.SIGINT, previous)
        if receiver is not None:
            receiver.join(10)
            assert not receiver.is_alive() and not receiver_errors
        for connection in (control_root, control_peer, data_root, data_peer):
            connection.close()
    assert events.count("owner-closed") == 1
    assert events.index("drained") < events.index("core-send-started") < events.index("owner-closed")
    if not failed_send:
        assert events.index("core-send-started") < events.index("transport-closed") < events.index("owner-closed")
        index, locate = read_sources(destination)
        [(path, offset, size)] = locate(index.ranks[0].resources["weights"])
        with path.open("rb") as stream:
            stream.seek(offset)
            assert stream.read(size) == b"synthetic weights"


@pytest.mark.parametrize("carrier_has_frontend", [True, False])
def test_single_file_carrier_overlay_works_under_remote_source_peer_rank(tmp_path, carrier_has_frontend):
    from ignition.declaration import CheckpointOverlay
    from ignition.preparation.checkpoint import check_overlay, checkpoint_assets_root
    from ignition.preparation.frontend import prepare_frontend

    overlay = CheckpointOverlay(
        manifest="overlay-manifest.json",
        schema="example.remote-single.v1",
        assets_subdir="carrier",
        required_files=("meta/transform.json",),
    )
    original = tmp_path / "overlay-origin"
    carrier = original / "carrier"
    carrier.mkdir(parents=True)
    selected = bytes(range(32))
    header = json.dumps({"selected": {"dtype": "U8", "shape": [4, 8], "data_offsets": [0, 32]}}).encode()
    carrier_file = carrier / "model.safetensors"
    carrier_file.write_bytes(struct.pack("<Q", len(header)) + header + selected)
    carrier_size = carrier_file.stat().st_size
    if carrier_has_frontend:
        (carrier / "config.json").write_text(json.dumps({"architectures": ["SynthModelForCausalLM"]}))
        (carrier / "tokenizer_config.json").write_text(json.dumps({"bos_token": "<s>", "eos_token": "</s>"}))
    (original / "meta").mkdir()
    (original / "meta" / "transform.json").write_text("{}")
    (original / "parts").mkdir()
    sidecar_header = json.dumps({"side": {"dtype": "U8", "shape": [8], "data_offsets": [0, 8]}}).encode()
    sidecar_file = original / "parts" / "layer-0.safetensors"
    sidecar_file.write_bytes(struct.pack("<Q", len(sidecar_header)) + sidecar_header + b"\x05" * 8)
    sidecar_size = sidecar_file.stat().st_size
    (original / overlay.manifest).write_text(json.dumps({
        "schema": overlay.schema,
        "files": [{"path": "parts/layer-0.safetensors", "bytes": sidecar_size}],
    }))

    description = SimpleNamespace(repository=str(original), revision="immutable")
    root = transport.RootSource(original, description)
    sender, receiver = socket.socketpair()
    sender.settimeout(5)
    receiver.settimeout(5)
    server = transport.SourceServer(root, sender, b"k" * 32, 1, "code")
    server.thread.start()
    client = None
    try:
        client = transport.RemoteSource(receiver, b"k" * 32, 1, "code", description, directory=tmp_path)
        server.wait_ready()
        assert not (client.snapshot / "carrier" / "model.safetensors").exists()
        assert not (client.snapshot / "parts" / "layer-0.safetensors").exists()
        if not carrier_has_frontend:
            assert not (client.snapshot / "carrier").exists()

        # Outside client.activate(), marked remote snapshot access must fail closed.
        with pytest.raises(RuntimeError, match="active source owner"):
            checkpoint_assets_root(client.snapshot, overlay)

        with client.activate():
            assets = checkpoint_assets_root(client.snapshot, overlay)
            assert assets == client.snapshot / "carrier"
            checked_assets, stored = check_overlay(client.snapshot, overlay, complete=True)
            assert checked_assets == client.snapshot / "carrier"
            assert stored == carrier_size + sidecar_size
            manifest = inspect_indexed_checkpoint(assets)
            assert manifest.tensors["selected"].shape == (4, 8)
            assert manifest.tensors["selected"].offset == len(header) + 8
            values = transport.read_small_tensor(manifest, "selected", limit=64)
            assert values.reshape(-1).tolist() == list(range(32))
            if carrier_has_frontend:
                frontend = prepare_frontend(client.snapshot, eos_token_ids=[2], overlay=overlay)
                assert frontend["eos_token_ids"] == [2]

        client.finish()
        server.join()
    finally:
        receiver.close()
        try:
            sender.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        server.thread.join(5)
        assert not server.thread.is_alive()
        sender.close()
        if client is not None:
            client.close()
        root.close()


def test_create_memfd_uses_os_memfd_create_when_available():
    from ignition.preparation import remote_weights

    calls = []
    def fake_memfd_create(name, flags):
        calls.append((name, flags))
        return 42

    with (
        mock.patch.object(remote_weights.os, "memfd_create", fake_memfd_create, create=True),
        mock.patch.object(remote_weights.os, "MFD_CLOEXEC", 1, create=True),
        mock.patch.object(remote_weights.ctypes, "CDLL", side_effect=AssertionError("unexpected libc fallback")),
    ):
        assert remote_weights._create_memfd("flare-checkpoint-read") == 42
    assert calls == [("flare-checkpoint-read", 1)]


def test_create_memfd_falls_back_to_libc_when_os_omits_memfd_create():
    import errno
    from ignition.preparation import remote_weights

    with (
        mock.patch.object(remote_weights.os, "memfd_create", None, create=True),
        mock.patch.object(remote_weights.os, "MFD_CLOEXEC", None, create=True),
    ):
        fd = remote_weights._create_memfd("flare-checkpoint-read")
        read_fd = None
        direct_fd = None
        try:
            assert fd >= 0
            assert not os.get_inheritable(fd)
            payload = bytes(range(256)) * 16
            os.ftruncate(fd, len(payload))
            assert os.pwrite(fd, payload, 0) == len(payload)
            read_fd = os.open(f"/proc/self/fd/{fd}", os.O_RDONLY | os.O_CLOEXEC)
            assert os.pread(read_fd, len(payload), 0) == payload
            direct_fd = os.open(f"/proc/self/fd/{fd}", os.O_RDONLY | os.O_DIRECT | os.O_CLOEXEC)
            assert not os.get_inheritable(direct_fd)
        finally:
            if direct_fd is not None:
                os.close(direct_fd)
            if read_fd is not None:
                os.close(read_fd)
            os.close(fd)

        with pytest.raises(OSError) as overlong:
            remote_weights._create_memfd("a" * 300)
        assert overlong.value.errno == errno.EINVAL

        with mock.patch.object(remote_weights.ctypes, "CDLL", return_value=SimpleNamespace()):
            with pytest.raises(OSError) as missing:
                remote_weights._create_memfd("flare-checkpoint-read")
            assert missing.value.errno == errno.ENOSYS


def test_remote_weight_session_closes_super_when_memfd_creation_fails(tmp_path):
    import errno
    from ignition.preparation import remote_weights

    closed = []
    with connected(tmp_path) as (client, _, _), client.activate():
        manifest = inspect_indexed_checkpoint(client.snapshot)
        with (
            mock.patch.object(remote_weights.DirectWeightSession, "__init__", return_value=None),
            mock.patch.object(remote_weights.DirectWeightSession, "_close", lambda self: closed.append(True)),
            mock.patch.object(
                remote_weights,
                "_create_memfd",
                side_effect=OSError(errno.ENOSYS, "unavailable"),
            ),
        ):
            with pytest.raises(OSError, match="unavailable"):
                remote_weights.RemoteWeightSession(client, manifest, device=0)
    assert closed == [True]


def test_remote_weight_session_reuses_persistent_executor_and_shuts_down_on_close(tmp_path):
    from contextlib import closing
    from ignition.preparation import remote_weights

    closed_super = []
    with connected(tmp_path, 4) as (client, _, start), client.activate():
        manifest = inspect_indexed_checkpoint(client.snapshot)
        with (
            mock.patch.object(remote_weights.DirectWeightSession, "__init__", return_value=None),
            mock.patch.object(remote_weights.DirectWeightSession, "_close", lambda self: closed_super.append(True)),
        ):
            adapter = remote_weights.RemoteWeightSession(client, manifest, device=0)
            try:
                for batch_idx in range(2):
                    requests = (
                        (("weights.safetensors", start + batch_idx * 4 + i, 2, 1, 0), i)
                        for i in range(4)
                    )
                    with closing(adapter._prefetch(requests)) as received:
                        items = list(received)
                    assert [idx for idx, _ in items] == [0, 1, 2, 3]
                    assert [bytes(content) for _, content in items] == [
                        bytes((batch_idx * 4 + i, batch_idx * 4 + i + 1))
                        for i in range(4)
                    ]
                    if batch_idx == 0:
                        first_executor = adapter._executor
                        assert first_executor is not None
                    else:
                        assert adapter._executor is first_executor
            finally:
                adapter._close()
        assert closed_super == [True]
        assert adapter._executor is None
        assert adapter._executor_workers == 0
        assert not [t for t in threading.enumerate() if t.name.startswith("flare-checkpoint-read")]


def test_remote_weight_session_persistent_executor_shuts_down_on_abort(tmp_path):
    from contextlib import closing
    from ignition.preparation import remote_weights

    class _AbortDone(Exception):
        pass

    with pytest.raises(_AbortDone):
        with connected(tmp_path, 4) as (client, _, start), client.activate():
            manifest = inspect_indexed_checkpoint(client.snapshot)
            with (
                mock.patch.object(remote_weights.DirectWeightSession, "__init__", return_value=None),
                mock.patch.object(remote_weights.DirectWeightSession, "_close", lambda self: None),
            ):
                adapter = remote_weights.RemoteWeightSession(client, manifest, device=0)
                try:
                    requests = ((("weights.safetensors", start + i, 2, 1, 0), i) for i in range(12))
                    with closing(adapter._prefetch(requests)) as received:
                        idx, content = next(received)
                        assert idx == 0 and bytes(content) == bytes((0, 1))
                        assert adapter._executor is not None
                    assert adapter._executor is None
                    assert adapter._executor_workers == 0
                    assert not [t for t in threading.enumerate() if t.name.startswith("flare-checkpoint-read")]
                finally:
                    adapter._close()
                raise _AbortDone()


def test_root_source_records_header_bytes_on_held_files_for_shared_readers(tmp_path):
    with connected(tmp_path, 4) as (client, server, start):
        root = server.source
        assert root.files["weights.safetensors"].header_bytes == start
        assert root.files["config.json"].header_bytes is None
        assert root.files["model.safetensors.index.json"].header_bytes is None

        before = dict(client.stats)
        header_slice = client.read("weights.safetensors", 0, 8)
        config_slice = client.read("config.json", 0, 2)
        payload_slice = client.read("weights.safetensors", start, 8)
        assert len(header_slice) == 8
        assert config_slice == b"{}"
        assert payload_slice == bytes(range(8))
        assert client.stats["metadata_bytes"] - before["metadata_bytes"] == 10
        assert client.stats["payload_bytes"] - before["payload_bytes"] == 8


def _write_safetensors(path, tensors):
    path.parent.mkdir(parents=True, exist_ok=True)
    header = {}
    payload = bytearray()
    for name, raw in tensors.items():
        start = len(payload)
        payload.extend(raw)
        header[name] = {"dtype": "U8", "shape": [len(raw)], "data_offsets": [start, len(payload)]}
    encoded = json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(encoded)) + encoded + bytes(payload))
    return 8 + len(encoded)


def _two_shard_checkpoint(directory, *, nested=False):
    directory.mkdir(parents=True, exist_ok=True)
    shard_a = "weights-00001.safetensors"
    shard_b = "carrier/weights-00002.safetensors" if nested else "weights-00002.safetensors"
    payload_a = bytes((index * 3) % 251 for index in range(64))
    payload_b = bytes((index * 7 + 11) % 251 for index in range(64))
    off_a = _write_safetensors(directory / shard_a, {"a": payload_a})
    off_b = _write_safetensors(directory / shard_b, {"b": payload_b})
    (directory / "config.json").write_text("{}")
    (directory / "model.safetensors.index.json").write_text(json.dumps({
        "metadata": {"total_size": len(payload_a) + len(payload_b)},
        "weight_map": {"a": shard_a, "b": shard_b},
    }))
    return (shard_a, off_a, payload_a), (shard_b, off_b, payload_b)


def _populate_hub_snapshot(hub_cache, repository, revision, source_dir, *, symlinks=True,
                           repo_dir_name=None):
    name = repo_dir_name or f"models--{repository.replace('/', '--')}"
    repo_root = hub_cache / name
    blobs = repo_root / "blobs"
    snap = repo_root / "snapshots" / revision
    blobs.mkdir(parents=True, exist_ok=True)
    snap.mkdir(parents=True, exist_ok=True)
    for src in sorted(source_dir.rglob("*")):
        if not src.is_file():
            continue
        rel = src.relative_to(source_dir)
        dst = snap / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        raw = src.read_bytes()
        if symlinks and rel.suffix == ".safetensors":
            import hashlib

            blob = blobs / hashlib.sha256(raw).hexdigest()
            blob.write_bytes(raw)
            dst.symlink_to(os.path.relpath(blob, dst.parent))
        else:
            dst.write_bytes(raw)
    return snap


def _require_odirect_tmp(tmp_path):
    if not hasattr(os, "O_DIRECT"):
        pytest.skip("O_DIRECT not available on this platform")
    probe = tmp_path / ".odirect-probe"
    probe.write_bytes(b"\0" * 4096)
    try:
        fd = os.open(probe, os.O_RDONLY | os.O_DIRECT | os.O_CLOEXEC)
    except OSError as error:
        pytest.skip(f"tmp_path does not support O_DIRECT ({error})")
    else:
        os.close(fd)
    finally:
        probe.unlink(missing_ok=True)


@contextmanager
def _connected_custom(root_dir, description, tmp_path, *, hub_cache=None, local_checkpoint=None, streams=1):
    root = transport.RootSource(root_dir, description)
    sender, receiver = socket.socketpair()
    sender.settimeout(5)
    receiver.settimeout(5)
    server = transport.SourceServer(root, sender, b"k" * 32, 1, "code")
    server.thread.start()
    client = None
    channels = []
    try:
        client = transport.RemoteSource(
            receiver, b"k" * 32, 1, "code", description,
            directory=tmp_path, hub_cache=hub_cache, local_checkpoint=local_checkpoint,
        )
        server.wait_ready()
        if streams > 1:
            client.control_stats = dict(client.stats)
            client.channels = queue.Queue()
            client.streams = streams
            for _ in range(streams):
                left, right = socket.socketpair()
                left.settimeout(5)
                right.settimeout(5)
                reader = transport.SourceServer(root, left, b"k" * 32, 1, "code")
                reader.thread.start()
                channels.append((reader, right))
                channel, _ = transport.authenticate(right, b"k" * 32, rank=1, identity="code")
                channel.receive("catalog")
                channel.send("ready")
                channel.receive("ready")
                stats = dict(payload_bytes=0, metadata_bytes=0, requests=0)
                client.channel_stats.append((channel, stats))
                client.channels.put((channel, stats))
        yield client, server
        if not client.finished and server.error is None:
            client.finish()
        if server.error is None:
            server.join()
        for reader, _ in channels:
            reader.join()
        if client.finished:
            assert {field: server.stats[field] + sum(reader.stats[field] for reader, _ in channels)
                    for field in client.stats} == client.stats
    finally:
        for reader, connection in channels:
            connection.close()
            try:
                reader.connection.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            reader.thread.join(5)
            reader.connection.close()
        receiver.close()
        try:
            sender.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        server.thread.join(5)
        assert not server.thread.is_alive()
        sender.close()
        if client is not None:
            client.close()
        root.close()


def test_local_checkpoint_require_hub_snapshot_reads_locally_with_zero_wire_payload(tmp_path):
    _require_odirect_tmp(tmp_path)
    rank0_dir = tmp_path / "rank0"
    (shard_a, off_a, payload_a), (shard_b, off_b, payload_b) = _two_shard_checkpoint(rank0_dir, nested=True)
    hub_cache = tmp_path / "peer-hub"
    repo, rev = "org/model-v4", "a" * 40
    _populate_hub_snapshot(hub_cache, repo, rev, rank0_dir, symlinks=True)
    desc = SimpleNamespace(repository=repo, revision=rev)

    with _connected_custom(rank0_dir, desc, tmp_path, hub_cache=hub_cache, local_checkpoint="require") as (client, server):
        assert sorted(client.local_files) == sorted([shard_a, shard_b])
        assert client.local_files_total == 2
        assert (client.snapshot / "config.json").is_file()
        assert not list(client.snapshot.rglob("*.safetensors"))
        assert client.read(shard_a, off_a, 16) == payload_a[:16]
        assert client.read(shard_b, off_b + 8, 8, 2, 16) == payload_b[8:16] + payload_b[24:32]
        assert client.stats["payload_bytes"] == 0
        assert server.stats["payload_bytes"] == 0
        assert client.local_stats["payload_bytes"] == 32
        assert client.local_stats["requests"] == 2
        report = client.report()
        assert report["local_checkpoint"] == "require"
        assert report["local_files_admitted"] == 2
        assert report["local_files_total"] == 2
        assert report["local_payload_bytes"] == 32
        with client.activate():
            manifest = inspect_indexed_checkpoint(client.snapshot)
            scalar = transport.read_small_tensor(manifest, "a", limit=64)
            assert bytes(scalar.tolist()) == payload_a
        assert client.stats["payload_bytes"] == 0
        assert server.stats["payload_bytes"] == 0


def test_local_checkpoint_rejects_directory_non_sha_and_marker_snapshots(tmp_path):
    rank0_dir = tmp_path / "local-dir-ckpt"
    (shard_a, off_a, payload_a), _ = _two_shard_checkpoint(rank0_dir, nested=False)
    hub_cache = tmp_path / "hub"
    hub_cache.mkdir()

    # 1. Directory path checkpoints are refused in require mode and fall back to rank zero in prefer mode.
    dir_desc = SimpleNamespace(repository=str(rank0_dir), revision="local")
    with pytest.raises(RuntimeError, match="not a directory path"):
        with _connected_custom(rank0_dir, dir_desc, tmp_path, hub_cache=hub_cache, local_checkpoint="require"):
            pass
    with _connected_custom(rank0_dir, dir_desc, tmp_path, hub_cache=hub_cache, local_checkpoint="prefer") as (client, server):
        assert client.local_files == {}
        assert client.read(shard_a, off_a, 12) == payload_a[:12]
        assert server.stats["payload_bytes"] == 12

    # 2. Non-40-hex symbolic revision is refused in require mode and falls back in prefer mode.
    sym_desc = SimpleNamespace(repository="org/model-v4", revision="main")
    _populate_hub_snapshot(hub_cache, "org/model-v4", "main", rank0_dir, symlinks=False)
    with pytest.raises(RuntimeError, match="not a pinned 40-hex commit SHA"):
        with _connected_custom(rank0_dir, sym_desc, tmp_path, hub_cache=hub_cache, local_checkpoint="require"):
            pass
    with _connected_custom(rank0_dir, sym_desc, tmp_path, hub_cache=hub_cache, local_checkpoint="prefer") as (client, server):
        assert client.local_files == {}
        assert client.read(shard_a, off_a, 8) == payload_a[:8]
        assert server.stats["payload_bytes"] == 8

    # 3. A Hub snapshot directory carrying MARKER is rejected.
    rev = "b" * 40
    marked_snap = _populate_hub_snapshot(hub_cache, "org/marked", rev, rank0_dir, symlinks=False)
    (marked_snap / transport.MARKER).write_text("{}")
    resolved, reason = transport._resolve_local_snapshots(
        SimpleNamespace(repository="org/marked", revision=rev), hub_cache
    )
    assert resolved == () and "metadata-only remote source" in reason


def test_local_checkpoint_require_rejects_missing_size_header_and_direct_io_failures(tmp_path, monkeypatch):
    rank0_dir = tmp_path / "rank0"
    (shard_a, _, _), (shard_b, _, _) = _two_shard_checkpoint(rank0_dir, nested=False)
    repo, rev = "org/model-v4", "c" * 40
    desc = SimpleNamespace(repository=repo, revision=rev)

    # 1. Missing snapshot directory
    empty_hub = tmp_path / "empty-hub"
    empty_hub.mkdir()
    with pytest.raises(RuntimeError, match="local checkpoint required but unavailable"):
        with _connected_custom(rank0_dir, desc, tmp_path, hub_cache=empty_hub, local_checkpoint="require"):
            pass

    # 2. Missing shard
    hub_missing = tmp_path / "hub-missing"
    snap = _populate_hub_snapshot(hub_missing, repo, rev, rank0_dir, symlinks=False)
    (snap / shard_b).unlink()
    with pytest.raises(RuntimeError, match=shard_b):
        with _connected_custom(rank0_dir, desc, tmp_path, hub_cache=hub_missing, local_checkpoint="require"):
            pass

    # 3. Size mismatch
    hub_size = tmp_path / "hub-size"
    snap = _populate_hub_snapshot(hub_size, repo, rev, rank0_dir, symlinks=False)
    (snap / shard_a).write_bytes((snap / shard_a).read_bytes() + b"x")
    with pytest.raises(RuntimeError, match="size mismatch"):
        with _connected_custom(rank0_dir, desc, tmp_path, hub_cache=hub_size, local_checkpoint="require"):
            pass

    # 4. Same size, header sha256 mismatch
    hub_hdr = tmp_path / "hub-hdr"
    snap = _populate_hub_snapshot(hub_hdr, repo, rev, rank0_dir, symlinks=False)
    raw = bytearray((snap / shard_a).read_bytes())
    raw[10] ^= 0x01
    (snap / shard_a).write_bytes(bytes(raw))
    with pytest.raises(RuntimeError, match="header sha256 mismatch"):
        with _connected_custom(rank0_dir, desc, tmp_path, hub_cache=hub_hdr, local_checkpoint="require"):
            pass

    # 5. O_DIRECT open rejected
    hub_direct = tmp_path / "hub-direct"
    _populate_hub_snapshot(hub_direct, repo, rev, rank0_dir, symlinks=False)
    monkeypatch.setattr(transport, "_probe_direct_open",
                        lambda *a, **kw: (_ for _ in ()).throw(OSError(22, "Invalid argument")))
    with pytest.raises(RuntimeError, match="direct I/O open failed"):
        with _connected_custom(rank0_dir, desc, tmp_path, hub_cache=hub_direct, local_checkpoint="require"):
            pass

    # 6. Invalid mode rejected before touching the network
    with pytest.raises(ValueError, match="local_checkpoint must be"):
        transport._validate_local_checkpoint_mode("always")


def test_local_checkpoint_handles_fifo_cyclic_symlink_and_permission_errors(tmp_path, monkeypatch):
    _require_odirect_tmp(tmp_path)
    rank0_dir = tmp_path / "rank0"
    (shard_a, off_a, payload_a), (shard_b, off_b, payload_b) = _two_shard_checkpoint(rank0_dir, nested=False)
    repo, rev = "org/model-v4", "d" * 40
    desc = SimpleNamespace(repository=repo, revision=rev)

    # 1. FIFO in place of shard_b must never block: require fails cleanly, prefer falls back to rank zero.
    hub_fifo = tmp_path / "hub-fifo"
    snap = _populate_hub_snapshot(hub_fifo, repo, rev, rank0_dir, symlinks=False)
    (snap / shard_b).unlink()
    os.mkfifo(snap / shard_b)
    with pytest.raises(RuntimeError, match="regular file"):
        with _connected_custom(rank0_dir, desc, tmp_path, hub_cache=hub_fifo, local_checkpoint="require"):
            pass
    with _connected_custom(rank0_dir, desc, tmp_path, hub_cache=hub_fifo, local_checkpoint="prefer") as (client, server):
        assert list(client.local_files) == [shard_a]
        assert shard_b not in client.local_files
        assert client.read(shard_a, off_a, 8) == payload_a[:8]
        assert client.read(shard_b, off_b, 8) == payload_b[:8]
        assert client.local_stats["payload_bytes"] == 8
        assert server.stats["payload_bytes"] == 8

    # 2. Cyclic symlink on shard_b must not raise uncaught RuntimeError/OSError in prefer mode.
    hub_loop = tmp_path / "hub-loop"
    snap = _populate_hub_snapshot(hub_loop, repo, rev, rank0_dir, symlinks=False)
    (snap / shard_b).unlink()
    loop_other = snap / "loop_other.safetensors"
    (snap / shard_b).symlink_to(loop_other.name)
    loop_other.symlink_to(shard_b)
    with pytest.raises(RuntimeError, match=shard_b):
        with _connected_custom(rank0_dir, desc, tmp_path, hub_cache=hub_loop, local_checkpoint="require"):
            pass
    with _connected_custom(rank0_dir, desc, tmp_path, hub_cache=hub_loop, local_checkpoint="prefer") as (client, server):
        assert list(client.local_files) == [shard_a]
        assert shard_b not in client.local_files
        assert client.read(shard_b, off_b, 8) == payload_b[:8]
        assert server.stats["payload_bytes"] == 8

    # 3. Unreadable hub_cache during case-folded directory enumeration falls back cleanly in prefer mode.
    hub_perm = tmp_path / "hub-perm"
    hub_perm.mkdir()
    real_iterdir = type(hub_perm).iterdir

    def deny_iterdir(self):
        if self == hub_perm:
            raise PermissionError(13, "Permission denied", str(self))
        return real_iterdir(self)

    monkeypatch.setattr(type(hub_perm), "iterdir", deny_iterdir)
    with pytest.raises(RuntimeError, match="cannot access local checkpoint snapshot"):
        with _connected_custom(rank0_dir, desc, tmp_path, hub_cache=hub_perm, local_checkpoint="require"):
            pass
    with _connected_custom(rank0_dir, desc, tmp_path, hub_cache=hub_perm, local_checkpoint="prefer") as (client, server):
        assert client.local_files == {}
        assert client.read(shard_a, off_a, 8) == payload_a[:8]
        assert server.stats["payload_bytes"] == 8


def test_local_checkpoint_prefer_falls_back_per_shard_and_preserves_accounting(tmp_path):
    _require_odirect_tmp(tmp_path)
    rank0_dir = tmp_path / "rank0"
    (shard_a, off_a, payload_a), (shard_b, off_b, payload_b) = _two_shard_checkpoint(rank0_dir, nested=False)
    repo, rev = "org/model-v4", "e" * 40
    desc = SimpleNamespace(repository=repo, revision=rev)

    # Case-folded hub repo dir with shard_a intact and shard_b header-mismatched.
    hub_cache = tmp_path / "hub-prefer"
    snap = _populate_hub_snapshot(hub_cache, repo, rev, rank0_dir, symlinks=False,
                                  repo_dir_name="models--ORG--Model-V4")
    raw_b = bytearray((snap / shard_b).read_bytes())
    raw_b[10] ^= 0x01
    (snap / shard_b).write_bytes(bytes(raw_b))

    with _connected_custom(rank0_dir, desc, tmp_path, hub_cache=hub_cache, local_checkpoint="prefer",
                           streams=2) as (client, server):
        assert list(client.local_files) == [shard_a]
        assert shard_b not in client.local_files
        assert client.read(shard_a, off_a, 16) == payload_a[:16]
        assert client.read(shard_b, off_b, 20) == payload_b[:20]
        assert client.local_stats["payload_bytes"] == 16
        assert client.stats["payload_bytes"] == 20
        assert client.report()["local_files_admitted"] == 1
        assert client.report()["local_files_total"] == 2

    # Missing local snapshot in prefer mode falls back completely to rank zero.
    empty_hub = tmp_path / "hub-empty"
    empty_hub.mkdir()
    with _connected_custom(rank0_dir, desc, tmp_path, hub_cache=empty_hub, local_checkpoint="prefer") as (client, server):
        assert client.local_files == {}
        assert client.read(shard_a, off_a, 8) == payload_a[:8]
        assert client.stats["payload_bytes"] == 8
        assert server.stats["payload_bytes"] == 8


def test_local_checkpoint_hybrid_weight_session_batches_local_and_checks_identity(tmp_path):
    _require_odirect_tmp(tmp_path)
    from ignition.preparation.remote_weights import RemoteWeightSession

    rank0_dir = tmp_path / "rank0"
    (shard_a, off_a, payload_a), (shard_b, off_b, payload_b) = _two_shard_checkpoint(rank0_dir, nested=False)
    repo, rev = "org/model-v4", "f" * 40
    desc = SimpleNamespace(repository=repo, revision=rev)
    hub_cache = tmp_path / "hub-hybrid"
    snap = _populate_hub_snapshot(hub_cache, repo, rev, rank0_dir, symlinks=False)
    (snap / shard_b).unlink()

    with _connected_custom(rank0_dir, desc, tmp_path, hub_cache=hub_cache, local_checkpoint="prefer") as (client, server):
        with client.activate():
            manifest = inspect_indexed_checkpoint(client.snapshot)
        adapter = RemoteWeightSession.__new__(RemoteWeightSession)
        adapter.source, adapter.checkpoint = client, manifest
        adapter.names = (shard_a, shard_b)
        buf_path = tmp_path / "bounded-buffer"
        adapter.buffer_write = os.open(buf_path, os.O_RDWR | os.O_CREAT, 0o600)
        adapter.buffer_read = os.open(buf_path, os.O_RDONLY)
        admitted_a = client.local_files[shard_a]
        local_fd_a = os.open(admitted_a.path, os.O_RDONLY | os.O_DIRECT | os.O_CLOEXEC)
        adapter.local_fds = {0: transport.HeldFile(admitted_a.path, local_fd_a, admitted_a.identity, shard_a)}
        observed = []

        def fake_execute(self, records):
            vals = list(records)
            if vals[4] == 2:
                observed.append(("scalar", vals, None))
            elif vals[0] == local_fd_a:
                observed.append(("local_batch", vals, len(vals) // 8))
            else:
                observed.append(("remote", vals, os.pread(vals[0], vals[2] * vals[5], 0)))

        try:
            with mock.patch("b12x.loader._checkpoint.DirectWeightSession._execute", fake_execute):
                adapter._execute(array("Q", (
                    0, off_a, 8, 1000, 0, 2, 8, 8,
                    1, off_b + 4, 12, 2000, 0, 1, 0, 0,
                    0, off_a + 16, 4, 3000, 0, 2, 8, 8,
                    0, 9000, 4, 4000, 2, 1, 0, 0,
                )))
            assert observed[0][0] == "local_batch"
            assert observed[0][2] == 2
            assert observed[0][1][:8] == [local_fd_a, off_a, 8, 1000, 0, 2, 8, 8]
            assert observed[0][1][8:16] == [local_fd_a, off_a + 16, 4, 3000, 0, 2, 8, 8]
            assert observed[1][0] == "remote" and observed[1][2] == payload_b[4:16]
            assert observed[2][0] == "scalar" and observed[2][1] == [0, 9000, 4, 4000, 2, 1, 0, 0]
            assert client.local_stats["payload_bytes"] == 24
            assert client.local_stats["requests"] == 2
            assert client.stats["payload_bytes"] == 12
            assert server.stats["payload_bytes"] == 12

            # Overlapping destinations across local + remote records fail closed before any execution.
            observed.clear()
            with pytest.raises(ValueError, match="overlapping"), \
                    mock.patch("b12x.loader._checkpoint.DirectWeightSession._execute", fake_execute):
                adapter._execute(array("Q", (
                    0, off_a, 8, 1000, 0, 1, 0, 0,
                    1, off_b, 8, 1004, 0, 1, 0, 0,
                )))
            assert observed == []

            # Mutating the local file mid-batch fails post-batch validation.
            def mutate_mid_batch(self, records):
                raw = admitted_a.path.read_bytes()
                admitted_a.path.write_bytes(raw[:-1] + bytes([raw[-1] ^ 0xFF]))

            with pytest.raises(RuntimeError, match="changed after admission"), \
                    mock.patch("b12x.loader._checkpoint.DirectWeightSession._execute", mutate_mid_batch):
                adapter._execute(array("Q", (0, off_a, 8, 1000, 0, 1, 0, 0)))

            # Subsequent pre-batch _execute, _read_local, and client.finish() all fail closed.
            with pytest.raises(RuntimeError, match="changed after admission"), \
                    mock.patch("b12x.loader._checkpoint.DirectWeightSession._execute", fake_execute):
                adapter._execute(array("Q", (0, off_a, 8, 1000, 0, 1, 0, 0)))
            with pytest.raises(RuntimeError, match="changed after admission"):
                client.read(shard_a, off_a, 8)
            with pytest.raises(RuntimeError, match="changed after admission"):
                client.finish()
            client.finished = True
            with pytest.raises(RuntimeError, match="already drained"):
                adapter._execute(array("Q", (0, off_a, 8, 1000, 0, 1, 0, 0)))
            server.error = RuntimeError("expected mutation abort")
        finally:
            adapter._close_local_fds()
            os.close(adapter.buffer_read)
            os.close(adapter.buffer_write)


def test_local_checkpoint_weight_session_init_threads_and_error_cleanup(tmp_path, monkeypatch):
    _require_odirect_tmp(tmp_path)
    from ignition.preparation.remote_weights import RemoteWeightSession

    rank0_dir = tmp_path / "rank0"
    (shard_a, _, _), (shard_b, _, _) = _two_shard_checkpoint(rank0_dir, nested=False)
    repo, rev = "org/model-v4", "0123456789abcdef0123456789abcdef01234567"
    desc = SimpleNamespace(repository=repo, revision=rev)
    hub_cache = tmp_path / "hub-init"
    _populate_hub_snapshot(hub_cache, repo, rev, rank0_dir, symlinks=False)

    if not hasattr(os, "memfd_create"):
        buf_counter = iter(range(100))

        def fake_memfd_create(_name, _flags=0):
            return os.open(tmp_path / f"memfd-{next(buf_counter)}", os.O_RDWR | os.O_CREAT | os.O_CLOEXEC, 0o600)

        monkeypatch.setattr(os, "memfd_create", fake_memfd_create, raising=False)
        monkeypatch.setattr(os, "MFD_CLOEXEC", 1, raising=False)

    init_threads = []

    def fake_super_init(self, *, device, io_threads, read_mode):
        init_threads.append((device, io_threads, read_mode))

    def fake_super_close(self):
        pass

    # All-local session opens no network staging memfd/direct descriptor pair.
    with _connected_custom(rank0_dir, desc, tmp_path, hub_cache=hub_cache, local_checkpoint="require") as (client, _):
        with client.activate():
            manifest = inspect_indexed_checkpoint(client.snapshot)
        with mock.patch("b12x.loader._checkpoint.DirectWeightSession.__init__", fake_super_init), \
                mock.patch("b12x.loader._checkpoint.DirectWeightSession._close", fake_super_close):
            session = RemoteWeightSession(client, manifest, device=0)
            assert init_threads[-1] == (0, 8, "bounce")
            assert sorted(session.local_fds) == [0, 1]
            assert session.buffer_write is None
            assert session.buffer_read is None
            fds = [held.descriptor for held in session.local_fds.values()]
            session._close()
            for fd in fds:
                with pytest.raises(OSError):
                    os.fstat(fd)

        # Mutate shard_b so RemoteWeightSession.__init__ fails after opening shard_a,
        # verifying zero leaked file descriptors.
        path_b = client.local_files[shard_b].path
        raw_b = path_b.read_bytes()
        path_b.write_bytes(raw_b[:-1] + bytes([raw_b[-1] ^ 0xFF]))
        opened_before = len(os.listdir("/proc/self/fd"))
        with mock.patch("b12x.loader._checkpoint.DirectWeightSession.__init__", fake_super_init), \
                mock.patch("b12x.loader._checkpoint.DirectWeightSession._close", fake_super_close):
            with pytest.raises(RuntimeError, match="changed after admission"):
                RemoteWeightSession(client, manifest, device=0)
        assert len(os.listdir("/proc/self/fd")) == opened_before
        client.local_files.pop(shard_b)

        # Mixed local + remote session allocates staging descriptors and closes both on _close().
        with mock.patch("b12x.loader._checkpoint.DirectWeightSession.__init__", fake_super_init), \
                mock.patch("b12x.loader._checkpoint.DirectWeightSession._close", fake_super_close):
            mixed = RemoteWeightSession(client, manifest, device=0)
            assert init_threads[-1] == (0, 8, "bounce")
            assert sorted(mixed.local_fds) == [0]
            assert mixed.buffer_write is not None and mixed.buffer_read is not None
            mixed_fds = [held.descriptor for held in mixed.local_fds.values()] + [mixed.buffer_read, mixed.buffer_write]
            mixed._close()
            for fd in mixed_fds:
                with pytest.raises(OSError):
                    os.fstat(fd)
            with pytest.raises(RuntimeError, match="already closed"):
                mixed._execute(array("Q", (1, 0, 8, 1000, 0, 1, 0, 0)))
            assert mixed.buffer_write is None and mixed.buffer_read is None

    # Purely remote session (no local files) keeps io_threads=1 and allocates staging descriptors.
    with _connected_custom(rank0_dir, desc, tmp_path) as (remote_client, _):
        with remote_client.activate():
            manifest = inspect_indexed_checkpoint(remote_client.snapshot)
        with mock.patch("b12x.loader._checkpoint.DirectWeightSession.__init__", fake_super_init), \
                mock.patch("b12x.loader._checkpoint.DirectWeightSession._close", fake_super_close):
            session = RemoteWeightSession(remote_client, manifest, device=0)
            assert init_threads[-1] == (0, 1, "bounce")
            assert session.local_fds == {}
            assert session.buffer_write is not None and session.buffer_read is not None
            buf_r, buf_w = session.buffer_read, session.buffer_write
            session._close()
            for fd in (buf_r, buf_w):
                with pytest.raises(OSError):
                    os.fstat(fd)


def test_local_checkpoint_batch_validation_rejects_before_any_submission_or_accounting(tmp_path):
    _require_odirect_tmp(tmp_path)
    from ignition.preparation.remote_weights import RemoteWeightSession

    rank0_dir = tmp_path / "rank0"
    (shard_a, off_a, _), (shard_b, off_b, _) = _two_shard_checkpoint(rank0_dir, nested=False)
    repo, rev = "org/model-v4", "1122334455667788990011223344556677889900"
    desc = SimpleNamespace(repository=repo, revision=rev)
    hub_cache = tmp_path / "hub-validate"
    snap = _populate_hub_snapshot(hub_cache, repo, rev, rank0_dir, symlinks=False)
    (snap / shard_b).unlink()

    with _connected_custom(rank0_dir, desc, tmp_path, hub_cache=hub_cache, local_checkpoint="prefer",
                           streams=2) as (client, server):
        assert list(client.local_files) == [shard_a]
        adapter = object.__new__(RemoteWeightSession)
        adapter.source = client
        adapter.names = (shard_a, shard_b)
        buf_path = tmp_path / "buf"
        adapter.buffer_write = os.open(buf_path, os.O_RDWR | os.O_CREAT, 0o600)
        adapter.buffer_read = os.open(buf_path, os.O_RDONLY)
        admitted_a = client.local_files[shard_a]
        local_fd = os.open(admitted_a.path, os.O_RDONLY | os.O_DIRECT | os.O_CLOEXEC)
        adapter.local_fds = {0: transport.HeldFile(admitted_a.path, local_fd, admitted_a.identity, shard_a)}
        submitted = []

        def fake_execute(self, records):
            submitted.append(list(records))

        try:
            with mock.patch("b12x.loader._checkpoint.DirectWeightSession._execute", fake_execute):
                # 1. Invalid remote record (odd-width BF16 expansion) first + valid local record second.
                with pytest.raises(ValueError, match="expansion"):
                    adapter._execute(array("Q", (
                        1, off_b, 3, 1000, 1, 1, 0, 0,
                        0, off_a, 8, 2000, 0, 1, 0, 0,
                    )))
                assert submitted == []
                assert client.local_stats == {"payload_bytes": 0, "requests": 0}
                assert client.stats["payload_bytes"] == 0
                assert server.stats["payload_bytes"] == 0

                # 2. Valid local record first + invalid remote record second.
                with pytest.raises(ValueError, match="expansion"):
                    adapter._execute(array("Q", (
                        0, off_a, 8, 2000, 0, 1, 0, 0,
                        1, off_b, 3, 1000, 1, 1, 0, 0,
                    )))
                assert submitted == []
                assert client.local_stats == {"payload_bytes": 0, "requests": 0}
                assert client.stats["payload_bytes"] == 0

                # 3. Local record itself with odd-width BF16 expansion.
                with pytest.raises(ValueError, match="expansion"):
                    adapter._execute(array("Q", (0, off_a, 3, 2000, 1, 1, 0, 0)))
                assert submitted == []
                assert client.local_stats == {"payload_bytes": 0, "requests": 0}

                # 4. Local record with signed-bounds overflow in destination.
                with pytest.raises(ValueError, match="overflows signed bounds"):
                    adapter._execute(array("Q", (0, off_a, 8, (1 << 63) - 4, 0, 1, 0, 0)))
                assert submitted == []
                assert client.local_stats == {"payload_bytes": 0, "requests": 0}
        finally:
            adapter._close_local_fds()
            adapter._close_staging_buffers()


def test_local_checkpoint_two_directory_partial_cache_fallback(tmp_path):
    _require_odirect_tmp(tmp_path)
    from ignition.registry import snapshot_directory

    rank0_dir = tmp_path / "rank0"
    (shard_a, off_a, payload_a), (shard_b, off_b, payload_b) = _two_shard_checkpoint(rank0_dir, nested=False)
    repo, rev = "Org/Model-V4", "2233445566778899001122334455667788990011"
    desc = Checkpoint(
        alias="test-model-v4",
        repository=repo,
        revision=rev,
        architecture="TestModel",
        stored_bytes=1,
        device_bytes=1,
    )

    # Empty exact-spelling snapshot dir + complete differently capitalized Hub cache dir.
    hub_cache = tmp_path / "hub-two-dir"
    empty_exact = hub_cache / "models--Org--Model-V4" / "snapshots" / rev
    empty_exact.mkdir(parents=True)
    complete_alt = _populate_hub_snapshot(
        hub_cache, repo, rev, rank0_dir, symlinks=False, repo_dir_name="models--org--model-v4"
    )
    assert snapshot_directory(hub_cache, desc) == complete_alt

    with _connected_custom(rank0_dir, desc, tmp_path, hub_cache=hub_cache, local_checkpoint="require") as (client, server):
        assert sorted(client.local_files) == [shard_a, shard_b]
        assert client.read(shard_a, off_a, 8) == payload_a[:8]
        assert client.read(shard_b, off_b, 8) == payload_b[:8]
        assert client.local_stats["payload_bytes"] == 16
        assert server.stats["payload_bytes"] == 0

    with _connected_custom(rank0_dir, desc, tmp_path, hub_cache=hub_cache, local_checkpoint="prefer") as (client, server):
        assert sorted(client.local_files) == [shard_a, shard_b]
        assert client.read(shard_a, off_a, 8) == payload_a[:8]
        assert server.stats["payload_bytes"] == 0

    # Partial exact-spelling dir (shard_a only) still admits shard_b from the complete alternate.
    (empty_exact / shard_a).write_bytes((rank0_dir / shard_a).read_bytes())
    with _connected_custom(rank0_dir, desc, tmp_path, hub_cache=hub_cache, local_checkpoint="require") as (client, _):
        assert sorted(client.local_files) == [shard_a, shard_b]
        assert client.local_files[shard_a].path == (empty_exact / shard_a).resolve()
        assert client.local_files[shard_b].path == (complete_alt / shard_b).resolve()

    # Alternate carrying MARKER must still be ignored even when exact-spelling dir is empty.
    hub_marked = tmp_path / "hub-marked-alt"
    (hub_marked / "models--Org--Model-V4" / "snapshots" / rev).mkdir(parents=True)
    marked_alt = _populate_hub_snapshot(
        hub_marked, repo, rev, rank0_dir, symlinks=False, repo_dir_name="models--org--model-v4"
    )
    (marked_alt / transport.MARKER).write_text("{}")
    with pytest.raises(RuntimeError, match="did not match rank zero"):
        with _connected_custom(rank0_dir, desc, tmp_path, hub_cache=hub_marked, local_checkpoint="require"):
            pass

    # Empty exact-spelling dir plus header-mismatched alternate surfaces the header mismatch in require mode.
    hub_mismatch = tmp_path / "hub-empty-exact-mismatch-alt"
    (hub_mismatch / "models--Org--Model-V4" / "snapshots" / rev).mkdir(parents=True)
    bad_alt = _populate_hub_snapshot(
        hub_mismatch, repo, rev, rank0_dir, symlinks=False, repo_dir_name="models--org--model-v4"
    )
    raw = bytearray((bad_alt / shard_b).read_bytes())
    raw[10] ^= 0x01
    (bad_alt / shard_b).write_bytes(bytes(raw))
    with pytest.raises(RuntimeError, match="header sha256 mismatch"):
        with _connected_custom(rank0_dir, desc, tmp_path, hub_cache=hub_mismatch, local_checkpoint="require"):
            pass


def test_local_checkpoint_shared_commit_predicate_mixed_case(tmp_path):
    _require_odirect_tmp(tmp_path)
    from ignition.registry import is_commit_sha, snapshot_directory

    rank0_dir = tmp_path / "rank0"
    (shard_a, off_a, payload_a), (shard_b, _, _) = _two_shard_checkpoint(rank0_dir, nested=False)
    repo = "Org/Model-Mixed"
    mixed_rev = "AbCdEf0123456789aBcDeF0123456789AbCdEf01"
    lower_rev = mixed_rev.lower()
    desc = Checkpoint(
        alias="test-model-mixed",
        repository=repo,
        revision=mixed_rev,
        architecture="TestModel",
        stored_bytes=1,
        device_bytes=1,
    )

    assert is_commit_sha(mixed_rev)
    assert is_commit_sha(lower_rev)
    for bad in ("main", "refs/heads/main", "a" * 39, "a" * 41, "g" * 40, "", None):
        assert not is_commit_sha(bad)

    # Canonical lowercase snapshot directory on disk resolved consistently by registry and peer.
    hub_lower = tmp_path / "hub-lower"
    snap_lower = _populate_hub_snapshot(hub_lower, repo, lower_rev, rank0_dir, symlinks=False)
    assert snapshot_directory(hub_lower, desc) == snap_lower
    with _connected_custom(rank0_dir, desc, tmp_path, hub_cache=hub_lower, local_checkpoint="require") as (client, server):
        assert sorted(client.local_files) == [shard_a, shard_b]
        assert client.read(shard_a, off_a, 8) == payload_a[:8]
        assert server.stats["payload_bytes"] == 0

    # Exact mixed-case snapshot directory on disk also works consistently.
    hub_exact = tmp_path / "hub-exact"
    snap_exact = _populate_hub_snapshot(hub_exact, repo, mixed_rev, rank0_dir, symlinks=False)
    assert snapshot_directory(hub_exact, desc) == snap_exact
    with _connected_custom(rank0_dir, desc, tmp_path, hub_cache=hub_exact, local_checkpoint="require") as (client, _):
        assert sorted(client.local_files) == [shard_a, shard_b]

    # Symbolic refs remain rejected by both registry predicate and peer local admission.
    hub_sym = tmp_path / "hub-sym"
    _populate_hub_snapshot(hub_sym, repo, "main", rank0_dir, symlinks=False)
    sym_desc = SimpleNamespace(repository=repo, revision="main", overlay=None)
    with pytest.raises(RuntimeError, match="pinned 40-hex commit SHA"):
        with _connected_custom(rank0_dir, sym_desc, tmp_path, hub_cache=hub_sym, local_checkpoint="require"):
            pass


def test_snapshot_candidates_are_named_for_the_requested_digest(tmp_path):
    from ignition.registry import revision_snapshots

    revision = "ab" * 20
    variant = "Ab" * 20
    for name in (variant, revision, "old-backup", "c" * 40):
        (tmp_path / name).mkdir()
    assert revision_snapshots(tmp_path, revision) == [tmp_path / revision, tmp_path / variant]


def test_probe_direct_open_fails_closed_when_o_direct_unavailable(tmp_path, monkeypatch):
    rank0_dir = tmp_path / "rank0"
    (shard_a, off_a, payload_a), (shard_b, off_b, payload_b) = _two_shard_checkpoint(rank0_dir, nested=False)
    repo, rev = "org/model-v4", "e" * 40
    desc = SimpleNamespace(repository=repo, revision=rev)
    hub = tmp_path / "hub-no-odirect"
    _populate_hub_snapshot(hub, repo, rev, rank0_dir, symlinks=False)

    monkeypatch.delattr(os, "O_DIRECT", raising=False)
    with pytest.raises(RuntimeError, match="O_DIRECT is not supported"):
        with _connected_custom(rank0_dir, desc, tmp_path, hub_cache=hub, local_checkpoint="require"):
            pass
    with _connected_custom(rank0_dir, desc, tmp_path, hub_cache=hub, local_checkpoint="prefer") as (client, server):
        assert client.local_files == {}
        assert client.read(shard_a, off_a, 8) == payload_a[:8]
        assert client.read(shard_b, off_b, 8) == payload_b[:8]
        assert client.local_stats["payload_bytes"] == 0
        assert server.stats["payload_bytes"] == 16


def test_remote_weight_session_close_is_idempotent_and_closes_write_fd_on_read_error():
    import errno
    from ignition.preparation import remote_weights

    session = remote_weights.RemoteWeightSession.__new__(remote_weights.RemoteWeightSession)
    session.buffer_read = 101
    session.buffer_write = 102
    session.local_fds = {}
    session._executor = None
    session._executor_workers = 0
    session._reuse_executor = False
    session._closed = False
    closed_fds = []
    super_closed = []

    def fake_close(fd):
        closed_fds.append(fd)
        if fd == 101:
            raise OSError(errno.EBADF, "bad read fd")

    with (
        mock.patch.object(remote_weights.DirectWeightSession, "_close", lambda self: super_closed.append(True)),
        mock.patch.object(remote_weights.os, "close", side_effect=fake_close),
    ):
        with pytest.raises(OSError, match="bad read fd"):
            session._close()
        assert closed_fds == [101, 102]
        assert session.buffer_read is None
        assert session.buffer_write is None

        # Second _close() does not double-close either descriptor.
        session._close()
        assert closed_fds == [101, 102]
        assert super_closed == [True, True]


def test_remote_weight_session_init_clears_memfd_and_closes_super_when_open_fails(tmp_path):
    import errno
    from ignition.preparation import remote_weights

    closed_fds = []
    super_closed = []

    def failing_close(fd):
        closed_fds.append(fd)
        raise OSError(errno.EBADF, "close failed")

    with connected(tmp_path) as (client, _, _), client.activate():
        manifest = inspect_indexed_checkpoint(client.snapshot)
        with (
            mock.patch.object(remote_weights.DirectWeightSession, "__init__", return_value=None),
            mock.patch.object(remote_weights.DirectWeightSession, "_close", lambda self: super_closed.append(True)),
            mock.patch.object(remote_weights, "_create_memfd", return_value=205),
            mock.patch.object(remote_weights.os, "open", side_effect=OSError(errno.EINVAL, "O_DIRECT rejected")),
            mock.patch.object(remote_weights.os, "close", side_effect=failing_close),
        ):
            with pytest.raises(OSError, match="O_DIRECT rejected"):
                remote_weights.RemoteWeightSession(client, manifest, device=0)
    assert closed_fds == [205]
    assert super_closed == [True]
