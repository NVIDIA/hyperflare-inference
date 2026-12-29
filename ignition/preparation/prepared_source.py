# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Stream verified `PreparedWeightCatalog` allocation spans and assets to peer ranks over fabric TCP."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from concurrent.futures import Future, as_completed
import hashlib
import json
import queue
import socket
import threading
import time
from typing import Any

from .checkpoint_fabric import FabricTransport
from .checkpoint_source import BLOCK_BYTES, Channel, _json, authenticate
from .prepared_weights import (
    _CUDA_STAGING_CHUNK_BYTES,
    PreparedCoreSource,
    PreparedWeightImporter,
)

_TRANSPORT_TEARDOWN_TIMEOUT = 5.0


def _peer_catalog(importer: PreparedWeightImporter, rank: int) -> dict[str, Any]:
    return {
        "kind": "prepared-core",
        "core_id": importer.core_id,
        "deployment_id": importer.deployment_id,
        "tensor_parallel": importer.tensor_parallel,
        "rank": int(rank),
    }


def _peer_metadata_subset(metadata: Mapping[str, Any], rank: int) -> dict[str, Any]:
    """Send a peer only its own rank catalog plus deployment-level metadata."""
    filtered = dict(metadata)
    filtered["ranks"] = [
        entry for entry in metadata.get("ranks", ()) if int(entry["rank"]) == int(rank)
    ]
    return filtered


def _peer_engram_manifest_subset(manifest: Mapping[str, Any] | None) -> dict[str, Any] | None:
    """Strip rank-zero host-local file spans from an Engram manifest before sending to peers."""
    if manifest is None:
        return None
    subset = dict(manifest)
    if "tables" in manifest:
        peer_tables = []
        for table in manifest.get("tables", ()):
            entry = {k: v for k, v in table.items() if k not in ("weights", "scales")}
            if "shards" in table:
                entry["shards"] = [
                    {k: v for k, v in shard.items() if k not in ("weights", "scales")}
                    for shard in table.get("shards", ())
                ]
            peer_tables.append(entry)
        subset["tables"] = peer_tables
    return subset


class PreparedSourceServer:
    """Serve verified prepared-weight allocation spans and assets to one peer rank channel."""

    def __init__(self, importer: PreparedWeightImporter, connection, key, rank: int, identity: str,
                 *, transport=None):
        self.importer = importer
        self.connection = connection
        self.key = key
        self.rank = int(rank)
        self.identity = identity
        self.transport = transport
        self.catalog = _peer_catalog(importer, self.rank)
        self.ready = threading.Event()
        self.error = None
        self.channel = None
        self.stats = dict(payload_bytes=0, metadata_bytes=0, requests=0)
        self.thread = threading.Thread(
            target=self.run, name=f"flare-prepared-rank{self.rank}", daemon=True,
        )

    def _read_span(self, allocation: int, offset: int, nbytes: int) -> bytes:
        if (
            type(allocation) is not int
            or type(offset) is not int
            or type(nbytes) is not int
            or allocation < 0
            or offset < 0
            or not 0 <= nbytes <= BLOCK_BYTES
        ):
            raise ValueError("prepared weight span request exceeds bounded capacity")
        if nbytes == 0:
            return b""
        return bytes(
            self.importer._native.read_allocation_span(self.rank, allocation, offset, nbytes)
        )

    def _read_asset(self, name: str, offset: int, nbytes: int) -> bytes:
        if (
            not isinstance(name, str)
            or type(offset) is not int
            or type(nbytes) is not int
            or offset < 0
            or not 0 <= nbytes <= BLOCK_BYTES
        ):
            raise ValueError("prepared asset request exceeds bounded capacity")
        raw = self.importer.read_asset(name)
        if offset + nbytes > len(raw):
            raise ValueError(f"prepared asset slice exceeds length of {name!r}")
        return raw[offset : offset + nbytes]

    def run(self):
        channel = None
        try:
            channel, _ = authenticate(
                self.connection, self.key, rank=self.rank, identity=self.identity,
                catalog=self.catalog,
            )
            self.channel = channel
            channel.send("catalog", _json(self.catalog), transport=self.transport)
            while True:
                message, payload = channel.receive()
                if payload:
                    raise ValueError("prepared source requests cannot carry payload bytes")
                kind = message["kind"]
                if kind == "ready":
                    channel.send("ready")
                    self.connection.settimeout(None)
                    self.ready.set()
                elif kind == "finished":
                    if not self.ready.is_set() or message["stats"] != self.stats:
                        raise ValueError("prepared source completion byte accounting differs")
                    channel.send("finished", stats=self.stats)
                    return
                elif kind == "read_span":
                    fields = message["read"]
                    data = self._read_span(
                        fields["allocation"], fields["offset"], fields["nbytes"],
                    )
                    self.stats["payload_bytes"] += len(data)
                    self.stats["requests"] += 1
                    channel.send("data", data)
                elif kind == "read_asset":
                    fields = message["read"]
                    data = self._read_asset(
                        fields["name"], fields["offset"], fields["nbytes"],
                    )
                    self.stats["metadata_bytes"] += len(data)
                    self.stats["requests"] += 1
                    channel.send("data", data)
                else:
                    raise ValueError(f"unknown prepared source operation {kind!r}")
        except BaseException as error:
            self.error = error
            try:
                print(f"flare: prepared source for rank {self.rank} failed: {error}", flush=True)
            except (OSError, ValueError):
                pass
            if channel is not None:
                try:
                    channel.send("error", error=str(error)[:4096])
                except (OSError, ValueError):
                    pass
            try:
                self.connection.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
        finally:
            self.ready.set()

    def wait_ready(self):
        self.ready.wait()
        if self.error is not None:
            raise RuntimeError(f"rank {self.rank} prepared source admission failed") from self.error

    def join(self):
        self.thread.join()
        if self.error is not None:
            raise RuntimeError(f"rank {self.rank} prepared source reader failed") from self.error


def _normalize_prep_scope(scope: Any) -> str:
    if isinstance(scope, int) and not isinstance(scope, bool):
        return {
            1: "deployment",
            2: "combine",
            3: "target_weight",
            4: "draft_weight",
        }.get(scope, "unspecified")
    text = str(scope or "").strip().lower()
    if text.startswith("preparation_parameter_scope_"):
        text = text.removeprefix("preparation_parameter_scope_")
    return text or "unspecified"


def _normalize_prep_value(value: Any) -> Any:
    if isinstance(value, Mapping):
        if "bool_value" in value:
            return ("bool", bool(value["bool_value"]))
        if "int_value" in value:
            return ("int", int(value["int_value"]))
        if "uint_value" in value:
            return ("int", int(value["uint_value"]))
        if "float_value" in value:
            return ("float", float(value["float_value"]))
        if "string_value" in value:
            return ("str", str(value["string_value"]))
        if "list_value" in value:
            lv = value["list_value"]
            items = lv.get("values", ()) if isinstance(lv, Mapping) else ()
            return ("list", tuple(_normalize_prep_value(item) for item in items))
        return ("null", None)
    if value is None:
        return ("null", None)
    if isinstance(value, bool):
        return ("bool", value)
    if isinstance(value, int):
        return ("int", value)
    if isinstance(value, float):
        return ("float", value)
    if isinstance(value, str):
        return ("str", value)
    if isinstance(value, (list, tuple)):
        return ("list", tuple(_normalize_prep_value(item) for item in value))
    return ("other", value)


def _validate_prep_parameter_order(manifest: Mapping[str, Any]) -> None:
    previous_key: str | None = None
    for entry in manifest.get("parameters", ()):
        key = str(entry["key"])
        if previous_key is not None and key <= previous_key:
            raise ValueError(
                "preparation manifest parameters must have strictly ascending unique keys "
                f"(saw {key!r} after {previous_key!r})"
            )
        previous_key = key


def _prep_scope_slice(manifest: Mapping[str, Any], target_scope: str) -> list[tuple[str, Any]]:
    return [
        (str(entry["key"]), _normalize_prep_value(entry.get("value")))
        for entry in manifest.get("parameters", ())
        if _normalize_prep_scope(entry.get("scope")) == target_scope
    ]


class _DaemonWorkerPool:
    """Bounded daemon-thread worker pool without ThreadPoolExecutor atexit registration."""

    def __init__(self, max_workers: int, *, thread_name_prefix: str):
        self._lock = threading.Lock()
        self._queue: queue.Queue = queue.Queue()
        self._shutdown = False
        self._threads = [
            threading.Thread(
                target=self._run,
                name=f"{thread_name_prefix}_{index}",
                daemon=True,
            )
            for index in range(max_workers)
        ]
        for thread in self._threads:
            thread.start()

    def _run(self) -> None:
        while True:
            item = self._queue.get()
            if item is None:
                return
            future, fn, arg = item
            item = None
            if not future.set_running_or_notify_cancel():
                future = fn = arg = None
                continue
            try:
                result = fn(arg)
            except BaseException as exc:  # noqa: BLE001 - Propagate worker failures to caller future.
                future.set_exception(exc)
            else:
                future.set_result(result)
            finally:
                future = fn = arg = None

    def submit(self, fn, arg) -> Future:
        future: Future = Future()
        with self._lock:
            if self._shutdown:
                raise RuntimeError("cannot schedule new futures after shutdown")
            self._queue.put((future, fn, arg))
        return future

    def shutdown(
        self,
        *,
        wait: bool = True,
        cancel_futures: bool = False,
        timeout: float | None = None,
    ) -> bool:
        pending: list[Future] = []
        with self._lock:
            already_shutdown = self._shutdown
            self._shutdown = True
            sentinels = 0
            if cancel_futures:
                while True:
                    try:
                        item = self._queue.get_nowait()
                    except queue.Empty:
                        break
                    if item is None:
                        sentinels += 1
                    else:
                        pending.append(item[0])
            if not already_shutdown:
                for _ in self._threads:
                    self._queue.put(None)
            elif sentinels:
                for _ in range(sentinels):
                    self._queue.put(None)
        for future in pending:
            future.cancel()
            future.set_running_or_notify_cancel()
        if not wait:
            return all(not thread.is_alive() for thread in self._threads)
        deadline = None if timeout is None else time.monotonic() + max(timeout, 0.0)
        for thread in self._threads:
            if thread is threading.current_thread():
                continue
            if deadline is None:
                thread.join()
            else:
                remaining = max(deadline - time.monotonic(), 0.0)
                thread.join(timeout=remaining)
        return all(not thread.is_alive() for thread in self._threads)


class RemotePreparedWeightImporter(PreparedWeightImporter):
    """Peer-side `PreparedWeightImporter` fetching verified spans over rank zero's fabric TCP channels."""

    def __init__(
        self,
        connection,
        key,
        rank: int,
        identity: str,
        metadata: Mapping[str, Any],
        *,
        engram_manifest: Mapping[str, Any] | None = None,
        fabric: FabricTransport | None = None,
    ):
        spec = PreparedCoreSource(
            source=str(metadata["source_path"]),
            profiles=(),
            cache=None,
            deployment=str(metadata["deployment_id"]),
            tensor_parallel=int(metadata["tensor_parallel"]),
            verify_payloads=True,
            allow_initial_state=False,
        )
        super().__init__(native=self, source_spec=spec, metadata=metadata)
        self._rank = int(rank)
        self._engram_manifest = None if engram_manifest is None else dict(engram_manifest)
        self.channel, digest = authenticate(connection, key, rank=self._rank, identity=identity)
        admission, payload = self.channel.receive("catalog")
        if hashlib.sha256(payload).hexdigest() != digest:
            raise ValueError("prepared source catalog identity differs")
        catalog = json.loads(payload)
        if (
            catalog.get("kind") != "prepared-core"
            or catalog.get("core_id") != self.core_id
            or catalog.get("deployment_id") != self.deployment_id
            or int(catalog.get("rank", -1)) != self._rank
        ):
            raise ValueError("prepared source catalog differs from peer assignment")
        self.stats = dict(payload_bytes=0, metadata_bytes=0, requests=0)
        self.control_stats = dict(payload_bytes=0, metadata_bytes=0, requests=0)
        self.channels: queue.Queue | None = None
        self.fabric_connections: list[socket.socket] = []
        self.channel_stats: list[tuple[Channel, dict[str, int]]] = []
        self.stats_lock = threading.Lock()
        self.control_lock = threading.Lock()
        self.streams = 1
        self._used_fabric = False
        self._pool: _DaemonWorkerPool | None = None
        self.read_started: float | None = None
        self.read_finished: float | None = None
        self._draining = False
        self._read_closed = False
        self._channel_sentinels_queued = False
        self.finished = False
        try:
            if admission.get("transport") is not None:
                self._connect_fabric(fabric, admission["transport"], key, self._rank, identity, digest)
                if self.streams > 1:
                    self._pool = _DaemonWorkerPool(
                        max_workers=self.streams,
                        thread_name_prefix=f"flare-prepared-rx-r{self._rank}",
                    )
            self.channel.send("ready")
            self.channel.receive("ready")
        except BaseException:
            self.close_transport()
            raise

    def __reduce__(self):
        raise TypeError(
            "RemotePreparedWeightImporter wraps live rank-zero transport channels and cannot be pickled"
        )

    def _connect_fabric(self, fabric, transport, key, rank: int, identity: str, digest: str):
        streams = transport["streams"]
        if fabric is None or streams != fabric.streams:
            raise ValueError("prepared fabric differs from its admitted stream count")
        self.channels = queue.Queue()
        self.streams = streams
        self._used_fabric = True
        for stream in range(streams):
            connection = fabric.connect(stream)
            self.fabric_connections.append(connection)
            try:
                channel, actual = authenticate(connection, key, rank=rank, identity=identity)
                _, payload = channel.receive("catalog")
                if actual != digest or hashlib.sha256(payload).hexdigest() != digest:
                    raise ValueError("prepared fabric catalog differs from its admitted source")
                channel.send("ready")
                channel.receive("ready")
            except BaseException:
                self.fabric_connections.pop().close()
                raise
            connection.settimeout(None)
            stats = dict(payload_bytes=0, metadata_bytes=0, requests=0)
            self.channel_stats.append((channel, stats))
            self.channels.put((channel, stats))

    def _borrow_channel(self):
        channels = self.channels
        if channels is not None:
            item = channels.get()
            if item is None:
                raise RuntimeError("prepared weight reader has already drained")
            return item
        return self.channel, self.control_stats

    def _return_channel(self, channel, stats):
        channels = self.channels
        if channels is not None:
            channels.put((channel, stats))

    def _shutdown_fabric_connections(self) -> None:
        for connection in list(self.fabric_connections):
            try:
                connection.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass

    def _fetch_span_chunk(self, allocation: int, offset: int, nbytes: int) -> bytes:
        if self.finished or self._draining or self._read_closed:
            raise RuntimeError("prepared weight reader has already drained")
        if self.channels is not None:
            channel, stats = self._borrow_channel()
            try:
                if self.finished or self._draining or self._read_closed:
                    raise RuntimeError("prepared weight reader has already drained")
                channel.send("read_span", read=dict(allocation=allocation, offset=offset, nbytes=nbytes))
                _, data = channel.receive("data")
                if len(data) != nbytes:
                    raise ConnectionError("prepared weight span response was truncated")
                stats["payload_bytes"] += len(data)
                stats["requests"] += 1
            finally:
                self._return_channel(channel, stats)
        else:
            with self.control_lock:
                if self.finished or self._draining or self._read_closed:
                    raise RuntimeError("prepared weight reader has already drained")
                self.channel.send("read_span", read=dict(allocation=allocation, offset=offset, nbytes=nbytes))
                _, data = self.channel.receive("data")
                if len(data) != nbytes:
                    raise ConnectionError("prepared weight span response was truncated")
                self.control_stats["payload_bytes"] += len(data)
                self.control_stats["requests"] += 1
        with self.stats_lock:
            now = time.monotonic()
            if self.read_started is None:
                self.read_started = now
            self.read_finished = now
            self.stats["payload_bytes"] += len(data)
            self.stats["requests"] += 1
        return data

    def validate_preparation_compatibility(
        self,
        manifest: Mapping[str, Any],
        *,
        world_size: int,
        architecture: Sequence[int],
    ) -> None:
        """Verify peer-visible TP size, GPU architecture, and PreparationManifest weight-reuse rules."""
        self._ensure_open()
        if int(world_size) != self.tensor_parallel:
            raise ValueError(
                f"target world size {world_size} disagrees with source deployment "
                f"tensor_parallel={self.tensor_parallel}"
            )
        target_arch = tuple(int(v) for v in architecture)
        if target_arch != self.architecture:
            raise ValueError(
                f"target GPU architecture {target_arch} disagrees with source deployment "
                f"architecture {self.architecture}"
            )
        previous = self.preparation
        if previous is None:
            raise ValueError(
                "source deployment carries no PreparationManifest; cannot verify weight-reuse compatibility"
            )
        _validate_prep_parameter_order(previous)
        _validate_prep_parameter_order(manifest)
        if (
            str(previous.get("recipe", "")) != str(manifest.get("recipe", ""))
            or str(previous.get("checkpoint_repository", "")) != str(manifest.get("checkpoint_repository", ""))
            or str(previous.get("checkpoint_revision", "")) != str(manifest.get("checkpoint_revision", ""))
            or bool(previous.get("local_checkpoint", False)) != bool(manifest.get("local_checkpoint", False))
        ):
            raise ValueError(
                "target preparation manifest provenance disagrees with source deployment"
            )
        if _prep_scope_slice(previous, "target_weight") != _prep_scope_slice(manifest, "target_weight"):
            raise ValueError(
                "target_weight preparation parameters disagree with source deployment"
            )
        expected_draft = _prep_scope_slice(manifest, "draft_weight")
        if expected_draft and _prep_scope_slice(previous, "draft_weight") != expected_draft:
            raise ValueError(
                "draft_weight preparation parameters disagree with source deployment"
            )

    def _fill_span_window(self, allocation: int, offset: int, nbytes: int, dst_view: memoryview) -> None:
        chunks = [
            (chunk_off, min(BLOCK_BYTES, nbytes - chunk_off))
            for chunk_off in range(0, nbytes, BLOCK_BYTES)
        ]
        pool = self._pool
        if len(chunks) > 1 and pool is not None:
            def _copy_chunk(item):
                rel_off, length = item
                dst_view[rel_off : rel_off + length] = self._fetch_span_chunk(
                    allocation, offset + rel_off, length,
                )

            futures = [pool.submit(_copy_chunk, item) for item in chunks]
            try:
                for future in as_completed(futures):
                    future.result()
            except BaseException:
                self._read_closed = True
                for future in futures:
                    future.cancel()
                self._shutdown_fabric_connections()
                deadline = time.monotonic() + _TRANSPORT_TEARDOWN_TIMEOUT
                for future in futures:
                    if not future.cancelled():
                        try:
                            future.result(timeout=max(deadline - time.monotonic(), 0.0))
                        except BaseException:
                            pass
                raise
        else:
            for rel_off, length in chunks:
                dst_view[rel_off : rel_off + length] = self._fetch_span_chunk(
                    allocation, offset + rel_off, length,
                )

    def _materialize_span_tensor(
        self,
        rank: int,
        allocation: int,
        offset: int,
        nbytes: int,
        *,
        device,
        leading_pad: int = 0,
    ):
        import torch

        self._ensure_open()
        if int(rank) != self._rank:
            raise ValueError(f"peer rank {self._rank} cannot materialize span for rank {rank}")
        if leading_pad < 0:
            raise ValueError(f"leading_pad must be non-negative, got {leading_pad}")
        if self.finished or self._draining or self._read_closed:
            raise RuntimeError("prepared weight reader has already drained")
        total_bytes = leading_pad + nbytes
        target = torch.device(device)
        if target.type == "cpu":
            cpu_bytes = torch.empty(total_bytes, dtype=torch.uint8, device="cpu")
            if leading_pad > 0:
                cpu_bytes[:leading_pad].zero_()
            if nbytes > 0:
                self._fill_span_window(
                    int(allocation), int(offset), nbytes, memoryview(cpu_bytes[leading_pad:].numpy()),
                )
            return cpu_bytes
        dst = torch.empty(total_bytes, dtype=torch.uint8, device=target)
        if leading_pad > 0:
            dst[:leading_pad].zero_()
        if nbytes > 0:
            window_bytes = min(nbytes, _CUDA_STAGING_CHUNK_BYTES)
            staging = torch.empty(window_bytes, dtype=torch.uint8, device="cpu")
            staging_view = memoryview(staging.numpy())
            done = 0
            while done < nbytes:
                count = min(window_bytes, nbytes - done)
                self._fill_span_window(
                    int(allocation), int(offset + done), count, staging_view[:count],
                )
                dst[leading_pad + done : leading_pad + done + count].copy_(
                    staging[:count], non_blocking=False,
                )
                done += count
        return dst

    def read_asset(self, name: str) -> bytes:
        self._ensure_open()
        with self._asset_cache_lock:
            cached = self._asset_cache.get(name)
        if cached is not None:
            return cached
        if self.finished or self._draining:
            raise RuntimeError("prepared weight reader has already drained")
        info = self._assets.get(name)
        if info is None:
            raise ValueError(f"frontend asset {name!r} is absent from prepared core")
        total = int(info["nbytes"])
        content = bytearray()
        with self.control_lock:
            for off in range(0, total, BLOCK_BYTES):
                chunk_len = min(BLOCK_BYTES, total - off)
                self.channel.send("read_asset", read=dict(name=name, offset=off, nbytes=chunk_len))
                _, data = self.channel.receive("data")
                if len(data) != chunk_len:
                    raise ConnectionError(f"prepared asset {name!r} response was truncated")
                self.control_stats["metadata_bytes"] += len(data)
                self.control_stats["requests"] += 1
                with self.stats_lock:
                    self.stats["metadata_bytes"] += len(data)
                    self.stats["requests"] += 1
                content.extend(data)
        raw = bytes(content)
        expected_sha = str(info["sha256"])
        actual_sha = hashlib.sha256(raw).hexdigest()
        if actual_sha != expected_sha:
            raise ValueError(f"frontend asset {name!r} SHA-256 mismatch")
        with self._asset_cache_lock:
            self._asset_cache[name] = raw
        return raw

    def engram_manifest(self) -> Mapping[str, Any] | None:
        """Return peer-visible Engram geometry/hash metadata; file spans stay on rank zero only."""
        self._ensure_open()
        return self._engram_manifest

    def finish(self, *, keep_transport: bool = False):
        if self.finished:
            return
        if self._draining:
            raise RuntimeError("prepared weight reader is already draining")
        self._draining = True
        try:
            total = {
                field: sum(
                    stats[field]
                    for _, stats in [*self.channel_stats, (self.channel, self.control_stats)]
                )
                for field in self.stats
            }
            if total != self.stats:
                raise ValueError("prepared source byte accounting disagrees across channels")
            for channel, stats in self.channel_stats:
                self._read_closed = True
                channel.send("finished", stats=stats)
                reply, _ = channel.receive("finished")
                if reply["stats"] != stats:
                    raise ValueError("prepared fabric channel completion byte accounting differs")
            self._read_closed = True
            self.channel.send("finished", stats=self.control_stats)
            reply, _ = self.channel.receive("finished")
            if reply["stats"] != self.control_stats:
                raise ValueError("prepared source completion byte accounting differs")
            self.finished = True
        finally:
            self._draining = False
        if not keep_transport:
            self.close_transport()

    def close_transport(self, *, timeout: float = _TRANSPORT_TEARDOWN_TIMEOUT):
        self._read_closed = True
        # Wake any worker blocked on a timeout-cleared fabric socket before joining the pool.
        self._shutdown_fabric_connections()
        channels = self.channels
        if channels is not None and not self._channel_sentinels_queued:
            self._channel_sentinels_queued = True
            for _ in range(max(self.streams, 1)):
                channels.put(None)
        pool = self._pool
        drained = True
        if pool is not None:
            drained = pool.shutdown(wait=True, cancel_futures=True, timeout=timeout)
        # Close OS socket fds and release transport references only after workers have exited so
        # a live worker cannot collide with a recycled fd or a premature GC close, and a follow-up
        # close_transport() can finish joining and closing once workers unwind.
        if drained:
            self._pool = None
            for connection in list(self.fabric_connections):
                try:
                    connection.close()
                except OSError:
                    pass
            self.fabric_connections.clear()
            self.channel_stats.clear()
            self.channels = None

    def report(self) -> dict[str, Any]:
        seconds = (
            0.0
            if self.read_started is None or self.read_finished is None
            else max(self.read_finished - self.read_started, 1e-6)
        )
        gbps = (
            (self.stats["payload_bytes"] * 8.0 / 1e9 / seconds)
            if seconds > 0 and self.stats["payload_bytes"]
            else 0.0
        )
        return {
            **self.stats,
            "transport": "fabric TCP" if self._used_fabric else "control TCP",
            "streams": self.streams,
            "payload_seconds": seconds,
            "payload_gbps": gbps,
        }

    def close(self) -> None:
        self.close_transport()
        self._native = None
        self._closed = True
