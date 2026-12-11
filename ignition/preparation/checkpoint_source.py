# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Serve immutable checkpoint ranges while peer ranks retain only metadata."""

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
import hashlib
import hmac
import json
import os
from pathlib import Path
import queue
import secrets
import socket
import stat
import struct
import tempfile
import threading
import time


BLOCK_BYTES = 4 << 20
METADATA_BYTES = 256 << 20
MARKER = ".flare-remote-source.json"
_OWNER = ContextVar("flare_checkpoint_source", default=None)


def _json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode()


def _exact(connection, length):
    if length == 0:
        return b""
    recv_into = getattr(connection, "recv_into", None)
    if recv_into is not None:
        data = bytearray(length)
        view = memoryview(data)
        received = 0
        while received < length:
            count = recv_into(view[received:])
            if not count:
                raise ConnectionError("checkpoint source disconnected")
            received += count
        return data
    data = bytearray()
    while len(data) < length:
        block = connection.recv(min(length - len(data), BLOCK_BYTES))
        if not block:
            raise ConnectionError("checkpoint source disconnected")
        data.extend(block)
    return data


def _packet(connection, data):
    if len(data) > BLOCK_BYTES:
        raise ValueError("checkpoint frame exceeds its bounded capacity")
    connection.sendall(struct.pack("<I", len(data)) + data)


def _receive(connection):
    length, = struct.unpack("<I", _exact(connection, 4))
    if length > BLOCK_BYTES:
        raise ValueError("checkpoint frame exceeds its bounded capacity")
    return _exact(connection, length)


def token(path):
    """Read the shared cluster credential without putting it on the wire."""
    path = Path(path).expanduser()
    if path.stat().st_mode & 0o077:
        raise ValueError("checkpoint token file must be private to its owner")
    value = path.read_bytes().strip()
    if len(value) < 32:
        raise ValueError("checkpoint token must contain at least 32 bytes")
    return value


class Channel:
    """Authenticate each bounded frame, its direction, and its sequence number."""

    def __init__(self, connection, key, *, server):
        self.connection, self.key = connection, key
        self.send_role, self.receive_role = (b"root", b"peer") if server else (b"peer", b"root")
        self.sent = self.received = 0

    def send(self, kind, payload=b"", **fields):
        header = _json(dict(kind=kind, sequence=self.sent, bytes=len(payload), **fields))
        if len(header) > 65536 or len(payload) > BLOCK_BYTES:
            raise ValueError("checkpoint message exceeds its bounded capacity")
        mac = hmac.new(self.key, self.send_role, "sha256")
        mac.update(header)
        if payload:
            mac.update(payload)
        signature = mac.digest()
        _packet(self.connection, header)
        if payload:
            self.connection.sendall(payload)
        self.connection.sendall(signature)
        self.sent += 1

    def receive(self, expected=None):
        header = _receive(self.connection)
        if len(header) > 65536:
            raise ValueError("checkpoint message header exceeds capacity")
        message = json.loads(header)
        length = message.get("bytes")
        if type(length) is not int or not 0 <= length <= BLOCK_BYTES:
            raise ValueError("invalid checkpoint payload length")
        payload, signature = _exact(self.connection, length), _exact(self.connection, 32)
        mac = hmac.new(self.key, self.receive_role, "sha256")
        mac.update(header)
        if payload:
            mac.update(payload)
        actual = mac.digest()
        if not hmac.compare_digest(signature, actual):
            raise ValueError("checkpoint message authentication failed")
        if message.get("sequence") != self.received:
            raise ValueError("checkpoint message sequence differs")
        if message.get("kind") == "error":
            self.received += 1
            raise RuntimeError(f"checkpoint source rejected access: {message.get('error')}")
        if expected is not None and message.get("kind") != expected:
            raise ValueError(f"expected checkpoint {expected}, received {message.get('kind')}")
        self.received += 1
        return message, payload


def _proof(key, role, challenge, nonce):
    return hmac.digest(key, role + _json(challenge) + nonce.encode(), "sha256").hex()


def authenticate(connection, key, *, rank, identity, catalog=None):
    """Bind both peers to fresh nonces, rank, source code and catalog identity."""
    server = catalog is not None
    if server:
        challenge = dict(version=1, rank=rank, identity=identity, nonce=secrets.token_hex(32),
                         catalog_sha256=hashlib.sha256(_json(catalog)).hexdigest())
        _packet(connection, _json(challenge))
        reply = json.loads(_receive(connection))
        nonce = reply.get("nonce", "")
        if len(nonce) != 64 or not hmac.compare_digest(reply.get("proof", ""), _proof(key, b"peer", challenge, nonce)):
            raise ValueError("checkpoint peer authentication failed")
        _packet(connection, _json(dict(proof=_proof(key, b"root", challenge, nonce))))
    else:
        challenge = json.loads(_receive(connection))
        if (challenge.get("version"), challenge.get("rank"), challenge.get("identity")) != (1, rank, identity):
            raise ValueError("checkpoint source rank or code identity differs")
        nonce = secrets.token_hex(32)
        _packet(connection, _json(dict(nonce=nonce, proof=_proof(key, b"peer", challenge, nonce))))
        reply = json.loads(_receive(connection))
        if not hmac.compare_digest(reply.get("proof", ""), _proof(key, b"root", challenge, nonce)):
            raise ValueError("checkpoint root authentication failed")
    session = hmac.digest(key, b"checkpoint-session" + _json(challenge) + nonce.encode(), "sha256")
    return Channel(connection, session, server=server), challenge["catalog_sha256"]


def relative_name(name):
    from ignition.declaration import validate_relative_path

    return validate_relative_path(name, "checkpoint path")


def file_identity(descriptor):
    value = os.fstat(descriptor)
    if not stat.S_ISREG(value.st_mode):
        raise ValueError("checkpoint source must be a regular file")
    return value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns, value.st_ctime_ns


def row_extent(size, offset, width, rows, stride):
    if any(type(value) is not int or value < 0 or value >= 1 << 63 for value in (size, offset, width, rows, stride)):
        raise ValueError("checkpoint row geometry must use nonnegative signed integers")
    if rows < 1 or width * rows > BLOCK_BYTES:
        raise ValueError("checkpoint request exceeds its bounded capacity")
    extent = (rows - 1) * stride + width
    if extent > BLOCK_BYTES or offset + extent > size:
        raise ValueError("checkpoint request lies outside its source or bounded extent")
    return extent


LOCAL_CHECKPOINT_MODES = ("require", "prefer")


@dataclass(frozen=True)
class LocalFile:
    """One peer-local safetensors file verified against rank zero's catalog."""

    path: Path
    identity: tuple
    bytes: int
    header_bytes: int
    sha256: str


@dataclass
class HeldFile:
    path: Path
    descriptor: int
    identity: tuple
    name: str
    header_bytes: int | None = None

    def validate(self):
        try:
            if file_identity(self.descriptor) == self.identity and file_identity_path(self.path) == self.identity:
                return
            cause = None
        except OSError as error:
            # The error text carries the absolute path and is sent to the peer.
            cause = error
        raise RuntimeError(f"checkpoint source changed after admission: {self.name}") from cause


def file_identity_path(path):
    value = path.stat()
    return value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns, value.st_ctime_ns


def release_read_pages(descriptor, offset=0, length=0):
    """Release completed buffered reads from the integrated GPU's shared RAM budget."""
    if not hasattr(os, "posix_fadvise"):
        return
    page = os.sysconf("SC_PAGESIZE")
    first = offset // page * page
    size = ((offset + length + page - 1) // page * page - first) if length else 0
    os.posix_fadvise(descriptor, first, size, os.POSIX_FADV_DONTNEED)


def _validate_local_checkpoint_mode(mode):
    if mode is not None and mode not in LOCAL_CHECKPOINT_MODES:
        raise ValueError(f"local_checkpoint must be None, 'require', or 'prefer', got {mode!r}")
    return mode


def _resolve_local_snapshots(checkpoint, hub_cache, *, remote_snapshot=None):
    """Resolve candidate peer-local directories for rank zero's pinned 40-hex Hub commit."""
    from ignition.registry import is_commit_sha, revision_snapshots

    repository = checkpoint.repository
    revision = checkpoint.revision
    if not isinstance(repository, str) or not repository:
        return (), "checkpoint assignment has no repository"
    if Path(repository).is_absolute():
        return (), "local checkpoint mode requires a pinned Hub repository revision, not a directory path"
    if hub_cache is None:
        return (), "hub cache directory is not configured"
    if not is_commit_sha(revision):
        return (), f"checkpoint revision is not a pinned 40-hex commit SHA: {revision!r}"
    if "\\" in repository or "\x00" in repository:
        return (), f"invalid checkpoint repository {repository!r}"
    parts = repository.split("/")
    if any(not part or part in (".", "..") for part in parts):
        return (), f"invalid checkpoint repository {repository!r}"
    try:
        hub_root = Path(hub_cache).expanduser()
        if not hub_root.is_dir():
            return (), f"hub cache directory does not exist: {hub_root}"
        remote_root = None if remote_snapshot is None else Path(remote_snapshot).resolve(strict=False)
    except (OSError, RuntimeError) as error:
        return (), f"cannot access local checkpoint snapshot ({error})"

    repo_dir_name = f"models--{'--'.join(parts)}"
    repo_dirs = [hub_root / repo_dir_name]
    access_error = None
    try:
        for entry in sorted(hub_root.iterdir()):
            if entry.name != repo_dir_name and entry.name.casefold() == repo_dir_name.casefold():
                repo_dirs.append(entry)
    except (OSError, RuntimeError) as error:
        access_error = f"cannot access local checkpoint snapshot ({error})"

    roots = []
    seen = set()
    rejection_reason = None
    for repo_dir in repo_dirs:
        snapshots_dir = repo_dir / "snapshots"
        try:
            candidates = revision_snapshots(snapshots_dir, revision)
        except (OSError, RuntimeError) as error:
            if access_error is None:
                access_error = f"cannot access local checkpoint snapshot ({error})"
            continue
        for candidate in candidates:
            try:
                if not candidate.is_dir():
                    continue
                if (candidate / MARKER).exists():
                    if rejection_reason is None:
                        rejection_reason = f"local checkpoint directory is a metadata-only remote source: {candidate}"
                    continue
                resolved = candidate.resolve()
            except (OSError, RuntimeError) as error:
                if access_error is None:
                    access_error = f"cannot access local checkpoint snapshot ({error})"
                continue
            if remote_root is not None and (resolved == remote_root or resolved.is_relative_to(remote_root)):
                if rejection_reason is None:
                    rejection_reason = f"local checkpoint directory overlaps remote metadata directory: {resolved}"
                continue
            if resolved not in seen:
                seen.add(resolved)
                roots.append(resolved)

    if roots:
        return tuple(roots), None
    if rejection_reason is not None:
        return (), rejection_reason
    if access_error is not None:
        return (), access_error
    return (), f"local checkpoint snapshot not found: {hub_root / repo_dir_name / 'snapshots' / revision}"


def _set_random_fadvise(descriptor):
    """Disable kernel read-ahead outside selective checkpoint ranges when supported."""
    if hasattr(os, "posix_fadvise"):
        os.posix_fadvise(descriptor, 0, 0, os.POSIX_FADV_RANDOM)


def _pread_held_rows(held, offset, width, rows, stride, *, truncated_message):
    """Validate identity before and after reading strided rows and release page cache."""
    extent = row_extent(held.identity[2], offset, width, rows, stride)
    held.validate()
    raw = os.pread(held.descriptor, extent, offset)
    if len(raw) != extent:
        raise ConnectionError(truncated_message)
    held.validate()
    if rows == 1 or stride == width:
        result = raw
    else:
        result = b"".join(raw[index * stride:index * stride + width] for index in range(rows))
    release_read_pages(held.descriptor, offset, extent)
    return result


def _probe_direct_open(path, expected_identity):
    """Verify a candidate file can be opened with O_DIRECT on Linux without identity drift."""
    if os.name == "nt" or not hasattr(os, "O_DIRECT"):
        raise OSError("O_DIRECT is not supported on this platform")
    flags = os.O_RDONLY | os.O_DIRECT | os.O_CLOEXEC | getattr(os, "O_NONBLOCK", 0)
    dfd = os.open(path, flags)
    try:
        if file_identity(dfd) != expected_identity or file_identity_path(path) != expected_identity:
            raise RuntimeError("file changed during direct I/O probe")
    finally:
        os.close(dfd)


def _admit_local_file(local_root, name, entry, *, remote_snapshot=None):
    """Verify one peer-local safetensors file against rank zero's catalog size and header SHA-256."""
    candidate = local_root / name
    try:
        resolved_candidate = candidate.resolve(strict=False)
        remote_root = None if remote_snapshot is None else Path(remote_snapshot).resolve(strict=False)
    except (OSError, RuntimeError) as error:
        return None, f"cannot resolve path ({error})"
    if remote_root is not None and resolved_candidate.is_relative_to(remote_root):
        return None, "path resolves inside remote metadata directory"
    try:
        st = os.stat(candidate)
    except FileNotFoundError:
        return None, "file missing"
    except OSError as error:
        return None, f"cannot stat ({error.strerror or error})"
    if not stat.S_ISREG(st.st_mode):
        return None, "checkpoint source must be a regular file"
    open_flags = os.O_RDONLY | os.O_CLOEXEC | getattr(os, "O_NONBLOCK", 0)
    try:
        fd = os.open(candidate, open_flags)
    except OSError as error:
        return None, f"cannot open ({error.strerror or error})"
    try:
        _set_random_fadvise(fd)
        identity = file_identity(fd)
        if file_identity_path(candidate) != identity:
            return None, "file identity changed while opening"
        if identity[2] != entry["bytes"]:
            return None, f"size mismatch (local {identity[2]} bytes, rank zero {entry['bytes']} bytes)"
        header_bytes = entry["header_bytes"]
        digest = hashlib.sha256()
        for offset in range(0, header_bytes, BLOCK_BYTES):
            want = min(BLOCK_BYTES, header_bytes - offset)
            data = os.pread(fd, want, offset)
            if len(data) != want:
                return None, "truncated safetensors header read"
            digest.update(data)
        if file_identity(fd) != identity or file_identity_path(candidate) != identity:
            return None, "file changed while verifying header"
        release_read_pages(fd)
        actual_sha = digest.hexdigest()
        if actual_sha != entry["sha256"]:
            return None, "header sha256 mismatch"
    except (OSError, ValueError) as error:
        return None, str(error)
    finally:
        os.close(fd)
    try:
        _probe_direct_open(candidate, identity)
    except (OSError, ValueError, RuntimeError) as error:
        return None, f"direct I/O open failed ({error})"
    return LocalFile(candidate, identity, entry["bytes"], entry["header_bytes"], entry["sha256"]), None


class RootSource:
    """Own authenticated source descriptors until all peer loading sessions end."""

    def __init__(self, snapshot, checkpoint):
        self.snapshot = Path(snapshot).resolve()
        if (self.snapshot / MARKER).exists():
            raise ValueError("a metadata-only remote source cannot publish a checkpoint")
        self.files = {}
        entries, metadata_bytes = [], 0
        try:
            for path in sorted(self.snapshot.rglob("*")):
                if not path.is_file():
                    continue
                name = relative_name(path.relative_to(self.snapshot).as_posix())
                descriptor = os.open(path, os.O_RDONLY | os.O_CLOEXEC)
                held = HeldFile(path, descriptor, file_identity(descriptor), name)
                self.files[name] = held
                # Selective reads release their completed ranges; read-ahead outside those ranges
                # would remain cached in the same DRAM needed by the integrated GPU.
                _set_random_fadvise(descriptor)
                size = held.identity[2]
                header = None
                if name.endswith(".safetensors"):
                    prefix = os.pread(descriptor, 8, 0)
                    header = 8 + int.from_bytes(prefix, "little")
                    if len(prefix) != 8 or not 8 < header <= min(size, (100 << 20) + 8):
                        raise ValueError(f"invalid safetensors source header: {name}")
                held.header_bytes = header
                extent = size if header is None else header
                metadata_bytes += extent
                if metadata_bytes > METADATA_BYTES:
                    raise ValueError("checkpoint metadata and headers exceed the bounded admission budget")
                digest = hashlib.sha256()
                for offset in range(0, extent, BLOCK_BYTES):
                    data = os.pread(descriptor, min(BLOCK_BYTES, extent - offset), offset)
                    if len(data) != min(BLOCK_BYTES, extent - offset):
                        raise ValueError("checkpoint metadata read was truncated")
                    digest.update(data)
                held.validate()
                release_read_pages(descriptor)
                entries.append(dict(path=name, bytes=size, header_bytes=header, sha256=digest.hexdigest()))
            self.catalog = dict(repository=checkpoint.repository, revision=checkpoint.revision,
                                name=self.snapshot.name, files=entries)
            if len(_json(self.catalog)) > BLOCK_BYTES:
                raise ValueError("checkpoint catalog exceeds capacity")
        except BaseException:
            self.close()
            raise

    def read(self, name, offset, width, rows=1, stride=0):
        held = self.files[relative_name(name)]
        return _pread_held_rows(held, offset, width, rows, stride,
                                truncated_message="checkpoint source read was truncated")

    def close(self):
        for held in self.files.values():
            release_read_pages(held.descriptor)
            os.close(held.descriptor)
        self.files.clear()


class SourceServer:
    """Own one checkpoint channel until its authenticated loading drain."""

    def __init__(self, source, connection, key, rank, identity, *, transport=None):
        self.source, self.connection, self.key, self.rank, self.identity = source, connection, key, rank, identity
        self.transport = transport
        self.ready = threading.Event()
        self.error = None
        self.stats = dict(payload_bytes=0, metadata_bytes=0, requests=0)
        self.thread = threading.Thread(target=self.run, name=f"flare-checkpoint-rank{rank}", daemon=True)

    def run(self):
        channel = None
        try:
            channel, _ = authenticate(self.connection, self.key, rank=self.rank, identity=self.identity,
                                      catalog=self.source.catalog)
            self.channel = channel
            channel.send("catalog", _json(self.source.catalog), transport=self.transport)
            while True:
                message, payload = channel.receive()
                if payload:
                    raise ValueError("checkpoint requests cannot carry payload bytes")
                kind = message["kind"]
                if kind == "ready":
                    channel.send("ready")
                    self.connection.settimeout(None)
                    self.ready.set()
                elif kind == "finished":
                    if not self.ready.is_set() or message["stats"] != self.stats:
                        raise ValueError("checkpoint source completion byte accounting differs")
                    for held in self.source.files.values():
                        held.validate()
                    channel.send("finished", stats=self.stats)
                    return
                elif kind == "read":
                    fields = message["read"]
                    data = self.source.read(**fields)
                    held = self.source.files.get(fields["name"])
                    file_header = None if held is None else held.header_bytes
                    self.stats["payload_bytes" if file_header is not None and
                               fields["offset"] >= file_header else "metadata_bytes"] += len(data)
                    self.stats["requests"] += 1
                    channel.send("data", data)
                else:
                    raise ValueError(f"unknown checkpoint source operation {kind}")
        except BaseException as error:
            self.error = error
            # The peer exits on this error and closes its control socket, and _watch_until_closed in
            # host_ranks.py then ends this process; print the reason first.
            try:
                print(f"flare: checkpoint source for rank {self.rank} failed: {error}", flush=True)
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
            raise RuntimeError(f"rank {self.rank} checkpoint admission failed") from self.error

    def join(self):
        self.thread.join()
        if self.error is not None:
            raise RuntimeError(f"rank {self.rank} checkpoint reader failed") from self.error


class RemoteSource:
    """A scoped source directory containing real metadata and no tensor files."""

    def __init__(self, connection, key, rank, identity, checkpoint, *, directory=None, on_created=None,
                 fabric=None, hub_cache=None, local_checkpoint=None):
        _validate_local_checkpoint_mode(local_checkpoint)
        self.channel, digest = authenticate(connection, key, rank=rank, identity=identity)
        admission, payload = self.channel.receive("catalog")
        if hashlib.sha256(payload).hexdigest() != digest:
            raise ValueError("checkpoint catalog identity differs")
        catalog = json.loads(payload)
        if (catalog["repository"], catalog["revision"]) != (checkpoint.repository, checkpoint.revision):
            raise ValueError("checkpoint source differs from its preparation assignment")
        self.files = {relative_name(entry["path"]): entry for entry in catalog["files"]}
        if len(self.files) != len(catalog["files"]):
            raise ValueError("duplicate checkpoint source path")
        metadata = 0
        for entry in self.files.values():
            size, header = entry["bytes"], entry["header_bytes"]
            if type(size) is not int or not 0 <= size < 1 << 63:
                raise ValueError("invalid checkpoint source extent")
            if header is not None and (type(header) is not int or not 8 < header <= min(size, (100 << 20) + 8)):
                raise ValueError("invalid checkpoint header extent")
            metadata += size if header is None else header
        if metadata > METADATA_BYTES:
            raise ValueError("checkpoint metadata exceeds admission capacity")
        if directory is not None:
            Path(directory).mkdir(parents=True, exist_ok=True)
        self.temporary = tempfile.TemporaryDirectory(prefix="flare-checkpoint-", dir=directory)
        if on_created is not None:
            on_created(self)
        name = relative_name(catalog["name"])
        if "/" in name:
            raise ValueError("checkpoint snapshot name must be a basename")
        self.snapshot = Path(self.temporary.name) / name
        self.snapshot.mkdir()
        self.snapshot = self.snapshot.resolve()
        self.headers = {}
        self.stats = dict(payload_bytes=0, metadata_bytes=0, requests=0)
        self.control_stats = self.stats
        self.channels = None
        self.fabric_connections = []
        self.channel_stats = []
        self.stats_lock = threading.Lock()
        self.streams = 1
        self.read_started = self.read_finished = None
        self.local_checkpoint = local_checkpoint
        self.local_files = {}
        self.local_files_total = sum(1 for entry in self.files.values() if entry["header_bytes"] is not None)
        self.local_stats = dict(payload_bytes=0, requests=0)
        self.local_read_started = self.local_read_finished = None
        self.finished = False
        (self.snapshot / MARKER).write_text(json.dumps(dict(catalog_sha256=digest)))
        try:
            for name, entry in self.files.items():
                size = entry["bytes"] if entry["header_bytes"] is None else entry["header_bytes"]
                content = bytearray()
                for offset in range(0, size, BLOCK_BYTES):
                    content.extend(self.read(name, offset, min(BLOCK_BYTES, size - offset)))
                if hashlib.sha256(content).hexdigest() != entry["sha256"]:
                    raise ValueError("checkpoint metadata fingerprint differs")
                if entry["header_bytes"] is not None:
                    self.headers[name] = bytes(content)
                else:
                    target = self.snapshot / name
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_bytes(content)
            if self.local_checkpoint is not None:
                self._admit_local_checkpoint(checkpoint, hub_cache)
            if admission.get("transport") is not None:
                self._connect_fabric(fabric, admission["transport"], key, rank, identity, digest)
            self.channel.send("ready")
            self.channel.receive("ready")
        except BaseException:
            self.close()
            raise

    def _admit_local_checkpoint(self, checkpoint, hub_cache):
        local_roots, root_error = _resolve_local_snapshots(checkpoint, hub_cache, remote_snapshot=self.snapshot)
        tensor_names = sorted(name for name, entry in self.files.items() if entry["header_bytes"] is not None)
        if not local_roots:
            if self.local_checkpoint == "require":
                raise RuntimeError(f"local checkpoint required but unavailable: {root_error}")
            return
        rejected_count = 0
        rejected_sample = []
        for name in tensor_names:
            admitted = None
            reason = None
            for local_root in local_roots:
                admitted, candidate_reason = _admit_local_file(
                    local_root, name, self.files[name], remote_snapshot=self.snapshot
                )
                if admitted is not None:
                    break
                if reason is None or (reason == "file missing" and candidate_reason != "file missing"):
                    reason = candidate_reason
            if admitted is not None:
                self.local_files[name] = admitted
            else:
                rejected_count += 1
                if len(rejected_sample) < 5:
                    rejected_sample.append(f"{name}: {reason}")
        if rejected_count and self.local_checkpoint == "require":
            details = "; ".join(rejected_sample)
            if rejected_count > len(rejected_sample):
                details += f" (+{rejected_count - len(rejected_sample)} more)"
            raise RuntimeError(f"local checkpoint required but {rejected_count}/{len(tensor_names)} "
                               f"safetensors files did not match rank zero: {details}")

    def record_local_read(self, nbytes, *, requests=1, started=None, finished=None):
        with self.stats_lock:
            self.local_stats["payload_bytes"] += nbytes
            self.local_stats["requests"] += requests
            if nbytes and started is not None:
                self.local_read_started = (started if self.local_read_started is None
                                           else min(self.local_read_started, started))
                end = time.monotonic() if finished is None else finished
                self.local_read_finished = (end if self.local_read_finished is None
                                            else max(self.local_read_finished, end))

    def _read_local(self, name, local_file, offset, width, rows, stride):
        started = time.monotonic()
        fd = os.open(local_file.path, os.O_RDONLY | os.O_CLOEXEC | getattr(os, "O_NONBLOCK", 0))
        try:
            _set_random_fadvise(fd)
            held = HeldFile(local_file.path, fd, local_file.identity, name)
            result = _pread_held_rows(held, offset, width, rows, stride,
                                      truncated_message="local checkpoint read was truncated")
        finally:
            os.close(fd)
        self.record_local_read(len(result), requests=1, started=started, finished=time.monotonic())
        return result

    def _connect_fabric(self, fabric, transport, key, rank, identity, digest):
        streams = transport["streams"]
        if fabric is None or streams != fabric.streams:
            raise ValueError("checkpoint fabric differs from its admitted stream count")
        self.control_stats = dict(self.stats)
        self.channels = queue.Queue()
        self.streams = streams
        for stream in range(streams):
            connection = fabric.connect(stream)
            self.fabric_connections.append(connection)
            try:
                channel, actual = authenticate(connection, key, rank=rank, identity=identity)
                _, payload = channel.receive("catalog")
                if actual != digest or hashlib.sha256(payload).hexdigest() != digest:
                    raise ValueError("checkpoint fabric catalog differs from its admitted source")
                channel.send("ready")
                channel.receive("ready")
            except BaseException:
                self.fabric_connections.pop().close()
                raise
            connection.settimeout(None)
            stats = dict(payload_bytes=0, metadata_bytes=0, requests=0)
            self.channel_stats.append((channel, stats))
            self.channels.put((channel, stats))

    @contextmanager
    def activate(self):
        value = _OWNER.set(self)
        try:
            yield self.snapshot
        finally:
            _OWNER.reset(value)

    def name(self, path):
        return Path(path).resolve().relative_to(self.snapshot).as_posix()

    def read(self, name, offset, width, rows=1, stride=0):
        if self.finished:
            raise RuntimeError("checkpoint reader has already drained")
        canonical = relative_name(name)
        entry = self.files[canonical]
        row_extent(entry["bytes"], offset, width, rows, stride)
        local_file = self.local_files.get(canonical)
        if local_file is not None and entry["header_bytes"] is not None and offset >= entry["header_bytes"]:
            return self._read_local(canonical, local_file, offset, width, rows, stride)
        channel, stats = self.channels.get() if self.channels is not None else (self.channel, self.control_stats)
        started = time.monotonic()
        try:
            channel.send("read", read=dict(name=name, offset=offset, width=width, rows=rows, stride=stride))
            _, data = channel.receive("data")
            if len(data) != width * rows:
                raise ConnectionError("checkpoint source returned a different byte extent")
            field = ("payload_bytes" if entry["header_bytes"] is not None and offset >= entry["header_bytes"]
                     else "metadata_bytes")
            with self.stats_lock:
                stats[field] += len(data)
                stats["requests"] += 1
                if stats is not self.stats:
                    self.stats[field] += len(data)
                    self.stats["requests"] += 1
                if field == "payload_bytes":
                    self.read_started = started if self.read_started is None else min(self.read_started, started)
                    self.read_finished = time.monotonic()
            return data
        finally:
            if self.channels is not None:
                self.channels.put((channel, stats))

    def validate_local_files(self):
        for name, local_file in self.local_files.items():
            try:
                if file_identity_path(local_file.path) != local_file.identity:
                    raise RuntimeError(f"local checkpoint source changed after admission: {name}")
            except OSError as error:
                raise RuntimeError(f"local checkpoint source changed after admission: {name}") from error

    def finish(self, *, keep_transport=False):
        self.validate_local_files()
        total = {field: sum(stats[field] for _, stats in [*self.channel_stats, (self.channel, self.control_stats)])
                 for field in self.stats}
        if total != self.stats:
            raise ValueError("checkpoint stream accounting differs from its aggregate")
        for channel, stats in [*self.channel_stats, (self.channel, self.control_stats)]:
            channel.send("finished", stats=stats)
            message, _ = channel.receive("finished")
            if message["stats"] != stats:
                raise ValueError("checkpoint completion accounting differs")
        self.finished = True
        if not keep_transport:
            self.close_transport()

    def close_transport(self):
        while self.fabric_connections:
            self.fabric_connections.pop().close()

    def report(self):
        seconds = 0 if self.read_started is None else self.read_finished - self.read_started
        local_seconds = (0 if self.local_read_started is None or self.local_read_finished is None
                         else self.local_read_finished - self.local_read_started)
        local_bytes = self.local_stats["payload_bytes"]
        return dict(
            self.stats,
            transport="fabric-tcp" if self.channels is not None else "rendezvous-tcp",
            streams=self.streams,
            payload_seconds=seconds,
            payload_gbps=self.stats["payload_bytes"] * 8 / seconds / 1e9 if seconds else 0,
            local_checkpoint=self.local_checkpoint,
            local_files_admitted=len(self.local_files),
            local_files_total=self.local_files_total,
            local_payload_bytes=local_bytes,
            local_requests=self.local_stats["requests"],
            local_payload_seconds=local_seconds,
            local_payload_gbps=local_bytes * 8 / local_seconds / 1e9 if local_seconds else 0,
        )

    def abort_reads(self):
        """Wake all concurrent reads before their owners release transfer buffers."""
        connections = ([channel.connection for channel, _ in self.channel_stats] if self.channels is not None
                       else [self.channel.connection])
        for connection in connections:
            try:
                connection.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass

    def close(self):
        while getattr(self, "fabric_connections", []):
            self.fabric_connections.pop().close()
        self.temporary.cleanup()


def source_for(path):
    """Resolve only the active owner's paths; marked directories require that owner."""
    path = Path(path).resolve()
    owner = _OWNER.get()
    if owner is not None and path.is_relative_to(owner.snapshot):
        return owner
    for parent in (path, *path.parents):
        if (parent / MARKER).is_file():
            raise RuntimeError("remote checkpoint access requires its active source owner")
    return None


def source_size(path):
    owner = source_for(path)
    return Path(path).stat().st_size if owner is None else owner.files[owner.name(path)]["bytes"]


def tensor_dtype(name):
    import torch

    names = {"BOOL": "bool", "U8": "uint8", "I8": "int8", "I16": "int16", "I32": "int32",
             "I64": "int64", "U16": "uint16", "U32": "uint32", "U64": "uint64", "F16": "float16",
             "BF16": "bfloat16", "F32": "float32", "F64": "float64", "F8_E4M3": "float8_e4m3fn",
             "F8_E5M2": "float8_e5m2", "F8_E8M0": "float8_e8m0fnu"}
    return getattr(torch, names[name])


def read_small_tensor(manifest, name, *, limit):
    """Read a declared remote CPU scalar without opening a nonexistent tensor file."""
    import torch

    source = source_for(manifest.snapshot)
    if source is None:
        raise ValueError("remote scalar reads require an owned source")
    tensor = manifest.tensors[name]
    if tensor.nbytes > min(limit, BLOCK_BYTES):
        raise ValueError("remote scalar exceeds its declared read budget")
    if not tensor.nbytes:
        return torch.empty(tensor.shape, dtype=tensor_dtype(tensor.dtype), device="cpu")
    content = bytearray(source.read(source.name(manifest.snapshot / tensor.shard), tensor.offset, tensor.nbytes))
    return torch.frombuffer(content, dtype=tensor_dtype(tensor.dtype)).reshape(tensor.shape)
