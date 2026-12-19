#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Build, GPG-sign, and verify a multi-architecture APT repository from `.deb` files.

Uses only the Python standard library for `.deb` inspection, RFC-2822 index
generation, and checksum verification, invoking `gpg` / `gpgv` for OpenPGP
signing and cryptographic verification.
"""

from __future__ import annotations

import argparse
import bz2
from dataclasses import dataclass
from datetime import datetime, timezone
from email.utils import formatdate, parsedate_to_datetime
import gzip
import hashlib
import io
import lzma
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
import zlib

AR_MAGIC = b"!<arch>\n"
MAX_CONTROL_BYTES = 1024 * 1024
MAX_CONTROL_ARCHIVE_BYTES = 8 * 1024 * 1024
MAX_CONTROL_MEMBERS = 64
MAX_INDEX_BYTES = 64 * 1024 * 1024

DEBIAN_PACKAGE_RE = re.compile(r"^[a-z0-9][a-z0-9+.-]+$")
DEBIAN_VERSION_RE = re.compile(r"^[0-9][A-Za-z0-9.+:~-]*$")
DEBIAN_ARCH_RE = re.compile(r"^[a-z0-9][a-z0-9-]*$")
SAFE_TOKEN_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
CONTROL_KEY_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9-]*$")

DEFAULT_ARCHITECTURES = ("amd64", "arm64")
HASH_ALGORITHMS = (
    ("MD5Sum", "MD5sum", "md5"),
    ("SHA1", "SHA1", "sha1"),
    ("SHA256", "SHA256", "sha256"),
    ("SHA512", "SHA512", "sha512"),
)


class AptRepoError(ValueError):
    """Raised when an input package, repository layout, or signature is invalid."""


@dataclass(frozen=True)
class FileHashes:
    size: int
    md5: str
    sha1: str
    sha256: str
    sha512: str

    def by_release_header(self, header: str) -> str:
        mapping = {
            "MD5Sum": self.md5,
            "SHA1": self.sha1,
            "SHA256": self.sha256,
            "SHA512": self.sha512,
        }
        return mapping[header]


@dataclass(frozen=True)
class DebPackage:
    source_path: Path
    pool_relpath: str
    package: str
    version: str
    architecture: str
    control_fields: tuple[tuple[str, str], ...]
    hashes: FileHashes


def _validate_single_line(label: str, value: str) -> str:
    if (
        not value
        or "\n" in value
        or "\r" in value
        or "\x00" in value
        or value != value.rstrip(" \t")
    ):
        raise AptRepoError(
            f"{label} must be a non-empty single line without trailing whitespace"
        )
    return value


def _validate_token(label: str, value: str) -> str:
    if not SAFE_TOKEN_RE.fullmatch(value) or value in (".", ".."):
        raise AptRepoError(f"invalid {label}: {value!r}")
    return value


def _hash_bytes(data: bytes) -> FileHashes:
    return FileHashes(
        size=len(data),
        md5=hashlib.md5(data).hexdigest(),
        sha1=hashlib.sha1(data).hexdigest(),
        sha256=hashlib.sha256(data).hexdigest(),
        sha512=hashlib.sha512(data).hexdigest(),
    )


def _copy_and_sha256(src: Path, dst: Path) -> str:
    hasher = hashlib.sha256()
    with src.open("rb") as fin, dst.open("wb") as fout:
        while True:
            chunk = fin.read(1024 * 1024)
            if not chunk:
                break
            hasher.update(chunk)
            fout.write(chunk)
    return hasher.hexdigest()


def _hash_file(path: Path) -> FileHashes:
    md5 = hashlib.md5()
    sha1 = hashlib.sha1()
    sha256 = hashlib.sha256()
    sha512 = hashlib.sha512()
    size = 0
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            size += len(chunk)
            md5.update(chunk)
            sha1.update(chunk)
            sha256.update(chunk)
            sha512.update(chunk)
    return FileHashes(
        size=size,
        md5=md5.hexdigest(),
        sha1=sha1.hexdigest(),
        sha256=sha256.hexdigest(),
        sha512=sha512.hexdigest(),
    )


def _reject_path_symlink(path: Path, *, label: str) -> None:
    if path.is_symlink():
        raise AptRepoError(f"refusing symlink for {label}: {path}")


def _safe_under(root: Path, relpath: str) -> Path:
    if not relpath or relpath.startswith("/") or "\\" in relpath or "\x00" in relpath:
        raise AptRepoError(f"unsafe relative path: {relpath!r}")
    parts = Path(relpath).parts
    if not parts or any(part in ("", ".", "..") for part in parts):
        raise AptRepoError(f"unsafe relative path: {relpath!r}")
    if root.is_symlink():
        raise AptRepoError(f"refusing symlink repository root: {root}")
    cur = root
    for part in parts:
        cur = cur / part
        if cur.is_symlink():
            raise AptRepoError(f"refusing symlink in repository: {relpath!r}")
    root_resolved = root.resolve()
    resolved = cur.resolve()
    try:
        resolved.relative_to(root_resolved)
    except ValueError as exc:
        raise AptRepoError(f"path escapes repository root: {relpath!r}") from exc
    return cur


def _decompress_bounded(data: bytes, *, fmt: str, source: str, limit: int = MAX_INDEX_BYTES) -> bytes:
    chunks: list[bytes] = []
    total = 0
    try:
        if fmt == "gz":
            stream = gzip.GzipFile(fileobj=io.BytesIO(data), mode="rb")
        elif fmt == "xz":
            stream = lzma.LZMAFile(io.BytesIO(data), mode="rb")
        else:
            raise AptRepoError(f"unsupported index compression {fmt!r}")
        with stream as fh:
            while True:
                chunk = fh.read(64 * 1024)
                if not chunk:
                    break
                total += len(chunk)
                if total > limit:
                    raise AptRepoError(f"{source}: decompressed size exceeds {limit} bytes")
                chunks.append(chunk)
    except (OSError, EOFError, lzma.LZMAError, zlib.error) as exc:
        raise AptRepoError(f"{source}: failed to decompress {fmt}: {exc}") from exc
    return b"".join(chunks)


def _parse_deb822_stanza(text: str, *, source: str) -> list[tuple[str, str]]:
    """Parse one RFC-2822 / Deb822 control stanza, rejecting injection and malformed lines."""
    if "\x00" in text:
        raise AptRepoError(f"{source}: embedded NUL byte in control stanza")
    normalized = text.replace("\r\n", "\n")
    if "\r" in normalized:
        raise AptRepoError(f"{source}: bare carriage return in control stanza")
    stripped = normalized.strip("\n")
    if not stripped:
        raise AptRepoError(f"{source}: empty control stanza")
    fields: list[tuple[str, str]] = []
    seen_lower: set[str] = set()
    for line in stripped.split("\n"):
        if not line:
            raise AptRepoError(f"{source}: unexpected blank line inside control stanza")
        if line[0] in (" ", "\t"):
            if not fields:
                raise AptRepoError(f"{source}: continuation line before any field")
            if not line.strip():
                raise AptRepoError(f"{source}: whitespace-only continuation line (use ' .')")
            key, value = fields[-1]
            fields[-1] = (key, f"{value}\n{line}")
            continue
        if ":" not in line:
            raise AptRepoError(f"{source}: malformed control line: {line!r}")
        key, raw_val = line.split(":", 1)
        if not CONTROL_KEY_RE.fullmatch(key):
            raise AptRepoError(f"{source}: invalid control field name: {key!r}")
        low = key.lower()
        if low in seen_lower:
            raise AptRepoError(f"{source}: duplicate control field: {key!r}")
        seen_lower.add(low)
        fields.append((key, raw_val.strip()))
    return fields


def _read_ar_members(path: Path) -> dict[str, bytes]:
    """Read required members from a Debian `.deb` Unix `ar` archive with strict layout checks."""
    _reject_path_symlink(path, label="package input")
    if not path.is_file():
        raise AptRepoError(f"package input is not a regular file: {path}")
    file_size = path.stat().st_size
    members: dict[str, bytes] = {}
    seen_names: set[str] = set()
    control_count = 0
    data_count = 0
    member_index = 0
    with path.open("rb") as fh:
        magic = fh.read(len(AR_MAGIC))
        if magic != AR_MAGIC:
            raise AptRepoError(f"{path}: not a Debian ar archive")
        offset = len(AR_MAGIC)
        while offset < file_size:
            header = fh.read(60)
            if len(header) != 60:
                raise AptRepoError(f"{path}: truncated ar member header")
            if header[58:60] != b"`\n":
                raise AptRepoError(f"{path}: invalid ar header trailer")
            try:
                raw_name = header[0:16].decode("ascii", errors="strict").rstrip(" ")
                size_text = header[48:58].decode("ascii", errors="strict").strip()
            except UnicodeDecodeError as exc:
                raise AptRepoError(f"{path}: non-ASCII ar member header") from exc
            name = raw_name[:-1] if raw_name.endswith("/") else raw_name
            if member_index == 0 and name != "debian-binary":
                raise AptRepoError(f"{path}: first ar member must be debian-binary, got {name!r}")
            if name in seen_names:
                raise AptRepoError(f"{path}: duplicate ar member {name!r}")
            seen_names.add(name)
            try:
                member_size = int(size_text)
            except ValueError as exc:
                raise AptRepoError(f"{path}: invalid ar member size {size_text!r}") from exc
            if member_size < 0 or offset + 60 + member_size > file_size:
                raise AptRepoError(f"{path}: ar member {name!r} exceeds file bounds")
            if name == "debian-binary":
                if member_size > 64:
                    raise AptRepoError(f"{path}: debian-binary member exceeds 64 bytes")
                members[name] = fh.read(member_size)
            elif name.startswith("control.tar"):
                control_count += 1
                if control_count > 1:
                    raise AptRepoError(f"{path}: multiple control.tar.* members in archive")
                if member_size > MAX_CONTROL_ARCHIVE_BYTES:
                    raise AptRepoError(f"{path}: control archive {name!r} exceeds size limit")
                members[name] = fh.read(member_size)
            elif name.startswith("data.tar"):
                data_count += 1
                if data_count > 1:
                    raise AptRepoError(f"{path}: multiple data.tar.* members in archive")
                fh.seek(member_size, os.SEEK_CUR)
            else:
                fh.seek(member_size, os.SEEK_CUR)
            offset += 60 + member_size
            if member_size % 2 == 1:
                pad = fh.read(1)
                if len(pad) != 1:
                    raise AptRepoError(f"{path}: missing ar padding byte after {name!r}")
                offset += 1
            member_index += 1
    if control_count != 1:
        raise AptRepoError(f"{path}: missing control.tar.* member")
    if data_count != 1:
        raise AptRepoError(f"{path}: missing data.tar.* member")
    return members


class _BoundedReader:
    """Wrap a binary stream and fail closed if total bytes read exceed a limit."""

    def __init__(self, stream, limit: int, path: Path) -> None:
        self._stream = stream
        self._limit = limit
        self._read = 0
        self._path = path

    def read(self, size: int = -1) -> bytes:
        remaining = self._limit - self._read
        if remaining < 0:
            raise AptRepoError(
                f"{self._path}: decompressed control archive exceeds {MAX_CONTROL_ARCHIVE_BYTES} bytes"
            )
        max_chunk = remaining + 1
        to_read = max_chunk if (size is None or size < 0 or size > max_chunk) else size
        chunk = self._stream.read(to_read)
        if not chunk:
            return chunk
        self._read += len(chunk)
        if self._read > self._limit:
            raise AptRepoError(
                f"{self._path}: decompressed control archive exceeds {MAX_CONTROL_ARCHIVE_BYTES} bytes"
            )
        return chunk


def _extract_control_from_tar_stream(stream, *, mode: str, path: Path) -> bytes:
    control_bytes: bytes | None = None
    member_count = 0
    cumulative_bytes = 0
    try:
        with tarfile.open(fileobj=stream, mode=mode) as tf:
            while True:
                member = tf.next()
                if member is None:
                    break
                member_count += 1
                if member_count > MAX_CONTROL_MEMBERS:
                    raise AptRepoError(
                        f"{path}: control archive exceeds {MAX_CONTROL_MEMBERS} members"
                    )
                if member.size < 0:
                    raise AptRepoError(f"{path}: negative tar member size")
                cumulative_bytes += member.size
                if cumulative_bytes > MAX_CONTROL_ARCHIVE_BYTES:
                    raise AptRepoError(
                        f"{path}: decompressed control archive exceeds {MAX_CONTROL_ARCHIVE_BYTES} bytes"
                    )
                if member.name in ("control", "./control"):
                    if not member.isfile():
                        raise AptRepoError(f"{path}: control entry is not a regular file")
                    if control_bytes is not None:
                        raise AptRepoError(f"{path}: duplicate control entry in control archive")
                    if member.size > MAX_CONTROL_BYTES:
                        raise AptRepoError(f"{path}: control file exceeds {MAX_CONTROL_BYTES} bytes")
                    extracted = tf.extractfile(member)
                    if extracted is None:
                        raise AptRepoError(f"{path}: unable to read control file from archive")
                    control_bytes = extracted.read(MAX_CONTROL_BYTES + 1)
                    if len(control_bytes) > MAX_CONTROL_BYTES:
                        raise AptRepoError(f"{path}: control file exceeds {MAX_CONTROL_BYTES} bytes")
        while stream.read(65536):
            pass
    except AptRepoError:
        raise
    except (tarfile.TarError, OSError, EOFError, lzma.LZMAError, zlib.error) as exc:
        raise AptRepoError(f"{path}: failed to read control archive: {exc}") from exc

    if control_bytes is None:
        raise AptRepoError(f"{path}: control archive lacks a control file")
    return control_bytes


def _extract_control_from_tar(tar_bytes: bytes, *, compression: str, path: Path) -> bytes:
    # Allow tar framing overhead above MAX_CONTROL_ARCHIVE_BYTES while bounding all decompressed bytes
    # BEFORE tarfile parses headers (preventing oversized PAX/extended-header memory exhaustion).
    stream_limit = MAX_CONTROL_ARCHIVE_BYTES + (MAX_CONTROL_MEMBERS + 4) * 4096
    if compression == ".zst":
        dpkg_deb = shutil.which("dpkg-deb")
        if dpkg_deb is None:
            raise AptRepoError(
                f"{path}: control.tar.zst requires dpkg-deb on PATH to inspect"
            )
        with tempfile.TemporaryFile() as err_file:
            proc = subprocess.Popen(
                [dpkg_deb, "--ctrl-tarfile", "--", str(path)],
                stdout=subprocess.PIPE,
                stderr=err_file,
            )
            assert proc.stdout is not None
            try:
                bounded = _BoundedReader(proc.stdout, stream_limit, path)
                control_bytes = _extract_control_from_tar_stream(bounded, mode="r|", path=path)
                # Drain any remaining tar EOF blocks up to the stream limit before wait().
                while bounded.read(65536):
                    pass
            except BaseException:
                proc.kill()
                proc.stdout.close()
                proc.wait()
                raise
            proc.stdout.close()
            rc = proc.wait()
            if rc != 0:
                err_file.seek(0)
                err = err_file.read(8192).decode("utf-8", errors="replace").strip()
                raise AptRepoError(f"{path}: dpkg-deb --ctrl-tarfile failed: {err}")
        return control_bytes

    raw_buf = io.BytesIO(tar_bytes)
    if compression == "":
        return _extract_control_from_tar_stream(
            _BoundedReader(raw_buf, stream_limit, path), mode="r|", path=path
        )
    opener_map = {
        ".gz": lambda b: gzip.GzipFile(fileobj=b, mode="rb"),
        ".xz": lambda b: lzma.LZMAFile(b, mode="rb"),
        ".bz2": lambda b: bz2.BZ2File(b, mode="rb"),
    }
    opener = opener_map.get(compression)
    if opener is None:
        raise AptRepoError(f"{path}: unsupported control archive compression {compression!r}")
    try:
        with opener(raw_buf) as decompressed:
            return _extract_control_from_tar_stream(
                _BoundedReader(decompressed, stream_limit, path), mode="r|", path=path
            )
    except AptRepoError:
        raise
    except (OSError, EOFError, lzma.LZMAError, zlib.error) as exc:
        raise AptRepoError(f"{path}: failed to read control archive: {exc}") from exc


def read_deb_control(path: Path) -> list[tuple[str, str]]:
    """Inspect a `.deb` archive and return its validated `DEBIAN/control` fields."""
    members = _read_ar_members(path)
    debian_binary = members.get("debian-binary")
    if debian_binary is None or debian_binary != b"2.0\n":
        raise AptRepoError(f"{path}: missing or unsupported debian-binary header (expected 2.0)")
    control_member = next((name for name in members if name.startswith("control.tar")), None)
    if control_member is None:
        raise AptRepoError(f"{path}: missing control.tar.* member")
    compression = control_member.removeprefix("control.tar")
    raw_control = _extract_control_from_tar(
        members[control_member], compression=compression, path=path
    )
    if len(raw_control) > MAX_CONTROL_BYTES:
        raise AptRepoError(f"{path}: control file exceeds {MAX_CONTROL_BYTES} bytes")
    try:
        control_text = raw_control.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise AptRepoError(f"{path}: control file is not valid UTF-8") from exc
    fields = _parse_deb822_stanza(control_text, source=str(path))
    by_lower = {k.lower(): v for k, v in fields}
    for required in ("package", "version", "architecture", "description"):
        if not by_lower.get(required):
            raise AptRepoError(f"{path}: control file missing required field {required!r}")
    pkg = by_lower["package"]
    ver = by_lower["version"]
    arch = by_lower["architecture"]
    if not DEBIAN_PACKAGE_RE.fullmatch(pkg):
        raise AptRepoError(f"{path}: invalid Debian Package name {pkg!r}")
    if not DEBIAN_VERSION_RE.fullmatch(ver):
        raise AptRepoError(f"{path}: invalid Debian Version {ver!r}")
    if not DEBIAN_ARCH_RE.fullmatch(arch):
        raise AptRepoError(f"{path}: invalid Debian Architecture {arch!r}")
    forbidden_in_control = {"filename", "size", "md5sum", "sha1", "sha256", "sha512"}
    for key, _ in fields:
        if key.lower() in forbidden_in_control:
            raise AptRepoError(f"{path}: control file must not declare index field {key!r}")
    return fields


def pool_relpath_for(component: str, package: str, version: str, architecture: str) -> str:
    prefix = package[:4] if package.startswith("lib") and len(package) >= 4 else package[0]
    # Debian pool filenames omit any leading epoch (`epoch:upstream-rev` -> `upstream-rev`).
    filename_version = version.split(":", 1)[1] if ":" in version else version
    filename = f"{package}_{filename_version}_{architecture}.deb"
    return f"pool/{component}/{prefix}/{package}/{filename}"


def inspect_deb(path: Path, *, component: str) -> DebPackage:
    fields = read_deb_control(path)
    by_lower = {k.lower(): v for k, v in fields}
    pkg = by_lower["package"]
    ver = by_lower["version"]
    arch = by_lower["architecture"]
    hashes = _hash_file(path)
    return DebPackage(
        source_path=path,
        pool_relpath=pool_relpath_for(component, pkg, ver, arch),
        package=pkg,
        version=ver,
        architecture=arch,
        control_fields=tuple(fields),
        hashes=hashes,
    )


def _format_package_stanza(deb: DebPackage) -> str:
    lines: list[str] = []
    description_entry: tuple[str, str] | None = None
    for key, value in deb.control_fields:
        if key.lower() == "description":
            description_entry = (key, value)
            continue
        lines.append(f"{key}: {value}")
    lines.append(f"Filename: {deb.pool_relpath}")
    lines.append(f"Size: {deb.hashes.size}")
    lines.append(f"MD5sum: {deb.hashes.md5}")
    lines.append(f"SHA1: {deb.hashes.sha1}")
    lines.append(f"SHA256: {deb.hashes.sha256}")
    lines.append(f"SHA512: {deb.hashes.sha512}")
    if description_entry is not None:
        lines.append(f"{description_entry[0]}: {description_entry[1]}")
    return "\n".join(lines) + "\n"


def _gzip_deterministic(data: bytes, *, mtime: int) -> bytes:
    buf = io.BytesIO()
    with gzip.GzipFile(filename="", mode="wb", fileobj=buf, compresslevel=9, mtime=mtime) as gz:
        gz.write(data)
    return buf.getvalue()


def _kill_gpg_agent(homedir: Path) -> None:
    gpgconf = shutil.which("gpgconf")
    if gpgconf is None:
        return
    subprocess.run(
        [gpgconf, "--homedir", str(homedir), "--kill", "gpg-agent"],
        capture_output=True,
        check=False,
    )


def _run_gpg(
    args: list[str],
    *,
    homedir: Path | None,
    passphrase: str | None = None,
    scrub_env_vars: tuple[str, ...] = (),
) -> subprocess.CompletedProcess[bytes]:
    gpg_bin = shutil.which("gpg")
    if gpg_bin is None:
        raise AptRepoError("gpg is required for signing APT repositories")
    cmd = [gpg_bin, "--batch", "--yes", "--no-tty"]
    env = os.environ.copy()
    for var in (*scrub_env_vars, "APT_GPG_PASSPHRASE", "APT_GPG_PRIVATE_KEY"):
        env.pop(var, None)
    if homedir is not None:
        cmd.extend(["--homedir", str(homedir)])
        env["GNUPGHOME"] = str(homedir)
    pass_fds: tuple[int, ...] = ()
    read_fd: int | None = None
    if passphrase is not None:
        encoded = passphrase.encode("utf-8")
        if len(encoded) > 4096:
            raise AptRepoError("GPG passphrase exceeds 4096 bytes")
        read_fd, write_fd = os.pipe()
        os.set_inheritable(read_fd, True)
        try:
            with os.fdopen(write_fd, "wb") as wf:
                wf.write(encoded)
        except Exception:
            os.close(read_fd)
            raise
        cmd.extend(["--pinentry-mode", "loopback", "--passphrase-fd", str(read_fd)])
        pass_fds = (read_fd,)
    cmd.extend(args)
    try:
        proc = subprocess.run(
            cmd,
            env=env,
            capture_output=True,
            check=False,
            pass_fds=pass_fds,
        )
    finally:
        if read_fd is not None:
            os.close(read_fd)
    if proc.returncode != 0:
        err = proc.stderr.decode("utf-8", errors="replace").strip()
        raise AptRepoError(f"gpg command failed ({' '.join(args[:4])}): {err}")
    return proc


def _resolve_secret_key_fingerprint(homedir: Path | None, explicit_key: str | None) -> str:
    args = ["--with-colons", "--list-secret-keys"]
    if explicit_key:
        args.extend(["--", explicit_key])
    proc = _run_gpg(args, homedir=homedir)
    fingerprints: list[str] = []
    in_sec = False
    for line in proc.stdout.decode("utf-8", errors="replace").splitlines():
        parts = line.split(":")
        tag = parts[0]
        if tag == "sec":
            in_sec = True
        elif tag == "fpr" and in_sec and len(parts) > 9 and parts[9]:
            fingerprints.append(parts[9])
            in_sec = False
        elif tag in ("ssb", "pub", "sub"):
            in_sec = False
    if not fingerprints:
        raise AptRepoError(
            f"no GPG secret key found for {explicit_key or 'default keyring'}"
        )
    if len(fingerprints) > 1:
        if explicit_key:
            raise AptRepoError(
                f"multiple GPG secret keys matched {explicit_key!r}; specify an unambiguous key fingerprint"
            )
        raise AptRepoError(
            "multiple GPG secret keys found; specify --gpg-key explicitly"
        )
    return fingerprints[0]


class _SigningSession:
    """Manages an optional ephemeral `GNUPGHOME` and ensures `gpg-agent` shutdown on exit."""

    def __init__(
        self,
        *,
        gpg_key: str | None,
        gpg_homedir: Path | None,
        gpg_private_key_file: Path | None,
        passphrase: str | None,
        scrub_env_vars: tuple[str, ...] = (),
    ) -> None:
        self._gpg_key = gpg_key
        self._gpg_homedir = gpg_homedir
        self._gpg_private_key_file = gpg_private_key_file
        self._passphrase = passphrase
        self._scrub_env_vars = scrub_env_vars
        self._temp_home: tempfile.TemporaryDirectory[str] | None = None
        self.active_home: Path | None = None
        self.fingerprint: str = ""

    def __enter__(self) -> _SigningSession:
        if self._gpg_private_key_file is not None:
            _reject_path_symlink(self._gpg_private_key_file, label="GPG private key file")
            if not self._gpg_private_key_file.is_file():
                raise AptRepoError(
                    f"GPG private key file does not exist: {self._gpg_private_key_file}"
                )
            # Keep GNUPGHOME short so S.gpg-agent stays well under Linux's 108-byte AF_UNIX limit.
            gpg_tmp_base = (
                "/tmp" if len(tempfile.gettempdir()) > 60 and Path("/tmp").is_dir() else None
            )
            self._temp_home = tempfile.TemporaryDirectory(
                prefix="flare-apt-gpg-", dir=gpg_tmp_base
            )
        try:
            if self._temp_home is not None:
                os.chmod(self._temp_home.name, 0o700)
                self.active_home = Path(self._temp_home.name)
                _run_gpg(
                    ["--import", "--", str(self._gpg_private_key_file)],
                    homedir=self.active_home,
                    passphrase=self._passphrase,
                    scrub_env_vars=self._scrub_env_vars,
                )
            else:
                self.active_home = self._gpg_homedir

            self.fingerprint = _resolve_secret_key_fingerprint(self.active_home, self._gpg_key)
        except BaseException:
            self.__exit__(None, None, None)
            raise
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        temp_home = self._temp_home
        self._temp_home = None
        if temp_home is not None:
            _kill_gpg_agent(Path(temp_home.name))
            temp_home.cleanup()

    def export_public_keyring(self, dest_gpg: Path, *, dest_asc: Path | None = None) -> None:
        _run_gpg(
            ["--export", "--output", str(dest_gpg), "--", self.fingerprint],
            homedir=self.active_home,
            scrub_env_vars=self._scrub_env_vars,
        )
        if not dest_gpg.is_file() or dest_gpg.stat().st_size == 0:
            raise AptRepoError(f"signing produced empty artifact: {dest_gpg.name}")
        os.chmod(dest_gpg, 0o644)
        if dest_asc is not None:
            _run_gpg(
                ["--armor", "--export", "--output", str(dest_asc), "--", self.fingerprint],
                homedir=self.active_home,
                scrub_env_vars=self._scrub_env_vars,
            )
            if not dest_asc.is_file() or dest_asc.stat().st_size == 0:
                raise AptRepoError(f"signing produced empty artifact: {dest_asc.name}")
            os.chmod(dest_asc, 0o644)

    def sign_release(self, release_path: Path, repo_root: Path, keyring_name: str) -> None:
        release_gpg = release_path.parent / "Release.gpg"
        inrelease = release_path.parent / "InRelease"
        _run_gpg(
            [
                "--local-user",
                self.fingerprint,
                "--digest-algo",
                "SHA256",
                "--armor",
                "--detach-sign",
                "--output",
                str(release_gpg),
                "--",
                str(release_path),
            ],
            homedir=self.active_home,
            passphrase=self._passphrase,
            scrub_env_vars=self._scrub_env_vars,
        )
        _run_gpg(
            [
                "--local-user",
                self.fingerprint,
                "--digest-algo",
                "SHA256",
                "--clearsign",
                "--output",
                str(inrelease),
                "--",
                str(release_path),
            ],
            homedir=self.active_home,
            passphrase=self._passphrase,
            scrub_env_vars=self._scrub_env_vars,
        )
        for produced in (release_gpg, inrelease):
            if not produced.is_file() or produced.stat().st_size == 0:
                raise AptRepoError(f"signing produced empty artifact: {produced.name}")
            os.chmod(produced, 0o644)
        self.export_public_keyring(
            repo_root / f"{keyring_name}.gpg",
            dest_asc=repo_root / f"{keyring_name}.asc",
        )


def _collect_existing_debs(
    existing: Path,
    *,
    suite: str,
    component: str,
    keyring: Path | None,
    allow_unsigned: bool,
    keyring_name: str,
) -> list[DebPackage]:
    """Authenticate an existing APT repository and return its verified pool packages."""
    _reject_path_symlink(existing, label="--existing directory")
    if not existing.exists():
        raise AptRepoError(f"--existing directory does not exist: {existing}")
    if not existing.is_dir():
        raise AptRepoError(f"--existing is not a directory: {existing}")
    # Allow re-signing a previously expired repo while still verifying all signatures and digests.
    summary = verify_repo(
        existing,
        suite=suite,
        component=component,
        keyring=keyring,
        allow_unsigned=allow_unsigned,
        keyring_name=keyring_name,
        check_expiry=False,
    )
    verified_meta: dict[str, tuple[FileHashes, tuple[tuple[str, str], ...]]] = summary[
        "verified_pool_meta"
    ]  # type: ignore[assignment]
    packages: list[DebPackage] = []
    for rel, (hashes, control_fields) in sorted(verified_meta.items()):
        deb_path = _safe_under(existing, rel)
        field_map = {k.lower(): v for k, v in control_fields}
        package = field_map["package"]
        version = field_map["version"]
        arch = field_map["architecture"]
        pool_relpath = pool_relpath_for(component, package, version, arch)
        packages.append(
            DebPackage(
                source_path=deb_path,
                pool_relpath=pool_relpath,
                package=package,
                version=version,
                architecture=arch,
                control_fields=control_fields,
                hashes=hashes,
            )
        )
    return packages


def _raise_walk_error(exc: OSError) -> None:
    raise AptRepoError(
        f"failed to inspect output directory {exc.filename}: {exc.strerror}"
    ) from exc


def _validate_replaceable_output_dir(
    output_target: Path,
    *,
    suite: str,
    component: str,
    keyring_name: str,
) -> None:
    """Fail closed if a non-empty --output directory has unowned files, wrong types, or symlinks."""
    allowed_dirs = {"dists", "pool"}
    allowed_files = {f"{keyring_name}.gpg", f"{keyring_name}.asc"}
    entries = sorted(output_target.iterdir(), key=lambda entry: entry.name)
    if not entries:
        return

    for entry in entries:
        if entry.is_symlink():
            raise AptRepoError(
                f"--output directory {output_target} contains symlink {entry.name}; "
                "refusing to overwrite"
            )
        if entry.name in allowed_dirs:
            if not entry.is_dir():
                raise AptRepoError(
                    f"--output directory {output_target} entry {entry.name} is not a directory; "
                    "refusing to overwrite"
                )
        elif entry.name in allowed_files:
            if not entry.is_file():
                raise AptRepoError(
                    f"--output directory {output_target} entry {entry.name} is not a regular file; "
                    "refusing to overwrite"
                )
        else:
            raise AptRepoError(
                f"--output directory {output_target} is non-empty and contains unrelated entry "
                f"({entry.name}); refusing to overwrite"
            )

    dists_root = output_target / "dists"
    release_marker = dists_root / suite / "Release"
    if not dists_root.is_dir() or release_marker.is_symlink() or not release_marker.is_file():
        raise AptRepoError(
            f"--output directory {output_target} is non-empty and lacks "
            f"dists/{suite}/Release; refusing to overwrite"
        )

    allowed_suite_files = {"Release", "Release.gpg", "InRelease"}
    allowed_arch_files = {"Packages", "Packages.gz", "Packages.xz", "Release"}
    packages_files: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(
        dists_root, onerror=_raise_walk_error, followlinks=False
    ):
        dp = Path(dirpath)
        for dname in dirnames:
            dpath = dp / dname
            rel_parts = dpath.relative_to(dists_root).parts
            rel_dists = "/".join(rel_parts)
            if dpath.is_symlink():
                raise AptRepoError(
                    f"--output directory {output_target} contains symlink "
                    f"dists/{rel_dists}; refusing to overwrite"
                )
            allowed_dir = (
                (len(rel_parts) == 1 and rel_parts[0] == suite)
                or (len(rel_parts) == 2 and rel_parts[0] == suite and rel_parts[1] == component)
                or (
                    len(rel_parts) == 3
                    and rel_parts[0] == suite
                    and rel_parts[1] == component
                    and rel_parts[2].startswith("binary-")
                    and bool(DEBIAN_ARCH_RE.fullmatch(rel_parts[2].removeprefix("binary-")))
                )
            )
            if not allowed_dir:
                raise AptRepoError(
                    f"--output directory {output_target} contains unrelated directory "
                    f"dists/{rel_dists}; refusing to overwrite"
                )
        for fname in filenames:
            fpath = dp / fname
            rel_parts = fpath.relative_to(dists_root).parts
            rel_dists = "/".join(rel_parts)
            if fpath.is_symlink() or not fpath.is_file():
                raise AptRepoError(
                    f"--output directory {output_target} contains non-regular file "
                    f"dists/{rel_dists}; refusing to overwrite"
                )
            owned = (
                len(rel_parts) == 2
                and rel_parts[0] == suite
                and rel_parts[1] in allowed_suite_files
            ) or (
                len(rel_parts) == 4
                and rel_parts[0] == suite
                and rel_parts[1] == component
                and rel_parts[2].startswith("binary-")
                and bool(DEBIAN_ARCH_RE.fullmatch(rel_parts[2].removeprefix("binary-")))
                and rel_parts[3] in allowed_arch_files
            )
            if not owned:
                raise AptRepoError(
                    f"--output directory {output_target} contains unrelated file "
                    f"dists/{rel_dists}; refusing to overwrite"
                )
            if len(rel_parts) == 4 and rel_parts[3] == "Packages":
                packages_files.append(fpath)

    indexed_pool_relpaths: set[str] = set()
    for pkg_index in packages_files:
        try:
            text = pkg_index.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError) as exc:
            raise AptRepoError(
                f"--output directory {output_target} has unreadable index {pkg_index}; "
                "refusing to overwrite"
            ) from exc
        for stanza in _parse_packages_index(text, source=str(pkg_index)):
            filename = stanza.get("filename", "")
            if not filename:
                raise AptRepoError(
                    f"--output directory {output_target} index {pkg_index} has stanza without "
                    "Filename; refusing to overwrite"
                )
            rel_parts = Path(filename).parts
            if (
                len(rel_parts) < 3
                or rel_parts[0] != "pool"
                or rel_parts[1] != component
                or not filename.endswith(".deb")
                or ".." in rel_parts
            ):
                raise AptRepoError(
                    f"--output directory {output_target} index {pkg_index} references unexpected "
                    f"pool path {filename!r}; refusing to overwrite"
                )
            indexed_pool_relpaths.add(filename)

    pool_root = output_target / "pool"
    if pool_root.exists():
        for dirpath, dirnames, filenames in os.walk(
            pool_root, onerror=_raise_walk_error, followlinks=False
        ):
            dp = Path(dirpath)
            for dname in dirnames:
                dpath = dp / dname
                if dpath.is_symlink():
                    rel_pool = dpath.relative_to(pool_root).as_posix()
                    raise AptRepoError(
                        f"--output directory {output_target} contains symlink "
                        f"pool/{rel_pool}; refusing to overwrite"
                    )
            for fname in filenames:
                fpath = dp / fname
                rel_pool = f"pool/{fpath.relative_to(pool_root).as_posix()}"
                if fpath.is_symlink() or not fpath.is_file():
                    raise AptRepoError(
                        f"--output directory {output_target} contains non-regular file "
                        f"{rel_pool}; refusing to overwrite"
                    )
                if rel_pool not in indexed_pool_relpaths:
                    raise AptRepoError(
                        f"--output directory {output_target} contains unindexed or unrelated file "
                        f"{rel_pool}; refusing to overwrite"
                    )


def build_repo(
    deb_paths: list[Path],
    output: Path,
    *,
    existing: Path | None = None,
    suite: str = "noble",
    component: str = "main",
    architectures: tuple[str, ...] = DEFAULT_ARCHITECTURES,
    description: str = "Flare native inference server APT repository",
    source_date_epoch: int | None = None,
    valid_days: int | None = None,
    unsigned: bool = False,
    gpg_key: str | None = None,
    gpg_homedir: Path | None = None,
    gpg_private_key_file: Path | None = None,
    passphrase: str | None = None,
    scrub_env_vars: tuple[str, ...] = (),
    keyring_name: str = "flare-archive-keyring",
) -> Path:
    """Build (and optionally GPG-sign) a deterministic multi-arch APT repository."""
    origin = "Flare"
    label = "Flare"
    _validate_token("suite", suite)
    _validate_token("component", component)
    _validate_token("keyring name", keyring_name)
    _validate_single_line("description", description)

    if not architectures:
        raise AptRepoError("at least one architecture must be specified")
    clean_arches = tuple(dict.fromkeys(architectures))
    for arch in clean_arches:
        if not DEBIAN_ARCH_RE.fullmatch(arch) or arch == "all":
            raise AptRepoError(f"invalid binary architecture {arch!r}")

    if valid_days is not None and valid_days < 1:
        raise AptRepoError("--valid-days must be a positive integer")

    if gpg_private_key_file is not None and gpg_homedir is not None:
        raise AptRepoError("--gpg-private-key-file cannot be combined with --gpg-homedir")
    if not unsigned and gpg_key is None and gpg_private_key_file is None:
        raise AptRepoError(
            "signing requires --gpg-key or --gpg-private-key-file (or pass --unsigned explicitly)"
        )
    if unsigned and (
        gpg_key is not None or gpg_private_key_file is not None or gpg_homedir is not None
    ):
        raise AptRepoError("--unsigned cannot be combined with GPG signing options")

    output_abs = Path(os.path.abspath(output))
    if output_abs == output_abs.parent:
        raise AptRepoError(f"--output cannot be a filesystem root: {output}")
    _reject_path_symlink(output_abs, label="--output directory")
    if output_abs.exists() and not output_abs.is_dir():
        raise AptRepoError(f"--output exists and is not a directory: {output}")

    now_epoch = int(time.time())
    if source_date_epoch is None:
        env_epoch = os.environ.get("SOURCE_DATE_EPOCH")
        if env_epoch is not None:
            if not (env_epoch.isascii() and env_epoch.isdigit()):
                raise AptRepoError("SOURCE_DATE_EPOCH must be a non-negative ASCII integer")
            epoch = int(env_epoch)
        else:
            epoch = now_epoch
    else:
        if source_date_epoch < 0:
            raise AptRepoError("--source-date-epoch must be non-negative")
        epoch = source_date_epoch

    output_parent = output_abs.parent.resolve()
    output_parent.mkdir(parents=True, exist_ok=True)
    output_target = output_parent / output_abs.name
    _reject_path_symlink(output_target, label="--output directory")
    if output_target.exists():
        if not output_target.is_dir():
            raise AptRepoError(
                f"--output path {output_target} exists and is not a directory; refusing to overwrite"
            )
        _validate_replaceable_output_dir(
            output_target,
            suite=suite,
            component=component,
            keyring_name=keyring_name,
        )

    def _run_build(session: _SigningSession | None) -> Path:
        all_debs: list[DebPackage] = []
        if existing is not None:
            if unsigned:
                all_debs.extend(
                    _collect_existing_debs(
                        existing,
                        suite=suite,
                        component=component,
                        keyring=None,
                        allow_unsigned=True,
                        keyring_name=keyring_name,
                    )
                )
            else:
                assert session is not None
                with tempfile.TemporaryDirectory(prefix="flare-apt-pin-") as pin_dir:
                    # Authenticate the prior repo against the active signing key (never
                    # trusting whatever keyring file sits inside the existing repo).
                    pinned = Path(pin_dir) / "pinned.gpg"
                    session.export_public_keyring(pinned)
                    all_debs.extend(
                        _collect_existing_debs(
                            existing,
                            suite=suite,
                            component=component,
                            keyring=pinned,
                            allow_unsigned=False,
                            keyring_name=keyring_name,
                        )
                    )

        for raw_path in deb_paths:
            if raw_path.suffix != ".deb":
                raise AptRepoError(f"input file must end in .deb: {raw_path}")
            all_debs.append(inspect_deb(raw_path, component=component))

        if not all_debs:
            raise AptRepoError("at least one .deb package is required")

        by_identity: dict[tuple[str, str, str], DebPackage] = {}
        by_pool_path: dict[str, DebPackage] = {}
        for deb in all_debs:
            if deb.architecture != "all" and deb.architecture not in clean_arches:
                raise AptRepoError(
                    f"{deb.source_path}: architecture {deb.architecture!r} is not in configured "
                    f"architectures ({', '.join(clean_arches)})"
                )
            identity = (deb.package, deb.version, deb.architecture)
            prev = by_identity.get(identity)
            if prev is not None:
                if prev.hashes.sha256 != deb.hashes.sha256:
                    raise AptRepoError(
                        f"conflicting .deb files for {deb.package} {deb.version} ({deb.architecture}): "
                        f"{prev.source_path} vs {deb.source_path}"
                    )
                continue
            prev_pool = by_pool_path.get(deb.pool_relpath)
            if prev_pool is not None and prev_pool.hashes.sha256 != deb.hashes.sha256:
                raise AptRepoError(
                    f"conflicting pool destination {deb.pool_relpath}: "
                    f"{prev_pool.source_path} vs {deb.source_path}"
                )
            by_identity[identity] = deb
            by_pool_path[deb.pool_relpath] = deb

        packages = sorted(
            by_identity.values(),
            key=lambda d: (d.package, d.version, d.architecture, d.pool_relpath),
        )

        stage_str = tempfile.mkdtemp(
            dir=output_parent, prefix=f".{output_target.name}.apt-stage-"
        )
        stage = Path(stage_str)
        os.chmod(stage, 0o755)
        try:
            # 1. Populate pool/ (computing SHA-256 inline during copy to verify exact bytes)
            for deb in packages:
                dest = stage / deb.pool_relpath
                dest.parent.mkdir(parents=True, exist_ok=True)
                copied_sha256 = _copy_and_sha256(deb.source_path, dest)
                os.chmod(dest, 0o644)
                if copied_sha256 != deb.hashes.sha256:
                    raise AptRepoError(
                        f"staged copy digest changed during copy: {deb.source_path}"
                    )

            # 2. Emit per-architecture Packages, Packages.gz, Packages.xz, and component Release
            suite_dir = stage / "dists" / suite
            indexed_files: dict[str, FileHashes] = {}
            for arch in clean_arches:
                arch_dir = suite_dir / component / f"binary-{arch}"
                arch_dir.mkdir(parents=True, exist_ok=True)
                arch_pkgs = [p for p in packages if p.architecture in (arch, "all")]
                packages_text = "\n".join(_format_package_stanza(p) for p in arch_pkgs)
                packages_bytes = packages_text.encode("utf-8")
                gz_bytes = _gzip_deterministic(packages_bytes, mtime=epoch)
                xz_bytes = lzma.compress(packages_bytes, format=lzma.FORMAT_XZ, preset=6)
                comp_release_bytes = (
                    f"Archive: {suite}\n"
                    f"Component: {component}\n"
                    f"Origin: {origin}\n"
                    f"Label: {label}\n"
                    f"Architecture: {arch}\n"
                ).encode("utf-8")

                for filename, content in (
                    ("Packages", packages_bytes),
                    ("Packages.gz", gz_bytes),
                    ("Packages.xz", xz_bytes),
                    ("Release", comp_release_bytes),
                ):
                    target = arch_dir / filename
                    target.write_bytes(content)
                    os.chmod(target, 0o644)
                    rel = target.relative_to(suite_dir).as_posix()
                    indexed_files[rel] = _hash_bytes(content)

            # 3. Emit top-level dists/<suite>/Release
            date_rfc = formatdate(epoch, usegmt=True)
            release_lines = [
                f"Origin: {origin}",
                f"Label: {label}",
                f"Suite: {suite}",
                f"Codename: {suite}",
                f"Date: {date_rfc}",
            ]
            if valid_days is not None:
                # Base Valid-Until on signing/publication time (never shorter than valid_days
                # from now, and never before Date when a future epoch is supplied in tests).
                valid_base = max(epoch, int(time.time()))
                valid_rfc = formatdate(valid_base + valid_days * 86400, usegmt=True)
                release_lines.append(f"Valid-Until: {valid_rfc}")
            release_lines.extend(
                [
                    f"Architectures: {' '.join(clean_arches)}",
                    f"Components: {component}",
                    "Acquire-By-Hash: no",
                    f"Description: {description}",
                ]
            )
            sorted_rels = sorted(indexed_files)
            for release_header, _, _ in HASH_ALGORITHMS:
                release_lines.append(f"{release_header}:")
                for rel in sorted_rels:
                    hashes = indexed_files[rel]
                    digest = hashes.by_release_header(release_header)
                    release_lines.append(f" {digest} {hashes.size:>16d} {rel}")

            release_path = suite_dir / "Release"
            release_path.write_bytes(("\n".join(release_lines) + "\n").encode("utf-8"))
            os.chmod(release_path, 0o644)

            # 4. Sign Release and export public keyring
            if session is not None:
                session.sign_release(release_path, stage, keyring_name)

            # Normalize all directory modes under stage to 0755 so non-root consumers (`_apt`)
            # can traverse every pool/ and dists/ directory regardless of caller umask.
            for dirpath, _, _ in os.walk(stage):
                os.chmod(dirpath, 0o755)

            # 5. Self-verify staged repo BEFORE publishing into output
            verify_repo(
                stage,
                suite=suite,
                component=component,
                keyring=None if unsigned else stage / f"{keyring_name}.gpg",
                allow_unsigned=unsigned,
                keyring_name=keyring_name,
            )

            # 6. Publish verified stage into output (direct rename when fresh, or staged
            # backup-and-swap with rollback if replacing an existing directory).
            _reject_path_symlink(output_target, label="--output directory")
            if not output_target.exists():
                os.replace(stage, output_target)
            else:
                backup = Path(
                    tempfile.mkdtemp(
                        dir=output_parent, prefix=f".{output_target.name}.apt-backup-"
                    )
                )
                os.rmdir(backup)
                os.replace(output_target, backup)
                try:
                    os.replace(stage, output_target)
                except Exception:
                    os.replace(backup, output_target)
                    raise
                shutil.rmtree(backup, ignore_errors=True)
            return output_target
        except Exception:
            if stage.exists():
                shutil.rmtree(stage, ignore_errors=True)
            raise

    if unsigned:
        return _run_build(None)
    with _SigningSession(
        gpg_key=gpg_key,
        gpg_homedir=gpg_homedir,
        gpg_private_key_file=gpg_private_key_file,
        passphrase=passphrase,
        scrub_env_vars=scrub_env_vars,
    ) as session:
        return _run_build(session)


def _parse_release(release_text: str) -> tuple[dict[str, str], dict[str, dict[str, tuple[str, int]]]]:
    headers: dict[str, str] = {}
    checksums: dict[str, dict[str, tuple[str, int]]] = {}
    current_section: str | None = None
    section_names = {h for h, _, _ in HASH_ALGORITHMS}
    for raw_line in release_text.splitlines():
        if not raw_line:
            continue
        if raw_line[0] in (" ", "\t"):
            if current_section is None:
                raise AptRepoError(f"Release continuation outside hash section: {raw_line!r}")
            parts = raw_line.split()
            if len(parts) != 3:
                raise AptRepoError(f"malformed Release checksum entry: {raw_line!r}")
            digest, size_str, rel = parts
            try:
                size = int(size_str)
            except ValueError as exc:
                raise AptRepoError(f"invalid size in Release entry: {raw_line!r}") from exc
            if rel in checksums[current_section]:
                raise AptRepoError(f"duplicate Release entry {rel!r} in {current_section}")
            checksums[current_section][rel] = (digest, size)
        else:
            if ":" not in raw_line:
                raise AptRepoError(f"malformed Release header: {raw_line!r}")
            key, val = raw_line.split(":", 1)
            val = val.strip()
            if key in section_names:
                if val:
                    raise AptRepoError(f"Release hash section {key} must not have inline value")
                if key in checksums:
                    raise AptRepoError(f"duplicate Release hash section: {key}")
                current_section = key
                checksums[key] = {}
            else:
                current_section = None
                if key in headers:
                    raise AptRepoError(f"duplicate Release header: {key}")
                headers[key] = val
    return headers, checksums


def _parse_packages_index(text: str, *, source: str) -> list[dict[str, str]]:
    if not text.strip():
        return []
    stanzas: list[dict[str, str]] = []
    for raw_stanza in text.strip("\n").split("\n\n"):
        if not raw_stanza.strip():
            continue
        fields = _parse_deb822_stanza(raw_stanza, source=source)
        stanzas.append({k.lower(): v for k, v in fields})
    return stanzas


def _verify_gpg_signatures(
    *,
    release_path: Path,
    keyring_path: Path,
) -> None:
    gpgv_bin = shutil.which("gpgv")
    if gpgv_bin is None:
        raise AptRepoError("gpgv is required to verify signed APT repositories")
    release_gpg = release_path.parent / "Release.gpg"
    inrelease = release_path.parent / "InRelease"
    _reject_path_symlink(release_gpg, label="Release.gpg")
    _reject_path_symlink(inrelease, label="InRelease")
    _reject_path_symlink(keyring_path, label="keyring")
    keyring_abs = keyring_path.resolve()
    for required in (release_gpg, inrelease, keyring_abs):
        if not required.is_file():
            raise AptRepoError(f"missing required signature artifact: {required}")

    with tempfile.TemporaryDirectory(prefix="flare-apt-verify-") as tmpdir:
        tmp = Path(tmpdir)
        raw_keyring = keyring_abs.read_bytes()
        if raw_keyring.startswith(b"-----BEGIN PGP PUBLIC KEY BLOCK-----"):
            gpg_bin = shutil.which("gpg")
            if gpg_bin is None:
                raise AptRepoError("gpg is required to dearmor an ASCII-armored keyring")
            dearmor_home = tmp / "gnupg"
            dearmor_home.mkdir(mode=0o700)
            binary_keyring = tmp / "keyring.gpg"
            proc = subprocess.run(
                [
                    gpg_bin,
                    "--no-options",
                    "--homedir",
                    str(dearmor_home),
                    "--batch",
                    "--yes",
                    "--dearmor",
                    "--output",
                    str(binary_keyring),
                ],
                input=raw_keyring,
                capture_output=True,
                check=False,
            )
            if proc.returncode != 0:
                raise AptRepoError(
                    f"failed to dearmor keyring {keyring_abs}: "
                    f"{proc.stderr.decode('utf-8', errors='replace').strip()}"
                )
        else:
            binary_keyring = keyring_abs

        proc_detached = subprocess.run(
            [
                gpgv_bin,
                "--keyring",
                str(binary_keyring),
                "--",
                str(release_gpg),
                str(release_path),
            ],
            capture_output=True,
            check=False,
        )
        if proc_detached.returncode != 0:
            raise AptRepoError(
                f"Release.gpg signature verification failed: "
                f"{proc_detached.stderr.decode('utf-8', errors='replace').strip()}"
            )

        verified_body = tmp / "InRelease.verified"
        proc_inline = subprocess.run(
            [
                gpgv_bin,
                "--keyring",
                str(binary_keyring),
                "--output",
                str(verified_body),
                "--",
                str(inrelease),
            ],
            capture_output=True,
            check=False,
        )
        if proc_inline.returncode != 0:
            raise AptRepoError(
                f"InRelease signature verification failed: "
                f"{proc_inline.stderr.decode('utf-8', errors='replace').strip()}"
            )
        if verified_body.read_bytes() != release_path.read_bytes():
            raise AptRepoError("InRelease verified body does not match Release byte-for-byte")


def _parse_rfc2822_utc(label: str, raw: str) -> datetime:
    try:
        parsed = parsedate_to_datetime(raw)
    except (TypeError, ValueError) as exc:
        raise AptRepoError(f"Release has invalid {label} timestamp {raw!r}") from exc
    if parsed.tzinfo is None:
        raise AptRepoError(f"Release {label} timestamp missing timezone: {raw!r}")
    return parsed.astimezone(timezone.utc)


def verify_repo(
    repo_root: Path,
    *,
    suite: str = "noble",
    component: str = "main",
    keyring: Path | None = None,
    allow_unsigned: bool = False,
    keyring_name: str = "flare-archive-keyring",
    check_expiry: bool = True,
) -> dict[str, object]:
    """Verify APT signatures, Release digests, compressed indexes, and every pool `.deb`."""
    _validate_token("suite", suite)
    _validate_token("component", component)
    _validate_token("keyring name", keyring_name)

    _reject_path_symlink(repo_root, label="repository root")
    if not repo_root.is_dir():
        raise AptRepoError(f"repository root is not a directory: {repo_root}")
    dists_dir = _safe_under(repo_root, "dists")
    suite_dir = _safe_under(dists_dir, suite)
    release_path = _safe_under(suite_dir, "Release")
    if not release_path.is_file():
        raise AptRepoError(f"missing Release file: {release_path}")

    signed = False
    if not allow_unsigned:
        resolved_keyring = keyring
        if resolved_keyring is None:
            candidate_gpg = _safe_under(repo_root, f"{keyring_name}.gpg")
            candidate_asc = _safe_under(repo_root, f"{keyring_name}.asc")
            if candidate_gpg.is_file():
                resolved_keyring = candidate_gpg
            elif candidate_asc.is_file():
                resolved_keyring = candidate_asc
            else:
                raise AptRepoError(
                    f"missing public keyring ({keyring_name}.gpg or {keyring_name}.asc); "
                    "pass --keyring PATH or --allow-unsigned"
                )
        _verify_gpg_signatures(release_path=release_path, keyring_path=resolved_keyring)
        signed = True

    try:
        release_text = release_path.read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        raise AptRepoError(f"Release is not valid UTF-8: {exc}") from exc
    headers, checksums = _parse_release(release_text)
    if headers.get("Suite") != suite:
        raise AptRepoError(f"Release Suite {headers.get('Suite')!r} does not match {suite!r}")
    date_header = headers.get("Date")
    if not date_header:
        raise AptRepoError("Release is missing required Date header")
    date_dt = _parse_rfc2822_utc("Date", date_header)
    valid_until_header = headers.get("Valid-Until")
    if valid_until_header is not None:
        valid_until_dt = _parse_rfc2822_utc("Valid-Until", valid_until_header)
        if date_dt is not None and valid_until_dt <= date_dt:
            raise AptRepoError(
                f"Release Valid-Until ({valid_until_header}) must be after Date ({date_header})"
            )
        if check_expiry and valid_until_dt <= datetime.now(timezone.utc):
            raise AptRepoError(f"Release Valid-Until has already expired: {valid_until_header}")
    declared_arches = headers.get("Architectures", "").split()
    if not declared_arches:
        raise AptRepoError("Release declares no Architectures")
    declared_components = headers.get("Components", "").split()
    if component not in declared_components:
        raise AptRepoError(
            f"Release Components {declared_components!r} do not include {component!r}"
        )

    for release_header, _, _ in HASH_ALGORITHMS:
        if release_header not in checksums or not checksums[release_header]:
            raise AptRepoError(f"Release missing {release_header} checksum section")

    sha256_entries = checksums["SHA256"]
    for release_header, _, _ in HASH_ALGORITHMS:
        if set(checksums[release_header]) != set(sha256_entries):
            raise AptRepoError(f"Release {release_header} file set differs from SHA256")

    for rel, (_, expected_size) in sorted(sha256_entries.items()):
        target = _safe_under(suite_dir, rel)
        if not target.is_file():
            raise AptRepoError(f"Release lists missing file: {rel}")
        actual = _hash_file(target)
        if actual.size != expected_size:
            raise AptRepoError(
                f"size mismatch for {rel}: expected {expected_size}, got {actual.size}"
            )
        for release_header, _, _ in HASH_ALGORITHMS:
            exp_digest, exp_size = checksums[release_header][rel]
            if exp_size != actual.size or actual.by_release_header(release_header) != exp_digest:
                raise AptRepoError(f"{release_header} mismatch for {rel}")

    verified_packages: dict[str, int] = {}
    indexed_pool_hashes: dict[str, str] = {}
    verified_pool_meta: dict[str, tuple[FileHashes, tuple[tuple[str, str], ...]]] = {}
    for arch in declared_arches:
        base_rel = f"{component}/binary-{arch}"
        for suffix in ("Packages", "Packages.gz", "Packages.xz", "Release"):
            rel = f"{base_rel}/{suffix}"
            if rel not in sha256_entries:
                raise AptRepoError(f"Release omits required index file: {rel}")
        pkg_path = _safe_under(suite_dir, f"{base_rel}/Packages")
        gz_path = _safe_under(suite_dir, f"{base_rel}/Packages.gz")
        xz_path = _safe_under(suite_dir, f"{base_rel}/Packages.xz")
        if pkg_path.stat().st_size > MAX_INDEX_BYTES:
            raise AptRepoError(f"{base_rel}/Packages exceeds {MAX_INDEX_BYTES} bytes")
        pkg_bytes = pkg_path.read_bytes()
        if _decompress_bounded(gz_path.read_bytes(), fmt="gz", source=f"{base_rel}/Packages.gz") != pkg_bytes:
            raise AptRepoError(f"{base_rel}/Packages.gz does not decompress to Packages")
        if _decompress_bounded(xz_path.read_bytes(), fmt="xz", source=f"{base_rel}/Packages.xz") != pkg_bytes:
            raise AptRepoError(f"{base_rel}/Packages.xz does not decompress to Packages")

        try:
            pkg_text = pkg_bytes.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise AptRepoError(f"{base_rel}/Packages is not valid UTF-8: {exc}") from exc
        stanzas = _parse_packages_index(pkg_text, source=str(pkg_path))
        verified_packages[arch] = len(stanzas)
        for stanza in stanzas:
            filename = stanza.get("filename", "")
            if not filename.startswith(f"pool/{component}/"):
                raise AptRepoError(f"Packages entry outside pool/{component}/: {filename!r}")
            cached = verified_pool_meta.get(filename)
            if cached is None:
                deb_file = _safe_under(repo_root, filename)
                if not deb_file.is_file():
                    raise AptRepoError(f"Packages lists missing .deb: {filename}")
                actual = _hash_file(deb_file)
            else:
                actual, control_fields = cached
            try:
                expected_size = int(stanza.get("size", ""))
            except ValueError as exc:
                raise AptRepoError(f"invalid Size for {filename}") from exc
            if actual.size != expected_size:
                raise AptRepoError(f"size mismatch for {filename}")
            for _, pkg_key, attr in HASH_ALGORITHMS:
                if stanza.get(pkg_key.lower()) != getattr(actual, attr):
                    raise AptRepoError(f"{pkg_key} mismatch for {filename}")
            if cached is None:
                control_fields = tuple(read_deb_control(deb_file))
                verified_pool_meta[filename] = (actual, control_fields)
            deb_fields = {k.lower(): v for k, v in control_fields}
            if (
                stanza.get("package") != deb_fields["package"]
                or stanza.get("version") != deb_fields["version"]
                or stanza.get("architecture") != deb_fields["architecture"]
            ):
                raise AptRepoError(f"Packages metadata disagrees with .deb control for {filename}")
            if deb_fields["architecture"] not in (arch, "all"):
                raise AptRepoError(
                    f"binary-{arch}/Packages contains mismatched architecture "
                    f"{deb_fields['architecture']!r} ({filename})"
                )
            indexed_pool_hashes[filename] = actual.sha256

    # Reject any orphan/unindexed .deb or symlink under pool/<component>/.
    pool_dir = repo_root / "pool"
    if pool_dir.exists():
        _reject_path_symlink(pool_dir, label="pool directory")
        pool_comp = pool_dir / component
        if pool_comp.exists():
            _reject_path_symlink(pool_comp, label=f"pool/{component} directory")
            for dirpath, dirnames, filenames in os.walk(pool_comp):
                dp = Path(dirpath)
                for dname in dirnames:
                    _reject_path_symlink(dp / dname, label=f"pool directory {dname}")
                for fname in filenames:
                    fpath = dp / fname
                    _reject_path_symlink(fpath, label=f"pool file {fname}")
                    if fpath.suffix == ".deb":
                        rel = fpath.relative_to(repo_root).as_posix()
                        if rel not in indexed_pool_hashes:
                            raise AptRepoError(
                                f"unindexed orphan .deb in pool/{component}/: {rel}"
                            )

    return {
        "suite": suite,
        "component": component,
        "architectures": declared_arches,
        "signed": signed,
        "packages_by_arch": verified_packages,
        "indexed_pool_files": sorted(indexed_pool_hashes),
        "indexed_pool_hashes": dict(sorted(indexed_pool_hashes.items())),
        "verified_pool_meta": verified_pool_meta,
    }


def _parse_architectures(raw: str) -> tuple[str, ...]:
    parts = tuple(p.strip() for p in raw.split(",") if p.strip())
    if not parts:
        raise AptRepoError("--architectures must list at least one architecture")
    return parts


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    build_p = subparsers.add_parser("build", help="build (and optionally sign) an APT repository")
    build_p.add_argument("debs", nargs="+", type=Path, help=".deb package files to publish")
    build_p.add_argument("--output", type=Path, required=True, help="output APT repository directory")
    build_p.add_argument(
        "--existing",
        type=Path,
        default=None,
        help="optional existing APT repository directory whose authenticated pool .deb files are preserved",
    )
    build_p.add_argument("--suite", default="noble", help="APT suite name (default: noble)")
    build_p.add_argument("--component", default="main", help="APT component name (default: main)")
    build_p.add_argument(
        "--architectures",
        default=",".join(DEFAULT_ARCHITECTURES),
        help="comma-separated binary architectures (default: amd64,arm64)",
    )
    build_p.add_argument(
        "--description",
        default="Flare native inference server APT repository",
        help="Release Description header",
    )
    build_p.add_argument(
        "--source-date-epoch",
        type=int,
        default=None,
        help="UTC epoch seconds for reproducible Date and Packages.gz timestamps",
    )
    build_p.add_argument(
        "--valid-days",
        type=int,
        default=None,
        help="optional Release Valid-Until horizon in days",
    )
    build_p.add_argument(
        "--unsigned",
        action="store_true",
        help="build an unsigned repository (for local testing only)",
    )
    build_p.add_argument("--gpg-key", default=None, help="GPG signing key ID or fingerprint")
    build_p.add_argument("--gpg-homedir", type=Path, default=None, help="GPG home directory")
    build_p.add_argument(
        "--gpg-private-key-file",
        type=Path,
        default=None,
        help="path to GPG private key imported into an ephemeral 0700 GNUPGHOME",
    )
    build_p.add_argument(
        "--gpg-passphrase-env",
        default=None,
        help="environment variable holding the GPG signing passphrase",
    )
    build_p.add_argument(
        "--keyring-name",
        default="flare-archive-keyring",
        help="basename for exported .asc/.gpg public key files (default: flare-archive-keyring)",
    )

    verify_p = subparsers.add_parser("verify", help="verify an APT repository and its signatures")
    verify_p.add_argument("repo", type=Path, help="APT repository root directory")
    verify_p.add_argument("--suite", default="noble", help="APT suite name (default: noble)")
    verify_p.add_argument("--component", default="main", help="APT component name (default: main)")
    verify_p.add_argument(
        "--keyring",
        type=Path,
        default=None,
        help="public keyring (.gpg or .asc); defaults to <repo>/<keyring-name>.gpg",
    )
    verify_p.add_argument(
        "--allow-unsigned",
        action="store_true",
        help="verify checksums and package indexes without requiring GPG signatures",
    )
    verify_p.add_argument(
        "--keyring-name",
        default="flare-archive-keyring",
        help="default keyring basename under repo root",
    )

    args = parser.parse_args(argv)
    try:
        if args.command == "build":
            passphrase: str | None = None
            scrub_vars: tuple[str, ...] = ()
            if args.gpg_passphrase_env is not None:
                if args.gpg_passphrase_env not in os.environ:
                    raise AptRepoError(
                        f"passphrase environment variable {args.gpg_passphrase_env!r} is not set"
                    )
                passphrase = os.environ[args.gpg_passphrase_env]
                scrub_vars = (args.gpg_passphrase_env,)
            out = build_repo(
                args.debs,
                args.output,
                existing=args.existing,
                suite=args.suite,
                component=args.component,
                architectures=_parse_architectures(args.architectures),
                description=args.description,
                source_date_epoch=args.source_date_epoch,
                valid_days=args.valid_days,
                unsigned=args.unsigned,
                gpg_key=args.gpg_key,
                gpg_homedir=args.gpg_homedir,
                gpg_private_key_file=args.gpg_private_key_file,
                passphrase=passphrase,
                scrub_env_vars=scrub_vars,
                keyring_name=args.keyring_name,
            )
            print(out)
        else:
            summary = verify_repo(
                args.repo,
                suite=args.suite,
                component=args.component,
                keyring=args.keyring,
                allow_unsigned=args.allow_unsigned,
                keyring_name=args.keyring_name,
            )
            arches = ", ".join(
                f"{arch}={count}" for arch, count in summary["packages_by_arch"].items()
            )
            sig = "signed" if summary["signed"] else "unsigned"
            print(
                f"Verified APT repository ({sig}, {summary['suite']}/{summary['component']}: {arches})"
            )
    except (AptRepoError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
