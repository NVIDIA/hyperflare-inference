# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Compile standalone CUDA modules for inclusion in a signed rank."""

from __future__ import annotations

import atexit
import hashlib
import os
import shutil
import stat
import subprocess
import tempfile
import threading
from pathlib import Path

_CACHE: dict[tuple[Path, tuple[int, int], Path | None, str], Path] = {}
_FALLBACK_LOCK = threading.Lock()
_FALLBACK_DIRS: dict[str, tuple[int, Path]] = {}
_FALLBACK_CLEANUP_REGISTERED = False


def _is_private_dir(path: Path) -> bool:
    try:
        st = os.lstat(path)
    except OSError:
        return False
    if not stat.S_ISDIR(st.st_mode):
        return False
    if hasattr(os, "getuid"):
        return st.st_uid == os.getuid() and (st.st_mode & 0o077) == 0
    return True


def _cleanup_fallback_dirs() -> None:
    pid = os.getpid()
    with _FALLBACK_LOCK:
        owned = [
            path
            for owner_pid, path in _FALLBACK_DIRS.values()
            if owner_pid == pid
        ]
        for key, (owner_pid, _) in list(_FALLBACK_DIRS.items()):
            if owner_pid == pid:
                _FALLBACK_DIRS.pop(key, None)
    for path in owned:
        if _is_private_dir(path):
            shutil.rmtree(path, ignore_errors=True)


def _fallback_cache_dir(cache_name: str) -> Path:
    global _FALLBACK_CLEANUP_REGISTERED
    pid = os.getpid()
    prefix = f"flare-{cache_name.replace('_', '-')}-cubins-"
    with _FALLBACK_LOCK:
        existing = _FALLBACK_DIRS.get(cache_name)
        if existing is not None:
            owner_pid, path = existing
            if owner_pid == pid and _is_private_dir(path):
                return path
            if owner_pid == pid:
                _FALLBACK_DIRS.pop(cache_name, None)
        created = Path(tempfile.mkdtemp(prefix=prefix))
        _FALLBACK_DIRS[cache_name] = (pid, created)
        if not _FALLBACK_CLEANUP_REGISTERED:
            atexit.register(_cleanup_fallback_dirs)
            _FALLBACK_CLEANUP_REGISTERED = True
        return created


def _resolve_cache_dir(cache_dir: Path | None, cache_name: str) -> Path:
    if cache_dir is not None:
        candidate = Path(cache_dir) / cache_name
        try:
            candidate.mkdir(parents=True, exist_ok=True)
            return candidate
        except OSError:
            pass
    if hasattr(os, "getuid"):
        uid = os.getuid()
        candidate = (
            Path(tempfile.gettempdir())
            / f"flare-{cache_name.replace('_', '-')}-cubins-{uid}"
        )
        try:
            candidate.mkdir(mode=0o700, parents=True, exist_ok=True)
            if _is_private_dir(candidate):
                return candidate
        except OSError:
            pass
    return _fallback_cache_dir(cache_name)


def _find_nvcc() -> str:
    try:
        from torch.utils.cpp_extension import CUDA_HOME
    except Exception:
        CUDA_HOME = None
    candidates = []
    if CUDA_HOME:
        candidates.append(Path(CUDA_HOME) / "bin" / "nvcc")
    which = shutil.which("nvcc")
    if which:
        candidates.append(Path(which))
    candidates.append(Path("/usr/local/cuda/bin/nvcc"))
    for cand in candidates:
        if cand.is_file() and os.access(cand, os.X_OK):
            return str(cand)
    raise RuntimeError(
        "nvcc is required during core export to compile standalone CUDA modules"
    )


def _target_arch(capability: tuple[int, int]) -> str:
    major, minor = capability
    suffix = "a" if (major, minor) >= (9, 0) else ""
    return f"sm_{major}{minor}{suffix}"


def compile_cubin(
    source: Path, capability: tuple[int, int], cache_dir: Path | None, cache_name: str
) -> Path:
    cache_key = (
        source,
        capability,
        None if cache_dir is None else Path(cache_dir),
        cache_name,
    )
    cached = _CACHE.get(cache_key)
    if cached is not None and cached.is_file():
        return cached

    if not source.is_file():
        raise FileNotFoundError(f"missing CUDA kernel source: {source}")
    source_bytes = source.read_bytes()
    nvcc = _find_nvcc()
    version = subprocess.run(
        [nvcc, "--version"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    arch = _target_arch(capability)
    digest = hashlib.sha256(
        arch.encode() + b"\0" + version.encode() + b"\0" + source_bytes
    ).hexdigest()[:24]

    resolved_dir = _resolve_cache_dir(cache_dir, cache_name)
    out = resolved_dir / f"{source.stem}-{arch}-{digest}.cubin"
    if out.is_file():
        cached_data = out.read_bytes()
        if cached_data.startswith(b"\x7fELF"):
            _CACHE[cache_key] = out
            return out
    with tempfile.NamedTemporaryFile(dir=resolved_dir, prefix=f".{out.name}.", delete=False) as scratch:
        tmp = Path(scratch.name)
    try:
        subprocess.run(
            [
                nvcc,
                "-O3",
                "--cubin",
                f"-arch={arch}",
                "-o",
                str(tmp),
                str(source),
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        data = tmp.read_bytes()
        if not data.startswith(b"\x7fELF"):
            raise RuntimeError(
                f"compiled {source.name} for {arch} is not an ELF cubin"
            )
        os.replace(tmp, out)
    except subprocess.CalledProcessError as exc:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(
            f"nvcc failed compiling {source.name} for {arch}:\n{exc.stderr}"
        ) from exc
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    _CACHE[cache_key] = out
    return out
