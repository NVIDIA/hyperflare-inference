# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for cubin cache directory resolution and fallback cleanup."""

from __future__ import annotations

import concurrent.futures
import os
import tempfile
from pathlib import Path
from types import SimpleNamespace

import pytest

from ignition.preparation import cubin


@pytest.fixture
def isolated_cubin_env(monkeypatch, tmp_path):
    """Isolate module caches, temp root, atexit registration, and nvcc invocation."""
    compile_calls: list[tuple[str, str]] = []
    mkdtemp_calls: list[Path] = []
    atexit_callbacks: list[object] = []

    monkeypatch.setattr(cubin, "_CACHE", {})
    monkeypatch.setattr(cubin, "_FALLBACK_DIRS", {})
    monkeypatch.setattr(cubin, "_FALLBACK_CLEANUP_REGISTERED", False)
    monkeypatch.setattr(cubin, "_find_nvcc", lambda: "/fake/nvcc")
    monkeypatch.setattr(cubin.atexit, "register", lambda fn: atexit_callbacks.append(fn))

    temp_root = tmp_path / "tmp"
    temp_root.mkdir()
    monkeypatch.setattr(cubin.tempfile, "gettempdir", lambda: str(temp_root))

    real_mkdtemp = tempfile.mkdtemp

    def tracking_mkdtemp(*, prefix: str = "", dir=None):
        target_dir = temp_root if dir is None else dir
        created = Path(real_mkdtemp(prefix=prefix, dir=target_dir))
        mkdtemp_calls.append(created)
        return str(created)

    monkeypatch.setattr(cubin.tempfile, "mkdtemp", tracking_mkdtemp)

    def fake_run(cmd, *, check=False, capture_output=False, text=False):
        if "--version" in cmd:
            return SimpleNamespace(stdout="nvcc test 12.9\n", stderr="")
        out_path = Path(cmd[cmd.index("-o") + 1])
        arch_flag = next(arg for arg in cmd if arg.startswith("-arch="))
        src_path = cmd[-1]
        compile_calls.append((arch_flag, src_path))
        out_path.write_bytes(b"\x7fELF-cubin-" + arch_flag.encode())
        return SimpleNamespace(stdout="", stderr="")

    monkeypatch.setattr(cubin.subprocess, "run", fake_run)

    source = tmp_path / "kernel.cu"
    source.write_text('extern "C" __global__ void k() {}\n', encoding="utf-8")

    return SimpleNamespace(
        source=source,
        temp_root=temp_root,
        compile_calls=compile_calls,
        mkdtemp_calls=mkdtemp_calls,
        atexit_callbacks=atexit_callbacks,
    )


def test_explicit_cache_dir_does_not_use_fallback(isolated_cubin_env, tmp_path):
    explicit = tmp_path / "explicit-cache"
    out = cubin.compile_cubin(isolated_cubin_env.source, (12, 1), explicit, "kv_codec")

    assert out.parent == explicit / "kv_codec"
    assert out.is_file()
    assert isolated_cubin_env.mkdtemp_calls == []
    assert isolated_cubin_env.atexit_callbacks == []
    assert cubin._FALLBACK_DIRS == {}


@pytest.mark.skipif(not hasattr(os, "getuid"), reason="POSIX UID cache dir test")
def test_uid_scoped_temp_dir_reused_without_fallback(isolated_cubin_env):
    out = cubin.compile_cubin(isolated_cubin_env.source, (12, 1), None, "kv_codec")
    expected_dir = isolated_cubin_env.temp_root / f"flare-kv-codec-cubins-{os.getuid()}"

    assert out.parent == expected_dir
    assert out.is_file()
    assert isolated_cubin_env.mkdtemp_calls == []
    assert isolated_cubin_env.atexit_callbacks == []
    assert cubin._FALLBACK_DIRS == {}


@pytest.mark.skipif(not hasattr(os, "getuid"), reason="POSIX UID cache dir test")
def test_uid_dir_failure_reuses_single_fallback_and_cleans_up(isolated_cubin_env):
    # Pre-create an unsafe world-writable directory at the UID-scoped path so
    # resolution must fall back to the process-scoped temp directory.
    unsafe_dir = isolated_cubin_env.temp_root / f"flare-kv-codec-cubins-{os.getuid()}"
    unsafe_dir.mkdir(mode=0o777)
    os.chmod(unsafe_dir, 0o777)

    first = cubin.compile_cubin(isolated_cubin_env.source, (12, 0), None, "kv_codec")
    second = cubin.compile_cubin(isolated_cubin_env.source, (12, 1), None, "kv_codec")

    assert len(isolated_cubin_env.mkdtemp_calls) == 1
    assert first.parent == second.parent == isolated_cubin_env.mkdtemp_calls[0]
    assert first.parent != unsafe_dir
    assert isolated_cubin_env.atexit_callbacks == [cubin._cleanup_fallback_dirs]
    assert len(isolated_cubin_env.compile_calls) == 2

    # Clearing the in-memory cache still reuses the on-disk cubin in the same
    # fallback directory without calling nvcc or mkdtemp again.
    cubin._CACHE.clear()
    reused = cubin.compile_cubin(isolated_cubin_env.source, (12, 1), None, "kv_codec")
    assert reused == second
    assert len(isolated_cubin_env.mkdtemp_calls) == 1
    assert len(isolated_cubin_env.compile_calls) == 2

    # Registered cleanup removes the fallback directory and clears tracking.
    cubin._cleanup_fallback_dirs()
    assert not first.parent.exists()
    assert cubin._FALLBACK_DIRS == {}


def test_missing_getuid_reuses_per_name_fallback_and_cleans_up(
    isolated_cubin_env, monkeypatch
):
    monkeypatch.delattr(cubin.os, "getuid", raising=False)

    kv_a = cubin.compile_cubin(isolated_cubin_env.source, (12, 0), None, "kv_codec")
    kv_b = cubin.compile_cubin(isolated_cubin_env.source, (12, 1), None, "kv_codec")
    upload = cubin.compile_cubin(
        isolated_cubin_env.source, (12, 1), None, "queued_upload"
    )

    assert len(isolated_cubin_env.mkdtemp_calls) == 2
    assert kv_a.parent == kv_b.parent
    assert upload.parent != kv_a.parent
    assert isolated_cubin_env.atexit_callbacks == [cubin._cleanup_fallback_dirs]

    cubin._CACHE.clear()
    kv_b_again = cubin.compile_cubin(
        isolated_cubin_env.source, (12, 1), None, "kv_codec"
    )
    assert kv_b_again == kv_b
    assert len(isolated_cubin_env.mkdtemp_calls) == 2
    assert len(isolated_cubin_env.compile_calls) == 3

    cubin._cleanup_fallback_dirs()
    assert not kv_a.parent.exists()
    assert not upload.parent.exists()
    assert cubin._FALLBACK_DIRS == {}


@pytest.mark.skipif(not hasattr(os, "getuid"), reason="POSIX permission test")
def test_tampered_or_deleted_fallback_dir_is_replaced_safely(isolated_cubin_env):
    unsafe_dir = isolated_cubin_env.temp_root / f"flare-kv-codec-cubins-{os.getuid()}"
    unsafe_dir.mkdir(mode=0o777)
    os.chmod(unsafe_dir, 0o777)

    first = cubin.compile_cubin(isolated_cubin_env.source, (12, 0), None, "kv_codec")
    first_dir = first.parent

    # Simulate external removal of the cached fallback directory.
    cubin._CACHE.clear()
    for entry in first_dir.iterdir():
        entry.unlink()
    first_dir.rmdir()

    second = cubin.compile_cubin(isolated_cubin_env.source, (12, 0), None, "kv_codec")
    assert second.parent != first_dir
    assert second.parent.is_dir()

    # If permissions on the fallback directory are widened externally,
    # resolution allocates a fresh private directory and cleanup does not touch
    # the tampered path.
    tampered_dir = second.parent
    os.chmod(tampered_dir, 0o755)
    cubin._CACHE.clear()
    third = cubin.compile_cubin(isolated_cubin_env.source, (12, 0), None, "kv_codec")
    assert third.parent != tampered_dir
    assert third.parent.is_dir()

    cubin._cleanup_fallback_dirs()
    assert not third.parent.exists()
    assert tampered_dir.exists()


def test_fork_child_cleanup_does_not_remove_parent_fallback_dir(
    isolated_cubin_env, monkeypatch
):
    monkeypatch.delattr(cubin.os, "getuid", raising=False)
    parent_out = cubin.compile_cubin(
        isolated_cubin_env.source, (12, 1), None, "kv_codec"
    )
    parent_dir = parent_out.parent
    parent_pid = os.getpid()

    # Simulate a forked child running atexit cleanup: parent's dir stays intact.
    monkeypatch.setattr(cubin.os, "getpid", lambda: parent_pid + 1000)
    cubin._cleanup_fallback_dirs()
    assert parent_dir.exists()
    assert parent_out.is_file()

    # A forked child requesting a fallback dir gets its own directory and only
    # removes that child-owned directory when its cleanup runs.
    cubin._CACHE.clear()
    child_out = cubin.compile_cubin(
        isolated_cubin_env.source, (12, 1), None, "kv_codec"
    )
    child_dir = child_out.parent
    assert child_dir != parent_dir
    cubin._cleanup_fallback_dirs()
    assert not child_dir.exists()
    assert parent_dir.exists()


def test_concurrent_fallback_creation_allocates_one_directory(
    isolated_cubin_env, monkeypatch
):
    monkeypatch.delattr(cubin.os, "getuid", raising=False)

    def run_compile(minor: int) -> Path:
        return cubin.compile_cubin(
            isolated_cubin_env.source, (12, minor), None, "kv_codec"
        ).parent

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        dirs = list(pool.map(run_compile, range(8)))

    assert len(set(dirs)) == 1
    assert len(isolated_cubin_env.mkdtemp_calls) == 1
    cubin._cleanup_fallback_dirs()
    assert not dirs[0].exists()
