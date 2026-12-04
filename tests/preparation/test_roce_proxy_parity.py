# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Enforce byte-for-byte parity between vendored `helios/native/roce_proxy.c` and FlashInfer."""

from __future__ import annotations

import difflib
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[2]
VENDORED_PROXY = ROOT / "helios" / "native" / "roce_proxy.c"
PROVENANCE_LINES = 9


def _upstream_roce_proxy() -> Path:
    spec = importlib.util.find_spec("flashinfer")
    if spec is None or not spec.submodule_search_locations:
        pytest.fail("flashinfer package is not installed in the preparation environment")
    for location in spec.submodule_search_locations:
        candidate = (
            Path(location) / "experimental" / "b12x" / "comm" / "roce" / "_roce_proxy.c"
        )
        if candidate.is_file():
            return candidate
    pytest.fail(
        "could not locate flashinfer/experimental/b12x/comm/roce/_roce_proxy.c in installed flashinfer"
    )


def test_vendored_roce_proxy_is_byte_identical_to_pinned_flashinfer():
    vendored_raw = VENDORED_PROXY.read_bytes()
    assert b"\r" not in vendored_raw, "helios/native/roce_proxy.c must use LF line endings"

    lines = vendored_raw.splitlines(keepends=True)
    assert len(lines) > PROVENANCE_LINES
    header = b"".join(lines[:PROVENANCE_LINES]).decode("utf-8")
    assert "SPDX-License-Identifier: Apache-2.0" in header
    assert "flashinfer/experimental/b12x/comm/roce/_roce_proxy.c" in header
    assert lines[PROVENANCE_LINES - 1] == b"\n", (
        "line 9 of helios/native/roce_proxy.c must be the blank separator after the provenance header"
    )

    vendored_body = b"".join(lines[PROVENANCE_LINES:])
    upstream_path = _upstream_roce_proxy()
    upstream_raw = upstream_path.read_bytes()
    if vendored_body != upstream_raw:
        diff = "".join(
            difflib.unified_diff(
                upstream_raw.decode("utf-8", errors="replace").splitlines(keepends=True),
                vendored_body.decode("utf-8", errors="replace").splitlines(keepends=True),
                fromfile=str(upstream_path),
                tofile=f"{VENDORED_PROXY} (lines {PROVENANCE_LINES + 1}..EOF)",
                n=3,
            )
        )
        preview = diff if len(diff) <= 4000 else diff[:4000] + "\n... (truncated)\n"
        pytest.fail(
            "helios/native/roce_proxy.c diverged from pinned FlashInfer _roce_proxy.c:\n"
            + preview
        )


def test_create_roce_runtime_forwards_per_hca_gids_and_rejects_silent_mixed_fallback(
    monkeypatch,
):
    import sys

    from ignition.preparation import collectives

    recorded = {}

    class _AllReduceWithGids:
        def __init__(self, *, hca_names=None, gid_indices=None, gid_index=None, **kwargs):
            recorded["hca_names"] = hca_names
            recorded["gid_indices"] = gid_indices
            recorded["gid_index"] = gid_index

    class _AllReduceLegacy:
        def __init__(self, *, gid_index=None, **kwargs):
            recorded["legacy_gid_index"] = gid_index

    fake_heliopause = SimpleNamespace(
        roce_devices=lambda: [("roceP2p1s0f0", 3), ("rocep1s0f0", 5)],
        roce_gid_index=lambda: 3,
    )
    fake_roce_pkg = SimpleNamespace(AllReduce=_AllReduceWithGids)
    monkeypatch.setitem(sys.modules, "flare_heliopause", fake_heliopause)
    monkeypatch.setitem(sys.modules, "b12x.comm", SimpleNamespace(roce=fake_roce_pkg))
    monkeypatch.setitem(sys.modules, "b12x.comm.roce", fake_roce_pkg)

    collectives.create_roce_runtime(
        group=None,
        device="cpu",
        max_tokens=16,
        pipe_tokens=16,
        hidden_size=128,
        gather_bytes=128,
    )
    assert recorded["hca_names"] == ["roceP2p1s0f0", "rocep1s0f0"]
    assert recorded["gid_indices"] == [3, 5]
    assert recorded["gid_index"] is None

    # Older FlashInfer without `gid_indices` must fail loudly on mixed-GID hosts instead of
    # silently preparing 1 rail while serving connects 2 rails.
    fake_roce_pkg.AllReduce = _AllReduceLegacy
    with pytest.raises(RuntimeError, match="distinct GID indices"):
        collectives.create_roce_runtime(
            group=None,
            device="cpu",
            max_tokens=16,
            pipe_tokens=16,
            hidden_size=128,
            gather_bytes=128,
        )

    # Uniform-GID hosts still work on legacy builds.
    fake_heliopause.roce_devices = lambda: [("roce0", 3), ("roce1", 3)]
    collectives.create_roce_runtime(
        group=None,
        device="cpu",
        max_tokens=16,
        pipe_tokens=16,
        hidden_size=128,
        gather_bytes=128,
    )
    assert recorded["legacy_gid_index"] == 3

    # External test stubs exposing only `roce_gid_index` remain compatible.
    monkeypatch.setitem(sys.modules, "flare_heliopause", SimpleNamespace(roce_gid_index=lambda: 5))
    collectives.create_roce_runtime(
        group=None,
        device="cpu",
        max_tokens=16,
        pipe_tokens=16,
        hidden_size=128,
        gather_bytes=128,
    )
    assert recorded["legacy_gid_index"] == 5
