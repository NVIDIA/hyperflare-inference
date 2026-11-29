# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Forward caches track execution sources independently of terminal presentation."""

from types import SimpleNamespace

import flashinfer

from ignition.preparation import aot


def test_presentation_edits_preserve_forward_cache_but_execution_edits_invalidate(tmp_path, monkeypatch):
    core = tmp_path / "ignition"
    preparation = core / "preparation"
    preparation.mkdir(parents=True)
    backend = preparation / "aot.py"
    backend.write_text("backend = 1\n")
    progress = core / "progress.py"
    progress.write_text("splash = 'sun'\n")
    entrypoint = core / "__main__.py"
    entrypoint.write_text("port = 8000\n")
    publication = preparation / "core_file.py"
    publication.write_text("threads = 1\n")
    kernels = tmp_path / "flashinfer"
    kernels.mkdir()
    operator = kernels / "operator.py"
    operator.write_text("kernel = 1\n")
    monkeypatch.setattr(aot, "__file__", str(backend))
    monkeypatch.setattr(flashinfer, "__file__", str(kernels / "__init__.py"))
    monkeypatch.setattr(aot.torch.cuda, "get_device_properties", lambda device:
        SimpleNamespace(name="SM120", major=12, minor=0, multi_processor_count=96))

    def root():
        return aot.ForwardCache(namespace={"model": "example"}, device="cuda:0").root

    original = root()
    progress.write_text("splash = 'solar flare'\n")
    entrypoint.write_text("port = 8001\n")
    publication.write_text("threads = 16\n")
    assert root() == original
    backend.write_text("backend = 2\n")
    changed = root()
    assert changed != original
    operator.write_text("kernel = 2\n")
    assert root() != changed


def test_overlaid_b12x_edits_invalidate_forward_cache(tmp_path, monkeypatch):
    import sys

    core = tmp_path / "ignition"
    preparation = core / "preparation"
    preparation.mkdir(parents=True)
    backend = preparation / "aot.py"
    backend.write_text("backend = 1\n")
    kernels = tmp_path / "flashinfer"
    in_tree_b12x = kernels / "experimental" / "b12x"
    in_tree_b12x.mkdir(parents=True)
    (in_tree_b12x / "_api.py").write_text("api = 1\n")
    overlay_b12x = tmp_path / "b12x_overlay"
    overlay_b12x.mkdir()
    overlay_kernel = overlay_b12x / "kernel.py"
    overlay_kernel.write_text("tile = 1\n")

    monkeypatch.setattr(aot, "__file__", str(backend))
    monkeypatch.setattr(flashinfer, "__file__", str(kernels / "__init__.py"))
    monkeypatch.setattr(aot.torch.cuda, "get_device_properties", lambda device:
        SimpleNamespace(name="SM120", major=12, minor=0, multi_processor_count=96))

    def root():
        return aot.ForwardCache(namespace={"model": "example"}, device="cuda:0").root

    # In-tree b12x inside flashinfer must not double-hash against a missing b12x module.
    monkeypatch.setitem(sys.modules, "b12x", None)
    without_b12x = root()
    monkeypatch.setitem(sys.modules, "b12x", SimpleNamespace(__file__=str(in_tree_b12x / "_api.py")))
    assert root() == without_b12x

    # An overlaid b12x package outside flashinfer must be hashed and invalidate on edits.
    monkeypatch.setitem(sys.modules, "b12x", SimpleNamespace(__file__=str(overlay_b12x / "__init__.py")))
    with_overlay = root()
    assert with_overlay != without_b12x
    overlay_kernel.write_text("tile = 2\n")
    assert root() != with_overlay
