# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Forward caches track execution sources independently of terminal presentation."""

from types import SimpleNamespace

import flashinfer
import pytest

from ignition.preparation import aot, contract, rank_group
from ignition.preparation.source_identity import _EXTRA_ROOTS, source_roots


class _StubPreparedModel:
    embedding_catalog = None

    def __init__(self, report):
        self.memory_report = report

    def manifest(self):
        return {}

    def close(self):
        pass


def _record_source_roots_prepare(snapshot, config, *, rank, group, progress=None):
    original_props = aot.torch.cuda.get_device_properties
    aot.torch.cuda.get_device_properties = lambda device: SimpleNamespace(
        name="SM120", major=12, minor=0, multi_processor_count=96
    )
    try:
        cache_root = str(aot.ForwardCache(namespace={"model": "example"}, device="cuda:0").root)
    finally:
        aot.torch.cuda.get_device_properties = original_props
    extra_roots = [(label, str(path)) for label, path in _EXTRA_ROOTS.get()]
    return _StubPreparedModel({"rank": rank, "extra_roots": extra_roots, "cache_root": cache_root})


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
    external = tmp_path / "external_recipes"
    external.mkdir()
    recipe = external / "recipe.py"
    recipe.write_text("recipe = 1\n")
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
    after_kernel = root()
    assert after_kernel != changed
    with source_roots((("external_recipes", external),)):
        with_external = root()
        assert with_external != after_kernel
        recipe.write_text("recipe = 2\n")
        assert root() != with_external
    with source_roots((("missing", tmp_path / "does_not_exist"),)):
        with pytest.raises(ValueError, match="does not exist"):
            root()


def test_prepare_group_propagates_source_roots_to_spawned_peers(tmp_path, monkeypatch):
    external = tmp_path / "external_recipes"
    external.mkdir()
    (external / "recipe.py").write_text("recipe = 1\n")
    monkeypatch.setattr(
        aot.torch.cuda,
        "get_device_properties",
        lambda device: SimpleNamespace(name="SM120", major=12, minor=0, multi_processor_count=96),
    )
    baseline_root = str(aot.ForwardCache(namespace={"model": "example"}, device="cuda:0").root)

    with source_roots((("external_recipes", external),)):
        with rank_group.prepare_group(
            tmp_path,
            SimpleNamespace(devices=("cuda:0", "cuda:1")),
            _record_source_roots_prepare,
        ) as group:
            ranks = group.memory_report["ranks"]
            assert len(ranks) == 2
            rank0, rank1 = ranks
            assert rank0["extra_roots"] == [("external_recipes", str(external))]
            assert rank1["extra_roots"] == rank0["extra_roots"]
            assert rank1["cache_root"] == rank0["cache_root"]
            assert rank1["cache_root"] != baseline_root


def test_frontend_contract_validates_tool_delimiters():
    boundary = contract.prefix_boundary(("user", "assistant"))
    spec = contract.frontend(
        tools=contract.p.TAGGED_JSON,
        assistant_marker="<assistant>",
        message_end_markers=("<end>",),
        prefix_boundary=boundary,
        tool_open="<ctrl3>",
        tool_close="<ctrl4>",
    )
    assert spec["tools"]["open"] == "<ctrl3>"
    assert spec["tools"]["close"] == "<ctrl4>"

    for bad_open, bad_close in (("<ctrl3>", ""), ("", "<ctrl4>"), ("<ctrl3>", "<ctrl3>")):
        with pytest.raises(ValueError):
            contract.frontend(
                tools=contract.p.TAGGED_JSON,
                assistant_marker="<assistant>",
                message_end_markers=("<end>",),
                prefix_boundary=boundary,
                tool_open=bad_open,
                tool_close=bad_close,
            )
