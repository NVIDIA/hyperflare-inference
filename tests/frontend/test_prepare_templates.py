# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Offline contract tests for pinned frontend template patch fixtures."""

import hashlib
import importlib.util
import json
from pathlib import Path
import string

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "tests/frontend/prepare_templates.py"


def _load_prepare_templates():
    spec = importlib.util.spec_from_file_location("prepare_templates", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _is_sha256_hex(value: object) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(c in string.hexdigits for c in value)


def test_all_template_patch_fixtures_have_valid_schema():
    module = _load_prepare_templates()
    patches = sorted(module.PATCH_ROOT.glob("*/*.patch.json"))
    expected = {
        "glm54/chat_template.patch.json",
        "ling33/chat_template.patch.json",
        "muse_glimmer/chat_template.patch.json",
        "nemotron_h/chat_template.super.patch.json",
        "ovis_ocr3/chat_template.patch.json",
        "qwen38_dense/chat_template.qwen35.patch.json",
        "qwen38_dense/chat_template.qwen35_08b.patch.json",
    }
    present = {f"{p.parent.name}/{p.name}" for p in patches}
    assert expected.issubset(present), f"missing expected patches: {expected - present}"

    for patch_path in patches:
        patch = json.loads(patch_path.read_text())
        source = patch["source"]
        assert isinstance(source["repository"], str) and "/" in source["repository"], patch_path
        assert isinstance(source["revision"], str) and len(source["revision"]) == 40, patch_path
        assert isinstance(source["filename"], str) and source["filename"], patch_path
        assert _is_sha256_hex(patch["source_sha256"]), patch_path
        assert _is_sha256_hex(patch["result_sha256"]), patch_path
        insertions = patch["insertions"]
        assert isinstance(insertions, list) and insertions, patch_path
        previous = 0
        for offset in insertions:
            assert type(offset) is int and offset >= previous, patch_path
            previous = offset


@pytest.mark.parametrize("recipe", ["step5", "muse_glimmer"])
def test_prepare_source_rewrites_generation_span_for_step5_and_muse_glimmer(recipe):
    module = _load_prepare_templates()
    source = b"prefix {%- generation %}body{%- endgeneration %} suffix"
    assert module._prepare_source(recipe, source) == b"prefix {%- if true %}body{%- endif %} suffix"
    with pytest.raises(ValueError, match="one assistant generation span"):
        module._prepare_source(recipe, b"no generation span")


def test_prepare_source_and_annotate_roundtrip(tmp_path):
    module = _load_prepare_templates()
    source = b"{{ messages[0].content }}"
    expected = source + b"{%- mark -%}"
    patch_path = tmp_path / "chat_template.patch.json"
    patch_path.write_text(
        json.dumps(
            {
                "source_sha256": hashlib.sha256(source).hexdigest(),
                "result_sha256": hashlib.sha256(expected).hexdigest(),
                "insertions": [len(source)],
            }
        )
    )
    assert module._prepare_source("glm54", source) == source
    assert module._annotate(source, patch_path) == expected
