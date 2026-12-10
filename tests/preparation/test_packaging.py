# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU preparation core and command-line smoke checks."""

from __future__ import annotations

import pathlib
import subprocess
import sys
import tomllib


ROOT = pathlib.Path(__file__).resolve().parents[2]


def test_pyproject_declares_preparation_entrypoint_and_cores():
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text())
    includes = set(pyproject["tool"]["setuptools"]["packages"]["find"]["include"])

    assert pyproject["project"]["name"] == "ignition"
    assert "ignition*" in includes
    assert not any(name.startswith(("flare", "serve")) for name in includes)
    assert pyproject["project"]["dependencies"] == []
    assert pyproject["project"]["scripts"] == {"ignition-core": "ignition.__main__:main"}


def test_pyproject_tracks_flashinfer_main_and_exact_pins_main_deps():
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    fi = pyproject["tool"]["uv"]["sources"]["flashinfer-python"]
    assert fi == {
        "git": "https://github.com/local-inference-lab/flashinfer.git",
        "branch": "main",
    }
    prepare = pyproject["project"]["optional-dependencies"]["prepare"]
    for prefix in (
        "torch==",
        "torchvision==",
        "transformers[torch,vision,chat_template]==",
        "nvidia-cutlass-dsl[cu13]==",
        "cuda-python==",
        "cuda-tile[tileiras]==",
        "safetensors==",
        "tokenizers==",
        "huggingface-hub==",
        "accelerate==",
        "Pillow==",
    ):
        assert any(dep.startswith(prefix) for dep in prepare), f"missing exact pin {prefix} in prepare extra"
    overrides = pyproject["tool"]["uv"]["override-dependencies"]
    assert any(
        "nvidia-cublas==" in item and "sys_platform == 'linux'" in item
        for item in overrides
    )


def test_core_import_has_no_runtime_or_cuda_side_effects():
    result = subprocess.run(
        [sys.executable, "-c", "import sys, ignition; "
         "assert ignition.__all__ == ['__version__']; "
         "assert 'torch' not in sys.modules; "
         "assert 'flare_heliopause' not in sys.modules; "
         "assert not any(n == 'serve' or n.startswith('serve.') for n in sys.modules)"],
        cwd=ROOT, check=False, capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stderr
    assert not (ROOT / "serve").exists()


def test_server_cli_help_does_not_prepare_model():
    result = subprocess.run(
        [sys.executable, "-m", "ignition", "--help"],
        cwd=ROOT, check=False, capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stderr
    for command in ("export", "debug-serve", "bench"):
        assert f"\n    {command} " in result.stdout
    for command in ("serve", "run", "prepare", "plan", "models", "pull", "status", "config", "skill"):
        assert f"\n    {command} " not in result.stdout


def test_depends_on_parser_and_gate_logic():
    import importlib.util

    spec = importlib.util.spec_from_file_location("depends_on", ROOT / "scripts/depends_on.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["depends_on"] = mod
    spec.loader.exec_module(mod)

    refs = mod.parse_depends_on(
        "Intro\nDepends-On: local-inference-lab/flashinfer#324\n"
        "depends-on: https://github.com/local-inference-lab/flashinfer/pull/324\n"
    )
    assert len(refs) == 1
    assert refs[0].repo == "local-inference-lab/flashinfer"
    assert refs[0].number == 324

    def fake_api_open(path, _token):
        assert path == "repos/local-inference-lab/flashinfer/pulls/324"
        return {
            "state": "open",
            "merged": False,
            "author_association": "MEMBER",
            "head": {"sha": "a" * 40},
            "merge_commit_sha": None,
        }

    res_open = mod.resolve_dependencies(
        "Depends-On: local-inference-lab/flashinfer#324",
        api_get=fake_api_open,
    )
    assert len(res_open) == 1
    assert res_open[0].status == "needs_override"
    assert res_open[0].fetch_ref == "refs/pull/324/head"

    # Untrusted open PR without label must block on self-hosted runners.
    def fake_api_untrusted(path, _token):
        return {
            "state": "open",
            "merged": False,
            "author_association": "FIRST_TIME_CONTRIBUTOR",
            "head": {"sha": "b" * 40},
            "merge_commit_sha": None,
        }

    res_untrusted = mod.resolve_dependencies(
        "Depends-On: local-inference-lab/flashinfer#324",
        require_trusted=True,
        allow_label_present=False,
        api_get=fake_api_untrusted,
    )
    assert res_untrusted[0].status == "blocked"

    # Merged PR is immediately satisfied because CI resolves upstream main directly.
    def fake_api_merged(path, _token):
        return {
            "state": "closed",
            "merged": True,
            "author_association": "MEMBER",
            "head": {"sha": "c" * 40},
            "merge_commit_sha": "d" * 40,
        }

    res_merged = mod.resolve_dependencies(
        "Depends-On: local-inference-lab/flashinfer#324",
        api_get=fake_api_merged,
    )
    assert res_merged[0].status == "satisfied"
