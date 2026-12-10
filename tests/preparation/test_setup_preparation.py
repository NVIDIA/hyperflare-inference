# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Preparation setup synchronizes, links, inspects, and upgrades dependencies cleanly."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import subprocess
import sys

import pytest


ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location("setup_preparation", ROOT / "scripts/setup_preparation.py")
setup = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(setup)


def test_setup_defaults_to_sync(monkeypatch):
    calls = []
    monkeypatch.setattr(setup.subprocess, "run", lambda *args, **kwargs: calls.append((args, kwargs)))
    assert setup.main([]) == 0
    assert len(calls) == 1
    command = calls[0][0][0]
    assert command == ["uv", "sync", "--extra", "prepare", "--extra", "test"]
    assert calls[0][1]["env"]["BUILD_NVEP"] == "0"
    assert calls[0][1]["env"]["FLASHINFER_BUILD_NO_PIP"] == "1"
    assert calls[0][1]["cwd"] == ROOT
    assert calls[0][1]["check"] is True


def test_setup_upgrade_advances_flashinfer_and_rebuilds_heliopause(monkeypatch):
    calls = []
    monkeypatch.setattr(setup.subprocess, "run", lambda *args, **kwargs: calls.append((args, kwargs)))
    assert setup.main(["upgrade"]) == 0
    assert len(calls) == 1
    assert calls[0][0][0] == [
        "uv",
        "sync",
        "--extra",
        "prepare",
        "--extra",
        "test",
        "--upgrade-package",
        "flashinfer-python",
        "--reinstall-package",
        "flare-heliopause",
    ]


def test_setup_link_overlays_editable_flashinfer(monkeypatch, tmp_path):
    fi_dir = tmp_path / "flashinfer"
    fi_dir.mkdir()
    (fi_dir / "pyproject.toml").write_text("[project]\nname='flashinfer-python'\n", encoding="utf-8")
    calls = []
    monkeypatch.setattr(setup.subprocess, "run", lambda *args, **kwargs: calls.append((args, kwargs)))
    assert setup.main(["link", "--flashinfer", str(fi_dir), "--no-sync"]) == 0
    assert len(calls) == 1
    cmd = calls[0][0][0]
    assert cmd[:4] == ["uv", "pip", "install", "--python"]
    assert "--no-deps" in cmd and "-e" in cmd and str(fi_dir.resolve()) in cmd


@pytest.mark.parametrize("error", [OSError("uv unavailable"), subprocess.CalledProcessError(1, "uv")])
def test_failed_sync_reports_error(monkeypatch, capsys, error):
    calls = 0

    def fail(*_args, **_kwargs):
        nonlocal calls
        calls += 1
        raise error

    monkeypatch.setattr(setup.subprocess, "run", fail)
    assert setup.main([]) == 1
    assert calls == 1
    assert str(error) in capsys.readouterr().err


def test_depends_on_resolves_open_merged_and_untrusted_flashinfer_pr():
    spec = importlib.util.spec_from_file_location(
        "flare_depends_on", ROOT / "scripts/depends_on.py"
    )
    mod = importlib.util.module_from_spec(spec)
    sys.modules["flare_depends_on"] = mod
    spec.loader.exec_module(mod)

    open_sha = "b" * 40
    merged_sha = "a" * 40

    def fake_api(path: str, _token: str | None) -> dict:
        if path == "repos/local-inference-lab/flashinfer/pulls/301":
            return {
                "state": "open",
                "merged": False,
                "author_association": "MEMBER",
                "head": {"sha": open_sha},
            }
        if path == "repos/local-inference-lab/flashinfer/pulls/303":
            return {
                "state": "open",
                "merged": False,
                "author_association": "NONE",
                "head": {"sha": open_sha},
            }
        if path == "repos/local-inference-lab/flashinfer/pulls/302":
            return {
                "state": "closed",
                "merged": True,
                "merge_commit_sha": merged_sha,
                "head": {"sha": merged_sha},
            }
        raise AssertionError(f"unexpected path {path}")

    open_res = mod.resolve_dependencies(
        "Depends-On: local-inference-lab/flashinfer#301\n",
        api_get=fake_api,
    )
    assert len(open_res) == 1
    assert open_res[0].status == "needs_override"
    assert open_res[0].fetch_ref == "refs/pull/301/head"

    untrusted_res = mod.resolve_dependencies(
        "Depends-On: local-inference-lab/flashinfer#303\n",
        api_get=fake_api,
    )
    assert len(untrusted_res) == 1 and untrusted_res[0].status == "blocked"

    merged_res = mod.resolve_dependencies(
        "Depends-On: https://github.com/local-inference-lab/flashinfer/pull/302\n",
        api_get=fake_api,
    )
    assert len(merged_res) == 1 and merged_res[0].status == "satisfied"

    bad_res = mod.resolve_dependencies(
        "Depends-On: other-org/other-repo#9\n",
        api_get=fake_api,
    )
    assert len(bad_res) == 1 and bad_res[0].status == "blocked"
