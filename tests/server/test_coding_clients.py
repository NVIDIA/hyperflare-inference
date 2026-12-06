# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Coding-client version checks and live acceptance against a Flare endpoint.

Unit tests for docs/api.md version parsing and client --version verification run
unconditionally on CPU. Set FLARE_API_TEST_URL and FLARE_RUN_CLIENT_TESTS=1 to
run the live Codex and Claude Code tasks against an actual Flare endpoint.
Client settings are isolated from personal configuration; tools execute only the
requested temporary-project task.
"""

import json
import os
import re
import shutil
import stat
import subprocess
from pathlib import Path

import pytest

LIVE_CLIENT = pytest.mark.skipif(
    not os.environ.get("FLARE_API_TEST_URL") or os.environ.get("FLARE_RUN_CLIENT_TESTS") != "1",
    reason="requires a native service and explicit coding-client test opt-in",
)
ROOT = Path(__file__).resolve().parents[2]
API_DOC = ROOT / "docs/api.md"
_CLIENT_LABELS = {"codex": "Codex", "claude": "Claude Code"}
_CORE_NUM = r"(?:0|[1-9]\d*)"
_PRERELEASE_ID = (
    r"(?:0|[1-9]\d*"
    r"|\d*[A-Za-z][0-9A-Za-z]*(?:-[0-9A-Za-z]+)*"
    r"|\d+-[0-9A-Za-z]+(?:-[0-9A-Za-z]+)*)"
)
_SEMVER_PATTERN = (
    rf"{_CORE_NUM}\.{_CORE_NUM}\.{_CORE_NUM}"
    rf"(?:-{_PRERELEASE_ID}(?:\.{_PRERELEASE_ID})*)?"
)
_VERSION_END = r"(?!\.[0-9A-Za-z])(?![0-9A-Za-z_+-])"
_QUALIFIED_CLIENTS_RE = re.compile(
    rf"qualified\s+with\s+Codex\s+(?P<codex>{_SEMVER_PATTERN}){_VERSION_END}"
    rf"\s+and\s+Claude\s+Code\s+(?P<claude>{_SEMVER_PATTERN}){_VERSION_END}"
)
_CLI_VERSION_RE = re.compile(
    rf"(?<![0-9A-Za-z._+-])v?(?P<version>{_SEMVER_PATTERN}){_VERSION_END}"
)
TASK = "Inspect calculator.py and test_calculator.py. Fix the addition bug in calculator.py, run python3 -m unittest, and report the result. Use tools to inspect, edit, and test the actual files. Do not modify the tests."
TEST_SOURCE = "import unittest\nfrom calculator import add\n\nclass Addition(unittest.TestCase):\n    def test_add(self):\n        self.assertEqual(add(2, 3), 5)\n        self.assertEqual(add(-1, 1), 0)\n"


def _doc_label(api_doc: Path) -> str:
    if api_doc.is_relative_to(ROOT):
        return api_doc.relative_to(ROOT).as_posix()
    return str(api_doc)


def qualified_client_versions(api_doc: Path = API_DOC) -> dict[str, str]:
    """Read the qualified Codex and Claude Code versions declared in docs/api.md."""
    text = api_doc.read_text(encoding="utf-8")
    matches = list(_QUALIFIED_CLIENTS_RE.finditer(text))
    if not matches:
        raise AssertionError(f"qualified Codex and Claude Code versions not found in {_doc_label(api_doc)}")
    versions = {
        (match.group("codex"), match.group("claude"))
        for match in matches
    }
    if len(versions) > 1:
        raise AssertionError(
            f"conflicting qualified client version declarations in {_doc_label(api_doc)}: {sorted(versions)}"
        )
    codex_version, claude_version = next(iter(versions))
    return {"codex": codex_version, "claude": claude_version}


def parse_client_version(executable: str, output: str) -> str:
    """Extract the reported semantic version from a client --version output."""
    for line in output.splitlines():
        match = _CLI_VERSION_RE.search(line.strip())
        if match:
            return match.group("version")
    raise AssertionError(f"could not parse {executable} version from --version output: {output!r}")


def probe_client_version(executable: str) -> tuple[str, str]:
    """Run `<executable> --version` and return `(parsed_version, raw_output)`."""
    label = _CLIENT_LABELS[executable]
    resolved = shutil.which(executable)
    assert resolved, f"{label} must be installed"
    result = subprocess.run(
        [resolved, "--version"],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, (
        f"{executable} --version failed (exit {result.returncode}): {result.stdout}{result.stderr}"
    )
    output = result.stdout.strip() or result.stderr.strip()
    return parse_client_version(executable, output), output


def verify_client_version(
    executable: str,
    record_property=None,
    *,
    api_doc: Path = API_DOC,
) -> str:
    """Report the installed client version and assert it matches docs/api.md."""
    label = _CLIENT_LABELS[executable]
    doc_name = _doc_label(api_doc)
    expected = qualified_client_versions(api_doc)[executable]
    actual, raw_output = probe_client_version(executable)
    if record_property is not None:
        record_property("client_executable", executable)
        record_property("client_version", actual)
        record_property("qualified_version", expected)
    print(f"{label} {actual} (qualified in {doc_name}: {expected})")
    assert actual == expected, (
        f"{label} version {actual} does not match qualified version {expected} "
        f"in {doc_name} (from --version: {raw_output!r}; update {doc_name} when qualifying {actual})"
    )
    return actual


@pytest.fixture
def project(tmp_path):
    (tmp_path / "calculator.py").write_text("def add(a, b):\n    return a + b + 1\n")
    (tmp_path / "test_calculator.py").write_text(TEST_SOURCE)
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    return tmp_path


def verify(project):
    assert (project / "test_calculator.py").read_text() == TEST_SOURCE
    result = subprocess.run(["python3", "-m", "unittest"], cwd=project, capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "return a + b + 1" not in (project / "calculator.py").read_text()


@LIVE_CLIENT
def test_codex(project, record_property):
    verify_client_version("codex", record_property)
    catalog = ROOT / "docs/clients/codex-models.json"
    base = os.environ["FLARE_API_TEST_URL"].rstrip("/")
    config = {
        "model": "flare", "model_provider": "flare", "model_catalog_json": str(catalog),
        "model_providers.flare.name": "Flare", "model_providers.flare.base_url": base + "/v1",
        "model_providers.flare.wire_api": "responses", "model_providers.flare.supports_websockets": False,
        "model_providers.flare.requires_openai_auth": False, "web_search": "disabled",
        "model_providers.flare.experimental_bearer_token": os.environ.get("FLARE_API_TEST_KEY", "local"),
    }
    command = ["codex", "exec", "--ignore-user-config", "--ephemeral", "--sandbox", "workspace-write", "--json"]
    for key, value in config.items():
        command += ["-c", f"{key}={json.dumps(value)}"]
    result = subprocess.run(command + [TASK], cwd=project, capture_output=True, text=True, timeout=240)
    assert result.returncode == 0, result.stdout + result.stderr
    assert '"type":"turn.completed"' in result.stdout, result.stdout + result.stderr
    events = [json.loads(line) for line in result.stdout.splitlines() if line.startswith("{")]
    assert any("unittest" in e.get("item", {}).get("command", "") for e in events), result.stdout
    verify(project)


@LIVE_CLIENT
@pytest.mark.parametrize("bare", [False, True], ids=["normal", "bare"])
def test_claude_code(project, bare, record_property):
    verify_client_version("claude", record_property)
    settings = project / "client-settings.json"
    settings.write_text(json.dumps({"env": {
        "ANTHROPIC_BASE_URL": os.environ["FLARE_API_TEST_URL"].rstrip("/"),
        "ANTHROPIC_API_KEY": os.environ.get("FLARE_API_TEST_KEY", "local"),
        "ANTHROPIC_MODEL": "fable",
    }}))
    command = [
        "claude", *(["--bare"] if bare else []),
        "--setting-sources", "", "--settings", str(settings),
        "--model", "fable", "--effort", "xhigh",
        "--strict-mcp-config", "--mcp-config", '{"mcpServers":{}}',
        "--no-session-persistence", "--tools", "Read,Edit,Write,Bash",
        "--allowedTools", "Read,Edit,Write,Bash", "--output-format", "json", "-p", TASK,
    ]
    result = subprocess.run(command, cwd=project, capture_output=True, text=True, timeout=240)
    assert result.returncode == 0, result.stdout + result.stderr
    response = json.loads(result.stdout)
    if isinstance(response, list):
        calls = [block for message in response for block in message.get("message", {}).get("content", []) if block.get("type") == "tool_use"]
        assert any("unittest" in call.get("input", {}).get("command", "") for call in calls), response
        response = response[-1]
    assert not response.get("is_error"), response
    verify(project)


def _install_fake_client(bin_dir: Path, name: str, script_body: str) -> Path:
    bin_dir.mkdir(parents=True, exist_ok=True)
    path = bin_dir / name
    path.write_text("#!/bin/sh\n" + script_body, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return path


def test_qualified_client_versions_parses_api_doc(tmp_path):
    versions = qualified_client_versions()
    assert set(versions) == {"codex", "claude"}
    assert all(versions.values())

    wrapped = tmp_path / "api.md"
    wrapped.write_text(
        "The Responses and Messages routes are qualified with Codex 0.162.1-rc-1 and Claude\n"
        "Code 2.1.296; other client versions are not qualified.\n",
        encoding="utf-8",
    )
    assert qualified_client_versions(wrapped) == {
        "codex": "0.162.1-rc-1",
        "claude": "2.1.296",
    }

    missing = tmp_path / "missing.md"
    missing.write_text("No client versions listed here.\n", encoding="utf-8")
    with pytest.raises(AssertionError, match="not found"):
        qualified_client_versions(missing)

    conflicting = tmp_path / "conflicting.md"
    conflicting.write_text(
        "qualified with Codex 0.162.1 and Claude Code 2.1.296.\n"
        "qualified with Codex 0.163.0 and Claude Code 2.1.297.\n",
        encoding="utf-8",
    )
    with pytest.raises(AssertionError, match="conflicting"):
        qualified_client_versions(conflicting)


@pytest.mark.parametrize(
    ("executable", "output", "expected"),
    [
        ("codex", "codex-cli 0.162.1\n", "0.162.1"),
        ("claude", "2.1.296 (Claude Code)\n", "2.1.296"),
        ("codex", "v0.162.1-beta-1\n", "0.162.1-beta-1"),
        ("codex", "codex-cli 0.162.1\nUpdate available: 0.163.0\n", "0.162.1"),
    ],
)
def test_parse_client_version_accepts_known_formats(executable, output, expected):
    assert parse_client_version(executable, output) == expected


@pytest.mark.parametrize(
    "output",
    [
        "",
        "codex-cli dev\n",
        "version 1.2.3.4\n",
        "codex-cli 0.162.1.post0\n",
        "01.2.3\n",
        "1.2.3-01\n",
        "rev1.2.3\n",
        "0.162.1-\n",
    ],
)
def test_parse_client_version_rejects_unrecognized_output(output):
    with pytest.raises(AssertionError, match="could not parse codex version"):
        parse_client_version("codex", output)


@pytest.mark.parametrize(
    ("executable", "script_body"),
    [
        ("codex", "printf 'codex-cli 0.162.1\\n'\n"),
        ("claude", "printf '2.1.296 (Claude Code)\\n'\n"),
        ("codex", "printf 'codex-cli 0.162.1\\n' >&2\n"),
    ],
)
def test_verify_client_version_reports_and_accepts_match(
    tmp_path, monkeypatch, capsys, executable, script_body
):
    api_doc = tmp_path / "api.md"
    api_doc.write_text(
        "The Responses and Messages routes are qualified with Codex 0.162.1 and Claude\n"
        "Code 2.1.296; other client versions are not qualified.\n",
        encoding="utf-8",
    )
    bin_dir = tmp_path / "bin"
    _install_fake_client(bin_dir, executable, script_body)
    monkeypatch.setenv("PATH", str(bin_dir))
    recorded = []

    expected = qualified_client_versions(api_doc)[executable]
    actual = verify_client_version(
        executable,
        lambda key, value: recorded.append((key, value)),
        api_doc=api_doc,
    )
    assert actual == expected
    assert recorded == [
        ("client_executable", executable),
        ("client_version", expected),
        ("qualified_version", expected),
    ]
    out = capsys.readouterr().out
    assert f"{_CLIENT_LABELS[executable]} {expected}" in out
    assert f"qualified in {api_doc}: {expected}" in out


def test_verify_client_version_rejects_mismatch_with_raw_output(tmp_path, monkeypatch, capsys):
    api_doc = tmp_path / "api.md"
    api_doc.write_text(
        "The Responses and Messages routes are qualified with Codex 0.162.1 and Claude\n"
        "Code 2.1.296; other client versions are not qualified.\n",
        encoding="utf-8",
    )
    bin_dir = tmp_path / "bin"
    _install_fake_client(bin_dir, "claude", "printf '2.1.257 (Claude Code)\\n'\n")
    monkeypatch.setenv("PATH", str(bin_dir))
    recorded = []

    with pytest.raises(
        AssertionError,
        match=r"Claude Code version 2\.1\.257 does not match qualified version 2\.1\.296.*2\.1\.257 \(Claude Code\)",
    ):
        verify_client_version(
            "claude",
            lambda key, value: recorded.append((key, value)),
            api_doc=api_doc,
        )
    assert recorded == [
        ("client_executable", "claude"),
        ("client_version", "2.1.257"),
        ("qualified_version", "2.1.296"),
    ]
    assert f"Claude Code 2.1.257 (qualified in {api_doc}: 2.1.296)" in capsys.readouterr().out


@pytest.mark.parametrize(("executable", "label"), [("codex", "Codex"), ("claude", "Claude Code")])
def test_verify_client_version_rejects_missing_binary(tmp_path, monkeypatch, executable, label):
    api_doc = tmp_path / "api.md"
    api_doc.write_text("qualified with Codex 0.162.1 and Claude Code 2.1.296.\n", encoding="utf-8")
    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    monkeypatch.setenv("PATH", str(empty_dir))

    with pytest.raises(AssertionError, match=f"{label} must be installed"):
        verify_client_version(executable, api_doc=api_doc)


def test_verify_client_version_rejects_nonzero_version_exit(tmp_path, monkeypatch):
    api_doc = tmp_path / "api.md"
    api_doc.write_text("qualified with Codex 0.162.1 and Claude Code 2.1.296.\n", encoding="utf-8")
    bin_dir = tmp_path / "bin"
    _install_fake_client(bin_dir, "codex", "printf 'unknown flag --version\\n' >&2\nexit 2\n")
    monkeypatch.setenv("PATH", str(bin_dir))

    with pytest.raises(AssertionError, match=r"codex --version failed \(exit 2\): unknown flag --version"):
        verify_client_version("codex", api_doc=api_doc)


def test_live_client_tests_verify_version_before_invoking_client(tmp_path, monkeypatch):
    bin_dir = tmp_path / "bin"
    sentinel = tmp_path / "unexpected_launch"
    script = (
        f"if [ \"$1\" = \"--version\" ]; then printf '0.0.1\\n'; exit 0; fi\n"
        f"touch {sentinel}\n"
    )
    _install_fake_client(bin_dir, "codex", script)
    _install_fake_client(bin_dir, "claude", script)
    monkeypatch.setenv("PATH", f"{bin_dir}:{os.environ.get('PATH', '')}")
    recorded = []

    with pytest.raises(AssertionError, match=r"Codex version 0\.0\.1 does not match qualified version"):
        test_codex(tmp_path, lambda key, value: recorded.append((key, value)))
    assert not sentinel.exists()
    assert ("client_executable", "codex") in recorded

    for bare in (False, True):
        recorded.clear()
        with pytest.raises(AssertionError, match=r"Claude Code version 0\.0\.1 does not match qualified version"):
            test_claude_code(tmp_path, bare, lambda key, value: recorded.append((key, value)))
        assert not sentinel.exists()
        assert ("client_executable", "claude") in recorded
