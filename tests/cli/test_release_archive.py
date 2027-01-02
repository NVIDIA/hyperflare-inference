# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Packaging tests for native binary release archives."""

from __future__ import annotations

import json
import pathlib
import subprocess
import sys
import tarfile
import xml.etree.ElementTree as ET
import zipfile

import pytest


ROOT = pathlib.Path(__file__).resolve().parents[2]
ARCHIVE_SCRIPT = ROOT / "packaging/archive.py"


def _has_rust_docs() -> bool:
    try:
        sysroot = pathlib.Path(
            subprocess.check_output(["rustc", "--print", "sysroot"], text=True).strip()
        )
    except (OSError, subprocess.CalledProcessError):
        return False
    docs = sysroot / "share/doc/rust"
    return (docs / "COPYRIGHT-library.html").is_file() or (docs / "COPYRIGHT.html").is_file()


def _create_nuget_fixture(root: pathlib.Path) -> pathlib.Path:
    nuget_dir = root / "nuget"
    packages = ET.parse(ROOT / "flare-winui/packages.config").getroot().findall("package")
    for package in packages:
        pkg_dir = nuget_dir / f"{package.get('id')}.{package.get('version')}"
        pkg_dir.mkdir(parents=True)
        (pkg_dir / "LICENSE.txt").write_text("Fixture license text.\n", encoding="utf-8")
    return nuget_dir


def test_archive_rejects_invalid_flag_combinations(tmp_path: pathlib.Path):
    cli_bin = tmp_path / "flare.exe"
    app_bin = tmp_path / "flare-app.exe"
    cli_bin.write_bytes(b"cli")
    app_bin.write_bytes(b"app")
    nuget_dir = _create_nuget_fixture(tmp_path)

    cases = [
        (["--target", "x86_64-pc-windows-msvc", "--output", str(tmp_path / "a.zip")], "at least one of --binary or --desktop-binary"),
        (
            ["--desktop-binary", str(app_bin), "--target", "x86_64-pc-windows-msvc", "--output", str(tmp_path / "b.zip")],
            "--desktop-binary and --winui-packages must be specified together",
        ),
        (
            ["--binary", str(cli_bin), "--winui-packages", str(nuget_dir), "--target", "x86_64-pc-windows-msvc", "--output", str(tmp_path / "c.zip")],
            "--desktop-binary and --winui-packages must be specified together",
        ),
        (
            [
                "--binary", str(cli_bin),
                "--desktop-binary", str(app_bin),
                "--winui-packages", str(nuget_dir),
                "--target", "x86_64-unknown-linux-gnu",
                "--output", str(tmp_path / "d.zip"),
            ],
            "has no desktop archive",
        ),
    ]
    for extra_args, expected_error in cases:
        result = subprocess.run(
            [sys.executable, str(ARCHIVE_SCRIPT), *extra_args],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        assert result.returncode != 0
        assert expected_error in result.stderr


@pytest.mark.parametrize("target", ["x86_64-pc-windows-msvc", "aarch64-pc-windows-msvc"])
def test_windows_release_archive_bundles_cli_and_desktop_with_notices(
    tmp_path: pathlib.Path,
    target: str,
):
    if not _has_rust_docs():
        pytest.skip("rust-docs component is not installed")
    cli_bin = tmp_path / "flare.exe"
    app_bin = tmp_path / "flare-app.exe"
    cli_bin.write_bytes(b"cli-binary")
    app_bin.write_bytes(b"desktop-binary")
    nuget_dir = _create_nuget_fixture(tmp_path)
    output = tmp_path / f"flare-{target}.zip"

    result = subprocess.run(
        [
            sys.executable,
            str(ARCHIVE_SCRIPT),
            "--binary",
            str(cli_bin),
            "--desktop-binary",
            str(app_bin),
            "--winui-packages",
            str(nuget_dir),
            "--target",
            target,
            "--output",
            str(output),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    with zipfile.ZipFile(output) as archive:
        names = set(archive.namelist())
        for required in (
            "flare/flare.exe",
            "flare/flare-app.exe",
            "flare/LICENSE",
            "flare/NOTICE",
            "flare/THIRD_PARTY_NOTICES.md",
            "flare/licenses/Oniguruma.txt",
            "flare/licenses/PyTorch.txt",
            "flare/third_party/rust/README.md",
            "flare/third_party/rust/packages.json",
            "flare/third_party/rust-standard-library/version.txt",
            "flare/third_party/nuget/README.md",
        ):
            assert required in names, f"missing {required}"
        assert "flare/Flare.exe" not in names
        assert archive.read("flare/flare.exe") == b"cli-binary"
        assert archive.read("flare/flare-app.exe") == b"desktop-binary"
        rust_readme = archive.read("flare/third_party/rust/README.md").decode("utf-8")
        for manifest in (
            "flare-cli/Cargo.toml",
            "flare-winui/bridge/Cargo.toml",
            "flare-winui/launcher/Cargo.toml",
        ):
            assert manifest in rust_readme
        packages = json.loads(archive.read("flare/third_party/rust/packages.json").decode("utf-8"))
        package_names = {entry["name"] for entry in packages}
        assert "clap" in package_names
        assert "zip" in package_names


def test_cli_only_archives_preserve_linux_and_windows_layouts(tmp_path: pathlib.Path):
    if not _has_rust_docs():
        pytest.skip("rust-docs component is not installed")
    binary = tmp_path / "flare"
    binary.write_bytes(b"cli-only")

    linux_out = tmp_path / "flare-linux.tgz"
    subprocess.run(
        [
            sys.executable,
            str(ARCHIVE_SCRIPT),
            "--binary",
            str(binary),
            "--target",
            "x86_64-unknown-linux-gnu",
            "--output",
            str(linux_out),
        ],
        cwd=ROOT,
        check=True,
    )
    with tarfile.open(linux_out, "r:gz") as archive:
        names = set(archive.getnames())
        assert "flare/flare" in names
        assert "flare/flare-app.exe" not in names
        assert "flare/third_party/nuget/README.md" not in names

    win_out = tmp_path / "flare-windows-cli.zip"
    subprocess.run(
        [
            sys.executable,
            str(ARCHIVE_SCRIPT),
            "--binary",
            str(binary),
            "--target",
            "x86_64-pc-windows-msvc",
            "--output",
            str(win_out),
        ],
        cwd=ROOT,
        check=True,
    )
    with zipfile.ZipFile(win_out) as archive:
        names = set(archive.namelist())
        assert "flare/flare.exe" in names
        assert "flare/flare-app.exe" not in names
        assert "flare/third_party/nuget/README.md" not in names
