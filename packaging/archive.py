# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Package native Flare executables and their license notices as tgz or zip.

Pass `--binary` to package the `flare` CLI (`flare` on Linux, `flare.exe` on
Windows). Pass `--desktop-binary` with `--winui-packages` to include the
single-file Windows desktop launcher as `flare-app.exe` with its Rust and NuGet
license notices. Both flags may be combined to build the Windows release
archive containing `flare.exe` and `flare-app.exe`.
"""

import argparse
from pathlib import Path
import shutil
import tarfile
import tempfile
import zipfile

from licenses import (
    CLI_MANIFESTS, ROOT, TARGETS, WINUI_MANIFESTS, WINUI_TARGETS, collect, nuget_notices, toolchain_notices,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--binary", type=Path,
        help="path to the native flare CLI executable built with the current Cargo lockfile and rustc",
    )
    parser.add_argument(
        "--desktop-binary", type=Path,
        help="path to the single-file Windows desktop launcher (packaged as flare-app.exe); "
             "requires --winui-packages",
    )
    parser.add_argument("--target", choices=sorted({*TARGETS, *WINUI_TARGETS}), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--winui-packages", type=Path, metavar="DIR",
        help="directory holding the NuGet packages restored from flare-winui/packages.config; "
             "requires --desktop-binary",
    )
    args = parser.parse_args()
    has_cli = args.binary is not None
    has_desktop = args.desktop_binary is not None
    if not has_cli and not has_desktop:
        parser.error("at least one of --binary or --desktop-binary is required")
    if has_desktop != (args.winui_packages is not None):
        parser.error("--desktop-binary and --winui-packages must be specified together")
    if has_cli and args.target not in TARGETS:
        parser.error(f"--target {args.target} has no CLI archive")
    if has_desktop and args.target not in WINUI_TARGETS:
        parser.error(f"--target {args.target} has no desktop archive")
    if has_cli and not args.binary.is_file():
        parser.error("--binary must identify the executable built with the current Cargo lockfile and rustc")
    if has_desktop and not args.desktop_binary.is_file():
        parser.error(
            "--desktop-binary must identify the desktop launcher built with the current Cargo lockfile and rustc"
        )
    if args.output.exists():
        parser.error("--output already exists")
    if not str(args.output).endswith((".zip", ".tgz", ".tar.gz")):
        parser.error("--output must end in .zip, .tgz, or .tar.gz")
    manifests = ()
    if has_cli:
        manifests += CLI_MANIFESTS
    if has_desktop:
        manifests += WINUI_MANIFESTS
    with tempfile.TemporaryDirectory(prefix="flare-release-") as directory:
        stage = Path(directory) / "flare"
        stage.mkdir()
        if has_cli:
            cli_name = "flare.exe" if "windows" in args.target else "flare"
            shutil.copy2(args.binary, stage / cli_name)
        if has_desktop:
            shutil.copy2(args.desktop_binary, stage / "flare-app.exe")
        for name in ("LICENSE", "NOTICE", "THIRD_PARTY_NOTICES.md"):
            shutil.copyfile(ROOT / name, stage / name)
        shutil.copytree(ROOT / "helios/licenses", stage / "licenses")
        collect(stage / "third_party/rust", [args.target], manifests)
        toolchain_notices(stage / "third_party/rust-standard-library")
        if has_desktop:
            nuget_notices(stage / "third_party/nuget", args.winui_packages)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        if args.output.suffix == ".zip":
            with zipfile.ZipFile(args.output, "w", compression=zipfile.ZIP_DEFLATED) as archive:
                for file in sorted(stage.rglob("*")):
                    if file.is_file():
                        archive.write(file, file.relative_to(stage.parent))
        else:
            with tarfile.open(args.output, "w:gz") as archive:
                archive.add(stage, arcname="flare")
    print(args.output)


if __name__ == "__main__":
    main()
