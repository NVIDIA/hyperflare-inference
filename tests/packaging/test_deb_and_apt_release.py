# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU-only tests for Debian packaging helpers, APT repository signing, and release workflow."""

from __future__ import annotations

import gzip
import hashlib
import io
import lzma
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import tempfile

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "packaging"))

import apt_repo  # noqa: E402


def _ar_entry(name: str, payload: bytes) -> bytes:
    header = (
        f"{name:<16}"
        f"{'0':<12}"
        f"{'0':<6}"
        f"{'0':<6}"
        f"{'100644':<8}"
        f"{len(payload):<10}"
        "`\n"
    ).encode("ascii")
    assert len(header) == 60
    pad = b"\n" if len(payload) % 2 == 1 else b""
    return header + payload + pad


def _make_tar_bytes(files: dict[str, bytes], *, compression: str = ".xz") -> bytes:
    buf = io.BytesIO()
    mode = {"": "w:", ".gz": "w:gz", ".xz": "w:xz"}[compression]
    with tarfile.open(fileobj=buf, mode=mode) as tf:
        for name, content in files.items():
            info = tarfile.TarInfo(name=name)
            info.size = len(content)
            info.mtime = 1700000000
            info.mode = 0o644
            tf.addfile(info, io.BytesIO(content))
    return buf.getvalue()


def _make_deb(
    dest: Path,
    *,
    package: str = "flare-inference",
    version: str = "1.2.3-1",
    architecture: str = "amd64",
    payload_bytes: bytes = b"#!/bin/sh\necho flare 1.2.3\n",
    control_compression: str = ".xz",
    extra_control: str = "",
) -> Path:
    control_text = (
        f"Package: {package}\n"
        f"Version: {version}\n"
        f"Architecture: {architecture}\n"
        "Maintainer: Release Maintainer <maintainer@example.org>\n"
        "Installed-Size: 42\n"
        "Depends: libc6 (>= 2.35), ca-certificates\n"
        "Section: utils\n"
        "Priority: optional\n"
        f"{extra_control}"
        "Description: native inference server for prepared Flare model packages\n"
        " Runs prepared CUDA graphs on supported NVIDIA GPUs.\n"
        " .\n"
        " Requires a compatible NVIDIA driver.\n"
    ).encode("utf-8")
    control_tar = _make_tar_bytes({"./control": control_text}, compression=control_compression)
    data_tar = _make_tar_bytes({"./usr/bin/flare": payload_bytes}, compression=".xz")
    archive = (
        b"!<arch>\n"
        + _ar_entry("debian-binary", b"2.0\n")
        + _ar_entry(f"control.tar{control_compression}", control_tar)
        + _ar_entry("data.tar.xz", data_tar)
    )
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(archive)
    return dest


def _corrupt_deflate(data: bytes) -> bytes:
    """Corrupt a gzip stream's deflate body: block type 0b11 is reserved, so any
    decompressor fails immediately while the 10-byte gzip header stays intact."""
    assert len(data) > 40
    return data[:10] + b"\xff\xff" + data[12:]


def _generate_ephemeral_gpg_key(
    tmp_path: Path,
    *,
    name: str = "Flare Test Release <test@example.org>",
    passphrase: str = "",
) -> Path:
    if shutil.which("gpg") is None or shutil.which("gpgv") is None:
        pytest.skip("gpg and gpgv are required for GPG signing tests")
    # Keep GNUPGHOME short so S.gpg-agent never exceeds Linux's 108-byte AF_UNIX limit.
    short_base = "/tmp" if len(tempfile.gettempdir()) > 60 and Path("/tmp").is_dir() else None
    tmp_path.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="fgpg-", dir=short_base) as gpg_dir:
        os.chmod(gpg_dir, 0o700)
        env = os.environ.copy()
        env["GNUPGHOME"] = gpg_dir
        subprocess.run(
            [
                "gpg",
                "--batch",
                "--passphrase",
                passphrase,
                "--quick-generate-key",
                name,
                "rsa3072",
                "sign",
                "1d",
            ],
            env=env,
            check=True,
            capture_output=True,
        )
        key_file = tmp_path / "signing.key"
        export_cmd = ["gpg", "--batch", "--yes", "--armor", "--export-secret-keys"]
        if passphrase:
            export_cmd.extend(["--pinentry-mode", "loopback", "--passphrase", passphrase])
        exported = subprocess.run(export_cmd, env=env, check=True, capture_output=True)
        key_file.write_bytes(exported.stdout)
        os.chmod(key_file, 0o600)
        return key_file


def test_read_deb_control_parses_xz_gz_and_rejects_malformed_inputs(tmp_path):
    deb_xz = _make_deb(tmp_path / "flare_1.0.0-1_amd64.deb", version="1.0.0-1", control_compression=".xz")
    deb_gz = _make_deb(tmp_path / "flare_1.0.0-1_arm64.deb", version="1.0.0-1", architecture="arm64", control_compression=".gz")

    fields_xz = dict(apt_repo.read_deb_control(deb_xz))
    assert fields_xz["Package"] == "flare-inference"
    assert fields_xz["Version"] == "1.0.0-1"
    assert fields_xz["Architecture"] == "amd64"
    assert "Requires a compatible NVIDIA driver." in fields_xz["Description"]

    fields_gz = dict(apt_repo.read_deb_control(deb_gz))
    assert fields_gz["Architecture"] == "arm64"

    # Symlink rejected
    link = tmp_path / "link.deb"
    link.symlink_to(deb_xz)
    with pytest.raises(apt_repo.AptRepoError, match="symlink"):
        apt_repo.read_deb_control(link)

    # Not an ar archive
    bad = tmp_path / "bad.deb"
    bad.write_bytes(b"not-a-deb")
    with pytest.raises(apt_repo.AptRepoError, match="ar archive"):
        apt_repo.read_deb_control(bad)

    # Embedded blank-line stanza injection rejected
    injected = _make_deb(
        tmp_path / "injected.deb",
        extra_control="\nPackage: forged\n",
    )
    with pytest.raises(apt_repo.AptRepoError, match="blank line"):
        apt_repo.read_deb_control(injected)

    # Embedded index field rejected
    index_field = _make_deb(
        tmp_path / "index_field.deb",
        extra_control="Filename: pool/evil.deb\n",
    )
    with pytest.raises(apt_repo.AptRepoError, match="must not declare index field"):
        apt_repo.read_deb_control(index_field)

    # Bare CR and whitespace-only continuation line rejected
    bare_cr = _make_deb(tmp_path / "bare_cr.deb", extra_control="Homepage: https://a\rb\n")
    with pytest.raises(apt_repo.AptRepoError, match="bare carriage return"):
        apt_repo.read_deb_control(bare_cr)

    ws_cont = _make_deb(tmp_path / "ws_cont.deb", extra_control="Homepage: https://a\n   \n")
    with pytest.raises(apt_repo.AptRepoError, match="whitespace-only continuation"):
        apt_repo.read_deb_control(ws_cont)

    # Traversal control path inside control.tar rejected (never normalized via lstrip)
    bad_tar = _make_tar_bytes({"../control": b"Package: a\nVersion: 1\nArchitecture: amd64\nDescription: d\n"})
    traversal_deb = tmp_path / "traversal.deb"
    traversal_deb.write_bytes(
        b"!<arch>\n"
        + _ar_entry("debian-binary", b"2.0\n")
        + _ar_entry("control.tar.xz", bad_tar)
        + _ar_entry("data.tar.xz", _make_tar_bytes({"./a": b"1"}))
    )
    with pytest.raises(apt_repo.AptRepoError, match="lacks a control file"):
        apt_repo.read_deb_control(traversal_deb)

    # Duplicate control.tar.* members rejected
    good_tar = _make_tar_bytes({"./control": b"Package: a\nVersion: 1\nArchitecture: amd64\nDescription: d\n"})
    dup_ctrl_deb = tmp_path / "dup_ctrl.deb"
    dup_ctrl_deb.write_bytes(
        b"!<arch>\n"
        + _ar_entry("debian-binary", b"2.0\n")
        + _ar_entry("control.tar.xz", good_tar)
        + _ar_entry("control.tar.gz", good_tar)
        + _ar_entry("data.tar.xz", _make_tar_bytes({"./a": b"1"}))
    )
    with pytest.raises(apt_repo.AptRepoError, match="multiple control.tar"):
        apt_repo.read_deb_control(dup_ctrl_deb)

    # Invalid version rejected
    bad_ver = _make_deb(tmp_path / "bad_ver.deb", version="not-a-version")
    with pytest.raises(apt_repo.AptRepoError, match="invalid Debian Version"):
        apt_repo.read_deb_control(bad_ver)

    # Epoch stripped from pool filename cleanly (no %3a double encoding)
    assert apt_repo.pool_relpath_for("main", "flare-inference", "1:2.0.0-1", "amd64") == (
        "pool/main/f/flare-inference/flare-inference_2.0.0-1_amd64.deb"
    )


def test_apt_repo_multi_arch_reproducible_incremental_and_conflict_guards(tmp_path):
    deb_amd64_v1 = _make_deb(
        tmp_path / "in/flare-inference_1.0.0-1_amd64.deb",
        version="1.0.0-1",
        architecture="amd64",
        payload_bytes=b"amd64-v1",
    )
    deb_arm64_v1 = _make_deb(
        tmp_path / "in/flare-inference_1.0.0-1_arm64.deb",
        version="1.0.0-1",
        architecture="arm64",
        payload_bytes=b"arm64-v1",
    )
    deb_all = _make_deb(
        tmp_path / "in/flare-common_1.0.0-1_all.deb",
        package="flare-common",
        version="1.0.0-1",
        architecture="all",
        payload_bytes=b"common-v1",
    )

    # Must fail closed when neither signing key nor --unsigned is given.
    with pytest.raises(apt_repo.AptRepoError, match="signing requires"):
        apt_repo.build_repo([deb_amd64_v1], tmp_path / "fail-unsigned")

    # Deterministic unsigned builds at fixed SOURCE_DATE_EPOCH are byte-identical.
    repo_a = tmp_path / "repo-a"
    repo_b = tmp_path / "repo-b"
    apt_repo.build_repo(
        [deb_amd64_v1, deb_arm64_v1, deb_all],
        repo_a,
        source_date_epoch=1765000000,
        unsigned=True,
    )
    apt_repo.build_repo(
        [deb_arm64_v1, deb_all, deb_amd64_v1],
        repo_b,
        source_date_epoch=1765000000,
        unsigned=True,
    )
    for rel in (
        "dists/noble/Release",
        "dists/noble/main/binary-amd64/Packages",
        "dists/noble/main/binary-amd64/Packages.gz",
        "dists/noble/main/binary-amd64/Packages.xz",
        "dists/noble/main/binary-arm64/Packages",
        "dists/noble/main/binary-arm64/Packages.gz",
        "dists/noble/main/binary-arm64/Packages.xz",
    ):
        assert (repo_a / rel).read_bytes() == (repo_b / rel).read_bytes()

    summary = apt_repo.verify_repo(repo_a, allow_unsigned=True)
    assert summary["packages_by_arch"] == {"amd64": 2, "arm64": 2}
    assert summary["signed"] is False
    assert (
        lzma.decompress((repo_a / "dists/noble/main/binary-amd64/Packages.xz").read_bytes())
        == (repo_a / "dists/noble/main/binary-amd64/Packages").read_bytes()
    )

    # Incremental in-place update preserves v1 and adds v2 cleanly.
    deb_amd64_v2 = _make_deb(
        tmp_path / "in/flare-inference_1.1.0-1_amd64.deb",
        version="1.1.0-1",
        architecture="amd64",
        payload_bytes=b"amd64-v2",
    )
    apt_repo.build_repo(
        [deb_amd64_v2, deb_amd64_v1],  # duplicate identical v1 is idempotent
        repo_a,
        existing=repo_a,
        source_date_epoch=1765000100,
        unsigned=True,
    )
    summary2 = apt_repo.verify_repo(repo_a, allow_unsigned=True)
    assert summary2["packages_by_arch"] == {"amd64": 3, "arm64": 2}

    # Conflicting bytes for an already-published (Package, Version, Arch) fail closed
    # without mutating the existing repository.
    before_release = (repo_a / "dists/noble/Release").read_bytes()
    deb_amd64_v1_conflict = _make_deb(
        tmp_path / "conflict/flare-inference_1.0.0-1_amd64.deb",
        version="1.0.0-1",
        architecture="amd64",
        payload_bytes=b"TAMPERED-v1",
    )
    with pytest.raises(apt_repo.AptRepoError, match="conflicting .deb files"):
        apt_repo.build_repo(
            [deb_amd64_v1_conflict],
            repo_a,
            existing=repo_a,
            source_date_epoch=1765000200,
            unsigned=True,
        )
    assert (repo_a / "dists/noble/Release").read_bytes() == before_release

    # Nonexistent explicit --existing must fail closed rather than silently creating a fresh repo.
    with pytest.raises(apt_repo.AptRepoError, match="does not exist"):
        apt_repo.build_repo([deb_amd64_v1], tmp_path / "no-existing-out", existing=tmp_path / "absent", unsigned=True)

    # Symlink at --output or --existing must fail closed without touching target.
    real_target = tmp_path / "real-target"
    real_target.mkdir()
    marker = real_target / "keep.txt"
    marker.write_text("safe", encoding="utf-8")
    sym_out = tmp_path / "sym-out"
    sym_out.symlink_to(real_target)
    with pytest.raises(apt_repo.AptRepoError, match="symlink"):
        apt_repo.build_repo([deb_amd64_v1], sym_out, unsigned=True)
    assert marker.read_text(encoding="utf-8") == "safe"
    with pytest.raises(apt_repo.AptRepoError, match="symlink"):
        apt_repo.build_repo([deb_amd64_v1], tmp_path / "fresh-out", existing=sym_out, unsigned=True)


def test_corrupt_deflate_reports_control_and_index_errors(tmp_path):
    # read_deb_control: a corrupt deflate body inside control.tar.gz must fail closed as
    # AptRepoError (raw zlib.error previously escaped every handler).
    control_gz = _make_tar_bytes(
        {"./control": b"Package: a\nVersion: 1\nArchitecture: amd64\nDescription: d\n"},
        compression=".gz",
    )
    corrupt_deb = tmp_path / "corrupt-gz-control.deb"
    corrupt_deb.write_bytes(
        b"!<arch>\n"
        + _ar_entry("debian-binary", b"2.0\n")
        + _ar_entry("control.tar.gz", _corrupt_deflate(control_gz))
        + _ar_entry("data.tar.xz", _make_tar_bytes({"./a": b"1"}))
    )
    with pytest.raises(apt_repo.AptRepoError, match="failed to read control archive"):
        apt_repo.read_deb_control(corrupt_deb)

    # Valid gzip control archives keep parsing.
    valid_gz_deb = _make_deb(tmp_path / "valid-gz-control.deb", control_compression=".gz")
    assert dict(apt_repo.read_deb_control(valid_gz_deb))["Architecture"] == "amd64"

    with pytest.raises(apt_repo.AptRepoError, match="Packages.gz: failed to decompress"):
        apt_repo._decompress_bounded(_corrupt_deflate(gzip.compress(bytes(range(64)))),
                                     fmt="gz", source="Packages.gz")


@pytest.mark.parametrize(("text", "error"), [
    ("Suite: noble\nSuite: noble\n", "duplicate Release header"),
    ("SHA256:\nSHA256:\n", "duplicate Release hash section"),
])
def test_release_parser_rejects_duplicate_fields(text, error):
    with pytest.raises(apt_repo.AptRepoError, match=error):
        apt_repo._parse_release(text)


def test_apt_repo_gpg_signing_verification_passphrase_and_tamper_rejection(tmp_path, monkeypatch):
    deb_amd64 = _make_deb(
        tmp_path / "in/flare-inference_2.0.0-1_amd64.deb",
        version="2.0.0-1",
        architecture="amd64",
        payload_bytes=b"amd64-v2",
    )
    deb_arm64 = _make_deb(
        tmp_path / "in/flare-inference_2.0.0-1_arm64.deb",
        version="2.0.0-1",
        architecture="arm64",
        payload_bytes=b"arm64-v2",
    )

    key_file = _generate_ephemeral_gpg_key(
        tmp_path / "gpg-pass",
        name="Flare Passphrase Signer <sign@example.org>",
        passphrase="test-passphrase-value",
    )
    repo_dir = tmp_path / "signed-repo"
    monkeypatch.setenv("TEST_APT_PASSPHRASE", "test-passphrase-value")

    rc = apt_repo.main(
        [
            "build",
            "--output",
            str(repo_dir),
            "--suite",
            "noble",
            "--component",
            "main",
            "--architectures",
            "amd64,arm64",
            "--source-date-epoch",
            "1765001000",
            "--valid-days",
            "30",
            "--gpg-private-key-file",
            str(key_file),
            "--gpg-passphrase-env",
            "TEST_APT_PASSPHRASE",
            str(deb_amd64),
            str(deb_arm64),
        ]
    )
    assert rc == 0

    for required in (
        "flare-archive-keyring.asc",
        "flare-archive-keyring.gpg",
        "dists/noble/Release",
        "dists/noble/Release.gpg",
        "dists/noble/InRelease",
    ):
        assert (repo_dir / required).is_file()

    # Verify succeeds via CLI (binary keyring) AND via ASCII-armored keyring (.asc).
    assert apt_repo.main(["verify", str(repo_dir)]) == 0
    summary = apt_repo.verify_repo(repo_dir, keyring=repo_dir / "flare-archive-keyring.asc")
    assert summary["signed"] is True
    assert summary["packages_by_arch"] == {"amd64": 1, "arm64": 1}

    # Wrong keyring fails cryptographic signature verification.
    other_key_file = _generate_ephemeral_gpg_key(
        tmp_path / "gpg-other",
        name="Other Unrelated Key <other@example.org>",
    )
    other_repo = tmp_path / "other-repo"
    apt_repo.build_repo(
        [deb_amd64],
        other_repo,
        source_date_epoch=1765001000,
        gpg_private_key_file=other_key_file,
    )
    with pytest.raises(apt_repo.AptRepoError, match="Release.gpg signature verification failed"):
        apt_repo.verify_repo(repo_dir, keyring=other_repo / "flare-archive-keyring.gpg")

    # Tampering a pool .deb fails checksum verification.
    tampered_pool = tmp_path / "tampered-pool"
    shutil.copytree(repo_dir, tampered_pool)
    pool_deb = next((tampered_pool / "pool").rglob("*.deb"))
    pool_deb.write_bytes(pool_deb.read_bytes() + b"\x00")
    with pytest.raises(apt_repo.AptRepoError, match="size mismatch"):
        apt_repo.verify_repo(tampered_pool)

    # Tampering Release fails gpgv verification.
    tampered_release = tmp_path / "tampered-release"
    shutil.copytree(repo_dir, tampered_release)
    rel_file = tampered_release / "dists/noble/Release"
    rel_file.write_text(rel_file.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    with pytest.raises(apt_repo.AptRepoError, match="signature verification failed"):
        apt_repo.verify_repo(tampered_release)

    # Tampering Packages.gz fails decompression / Release checksum check.
    tampered_gz = tmp_path / "tampered-gz"
    shutil.copytree(repo_dir, tampered_gz)
    gz_file = tampered_gz / "dists/noble/main/binary-amd64/Packages.gz"
    gz_file.write_bytes(gzip.compress(b"forged"))
    with pytest.raises(apt_repo.AptRepoError, match="mismatch"):
        apt_repo.verify_repo(tampered_gz)

    # Verify rejects missing signatures unless --allow-unsigned is explicitly passed.
    unsigned_repo = tmp_path / "unsigned-repo"
    apt_repo.build_repo([deb_amd64], unsigned_repo, unsigned=True)
    with pytest.raises(apt_repo.AptRepoError, match="missing public keyring"):
        apt_repo.verify_repo(unsigned_repo)
    assert apt_repo.verify_repo(unsigned_repo, allow_unsigned=True)["signed"] is False

    # Signed incremental merge (--existing) MUST authenticate the prior repo against the active
    # signing key and reject both wrong-key prior repos and orphan unindexed pool .deb files!
    deb_amd64_v3 = _make_deb(
        tmp_path / "in/flare-inference_3.0.0-1_amd64.deb",
        version="3.0.0-1",
        architecture="amd64",
        payload_bytes=b"amd64-v3",
    )
    # 1. Valid incremental signed merge with matching key succeeds and keeps both v2 and v3.
    merged_repo = tmp_path / "merged-signed"
    shutil.copytree(repo_dir, merged_repo)
    apt_repo.build_repo(
        [deb_amd64_v3],
        merged_repo,
        existing=merged_repo,
        source_date_epoch=1765001100,
        gpg_private_key_file=key_file,
        passphrase="test-passphrase-value",
    )
    merged_summary = apt_repo.verify_repo(merged_repo, keyring=repo_dir / "flare-archive-keyring.gpg")
    assert merged_summary["packages_by_arch"] == {"amd64": 2, "arm64": 1}

    # 2. Prior repo signed by a DIFFERENT key is rejected before re-signing!
    with pytest.raises(apt_repo.AptRepoError, match="signature verification failed"):
        apt_repo.build_repo(
            [deb_amd64_v3],
            tmp_path / "reject-wrong-key",
            existing=other_repo,
            source_date_epoch=1765001100,
            gpg_private_key_file=key_file,
            passphrase="test-passphrase-value",
        )

    # 3. Orphan unindexed .deb dropped into existing pool/ is rejected!
    orphan_repo = tmp_path / "orphan-existing"
    shutil.copytree(repo_dir, orphan_repo)
    _make_deb(
        orphan_repo / "pool/main/f/flare-inference/flare-inference_9.9.9-1_amd64.deb",
        version="9.9.9-1",
        architecture="amd64",
        payload_bytes=b"rogue",
    )
    with pytest.raises(apt_repo.AptRepoError, match="unindexed orphan .deb"):
        apt_repo.build_repo(
            [deb_amd64_v3],
            tmp_path / "reject-orphan",
            existing=orphan_repo,
            source_date_epoch=1765001100,
            gpg_private_key_file=key_file,
            passphrase="test-passphrase-value",
        )


def test_shell_scripts_syntax_and_maintainer_validation():
    # Stdlib-only shell verification with zero optional dependencies.
    for script in (ROOT / "scripts/build_deb.sh", ROOT / "packaging/debian/package.sh"):
        proc = subprocess.run(["bash", "-n", str(script)], capture_output=True, text=True, check=False)
        assert proc.returncode == 0, f"bash -n failed for {script}: {proc.stderr}"

    # Verify build_deb.sh rejects invalid --maintainer cleanly with exit 2.
    bad_maint = subprocess.run(
        [str(ROOT / "scripts/build_deb.sh"), "--maintainer", "not-an-email"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert bad_maint.returncode == 2
    assert "maintainer" in bad_maint.stderr.lower()


def test_release_workflow_is_valid_and_hardened():
    import yaml

    wf_path = ROOT / ".github/workflows/release.yml"
    wf_text = wf_path.read_text(encoding="utf-8")
    wf = yaml.safe_load(wf_text)

    assert wf["permissions"] == {"contents": "read"}
    jobs = wf["jobs"]
    assert {"version", "linux", "windows", "apt-repo", "publish", "publish-apt"} <= set(jobs)

    # No invented maintainer domain or hardcoded gh-pages destination.
    assert "release@hyperflare.dev" not in wf_text
    assert "gh-pages" not in wf_text

    # Linux .deb build requires vars.FLARE_DEB_MAINTAINER on tag pushes.
    linux_run = "\n".join(step.get("run", "") for step in jobs["linux"]["steps"])
    assert 'EVENT_NAME" == "push"' in linux_run
    assert "FLARE_DEB_MAINTAINER must be set for tag releases" in linux_run

    # apt-repo runs on workflow_dispatch too and MUST NOT touch production secrets.
    apt_repo_yaml = yaml.safe_dump(jobs["apt-repo"])
    assert "secrets." not in apt_repo_yaml, "apt-repo must remain secret-free (ephemeral verification only)"

    # Ensure both .deb assets are attached in publish and publish-apt has concurrency serialization,
    # requires explicit FLARE_APT_BRANCH, clears APT_GPG_PASSPHRASE, drops redundant post-build verify,
    # and keeps GH_TOKEN out of git argv (uses GIT_CONFIG_COUNT env vars instead of git -c).
    publish_run = "\n".join(step.get("run", "") for step in jobs["publish"]["steps"])
    assert "flare-inference_${VERSION}-1_amd64.deb" in publish_run
    assert "flare-inference_${VERSION}-1_arm64.deb" in publish_run
    assert jobs["publish-apt"]["concurrency"]["cancel-in-progress"] is False
    assert set(jobs["publish-apt"]["concurrency"]) == {"group", "cancel-in-progress"}
    assert jobs["publish-apt"]["permissions"] == {"contents": "write"}
    publish_apt_run = "\n".join(step.get("run", "") for step in jobs["publish-apt"]["steps"])
    assert "GIT_CONFIG_COUNT=1" in publish_apt_run
    assert "git -c " not in publish_apt_run
    assert "APT_BRANCH" in publish_apt_run
    assert "unset APT_GPG_PASSPHRASE" in publish_apt_run
    assert 'git -C "$work_branch" add -f apt .nojekyll' in publish_apt_run
    assert 'grep -Fq " ${VERSION}-1 "' in publish_apt_run
    assert "apt_repo.py verify" not in publish_apt_run
    publish_apt_code = "\n".join(
        line for line in publish_apt_run.splitlines() if not line.lstrip().startswith("#")
    )
    assert "--source-date-epoch" not in publish_apt_code
    publish_apt_env = jobs["publish-apt"]["steps"][-1].get("env", {})
    assert "SOURCE_DATE_EPOCH" not in publish_apt_env

    # Ensure secrets/vars are never interpolated directly inside shell run scripts.
    for job_name, job in jobs.items():
        for step in job.get("steps", []):
            run_body = step.get("run", "")
            assert "${{ secrets." not in run_body, f"direct secret interpolation in {job_name}"
            assert "${{ vars." not in run_body, f"direct var interpolation in {job_name}"


def test_package_sh_end_to_end_when_dpkg_deb_available(tmp_path):
    if shutil.which("dpkg-deb") is None or shutil.which("dpkg-shlibdeps") is None:
        pytest.skip("dpkg-deb and dpkg-shlibdeps are required for live .deb packaging test")

    stub_bin = Path(shutil.which("true") or "/bin/true")
    third_party = tmp_path / "third_party"
    (third_party / "rust").mkdir(parents=True)
    (third_party / "rust/README.md").write_text("rust notices\n", encoding="utf-8")
    (third_party / "rust-standard-library").mkdir(parents=True)
    (third_party / "rust-standard-library/version.txt").write_text("1.94.1\n", encoding="utf-8")
    out_dir = tmp_path / "out"

    env = os.environ.copy()
    env.update(
        {
            "PACKAGE_VERSION": "0.0.1-1",
            "SOURCE_COMMIT": "0" * 40,
            "SOURCE_DATE_EPOCH": "1765000000",
            "PACKAGE_MAINTAINER": "Release Maintainer <maintainer@example.org>",
            "FLARE_BINARY": str(stub_bin),
            "THIRD_PARTY_DIR": str(third_party),
            "RUSTC_VERSION": "rustc 1.94.1",
            "OUTPUT_DIR": str(out_dir),
        }
    )
    proc = subprocess.run(
        [str(ROOT / "packaging/debian/package.sh")],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    debs = list(out_dir.glob("flare-inference_0.0.1-1_*.deb"))
    assert len(debs) == 1
    deb_path = debs[0]
    listing = subprocess.check_output(["dpkg-deb", "-c", str(deb_path)], text=True)
    for txt in sorted((ROOT / "helios/licenses").glob("*.txt")):
        assert f"./usr/share/doc/flare-inference/licenses/{txt.name}" in listing
    # Verify package.sh did not create ./debian in the repository root.
    assert not (ROOT / "debian").exists()
    # Verify package.sh rejects multiline PACKAGE_MAINTAINER (preventing Deb822 field injection).
    bad_env = dict(env, PACKAGE_MAINTAINER="Evil <a@b.org>\nProvides: forged")
    bad_proc = subprocess.run(
        [str(ROOT / "packaging/debian/package.sh")],
        cwd=ROOT,
        env=bad_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert bad_proc.returncode == 2
    assert "PACKAGE_MAINTAINER" in bad_proc.stderr

    # Verify our stdlib reader parses the real dpkg-deb -Zxz archive cleanly!
    fields = dict(apt_repo.read_deb_control(deb_path))
    assert fields["Package"] == "flare-inference"
    assert fields["Version"] == "0.0.1-1"



def test_ambiguous_gpg_key_fails_closed_and_signing_session_cleans_up_on_error(tmp_path):
    if shutil.which("gpg") is None or shutil.which("gpgv") is None:
        pytest.skip("gpg and gpgv are required for GPG signing tests")

    deb = _make_deb(
        tmp_path / "in/flare-inference_1.0.0-1_amd64.deb",
        version="1.0.0-1",
        architecture="amd64",
        payload_bytes=b"amd64-v1",
    )

    # Generate two distinct GPG secret keys sharing the same UID/email in one key file.
    shared_uid = "Flare Shared Signer <shared-signer@example.org>"
    key1 = _generate_ephemeral_gpg_key(tmp_path / "k1", name=shared_uid, passphrase="")
    key2 = _generate_ephemeral_gpg_key(tmp_path / "k2", name=shared_uid, passphrase="")
    combined_key = tmp_path / "combined.key"
    combined_key.write_bytes(key1.read_bytes() + b"\n" + key2.read_bytes())

    # Resolve the exact fingerprint of key1 cleanly.
    with apt_repo._SigningSession(
        gpg_key=None,
        gpg_homedir=None,
        gpg_private_key_file=key1,
        passphrase=None,
    ) as s1:
        fpr1 = s1.fingerprint
    assert len(fpr1) >= 16

    # Ambiguous --gpg-key matching both keys via shared email MUST fail closed AND clean up temp GNUPGHOME.
    created_dirs: list[Path] = []
    real_tempdir = tempfile.TemporaryDirectory

    class _TrackingTempDir(real_tempdir):
        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            created_dirs.append(Path(self.name))

    old_td = apt_repo.tempfile.TemporaryDirectory
    apt_repo.tempfile.TemporaryDirectory = _TrackingTempDir
    try:
        with pytest.raises(apt_repo.AptRepoError, match="multiple GPG secret keys matched"):
            apt_repo.build_repo(
                [deb],
                tmp_path / "out-ambiguous",
                gpg_private_key_file=combined_key,
                gpg_key="shared-signer@example.org",
            )
    finally:
        apt_repo.tempfile.TemporaryDirectory = old_td

    assert created_dirs, "expected ephemeral GNUPGHOME creation"
    for d in created_dirs:
        assert not d.exists(), f"leaked ephemeral GNUPGHOME on __enter__ failure: {d}"

    # Unambiguous exact fingerprint succeeds cleanly.
    repo = apt_repo.build_repo(
        [deb],
        tmp_path / "out-exact",
        gpg_private_key_file=combined_key,
        gpg_key=fpr1,
    )
    summary = apt_repo.verify_repo(repo)
    assert summary["signed"] is True
    assert summary["packages_by_arch"] == {"amd64": 1, "arm64": 0}


def test_valid_until_uses_signing_time_and_verify_rejects_expired_release(tmp_path):
    from datetime import datetime, timezone
    from email.utils import formatdate, parsedate_to_datetime

    deb_v1 = _make_deb(
        tmp_path / "in/flare-inference_1.0.0-1_amd64.deb",
        version="1.0.0-1",
        architecture="amd64",
        payload_bytes=b"amd64-v1",
    )
    deb_v2 = _make_deb(
        tmp_path / "in/flare-inference_1.1.0-1_amd64.deb",
        version="1.1.0-1",
        architecture="amd64",
        payload_bytes=b"amd64-v2",
    )

    # An old commit timestamp (2020-01-01) with valid_days=30 MUST produce a future Valid-Until
    # anchored to signing time, not an already-expired 2020-01-31 header.
    old_commit_epoch = 1577836800
    repo = apt_repo.build_repo(
        [deb_v1],
        tmp_path / "fresh-valid-until",
        source_date_epoch=old_commit_epoch,
        valid_days=30,
        unsigned=True,
    )
    release_text = (repo / "dists/noble/Release").read_text(encoding="utf-8")
    headers, _ = apt_repo._parse_release(release_text)
    valid_until_dt = parsedate_to_datetime(headers["Valid-Until"]).astimezone(timezone.utc)
    now_dt = datetime.now(timezone.utc)
    assert (valid_until_dt - now_dt).total_seconds() > 29 * 86400
    apt_repo.verify_repo(repo, allow_unsigned=True)

    # Rewrite Valid-Until to an already-expired timestamp (still > Date) and verify check_expiry=True rejects it,
    # while incremental build_repo(..., existing=...) can still re-sign/refresh the repository cleanly.
    expired_rfc = formatdate(old_commit_epoch + 86400, usegmt=True)
    expired_release = release_text.replace(
        f"Valid-Until: {headers['Valid-Until']}",
        f"Valid-Until: {expired_rfc}",
    )
    (repo / "dists/noble/Release").write_text(expired_release, encoding="utf-8")
    with pytest.raises(apt_repo.AptRepoError, match="already expired"):
        apt_repo.verify_repo(repo, allow_unsigned=True)

    refreshed = apt_repo.build_repo(
        [deb_v2],
        tmp_path / "refreshed",
        existing=repo,
        source_date_epoch=old_commit_epoch,
        valid_days=30,
        unsigned=True,
    )
    summary = apt_repo.verify_repo(refreshed, allow_unsigned=True)
    assert summary["packages_by_arch"] == {"amd64": 2, "arm64": 0}


def test_control_tar_zst_enforces_tar_limits_leading_dash_and_large_stderr(tmp_path, monkeypatch):
    # Create a fake .deb whose ar header declares control.tar.zst, and point PATH at a stub
    # dpkg-deb that verifies `--ctrl-tarfile -- <path>` and streams controlled tar payloads + 128 KiB stderr.
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    tar_out = tmp_path / "control.tar"
    args_log = tmp_path / "args.txt"
    stub_dpkg = bin_dir / "dpkg-deb"
    stub_dpkg.write_text(
        f"""#!{sys.executable}
import sys
from pathlib import Path
Path({str(args_log)!r}).write_text(chr(10).join(sys.argv[1:]), encoding="utf-8")
assert sys.argv[1:3] == ["--ctrl-tarfile", "--"], f"unexpected argv: {{sys.argv}}"
# Write >64 KiB to stderr to prove no stderr pipe deadlock can occur.
sys.stderr.buffer.write(b"E" * 131072)
sys.stderr.buffer.flush()
sys.stdout.buffer.write(Path({str(tar_out)!r}).read_bytes())
sys.stdout.buffer.flush()
""",
        encoding="utf-8",
    )
    stub_dpkg.chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}")

    def _make_fake_zst_deb(deb_path: Path) -> Path:
        ar = (
            apt_repo.AR_MAGIC
            + _ar_entry("debian-binary", b"2.0\n")
            + _ar_entry("control.tar.zst", b"placeholder-zst")
            + _ar_entry("data.tar.xz", _make_tar_bytes({"./usr/bin/flare": b"bin"}, compression=".xz"))
        )
        deb_path.write_bytes(ar)
        return deb_path

    # 1. Leading-dash filename + 128 KiB stderr succeeds cleanly with -- separator.
    dash_deb = _make_fake_zst_deb(tmp_path / "-leading-dash_1.0.0-1_amd64.deb")
    valid_control = (
        b"Package: flare-inference\n"
        b"Version: 1.0.0-1\n"
        b"Architecture: amd64\n"
        b"Maintainer: Test <test@example.org>\n"
        b"Description: test\n"
    )
    tar_out.write_bytes(_make_tar_bytes({"./control": valid_control}, compression=""))
    fields = dict(apt_repo.read_deb_control(dash_deb))
    assert fields["Package"] == "flare-inference"
    assert args_log.read_text(encoding="utf-8").splitlines()[:2] == ["--ctrl-tarfile", "--"]

    # 2. Duplicate control entry inside control.tar.zst is rejected.
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:") as tf:
        for name in ("control", "./control"):
            info = tarfile.TarInfo(name=name)
            info.size = len(valid_control)
            tf.addfile(info, io.BytesIO(valid_control))
    tar_out.write_bytes(buf.getvalue())
    with pytest.raises(apt_repo.AptRepoError, match="duplicate control entry"):
        apt_repo.read_deb_control(dash_deb)

    # 3. Member-count bomb inside control.tar.zst is rejected.
    bomb_files = {f"./extra-{i}": b"x" for i in range(apt_repo.MAX_CONTROL_MEMBERS + 1)}
    bomb_files["./control"] = valid_control
    tar_out.write_bytes(_make_tar_bytes(bomb_files, compression=""))
    with pytest.raises(apt_repo.AptRepoError, match="exceeds"):
        apt_repo.read_deb_control(dash_deb)


def test_output_relative_dot_root_rejection_mutually_exclusive_flags_and_invalid_utf8(tmp_path, monkeypatch):
    deb = _make_deb(
        tmp_path / "in/flare-inference_1.0.0-1_amd64.deb",
        version="1.0.0-1",
        architecture="amd64",
        payload_bytes=b"amd64-v1",
    )

    # --output . works cleanly (first fresh, then in-place replacement via backup-and-swap).
    dot_dir = tmp_path / "dot-target"
    dot_dir.mkdir()
    monkeypatch.chdir(dot_dir)
    out = apt_repo.build_repo([deb], Path("."), unsigned=True)
    assert out == dot_dir.resolve()
    apt_repo.verify_repo(out, allow_unsigned=True)
    # Re-enter dot_dir (whose inode was swapped by backup-and-swap) and verify "." + ".." paths.
    monkeypatch.chdir(dot_dir)
    out2 = apt_repo.build_repo([deb], Path("."), unsigned=True)
    assert out2 == dot_dir.resolve()
    child_dir = tmp_path / "dot-target-sub" / "nested"
    child_dir.mkdir(parents=True)
    monkeypatch.chdir(child_dir)
    # ".." points at dot-target-sub which contains unrelated "nested/", so it MUST refuse.
    with pytest.raises(apt_repo.AptRepoError, match="unrelated entry"):
        apt_repo.build_repo([deb], Path(".."), unsigned=True)
    assert child_dir.is_dir()
    # A clean relative "../apt-sibling" target succeeds cleanly.
    out3 = apt_repo.build_repo([deb], Path("../apt-sibling"), unsigned=True)
    assert out3 == (child_dir.parent / "apt-sibling").resolve()

    # Non-empty --output with unrelated files (including "." and "..") MUST fail closed without deleting them.
    sentinel_dir = tmp_path / "checkout-with-git"
    sentinel_dir.mkdir()
    sentinel = sentinel_dir / "sentinel.txt"
    sentinel.write_text("do-not-delete", encoding="utf-8")
    monkeypatch.chdir(sentinel_dir)
    with pytest.raises(apt_repo.AptRepoError, match="unrelated entry"):
        apt_repo.build_repo([deb], Path("."), unsigned=True)
    assert sentinel.read_text(encoding="utf-8") == "do-not-delete"
    nested_in_sentinel = sentinel_dir / "subdir"
    nested_in_sentinel.mkdir()
    monkeypatch.chdir(nested_in_sentinel)
    with pytest.raises(apt_repo.AptRepoError, match="unrelated entry"):
        apt_repo.build_repo([deb], Path(".."), unsigned=True)
    assert sentinel.read_text(encoding="utf-8") == "do-not-delete"

    # pool/notes.txt alone (no dists/<suite>/Release) AND inside an existing APT repo MUST fail closed.
    pool_only = tmp_path / "pool-only-notes"
    (pool_only / "pool").mkdir(parents=True)
    notes_alone = pool_only / "pool/notes.txt"
    notes_alone.write_text("keep-me", encoding="utf-8")
    with pytest.raises(apt_repo.AptRepoError, match="refusing to overwrite"):
        apt_repo.build_repo([deb], pool_only, unsigned=True)
    assert notes_alone.read_text(encoding="utf-8") == "keep-me"

    repo_with_notes = tmp_path / "repo-with-notes"
    shutil.copytree(out, repo_with_notes)
    notes_in_repo = repo_with_notes / "pool/notes.txt"
    notes_in_repo.write_text("keep-me-too", encoding="utf-8")
    with pytest.raises(apt_repo.AptRepoError, match="unrelated file"):
        apt_repo.build_repo([deb], repo_with_notes, unsigned=True)
    assert notes_in_repo.read_text(encoding="utf-8") == "keep-me-too"

    # Unrelated files under dists/ (dists/noble/notes.txt or another suite dists/jammy/Release) MUST fail closed.
    repo_with_dists_note = tmp_path / "repo-with-dists-note"
    shutil.copytree(out, repo_with_dists_note)
    dists_note = repo_with_dists_note / "dists/noble/notes.txt"
    dists_note.write_text("keep-dists-note", encoding="utf-8")
    with pytest.raises(apt_repo.AptRepoError, match="unrelated file dists/"):
        apt_repo.build_repo([deb], repo_with_dists_note, unsigned=True)
    assert dists_note.read_text(encoding="utf-8") == "keep-dists-note"

    repo_with_other_suite = tmp_path / "repo-with-other-suite"
    shutil.copytree(out, repo_with_other_suite)
    other_suite_rel = repo_with_other_suite / "dists/jammy/Release"
    other_suite_rel.parent.mkdir(parents=True)
    other_suite_rel.write_text("Suite: jammy\n", encoding="utf-8")
    with pytest.raises(apt_repo.AptRepoError, match="unrelated directory dists/jammy"):
        apt_repo.build_repo([deb], repo_with_other_suite, unsigned=True)
    assert other_suite_rel.read_text(encoding="utf-8") == "Suite: jammy\n"

    # Keyring-named directory sentinel (wrong entry type) MUST fail closed and preserve nested files.
    for kr_name in ("flare-archive-keyring.asc", "flare-archive-keyring.gpg"):
        repo_kr_dir = tmp_path / f"repo-kr-dir-{kr_name}"
        shutil.copytree(out, repo_kr_dir)
        kr_dir = repo_kr_dir / kr_name
        kr_dir.mkdir()
        kr_sentinel = kr_dir / "notes.txt"
        kr_sentinel.write_text("keep-keyring-dir-sentinel", encoding="utf-8")
        with pytest.raises(apt_repo.AptRepoError, match="not a regular file"):
            apt_repo.build_repo([deb], repo_kr_dir, unsigned=True)
        assert kr_sentinel.read_text(encoding="utf-8") == "keep-keyring-dir-sentinel"

    # Regular file occupying pool/ MUST fail closed and survive untouched.
    repo_pool_file = tmp_path / "repo-pool-file"
    shutil.copytree(out, repo_pool_file)
    shutil.rmtree(repo_pool_file / "pool")
    (repo_pool_file / "pool").write_text("keep-pool-file", encoding="utf-8")
    with pytest.raises(apt_repo.AptRepoError, match="not a directory"):
        apt_repo.build_repo([deb], repo_pool_file, unsigned=True)
    assert (repo_pool_file / "pool").read_text(encoding="utf-8") == "keep-pool-file"

    # Unindexed .deb files under pool/ MUST fail closed (both with and without --existing) and survive.
    for rel_extra in ("pool/main/backup.deb", "pool/main/private/archive.deb"):
        repo_extra_deb = tmp_path / f"repo-extra-{Path(rel_extra).stem}"
        shutil.copytree(out, repo_extra_deb)
        extra_deb = repo_extra_deb / rel_extra
        extra_deb.parent.mkdir(parents=True, exist_ok=True)
        extra_deb.write_bytes(b"keep-unindexed-deb")
        with pytest.raises(apt_repo.AptRepoError, match="unindexed or unrelated file"):
            apt_repo.build_repo([deb], repo_extra_deb, unsigned=True)
        assert extra_deb.read_bytes() == b"keep-unindexed-deb"
        with pytest.raises(apt_repo.AptRepoError, match="unindexed or unrelated file"):
            apt_repo.build_repo([deb], repo_extra_deb, existing=repo_extra_deb, unsigned=True)
        assert extra_deb.read_bytes() == b"keep-unindexed-deb"

    # Symlinked directory under dists/ MUST fail closed.
    repo_symlink_dir = tmp_path / "repo-symlink-dir"
    shutil.copytree(out, repo_symlink_dir)
    external_dir = tmp_path / "external-target"
    external_dir.mkdir()
    (repo_symlink_dir / "dists" / "linked-dir").symlink_to(external_dir)
    with pytest.raises(apt_repo.AptRepoError, match="symlink"):
        apt_repo.build_repo([deb], repo_symlink_dir, unsigned=True)

    # _BoundedReader must cap each underlying stream.read(size) to at most remaining + 1 bytes.
    requested_sizes: list[int] = []

    class _SpyStream:
        def read(self, size: int = -1) -> bytes:
            requested_sizes.append(size)
            return b"A" * (16 if size < 0 else size)

    br = apt_repo._BoundedReader(_SpyStream(), limit=10, path=Path("spy.deb"))
    with pytest.raises(apt_repo.AptRepoError, match="exceeds"):
        br.read(-1)
    assert requested_sizes == [11]

    # Compressed .gz PAX extended-header tar bomb is stopped by _BoundedReader before tf.next() returns.
    pax_buf = io.BytesIO()
    with tarfile.open(fileobj=pax_buf, mode="w:gz", format=tarfile.PAX_FORMAT) as tf:
        info = tarfile.TarInfo(name="./control")
        info.pax_headers = {"comment": "A" * (apt_repo.MAX_CONTROL_ARCHIVE_BYTES + 2 * 1024 * 1024)}
        info.size = 1
        tf.addfile(info, io.BytesIO(b"x"))
    gz_bomb_deb = tmp_path / "gz-bomb.deb"
    gz_bomb_deb.write_bytes(
        apt_repo.AR_MAGIC
        + _ar_entry("debian-binary", b"2.0\n")
        + _ar_entry("control.tar.gz", pax_buf.getvalue())
        + _ar_entry("data.tar.xz", _make_tar_bytes({"./usr/bin/flare": b"bin"}, compression=".xz"))
    )
    with pytest.raises(apt_repo.AptRepoError, match="exceeds"):
        apt_repo.read_deb_control(gz_bomb_deb)

    # --output / (filesystem root) fails closed.
    with pytest.raises(apt_repo.AptRepoError, match="filesystem root"):
        apt_repo.build_repo([deb], Path("/"), unsigned=True)

    # Mutually exclusive --gpg-private-key-file + --gpg-homedir fails closed.
    with pytest.raises(apt_repo.AptRepoError, match="cannot be combined"):
        apt_repo.build_repo(
            [deb],
            tmp_path / "bad-gpg-combo",
            gpg_private_key_file=tmp_path / "k.asc",
            gpg_homedir=tmp_path / "home",
        )

    # Trailing whitespace in Release single-line metadata fails closed (prevents clearsign mismatch).
    with pytest.raises(apt_repo.AptRepoError, match="trailing whitespace"):
        apt_repo.build_repo(
            [deb],
            tmp_path / "bad-desc",
            description="Flare repo ",
            unsigned=True,
        )

    # Invalid UTF-8 in Release or Packages raises AptRepoError (not raw UnicodeDecodeError).
    bad_rel_repo = tmp_path / "bad-rel-utf8"
    shutil.copytree(out, bad_rel_repo)
    (bad_rel_repo / "dists/noble/Release").write_bytes(b"Suite: noble\nBad: \xff\xfe\n")
    with pytest.raises(apt_repo.AptRepoError, match="not valid UTF-8"):
        apt_repo.verify_repo(bad_rel_repo, allow_unsigned=True)

    bad_pkg_repo = tmp_path / "bad-pkg-utf8"
    shutil.copytree(out, bad_pkg_repo)
    bad_pkg_bytes = b"Package: \xff\xfe\n"
    pkg_dir = bad_pkg_repo / "dists/noble/main/binary-amd64"
    (pkg_dir / "Packages").write_bytes(bad_pkg_bytes)
    (pkg_dir / "Packages.gz").write_bytes(apt_repo._gzip_deterministic(bad_pkg_bytes, mtime=0))
    (pkg_dir / "Packages.xz").write_bytes(lzma.compress(bad_pkg_bytes, format=lzma.FORMAT_XZ))
    # Update Release digests so verify_repo reaches UTF-8 decoding of Packages.
    suite_dir = bad_pkg_repo / "dists/noble"
    rel_lines = [
        "Origin: Flare",
        "Label: Flare",
        "Suite: noble",
        "Codename: noble",
        "Date: Sun, 06 Dec 2026 00:00:00 GMT",
        "Architectures: amd64 arm64",
        "Components: main",
        "Acquire-By-Hash: no",
        "Description: test",
    ]
    rels = {}
    for arch in ("amd64", "arm64"):
        for fn in ("Packages", "Packages.gz", "Packages.xz", "Release"):
            rpath = f"main/binary-{arch}/{fn}"
            rels[rpath] = apt_repo._hash_file(suite_dir / rpath)
    for rh, _, _ in apt_repo.HASH_ALGORITHMS:
        rel_lines.append(f"{rh}:")
        for rpath in sorted(rels):
            h = rels[rpath]
            rel_lines.append(f" {h.by_release_header(rh)} {h.size:>16d} {rpath}")
    (suite_dir / "Release").write_text("\n".join(rel_lines) + "\n", encoding="utf-8")
    with pytest.raises(apt_repo.AptRepoError, match="not valid UTF-8"):
        apt_repo.verify_repo(bad_pkg_repo, allow_unsigned=True)
