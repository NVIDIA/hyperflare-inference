# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for declarative CheckpointOverlay declarations, resolution, verification, frontend assets, and licenses."""

from dataclasses import replace
import hashlib
import json
import pickle
import shutil
import struct
import subprocess
import sys
from pathlib import Path
from types import MappingProxyType, SimpleNamespace

import pytest

from ignition.cli.config import Configuration
from ignition.cli.preparation import resolve_model
from ignition.cli.serve import _publisher
from ignition.declaration import (
    Checkpoint,
    CheckpointOverlay,
    RankCosts,
    Recipe,
    SamplingDefaults,
    validate_relative_path,
)
from ignition.errors import UsageError
from ignition.preparation import checkpoint as checkpoint_mod
from ignition.preparation.checkpoint import (
    CheckpointError,
    check_overlay,
    checkpoint_assets_root,
    overlay_manifest_files,
    overlay_stored_bytes,
    read_overlay_manifest,
)
from ignition.preparation.checkpoint_source import relative_name
from ignition.preparation.frontend import prepare_frontend
from ignition.preparation.protection import License
from ignition.registry import _snapshot_cached, resolve


SAMPLE_OVERLAY = CheckpointOverlay(
    manifest="overlay-manifest.json",
    schema="example.overlay.v1",
    assets_subdir="carrier",
    required_files=("meta/transform.json",),
)


def _sample_recipe(*, overlay_first=False, overlay=SAMPLE_OVERLAY, architecture="SynthModelForCausalLM", name="synth_model"):
    plain = Checkpoint(
        alias=f"{name}-plain",
        repository=f"example/{name}-Plain",
        revision="1111111111111111111111111111111111111111",
        architecture=architecture,
        stored_bytes=10 << 30,
        device_bytes=10 << 30,
        draft_bytes=1 << 30,
    )
    tp4_ranks = MappingProxyType({4: RankCosts(1 << 20, 1 << 20, 1 << 28)})
    overlaid = Checkpoint(
        alias=f"{name}-overlay",
        repository=f"example/{name}-Overlay",
        revision="2222222222222222222222222222222222222222",
        architecture=architecture,
        stored_bytes=12 << 30,
        device_bytes=12 << 30,
        expansion_bytes=1 << 30,
        draft_bytes=2 << 30,
        ranks=tp4_ranks,
        plain_ranks=tp4_ranks,
        overlay=overlay,
    )
    checkpoints = (overlaid, plain) if overlay_first else (plain, overlaid)
    return Recipe(
        name=name,
        served_model_name="Synth-Model",
        checkpoints=checkpoints,
        context=32768,
        page_tokens=128,
        ranks=MappingProxyType({
            1: RankCosts(1 << 20, 1 << 20, 1 << 28),
            2: RankCosts(1 << 20, 1 << 20, 1 << 28),
            4: RankCosts(1 << 20, 1 << 20, 1 << 28),
        }),
        prepare=lambda *args, **kwargs: None,
        usage=lambda prepared: (),
        sampling_defaults=SamplingDefaults(temperature=1.0, top_p=0.95, top_k=20),
    )


def _write_safetensors(path: Path, payload: bytes = b"\x01" * 16) -> int:
    header = json.dumps({
        "weight": {"dtype": "U8", "shape": [len(payload)], "data_offsets": [0, len(payload)]},
    }).encode()
    path.write_bytes(struct.pack("<Q", len(header)) + header + payload)
    return len(payload)


def _build_overlay_dir(
    root: Path,
    *,
    overlay=SAMPLE_OVERLAY,
    architecture="SynthModelForCausalLM",
    manifest_doc=None,
    root_config=None,
    single_file_carrier=False,
    carrier_readme=None,
    sidecars=(("parts/part-0.bin", b"abcd"), ("parts/part-1.bin", b"efghij")),
    write_payloads=True,
):
    carrier = root / overlay.assets_subdir if overlay.assets_subdir else root
    carrier.mkdir(parents=True, exist_ok=True)
    config_text = json.dumps({"architectures": [architecture], "model_type": "synth"})
    (carrier / "config.json").write_text(config_text)
    (carrier / "tokenizer_config.json").write_text(json.dumps({"bos_token": "<s>", "eos_token": "</s>"}))
    if root_config is not None and overlay.assets_subdir:
        (root / "config.json").write_text(json.dumps(root_config))
    if single_file_carrier:
        _write_safetensors(carrier / "model.safetensors", b"\x02" * 24)
        carrier_bytes = (carrier / "model.safetensors").stat().st_size
    else:
        payload_bytes = 24
        if write_payloads:
            payload_bytes = _write_safetensors(carrier / "shard-00001.safetensors", b"\x02" * 24)
        (carrier / "model.safetensors.index.json").write_text(json.dumps({
            "metadata": {"total_size": payload_bytes},
            "weight_map": {"weight": "shard-00001.safetensors"},
        }))
        carrier_bytes = payload_bytes
    if carrier_readme is not None:
        (carrier / "README.md").write_text(carrier_readme)
    if write_payloads:
        for req in overlay.required_files:
            req_path = root / req
            req_path.parent.mkdir(parents=True, exist_ok=True)
            req_path.write_text("{}")
    files_list = []
    for rel, content in sidecars:
        if write_payloads:
            target = root / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(content)
        files_list.append({"path": rel, "bytes": len(content)})
    if manifest_doc is None:
        manifest_doc = {"schema": overlay.schema, "files": files_list}
    (root / overlay.manifest).write_text(json.dumps(manifest_doc))
    return root, carrier_bytes, sum(len(content) for _, content in sidecars)


@pytest.mark.parametrize("bad_path", ["", ".", "..", "/abs/file", "dir/", "a//b", "a/./b", "../escape", "a\\b"])
def test_validate_relative_path_and_relative_name_share_canonical_posix_rule(bad_path):
    with pytest.raises(ValueError):
        validate_relative_path(bad_path)
    with pytest.raises(ValueError):
        relative_name(bad_path)


@pytest.mark.parametrize("kwargs", [
    dict(manifest="", schema="v1"),
    dict(manifest="../manifest.json", schema="v1"),
    dict(manifest="manifest.json", schema=""),
    dict(manifest="manifest.json", schema="v1", assets_subdir=123),
    dict(manifest="manifest.json", schema="v1", assets_subdir="/carrier"),
    dict(manifest="manifest.json", schema="v1", assets_subdir="carrier/"),
    dict(manifest="manifest.json", schema="v1", required_files=["meta/transform.json"]),
    dict(manifest="manifest.json", schema="v1", required_files=("../secret.json",)),
])
def test_checkpoint_overlay_validation_rejects_malformed_specs(kwargs):
    with pytest.raises(ValueError):
        CheckpointOverlay(**kwargs)


def test_checkpoint_overlay_is_declarative_and_picklable():
    overlaid = Checkpoint(
        alias="picklable-overlay",
        repository="example/Picklable-Overlay",
        revision="3" * 40,
        architecture="SynthModelForCausalLM",
        stored_bytes=1024,
        device_bytes=1024,
        overlay=SAMPLE_OVERLAY,
    )
    assert pickle.loads(pickle.dumps(overlaid)) == overlaid
    assert hash(SAMPLE_OVERLAY) == hash(replace(SAMPLE_OVERLAY))
    with pytest.raises(ValueError, match="CheckpointOverlay"):
        Checkpoint(
            alias="bad-overlay",
            repository="example/Bad-Overlay",
            revision="3" * 40,
            architecture="SynthModelForCausalLM",
            stored_bytes=1024,
            device_bytes=1024,
            overlay="not-an-overlay",
        )


def test_overlay_assets_root_and_check_overlay(tmp_path):
    root, carrier_bytes, sidecar_bytes = _build_overlay_dir(tmp_path / "release")
    assert checkpoint_assets_root(root, SAMPLE_OVERLAY) == root / "carrier"
    assert checkpoint_assets_root(root, None) == root
    assert check_overlay(root, SAMPLE_OVERLAY) == (root / "carrier", carrier_bytes + sidecar_bytes)

    single_root, single_carrier, single_sidecars = _build_overlay_dir(
        tmp_path / "single-release", single_file_carrier=True
    )
    assert check_overlay(single_root, SAMPLE_OVERLAY) == (single_root / "carrier", single_carrier + single_sidecars)

    plain = tmp_path / "plain"
    plain.mkdir()
    assert checkpoint_assets_root(plain, SAMPLE_OVERLAY) == plain
    assert read_overlay_manifest(plain, SAMPLE_OVERLAY) is None

    other = tmp_path / "other-schema"
    other.mkdir()
    (other / SAMPLE_OVERLAY.manifest).write_text(json.dumps({"schema": "other.overlay.v1"}))
    assert checkpoint_assets_root(other, SAMPLE_OVERLAY) == other
    assert read_overlay_manifest(other, SAMPLE_OVERLAY) is None

    no_carrier = tmp_path / "no-carrier-index"
    no_carrier.mkdir()
    (no_carrier / SAMPLE_OVERLAY.manifest).write_text(json.dumps({"schema": SAMPLE_OVERLAY.schema}))
    with pytest.raises(CheckpointError, match="lacks safetensors assets"):
        checkpoint_assets_root(no_carrier, SAMPLE_OVERLAY)

    corrupt = tmp_path / "corrupt"
    corrupt.mkdir()
    (corrupt / SAMPLE_OVERLAY.manifest).write_text("{not json")
    with pytest.raises(CheckpointError):
        checkpoint_assets_root(corrupt, SAMPLE_OVERLAY)

    non_object = tmp_path / "non-object"
    non_object.mkdir()
    (non_object / SAMPLE_OVERLAY.manifest).write_text("[]")
    with pytest.raises(CheckpointError, match="JSON object"):
        read_overlay_manifest(non_object, SAMPLE_OVERLAY)


def test_overlay_resolution_assets_subdir_precedence_and_frontend_wiring(tmp_path):
    recipe = _sample_recipe(overlay_first=True)
    overlaid, plain = recipe.checkpoints
    hub_cache = tmp_path / "hub-cache"

    # Alias and pinned repository resolution preserve declared checkpoint identity.
    for name in (
        "synth_model-overlay",
        "example/synth_model-Overlay",
        "example/synth_model-Overlay@" + overlaid.revision,
    ):
        resolved = resolve(name, recipes=(recipe,))
        assert resolved.checkpoint is overlaid
        assert resolved.checkpoint.overlay is SAMPLE_OVERLAY

    # Carrier-only config/tokenizer layout resolves, verifies, exposes assets(), and runs prepare_frontend().
    release, carrier_bytes, sidecar_bytes = _build_overlay_dir(tmp_path / "carrier-cfg-only")
    assert not (release / "config.json").exists()
    assert not (release / "tokenizer_config.json").exists()
    model = resolve(str(release), recipes=(recipe,))
    assert model.directory == release.resolve()
    assert model.checkpoint.alias == "synth_model-overlay"
    assert model.checkpoint.stored_bytes == carrier_bytes + sidecar_bytes
    assert model.checkpoint.draft_bytes == overlaid.draft_bytes
    assert model.recipe.checkpoint_tensor_parallel(model.checkpoint) == (4,)
    assert model.cached(hub_cache) is True
    model.verify(hub_cache)
    assert model.assets(hub_cache) == release.resolve() / "carrier"
    frontend = prepare_frontend(model.snapshot(hub_cache), eos_token_ids=[2], overlay=model.checkpoint.overlay)
    assert frontend["eos_token_ids"] == [2]

    # When both root/config.json and carrier/config.json exist, overlay resolution reads carrier/config.json.
    both_cfgs, _, _ = _build_overlay_dir(
        tmp_path / "both-configs",
        root_config={"architectures": ["WrongRootArchitecture"]},
    )
    resolved_both = resolve(str(both_cfgs), recipes=(recipe,))
    assert resolved_both.checkpoint.alias == "synth_model-overlay"

    # Plain directory matches the plain checkpoint even when the overlay checkpoint is listed first.
    plain_dir = tmp_path / "plain-dir"
    plain_dir.mkdir()
    (plain_dir / "config.json").write_text(json.dumps({"architectures": ["SynthModelForCausalLM"]}))
    plain_model = resolve(str(plain_dir), recipes=(recipe,))
    assert plain_model.checkpoint.alias == "synth_model-plain"
    assert plain_model.checkpoint.overlay is None
    assert plain_model.checkpoint.stored_bytes == plain.stored_bytes

    # Unrelated manifest schema does not divert plain directory resolution.
    (plain_dir / SAMPLE_OVERLAY.manifest).write_text(json.dumps({"schema": "unrelated.overlay.v9"}))
    assert resolve(str(plain_dir), recipes=(recipe,)).checkpoint.alias == "synth_model-plain"

    # Hub-cache symlinked overlay snapshot: pre-download verify passes; cached symlink passes cached/verify.
    by_alias = resolve("synth_model-overlay", hub_cache, recipes=(recipe,))
    assert by_alias.cached(hub_cache) is False
    by_alias.verify(hub_cache)
    snapshot = by_alias.snapshot(hub_cache)
    snapshot.parent.mkdir(parents=True)
    snapshot.symlink_to(release)
    assert by_alias.cached(hub_cache) is True
    by_alias.verify(hub_cache, complete=True)
    assert by_alias.assets(hub_cache) == snapshot / "carrier"


def test_overlay_operations_parse_manifest_once_per_call(tmp_path, monkeypatch):
    recipe = _sample_recipe()
    release, _, _ = _build_overlay_dir(tmp_path / "single-parse")
    reads = []
    original_read = checkpoint_mod._read_manifest_json

    def counting_read(path):
        reads.append(path)
        return original_read(path)

    monkeypatch.setattr(checkpoint_mod, "_read_manifest_json", counting_read)

    model = resolve(str(release), recipes=(recipe,))
    assert len(reads) == 1

    reads.clear()
    assert model.cached(tmp_path / "hub") is True
    assert len(reads) == 1

    reads.clear()
    model.verify(tmp_path / "hub")
    assert len(reads) == 1


def test_csf_container_takes_precedence_over_overlay_detection(tmp_path):
    recipe = _sample_recipe(overlay_first=True)
    root, _, _ = _build_overlay_dir(tmp_path / "csf-plus-overlay")
    metadata = root / "metadata"
    metadata.mkdir()
    config = json.dumps({"architectures": ["SynthModelForCausalLM"]}).encode()
    (metadata / "config.json").write_bytes(config)
    (root / "manifest.json").write_text(json.dumps({
        "schema": "lil-mxfp4-csf-checkpoint/1",
        "compressed_weight_file_bytes": 4096,
        "metadata_sha256": {"config.json": hashlib.sha256(config).hexdigest()},
    }))

    model = resolve(str(root), recipes=(recipe,))
    assert model.checkpoint.alias == "synth_model-plain"
    assert model.checkpoint.overlay is None
    assert model.checkpoint.stored_bytes == 4096


def test_overlay_and_plain_cached_verify_agree_on_damage_truncation_and_shard_paths(tmp_path):
    recipe = _sample_recipe()

    # Unreadable manifest never falls back to a plain checkpoint.
    corrupt, _, _ = _build_overlay_dir(tmp_path / "corrupt-release")
    (corrupt / SAMPLE_OVERLAY.manifest).write_text("{broken")
    with pytest.raises(UsageError, match="unreadable overlay manifest"):
        resolve(str(corrupt), recipes=(recipe,))
    assert _snapshot_cached(corrupt, SAMPLE_OVERLAY) is False

    # Missing required file, missing/short sidecar, missing/zero-byte carrier shard, escaping shard path,
    # non-safetensors shard, and unhashable weight_map value all cause cached() == False and verify() to fail.
    for damage in (
        "missing-required",
        "missing-sidecar",
        "short-sidecar",
        "missing-carrier-shard",
        "truncated-carrier-shard",
        "escaping-carrier-shard",
        "non-safetensors-shard",
        "unhashable-weight-map-value",
    ):
        root, _, _ = _build_overlay_dir(tmp_path / damage)
        model = resolve(str(root), recipes=(recipe,))
        if damage == "missing-required":
            (root / "meta" / "transform.json").unlink()
        elif damage == "missing-sidecar":
            (root / "parts" / "part-1.bin").unlink()
        elif damage == "short-sidecar":
            (root / "parts" / "part-1.bin").write_bytes(b"short")
        elif damage == "missing-carrier-shard":
            (root / "carrier" / "shard-00001.safetensors").unlink()
        elif damage == "truncated-carrier-shard":
            (root / "carrier" / "shard-00001.safetensors").write_bytes(b"")
        elif damage == "escaping-carrier-shard":
            (root / "carrier" / "model.safetensors.index.json").write_text(json.dumps({
                "metadata": {"total_size": 24},
                "weight_map": {"weight": "../escape.safetensors"},
            }))
        elif damage == "non-safetensors-shard":
            (root / "carrier" / "model.safetensors.index.json").write_text(json.dumps({
                "metadata": {"total_size": 24},
                "weight_map": {"weight": "weights.bin"},
            }))
        else:
            (root / "carrier" / "model.safetensors.index.json").write_text(json.dumps({
                "metadata": {"total_size": 24},
                "weight_map": {"weight": ["shard-00001.safetensors"]},
            }))
        assert model.cached(tmp_path) is False
        with pytest.raises(UsageError):
            model.verify(tmp_path)

    # Escaping shard path on a plain indexed checkpoint is also rejected by _snapshot_cached.
    plain_escape = tmp_path / "plain-escape"
    plain_escape.mkdir()
    (plain_escape / "model.safetensors.index.json").write_text(json.dumps({
        "metadata": {"total_size": 24},
        "weight_map": {"weight": "../escape.safetensors"},
    }))
    assert _snapshot_cached(plain_escape) is False

    # Generic manifest file-list checks reject empty lists, duplicates, respelled/escaping paths, and non-positive bytes.
    for bad_files in (
        [],
        [{"path": "parts/part-0.bin", "bytes": 4}, {"path": "parts/part-0.bin", "bytes": 4}],
        [{"path": "parts/./part-0.bin", "bytes": 4}],
        [{"path": "../escape.bin", "bytes": 4}],
        [{"path": "parts/part-0.bin", "bytes": 0}],
        [{"path": "parts/part-0.bin", "bytes": True}],
    ):
        with pytest.raises(CheckpointError):
            overlay_manifest_files({"schema": SAMPLE_OVERLAY.schema, "files": bad_files})

    # Pre-download remote verify allows an empty/interrupted snapshot directory, while complete=True rejects it;
    # a wrong manifest schema is rejected in both modes.
    hub_cache = tmp_path / "bad-hub"
    by_alias = resolve("synth_model-overlay", hub_cache, recipes=(recipe,))
    snap = by_alias.snapshot(hub_cache)
    snap.mkdir(parents=True)
    by_alias.verify(hub_cache)
    with pytest.raises(UsageError, match="missing overlay manifest"):
        by_alias.verify(hub_cache, complete=True)
    (snap / SAMPLE_OVERLAY.manifest).write_text(json.dumps({"schema": "wrong.schema.v1"}))
    with pytest.raises(UsageError, match="does not declare schema"):
        by_alias.verify(hub_cache)

    # Multiple active recipes matching the same directory with conflicting assets_subdir raise UsageError.
    valid_overlay, _, _ = _build_overlay_dir(tmp_path / "valid-conflict")
    alt_overlay = CheckpointOverlay(
        manifest=SAMPLE_OVERLAY.manifest,
        schema=SAMPLE_OVERLAY.schema,
        assets_subdir="alt_carrier",
    )
    alt_recipe = replace(_sample_recipe(overlay=alt_overlay), name="alt_synth_model")
    with pytest.raises(UsageError, match="conflicting assets_subdir"):
        resolve(str(valid_overlay), recipes=(recipe, alt_recipe))


def test_overlay_verify_rejects_missing_snapshot_when_complete_is_required(tmp_path):
    recipe = _sample_recipe()
    hub_cache = tmp_path / "missing-hub"

    # Remote overlay snapshot that does not exist yet: pre-download verify() returns cleanly,
    # while post-download verify(complete=True) must raise UsageError.
    by_alias = resolve("synth_model-overlay", hub_cache, recipes=(recipe,))
    assert not by_alias.snapshot(hub_cache).exists()
    by_alias.verify(hub_cache)
    with pytest.raises(UsageError, match="missing overlay manifest"):
        by_alias.verify(hub_cache, complete=True)

    # Local overlay directory deleted after resolve(): verify() defaults to complete=True and must raise UsageError.
    local_root, _, _ = _build_overlay_dir(tmp_path / "deleted-local")
    local_model = resolve(str(local_root), recipes=(recipe,))
    shutil.rmtree(local_root)
    assert not local_model.snapshot(hub_cache).exists()
    with pytest.raises(UsageError, match="missing overlay manifest"):
        local_model.verify(hub_cache)


def test_hub_overlay_resolution_metadata_only_verify_root_carrier_and_multi_match(tmp_path, monkeypatch):
    import huggingface_hub
    from huggingface_hub.errors import EntryNotFoundError

    hub_cache = tmp_path / "hub"
    commit = "abcdef0123456789abcdef0123456789abcdef01"
    config = Configuration(tmp_path / "cfg" / "config.toml", {"paths": {"hub_cache": str(hub_cache)}}, False)

    # Case 1: Metadata-only Hub snapshot (no shards/sidecars/required files yet) with stray root config/index.
    # resolve_model() must succeed before fetch(), report cached()==False, and reject verify(complete=True).
    snap_sub = hub_cache / "models--other--Overlay-Repo" / "snapshots" / commit
    _, carrier_bytes, sidecar_bytes = _build_overlay_dir(
        snap_sub,
        root_config={"architectures": ["SynthModelForCausalLM"]},
        write_payloads=False,
    )
    # Stray root index would misclassify this repo as plain if root metadata were checked first.
    (snap_sub / "model.safetensors.index.json").write_text(json.dumps({
        "metadata": {"total_size": 999},
        "weight_map": {"weight": "root.safetensors"},
    }))

    # Case 2: Undeclared Hub overlay repo with assets_subdir="" (root carrier + sidecars).
    root_overlay = CheckpointOverlay(manifest="root-overlay.json", schema="example.root-overlay.v2", assets_subdir="")
    snap_root_carrier = hub_cache / "models--other--Root-Overlay" / "snapshots" / commit
    _, root_carrier_bytes, root_sidecar_bytes = _build_overlay_dir(
        snap_root_carrier,
        overlay=root_overlay,
        write_payloads=False,
    )

    # Case 3: Matching overlay manifest whose carrier metadata is missing must raise UsageError, never fall back.
    snap_broken = hub_cache / "models--other--Broken-Overlay" / "snapshots" / commit
    snap_broken.mkdir(parents=True)
    (snap_broken / SAMPLE_OVERLAY.manifest).write_text(json.dumps({"schema": SAMPLE_OVERLAY.schema}))
    (snap_broken / "config.json").write_text(json.dumps({"architectures": ["SynthModelForCausalLM"]}))
    (snap_broken / "model.safetensors.index.json").write_text(json.dumps({
        "metadata": {"total_size": 999},
        "weight_map": {"weight": "root.safetensors"},
    }))

    # Case 4: Two overlays sharing manifest/schema/assets_subdir with different architectures: all matched overlays reach _supporting.
    second_overlay = CheckpointOverlay(
        manifest=SAMPLE_OVERLAY.manifest,
        schema=SAMPLE_OVERLAY.schema,
        assets_subdir=SAMPLE_OVERLAY.assets_subdir,
        required_files=("meta/other.json",),
    )
    snap_second_arch = hub_cache / "models--other--Second-Arch" / "snapshots" / commit
    _, second_carrier, second_sidecars = _build_overlay_dir(
        snap_second_arch,
        overlay=second_overlay,
        architecture="SecondSynthArch",
        write_payloads=False,
    )

    # Case 5: Undeclared plain repo for a non-overlay architecture fetches config.json first with zero overlay probes.
    plain_only_recipe = Recipe(
        name="plain_only",
        served_model_name="Plain-Only",
        checkpoints=(Checkpoint(
            alias="plain-only",
            repository="example/Plain-Only",
            revision="3" * 40,
            architecture="PlainOnlyArch",
            stored_bytes=10 << 30,
            device_bytes=10 << 30,
        ),),
        context=32768,
        page_tokens=128,
        ranks=MappingProxyType({1: RankCosts(1 << 20, 1 << 20, 1 << 28)}),
        prepare=lambda *args, **kwargs: None,
        usage=lambda prepared: (),
        sampling_defaults=SamplingDefaults(temperature=1.0, top_p=0.95, top_k=20),
    )
    snap_plain_only = hub_cache / "models--other--Plain-Only" / "snapshots" / commit
    snap_plain_only.mkdir(parents=True)
    (snap_plain_only / "config.json").write_text(json.dumps({"architectures": ["PlainOnlyArch"]}))
    (snap_plain_only / "model.safetensors.index.json").write_text(json.dumps({
        "metadata": {"total_size": 512},
        "weight_map": {"weight": "shard.safetensors"},
    }))

    repo_dirs = {
        "example/synth_model-Overlay": snap_sub,
        "other/Overlay-Repo": snap_sub,
        "other/Root-Overlay": snap_root_carrier,
        "other/Broken-Overlay": snap_broken,
        "other/Second-Arch": snap_second_arch,
        "other/Plain-Only": snap_plain_only,
    }
    requests = []

    def fake_download(repo_id, filename, *, revision=None, cache_dir=None):
        requests.append((repo_id, filename))
        target = repo_dirs[repo_id] / filename
        if not target.is_file():
            raise EntryNotFoundError(f"missing {filename}")
        return str(target)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", fake_download)

    recipe1 = _sample_recipe()
    recipe2 = _sample_recipe(overlay=second_overlay, architecture="SecondSynthArch", name="second_synth")
    recipe_root = _sample_recipe(overlay=root_overlay, name="root_synth")
    all_recipes = (recipe1, recipe2, recipe_root, plain_only_recipe)

    # Plain non-overlay architecture fetches config.json first and never probes any overlay manifest.
    requests.clear()
    plain_hub = resolve(f"other/Plain-Only@{commit}", hub_cache, recipes=all_recipes)
    assert plain_hub.checkpoint.overlay is None
    assert plain_hub.checkpoint.stored_bytes == 512
    assert requests == [("other/Plain-Only", "config.json"), ("other/Plain-Only", "model.safetensors.index.json")]

    # resolve_model() on metadata-only Hub overlay snapshot succeeds pre-download and enforces completeness post-download.
    model = resolve_model(config, f"other/Overlay-Repo@{commit}", recipes=(recipe1,))
    assert model.directory is None
    assert model.checkpoint.revision == commit
    assert model.checkpoint.overlay is SAMPLE_OVERLAY
    assert model.checkpoint.stored_bytes == carrier_bytes + sidecar_bytes
    assert model.cached(hub_cache) is False
    with pytest.raises(UsageError):
        model.verify(hub_cache, complete=True)

    # Declared overlay repo at non-pinned revision resolves as overlay with carrier + sidecars.
    pinned_alt = resolve(f"example/synth_model-Overlay@{commit}", hub_cache, recipes=(recipe1,))
    assert pinned_alt.checkpoint.overlay is SAMPLE_OVERLAY
    assert pinned_alt.checkpoint.stored_bytes == carrier_bytes + sidecar_bytes

    # Root-carrier overlay (assets_subdir="") is detected instead of misclassified as plain.
    root_model = resolve(f"other/Root-Overlay@{commit}", hub_cache, recipes=(recipe_root,))
    assert root_model.checkpoint.overlay is root_overlay
    assert root_model.checkpoint.stored_bytes == root_carrier_bytes + root_sidecar_bytes

    # Broken overlay declaring schema without carrier metadata raises UsageError instead of falling back to root.
    with pytest.raises(UsageError, match="lacks carrier metadata"):
        resolve(f"other/Broken-Overlay@{commit}", hub_cache, recipes=(recipe1,))

    # Second matched overlay with matching architecture is selected cleanly by _supporting.
    second_model = resolve(f"other/Second-Arch@{commit}", hub_cache, recipes=all_recipes)
    assert second_model.checkpoint.overlay is second_overlay
    assert second_model.checkpoint.stored_bytes == second_carrier + second_sidecars


def test_overlay_helpers_support_manifest_without_files_key(tmp_path):
    minimal = CheckpointOverlay(
        manifest="overlay.json",
        schema="example.minimal.v1",
        assets_subdir="carrier",
        required_files=("meta/info.json",),
    )
    root = tmp_path / "minimal"
    carrier = root / "carrier"
    carrier.mkdir(parents=True)
    payload_bytes = _write_safetensors(carrier / "weights.safetensors", b"\x03" * 32)
    (carrier / "model.safetensors.index.json").write_text(json.dumps({
        "metadata": {"total_size": payload_bytes},
        "weight_map": {"weight": "weights.safetensors"},
    }))
    (root / "meta").mkdir()
    (root / "meta" / "info.json").write_text("{}")
    (root / "overlay.json").write_text(json.dumps({"schema": minimal.schema}))

    assert overlay_stored_bytes(root, minimal) == payload_bytes
    assert check_overlay(root, minimal) == (carrier, payload_bytes)


def test_publisher_reads_model_license_through_overlay_assets_root(tmp_path):
    recipe = _sample_recipe()
    card = "---\nlicense: apache-2.0\n---\n# Synthetic Carrier\n"
    release, _, _ = _build_overlay_dir(tmp_path / "licensed-release", carrier_readme=card)
    (release / "carrier" / "LICENSE").write_text("Apache-2.0 text")

    config = Configuration(tmp_path / "cfg" / "config.toml", {}, False)
    args = SimpleNamespace(official_source=None)

    local_model = resolve(str(release), recipes=(recipe,))
    assert _publisher(config, args, local_model, tmp_path / "hub").license == License("apache-2.0", "")

    hub_cache = tmp_path / "hub"
    repo_model = resolve("synth_model-overlay", hub_cache, recipes=(recipe,))
    snapshot = repo_model.snapshot(hub_cache)
    snapshot.parent.mkdir(parents=True)
    snapshot.symlink_to(release)
    assert _publisher(config, args, repo_model, hub_cache).license == License(
        "apache-2.0",
        f"https://huggingface.co/{repo_model.checkpoint.repository}/blob/{repo_model.checkpoint.revision}/carrier/LICENSE",
    )

    (release / "carrier" / "README.md").write_text(
        "---\nlicense: other\nlicense_name: carrier-terms\nlicense_link: TERMS.md\n---\n# Carrier\n"
    )
    assert _publisher(config, args, repo_model, hub_cache).license == License(
        "carrier-terms",
        f"https://huggingface.co/{repo_model.checkpoint.repository}/blob/{repo_model.checkpoint.revision}/carrier/TERMS.md",
    )

    # Missing carrier assets raises UsageError instead of silently reading a root README.md license.
    missing_carrier, _, _ = _build_overlay_dir(tmp_path / "missing-carrier-pub", carrier_readme=card)
    missing_carrier_model = resolve(str(missing_carrier), recipes=(recipe,))
    (missing_carrier / "README.md").write_text("---\nlicense: mit\n---\n# Wrong Root License\n")
    (missing_carrier / "carrier" / "model.safetensors.index.json").unlink()
    with pytest.raises(UsageError, match="lacks safetensors assets"):
        _publisher(config, args, missing_carrier_model, hub_cache)


def test_core_declaration_and_overlay_imports_stay_model_dependency_free():
    root = Path(__file__).resolve().parents[2]
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; import ignition.declaration, ignition.registry, ignition.planning, "
            "ignition.cli.help, ignition.preparation.checkpoint; "
            "assert not {'torch', 'transformers', 'flare_heliopause'} & set(sys.modules)",
        ],
        cwd=root,
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
