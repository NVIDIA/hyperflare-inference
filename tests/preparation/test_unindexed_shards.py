# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for recipe-declared unindexed multi-shard safetensors checkpoints."""

from __future__ import annotations

import json
import struct
from pathlib import Path
from types import SimpleNamespace

import pytest

from ignition.declaration import Checkpoint, RankCosts, Recipe
from ignition.errors import UsageError
from ignition.preparation.checkpoint import (
    CheckpointError,
    _MAX_UNINDEXED_SHARDS,
    inspect_indexed_checkpoint,
    validate_unindexed_shard_names,
)
from ignition.registry import ResolvedModel, _snapshot_cached, resolve, snapshot_directory


def _write_safetensors(path: Path, tensors: dict[str, tuple[str, list[int], bytes]]) -> None:
    header: dict[str, object] = {}
    offset = 0
    payload = bytearray()
    for name, (dtype, shape, raw) in tensors.items():
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [offset, offset + len(raw)]}
        payload.extend(raw)
        offset += len(raw)
    header_bytes = json.dumps(header).encode("utf-8")
    with path.open("wb") as handle:
        handle.write(struct.pack("<Q", len(header_bytes)))
        handle.write(header_bytes)
        handle.write(payload)


def _make_recipe(*, revision: str = "a" * 40, shard_names=None) -> tuple[Recipe, Checkpoint]:
    checkpoint = Checkpoint(
        alias="toy",
        repository="example/toy",
        revision=revision,
        architecture="ToyForCausalLM",
        stored_bytes=999_999_999,
        device_bytes=999_999_999,
        expansion_bytes=0,
    )
    recipe = Recipe(
        name="toy",
        served_model_name="Toy",
        prepare=lambda *a, **kw: None,
        usage=lambda *a, **kw: (),
        checkpoints=(checkpoint,),
        context=4096,
        page_tokens=128,
        verification_rows=0,
        ranks={4: RankCosts(1, 1, 1)},
        shard_names=shard_names,
    )
    return recipe, checkpoint


def test_recipe_rejects_non_callable_shard_names() -> None:
    with pytest.raises(TypeError, match="callable"):
        _make_recipe(shard_names=("top.safetensors",))


def test_validate_unindexed_shard_names_bounds_and_paths() -> None:
    assert validate_unindexed_shard_names(["top.safetensors", "layer-000.safetensors"]) == (
        "top.safetensors",
        "layer-000.safetensors",
    )
    for bad in (
        "top.safetensors",
        b"top.safetensors",
        [],
        [123],
        ["../escape.safetensors"],
        ["/abs/shard.safetensors"],
        ["weights.bin"],
        ["dup.safetensors", "dup.safetensors"],
        [f"layer-{i:04d}.safetensors" for i in range(_MAX_UNINDEXED_SHARDS + 1)],
    ):
        with pytest.raises(CheckpointError):
            validate_unindexed_shard_names(bad)  # type: ignore[arg-type]


def test_inspect_indexed_checkpoint_with_unindexed_shards(tmp_path: Path, monkeypatch) -> None:
    _write_safetensors(tmp_path / "top.safetensors", {"embed": ("F32", [4], b"\x00" * 16)})
    _write_safetensors(tmp_path / "layer-000.safetensors", {"w0": ("F32", [4], b"\x00" * 16)})

    manifest = inspect_indexed_checkpoint(tmp_path, shard_names=("top.safetensors", "layer-000.safetensors"))
    assert manifest.index_path is None
    assert set(manifest.tensors) == {"embed", "w0"}
    assert [shard.path for shard in manifest.shards] == ["top.safetensors", "layer-000.safetensors"]

    # Missing shard fails cleanly.
    with pytest.raises(CheckpointError, match="layer-001.safetensors"):
        inspect_indexed_checkpoint(tmp_path, shard_names=("top.safetensors", "layer-000.safetensors", "layer-001.safetensors"))

    # Duplicate tensor across shards fails cleanly.
    _write_safetensors(tmp_path / "layer-001.safetensors", {"w0": ("F32", [4], b"\x00" * 16)})
    with pytest.raises(CheckpointError, match="duplicate tensor across shards: w0"):
        inspect_indexed_checkpoint(tmp_path, shard_names=("top.safetensors", "layer-000.safetensors", "layer-001.safetensors"))

    # RemoteSource lookup reads remote.files/headers without touching payload files on disk.
    remote_dir = tmp_path / "remote"
    remote_dir.mkdir()
    top_bytes = (tmp_path / "top.safetensors").read_bytes()
    top_hdr_len = 8 + int.from_bytes(top_bytes[:8], "little")
    layer_bytes = (tmp_path / "layer-000.safetensors").read_bytes()
    layer_hdr_len = 8 + int.from_bytes(layer_bytes[:8], "little")
    fake_remote = SimpleNamespace(
        snapshot=remote_dir.resolve(),
        files={
            "top.safetensors": {"bytes": len(top_bytes)},
            "layer-000.safetensors": {"bytes": len(layer_bytes)},
        },
        headers={
            "top.safetensors": top_bytes[:top_hdr_len],
            "layer-000.safetensors": layer_bytes[:layer_hdr_len],
        },
        name=lambda path: path.resolve().relative_to(remote_dir.resolve()).as_posix(),
    )
    monkeypatch.setattr("ignition.preparation.checkpoint_source.source_for", lambda _snap: fake_remote)
    remote_manifest = inspect_indexed_checkpoint(remote_dir, shard_names=("top.safetensors", "layer-000.safetensors"))
    assert set(remote_manifest.tensors) == {"embed", "w0"}
    with pytest.raises(CheckpointError, match="missing required shard: layer-999.safetensors"):
        inspect_indexed_checkpoint(remote_dir, shard_names=("top.safetensors", "layer-999.safetensors"))


def test_registry_resolve_cache_and_verify_with_shard_names(tmp_path: Path) -> None:
    def hook(snapshot: Path) -> tuple[str, ...] | None:
        cfg = snapshot / "config.json"
        if not cfg.is_file():
            return None
        data = json.loads(cfg.read_text())
        if data.get("custom_layout") != "multi":
            return None
        return ("top.safetensors", "layer-000.safetensors", "layer-001.safetensors")

    recipe, _ = _make_recipe(shard_names=hook)
    local_dir = tmp_path / "local-multi"
    local_dir.mkdir()
    (local_dir / "config.json").write_text(json.dumps({"architectures": ["ToyForCausalLM"], "custom_layout": "multi"}))
    _write_safetensors(local_dir / "top.safetensors", {"embed": ("F32", [4], b"\x00" * 16)})
    _write_safetensors(local_dir / "layer-000.safetensors", {"w0": ("F32", [4], b"\x00" * 16)})
    _write_safetensors(local_dir / "layer-001.safetensors", {"w1": ("F32", [4], b"\x00" * 16)})
    expected_bytes = sum((local_dir / name).stat().st_size for name in hook(local_dir))

    resolved = resolve(str(local_dir), tmp_path, recipes=(recipe,))
    assert resolved.cached(tmp_path) is True
    assert resolved.checkpoint.stored_bytes == expected_bytes
    resolved.verify(tmp_path)

    (local_dir / "layer-001.safetensors").unlink()
    assert resolved.cached(tmp_path) is False
    with pytest.raises(UsageError, match="missing checkpoint shard: layer-001.safetensors"):
        resolved.verify(tmp_path)
    with pytest.raises(UsageError, match="missing checkpoint shard: layer-001.safetensors"):
        resolve(str(local_dir), tmp_path, recipes=(recipe,))

    # Hub-backed ResolvedModel defaults to complete=False so partial downloads resume.
    hub_recipe, hub_ckpt = _make_recipe(revision="b" * 40, shard_names=hook)
    hub_cache = tmp_path / "hub"
    snapshot = snapshot_directory(hub_cache, hub_ckpt, shard_names=hook)
    snapshot.mkdir(parents=True)
    (snapshot / "config.json").write_text(json.dumps({"architectures": ["ToyForCausalLM"], "custom_layout": "multi"}))
    _write_safetensors(snapshot / "top.safetensors", {"embed": ("F32", [4], b"\x00" * 16)})
    _write_safetensors(snapshot / "layer-000.safetensors", {"w0": ("F32", [4], b"\x00" * 16)})

    hub_model = ResolvedModel(hub_recipe, hub_ckpt)
    assert hub_model.cached(hub_cache) is False
    hub_model.verify(hub_cache)
    hub_model.verify(hub_cache, complete=False)
    with pytest.raises(UsageError, match="missing checkpoint shard: layer-001.safetensors"):
        hub_model.verify(hub_cache, complete=True)

    # Empty shard present on disk is rejected even when complete=False or complete=True.
    (snapshot / "layer-001.safetensors").write_bytes(b"")
    with pytest.raises(UsageError, match="empty checkpoint shard: layer-001.safetensors"):
        hub_model.verify(hub_cache, complete=False)
    with pytest.raises(UsageError, match="empty checkpoint shard: layer-001.safetensors"):
        hub_model.verify(hub_cache, complete=True)

    # Errors raised by the hook surface as unreadable checkpoint shard metadata.
    bad_recipe, bad_ckpt = _make_recipe(
        revision="c" * 40,
        shard_names=lambda _snap: (_ for _ in ()).throw(ValueError("bad shard metadata")),
    )
    snapshot_directory(hub_cache, bad_ckpt).mkdir(parents=True)
    with pytest.raises(UsageError, match="unreadable checkpoint shard metadata: bad shard metadata"):
        ResolvedModel(bad_recipe, bad_ckpt).verify(hub_cache, complete=False)


def test_declared_hub_cold_verify_skips_unindexed_hook_without_config_guard(tmp_path: Path) -> None:
    calls: list[Path] = []

    def hook(snapshot: Path) -> tuple[str, ...]:
        calls.append(snapshot)
        data = json.loads((snapshot / "config.json").read_text())
        return ("top.safetensors",) if data.get("custom_layout") == "multi" else ()

    recipe, checkpoint = _make_recipe(revision="d" * 40, shard_names=hook)
    hub_cache = tmp_path / "hub"
    model = ResolvedModel(recipe, checkpoint)
    assert model.cached(hub_cache) is False
    assert calls == []
    model.verify(hub_cache)
    assert calls == []

    # A partial snapshot without config.json is not applicable before download completes.
    snapshot = snapshot_directory(hub_cache, checkpoint, shard_names=hook)
    snapshot.mkdir(parents=True)
    model.verify(hub_cache)
    assert calls and set(calls) == {snapshot}
    with pytest.raises(UsageError, match="unreadable checkpoint shard metadata"):
        model.verify(hub_cache, complete=True)


def test_unindexed_hook_partial_config_key_error_wraps_as_usage_error(tmp_path: Path) -> None:
    def hook(snapshot: Path) -> tuple[str, ...]:
        data = json.loads((snapshot / "config.json").read_text())
        return tuple(data["shard_names"])

    recipe, checkpoint = _make_recipe(shard_names=hook)
    local_dir = tmp_path / "partial-config"
    local_dir.mkdir()
    (local_dir / "config.json").write_text(json.dumps({"architectures": ["ToyForCausalLM"]}))
    model = ResolvedModel(recipe, checkpoint, local_dir)
    assert model.cached(tmp_path) is False
    with pytest.raises(UsageError, match="unreadable checkpoint shard metadata"):
        model.verify(tmp_path)
    with pytest.raises(UsageError, match="unreadable checkpoint shard metadata"):
        resolve(str(local_dir), tmp_path, recipes=(recipe,))


def test_default_none_shard_names_preserves_unindexed_fallbacks(tmp_path: Path) -> None:
    gguf_dir = tmp_path / "gguf"
    gguf_dir.mkdir()
    # Duplicate-key config.json must not break GGUF caching or verify when shard_names is None.
    (gguf_dir / "config.json").write_text('{"a": 1, "a": 2}')
    (gguf_dir / "model.gguf").write_bytes(b"GGUF")

    recipe, checkpoint = _make_recipe()
    model = ResolvedModel(recipe, checkpoint, gguf_dir)
    assert _snapshot_cached(gguf_dir) is True
    assert model.cached(tmp_path) is True
    model.verify(tmp_path)
    with pytest.raises(FileNotFoundError):
        inspect_indexed_checkpoint(gguf_dir)

    # A hook returning None also leaves GGUF fallback intact.
    none_recipe, none_ckpt = _make_recipe(shard_names=lambda _snap: None)
    assert _snapshot_cached(gguf_dir, shard_names=none_recipe.shard_names) is True
    ResolvedModel(none_recipe, none_ckpt, gguf_dir).verify(tmp_path)
