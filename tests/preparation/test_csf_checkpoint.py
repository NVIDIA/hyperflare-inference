# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Recipe-free core tests for MXFP4-CSF and NVFP4-CSF checkpoint container inspection."""

import hashlib
import json
from pathlib import Path

import pytest

from ignition.preparation.checkpoint import CheckpointError, inspect_indexed_checkpoint
from ignition.preparation.csf_checkpoint import (
    CsfCheckpoint,
    FORMATS,
    Mxfp4CsfCheckpoint,
    csf_format,
    inspect_csf,
    inspect_mxfp4_csf,
)
from ignition.registry import _csf_container


def _write_safetensors(path: Path, header: dict) -> int:
    raw = json.dumps(header).encode()
    payload = max((entry["data_offsets"][1] for entry in header.values()), default=0)
    path.write_bytes(len(raw).to_bytes(8, "little") + raw + bytes(payload))
    return path.stat().st_size


def _write_metadata(metadata: Path, weight_map: dict, architectures: list[str]) -> dict[str, str]:
    metadata.mkdir(parents=True, exist_ok=True)
    assets = {
        "config.json": {"architectures": architectures},
        "tokenizer.json": {},
        "tokenizer_config.json": {},
        "model.safetensors.index.json": {"weight_map": weight_map},
    }
    hashes = {}
    for name, value in assets.items():
        data = json.dumps(value).encode()
        (metadata / name).write_bytes(data)
        hashes[name] = hashlib.sha256(data).hexdigest()
    return hashes


def _mxfp4_container(root: Path) -> dict:
    metadata, tensors = root / "metadata", root / "tensors"
    tensors.mkdir(parents=True, exist_ok=True)
    weight_map = {
        "experts.0.w1.weight": "shard.safetensors",
        "experts.0.w1.scale": "shard.safetensors",
    }
    hashes = _write_metadata(metadata, weight_map, ["SyntheticModel"])
    # 32 rows x 64 packed bytes -> 4 scale columns -> 1 bit per scale -> 2 bytes/row -> 64 bytes fixed plane.
    fixed_bytes = 32 * 2
    header = {
        "experts.0.w1.weight": {"dtype": "U8", "shape": [32, 64], "data_offsets": [0, 2048]},
        "experts.0.w1.scale.mxfp4_csf_fixed": {
            "dtype": "U8",
            "shape": [fixed_bytes],
            "data_offsets": [2048, 2048 + fixed_bytes],
        },
        "experts.0.w1.scale.mxfp4_csf_exceptions": {
            "dtype": "U32",
            "shape": [1],
            "data_offsets": [2048 + fixed_bytes, 2048 + fixed_bytes + 4],
        },
    }
    size = _write_safetensors(tensors / "shard.safetensors", header)
    manifest = {
        "schema": "lil-mxfp4-csf-checkpoint/1",
        "codec": "row-base-offset1-u24-exceptions/1",
        "compressed_scale_count": 1,
        "metadata_sha256": hashes,
        "compressed_weight_file_bytes": size,
        "shards": [{"file": "shard.safetensors", "target_file_bytes": size}],
    }
    (root / "manifest.json").write_text(json.dumps(manifest))
    return manifest


def _nvfp4_container(root: Path, *, fixed_shape=(32 * 3,), include_fixed: bool = True) -> dict:
    """A 32x64 NVFP4 projection whose packed weight and scale planes lie in different shards."""
    metadata, tensors = root / "metadata", root / "tensors"
    tensors.mkdir(parents=True, exist_ok=True)
    weight_map = {
        "experts.0.up_proj.weight": "a.safetensors",
        "experts.0.up_proj.weight_scale": "b.safetensors",
        "experts.0.up_proj.weight_scale_2": "b.safetensors",
    }
    hashes = _write_metadata(metadata, weight_map, ["GlmMoeDsaForCausalLM"])
    fixed = 1
    for extent in fixed_shape:
        fixed *= extent
    shard_b = {}
    offset = 0
    if include_fixed:
        shard_b["experts.0.up_proj.weight_scale.nvfp4_csf_fixed"] = {
            "dtype": "U8",
            "shape": list(fixed_shape),
            "data_offsets": [offset, offset + fixed],
        }
        offset += fixed
    shard_b["experts.0.up_proj.weight_scale.nvfp4_csf_exceptions"] = {
        "dtype": "U32",
        "shape": [2],
        "data_offsets": [offset, offset + 8],
    }
    offset += 8
    shard_b["experts.0.up_proj.weight_scale_2"] = {
        "dtype": "F32",
        "shape": [],
        "data_offsets": [offset, offset + 4],
    }
    headers = {
        "a.safetensors": {
            "experts.0.up_proj.weight": {"dtype": "U8", "shape": [32, 32], "data_offsets": [0, 1024]},
        },
        "b.safetensors": shard_b,
    }
    shards = []
    for file, header in headers.items():
        size = _write_safetensors(tensors / file, header)
        shards.append({"file": file, "target_file_bytes": size})
    manifest = {
        "schema": "lil-nvfp4-csf-checkpoint/1",
        "codec": "byte-window4-fixed-stream-u24-exceptions/1",
        "compressed_scale_count": 1 if include_fixed else 0,
        "metadata_sha256": hashes,
        "compressed_weight_file_bytes": sum(shard["target_file_bytes"] for shard in shards),
        "shards": shards,
    }
    (root / "manifest.json").write_text(json.dumps(manifest))
    return manifest


def test_compatibility_aliases_point_to_generalized_csf_symbols():
    assert Mxfp4CsfCheckpoint is CsfCheckpoint
    assert inspect_mxfp4_csf is inspect_csf
    assert set(FORMATS) == {"lil-mxfp4-csf-checkpoint/1", "lil-nvfp4-csf-checkpoint/1"}
    assert FORMATS["lil-mxfp4-csf-checkpoint/1"].slab_bytes(4) == 32
    assert FORMATS["lil-nvfp4-csf-checkpoint/1"].slab_bytes(4) == 48


def test_mxfp4_container_inspection(tmp_path):
    _mxfp4_container(tmp_path)
    result = inspect_indexed_checkpoint(tmp_path)
    assert isinstance(result, CsfCheckpoint)
    assert result.metadata_path == tmp_path / "metadata"
    assert result.index_path is None
    assert result.compressed_scales == frozenset({"experts.0.w1.scale"})
    assert _csf_container(tmp_path) is not None


def test_nvfp4_container_pairs_scale_planes_with_weight_in_another_shard(tmp_path):
    _nvfp4_container(tmp_path)
    result = inspect_indexed_checkpoint(tmp_path)
    assert isinstance(result, CsfCheckpoint)
    assert result.metadata_path == tmp_path / "metadata"
    assert result.index_path is None
    assert result.compressed_scales == frozenset({"experts.0.up_proj.weight_scale"})
    assert _csf_container(tmp_path) is not None


def test_nvfp4_container_rejects_mxfp4_plane_geometry(tmp_path):
    _nvfp4_container(tmp_path, fixed_shape=(32 * 2,))
    with pytest.raises(CheckpointError, match="scale plane geometry"):
        inspect_indexed_checkpoint(tmp_path)


def test_nvfp4_container_rejects_mismatched_codec(tmp_path):
    manifest = _nvfp4_container(tmp_path)
    manifest["codec"] = "row-base-offset1-u24-exceptions/1"
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(CheckpointError, match="scale codec"):
        inspect_indexed_checkpoint(tmp_path)


def test_nvfp4_container_rejects_tampered_metadata_sha256(tmp_path):
    _nvfp4_container(tmp_path)
    (tmp_path / "metadata" / "config.json").write_text(json.dumps({"architectures": ["Tampered"]}))
    with pytest.raises(CheckpointError, match="metadata differs"):
        inspect_indexed_checkpoint(tmp_path)


def test_nvfp4_container_rejects_orphaned_exception_plane(tmp_path):
    _nvfp4_container(tmp_path, include_fixed=False)
    with pytest.raises(CheckpointError, match="lacks its fixed plane"):
        inspect_indexed_checkpoint(tmp_path)


@pytest.mark.parametrize("inspector", [inspect_csf, inspect_mxfp4_csf])
@pytest.mark.parametrize(
    "description",
    [
        None,
        [],
        "lil-nvfp4-csf-checkpoint/1",
        {},
        {"schema": "lil-unknown-csf-checkpoint/1"},
        {"schema": {"name": "lil-nvfp4-csf-checkpoint/1"}},
        {"schema": ["lil-nvfp4-csf-checkpoint/1"]},
        {"schema": 42},
        {"schema": None},
    ],
)
def test_inspect_csf_rejects_missing_or_unsupported_schema(tmp_path, inspector, description):
    assert csf_format(description) is None
    with pytest.raises(CheckpointError, match="unsupported CSF container schema"):
        inspector(tmp_path, description)


def test_csf_format_resolves_supported_schemas():
    for schema, expected in FORMATS.items():
        assert csf_format({"schema": schema}) is expected


@pytest.mark.parametrize("schema", [{"name": "lil-nvfp4-csf-checkpoint/1"}, ["lil-nvfp4-csf-checkpoint/1"], 42, None])
def test_plain_checkpoint_with_non_string_manifest_schema_does_not_fail(tmp_path, schema):
    (tmp_path / "manifest.json").write_text(json.dumps({"schema": schema}))
    _write_safetensors(
        tmp_path / "model.safetensors",
        {"w": {"dtype": "U8", "shape": [4], "data_offsets": [0, 4]}},
    )
    assert _csf_container(tmp_path) is None
    result = inspect_indexed_checkpoint(tmp_path)
    assert result.shard_paths == (tmp_path / "model.safetensors",)
