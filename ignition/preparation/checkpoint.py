# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Validate checkpoint metadata without importing torch or reading tensor payloads.

Tensor transfer belongs to b12x.loader.DirectWeightSession. Its manifest reader
requires a CUDA session; this preflight runs before CUDA initialization.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ignition.declaration import CheckpointOverlay


class CheckpointError(ValueError):
    """Checkpoint metadata does not satisfy the prepared model's contract."""


@dataclass(frozen=True, slots=True)
class TensorMetadata:
    name: str
    shard: str
    offset: int
    nbytes: int
    shape: tuple[int, ...]
    dtype: str

    @property
    def component(self) -> str:
        if self.name.startswith("mtp."):
            return "mtp"
        if ".ngram_embedding." in self.name:
            return "ple_tables"
        if self.name.startswith("model.visual."):
            return "vision"
        if ".mlp.experts." in self.name:
            return "decoder_experts"
        return "decoder_other"


@dataclass(frozen=True, slots=True)
class ShardMetadata:
    path: str
    file_size: int
    header_size: int
    header_sha256: str
    tensor_count: int


@dataclass(frozen=True, slots=True)
class IndexedCheckpoint:
    snapshot: Path
    tensors: Mapping[str, TensorMetadata]
    shards: tuple[ShardMetadata, ...]

    @property
    def shard_paths(self) -> tuple[Path, ...]:
        return tuple(self.snapshot / shard.path for shard in self.shards)

    @property
    def index_path(self) -> Path | None:
        path = self.snapshot / "model.safetensors.index.json"
        return path if path.is_file() else None

    @property
    def metadata_path(self) -> Path:
        return self.snapshot


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise CheckpointError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _parse_json(raw: bytes, source: str) -> dict:
    try:
        value = json.loads(raw, object_pairs_hook=_unique_object)
    except (ValueError, UnicodeError) as exc:
        raise CheckpointError(f"{source}: {exc}") from exc
    if not isinstance(value, dict):
        raise CheckpointError(f"{source}: expected a JSON object")
    return value


_DTYPE_BYTES = {"BF16": 2, "F32": 4, "F8_E4M3": 1, "F8_E8M0": 1,
                "I8": 1, "U8": 1, "U16": 2, "I32": 4, "U32": 4, "I64": 8}


def _read_header(path: Path, shard: str) -> tuple[ShardMetadata, dict[str, TensorMetadata]]:
    from .checkpoint_source import source_for

    remote = source_for(path)
    if remote is not None:
        name = remote.name(path)
        size = remote.files[name]["bytes"]
        content = remote.headers[name]
        prefix, raw = content[:8], content[8:]
        length = int.from_bytes(prefix, "little")
        if len(prefix) != 8 or length == 0 or length > 100 << 20 or length > size - 8 or len(raw) != length:
            raise CheckpointError(f"{shard}: invalid remote safetensors header")
    else:
        with path.open("rb", buffering=0) as source:
            size = os.fstat(source.fileno()).st_size
            prefix = source.read(8)
            if len(prefix) != 8:
                raise CheckpointError(f"{shard}: truncated safetensors length")
            length = int.from_bytes(prefix, "little")
            if length == 0 or length > 100 << 20 or length > size - 8:
                raise CheckpointError(f"{shard}: invalid safetensors header length")
            raw = source.read(length)
            if len(raw) != length:
                raise CheckpointError(f"{shard}: truncated safetensors header")
    header = _parse_json(raw, shard)
    tensors = {}
    data_start = 8 + length
    for name, entry in header.items():
        if name == "__metadata__":
            if not isinstance(entry, dict) or any(not isinstance(v, str) for v in entry.values()):
                raise CheckpointError(f"{shard}: invalid safetensors metadata")
            continue
        if not name or not isinstance(entry, dict):
            raise CheckpointError(f"{shard}: invalid tensor entry {name!r}")
        shape = entry.get("shape")
        offsets = entry.get("data_offsets")
        dtype = entry.get("dtype")
        if (
            not isinstance(shape, list) or any(type(v) is not int or v < 0 for v in shape)
            or not isinstance(offsets, list) or len(offsets) != 2
            or any(type(v) is not int or v < 0 for v in offsets)
            or not isinstance(dtype, str) or dtype not in _DTYPE_BYTES
        ):
            raise CheckpointError(f"{shard}: invalid shape, dtype, or offsets for {name}")
        start, end = offsets
        nbytes = math.prod(shape) * _DTYPE_BYTES[dtype]
        if end - start != nbytes or end > size - data_start:
            raise CheckpointError(f"{shard}: invalid byte range for {name}")
        tensors[name] = TensorMetadata(
            name, shard, data_start + start, nbytes, tuple(shape), dtype
        )
    end = data_start
    for tensor in sorted(tensors.values(), key=lambda value: (value.offset, value.nbytes)):
        if tensor.offset != end:
            raise CheckpointError(f"{shard}: overlap or hole at {tensor.name}")
        end += tensor.nbytes
    if end != size:
        raise CheckpointError(f"{shard}: tensor ranges do not cover the file")
    metadata = ShardMetadata(shard, size, length, hashlib.sha256(raw).hexdigest(), len(tensors))
    return metadata, tensors


def inspect_indexed_checkpoint(snapshot: str | Path) -> IndexedCheckpoint:
    """Read indexed safetensors geometry and validate byte ranges without CUDA.

    Model recipes validate configuration, tensor names and expected precision.
    The direct loader revalidates source file identity before moving payloads.
    """
    snapshot = Path(snapshot).expanduser().absolute()
    from .checkpoint_source import source_for

    remote = source_for(snapshot)
    container = snapshot / "manifest.json"
    if container.is_file():
        description = _parse_json(container.read_bytes(), "manifest.json")
        if description.get("schema") == "lil-mxfp4-csf-checkpoint/1":
            from .csf_checkpoint import inspect_mxfp4_csf

            return inspect_mxfp4_csf(snapshot, description)
    if not (snapshot / "model.safetensors.index.json").exists() and (
            (snapshot / "model.safetensors").is_file() or remote is not None and "model.safetensors" in remote.files):
        shard, tensors = _read_header(snapshot / "model.safetensors", "model.safetensors")
        return IndexedCheckpoint(snapshot, MappingProxyType(tensors), (shard,))
    index = _parse_json((snapshot / "model.safetensors.index.json").read_bytes(),
                        "model.safetensors.index.json")
    return _inspect_indexed_checkpoint(snapshot, index)


def _inspect_indexed_checkpoint(snapshot: Path, index: dict) -> IndexedCheckpoint:
    from ignition.declaration import validate_relative_path

    weight_map = index.get("weight_map")
    if not isinstance(weight_map, dict) or not weight_map:
        raise CheckpointError("model.safetensors.index.json: missing weight_map")
    shard_names = set()
    for name, shard in weight_map.items():
        if not name or not isinstance(shard, str):
            raise CheckpointError(f"invalid indexed shard for {name}: {shard!r}")
        if shard not in shard_names:
            try:
                validate_relative_path(shard, f"indexed shard for {name}")
            except ValueError as error:
                raise CheckpointError(f"invalid indexed shard for {name}: {shard!r}") from error
            if not shard.endswith(".safetensors"):
                raise CheckpointError(f"invalid indexed shard for {name}: {shard!r}")
            shard_names.add(shard)
    tensors, shards = {}, []
    for shard in sorted(shard_names):
        record, entries = _read_header(snapshot / shard, shard)
        for name in entries:
            if name in tensors:
                raise CheckpointError(f"duplicate tensor across shards: {name}")
            if weight_map.get(name) != shard:
                raise CheckpointError(f"index/shard mismatch for {name}: found in {shard}")
        tensors.update(entries)
        shards.append(record)
    missing = weight_map.keys() - tensors.keys()
    if missing:
        raise CheckpointError(f"indexed tensor missing from shards: {min(missing)}")
    total = sum(tensor.nbytes for tensor in tensors.values())
    declared = index["metadata"].get("total_size") if isinstance(index.get("metadata"), dict) else None
    if type(declared) is not int or declared < total:
        raise CheckpointError(f"index total_size is invalid for tensor payload bytes: {total}")
    return IndexedCheckpoint(snapshot, MappingProxyType(tensors), tuple(shards))


def _has_safetensors_assets(directory: Path) -> bool:
    return (directory / "model.safetensors.index.json").is_file() or (directory / "model.safetensors").is_file()


def _read_manifest_json(manifest_path: Path) -> dict | None:
    if not manifest_path.is_file() and not manifest_path.is_symlink():
        return None
    try:
        raw = manifest_path.read_bytes()
    except OSError as error:
        raise CheckpointError(f"{manifest_path} is unreadable: {error}") from error
    return _parse_json(raw, str(manifest_path))


def read_overlay_manifest(root: str | Path, overlay: CheckpointOverlay) -> dict | None:
    """Return the parsed overlay manifest when `root` declares `overlay.schema`, else None.

    Raises `CheckpointError` when `overlay.manifest` exists under `root` but
    cannot be read as a JSON object.
    """
    manifest = _read_manifest_json(Path(root).expanduser() / overlay.manifest)
    return manifest if manifest is not None and manifest.get("schema") == overlay.schema else None


def _overlay_assets_root(resolved: Path, overlay: CheckpointOverlay) -> Path:
    if not overlay.assets_subdir:
        return resolved
    assets = resolved / overlay.assets_subdir
    if not assets.is_dir() or not _has_safetensors_assets(assets):
        raise CheckpointError(
            f"{resolved} declares overlay {overlay.schema!r} but lacks safetensors assets under"
            f" {overlay.assets_subdir!r}"
        )
    return assets


def checkpoint_assets_root(
    root: str | Path,
    overlay: CheckpointOverlay | None = None,
    *,
    manifest: Mapping[str, object] | None = None,
) -> Path:
    """Return the directory holding `root`'s safetensors index and frontend assets.

    Non-overlay roots pass through unchanged: when `overlay` is `None`,
    `overlay.assets_subdir` is empty, `overlay.manifest` is absent, or the
    manifest declares another schema, returns `root`. When `root` carries a
    manifest matching `overlay.schema` and `overlay.assets_subdir` is
    non-empty, returns `root / overlay.assets_subdir` if it holds a
    safetensors index or single-file checkpoint, and raises `CheckpointError`
    otherwise so a broken or misdeclared overlay never falls back to reading
    root metadata or licenses. Raises `CheckpointError` when
    `overlay.manifest` exists but cannot be read as a JSON object.
    """
    resolved = Path(root).expanduser()
    if overlay is None or not overlay.assets_subdir:
        return resolved
    # Only roots declaring this overlay's schema redirect to assets_subdir; plain
    # checkpoints and unrelated schemas pass through to `root`.
    parsed = read_overlay_manifest(resolved, overlay) if manifest is None else manifest
    if parsed is None or parsed.get("schema") != overlay.schema:
        return resolved
    return _overlay_assets_root(resolved, overlay)


def overlay_manifest_files(manifest: Mapping[str, object]) -> tuple[tuple[str, int], ...]:
    """Validate declarative overlay manifest file entries and return `(relative_path, byte_size)` pairs."""
    from ignition.declaration import validate_relative_path

    if "files" not in manifest:
        return ()
    files = manifest["files"]
    if not isinstance(files, list) or not files:
        raise CheckpointError("overlay manifest 'files' must be a nonempty list")
    entries = []
    seen = set()
    for entry in files:
        path = entry.get("path") if isinstance(entry, dict) else None
        size = entry.get("bytes") if isinstance(entry, dict) else None
        if type(size) is not int or size <= 0:
            raise CheckpointError(f"overlay manifest file entry {entry!r} has an invalid byte size")
        try:
            validated = validate_relative_path(path, "overlay manifest file path")
        except ValueError as error:
            raise CheckpointError(str(error)) from error
        if validated in seen:
            raise CheckpointError(f"overlay manifest repeats file path {validated!r}")
        seen.add(validated)
        entries.append((validated, size))
    return tuple(entries)


def _validate_carrier_assets(assets: Path, *, check_shards: bool) -> int:
    """Validate carrier safetensors metadata (and shards when `check_shards` is True) and return payload bytes."""
    from ignition.declaration import validate_relative_path

    index_path = assets / "model.safetensors.index.json"
    single_path = assets / "model.safetensors"
    if index_path.is_file():
        try:
            raw = index_path.read_bytes()
        except OSError as error:
            raise CheckpointError(f"{index_path} is unreadable: {error}") from error
        index = _parse_json(raw, str(index_path))
        metadata = index.get("metadata")
        carrier = metadata.get("total_size") if isinstance(metadata, dict) else None
        if type(carrier) is not int or carrier <= 0:
            raise CheckpointError(f"{assets} has an invalid safetensors total_size: {carrier!r}")
        if check_shards:
            weight_map = index.get("weight_map")
            if not isinstance(weight_map, dict) or not weight_map:
                raise CheckpointError(f"{assets} has an invalid safetensors weight_map")
            seen_shards: set[str] = set()
            for shard in weight_map.values():
                if not isinstance(shard, str):
                    raise CheckpointError(f"{assets} has an invalid carrier shard path: {shard!r}")
                seen_shards.add(shard)
            missing = []
            for shard in sorted(seen_shards):
                try:
                    validate_relative_path(shard, "carrier safetensors shard")
                except ValueError as error:
                    raise CheckpointError(f"{assets} has an invalid carrier shard path: {shard!r}") from error
                if not shard.endswith(".safetensors"):
                    raise CheckpointError(f"{assets} has an invalid carrier shard path: {shard!r}")
                shard_path = assets / shard
                if not shard_path.is_file() or shard_path.stat().st_size <= 0:
                    missing.append(shard)
            if missing:
                raise CheckpointError(
                    f"{assets} lacks carrier tensor files named by its safetensors index: {', '.join(missing)}"
                )
        return carrier
    if single_path.is_file():
        carrier = single_path.stat().st_size
        if carrier <= 0:
            raise CheckpointError(f"{assets} has an invalid safetensors file size: {carrier!r}")
        return carrier
    raise CheckpointError(f"{assets} has no safetensors index or weights file")


def _overlay_files_complete(
    resolved: Path,
    overlay: CheckpointOverlay,
    entries: tuple[tuple[str, int], ...],
    assets: Path,
) -> bool:
    if not _has_safetensors_assets(assets):
        return False
    if not all((resolved / rel).is_file() for rel in overlay.required_files):
        return False
    return all((resolved / rel).is_file() and (resolved / rel).stat().st_size == size for rel, size in entries)


def check_overlay(
    root: str | Path,
    overlay: CheckpointOverlay,
    *,
    manifest: Mapping[str, object] | None = None,
    complete: bool = True,
) -> tuple[Path, int]:
    """Validate an overlay snapshot in one manifest read and return `(assets_root, stored_bytes)`.

    Reads `overlay.manifest` once (unless `manifest` is already provided) and
    verifies `overlay.schema` and `overlay_manifest_files`. When `complete` is
    True, requires the manifest, every `overlay.required_files` entry, every
    manifest-declared file at its expected byte size, and the carrier
    safetensors index and non-empty shard files under `overlay.assets_subdir`
    (or `root` when empty). When `complete` is False (pre-download metadata
    validation), returns early if the manifest is absent and validates carrier
    metadata only when present without requiring shards or sidecars on disk.
    Raises `CheckpointError` on failure.
    """
    resolved = Path(root).expanduser()
    if manifest is None:
        parsed = _read_manifest_json(resolved / overlay.manifest)
        if parsed is None:
            if not complete:
                return resolved, 0
            raise CheckpointError(f"{resolved} is missing overlay manifest {overlay.manifest}")
    else:
        parsed = manifest
    if parsed.get("schema") != overlay.schema:
        raise CheckpointError(
            f"{resolved} overlay manifest {overlay.manifest} does not declare schema {overlay.schema!r}"
        )
    entries = overlay_manifest_files(parsed)
    sidecar_bytes = sum(size for _, size in entries)
    if not complete:
        assets = resolved / overlay.assets_subdir if overlay.assets_subdir else resolved
        if _has_safetensors_assets(assets):
            return assets, _validate_carrier_assets(assets, check_shards=False) + sidecar_bytes
        return assets, sidecar_bytes
    assets = _overlay_assets_root(resolved, overlay)
    if not _overlay_files_complete(resolved, overlay, entries, assets):
        raise CheckpointError(f"{resolved} lacks files declared by its overlay manifest")
    carrier_bytes = _validate_carrier_assets(assets, check_shards=True)
    return assets, carrier_bytes + sidecar_bytes


def overlay_stored_bytes(
    root: str | Path,
    overlay: CheckpointOverlay,
    *,
    manifest: Mapping[str, object] | None = None,
) -> int:
    """Return stored payload bytes of an overlay checkpoint: carrier payload plus manifest-declared files."""
    resolved = Path(root).expanduser()
    parsed = read_overlay_manifest(resolved, overlay) if manifest is None else manifest
    if parsed is None or parsed.get("schema") != overlay.schema:
        raise CheckpointError(f"{resolved} does not declare overlay schema {overlay.schema!r}")
    entries = overlay_manifest_files(parsed)
    assets = resolved / overlay.assets_subdir if overlay.assets_subdir else resolved
    return _validate_carrier_assets(assets, check_shards=False) + sum(size for _, size in entries)
