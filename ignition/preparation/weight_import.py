# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Recipe importer for validated prepared-weight catalogs from signed payload cores.

Prepared-weight catalogs describe prepared tensor views (dtypes, shapes, strides,
layout-owner identifiers, packing parameters, allocation offsets, and unavailable
entries). Reading or validating a catalog never serializes Python objects, never
executes dynamic imports from catalog strings, and never copies payloads until a
recipe explicitly materializes a view.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
import json
from pathlib import Path
from types import MappingProxyType
from typing import Any

from ignition.errors import UsageError
from ignition.parameters import ParameterContext, ParameterGroup, ParameterScope

DTYPE_ELEMENT_BYTES: Mapping[str, int] = MappingProxyType({
    "bool": 1,
    "uint8": 1,
    "int8": 1,
    "int16": 2,
    "uint16": 2,
    "float16": 2,
    "bfloat16": 2,
    "int32": 4,
    "uint32": 4,
    "float32": 4,
    "int64": 8,
    "uint64": 8,
    "float64": 8,
    "complex32": 4,
    "complex64": 8,
    "complex128": 16,
    "float8_e4m3fn": 1,
    "float8_e5m2": 1,
    "float8_e4m3fnuz": 1,
    "float8_e5m2fnuz": 1,
    "float8_e8m0fnu": 1,
})

# Sentinel returned by `PreparedWeightImporter.supply_unavailable` to explicitly ignore
# an unused `unavailable` catalog entry while keeping `None` fail-closed.
IGNORE_UNAVAILABLE = object()


class CatalogValidationError(UsageError):
    """Raised when a core's prepared-weight catalog fails importer validation."""


@dataclass(frozen=True)
class PublisherSpec:
    namespace: str
    official_source: str
    development: bool
    license_name: str = ""
    license_link: str = ""

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> PublisherSpec:
        return cls(
            namespace=str(data.get("namespace", "")),
            official_source=str(data.get("official_source", "")),
            development=bool(data.get("development", False)),
            license_name=str(data.get("license_name", "")),
            license_link=str(data.get("license_link", "")),
        )


@dataclass(frozen=True)
class PackingSpec:
    format: str
    block_size: int = 0
    group_size: int = 0
    scale_atom_rows: int = 0
    tile_order: int = 0
    row_rotation: int = 0
    locality_tile: int = 0

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> PackingSpec:
        return cls(
            format=str(data.get("format", "")),
            block_size=int(data.get("block_size", 0)),
            group_size=int(data.get("group_size", 0)),
            scale_atom_rows=int(data.get("scale_atom_rows", 0)),
            tile_order=int(data.get("tile_order", 0)),
            row_rotation=int(data.get("row_rotation", 0)),
            locality_tile=int(data.get("locality_tile", 0)),
        )


@dataclass(frozen=True)
class WeightPieceSpec:
    source_offset: int
    destination_offset: int
    contiguous_bytes: int
    extents: tuple[int, ...] = ()
    source_strides: tuple[int, ...] = ()
    destination_strides: tuple[int, ...] = ()

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> WeightPieceSpec:
        return cls(
            source_offset=int(data.get("source_offset", 0)),
            destination_offset=int(data.get("destination_offset", 0)),
            contiguous_bytes=int(data.get("contiguous_bytes", 0)),
            extents=tuple(int(v) for v in data.get("extents", ())),
            source_strides=tuple(int(v) for v in data.get("source_strides", ())),
            destination_strides=tuple(int(v) for v in data.get("destination_strides", ())),
        )


@dataclass(frozen=True)
class WeightSourceSpec:
    tensor: str
    ranges: tuple[tuple[int, int], ...] = ()
    concatenation_axis: int = 0
    pieces: tuple[WeightPieceSpec, ...] = ()
    piece_encoding: str = ""

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> WeightSourceSpec:
        return cls(
            tensor=str(data.get("tensor", "")),
            ranges=tuple((int(r[0]), int(r[1])) for r in data.get("ranges", ())),
            concatenation_axis=int(data.get("concatenation_axis", 0)),
            pieces=tuple(WeightPieceSpec.from_dict(p) for p in data.get("pieces", ())),
            piece_encoding=str(data.get("piece_encoding", "")),
        )


@dataclass(frozen=True)
class WeightPaddingSpec:
    offset: int
    nbytes: int
    fill_base64: str = ""

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> WeightPaddingSpec:
        return cls(
            offset=int(data.get("offset", 0)),
            nbytes=int(data.get("nbytes", 0)),
            fill_base64=str(data.get("fill_base64", "")),
        )


@dataclass(frozen=True)
class AllocationSpec:
    index: int
    name: str
    nbytes: int
    alignment: int
    memory: str
    runtime_sized: bool = False

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> AllocationSpec:
        return cls(
            index=int(data["index"]),
            name=str(data["name"]),
            nbytes=int(data["nbytes"]),
            alignment=int(data.get("alignment", 0)),
            memory=str(data.get("memory", "unspecified")),
            runtime_sized=bool(data.get("runtime_sized", False)),
        )


@dataclass(frozen=True)
class PreparedWeightViewSpec:
    name: str
    group: str
    dtype: str
    element_bytes: int
    shape: tuple[int, ...]
    stride: tuple[int, ...]
    layout_type: str
    allocation: int
    allocation_name: str
    offset: int
    nbytes: int
    packing: PackingSpec | None = None
    sources: tuple[WeightSourceSpec, ...] = ()
    padding: tuple[WeightPaddingSpec, ...] = ()
    statistics_domain: str = ""

    @property
    def storage_key(self) -> tuple[int, int, int]:
        """Identity key of the prepared storage region backing this view."""
        return (self.allocation, self.offset, self.nbytes)

    @property
    def covered_bytes(self) -> int:
        if not self.shape:
            return self.element_bytes
        highest = sum((dim - 1) * st for dim, st in zip(self.shape, self.stride, strict=True))
        return (highest + 1) * self.element_bytes

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> PreparedWeightViewSpec:
        packing_raw = data.get("packing")
        return cls(
            name=str(data["name"]),
            group=str(data.get("group", "")),
            dtype=str(data["dtype"]),
            element_bytes=int(data["element_bytes"]),
            shape=tuple(int(v) for v in data.get("shape", ())),
            stride=tuple(int(v) for v in data.get("stride", ())),
            layout_type=str(data.get("layout_type", "")),
            allocation=int(data["allocation"]),
            allocation_name=str(data.get("allocation_name", "")),
            offset=int(data["offset"]),
            nbytes=int(data["nbytes"]),
            packing=None if packing_raw is None else PackingSpec.from_dict(packing_raw),
            sources=tuple(WeightSourceSpec.from_dict(s) for s in data.get("sources", ())),
            padding=tuple(WeightPaddingSpec.from_dict(p) for p in data.get("padding", ())),
            statistics_domain=str(data.get("statistics_domain", "")),
        )


@dataclass(frozen=True)
class RankWeightCatalog:
    rank: int
    version: int
    views: tuple[PreparedWeightViewSpec, ...]
    unavailable: tuple[str, ...]
    allocations: tuple[AllocationSpec, ...]

    def view(self, name: str) -> PreparedWeightViewSpec:
        for item in self.views:
            if item.name == name:
                return item
        raise KeyError(f"rank {self.rank} has no prepared weight view {name!r}")

    def view_map(self) -> Mapping[str, PreparedWeightViewSpec]:
        return MappingProxyType({item.name: item for item in self.views})

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> RankWeightCatalog:
        pw = data["prepared_weights"]
        return cls(
            rank=int(data["rank"]),
            version=int(pw["version"]),
            views=tuple(PreparedWeightViewSpec.from_dict(v) for v in pw.get("views", ())),
            unavailable=tuple(str(name) for name in pw.get("unavailable", ())),
            allocations=tuple(AllocationSpec.from_dict(a) for a in data.get("allocations", ())),
        )


@dataclass(frozen=True)
class AssetSpec:
    name: str
    nbytes: int

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> AssetSpec:
        return cls(name=str(data["name"]), nbytes=int(data.get("nbytes", 0)))


@dataclass(frozen=True)
class EngramShardSpec:
    rank: int
    first_row: int
    rows: int
    weights_nbytes: int | None
    scales_nbytes: int | None

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> EngramShardSpec:
        return cls(
            rank=int(data["rank"]),
            first_row=int(data["first_row"]),
            rows=int(data["rows"]),
            weights_nbytes=None if data.get("weights_nbytes") is None else int(data["weights_nbytes"]),
            scales_nbytes=None if data.get("scales_nbytes") is None else int(data["scales_nbytes"]),
        )


@dataclass(frozen=True)
class EngramTableSpec:
    layer: int
    rows: int
    embedding_width: int
    scale_block: int
    encoding: int
    global_scale: float
    hash: Mapping[str, Any] | None
    weights_nbytes: int | None
    scales_nbytes: int | None
    shards: tuple[EngramShardSpec, ...]

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> EngramTableSpec:
        raw_hash = data.get("hash")
        return cls(
            layer=int(data["layer"]),
            rows=int(data["rows"]),
            embedding_width=int(data["embedding_width"]),
            scale_block=int(data.get("scale_block", 0)),
            encoding=int(data.get("encoding", 0)),
            global_scale=float(data.get("global_scale", 0.0)),
            hash=None if raw_hash is None else MappingProxyType(dict(raw_hash)),
            weights_nbytes=None if data.get("weights_nbytes") is None else int(data["weights_nbytes"]),
            scales_nbytes=None if data.get("scales_nbytes") is None else int(data["scales_nbytes"]),
            shards=tuple(EngramShardSpec.from_dict(s) for s in data.get("shards", ())),
        )


@dataclass(frozen=True)
class EngramCatalog:
    token_map: tuple[int, ...]
    pad_token_id: int
    compressed_vocabulary: int
    tables: tuple[EngramTableSpec, ...]

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> EngramCatalog:
        return cls(
            token_map=tuple(int(v) for v in data.get("token_map", ())),
            pad_token_id=int(data.get("pad_token_id", 0)),
            compressed_vocabulary=int(data.get("compressed_vocabulary", 0)),
            tables=tuple(EngramTableSpec.from_dict(t) for t in data.get("tables", ())),
        )


def _freeze_proto_value(value: Any) -> Any:
    if isinstance(value, Mapping):
        return MappingProxyType({str(k): _freeze_proto_value(v) for k, v in value.items()})
    if isinstance(value, (list, tuple)):
        return tuple(_freeze_proto_value(v) for v in value)
    return value


def _thaw_proto_value(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(k): _thaw_proto_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_thaw_proto_value(v) for v in value]
    return value


@dataclass(frozen=True)
class PreparationParameterSpec:
    key: str
    scope: str
    value: Any
    kind: str = ""
    proto_value: Mapping[str, Any] | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "value", _freeze_proto_value(self.value))
        if self.proto_value is not None:
            object.__setattr__(self, "proto_value", _freeze_proto_value(self.proto_value))

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> PreparationParameterSpec:
        raw_proto = data.get("proto_value")
        return cls(
            key=str(data["key"]),
            scope=str(data["scope"]),
            value=data["value"],
            kind=str(data.get("kind", "")),
            proto_value=raw_proto,
        )


@dataclass(frozen=True)
class PreparationMetadata:
    version: int
    recipe: str
    source_identity: str
    checkpoint_repository: str
    checkpoint_revision: str
    local_checkpoint: bool
    reproduction_args: tuple[str, ...]
    parameters: tuple[PreparationParameterSpec, ...]

    def parameters_by_scope(self, scope: str) -> dict[str, Any]:
        return {item.key: item.value for item in self.parameters if item.scope == scope}

    def parameter_specs_by_scope(self, scope: str) -> dict[str, PreparationParameterSpec]:
        return {item.key: item for item in self.parameters if item.scope == scope}

    def parameter(self, key: str, default: Any = None) -> Any:
        for item in self.parameters:
            if item.key == key:
                return item.value
        return default

    def to_proto_dict(self) -> dict[str, Any]:
        """Serialize to canonical `PreparationManifest` JSON preserving protobuf scalar kinds."""
        from ignition.preparation.rebuild_manifest import _preparation_value

        params = []
        for item in sorted(self.parameters, key=lambda entry: entry.key):
            scope_proto = _PROTO_SCOPE_BY_NAME.get(item.scope, item.scope)
            if item.proto_value is not None:
                value_proto = _thaw_proto_value(item.proto_value)
            elif item.kind == "bool":
                value_proto = {"bool_value": bool(item.value)}
            elif item.kind == "int":
                value_proto = {"int_value": int(item.value)}
            elif item.kind == "uint":
                value_proto = {"uint_value": int(item.value)}
            elif item.kind == "float":
                value_proto = {"float_value": float(item.value)}
            elif item.kind == "string":
                value_proto = {"string_value": str(item.value)}
            else:
                value_proto = _preparation_value(item.value)
            params.append({"key": item.key, "scope": scope_proto, "value": value_proto})
        return {
            "version": self.version or 1,
            "recipe": self.recipe,
            "source_identity": self.source_identity or "rebuild",
            "checkpoint_repository": self.checkpoint_repository,
            "checkpoint_revision": self.checkpoint_revision,
            "local_checkpoint": self.local_checkpoint,
            "reproduction_args": list(self.reproduction_args),
            "parameters": params,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> PreparationMetadata:
        return cls(
            version=int(data.get("version", 0)),
            recipe=str(data.get("recipe", "")),
            source_identity=str(data.get("source_identity", "")),
            checkpoint_repository=str(data.get("checkpoint_repository", "")),
            checkpoint_revision=str(data.get("checkpoint_revision", "")),
            local_checkpoint=bool(data.get("local_checkpoint", False)),
            reproduction_args=tuple(str(arg) for arg in data.get("reproduction_args", ())),
            parameters=tuple(
                PreparationParameterSpec.from_dict(p) for p in data.get("parameters", ())
            ),
        )


@dataclass(frozen=True)
class PreparedCoreCatalog:
    model_identity: str
    deployment_index: int
    deployment_id: str
    tensor_parallel: int
    architecture: tuple[int, ...]
    served_names: tuple[str, ...]
    publisher: PublisherSpec | None
    preparation: PreparationMetadata
    assets: tuple[AssetSpec, ...]
    engram: EngramCatalog | None
    ranks: tuple[RankWeightCatalog, ...]

    def rank(self, index: int) -> RankWeightCatalog:
        for item in self.ranks:
            if item.rank == index:
                return item
        raise KeyError(f"prepared core catalog has no rank {index}")

    def summary(self) -> dict[str, Any]:
        return {
            "model_identity": self.model_identity,
            "deployment_index": self.deployment_index,
            "deployment_id": self.deployment_id,
            "tensor_parallel": self.tensor_parallel,
            "architecture": list(self.architecture),
            "served_names": list(self.served_names),
            "recipe": self.preparation.recipe,
            "checkpoint_repository": self.preparation.checkpoint_repository,
            "checkpoint_revision": self.preparation.checkpoint_revision,
            "local_checkpoint": self.preparation.local_checkpoint,
            "development_signed": None if self.publisher is None else self.publisher.development,
            "assets": [asset.name for asset in self.assets],
            "engram_tables": 0 if self.engram is None else len(self.engram.tables),
            "ranks": [
                {
                    "rank": r.rank,
                    "version": r.version,
                    "views": len(r.views),
                    "unavailable": len(r.unavailable),
                }
                for r in self.ranks
            ],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> PreparedCoreCatalog:
        engram_raw = data.get("engram")
        publisher_raw = data.get("publisher")
        return cls(
            model_identity=str(data["model_identity"]),
            deployment_index=int(data["deployment_index"]),
            deployment_id=str(data.get("deployment_id", "")),
            tensor_parallel=int(data["tensor_parallel"]),
            architecture=tuple(int(v) for v in data.get("architecture", ())),
            served_names=tuple(str(v) for v in data.get("served_names", ())),
            publisher=None if publisher_raw is None else PublisherSpec.from_dict(publisher_raw),
            preparation=PreparationMetadata.from_dict(data["preparation"]),
            assets=tuple(AssetSpec.from_dict(a) for a in data.get("assets", ())),
            engram=None if engram_raw is None else EngramCatalog.from_dict(engram_raw),
            ranks=tuple(RankWeightCatalog.from_dict(r) for r in data.get("ranks", ())),
        )


@dataclass(frozen=True)
class WeightExpectation:
    """Declarative recipe expectation for one named view in a `PreparedWeightCatalog`."""

    name: str
    group: str | None = None
    dtype: str | None = None
    shape: tuple[int, ...] | None = None
    stride: tuple[int, ...] | None = None
    layout_type: str | None = None
    packing_format: str | None = None
    statistics_domain: str | None = None
    required: bool = True
    alias_of: str | None = None


@dataclass(frozen=True)
class ValidatedImport:
    """Result of validating a `PreparedCoreCatalog` against a recipe importer contract."""

    catalog: PreparedCoreCatalog
    matched_views: Mapping[int, tuple[str, ...]]
    supplied_unavailable: Mapping[int, Mapping[str, Any]] = field(
        default_factory=lambda: MappingProxyType({})
    )


_PROTO_SCOPE_BY_NAME: Mapping[str, str] = MappingProxyType(
    {
        "deployment": "PREPARATION_PARAMETER_SCOPE_DEPLOYMENT",
        "combine": "PREPARATION_PARAMETER_SCOPE_COMBINE",
        "target_weight": "PREPARATION_PARAMETER_SCOPE_TARGET_WEIGHT",
        "draft_weight": "PREPARATION_PARAMETER_SCOPE_DRAFT_WEIGHT",
    }
)


def validate_catalog_structure(catalog: PreparedCoreCatalog) -> None:
    """Validate structural invariants of a `PreparedCoreCatalog` without touching payloads."""
    if catalog.tensor_parallel <= 0:
        raise CatalogValidationError(
            f"prepared core catalog has invalid tensor_parallel={catalog.tensor_parallel}"
        )
    if not catalog.preparation.recipe:
        raise CatalogValidationError("prepared core catalog lacks a recipe name in preparation metadata")
    if len(catalog.ranks) != catalog.tensor_parallel:
        raise CatalogValidationError(
            f"prepared core catalog declared tensor_parallel={catalog.tensor_parallel}, "
            f"but carries {len(catalog.ranks)} rank catalogs"
        )
    seen_ranks: set[int] = set()
    for rank_cat in catalog.ranks:
        if rank_cat.rank in seen_ranks or not (0 <= rank_cat.rank < catalog.tensor_parallel):
            raise CatalogValidationError(
                f"invalid or duplicate rank index {rank_cat.rank} for tensor_parallel={catalog.tensor_parallel}"
            )
        seen_ranks.add(rank_cat.rank)
        if rank_cat.version != 1:
            raise CatalogValidationError(
                f"rank {rank_cat.rank} has unsupported prepared-weight catalog version {rank_cat.version}"
            )
        alloc_by_index = {alloc.index: alloc for alloc in rank_cat.allocations}
        seen_names: set[str] = set()
        for view in rank_cat.views:
            if not view.name or view.name in seen_names:
                raise CatalogValidationError(
                    f"rank {rank_cat.rank} has empty or duplicate weight view name {view.name!r}"
                )
            seen_names.add(view.name)
            expected_width = DTYPE_ELEMENT_BYTES.get(view.dtype)
            if expected_width is None or view.element_bytes != expected_width:
                raise CatalogValidationError(
                    f"rank {rank_cat.rank} view {view.name!r} has unsupported dtype/width "
                    f"({view.dtype!r}, {view.element_bytes} bytes)"
                )
            if len(view.shape) != len(view.stride):
                raise CatalogValidationError(
                    f"rank {rank_cat.rank} view {view.name!r} shape/stride rank mismatch"
                )
            if any(dim <= 0 for dim in view.shape) or any(st < 0 for st in view.stride):
                raise CatalogValidationError(
                    f"rank {rank_cat.rank} view {view.name!r} has invalid shape or negative stride"
                )
            if view.nbytes <= 0 or view.covered_bytes > view.nbytes:
                raise CatalogValidationError(
                    f"rank {rank_cat.rank} view {view.name!r} byte extent ({view.covered_bytes}) "
                    f"exceeds declared nbytes ({view.nbytes})"
                )
            alloc = alloc_by_index.get(view.allocation)
            if alloc is None:
                raise CatalogValidationError(
                    f"rank {rank_cat.rank} view {view.name!r} references absent allocation index {view.allocation}"
                )
            if alloc.runtime_sized or alloc.memory == "peer":
                raise CatalogValidationError(
                    f"rank {rank_cat.rank} view {view.name!r} targets non-fixed or peer allocation {alloc.name!r}"
                )
            if view.offset < 0 or view.offset + view.nbytes > alloc.nbytes:
                raise CatalogValidationError(
                    f"rank {rank_cat.rank} view {view.name!r} exceeds allocation {alloc.name!r} "
                    f"({view.offset} + {view.nbytes} > {alloc.nbytes})"
                )
            if view.packing is not None and not view.packing.format:
                raise CatalogValidationError(
                    f"rank {rank_cat.rank} view {view.name!r} declares packing with an empty format"
                )
        for unavailable in rank_cat.unavailable:
            if not unavailable or unavailable in seen_names:
                raise CatalogValidationError(
                    f"rank {rank_cat.rank} has empty or colliding unavailable entry {unavailable!r}"
                )
            seen_names.add(unavailable)


def check_weight_scope_compatibility(
    catalog: PreparedCoreCatalog,
    *,
    recipe,
    parameters=None,
    checkpoint=None,
    world_size: int | None = None,
    source: PreparedCoreSource | None = None,
) -> None:
    """Verify `catalog`'s preparation metadata matches `recipe` and target weight-scope options.

    Delegates directly to Helios's canonical Rust `compatible_for_weight_reuse`
    so Python and Rust share a single source of truth for parameter comparison.
    """
    if source is not None and source.catalog != catalog:
        raise CatalogValidationError(
            "PreparedCoreSource catalog does not match the provided PreparedCoreCatalog"
        )
    if recipe is not None and catalog.preparation.recipe != recipe.name:
        raise CatalogValidationError(
            f"source core was prepared by recipe {catalog.preparation.recipe!r}, "
            f"not {recipe.name!r}"
        )
    if world_size is not None and catalog.tensor_parallel != world_size:
        raise CatalogValidationError(
            f"source core deployment has tensor_parallel={catalog.tensor_parallel}, "
            f"cannot rebuild for tensor_parallel={world_size}"
        )
    if parameters is None and checkpoint is None:
        return
    eff_world = catalog.tensor_parallel if world_size is None else world_size
    expected = expected_preparation_manifest(
        catalog,
        recipe=recipe,
        checkpoint=checkpoint,
        parameters=parameters,
        world_size=eff_world,
    )
    if source is not None:
        mismatch = source.weight_reuse_mismatch(expected)
    else:
        import flare_heliopause

        try:
            mismatch = flare_heliopause.export_weight_reuse_mismatch(
                json.dumps(catalog.preparation.to_proto_dict()),
                json.dumps(expected),
            )
        except (ValueError, TypeError, OSError) as error:
            raise CatalogValidationError(str(error)) from error
    if mismatch is not None:
        raise CatalogValidationError(mismatch)


class PreparedWeightImporter:
    """Recipe-side validator for a signed core's `PreparedWeightCatalog`.

    Recipes instantiate this importer with declarative `WeightExpectation`s,
    an optional allowlist of accepted opaque `layout_type` identifiers, and a
    `supply_unavailable(name, rank, catalog)` callback resolving entries
    recorded in `catalog.unavailable`.
    """

    def __init__(
        self,
        *,
        recipe_name: str | None = None,
        expectations: Sequence[WeightExpectation] = (),
        allowed_layout_types: Iterable[str] | None = None,
        supply_unavailable: Callable[[str, int, PreparedCoreCatalog], Any] | None = None,
        require_all_views_accounted: bool = False,
    ) -> None:
        self.recipe_name = recipe_name
        self.expectations = tuple(expectations)
        self.allowed_layout_types = (
            None if allowed_layout_types is None else frozenset(allowed_layout_types)
        )
        self.supply_unavailable = supply_unavailable
        self.require_all_views_accounted = require_all_views_accounted

    def validate(
        self,
        catalog: PreparedCoreCatalog,
        *,
        recipe=None,
        parameters=None,
        checkpoint=None,
        world_size: int | None = None,
        source: PreparedCoreSource | None = None,
    ) -> ValidatedImport:
        """Validate `catalog` fail-closed and resolve all unavailable inputs."""
        if source is not None and source.catalog != catalog:
            raise CatalogValidationError(
                "PreparedCoreSource catalog does not match the provided PreparedCoreCatalog"
            )
        validate_catalog_structure(catalog)
        if self.recipe_name is not None and catalog.preparation.recipe != self.recipe_name:
            raise CatalogValidationError(
                f"importer expects recipe {self.recipe_name!r}, "
                f"but core was prepared by {catalog.preparation.recipe!r}"
            )
        if recipe is not None or checkpoint is not None or parameters is not None:
            check_weight_scope_compatibility(
                catalog,
                recipe=recipe,
                parameters=parameters,
                checkpoint=checkpoint,
                world_size=world_size,
                source=source,
            )
        elif world_size is not None and catalog.tensor_parallel != world_size:
            raise CatalogValidationError(
                f"source core deployment has tensor_parallel={catalog.tensor_parallel}, "
                f"expected {world_size}"
            )

        matched_views: dict[int, tuple[str, ...]] = {}
        supplied_unavailable: dict[int, Mapping[str, Any]] = {}

        for rank_cat in catalog.ranks:
            by_name = rank_cat.view_map()
            unavailable_set = set(rank_cat.unavailable)
            if self.allowed_layout_types is not None:
                for view in rank_cat.views:
                    if view.layout_type and view.layout_type not in self.allowed_layout_types:
                        raise CatalogValidationError(
                            f"rank {rank_cat.rank} view {view.name!r} has unsupported "
                            f"layout_type {view.layout_type!r}"
                        )

            matched_for_rank: list[str] = []
            for exp in self.expectations:
                if exp.name in unavailable_set:
                    if exp.required:
                        raise CatalogValidationError(
                            f"rank {rank_cat.rank} required weight {exp.name!r} is marked unavailable "
                            f"in the prepared-weight catalog"
                        )
                    continue
                view = by_name.get(exp.name)
                if view is None:
                    if exp.required:
                        raise CatalogValidationError(
                            f"rank {rank_cat.rank} prepared-weight catalog is missing required view {exp.name!r}"
                        )
                    continue
                self._check_view_matches(rank_cat.rank, view, exp, by_name)
                matched_for_rank.append(view.name)

            if self.require_all_views_accounted:
                expected_names = {exp.name for exp in self.expectations}
                unexpected = sorted(set(by_name) - expected_names)
                if unexpected:
                    raise CatalogValidationError(
                        f"rank {rank_cat.rank} prepared-weight catalog contains unexpected views: "
                        f"{', '.join(unexpected[:8])}"
                    )
            matched_views[rank_cat.rank] = tuple(matched_for_rank)

            supplied_for_rank: dict[str, Any] = {}
            unhandled: list[str] = []
            for name in rank_cat.unavailable:
                if self.supply_unavailable is not None:
                    supplied = self.supply_unavailable(name, rank_cat.rank, catalog)
                    if supplied is IGNORE_UNAVAILABLE:
                        continue
                    if supplied is not None:
                        supplied_for_rank[name] = supplied
                        continue
                unhandled.append(name)
            if unhandled:
                raise CatalogValidationError(
                    f"rank {rank_cat.rank} has unavailable prepared-weight inputs with no recipe "
                    f"supplier: {', '.join(unhandled[:8])}"
                )
            supplied_unavailable[rank_cat.rank] = MappingProxyType(supplied_for_rank)

        return ValidatedImport(
            catalog=catalog,
            matched_views=MappingProxyType(matched_views),
            supplied_unavailable=MappingProxyType(supplied_unavailable),
        )

    @staticmethod
    def _check_view_matches(
        rank: int,
        view: PreparedWeightViewSpec,
        exp: WeightExpectation,
        by_name: Mapping[str, PreparedWeightViewSpec],
    ) -> None:
        if exp.group is not None and view.group != exp.group:
            raise CatalogValidationError(
                f"rank {rank} view {view.name!r} group {view.group!r} != expected {exp.group!r}"
            )
        if exp.dtype is not None and view.dtype != exp.dtype:
            raise CatalogValidationError(
                f"rank {rank} view {view.name!r} dtype {view.dtype!r} != expected {exp.dtype!r}"
            )
        if exp.shape is not None and view.shape != exp.shape:
            raise CatalogValidationError(
                f"rank {rank} view {view.name!r} shape {view.shape} != expected {exp.shape}"
            )
        if exp.stride is not None and view.stride != exp.stride:
            raise CatalogValidationError(
                f"rank {rank} view {view.name!r} stride {view.stride} != expected {exp.stride}"
            )
        if exp.layout_type is not None and view.layout_type != exp.layout_type:
            raise CatalogValidationError(
                f"rank {rank} view {view.name!r} layout_type {view.layout_type!r} "
                f"!= expected {exp.layout_type!r}"
            )
        if exp.packing_format is not None:
            actual_fmt = None if view.packing is None else view.packing.format
            if actual_fmt != exp.packing_format:
                raise CatalogValidationError(
                    f"rank {rank} view {view.name!r} packing format {actual_fmt!r} "
                    f"!= expected {exp.packing_format!r}"
                )
        if exp.statistics_domain is not None and view.statistics_domain != exp.statistics_domain:
            raise CatalogValidationError(
                f"rank {rank} view {view.name!r} statistics_domain {view.statistics_domain!r} "
                f"!= expected {exp.statistics_domain!r}"
            )
        if exp.alias_of is not None:
            target = by_name.get(exp.alias_of)
            if target is None:
                raise CatalogValidationError(
                    f"rank {rank} alias target {exp.alias_of!r} for {view.name!r} is absent"
                )
            if view.storage_key != target.storage_key:
                raise CatalogValidationError(
                    f"rank {rank} view {view.name!r} does not share storage with alias {exp.alias_of!r}"
                )


def _torch_dtype(name: str):
    import torch

    dtype = getattr(torch, name, None)
    if not isinstance(dtype, torch.dtype):
        raise CatalogValidationError(f"PyTorch does not provide dtype torch.{name}")
    return dtype


def _tensor_from_view_buffer(raw: bytearray | bytes, view: PreparedWeightViewSpec, *, device: str = "cpu"):
    """Materialize a view preserving exact declared strides on CPU or a target device."""
    import torch

    dtype = _torch_dtype(view.dtype)
    if len(raw) != view.nbytes:
        raise CatalogValidationError(
            f"view {view.name!r} materialized {len(raw)} bytes, expected {view.nbytes}"
        )
    writable = raw if isinstance(raw, bytearray) else bytearray(raw)
    base_u8 = torch.frombuffer(writable, dtype=torch.uint8)
    # Move raw backing bytes BEFORE constructing the strided view so non-dense or
    # zero-stride views keep their exact declared strides on non-CPU devices.
    if device != "cpu":
        base_u8 = base_u8.to(device=device)
    usable = (view.nbytes // view.element_bytes) * view.element_bytes
    typed = base_u8[:usable].view(dtype)
    return torch.as_strided(typed, size=view.shape, stride=view.stride, storage_offset=0)


class PreparedCoreSource:
    """Authenticated handle to one signed payload core's prepared-weight catalog and payloads."""

    def __init__(self, native: Any, catalog: PreparedCoreCatalog, source_path: Path) -> None:
        self._native = native
        self.catalog = catalog
        self.source_path = source_path

    @classmethod
    def open(
        cls,
        source: str | Path,
        *,
        profiles: Sequence[Mapping[str, Any]],
        tensor_parallel: int | None = None,
        architecture: tuple[int, int] | None = None,
        deployment: str | None = None,
    ) -> PreparedCoreSource:
        import flare_heliopause

        path = Path(source).expanduser()
        try:
            native = flare_heliopause.export_open_prepared_weights(
                str(path),
                json.dumps(list(profiles)),
                tensor_parallel,
                architecture,
                deployment,
            )
            raw_meta = json.loads(native.metadata())
        except (ValueError, OSError) as error:
            raise CatalogValidationError(str(error)) from error
        catalog = PreparedCoreCatalog.from_dict(raw_meta)
        validate_catalog_structure(catalog)
        return cls(native, catalog, path)

    def __enter__(self) -> PreparedCoreSource:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self._native = None

    def _require_open(self) -> Any:
        if self._native is None:
            raise CatalogValidationError("PreparedCoreSource is closed")
        return self._native

    def weight_reuse_mismatch(self, expected_manifest: Mapping[str, Any]) -> str | None:
        """Return a mismatch reason via Helios's canonical `compatible_for_weight_reuse`, or `None`."""
        native = self._require_open()
        try:
            return native.weight_reuse_mismatch(json.dumps(expected_manifest))
        except (ValueError, OSError) as error:
            raise CatalogValidationError(str(error)) from error

    def check_weight_reuse_compatibility(self, expected_manifest: Mapping[str, Any]) -> bool:
        """Check compatibility via Helios's canonical `compatible_for_weight_reuse`."""
        return self.weight_reuse_mismatch(expected_manifest) is None

    def validate_for_recipe(
        self,
        recipe,
        *,
        parameters=None,
        checkpoint=None,
        world_size: int | None = None,
        importer: PreparedWeightImporter | None = None,
    ) -> ValidatedImport:
        active = (
            importer
            if importer is not None
            else PreparedWeightImporter(recipe_name=recipe.name)
        )
        return active.validate(
            self.catalog,
            recipe=recipe,
            parameters=parameters,
            checkpoint=checkpoint,
            world_size=world_size,
            source=self,
        )

    def _lookup_rank(self, rank: int) -> RankWeightCatalog:
        try:
            return self.catalog.rank(rank)
        except KeyError as error:
            raise CatalogValidationError(str(error)) from error

    def read_view_buffer(self, rank: int, name: str) -> bytearray:
        """Read exact view bytes directly into a writable bytearray (single allocation)."""
        native = self._require_open()
        try:
            buf = native.read_view_bytes(int(rank), str(name))
        except (ValueError, OSError) as error:
            raise CatalogValidationError(str(error)) from error
        return buf if isinstance(buf, bytearray) else bytearray(buf)

    def read_view_bytes(self, rank: int, name: str) -> bytes:
        return bytes(self.read_view_buffer(rank, name))

    def load_tensor(self, rank: int, name: str, *, device: str = "cpu"):
        rank_cat = self._lookup_rank(rank)
        try:
            view = rank_cat.view(name)
        except KeyError as error:
            raise CatalogValidationError(str(error)) from error
        raw = self.read_view_buffer(rank, name)
        return _tensor_from_view_buffer(raw, view, device=device)

    def load_rank_tensors(
        self,
        rank: int,
        names: Sequence[str] | None = None,
        *,
        device: str = "cpu",
        max_total_bytes: int | None = None,
    ) -> dict[str, Any]:
        """Materialize views for `rank`, sharing underlying storage across exact aliased views."""
        import torch

        rank_cat = self._lookup_rank(rank)
        if names is not None:
            selected = []
            for name in names:
                try:
                    selected.append(rank_cat.view(name))
                except KeyError as error:
                    raise CatalogValidationError(str(error)) from error
        else:
            selected = list(rank_cat.views)

        shared_storage: dict[tuple[int, int, int], Any] = {}
        total_bytes = 0
        result: dict[str, Any] = {}
        for view in selected:
            key = view.storage_key
            base_u8 = shared_storage.get(key)
            if base_u8 is None:
                if max_total_bytes is not None and total_bytes + view.nbytes > max_total_bytes:
                    raise CatalogValidationError(
                        f"materializing rank {rank} view {view.name!r} ({view.nbytes} bytes) "
                        f"exceeds max_total_bytes budget ({max_total_bytes} bytes)"
                    )
                raw = self.read_view_buffer(rank, view.name)
                if len(raw) != view.nbytes:
                    raise CatalogValidationError(
                        f"view {view.name!r} materialized {len(raw)} bytes, expected {view.nbytes}"
                    )
                base_u8 = torch.frombuffer(raw, dtype=torch.uint8)
                if device != "cpu":
                    base_u8 = base_u8.to(device=device)
                del raw
                shared_storage[key] = base_u8
                total_bytes += view.nbytes
            dtype = _torch_dtype(view.dtype)
            usable = (view.nbytes // view.element_bytes) * view.element_bytes
            typed = base_u8[:usable].view(dtype)
            result[view.name] = torch.as_strided(
                typed, size=view.shape, stride=view.stride, storage_offset=0
            )
        return result

    def read_asset(self, name: str) -> bytes:
        native = self._require_open()
        try:
            return native.read_asset_bytes(str(name))
        except (ValueError, OSError) as error:
            raise CatalogValidationError(str(error)) from error

    def extract_assets(self, destination: str | Path) -> tuple[Path, ...]:
        native = self._require_open()
        dest = Path(destination)
        try:
            names = native.extract_assets(str(dest))
        except (ValueError, OSError) as error:
            raise CatalogValidationError(str(error)) from error
        return tuple(dest / name for name in names)

    def read_engram_plane(
        self,
        table_index: int,
        plane: str,
        *,
        shard_index: int | None = None,
    ) -> bytes:
        native = self._require_open()
        try:
            return native.read_engram_plane(int(table_index), str(plane), shard_index)
        except (ValueError, OSError) as error:
            raise CatalogValidationError(str(error)) from error


def expected_preparation_manifest(
    catalog: PreparedCoreCatalog,
    *,
    recipe,
    checkpoint,
    parameters: ParameterGroup | None,
    world_size: int,
) -> dict[str, Any]:
    """Build the expected `PreparationManifest` dict for Rust `compatible_for_weight_reuse`."""
    from dataclasses import replace as dc_replace
    from ignition.preparation.rebuild_manifest import _preparation_value

    provenance = catalog.preparation
    repository = provenance.checkpoint_repository if checkpoint is None else checkpoint.repository
    local = provenance.local_checkpoint if checkpoint is None else Path(repository).is_absolute()
    revision = provenance.checkpoint_revision if checkpoint is None else ("" if local else checkpoint.revision)
    identity = {"checkpoint_repository": repository, "checkpoint_revision": revision, "local_checkpoint": local}
    if parameters is None:
        # No parameter comparison was requested; preserve the signed values and their protobuf kinds.
        return provenance.to_proto_dict() | identity
    if recipe is None:
        raise CatalogValidationError("weight parameter comparison requires a recipe")

    params = parameters
    if getattr(params, "tensor_parallel", None) is None and hasattr(params, "tensor_parallel"):
        params = dc_replace(params, tensor_parallel=world_size)
    context = ParameterContext(
        recipe=recipe,
        checkpoint=checkpoint,
        root=params,
        defaults=recipe.parameters,
        world_size=world_size,
    )
    entries: dict[str, tuple[str, Any]] = {}
    for key, scope, value in params.manifest_parameters(context):
        if scope is ParameterScope.NONE or value is None:
            continue
        scope_name = scope.value if isinstance(scope, ParameterScope) else scope
        if key in entries:
            raise CatalogValidationError(f"duplicate preparation parameter key {key!r}")
        entries[key] = (scope_name, value)
    manifest_params = [
        {"key": key, "scope": scope, "value": _preparation_value(value)}
        for key, (scope, value) in sorted(entries.items())
    ]
    return {
        "version": 1,
        "recipe": recipe.name,
        "source_identity": catalog.preparation.source_identity or "rebuild",
        **identity,
        "reproduction_args": [],
        "parameters": manifest_params,
    }
