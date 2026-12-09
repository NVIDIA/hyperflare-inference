# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU tests for prepared-weight catalog validation, recipe importing, and `ignition rebuild`."""

from __future__ import annotations

from dataclasses import dataclass, replace
import json
from pathlib import Path
import struct

import hashlib
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey
import pytest
import torch

from helios.tests.signing import publish_legacy, publisher
from ignition.cli import main as cli_main
from ignition.cli.config import Configuration
from ignition.planning import Gpu
from ignition.cli.preparation import Host
from ignition.cli.rebuild import parse_architecture
from ignition.declaration import (
    Checkpoint,
    CheckpointOverlay,
    RankCosts,
    RankUsage,
    Recipe,
    SamplingDefaults,
)
from ignition.development import profile as dev_profile, publisher as dev_publisher
from ignition.preparation.protection import Publisher
from ignition.parameters import (
    ParameterScope,
    RecipeParameters,
    SpeculationParameters,
    param,
)
from ignition.preparation import runtime_core_pb2 as proto
from ignition.preparation.core_file import combine, write_sources
from ignition.preparation.core_snapshot import convert, payload_combine
from ignition.preparation.weight_import import (
    IGNORE_UNAVAILABLE,
    CatalogValidationError,
    PreparedCoreSource,
    PreparedWeightImporter,
    WeightExpectation,
    check_weight_scope_compatibility,
)
from tests.preparation.payload_fixture import verify_signatures


@dataclass(frozen=True)
class _RebuildTestSpeculation(SpeculationParameters):
    method: str | None = param(
        "mtp",
        flag="--speculative-method",
        scope=ParameterScope.DRAFT_WEIGHT,
        choices=("mtp", "dflash2"),
        requires_speculation=True,
        help="speculative method for rebuild tests",
    )
    weight_scale: float = param(
        1.0,
        flag="--draft-weight-scale",
        value_type=float,
        scope=ParameterScope.DRAFT_WEIGHT,
        requires_speculation=True,
        help="nested float weight parameter for rebuild tests",
    )

    def manifest_parameters(self, context):
        entries = list(super().manifest_parameters(context))
        entries.append(("speculation.weight_scale", ParameterScope.DRAFT_WEIGHT, float(self.weight_scale)))
        return entries


@dataclass(frozen=True)
class _RebuildTestParameters(RecipeParameters):
    online_mxfp8: bool = param(
        False,
        flag="--online-mxfp8",
        scope=ParameterScope.TARGET_WEIGHT,
        help="enable online MXFP8 for rebuild tests",
    )
    speculation: _RebuildTestSpeculation | None = None
    adjust_calls: int = 0

    def adjust_resolved(self, root, context):
        from dataclasses import replace

        return replace(root, adjust_calls=root.adjust_calls + 1)


def _make_recipe(
    *,
    name: str = "demo-recipe",
    rebuild_fn=None,
    online_mxfp8: bool = False,
    with_speculation: bool = False,
    spec_method: str = "mtp",
    draft_weight_scale: float = 1.0,
) -> Recipe:
    spec = (
        _RebuildTestSpeculation(
            draft_tokens=2,
            max_draft_tokens=4,
            method=spec_method,
            supported_methods=("mtp", "dflash2"),
            weight_scale=draft_weight_scale,
        )
        if with_speculation
        else None
    )
    params = _RebuildTestParameters(online_mxfp8=online_mxfp8, speculation=spec)
    costs = {1: RankCosts(state_row_bytes=1024, page_bytes=4096, graph_bytes=4096)}
    return Recipe(
        name=name,
        served_model_name="demo/model",
        checkpoints=(
            Checkpoint(
                alias="demo",
                repository="demo/model",
                revision="rev123",
                architecture="DemoForCausalLM",
                stored_bytes=1024,
                device_bytes=1024,
            ),
        ),
        context=4096,
        page_tokens=16,
        ranks=costs,
        plain_ranks=costs if with_speculation else {},
        prepare=lambda *a, **kw: None,
        usage=lambda _prepared: [RankUsage(pages=8, free_bytes=1 << 30)],
        sampling_defaults=SamplingDefaults(temperature=0.7, top_p=0.95, top_k=20),
        parameters=params,
        rebuild=rebuild_fn,
    )


def _publish_prepared_core(
    root: Path,
    signer,
    *,
    recipe_name: str = "demo-recipe",
    online_mxfp8: bool | None = False,
    with_draft: bool = False,
    include_catalog: bool = True,
    use_legacy_rebuild_manifest: bool = False,
    world_size: int = 1,
    architecture: tuple[int, int] = (12, 0),
    extra_views: int = 0,
    unavailable: tuple[str, ...] = ("model.rotary.inv_freq",),
    frontend_assets: dict[str, bytes] | None = None,
) -> tuple[Path, list[float], list[float]]:
    """Build a real signed payload core with prepared-weight views, aliases, and assets."""
    w0_vals = [1.25, -2.5, 3.75, 4.0, -5.5, 6.25]  # 2x3 float32 (24 bytes)
    # Padded 2x2 float32 stored with row stride 3 (elements: [10, 20, pad, 30, 40, pad])
    w1_raw = [10.0, 20.0, 999.0, 30.0, 40.0, 999.0]  # 24 bytes
    w0_bytes = struct.pack("<6f", *w0_vals)
    w1_bytes = struct.pack("<6f", *w1_raw)
    # Allocation layout:
    #   [0..24)   w0 (embed_tokens + tied lm_head alias)
    #   [24..32)  zero padding (8 bytes)
    #   [32..56)  w1 (non-contiguous 2x2 with stride (3, 1))
    #   [56..64)  trailing zero padding
    alloc_bytes = w0_bytes + b"\x00" * 8 + w1_bytes + b"\x00" * 8
    assert len(alloc_bytes) == 64

    rank_files: list[Path] = []
    for r in range(world_size):
        rank_dir = root / f"src-rank-{r}"
        rank_dir.mkdir(parents=True, exist_ok=True)
        index = proto.ModelIndex(version=4)
        index.contract.SetInParent()
        index.contract.served_names.append("demo/model")
        index.frontend.SetInParent()
        index.sampling_defaults.SetInParent()
        if use_legacy_rebuild_manifest:
            index.rebuild.version = 1
            index.rebuild.recipe = recipe_name
            index.rebuild.source_identity = "test-source"
            index.rebuild.checkpoint_repository = "demo/model"
            index.rebuild.checkpoint_revision = "rev123"
            index.rebuild.tensor_parallel = world_size
            index.rebuild.max_concurrency = 8
            index.rebuild.prefill_chunk = 512
            index.rebuild.online_mxfp8 = online_mxfp8
            index.rebuild.online_mxfp8_scope = "all" if online_mxfp8 else ""
        else:
            prep = index.preparation
            prep.version = 1
            prep.recipe = recipe_name
            prep.source_identity = "test-source"
            prep.checkpoint_repository = "demo/model"
            prep.checkpoint_revision = "rev123"
            prep.reproduction_args.extend(["ignition", "export", "demo/model@rev123"])
            p_conc = prep.parameters.add()
            p_conc.key = "max_concurrency"
            p_conc.scope = proto.PREPARATION_PARAMETER_SCOPE_DEPLOYMENT
            p_conc.value.uint_value = 8
            if online_mxfp8 is not None:
                p_mxfp8 = prep.parameters.add()
                p_mxfp8.key = "online_mxfp8"
                p_mxfp8.scope = proto.PREPARATION_PARAMETER_SCOPE_TARGET_WEIGHT
                p_mxfp8.value.bool_value = online_mxfp8
            if with_draft:
                p_has = prep.parameters.add()
                p_has.key = "speculation.has_draft"
                p_has.scope = proto.PREPARATION_PARAMETER_SCOPE_DRAFT_WEIGHT
                p_has.value.bool_value = True
                p_method = prep.parameters.add()
                p_method.key = "speculation.method"
                p_method.scope = proto.PREPARATION_PARAMETER_SCOPE_DRAFT_WEIGHT
                p_method.value.string_value = "mtp"
                p_scale = prep.parameters.add()
                p_scale.key = "speculation.weight_scale"
                p_scale.scope = proto.PREPARATION_PARAMETER_SCOPE_DRAFT_WEIGHT
                p_scale.value.float_value = 1.0

        bundle = index.ranks.add()
        bundle.architecture[:] = list(architecture)
        bundle.context.SetInParent()
        bundle.allocations.add(
            name="weights-0",
            nbytes=len(alloc_bytes),
            alignment=256,
            address=0x10000,
            file="weights",
            data_spans=[proto.Span(nbytes=len(alloc_bytes))],
        )
        bundle.modules.add(name="kernel", file="cubin")
        bundle.functions.add(module="kernel", symbol="decode")
        bundle.graphs.add(name="decode", resource="graph", node_count=1, functions=[0])

        if include_catalog:
            rw = bundle.rebuild_weights
            rw.version = 1
            t0 = rw.tensors.add(
                name="model.embed_tokens.weight",
                dtype="float32",
                element_bytes=4,
                shape=[2, 3],
                stride=[3, 1],
                layout_type="demo.EmbeddingWeight",
            )
            t0.storage.allocation = "weights-0"
            t0.storage.offset = 0
            # Exact alias pointing at the same allocation offset & bytes.
            t_alias = rw.tensors.add(
                name="lm_head.weight",
                dtype="float32",
                element_bytes=4,
                shape=[2, 3],
                stride=[3, 1],
                layout_type="demo.EmbeddingWeight",
            )
            t_alias.storage.allocation = "weights-0"
            t_alias.storage.offset = 0
            # Strided non-contiguous 2x2 tensor with row stride 3 at offset 32.
            t1 = rw.tensors.add(
                name="model.layers[0].proj.weight",
                dtype="float32",
                element_bytes=4,
                shape=[2, 2],
                stride=[3, 1],
                layout_type="demo.StridedLinear",
            )
            t1.storage.allocation = "weights-0"
            t1.storage.offset = 32
            for idx in range(extra_views):
                extra = rw.tensors.add(
                    name=f"model.extra[{idx:03d}].weight",
                    dtype="float32",
                    element_bytes=4,
                    shape=[2, 3],
                    stride=[3, 1],
                    layout_type="demo.EmbeddingWeight",
                )
                extra.storage.allocation = "weights-0"
                extra.storage.offset = 0
            rw.unavailable.extend(unavailable)

        payload = []
        slot = 0
        for name, content in (
            ("weights", alloc_bytes),
            ("cubin", b"cubin-bytes"),
            ("graph", b"graph-bytes"),
        ):
            path = rank_dir / name
            path.write_bytes(content)
            bundle.resources[name].CopyFrom(proto.Span(offset=slot * 4096, nbytes=len(content)))
            payload.append((slot * 4096, path, 0, len(content)))
            slot += 1
        if frontend_assets and r == 0:
            asset_dir = rank_dir / "assets"
            asset_dir.mkdir(parents=True, exist_ok=True)
            for rel_name, content in frontend_assets.items():
                file_path = asset_dir / rel_name
                file_path.parent.mkdir(parents=True, exist_ok=True)
                file_path.write_bytes(content)
                index.assets.add(
                    name=rel_name,
                    payload=proto.Span(offset=slot * 4096, nbytes=len(content)),
                    sha256=hashlib.sha256(content).hexdigest(),
                )
                payload.append((slot * 4096, file_path, 0, len(content)))
                slot += 1
        rank_json = rank_dir / "rank.json"
        write_sources(rank_json, index, payload, hardware="gb202")
        rank_files.append(rank_json)

    destination = root / "core"
    combine(destination, rank_files, [], publisher=signer)
    return destination, w0_vals, [10.0, 20.0, 30.0, 40.0]


def _public_profile(signer) -> list[dict]:
    return [
        {
            "name": signer.namespace,
            "namespace": signer.namespace,
            "public_key": list(signer.public_key),
            "development": bool(signer.development),
        }
    ]


@pytest.mark.parametrize("form", ["directory", "packed"])
@pytest.mark.parametrize("extra_views", [0, 80])
def test_prepared_core_source_materializes_strided_and_aliased_views_across_forms(
    tmp_path, form, extra_views
):
    """Works across directory/packed forms and inline/zstd-compressed catalogs."""
    signer = publisher()
    core_dir, expected_w0, expected_w1 = _publish_prepared_core(
        tmp_path / "pub",
        signer,
        extra_views=extra_views,
        frontend_assets={"config.json": b'{"model_type":"demo"}'},
    )
    target = core_dir
    if form == "packed":
        target = tmp_path / "packed.safetensors"
        convert(core_dir, target, form="packed")

    with PreparedCoreSource.open(target, profiles=_public_profile(signer)) as source:
        cat = source.catalog
        assert cat.tensor_parallel == 1
        assert cat.architecture == (12, 0)
        assert cat.preparation.recipe == "demo-recipe"
        assert cat.preparation.checkpoint_repository == "demo/model"
        assert cat.preparation.checkpoint_revision == "rev123"
        assert len(cat.rank(0).views) == 3 + extra_views
        assert cat.rank(0).unavailable == ("model.rotary.inv_freq",)

        # Load individual views and confirm exact strided values.
        t0 = source.load_tensor(0, "model.embed_tokens.weight")
        assert t0.dtype == torch.float32
        assert tuple(t0.shape) == (2, 3)
        assert t0.flatten().tolist() == pytest.approx(expected_w0)

        t1 = source.load_tensor(0, "model.layers[0].proj.weight")
        assert t1.dtype == torch.float32
        assert tuple(t1.shape) == (2, 2)
        assert tuple(t1.stride()) == (3, 1)
        assert t1.reshape(-1).tolist() == pytest.approx(expected_w1)

        # load_rank_tensors shares one underlying storage for exact aliased views.
        loaded = source.load_rank_tensors(
            0, names=("model.embed_tokens.weight", "lm_head.weight", "model.layers[0].proj.weight")
        )
        assert (
            loaded["model.embed_tokens.weight"].untyped_storage().data_ptr()
            == loaded["lm_head.weight"].untyped_storage().data_ptr()
        )
        assert (
            loaded["model.embed_tokens.weight"].untyped_storage().data_ptr()
            != loaded["model.layers[0].proj.weight"].untyped_storage().data_ptr()
        )

        # Authenticated frontend asset reading and extraction.
        assert source.read_asset("config.json") == b'{"model_type":"demo"}'
        extracted_dir = tmp_path / "extracted"
        extracted = source.extract_assets(extracted_dir)
        assert extracted == (extracted_dir / "config.json",)
        assert (extracted_dir / "config.json").read_bytes() == b'{"model_type":"demo"}'

        # Symlink destination is refused fail-closed.
        link = tmp_path / "symlink-dest"
        link.symlink_to(extracted_dir)
        with pytest.raises(CatalogValidationError, match="symlink"):
            source.extract_assets(link)


def test_prepared_core_source_projects_legacy_rebuild_manifest(tmp_path):
    signer = publisher()
    core_dir, _, _ = _publish_prepared_core(
        tmp_path / "legacy-manifest",
        signer,
        online_mxfp8=True,
        use_legacy_rebuild_manifest=True,
    )
    with PreparedCoreSource.open(core_dir, profiles=_public_profile(signer)) as source:
        assert source.catalog.preparation.recipe == "demo-recipe"
        target_params = source.catalog.preparation.parameters_by_scope("target_weight")
        assert target_params.get("online_mxfp8") is True


def test_prepared_core_source_fails_closed_on_tampering_wrong_key_legacy_and_missing_catalog(
    tmp_path,
):
    signer = publisher()
    wrong_signer = Publisher(Ed25519PrivateKey.from_private_bytes(bytes([99]) * 32), "other-publisher", "https://huggingface.co/other-publisher/fixture")
    core_dir, _, _ = _publish_prepared_core(tmp_path / "valid", signer)

    # Wrong publisher key fails authentication.
    with pytest.raises(CatalogValidationError):
        PreparedCoreSource.open(core_dir, profiles=_public_profile(wrong_signer))

    # Tampered payload file fails SHA-256 verification.
    companions = [p for p in core_dir.rglob("*.safetensors") if p.name != "model.safetensors"]
    target_file = companions[0] if companions else core_dir / "model.safetensors"
    tampered = bytearray(target_file.read_bytes())
    tampered[-1] ^= 0xFF
    target_file.write_bytes(bytes(tampered))
    with pytest.raises(CatalogValidationError):
        PreparedCoreSource.open(core_dir, profiles=_public_profile(signer))

    # Legacy non-payload core fails loudly.
    legacy = tmp_path / "legacy.safetensors"
    publish_legacy(legacy, proto.ModelIndex(version=4, ranks=[proto.BundleIndex()]), [], publisher=signer)
    with pytest.raises(CatalogValidationError, match="legacy core format"):
        PreparedCoreSource.open(legacy, profiles=_public_profile(signer))

    # Core without PreparedWeightCatalog fails loudly.
    no_cat, _, _ = _publish_prepared_core(tmp_path / "nocat", signer, include_catalog=False)
    with pytest.raises(CatalogValidationError, match="prepared-weight catalog"):
        PreparedCoreSource.open(no_cat, profiles=_public_profile(signer))


def test_multi_deployment_core_requires_selector_and_opens_selected_deployment(tmp_path):
    signer = publisher()
    tp1, _, _ = _publish_prepared_core(tmp_path / "tp1", signer, world_size=1)
    tp2, _, _ = _publish_prepared_core(tmp_path / "tp2", signer, world_size=2)
    combined = tmp_path / "combined"
    profiles = _public_profile(signer)
    payload_combine(
        [tp1, tp2],
        combined,
        publisher=signer,
        profiles=profiles,
        accepted=signer.namespace,
        target_accepted=signer.namespace,
    )
    with pytest.raises(CatalogValidationError, match="multiple deployments"):
        PreparedCoreSource.open(combined, profiles=profiles)

    with PreparedCoreSource.open(combined, profiles=profiles, tensor_parallel=2) as source:
        assert source.catalog.tensor_parallel == 2
        assert [r.rank for r in source.catalog.ranks] == [0, 1]


def test_importer_validates_expectations_aliases_layout_allowlist_and_unavailable_inputs(tmp_path):
    signer = publisher()
    core_dir, _, _ = _publish_prepared_core(tmp_path / "pub", signer, with_draft=True)
    recipe = _make_recipe(with_speculation=True)

    with PreparedCoreSource.open(core_dir, profiles=_public_profile(signer)) as source:
        cat = source.catalog
        expectations = (
            WeightExpectation(
                name="model.embed_tokens.weight",
                dtype="float32",
                shape=(2, 3),
                stride=(3, 1),
                layout_type="demo.EmbeddingWeight",
            ),
            WeightExpectation(
                name="lm_head.weight",
                dtype="float32",
                shape=(2, 3),
                alias_of="model.embed_tokens.weight",
            ),
            WeightExpectation(
                name="model.layers[0].proj.weight",
                dtype="float32",
                shape=(2, 2),
                stride=(3, 1),
                layout_type="demo.StridedLinear",
            ),
        )

        # Unhandled unavailable entry fails closed.
        importer_unhandled = PreparedWeightImporter(
            recipe_name="demo-recipe",
            expectations=expectations,
        )
        with pytest.raises(CatalogValidationError, match="unavailable"):
            importer_unhandled.validate(cat, recipe=recipe)

        # Supplying unavailable input succeeds and records supplied value.
        importer_ok = PreparedWeightImporter(
            recipe_name="demo-recipe",
            expectations=expectations,
            allowed_layout_types=("demo.EmbeddingWeight", "demo.StridedLinear"),
            supply_unavailable=lambda name, rank, _c: torch.ones(4) if name == "model.rotary.inv_freq" else None,
            require_all_views_accounted=True,
        )
        validated = importer_ok.validate(cat, recipe=recipe, parameters=recipe.parameters)
        assert validated.matched_views[0] == (
            "model.embed_tokens.weight",
            "lm_head.weight",
            "model.layers[0].proj.weight",
        )
        assert "model.rotary.inv_freq" in validated.supplied_unavailable[0]

        # Disallowed layout_type fails closed (never dynamically imported).
        importer_bad_layout = PreparedWeightImporter(
            recipe_name="demo-recipe",
            expectations=expectations,
            allowed_layout_types=("demo.EmbeddingWeight",),
            supply_unavailable=lambda _name, _rank, _cat: IGNORE_UNAVAILABLE,
        )
        with pytest.raises(CatalogValidationError, match="layout_type"):
            importer_bad_layout.validate(cat, recipe=recipe)

        # Broken alias expectation fails closed.
        bad_alias = PreparedWeightImporter(
            recipe_name="demo-recipe",
            expectations=(
                WeightExpectation(
                    name="model.layers[0].proj.weight",
                    alias_of="model.embed_tokens.weight",
                ),
            ),
            supply_unavailable=lambda _name, _rank, _cat: IGNORE_UNAVAILABLE,
        )
        with pytest.raises(CatalogValidationError, match="share storage"):
            bad_alias.validate(cat, recipe=recipe)

        # Required view that is marked unavailable fails closed.
        req_unavail = PreparedWeightImporter(
            recipe_name="demo-recipe",
            expectations=(WeightExpectation(name="model.rotary.inv_freq", required=True),),
            supply_unavailable=lambda _name, _rank, _cat: IGNORE_UNAVAILABLE,
        )
        with pytest.raises(CatalogValidationError, match="marked unavailable"):
            req_unavail.validate(cat, recipe=recipe)

        # Deployment-scoped override (max_concurrency, no_mtp) is compatible.
        target_only_params = _RebuildTestParameters(
            max_concurrency=32,
            speculation=None,
        )
        check_weight_scope_compatibility(cat, recipe=recipe, parameters=target_only_params)

        # TARGET_WEIGHT mismatch (online_mxfp8=True vs False in core) fails closed.
        wrong_target_params = _RebuildTestParameters(
            online_mxfp8=True,
            speculation=recipe.parameters.speculation,
        )
        with pytest.raises(CatalogValidationError, match="target weight"):
            check_weight_scope_compatibility(cat, recipe=recipe, parameters=wrong_target_params)


def test_parse_architecture_validation():
    assert parse_architecture(None) is None
    assert parse_architecture("12.0") == (12, 0)
    assert parse_architecture("sm12.1") == (12, 1)
    assert parse_architecture("10,3") == (10, 3)
    with pytest.raises(Exception, match="invalid --architecture"):
        parse_architecture("sm120")


def test_rebuild_cli_validate_only_and_error_guards(tmp_path, capsys):
    cfg_path = tmp_path / "cfg/config.toml"
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    cfg_path.write_text("")
    cfg = Configuration.load(cfg_path)
    signer = dev_publisher(cfg)
    dev_profile(cfg, signer)
    core_dir, _, _ = _publish_prepared_core(tmp_path / "src", signer)

    # --help exits 0 offline without touching files.
    with pytest.raises(SystemExit) as exc:
        cli_main(["rebuild", "--help"])
    assert exc.value.code == 0
    assert "prepared-weight catalog" in capsys.readouterr().out

    # --validate-only --json works with no registered recipes.
    rc = cli_main(
        [
            "rebuild",
            str(core_dir),
            "--config",
            str(cfg.path),
            "--validate-only",
            "--json",
        ]
    )
    assert rc == 0
    report = json.loads(capsys.readouterr().out)
    assert report["catalog_structurally_valid"] is True
    assert report["signatures_and_payloads_verified"] is True
    assert report["unresolved_unavailable"] == {"0": ["model.rotary.inv_freq"]}
    assert report["unresolved_unavailable_count"] == 1
    assert report["recipe"] == "demo-recipe"
    assert report["recipe_registered"] is False
    assert report["ranks"] == [{"rank": 0, "version": 1, "views": 3, "unavailable": 1}]

    rc = cli_main(["rebuild", str(core_dir), "--config", str(cfg.path), "--checkpoint", str(tmp_path),
                   "--validate-only", "--json"])
    assert rc == 2
    output = capsys.readouterr()
    assert not output.out
    assert "--checkpoint requires the source recipe 'demo-recipe'" in output.err

    # --validate-only with matching recipe validates weight scopes and rejects TARGET_WEIGHT drift.
    recipe = _make_recipe()
    rc = cli_main(
        [
            "rebuild",
            str(core_dir),
            "--config",
            str(cfg.path),
            "--validate-only",
            "--max-concurrency",
            "16",
            "--json",
        ],
        recipes=(recipe,),
    )
    assert rc == 0
    report = json.loads(capsys.readouterr().out)
    assert report["recipe_registered"] is True
    assert report["recipe_supports_rebuild"] is False

    # Conflicting TARGET_WEIGHT option (--online-mxfp8) fails closed with exit 2.
    rc = cli_main(
        [
            "rebuild",
            str(core_dir),
            "--config",
            str(cfg.path),
            "--validate-only",
            "--online-mxfp8",
        ],
        recipes=(recipe,),
    )
    assert rc == 2
    assert "target weight" in capsys.readouterr().err

    # Existing destination is preserved and rejected before doing any work.
    occupied = tmp_path / "occupied"
    occupied.mkdir()
    (occupied / "keep").write_bytes(b"preserve")
    rc = cli_main(
        ["rebuild", str(core_dir), "--config", str(cfg.path), "--output", str(occupied)],
        recipes=(recipe,),
    )
    assert rc == 2
    assert (occupied / "keep").read_bytes() == b"preserve"

    # Full rebuild against a recipe without Recipe.rebuild fails closed cleanly.
    rc = cli_main(
        ["rebuild", str(core_dir), "--config", str(cfg.path), "--output", str(tmp_path / "out")],
        recipes=(recipe,),
    )
    assert rc == 2
    assert "Recipe.rebuild" in capsys.readouterr().err

    # Disagreeing --tensor-parallel and --gpus fails closed with exit 2.
    rc = cli_main(
        [
            "rebuild",
            str(core_dir),
            "--config",
            str(cfg.path),
            "--validate-only",
            "--tensor-parallel",
            "1",
            "--gpus",
            "0,1",
        ],
        recipes=(recipe,),
    )
    assert rc == 2
    assert "disagrees" in capsys.readouterr().err

    # Unrecognized recipe flag fails closed with exit 2.
    rc = cli_main(
        [
            "rebuild",
            str(core_dir),
            "--config",
            str(cfg.path),
            "--validate-only",
            "--nonexistent-flag",
        ],
        recipes=(recipe,),
    )
    assert rc == 2
    assert "unrecognized arguments" in capsys.readouterr().err


def test_rebuild_validate_omitted_weight_parameters(tmp_path, capsys):
    @dataclass(frozen=True)
    class OptionalWeights(RecipeParameters):
        target_mode: str | None = param("packed", scope=ParameterScope.TARGET_WEIGHT)
        draft_bits: int | None = param(8, scope=ParameterScope.DRAFT_WEIGHT)

    @dataclass(frozen=True)
    class RequiredWeights(OptionalWeights):
        target_mode: str = param("packed", scope=ParameterScope.TARGET_WEIGHT)

    (tmp_path / "config.toml").touch()
    cfg = Configuration.load(tmp_path / "config.toml")
    signer = dev_publisher(cfg)
    dev_profile(cfg, signer)
    core, _, _ = _publish_prepared_core(tmp_path / "src", signer, online_mxfp8=None)
    recipe = replace(_make_recipe(), parameters=OptionalWeights())
    args = ["--config", str(cfg.path), "--validate-only", "--json", str(core)]
    assert cli_main(["rebuild", *args], recipes=(recipe,)) == 0
    assert json.loads(capsys.readouterr().out)["recipe_registered"]
    for flag, value, scope in (("--target-mode", "packed", "target"), ("--draft-bits", "8", "draft")):
        assert cli_main(["rebuild", flag, value, *args], recipes=(recipe,)) == 2
        assert f"{scope} weight" in capsys.readouterr().err
    required = replace(recipe, parameters=RequiredWeights())
    assert cli_main(["rebuild", *args], recipes=(required,)) == 2
    assert "target weight" in capsys.readouterr().err


def test_rebuild_validate_csf_checkpoint_compares_authenticated_metadata(tmp_path, capsys):
    checkpoint = tmp_path / "csf"
    metadata = checkpoint / "metadata"
    metadata.mkdir(parents=True)
    tensors = checkpoint / "tensors"
    tensors.mkdir()
    shard = "model.safetensors"
    header = json.dumps({
        "proj.weight": {"dtype": "U8", "shape": [32, 16], "data_offsets": [0, 512]},
        "proj.scale.mxfp4_csf_fixed": {"dtype": "U8", "shape": [64], "data_offsets": [512, 576]},
        "proj.scale.mxfp4_csf_exceptions": {"dtype": "U32", "shape": [0], "data_offsets": [576, 576]},
    }).encode()
    header += b" " * (-len(header) % 8)
    shard_size = (tensors / shard).write_bytes(struct.pack("<Q", len(header)) + header + bytes(576))
    tokenizer = b'{"version":"1.0"}'
    files = {
        "config.json": json.dumps({"architectures": ["DemoForCausalLM"], "quantization_config": {
            "quant_method": "modelopt", "quant_algo": "MIXED_PRECISION",
            "quantized_layers": {"proj": {"quant_algo": "MXFP4", "group_size": 32}},
        }}).encode(),
        "model.safetensors.index.json": json.dumps({"weight_map": {"proj.weight": shard, "proj.scale": shard}}).encode(),
        "tokenizer_config.json": b"{}",
        "tokenizer.json": tokenizer,
    }
    for name, data in files.items():
        (metadata / name).write_bytes(data)
    manifest = {
        "schema": "lil-mxfp4-csf-checkpoint/1", "codec": "row-base-offset1-u24-exceptions/1",
        "compressed_weight_file_bytes": shard_size, "compressed_scale_count": 1,
        "shards": [{"file": shard, "target_file_bytes": shard_size}],
        "metadata_sha256": {name: hashlib.sha256(data).hexdigest() for name, data in files.items()},
    }
    (checkpoint / "manifest.json").write_text(json.dumps(manifest))
    (tmp_path / "config.toml").touch()
    cfg = Configuration.load(tmp_path / "config.toml")
    signer = dev_publisher(cfg)
    dev_profile(cfg, signer)
    core, _, _ = _publish_prepared_core(tmp_path / "src", signer, frontend_assets={"tokenizer": tokenizer})
    args = ["rebuild", "--checkpoint", str(checkpoint), str(core), "--config", str(cfg.path), "--validate-only", "--json"]
    assert cli_main(args, recipes=(_make_recipe(),)) == 0
    assert json.loads(capsys.readouterr().out)["recipe_registered"]
    # Both checkpoints are internally consistent, but only one has the core's tokenizer.
    other = b'{"version":"2.0"}'
    (metadata / "tokenizer.json").write_bytes(other)
    manifest["metadata_sha256"]["tokenizer.json"] = hashlib.sha256(other).hexdigest()
    (checkpoint / "manifest.json").write_text(json.dumps(manifest))
    assert cli_main(args, recipes=(_make_recipe(),)) == 2
    assert "differs from authenticated source core asset" in capsys.readouterr().err


@pytest.mark.parametrize(("gpu_flag", "free_gib", "expected", "error"), [
    ([], [0, 30, 30], (1, 2), None),
    (["--gpus", "2,1"], [30, 30, 30], (2, 1), None),
    ([], [30], None, "this host has 1"),
    (["--gpus", "0"], [30, 30], None, "no deployment matching"),
])
def test_rebuild_plans_signed_tp_before_device_setup(tmp_path, monkeypatch, capsys, gpu_flag, free_gib, expected, error):
    cfg = tmp_path / "config.toml"
    cache = tmp_path / "cache"
    cfg.write_text(f'[paths]\ncore_cache = "{cache}"\n')
    configuration = Configuration.load(cfg)
    signer = dev_publisher(configuration)
    dev_profile(configuration, signer)
    source, _, _ = _publish_prepared_core(tmp_path / "source", signer, world_size=2)
    recipe = _make_recipe(rebuild_fn=pytest.fail)
    recipe = replace(recipe, ranks={1: recipe.ranks[1], 2: recipe.ranks[1]})
    gpus = tuple(Gpu(index=i, name="SM120", uuid=f"GPU-{i}", capability=(12, 0),
                     total_bytes=32 << 30, free_bytes=free << 30) for i, free in enumerate(free_gib))
    monkeypatch.setattr(Host, "discover", classmethod(lambda cls: Host(gpus, restriction=None)))

    class DeviceSetupReached(Exception):
        pass

    def device_setup(configuration, selected, b12x):
        raise DeviceSetupReached(tuple(gpu.index for gpu in selected))

    monkeypatch.setattr("ignition.cli.environment.apply", device_setup)
    output = tmp_path / "out"
    argv = ["rebuild", str(source), "--config", str(cfg), "--output", str(output), *gpu_flag]
    if expected is None:
        assert cli_main(argv, recipes=(recipe,)) != 0
        assert error in capsys.readouterr().err
    else:
        with pytest.raises(DeviceSetupReached) as reached:
            cli_main(argv, recipes=(recipe,))
        assert reached.value.args == (expected,)
    assert not output.exists()
    assert not cache.exists()


@pytest.mark.parametrize("publication", ["standalone", "standalone-with-default", "cache", "asset-conflict"])
def test_rebuild_cli_end_to_end_invokes_recipe_importer_and_exports_signed_core(
    tmp_path, capsys, monkeypatch, publication
):
    """Exercise `ignition rebuild` end-to-end through the real `model_core.export_core` pipeline."""
    from types import SimpleNamespace
    from google.protobuf import json_format

    cfg_path = tmp_path / "cfg/config.toml"
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    cache_dir = tmp_path / "core-cache"
    staging_dir = tmp_path / "export-staging"
    cfg_path.write_text(
        f'[paths]\ncore_cache = "{cache_dir}"\nexport_staging = "{staging_dir}"\n'
    )
    cfg = Configuration.load(cfg_path)
    signer = dev_publisher(cfg)
    dev_profile(cfg, signer)

    assets = {"tokenizer": b'{"model":{}}', "chat_template": b"{{ messages[0].content }}",
              "config.json": b'{"model_type":"demo"}'}
    if publication == "asset-conflict":
        assets["tokenizer.json"] = b'{"other":true}'
    source_core, expected_w0, expected_w1 = _publish_prepared_core(
        tmp_path / "src",
        signer,
        online_mxfp8=False,
        frontend_assets=assets,
    )
    if publication == "standalone-with-default":
        from ignition.preparation.core_snapshot import payload_convert_cache

        prior = Path(payload_convert_cache(source_core, cache_dir, profiles=_public_profile(signer)).entry_path)

    observed: dict[str, object] = {}
    closed: list[str] = []

    class _FakePrepared:
        def __init__(self, tensors, assets):
            self.tensors = tensors
            self.assets = assets

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return None

        def close(self, *, after_export: bool = False):
            assert after_export is False
            closed.append("model")

    def _recipe_rebuild(prepared_core, plan, *, snapshot=None, **_kwargs):
        importer = PreparedWeightImporter(
            recipe_name="demo-recipe",
            allowed_layout_types=frozenset({"demo.EmbeddingWeight", "demo.StridedLinear"}),
            expectations=(
                WeightExpectation(
                    name="model.embed_tokens.weight",
                    dtype="float32",
                    shape=(2, 3),
                    stride=(3, 1),
                    layout_type="demo.EmbeddingWeight",
                ),
                WeightExpectation(
                    name="lm_head.weight",
                    alias_of="model.embed_tokens.weight",
                ),
                WeightExpectation(
                    name="model.layers[0].proj.weight",
                    dtype="float32",
                    shape=(2, 2),
                    stride=(3, 1),
                    layout_type="demo.StridedLinear",
                ),
            ),
            supply_unavailable=lambda name, _rank, _cat: (
                torch.tensor([1.0, 2.0]) if name == "model.rotary.inv_freq" else None
            ),
        )
        validated = prepared_core.validate_for_recipe(
            plan.recipe,
            parameters=plan.parameters,
            checkpoint=plan.checkpoint,
            world_size=plan.world_size,
            importer=importer,
        )
        tensors = prepared_core.load_rank_tensors(
            0,
            names=("model.embed_tokens.weight", "lm_head.weight", "model.layers[0].proj.weight"),
        )
        observed["w0"] = tensors["model.embed_tokens.weight"].flatten().tolist()
        observed["w1"] = tensors["model.layers[0].proj.weight"].flatten().tolist()
        observed["aliased"] = (
            tensors["model.embed_tokens.weight"].untyped_storage().data_ptr()
            == tensors["lm_head.weight"].untyped_storage().data_ptr()
        )
        observed["supplied"] = list(validated.supplied_unavailable[0].keys())
        snapshot_assets = {"tokenizer": (snapshot / "tokenizer.json").read_bytes(),
                           "chat_template": (snapshot / "chat_template.jinja").read_bytes(),
                           "config.json": (snapshot / "config.json").read_bytes()}
        observed["max_concurrency"] = plan.parameters.max_concurrency
        return _FakePrepared(tensors, snapshot_assets)

    recipe = _make_recipe(rebuild_fn=_recipe_rebuild)

    # Stub only the CUDA-dependent boundary (`Host.discover`, `CoreStorage`, `ModuleImages`,
    # and `model_core.export_model`); let real `model_core.export_core` -> `NativeExportStage`
    # -> `retain_sources` -> `prepared.close()` -> `combine` publish and sign the rebuilt core.
    fake_gpu = Gpu(
        index=0,
        name="Fake SM120",
        uuid="GPU-0",
        total_bytes=32 << 30,
        free_bytes=30 << 30,
        capability=(12, 0),
    )
    monkeypatch.setattr(Host, "discover", classmethod(lambda cls: Host(gpus=(fake_gpu,), restriction=None)))
    monkeypatch.setattr("ignition.cli.environment.apply", lambda *a, **kw: None)

    class _DummyStorage:
        def __init__(self, world: int = 1, **_kw):
            self.world = world
            self.peer_storage = SimpleNamespace(owned={}, reset=lambda: None)
            self.host_regions = [SimpleNamespace(close=lambda: closed.append("host"))]

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return None

    class _DummyRecorder:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return None

    import ignition.preparation.core_storage as cs_mod
    import ignition.preparation.model_core as mc_mod
    import ignition.preparation.module_images as mi_mod

    monkeypatch.setattr(cs_mod, "CoreStorage", _DummyStorage)
    monkeypatch.setattr(mi_mod, "ModuleImages", _DummyRecorder)

    def _stub_export_model(model, _images, _storage, path, *, options, progress=None, sources=True):
        assert sources is True
        assert options["preparation_manifest"]["recipe"] == "demo-recipe"
        w0_tensor = model.tensors["model.embed_tokens.weight"].contiguous()
        w1_tensor = model.tensors["model.layers[0].proj.weight"]
        w0_bytes = w0_tensor.numpy().tobytes()
        # Re-pack strided 2x2 tensor with row stride 3 (padding slot = 999.0) into 24 bytes.
        w1_vals = w1_tensor.tolist()
        w1_padded = [w1_vals[0][0], w1_vals[0][1], 999.0, w1_vals[1][0], w1_vals[1][1], 999.0]
        w1_bytes = struct.pack("<6f", *w1_padded)
        alloc_bytes = w0_bytes + b"\x00" * 8 + w1_bytes + b"\x00" * 8
        assert len(alloc_bytes) == 64

        stage_dir = path.parent / f"{path.stem}-payloads"
        stage_dir.mkdir(parents=True, exist_ok=True)

        index = proto.ModelIndex(version=4)
        index.contract.SetInParent()
        index.contract.served_names.append("demo/model")
        index.frontend.SetInParent()
        index.sampling_defaults.SetInParent()
        json_format.ParseDict(options["preparation_manifest"], index.preparation)

        bundle = index.ranks.add()
        bundle.architecture[:] = [12, 0]
        bundle.context.SetInParent()
        bundle.allocations.add(
            name="weights-0",
            nbytes=len(alloc_bytes),
            alignment=256,
            address=0x10000,
            file="weights",
            data_spans=[proto.Span(nbytes=len(alloc_bytes))],
        )
        bundle.modules.add(name="kernel", file="cubin")
        bundle.functions.add(module="kernel", symbol="decode")
        bundle.graphs.add(name="decode", resource="graph", node_count=1, functions=[0])

        rw = bundle.rebuild_weights
        rw.version = 1
        t0 = rw.tensors.add(
            name="model.embed_tokens.weight",
            dtype="float32",
            element_bytes=4,
            shape=[2, 3],
            stride=[3, 1],
            layout_type="demo.EmbeddingWeight",
        )
        t0.storage.allocation = "weights-0"
        t0.storage.offset = 0
        t_alias = rw.tensors.add(
            name="lm_head.weight",
            dtype="float32",
            element_bytes=4,
            shape=[2, 3],
            stride=[3, 1],
            layout_type="demo.EmbeddingWeight",
        )
        t_alias.storage.allocation = "weights-0"
        t_alias.storage.offset = 0
        t1 = rw.tensors.add(
            name="model.layers[0].proj.weight",
            dtype="float32",
            element_bytes=4,
            shape=[2, 2],
            stride=[3, 1],
            layout_type="demo.StridedLinear",
        )
        t1.storage.allocation = "weights-0"
        t1.storage.offset = 32
        rw.unavailable.append("model.rotary.inv_freq")

        payload = []
        slot = 0
        for name, content in (
            ("weights", alloc_bytes),
            ("cubin", b"cubin-bytes"),
            ("graph", b"graph-bytes"),
        ):
            blob = stage_dir / name
            blob.write_bytes(content)
            bundle.resources[name].CopyFrom(proto.Span(offset=slot * 4096, nbytes=len(content)))
            payload.append((slot * 4096, blob, 0, len(content)))
            slot += 1
        for name, content in model.assets.items():
            asset_file = stage_dir / name
            asset_file.write_bytes(content)
            index.assets.add(
                name=name,
                payload=proto.Span(offset=slot * 4096, nbytes=len(content)),
                sha256=hashlib.sha256(content).hexdigest(),
            )
            payload.append((slot * 4096, asset_file, 0, len(content)))
            slot += 1

        write_sources(path, index, payload, hardware="gb202")
        return SimpleNamespace(memory_inventory={"rank": 0})

    monkeypatch.setattr(mc_mod, "export_model", _stub_export_model)
    monkeypatch.setattr(mc_mod, "print_inventory", lambda *a, **kw: None)

    out_dir = tmp_path / "rebuilt-core"
    argv = [
        "rebuild",
        str(source_core),
        "--config",
        str(cfg_path),
        "--max-concurrency",
        "32",
        "--json",
    ]
    if publication != "cache":
        argv.extend(["--output", str(out_dir)])
    rc = cli_main(argv, recipes=(recipe,))
    if publication == "asset-conflict":
        assert rc != 0
        assert "conflicting snapshot assets for 'tokenizer.json'" in capsys.readouterr().err
        assert not observed and not out_dir.exists() and not cache_dir.exists()
        return
    assert rc == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["rebuilt"] is True
    assert summary["recipe"] == "demo-recipe"
    assert observed["w0"] == pytest.approx(expected_w0)
    assert observed["w1"] == pytest.approx(expected_w1)
    assert observed["aliased"] is True
    assert observed["supplied"] == ["model.rotary.inv_freq"]
    assert observed["max_concurrency"] == 32
    assert closed == ["model", "host"]

    rebuilt_path = Path(summary["destination"])
    if publication == "cache":
        assert rebuilt_path.parent.parent == cache_dir / "models"
        assert (cache_dir / "refs" / rebuilt_path.parent.name).read_text().strip() == rebuilt_path.name
    else:
        assert rebuilt_path == out_dir
        if publication == "standalone":
            assert not cache_dir.exists()
        else:
            assert list((cache_dir / "models").glob("*/*")) == [prior]
            assert (cache_dir / "refs" / prior.parent.name).read_text().strip() == prior.name
    verify_signatures(rebuilt_path, Ed25519PublicKey.from_public_bytes(signer.public_key))

    with PreparedCoreSource.open(rebuilt_path, profiles=_public_profile(signer)) as reopened:
        assert reopened.catalog.preparation.recipe == "demo-recipe"
        assert reopened.catalog.preparation.checkpoint_repository == "demo/model"
        assert reopened.catalog.preparation.checkpoint_revision == "rev123"
        assert reopened.catalog.preparation.local_checkpoint is False
        assert reopened.catalog.preparation.parameter("max_concurrency") == 32
        assert {a.name: reopened.read_asset(a.name) for a in reopened.catalog.assets} == assets
        rebuilt_tensors = reopened.load_rank_tensors(0)
        assert rebuilt_tensors["model.embed_tokens.weight"].flatten().tolist() == pytest.approx(expected_w0)
        assert rebuilt_tensors["model.layers[0].proj.weight"].flatten().tolist() == pytest.approx(expected_w1)
        assert rebuilt_tensors["model.embed_tokens.weight"].contiguous().numpy().tobytes() == struct.pack(
            "<6f", *expected_w0
        )
        assert rebuilt_tensors["model.layers[0].proj.weight"].contiguous().numpy().tobytes() == struct.pack(
            "<4f", *expected_w1
        )

def test_weight_reuse_mismatch_preserves_64bit_integer_and_variant_precision():
    import flare_heliopause

    a = 2**53
    b = 2**53 + 1
    assert float(a) == float(b)

    def _manifest(params):
        return json.dumps(
            {
                "version": 1,
                "recipe": "demo",
                "source_identity": "test",
                "checkpoint_repository": "demo/model",
                "checkpoint_revision": "rev123",
                "local_checkpoint": False,
                "reproduction_args": [],
                "parameters": params,
            }
        )

    def _param(key, value_obj, scope="PREPARATION_PARAMETER_SCOPE_TARGET_WEIGHT"):
        return {"key": key, "scope": scope, "value": value_obj}

    m_a = _manifest([_param("k", {"uint_value": a})])
    m_b = _manifest([_param("k", {"uint_value": b})])
    assert flare_heliopause.export_weight_reuse_mismatch(m_a, m_a) is None
    assert "target weight" in (flare_heliopause.export_weight_reuse_mismatch(m_a, m_b) or "")

    list_a = _manifest(
        [_param("k", {"list_value": {"values": [{"int_value": -1}, {"uint_value": a}]}})]
    )
    list_b = _manifest(
        [_param("k", {"list_value": {"values": [{"int_value": -1}, {"uint_value": b}]}})]
    )
    assert flare_heliopause.export_weight_reuse_mismatch(list_a, list_a) is None
    assert "target weight" in (flare_heliopause.export_weight_reuse_mismatch(list_a, list_b) or "")

    bool_true = _manifest([_param("k", {"bool_value": True})])
    uint_one = _manifest([_param("k", {"uint_value": 1})])
    float_one = _manifest([_param("k", {"float_value": 1.0})])
    assert flare_heliopause.export_weight_reuse_mismatch(bool_true, uint_one) is not None
    assert flare_heliopause.export_weight_reuse_mismatch(uint_one, float_one) is not None
    assert flare_heliopause.export_weight_reuse_mismatch(float_one, float_one) is None


def test_tensor_from_view_buffer_transfers_bytes_before_as_strided_for_non_dense_and_broadcast():
    from ignition.preparation.weight_import import PreparedWeightViewSpec, _tensor_from_view_buffer

    # 2x2 float32 with padded row stride (3, 1) -> 20 bytes covered (24 bytes allocated).
    raw = bytearray(struct.pack("<6f", 1.0, 2.0, 999.0, 3.0, 4.0, 999.0))
    view_padded = PreparedWeightViewSpec(
        name="padded",
        group="layer-000",
        dtype="float32",
        element_bytes=4,
        shape=(2, 2),
        stride=(3, 1),
        layout_type="",
        allocation=0,
        allocation_name="w",
        offset=0,
        nbytes=24,
    )
    # Broadcast view with zero stride (0, 1) over a single 2-element row (8 bytes).
    raw_bcast = bytearray(struct.pack("<2f", 7.0, 8.0))
    view_bcast = PreparedWeightViewSpec(
        name="bcast",
        group="layer-000",
        dtype="float32",
        element_bytes=4,
        shape=(3, 2),
        stride=(0, 1),
        layout_type="",
        allocation=0,
        allocation_name="w",
        offset=0,
        nbytes=8,
    )

    # Intercept Tensor.to to verify transfer happens on 1D uint8 backing storage BEFORE as_strided.
    orig_to = torch.Tensor.to
    seen_transfers = []

    def _recording_to(self, *args, **kwargs):
        seen_transfers.append((self.dtype, tuple(self.shape), tuple(self.stride()), kwargs.get("device")))
        return self

    torch.Tensor.to = _recording_to  # type: ignore[assignment]
    try:
        t_pad = _tensor_from_view_buffer(raw, view_padded, device="meta-stub")
        t_bcast = _tensor_from_view_buffer(raw_bcast, view_bcast, device="meta-stub")
    finally:
        torch.Tensor.to = orig_to  # type: ignore[assignment]

    assert seen_transfers == [
        (torch.uint8, (24,), (1,), "meta-stub"),
        (torch.uint8, (8,), (1,), "meta-stub"),
    ]
    assert tuple(t_pad.stride()) == (3, 1)
    assert t_pad.reshape(-1).tolist() == pytest.approx([1.0, 2.0, 3.0, 4.0])
    assert tuple(t_bcast.stride()) == (0, 1)
    assert t_bcast.reshape(-1).tolist() == pytest.approx([7.0, 8.0, 7.0, 8.0, 7.0, 8.0])


def test_rebuild_seeds_signed_weight_params_and_preserves_explicit_flags(tmp_path, capsys):
    cfg_path = tmp_path / "cfg/config.toml"
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    cfg_path.write_text("")
    cfg = Configuration.load(cfg_path)
    signer = dev_publisher(cfg)
    dev_profile(cfg, signer)

    # Core exported with non-default TARGET_WEIGHT online_mxfp8=True.
    mxfp8_core, _, _ = _publish_prepared_core(tmp_path / "mxfp8-src", signer, online_mxfp8=True)
    recipe = _make_recipe(online_mxfp8=False)

    # Plain `ignition rebuild CORE --validate-only` seeds online_mxfp8=True from the signed manifest!
    rc = cli_main(
        [
            "rebuild",
            str(mxfp8_core),
            "--config",
            str(cfg_path),
            "--validate-only",
            "--max-concurrency",
            "16",
            "--no-compile",
            "--json",
        ],
        recipes=(recipe,),
    )
    assert rc == 0
    report = json.loads(capsys.readouterr().out)
    assert report["catalog_structurally_valid"] is True

    # Passing a recipe-specific flag BEFORE CORE alongside a base flag still parses and enforces scopes.
    plain_core, _, _ = _publish_prepared_core(tmp_path / "plain-src", signer, online_mxfp8=False)
    rc = cli_main(
        [
            "rebuild",
            "--online-mxfp8",
            str(plain_core),
            "--config",
            str(cfg_path),
            "--validate-only",
            "--max-concurrency",
            "16",
        ],
        recipes=(recipe,),
    )
    assert rc == 2
    assert "target weight" in capsys.readouterr().err


def test_enforce_publisher_policy_blocks_dev_to_prod_and_preserves_license(tmp_path):
    from ignition.cli.rebuild import _enforce_publisher_policy
    from ignition.preparation.protection import License

    cfg_path = tmp_path / "cfg/config.toml"
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    cfg_path.write_text("")
    cfg = Configuration.load(cfg_path)
    dev_signer = dev_publisher(cfg)
    dev_profile(cfg, dev_signer)
    prod_signer = Publisher(
        Ed25519PrivateKey.from_private_bytes(bytes([77]) * 32),
        "prod-org",
        "https://huggingface.co/prod-org/model",
    )
    prod_with_license = Publisher(
        Ed25519PrivateKey.from_private_bytes(bytes([77]) * 32),
        "prod-org",
        "https://huggingface.co/prod-org/model",
        license=License("apache-2.0", "https://www.apache.org/licenses/LICENSE-2.0"),
    )

    # Dev-signed core cannot be rebuilt directly into a production-signed core.
    dev_core, _, _ = _publish_prepared_core(tmp_path / "dev-src", dev_signer)
    with PreparedCoreSource.open(dev_core, profiles=_public_profile(dev_signer)) as source:
        assert source.catalog.publisher is not None
        assert source.catalog.publisher.development is True
        with pytest.raises(Exception, match="development-signed core"):
            _enforce_publisher_policy(prod_signer, source.catalog)
        # Rebuilding with a development key is allowed.
        kept = _enforce_publisher_policy(dev_signer, source.catalog)
        assert kept.development is True

    # Production core with license preserves license onto output publisher with no model card.
    prod_core, _, _ = _publish_prepared_core(tmp_path / "prod-src", prod_with_license)
    with PreparedCoreSource.open(prod_core, profiles=_public_profile(prod_with_license)) as source:
        preserved = _enforce_publisher_policy(prod_signer, source.catalog)
        assert preserved.license == License("apache-2.0", "https://www.apache.org/licenses/LICENSE-2.0")
        conflicting = Publisher(
            Ed25519PrivateKey.from_private_bytes(bytes([77]) * 32),
            "prod-org",
            "https://huggingface.co/prod-org/model",
            license=License("mit", "https://opensource.org/licenses/MIT"),
        )
        with pytest.raises(Exception, match="conflicts with authenticated source core license"):
            _enforce_publisher_policy(conflicting, source.catalog)


def test_load_rank_tensors_enforces_max_total_bytes_budget(tmp_path):
    signer = publisher()
    core_dir, _, _ = _publish_prepared_core(tmp_path / "budget", signer)
    with PreparedCoreSource.open(core_dir, profiles=_public_profile(signer)) as source:
        # w0 (24 bytes) + alias (0 extra bytes!) fits in 24 bytes; adding w1 (24 more) exceeds 32 bytes.
        loaded = source.load_rank_tensors(
            0, names=("model.embed_tokens.weight", "lm_head.weight"), max_total_bytes=24
        )
        assert len(loaded) == 2
        with pytest.raises(CatalogValidationError, match="max_total_bytes"):
            source.load_rank_tensors(
                0,
                names=("model.embed_tokens.weight", "model.layers[0].proj.weight"),
                max_total_bytes=32,
            )


def test_resolve_rebuild_checkpoint_rejects_same_arch_wrong_repo_wrong_rev_and_tampered_asset(
    tmp_path, monkeypatch
):
    from ignition.cli.rebuild import _resolve_rebuild_checkpoint
    from ignition.registry import ResolvedModel

    signer = publisher()
    core_dir, _, _ = _publish_prepared_core(
        tmp_path / "src",
        signer,
        frontend_assets={"config.json": b'{"model_type":"demo","version":1}'},
    )
    cp_a = Checkpoint(
        alias="demo-a",
        repository="demo/model",
        revision="rev123",
        architecture="DemoForCausalLM",
        stored_bytes=1024,
        device_bytes=1024,
    )
    cp_b = Checkpoint(
        alias="demo-b",
        repository="demo/other-model",
        revision="rev999",
        architecture="DemoForCausalLM",
        stored_bytes=1024,
        device_bytes=1024,
    )
    cp_wrong_rev = Checkpoint(
        alias="demo-old",
        repository="demo/model",
        revision="rev000",
        architecture="DemoForCausalLM",
        stored_bytes=1024,
        device_bytes=1024,
    )
    costs = {1: RankCosts(state_row_bytes=1024, page_bytes=4096, graph_bytes=4096)}
    two_cp_recipe = Recipe(
        name="demo-recipe",
        served_model_name="demo/model",
        checkpoints=(cp_a, cp_b),
        context=4096,
        page_tokens=16,
        ranks=costs,
        prepare=lambda *a, **kw: None,
        usage=lambda _p: [RankUsage(pages=8, free_bytes=1 << 30)],
        sampling_defaults=SamplingDefaults(temperature=0.7, top_p=0.95, top_k=20),
        parameters=_RebuildTestParameters(),
    )

    ckpt_dir = tmp_path / "ckpt"
    ckpt_dir.mkdir()
    (ckpt_dir / "config.json").write_bytes(b'{"model_type":"demo","version":1}')

    import ignition.registry as reg_mod

    with PreparedCoreSource.open(core_dir, profiles=_public_profile(signer)) as source:
        # Case 1: --checkpoint resolves to different repo B with the SAME architecture -> rejected!
        monkeypatch.setattr(
            reg_mod,
            "resolve",
            lambda _path, _hub, *, recipes=(): ResolvedModel(two_cp_recipe, cp_b, ckpt_dir),
        )
        with pytest.raises(CatalogValidationError, match="does not match source core repository"):
            _resolve_rebuild_checkpoint(two_cp_recipe, source.catalog, ckpt_dir, prepared_core=source)

        # Case 2: --checkpoint resolves to same repo but wrong revision -> rejected!
        monkeypatch.setattr(
            reg_mod,
            "resolve",
            lambda _path, _hub, *, recipes=(): ResolvedModel(two_cp_recipe, cp_wrong_rev, ckpt_dir),
        )
        with pytest.raises(CatalogValidationError, match="does not match source core revision"):
            _resolve_rebuild_checkpoint(two_cp_recipe, source.catalog, ckpt_dir, prepared_core=source)

        # Case 3: --checkpoint matches repo+rev AND asset bytes -> accepted!
        monkeypatch.setattr(
            reg_mod,
            "resolve",
            lambda _path, _hub, *, recipes=(): ResolvedModel(two_cp_recipe, cp_a, ckpt_dir),
        )
        resolved = _resolve_rebuild_checkpoint(two_cp_recipe, source.catalog, ckpt_dir, prepared_core=source)
        assert resolved.checkpoint == cp_a

        # Case 4: --checkpoint config.json differs from authenticated core asset -> rejected!
        (ckpt_dir / "config.json").write_bytes(b'{"model_type":"tampered","version":2}')
        with pytest.raises(CatalogValidationError, match="differs from authenticated source core asset"):
            _resolve_rebuild_checkpoint(two_cp_recipe, source.catalog, ckpt_dir, prepared_core=source)

        # Case 5: --checkpoint missing an authenticated core asset -> rejected fail-closed!
        (ckpt_dir / "config.json").unlink()
        with pytest.raises(CatalogValidationError, match="missing authenticated source core asset"):
            _resolve_rebuild_checkpoint(two_cp_recipe, source.catalog, ckpt_dir, prepared_core=source)

    # Unpinned source core must never inherit a revision from `from_plan`.
    from dataclasses import replace as dc_replace
    from ignition.cli.rebuild import _preserved_preparation_manifest

    unpinned = dc_replace(
        source.catalog,
        preparation=dc_replace(source.catalog.preparation, checkpoint_revision="", local_checkpoint=False),
    )
    preserved = _preserved_preparation_manifest(
        {"checkpoint_repository": "demo/model", "checkpoint_revision": "fabricated-rev", "local_checkpoint": False},
        unpinned,
    )
    assert preserved["checkpoint_revision"] == ""
    assert preserved["local_checkpoint"] is False


def test_checkpoint_asset_verification_handles_tokenizer_annotated_chat_template_and_overlay(
    tmp_path, monkeypatch
):
    """Verify logical tokenizer mapping, annotated chat_template handling, and CheckpointOverlay asset lookup."""
    from ignition.cli.rebuild import _resolve_rebuild_checkpoint
    from ignition.registry import ResolvedModel
    import ignition.registry as reg_mod

    signer = publisher()
    tok_bytes = b'{"version":"1.0","model":{"vocab":{"hello":0}}}'
    core_dir, _, _ = _publish_prepared_core(
        tmp_path / "src",
        signer,
        frontend_assets={
            "tokenizer": tok_bytes,
            "chat_template": b"{%- mark -%}{{ messages[0].content }}",
        },
    )
    overlay = CheckpointOverlay(
        manifest="overlay.json",
        schema="overlay/v1",
        assets_subdir="metadata",
        required_files=("metadata/tokenizer.json",),
    )
    cp = Checkpoint(
        alias="demo-overlay",
        repository="demo/model",
        revision="rev123",
        architecture="DemoForCausalLM",
        stored_bytes=1024,
        device_bytes=1024,
        overlay=overlay,
    )
    costs = {1: RankCosts(state_row_bytes=1024, page_bytes=4096, graph_bytes=4096)}
    recipe = Recipe(
        name="demo-recipe",
        served_model_name="demo/model",
        checkpoints=(cp,),
        context=4096,
        page_tokens=16,
        ranks=costs,
        prepare=lambda *a, **kw: None,
        usage=lambda _p: [RankUsage(pages=8, free_bytes=1 << 30)],
        sampling_defaults=SamplingDefaults(temperature=0.7, top_p=0.95, top_k=20),
        parameters=_RebuildTestParameters(),
    )

    ckpt_dir = tmp_path / "overlay-ckpt"
    (ckpt_dir / "metadata").mkdir(parents=True)
    (ckpt_dir / "metadata" / "tokenizer.json").write_bytes(tok_bytes)
    (ckpt_dir / "metadata" / "model.safetensors").write_bytes(b"\x02\x00\x00\x00\x00\x00\x00\x00{}")
    (ckpt_dir / "metadata" / "chat_template.jinja").write_bytes(b"{{ messages[0].content }}")
    (ckpt_dir / "overlay.json").write_text(
        json.dumps(
            {
                "schema": "overlay/v1",
                "files": [
                    {"path": "metadata/tokenizer.json", "size": len(tok_bytes)},
                ],
            }
        )
    )

    monkeypatch.setattr(
        reg_mod,
        "resolve",
        lambda _path, _hub, *, recipes=(): ResolvedModel(recipe, cp, ckpt_dir),
    )

    with PreparedCoreSource.open(core_dir, profiles=_public_profile(signer)) as source:
        resolved = _resolve_rebuild_checkpoint(
            recipe, source.catalog, ckpt_dir, prepared_core=source, hub_cache=tmp_path / "hub"
        )
        assert resolved.checkpoint == cp

        (ckpt_dir / "metadata" / "tokenizer.json").write_bytes(b'{"tampered":true}')
        with pytest.raises(CatalogValidationError, match="differs from authenticated source core asset"):
            _resolve_rebuild_checkpoint(
                recipe, source.catalog, ckpt_dir, prepared_core=source, hub_cache=tmp_path / "hub"
            )


def test_rebuild_explicit_speculative_method_override_fails_closed_and_unpassed_seeds_and_adjusts(
    tmp_path, capsys
):
    """Verify explicit custom-dest CLI flags fail closed while omitted weight parameters seed and adjust."""
    cfg_path = tmp_path / "cfg/config.toml"
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    cfg_path.write_text("")
    cfg = Configuration.load(cfg_path)
    signer = dev_publisher(cfg)
    dev_profile(cfg, signer)

    draft_core, _, _ = _publish_prepared_core(tmp_path / "draft-src", signer, with_draft=True)
    recipe = _make_recipe(with_speculation=True, spec_method="dflash2", draft_weight_scale=2.5)

    # 1. Explicit conflicting --speculative-method dflash2 MUST fail closed (never overwritten!).
    rc = cli_main(
        [
            "rebuild",
            str(draft_core),
            "--config",
            str(cfg_path),
            "--speculative-method",
            "dflash2",
            "--validate-only",
        ],
        recipes=(recipe,),
    )
    assert rc == 2
    assert "draft weight" in capsys.readouterr().err

    # 2. Omitting --speculative-method and --draft-weight-scale seeds BOTH from the signed manifest!
    rc = cli_main(
        [
            "rebuild",
            str(draft_core),
            "--config",
            str(cfg_path),
            "--validate-only",
            "--json",
        ],
        recipes=(recipe,),
    )
    assert rc == 0
    report = json.loads(capsys.readouterr().out)
    assert report["catalog_structurally_valid"] is True

    # 3. Direct unit check that adjust_resolved re-runs after seeding.
    from ignition.cli.rebuild import _finalize_seeded_parameters, _seed_weight_parameters_from_manifest
    from ignition.parameters import ParameterContext
    import argparse

    with PreparedCoreSource.open(draft_core, profiles=_public_profile(signer)) as source:
        base_params = recipe.parameters
        assert base_params.speculation is not None
        assert base_params.speculation.method == "dflash2"
        assert base_params.speculation.weight_scale == 2.5
        ns = argparse.Namespace()
        ctx = ParameterContext(recipe=recipe, checkpoint=recipe.checkpoints[0], root=base_params, defaults=base_params)
        seeded = _finalize_seeded_parameters(
            _seed_weight_parameters_from_manifest(base_params, ns, source.catalog, context=ctx),
            ctx,
        )
        assert seeded.speculation.method == "mtp"
        assert seeded.speculation.weight_scale == pytest.approx(1.0)
        assert seeded.adjust_calls == 1


def test_deployment_selector_by_id_and_index_and_cli_flag(tmp_path, capsys):
    """Verify deployment selection by deployment_id or zero-based index via --deployment."""
    cfg_path = tmp_path / "cfg/config.toml"
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    cfg_path.write_text("")
    cfg = Configuration.load(cfg_path)
    signer = dev_publisher(cfg)
    dev_profile(cfg, signer)

    core_a, _, _ = _publish_prepared_core(tmp_path / "a", signer, world_size=1)
    core_b, _, _ = _publish_prepared_core(tmp_path / "b", signer, world_size=2)
    combined = tmp_path / "combined"
    profiles = _public_profile(signer)
    payload_combine(
        [core_a, core_b],
        combined,
        publisher=signer,
        profiles=profiles,
        accepted=signer.namespace,
        target_accepted=signer.namespace,
    )

    with pytest.raises(CatalogValidationError, match="--deployment"):
        PreparedCoreSource.open(combined, profiles=profiles)

    with PreparedCoreSource.open(combined, profiles=profiles, deployment="0") as src0:
        dep0_id = src0.catalog.deployment_id
        assert dep0_id
        assert src0.catalog.tensor_parallel == 1
    with PreparedCoreSource.open(combined, profiles=profiles, deployment="1") as src1:
        dep1_id = src1.catalog.deployment_id
        assert dep1_id and dep1_id != dep0_id
        assert src1.catalog.tensor_parallel == 2
    with PreparedCoreSource.open(combined, profiles=profiles, deployment="#0") as src_h0:
        assert src_h0.catalog.deployment_id == dep0_id
    with PreparedCoreSource.open(combined, profiles=profiles, deployment="#1") as src_h1:
        assert src_h1.catalog.deployment_id == dep1_id

    rc = cli_main(
        [
            "rebuild",
            str(combined),
            "--config",
            str(cfg_path),
            "--deployment",
            dep1_id,
            "--validate-only",
            "--json",
        ],
        recipes=(_make_recipe(),),
    )
    assert rc == 0
    report = json.loads(capsys.readouterr().out)
    assert report["deployment_id"] == dep1_id
    assert report["tensor_parallel"] == 2


def test_publisher_policy_allows_local_spdx_license_and_overlay_rebuild_skips_hub_cache(
    tmp_path, monkeypatch
):
    """Verify local SPDX license compatibility and that no-checkpoint rebuild avoids hub-cache asset lookup."""
    from contextlib import nullcontext

    from ignition.cli.rebuild import _enforce_publisher_policy
    from ignition.preparation.protection import License

    prod_hub_signer = Publisher(
        Ed25519PrivateKey.from_private_bytes(bytes([77]) * 32),
        "prod-org",
        "https://huggingface.co/prod-org/model",
        license=License("apache-2.0", "https://huggingface.co/prod-org/model/blob/rev123/LICENSE"),
    )
    prod_core, _, _ = _publish_prepared_core(tmp_path / "prod-spdx", prod_hub_signer)

    local_spdx_signer = Publisher(
        Ed25519PrivateKey.from_private_bytes(bytes([77]) * 32),
        "prod-org",
        "https://huggingface.co/prod-org/model",
        license=License("apache-2.0", ""),
    )
    with PreparedCoreSource.open(prod_core, profiles=_public_profile(prod_hub_signer)) as source:
        merged = _enforce_publisher_policy(local_spdx_signer, source.catalog)
        assert merged.license == License(
            "apache-2.0", "https://huggingface.co/prod-org/model/blob/rev123/LICENSE"
        )

    cfg_path = tmp_path / "cfg/config.toml"
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    cfg_path.write_text("")
    cfg = Configuration.load(cfg_path)
    dev_signer = dev_publisher(cfg)
    dev_profile(cfg, dev_signer)
    dev_core, _, _ = _publish_prepared_core(tmp_path / "dev-overlay", dev_signer)

    overlay = CheckpointOverlay(
        manifest="overlay.json",
        schema="overlay/v1",
        assets_subdir="metadata",
        required_files=("metadata/tokenizer.json",),
    )
    cp = Checkpoint(
        alias="demo-ov",
        repository="demo/model",
        revision="rev123",
        architecture="DemoForCausalLM",
        stored_bytes=1024,
        device_bytes=1024,
        overlay=overlay,
    )
    costs = {1: RankCosts(state_row_bytes=1024, page_bytes=4096, graph_bytes=4096)}
    seen = {}

    def _stop_after_publisher(prepared_core, plan, **kwargs):
        seen["called"] = True
        raise RuntimeError("sentinel-stop-after-publisher")

    overlay_recipe = Recipe(
        name="demo-recipe",
        served_model_name="demo/model",
        checkpoints=(cp,),
        context=4096,
        page_tokens=16,
        ranks=costs,
        prepare=lambda *a, **kw: None,
        usage=lambda _p: [RankUsage(pages=8, free_bytes=1 << 30)],
        sampling_defaults=SamplingDefaults(temperature=0.7, top_p=0.95, top_k=20),
        parameters=_RebuildTestParameters(),
        rebuild=_stop_after_publisher,
    )
    fake_gpu = Gpu(index=0, name="RTX", free_bytes=32 << 30, total_bytes=32 << 30, capability=(12, 0), uuid="GPU-0")
    monkeypatch.setattr(Host, "discover", classmethod(lambda cls: Host(gpus=(fake_gpu,), restriction=None)))
    monkeypatch.setattr("ignition.cli.environment.apply", lambda *a, **kw: None)
    class _DummyStorage:
        def __init__(self, world=1):
            self.world = world
        def __enter__(self):
            return self
        def __exit__(self, *exc):
            return False
    monkeypatch.setattr("ignition.preparation.core_storage.CoreStorage", _DummyStorage)
    monkeypatch.setattr("ignition.preparation.module_images.ModuleImages", nullcontext)

    rc = cli_main(
        ["rebuild", str(dev_core), "--config", str(cfg_path), "--output", str(tmp_path / "out")],
        recipes=(overlay_recipe,),
    )
    assert seen.get("called") is True
    assert rc != 0


def test_weight_reuse_parity_error_normalization_and_path_guards(tmp_path):
    """Verify typed value equality, Rust weight-reuse parity, uniform lookup errors, symlink refusal, and required CORE parsing."""
    from ignition.cli import parse_args

    signer = publisher()
    core_dir, _, _ = _publish_prepared_core(
        tmp_path / "src",
        signer,
        online_mxfp8=False,
        frontend_assets={"tokenizer": b"{}"},
    )
    with PreparedCoreSource.open(core_dir, profiles=_public_profile(signer)) as source:
        matching = {
            "version": 1,
            "recipe": "demo-recipe",
            "source_identity": "test",
            "checkpoint_repository": "demo/model",
            "checkpoint_revision": "rev123",
            "local_checkpoint": False,
            "reproduction_args": [],
            "parameters": [
                {
                    "key": "online_mxfp8",
                    "scope": "PREPARATION_PARAMETER_SCOPE_TARGET_WEIGHT",
                    "value": {"bool_value": False},
                }
            ],
        }
        assert source.check_weight_reuse_compatibility(matching) is True
        mismatching = {
            **matching,
            "parameters": [
                {
                    "key": "online_mxfp8",
                    "scope": "PREPARATION_PARAMETER_SCOPE_TARGET_WEIGHT",
                    "value": {"bool_value": True},
                }
            ],
        }
        assert source.check_weight_reuse_compatibility(mismatching) is False

        with pytest.raises(CatalogValidationError, match="no rank 99"):
            source.load_tensor(99, "model.embed_tokens.weight")
        with pytest.raises(CatalogValidationError, match="no rank 99"):
            source.load_rank_tensors(99)
        with pytest.raises(CatalogValidationError, match="has no prepared weight view"):
            source.load_rank_tensors(0, names=("does.not.exist",))

        dangling = tmp_path / "dangling-dest"
        dangling.symlink_to(tmp_path / "nonexistent-target")
        with pytest.raises(CatalogValidationError, match="symlink"):
            source.extract_assets(dangling)

    recipe = _make_recipe(with_speculation=True)
    with pytest.raises(SystemExit) as exc_info:
        parse_args(["rebuild", "--speculative-method", "mtp"], recipes=(recipe,))
    assert exc_info.value.code == 2


def test_rebuild_local_checkpoint_ignore_sentinel_and_zero_flag_seeding(
    tmp_path, capsys
):
    """Verify local --checkpoint directory resolution, IGNORE_UNAVAILABLE vs None handling, validate_for_recipe parity, and zero-flag seeding."""
    from ignition.cli.rebuild import _preserved_preparation_manifest, _seed_weight_parameters_from_manifest
    from ignition.parameters import ParameterContext
    import argparse

    cfg_path = tmp_path / "cfg/config.toml"
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    cfg_path.write_text("")
    cfg = Configuration.load(cfg_path)
    signer = dev_publisher(cfg)
    dev_profile(cfg, signer)

    tok_bytes = b'{"version":"1.0","model":{"vocab":{"hello":0}}}'
    core_dir, _, _ = _publish_prepared_core(
        tmp_path / "hub-core",
        signer,
        online_mxfp8=False,
        frontend_assets={"tokenizer": tok_bytes, "chat_template": b"{%- mark -%}hi"},
    )
    recipe = _make_recipe(online_mxfp8=False)

    # 1. Resolve a local --checkpoint directory directly through ignition.registry.resolve.
    local_ckpt = tmp_path / "real-local-ckpt"
    local_ckpt.mkdir()
    (local_ckpt / "config.json").write_text(json.dumps({"architectures": ["DemoForCausalLM"]}))
    (local_ckpt / "tokenizer.json").write_bytes(tok_bytes)
    (local_ckpt / "model.safetensors").write_bytes(b"\x02\x00\x00\x00\x00\x00\x00\x00{}")

    rc = cli_main(
        [
            "rebuild",
            str(core_dir),
            "--config",
            str(cfg_path),
            "--checkpoint",
            str(local_ckpt),
            "--validate-only",
            "--json",
        ],
        recipes=(recipe,),
    )
    assert rc == 0
    assert json.loads(capsys.readouterr().out)["catalog_structurally_valid"] is True

    # Tampered tokenizer.json in real local --checkpoint fails closed!
    (local_ckpt / "tokenizer.json").write_bytes(b'{"tampered":true}')
    rc_bad = cli_main(
        [
            "rebuild",
            str(core_dir),
            "--config",
            str(cfg_path),
            "--checkpoint",
            str(local_ckpt),
            "--validate-only",
        ],
        recipes=(recipe,),
    )
    assert rc_bad == 2
    assert "differs from authenticated source core asset" in capsys.readouterr().err

    with PreparedCoreSource.open(core_dir, profiles=_public_profile(signer)) as source:
        # 2. _preserved_preparation_manifest marks local_checkpoint=True when --checkpoint was supplied.
        preserved_local = _preserved_preparation_manifest(
            {"checkpoint_repository": "demo/model", "checkpoint_revision": "rev123", "local_checkpoint": False},
            source.catalog,
            used_local_checkpoint=True,
        )
        assert preserved_local["local_checkpoint"] is True
        assert preserved_local["checkpoint_revision"] == ""

        # 3. IGNORE_UNAVAILABLE ignores intentionally unused entry, while returning None fails closed!
        imp_ignore = PreparedWeightImporter(
            recipe_name="demo-recipe",
            supply_unavailable=lambda name, _r, _c: IGNORE_UNAVAILABLE if name == "model.rotary.inv_freq" else None,
        )
        validated = source.validate_for_recipe(recipe, parameters=recipe.parameters, importer=imp_ignore)
        assert validated.supplied_unavailable[0] == {}

        imp_none = PreparedWeightImporter(
            recipe_name="demo-recipe",
            supply_unavailable=lambda _name, _r, _c: None,
        )
        with pytest.raises(CatalogValidationError, match="unavailable"):
            source.validate_for_recipe(recipe, parameters=recipe.parameters, importer=imp_none)

        # 4. Plain `ignition rebuild CORE --validate-only` with ZERO recipe flags seeds boolean online_mxfp8=True from signed manifest,
        # while recorded EXPLICIT_FLAGS_ATTR preserves an explicit False regardless of recipe default.
        from ignition.parameters import EXPLICIT_FLAGS_ATTR

        true_core, _, _ = _publish_prepared_core(tmp_path / "true-core", signer, online_mxfp8=True)
        rc_zero_flags = cli_main(
            ["rebuild", str(true_core), "--config", str(cfg_path), "--validate-only", "--json"],
            recipes=(recipe,),
        )
        assert rc_zero_flags == 0
        assert json.loads(capsys.readouterr().out)["catalog_structurally_valid"] is True

        with PreparedCoreSource.open(true_core, profiles=_public_profile(signer)) as true_src:
            for default_val in (True, False):
                defaults = _RebuildTestParameters(online_mxfp8=default_val)
                resolved_false = _RebuildTestParameters(online_mxfp8=False)
                ns = argparse.Namespace(online_mxfp8=False)
                setattr(ns, EXPLICIT_FLAGS_ATTR, {"online_mxfp8": "--no-online-mxfp8"})
                ctx = ParameterContext(recipe=recipe, checkpoint=recipe.checkpoints[0], root=resolved_false, defaults=defaults)
                seeded = _seed_weight_parameters_from_manifest(resolved_false, ns, true_src.catalog, context=ctx)
                assert seeded.online_mxfp8 is False
            empty_ns = argparse.Namespace()
            setattr(empty_ns, EXPLICIT_FLAGS_ATTR, {})
            defaults_false = _RebuildTestParameters(online_mxfp8=False)
            ctx_empty = ParameterContext(recipe=recipe, checkpoint=recipe.checkpoints[0], root=defaults_false, defaults=defaults_false)
            seeded_true = _seed_weight_parameters_from_manifest(defaults_false, empty_ns, true_src.catalog, context=ctx_empty)
            assert seeded_true.online_mxfp8 is True


def test_fixed_point_seeding_handles_gated_fields_and_subgroup_adjust_resolved(tmp_path, capsys, monkeypatch):
    """Verify fixed-point seeding for enabled_attr/enabled_fn weight fields and subgroup adjust_resolved."""
    from dataclasses import replace
    from ignition.parameters import ParameterGroup

    @dataclass(frozen=True)
    class _GatedAdjustSubgroup(ParameterGroup):
        manifest_prefix = "gated"
        enabled_by_root: bool = param(
            False,
            flag="--gated-flag",
            scope=ParameterScope.TARGET_WEIGHT,
            enabled_fn=lambda _group, ctx: bool(ctx.root.online_mxfp8),
            help="target-weight flag gated on root.online_mxfp8",
        )
        chained_mode: str = param(
            "default",
            flag="--gated-mode",
            scope=ParameterScope.TARGET_WEIGHT,
            choices=("default", "packed"),
            enabled_attr="enabled_by_root",
            help="chained target-weight option gated on enabled_by_root",
        )
        high_conc_packing: str = param(
            "standard",
            flag="--high-conc-packing",
            scope=ParameterScope.TARGET_WEIGHT,
            choices=("standard", "wide"),
            enabled_fn=lambda _group, ctx: int(ctx.root.max_concurrency) >= 32,
            help="target-weight option gated on non-weight --max-concurrency flag",
        )

        def adjust_resolved(self, root, context):
            return replace(
                root,
                subgroup_adjust_calls=root.subgroup_adjust_calls + 1,
                derived_mode=f"adjusted:{root.gated.chained_mode}",
            )

    @dataclass(frozen=True)
    class _SubgroupRootParameters(RecipeParameters):
        # Intentionally does NOT override adjust_resolved (inherits ParameterGroup no-op).
        online_mxfp8: bool = param(
            False,
            flag="--online-mxfp8",
            scope=ParameterScope.TARGET_WEIGHT,
            help="root controlling flag",
        )
        gated: _GatedAdjustSubgroup = _GatedAdjustSubgroup()
        subgroup_adjust_calls: int = 0
        derived_mode: str = ""

    cfg_path = tmp_path / "cfg/config.toml"
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    cfg_path.write_text("")
    cfg = Configuration.load(cfg_path)
    signer = dev_publisher(cfg)
    dev_profile(cfg, signer)

    # Build a signed core carrying online_mxfp8=True + both gated fields enabled.
    rank_dir = tmp_path / "gated-src"
    rank_dir.mkdir(parents=True, exist_ok=True)
    alloc_bytes = b"\x00" * 64
    index = proto.ModelIndex(version=4)
    index.contract.SetInParent()
    index.contract.served_names.append("demo/model")
    index.frontend.SetInParent()
    index.sampling_defaults.SetInParent()
    prep = index.preparation
    prep.version = 1
    prep.recipe = "gated-recipe"
    prep.source_identity = "test-source"
    prep.checkpoint_repository = "demo/model"
    prep.checkpoint_revision = "rev123"
    for key, kind, val in (
        ("gated.chained_mode", "string_value", "packed"),
        ("gated.enabled_by_root", "bool_value", True),
        ("gated.high_conc_packing", "string_value", "wide"),
        ("online_mxfp8", "bool_value", True),
    ):
        entry = prep.parameters.add()
        entry.key = key
        entry.scope = proto.PREPARATION_PARAMETER_SCOPE_TARGET_WEIGHT
        setattr(entry.value, kind, val)

    bundle = index.ranks.add()
    bundle.architecture[:] = [12, 0]
    bundle.context.SetInParent()
    bundle.allocations.add(
        name="weights-0",
        nbytes=len(alloc_bytes),
        alignment=256,
        address=0x10000,
        file="weights",
        data_spans=[proto.Span(nbytes=len(alloc_bytes))],
    )
    bundle.modules.add(name="kernel", file="cubin")
    bundle.functions.add(module="kernel", symbol="decode")
    bundle.graphs.add(name="decode", resource="graph", node_count=1, functions=[0])
    rw = bundle.rebuild_weights
    rw.version = 1
    t0 = rw.tensors.add(
        name="model.embed_tokens.weight",
        dtype="float32",
        element_bytes=4,
        shape=[2, 3],
        stride=[3, 1],
    )
    t0.storage.allocation = "weights-0"
    t0.storage.offset = 0

    payload = []
    for slot, (name, content) in enumerate(
        (("weights", alloc_bytes), ("cubin", b"cubin"), ("graph", b"graph"))
    ):
        blob = rank_dir / name
        blob.write_bytes(content)
        bundle.resources[name].CopyFrom(proto.Span(offset=slot * 4096, nbytes=len(content)))
        payload.append((slot * 4096, blob, 0, len(content)))
    rank_json = rank_dir / "rank.json"
    write_sources(rank_json, index, payload, hardware="gb202")
    core_dir = tmp_path / "gated-core"
    combine(core_dir, [rank_json], [], publisher=signer)

    costs = {1: RankCosts(state_row_bytes=1024, page_bytes=4096, graph_bytes=4096)}
    recipe = Recipe(
        name="gated-recipe",
        served_model_name="demo/model",
        checkpoints=(
            Checkpoint(
                alias="demo",
                repository="demo/model",
                revision="rev123",
                architecture="DemoForCausalLM",
                stored_bytes=1024,
                device_bytes=1024,
            ),
        ),
        context=4096,
        page_tokens=16,
        ranks=costs,
        prepare=lambda *a, **kw: None,
        usage=lambda _p: [RankUsage(pages=8, free_bytes=1 << 30)],
        sampling_defaults=SamplingDefaults(temperature=0.7, top_p=0.95, top_k=20),
        parameters=_SubgroupRootParameters(),
    )

    # 1. Direct seeding check: reaches fixed point across root -> enabled_fn -> enabled_attr
    #    and invokes composed subgroup adjust_resolved even when root adjust_resolved is no-op.
    import argparse
    from ignition.cli.rebuild import _finalize_seeded_parameters, _seed_weight_parameters_from_manifest
    from ignition.parameters import ParameterContext

    with PreparedCoreSource.open(core_dir, profiles=_public_profile(signer)) as source:
        base_params = recipe.parameters
        ctx = ParameterContext(
            recipe=recipe,
            checkpoint=recipe.checkpoints[0],
            root=base_params,
            defaults=base_params,
        )
        seeded = _finalize_seeded_parameters(
            _seed_weight_parameters_from_manifest(
                base_params, argparse.Namespace(), source.catalog, context=ctx
            ),
            ctx,
        )
        assert seeded.online_mxfp8 is True
        assert seeded.gated.enabled_by_root is True
        assert seeded.gated.chained_mode == "packed"
        assert seeded.subgroup_adjust_calls == 1
        assert seeded.derived_mode == "adjusted:packed"

    # 2. CLI --validate-only accepts the compatible core and invokes subgroup adjust_resolved ONCE.
    import ignition.cli.rebuild as rebuild_mod

    seen_cli_params = []
    real_check = rebuild_mod.check_weight_scope_compatibility

    def _spy_check(*a, **kw):
        seen_cli_params.append(kw.get("parameters"))
        return real_check(*a, **kw)

    monkeypatch.setattr(rebuild_mod, "check_weight_scope_compatibility", _spy_check)
    rc = cli_main(
        [
            "rebuild",
            str(core_dir),
            "--config",
            str(cfg_path),
            "--max-concurrency",
            "32",
            "--validate-only",
            "--json",
        ],
        recipes=(recipe,),
    )
    assert rc == 0
    report = json.loads(capsys.readouterr().out)
    assert report["catalog_structurally_valid"] is True
    assert len(seen_cli_params) == 1
    cli_params = seen_cli_params[0]
    assert cli_params.online_mxfp8 is True
    assert cli_params.gated.enabled_by_root is True
    assert cli_params.gated.chained_mode == "packed"
    assert cli_params.gated.high_conc_packing == "wide"
    assert cli_params.max_concurrency == 32
    assert cli_params.subgroup_adjust_calls == 1
    assert cli_params.derived_mode == "adjusted:packed"


def test_local_checkpoint_rebuild_without_checkpoint_flag_avoids_path_shaped_model_id():
    """Verify local_checkpoint=True synthetic checkpoints use catalog.model_identity for model_id."""
    from ignition.cli.rebuild import _resolve_rebuild_checkpoint
    from ignition.preparation.weight_import import PreparationMetadata, PreparedCoreCatalog

    recipe = _make_recipe()
    catalog = PreparedCoreCatalog(
        model_identity="demo-local-model",
        served_names=("demo/model",),
        deployment_index=0,
        deployment_id="dep-0",
        tensor_parallel=1,
        architecture=(12, 0),
        preparation=PreparationMetadata(
            version=1,
            recipe="demo-recipe",
            source_identity="local-src",
            checkpoint_repository="/abs/path/to/local-checkpoint",
            checkpoint_revision="",
            local_checkpoint=True,
            reproduction_args=(),
            parameters=(),
        ),
        publisher=None,
        assets=(),
        engram=None,
        ranks=(),
    )
    resolved = _resolve_rebuild_checkpoint(
        recipe, catalog, checkpoint_dir=None, hub_cache=Path("/nonexistent")
    )
    assert resolved.model_id == "demo-local-model"
    assert resolved.checkpoint.revision == ""


def test_standalone_and_live_source_preserve_nested_list_kinds_and_reject_mismatched_source(tmp_path):
    """Verify nested list protobuf kinds round-trip losslessly and mismatched source/catalog pairs fail closed."""
    from ignition.preparation.weight_import import PreparationParameterSpec

    signer = publisher()
    core_a, _, _ = _publish_prepared_core(tmp_path / "a", signer, online_mxfp8=False)
    core_b, _, _ = _publish_prepared_core(tmp_path / "b", signer, online_mxfp8=True)
    recipe = _make_recipe(online_mxfp8=False)

    with (
        PreparedCoreSource.open(core_a, profiles=_public_profile(signer)) as src_a,
        PreparedCoreSource.open(core_b, profiles=_public_profile(signer)) as src_b,
    ):
        # Mismatched (catalog, source) pair must fail closed rather than cross-checking B against A.
        with pytest.raises(CatalogValidationError, match="does not match"):
            check_weight_scope_compatibility(
                src_a.catalog, recipe=recipe, parameters=recipe.parameters, source=src_b
            )
        with pytest.raises(CatalogValidationError, match="does not match"):
            check_weight_scope_compatibility(
                src_a.catalog, recipe=recipe, parameters=None, source=src_b
            )
        with pytest.raises(CatalogValidationError, match="does not match"):
            PreparedWeightImporter().validate(src_a.catalog, recipe=None, source=src_b)
        # Signed proto_value is preserved on every parameter from NativePreparedCore.
        for param_spec in src_a.catalog.preparation.parameters:
            assert param_spec.proto_value is not None

    # Nested list carrying positive int_value (distinct from uint_value) round-trips losslessly,
    # and mutating the caller input list after construction cannot mutate spec.value or meta.parameter().
    raw_list = [1]
    raw_proto = {"list_value": {"values": [{"int_value": 1}]}}
    spec = PreparationParameterSpec.from_dict(
        {
            "key": "nested",
            "scope": "target_weight",
            "kind": "list",
            "value": raw_list,
            "proto_value": raw_proto,
        }
    )
    raw_list[0] = 999
    raw_proto["list_value"]["values"][0]["int_value"] = 999
    assert spec.value == (1,)
    direct_list = [2]
    direct_proto = {"list_value": {"values": [{"int_value": 2}]}}
    direct_spec = PreparationParameterSpec(
        key="nested_direct",
        scope="target_weight",
        value=direct_list,
        kind="list",
        proto_value=direct_proto,
    )
    direct_list[0] = 888
    direct_proto["list_value"]["values"][0]["int_value"] = 888
    assert direct_spec.value == (2,)
    assert direct_spec.proto_value["list_value"]["values"][0]["int_value"] == 2
    from ignition.preparation.weight_import import PreparationMetadata

    meta = PreparationMetadata(
        version=1,
        recipe="demo",
        source_identity="test",
        checkpoint_repository="demo/model",
        checkpoint_revision="rev123",
        local_checkpoint=False,
        reproduction_args=(),
        parameters=(spec,),
    )
    proto_dict = meta.to_proto_dict()
    assert proto_dict["parameters"][0]["value"] == {"list_value": {"values": [{"int_value": 1}]}}
    # Mutating the returned dict must not mutate the frozen catalog spec.
    proto_dict["parameters"][0]["value"]["list_value"]["values"][0] = {"uint_value": 1}
    assert meta.to_proto_dict()["parameters"][0]["value"] == {
        "list_value": {"values": [{"int_value": 1}]}
    }
    proto_dict = meta.to_proto_dict()
    import flare_heliopause

    uint_expected = {
        **proto_dict,
        "parameters": [
            {
                "key": "nested",
                "scope": "PREPARATION_PARAMETER_SCOPE_TARGET_WEIGHT",
                "value": {"list_value": {"values": [{"uint_value": 1}]}},
            }
        ],
    }
    assert (
        flare_heliopause.export_weight_reuse_mismatch(
            json.dumps(proto_dict), json.dumps(uint_expected)
        )
        is not None
    )


def test_rebuild_speculation_flags_mtp_only_parity_and_unsupported_signed_method(
    tmp_path, capsys, monkeypatch
):
    """Verify --mtp-draft-tokens 0/2 invariants, mtp_only parity with export, and unsupported method rejection."""
    import ignition.cli.rebuild as rebuild_mod

    cfg_path = tmp_path / "cfg/config.toml"
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    cfg_path.write_text("")
    cfg = Configuration.load(cfg_path)
    signer = dev_publisher(cfg)
    dev_profile(cfg, signer)

    draft_core, _, _ = _publish_prepared_core(tmp_path / "spec-src", signer, with_draft=True)

    # 1. --mtp-draft-tokens 0 on a speculative recipe (default draft_tokens=2, mtp_only=True)
    #    must not crash with ValueError and must clear mtp_only cleanly.
    recipe_default_mtp = _make_recipe(with_speculation=True, spec_method="mtp", draft_weight_scale=1.0)
    seen = []
    real_check = rebuild_mod.check_weight_scope_compatibility

    def _spy(*a, **kw):
        seen.append(kw.get("parameters"))
        return real_check(*a, **kw)

    monkeypatch.setattr(rebuild_mod, "check_weight_scope_compatibility", _spy)
    rc = cli_main(
        [
            "rebuild",
            str(draft_core),
            "--config",
            str(cfg_path),
            "--mtp-draft-tokens",
            "0",
            "--validate-only",
            "--json",
        ],
        recipes=(recipe_default_mtp,),
    )
    assert rc == 0
    assert json.loads(capsys.readouterr().out)["catalog_structurally_valid"] is True
    assert seen[-1].speculation.draft_tokens == 0
    assert seen[-1].speculation.mtp_only is False

    # 2. Invalid --speculative-graph-budget 0 on a packed speculative recipe must fail cleanly
    #    with UsageError (non-zero rc), never escaping as an uncaught ValueError.
    packed_spec = _RebuildTestSpeculation(
        draft_tokens=2,
        max_draft_tokens=4,
        packed_verification=True,
        graph_budget=2,
        method="mtp",
        supported_methods=("mtp", "dflash2"),
        weight_scale=1.0,
    )
    recipe_packed = Recipe(
        name="demo-recipe",
        served_model_name="demo/model",
        checkpoints=recipe_default_mtp.checkpoints,
        context=4096,
        page_tokens=16,
        ranks=recipe_default_mtp.ranks,
        plain_ranks=recipe_default_mtp.plain_ranks,
        prepare=lambda *a, **kw: None,
        usage=recipe_default_mtp.usage,
        sampling_defaults=recipe_default_mtp.sampling_defaults,
        parameters=_RebuildTestParameters(speculation=packed_spec),
    )
    rc_bad_budget = cli_main(
        [
            "rebuild",
            str(draft_core),
            "--config",
            str(cfg_path),
            "--speculative-graph-budget",
            "0",
            "--validate-only",
        ],
        recipes=(recipe_packed,),
    )
    assert rc_bad_budget != 0
    assert "positive integer" in capsys.readouterr().err

    # 3. --mtp-draft-tokens 2 on a recipe defaulting to draft_tokens=0 (mtp_only=False)
    #    must set mtp_only=True, matching ignition export.
    zero_default_spec = _RebuildTestSpeculation(
        draft_tokens=0,
        max_draft_tokens=4,
        mtp_only=False,
        method="mtp",
        supported_methods=("mtp", "dflash2"),
        weight_scale=1.0,
    )
    recipe_zero_default = Recipe(
        name="demo-recipe",
        served_model_name="demo/model",
        checkpoints=recipe_default_mtp.checkpoints,
        context=4096,
        page_tokens=16,
        ranks=recipe_default_mtp.ranks,
        plain_ranks=recipe_default_mtp.plain_ranks,
        prepare=lambda *a, **kw: None,
        usage=recipe_default_mtp.usage,
        sampling_defaults=recipe_default_mtp.sampling_defaults,
        parameters=_RebuildTestParameters(speculation=zero_default_spec),
    )
    rc_zero = cli_main(
        [
            "rebuild",
            str(draft_core),
            "--config",
            str(cfg_path),
            "--mtp-draft-tokens",
            "2",
            "--validate-only",
            "--json",
        ],
        recipes=(recipe_zero_default,),
    )
    assert rc_zero == 0
    assert json.loads(capsys.readouterr().out)["catalog_structurally_valid"] is True
    assert seen[-1].speculation.draft_tokens == 2
    assert seen[-1].speculation.mtp_only is True

    # 4. Signed core carrying an unsupported speculation.method must fail closed in
    #    SpeculationParameters.validate (context.defaults stays untouched).
    bad_rank_dir = tmp_path / "bad-method-rank"
    bad_rank_dir.mkdir(parents=True, exist_ok=True)
    alloc_bytes = bytes(64)
    index = proto.ModelIndex(version=4)
    index.contract.SetInParent()
    index.contract.served_names.append("demo/model")
    index.frontend.SetInParent()
    index.sampling_defaults.SetInParent()
    prep = index.preparation
    prep.version = 1
    prep.recipe = "demo-recipe"
    prep.source_identity = "test-source"
    prep.checkpoint_repository = "demo/model"
    prep.checkpoint_revision = "rev123"
    for key, scope, kind, val in (
        ("online_mxfp8", proto.PREPARATION_PARAMETER_SCOPE_TARGET_WEIGHT, "bool_value", False),
        ("speculation.has_draft", proto.PREPARATION_PARAMETER_SCOPE_DRAFT_WEIGHT, "bool_value", True),
        (
            "speculation.method",
            proto.PREPARATION_PARAMETER_SCOPE_DRAFT_WEIGHT,
            "string_value",
            "unsupported_method",
        ),
        ("speculation.weight_scale", proto.PREPARATION_PARAMETER_SCOPE_DRAFT_WEIGHT, "float_value", 1.0),
    ):
        entry = prep.parameters.add()
        entry.key = key
        entry.scope = scope
        setattr(entry.value, kind, val)
    bundle = index.ranks.add()
    bundle.architecture[:] = [12, 0]
    bundle.context.SetInParent()
    bundle.allocations.add(
        name="weights-0",
        nbytes=len(alloc_bytes),
        alignment=256,
        address=0x10000,
        file="weights",
        data_spans=[proto.Span(nbytes=len(alloc_bytes))],
    )
    bundle.modules.add(name="kernel", file="cubin")
    bundle.functions.add(module="kernel", symbol="decode")
    bundle.graphs.add(name="decode", resource="graph", node_count=1, functions=[0])
    rw = bundle.rebuild_weights
    rw.version = 1
    t0 = rw.tensors.add(
        name="model.embed_tokens.weight",
        dtype="float32",
        element_bytes=4,
        shape=[2, 3],
        stride=[3, 1],
    )
    t0.storage.allocation = "weights-0"
    t0.storage.offset = 0
    payload = []
    for slot, (name, content) in enumerate(
        (("weights", alloc_bytes), ("cubin", b"cubin"), ("graph", b"graph"))
    ):
        blob = bad_rank_dir / name
        blob.write_bytes(content)
        bundle.resources[name].CopyFrom(proto.Span(offset=slot * 4096, nbytes=len(content)))
        payload.append((slot * 4096, blob, 0, len(content)))
    rank_json = bad_rank_dir / "rank.json"
    write_sources(rank_json, index, payload, hardware="gb202")
    bad_method_core = tmp_path / "bad-method-core"
    combine(bad_method_core, [rank_json], [], publisher=signer)

    before_bad_method = len(seen)
    rc_bad_method = cli_main(
        ["rebuild", str(bad_method_core), "--config", str(cfg_path), "--validate-only"],
        recipes=(recipe_default_mtp,),
    )
    assert rc_bad_method != 0
    assert len(seen) == before_bad_method
    assert "unsupported_method" in capsys.readouterr().err

    # 4b. --no-mtp-adaptive-verification when draft_prefix_selection="gpu" fails cleanly with UsageError
    #     before reaching compatibility checks (never escaping as an uncaught ValueError).
    gpu_prefix_spec = _RebuildTestSpeculation(
        draft_tokens=2,
        max_draft_tokens=4,
        mtp_only=True,
        method="mtp",
        supported_methods=("mtp",),
        packed_verification=True,
        adaptive=True,
        draft_prefix_selection="gpu",
        weight_scale=1.0,
    )
    recipe_gpu_prefix = Recipe(
        name="demo-recipe",
        served_model_name="demo/model",
        checkpoints=recipe_default_mtp.checkpoints,
        context=4096,
        page_tokens=16,
        ranks=recipe_default_mtp.ranks,
        plain_ranks=recipe_default_mtp.plain_ranks,
        prepare=lambda *a, **kw: None,
        usage=recipe_default_mtp.usage,
        sampling_defaults=recipe_default_mtp.sampling_defaults,
        parameters=_RebuildTestParameters(speculation=gpu_prefix_spec),
    )
    before_adapt = len(seen)
    rc_adapt = cli_main(
        [
            "rebuild",
            str(draft_core),
            "--config",
            str(cfg_path),
            "--no-mtp-adaptive-verification",
            "--validate-only",
        ],
        recipes=(recipe_gpu_prefix,),
    )
    assert rc_adapt != 0
    assert len(seen) == before_adapt
    adapt_err = capsys.readouterr().err
    assert "requires adaptive verification" in adapt_err

    # 4c. --no-mtp against a draft-bearing signed core skips speculation=None cleanly in seeding
    #     and succeeds in Rust weight-scope compatibility (target-only reuse drops draft weights).
    rc_no_mtp = cli_main(
        [
            "rebuild",
            str(draft_core),
            "--config",
            str(cfg_path),
            "--no-mtp",
            "--validate-only",
            "--json",
        ],
        recipes=(recipe_default_mtp,),
    )
    assert rc_no_mtp == 0
    assert json.loads(capsys.readouterr().out)["catalog_structurally_valid"] is True
    assert seen[-1].speculation is None

    # 5. Unified dynamic parser attaches _option_arities on both bare and reparsed rebuild args.
    from ignition.cli import parse_args
    from ignition.cli.rebuild import _reparse_for_recipe
    from ignition.registry import active_recipes

    parsed = parse_args(["rebuild", str(draft_core), "--validate-only"], recipes=(recipe_default_mtp,))
    assert isinstance(getattr(parsed, "_option_arities", None), dict)
    assert "--validate-only" in parsed._option_arities
    with active_recipes((recipe_default_mtp,)):
        reparsed = _reparse_for_recipe(parsed, recipe_default_mtp, recipe_default_mtp.checkpoints[0])
    assert "--online-mxfp8" in reparsed._option_arities
    assert "--speculative-method" in reparsed._option_arities

    # 6. A RecipeParameters subclass overriding resolve() and delegating to super().resolve()
    #    defers subgroup adjust_resolved hooks only for the target instance (running subgroup then
    #    root adjust_resolved once after seeding), while an independent nested resolve() still runs
    #    its own subgroup hook normally.
    import argparse
    from dataclasses import replace as dc_replace
    from ignition.parameters import ParameterGroup

    @dataclass(frozen=True)
    class _CountingSubgroup(ParameterGroup):
        def adjust_resolved(self, root, context):
            assert context.root == root
            return dc_replace(
                root,
                hook_count=root.hook_count + 1,
                hook_order=(*root.hook_order, "sub"),
            )

    @dataclass(frozen=True)
    class _DelegatingRoot(_RebuildTestParameters):
        counter: _CountingSubgroup = _CountingSubgroup()
        hook_count: int = 0
        root_hook_count: int = 0
        hook_order: tuple[str, ...] = ()
        custom_resolve_seen: bool = False
        nested_hook_count: int = 0

        def adjust_resolved(self, root, context):
            assert context.root == root
            return dc_replace(
                root,
                root_hook_count=root.root_hook_count + 1,
                hook_order=(*root.hook_order, "root"),
            )

        def resolve(self, args, configuration, alias, context):
            base = super().resolve(args, configuration, alias, context)
            independent = _DelegatingRoot(speculation=None)
            independent_resolved = _RebuildTestParameters.resolve(
                independent,
                argparse.Namespace(no_mtp=False),
                None,
                alias,
                context,
            )
            return dc_replace(
                base,
                custom_resolve_seen=True,
                nested_hook_count=independent_resolved.hook_count,
            )

    recipe_delegating = dc_replace(
        recipe_default_mtp,
        parameters=_DelegatingRoot(
            speculation=dc_replace(recipe_default_mtp.parameters.speculation, method="dflash2")
        ),
    )
    rc_del = cli_main(
        ["rebuild", str(draft_core), "--config", str(cfg_path), "--validate-only", "--json"],
        recipes=(recipe_delegating,),
    )
    assert rc_del == 0
    assert json.loads(capsys.readouterr().out)["catalog_structurally_valid"] is True
    assert seen[-1].custom_resolve_seen is True
    assert seen[-1].speculation.method == "mtp"
    assert seen[-1].hook_count == 1
    assert seen[-1].root_hook_count == 1
    assert seen[-1].hook_order == ("sub", "root")
    assert seen[-1].nested_hook_count == 1

    # 7. A subgroup __post_init__ ValueError triggered by an incompatible signed weight-scoped value
    #    translates cleanly into UsageError under --validate-only (never escaping uncaught).
    @dataclass(frozen=True)
    class _StrictWeightScaleSpeculation(_RebuildTestSpeculation):
        def __post_init__(self) -> None:
            super().__post_init__()
            if self.weight_scale == 1.0:
                raise ValueError("weight_scale 1.0 is unsupported by this strict recipe")

    recipe_strict_post_init = dc_replace(
        recipe_default_mtp,
        parameters=_RebuildTestParameters(
            speculation=_StrictWeightScaleSpeculation(
                draft_tokens=2,
                max_draft_tokens=4,
                mtp_only=True,
                method="mtp",
                supported_methods=("mtp",),
                weight_scale=2.0,
            )
        ),
    )
    before_strict = len(seen)
    rc_strict = cli_main(
        ["rebuild", str(draft_core), "--config", str(cfg_path), "--validate-only"],
        recipes=(recipe_strict_post_init,),
    )
    assert rc_strict != 0
    assert len(seen) == before_strict
    assert "weight_scale 1.0 is unsupported" in capsys.readouterr().err
