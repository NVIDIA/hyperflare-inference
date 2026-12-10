# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU contracts for importing prepared weights from signed payload cores."""

from __future__ import annotations

from dataclasses import dataclass, replace
import hashlib
import json
from pathlib import Path
import struct

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
import pytest
import torch

from helios.tests.signing import publish_legacy, publisher
from ignition.declaration import Checkpoint, RankCosts, RankUsage, Recipe, SamplingDefaults
from ignition.parameters import ParameterScope, RecipeParameters, SpeculationParameters, param
from ignition.preparation import runtime_core_pb2 as proto
from ignition.preparation.core_file import combine, write_sources
from ignition.preparation.core_snapshot import convert, payload_combine
from ignition.preparation.protection import Publisher
from ignition.preparation.weight_import import (
    IGNORE_UNAVAILABLE,
    CatalogValidationError,
    PreparedCoreSource,
    PreparedWeightImporter,
    WeightExpectation,
    check_weight_scope_compatibility,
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
    engram_weights: bytes | None = None,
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
        if engram_weights is not None:
            index.engram.compressed_vocabulary = 1
            table = index.engram.tables.add(
                rows=1, embedding_width=8, encoding=proto.EngramTable.BF16,
                weight_buffer="weights", hash_buffer="hashes", request_buffer="requests", ready_event="ready",
            )
            table.hash.method = proto.EngramHash.IDENTITY
            plane = rank_dir / "engram-weights"
            plane.write_bytes(engram_weights)
            table.weights.CopyFrom(proto.Span(offset=slot * 4096, nbytes=len(engram_weights)))
            payload.append((slot * 4096, plane, 0, len(engram_weights)))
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
        tp2_id = source.catalog.deployment_id
    for selector in ("0", "#0"):
        with PreparedCoreSource.open(combined, profiles=profiles, deployment=selector) as source:
            assert source.catalog.tensor_parallel == 1
            assert source.catalog.deployment_id != tp2_id
    for selector in ("1", "#1", tp2_id):
        with PreparedCoreSource.open(combined, profiles=profiles, deployment=selector) as source:
            assert source.catalog.deployment_id == tp2_id
            assert source.catalog.tensor_parallel == 2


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
        target_only_params = _WeightParameters(
            max_concurrency=32,
            speculation=None,
        )
        check_weight_scope_compatibility(cat, recipe=recipe, parameters=target_only_params)

        # TARGET_WEIGHT mismatch (online_mxfp8=True vs False in core) fails closed.
        wrong_target_params = _WeightParameters(
            online_mxfp8=True,
            speculation=recipe.parameters.speculation,
        )
        with pytest.raises(CatalogValidationError, match="target weight"):
            check_weight_scope_compatibility(cat, recipe=recipe, parameters=wrong_target_params)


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


@dataclass(frozen=True)
class _Speculation(SpeculationParameters):
    method: str | None = param("mtp", scope=ParameterScope.DRAFT_WEIGHT, requires_speculation=True)
    weight_scale: float = param(1.0, scope=ParameterScope.DRAFT_WEIGHT, requires_speculation=True)

    def manifest_parameters(self, context):
        entries = list(super().manifest_parameters(context))
        entries.append(("speculation.weight_scale", ParameterScope.DRAFT_WEIGHT, self.weight_scale))
        return entries


@dataclass(frozen=True)
class _WeightParameters(RecipeParameters):
    online_mxfp8: bool = param(False, scope=ParameterScope.TARGET_WEIGHT)
    speculation: _Speculation | None = None


def _make_recipe(*, online_mxfp8=False, with_speculation=False):
    costs = {1: RankCosts(state_row_bytes=1024, page_bytes=4096, graph_bytes=4096)}
    speculation = _Speculation(draft_tokens=2, max_draft_tokens=4) if with_speculation else None
    return Recipe(
        name="demo-recipe", served_model_name="demo/model",
        checkpoints=(Checkpoint(alias="demo", repository="demo/model", revision="rev123",
                                architecture="DemoForCausalLM", stored_bytes=1024, device_bytes=1024),),
        context=4096, page_tokens=16, ranks=costs, plain_ranks=costs if with_speculation else {},
        prepare=lambda *a, **kw: None, usage=lambda _: [RankUsage(pages=8, free_bytes=1 << 30)],
        sampling_defaults=SamplingDefaults(temperature=0.7, top_p=0.95, top_k=20),
        parameters=_WeightParameters(online_mxfp8=online_mxfp8, speculation=speculation),
    )


def test_source_validates_unavailable_inputs(tmp_path):
    signer = publisher()
    core_dir, _, _ = _publish_prepared_core(tmp_path, signer)
    recipe = _make_recipe()
    with PreparedCoreSource.open(core_dir, profiles=_public_profile(signer)) as source:
        ignored = PreparedWeightImporter(supply_unavailable=lambda *_: IGNORE_UNAVAILABLE)
        assert source.validate_for_recipe(recipe, parameters=recipe.parameters, importer=ignored).supplied_unavailable[0] == {}
        missing = PreparedWeightImporter(supply_unavailable=lambda *_: None)
        with pytest.raises(CatalogValidationError, match="unavailable"):
            source.validate_for_recipe(recipe, parameters=recipe.parameters, importer=missing)


def test_requested_checkpoint_matches_signed_source(tmp_path):
    signer = publisher()
    core, _, _ = _publish_prepared_core(tmp_path, signer, unavailable=())
    recipe = _make_recipe()
    checkpoint = recipe.checkpoints[0]
    with PreparedCoreSource.open(core, profiles=_public_profile(signer)) as source:
        for parameters in (None, recipe.parameters):
            result = source.validate_for_recipe(recipe, checkpoint=checkpoint, parameters=parameters)
            assert result.catalog.preparation.checkpoint_revision == checkpoint.revision
            for other in (replace(checkpoint, repository="demo/other"), replace(checkpoint, revision="rev456")):
                with pytest.raises(CatalogValidationError, match="provenance"):
                    source.validate_for_recipe(recipe, checkpoint=other, parameters=parameters)


def test_weight_comparison_requires_unambiguous_recipe_parameters(tmp_path):
    class DuplicateTarget(_WeightParameters):
        def manifest_parameters(self, context):
            yield "online_mxfp8", ParameterScope.TARGET_WEIGHT, True
            yield from super().manifest_parameters(context)

    signer = publisher()
    core, _, _ = _publish_prepared_core(tmp_path, signer, unavailable=())
    recipe = _make_recipe()
    with PreparedCoreSource.open(core, profiles=_public_profile(signer)) as source:
        with pytest.raises(CatalogValidationError, match="requires a recipe"):
            PreparedWeightImporter().validate(source.catalog, parameters=_WeightParameters(online_mxfp8=True))
        with pytest.raises(CatalogValidationError, match="duplicate preparation parameter key 'online_mxfp8'"):
            source.validate_for_recipe(recipe, parameters=DuplicateTarget(online_mxfp8=False))


@pytest.mark.skipif(not Path('/proc/self/fd').is_dir(), reason='requires Linux process descriptors')
def test_packed_source_holds_verified_file_until_close(tmp_path):
    signer = publisher()
    core, dense, strided = _publish_prepared_core(tmp_path, signer)
    packed = tmp_path / 'core.safetensors'
    convert(core, packed, form='packed')
    moved = tmp_path / 'moved.safetensors'
    with PreparedCoreSource.open(packed, profiles=_public_profile(signer)) as source:
        packed.rename(moved)
        assert any(fd.resolve() == moved for fd in Path('/proc/self/fd').iterdir())
        assert source.load_tensor(0, 'model.embed_tokens.weight').flatten().tolist() == dense
        tensor = source.load_tensor(0, 'model.layers[0].proj.weight')
    assert not any(fd.resolve() == moved for fd in Path('/proc/self/fd').iterdir())
    assert tensor.reshape(-1).tolist() == strided
    with pytest.raises(CatalogValidationError, match='closed'):
        source.read_view_buffer(0, 'model.embed_tokens.weight')


def test_weight_reuse_parity_error_normalization_and_path_guards(tmp_path):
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


def test_signed_engram_plane_reads_only_the_selected_plane(tmp_path):
    weights = bytes(range(16))
    signer = publisher()
    core, _, _ = _publish_prepared_core(tmp_path, signer, engram_weights=weights)
    with PreparedCoreSource.open(core, profiles=_public_profile(signer)) as source:
        assert source.read_engram_plane(0, "weights") == weights
        with pytest.raises(CatalogValidationError, match="lacks plane"):
            source.read_engram_plane(0, "scales")
        with pytest.raises(CatalogValidationError, match="out of range"):
            source.read_engram_plane(1, "weights")
