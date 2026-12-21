# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Validate Recipe.matches_config disambiguation during checkpoint resolution."""

import json
from pathlib import Path
from types import MappingProxyType

import pytest

from ignition.declaration import Checkpoint, RankCosts, Recipe, SamplingDefaults
from ignition.errors import UsageError
from ignition.registry import resolve


def _make_recipe(name: str, alias: str, architecture: str, *, matches_config=None) -> Recipe:
    return Recipe(
        name=name,
        served_model_name=name,
        checkpoints=(
            Checkpoint(
                alias=alias,
                repository=f"example/{alias}",
                revision="1" * 40,
                architecture=architecture,
                stored_bytes=1024,
                device_bytes=1024,
            ),
        ),
        context=8192,
        page_tokens=128,
        ranks=MappingProxyType({1: RankCosts(1 << 20, 1 << 20, 1 << 28)}),
        prepare=lambda *args, **kwargs: None,
        usage=lambda prepared: (),
        sampling_defaults=SamplingDefaults(temperature=1.0, top_p=0.95, top_k=20),
        matches_config=matches_config,
    )


def _write_checkpoint(directory: Path, config: dict) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "config.json").write_text(json.dumps(config))
    (directory / "model.safetensors").write_bytes(b"\x01" * 64)
    return directory


def test_recipe_rejects_non_callable_matches_config():
    with pytest.raises(TypeError, match="matches_config must be callable"):
        _make_recipe("bad", "bad", "SharedArch", matches_config="not-callable")


def test_matches_config_disambiguates_shared_architecture_regardless_of_recipe_order(tmp_path):
    specialized = _make_recipe(
        "specialized_ocr",
        "specialized-ocr",
        "SharedVlmForConditionalGeneration",
        matches_config=lambda cfg: cfg.get("model_type") == "specialized_ocr",
    )
    fallback = _make_recipe(
        "generic_vlm",
        "generic-vlm",
        "SharedVlmForConditionalGeneration",
    )

    specialized_dir = _write_checkpoint(
        tmp_path / "specialized",
        {
            "architectures": ["SharedVlmForConditionalGeneration"],
            "model_type": "specialized_ocr",
        },
    )
    generic_dir = _write_checkpoint(
        tmp_path / "generic",
        {
            "architectures": ["SharedVlmForConditionalGeneration"],
            "model_type": "generic_vlm",
        },
    )

    for order in ((specialized, fallback), (fallback, specialized)):
        assert resolve(str(specialized_dir), recipes=order).recipe.name == "specialized_ocr"
        assert resolve(str(generic_dir), recipes=order).recipe.name == "generic_vlm"


def test_matches_config_only_runs_for_matching_architecture_with_isolated_dict_copy(tmp_path):
    seen_types: list[type] = []

    def mutating_first(cfg):
        seen_types.append(type(cfg))
        assert isinstance(cfg, dict)
        # Mutating both top-level and nested dicts must not leak to sibling recipes.
        cfg["mutated"] = True
        cfg["vision_config"]["variant"] = "corrupted"
        return False

    def inspecting_second(cfg):
        seen_types.append(type(cfg))
        assert isinstance(cfg, dict)
        assert "mutated" not in cfg
        return cfg["vision_config"]["variant"] == "v2"

    vlm_first = _make_recipe(
        "vlm_v1",
        "vlm-v1",
        "SharedVlmForConditionalGeneration",
        matches_config=mutating_first,
    )
    vlm_second = _make_recipe(
        "vlm_v2",
        "vlm-v2",
        "SharedVlmForConditionalGeneration",
        matches_config=inspecting_second,
    )
    other = _make_recipe("other_lm", "other-lm", "OtherForCausalLM")

    other_dir = _write_checkpoint(tmp_path / "other", {"architectures": ["OtherForCausalLM"]})
    assert resolve(str(other_dir), recipes=(vlm_first, vlm_second, other)).recipe.name == "other_lm"
    assert seen_types == []

    vlm_dir = _write_checkpoint(
        tmp_path / "vlm",
        {
            "architectures": ["SharedVlmForConditionalGeneration"],
            "vision_config": {"variant": "v2"},
        },
    )
    assert resolve(str(vlm_dir), recipes=(vlm_first, vlm_second, other)).recipe.name == "vlm_v2"
    assert seen_types == [dict, dict]


def test_matches_config_lookup_and_type_errors_surface_as_usage_error(tmp_path):
    key_err_recipe = _make_recipe(
        "strict_key",
        "strict-key",
        "SharedArch",
        matches_config=lambda cfg: cfg["vision_config"]["variant"] == "v2",
    )
    type_err_recipe = _make_recipe(
        "strict_type",
        "strict-type",
        "SharedArch",
        matches_config=lambda cfg: len(cfg.get("vision_config")) > 0,  # type: ignore[arg-type]
    )
    fallback = _make_recipe("fallback", "fallback", "SharedArch")

    missing_nested_dir = _write_checkpoint(
        tmp_path / "missing_nested",
        {"architectures": ["SharedArch"]},
    )
    with pytest.raises(UsageError, match="strict_key.*matches_config failed"):
        resolve(str(missing_nested_dir), recipes=(key_err_recipe, fallback))

    with pytest.raises(UsageError, match="strict_type.*matches_config failed"):
        resolve(str(missing_nested_dir), recipes=(type_err_recipe, fallback))


def test_matches_config_rejects_unmatched_config_and_skips_model_index_checkpoints(tmp_path):
    vlm_a = _make_recipe(
        "vlm_a",
        "vlm-a",
        "SharedArch",
        matches_config=lambda cfg: cfg.get("variant") == "a",
    )
    vlm_b = _make_recipe(
        "vlm_b",
        "vlm-b",
        "SharedArch",
        matches_config=lambda cfg: cfg.get("variant") == "b",
    )

    unmatched_dir = _write_checkpoint(
        tmp_path / "unmatched",
        {"architectures": ["SharedArch"], "variant": "c"},
    )
    with pytest.raises(UsageError, match="no recipe supports architecture"):
        resolve(str(unmatched_dir), recipes=(vlm_a, vlm_b))

    # A Diffusers checkpoint described only by model_index.json does not match a recipe
    # gated by a config.json predicate, and falls through to an unpredicated recipe.
    diffusers_predicated = _make_recipe(
        "diffusers_pred",
        "diffusers-pred",
        "DemoPipeline",
        matches_config=lambda cfg: True,
    )
    diffusers_plain = _make_recipe("diffusers_plain", "diffusers-plain", "DemoPipeline")
    diffusers_dir = tmp_path / "diffusers"
    diffusers_dir.mkdir()
    (diffusers_dir / "model_index.json").write_text(json.dumps({"_class_name": "DemoPipeline"}))
    (diffusers_dir / "diffusion_pytorch_model.safetensors").write_bytes(b"\x01" * 64)

    assert resolve(
        str(diffusers_dir),
        recipes=(diffusers_predicated, diffusers_plain),
    ).recipe.name == "diffusers_plain"
