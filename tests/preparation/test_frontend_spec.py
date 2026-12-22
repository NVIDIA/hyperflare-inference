# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Recipe-owned ImageProcessorSpec contracts and Helios ImageSettings wire validation."""

import json
import pytest

from ignition.preparation.frontend import (
    IMAGE_PROFILES,
    ImageProcessorSpec,
    PromptEncoder,
    image_settings,
    prepare_frontend,
)


def test_image_processor_spec_validates_fields_and_extracts_payload():
    spec = ImageProcessorSpec(
        profile="qwen",
        label="",
        processor_fields={"processor_class": "ExampleProcessor"},
        image_processor_fields={"patch_size": 16},
        image_processor_optional_fields={"do_resize": True},
        size_fields={"shortest_edge": 65536, "longest_edge": 16777216},
        model_types=("example_v1",),
        vision_fields={"patch_size": 16},
        extract=lambda image, model: {
            "min_pixels": 65536,
            "max_pixels": 16777216,
            "position_side": 48,
            "image_token_id": model["image_token_id"],
            "video_token_id": model["video_token_id"],
        },
    )
    processor = {
        "processor_class": "ExampleProcessor",
        "patch_size": 16,
        "size": {"shortest_edge": 65536, "longest_edge": 16777216},
    }
    model = {
        "model_type": "example_v1",
        "image_token_id": 100,
        "video_token_id": 101,
        "vision_config": {"patch_size": 16},
    }
    assert image_settings(processor, model, spec) == {
        "qwen": {
            "min_pixels": 65536,
            "max_pixels": 16777216,
            "position_side": 48,
            "image_token_id": 100,
            "video_token_id": 101,
        }
    }
    with pytest.raises(ValueError, match="model_type"):
        image_settings(processor, {**model, "model_type": "other"}, spec)
    with pytest.raises(ValueError, match="do_resize"):
        image_settings({**processor, "do_resize": False}, model, spec)
    with pytest.raises(TypeError, match="ImageProcessorSpec"):
        image_settings(processor, model, "qwen")


def test_prepare_frontend_uses_spec_default_preprocessor_and_rejects_raw_strings(tmp_path):
    (tmp_path / "tokenizer_config.json").write_text(json.dumps({"eos_token": "<eos>"}))
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "grid_model", "vision_config": {"patch": 20}}))
    (tmp_path / "processor_config.json").write_text(json.dumps({
        "processor_class": "GridProcessor",
        "image_processor": {"size": {"height": 40, "width": 40}},
    }))
    spec = ImageProcessorSpec(
        profile="padded_grid",
        label="padded-grid",
        processor_fields={"processor_class": "GridProcessor"},
        image_processor_key="image_processor",
        image_processor_fields={"size": {"height": 40, "width": 40}},
        image_processor_exact_keys=True,
        model_types=("grid_model",),
        vision_fields={"patch": 20},
        default_preprocessor="processor_config.json",
    )
    result = prepare_frontend(tmp_path, eos_token_ids=[7], image_spec=spec)
    assert result["image"] == {"padded_grid": {}}
    with pytest.raises(TypeError, match="ImageProcessorSpec"):
        prepare_frontend(tmp_path, eos_token_ids=[7], image_spec="padded_grid")
    with pytest.raises(ValueError, match="differs from the prompt encoder"):
        prepare_frontend(tmp_path, eos_token_ids=[7], prompt_encoder=PromptEncoder.DEEPSEEK_V4, image_spec=spec)


def test_image_processor_spec_rejects_unknown_profile_and_invalid_mimo_payload():
    with pytest.raises(ValueError, match="unsupported image preprocessing profile"):
        ImageProcessorSpec(profile="unknown_profile")
    assert {
        "padded_grid", "glm", "radio", "moonvit", "deepseek_row_major",
        "deepseek4", "qwen", "mimo", "area_budget", "max_side_patch_merge", "lanczos_patch_merge",
    } == IMAGE_PROFILES
    bad_mimo = ImageProcessorSpec(
        profile="mimo",
        extract=lambda image, model: {
            "min_pixels": 100,
            "max_pixels": 50,
            "image_mean": [0.5, 0.5, 0.5],
            "image_std": [0.5, 0.5, 0.5],
        },
    )
    with pytest.raises(ValueError, match="resize area"):
        image_settings({}, {}, bad_mimo)


def lanczos_payload():
    return {"max_image_tokens": 4096, "image_mean": [0.5] * 3, "image_std": [0.5] * 3,
            "image_token": "<|patch|>", "start_token": "<|image_start|>", "end_token": "<|image_end|>"}


def test_lanczos_profile_round_trips_the_distinct_wire_profile():
    from google.protobuf.json_format import ParseDict
    from ignition.preparation import runtime_core_pb2 as wire

    payload = lanczos_payload()
    settings = image_settings({}, {}, ImageProcessorSpec(
        profile="lanczos_patch_merge", extract=lambda image, model: payload))
    assert settings == {"lanczos_patch_merge": payload}
    encoded = ParseDict(settings, wire.ImageSettings()).SerializeToString()
    decoded = wire.ImageSettings.FromString(encoded)
    assert decoded.WhichOneof("profile") == "lanczos_patch_merge"
    assert decoded.lanczos_patch_merge.max_image_tokens == 4096
    assert wire.PATCH_MERGE_IMAGE_PREPARATION == 9
    assert wire.LANCZOS_PATCH_MERGE_IMAGE_PREPARATION == 14


@pytest.mark.parametrize("key,value", [
    ("max_image_tokens", 0), ("max_image_tokens", True), ("max_image_tokens", 2**64),
    ("max_image_tokens", 2**64 - 1), ("image_mean", [2**2000] * 3),
    ("image_mean", [float("nan")] * 3), ("image_mean", [1e39] * 3),
    ("image_mean", [1e38] * 3), ("image_std", [0.0] * 3),
    ("image_std", [1e-50] * 3), ("image_std", [1e-39] * 3),
    ("start_token", ""), ("image_token", "<|image_end|>"), ("unknown", 1),
])
def test_lanczos_profile_rejects_invalid_preparation_metadata(key, value):
    payload = {**lanczos_payload(), key: value}
    spec = ImageProcessorSpec(profile="lanczos_patch_merge", extract=lambda image, model: payload)
    with pytest.raises(ValueError):
        image_settings({}, {}, spec)
