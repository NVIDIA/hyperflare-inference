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
        "deepseek4", "qwen", "mimo", "area_budget", "max_side_patch_merge",
        "nemotron_parse",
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


def test_nemotron_parse_profile_and_protobuf_roundtrip():
    from google.protobuf import json_format
    from ignition.preparation import runtime_core_pb2 as p

    assert p.NEMOTRON_PARSE_IMAGE_PREPARATION == 13
    assert p.NEMOTRON_PARSE_IMAGE_LAYOUT == 12

    spec = ImageProcessorSpec(profile="nemotron_parse", requires_preprocessor=False)
    resolved = image_settings({}, {}, spec)
    assert resolved == {"nemotron_parse": {}}

    wire = json_format.ParseDict(resolved, p.ImageSettings())
    decoded = p.ImageSettings()
    decoded.ParseFromString(wire.SerializeToString())
    assert decoded.WhichOneof("profile") == "nemotron_parse"

    bad_payload = ImageProcessorSpec(profile="nemotron_parse", extract=lambda i, m: {"extra": 1})
    with pytest.raises(ValueError, match="takes no payload fields"):
        image_settings({}, {}, bad_payload)


def test_prepare_frontend_falls_back_to_unified_processor_config(tmp_path):
    (tmp_path / "tokenizer_config.json").write_text(json.dumps({"eos_token": "<eos>"}))
    (tmp_path / "config.json").write_text(
        json.dumps({"model_type": "example_v1", "image_token_id": 100, "video_token_id": 101})
    )
    (tmp_path / "processor_config.json").write_text(
        json.dumps(
            {
                "processor_class": "ExampleProcessor",
                "image_processor": {
                    "patch_size": 16,
                    "size": {"shortest_edge": 65536, "longest_edge": 16777216},
                },
            }
        )
    )
    spec = ImageProcessorSpec(
        profile="qwen",
        processor_fields={"processor_class": "ExampleProcessor"},
        image_processor_fields={"patch_size": 16},
        size_fields={"shortest_edge": 65536, "longest_edge": 16777216},
        model_types=("example_v1",),
        extract=lambda image, model: {
            "min_pixels": image["size"]["shortest_edge"],
            "max_pixels": image["size"]["longest_edge"],
            "position_side": 48,
            "image_token_id": model["image_token_id"],
            "video_token_id": model["video_token_id"],
        },
    )

    # Falls back to processor_config.json["image_processor"] when preprocessor_config.json is absent.
    prepared = prepare_frontend(tmp_path, eos_token_ids=[1], image_spec=spec)
    assert prepared["image"] == {
        "qwen": {
            "min_pixels": 65536,
            "max_pixels": 16777216,
            "position_side": 48,
            "image_token_id": 100,
            "video_token_id": 101,
        }
    }

    # Explicit preprocessor argument never silently falls back to processor_config.json.
    with pytest.raises(FileNotFoundError):
        prepare_frontend(
            tmp_path,
            eos_token_ids=[1],
            image_spec=spec,
            preprocessor=tmp_path / "missing_preprocessor.json",
        )

    # Prefers preprocessor_config.json when both files are present.
    (tmp_path / "preprocessor_config.json").write_text(
        json.dumps(
            {
                "processor_class": "ExampleProcessor",
                "patch_size": 16,
                "size": {"shortest_edge": 65536, "longest_edge": 16777216},
            }
        )
    )
    (tmp_path / "processor_config.json").write_text(json.dumps({"processor_class": "WrongProcessor"}))
    assert prepare_frontend(tmp_path, eos_token_ids=[1], image_spec=spec)["image"]["qwen"]["position_side"] == 48

    # Missing image_processor in processor_config.json raises FileNotFoundError when fallback triggers.
    (tmp_path / "preprocessor_config.json").unlink()
    with pytest.raises(FileNotFoundError, match="no image_processor"):
        prepare_frontend(tmp_path, eos_token_ids=[1], image_spec=spec)

    # Non-object processor_config.json raises ValueError.
    (tmp_path / "processor_config.json").write_text("[]")
    with pytest.raises(ValueError, match="JSON object"):
        prepare_frontend(tmp_path, eos_token_ids=[1], image_spec=spec)
