# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Validate Gemma 4 core image wire schema, protobuf encoding, and spec hooks."""

import json
from pathlib import Path

from google.protobuf import json_format
import pytest

from ignition.preparation import runtime_core_pb2 as p
from ignition.preparation.frontend import (
    IMAGE_PROFILES,
    ImageProcessorSpec,
    image_settings,
    prepare_frontend,
)


_BASE_PAYLOAD = {
    "patch_size": 16,
    "pooling_kernel_size": 3,
    "max_soft_tokens": 280,
    "image_token": "<|image|>",
    "start_token": "<|image>",
    "end_token": "<image|>",
}


def test_gemma4_profile_validates_wire_payload():
    assert "gemma4" in IMAGE_PROFILES
    spec = ImageProcessorSpec(profile="gemma4", extract=lambda image, model: dict(_BASE_PAYLOAD))
    assert image_settings({}, {}, spec) == {"gemma4": _BASE_PAYLOAD}

    # Missing or extra payload keys fail.
    for bad in (
        {k: v for k, v in _BASE_PAYLOAD.items() if k != "end_token"},
        {**_BASE_PAYLOAD, "extra": 1},
    ):
        with pytest.raises(ValueError, match="unsupported gemma4 image payload fields"):
            image_settings({}, {}, ImageProcessorSpec(profile="gemma4", extract=lambda i, m, payload=bad: payload))

    # Numeric bounds and bool rejection.
    for key, bad_value in (
        ("patch_size", 0),
        ("patch_size", 65),
        ("patch_size", True),
        ("pooling_kernel_size", 0),
        ("pooling_kernel_size", 17),
        ("pooling_kernel_size", False),
        ("max_soft_tokens", 300),
        ("max_soft_tokens", True),
    ):
        bad = {**_BASE_PAYLOAD, key: bad_value}
        with pytest.raises(ValueError, match=key):
            image_settings({}, {}, ImageProcessorSpec(profile="gemma4", extract=lambda i, m, payload=bad: payload))

    # Empty, non-string, and duplicate envelope tokens fail.
    for key, bad_value in (
        ("image_token", ""),
        ("start_token", 123),
        ("end_token", None),
    ):
        bad = {**_BASE_PAYLOAD, key: bad_value}
        with pytest.raises(ValueError, match=key):
            image_settings({}, {}, ImageProcessorSpec(profile="gemma4", extract=lambda i, m, payload=bad: payload))

    dup = {**_BASE_PAYLOAD, "end_token": "<|image>"}
    with pytest.raises(ValueError, match="distinct"):
        image_settings({}, {}, ImageProcessorSpec(profile="gemma4", extract=lambda i, m, payload=dup: payload))


def test_prepare_frontend_gemma4_default_preprocessor_and_wire_profile(tmp_path):
    (tmp_path / "tokenizer_config.json").write_text(json.dumps({"eos_token": "<eos>"}))
    (tmp_path / "config.json").write_text(
        json.dumps({"model_type": "gemma4", "vision_config": {"model_type": "gemma4_vision", "patch_size": 16}})
    )
    (tmp_path / "processor_config.json").write_text(
        json.dumps(
            {
                "processor_class": "Gemma4Processor",
                "image_processor": {"patch_size": 16, "pooling_kernel_size": 3, "max_soft_tokens": 280},
            }
        )
    )
    spec = ImageProcessorSpec(
        profile="gemma4",
        label="Gemma 4",
        processor_fields={"processor_class": "Gemma4Processor"},
        image_processor_key="image_processor",
        image_processor_fields={"patch_size": 16, "pooling_kernel_size": 3},
        model_types=("gemma4",),
        vision_fields={"model_type": "gemma4_vision", "patch_size": 16},
        default_preprocessor="processor_config.json",
        extract=lambda image, model: {
            "patch_size": image["patch_size"],
            "pooling_kernel_size": image["pooling_kernel_size"],
            "max_soft_tokens": image["max_soft_tokens"],
            "image_token": "<|image|>",
            "start_token": "<|image>",
            "end_token": "<image|>",
        },
    )
    prepared = prepare_frontend(tmp_path, eos_token_ids=[1], image_spec=spec)
    assert prepared["image"] == {"gemma4": _BASE_PAYLOAD}

    (tmp_path / "processor_config.json").unlink()
    with pytest.raises(FileNotFoundError):
        prepare_frontend(tmp_path, eos_token_ids=[1], image_spec=spec)


def test_checked_in_gemma4_fixture_and_proto_roundtrip():
    fixture_path = Path(__file__).resolve().parents[1] / "frontend" / "gemma4_images.json"
    fixture = json.loads(fixture_path.read_text())
    spec = ImageProcessorSpec(
        profile="gemma4",
        label="Gemma 4",
        processor_fields={"processor_class": "Gemma4Processor"},
        image_processor_key="image_processor",
        image_processor_fields={
            "image_processor_type": "Gemma4ImageProcessor",
            "patch_size": 16,
            "pooling_kernel_size": 3,
            "do_resize": True,
            "do_rescale": True,
            "do_normalize": False,
        },
        model_types=("gemma4",),
        vision_fields={"model_type": "gemma4_vision", "patch_size": 16, "pooling_kernel_size": 3},
        extract=lambda image, model: {
            "patch_size": image["patch_size"],
            "pooling_kernel_size": image["pooling_kernel_size"],
            "max_soft_tokens": image["max_soft_tokens"],
            "image_token": "<|image|>",
            "start_token": "<|image>",
            "end_token": "<image|>",
        },
    )
    resolved = image_settings(fixture["processor"], fixture["model"], spec)
    assert resolved == {"gemma4": _BASE_PAYLOAD}

    wire = json_format.ParseDict(resolved, p.ImageSettings())
    decoded = p.ImageSettings()
    decoded.ParseFromString(wire.SerializeToString())
    assert decoded.WhichOneof("profile") == "gemma4"
    assert decoded.gemma4.patch_size == 16
    assert decoded.gemma4.pooling_kernel_size == 3
    assert decoded.gemma4.max_soft_tokens == 280
    assert decoded.gemma4.image_token == "<|image|>"
    assert decoded.gemma4.start_token == "<|image>"
    assert decoded.gemma4.end_token == "<image|>"
