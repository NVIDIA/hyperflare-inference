# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Validate sliced-canvas image settings and layout wire contracts."""

import json

from google.protobuf import json_format
import pytest

from ignition.preparation import contract
from ignition.preparation import runtime_core_pb2 as p
from ignition.preparation.frontend import (
    IMAGE_PROFILES,
    ImageProcessorSpec,
    PromptEncoder,
    frontend_assets,
    image_settings,
    prepare_frontend,
)

_BASE_PAYLOAD = {
    "patch_size": 14,
    "spatial_merge_size": 4,
    "scale_resolution": 448,
    "max_slice_nums": 9,
    "position_grid_size": 70,
    "image_mean": [0.5, 0.5, 0.5],
    "image_std": [0.5, 0.5, 0.5],
    "placeholder_text": "<image>./</image>",
    "image_token": "<unk>",
    "image_start_token": "<image>",
    "image_end_token": "</image>",
    "slice_start_token": "<slice>",
    "slice_end_token": "</slice>",
    "image_id_start_token": "<image_id>",
    "image_id_end_token": "</image_id>",
}


def test_sliced_canvas_profile_validates_wire_payload():
    assert "sliced_canvas" in IMAGE_PROFILES
    spec = ImageProcessorSpec(
        profile="sliced_canvas",
        extract=lambda image, model: dict(_BASE_PAYLOAD),
    )
    assert image_settings({}, {}, spec) == {"sliced_canvas": _BASE_PAYLOAD}

    no_id_payload = {
        **_BASE_PAYLOAD,
        "image_id_start_token": "",
        "image_id_end_token": "",
    }
    no_id_spec = ImageProcessorSpec(
        profile="sliced_canvas",
        extract=lambda image, model: dict(no_id_payload),
    )
    assert image_settings({}, {}, no_id_spec) == {"sliced_canvas": no_id_payload}

    for bad in (
        {k: v for k, v in _BASE_PAYLOAD.items() if k != "slice_end_token"},
        {**_BASE_PAYLOAD, "extra": 1},
    ):
        with pytest.raises(ValueError, match="unsupported sliced_canvas image payload fields"):
            image_settings(
                {},
                {},
                ImageProcessorSpec(
                    profile="sliced_canvas",
                    extract=lambda i, m, payload=bad: payload,
                ),
            )

    for key, bad_value in (
        ("patch_size", 0),
        ("patch_size", 65),
        ("patch_size", True),
        ("spatial_merge_size", 0),
        ("spatial_merge_size", 3),
        ("spatial_merge_size", False),
        ("scale_resolution", 55),
        ("scale_resolution", 16385),
        ("scale_resolution", True),
        ("max_slice_nums", 0),
        ("max_slice_nums", 17),
        ("max_slice_nums", False),
        ("position_grid_size", 0),
        ("position_grid_size", 257),
        ("position_grid_size", True),
        ("image_mean", [0.5, 0.5]),
        ("image_mean", [float("nan"), 0.5, 0.5]),
        ("image_std", [0.0, 0.5, 0.5]),
        ("image_std", [-0.1, 0.5, 0.5]),
        ("placeholder_text", ""),
        ("image_token", ""),
        ("image_start_token", ""),
        ("image_end_token", ""),
        ("slice_start_token", ""),
        ("slice_end_token", ""),
    ):
        bad = {**_BASE_PAYLOAD, key: bad_value}
        with pytest.raises(ValueError, match=key):
            image_settings(
                {},
                {},
                ImageProcessorSpec(
                    profile="sliced_canvas",
                    extract=lambda i, m, payload=bad: payload,
                ),
            )

    for bad_pair in (
        {**_BASE_PAYLOAD, "slice_end_token": "<unk>"},
        {**_BASE_PAYLOAD, "image_id_start_token": "<image>"},
        {**_BASE_PAYLOAD, "image_id_start_token": "<image_id>", "image_id_end_token": "<image_id>"},
    ):
        with pytest.raises(ValueError, match="distinct"):
            image_settings(
                {},
                {},
                ImageProcessorSpec(
                    profile="sliced_canvas",
                    extract=lambda i, m, payload=bad_pair: payload,
                ),
            )

    half_id = {**_BASE_PAYLOAD, "image_id_end_token": ""}
    with pytest.raises(ValueError, match="both be set or both be empty"):
        image_settings(
            {},
            {},
            ImageProcessorSpec(
                profile="sliced_canvas",
                extract=lambda i, m, payload=half_id: payload,
            ),
        )


def test_sliced_canvas_protobuf_roundtrip(tmp_path):
    assert p.SLICED_CANVAS_IMAGE_PREPARATION == 13
    assert p.SLICED_CANVAS_IMAGE_LAYOUT == 12

    (tmp_path / "tokenizer.json").write_text("{}")
    (tmp_path / "tokenizer_config.json").write_text(json.dumps({"eos_token": "<|im_end|>"}))
    (tmp_path / "chat_template.jinja").write_text("{%- mark -%}{{ messages[0].content }}")
    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "model_type": "minicpmo",
                "vision_config": {
                    "patch_size": 14,
                    "image_size": 980,
                },
            }
        )
    )
    (tmp_path / "preprocessor_config.json").write_text(
        json.dumps(
            {
                "patch_size": 14,
                "scale_resolution": 448,
                "max_slice_nums": 9,
                "use_image_id": True,
                "norm_mean": [0.5, 0.5, 0.5],
                "norm_std": [0.5, 0.5, 0.5],
                "unk": "<unk>",
                "im_start": "<image>",
                "im_end": "</image>",
                "slice_start": "<slice>",
                "slice_end": "</slice>",
                "im_id_start": "<image_id>",
                "im_id_end": "</image_id>",
            }
        )
    )
    spec = ImageProcessorSpec(
        profile="sliced_canvas",
        label="sliced canvas",
        extract=lambda image, model: {
            "patch_size": image["patch_size"],
            "spatial_merge_size": 4,
            "scale_resolution": image["scale_resolution"],
            "max_slice_nums": image["max_slice_nums"],
            "position_grid_size": model["vision_config"]["image_size"] // image["patch_size"],
            "image_mean": image["norm_mean"],
            "image_std": image["norm_std"],
            "placeholder_text": "<image>./</image>",
            "image_token": image["unk"],
            "image_start_token": image["im_start"],
            "image_end_token": image["im_end"],
            "slice_start_token": image["slice_start"],
            "slice_end_token": image["slice_end"],
            "image_id_start_token": image["im_id_start"] if image["use_image_id"] else "",
            "image_id_end_token": image["im_id_end"] if image["use_image_id"] else "",
        },
    )

    prepared = prepare_frontend(
        tmp_path,
        eos_token_ids=[248046],
        image_spec=spec,
        prompt_encoder=PromptEncoder.PROMPT_JINJA,
    )
    assert prepared["image"] == {"sliced_canvas": _BASE_PAYLOAD}
    assert set(frontend_assets(tmp_path, prompt_encoder=PromptEncoder.PROMPT_JINJA)) == {
        "tokenizer",
        "chat_template",
    }

    proto = json_format.ParseDict(prepared, p.FrontendSettings())
    decoded = p.FrontendSettings()
    decoded.ParseFromString(proto.SerializeToString())
    assert decoded.image.WhichOneof("profile") == "sliced_canvas"
    cfg = decoded.image.sliced_canvas
    assert cfg.patch_size == 14
    assert cfg.spatial_merge_size == 4
    assert cfg.scale_resolution == 448
    assert cfg.max_slice_nums == 9
    assert cfg.position_grid_size == 70
    assert list(cfg.image_mean) == pytest.approx([0.5, 0.5, 0.5])
    assert list(cfg.image_std) == pytest.approx([0.5, 0.5, 0.5])
    assert cfg.placeholder_text == "<image>./</image>"
    assert cfg.image_token == "<unk>"
    assert cfg.image_start_token == "<image>"
    assert cfg.image_end_token == "</image>"
    assert cfg.slice_start_token == "<slice>"
    assert cfg.slice_end_token == "</slice>"
    assert cfg.image_id_start_token == "<image_id>"
    assert cfg.image_id_end_token == "</image_id>"

    fc_dict = contract.frontend(
        tools=p.QWEN_CODER,
        reasoning_open="<think>",
        reasoning_close="</think>",
        assistant_marker="<|im_start|>assistant",
        message_end_markers=("<|im_end|>", "<|endoftext|>", "<|tts_eos|>"),
        prefix_boundary=None,
        image_tokens={"feature_token": 248077},
        image_preparation=p.SLICED_CANVAS_IMAGE_PREPARATION,
        image_layout=p.SLICED_CANVAS_IMAGE_LAYOUT,
    )
    fc_proto = json_format.ParseDict(fc_dict, p.FrontendContract())
    fc_decoded = p.FrontendContract()
    fc_decoded.ParseFromString(fc_proto.SerializeToString())
    assert fc_decoded.image_preparation == p.SLICED_CANVAS_IMAGE_PREPARATION
    assert fc_decoded.image_layout == p.SLICED_CANVAS_IMAGE_LAYOUT
    assert fc_decoded.image_tokens.feature_token == 248077


def test_xml_function_elements_frontend_contract_roundtrip_and_delimiter_rejection():
    assert p.XML_FUNCTION_ELEMENTS == 11
    fc_dict = contract.frontend(
        tools=p.XML_FUNCTION_ELEMENTS,
        reasoning_open="<think>",
        reasoning_close="</think>",
        terminal_markers=("<function",),
        assistant_marker="<|im_start|>assistant",
        message_end_markers=("<|im_end|>",),
        prefix_boundary=None,
    )
    fc_proto = json_format.ParseDict(fc_dict, p.FrontendContract())
    fc_decoded = p.FrontendContract()
    fc_decoded.ParseFromString(fc_proto.SerializeToString())
    assert fc_decoded.tools.kind == p.XML_FUNCTION_ELEMENTS
    assert list(fc_decoded.reasoning.terminal_markers) == ["<function"]

    for kwarg in (
        {"tool_open": "<function"},
        {"tool_close": "</function>"},
        {"args_marker": "<param"},
        {"call_id_marker": "id="},
        {"terminal_markers": ("<tool_call>",)},
    ):
        with pytest.raises(ValueError):
            contract.frontend(
                tools=p.XML_FUNCTION_ELEMENTS,
                reasoning_open="<think>",
                reasoning_close="</think>",
                assistant_marker="<|im_start|>assistant",
                message_end_markers=("<|im_end|>",),
                prefix_boundary=None,
                **kwarg,
            )
    with pytest.raises(ValueError):
        contract.frontend(
            tools=None,
            reasoning_open="<think>",
            reasoning_close="</think>",
            terminal_markers=("<function",),
            assistant_marker="<|im_start|>assistant",
            message_end_markers=("<|im_end|>",),
            prefix_boundary=None,
        )
