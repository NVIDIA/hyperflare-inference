# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Declared runtime buffer overlays in the prepared model contract."""

from google.protobuf import json_format
import pytest

from ignition.preparation import contract as c
from ignition.preparation import runtime_core_pb2 as pb


def test_core_overlay_round_trips_through_protobuf():
    spec = c.core_overlay(
        "adapter",
        buffer="overlay.adapter",
        nbytes=128,
        offset=0,
        required_metadata={"format": "adapter-v1"},
        tensors=(
            c.overlay_tensor(
                "layers.0.basis",
                offset=16,
                dtype="F32",
                shape=(3, 4),
                optional=True,
                finite_only=True,
                pad_leading_dim=True,
            ),
            c.overlay_tensor(
                "layers.0.read_basis",
                offset=64,
                dtype="F32",
                shape=(3, 4),
                optional=True,
                finite_only=True,
                pad_leading_dim=True,
                fallback_key="layers.0.basis",
            ),
            c.overlay_tensor(
                "layers.0.temp",
                offset=112,
                dtype="F32",
                shape=(),
                optional=True,
                finite_only=True,
                default_f32=1.0,
            ),
        ),
        metadata_scalars=(
            c.overlay_metadata_scalar(
                "mode",
                offset=0,
                choices={"soft": 0.0, "hard": 1.0},
                default_value=0.0,
            ),
        ),
    )
    message = json_format.ParseDict(spec, pb.CoreOverlay())
    decoded = pb.CoreOverlay.FromString(message.SerializeToString())
    assert decoded.name == "adapter"
    assert decoded.buffer == "overlay.adapter"
    assert decoded.nbytes == 128
    assert len(decoded.required_metadata) == 1
    assert decoded.required_metadata[0].key == "format"
    assert decoded.required_metadata[0].value == "adapter-v1"
    assert len(decoded.tensors) == 3
    assert decoded.tensors[0].nbytes == 48
    assert decoded.tensors[0].pad_leading_dim is True
    assert decoded.tensors[1].fallback_key == "layers.0.basis"
    assert decoded.tensors[2].default_f32 == pytest.approx(1.0)
    assert len(decoded.metadata_scalars) == 1
    assert decoded.metadata_scalars[0].default_value == pytest.approx(0.0)


def test_core_overlay_helpers_reject_invalid_arguments():
    with pytest.raises(ValueError, match="unsupported dtype"):
        c.overlay_tensor("w", offset=0, dtype="F64", shape=(4,))
    with pytest.raises(ValueError, match="at least one choice"):
        c.overlay_metadata_scalar("mode", offset=0, choices={})
    with pytest.raises(ValueError, match="nonempty unique"):
        c.overlay_metadata_scalar("mode", offset=0, choices={"": 0.0})
    with pytest.raises(ValueError, match="4-byte aligned"):
        c.overlay_metadata_scalar("mode", offset=2, choices={"a": 0.0})
    with pytest.raises(ValueError, match="positive"):
        c.core_overlay("adapter", buffer="overlay.adapter", nbytes=0)
    with pytest.raises(ValueError, match="ASCII"):
        c.core_overlay("bad name", buffer="overlay.adapter", nbytes=16,
                       tensors=(c.overlay_tensor("w", offset=0, dtype="F32", shape=(4,)),))
