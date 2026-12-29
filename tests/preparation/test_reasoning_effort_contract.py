# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Declared reasoning-effort vocabulary in the prepared frontend contract."""

from google.protobuf import json_format
import pytest

from ignition.preparation import contract as c
from ignition.preparation import runtime_core_pb2 as pb


def test_frontend_omits_an_undeclared_effort_vocabulary():
    frontend = c.frontend(tools=None, assistant_marker="", message_end_markers=(), prefix_boundary=None)
    assert "reasoning_effort" not in frontend
    assert not pb.FrontendContract.FromString(
        json_format.ParseDict(frontend, pb.FrontendContract()).SerializeToString()).HasField("reasoning_effort")


@pytest.mark.parametrize("values, default", [
    (["low", "high", "max"], "high"),
    (["low"], ""),
])
def test_reasoning_effort_vocabulary_round_trips(values, default):
    frontend = c.frontend(
        tools=None, assistant_marker="", message_end_markers=(), prefix_boundary=None,
        reasoning_effort=values, default_reasoning_effort=default,
    )
    message = json_format.ParseDict(frontend, pb.FrontendContract())
    declared = pb.FrontendContract.FromString(message.SerializeToString()).reasoning_effort
    assert list(declared.values) == values
    assert declared.default_value == default


@pytest.mark.parametrize("values, default, message", [
    (["low", ""], "low", "nonempty strings"),
    (["low", "low"], "low", "unique"),
    (["low", 3], "low", "nonempty strings"),
    (["low", "high"], "max", "default must appear"),
])
def test_reasoning_effort_vocabulary_rejects_invalid_declarations(values, default, message):
    with pytest.raises(ValueError, match=message):
        c.frontend(
            tools=None, assistant_marker="", message_end_markers=(), prefix_boundary=None,
            reasoning_effort=values, default_reasoning_effort=default,
        )


def test_enum_values_requires_at_least_one_value():
    with pytest.raises(ValueError, match="nonempty and unique"):
        c.enum_values("reasoning_effort", [], "")
    assert c.enum_values("reasoning_effort", ["low"], "low") == {"values": ["low"], "default_value": "low"}
