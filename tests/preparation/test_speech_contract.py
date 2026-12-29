# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Speech output limits in the prepared frontend contract."""

from google.protobuf import json_format
import pytest

from ignition.preparation import contract as c
from ignition.preparation import runtime_core_pb2 as pb


def test_speech_frontend_omitted_limits_preserve_wire_encoding():
    speech = c.speech_frontend(languages=["en"], default_language="en", supports_instructions=True)
    legacy = b"\x0a\x02en\x12\x02en\x18\x01"
    assert pb.SpeechFrontend(**speech).SerializeToString() == legacy
    decoded = pb.SpeechFrontend.FromString(legacy)
    assert decoded.default_max_tokens_per_input_token == decoded.default_max_tokens_offset == 0


@pytest.mark.parametrize("rate, offset", [(10, 128), (0, 64), (1, 0), (2**32 - 1, 2**32 - 1)])
def test_speech_output_limit_round_trip(rate, offset):
    frontend = c.frontend(
        tools=None, assistant_marker="", message_end_markers=(), prefix_boundary=None,
        speech=c.speech_frontend(default_max_tokens_per_input_token=rate, default_max_tokens_offset=offset),
    )
    message = json_format.ParseDict(frontend, pb.FrontendContract())
    speech = pb.FrontendContract.FromString(message.SerializeToString()).speech
    assert speech.default_max_tokens_per_input_token == rate
    assert speech.default_max_tokens_offset == offset


@pytest.mark.parametrize("field", ["default_max_tokens_per_input_token", "default_max_tokens_offset"])
@pytest.mark.parametrize("value", [False, True, -1, 2**32, 1.0, "1", None])
def test_speech_output_limit_requires_uint32(field, value):
    with pytest.raises(ValueError, match=field):
        c.speech_frontend(**{field: value})
