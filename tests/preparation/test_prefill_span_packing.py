# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for PREFILL_SPAN_LEFT / PREFILL_SPAN_RIGHT wire tags and direct stubbing."""

from types import SimpleNamespace
import numpy as np

from ignition.direct.packing import pack
from ignition.direct.scheduler import Request
from ignition.preparation import runtime_core_pb2 as pb


def _decode(uploads, name: str) -> list[int]:
    for buf, offset, raw in uploads:
        if buf == name:
            assert offset == 0
            return np.frombuffer(raw, dtype=np.int32).tolist()
    raise AssertionError(f"missing upload for {name}")


def test_prefill_span_wire_tags_and_direct_zero_stubbing():
    assert pb.PREFILL_SPAN_LEFT == 55
    assert pb.PREFILL_SPAN_RIGHT == 56

    tokens = 6
    request = Request(ident=1, prompt=list(range(tokens)), max_new_tokens=1, sampling=SimpleNamespace())
    request.slot = 0
    request.generation = 1
    request.pages = [0]
    lane = SimpleNamespace(request=request, start=0, tokens=tokens)
    step = SimpleNamespace(kind="prefill", lanes=[lane], graph="prefill_1")
    layout = SimpleNamespace(
        bindings={
            "prefill_1": [
                {"buffer": "span_left", "source": pb.PREFILL_SPAN_LEFT, "indexing": pb.PACKED_TOKEN, "value_offset": 0},
                {"buffer": "span_right", "source": pb.PREFILL_SPAN_RIGHT, "indexing": pb.PACKED_TOKEN, "value_offset": 0},
                {"buffer": "img_left", "source": pb.IMAGE_LEFT_CONTEXT, "indexing": pb.PACKED_TOKEN, "value_offset": 0},
                {"buffer": "img_right", "source": pb.IMAGE_RIGHT_CONTEXT, "indexing": pb.PACKED_TOKEN, "value_offset": 0},
            ]
        },
        buffer_specs={
            "span_left": (np.int32, (tokens,)),
            "span_right": (np.int32, (tokens,)),
            "img_left": (np.int32, (tokens,)),
            "img_right": (np.int32, (tokens,)),
        },
        capacity=1,
        page_views={},
        eos=[],
        execution_rows=1,
        state_row=lambda slot: slot,
        snapshot_row=lambda snap: 0,
    )
    uploads = pack(layout, step)
    assert _decode(uploads, "span_left") == [0] * tokens
    assert _decode(uploads, "span_right") == [0] * tokens
    assert _decode(uploads, "img_left") == [0] * tokens
    assert _decode(uploads, "img_right") == [0] * tokens
