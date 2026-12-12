# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for ragged-dominant packed terminal-prefill shape cover."""

from ignition.components.capacity import (
    RAGGED_PACKED_PREFILL_COVER,
    ragged_packed_prefill_shapes,
)


def test_ragged_packed_prefill_shapes_satisfy_helios_geometry_and_cover_512_multiples():
    shapes = ragged_packed_prefill_shapes(32, 4096)
    assert shapes == RAGGED_PACKED_PREFILL_COVER
    assert len(shapes) == 4
    for batch, width, packed in shapes:
        assert 2 <= batch <= 32
        assert 0 < width <= packed <= 4096
        assert batch <= packed <= batch * width
        assert packed >= 64 and packed % 64 == 0

    # Exact 100% packing for 2x512, 3x512, 4x512, and 8x512 prompt bursts.
    for count in (2, 3, 4, 8):
        total = count * 512
        assert any(b >= count and w >= 512 and p == total for b, w, p in shapes)

    # Ragged prompts up to 2048 tokens fit without B=1 serial fallback.
    assert any(b >= 2 and w >= 2048 and p == 4096 for b, w, p in shapes)


def test_ragged_packed_prefill_shapes_respect_limits_and_validate_inputs():
    assert ragged_packed_prefill_shapes(1, 4096) == ()
    assert ragged_packed_prefill_shapes(4, 2048) == ((4, 1024, 1024),)
    assert ragged_packed_prefill_shapes(32, 2048, max_request_capacity=8) == (
        (4, 1024, 1024),
        (8, 1536, 1536),
        (8, 2048, 2048),
    )
    for bad in ((0, 4096), (8, 32), (8, 100)):
        try:
            ragged_packed_prefill_shapes(bad[0], bad[1])
        except ValueError:
            pass
        else:
            raise AssertionError(f"expected ValueError for {bad}")
