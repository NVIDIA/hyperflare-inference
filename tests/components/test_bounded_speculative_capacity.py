# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for bounded speculative verification token capacity."""

from ignition.components.capacity import (
    bounded_speculative_token_capacity,
    packed_speculative_shapes,
)


def test_bounded_speculative_token_capacity_preserves_low_c_and_caps_high_c():
    # Low concurrency retains full width (W = 8).
    assert bounded_speculative_token_capacity(1, 8, max_tokens=96) == 8
    assert bounded_speculative_token_capacity(4, 8, max_tokens=96) == 32
    assert bounded_speculative_token_capacity(8, 8, max_tokens=96) == 64
    # High concurrency (C = 16, 32) caps total verified tokens at 96.
    assert bounded_speculative_token_capacity(16, 8, max_tokens=96) == 96
    assert bounded_speculative_token_capacity(32, 8, max_tokens=96) == 96

    shapes = packed_speculative_shapes(32, 8, token_capacity=96)
    max_by_batch = {}
    for batch, tokens in shapes:
        max_by_batch[batch] = max(max_by_batch.get(batch, 0), tokens)
    assert max_by_batch[1] == 8
    assert max_by_batch[4] == 32
    assert max_by_batch[8] == 64
    assert max_by_batch[16] == 96
    assert max_by_batch[32] == 96


def test_bounded_speculative_token_capacity_validates_inputs():
    for args in ((32, 0, 96), (32, 8, 4), (32, True, 96), (32, 8, True)):
        try:
            bounded_speculative_token_capacity(args[0], args[1], max_tokens=args[2])
        except ValueError:
            pass
        else:
            raise AssertionError(f"expected ValueError for {args}")
