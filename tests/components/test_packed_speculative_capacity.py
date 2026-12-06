# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Packed catalogs cover canonical tile-aligned row budgets and refine monotonically."""

import pytest

from ignition.components.capacity import (
    batch_capacities,
    default_packed_graph_budget,
    packed_speculative_shapes,
    sparse_speculative_widths,
)


@pytest.mark.parametrize("concurrency", [1, 3, 8, 32, 64])
@pytest.mark.parametrize("width", [2, 6, 8])
@pytest.mark.parametrize("capacity", [8, 31, 128, 512])
def test_catalog_covers_capacity_bounds_without_exceeding_row_budget(concurrency, width, capacity):
    shapes = packed_speculative_shapes(concurrency, width, capacity)
    assert len(shapes) == len(set(shapes)) == default_packed_graph_budget(concurrency, width, capacity)
    for batch in batch_capacities(concurrency):
        physical = [tokens for b, tokens in shapes if b == batch]
        upper = min(capacity, batch * width)
        if batch < upper:
            assert physical
            assert physical[-1] == upper
            assert all(batch < tokens <= upper for tokens in physical)
            for lo, hi in zip(physical, physical[1:]):
                assert hi <= lo * 2
        else:
            assert not physical
    assert (1, width) in shapes


@pytest.mark.parametrize("width,expected_count,expected_by_batch", [
    (6, 21, {
        1: [2, 4, 6],
        2: [4, 8, 12],
        4: [6, 12, 24],
        6: [12, 24, 36],
        8: [12, 24, 48],
        16: [24, 48, 96],
        32: [48, 96, 128],
    }),
    (8, 24, {
        1: [2, 4, 8],
        2: [4, 8, 16],
        4: [6, 12, 24, 32],
        6: [12, 24, 48],
        8: [12, 24, 48, 64],
        16: [24, 48, 96, 128],
        32: [48, 96, 128],
    }),
])
def test_default_canonical_ladder_matches_tile_aligned_buckets(width, expected_count, expected_by_batch):
    assert batch_capacities(32) == (1, 2, 4, 6, 8, 16, 32)
    shapes = packed_speculative_shapes(32, width, 128)
    assert len(shapes) == expected_count
    by_batch: dict[int, list[int]] = {}
    for batch, tokens in shapes:
        by_batch.setdefault(batch, []).append(tokens)
    assert by_batch == expected_by_batch


def test_offload_capacity_32_produces_compact_canonical_catalog():
    shapes = packed_speculative_shapes(32, 6, 32)
    by_batch: dict[int, list[int]] = {}
    for batch, tokens in shapes:
        by_batch.setdefault(batch, []).append(tokens)
    assert by_batch == {
        1: [2, 4, 6],
        2: [4, 8, 12],
        4: [6, 12, 24],
        6: [12, 24, 32],
        8: [12, 24, 32],
        16: [24, 32],
    }
    assert len(shapes) == 17


def test_explicit_budgets_refine_strictly_monotonically_through_canonical_base():
    previous = packed_speculative_shapes(32, 6, 128, 14)
    assert len(previous) == 14
    for budget in range(15, 70):
        shapes = packed_speculative_shapes(32, 6, 128, budget)
        assert set(previous) < set(shapes)
        assert len(shapes) == budget
        previous = shapes
    assert packed_speculative_shapes(32, 6, 128, 21) == packed_speculative_shapes(32, 6, 128)


def test_small_domains_saturate_without_duplicate_endpoints():
    assert packed_speculative_shapes(1, 2, graph_budget=1) == ((1, 2),)
    assert packed_speculative_shapes(1, 2, graph_budget=64) == ((1, 2),)
    assert packed_speculative_shapes(32, 6, 6) == (
        (1, 2), (1, 4), (1, 6),
        (2, 4), (2, 6), (4, 6))


@pytest.mark.parametrize("budget", [0, -1, 10, 13, True, 64.0])
def test_budget_must_cover_mandatory_endpoints(budget):
    with pytest.raises(ValueError, match="at least 14.*7 eligible request buckets"):
        packed_speculative_shapes(32, 6, 128, budget)


@pytest.mark.parametrize("width", [0, 1, 1 << 31, True, 6.0])
def test_logical_width_is_a_supported_positive_draft_block(width):
    with pytest.raises(ValueError, match="width"):
        packed_speculative_shapes(32, width)


def test_sparse_speculative_widths_cover_geometric_steps():
    assert sparse_speculative_widths(0) == (1,)
    assert sparse_speculative_widths(1) == (1, 2)
    assert sparse_speculative_widths(3) == (1, 2, 4)
    assert sparse_speculative_widths(5) == (1, 2, 4, 6)
    assert sparse_speculative_widths(7) == (1, 2, 4, 8)
