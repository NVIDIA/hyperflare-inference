# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Typed continuation regions preserve alignment, slot isolation, and byte identity."""

import pytest
import torch

from ignition.components.state import StateLayout, StateStorage, save_hidden


def test_mixed_dtype_regions_alias_only_their_slot_bytes():
    layout = StateLayout.from_specs((("count", (1,), torch.int64),
                                    ("history", (3, 5), torch.bfloat16),
                                    ("recurrent", (2, 3, 3), torch.float32)))
    assert [region.offset for region in layout.regions] == [0, 256, 512]
    assert layout.row_bytes == 768
    pool = StateStorage.allocate(layout, 6, "cpu")
    for region in layout.regions:
        view = pool.region(region.name)
        assert view.stride(0) * view.element_size() == layout.row_bytes
        assert view.untyped_storage().data_ptr() == pool.backing.data_ptr()
        view[1].fill_(3)
        assert not view[0].count_nonzero() and not view[2:].count_nonzero()
    pool.backing[5].copy_(pool.backing[1])
    for region in layout.regions:
        torch.testing.assert_close(pool.region(region.name)[5], pool.region(region.name)[1], rtol=0, atol=0)
    assert layout.snapshot_capacity(1535) == 1


@pytest.mark.parametrize("specifications,error", [
    ([], ValueError),
    ([("", (1,), torch.float32)], ValueError),
    ([("x", (1,), torch.float32)] * 2, ValueError),
    ([("x", (0,), torch.float32)], ValueError),
    ([("x", (True,), torch.float32)], ValueError),
    ([("x", (1,), "float32")], TypeError),
])
def test_invalid_region_specifications(specifications, error):
    with pytest.raises(error):
        StateLayout.from_specs(specifications)


def test_hidden_checkpoints_preserve_unselected_physical_slots():
    pool = StateStorage.allocate(StateLayout.from_specs((("hidden", (7,), torch.bfloat16),)), 6, "cpu")
    pool.backing.fill_(0x31)
    before = pool.backing.clone()
    source = torch.arange(28, dtype=torch.bfloat16).reshape(4, 7)
    save_hidden(source, pool.region("hidden")[1:5], torch.tensor([2, -1, 0, 3]), torch.tensor([1, 0, 1, 0]))
    torch.testing.assert_close(pool.region("hidden")[1], source[2])
    torch.testing.assert_close(pool.region("hidden")[3], source[0])
    assert torch.equal(pool.backing[[0, 2, 4, 5]], before[[0, 2, 4, 5]])


def test_declared_state_extent_does_not_depend_on_rank_local_device_memory():
    class Storage:
        def device_allocate(self, name, shape, dtype, *, group, maximum, units):
            assert units in (3, 6)
            assert (name, group, maximum) == ("continuations", "STATE_ROWS", 73)
            return torch.zeros(shape, dtype=dtype)

    layout = StateLayout.from_specs((("hidden", (7,), torch.bfloat16),))
    pool = StateStorage.allocate(layout, 6, "cpu", storage=Storage(), maximum_slots=73)
    assert pool.backing.shape == (6, layout.row_bytes)
    assert pool.memory_capacity.tolist() == [6, 0]
    partial = StateStorage.allocate(layout, 6, "cpu", storage=Storage(), maximum_slots=73, backed_slots=3)
    assert partial.backing.shape == pool.backing.shape
    assert partial.memory_capacity.tolist() == [3, 0]
    with pytest.raises(ValueError, match="partial state backing"):
        StateStorage.allocate(layout, 6, "cpu", backed_slots=3)
    with pytest.raises(ValueError, match="extent"):
        StateStorage.allocate(layout, 6, "cpu", storage=Storage(), maximum_slots=5)


def test_request_row_scatter_and_prefix_gather_preserve_unselected_data():
    from ignition.components.state import gather_rows, scatter_rows

    retained = torch.full((4, 7, 13), -1.0)
    proposals = torch.arange(2 * 3 * 13, dtype=torch.float32).view(2, 3, 13)
    scatter_rows(proposals, torch.tensor([3, 1]), retained, torch.tensor([True, True]))
    assert torch.equal(retained[3, :3], proposals[0])
    assert torch.equal(retained[1, :3], proposals[1])
    assert retained[[0, 2]].eq(-1).all() and retained[:, 3:].eq(-1).all()
    verification = torch.empty((2, 2, 13))
    gather_rows(retained, torch.tensor([1, 3]), verification)
    assert verification.is_contiguous()
    assert torch.equal(verification, proposals[[1, 0], :2])
    scatter_rows(proposals, torch.tensor([-1, 0]), retained, torch.tensor([True, False]))
    assert retained[0].eq(-1).all()
    # By default, scatter_rows protects null continuation slot 0 even when active.
    scatter_rows(proposals, torch.tensor([0, 2]), retained, torch.tensor([True, True]))
    assert retained[0].eq(-1).all()
    assert torch.equal(retained[2, :3], proposals[1])
    # Explicit allow_zero=True permits 0-indexed non-continuation targets such as KV pages.
    scatter_rows(proposals, torch.tensor([0, 2]), retained, torch.tensor([True, False]), allow_zero=True)
    assert torch.equal(retained[0, :3], proposals[0])


def test_scatter_rows_respects_dynamic_memory_capacity():
    from ignition.components.state import scatter_rows

    retained = torch.full((6, 4), -1.0)
    proposals = torch.arange(8, dtype=torch.float32).view(2, 4)
    capacity = torch.tensor([3, 0], dtype=torch.int64)
    scatter_rows(proposals, torch.tensor([2, 4]), retained, torch.tensor([True, True]), memory_capacity=capacity)
    assert torch.equal(retained[2], proposals[0])
    assert retained[4].eq(-1).all()
    capacity[0] = 5
    scatter_rows(proposals, torch.tensor([2, 4]), retained, torch.tensor([False, True]), memory_capacity=capacity)
    assert torch.equal(retained[4], proposals[1])
    with pytest.raises(ValueError, match="memory_capacity"):
        scatter_rows(proposals, torch.tensor([1, 2]), retained, torch.tensor([True, True]),
                     memory_capacity=torch.tensor([3], dtype=torch.int32))


@pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="requires CUDA",
)
def test_cuda_scatter_rows_dynamic_capacity_and_null_slot_protection():
    import os

    if os.environ.get("FLARE_RUN_CUDA_TESTS") != "1":
        pytest.skip("requires FLARE_RUN_CUDA_TESTS=1")
    from ignition.components.state import gather_rows, scatter_rows

    device = torch.device("cuda")
    retained = torch.full((6, 4), -1.0, device=device)
    proposals = torch.arange(8, dtype=torch.float32, device=device).view(2, 4)
    capacity = torch.tensor([3, 0], dtype=torch.int64, device=device)

    # Null slot 0 is rejected by default; slot 4 is rejected while capacity[0] == 3.
    scatter_rows(proposals, torch.tensor([0, 4], dtype=torch.int64, device=device), retained,
                 torch.tensor([True, True], device=device), memory_capacity=capacity)
    assert retained[0].eq(-1).all() and retained[4].eq(-1).all()

    # Raising live capacity permits slot 4 without recompiling.
    capacity[0] = 5
    scatter_rows(proposals, torch.tensor([2, 4], dtype=torch.int64, device=device), retained,
                 torch.tensor([True, True], device=device), memory_capacity=capacity)
    assert torch.equal(retained[2], proposals[0])
    assert torch.equal(retained[4], proposals[1])

    # Explicit allow_zero=True writes slot 0 for 0-indexed page tables.
    scatter_rows(proposals, torch.tensor([0, 2], dtype=torch.int64, device=device), retained,
                 torch.tensor([True, False], device=device), allow_zero=True)
    assert torch.equal(retained[0], proposals[0])

    gathered = torch.empty((2, 4), dtype=torch.float32, device=device)
    gather_rows(retained, torch.tensor([4, 2], dtype=torch.int32, device=device), gathered)
    assert torch.equal(gathered, proposals[[1, 0]])


def test_row_kernels_reject_widths_above_strided_int32_range():
    from torch._subclasses.fake_tensor import FakeTensorMode
    from ignition.components.state import (
        _MAX_GRID_Y,
        _MAX_STRIDED_WIDTH,
        _ROW_BLOCK,
        _row_grid_y,
        gather_rows,
        gather_rows_three,
        scatter_rows,
    )

    assert _row_grid_y(_MAX_GRID_Y * _ROW_BLOCK) == _MAX_GRID_Y
    assert _row_grid_y(_MAX_GRID_Y * _ROW_BLOCK + 1) == _MAX_GRID_Y
    assert _row_grid_y(_MAX_STRIDED_WIDTH) == _MAX_GRID_Y

    overflow_width = _MAX_STRIDED_WIDTH + 1
    with FakeTensorMode():
        src = torch.empty((2, overflow_width), dtype=torch.uint8, device="cuda")
        dst = torch.empty((2, overflow_width), dtype=torch.uint8, device="cuda")
        small = torch.empty((2, 16), dtype=torch.uint8, device="cuda")
        rows = torch.empty((2,), dtype=torch.int64, device="cuda")
        active = torch.empty((2,), dtype=torch.bool, device="cuda")
        with pytest.raises(ValueError, match="strided transfer offset range"):
            gather_rows(src, rows, dst)
        with pytest.raises(ValueError, match="strided transfer offset range"):
            gather_rows_three((small, src, small), rows, (small, dst, small))
        with pytest.raises(ValueError, match="strided transfer offset range"):
            scatter_rows(src, rows, dst, active)


@pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="requires CUDA",
)
def test_cuda_row_kernels_stride_beyond_grid_dim_y_ceiling():
    import os

    if os.environ.get("FLARE_RUN_CUDA_TESTS") != "1":
        pytest.skip("requires FLARE_RUN_CUDA_TESTS=1")
    from ignition.components.state import _MAX_GRID_Y, _ROW_BLOCK, gather_rows, gather_rows_three, scatter_rows

    device = torch.device("cuda")
    # Exceed 65,535 * 1024 with a non-block-multiple tail so striding exercises both
    # full second-pass tiles and partial end-of-row masking.
    width = _MAX_GRID_Y * _ROW_BLOCK + _ROW_BLOCK + 17
    tail = width - 1
    sentinel_indices = torch.tensor(
        [0, 1023, 1024, _MAX_GRID_Y * _ROW_BLOCK - 1, _MAX_GRID_Y * _ROW_BLOCK, tail],
        dtype=torch.int64,
        device=device,
    )

    proposals = torch.zeros((2, width), dtype=torch.uint8, device=device)
    proposals[0, sentinel_indices] = torch.tensor([11, 12, 13, 14, 15, 16], dtype=torch.uint8, device=device)
    proposals[1, sentinel_indices] = torch.tensor([21, 22, 23, 24, 25, 26], dtype=torch.uint8, device=device)
    retained = torch.zeros((3, width), dtype=torch.uint8, device=device)
    scatter_rows(
        proposals,
        torch.tensor([2, 1], dtype=torch.int64, device=device),
        retained,
        torch.tensor([True, True], device=device),
    )
    assert torch.equal(retained[0, sentinel_indices], torch.zeros(6, dtype=torch.uint8, device=device))
    assert torch.equal(retained[2, sentinel_indices], proposals[0, sentinel_indices])
    assert torch.equal(retained[1, sentinel_indices], proposals[1, sentinel_indices])

    gathered = torch.zeros((2, width), dtype=torch.uint8, device=device)
    gather_rows(retained, torch.tensor([1, 2], dtype=torch.int64, device=device), gathered)
    assert torch.equal(gathered[0, sentinel_indices], proposals[1, sentinel_indices])
    assert torch.equal(gathered[1, sentinel_indices], proposals[0, sentinel_indices])

    # Exercise gather_rows_three with one wide field (>65,535 tiles) and two narrow fields.
    narrow_a = torch.arange(3 * 7, dtype=torch.uint8, device=device).view(3, 7)
    narrow_b = (torch.arange(3 * 13, dtype=torch.uint8, device=device) + 100).view(3, 13)
    out_a = torch.zeros((2, 7), dtype=torch.uint8, device=device)
    out_mid = torch.zeros((2, width), dtype=torch.uint8, device=device)
    out_b = torch.zeros((2, 13), dtype=torch.uint8, device=device)
    gather_rows_three(
        (narrow_a, retained, narrow_b),
        torch.tensor([2, 1], dtype=torch.int64, device=device),
        (out_a, out_mid, out_b),
    )
    assert torch.equal(out_a, narrow_a[[2, 1]])
    assert torch.equal(out_mid[0, sentinel_indices], proposals[0, sentinel_indices])
    assert torch.equal(out_mid[1, sentinel_indices], proposals[1, sentinel_indices])
    assert torch.equal(out_b, narrow_b[[2, 1]])
