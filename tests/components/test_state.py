# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Typed continuation regions preserve alignment, slot isolation, and byte identity."""

import os
import re

import pytest
import torch
import triton
from torch._subclasses.fake_tensor import FakeTensorMode
from triton.backends.compiler import GPUTarget

from ignition.components.state import (
    _MAX_GRID_Y,
    _ROW_BLOCK,
    StateLayout,
    StateStorage,
    _gather_rows,
    _gather_rows_three,
    _row_grid,
    _scatter_rows,
    gather_rows,
    gather_rows_three,
    save_hidden,
    scatter_rows,
)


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
    if os.environ.get("FLARE_RUN_CUDA_TESTS") != "1":
        pytest.skip("requires FLARE_RUN_CUDA_TESTS=1")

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


@pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="requires CUDA",
)
@torch.no_grad()
def test_cuda_strided_row_kernels_above_griddim_y_ceiling_and_graph_replay():
    """Execute gather_rows, gather_rows_three, and scatter_rows above 65,535 * 1024 elements on CUDA."""
    if os.environ.get("FLARE_RUN_CUDA_TESTS") != "1":
        pytest.skip("requires FLARE_RUN_CUDA_TESTS=1")

    device = torch.device("cuda")
    # 65,537 full tiles plus a 37-element ragged tail forces two iterations on programs 0..2.
    width = (_MAX_GRID_Y + 2) * _ROW_BLOCK + 37
    guard = 64
    stride = width + guard

    backing = torch.empty((5, stride), dtype=torch.uint8, device=device)
    backing_view = backing[:, :width]
    scatter_src = torch.empty((3, width), dtype=torch.uint8, device=device)
    scatter_idx = torch.empty((3,), dtype=torch.int64, device=device)
    scatter_active = torch.empty((3,), dtype=torch.bool, device=device)
    capacity = torch.tensor([4, 0], dtype=torch.int64, device=device)

    gather_idx = torch.empty((2,), dtype=torch.int64, device=device)
    gather_out_owner = torch.empty((2, stride), dtype=torch.uint8, device=device)
    gather_out = gather_out_owner[:, :width]

    second_width = 1500
    second_src = torch.arange(5 * (second_width + 16), dtype=torch.float32, device=device).view(5, -1)[:, :second_width]
    third_src = torch.arange(5, dtype=torch.int64, device=device).view(5, 1) * (1 << 40) + 17
    out1_owner = torch.empty((2, stride), dtype=torch.uint8, device=device)
    out2_owner = torch.empty((2, second_width + 16), dtype=torch.float32, device=device)
    out3_owner = torch.empty((2, 17), dtype=torch.int64, device=device)
    out1 = out1_owner[:, :width]
    out2 = out2_owner[:, :second_width]
    out3 = out3_owner[:, :1]

    col_pattern = torch.arange(width, dtype=torch.int64, device=device)

    def fill_sources(seed):
        for r in range(3):
            scatter_src[r].copy_(((col_pattern * 131 + (seed + r * 37)) % 251).to(torch.uint8))

    def dirty_outputs(sentinel):
        backing.fill_(sentinel)
        gather_out_owner.fill_(sentinel)
        out1_owner.fill_(sentinel)
        out2_owner.fill_(float(sentinel))
        out3_owner.fill_(sentinel)

    def run_step():
        scatter_rows(scatter_src, scatter_idx, backing_view, scatter_active, memory_capacity=capacity)
        gather_rows(backing_view, gather_idx, gather_out)
        gather_rows_three((backing_view, second_src, third_src), gather_idx, (out1, out2, out3))

    # Warmup eager execution before CUDA graph capture.
    fill_sources(seed=11)
    dirty_outputs(0xE7)
    scatter_idx.copy_(torch.tensor([0, 2, 4], dtype=torch.int64, device=device))
    scatter_active.copy_(torch.tensor([True, True, True], device=device))
    gather_idx.copy_(torch.tensor([2, 1], dtype=torch.int64, device=device))
    capacity[0] = 4
    run_step()
    torch.cuda.synchronize()
    assert backing[0].eq(0xE7).all()
    assert backing[4].eq(0xE7).all()
    assert torch.equal(backing[2, :width], scatter_src[1])
    assert backing[2, width:].eq(0xE7).all()
    assert torch.equal(gather_out[0], scatter_src[1])
    assert gather_out[1].eq(0xE7).all()
    assert gather_out_owner[:, width:].eq(0xE7).all()
    assert torch.equal(out1, gather_out)
    assert torch.equal(out2, second_src[[2, 1]])
    assert torch.equal(out3, third_src[[2, 1]])
    assert out1_owner[:, width:].eq(0xE7).all()
    assert out2_owner[:, second_width:].eq(float(0xE7)).all()
    assert out3_owner[:, 1:].eq(0xE7).all()

    graph = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.graph(graph):
            run_step()

        # Replay 1: dirty buffers, verify null slot 0 and out-of-capacity slot 4 remain untouched.
        fill_sources(seed=29)
        dirty_outputs(0xA5)
        scatter_idx.copy_(torch.tensor([0, 2, 4], dtype=torch.int64, device=device))
        scatter_active.copy_(torch.tensor([True, True, True], device=device))
        gather_idx.copy_(torch.tensor([2, 0], dtype=torch.int64, device=device))
        capacity[0] = 4
        graph.replay()
        torch.cuda.synchronize()
        assert backing[0].eq(0xA5).all()
        assert backing[4].eq(0xA5).all()
        assert torch.equal(backing[2, :width], scatter_src[1])
        assert backing[:, width:].eq(0xA5).all()
        assert torch.equal(gather_out[0], scatter_src[1])
        assert gather_out[1].eq(0xA5).all()
        assert torch.equal(out1, gather_out)
        assert torch.equal(out2, second_src[[2, 0]])
        assert torch.equal(out3, third_src[[2, 0]])
        assert out1_owner[:, width:].eq(0xA5).all()
        assert out2_owner[:, second_width:].eq(float(0xA5)).all()
        assert out3_owner[:, 1:].eq(0xA5).all()

        # Replay 2: raise live memory_capacity to 5 and disable row 0 via scatter_active without recapture.
        fill_sources(seed=73)
        dirty_outputs(0x5B)
        scatter_idx.copy_(torch.tensor([1, 3, 4], dtype=torch.int64, device=device))
        scatter_active.copy_(torch.tensor([False, True, True], device=device))
        gather_idx.copy_(torch.tensor([4, 3], dtype=torch.int64, device=device))
        capacity[0] = 5
        graph.replay()
        torch.cuda.synchronize()
        assert backing[1].eq(0x5B).all()
        assert torch.equal(backing[3, :width], scatter_src[1])
        assert torch.equal(backing[4, :width], scatter_src[2])
        assert backing[:, width:].eq(0x5B).all()
        assert torch.equal(gather_out[0], scatter_src[2])
        assert torch.equal(gather_out[1], scatter_src[1])
        assert gather_out_owner[:, width:].eq(0x5B).all()
        assert torch.equal(out1, gather_out)
        assert torch.equal(out2, second_src[[4, 3]])
        assert torch.equal(out3, third_src[[4, 3]])
        assert out1_owner[:, width:].eq(0x5B).all()
        assert out2_owner[:, second_width:].eq(float(0x5B)).all()
        assert out3_owner[:, 1:].eq(0x5B).all()
    finally:
        graph.reset()

    # Explicit allow_zero=True writes slot 0 across all strided tiles while keeping guard bytes intact.
    fill_sources(seed=101)
    backing.fill_(0x33)
    scatter_rows(
        scatter_src,
        torch.tensor([0, 2, 4], dtype=torch.int64, device=device),
        backing_view,
        torch.tensor([True, False, False], device=device),
        allow_zero=True,
    )
    torch.cuda.synchronize()
    assert torch.equal(backing[0, :width], scatter_src[0])
    assert backing[0, width:].eq(0x33).all()
    assert backing[1:].eq(0x33).all()


def test_row_grid_preserves_zero_width_boundary():
    assert _row_grid(3, 0) == (3, 0)


@pytest.mark.parametrize(
    ("width", "expected_y"),
    [
        (1, 1),
        (1025, 2),
        (65_535 * 1024, 65_535),
        (65_535 * 1024 + 1, 65_535),
        ((65_535 + 2) * 1024, 65_535),
    ],
)
def test_row_kernels_cap_grid_y_within_cuda_limit(monkeypatch, width, expected_y):
    launches = []

    def record_wrap(kernel):
        class Launcher:
            def __getitem__(self, grid):
                def run(*args):
                    launches.append((kernel, grid))

                return run

        return Launcher()

    monkeypatch.setattr(torch.library, "wrap_triton", record_wrap)
    with FakeTensorMode():
        device = torch.device("cuda:0")
        rows = torch.empty((3,), dtype=torch.int64, device=device)
        source = torch.empty((5, width), dtype=torch.uint8, device=device)
        destination = torch.empty((3, width), dtype=torch.uint8, device=device)
        gather_rows(source, rows, destination)

        narrow_src = torch.empty((5, 7), dtype=torch.uint8, device=device)
        narrow_dst = torch.empty((3, 7), dtype=torch.uint8, device=device)
        gather_rows_three((narrow_src, source, narrow_src), rows, (narrow_dst, destination, narrow_dst))
        gather_rows_three((narrow_src, narrow_src, source), rows, (narrow_dst, narrow_dst, destination))

        active = torch.empty((3,), dtype=torch.bool, device=device)
        scatter_rows(destination, rows, source, active)

    expected_kernels = (_gather_rows, _gather_rows_three, _gather_rows_three, _scatter_rows)
    assert len(launches) == len(expected_kernels)
    for (kernel, grid), expected_kernel in zip(launches, expected_kernels, strict=True):
        assert kernel is expected_kernel
        assert grid == (3, expected_y)
        assert grid[1] <= _MAX_GRID_Y


@pytest.mark.parametrize("grid_y", [1, 2, 3, 4, 5])
def test_strided_row_kernels_cover_all_tiles_and_preserve_guards(grid_y):
    from triton.runtime.interpreter import InterpretedFunction

    width = 3500
    rows = torch.tensor([4, 1, 3], dtype=torch.int64)

    # _gather_rows with strided source rows and trailing guard sentinel in destination.
    src_backing = torch.arange(5 * 4000, dtype=torch.int32).view(5, 4000)
    dst_owner = torch.full((3 * width + 16,), -7, dtype=torch.int32)
    dst = dst_owner[:-16].view(3, width)
    InterpretedFunction(_gather_rows.fn)[(3, grid_y)](
        src_backing, rows, dst, src_backing.stride(0), dst.stride(0), rows.stride(0), width, _ROW_BLOCK
    )
    assert torch.equal(dst, src_backing[rows, :width])
    assert dst_owner[-16:].eq(-7).all()

    # _gather_rows_three with unequal widths, mixed dtypes, and each field widest (FW, SW, TW).
    for fw, sw, tw in ((width, 1500, 1), (1500, width, 1), (1, 1500, width)):
        s1 = torch.arange(5 * (fw + 32), dtype=torch.float32).view(5, fw + 32)
        s2 = torch.arange(5 * (sw + 32), dtype=torch.float32).view(5, sw + 32).neg()
        s3 = torch.arange(5 * (tw + 4), dtype=torch.int64).view(5, tw + 4) * (1 << 40)
        o1_owner = torch.full((3 * fw + 16,), -9.0, dtype=torch.float32)
        o2_owner = torch.full((3 * sw + 16,), -9.0, dtype=torch.float32)
        o3_owner = torch.full((3 * tw + 16,), -9, dtype=torch.int64)
        o1 = o1_owner[:-16].view(3, fw)
        o2 = o2_owner[:-16].view(3, sw)
        o3 = o3_owner[:-16].view(3, tw)
        InterpretedFunction(_gather_rows_three.fn)[(3, grid_y)](
            s1, s2, s3, rows, o1, o2, o3,
            s1.stride(0), s2.stride(0), s3.stride(0),
            o1.stride(0), o2.stride(0), o3.stride(0), rows.stride(0),
            fw, sw, tw, _ROW_BLOCK,
        )
        assert torch.equal(o1, s1[rows, :fw])
        assert torch.equal(o2, s2[rows, :sw])
        assert torch.equal(o3, s3[rows, :tw])
        assert o1_owner[-16:].eq(-9.0).all()
        assert o2_owner[-16:].eq(-9.0).all()
        assert o3_owner[-16:].eq(-9).all()

    # _scatter_rows with non-unit column stride, dynamic memory_capacity, null slot 0, and inactive rows.
    scatter_src = torch.arange(4 * (2 * width), dtype=torch.float32).view(4, 2 * width)[:, ::2]
    scatter_out = torch.full((6, width + 32), -1.0, dtype=torch.float32)
    scatter_rows_idx = torch.tensor([0, 2, 4, 3], dtype=torch.int64)
    active = torch.tensor([True, True, True, False])
    capacity = torch.tensor([4, 0], dtype=torch.int64)
    InterpretedFunction(_scatter_rows.fn)[(4, grid_y)](
        scatter_src, scatter_rows_idx, scatter_out, active, capacity,
        scatter_src.stride(0), scatter_src.stride(1), scatter_out.stride(0),
        width, scatter_out.shape[0], _ROW_BLOCK, True, False,
    )
    assert torch.equal(scatter_out[2, :width], scatter_src[1])
    assert scatter_out[2, width:].eq(-1.0).all()
    assert scatter_out[[0, 1, 3, 4, 5]].eq(-1.0).all()

    # Explicit allow_zero=True writes slot 0 across all strided tiles.
    InterpretedFunction(_scatter_rows.fn)[(4, grid_y)](
        scatter_src, scatter_rows_idx, scatter_out,
        torch.tensor([True, False, False, False]), capacity,
        scatter_src.stride(0), scatter_src.stride(1), scatter_out.stride(0),
        width, scatter_out.shape[0], _ROW_BLOCK, False, True,
    )
    assert torch.equal(scatter_out[0, :width], scatter_src[0])
    assert scatter_out[0, width:].eq(-1.0).all()


def _assert_i64_scf_for_bound(ttir, expected_bound):
    loops = re.findall(
        r"scf\.for\s+%[\w.#-]+\s*=\s*%[\w.#-]+\s+to\s+(%[\w.#-]+)\s+step\s+%[\w.#-]+[^\{]*:\s*i64\s*\{",
        ttir,
    )
    assert loops, f"expected i64 scf.for in TTIR:\n{ttir}"
    for upper_bound_ssa in loops:
        pattern = rf"{re.escape(upper_bound_ssa)}\s*=\s*arith\.constant\s+{expected_bound}\s*:\s*i64\b"
        assert re.search(pattern, ttir), (
            f"expected scf.for upper bound {upper_bound_ssa} = arith.constant {expected_bound} : i64 in TTIR"
        )


def test_row_kernels_compile_strided_i64_ptx_offline():
    from triton.compiler import ASTSource

    target = GPUTarget("cuda", 120, 32)
    at_ceiling = 65_535 * _ROW_BLOCK
    over_ceiling = at_ceiling + 1
    over_i32 = 3_000_000_000

    cases = (
        (at_ceiling, (at_ceiling, 1025, 1), True, False),
        (over_ceiling, (1025, over_ceiling, 1), True, False),
        (over_i32, (1, over_ceiling, over_i32), False, True),
    )
    for width, (fw, sw, tw), has_capacity, allow_zero in cases:
        g = triton.compile(
            ASTSource(
                fn=_gather_rows,
                signature={"Source": "*u8", "Rows": "*i64", "Output": "*u8"},
                constexprs={"SS": width + 64, "OS": width + 64, "RS": 1, "WIDTH": width, "BLOCK": _ROW_BLOCK},
            ),
            target=target,
        )
        assert g.asm["ptx"]
        _assert_i64_scf_for_bound(g.asm["ttir"], width)

        g3 = triton.compile(
            ASTSource(
                fn=_gather_rows_three,
                signature={
                    "First": "*u8",
                    "Second": "*u8",
                    "Third": "*i64",
                    "Rows": "*i64",
                    "OutFirst": "*u8",
                    "OutSecond": "*u8",
                    "OutThird": "*i64",
                },
                constexprs={
                    "FS": fw + 64,
                    "SS": sw + 64,
                    "TS": tw + 64,
                    "FO": fw + 64,
                    "SO": sw + 64,
                    "TO": tw + 64,
                    "RS": 1,
                    "FW": fw,
                    "SW": sw,
                    "TW": tw,
                    "BLOCK": _ROW_BLOCK,
                },
            ),
            target=target,
        )
        assert g3.asm["ptx"]
        _assert_i64_scf_for_bound(g3.asm["ttir"], max(fw, sw, tw))

        s = triton.compile(
            ASTSource(
                fn=_scatter_rows,
                signature={
                    "Source": "*u8",
                    "Rows": "*i64",
                    "Output": "*u8",
                    "Active": "*i1",
                    "MemoryCapacity": "*i64",
                },
                constexprs={
                    "SS": width + 64,
                    "CS": 1,
                    "OS": width + 64,
                    "WIDTH": width,
                    "SLOTS": 16,
                    "BLOCK": _ROW_BLOCK,
                    "HAS_CAPACITY": has_capacity,
                    "ALLOW_ZERO": allow_zero,
                },
            ),
            target=target,
        )
        assert s.asm["ptx"]
        _assert_i64_scf_for_bound(s.asm["ttir"], width)


def test_row_kernels_wrap_triton_functionalize_outputs_only(monkeypatch):
    from torch._functorch.aot_autograd import aot_module_simplified
    from torch.fx.experimental.proxy_tensor import make_fx

    class _StubDriver:
        def get_current_target(self):
            return GPUTarget("cuda", 120, 32)

        def get_current_device(self):
            return 0

    monkeypatch.setattr(triton.runtime.driver, "_active", _StubDriver())
    width = _MAX_GRID_Y * _ROW_BLOCK + 1
    with FakeTensorMode():
        device = torch.device("cuda:0")
        rows = torch.empty((3,), dtype=torch.int64, device=device)
        src = torch.empty((5, width), dtype=torch.uint8, device=device)
        src2 = torch.empty((5, 1025), dtype=torch.float32, device=device)
        src3 = torch.empty((5, 1), dtype=torch.int64, device=device)
        dst = torch.empty((3, width), dtype=torch.uint8, device=device)
        dst2 = torch.empty((3, 1025), dtype=torch.float32, device=device)
        dst3 = torch.empty((3, 1), dtype=torch.int64, device=device)
        active = torch.empty((3,), dtype=torch.bool, device=device)
        cap = torch.empty((2,), dtype=torch.int64, device=device)

        def run_gather(s, r, d):
            gather_rows(s, r, d)
            return (d,)

        def run_gather_three(s1, s2, s3, r, d1, d2, d3):
            gather_rows_three((s1, s2, s3), r, (d1, d2, d3))
            return (d1, d2, d3)

        def run_scatter(s, r, d, a, c):
            scatter_rows(s, r, d, a, memory_capacity=c)
            return (d,)

        cases = (
            (run_gather, (src, rows, dst), ["Output"]),
            (run_gather_three, (src, src2, src3, rows, dst, dst2, dst3), ["OutFirst", "OutSecond", "OutThird"]),
            (run_scatter, (dst, rows, src, active, cap), ["Output"]),
        )
        for fn, args, expected_mutated in cases:
            gm = make_fx(fn)(*args)
            observed = []

            def fw_compiler(fw_gm, example_inputs, observed=observed):
                for node in fw_gm.graph.nodes:
                    if node.op == "call_function" and "triton_kernel_wrapper_functional" in str(node.target):
                        observed.append((node.kwargs.get("tensors_to_clone"), node.kwargs.get("grid")))
                return fw_gm

            aot_module_simplified(gm, list(args), fw_compiler=fw_compiler)
            assert observed == [(expected_mutated, [(3, _MAX_GRID_Y, 1)])]
