# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Workspace lifetimes and memory-cost metadata preserve scheduler behavior."""

from types import SimpleNamespace

import pytest
import sympy
import torch
from torch._inductor import config, memory
from torch._inductor.codegen.common import WorkspaceArg, WorkspaceZeroMode
from torch._inductor.codegen.memory_planning import MemoryPlanner
from torch._inductor.dependencies import StarDep
from torch.utils._ordered_set import OrderedSet

from ignition.runtime_patches import memory_planning


@pytest.mark.parametrize("mode,expected", [
    (WorkspaceZeroMode.UNINITIALIZED, []),
    (WorkspaceZeroMode.ZERO_ON_CALL, []),
    (WorkspaceZeroMode.ZERO_PER_GRAPH, [1]),
])
def test_workspace_live_range_tracks_graph_wide_zeroing(mode, expected):
    node = WorkspaceArg(count=sympy.Integer(256), zero_mode=mode,
                        device=torch.device("cpu"), outer_name="workspace")
    updates = []
    group = SimpleNamespace(node=node, is_output=False, update_usage=updates.append)
    replacement = next(function for owner, name, function in memory_planning.replacements()
                       if owner is MemoryPlanner and name == "compute_live_ranges")
    planner = MemoryPlanner(wrapper=None, buffer_groups=[group])
    replacement(planner, [])
    assert updates == expected


class _Node:
    def __init__(self, index):
        self.name = f"node{index}"
        self.outputs = []
        self.unmet_dependencies = OrderedSet()

    def get_name(self):
        return self.name

    def get_outputs(self):
        return self.outputs

    def get_buffer_names(self):
        return OrderedSet(buffer.name for buffer in self.outputs)


class _Buffer:
    def __init__(self, name, allocated, freed, successors, ordering_successors=None):
        self.name = name
        self.mpi_buffer = memory.MemoryPlanningInfoForBuffer(
            size_alloc=allocated, size_free=freed, succ_nodes=OrderedSet(successors),
            succ_nodes_for_ordering=OrderedSet(
                successors if ordering_successors is None else ordering_successors))

    def get_name(self):
        return self.name


@pytest.mark.parametrize("count", [3, 6, 12])
@pytest.mark.parametrize("retained_outputs", [False, True])
def test_zero_cost_aliases_preserve_ordering_and_memory_estimates(count, retained_outputs):
    replacement = next(function for owner, name, function in memory_planning.replacements()
                       if owner is memory and name == "assign_memory_planning_info_for_scheduler_nodes")
    nodes = [_Node(index) for index in range(count)]
    for index, node in enumerate(nodes):
        node.outputs.extend(_Buffer(f"zero{index}_{alias}", 0, 0, nodes[index + 1:])
                            for alias in range(10))
    nodes[0].outputs.append(_Buffer("real", 64, 64, nodes[1:]))
    nodes[1].outputs.extend((_Buffer("multi_parent", 17, 0, nodes[2:]),
                            _Buffer("multi_child", 0, 17, nodes[2:])))
    nodes[0].outputs.append(_Buffer("order_only", 0, 0, [], nodes[1:]))
    buffers = {buffer.name: buffer for node in nodes for buffer in node.outputs}
    names = {node.name: node for node in nodes}
    inputs = {name: memory.FreeableInputBuffer(name, memory.MemoryPlanningInfoForBuffer(
        size_free=size, succ_nodes=OrderedSet(successors),
        succ_nodes_for_ordering=OrderedSet(successors)))
        for name, size, successors in (("input_real", 24, nodes[:2]), ("input_zero", 0, nodes))}
    for node in nodes:
        for buffer in node.outputs:
            for successor in buffer.mpi_buffer.succ_nodes_for_ordering:
                successor.unmet_dependencies.add(StarDep(buffer.name))
    outputs = OrderedSet(["real", "zero0_0"] if retained_outputs else [])

    def measurements():
        orders = {}
        for method in (memory.topological_sort_lpmf, memory.topological_sort_bfs,
                       memory.topological_sort_dfs):
            order = (method(nodes, inputs, buffers, outputs)
                     if method is memory.topological_sort_lpmf else method(nodes))
            orders[method.__name__] = tuple(node.name for node in order)
        region_peak = memory.estimate_region_peak_memory(nodes, region_start=0, region_end=count - 1,
            step_of=nodes.index, graph_outputs=outputs, cur_memory=24)
        edges = tuple((node.name, tuple(pred.name for pred in node.mpi_node.pred_nodes),
                       tuple(succ.name for succ in node.mpi_node.succ_nodes)) for node in nodes)
        return orders, region_peak, memory.estimate_peak_memory(nodes, inputs, outputs), edges

    def predecessors():
        return tuple(tuple(buffer.name for buffer in node.mpi_node.pred_buffers) for node in nodes)

    # Debug export retains every predecessor even when another test has installed the patch.
    with config.patch(reorder_for_peak_memory_debug=True):
        memory.assign_memory_planning_info_for_scheduler_nodes(nodes, names, buffers, inputs)
    baseline, baseline_predecessors = measurements(), predecessors()
    with config.patch(reorder_for_peak_memory_debug=False):
        replacement(nodes, names, buffers, inputs)
    assert measurements() == baseline
    assert all(buffer.mpi_buffer.size_alloc != 0 or buffer.mpi_buffer.size_free != 0
               for node in nodes for buffer in node.mpi_node.pred_buffers)
    for node in nodes[2:]:
        assert buffers["multi_parent"] in node.mpi_node.pred_buffers
        assert buffers["multi_child"] in node.mpi_node.pred_buffers
    assert inputs["input_real"] in nodes[0].mpi_node.pred_buffers
    assert sum(map(len, predecessors())) < sum(map(len, baseline_predecessors))
    with config.patch(reorder_for_peak_memory_debug=True):
        replacement(nodes, names, buffers, inputs)
    assert predecessors() == baseline_predecessors
    assert measurements() == baseline


def _fake_block(nbytes, begin, end, *, earliest=None):
    return SimpleNamespace(
        symbolic_size=sympy.Integer(nbytes) if isinstance(nbytes, int) else nbytes,
        live_range=SimpleNamespace(begin=begin, end=end),
        get_earliest_available=lambda: earliest,
    )


def _assert_zero_aliasing(assignments, total, align_bytes=256):
    placed = []
    for blk, off in assignments:
        sz = int(blk.symbolic_size)
        if sz == 0:
            assert off == 0
            continue
        assert off >= 0 and off % align_bytes == 0
        assert off + sz <= total
        placed.append((blk.live_range.begin, blk.live_range.end, off, off + sz))
    for i in range(len(placed)):
        b1, e1, o1, oe1 = placed[i]
        for j in range(i + 1, len(placed)):
            b2, e2, o2, oe2 = placed[j]
            assert not ((b1 < e2 and b2 < e1) and (o1 < oe2 and o2 < oe1)), (
                f"overlap: [{b1},{e1})@[{o1},{oe1}) vs [{b2},{e2})@[{o2},{oe2})"
            )


def test_flat_pool_compaction_beats_greedy_on_long_lived_and_staircase_intervals():
    # Synthetic staircase + full-graph long-lived buffers modeled after large prefill pools:
    # Greedy places large transient blocks first in a staircase, then stacks the long-lived
    # buffers on top; strip-packing + Balas-Taillard compaction eliminates the fragmentation gap.
    blocks = [
        # Long-lived full-span buffers (span = 100 >= 20% of 100)
        _fake_block(4096, 0, 100),
        _fake_block(4096, 0, 100),
        _fake_block(2048, 0, 100),
        # Overlapping staircase around t in [10, 40)
        _fake_block(32768, 10, 22),
        _fake_block(24576, 15, 28),
        _fake_block(24576, 22, 35),
        _fake_block(32768, 28, 40),
        _fake_block(16384, 10, 35),
        _fake_block(16384, 15, 40),
        # Second staircase around t in [50, 80)
        _fake_block(32768, 50, 62),
        _fake_block(24576, 55, 68),
        _fake_block(24576, 62, 75),
        _fake_block(32768, 68, 80),
        _fake_block(16384, 50, 75),
        _fake_block(16384, 55, 80),
        # Small temporaries including zero-size block
        _fake_block(1024, 18, 25),
        _fake_block(0, 0, 50),
    ]
    greedy_total, greedy_assign = memory_planning._pack_flat_pool(blocks, compact=False)
    compact_total, compact_assign = memory_planning._pack_flat_pool(
        blocks, compact=True, compact_min_bytes=0,
    )
    assert len(greedy_assign) == len(blocks)
    assert len(compact_assign) == len(blocks)
    _assert_zero_aliasing(compact_assign, compact_total)
    assert compact_total < greedy_total, f"expected compaction {compact_total} < greedy {greedy_total}"
    # Verify exact determinism on repeated calls.
    compact_total2, compact_assign2 = memory_planning._pack_flat_pool(
        blocks, compact=True, compact_min_bytes=0,
    )
    assert compact_total2 == compact_total
    assert [off for _, off in compact_assign2] == [off for _, off in compact_assign]
    # Zero-size block stays at offset 0.
    zero_offsets = [off for blk, off in compact_assign if int(blk.symbolic_size) == 0]
    assert zero_offsets == [0]


def test_flat_pool_handles_symbolic_deferred_and_degenerate_ranges():
    sym = sympy.Symbol("s0")
    assert memory_planning._pack_flat_pool([_fake_block(sym, 0, 10)]) is None
    assert memory_planning._pack_flat_pool([_fake_block(1024, 0, 10, earliest=5)]) is None
    assert memory_planning._pack_flat_pool([_fake_block(-256, 0, 10)]) is None
    assert memory_planning._pack_flat_pool([]) == (0, [])
    # Degenerate point/inverted/non-finite live ranges fall back cleanly without KeyError.
    assert memory_planning._pack_flat_pool([
        _fake_block(1024, 5, 5),
        _fake_block(4096, 0, 10),
    ]) is None
    assert memory_planning._pack_flat_pool([_fake_block(1024, 10, 5)]) is None
    assert memory_planning._pack_flat_pool([
        _fake_block(1024, float("inf"), float("-inf")),
    ]) is None


def test_flat_pool_skips_conflict_graph_on_small_and_dense_pools(monkeypatch):
    def fail_conflict_graph(*args, **kwargs):
        raise AssertionError("_build_conflict_graph must not run on small or dense pools")

    monkeypatch.setattr(memory_planning, "_build_conflict_graph", fail_conflict_graph)
    # Small pool (< 64 MiB default compact_min_bytes): packs cleanly without conflict graph.
    small = [_fake_block(4096, 0, 10), _fake_block(2048, 5, 15), _fake_block(4096, 10, 20)]
    tot, asgn = memory_planning._pack_flat_pool(small)
    assert tot == 6144
    _assert_zero_aliasing(asgn, tot)

    # Dense pool (max_active > _MAX_CONFLICT_ACTIVE): packs cleanly without materializing adj.
    monkeypatch.setattr(memory_planning, "_MAX_CONFLICT_ACTIVE", 4)
    dense = [_fake_block(1 << 20, 0, 10) for _ in range(6)]
    tot, asgn = memory_planning._pack_flat_pool(dense, compact=True, compact_min_bytes=0)
    assert tot == 6 << 20
    _assert_zero_aliasing(asgn, tot)


def test_flat_allocate_groups_packs_combined_pool_unconditionally():
    from torch._inductor import config

    blocks = [
        _fake_block(4096, 0, 10),
        _fake_block(2048, 5, 15),
        _fake_block(4096, 10, 20),
    ]
    for blk in blocks:
        blk.device = "cuda:0"
        blk.allocated = False
        blk.mark_allocated = lambda b=blk: setattr(b, "allocated", True)

    class _Group:
        def __init__(self, allocation):
            self.allocation = None
            self._alloc = allocation

        def make_allocation(self):
            self.allocation = self._alloc

    class _Pools:
        def __init__(self):
            self.device_to_pools = {}
            self.finalized = False

        def finalize(self):
            self.finalized = True

    planner = SimpleNamespace(
        buffer_groups=[_Group(blk) for blk in blocks],
        pools=_Pools(),
    )
    fallback_calls = []
    # Use ConfigModule.patch instead of monkeypatch.setattr; monkeypatch calls
    # delattr on teardown, which sets ConfigModule._config["memory_pool"].hide = True.
    with config.patch(memory_pool="combined"):
        memory_planning._flat_allocate_groups(planner, lambda p: fallback_calls.append(p))
    assert not fallback_calls
    assert planner.pools.finalized
    assert all(blk.allocated for blk in blocks)
    pool = planner.pools.device_to_pools["cuda:0"][0]
    assert int(pool.root.get_symbolic_size()) == 6144

    # Non-combined pool config delegates to Inductor's original allocator.
    with config.patch(memory_pool="intermediates"):
        memory_planning._flat_allocate_groups(planner, lambda p: fallback_calls.append(p))
    assert fallback_calls == [planner]


def test_sub_20_percent_span_wall_stays_floor_pinned_through_stage1_and_stage2(monkeypatch):
    """Verify an 8.6%-span wall retains its winning Stage-0 pin threshold through Stage-1
    priority promotion and Stage-2 Balas-Taillard frozen_set."""
    b_wall = _fake_block(210 << 20, 100, 444)  # 344 / 4000 = 8.6% (< 20%)
    blocks = [
        _fake_block(9 << 20, 0, 4000),
        _fake_block(4 << 20, 0, 3995),
        b_wall,
        # Phase A [95, 115): forces unpinned wall mid-air to 1213 MiB under frac=0.20.
        _fake_block(600 << 20, 95, 115),
        _fake_block(600 << 20, 98, 114),
        # Phase B [150, 180): 850 + 200 + 180 (+13+210 = 1453 MiB peak); unpinned wall@1213
        # strands 180 MiB above it (+150 MiB hole -> 1603 MiB), so Stage 0 picks frac=0.05.
        _fake_block(850 << 20, 150, 180),
        _fake_block(200 << 20, 150, 180),
        _fake_block(180 << 20, 150, 180),
        # Phase C [250, 290): <1%-span greedy trap overlapping wall so Stage 0 (frac=0.05)
        # leaves a real gap (1523 > 1453 peak) that Stage 1 must solve without unpinning wall.
        _fake_block(330 << 20, 250, 265),
        _fake_block(330 << 20, 275, 290),
        _fake_block(290 << 20, 250, 280),
        _fake_block(290 << 20, 260, 290),
        _fake_block(270 << 20, 260, 275),
        _fake_block(120 << 20, 265, 280),
    ]
    nb = [int(b.symbolic_size) for b in blocks]
    beg = [b.live_range.begin for b in blocks]
    end = [b.live_range.end for b in blocks]
    peak, _ = memory_planning._live_peak_and_max_active(range(len(blocks)), nb, beg, end)

    ordered_blocks = sorted(
        blocks, key=lambda b: (-int(b.symbolic_size), -(b.live_range.end - b.live_range.begin), b.live_range.begin)
    )
    wall_sorted_idx = next(i for i, b in enumerate(ordered_blocks) if b is b_wall)

    stage_wall_offs = []
    orig_pack = memory_planning._greedy_pack_order

    def spy_pack(order, _nb, _nb_al, _adj):
        tot, offs = orig_pack(order, _nb, _nb_al, _adj)
        stage_wall_offs.append(offs[wall_sorted_idx])
        return tot, offs

    with monkeypatch.context() as mp:
        mp.setattr(memory_planning, "_greedy_pack_order", spy_pack)
        mp.setattr(memory_planning, "_balas_taillard_subdag", lambda *a, **k: (None, 1 << 60, 1))
        s1_tot, s1_asgn = memory_planning._pack_flat_pool(
            blocks, compact=True, compact_min_bytes=0,
        )
    _assert_zero_aliasing(s1_asgn, s1_tot)
    s1_offsets = {id(blk): off for blk, off in s1_asgn}
    assert s1_tot == peak, f"Stage 1 must reach exact peak={peak >> 20} MiB, got {s1_tot >> 20} MiB"
    assert s1_offsets[id(b_wall)] == (13 << 20), (
        f"8.6%-span wall must stay floor-pinned at 13 MiB, got {s1_offsets[id(b_wall)] >> 20} MiB"
    )
    # 10 Stage-0 policies ran before Stage 1 (baseline uses direct pack for n <= 64).
    stage1_offs = stage_wall_offs[10:]
    assert len(stage1_offs) >= 1, f"Stage 1 did not execute: total calls={len(stage_wall_offs)}"
    assert all(off == (13 << 20) for off in stage1_offs), (
        f"Stage 1 unpinned <20%-span wall: {[o >> 20 for o in stage1_offs]}"
    )

    bt_comps = []
    orig_bt = memory_planning._balas_taillard_subdag

    def spy_bt(comp, *args, **kwargs):
        bt_comps.append(list(comp))
        return orig_bt(comp, *args, **kwargs)

    with monkeypatch.context() as mp:
        mp.setattr(memory_planning, "_balas_taillard_subdag", spy_bt)
        full_tot, full_asgn = memory_planning._pack_flat_pool(
            blocks, compact=True, compact_min_bytes=0,
        )
    _assert_zero_aliasing(full_asgn, full_tot)
    full_offsets = {id(blk): off for blk, off in full_asgn}
    assert full_tot == peak
    assert full_offsets[id(b_wall)] == (13 << 20)

    # Exercise Stage 2 directly with deterministic stage1_max_iters=0 (no clock mocking).
    bt_comps.clear()
    with monkeypatch.context() as mp:
        mp.setattr(memory_planning, "_balas_taillard_subdag", spy_bt)
        g_tot, _ = memory_planning._pack_flat_pool(blocks, compact=False)
        s2_tot, s2_asgn = memory_planning._pack_flat_pool(
            blocks, compact=True, compact_min_bytes=0, stage1_max_iters=0,
        )
    _assert_zero_aliasing(s2_asgn, s2_tot)
    assert bt_comps, "Stage 2 Balas-Taillard should have executed"
    assert all(wall_sorted_idx not in comp for comp in bt_comps), (
        f"Stage 2 must keep 8.6%-span wall (idx={wall_sorted_idx}) in frozen_set, got comps={bt_comps}"
    )
    assert s2_tot < g_tot
    assert {id(blk): off for blk, off in s2_asgn}[id(b_wall)] == (13 << 20)


def _make_mock_pool(name, size, *, device="cuda:0", shape=None, stride=None):
    dev = torch.device(device)
    created = []
    node = SimpleNamespace(
        get_dtype=lambda: torch.uint8,
        get_size=lambda: shape if shape is not None else (size,),
        get_stride=lambda: stride if stride is not None else (1,),
    )
    alloc = SimpleNamespace(node=node, get_symbolic_size=lambda: sympy.Integer(size) if isinstance(size, int) else size)
    root = SimpleNamespace(
        get_symbolic_size=lambda: sympy.Integer(size) if isinstance(size, int) else size,
        allocations=(alloc,),
    )
    pool = SimpleNamespace(
        name=name,
        device=dev,
        root=root,
        created=created,
        codegen_create=lambda wrapper, code, n=name, c=created: (c.append(n), code.append(f"create:{n}")),
    )
    return pool


def _make_mock_group(names, pool, *, is_output):
    return SimpleNamespace(
        names=list(names),
        is_output=is_output,
        node=SimpleNamespace(get_name=lambda n=names[0]: n),
        allocation=SimpleNamespace(pool=pool),
    )


def test_hoist_isolated_output_pools_hoists_overlapping_large_cuda_outputs():
    from torch._inductor.codegen.memory_planning import AllocFromPoolLine, DeallocFromPoolLine
    from torch._inductor.codegen.wrapper import ExternKernelAllocLine, WrapperLine

    mib = 1 << 20
    p_work = _make_mock_pool("pool_work", 560 * mib)
    p_c0 = _make_mock_pool("pool_c0", 25 * mib + 17)
    p_c1 = _make_mock_pool("pool_c1", 25 * mib)
    p_small = _make_mock_pool("pool_small", 512 * 1024)

    g_work = _make_mock_group(["buf_w"], p_work, is_output=False)
    g_c0 = _make_mock_group(["buf_c0"], p_c0, is_output=True)
    g_c1 = _make_mock_group(["buf_c1"], p_c1, is_output=True)
    g_small = _make_mock_group(["buf_s"], p_small, is_output=True)

    l_work_alloc = AllocFromPoolLine(None, g_work, is_first_pool_usage=True)
    l_c0_alloc = AllocFromPoolLine(None, g_c0, is_first_pool_usage=True)
    l_c1_alloc = AllocFromPoolLine(None, g_c1, is_first_pool_usage=True)
    l_small_alloc = AllocFromPoolLine(None, g_small, is_first_pool_usage=True)
    l_work_free = DeallocFromPoolLine(None, g_work, is_last_pool_usage=True)
    unplanned_tmp = ExternKernelAllocLine.__new__(ExternKernelAllocLine)

    lines = ["header", unplanned_tmp, l_work_alloc, "kernel", l_c0_alloc, l_c1_alloc, l_small_alloc, l_work_free]
    planner = SimpleNamespace(
        wrapper=None,
        buffer_groups=[g_work, g_c0, g_c1, g_small],
        pools=SimpleNamespace(device_to_pools={torch.device("cuda:0"): [p_c0, p_c1, p_small, p_work]}),
    )
    graph = SimpleNamespace(
        graph_inputs={"arg0_1": object()},
        constants={},
        get_output_names=lambda: ["buf_c0", "buf_c1", "buf_s", "arg0_1"],
    )

    with config.patch(memory_pool="intermediates"):
        updated, carry_prefix = memory_planning._hoist_isolated_output_pools(planner, lines, graph=graph)

    expected_prefix = ((25 * mib + 17 + 511) // 512) * 512 + 25 * mib
    assert carry_prefix == expected_prefix
    # Both large output pools are hoisted ahead of the unplanned allocation AND work pool.
    assert updated[0] == "header"
    assert isinstance(updated[1], WrapperLine) and updated[1].pool is p_c0
    assert isinstance(updated[2], WrapperLine) and updated[2].pool is p_c1
    assert updated[3] is unplanned_tmp
    assert updated[4] is l_work_alloc and l_work_alloc.is_first_pool_usage is True
    # Original output AllocFromPoolLines no longer recreate hoisted pools; small pool stays unhoisted.
    assert l_c0_alloc.is_first_pool_usage is False
    assert l_c1_alloc.is_first_pool_usage is False
    assert l_small_alloc.is_first_pool_usage is True

    emitted = []
    updated[1].codegen(emitted)
    updated[2].codegen(emitted)
    assert emitted == ["create:pool_c0", "create:pool_c1"]


def test_hoist_isolated_output_pools_preserves_post_dealloc_and_small_only_carries():
    from torch._inductor.codegen.memory_planning import AllocFromPoolLine, DeallocFromPoolLine

    mib = 1 << 20
    p_work = _make_mock_pool("pool_work", 300 * mib)
    p_late = _make_mock_pool("pool_late", 16 * mib)
    g_work = _make_mock_group(["buf_w"], p_work, is_output=False)
    g_late = _make_mock_group(["buf_late"], p_late, is_output=True)

    l_work_alloc = AllocFromPoolLine(None, g_work, is_first_pool_usage=True)
    l_work_free = DeallocFromPoolLine(None, g_work, is_last_pool_usage=True)
    l_late_alloc = AllocFromPoolLine(None, g_late, is_first_pool_usage=True)
    lines = [l_work_alloc, "kernel", l_work_free, l_late_alloc]

    planner = SimpleNamespace(
        wrapper=None,
        buffer_groups=[g_work, g_late],
        pools=SimpleNamespace(device_to_pools={torch.device("cuda:0"): [p_late, p_work]}),
    )
    graph = SimpleNamespace(graph_inputs={}, constants={}, get_output_names=lambda: ["buf_late"])
    with config.patch(memory_pool="intermediates"):
        updated, carry_prefix = memory_planning._hoist_isolated_output_pools(planner, lines, graph=graph)
    assert carry_prefix == 16 * mib
    assert updated == lines
    assert l_late_alloc.is_first_pool_usage is True

    # Small-only carry (<= 1 MiB) leaves lines untouched and reports 0 B large carry prefix.
    p_small = _make_mock_pool("pool_small", mib)
    g_small = _make_mock_group(["buf_s"], p_small, is_output=True)
    l_small_alloc = AllocFromPoolLine(None, g_small, is_first_pool_usage=True)
    lines_small = [l_work_alloc, l_small_alloc, l_work_free]
    planner_small = SimpleNamespace(
        wrapper=None,
        buffer_groups=[g_work, g_small],
        pools=SimpleNamespace(device_to_pools={torch.device("cuda:0"): [p_small, p_work]}),
    )
    graph_small = SimpleNamespace(graph_inputs={}, constants={}, get_output_names=lambda: ["buf_s"])
    with config.patch(memory_pool="intermediates"):
        updated_s, carry_prefix_s = memory_planning._hoist_isolated_output_pools(
            planner_small, lines_small, graph=graph_small,
        )
    assert carry_prefix_s == 0
    assert updated_s == lines_small


def test_hoist_isolated_output_pools_bails_conservatively_on_unsafe_graphs():
    from torch._inductor.codegen.memory_planning import AllocFromPoolLine, DeallocFromPoolLine
    from torch._inductor.codegen.wrapper import EnterCudaStreamContextLine

    mib = 1 << 20

    def _build(*, out_names=None, extra_between=None, include_free=True, out_size=20 * mib):
        p_work = _make_mock_pool("pool_work", 200 * mib)
        p_out = _make_mock_pool("pool_out", out_size)
        g_work = _make_mock_group(["buf_w"], p_work, is_output=False)
        g_out = _make_mock_group(["buf_o"], p_out, is_output=True)
        l_w = AllocFromPoolLine(None, g_work, is_first_pool_usage=True)
        l_o = AllocFromPoolLine(None, g_out, is_first_pool_usage=True)
        l_f = DeallocFromPoolLine(None, g_work, is_last_pool_usage=include_free)
        lines = [l_w, *(extra_between or ()), l_o, l_f]
        planner = SimpleNamespace(
            wrapper=None,
            buffer_groups=[g_work, g_out],
            pools=SimpleNamespace(device_to_pools={torch.device("cuda:0"): [p_out, p_work]}),
        )
        graph = SimpleNamespace(
            graph_inputs={},
            constants={},
            get_output_names=lambda: out_names if out_names is not None else ["buf_o"],
            try_get_buffer=lambda name: SimpleNamespace(
                get_device=lambda: torch.device("cuda:0"), get_numel=lambda: 1024,
            ),
        )
        return planner, lines, graph, l_o

    # Combined mode never tightens.
    planner, lines, graph, l_o = _build()
    with config.patch(memory_pool="combined"):
        out_lines, prefix = memory_planning._hoist_isolated_output_pools(planner, lines, graph=graph)
    assert prefix is None and out_lines is lines and l_o.is_first_pool_usage is True

    # Unplanned CUDA output outside MemoryPlanner forces conservative fallback.
    planner, lines, graph, l_o = _build(out_names=["buf_o", "unplanned_cuda_out"])
    with config.patch(memory_pool="intermediates"):
        out_lines, prefix = memory_planning._hoist_isolated_output_pools(planner, lines, graph=graph)
    assert prefix is None and out_lines is lines and l_o.is_first_pool_usage is True

    # Scope/stream boundary between transient pool and output pool prevents hoisting without mutating lines.
    stream_enter = EnterCudaStreamContextLine.__new__(EnterCudaStreamContextLine)
    planner, lines, graph, l_o = _build(extra_between=[stream_enter])
    with config.patch(memory_pool="intermediates"):
        out_lines, prefix = memory_planning._hoist_isolated_output_pools(planner, lines, graph=graph)
    assert prefix is None and out_lines is lines and l_o.is_first_pool_usage is True

    # Transient pool not destroyed before return forces conservative fallback.
    planner, lines, graph, l_o = _build(include_free=False)
    with config.patch(memory_pool="intermediates"):
        out_lines, prefix = memory_planning._hoist_isolated_output_pools(planner, lines, graph=graph)
    assert prefix is None and out_lines is lines and l_o.is_first_pool_usage is True

    # Symbolic CUDA pool size forces conservative fallback.
    planner, lines, graph, l_o = _build(out_size=sympy.Symbol("s0"))
    with config.patch(memory_pool="intermediates"):
        out_lines, prefix = memory_planning._hoist_isolated_output_pools(planner, lines, graph=graph)
    assert prefix is None and out_lines is lines and l_o.is_first_pool_usage is True


def _run_real_memory_planner(buffer_specs, output_names, line_builder, *, memory_pool="intermediates"):
    """Run the patched ``MemoryPlanner.plan`` and ``PythonWrapperCodegen`` on real CUDA IR on CPU."""
    from torch._inductor import ir
    from torch._inductor.codegen.wrapper import PythonWrapperCodegen
    from torch._inductor.graph import GraphLowering
    from torch._inductor.utils import IndentedBuffer
    from torch._inductor.virtualized import V

    from ignition import runtime_patches

    runtime_patches.apply()
    gm = torch.fx.symbolic_trace(lambda x: x)
    graph = GraphLowering(gm)
    dummy_node = object()
    graph.scheduler = SimpleNamespace(name_to_buf={}, current_node=dummy_node, nodes=[dummy_node])

    with V.set_graph_handler(graph), config.patch(memory_planning=True, memory_pool=memory_pool):
        buffers = {}
        for name, nbytes, device in buffer_specs:
            buf = ir.Buffer(
                name=name,
                layout=ir.FixedLayout(torch.device(device), torch.uint8, [nbytes], [1]),
            )
            graph.register_buffer(buf)
            buffers[name] = buf
        graph.graph_outputs = [ir.StorageBox(buffers[name]) for name in output_names]
        wrapper = PythonWrapperCodegen()
        lines = line_builder(wrapper, buffers)
        planned = MemoryPlanner(wrapper).plan(lines)
        code = IndentedBuffer()
        for line in planned:
            if hasattr(line, "codegen"):
                line.codegen(code)
            else:
                code.writeline(str(line))

    return planned, code.getvalue(), graph


def _parse_pool_codegen(code_str):
    """Extract emitted pool creations and alloc_from_pool uses from generated wrapper code."""
    import re

    creates: list[tuple[int, str, str]] = []
    uses: list[tuple[int, str, str]] = []
    for lineno, text in enumerate(code_str.splitlines()):
        m_create = re.search(r"\b(pool\d+)\s*=\s*empty_strided_cuda\((.+)\)", text)
        if m_create:
            creates.append((lineno, m_create.group(1), m_create.group(2)))
        m_use = re.search(r"\b(\w+)\s*=\s*alloc_from_pool\((pool\d+),", text)
        if m_use:
            uses.append((lineno, m_use.group(1), m_use.group(2)))
    return creates, uses


def _stub_line(base_cls, marker):
    class _Line(base_cls):
        def __init__(self, wrapper):
            self.wrapper = wrapper
            self.node = None

        def codegen(self, code):
            code.writeline(marker)

    return _Line


def test_memory_planner_plan_hoists_cuda_output_pools_end_to_end():
    from torch._inductor.codegen.wrapper import AllocateLine, ExternKernelAllocLine, FreeIfNotReusedLine

    mib = 1 << 20
    kib = 1 << 10
    ext_alloc = _stub_line(ExternKernelAllocLine, "# extern_alloc")

    buffer_specs = [
        ("buf_work", 350 * mib, "cuda:0"),
        ("buf_c0", 25 * mib + 17, "cuda:0"),
        ("buf_c1", 25 * mib, "cuda:0"),
        ("buf_small", 512 * kib, "cuda:0"),
    ]
    outputs = ["buf_c0", "buf_c1", "buf_small"]

    def build_lines(wrapper, bufs):
        return [
            "# header",
            ext_alloc(wrapper),
            AllocateLine(wrapper, bufs["buf_work"]),
            "# compute",
            AllocateLine(wrapper, bufs["buf_c0"]),
            AllocateLine(wrapper, bufs["buf_c1"]),
            AllocateLine(wrapper, bufs["buf_small"]),
            FreeIfNotReusedLine(wrapper, bufs["buf_work"]),
        ]

    _, code_str, graph = _run_real_memory_planner(buffer_specs, outputs, build_lines, memory_pool="intermediates")
    expected_prefix = ((25 * mib + 17 + 511) // 512) * 512 + 25 * mib
    assert graph._flare_carry_prefix_bytes == expected_prefix
    assert sorted(graph._flare_pool_sizes) == sorted((
        ("cuda", 350 * mib),
        ("cuda", 25 * mib + 17),
        ("cuda", 25 * mib),
        ("cuda", 512 * kib),
    ))

    creates, uses = _parse_pool_codegen(code_str)
    # Every pool is created exactly once, and every alloc_from_pool follows its pool creation.
    create_by_pool = {}
    for lineno, pool_name, _ in creates:
        assert pool_name not in create_by_pool, f"duplicate creation for {pool_name}:\n{code_str}"
        create_by_pool[pool_name] = lineno
    assert len(create_by_pool) == 4
    buf_to_pool = {}
    for lineno, buf_name, pool_name in uses:
        assert pool_name in create_by_pool and create_by_pool[pool_name] < lineno, (
            f"{buf_name} used {pool_name} before creation:\n{code_str}"
        )
        buf_to_pool[buf_name] = pool_name

    extern_lineno = code_str.splitlines().index("# extern_alloc")
    work_create = create_by_pool[buf_to_pool["buf_work"]]
    c0_create = create_by_pool[buf_to_pool["buf_c0"]]
    c1_create = create_by_pool[buf_to_pool["buf_c1"]]
    small_create = create_by_pool[buf_to_pool["buf_small"]]
    # Both large carry pools are hoisted ahead of extern_alloc AND buf_work; small output stays unhoisted.
    assert c0_create < c1_create < extern_lineno < work_create < small_create

    # Combined mode never tightens carry_prefix.
    _, _, graph_combined = _run_real_memory_planner(buffer_specs, outputs, build_lines, memory_pool="combined")
    assert graph_combined._flare_carry_prefix_bytes is None

    # Temporal reuse of a non-overlapping intermediate inside an output pool still hoists cleanly.
    _, code_reuse, graph_reuse = _run_real_memory_planner(
        [("buf_work", 100 * mib, "cuda:0"), ("buf_early_tmp", 16 * mib, "cuda:0"), ("buf_c0", 25 * mib, "cuda:0")],
        ["buf_c0"],
        lambda w, b: [
            AllocateLine(w, b["buf_work"]),
            "# k1",
            AllocateLine(w, b["buf_early_tmp"]),
            "# k2",
            FreeIfNotReusedLine(w, b["buf_early_tmp"]),
            "# k3",
            AllocateLine(w, b["buf_c0"]),
            "# k4",
            FreeIfNotReusedLine(w, b["buf_work"]),
        ],
    )
    assert graph_reuse._flare_carry_prefix_bytes == 25 * mib
    creates_r, uses_r = _parse_pool_codegen(code_reuse)
    assert len(creates_r) == 2
    create_r = {pool: ln for ln, pool, _ in creates_r}
    buf_r = {buf: pool for _, buf, pool in uses_r}
    assert buf_r["buf_early_tmp"] == buf_r["buf_c0"]
    assert create_r[buf_r["buf_c0"]] < create_r[buf_r["buf_work"]]
    assert not torch.cuda.is_initialized()


def test_memory_planner_plan_bails_on_unplanned_allocations_all_three_paths():
    from torch._inductor.codegen.wrapper import (
        AllocateLine,
        EnterCudaStreamContextLine,
        ExitCudaStreamContextLine,
        ExternKernelAllocLine,
        FreeIfNotReusedLine,
    )

    mib = 1 << 20
    ext_alloc = _stub_line(ExternKernelAllocLine, "# extern_alloc")
    stream_enter = _stub_line(EnterCudaStreamContextLine, "# stream_enter")
    stream_exit = _stub_line(ExitCudaStreamContextLine, "# stream_exit")
    specs = [("buf_work", 100 * mib, "cuda:0"), ("buf_out", 20 * mib, "cuda:0")]

    # Path 1a: post-dealloc output (oi > last_t_free) with unplanned allocation before first_t.
    _, code_1a, g_1a = _run_real_memory_planner(
        specs,
        ["buf_out"],
        lambda w, b: [
            "# header",
            ext_alloc(w),
            AllocateLine(w, b["buf_work"]),
            "# kernel",
            FreeIfNotReusedLine(w, b["buf_work"]),
            AllocateLine(w, b["buf_out"]),
        ],
    )
    assert g_1a._flare_carry_prefix_bytes is None
    creates_1a, uses_1a = _parse_pool_codegen(code_1a)
    pool_map_1a = {buf: pool for _, buf, pool in uses_1a}
    create_map_1a = {pool: line for line, pool, _ in creates_1a}
    assert create_map_1a[pool_map_1a["buf_work"]] < create_map_1a[pool_map_1a["buf_out"]]

    # Path 1b: post-dealloc output with unplanned allocation between first_t and last_t_free.
    _, _, g_1b = _run_real_memory_planner(
        specs,
        ["buf_out"],
        lambda w, b: [
            AllocateLine(w, b["buf_work"]),
            ext_alloc(w),
            FreeIfNotReusedLine(w, b["buf_work"]),
            AllocateLine(w, b["buf_out"]),
        ],
    )
    assert g_1b._flare_carry_prefix_bytes is None

    # Path 1c: post-dealloc output with unplanned allocation between last_t_free and oi.
    _, _, g_1c = _run_real_memory_planner(
        specs,
        ["buf_out"],
        lambda w, b: [
            AllocateLine(w, b["buf_work"]),
            FreeIfNotReusedLine(w, b["buf_work"]),
            ext_alloc(w),
            AllocateLine(w, b["buf_out"]),
        ],
    )
    assert g_1c._flare_carry_prefix_bytes is None

    # Path 2: hoisted candidate (hoist_target <= oi <= last_t_free) with unplanned alloc before scope barrier.
    _, code_2, g_2 = _run_real_memory_planner(
        specs,
        ["buf_out"],
        lambda w, b: [
            ext_alloc(w),
            stream_enter(w),
            "# aux",
            stream_exit(w),
            AllocateLine(w, b["buf_work"]),
            AllocateLine(w, b["buf_out"]),
            FreeIfNotReusedLine(w, b["buf_work"]),
        ],
    )
    assert g_2._flare_carry_prefix_bytes is None
    creates_2, uses_2 = _parse_pool_codegen(code_2)
    pool_map_2 = {buf: pool for _, buf, pool in uses_2}
    create_map_2 = {pool: line for line, pool, _ in creates_2}
    # Output pool must NOT be hoisted when bailing out.
    assert create_map_2[pool_map_2["buf_work"]] < create_map_2[pool_map_2["buf_out"]]

    # Path 3: early output (oi < hoist_target) behind unplanned allocation before scope barrier.
    _, _, g_3 = _run_real_memory_planner(
        specs,
        ["buf_out"],
        lambda w, b: [
            ext_alloc(w),
            AllocateLine(w, b["buf_out"]),
            stream_enter(w),
            "# aux",
            stream_exit(w),
            AllocateLine(w, b["buf_work"]),
            FreeIfNotReusedLine(w, b["buf_work"]),
        ],
    )
    assert g_3._flare_carry_prefix_bytes is None

    # No-transient device behind unplanned allocation bails out conservatively.
    _, _, g_no_t = _run_real_memory_planner(
        [("buf_out", 20 * mib, "cuda:0")],
        ["buf_out"],
        lambda w, b: [ext_alloc(w), AllocateLine(w, b["buf_out"])],
    )
    assert g_no_t._flare_carry_prefix_bytes is None

    # Positive control: early output strictly ahead of unplanned allocation before scope barrier stays sound.
    _, _, g_early_ok = _run_real_memory_planner(
        specs,
        ["buf_out"],
        lambda w, b: [
            AllocateLine(w, b["buf_out"]),
            ext_alloc(w),
            stream_enter(w),
            "# aux",
            stream_exit(w),
            AllocateLine(w, b["buf_work"]),
            FreeIfNotReusedLine(w, b["buf_work"]),
        ],
    )
    assert g_early_ok._flare_carry_prefix_bytes == 20 * mib

    # Positive control: post-dealloc output with no unplanned allocation stays unhoisted and sound.
    _, code_late_ok, g_late_ok = _run_real_memory_planner(
        specs,
        ["buf_out"],
        lambda w, b: [
            AllocateLine(w, b["buf_work"]),
            "# kernel",
            FreeIfNotReusedLine(w, b["buf_work"]),
            AllocateLine(w, b["buf_out"]),
        ],
    )
    assert g_late_ok._flare_carry_prefix_bytes == 20 * mib
    creates_ok, uses_ok = _parse_pool_codegen(code_late_ok)
    pool_map_ok = {buf: pool for _, buf, pool in uses_ok}
    create_map_ok = {pool: line for line, pool, _ in creates_ok}
    assert create_map_ok[pool_map_ok["buf_work"]] < create_map_ok[pool_map_ok["buf_out"]]


def test_memory_planner_plan_multi_device_interleaved_and_tied_hoist_targets():
    from torch._inductor.codegen.wrapper import (
        AllocateLine,
        EnterCudaStreamContextLine,
        ExternKernelAllocLine,
        FreeIfNotReusedLine,
    )

    mib = 1 << 20
    ext_alloc = _stub_line(ExternKernelAllocLine, "# extern_alloc")
    stream_enter = _stub_line(EnterCudaStreamContextLine, "# stream_enter")
    specs = [
        ("w0", 40 * mib, "cuda:0"),
        ("o0", 16 * mib, "cuda:0"),
        ("w1", 50 * mib, "cuda:1"),
        ("o1", 20 * mib, "cuda:1"),
    ]

    def _assert_valid_two_device_codegen(code_str):
        creates, uses = _parse_pool_codegen(code_str)
        create_by_pool = {}
        for lineno, pool_name, _ in creates:
            assert pool_name not in create_by_pool, f"duplicate creation for {pool_name}:\n{code_str}"
            create_by_pool[pool_name] = lineno
        assert len(create_by_pool) == 4, f"expected 4 pool creations:\n{code_str}"
        buf_to_pool = {}
        for lineno, buf_name, pool_name in uses:
            assert pool_name in create_by_pool and create_by_pool[pool_name] < lineno, (
                f"{buf_name} used {pool_name} before creation:\n{code_str}"
            )
            buf_to_pool[buf_name] = pool_name
        assert create_by_pool[buf_to_pool["o0"]] < create_by_pool[buf_to_pool["w0"]]
        assert create_by_pool[buf_to_pool["o1"]] < create_by_pool[buf_to_pool["w1"]]
        return create_by_pool, buf_to_pool

    # Layout 1: interleaved devices (hoist_target_d0=0 < hoist_target_d1=1 <= first_create_idx[o0]=2).
    _, code_interleaved, g_interleaved = _run_real_memory_planner(
        specs,
        ["o0", "o1"],
        lambda w, b: [
            AllocateLine(w, b["w0"]),
            AllocateLine(w, b["w1"]),
            AllocateLine(w, b["o0"]),
            FreeIfNotReusedLine(w, b["w0"]),
            AllocateLine(w, b["o1"]),
            FreeIfNotReusedLine(w, b["w1"]),
        ],
    )
    assert g_interleaved._flare_carry_prefix_bytes == 36 * mib
    _assert_valid_two_device_codegen(code_interleaved)

    # Layout 2: tied hoist_target=0 via preceding unplanned allocation.
    _, code_tied, g_tied = _run_real_memory_planner(
        specs,
        ["o0", "o1"],
        lambda w, b: [
            ext_alloc(w),
            AllocateLine(w, b["w0"]),
            AllocateLine(w, b["o0"]),
            FreeIfNotReusedLine(w, b["w0"]),
            AllocateLine(w, b["w1"]),
            AllocateLine(w, b["o1"]),
            FreeIfNotReusedLine(w, b["w1"]),
        ],
    )
    assert g_tied._flare_carry_prefix_bytes == 36 * mib
    create_tied, buf_tied = _assert_valid_two_device_codegen(code_tied)
    ext_lineno = code_tied.splitlines().index("# extern_alloc")
    assert create_tied[buf_tied["o0"]] < create_tied[buf_tied["o1"]] < ext_lineno

    # Layout 3: atomic bail-out when device 0 is hoistable but device 1 crosses a scope barrier.
    _, code_bail, g_bail = _run_real_memory_planner(
        specs,
        ["o0", "o1"],
        lambda w, b: [
            AllocateLine(w, b["w0"]),
            AllocateLine(w, b["o0"]),
            FreeIfNotReusedLine(w, b["w0"]),
            AllocateLine(w, b["w1"]),
            stream_enter(w),
            AllocateLine(w, b["o1"]),
            FreeIfNotReusedLine(w, b["w1"]),
        ],
    )
    assert g_bail._flare_carry_prefix_bytes is None
    creates_bail, uses_bail = _parse_pool_codegen(code_bail)
    create_bail = {p: ln for ln, p, _ in creates_bail}
    buf_bail = {buf: p for _, buf, p in uses_bail}
    assert len(creates_bail) == 4
    # Neither device is partially mutated on bail-out.
    assert create_bail[buf_bail["w0"]] < create_bail[buf_bail["o0"]]
    assert create_bail[buf_bail["w1"]] < create_bail[buf_bail["o1"]]


def test_standalone_compile_intermediates_cpu_round_trip():
    import pickle
    from torch._inductor import standalone_compile
    from torch._inductor.standalone_compile import AOTCompiledArtifact
    from torch.fx.experimental.proxy_tensor import make_fx

    from ignition import runtime_patches

    runtime_patches.apply()
    a = torch.randn(128, 64, dtype=torch.float32, device="cpu")
    b = torch.randn(64, 256, dtype=torch.float32, device="cpu")
    c = torch.randn(256, 128, dtype=torch.float32, device="cpu")

    def forward(x, w1, w2):
        return (torch.mm(torch.mm(x, w1), w2),)

    module = make_fx(forward)(a, b, c)
    compiled = standalone_compile(
        module,
        [a, b, c],
        dynamic_shapes="from_example_inputs",
        aot=True,
        options={"config_patches": {"memory_planning": True, "memory_pool": "intermediates", "compile_threads": 1}},
    )
    serialized = compiled.serialize()
    entry, _, _ = pickle.loads(serialized)
    graph = entry.compiled_fw.result
    assert graph._flare_carry_prefix_bytes == 0
    assert sorted(graph._flare_pool_sizes) == [
        ("cpu", 128 * 128 * 4),
        ("cpu", 128 * 256 * 4),
    ]
    deserialized = AOTCompiledArtifact.deserialize(serialized)
    (actual,) = deserialized(a, b, c)
    torch.testing.assert_close(actual, forward(a, b, c)[0])

