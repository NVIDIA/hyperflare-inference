# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Build the b12x graph workload consumed by the standalone Rust replay test."""

import argparse
import ctypes as C
import json
from pathlib import Path
from signing import publisher

TENSOR_MAP_SIZE = 128  # sizeof(CUtensorMap)


def operand_pointers(raw, spans, operand_offsets, is_device_address):
    """Return (byte offset, operand) for each device address in one kernel parameter."""
    is_tensor_map = len(raw) == TENSOR_MAP_SIZE
    found = []
    for position in (0,) if is_tensor_map else range(0, len(raw) - 7, 4):
        value = int.from_bytes(raw[position:position + 8], "little")
        name = next((n for n, (start, end) in spans.items() if start <= value < end), None)
        if name is None:
            # Zero is never a live allocation; any other unmatched value must not be a device address.
            assert value == 0 or not is_device_address(value), (
                f"untracked device address {value:#x} at byte {position}"
            )
            continue
        assert name in operand_offsets, f"byte {position} points at non-operand {name}"
        delta = value - spans[name][0]
        assert delta == operand_offsets[name], f"byte {position} points at {name}+{delta}"
        assert position % 8 == 0, f"unaligned pointer to {name} at byte {position}"
        found.append((position, name))
    assert found or not is_tensor_map, "tensor map base is not a fixture operand"
    return found


def prepare(root, shard_size=64 << 30, legacy=False, *, capacity=65, allocation_padding=0,
            weight_delta=0., layer_groups=False, recorded_graphs=False):
    import torch
    from ignition.preparation.module_images import ModuleImages

    torch.cuda.set_device(0)
    with ModuleImages() as images:
        _prepare(root, images, shard_size, legacy, capacity, allocation_padding,
                 weight_delta, layer_groups, recorded_graphs)


def _prepare(root, images, shard_size, legacy, capacity, allocation_padding,
             weight_delta, layer_groups, recorded_graphs):
    import torch
    import cutlass
    from cuda.bindings import driver as cuda
    try:
        from b12x._lib.dense_gemm import _DenseGemmPolicy, _get_compiled_dense_gemm
    except ImportError:
        from b12x._lib.dense_gemm.config import _DenseGemmPolicy
        from b12x._lib.dense_gemm.compile import _get_compiled_dense_gemm
    from ignition.preparation.rebuild_manifest import declare_weights
    from ignition.preparation.runtime_core import Allocation, Argument, Kernel, Reference, Relocation, RuntimeCore
    from fixture_frontend import server_config

    torch.cuda.set_device(0)
    torch.manual_seed(21)
    assert capacity >= 65
    address_padding = torch.empty(allocation_padding, dtype=torch.uint8, device="cuda")
    settings = dict(
        n=128, k=128, l=1, c_l=1, a_major="k", b_major="k", c_major="n",
        ab_dtype=cutlass.Float8E4M3FN, sf_dtype=cutlass.Float8E8M0FNU,
        c_dtype=cutlass.BFloat16, alpha_dtype=cutlass.Float32, sf_vec_size=32,
        mma_k=32, tile_k=128, mma_tiler_mn=(64, 128), cluster_shape_mn=(1, 1),
        policy=_DenseGemmPolicy(False, False, False, 1, False, False),
        sm_count=torch.cuda.get_device_properties(0).multi_processor_count,
        sm_version="sm_120", load_path="tma", swap_ab=False, sfb_k_reuse=False,
        b_tile_major=False, plain_fp8=True, alpha_is_one=True,
    )
    gemm = _get_compiled_dense_gemm(**settings)
    other_gemm = _get_compiled_dense_gemm(**{**settings, "n": 256})
    inputs = torch.randn(65, 128, 1, device="cuda").to(torch.float8_e4m3fn)
    if capacity > 65:
        expanded = torch.zeros(capacity, 128, 1, dtype=torch.float8_e4m3fn, device="cuda")
        expanded[:65].copy_(inputs)
        inputs = expanded
    tensors = {
        "input": inputs,
        "weight": torch.randn(128, 128, 1, device="cuda").to(torch.float8_e4m3fn),
        "scale": torch.zeros(1024, dtype=torch.uint8, device="cuda").view(torch.float8_e8m0fnu),
        "alpha": torch.ones(1, dtype=torch.float32, device="cuda"),
        "scratch": torch.zeros(capacity, 128, 1, dtype=torch.bfloat16, device="cuda"),
    }
    if weight_delta:
        tensors["weight"][0, 0, 0] = tensors["weight"][0, 0, 0].float() + weight_delta
    other_weight = torch.zeros((256, 128, 1), dtype=torch.float8_e4m3fn, device="cuda")
    other_output = torch.zeros((64, 256, 1), dtype=torch.bfloat16, device="cuda")
    other_gemm(tensors["input"][:64], other_weight, tensors["scale"], tensors["scale"],
               other_output, tensors["alpha"])
    graphs = {}

    def run(rows):
        source, scratch = tensors["input"][1:rows + 1], tensors["scratch"][1:rows + 1]
        scratch.zero_()
        gemm(source, tensors["weight"], tensors["scale"], tensors["scale"],
             scratch, tensors["alpha"])
        tensors[f"rows_{rows}"].copy_(scratch)

    for rows in (32, 64):
        output = torch.zeros(rows, 128, 1, dtype=torch.bfloat16, device="cuda")
        tensors[f"rows_{rows}"] = output
        run(rows)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph(keep_graph=True)
        with torch.cuda.graph(graph):
            run(rows)
        graph.instantiate()
        graphs[f"rows_{rows}"] = graph
        graph.replay()
        torch.cuda.synchronize()
        (root / f"expected-{rows}.bin").write_bytes(output.view(torch.uint8).cpu().numpy().tobytes())
    status, nodes, count = cuda.cuGraphGetNodes(cuda.CUgraph(graph.raw_cuda_graph()), 64)
    assert not status and count == 3
    kernel_nodes = [node for node in nodes[:count] if cuda.cuGraphNodeGetType(node)[1] == 0]
    assert len(kernel_nodes) == 2
    parameters = [cuda.cuGraphKernelNodeGetParams(node)[1] for node in kernel_nodes]
    params, = [p for p in parameters if cuda.cuFuncGetName(p.func)[1].startswith(b"kernel_cutlass_")]
    fill, = [p for p in parameters if b"FillFunctor" in cuda.cuFuncGetName(p.func)[1]]
    assert not status
    function = int(params.func)
    status, symbol = cuda.cuFuncGetName(params.func)
    assert not status
    pointers = C.cast(params.kernelParams, C.POINTER(C.c_void_p))
    sizes = []
    for index in range(64):
        status, offset, size = cuda.cuFuncGetParamInfo(params.func, index)
        if status:
            assert status == cuda.CUresult.CUDA_ERROR_INVALID_VALUE
            break
        sizes.append(size)
    # Inspect captured kernel parameter bytes directly so the fixture tracks
    # b12x dense_gemm ABI layout changes while rejecting untracked device
    # pointers, non-operand hits, misaligned pointers, and missing tensor maps.
    assert sizes, "dense_gemm kernel reported no parameters"
    operand_offsets = {"input": 128, "weight": 0, "scale": 0, "alpha": 0, "scratch": 256}
    spans = {
        name: (tensor.data_ptr(), tensor.data_ptr() + tensor.numel() * tensor.element_size())
        for name, tensor in tensors.items()
    }
    def is_device_address(value):
        status = cuda.cuMemGetAddressRange(value)[0]
        assert status in (cuda.CUresult.CUDA_SUCCESS, cuda.CUresult.CUDA_ERROR_NOT_FOUND), (
            f"cuMemGetAddressRange({value:#x}) failed with {status}"
        )
        return status == cuda.CUresult.CUDA_SUCCESS

    assert is_device_address(spans["input"][0])
    def reference(name):
        return Reference(name, operand_offsets.get(name, 0))
    arguments = []
    relocated = set()
    map_index = {}
    for index, size in enumerate(sizes):
        found = operand_pointers(C.string_at(pointers[index], size), spans, operand_offsets, is_device_address)
        relocated.update(name for _, name in found)
        if size == TENSOR_MAP_SIZE:
            name = found[0][1]
            map_index.setdefault(name, index)
            relocations = (Relocation(0, reference(name), "tensor_map"),)
        else:
            relocations = tuple(Relocation(offset, reference(name)) for offset, name in found)
        arguments.append(Argument(size, relocations))
    assert relocated == operand_offsets.keys(), f"operands not passed: {operand_offsets.keys() - relocated}"
    assert {"input", "weight", "scratch"} <= map_index.keys(), f"tensor maps found: {map_index}"
    descriptor = C.string_at(pointers[map_index["input"]], TENSOR_MAP_SIZE)
    tensors["descriptor"] = torch.tensor(list(descriptor), dtype=torch.uint8, device="cuda")
    table_targets = (reference("input"), reference("weight"), reference("scratch"), reference("descriptor"))
    tensors["pointers"] = torch.tensor([tensors[r.allocation].data_ptr() + r.offset for r in table_targets],
                                      dtype=torch.int64, device="cuda")
    storage_relocations = {
        "descriptor": (Relocation(0, reference("input"), "tensor_map"),),
        "pointers": tuple(Relocation(index * 8, target) for index, target in enumerate(table_targets)),
    }
    tensors["payload"] = (torch.arange((20 << 20) + 17, device="cuda", dtype=torch.int32) % 251).to(torch.uint8)
    allocations = [Allocation(name, tensor.data_ptr(), tensor.numel() * tensor.element_size(),
                             initialize="zero" if name == "scratch" or name.startswith("rows_") else "snapshot",
                             relocations=storage_relocations.get(name, ()))
                   for name, tensor in tensors.items()]
    fill_arguments = (Argument(4), Argument(2), Argument(8, (Relocation(0, reference("scratch")),)))
    reference_graphs = graphs.copy()
    if recorded_graphs == "template":
        import flare_heliopause
        from ignition.preparation.runtime_core import RecordedExportGraph

        pool = torch.cuda.MemPool()
        context, _ = flare_heliopause.current_context()
        for rows in (32, 64):
            graph = torch.cuda.CUDAGraph(keep_graph=True)
            with torch.cuda.graph(graph, pool=pool):
                run(rows)
            recorded = images.native.record_template(int(graph.raw_cuda_graph()), 1)
            graphs[f"rows_{rows}"] = RecordedExportGraph(images.native, recorded, context, (pool,), (gemm,))
            graph.reset()
    elif recorded_graphs:
        from ignition.preparation.runtime_core import capture_graph, instantiate_graph

        for rows in (32, 64):
            graph = capture_graph(retain_graphs=True)
            with torch.cuda.graph(graph):
                run(rows)
            instantiate_graph(graph)
            graphs[f"rows_{rows}"].reset()
            graphs[f"rows_{rows}"] = graph
            try:
                graph.raw_cuda_graph()
            except RuntimeError:
                pass
            else:
                raise AssertionError("recorded graph retained its CUDA template")
    core = RuntimeCore(allocations=allocations, modules={}, recorder=images.native,
                             kernels=[Kernel(function, "dense", tuple(arguments)),
                                      Kernel(int(fill.func), "fill", fill_arguments)],
                             owners=(gemm, tensors, address_padding))
    declared = (declare_weights({"weight": tensors["weight"], "alpha": tensors["alpha"]},
                               components={"weight": "layer-000", "alpha": "layer-001"})
                if layer_groups else declare_weights({"weight": tensors["weight"]},
                                                     components=("weight",)))
    core.write(root / ("rank.json" if legacy else "core"), graphs,
                  publisher=None if legacy else publisher(), sources=legacy,
                  server=server_config(root),
                  rebuild_weights={"weight": tensors["weight"]} if legacy else declared)
    if legacy:
        from signing import publish_captured_legacy
        publish_captured_legacy(root / "core", root / "rank.json", shard_size=shard_size)
    tensors["input"].copy_((tensors["input"].float() * 0.25 + 0.5).to(torch.float8_e4m3fn))
    (root / "modified-input.bin").write_bytes(tensors["input"].view(torch.uint8).cpu().numpy().tobytes())
    for rows in (32, 64):
        (reference_graphs if recorded_graphs == "template" else graphs)[f"rows_{rows}"].replay()
        torch.cuda.synchronize()
        (root / f"modified-{rows}.bin").write_bytes(tensors[f"rows_{rows}"].view(torch.uint8).cpu().numpy().tobytes())
    (root / "expected.json").write_text(json.dumps({
        "addresses": {name: tensor.data_ptr() for name, tensor in tensors.items()},
        "outputs": {f"rows_{rows}": f"expected-{rows}.bin" for rows in (32, 64)},
        "modified_outputs": {f"rows_{rows}": f"modified-{rows}.bin" for rows in (32, 64)},
        "pointers": [{"allocation": ref.allocation, "offset": ref.offset} for ref in table_targets],
    }))
    print(f"exported {len(graphs)} b12x graphs and {len(allocations)} allocations", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--shard-size", type=int, default=64 << 30)
    parser.add_argument("--legacy", action="store_true")
    parser.add_argument("--recorded-graphs", nargs="?", choices=("executable", "template"), const="executable", default=False)
    args = parser.parse_args()
    args.directory.mkdir(parents=True, exist_ok=True)
    prepare(args.directory, args.shard_size, args.legacy, recorded_graphs=args.recorded_graphs)
