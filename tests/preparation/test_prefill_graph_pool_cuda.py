# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Live CUDA verification of export-time graph-pool splitting and Heliopause disposable_scratch certification."""

from __future__ import annotations

import json
import os
from pathlib import Path
import struct
import subprocess
import sys
from types import SimpleNamespace
from contextlib import nullcontext

import pytest
import torch

pytestmark = pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1",
    reason="requires an explicitly assigned CUDA device",
)


def _pool_segments(pool_id):
    target = tuple(pool_id)
    return [
        segment
        for segment in torch.cuda.memory_snapshot(include_traces=False)
        if tuple(segment.get("segment_pool_id", ())) == target
    ]


def _decode_graph_references(path: Path, graph_name: str):
    """Return (alloc_names, raw_u64_values) referenced by nodes of `graph_name` in a sources rank.json."""
    from ignition.preparation import runtime_core_pb2 as proto
    from ignition.preparation.core_file import read_sources

    index, locate = read_sources(path)
    bundle = index.ranks[0]
    desc = next(g for g in bundle.graphs if g.name == graph_name)
    contents = bytearray()
    for source, offset, nbytes in locate(bundle.resources[desc.resource]):
        with source.open("rb") as handle:
            handle.seek(offset)
            contents.extend(handle.read(nbytes))
    cursor = 0
    referenced_allocs = set()
    raw_u64s = []
    for _ in range(desc.node_count):
        (size,) = struct.unpack_from("<I", contents, cursor)
        cursor += 4
        node = proto.Node.FromString(bytes(contents[cursor : cursor + size]))
        cursor += size
        op = node.WhichOneof("operation")
        if op == "kernel":
            for arg in node.kernel.arguments:
                for reloc in arg.relocations:
                    referenced_allocs.add(reloc.target.allocation)
                data = arg.data
                for off in range(0, max(0, len(data) - 7)):
                    raw_u64s.append(struct.unpack_from("<Q", data, off)[0])
            for attr in node.kernel.attributes:
                for reloc in attr.value.relocations:
                    referenced_allocs.add(reloc.target.allocation)
        elif op == "copy":
            referenced_allocs.add(node.copy.source.allocation)
            referenced_allocs.add(node.copy.destination.allocation)
        elif op == "memset":
            referenced_allocs.add(node.memset.destination.allocation)
        elif op == "batch_mem_op":
            for entry in node.batch_mem_op.ops:
                if entry.HasField("address"):
                    referenced_allocs.add(entry.address.allocation)
    return referenced_allocs, raw_u64s


def _run_mixed_catalog_export_check(tmp_path: Path, *, split_phase_pools: bool = True) -> None:
    from ignition.preparation.capture import capture_forwards, reset_captured_graphs
    from ignition.preparation.core_storage import CoreStorage
    from ignition.preparation.execution import GraphSignature, PreparedExecution
    from ignition.preparation.module_images import ModuleImages
    from ignition.preparation.runtime_core import Allocation, RuntimeCore, export_model

    root = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(root / "helios" / "tests"))
    from fixture_frontend import server_config
    from signing import publisher

    torch.cuda.set_device(0)
    previous_blas = torch.backends.cuda.preferred_blas_library()
    torch.backends.cuda.preferred_blas_library("cublaslt")
    try:
        with ModuleImages() as images, CoreStorage() as storage:
            weight = torch.randn((512, 512), device="cuda", dtype=torch.bfloat16)
            source = torch.randn((512, 512), device="cuda", dtype=torch.bfloat16)
            decode_out = torch.zeros_like(source)
            prefill_out = torch.zeros((1024,), device="cuda", dtype=torch.float32)
            vision_out = torch.zeros((1024,), device="cuda", dtype=torch.float32)
            frame = torch.zeros(1, device="cuda", dtype=torch.int32)
            sequence = torch.zeros(1, device="cuda", dtype=torch.int64)
            records = torch.zeros((2, 1, 24), device="cuda", dtype=torch.int64)

            def decode_forward():
                # 16 MiB decode-local temporary + cuBLAS matmul into cublas_workspace_pool.
                scratch = torch.empty((4 * 1024 * 1024,), dtype=torch.float32, device="cuda")
                scratch.fill_(1.25)
                torch.mm(source, weight, out=decode_out)
                decode_out[0, :512].add_(scratch[:512].to(torch.bfloat16))

            def prefill_forward():
                # 96 MiB prefill-local temporary routed to prefill_graph_pool when splitting is enabled.
                scratch = torch.empty((24 * 1024 * 1024,), dtype=torch.float32, device="cuda")
                scratch.fill_(2.5)
                prefill_out.copy_(scratch[:1024] + 1.0)

            def vision_forward():
                # 32 MiB vision-local temporary reuses the 96 MiB segment.
                scratch = torch.empty((8 * 1024 * 1024,), dtype=torch.float32, device="cuda")
                scratch.fill_(3.5)
                vision_out.copy_(scratch[:1024] + 2.0)

            signatures = {
                "prefill": GraphSignature("prefill", 1, 128, ("source",)),
                "vision": GraphSignature("vision", 1, 64, ("source",)),
                "decode": GraphSignature("decode", 1, 1, ("source",)),
            }
            stream = torch.cuda.Stream()
            graphs, _ = capture_forwards(
                {
                    "prefill": prefill_forward,
                    "vision": vision_forward,
                    "decode": decode_forward,
                },
                signatures,
                session=SimpleNamespace(capture=nullcontext),
                device=0,
                stream=stream,
                pool=storage.graph_pool.id,
                warmup_storage=storage,
                retain_graphs=True,
                compile_decoder=False,
                split_phase_pools=split_phase_pools,
            )
            try:
                decode_segs = _pool_segments(storage.graph_pool.id)
                ws_segs = _pool_segments(storage.cublas_workspace_pool().id)
                assert decode_segs, "expected live segment in graph_pool"
                assert ws_segs, "expected live segment in cublas_workspace_pool"
                decode_bytes = sum(s["total_size"] for s in decode_segs)
                decode_addrs = {s["address"] for s in decode_segs}
                ws_addrs = {s["address"] for s in ws_segs}

                if not split_phase_pools:
                    assert storage._prefill_graph_pool is None, (
                        "default single-pool capture must not create prefill_graph_pool"
                    )
                    assert (96 << 20) <= decode_bytes <= (104 << 20), (
                        f"single-pool capture must share one ~98 MiB segment, got {decode_bytes >> 20} MiB"
                    )
                    prefill_segs = []
                    prefill_addrs = set()
                    prefill_ranges = []
                else:
                    prefill_pool = storage._prefill_graph_pool
                    assert prefill_pool is not None, (
                        "opt-in split_phase_pools=True must lazily create prefill_graph_pool"
                    )
                    prefill_segs = _pool_segments(prefill_pool.id)
                    assert prefill_segs, "expected live segment in prefill_graph_pool"
                    prefill_bytes = sum(s["total_size"] for s in prefill_segs)
                    assert (16 << 20) <= decode_bytes <= (36 << 20), (
                        f"decode graph_pool must stay compact (~16-32 MiB), got {decode_bytes >> 20} MiB"
                    )
                    assert prefill_bytes >= (96 << 20), (
                        f"prefill_graph_pool must hold 96 MiB scratch, got {prefill_bytes >> 20} MiB"
                    )
                    prefill_addrs = {s["address"] for s in prefill_segs}
                    # Verify strict address disjointness between decode and prefill pools.
                    decode_ranges = [(s["address"], s["address"] + s["total_size"]) for s in decode_segs]
                    prefill_ranges = [(s["address"], s["address"] + s["total_size"]) for s in prefill_segs]
                    for d_lo, d_hi in decode_ranges:
                        for p_lo, p_hi in prefill_ranges:
                            assert d_hi <= p_lo or p_hi <= d_lo, (
                                f"decode pool {d_lo:#x}..{d_hi:#x} overlaps prefill pool {p_lo:#x}..{p_hi:#x}"
                            )

                buffers = dict(
                    source=source,
                    weight=weight,
                    decode_out=decode_out,
                    prefill_out=prefill_out,
                    vision_out=vision_out,
                    frame_index=frame,
                    submission_sequence=sequence,
                    completion_records=records,
                )
                prepared = PreparedExecution(
                    device=0,
                    graphs=graphs,
                    buffers=buffers,
                    max_active=1,
                    signatures=signatures,
                    resources=(storage,),
                )

                # 1. Export via RuntimeCore.write (sources=True) and inspect manifest + decode nodes.
                granule = storage.granularity
                allocations = []
                zero_ranges = []
                for idx, mapping in enumerate(sorted(storage.mappings.values(), key=lambda m: m.address)):
                    is_decode = mapping.address in decode_addrs
                    is_prefill = mapping.address in prefill_addrs
                    is_ws = mapping.address in ws_addrs
                    if is_decode:
                        name = f"decode-pool-{idx}"
                    elif is_prefill:
                        name = f"prefill-pool-{idx}"
                    elif is_ws:
                        name = f"cublas-ws-{idx}"
                    else:
                        name = f"device-{idx}"
                    if is_decode or is_prefill or is_ws:
                        zero_ranges.append((mapping.address, mapping.nbytes))
                    allocations.append(
                        Allocation(
                            name,
                            mapping.address,
                            mapping.nbytes,
                            alignment=granule,
                            preserve_address=True,
                            disposable_scratch=(is_decode or is_prefill),
                        )
                    )
                sources_path = tmp_path / "rank.json"
                package = RuntimeCore(
                    allocations=allocations,
                    modules={},
                    kernels=(),
                    recorder=images.native,
                    owners=(prepared, storage),
                )
                package.write(
                    sources_path,
                    prepared.graphs,
                    execution=prepared.export_manifest(),
                    sources=True,
                    zero_ranges=zero_ranges,
                )
                manifest = json.loads(sources_path.read_text())
                rank_allocs = manifest["index"]["ranks"][0]["allocations"]
                by_name = {a["name"]: a for a in rank_allocs}
                decode_exported = [a for n, a in by_name.items() if n.startswith("decode-pool-")]
                prefill_exported = [a for n, a in by_name.items() if n.startswith("prefill-pool-")]
                ws_exported = [a for n, a in by_name.items() if n.startswith("cublas-ws-")]
                other_exported = [
                    a
                    for n, a in by_name.items()
                    if not n.startswith(("decode-pool-", "prefill-pool-", "cublas-ws-"))
                ]
                assert decode_exported and all(
                    a["disposable_scratch"] is True and not a["data_spans"] and a["file"] is None
                    for a in decode_exported
                ), f"expected certified decode pool allocations, got {decode_exported}"
                if split_phase_pools:
                    assert prefill_exported and all(
                        a["disposable_scratch"] is True and not a["data_spans"] and a["file"] is None
                        for a in prefill_exported
                    ), f"expected certified prefill pool allocations, got {prefill_exported}"
                else:
                    assert not prefill_exported
                assert ws_exported and all(
                    a["disposable_scratch"] is False and not a["data_spans"]
                    for a in ws_exported
                ), f"cublas workspace must never be disposable_scratch: {ws_exported}"
                assert other_exported and all(
                    a["disposable_scratch"] is False for a in other_exported
                ), f"weight/buffer allocations must never be disposable_scratch: {other_exported}"

                if split_phase_pools:
                    # Verify ZERO decode graph node references any VA or allocation inside prefill_graph_pool.
                    decode_ref_allocs, decode_raw_u64s = _decode_graph_references(sources_path, "decode")
                    prefill_alloc_names = {a["name"] for a in prefill_exported}
                    assert decode_ref_allocs.isdisjoint(prefill_alloc_names), (
                        f"decode graph referenced prefill_graph_pool allocation: {decode_ref_allocs & prefill_alloc_names}"
                    )
                    for val in decode_raw_u64s:
                        for p_lo, p_hi in prefill_ranges:
                            assert not (p_lo <= val < p_hi), (
                                f"decode graph kernel argument contains VA {val:#x} inside prefill_graph_pool {p_lo:#x}..{p_hi:#x}"
                            )

                # 2. Export a full signed payload .core via export_model() with a complete ModelContract.
                from ignition.preparation import contract as c, runtime_core_pb2 as p

                state_pool = storage.device_allocate(
                    "state_pool", (3, 32), torch.uint8, group="STATE_ROWS", maximum=3
                )
                pages = storage.device_allocate(
                    "pages", (16, 16), torch.uint8, group="KV_PAGES", maximum=16
                )
                export_buffers = {**buffers, "state_pool": state_pool, "pages": pages}
                view = c.state_view("state_pool", 32)
                cache_regions = [
                    dict(kind=p.CONTINUATION_STATE, storage=view, tokens_per_record=1, window_tokens=0),
                    dict(
                        kind=p.PAGED_KEY_VALUE,
                        storage=c.state_view("pages", 16),
                        tokens_per_record=64,
                        window_tokens=0,
                    ),
                ]
                model_contract = c.model_contract(
                    vocabulary=2,
                    input_vocabulary=2,
                    page_tokens=64,
                    page_tables=[],
                    regions=cache_regions,
                    graphs=[
                        dict(
                            graph=name,
                            kind=p.GraphOperation.Value(sig.kind.upper()),
                            inputs=[],
                            state=[dict(view=view, access=p.READ_WRITE)],
                            state_rows_per_request=1,
                            embedding_tables=[],
                            tuned_bindings=[],
                        )
                        for name, sig in signatures.items()
                    ],
                    vision=dict(
                        feature_slots=1,
                        features_per_request=1,
                        max_images=1,
                        patches_per_feature=64,
                        patch_capacities=[64],
                    ),
                    frontend=c.frontend(
                        tools=p.QWEN_CODER,
                        assistant_marker="assistant",
                        message_end_markers=[],
                        prefix_boundary=c.prefix_boundary([]),
                    ),
                )
                prepared_export = PreparedExecution(
                    device=0,
                    graphs=graphs,
                    buffers=export_buffers,
                    max_active=1,
                    signatures=signatures,
                    resources=(storage,),
                )
                prepared_export.server_config = {
                    **server_config(tmp_path),
                    "model_id": "prefill-pool-split-fixture",
                    "identity": "42" * 32,
                    "model_contract": model_contract,
                    "max_sequence_tokens": 128,
                    "prefill_chunk_size": 128,
                    "pages": 16,
                    "state_rows": 3,
                    "snapshots": 2,
                    "page_tokens": 64,
                    "reserve_bytes": 0,
                }
                prepared_export.core_data = None
                core_dir = tmp_path / "signed_core"
                exported = export_model(
                    prepared_export,
                    images,
                    storage,
                    core_dir,
                    options={},
                    publisher=publisher(),
                )
                certified_addrs = {a.address for a in exported.allocations if a.disposable_scratch}
                assert decode_addrs <= certified_addrs, (
                    f"export_model did not certify decode graph_pool: {decode_addrs} vs {certified_addrs}"
                )
                assert prefill_addrs <= certified_addrs, (
                    f"export_model did not certify prefill_graph_pool: {prefill_addrs} vs {certified_addrs}"
                )
                assert ws_addrs.isdisjoint(certified_addrs), (
                    f"export_model erroneously certified cublas_workspace_pool: {ws_addrs & certified_addrs}"
                )
                assert (core_dir / "model.safetensors").is_file()
            finally:
                reset_captured_graphs(graphs, drain_device=0)
    finally:
        torch.backends.cuda.preferred_blas_library(previous_blas)


@pytest.mark.parametrize("split_phase_pools", [False, True])
def test_mixed_catalog_pool_split_and_certified_export_cuda(tmp_path, split_phase_pools):
    """Run default single-pool and opt-in split mixed-catalog export checks in isolated subprocesses."""
    subprocess.run(
        [
            sys.executable,
            "-c",
            "from pathlib import Path; import sys; "
            "from tests.preparation.test_prefill_graph_pool_cuda import _run_mixed_catalog_export_check; "
            "_run_mixed_catalog_export_check(Path(sys.argv[1]), split_phase_pools=(sys.argv[2] == '1'))",
            str(tmp_path),
            "1" if split_phase_pools else "0",
        ],
        check=True,
        timeout=180,
        cwd=Path(__file__).resolve().parents[2],
    )
