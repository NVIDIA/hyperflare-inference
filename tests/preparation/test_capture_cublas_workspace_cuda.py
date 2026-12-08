# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Captured graphs bind their cuBLASLt workspace from recorded storage.

Warmups and pre-capture callbacks run on a dedicated stream because
PyTorch caches one cuBLASLt workspace per (handle, stream). Keeping
their workspaces off the capture stream leaves the capture stream's
cache empty, so the first capture allocates its workspace inside the
recording pool and the cache retains it for every later call into the
pool. The test uses plain MemPools for transient storage and the
shared graph pool handle so it needs no package-export resources.
"""

import os
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch

pytestmark = pytest.mark.skipif(os.environ.get("FLARE_RUN_CUDA_TESTS") != "1",
                              reason="requires an explicitly assigned CUDA device")


def _active_pool_blocks(pool):
    from ignition.preparation.core_storage import _pool_memory_snapshot

    return {block["address"]: block
            for segment in _pool_memory_snapshot(pool)
            for block in segment["blocks"]
            if block["state"] == "active_allocated"}


def test_first_capture_binds_workspace_from_the_recording_pool():
    from ignition.preparation import capture as _capture
    from ignition.preparation.capture import capture_forwards
    from ignition.preparation.execution import GraphSignature

    torch.cuda.set_device(0)
    previous_blas = torch.backends.cuda.preferred_blas_library()
    torch.backends.cuda.preferred_blas_library("cublaslt")
    try:
        source = torch.randn((512, 512), device="cuda").bfloat16()
        weight = torch.randn((512, 512), device="cuda").bfloat16()
        expected = torch.mm(source, weight)
        output = torch.empty_like(source)

        def forward():
            torch.mm(source, weight, out=output)

        pool = torch.cuda.graph_pool_handle()
        session = SimpleNamespace(capture=nullcontext)

        transients = []

        def capture(stream, before_run=None):
            # Each call owns a separate transient pool, matching the
            # per-preparation lifetime of production transient storage.
            transient = torch.cuda.MemPool()
            transients.append(transient)
            storage = SimpleNamespace(
                transient=lambda: torch.cuda.use_mem_pool(transient))
            return capture_forwards(
                {"decode": forward}, {"decode": GraphSignature("decode", 1, 1)},
                session=session, device=0, stream=stream, pool=pool,
                warmup_storage=storage, compile_decoder=False, before_run=before_run)

        graphs = []
        stream = torch.cuda.Stream()
        first_call, _ = capture(stream)
        graphs.append(first_call)
        try:
            # The forward allocates nothing itself, so an active block in the
            # shared graph pool can only be the captured cuBLASLt workspace.
            # If warmups ran on the capture stream, the graph would keep the
            # transient warmup workspace's address and the pool would stay
            # empty.
            first = _active_pool_blocks(pool)
            assert first, ("no cuBLASLt workspace was recorded in "
                           "the captured graph pool")

            # Later calls into the same pool must not free the workspace
            # earlier graphs still reference, whether they capture on the
            # same or a different stream, and a before_run callback that
            # invokes BLAS must not contaminate the capture stream.
            same_stream, _ = capture(stream)
            graphs.append(same_stream)
            other_stream, _ = capture(torch.cuda.Stream(),
                                      before_run=lambda _: torch.mm(source, weight, out=output))
            graphs.append(other_stream)
            # Warmup workspaces are seeded in a dedicated pool owned by
            # the capture module, so no transient pool may hold a live
            # workspace allocation, and the seed must be verifiably
            # resident there rather than in any caller's storage.
            for transient in transients:
                assert not _active_pool_blocks(transient.id), (
                    "a warmup workspace remained in transient storage")
            seeded = _active_pool_blocks(_capture._warmup_pools[0].id)
            assert seeded, "no seeded workspace was recorded in the dedicated warmup pool"
            # The warmup stream must be outside torch.cuda.Stream's
            # round-robin pool: a later pool stream can alias an earlier
            # one, and a capture stream aliasing the warmup stream would
            # reintroduce the defect.
            warm = _capture._warmup_stream(0)
            pool_streams = [torch.cuda.Stream() for _ in range(40)]
            assert warm.cuda_stream not in {
                stream.cuda_stream for stream in pool_streams}, (
                "the warmup stream aliases a torch.cuda.Stream pool entry")
            remaining = _active_pool_blocks(pool)
            assert set(first) <= set(remaining), (
                "a later capture freed the workspace of an earlier graph")
            output.zero_()
            first_call["decode"].replay()
            torch.cuda.synchronize()
            torch.testing.assert_close(output, expected)
        finally:
            for call in graphs:
                for graph in call.values():
                    graph.reset()
    finally:
        torch.backends.cuda.preferred_blas_library(previous_blas)


def test_export_warmup_pool_seeds_workspace_inside_core_storage(tmp_path):
    """Run export warmup seeding in an isolated subprocess against real CoreStorage.

    Subprocess isolation avoids both process-singleton CoreStorage arena reuse
    and cross-test sharing of capture._warmup_streams[0] / cuBLASLt cache state.
    """
    from pathlib import Path
    import subprocess
    import sys

    subprocess.run(
        [
            sys.executable,
            "-c",
            "from pathlib import Path; import sys; "
            "from tests.preparation.test_capture_cublas_workspace_cuda import check_export_warmup_pool; "
            "check_export_warmup_pool(Path(sys.argv[1]))",
            str(tmp_path),
        ],
        check=True,
        timeout=120,
        cwd=Path(__file__).resolve().parents[2],
    )


def check_export_warmup_pool(tmp_path):
    from ignition.preparation import capture as _capture
    from ignition.preparation.capture import capture_forwards
    from ignition.preparation.core_storage import CoreStorage
    from ignition.preparation.execution import GraphSignature, PreparedExecution
    from ignition.preparation.module_images import ModuleImages
    from ignition.preparation.runtime_core import Allocation, RuntimeCore

    with ModuleImages() as images:
        torch.cuda.set_device(0)
        previous_blas = torch.backends.cuda.preferred_blas_library()
        torch.backends.cuda.preferred_blas_library("cublaslt")
        try:
            storage = CoreStorage()
            with storage:
                source = torch.randn((512, 512), device="cuda", dtype=torch.bfloat16)
                weight = torch.randn((512, 512), device="cuda", dtype=torch.bfloat16)
                output = torch.empty_like(source)
                frame = torch.zeros(1, device="cuda", dtype=torch.int32)
                sequence = torch.zeros(1, device="cuda", dtype=torch.int64)
                records = torch.zeros((2, 1, 24), device="cuda", dtype=torch.int64)

                def forward():
                    torch.mm(source, weight, out=output)

                stream = torch.cuda.Stream()
                graphs, _ = capture_forwards(
                    {"decode": forward},
                    {"decode": GraphSignature("decode", 1, 1)},
                    session=SimpleNamespace(capture=nullcontext),
                    device=0,
                    stream=stream,
                    pool=storage.graph_pool.id,
                    warmup_storage=storage,
                    retain_graphs=True,
                    compile_decoder=False,
                )
                try:
                    # Export seeding must use CoreStorage.warmup_pool(), not the unmanaged module pool.
                    assert not _capture._warmup_pools
                    warmup_pool = storage.warmup_pool()
                    assert warmup_pool.id in storage._preparation_pools
                    assert _active_pool_blocks(warmup_pool.id), (
                        "seeded cuBLASLt workspace did not land inside CoreStorage.warmup_pool()"
                    )
                    from ignition.preparation.core_storage import _pool_memory_snapshot

                    warmup_segments = _pool_memory_snapshot(warmup_pool.id)
                    assert warmup_segments
                    mappings = list(storage.mappings.values())
                    for segment in warmup_segments:
                        addr = segment["address"]
                        size = segment["total_size"]
                        assert any(
                            m.address <= addr and addr + size <= m.address + m.nbytes
                            for m in mappings
                        ), f"warmup segment {addr:#x}+{size} fell outside CoreStorage.mappings"
                    assert _active_pool_blocks(storage.graph_pool.id), (
                        "captured graph did not bind cuBLASLt workspace in storage.graph_pool"
                    )
                    buffers = dict(
                        source=source,
                        weight=weight,
                        output=output,
                        frame_index=frame,
                        submission_sequence=sequence,
                        completion_records=records,
                    )
                    bundle = PreparedExecution(
                        device=0,
                        graphs=graphs,
                        buffers=buffers,
                        max_active=1,
                        signatures={"decode": GraphSignature("decode", 1, 1, ("source",))},
                    )
                    allocations = [
                        Allocation(name, tensor.data_ptr(), tensor.nbytes)
                        for name, tensor in buffers.items()
                    ]
                    allocations.extend(
                        Allocation(
                            f"graph-pool-{index}",
                            segment["address"],
                            segment["total_size"],
                        )
                        for index, segment in enumerate(
                            storage.graph_pool.snapshot(include_traces=False)
                        )
                    )
                    package = RuntimeCore(
                        allocations=allocations,
                        modules={},
                        kernels=(),
                        recorder=images.native,
                        owners=(bundle, storage),
                    )
                    package.write(
                        tmp_path / "rank.json",
                        bundle.graphs,
                        execution=bundle.export_manifest(),
                        sources=True,
                    )
                finally:
                    for graph in graphs.values():
                        graph.reset()
        finally:
            torch.backends.cuda.preferred_blas_library(previous_blas)
