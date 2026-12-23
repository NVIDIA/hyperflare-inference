# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Capture a signed catalog with independent vision and large-prefill mappings."""

import sys
from pathlib import Path

import torch
from fixture_frontend import server_config
from signing import publisher

from ignition.preparation.core_file import combine, read_sources
from ignition.preparation.core_storage import CoreStorage
from ignition.preparation.execution import GraphSignature, PreparedExecution
from ignition.preparation.module_images import ModuleImages
from ignition.preparation.runtime_core import (
    capture_graph,
    export_model,
    instantiate_graph,
)


def prepare(root: Path) -> None:
    torch.cuda.set_device(0)
    with ModuleImages() as images, CoreStorage() as storage:
        # Separate large requests avoid sharing a PyTorch allocator segment with another graph
        # or a transport buffer. Only the short prefix of each mapping is written on replay.
        text, large, vision = [torch.empty(12 << 20, device="cuda", dtype=torch.uint8) for _ in range(3)]
        catalog = {kind: (kind, 1, text) for kind in ("init", "restore", "snapshot", "resume", "decode")}
        catalog.update(short=("prefill", 64, text), long=("prefill", 128, large), image=("vision", 64, vision))
        graphs = {}
        signatures = {}
        for name, (kind, tokens, target) in catalog.items():
            graph = capture_graph(retain_graphs=True)
            with torch.cuda.graph(graph, pool=storage.graph_pool.id):
                target[:tokens].add_(1)
            instantiate_graph(graph)
            graphs[name] = graph
            signatures[name] = GraphSignature(kind, 1, tokens)
        buffers = {
            "frame_index": torch.zeros(1, device="cuda", dtype=torch.int32),
            "submission_sequence": torch.zeros(1, device="cuda", dtype=torch.int64),
            "completion_records": torch.zeros((2, 1, 24), device="cuda", dtype=torch.int64),
        }
        prepared = PreparedExecution(
            device=0, graphs=graphs, signatures=signatures, buffers=buffers, max_active=1,
            resources=(storage, text, large, vision),
            export_zero_ranges=tuple((t.data_ptr(), t.nbytes) for t in (text, large, vision)),
        )
        prepared.server_config = server_config(root)
        prepared.core_data = None
        path = root / "rank.json"
        export_model(prepared, images, storage, path, options={}, sources=True)
        index, _ = read_sources(path)
        rank, = index.ranks
        for graph in rank.graphs:
            tensor = catalog[graph.name][2]
            backing, = [a for a in rank.allocations if a.address == tensor.data_ptr()]
            assert list(graph.allocations) == [backing.name]
        combine(root / "core", [path], [], publisher=publisher())


if __name__ == "__main__":
    prepare(Path(sys.argv[1]))
