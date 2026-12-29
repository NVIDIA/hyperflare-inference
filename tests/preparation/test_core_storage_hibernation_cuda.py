# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Persistent VMM restore and compiled warmup lifetimes on an assigned CUDA device."""

from contextlib import nullcontext
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest


@pytest.mark.skipif(os.environ.get("FLARE_RUN_CUDA_TESTS") != "1",
                    reason="requires an explicitly assigned CUDA device")
def test_hibernation_and_cycled_warmup(tmp_path):
    subprocess.run([
        sys.executable, "-c",
        "from pathlib import Path; import sys; "
        "from tests.preparation.test_core_storage_hibernation_cuda import check_storage; "
        "check_storage(Path(sys.argv[1]))", str(tmp_path),
    ], check=True, timeout=240, cwd=Path(__file__).resolve().parents[2])


def check_storage(tmp_path):
    import torch
    from ignition.preparation.core_storage import CoreStorage
    from ignition.preparation.persistent import persistent_copy
    from ignition.preparation.runtime_core import export_model

    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    storage = CoreStorage(device=0)
    try:
        with storage, torch.no_grad():
            granule = storage.granularity
            extent = max(8, (16 << 20) // granule) * granule
            # The first mapping includes a live four-byte constant. Only the second can sleep.
            prefix = persistent_copy(torch.full((granule - 256,), 7, dtype=torch.uint8, device=device))
            live = persistent_copy(torch.tensor([17], dtype=torch.int32, device=device))
            expected = torch.randint(256, (extent - 1024,), dtype=torch.uint8,
                                     generator=torch.Generator().manual_seed(1))
            dormant = persistent_copy(expected.to(device))
            address = dormant.data_ptr()
            assert live.data_ptr() == prefix.data_ptr() + prefix.nbytes
            assert address == prefix.data_ptr() + granule
            torch.cuda.synchronize(0)
            before = torch.cuda.mem_get_info(0)[0]
            assert storage.hibernate_persistent_tensors([prefix, dormant]) == extent
            after = torch.cuda.mem_get_info(0)[0]
            assert after > before, (before, after)
            assert live.item() == 17
            live.fill_(23)
            late = persistent_copy(torch.tensor([31], dtype=torch.int32, device=device))
            assert late.data_ptr() >= address + extent
            assert late.item() == 31
            with pytest.raises(RuntimeError, match="hibernated"):
                export_model(SimpleNamespace(_consumed=False), None, storage, tmp_path, options={})
            assert storage.restore_hibernated_persistent() == extent
            assert not storage.has_unmapped_persistent
            assert dormant.data_ptr() == address and torch.equal(dormant.cpu(), expected)
            assert live.item() == 23 and late.item() == 31
            assert prefix.eq(7).all().item()

            _check_compiled_warmup(storage, device, tmp_path)
            assert storage.hibernate_persistent_tensors([dormant]) == extent
            assert storage.discard_hibernated_persistent() == extent
            assert not storage.has_hibernated_persistent and storage.has_unmapped_persistent
            del prefix, live, late, dormant
    finally:
        storage.close()
    assert all(region.closed and not region.mappings for region in storage.persistent_regions)
    assert storage.error is None


def _check_compiled_warmup(storage, device, tmp_path):
    import torch
    from ignition.preparation.capture import capture_forwards, reset_captured_graphs
    from ignition.preparation.execution import GraphSignature
    from tests.preparation.test_capture_order_cuda import Forward

    source = torch.ones(1, dtype=torch.uint8, device=device)
    functions = {name: Forward(size, source, torch.empty_like(source))
                 for name, size in (("small", 2 << 20), ("large", 4 << 20))}
    signatures = {name: GraphSignature("decode", 1, 1) for name in functions}
    session = SimpleNamespace(capture=nullcontext, namespace=SimpleNamespace(to_dict=lambda: {}),
                              requested_compile_workers=1)
    first_pools = {}

    def observe_pool(name):
        # The first retained execution of each variant is its compiled warmup.
        if storage._retention_pool is not None:
            first_pools.setdefault(name, storage._retention_pool.id)

    graphs, compiled = capture_forwards(
        functions, signatures, session=session, device=device, stream=torch.cuda.Stream(device=device),
        pool=storage.graph_pool.id, warmup_storage=storage, cache_root=tmp_path,
        cycle_compiled_warmup=True, before_run=observe_pool,
    )
    try:
        assert compiled.keys() == functions.keys()
        assert first_pools["small"] != first_pools["large"]
        assert storage._retention_pool is None and storage._snapshot()["retained_handles"] == 0
        for value, name in enumerate(("small", "large", "small"), start=2):
            source.fill_(value)
            graphs[name].replay()
            assert functions[name].output.item() == value
    finally:
        reset_captured_graphs(graphs, drain_device=device)
