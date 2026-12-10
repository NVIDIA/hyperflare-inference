# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CoreStorage and ScratchPool snapshots remain memory-safe for MemPool IDs above 256."""

import os
import subprocess
import sys

import pytest


@pytest.mark.skipif(os.environ.get("FLARE_RUN_CUDA_TESTS") != "1",
                    reason="requires an explicitly assigned CUDA device")
def test_pool_snapshots_above_small_int_cache_do_not_corrupt_pymalloc():
    subprocess.run([sys.executable, "-c", """
import sys
import torch
from ignition.preparation.core_storage import CoreStorage

_ = torch.empty(1, device="cuda:0")
# Advance PyTorch's MemPool counter past CPython's immortal small-int cache (<= 256).
for _ in range(260):
    torch.cuda.MemPool()

storage = CoreStorage(device=0)
try:
    with storage.retain_transient_backing():
        for _ in range(8):
            with storage.transient():
                buf = torch.empty((1024,), device="cuda:0")
                del buf
            # Drain 32-byte PyLong pymalloc pools to surface any refcount underflow immediately.
            probe = [10**9 + i for i in range(4000)]
            del probe
        assert storage._retention_pool.id[1] > 256

    scratch = storage.scratch_pool()
    assert scratch.pool_id[1] > 256
    with scratch:
        buf = torch.empty((1024,), device="cuda:0")
        buf.fill_(7.0)
    ref_before = sys.getrefcount(scratch.pool_id[1])
    scratch.release_backing()
    ref_after = sys.getrefcount(scratch.pool_id[1])
    assert ref_after == ref_before, (ref_before, ref_after)
    probe = [10**9 + i for i in range(4000)]
    del probe
    scratch.materialize()
    buf.zero_()
    torch.cuda.synchronize()
    del buf
    scratch.retire()
finally:
    storage.close()
"""], check=True)
