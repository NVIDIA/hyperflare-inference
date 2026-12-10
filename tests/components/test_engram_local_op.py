# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Validation and CUDA parity tests for flare::staged_engram_local and PreparedEngramLookupLocal."""

from __future__ import annotations

import os
from types import SimpleNamespace

import pytest
import torch

from ignition.components import engram as engram_mod


def _dummy_inputs(tokens: int, heads: int, weight_width: int = 256, scale_width: int = 8, device: str = "cpu"):
    timings = SimpleNamespace(
        timestamps=torch.zeros((2, 3), dtype=torch.int64, device=device),
        frame=torch.zeros((1,), dtype=torch.int32, device=device),
        intervals=1,
    )
    return engram_mod.EngramInputs(
        weights=torch.zeros((tokens * heads, weight_width), dtype=torch.uint8, device=device),
        scales=torch.full((tokens * heads, scale_width), 127, dtype=torch.uint8, device=device),
        hashes=torch.zeros((tokens, heads), dtype=torch.int64, device=device),
        ready=SimpleNamespace(cuda_event=0),
        timings=timings,
        interval=0,
    )


def test_prepared_engram_lookup_local_validates_shapes_dtypes_and_head_mapping(monkeypatch):
    geometry = SimpleNamespace(layer_ids=(1,), num_embeddings=(1024,))
    session = SimpleNamespace(_finalizers=[])
    monkeypatch.setattr(engram_mod, "register_finalizer", lambda sess, fn: sess._finalizers.append(fn))
    monkeypatch.setattr(engram_mod, "persistent_copy", lambda tensor: tensor.clone())
    count = torch.tensor([2], dtype=torch.int32)
    shard = SimpleNamespace(rank=1, world_size=4)

    expected_heads = (1, 5, 9, 13, 17, 21)
    fp8 = engram_mod.PreparedEngramLookupLocal(
        _dummy_inputs(4, 24, 256, 8), 4, count,
        layer=1, geometry=geometry, shard=shard, session=session, name="l_fp8",
        head_indices=expected_heads,
    )
    assert fp8.local_heads == 6 and fp8.head_indices == expected_heads

    fp4 = engram_mod.PreparedEngramLookupLocal(
        _dummy_inputs(4, 24, 128, 8), 4, count,
        layer=1, geometry=geometry, shard=shard, session=session, name="l_fp4",
        head_indices=expected_heads,
    )
    assert fp4.output_layout == ((4, 6 * 256), torch.bfloat16)

    with pytest.raises(ValueError, match="hashes"):
        engram_mod.PreparedEngramLookupLocal(
            _dummy_inputs(4, 6, 256, 8), 4, count,
            layer=1, geometry=geometry, shard=shard, session=session, name="bad_heads",
        )

    with pytest.raises(ValueError, match="hashes"):
        engram_mod.PreparedEngramLookupLocal(
            _dummy_inputs(2, 24, 256, 8), 4, count,
            layer=1, geometry=geometry, shard=shard, session=session, name="short_hashes",
        )

    short_w = _dummy_inputs(4, 24, 256, 8)
    short_w = engram_mod.EngramInputs(
        weights=short_w.weights[:10], scales=short_w.scales, hashes=short_w.hashes,
        ready=short_w.ready, timings=short_w.timings, interval=0,
    )
    with pytest.raises(ValueError, match="weights"):
        engram_mod.PreparedEngramLookupLocal(
            short_w, 4, count,
            layer=1, geometry=geometry, shard=shard, session=session, name="short_w",
        )

    with pytest.raises(ValueError, match="weights"):
        engram_mod.PreparedEngramLookupLocal(
            _dummy_inputs(4, 24, 64, 8), 4, count,
            layer=1, geometry=geometry, shard=shard, session=session, name="bad_w_width",
        )
    with pytest.raises(ValueError, match="scales"):
        engram_mod.PreparedEngramLookupLocal(
            _dummy_inputs(4, 24, 128, 16), 4, count,
            layer=1, geometry=geometry, shard=shard, session=session, name="bad_s_width",
        )

    with pytest.raises(ValueError, match="interleaved head_indices"):
        engram_mod.PreparedEngramLookupLocal(
            _dummy_inputs(4, 24, 256, 8), 4, count,
            layer=1, geometry=geometry, shard=shard, session=session, name="bad_mapping",
            head_indices=(6, 7, 8, 9, 10, 11),
        )


@pytest.mark.skipif(os.environ.get("FLARE_RUN_CUDA_TESTS") != "1", reason="requires an assigned CUDA device")
def test_cuda_engram_lookup_local_fp8_and_fp4():
    device = torch.device("cuda:0")
    tokens, world, rank = 4, 4, 2
    local_heads = 24 // world

    fp8_vals = torch.randn((tokens * 24, 256), device=device, dtype=torch.float32).to(torch.float8_e4m3fn)
    scales = torch.full((tokens * 24, 8), 127, dtype=torch.uint8, device=device)
    hashes = torch.full((tokens, 24), 5, dtype=torch.int64, device=device)
    hashes[3, :] = -1
    count = torch.tensor([3], dtype=torch.int32, device=device)
    rank_tensor = torch.tensor([rank], dtype=torch.int32, device=device)
    out = torch.full((tokens, local_heads * 256), 9.0, dtype=torch.bfloat16, device=device)
    engram_mod._lookup_local_kernel[(tokens, local_heads, 1)](
        fp8_vals, scales, hashes, count, rank_tensor, out, tokens,
        T=tokens, ROWS=1024, WORLD=world, LOCAL_HEADS=local_heads,
        PACKED_FP4=False, num_warps=4,
    )
    torch.cuda.synchronize(device)
    for t in range(3):
        for lh in range(local_heads):
            head = rank + lh * world
            expected = fp8_vals[t * 24 + head].to(torch.bfloat16)
            torch.testing.assert_close(out[t, lh * 256 : (lh + 1) * 256], expected)
    assert torch.all(out[3] == 0)

    packed = torch.full((tokens * 24, 128), 0xA2, dtype=torch.uint8, device=device)
    out_fp4 = torch.full((tokens, local_heads * 256), 9.0, dtype=torch.bfloat16, device=device)
    engram_mod._lookup_local_kernel[(tokens, local_heads, 1)](
        packed, scales, hashes, count, rank_tensor, out_fp4, tokens,
        T=tokens, ROWS=1024, WORLD=world, LOCAL_HEADS=local_heads,
        PACKED_FP4=True, num_warps=4,
    )
    torch.cuda.synchronize(device)
    expected_fp4 = torch.tensor([1.0, -1.0] * 128, dtype=torch.bfloat16, device=device)
    for t in range(3):
        for lh in range(local_heads):
            torch.testing.assert_close(out_fp4[t, lh * 256 : (lh + 1) * 256], expected_fp4)
    assert torch.all(out_fp4[3] == 0)
