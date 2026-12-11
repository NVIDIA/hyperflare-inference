# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Validation, weakref memoization, and CUDA parity tests for compact Engram lookup and sampling."""

from __future__ import annotations

from dataclasses import dataclass
import gc
import os
from types import SimpleNamespace

import pytest
import torch

from ignition.components import engram as engram_mod


def _dummy_inputs(tokens: int, heads: int, weight_width: int = 256, scale_width: int = 8, device: str = "cpu"):
    timings = SimpleNamespace(
        timestamps=torch.empty((0, 0), dtype=torch.int64, device=device),
        frame=torch.zeros((1,), dtype=torch.int32, device=device),
        intervals=1,
        enabled=False,
    )
    return engram_mod.EngramInputs(
        weights=torch.zeros((tokens * heads, weight_width), dtype=torch.uint8, device=device),
        scales=torch.full((tokens * heads, scale_width), 127, dtype=torch.uint8, device=device),
        hashes=torch.zeros((tokens, heads), dtype=torch.int64, device=device),
        ready=SimpleNamespace(cuda_event=0),
        timings=timings,
        interval=0,
    )


def test_prepared_engram_lookup_compact_rejects_packed_fp4_and_16b_scales():
    geometry = SimpleNamespace(layer_ids=(1,), num_embeddings=(1024,))
    session = SimpleNamespace()
    count = torch.tensor([2], dtype=torch.int32)
    out = torch.empty((4, 6 * 256), dtype=torch.bfloat16)

    # Valid compact 6-head FP8 / 8-byte scale lookup succeeds.
    ok = engram_mod.PreparedEngramLookup(
        _dummy_inputs(4, 6, 256, 8), out, count,
        layer=1, token_map=torch.arange(16, dtype=torch.int64),
        geometry=geometry, session=session, name="compact_ok", world_size=4,
    )
    assert ok.plan is None

    # Compact path with 128-byte packed FP4 or 16-byte scales must fail cleanly.
    with pytest.raises(ValueError, match="compact Engram lookup"):
        engram_mod.PreparedEngramLookup(
            _dummy_inputs(4, 6, 128, 8), out, count,
            layer=1, token_map=torch.arange(16, dtype=torch.int64),
            geometry=geometry, session=session, name="compact_fp4", world_size=4,
        )
    with pytest.raises(ValueError, match="compact Engram lookup"):
        engram_mod.PreparedEngramLookup(
            _dummy_inputs(4, 6, 256, 16), out, count,
            layer=1, token_map=torch.arange(16, dtype=torch.int64),
            geometry=geometry, session=session, name="compact_16b", world_size=4,
        )


def test_share_hash_token_map_memoizes_and_prunes_dead_entries(monkeypatch):
    @dataclass(frozen=True)
    class FakeState:
        token_map: torch.Tensor

    own_map = torch.arange(8, dtype=torch.int64)
    shared_map = torch.arange(8, dtype=torch.int64)
    pair_key = (id(own_map), id(shared_map))
    plan = SimpleNamespace(
        query=SimpleNamespace(operation="hash", vocab_size=8),
        _device=own_map.device,
        _materialize=lambda selection, device, _own_map=own_map: FakeState(token_map=_own_map),
    )
    equal_calls = []
    real_equal = torch.equal

    def counting_equal(a, b):
        equal_calls.append(True)
        return real_equal(a, b)

    monkeypatch.setattr(torch, "equal", counting_equal)
    engram_mod.share_hash_token_map(plan, shared_map)
    s1 = plan._materialize(None, own_map.device)
    s2 = plan._materialize(None, own_map.device)
    assert s1.token_map is shared_map and s2.token_map is shared_map
    assert len(equal_calls) == 1
    assert pair_key in engram_mod._VERIFIED_SHARED_TOKEN_MAPS

    # Releasing the tensors prunes the cached weakref entry cleanly via weakref.finalize.
    del s1, s2, plan, own_map, shared_map
    gc.collect()
    assert pair_key not in engram_mod._VERIFIED_SHARED_TOKEN_MAPS


@pytest.mark.skipif(os.environ.get("FLARE_RUN_CUDA_TESTS") != "1", reason="requires an assigned CUDA device")
def test_cuda_compact_engram_lookup_and_sampling_grammar_split():
    from ignition.components import sampling

    device = torch.device("cuda:0")
    tokens, heads = 4, 6
    # 1. Verify _compact_lookup_vec FP8 256-byte path on GPU.
    fp8_vals = torch.randn((tokens * heads, 256), device=device, dtype=torch.float32).to(torch.float8_e4m3fn)
    scales = torch.full((tokens * heads, 8), 127, dtype=torch.uint8, device=device)  # scale == 1.0
    hashes = torch.full((tokens, heads), 5, dtype=torch.int64, device=device)
    hashes[3, :] = -1  # invalid row -> zeroed
    count = torch.tensor([3], dtype=torch.int32, device=device)
    out = torch.full((tokens, heads * 256), 9.0, dtype=torch.bfloat16, device=device)
    heads_per_cta, num_warps = engram_mod._compact_lookup_vec_cfg(heads)
    engram_mod._compact_lookup_vec[(tokens, heads // heads_per_cta, 1)](
        fp8_vals, scales, hashes, count, out, tokens,
        T=tokens, HEADS=heads, ROWS=1024, HEADS_PER_CTA=heads_per_cta,
        num_warps=num_warps,
    )
    torch.cuda.synchronize(device)
    for t in range(3):
        expected = fp8_vals[t * heads : (t + 1) * heads].reshape(-1).to(torch.bfloat16)
        torch.testing.assert_close(out[t], expected)
    assert torch.all(out[3] == 0)

    # 2. Verify sampling._scores split (6-column SAMPLING_PARAMETERS): grammar-only neutral decode
    # masks disallowed tokens without touching Counts, while penalized decode applies penalties.
    V, WORDS = 128, 4
    logits = torch.linspace(-2.0, 2.0, V, device=device, dtype=torch.float32).unsqueeze(0).repeat(2, 1)
    scores = torch.empty_like(logits)
    slots = torch.tensor([0, 1], dtype=torch.int32, device=device)
    epochs = torch.tensor([1, 1], dtype=torch.int64, device=device)
    live = torch.tensor([2], dtype=torch.int32, device=device)
    generation = torch.tensor([1, 1, 0, 0], dtype=torch.int64, device=device)
    status = torch.tensor([1, 1, 0, 0], dtype=torch.int32, device=device)
    counts = torch.full((4, V), 100, dtype=torch.int32, device=device)
    params = torch.zeros((4, 6), dtype=torch.float32, device=device)
    params[:, 0] = 1.0  # temperature
    params[:, 3] = 1.0  # repetition
    params[1, 5] = 0.5  # frequency on slot 1
    grammar = torch.zeros((4, WORDS), dtype=torch.int32, device=device)
    grammar[0, 0] = 0x5  # tokens 0 and 2 allowed on slot 0
    grammar[1, 0] = 0x3  # tokens 0 and 1 allowed on slot 1
    grammar_enabled = torch.tensor([1, 1, 0, 0], dtype=torch.int32, device=device)
    sampling._scores[(2, 1)](
        logits, scores, slots, epochs, live, generation, status, counts, params,
        grammar, grammar_enabled, V=V, WORDS=WORDS, BLOCK=128, SLOTS=4,
    )
    torch.cuda.synchronize(device)
    torch.testing.assert_close(scores[0, 0], logits[0, 0])
    torch.testing.assert_close(scores[0, 2], logits[0, 2])
    assert torch.isneginf(scores[0, 1]) and torch.isneginf(scores[0, 3:]).all()
    torch.testing.assert_close(scores[1, 0], logits[1, 0] - 50.0)
    torch.testing.assert_close(scores[1, 1], logits[1, 1] - 50.0)
    assert torch.isneginf(scores[1, 2:]).all()
