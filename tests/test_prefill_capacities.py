# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Prefill graph capacities shared by recipes and Helios."""

import pytest

from ignition.components.capacity import mixed_shapes, prefill_capacities


def _legacy_prefill_capacities(chunk_size: int) -> tuple[int, ...]:
    step = max(512, chunk_size // 8 // 512 * 512)
    capacities, capacity = [], 128
    while capacity < min(chunk_size, step):
        capacities.append(capacity)
        capacity *= 2
    capacity = step
    while capacity < chunk_size:
        capacities.append(capacity)
        capacity += step
    return (*capacities, chunk_size)


def test_prefill_capacities_step_after_doubling_and_end_at_the_chunk():
    assert prefill_capacities(64) == (64,)
    assert prefill_capacities(1000) == (128, 256, 512, 1000)
    assert prefill_capacities(4096) == (128, 256, 512, 1024, 1536, 2048, 2560, 3072, 3584, 4096)
    assert prefill_capacities(8192) == (128, 256, 512, 1024, 2048, 3072, 4096, 5120, 6144, 7168, 8192)


def test_prefill_capacities_default_and_512_alignment_match_legacy():
    chunks = (*range(64, 65537, 64), 1000)
    for chunk in chunks:
        legacy = _legacy_prefill_capacities(chunk)
        assert prefill_capacities(chunk) == legacy
        assert prefill_capacities(chunk, alignment=512) == legacy


def test_prefill_capacities_small_alignment_keeps_128_floor():
    # alignment=64 never prepends a 64-token bucket when chunk_size > 64.
    assert prefill_capacities(64, alignment=64) == (64,)
    assert prefill_capacities(128, alignment=64) == (128,)
    assert prefill_capacities(4096, alignment=64) == _legacy_prefill_capacities(4096)
    assert prefill_capacities(4608, alignment=64)[0] == 128


def test_prefill_capacities_tp3_row_shard_alignment():
    # TP3 2 * world * 128 = 768 quantum.
    assert prefill_capacities(3072, alignment=768) == (128, 256, 512, 768, 1536, 2304, 3072)
    assert prefill_capacities(6144, alignment=768) == (
        128,
        256,
        512,
        768,
        1536,
        2304,
        3072,
        3840,
        4608,
        5376,
        6144,
    )
    assert prefill_capacities(12288, alignment=768) == (
        128,
        256,
        512,
        768,
        1536,
        3072,
        4608,
        6144,
        7680,
        9216,
        10752,
        12288,
    )
    # Non-power-of-two step multiple (18432 // 8 // 768 * 768 = 2304 = 3 * 768).
    assert prefill_capacities(18432, alignment=768) == (
        128,
        256,
        512,
        768,
        1536,
        2304,
        4608,
        6912,
        9216,
        11520,
        13824,
        16128,
        18432,
    )
    # TP3 world * 128 = 384 quantum.
    assert prefill_capacities(6144, alignment=384) == (
        128,
        256,
        384,
        768,
        1536,
        2304,
        3072,
        3840,
        4608,
        5376,
        6144,
    )
    # Unaligned chunk_size stays last while intermediate capacities >= 384 stay aligned.
    assert prefill_capacities(4096, alignment=384) == (
        128,
        256,
        384,
        768,
        1536,
        2304,
        3072,
        3840,
        4096,
    )
    assert prefill_capacities(1000, alignment=384) == (128, 256, 384, 768, 1000)
    # alignment > chunk_size falls back cleanly to sub-alignment doublings ending at chunk_size.
    assert prefill_capacities(512, alignment=768) == (128, 256, 512)
    assert prefill_capacities(64, alignment=768) == (64,)


def test_prefill_capacities_tp4_and_tp6_row_shard_alignment():
    # TP4 2 * world * 128 = 1024 quantum; avoids unaligned 1536/2560/3584 at chunk=4096.
    assert prefill_capacities(4096, alignment=1024) == (128, 256, 512, 1024, 2048, 3072, 4096)
    assert prefill_capacities(8192, alignment=1024) == prefill_capacities(8192)
    assert prefill_capacities(16384, alignment=1024) == prefill_capacities(16384)
    # TP6 2 * world * 128 = 1536 quantum.
    assert prefill_capacities(6144, alignment=1536) == (128, 256, 512, 1024, 1536, 3072, 4608, 6144)
    assert prefill_capacities(12288, alignment=1536) == (
        128,
        256,
        512,
        1024,
        1536,
        3072,
        4608,
        6144,
        7680,
        9216,
        10752,
        12288,
    )


def test_prefill_capacities_sampled_alignment_invariants():
    # Chunks include both multiple-of-64 Helios chunks and a non-multiple-of-64 value (1000).
    for alignment in (64, 128, 192, 256, 384, 512, 768, 1024, 1536):
        min_step = ((512 + alignment - 1) // alignment) * alignment
        for chunk in (64, 128, 384, 512, 768, 1000, 1024, 3072, 4096, 6144, 8192, 9216, 12288, 16384, 18432):
            caps = prefill_capacities(chunk, alignment=alignment)
            step = max(min_step, chunk // 8 // alignment * alignment)
            assert caps[-1] == chunk
            assert list(caps) == sorted(set(caps))
            assert all(c > 0 for c in caps)
            # Every intermediate capacity is a multiple of 64 (final chunk_size is caller-controlled).
            assert all(c % 64 == 0 for c in caps[:-1])
            # Leading capacity never drops below 128 when chunk_size >= 128.
            if chunk >= 128:
                assert caps[0] == 128
            # Every intermediate capacity >= alignment is aligned to the requested quantum.
            assert all(c % alignment == 0 for c in caps[:-1] if c >= alignment)
            # Partial chunks above `step` pad by less than one step.
            assert all(b - a <= step for a, b in zip(caps, caps[1:]) if a >= step)
            # Step floor bounds graph count even for small alignments like 64/192.
            assert len(caps) <= 20


def test_mixed_shapes_plumbs_prefill_alignment():
    assert mixed_shapes(4, 6144, widths=(1, 2), prefill_alignment=512) == mixed_shapes(4, 6144, widths=(1, 2))
    aligned_prompts = prefill_capacities(6144, alignment=768)
    shapes = mixed_shapes(4, 6144, widths=(1, 2), prefill_alignment=768)
    width_one_prompts = tuple(sorted({p for _, w, p in shapes if w == 1}))
    assert width_one_prompts == aligned_prompts
    assert 2048 not in width_one_prompts
    assert 4096 not in width_one_prompts


@pytest.mark.parametrize("chunk", (0, -64, True, False, 4096.0, "4096"))
def test_prefill_capacities_rejects_invalid_chunk_size(chunk):
    with pytest.raises(ValueError, match="positive integer"):
        prefill_capacities(chunk)


@pytest.mark.parametrize("alignment", (0, -64, 32, 100, 300, True, False, 768.0, "768"))
def test_prefill_capacities_rejects_invalid_alignment(alignment):
    with pytest.raises(ValueError, match="multiple of 64"):
        prefill_capacities(6144, alignment=alignment)
