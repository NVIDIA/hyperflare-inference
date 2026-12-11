# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Preparation helpers for adaptive compiled-forward retention."""

from __future__ import annotations

RETAIN_FORWARDS_MIN_HOST_BYTES = 32 << 30


def retain_compiled_forwards(
    *,
    coordinator=None,
    forward_count=None,
    headroom_bytes=None,
    min_available_bytes=RETAIN_FORWARDS_MIN_HOST_BYTES,
    progress=None,
):
    """Whether compiled forwards remain in host RAM between warmup and graph capture.

    When ``forward_count`` is provided, requires available host memory (minimum across
    ranks when ``coordinator`` is provided) to cover ``headroom_bytes`` (default
    ``COMPILE_HEADROOM_BYTES``) plus ``1.5x`` ``forward_count * COMPILED_FORWARD_BYTES``
    so large catalogs stream instead of risking swap/OOM while small catalogs can retain
    on moderate hosts. When ``forward_count`` is omitted, falls back to
    ``min_available_bytes`` (default 32 GiB). Retained forwards are still retired
    immediately after each graph capture so serving VRAM and ``graph_pool`` are unchanged.
    """
    from .host_memory import COMPILE_HEADROOM_BYTES, COMPILED_FORWARD_BYTES, available_bytes

    if headroom_bytes is not None and (type(headroom_bytes) is not int or headroom_bytes < 0):
        raise ValueError("headroom_bytes must be a nonnegative integer")
    if type(min_available_bytes) is not int or min_available_bytes < 0:
        raise ValueError("min_available_bytes must be a nonnegative integer")
    if forward_count is not None and (type(forward_count) is not int or forward_count < 0):
        raise ValueError("forward_count must be a nonnegative integer")
    try:
        available = available_bytes()
    except (OSError, RuntimeError):
        available = 0
    if coordinator is not None:
        group = getattr(coordinator, "group", None)
        if group is not None:
            from .rank_group import minimum_across_ranks

            available = minimum_across_ranks(available, group)
    headroom = COMPILE_HEADROOM_BYTES if headroom_bytes is None else headroom_bytes
    if forward_count is not None:
        estimated = forward_count * COMPILED_FORWARD_BYTES
        required = headroom + (0 if forward_count == 0 else max(COMPILED_FORWARD_BYTES, (estimated * 3 + 1) // 2))
    else:
        estimated = 0
        required = min_available_bytes
    retain = available >= required
    if progress is not None:
        mode = "retained in host RAM" if retain else "streaming from disk"
        detail = (
            f"{forward_count} forwards, est. {estimated >> 20} MiB retained, "
            f"{headroom >> 20} MiB headroom, "
            if forward_count is not None
            else ""
        )
        progress(
            f"Compiled forward retention: {mode} ({detail}"
            f"required {required >> 20} MiB, available {available >> 20} MiB)"
        )
    return retain
