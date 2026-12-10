# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Preparation helpers for adaptive compiled-forward retention."""

from __future__ import annotations

RETAIN_FORWARDS_MIN_HOST_BYTES = 32 << 30


def retain_compiled_forwards(*, coordinator=None, min_available_bytes=RETAIN_FORWARDS_MIN_HOST_BYTES):
    """Whether compiled forwards remain in host RAM between warmup and graph capture.

    Auto-enabled when host available memory (minimum across ranks when ``coordinator`` is
    provided) is at least ``min_available_bytes`` (default 32 GiB). Retained forwards are
    still retired immediately after each graph capture so serving VRAM and ``graph_pool``
    are unchanged.
    """
    from .host_memory import available_bytes

    try:
        available = available_bytes()
    except (OSError, RuntimeError):
        available = 0
    if coordinator is not None:
        group = getattr(coordinator, "group", None)
        if group is not None:
            from .rank_group import minimum_across_ranks

            available = minimum_across_ranks(available, group)
    return available >= min_available_bytes
