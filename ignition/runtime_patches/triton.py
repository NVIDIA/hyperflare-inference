# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Identify compiled helpers by host architecture without invoking a process."""

from functools import lru_cache


@lru_cache
def platform_key() -> str:
    from platform import machine, system
    from struct import calcsize

    return ",".join([machine(), system(), f"{calcsize('P') * 8}bit"])


def replacements():
    from triton.runtime import build

    return ((build, "platform_key", platform_key),)
