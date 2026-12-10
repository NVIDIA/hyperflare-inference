# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""TP3 fork: export-time switches that change how long an export takes, never what it produces.

Environment (all unset by default, which keeps the upstream behaviour):

FLARE_EXPORT_FORWARD_WORKERS=N
    Forward compiler processes per host for "Compile model forwards", which runs after kernel
    tuning has finished (the GPUs are idle then; the workers trace on meta/fake tensors and run
    Inductor/Triton compilers on the CPU). Unset: the same budget as kernel tuning
    (--compile-workers / [preparation] compile_workers), as before. Host and device admission
    (compile_pool.compiler_resources / allocate_workers) still bound the admitted count.
FLARE_EXPORT_FORWARD_WORKER_GIB=G
    Host-memory admission estimate per forward compiler, in GiB (upstream: 32, sized for Kimi
    K3's 93-layer forwards). Applies with the switch above, after tuning only.
FLARE_EXPORT_FORWARD_WORKER_VRAM_MIB=M
    Device-memory admission estimate per forward compiler on a discrete GPU, in MiB (upstream:
    1024). A worker holds only its CUDA context there: 698-702 MiB measured per worker on the
    RTX PRO 6000 TP3 export of 2026-11-17 (seq322), so 768 leaves ~10 % margin. The 1 GiB
    preparation headroom per GPU is kept. Applies with the switches above, after tuning only;
    export-time VRAM only (the workers exit before warm-up and capture; serving is unaffected).
FLARE_EXPORT_TUNE_ONLY=1
    Stop after "Prepare and tune kernels": every rank flushes its tuning selections to the
    kernel cache, closes its session and exits the way a tuning replica does (TuningComplete);
    `ignition export` then returns 0 without compiling, capturing or writing a package. Use it
    for the warm-up before a cold-cache export (handbook D.2.2).
FLARE_EXPORT_TUNING_MARGIN_MIB=M
    Discrete-GPU VRAM margin in MiB kept free during kernel tuning (replaces the default
    headroom_bytes + 1 GiB tuning-growth reservation inside candidate_scratch_limit and
    tuning_limits). Intended for warm-cache exports with tight pre-tuning VRAM (e.g. high
    HOT with --row-shard-attention) where declaration buffers are released immediately after
    tuning. Unset keeps the upstream reservation. Zero is allowed.
FLARE_EXPORT_RETAIN_FORWARDS=1|0
    Whether compiled forwards remain in host RAM between "Load and warm compiled forwards"
    and "Prepare serving graphs" instead of being released and reloaded from disk during
    capture. ``1`` forces retention; ``0`` forces streaming reload; unset auto-enables
    retention when host MemAvailable (minimum across ranks) is at least 32 GiB. Retained
    forwards are still retired immediately after each graph capture so serving VRAM and
    ``graph_pool`` are unchanged.
FLARE_EXPORT_MEMORY_INVENTORY=1|fast|0
    Controls post-capture GPU memory inventory collection. ``1`` (default) runs the full
    inventory; ``fast`` skips the Python object-graph ``owner_claims()`` BFS while keeping
    all physical/pool/category totals; ``0`` skips inventory collection entirely.
FLARE_EXPORT_PREFETCH_FORWARDS=1|0
    Whether to prefetch the next compiled forward archive's raw bytes from disk on a
    background I/O thread while warming the current forward. ``1`` (default) enables
    pure-I/O disk prefetching (all unpickling and Torch/Triton deserialization stay on
    the main thread); ``0`` disables background prefetching entirely.

None of these values reaches a cache key, a tuning namespace or the package: the compiled
forward cache key is (namespace, Inductor options without compile_threads, torch, runtime
patches, device), see aot.ForwardCache.
"""

from __future__ import annotations

import os

FORWARD_WORKERS_ENV = "FLARE_EXPORT_FORWARD_WORKERS"
FORWARD_WORKER_GIB_ENV = "FLARE_EXPORT_FORWARD_WORKER_GIB"
FORWARD_WORKER_VRAM_MIB_ENV = "FLARE_EXPORT_FORWARD_WORKER_VRAM_MIB"
TUNE_ONLY_ENV = "FLARE_EXPORT_TUNE_ONLY"
TUNING_MARGIN_MIB_ENV = "FLARE_EXPORT_TUNING_MARGIN_MIB"
RETAIN_FORWARDS_ENV = "FLARE_EXPORT_RETAIN_FORWARDS"
RETAIN_FORWARDS_MIN_HOST_BYTES = 32 << 30
MEMORY_INVENTORY_ENV = "FLARE_EXPORT_MEMORY_INVENTORY"
PREFETCH_FORWARDS_ENV = "FLARE_EXPORT_PREFETCH_FORWARDS"


def _positive_int(name):
    text = os.environ.get(name, "").strip()
    if not text:
        return None
    if not text.isdecimal() or int(text) < 1:
        raise ValueError(f"{name} must be a positive integer, not {text!r}")
    return int(text)


def _nonnegative_int(name):
    text = os.environ.get(name, "").strip()
    if not text:
        return None
    if not text.isdecimal():
        raise ValueError(f"{name} must be a nonnegative integer, not {text!r}")
    return int(text)


def tuning_margin_bytes():
    """Discrete-GPU VRAM margin reserved during kernel tuning, in bytes, or None for upstream defaults."""
    mib = _nonnegative_int(TUNING_MARGIN_MIB_ENV)
    return None if mib is None else mib << 20


def forward_workers():
    """Forward compiler processes per host requested for after tuning, or None."""
    return _positive_int(FORWARD_WORKERS_ENV)


def forward_worker_bytes():
    """Per-worker host-memory admission estimate requested for forward compilers, or None."""
    gib = _positive_int(FORWARD_WORKER_GIB_ENV)
    return None if gib is None else gib << 30


def forward_worker_device_bytes():
    """Per-worker device-memory admission estimate requested for forward compilers, or None."""
    mib = _positive_int(FORWARD_WORKER_VRAM_MIB_ENV)
    return None if mib is None else mib << 20


def tune_only():
    """Whether this export stops after kernel tuning."""
    text = os.environ.get(TUNE_ONLY_ENV, "").strip()
    if text not in ("", "0", "1"):
        raise ValueError(f"{TUNE_ONLY_ENV} must be 1 or 0, not {text!r}")
    return text == "1"


def retain_compiled_forwards(*, coordinator=None, min_available_bytes=RETAIN_FORWARDS_MIN_HOST_BYTES):
    """Whether compiled forwards should remain in host RAM between warmup and graph capture.

    Controlled by ``FLARE_EXPORT_RETAIN_FORWARDS``:
      - ``1``/``true``/``on``/``yes``: force retain (``stream_compiled=False``).
      - ``0``/``false``/``off``/``no``: force streaming reload (``stream_compiled=True``).
      - unset/empty: auto-enable when host available memory (minimum across ranks when
        ``coordinator`` is provided) is at least ``min_available_bytes`` (default 32 GiB).
    """
    raw = os.environ.get(RETAIN_FORWARDS_ENV, "").strip().lower()
    if raw in ("1", "true", "on", "yes"):
        return True
    if raw in ("0", "false", "off", "no"):
        return False
    if raw != "":
        raise ValueError(f"{RETAIN_FORWARDS_ENV} must be 1 or 0, not {raw!r}")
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


def memory_inventory_mode():
    """Return ``'full'``, ``'fast'``, or ``'off'`` for post-capture GPU memory inventory."""
    raw = os.environ.get(MEMORY_INVENTORY_ENV, "").strip().lower()
    if raw in ("", "1", "true", "on", "yes", "full"):
        return "full"
    if raw in ("fast", "summary"):
        return "fast"
    if raw in ("0", "false", "off", "no"):
        return "off"
    raise ValueError(f"{MEMORY_INVENTORY_ENV} must be 1, fast, or 0, not {raw!r}")


def prefetch_forwards_enabled(env=None) -> bool:
    """Whether pure-I/O background prefetch of compiled forward archives is enabled."""
    source = os.environ if env is None else env
    raw = source.get(PREFETCH_FORWARDS_ENV, "").strip().lower()
    if raw in ("", "1", "true", "on", "yes"):
        return True
    if raw in ("0", "false", "off", "no"):
        return False
    raise ValueError(f"{PREFETCH_FORWARDS_ENV} must be 1 or 0, not {raw!r}")


def forward_compile_settings(session):
    """(compile_workers, forward_worker_bytes, forward_worker_device_bytes) for a session's forward compilation.

    The overrides apply only once the session's kernel tuning is complete ("ready"): forward
    compiles that run inside tuning (DeepSeek V4.1 joint tuning's contextual trials) keep the
    tuning budget, and sessions without tuning state keep their own.
    """
    requested = getattr(session, "requested_compile_workers", None)
    if getattr(session, "_tune_status", None) != "ready":
        return requested, None, None
    workers = forward_workers()
    return (requested if workers is None else workers), forward_worker_bytes(), forward_worker_device_bytes()
