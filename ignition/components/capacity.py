# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Admission limits and batch capacities for prepared request batches."""

from fractions import Fraction
import heapq
from math import isqrt

MAX_CONCURRENCY = 64
DEFAULT_COMPLETION_TOKEN_CAPACITY = 8
BATCH_CAPACITIES = (1, 2, 4, 6, 8, 16, 32, 64)


def sparse_speculative_widths(draft_tokens: int) -> tuple[int, ...]:
    """Geometric verification widths covering low, mid, and full draft depth."""
    if type(draft_tokens) is not int or draft_tokens < 0:
        raise ValueError("draft tokens must be a non-negative integer")
    if draft_tokens == 0:
        return (1,)
    max_width = draft_tokens + 1
    widths = {1, max_width}
    width = 2
    while width < max_width:
        widths.add(width)
        width *= 2
    return tuple(sorted(widths))


def serving_modes(enabled: bool, mtp_only: bool = False) -> tuple[bool, ...]:
    """Select generation modes before constructing their graphs."""
    if mtp_only and not enabled:
        raise ValueError("MTP-only graph catalog requires enabled learned speculation")
    return (True,) if mtp_only else ((True, False) if enabled else (False,))


def completion_token_capacity(value=0):
    """Resolve the ABI's omitted capacity to eight; positive uint32 values are literal."""
    if type(value) is not int or not 0 <= value < 1 << 32:
        raise ValueError("completion token capacity must be a uint32")
    return value or DEFAULT_COMPLETION_TOKEN_CAPACITY


def request_capacity(concurrency: int) -> int:
    """Pad request storage to the largest graph needed for the admission limit."""
    if type(concurrency) is not int or not 1 <= concurrency <= MAX_CONCURRENCY:
        raise ValueError(f"concurrency must be an integer in [1, {MAX_CONCURRENCY}]")
    return 1 << (concurrency - 1).bit_length()


def image_capacity(concurrency: int, capacity: int | None = None) -> int:
    """Reserve independent feature slots for concurrently active image requests."""
    request_capacity(concurrency)
    if capacity is None:
        return min(4, concurrency)
    if type(capacity) is not int or not 1 <= capacity <= concurrency:
        raise ValueError("image concurrency must be an integer from 1 through max_active")
    return capacity


def prefill_capacities(chunk_size: int) -> tuple[int, ...]:
    """Token capacities offered to Helios for prompt chunk scheduling.

    Capacities start at 256 tokens, double to a step of at least 512 tokens and a quarter of the
    chunk, then grow by that step; the chunk size itself is last. Helios's `prefill_capacities`
    must agree.
    """
    step = max(512, chunk_size // 4 // 512 * 512)
    capacities, capacity = [], 256
    while capacity < min(chunk_size, step):
        capacities.append(capacity)
        capacity *= 2
    capacity = step
    while capacity < chunk_size:
        capacities.append(capacity)
        capacity += step
    return (*capacities, chunk_size)


def batch_capacities(concurrency: int) -> tuple[int, ...]:
    capacity = request_capacity(concurrency)
    return tuple(batch for batch in BATCH_CAPACITIES if batch <= capacity)


def speculative_token_capacity(concurrency, width, capacity=None):
    """Bound target-token rows while retaining single-request maximum depth."""
    if capacity is None:
        return max(request_capacity(concurrency), width)
    if type(capacity) is not int or capacity < width:
        raise ValueError("speculative token capacity must cover the maximum verification width")
    return capacity


def bounded_speculative_token_capacity(concurrency: int, width: int, *, max_tokens: int = 96) -> int:
    """Cap high-concurrency packed verification tokens while preserving full low-concurrency depth.

    For small batches (B * width <= max_tokens, e.g. C <= 8 at W = 8), every request keeps full
    speculative verification width. At higher concurrency (C = 16..32), capping total packed
    verification tokens at ``max_tokens`` prevents MoE expert-dispatch inflation while keeping
    every request above width-1.
    """
    if type(width) is not int or width < 1:
        raise ValueError("verification width must be a positive integer")
    if type(max_tokens) is not int or max_tokens < width:
        raise ValueError("max_tokens must cover the maximum verification width")
    unbounded = request_capacity(concurrency) * width
    return min(unbounded, max_tokens)


def speculative_shapes(concurrency, widths, token_capacity=None):
    """Cover every prefix inside the target-token envelope and every decode batch."""
    batches = batch_capacities(concurrency)
    if (not widths or widths[0] != 1 or tuple(sorted(set(widths))) != tuple(widths)
            or any(type(w) is not int or not 1 <= w < 1 << 31 for w in widths)):
        raise ValueError("speculative widths must increase from one within Int32 token lengths")
    capacity = speculative_token_capacity(concurrency, widths[-1], token_capacity)
    return tuple((batch, width) for batch in batches for width in reversed(widths)
                 if width == 1 or batch * width <= capacity)


def _canonical_packed_ladder(capacity: int) -> tuple[int, ...]:
    """Tile-aligned half-octave token capacities (2, 4, 6, 8, 12, 16, 24, 32, 48, 64, ...)."""
    points = [2]
    power = 4
    while power <= capacity:
        points.append(power)
        half = power + (power // 2)
        if half <= capacity:
            points.append(half)
        power *= 2
    return tuple(points)


def _packed_batch_bounds(batches: tuple[int, ...], width: int, capacity: int) -> list[tuple[int, int, int]]:
    ladder = _canonical_packed_ladder(capacity)
    bounds = []
    for batch in batches:
        upper = min(capacity, batch * width)
        if batch + 1 > upper:
            continue
        raw_floor = 2 if batch == 1 else (4 if batch == 2 else batch + (batch + 1) // 2)
        lower = next((p for p in ladder if raw_floor <= p <= upper), upper)
        bounds.append((batch, lower, upper))
    return bounds


def _canonical_batch_points(lower: int, upper: int, ladder: tuple[int, ...]) -> tuple[list[int], list[int]]:
    """Return (sparse_2x_points, fine_15x_points) within [lower, upper]."""
    fine = [lower]
    fine.extend(p for p in ladder if lower < p < upper)
    if upper != lower:
        fine.append(upper)
    sparse = [fine[0]]
    for index in range(1, len(fine) - 1):
        if fine[index + 1] > sparse[-1] * 2:
            sparse.append(fine[index])
    if fine[-1] != sparse[-1]:
        sparse.append(fine[-1])
    return sparse, fine


def default_packed_graph_budget(concurrency, width, token_capacity=None) -> int:
    """Default packed graph count matching the canonical 2x tile-aligned ladder."""
    return len(packed_speculative_shapes(concurrency, width, token_capacity, graph_budget=None))


def packed_speculative_shapes(concurrency, width, token_capacity=None, graph_budget=None):
    """Cover physical row capacities with a tile-aligned canonical ladder and nested refinement.

    Each eligible batch starts at a tile-aligned floor (2 at B=1, 4 at B=2, canonical >= 1.5*B
    at B>=4) and covers up to min(token_capacity, B*width). When `graph_budget` is omitted, each
    batch keeps canonical ladder steps spaced at most 2x apart. Explicit budgets >= endpoint count
    refine strictly monotonically: canonical 2x points first, then canonical 1.5x points, then
    integer geometric midpoints across the largest remaining multiplicative gap.
    """
    batches = batch_capacities(concurrency)
    if type(width) is not int or not 2 <= width < 1 << 31:
        raise ValueError("packed verification width must be an integer from two within Int32 token lengths")
    capacity = speculative_token_capacity(concurrency, width, token_capacity)
    ladder = _canonical_packed_ladder(capacity)
    bounds = _packed_batch_bounds(batches, width, capacity)

    endpoints = set()
    base_shapes = set()
    fine_pool: dict[int, set[int]] = {}
    base_pool: dict[int, set[int]] = {}
    total = 0
    for batch, lower, upper in bounds:
        endpoints.update(((batch, lower), (batch, upper)))
        sparse, fine = _canonical_batch_points(lower, upper, ladder)
        for p in sparse:
            base_shapes.add((batch, p))
        base_pool[batch] = set(sparse) - {lower, upper}
        fine_pool[batch] = set(fine) - set(sparse)
        total += upper - lower + 1

    if graph_budget is None:
        return tuple(sorted(base_shapes))

    if type(graph_budget) is not int or graph_budget < len(endpoints):
        eligible = len(bounds)
        bucket_word = "bucket" if eligible == 1 else "buckets"
        raise ValueError(f"speculative graph budget must be an integer of at least {len(endpoints)} "
                         f"to cover packed capacity endpoints across {eligible} eligible request {bucket_word}")

    shapes = set(endpoints)
    target = min(graph_budget, total)

    def _refine_from_pool(pool: dict[int, set[int]]):
        while len(shapes) < target:
            best_key = None
            best_choice = None
            for batch, _, _ in bounds:
                rem = pool.get(batch)
                if not rem:
                    continue
                present = sorted(p for b, p in shapes if b == batch)
                for lo, hi in zip(present, present[1:]):
                    cands = [p for p in rem if lo < p < hi]
                    if not cands:
                        continue
                    mid = min(cands, key=lambda v: (max(Fraction(v, lo), Fraction(hi, v)), v))
                    key = (-Fraction(hi, lo), batch, lo, hi, mid)
                    if best_key is None or key < best_key:
                        best_key = key
                        best_choice = (batch, mid)
            if best_choice is None:
                break
            batch, mid = best_choice
            shapes.add((batch, mid))
            pool[batch].remove(mid)

    _refine_from_pool(base_pool)
    _refine_from_pool(fine_pool)

    if len(shapes) < target:
        intervals = []

        def push_interval(batch, lo, hi):
            if hi - lo > 1:
                heapq.heappush(intervals, (-Fraction(hi, lo), batch, lo, hi))

        for batch, _, _ in bounds:
            present = sorted(p for b, p in shapes if b == batch)
            for lo, hi in zip(present, present[1:]):
                push_interval(batch, lo, hi)
        while len(shapes) < target and intervals:
            _, batch, lo, hi = heapq.heappop(intervals)
            root = isqrt(lo * hi)
            candidates = (value for value in (root, root + 1) if lo < value < hi)
            middle = min(candidates, key=lambda value:
                         (max(Fraction(value, lo), Fraction(hi, value)), value))
            shapes.add((batch, middle))
            push_interval(batch, lo, middle)
            push_interval(batch, middle, hi)

    return tuple(sorted(shapes))


def proposal_shapes(concurrency, drafts):
    """Full configured proposal blocks cover every request batch."""
    if type(drafts) is not int or not 1 <= drafts < (1 << 31) - 1:
        raise ValueError("proposal depth must be positive and fit Int32 verification lengths")
    return tuple((batch, drafts) for batch in batch_capacities(concurrency))


def mixed_shapes(concurrency, chunk_size, widths=(1,), token_capacity=None):
    """Cover prompt lengths and verification depths without their Cartesian product.

    Each batch retains every prompt bucket at width one and every other width
    at a common prompt bucket. The anchor minimizes the worst multiplicative
    distance to the shortest and longest chunks, balancing padding of short
    prompts against subdivision of long prompts. Pure and mixed graphs use the
    same bounded batch/width coverage. This is a bounded coverage policy, not a latency model.
    """
    shapes = set(speculative_shapes(concurrency, widths, token_capacity))
    prompts = prefill_capacities(chunk_size)
    anchor = min(prompts, key=lambda p: (max(p / prompts[0], prompts[-1] / p), p))
    return tuple((batch, width, prompt)
        for batch in reversed(batch_capacities(concurrency)) if batch > 1
        for width in reversed(widths) if (batch, width) in shapes
        for prompt in reversed(prompts) if width == 1 or prompt == anchor)


def parallel_speculative_shapes(concurrency, widths, token_capacity=None, graph_budget=None, *, fixed_width=None):
    """Complete parallel rounds with independent packed target and sampled row capacities."""
    speculative_shapes(concurrency, widths, token_capacity)
    batches = batch_capacities(concurrency)
    width = max(widths) if fixed_width is None else fixed_width
    if fixed_width is not None and fixed_width not in widths:
        raise ValueError("fixed verification width must belong to the prepared widths")
    rounds = [(batch, 1, batch) for batch in batches]
    if width > 1:
        rounds.extend((batch, width, packed) for batch, packed in packed_speculative_shapes(
            concurrency, width, token_capacity, graph_budget))
    return tuple(rounds)


RAGGED_PACKED_PREFILL_COVER: tuple[tuple[int, int, int], ...] = (
    (4, 1024, 1024),
    (8, 1536, 1536),
    (8, 2048, 2048),
    (16, 2048, 4096),
)


def ragged_packed_prefill_shapes(
    max_active: int,
    prefill_chunk_size: int,
    *,
    max_request_capacity: int | None = None,
    candidates: tuple[tuple[int, int, int], ...] = RAGGED_PACKED_PREFILL_COVER,
) -> tuple[tuple[int, int, int], ...]:
    """Return a 4-graph ragged-dominant packed ``terminal_prefill`` `(B, W_req, P_cap)` cover.

    Decouples the per-request width ceiling ``W_req = min(P_cap, 2048)`` from ``P_cap / B`` so
    heterogeneous multi-request prompts up to 2,048 tokens coalesce without falling back to
    serial ``B = 1`` prefill or over-padding 2-request bursts, while keeping the total packed
    prefill catalog compact (4 static graphs).
    """
    if type(max_active) is not int or max_active < 1:
        raise ValueError("max_active must be a positive integer")
    if type(prefill_chunk_size) is not int or prefill_chunk_size < 64 or prefill_chunk_size % 64:
        raise ValueError("prefill_chunk_size must be a 64-aligned integer >= 64")
    if max_active < 2:
        return ()
    batch_limit = max_active if max_request_capacity is None else min(max_active, max_request_capacity)
    selected: list[tuple[int, int, int]] = []
    for batch, width, packed in candidates:
        if (
            2 <= batch <= batch_limit
            and 0 < width <= packed <= prefill_chunk_size
            and batch <= packed <= batch * width
            and packed >= 64
            and packed % 64 == 0
        ):
            selected.append((batch, width, packed))
    return tuple(selected)
