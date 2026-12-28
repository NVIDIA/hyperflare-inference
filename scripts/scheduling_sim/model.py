# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Explicit graph costs and useful work. Times are milliseconds."""

from collections.abc import Iterable
from dataclasses import dataclass
from math import isfinite


def expected_output(probabilities: tuple[float, ...], width: int) -> float:
    if width < 1 or width > len(probabilities) + 1:
        raise ValueError("verification width exceeds the acceptance profile")
    if any(not isfinite(p) or not 0 <= p <= 1 for p in probabilities):
        raise ValueError("conditional acceptance probabilities must be in [0, 1]")
    survival = 1.0
    output = 1.0
    for probability in probabilities[:width - 1]:
        survival *= probability
        output += survival
    return output


def validate_context_variant_thresholds(
    thresholds: Iterable[int],
    *,
    prefill_capacity: int,
    decode_capacity: int,
    prefill_batch_capacity: int,
) -> None:
    previous = 0
    saw_any = False
    for threshold in thresholds:
        if not saw_any:
            saw_any = True
            if not prefill_capacity or decode_capacity or prefill_batch_capacity != 1:
                raise ValueError("context variants apply only to single-request pure-prefill graphs")
        if type(threshold) is not int or threshold <= previous:
            raise ValueError("context variant thresholds must be strictly increasing positive integers")
        previous = threshold


def variant_regime_for_thresholds(thresholds: Iterable[int], start_position: int) -> int:
    regime = 0
    for index, threshold in enumerate(thresholds, start=1):
        if start_position >= threshold:
            regime = index
        else:
            break
    return regime


@dataclass(frozen=True)
class Graph:
    name: str
    duration_ms: float
    prefill_capacity: int = 0
    decode_capacity: int = 0
    width: int = 1
    prefill_batch_capacity: int = 1
    packed_token_capacity: int = 0
    context_variants: tuple[tuple[int, float], ...] = ()

    def __post_init__(self):
        if not self.name or not isfinite(self.duration_ms) or self.duration_ms <= 0:
            raise ValueError("graphs require a name and a positive finite duration")
        if (min(self.prefill_capacity, self.decode_capacity, self.packed_token_capacity) < 0
                or self.width < 1 or self.prefill_batch_capacity < 1):
            raise ValueError("invalid graph capacities")
        if not self.prefill_capacity and not self.decode_capacity:
            raise ValueError("a graph must have a prefill or decode lane")
        if not self.decode_capacity and self.width != 1:
            raise ValueError("prefill-only graphs cannot have speculative lanes")
        if self.prefill_batch_capacity >= 2:
            if not self.prefill_capacity or self.decode_capacity or self.width != 1:
                raise ValueError("packed prefill graphs must be prefill-only with width 1")
            if not (max(self.prefill_batch_capacity, self.prefill_capacity)
                    <= self.packed_token_capacity
                    <= self.prefill_batch_capacity * self.prefill_capacity):
                raise ValueError("invalid packed prefill token capacity")
        elif self.packed_token_capacity != 0:
            raise ValueError("packed_token_capacity requires prefill_batch_capacity >= 2")
        if self.context_variants:
            normalized: list[tuple[int, float]] = []
            for entry in self.context_variants:
                if isinstance(entry, (str, bytes)) or not isinstance(entry, Iterable):
                    raise ValueError("context variants must be (threshold, duration_ms) pairs")
                pair = tuple(entry)
                if len(pair) != 2:
                    raise ValueError("context variants must be (threshold, duration_ms) pairs")
                threshold, duration = pair
                if isinstance(duration, bool) or not isinstance(duration, (int, float)):
                    raise ValueError("context variant durations must be positive and finite")
                duration_f = float(duration)
                if not isfinite(duration_f) or duration_f <= 0:
                    raise ValueError("context variant durations must be positive and finite")
                normalized.append((threshold, duration_f))
            object.__setattr__(self, "context_variants", tuple(normalized))
            validate_context_variant_thresholds(
                (threshold for threshold, _ in self.context_variants),
                prefill_capacity=self.prefill_capacity,
                decode_capacity=self.decode_capacity,
                prefill_batch_capacity=self.prefill_batch_capacity,
            )
        elif self.context_variants != ():
            if isinstance(self.context_variants, (str, bytes)) or not isinstance(
                self.context_variants, Iterable
            ):
                raise ValueError("context variants must be an iterable of (threshold, duration_ms) pairs")
            object.__setattr__(self, "context_variants", ())

    def variant_regime(self, start_position: int) -> int:
        if not self.context_variants:
            return 0
        return variant_regime_for_thresholds(
            (threshold for threshold, _ in self.context_variants), start_position
        )

    def duration_at(self, start_position: int) -> float:
        regime = self.variant_regime(start_position)
        return self.context_variants[regime - 1][1] if regime else self.duration_ms


@dataclass(frozen=True)
class View:
    """Observable state. The actual EOS position is absent."""

    name: str
    remaining_prefill: int
    output_budget: int
    acceptance: tuple[float, ...]
    weight: float = 1.0
    last_service_ms: float = 0.0
    consumed_prefill: int = 0

    def __post_init__(self):
        if self.remaining_prefill < 0 or self.output_budget < 1:
            raise ValueError("invalid remaining request work")
        if type(self.consumed_prefill) is not int or self.consumed_prefill < 0:
            raise ValueError("consumed prefill tokens must be a nonnegative integer")
        if not isfinite(self.weight) or self.weight <= 0:
            raise ValueError("request weight must be positive and finite")
        expected_output(self.acceptance, 1)


@dataclass(frozen=True)
class Value:
    """One prefill token is one unit; one output token is decode_value units."""

    decode_value: float

    def __post_init__(self):
        if not isfinite(self.decode_value) or self.decode_value <= 0:
            raise ValueError("decode token value must be positive and finite")


@dataclass(frozen=True)
class Lane:
    name: str
    prefill: int
    width: int
    expected_output: float
    weight: float

    def useful_work(self, value: Value) -> float:
        return self.weight * (self.prefill + value.decode_value * self.expected_output)


@dataclass(frozen=True)
class Action:
    graph: Graph
    lanes: tuple[Lane, ...]

    def expected_work(self, value: Value) -> float:
        return sum(lane.useful_work(value) for lane in self.lanes)

    def score(self, value: Value) -> float:
        return self.expected_work(value) / self.graph.duration_ms


@dataclass(frozen=True)
class Request:
    name: str
    prompt_tokens: int
    output_tokens: int
    arrival_ms: float = 0.0
    acceptance: tuple[float, ...] = (1.0,) * 7
    max_new_tokens: int = 4096
    weight: float = 1.0

    def __post_init__(self):
        if not self.name or self.prompt_tokens < 0 or self.output_tokens < 1:
            raise ValueError("invalid request dimensions")
        if not isfinite(self.arrival_ms) or self.arrival_ms < 0:
            raise ValueError("arrival must be finite and nonnegative")
        View(self.name, self.prompt_tokens, self.max_new_tokens, self.acceptance, self.weight)
