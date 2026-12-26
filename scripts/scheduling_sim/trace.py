# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Load prompt-free request-shape traces into simulator inputs."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from math import isfinite
from pathlib import Path
from typing import Any

from .model import Request, expected_output

DEFAULT_TRACE_ACCEPTANCE: tuple[float, ...] = (1.0,) * 7
DEFAULT_MAX_NEW_TOKENS = 4096


@dataclass(frozen=True)
class TraceRecord:
    """Normalized prompt-free shape record for one inference request."""

    name: str
    arrival_ms: float
    prompt_tokens: int
    cached_prefix_tokens: int
    computed_prompt_tokens: int
    output_tokens: int
    max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS
    session_id: str | None = None
    concurrency_group: str | None = None
    think_ms: float | None = None
    raw_arrival_ms: float | None = None
    raw_end_ms: float | None = None
    acceptance: tuple[float, ...] = DEFAULT_TRACE_ACCEPTANCE
    weight: float = 1.0

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("trace records require a non-empty request name")
        if not isfinite(self.arrival_ms) or self.arrival_ms < 0:
            raise ValueError(f"{self.name}: arrival_ms must be finite and nonnegative")
        if (
            self.prompt_tokens < 0
            or self.cached_prefix_tokens < 0
            or self.computed_prompt_tokens < 0
            or self.cached_prefix_tokens + self.computed_prompt_tokens != self.prompt_tokens
        ):
            raise ValueError(
                f"{self.name}: prompt_tokens ({self.prompt_tokens}) must equal "
                f"cached_prefix_tokens ({self.cached_prefix_tokens}) + "
                f"computed_prompt_tokens ({self.computed_prompt_tokens})"
            )
        if self.output_tokens < 1 or self.max_new_tokens < 1:
            raise ValueError(f"{self.name}: output_tokens and max_new_tokens must be positive")
        if self.think_ms is not None and (not isfinite(self.think_ms) or self.think_ms < 0):
            raise ValueError(f"{self.name}: think_ms must be finite and nonnegative")
        if not isfinite(self.weight) or self.weight <= 0:
            raise ValueError(f"{self.name}: weight must be finite and positive")
        expected_output(self.acceptance, 1)

    @property
    def group_id(self) -> str | None:
        """Session or concurrency-group key for closed-loop turn ordering."""
        return self.session_id if self.session_id is not None else self.concurrency_group

    def to_request(self, *, acceptance: tuple[float, ...] | None = None) -> Request:
        """Convert this shape record into an open-loop simulator Request."""
        return Request(
            name=self.name,
            prompt_tokens=self.computed_prompt_tokens,
            output_tokens=self.output_tokens,
            arrival_ms=self.arrival_ms,
            acceptance=self.acceptance if acceptance is None else acceptance,
            max_new_tokens=self.max_new_tokens,
            weight=self.weight,
        )


def _require_int(row: dict[str, Any], key: str, *, context: str, minimum: int = 0) -> int:
    value = row[key]
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{context}: {key} must be an integer >= {minimum}")
    return value


def _optional_nonneg_float(row: dict[str, Any], key: str, *, context: str) -> float | None:
    if key not in row or row[key] is None:
        return None
    value = row[key]
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(float(value)):
        raise ValueError(f"{context}: {key} must be a finite number")
    result = float(value)
    if result < 0:
        raise ValueError(f"{context}: {key} must be finite and nonnegative")
    return result


def _optional_str(row: dict[str, Any], key: str, *, context: str) -> str | None:
    if key not in row or row[key] is None:
        return None
    value = row[key]
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{context}: {key} must be a non-empty string when present")
    return value


def _parse_arrival_ms(row: dict[str, Any], *, trace_start_ns: float | None, context: str) -> float:
    present = [k for k in ("arrival_s", "arrival_ms", "arrival_ns") if k in row and row[k] is not None]
    if len(present) > 1:
        raise ValueError(f"{context}: specify at most one of arrival_s, arrival_ms, or arrival_ns")
    if not present:
        return 0.0
    key = present[0]
    raw = row[key]
    if isinstance(raw, bool) or not isinstance(raw, (int, float)) or not isfinite(float(raw)):
        raise ValueError(f"{context}: {key} must be a finite number")
    val = float(raw)
    if key == "arrival_s":
        ms = val * 1000.0
    elif key == "arrival_ms":
        ms = val
    else:
        origin = 0.0 if trace_start_ns is None else trace_start_ns
        ms = (val - origin) / 1e6
    if ms < 0:
        raise ValueError(f"{context}: arrival time must be nonnegative")
    return ms


def _parse_prompt_counts(row: dict[str, Any], *, context: str) -> tuple[int, int, int]:
    prompt_key = "prompt_tokens" if "prompt_tokens" in row else (
        "total_prompt_tokens" if "total_prompt_tokens" in row else None
    )
    computed_present = "computed_prompt_tokens" in row and row["computed_prompt_tokens"] is not None
    cached_keys = [
        k for k in ("cached_prefix_tokens", "prefix_tokens", "reused_prompt_tokens")
        if k in row and row[k] is not None
    ]
    if len(cached_keys) > 1:
        values = {_require_int(row, k, context=context, minimum=0) for k in cached_keys}
        if len(values) > 1:
            raise ValueError(
                f"{context}: conflicting cached prefix fields ({', '.join(cached_keys)})"
            )

    cached = _require_int(row, cached_keys[0], context=context, minimum=0) if cached_keys else None
    computed = _require_int(row, "computed_prompt_tokens", context=context, minimum=0) if computed_present else None

    if prompt_key is not None:
        prompt = _require_int(row, prompt_key, context=context, minimum=0)
        if computed is not None and cached is not None:
            if cached + computed != prompt:
                raise ValueError(
                    f"{context}: cached prefix ({cached}) + computed_prompt_tokens ({computed}) "
                    f"must equal {prompt_key} ({prompt})"
                )
        elif computed is not None:
            if computed > prompt:
                raise ValueError(f"{context}: computed_prompt_tokens exceeds {prompt_key}")
            cached = prompt - computed
        else:
            cached = 0 if cached is None else cached
            if cached > prompt:
                raise ValueError(f"{context}: cached prefix tokens exceed {prompt_key}")
            computed = prompt - cached
        return prompt, cached, computed

    if computed is not None:
        cached = 0 if cached is None else cached
        return computed + cached, cached, computed

    raise ValueError(f"{context}: missing prompt_tokens (or computed_prompt_tokens)")


def _parse_acceptance(
    row: dict[str, Any],
    default_acceptance: tuple[float, ...],
    *,
    context: str,
) -> tuple[float, ...]:
    if "acceptance" not in row or row["acceptance"] is None:
        return default_acceptance
    raw = row["acceptance"]
    if not isinstance(raw, list) or any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in raw):
        raise ValueError(f"{context}: acceptance must be a list of probabilities in [0, 1]")
    probs = tuple(float(v) for v in raw)
    expected_output(probs, 1)
    return probs


def _extract_raw_rows(text: str) -> tuple[list[dict[str, Any]], float | None]:
    stripped = text.strip()
    if not stripped:
        raise ValueError("trace file is empty")
    if stripped[0] == "[":
        data = json.loads(stripped)
        if not isinstance(data, list):
            raise ValueError("JSON trace array must contain request objects")
        return data, None
    if stripped[0] == "{":
        try:
            obj = json.loads(stripped)
        except json.JSONDecodeError:
            obj = None
        if isinstance(obj, dict) and "requests" in obj and isinstance(obj["requests"], list):
            start_ns = obj.get("trace_start_ns")
            origin = float(start_ns) if isinstance(start_ns, (int, float)) and not isinstance(start_ns, bool) else None
            return obj["requests"], origin
    rows: list[dict[str, Any]] = []
    for line_no, raw_line in enumerate(text.splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"line {line_no}: invalid JSON ({exc.msg})") from exc
        if not isinstance(item, dict):
            raise TypeError(f"line {line_no}: each JSONL trace entry must be a JSON object")
        rows.append(item)
    return rows, None


def load_trace(
    path: Path | str,
    *,
    default_acceptance: tuple[float, ...] = DEFAULT_TRACE_ACCEPTANCE,
    normalize_origin: bool = False,
) -> list[TraceRecord]:
    """Load a prompt-free request trace from JSONL or JSON into TraceRecords.

    Accepted formats:
      - JSONL: one JSON object per non-empty line
      - JSON array: list of request objects
      - JSON object: ``{"requests": [...]}`` (optional ``trace_start_ns``)

    Each request accepts ``arrival_s`` (or ``arrival_ms`` / ``arrival_ns``),
    ``prompt_tokens`` (or ``total_prompt_tokens`` / ``computed_prompt_tokens``),
    optional ``cached_prefix_tokens`` / ``prefix_tokens`` / ``reused_prompt_tokens``,
    ``output_tokens``, and optional ``session_id``, ``concurrency_group``,
    ``max_new_tokens`` / ``max_tokens``, ``think_time_s`` / ``think_time_ms``,
    ``acceptance``, and ``weight``.
    """
    expected_output(default_acceptance, 1)
    source = Path(path)
    raw_rows, trace_start_ns = _extract_raw_rows(source.read_text(encoding="utf-8"))
    if not raw_rows:
        raise ValueError(f"{source}: trace contains no requests")

    if trace_start_ns is None and all(
        isinstance(r, dict) and "arrival_ns" in r and r["arrival_ns"] is not None
        for r in raw_rows
    ):
        ns_values = [float(r["arrival_ns"]) for r in raw_rows]
        if min(ns_values) > 1e12:
            trace_start_ns = min(ns_values)

    records: list[TraceRecord] = []
    seen_names: set[str] = set()
    for idx, row in enumerate(raw_rows):
        context = f"{source}[{idx}]"
        if not isinstance(row, dict):
            raise TypeError(f"{context}: request entry must be a JSON object")

        explicit_name = _optional_str(row, "name", context=context) or _optional_str(
            row, "request_id", context=context
        )
        name = explicit_name if explicit_name is not None else f"req-{idx:05d}"
        if name in seen_names:
            raise ValueError(f"{context}: duplicate request name {name!r}")
        seen_names.add(name)

        arrival_ms = _parse_arrival_ms(row, trace_start_ns=trace_start_ns, context=context)
        prompt_tokens, cached_prefix, computed_prompt = _parse_prompt_counts(row, context=context)

        if "output_tokens" not in row:
            raise ValueError(f"{context}: missing output_tokens")
        output_tokens = _require_int(row, "output_tokens", context=context, minimum=1)

        max_new_key = (
            "max_new_tokens"
            if "max_new_tokens" in row and row["max_new_tokens"] is not None
            else ("max_tokens" if "max_tokens" in row and row["max_tokens"] is not None else None)
        )
        max_new_tokens = (
            _require_int(row, max_new_key, context=context, minimum=1)
            if max_new_key is not None
            else max(output_tokens, DEFAULT_MAX_NEW_TOKENS)
        )

        session_id = _optional_str(row, "session_id", context=context)
        concurrency_group = _optional_str(row, "concurrency_group", context=context)

        think_s = _optional_nonneg_float(row, "think_time_s", context=context)
        think_ms = _optional_nonneg_float(row, "think_time_ms", context=context)
        if think_s is not None and think_ms is not None:
            raise ValueError(f"{context}: specify at most one of think_time_s or think_time_ms")
        resolved_think_ms = think_s * 1000.0 if think_s is not None else think_ms

        raw_arrival_ms = _optional_nonneg_float(row, "raw_arrival_ms", context=context)
        raw_end_ms = _optional_nonneg_float(row, "raw_end_ms", context=context)
        if raw_end_ms is None:
            end_s = _optional_nonneg_float(row, "end_s", context=context)
            end_ms = _optional_nonneg_float(row, "end_ms", context=context)
            if end_s is not None and end_ms is not None:
                raise ValueError(f"{context}: specify at most one of end_s or end_ms")
            if end_s is not None:
                raw_end_ms = end_s * 1000.0
                if raw_arrival_ms is None:
                    raw_arrival_ms = arrival_ms
            elif end_ms is not None:
                raw_end_ms = end_ms
                if raw_arrival_ms is None:
                    raw_arrival_ms = arrival_ms

        acceptance = _parse_acceptance(row, default_acceptance, context=context)
        weight_raw = _optional_nonneg_float(row, "weight", context=context)
        weight = 1.0 if weight_raw is None else weight_raw

        records.append(
            TraceRecord(
                name=name,
                arrival_ms=arrival_ms,
                prompt_tokens=prompt_tokens,
                cached_prefix_tokens=cached_prefix,
                computed_prompt_tokens=computed_prompt,
                output_tokens=output_tokens,
                max_new_tokens=max_new_tokens,
                session_id=session_id,
                concurrency_group=concurrency_group,
                think_ms=resolved_think_ms,
                raw_arrival_ms=raw_arrival_ms,
                raw_end_ms=raw_end_ms,
                acceptance=acceptance,
                weight=weight,
            )
        )

    if normalize_origin and records:
        min_arrival = min(rec.arrival_ms for rec in records)
        if min_arrival > 0:
            records = [
                TraceRecord(
                    name=rec.name,
                    arrival_ms=rec.arrival_ms - min_arrival,
                    prompt_tokens=rec.prompt_tokens,
                    cached_prefix_tokens=rec.cached_prefix_tokens,
                    computed_prompt_tokens=rec.computed_prompt_tokens,
                    output_tokens=rec.output_tokens,
                    max_new_tokens=rec.max_new_tokens,
                    session_id=rec.session_id,
                    concurrency_group=rec.concurrency_group,
                    think_ms=rec.think_ms,
                    raw_arrival_ms=rec.raw_arrival_ms,
                    raw_end_ms=rec.raw_end_ms,
                    acceptance=rec.acceptance,
                    weight=rec.weight,
                )
                for rec in records
            ]

    return records


def load_requests(
    path: Path | str,
    *,
    default_acceptance: tuple[float, ...] = DEFAULT_TRACE_ACCEPTANCE,
    normalize_origin: bool = False,
) -> list[Request]:
    """Load a trace file directly into open-loop simulator Request objects."""
    records = load_trace(
        path,
        default_acceptance=default_acceptance,
        normalize_origin=normalize_origin,
    )
    return [record.to_request() for record in records]


def percentile(values: Sequence[float | int], quantile: float) -> float:
    """Nearest-rank deterministic percentile over a non-empty numeric sequence."""
    if not 0.0 <= quantile <= 1.0:
        raise ValueError("quantile must be in [0, 1]")
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, round(quantile * (len(ordered) - 1))))
    return float(ordered[index])


def distribution_summary(values: Sequence[float | int], *, as_int: bool = False) -> dict[str, int | float]:
    """Return p50, p95, p99, and max for a sequence of observations."""
    if not values:
        zero: int | float = 0 if as_int else 0.0
        return {"p50": zero, "p95": zero, "p99": zero, "max": zero}
    cast = int if as_int else (lambda x: round(float(x), 2))
    return {
        "p50": cast(percentile(values, 0.50)),
        "p95": cast(percentile(values, 0.95)),
        "p99": cast(percentile(values, 0.99)),
        "max": cast(max(values)),
    }


def trace_statistics(records: Sequence[TraceRecord]) -> dict[str, Any]:
    """Compute descriptive statistics for a loaded request trace."""
    if not records:
        raise ValueError("trace statistics require at least one record")
    prompts = [r.prompt_tokens for r in records]
    cached = [r.cached_prefix_tokens for r in records]
    computed = [r.computed_prompt_tokens for r in records]
    outputs = [r.output_tokens for r in records]
    arrivals = [r.arrival_ms for r in records]
    groups = {r.group_id for r in records if r.group_id is not None}
    total_prompt = sum(prompts)
    total_cached = sum(cached)
    return {
        "request_count": len(records),
        "distinct_groups": len(groups),
        "span_ms": round(max(arrivals) - min(arrivals), 2),
        "prompt_tokens": distribution_summary(prompts, as_int=True),
        "cached_prefix_tokens": distribution_summary(cached, as_int=True),
        "computed_prompt_tokens": distribution_summary(computed, as_int=True),
        "output_tokens": distribution_summary(outputs, as_int=True),
        "prefix_reuse_ratio": round(total_cached / total_prompt, 4) if total_prompt > 0 else 0.0,
    }
