# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Serving-metadata helpers for stateless zero-KV GraphOperation::ENCODE cores."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from . import runtime_core_pb2 as pb

DEFAULT_ENCODE_MAX_BODY_BYTES = 32 << 20
_MAX_BODY_BYTES = 256 << 20

_ENCODE_GRAPH_OPS = frozenset({pb.ENCODE, "ENCODE"})
_ENCODE_OUTPUT_KINDS = frozenset({
    pb.EMBEDDING_F32,
    pb.SCORE_F32,
    "EMBEDDING_F32",
    "SCORE_F32",
})


def encode_server_config(
    *,
    model_id: str,
    identity: str,
    model_contract: Mapping[str, Any],
    max_sequence_tokens: int,
    frontend: Mapping[str, Any],
    assets: Mapping[str, Any],
    max_active: int | None = None,
    served_names: Sequence[str] = (),
    max_body_bytes: int = DEFAULT_ENCODE_MAX_BODY_BYTES,
) -> dict[str, Any]:
    """Build a zero-KV, zero-state-row serving configuration for a stateless encoder core.

    Stateless encoder cores carry no paged KV cache (``pages=0``, ``page_tokens=0``,
    ``snapshots=0``), no continuation state rows (``state_rows=0``), no text sampling
    defaults, and no speculative proposal source. Multi-document batch requests default
    to a 32 MiB HTTP body ceiling.
    """
    if not isinstance(model_id, str) or not model_id:
        raise ValueError("encode server_config requires a nonempty model_id")
    if not isinstance(identity, str) or not identity:
        raise ValueError("encode server_config requires a nonempty identity")
    if not isinstance(model_contract, Mapping):
        raise ValueError("encode server_config requires a model_contract mapping")
    if model_contract.get("iteration_bounds") is not None:
        raise ValueError("encode server_config cannot declare iteration_bounds")
    if model_contract.get("vocabulary", 0) != 0:
        raise ValueError("encode server_config requires vocabulary == 0")
    cache = model_contract.get("cache")
    if isinstance(cache, Mapping) and (
        cache.get("page_tokens", 0) != 0
        or cache.get("regions")
        or cache.get("page_tables")
    ):
        raise ValueError("encode server_config requires an empty zero-KV cache contract")
    graphs = model_contract.get("graphs") or ()
    if not graphs or not all(
        isinstance(graph, Mapping) and graph.get("kind") in _ENCODE_GRAPH_OPS
        for graph in graphs
    ):
        raise ValueError(
            "encode server_config requires at least one graph and only GraphOperation::ENCODE graphs"
        )
    has_encode_output = any(
        isinstance(output, Mapping) and output.get("kind") in _ENCODE_OUTPUT_KINDS
        for graph in graphs
        for output in (graph.get("outputs") or ())
    )
    if not has_encode_output:
        raise ValueError(
            "encode server_config requires at least one graph declaring an EMBEDDING_F32 or SCORE_F32 output"
        )
    if type(max_sequence_tokens) is not int or max_sequence_tokens <= 0:
        raise ValueError("encode max_sequence_tokens must be a positive integer")
    if max_active is not None and (type(max_active) is not int or max_active <= 0):
        raise ValueError("encode max_active must be a positive integer or None")
    if type(max_body_bytes) is not int or not 0 < max_body_bytes <= _MAX_BODY_BYTES:
        raise ValueError(
            f"encode max_body_bytes must be a positive integer up to {_MAX_BODY_BYTES}"
        )
    config: dict[str, Any] = {
        "model_id": model_id,
        "identity": identity,
        "model_contract": dict(model_contract),
        "max_sequence_tokens": max_sequence_tokens,
        "prefill_chunk_size": 0,
        "pages": 0,
        "state_rows": 0,
        "snapshots": 0,
        "page_tokens": 0,
        "max_body_bytes": max_body_bytes,
        "frontend": dict(frontend),
        "assets": dict(assets),
    }
    if max_active is not None:
        config["max_active"] = max_active
    if served_names:
        config["served_names"] = list(served_names)
    return config
