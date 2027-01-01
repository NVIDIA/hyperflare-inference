# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Serving-metadata helper for domain-agnostic dynamic weight-patching adapter cores."""

from __future__ import annotations

import base64
from collections.abc import Mapping, Sequence
import math
from typing import Any

from . import runtime_core_pb2 as pb

_PATCH_GRAPH_KINDS = frozenset({
    pb.PATCH_BEGIN,
    pb.PATCH_ACCUMULATE,
    pb.PATCH_COMMIT,
    "PATCH_BEGIN",
    "PATCH_ACCUMULATE",
    "PATCH_COMMIT",
    "patch_begin",
    "patch_accumulate",
    "patch_commit",
})


def _encode_core_id_base64(value: bytes | bytearray | str) -> str:
    if isinstance(value, (bytes, bytearray)):
        raw = bytes(value)
    elif isinstance(value, str):
        text = value.strip()
        if len(text) == 64:
            try:
                raw = bytes.fromhex(text)
            except ValueError:
                raw = base64.b64decode(text, validate=True)
        else:
            raw = base64.b64decode(text, validate=True)
    else:
        raise ValueError("source_base_core_id must be 32 raw bytes, a 64-hex string, or base64")
    if len(raw) != 32:
        raise ValueError(f"source_base_core_id must decode to 32 bytes, got {len(raw)}")
    return base64.b64encode(raw).decode("ascii")


def adapter_server_config(
    *,
    adapter_name: str,
    base_model_identity: str,
    source_base_core_id: bytes | bytearray | str,
    model_contract: Mapping[str, Any],
    adapter_base_spans: Sequence[Mapping[str, Any]],
    default_scale: float = 1.0,
    staging_buffer: str | None = None,
    model_id: str | None = None,
) -> dict[str, Any]:
    """Build a domain-agnostic serving configuration for a prepared weight-patching adapter core.

    Adapter cores declare ``PATCH_BEGIN``, ``PATCH_ACCUMULATE``, and/or ``PATCH_COMMIT`` graphs
    with zero vocabularies and zero KV cache, and work identically across LLM, encode, and
    diffusion base cores.
    """
    if not isinstance(adapter_name, str) or not adapter_name.strip():
        raise ValueError("adapter_server_config requires a nonempty adapter_name")
    if not isinstance(base_model_identity, str) or not base_model_identity.strip():
        raise ValueError("adapter_server_config requires a nonempty base_model_identity")
    resolved_model_id = adapter_name if model_id is None else model_id
    if not isinstance(resolved_model_id, str) or not resolved_model_id.strip():
        raise ValueError("adapter_server_config requires a nonempty model_id")
    scale = float(default_scale)
    if not math.isfinite(scale) or scale == 0.0:
        raise ValueError("adapter_server_config default_scale must be a finite nonzero float")
    if not isinstance(model_contract, Mapping):
        raise ValueError("adapter_server_config requires a model_contract mapping")
    graphs = model_contract.get("graphs") or ()
    if not graphs:
        raise ValueError("adapter_server_config requires at least one patch graph in model_contract")
    for graph in graphs:
        if not isinstance(graph, Mapping) or graph.get("kind") not in _PATCH_GRAPH_KINDS:
            raise ValueError(
                "adapter_server_config model_contract graphs must declare PATCH_BEGIN, "
                "PATCH_ACCUMULATE, or PATCH_COMMIT"
            )
    if int(model_contract.get("vocabulary", 0)) != 0 or int(
        model_contract.get("input_vocabulary", 0)
    ) != 0:
        raise ValueError("adapter_server_config requires zero vocabulary sizes")
    spans = list(adapter_base_spans)
    if not spans:
        raise ValueError("adapter_server_config requires at least one adapter_base_span")
    for span in spans:
        if not isinstance(span, Mapping):
            raise ValueError("adapter_base_spans entries must be mappings")
        for key in ("allocation", "fixed_va", "byte_offset", "byte_length", "base_payload_sha256"):
            if key not in span:
                raise ValueError(f"adapter_base_span missing required key {key!r}")

    adapter_meta: dict[str, Any] = {
        "adapter_name": adapter_name,
        "base_model_identity": base_model_identity,
        "source_base_core_id": _encode_core_id_base64(source_base_core_id),
        "default_scale": scale,
    }
    if staging_buffer is not None:
        if not isinstance(staging_buffer, str) or not staging_buffer.strip():
            raise ValueError("adapter_server_config staging_buffer must be a nonempty string or None")
        adapter_meta["staging_buffer"] = staging_buffer

    return {
        "model_id": resolved_model_id,
        "assets": {},
        "model_contract": dict(model_contract),
        "adapter": adapter_meta,
        "adapter_base_spans": [dict(span) for span in spans],
    }
