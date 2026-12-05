# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Capture unaggregated GLM-5.3-Flash-NVFP4 router and pre-router hidden-state traces.

Runs eager tensor-parallel forwards through the GLM-5.3 recipe's PreparedDecoder on
the assigned CUDA devices, recording exact per-token top-8 routed expert IDs and
weights across all 42 MoE layers (decoder layers 3 through 44) for prefill and
decode workloads, plus a contiguous decode slice of pre-router normalized hidden
states and model router/norm parameters for offline predictor evaluation.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from datetime import timedelta
import json
import os
from pathlib import Path
import tempfile
import time
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from transformers import AutoTokenizer


DEFAULT_SNAPSHOT = "/data/models/GLM-5.3-Flash-NVFP4"
DEFAULT_TEMPLATE = (
    "/home/luke/.cache/huggingface/hub/models--zai-org--GLM-5.3-Flash/"
    "snapshots/46a050bec13002ad29ee795c16e61cf4fa3c4a9c/chat_template.jinja"
)
DEFAULT_OUTPUT_DIR = (
    "/home/luke/.gemini/antigravity-cli/brain/"
    "4b345485-8421-4d39-be97-751c250c0546/scratch/stage0_traces/glm53"
)

LIVECODEBENCH_PATH = Path(
    "/home/luke/.cache/huggingface/hub/datasets--livecodebench--code_generation_lite/"
    "snapshots/0fe84c3912ea0c4d4a78037083943e8f0c4dd505/test.jsonl"
)
NEMOTRON_PROMPTS_PATH = Path(
    "/data/cache/corpora/nemotron-quality-balanced-kimi-prompts-v1/prompts.jsonl"
)
DOLLY_PATH = Path(
    "/home/luke/.cache/huggingface/hub/datasets--databricks--databricks-dolly-15k/"
    "snapshots/bdd27f4d94b9c1f951818a7da7fd7aeea5dbff1a/databricks-dolly-15k.jsonl"
)

NUM_LAYERS = 45
FIRST_MOE_LAYER = 3
NUM_MOE_LAYERS = 42
NUM_EXPERTS = 288
TOP_K = 8
HIDDEN_SIZE = 4096
INTERMEDIATE_SIZE = 2048
VOCAB_SIZE = 154880
PAGE_TOKENS = 256
EOS_TOKEN_IDS = (154820, 154827, 154829)


@dataclass
class PromptSample:
    domain: str
    source: str
    record_id: str
    text: str
    token_ids: list[int]


def _is_english_ascii(text: str) -> bool:
    if not text:
        return False
    ascii_ratio = sum(ord(ch) < 128 for ch in text) / len(text)
    if ascii_ratio < 0.98:
        return False
    lower = f" {text.lower()} "
    english_markers = (" the ", " is ", " of ", " and ", " to ", " in ", " find ", " let ", " what ")
    return sum(m in lower for m in english_markers) >= 2


def load_offline_prompts(tokenizer: Any, *, max_prompt_tokens: int = 960) -> dict[str, list[PromptSample]]:
    """Load disjoint coding, math, and chat prompt pools from locally cached JSONL corpora."""
    pools: dict[str, list[PromptSample]] = {"coding": [], "math": [], "chat": []}

    def encode_user_prompt(text: str) -> list[int]:
        return tokenizer.apply_chat_template(
            [{"role": "user", "content": text}],
            tokenize=True,
            return_dict=False,
            add_generation_prompt=True,
            reasoning_effort="high",
        )

    # Coding prompts from locally cached livecodebench/code_generation_lite.
    with LIVECODEBENCH_PATH.open("r", encoding="utf-8") as handle:
        for line_idx, line in enumerate(handle):
            if len(pools["coding"]) >= 24:
                break
            row = json.loads(line)
            title = str(row.get("question_title", "")).strip()
            body = str(row.get("question_content", "")).strip()
            text = (
                "Solve the following programming problem in Python. "
                "Explain your algorithm briefly and provide a complete, correct implementation.\n\n"
                f"{title}\n\n{body}"
            )
            if not (400 <= len(text) <= 2800):
                continue
            toks = encode_user_prompt(text)
            if 180 <= len(toks) <= max_prompt_tokens:
                pools["coding"].append(
                    PromptSample(
                        domain="coding",
                        source=str(LIVECODEBENCH_PATH),
                        record_id=f"livecodebench:test.jsonl:{line_idx}",
                        text=text,
                        token_ids=toks,
                    )
                )

    # Math prompts from locally cached Nemotron balanced prompt corpus (category == "math").
    with NEMOTRON_PROMPTS_PATH.open("r", encoding="utf-8") as handle:
        for line in handle:
            if len(pools["math"]) >= 24:
                break
            row = json.loads(line)
            if row.get("category") != "math":
                continue
            msgs = row.get("messages", [])
            if len(msgs) != 1 or msgs[0].get("role") != "user":
                continue
            text = str(msgs[0].get("content", "")).strip()
            if not (180 <= len(text) <= 2400) or not _is_english_ascii(text):
                continue
            toks = encode_user_prompt(text)
            if 80 <= len(toks) <= max_prompt_tokens:
                pools["math"].append(
                    PromptSample(
                        domain="math",
                        source=str(NEMOTRON_PROMPTS_PATH),
                        record_id=f"nemotron:{row.get('id', 'unknown')}",
                        text=text,
                        token_ids=toks,
                    )
                )

    # Chat prompts from locally cached databricks/databricks-dolly-15k across diverse categories.
    target_categories = ("open_qa", "brainstorming", "creative_writing", "general_qa", "summarization")
    per_cat: dict[str, list[PromptSample]] = {cat: [] for cat in target_categories}
    with DOLLY_PATH.open("r", encoding="utf-8") as handle:
        for line_idx, line in enumerate(handle):
            if all(len(v) >= 6 for v in per_cat.values()):
                break
            row = json.loads(line)
            cat = str(row.get("category", ""))
            if cat not in per_cat or len(per_cat[cat]) >= 6:
                continue
            instr = str(row.get("instruction", "")).strip()
            ctx = str(row.get("context", "")).strip()
            text = f"{instr}\n\nContext:\n{ctx}" if ctx else instr
            min_len = 80 if not ctx else 350
            if not (min_len <= len(text) <= 2400) or not _is_english_ascii(text):
                continue
            toks = encode_user_prompt(text)
            if 40 <= len(toks) <= max_prompt_tokens:
                per_cat[cat].append(
                    PromptSample(
                        domain="chat",
                        source=str(DOLLY_PATH),
                        record_id=f"dolly-15k:{cat}:line{line_idx}",
                        text=text,
                        token_ids=toks,
                    )
                )
    # Interleave dolly categories round-robin for diversity.
    for idx in range(6):
        for cat in target_categories:
            if idx < len(per_cat[cat]):
                pools["chat"].append(per_cat[cat][idx])

    for domain, items in pools.items():
        if len(items) < 20:
            raise RuntimeError(f"Insufficient offline prompts for domain {domain!r}: found {len(items)}")
    return pools


def _fill_prefill(metadata: Any, tokens: list[int], start: int, slot_id: int, page_ids: torch.Tensor) -> None:
    device = metadata.token_ids.device
    count = len(tokens)
    metadata.token_ids.zero_()
    metadata.token_ids[:count].copy_(torch.tensor(tokens, dtype=torch.int64, device=device))
    metadata.sample_indices.fill_(count - 1)
    delta, index = metadata.recurrent, metadata.indexed
    delta.num_seqs.fill_(1)
    delta.num_tokens.fill_(count)
    delta.query_start_loc.zero_()
    delta.query_start_loc[1:].fill_(count)
    delta.convolution_slots[0] = slot_id
    delta.fresh[0] = start == 0
    delta.accepted_tokens.fill_(1)
    delta.state_indices.zero_()
    delta.state_indices[0, 0] = slot_id
    delta.initial_state_indices[0] = slot_id if start > 0 else 0
    delta.final_state_indices[0] = slot_id
    delta.checkpoint_state_indices.zero_()
    delta.checkpoint_offsets.zero_()
    index.state_slots[0] = slot_id
    index.query_start_loc.zero_()
    index.query_start_loc[1:].fill_(count)
    index.block_table[0].copy_(page_ids)
    index.requests.zero_()
    index.positions.fill_(-1)
    pos = torch.arange(start, start + count, dtype=torch.int64, device=device)
    index.positions[:count].copy_(pos)
    index.token_slots.fill_(-1)
    index.token_slots[:count].copy_(page_ids[pos // PAGE_TOKENS].long() * PAGE_TOKENS + pos % PAGE_TOKENS)


def _fill_decode(
    metadata: Any,
    token_list: list[int],
    pos_list: list[int],
    slot_ids: list[int],
    page_table_rows: torch.Tensor,
) -> None:
    device = metadata.token_ids.device
    n = len(token_list)
    metadata.token_ids[:n].copy_(torch.tensor(token_list, dtype=torch.int64, device=device))
    metadata.sample_indices[:n].copy_(torch.arange(n, dtype=torch.int64, device=device))
    delta, index = metadata.recurrent, metadata.indexed
    delta.num_seqs.fill_(n)
    delta.num_tokens.fill_(n)
    delta.query_start_loc.copy_(torch.arange(n + 1, dtype=torch.int32, device=device))
    delta.convolution_slots[:n].copy_(torch.tensor(slot_ids, dtype=torch.int64, device=device))
    delta.fresh[:n].fill_(False)
    delta.accepted_tokens.fill_(1)
    delta.state_indices.zero_()
    delta.state_indices[:n, 0].copy_(torch.tensor(slot_ids, dtype=torch.int64, device=device))
    delta.initial_state_indices[:n].copy_(torch.tensor(slot_ids, dtype=torch.int64, device=device))
    delta.final_state_indices[:n].copy_(torch.tensor(slot_ids, dtype=torch.int64, device=device))
    delta.checkpoint_state_indices.zero_()
    delta.checkpoint_offsets.zero_()
    index.query_start_loc.copy_(torch.arange(n + 1, dtype=torch.int32, device=device))
    index.state_slots[:n].copy_(torch.tensor(slot_ids, dtype=torch.int64, device=device))
    index.block_table[:n].copy_(page_table_rows)
    index.requests[:n].copy_(torch.arange(n, dtype=torch.int64, device=device))
    pos = torch.tensor(pos_list, dtype=torch.int64, device=device)
    index.positions[:n].copy_(pos)
    for r in range(n):
        p = int(pos_list[r])
        index.token_slots[r] = page_table_rows[r, p // PAGE_TOKENS].long() * PAGE_TOKENS + (p % PAGE_TOKENS)


def _sample_tokens(
    logits: torch.Tensor,
    *,
    temperature: float,
    top_p: float,
    generator: torch.Generator,
) -> list[int]:
    """Sample one token per row on rank 0; caller broadcasts IDs across TP ranks."""
    if not bool(torch.isfinite(logits).all().item()):
        raise RuntimeError("Non-finite logits encountered during forward pass")
    if temperature <= 0.0:
        return [int(x) for x in torch.argmax(logits, dim=-1).tolist()]
    scaled = logits.float() / temperature
    probs = torch.softmax(scaled, dim=-1)
    sorted_probs, sorted_indices = torch.sort(probs, descending=True, dim=-1)
    cum_probs = torch.cumsum(sorted_probs, dim=-1)
    remove = cum_probs - sorted_probs > top_p
    sorted_probs = torch.where(remove, torch.zeros_like(sorted_probs), sorted_probs)
    sorted_probs = sorted_probs / sorted_probs.sum(dim=-1, keepdim=True)
    draws = torch.multinomial(sorted_probs, num_samples=1, generator=generator)
    chosen = sorted_indices.gather(-1, draws).squeeze(-1)
    return [int(x) for x in chosen.tolist()]


@dataclass
class CaptureHookState:
    device: torch.device
    max_tokens: int
    enabled: bool = False
    capture_hidden: bool = False
    n_valid: int = 0
    gpu_topk_ids: torch.Tensor = field(init=False)
    gpu_topk_weights: torch.Tensor = field(init=False)
    gpu_pre_hidden: torch.Tensor = field(init=False)

    def __post_init__(self) -> None:
        self.gpu_topk_ids = torch.empty((self.max_tokens, NUM_MOE_LAYERS, TOP_K), dtype=torch.int32, device=self.device)
        self.gpu_topk_weights = torch.empty(
            (self.max_tokens, NUM_MOE_LAYERS, TOP_K), dtype=torch.float32, device=self.device
        )
        self.gpu_pre_hidden = torch.empty((4, NUM_MOE_LAYERS, HIDDEN_SIZE), dtype=torch.float16, device=self.device)


def _install_moe_hooks(decoder: Any, state: CaptureHookState) -> None:
    """Wrap router_projection and routing on each MoE layer to copy routing traces on GPU."""
    for layer_idx in range(FIRST_MOE_LAYER, NUM_LAYERS):
        moe_idx = layer_idx - FIRST_MOE_LAYER
        moe = decoder.layers[layer_idx].mlp
        orig_proj = moe.router_projection
        orig_route = moe.routing

        def make_proj(fn: Any, m_idx: int) -> Any:
            def wrapped(source: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
                if state.enabled and state.capture_hidden:
                    n = state.n_valid
                    state.gpu_pre_hidden[:n, m_idx].copy_(source[:n])
                return fn(source, *args, **kwargs)

            return wrapped

        def make_route(fn: Any, m_idx: int) -> Any:
            def wrapped(logits: torch.Tensor, *args: Any, **kwargs: Any) -> Any:
                routes = fn(logits, *args, **kwargs)
                if state.enabled:
                    n = state.n_valid
                    state.gpu_topk_ids[:n, m_idx].copy_(routes.ids[:n])
                    state.gpu_topk_weights[:n, m_idx].copy_(routes.weights[:n])
                return routes

            return wrapped

        moe.router_projection = make_proj(orig_proj, moe_idx)
        moe.routing = make_route(orig_route, moe_idx)


@dataclass
class TraceAccumulator:
    name: str
    token_ids: list[np.ndarray] = field(default_factory=list)
    phases: list[np.ndarray] = field(default_factory=list)
    req_ids: list[np.ndarray] = field(default_factory=list)
    steps: list[np.ndarray] = field(default_factory=list)
    topk_ids: list[np.ndarray] = field(default_factory=list)
    topk_weights: list[np.ndarray] = field(default_factory=list)
    hidden_slices: list[np.ndarray] = field(default_factory=list)
    hidden_topk: list[np.ndarray] = field(default_factory=list)
    hidden_token_ids: list[np.ndarray] = field(default_factory=list)
    hidden_req_ids: list[np.ndarray] = field(default_factory=list)
    request_records: list[dict[str, Any]] = field(default_factory=list)

    def append(
        self,
        *,
        tokens: list[int],
        phase: int,
        req_ids: list[int],
        step_idx: int,
        topk_ids: np.ndarray,
        topk_weights: np.ndarray,
        hidden: np.ndarray | None = None,
    ) -> None:
        n = len(tokens)
        tok_arr = np.asarray(tokens, dtype=np.int32)
        req_arr = np.asarray(req_ids, dtype=np.int32)
        self.token_ids.append(tok_arr)
        self.phases.append(np.full((n,), phase, dtype=np.uint8))
        self.req_ids.append(req_arr)
        self.steps.append(np.full((n,), step_idx, dtype=np.int32))
        self.topk_ids.append(topk_ids.astype(np.uint16, copy=False))
        self.topk_weights.append(topk_weights.astype(np.float16, copy=False))
        if hidden is not None:
            self.hidden_slices.append(hidden.astype(np.float16, copy=False))
            self.hidden_topk.append(topk_ids.astype(np.uint16, copy=False))
            self.hidden_token_ids.append(tok_arr)
            self.hidden_req_ids.append(req_arr)

    def finalize_and_save(self, out_dir: Path) -> dict[str, Any]:
        wdir = out_dir / self.name
        wdir.mkdir(parents=True, exist_ok=True)
        token_ids = np.concatenate(self.token_ids, axis=0)
        phases = np.concatenate(self.phases, axis=0)
        req_ids = np.concatenate(self.req_ids, axis=0)
        steps = np.concatenate(self.steps, axis=0)
        topk_ids = np.concatenate(self.topk_ids, axis=0)
        topk_weights = np.concatenate(self.topk_weights, axis=0)

        # Validate array contracts before writing.
        total = int(token_ids.shape[0])
        assert phases.shape == (total,) and req_ids.shape == (total,) and steps.shape == (total,)
        assert topk_ids.shape == (total, NUM_MOE_LAYERS, TOP_K)
        assert topk_weights.shape == (total, NUM_MOE_LAYERS, TOP_K)
        if int(topk_ids.max()) >= NUM_EXPERTS:
            raise RuntimeError(f"{self.name}: expert ID out of range: max={int(topk_ids.max())}")
        if not bool(np.isfinite(topk_weights).all()):
            raise RuntimeError(f"{self.name}: non-finite routing weights")
        # Verify 8 distinct routed experts per (token, layer).
        sorted_ids = np.sort(topk_ids, axis=-1)
        if bool((sorted_ids[:, :, 1:] == sorted_ids[:, :, :-1]).any()):
            raise RuntimeError(f"{self.name}: duplicate expert IDs within top-{TOP_K}")

        np.save(wdir / "token_ids.npy", token_ids)
        np.save(wdir / "phases.npy", phases)
        np.save(wdir / "req_ids.npy", req_ids)
        np.save(wdir / "steps.npy", steps)
        np.save(wdir / "topk_ids.npy", topk_ids)
        np.save(wdir / "topk_weights.npy", topk_weights)

        decode_mask = phases == 1
        prefill_mask = phases == 0
        decode_stats = _routing_summary(topk_ids[decode_mask]) if bool(decode_mask.any()) else {}
        return {
            "dir": str(wdir),
            "total_tokens": total,
            "prefill_tokens": int(prefill_mask.sum()),
            "decode_tokens": int(decode_mask.sum()),
            "num_steps": int(np.unique(steps).size),
            "decode_steps": int(np.unique(steps[decode_mask]).size) if bool(decode_mask.any()) else 0,
            "num_requests": len(self.request_records),
            "requests": self.request_records,
            "decode_routing_stats": decode_stats,
            "arrays": {
                "token_ids": {"path": str(wdir / "token_ids.npy"), "shape": list(token_ids.shape), "dtype": str(token_ids.dtype)},
                "phases": {"path": str(wdir / "phases.npy"), "shape": list(phases.shape), "dtype": str(phases.dtype)},
                "req_ids": {"path": str(wdir / "req_ids.npy"), "shape": list(req_ids.shape), "dtype": str(req_ids.dtype)},
                "steps": {"path": str(wdir / "steps.npy"), "shape": list(steps.shape), "dtype": str(steps.dtype)},
                "topk_ids": {"path": str(wdir / "topk_ids.npy"), "shape": list(topk_ids.shape), "dtype": str(topk_ids.dtype)},
                "topk_weights": {"path": str(wdir / "topk_weights.npy"), "shape": list(topk_weights.shape), "dtype": str(topk_weights.dtype)},
            },
        }


def _routing_summary(topk_ids: np.ndarray) -> dict[str, Any]:
    """Compute per-layer unique experts and top-32/64/128 cumulative coverage."""
    num_tokens, num_layers, top_k = topk_ids.shape
    total_per_layer = float(num_tokens * top_k)
    unique_per_layer: list[int] = []
    cov32: list[float] = []
    cov64: list[float] = []
    cov128: list[float] = []
    for l in range(num_layers):
        counts = np.bincount(topk_ids[:, l, :].reshape(-1), minlength=NUM_EXPERTS)
        unique_per_layer.append(int((counts > 0).sum()))
        desc = np.sort(counts)[::-1]
        cov32.append(float(desc[:32].sum() / total_per_layer))
        cov64.append(float(desc[:64].sum() / total_per_layer))
        cov128.append(float(desc[:128].sum() / total_per_layer))
    return {
        "tokens": int(num_tokens),
        "unique_experts_per_layer": {
            "mean": float(np.mean(unique_per_layer)),
            "min": int(np.min(unique_per_layer)),
            "max": int(np.max(unique_per_layer)),
            "values": unique_per_layer,
        },
        "top32_coverage": {
            "mean": float(np.mean(cov32)),
            "min": float(np.min(cov32)),
            "max": float(np.max(cov32)),
            "values": [round(x, 5) for x in cov32],
        },
        "top64_coverage": {
            "mean": float(np.mean(cov64)),
            "min": float(np.min(cov64)),
            "max": float(np.max(cov64)),
            "values": [round(x, 5) for x in cov64],
        },
        "top128_coverage": {
            "mean": float(np.mean(cov128)),
            "min": float(np.min(cov128)),
            "max": float(np.max(cov128)),
            "values": [round(x, 5) for x in cov128],
        },
    }


class _TimedProxy:
    """Callable proxy forwarding attribute lookups while recording CUDA timing events."""

    def __init__(
        self,
        target: Any,
        *,
        before: torch.cuda.Event | None = None,
        after: torch.cuda.Event | None = None,
    ) -> None:
        self._target = target
        self._before = before
        self._after = after

    def __getattr__(self, name: str) -> Any:
        return getattr(self._target, name)

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        if self._before is not None:
            self._before.record()
        out = self._target(*args, **kwargs)
        if self._after is not None:
            self._after.record()
        return out


def _measure_layer_timing(
    *,
    decoders: dict[str, Any],
    metadata: dict[str, Any],
    pool: Any,
    page_rows: torch.Tensor,
    device: torch.device,
    group: Any,
    rank: int,
    hook_state: CaptureHookState,
    prefill_cap: int,
) -> dict[str, Any]:
    """Measure warmed-up TP4 eager step and per-layer CUDA-event durations with hooks disabled."""
    hook_state.enabled = False
    hook_state.capture_hidden = False
    pool.clear_for_preparation()

    # Prefill 4 slots with 512 tokens so decode1/decode4 run against populated KV/KDA state.
    probe_tokens = [100 + (i % 5000) for i in range(512)]
    with torch.no_grad():
        for r in range(4):
            _fill_prefill(metadata["prefill"], probe_tokens, 0, r + 1, page_rows[r])
            decoders["prefill"](metadata["prefill"])
        torch.cuda.synchronize(device)
        dist.barrier(group=group)

        # Measure prefill (512 tokens) over 5 iterations on slot 1.
        prefill_ms: list[float] = []
        for _ in range(5):
            _fill_prefill(metadata["prefill"], probe_tokens, 0, 1, page_rows[0])
            torch.cuda.synchronize(device)
            dist.barrier(group=group)
            t0 = time.perf_counter()
            decoders["prefill"](metadata["prefill"])
            torch.cuda.synchronize(device)
            prefill_ms.append((time.perf_counter() - t0) * 1000.0)

        # Warm up decode1 and decode4.
        for s in range(5):
            _fill_decode(metadata["decode1"], [200 + s], [512 + s], [1], page_rows[0:1])
            decoders["decode1"](metadata["decode1"])
        for s in range(5):
            _fill_decode(metadata["decode4"], [200 + s] * 4, [517 + s, 512 + s, 512 + s, 512 + s], [1, 2, 3, 4], page_rows)
            decoders["decode4"](metadata["decode4"])
        torch.cuda.synchronize(device)
        dist.barrier(group=group)

        # Measure steady-state decode1 full step time (20 steps).
        d1_step_ms: list[float] = []
        pos1 = 522
        for s in range(20):
            _fill_decode(metadata["decode1"], [300 + s], [pos1 + s], [1], page_rows[0:1])
            torch.cuda.synchronize(device)
            dist.barrier(group=group)
            t0 = time.perf_counter()
            decoders["decode1"](metadata["decode1"])
            torch.cuda.synchronize(device)
            d1_step_ms.append((time.perf_counter() - t0) * 1000.0)

        # Measure steady-state decode4 full step time (20 steps).
        d4_step_ms: list[float] = []
        pos4 = [pos1 + 20, 517, 517, 517]
        for s in range(20):
            _fill_decode(metadata["decode4"], [400 + s] * 4, [p + s for p in pos4], [1, 2, 3, 4], page_rows)
            torch.cuda.synchronize(device)
            dist.barrier(group=group)
            t0 = time.perf_counter()
            decoders["decode4"](metadata["decode4"])
            torch.cuda.synchronize(device)
            d4_step_ms.append((time.perf_counter() - t0) * 1000.0)

        # Per-layer CUDA event timing on rank 0 during 10 decode1 steps.
        layer_totals_us = np.zeros((10, NUM_LAYERS), dtype=np.float64)
        moe_only_us = np.zeros((10, NUM_MOE_LAYERS), dtype=np.float64)
        layer_kinds = [layer.module.block_type for layer in decoders["decode1"].layers]
        if rank == 0:
            layer_events = [
                (
                    torch.cuda.Event(enable_timing=True),
                    torch.cuda.Event(enable_timing=True),
                    torch.cuda.Event(enable_timing=True),
                    torch.cuda.Event(enable_timing=True),
                )
                for _ in range(NUM_LAYERS)
            ]
            orig_attrs: list[tuple[Any, Any, Any, Any]] = []
            for idx, layer in enumerate(decoders["decode1"].layers):
                ev_start, ev_mlp_start, ev_mlp_end, ev_end = layer_events[idx]
                orig_ahc = layer.attention_hc
                orig_mhc = layer.mlp_hc
                orig_mred = layer.mlp_reduce
                orig_post = layer.post
                orig_attrs.append((orig_ahc, orig_mhc, orig_mred, orig_post))

                layer.attention_hc = _TimedProxy(orig_ahc, before=ev_start)
                layer.mlp_hc = _TimedProxy(orig_mhc, after=ev_mlp_start)
                if orig_post is not None:
                    layer.mlp_reduce = _TimedProxy(orig_mred, after=ev_mlp_end)
                    layer.post = _TimedProxy(orig_post, after=ev_end)
                else:
                    # Deferred layers finish at mlp_reduce; record both end markers there.
                    layer.mlp_reduce = _TimedProxy(
                        _TimedProxy(orig_mred, after=ev_mlp_end),
                        after=ev_end,
                    )

        for s in range(10):
            _fill_decode(metadata["decode1"], [500 + s], [pos1 + 40 + s], [1], page_rows[0:1])
            dist.barrier(group=group)
            decoders["decode1"](metadata["decode1"])
            torch.cuda.synchronize(device)
            if rank == 0:
                for idx in range(NUM_LAYERS):
                    ev_start, ev_mlp_start, ev_mlp_end, ev_end = layer_events[idx]
                    layer_totals_us[s, idx] = ev_start.elapsed_time(ev_end) * 1000.0
                    if idx >= FIRST_MOE_LAYER:
                        moe_only_us[s, idx - FIRST_MOE_LAYER] = ev_mlp_start.elapsed_time(ev_mlp_end) * 1000.0

        if rank == 0:
            for idx, layer in enumerate(decoders["decode1"].layers):
                orig_ahc, orig_mhc, orig_mred, orig_post = orig_attrs[idx]
                layer.attention_hc = orig_ahc
                layer.mlp_hc = orig_mhc
                layer.mlp_reduce = orig_mred
                layer.post = orig_post

    if rank != 0:
        return {}

    per_layer_med = np.median(layer_totals_us, axis=0)
    moe_only_med = np.median(moe_only_us, axis=0)
    dense_kda_idx = [i for i in range(FIRST_MOE_LAYER)]
    moe_kda_idx = [i for i in range(FIRST_MOE_LAYER, NUM_LAYERS) if layer_kinds[i] == "linear_attention"]
    moe_mla_idx = [i for i in range(FIRST_MOE_LAYER, NUM_LAYERS) if layer_kinds[i] == "indexed_attention"]
    return {
        "mode": "tp4_eager_b12x_no_cudagraph",
        "prefill_512_tokens_ms_median": float(np.median(prefill_ms)),
        "decode_c1_step_ms_median": float(np.median(d1_step_ms)),
        "decode_c1_step_ms_mean": float(np.mean(d1_step_ms)),
        "decode_c4_step_ms_median": float(np.median(d4_step_ms)),
        "decode_c4_step_ms_mean": float(np.mean(d4_step_ms)),
        "decode_c1_layer_us_median": {
            "all_45_layers_mean": float(np.mean(per_layer_med)),
            "all_42_moe_layers_mean": float(np.mean(per_layer_med[FIRST_MOE_LAYER:])),
            "dense_kda_layers_0_2_mean": float(np.mean(per_layer_med[dense_kda_idx])),
            "moe_kda_31_layers_mean": float(np.mean(per_layer_med[moe_kda_idx])),
            "moe_mla_11_layers_mean": float(np.mean(per_layer_med[moe_mla_idx])),
            "moe_subblock_incl_allreduce_mean": float(np.mean(moe_only_med)),
            "sum_45_layers_ms": float(np.sum(per_layer_med) / 1000.0),
        },
        "notes": (
            "Measured on TP4 eager PreparedDecoder (4x RTX PRO 6000 Blackwell, PCIe switch PXB/PIX) "
            "without CUDA graph capture or torch.compile. Includes Python dispatch gaps and TP4 PCIe "
            "all-reduce latency (~2 per layer), while expert intermediate width is sharded 4x (512 vs 2048). "
            "Single-GPU CUDA-graph per-layer compute time removes TP4 all-reduce and Python dispatch overhead "
            "while multiplying routed+shared MoE GEMM work by 4x (approx 0.25-0.45 ms/layer at B=1)."
        ),
    }


def _broadcast_list(values: list[int], *, rank: int, group: Any) -> list[int]:
    box = [values if rank == 0 else None]
    dist.broadcast_object_list(box, src=0, group=group)
    return list(box[0])


def _run_prefill_sequence(
    *,
    prompt: PromptSample,
    slot_id: int,
    page_ids: torch.Tensor,
    decoder_prefill: Any,
    meta_prefill: Any,
    prefill_cap: int,
    hook_state: CaptureHookState,
    acc: TraceAccumulator | None,
    req_id: int,
    step_counter: list[int],
    rank: int,
    group: Any,
    temperature: float,
    top_p: float,
    generator: torch.Generator,
) -> tuple[int, int]:
    """Run chunked prefill for one prompt into slot_id and return (first_generated_token, prompt_len)."""
    toks = prompt.token_ids
    total_len = len(toks)
    last_logits = None
    for start in range(0, total_len, prefill_cap):
        chunk = toks[start : start + prefill_cap]
        count = len(chunk)
        _fill_prefill(meta_prefill, chunk, start, slot_id, page_ids)
        if rank == 0:
            hook_state.enabled = True
            hook_state.capture_hidden = False
            hook_state.n_valid = count
        _, logits, _, _ = decoder_prefill(meta_prefill)
        last_logits = logits
        if rank == 0 and acc is not None:
            ids_np = hook_state.gpu_topk_ids[:count].to(torch.uint16).cpu().numpy()
            wts_np = hook_state.gpu_topk_weights[:count].to(torch.float16).cpu().numpy()
            acc.append(
                tokens=chunk,
                phase=0,
                req_ids=[req_id] * count,
                step_idx=step_counter[0],
                topk_ids=ids_np,
                topk_weights=wts_np,
            )
            step_counter[0] += 1
    first_tok = (
        _sample_tokens(last_logits[:1], temperature=temperature, top_p=top_p, generator=generator)
        if rank == 0
        else [0]
    )
    first_tok = _broadcast_list(first_tok, rank=rank, group=group)
    return first_tok[0], total_len


def _run_single_seq_workload(
    *,
    name: str,
    prompt_schedule: list[tuple[PromptSample, int]],
    decoders: dict[str, Any],
    metadata: dict[str, Any],
    pool: Any,
    page_rows: torch.Tensor,
    prefill_cap: int,
    hook_state: CaptureHookState,
    tokenizer: Any,
    rank: int,
    group: Any,
    temperature: float,
    top_p: float,
    generator: torch.Generator,
    capture_decode_hidden: bool = False,
    fallback_pools: dict[str, list[PromptSample]] | None = None,
    fallback_cursors: dict[str, int] | None = None,
) -> TraceAccumulator:
    """Run sequential requests (prefill + decode1), refilling on early EOS to hit exact decode budget."""
    acc = TraceAccumulator(name=name)
    step_counter = [0]
    req_id = 0
    pool.clear_for_preparation()

    with torch.no_grad():
        for initial_prompt, target_decode_tokens in prompt_schedule:
            remaining = target_decode_tokens
            cur_prompt = initial_prompt
            while remaining > 0:
                pool.clear_for_preparation()
                next_tok, pos = _run_prefill_sequence(
                    prompt=cur_prompt,
                    slot_id=1,
                    page_ids=page_rows[0],
                    decoder_prefill=decoders["prefill"],
                    meta_prefill=metadata["prefill"],
                    prefill_cap=prefill_cap,
                    hook_state=hook_state,
                    acc=acc if rank == 0 else None,
                    req_id=req_id,
                    step_counter=step_counter,
                    rank=rank,
                    group=group,
                    temperature=temperature,
                    top_p=top_p,
                    generator=generator,
                )
                generated = [next_tok]
                cur_tok = next_tok
                decoded_this_req = 0
                hit_eos = cur_tok in EOS_TOKEN_IDS
                while decoded_this_req < remaining and not hit_eos:
                    _fill_decode(metadata["decode1"], [cur_tok], [pos], [1], page_rows[0:1])
                    if rank == 0:
                        hook_state.enabled = True
                        hook_state.capture_hidden = capture_decode_hidden
                        hook_state.n_valid = 1
                    _, logits, _, _ = decoders["decode1"](metadata["decode1"])
                    if rank == 0:
                        ids_np = hook_state.gpu_topk_ids[:1].to(torch.uint16).cpu().numpy()
                        wts_np = hook_state.gpu_topk_weights[:1].to(torch.float16).cpu().numpy()
                        hid_np = hook_state.gpu_pre_hidden[:1].cpu().numpy() if capture_decode_hidden else None
                        acc.append(
                            tokens=[cur_tok],
                            phase=1,
                            req_ids=[req_id],
                            step_idx=step_counter[0],
                            topk_ids=ids_np,
                            topk_weights=wts_np,
                            hidden=hid_np,
                        )
                        step_counter[0] += 1
                    decoded_this_req += 1
                    pos += 1
                    sampled = (
                        _sample_tokens(logits[:1], temperature=temperature, top_p=top_p, generator=generator)
                        if rank == 0
                        else [0]
                    )
                    next_sampled = _broadcast_list(sampled, rank=rank, group=group)[0]
                    generated.append(next_sampled)
                    if next_sampled in EOS_TOKEN_IDS:
                        hit_eos = True
                        break
                    cur_tok = next_sampled
                if rank == 0:
                    acc.request_records.append(
                        {
                            "req_id": req_id,
                            "domain": cur_prompt.domain,
                            "source": cur_prompt.source,
                            "record_id": cur_prompt.record_id,
                            "prefill_tokens": len(cur_prompt.token_ids),
                            "decode_tokens": decoded_this_req,
                            "hit_eos": hit_eos,
                            "generated_preview": tokenizer.decode(generated[:80]),
                        }
                    )
                req_id += 1
                remaining -= decoded_this_req
                if remaining > 0:
                    if fallback_pools is None or fallback_cursors is None:
                        break
                    dom = cur_prompt.domain
                    cursor = fallback_cursors[dom]
                    cur_prompt = fallback_pools[dom][cursor % len(fallback_pools[dom])]
                    fallback_cursors[dom] = cursor + 1
    return acc


def _run_interleaved_c4_workload(
    *,
    name: str,
    domain_order: tuple[str, str, str, str],
    slot_prompt_queues: list[list[PromptSample]],
    total_decode_steps: int,
    decoders: dict[str, Any],
    metadata: dict[str, Any],
    pool: Any,
    page_rows: torch.Tensor,
    prefill_cap: int,
    hook_state: CaptureHookState,
    tokenizer: Any,
    rank: int,
    group: Any,
    temperature: float,
    top_p: float,
    generator: torch.Generator,
) -> TraceAccumulator:
    """Run 4 concurrent requests through decode4, refilling any slot that hits EOS."""
    acc = TraceAccumulator(name=name)
    step_counter = [0]
    next_req_id = 0
    pool.clear_for_preparation()

    queue_pos = [0, 0, 0, 0]
    slot_req_ids = [0, 0, 0, 0]
    slot_tokens = [0, 0, 0, 0]
    slot_positions = [0, 0, 0, 0]
    slot_generated: list[list[int]] = [[], [], [], []]
    slot_prompts: list[PromptSample | None] = [None, None, None, None]

    def load_slot(lane: int) -> None:
        nonlocal next_req_id
        q = slot_prompt_queues[lane]
        prompt = q[queue_pos[lane] % len(q)]
        queue_pos[lane] += 1
        rid = next_req_id
        next_req_id += 1
        first_tok, plen = _run_prefill_sequence(
            prompt=prompt,
            slot_id=lane + 1,
            page_ids=page_rows[lane],
            decoder_prefill=decoders["prefill"],
            meta_prefill=metadata["prefill"],
            prefill_cap=prefill_cap,
            hook_state=hook_state,
            acc=acc if rank == 0 else None,
            req_id=rid,
            step_counter=step_counter,
            rank=rank,
            group=group,
            temperature=temperature,
            top_p=top_p,
            generator=generator,
        )
        slot_req_ids[lane] = rid
        slot_tokens[lane] = first_tok
        slot_positions[lane] = plen
        slot_generated[lane] = [first_tok]
        slot_prompts[lane] = prompt

    with torch.no_grad():
        for lane in range(4):
            load_slot(lane)

        for _ in range(total_decode_steps):
            _fill_decode(metadata["decode4"], slot_tokens, slot_positions, [1, 2, 3, 4], page_rows)
            if rank == 0:
                hook_state.enabled = True
                hook_state.capture_hidden = False
                hook_state.n_valid = 4
            _, logits, _, _ = decoders["decode4"](metadata["decode4"])
            if rank == 0:
                ids_np = hook_state.gpu_topk_ids[:4].to(torch.uint16).cpu().numpy()
                wts_np = hook_state.gpu_topk_weights[:4].to(torch.float16).cpu().numpy()
                acc.append(
                    tokens=list(slot_tokens),
                    phase=1,
                    req_ids=list(slot_req_ids),
                    step_idx=step_counter[0],
                    topk_ids=ids_np,
                    topk_weights=wts_np,
                )
                step_counter[0] += 1

            sampled = (
                _sample_tokens(logits[:4], temperature=temperature, top_p=top_p, generator=generator)
                if rank == 0
                else [0, 0, 0, 0]
            )
            sampled = _broadcast_list(sampled, rank=rank, group=group)
            for lane in range(4):
                slot_positions[lane] += 1
                next_sampled = sampled[lane]
                slot_generated[lane].append(next_sampled)
                if next_sampled in EOS_TOKEN_IDS:
                    if rank == 0 and slot_prompts[lane] is not None:
                        p = slot_prompts[lane]
                        acc.request_records.append(
                            {
                                "req_id": slot_req_ids[lane],
                                "lane": lane,
                                "domain": domain_order[lane],
                                "source": p.source,
                                "record_id": p.record_id,
                                "prefill_tokens": len(p.token_ids),
                                "decode_tokens": len(slot_generated[lane]) - 1,
                                "hit_eos": True,
                                "generated_preview": tokenizer.decode(slot_generated[lane][:80]),
                            }
                        )
                    load_slot(lane)
                else:
                    slot_tokens[lane] = next_sampled

        if rank == 0:
            for lane in range(4):
                p = slot_prompts[lane]
                if p is not None:
                    acc.request_records.append(
                        {
                            "req_id": slot_req_ids[lane],
                            "lane": lane,
                            "domain": domain_order[lane],
                            "source": p.source,
                            "record_id": p.record_id,
                            "prefill_tokens": len(p.token_ids),
                            "decode_tokens": len(slot_generated[lane]) - 1,
                            "hit_eos": False,
                            "generated_preview": tokenizer.decode(slot_generated[lane][:80]),
                        }
                    )
    return acc


def _assemble_metadata_from_disk(
    *,
    out_dir: Path,
    args: argparse.Namespace,
    template_path: Path,
    tokenizer: Any,
    device: torch.device,
    world: int,
    prefill_cap: int,
    timing_meta: dict[str, Any],
    log: Any,
) -> None:
    """Validate saved trace arrays on disk, compute routing stats, and write metadata.json."""
    router_w_np = np.load(out_dir / "router_weights.npy")
    router_bias_np = np.load(out_dir / "router_correction_bias.npy")
    norm_w_np = np.load(out_dir / "pre_moe_norm_weights.npy")
    pre_hidden = np.load(out_dir / "pre_router_hidden.npy")
    hid_topk = np.load(out_dir / "pre_router_hidden_topk_ids.npy")
    hid_toks = np.load(out_dir / "pre_router_hidden_token_ids.npy")
    hid_reqs = np.load(out_dir / "pre_router_hidden_req_ids.npy")

    assert router_w_np.shape == (NUM_MOE_LAYERS, NUM_EXPERTS, HIDDEN_SIZE) and router_w_np.dtype == np.float16
    assert router_bias_np.shape == (NUM_MOE_LAYERS, NUM_EXPERTS) and router_bias_np.dtype == np.float32
    assert norm_w_np.shape == (NUM_MOE_LAYERS, HIDDEN_SIZE) and norm_w_np.dtype == np.float32
    assert pre_hidden.shape == (768, NUM_MOE_LAYERS, HIDDEN_SIZE) and pre_hidden.dtype == np.float16
    assert hid_topk.shape == (768, NUM_MOE_LAYERS, TOP_K) and hid_topk.dtype == np.uint16
    assert hid_toks.shape == (768,) and hid_reqs.shape == (768,)
    assert bool(np.isfinite(router_w_np).all() and np.isfinite(router_bias_np).all() and np.isfinite(norm_w_np).all())
    assert bool(np.isfinite(pre_hidden).all())

    layer_matches = []
    for l in range(NUM_MOE_LAYERS):
        h32 = pre_hidden[:, l, :].astype(np.float32)
        w32 = router_w_np[l].astype(np.float32)
        logits_off = h32 @ w32.T
        scores_off = (1.0 / (1.0 + np.exp(-logits_off))) + router_bias_np[l]
        pred_top8 = np.argpartition(-scores_off, TOP_K - 1, axis=1)[:, :TOP_K]
        hits = 0
        for row_i in range(pred_top8.shape[0]):
            hits += len(set(pred_top8[row_i].tolist()) & set(hid_topk[row_i, l].tolist()))
        layer_matches.append(hits / (pred_top8.shape[0] * TOP_K))

    hidden_verification = {
        "source_workload": "domain_switch",
        "shape": list(pre_hidden.shape),
        "dtype": str(pre_hidden.dtype),
        "nbytes": int(pre_hidden.nbytes),
        "semantics": (
            "Post-mHC collapse and post-post_attention_layernorm normalized BF16 hidden state "
            "entering each MoE layer router projection, stored as float16. GLM-5.3 uses 4-stream "
            "mHC with fused pre-MoE RMSNorm, so router scores are sigmoid(pre_router_hidden @ "
            "router_weights.T) + router_correction_bias."
        ),
        "offline_fp16_router_top8_match_mean": float(np.mean(layer_matches)),
        "offline_fp16_router_top8_match_min": float(np.min(layer_matches)),
        "files": {
            "pre_router_hidden": str(out_dir / "pre_router_hidden.npy"),
            "pre_router_hidden_topk_ids": str(out_dir / "pre_router_hidden_topk_ids.npy"),
            "pre_router_hidden_token_ids": str(out_dir / "pre_router_hidden_token_ids.npy"),
            "pre_router_hidden_req_ids": str(out_dir / "pre_router_hidden_req_ids.npy"),
        },
    }

    workload_meta: dict[str, Any] = {}
    all_decode_topk: list[np.ndarray] = []
    for wname in ("coding", "math", "chat", "domain_switch", "interleaved_c4"):
        wdir = out_dir / wname
        token_ids = np.load(wdir / "token_ids.npy")
        phases = np.load(wdir / "phases.npy")
        req_ids = np.load(wdir / "req_ids.npy")
        steps = np.load(wdir / "steps.npy")
        topk_ids = np.load(wdir / "topk_ids.npy")
        topk_weights = np.load(wdir / "topk_weights.npy")

        total = int(token_ids.shape[0])
        assert phases.shape == (total,) and req_ids.shape == (total,) and steps.shape == (total,)
        assert topk_ids.shape == (total, NUM_MOE_LAYERS, TOP_K) and topk_ids.dtype == np.uint16
        assert topk_weights.shape == (total, NUM_MOE_LAYERS, TOP_K) and topk_weights.dtype == np.float16
        assert int(topk_ids.max()) < NUM_EXPERTS
        assert bool(np.isfinite(topk_weights).all())
        sorted_ids = np.sort(topk_ids, axis=-1)
        assert not bool((sorted_ids[:, :, 1:] == sorted_ids[:, :, :-1]).any())

        decode_mask = phases == 1
        prefill_mask = phases == 0
        all_decode_topk.append(topk_ids[decode_mask])

        req_records: list[dict[str, Any]] = []
        for rid in sorted(set(int(x) for x in req_ids.tolist())):
            rmask = req_ids == rid
            pre_toks = token_ids[rmask & prefill_mask].tolist()
            dec_toks = token_ids[rmask & decode_mask].tolist()
            req_records.append(
                {
                    "req_id": rid,
                    "prefill_tokens": len(pre_toks),
                    "decode_tokens": len(dec_toks),
                    "prompt_preview": tokenizer.decode(pre_toks[:48]),
                    "generated_preview": tokenizer.decode(dec_toks[:80]),
                }
            )

        decode_stats = _routing_summary(topk_ids[decode_mask])
        workload_meta[wname] = {
            "dir": str(wdir),
            "total_tokens": total,
            "prefill_tokens": int(prefill_mask.sum()),
            "decode_tokens": int(decode_mask.sum()),
            "num_steps": int(np.unique(steps).size),
            "decode_steps": int(np.unique(steps[decode_mask]).size),
            "num_requests": len(req_records),
            "requests": req_records,
            "decode_routing_stats": decode_stats,
            "arrays": {
                "token_ids": {"path": str(wdir / "token_ids.npy"), "shape": list(token_ids.shape), "dtype": str(token_ids.dtype)},
                "phases": {"path": str(wdir / "phases.npy"), "shape": list(phases.shape), "dtype": str(phases.dtype)},
                "req_ids": {"path": str(wdir / "req_ids.npy"), "shape": list(req_ids.shape), "dtype": str(req_ids.dtype)},
                "steps": {"path": str(wdir / "steps.npy"), "shape": list(steps.shape), "dtype": str(steps.dtype)},
                "topk_ids": {"path": str(wdir / "topk_ids.npy"), "shape": list(topk_ids.shape), "dtype": str(topk_ids.dtype)},
                "topk_weights": {"path": str(wdir / "topk_weights.npy"), "shape": list(topk_weights.shape), "dtype": str(topk_weights.dtype)},
            },
        }
        log(f"verified {wname}: prefill={int(prefill_mask.sum())} decode={int(decode_mask.sum())} reqs={len(req_records)}")
        log(f"  sample generated text ({wname} req 0): {req_records[0]['generated_preview'][:160]!r}")

    combined_decode = np.concatenate(all_decode_topk, axis=0)
    combined_stats = _routing_summary(combined_decode)
    total_prefill = sum(w["prefill_tokens"] for w in workload_meta.values())
    total_decode = sum(w["decode_tokens"] for w in workload_meta.values())
    metadata_doc = {
        "model": {
            "name": "GLM-5.3-Flash-NVFP4",
            "checkpoint_path": str(Path(args.snapshot).resolve()),
            "chat_template_path": str(template_path.resolve()),
            "num_layers": NUM_LAYERS,
            "dense_layers": [0, 1, 2],
            "moe_layers": list(range(FIRST_MOE_LAYER, NUM_LAYERS)),
            "num_moe_layers": NUM_MOE_LAYERS,
            "num_experts": NUM_EXPERTS,
            "top_k": TOP_K,
            "hidden_size": HIDDEN_SIZE,
            "moe_intermediate_size": INTERMEDIATE_SIZE,
            "router_score_func": "sigmoid",
            "router_renormalize": True,
            "routed_scaling_factor": 2.5,
            "expert_format": "nvfp4_a4",
            "expert_weight_bytes_packed": 12 * 1024 * 1024,
            "expert_total_bytes_with_e4m3_scales": 14_155_800,
            "expert_mib_packed": 12.0,
            "expert_mib_with_scales": 13.5,
        },
        "execution": {
            "world_size": world,
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
            "gpu_name": torch.cuda.get_device_name(device),
            "prefill_chunk_capacity": prefill_cap,
            "sampling": {
                "temperature": args.temperature,
                "top_p": args.top_p,
                "seed": args.seed,
                "reasoning_effort": "high",
            },
        },
        "phase_encoding": {"0": "prefill", "1": "decode"},
        "dataset_sources": {
            "coding": str(LIVECODEBENCH_PATH),
            "math": f"{NEMOTRON_PROMPTS_PATH} (category=='math', English ASCII filter)",
            "chat": str(DOLLY_PATH),
            "unavailable_local_cache_notes": (
                "In ~/.cache/huggingface/hub/, datasets--nebius--SWE-agent-trajectories, "
                "datasets--nvidia--Nemotron-CC-Math-v1, and datasets--allenai--WildChat-1M "
                "contain only README.md blobs without local data shards; offline capture "
                "therefore uses locally materialized JSONL corpora above."
            ),
        },
        "parameters": {
            "router_weights": {
                "path": str(out_dir / "router_weights.npy"),
                "shape": list(router_w_np.shape),
                "dtype": str(router_w_np.dtype),
            },
            "router_correction_bias": {
                "path": str(out_dir / "router_correction_bias.npy"),
                "shape": list(router_bias_np.shape),
                "dtype": str(router_bias_np.dtype),
            },
            "pre_moe_norm_weights": {
                "path": str(out_dir / "pre_moe_norm_weights.npy"),
                "shape": list(norm_w_np.shape),
                "dtype": str(norm_w_np.dtype),
            },
        },
        "pre_router_hidden": hidden_verification,
        "totals": {
            "prefill_tokens": total_prefill,
            "decode_tokens": total_decode,
            "all_tokens": total_prefill + total_decode,
        },
        "combined_decode_routing_stats": combined_stats,
        "workloads": workload_meta,
        "timing": timing_meta,
    }
    meta_path = out_dir / "metadata.json"
    meta_path.write_text(json.dumps(metadata_doc, indent=2), encoding="utf-8")
    log(
        f"TIMING-ONLY COMPLETE: prefill_512={timing_meta['prefill_512_tokens_ms_median']:.1f}ms, "
        f"decode_c1={timing_meta['decode_c1_step_ms_median']:.2f}ms/step, "
        f"decode_c4={timing_meta['decode_c4_step_ms_median']:.2f}ms/step, "
        f"moe_layer_mean={timing_meta['decode_c1_layer_us_median']['all_42_moe_layers_mean']:.1f}us"
    )
    log(f"wrote {meta_path}")


def _worker(rank: int, world: int, rendezvous: str, args: argparse.Namespace) -> None:
    from hyperflare_recipes.components.collectives import create_all_gather_runtime, create_all_reduce_runtime
    from hyperflare_recipes.components.parallel import TensorParallelShard
    from hyperflare_recipes.recipes.glm53.pool import ContinuationPool
    from hyperflare_recipes.recipes.glm53.stack import DecoderScratch, PreparedDecoder
    from hyperflare_recipes.recipes.glm53.state import DecoderMetadata
    from hyperflare_recipes.recipes.glm53.weights import ModelWeights
    from ignition.preparation.checkpoint import inspect_indexed_checkpoint
    from ignition.preparation.collectives import CollectivePreparation
    from ignition.preparation.scratch import ScratchArena
    from ignition.preparation.tuning import RecordedPreparationSession

    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    t_start = time.monotonic()

    def log(msg: str) -> None:
        if rank == 0:
            print(f"[glm53-capture {time.monotonic() - t_start:6.1f}s] {msg}", flush=True)

    shard = TensorParallelShard(rank, world)
    manifest = inspect_indexed_checkpoint(Path(args.snapshot))
    weights = ModelWeights.load(
        manifest,
        device,
        shard=shard,
        progress=(lambda m: log(f"weights: {m}")) if rank == 0 else None,
        mtp=False,
        language_model_only=True,
    )
    log(f"loaded TP{world} weights ({weights.allocated_bytes / (1024**3):.2f} GiB/rank)")

    dist.init_process_group(
        "gloo",
        init_method=rendezvous,
        rank=rank,
        world_size=world,
        timeout=timedelta(minutes=20),
    )
    group = dist.group.WORLD
    coordinator = CollectivePreparation(group, timeout=timedelta(minutes=20))
    prefill_cap = args.prefill_cap
    blocks = 32  # 32 * 256 = 8192 context tokens per active slot.
    slots = 6    # slot 0 padding, slots 1..4 active, slot 5 spare.
    pages = blocks * 4

    runtime = create_all_reduce_runtime(group, device, max_tokens=prefill_cap, hidden_size=HIDDEN_SIZE)
    vocab_runtime = create_all_gather_runtime(group, device, max_rows=4, columns=VOCAB_SIZE)

    try:
        pool = ContinuationPool.allocate(weights.tree.config.text_config.layer_types, world, slots, pages, device)
        state = pool.decoder
        arena = ScratchArena(device)
        with RecordedPreparationSession(
            device=device,
            checkpoint=Path(args.snapshot).name,
            workload_schema="glm53-router-trace-capture-v1",
            numerical_policy="default",
            coordinator=coordinator,
            autotune_effort="off",
        ) as session:
            session.register_scratch(arena)
            decoders, metadata, scratch = {}, {}, {}
            specs = [
                ("prefill", "prefill", prefill_cap, 1, 1),
                ("decode1", "decode", 1, 1, 1),
                ("decode4", "decode", 4, 4, 4),
            ]
            for key, mode, toks, seqs, srows in specs:
                metadata[key] = DecoderMetadata.allocate(toks, seqs, blocks, device)
                scratch[key] = DecoderScratch.allocate(toks, blocks, mode, device, shard=shard, sample_rows=srows)
                decoders[key] = PreparedDecoder(
                    weights,
                    scratch[key],
                    state,
                    metadata[key],
                    mode=mode,
                    runtime=runtime,
                    vocabulary_runtime=vocab_runtime,
                    coordinator=coordinator,
                    session=session,
                    name=key,
                    workspace=arena,
                )
                decoders[key].functional(session=session)
            session.tune()
            arena.release_preparation()
            session.freeze()
        log("prepared eager prefill, decode1, and decode4 decoders")

        out_dir = Path(args.output_dir)
        router_w_np = None
        router_bias_np = None
        norm_w_np = None
        if rank == 0:
            out_dir.mkdir(parents=True, exist_ok=True)
            router_w = torch.stack(
                [weights.layers[l].mlp.router.detach().to(torch.float16).cpu() for l in range(FIRST_MOE_LAYER, NUM_LAYERS)],
                dim=0,
            )
            router_bias = torch.stack(
                [weights.layers[l].mlp.correction.detach().to(torch.float32).cpu() for l in range(FIRST_MOE_LAYER, NUM_LAYERS)],
                dim=0,
            )
            norm_w = torch.stack(
                [
                    weights.layers[l].residual["post_attention_layernorm.weight"].detach().to(torch.float32).cpu()
                    for l in range(FIRST_MOE_LAYER, NUM_LAYERS)
                ],
                dim=0,
            )
            router_w_np = router_w.numpy()
            router_bias_np = router_bias.numpy()
            norm_w_np = norm_w.numpy()
            assert router_w_np.shape == (NUM_MOE_LAYERS, NUM_EXPERTS, HIDDEN_SIZE) and router_w_np.dtype == np.float16
            assert router_bias_np.shape == (NUM_MOE_LAYERS, NUM_EXPERTS) and router_bias_np.dtype == np.float32
            assert norm_w_np.shape == (NUM_MOE_LAYERS, HIDDEN_SIZE) and norm_w_np.dtype == np.float32
            assert bool(np.isfinite(router_w_np).all())
            assert bool(np.isfinite(router_bias_np).all())
            assert bool(np.isfinite(norm_w_np).all())
            np.save(out_dir / "router_weights.npy", router_w_np)
            np.save(out_dir / "router_correction_bias.npy", router_bias_np)
            np.save(out_dir / "pre_moe_norm_weights.npy", norm_w_np)
            log("saved router_weights.npy, router_correction_bias.npy, and pre_moe_norm_weights.npy")

        hook_state = CaptureHookState(device=device, max_tokens=prefill_cap)
        if rank == 0:
            for dec in decoders.values():
                _install_moe_hooks(dec, hook_state)

        tokenizer = AutoTokenizer.from_pretrained(args.snapshot, local_files_only=True)
        template_path = Path(args.chat_template)
        if not template_path.is_file():
            template_path = Path(args.snapshot) / "chat_template.jinja"
        tokenizer.chat_template = template_path.read_text(encoding="utf-8")

        pools = load_offline_prompts(tokenizer, max_prompt_tokens=prefill_cap - 64)
        fallback_cursors = {"coding": 18, "math": 18, "chat": 18}
        page_rows = torch.arange(pages, dtype=torch.int32, device=device).view(4, blocks)
        gen = torch.Generator(device=device).manual_seed(args.seed)

        if args.timing_only:
            log("timing-only mode: running warmed-up per-layer timing benchmark and assembling metadata from saved traces")
            timing_meta = _measure_layer_timing(
                decoders=decoders,
                metadata=metadata,
                pool=pool,
                page_rows=page_rows,
                device=device,
                group=group,
                rank=rank,
                hook_state=hook_state,
                prefill_cap=prefill_cap,
            )
            if rank == 0:
                _assemble_metadata_from_disk(
                    out_dir=out_dir,
                    args=args,
                    template_path=template_path,
                    tokenizer=tokenizer,
                    device=device,
                    world=world,
                    prefill_cap=prefill_cap,
                    timing_meta=timing_meta,
                    log=log,
                )
            return

        # Build disjoint workload schedules targeting ~4,096 decode tokens and ~6,500 prefill tokens.
        coding_schedule = [(pools["coding"][i], 256) for i in range(3)]            # 768 decode tokens
        math_schedule = [(pools["math"][i], 256) for i in range(3)]                # 768 decode tokens
        chat_schedule = [(pools["chat"][i], 256) for i in range(3)]                # 768 decode tokens
        domain_switch_schedule = [
            (pools["coding"][3], 128),
            (pools["math"][3], 128),
            (pools["chat"][3], 128),
            (pools["coding"][4], 128),
            (pools["math"][4], 128),
            (pools["chat"][4], 128),
        ]  # 768 contiguous decode tokens across 6 alternating domain segments -> pre_router_hidden slice
        c4_queues = [
            pools["coding"][5:12],
            pools["math"][5:12],
            pools["chat"][5:12],
            pools["coding"][12:18],
        ]  # 256 concurrent steps x 4 = 1,024 decode token-steps

        workload_meta: dict[str, Any] = {}
        all_decode_topk: list[np.ndarray] = []

        for wname, sched, cap_hid in (
            ("coding", coding_schedule, False),
            ("math", math_schedule, False),
            ("chat", chat_schedule, False),
            ("domain_switch", domain_switch_schedule, True),
        ):
            log(f"running workload {wname!r} (capture_hidden={cap_hid})")
            tw0 = time.monotonic()
            acc = _run_single_seq_workload(
                name=wname,
                prompt_schedule=sched,
                decoders=decoders,
                metadata=metadata,
                pool=pool,
                page_rows=page_rows,
                prefill_cap=prefill_cap,
                hook_state=hook_state,
                tokenizer=tokenizer,
                rank=rank,
                group=group,
                temperature=args.temperature,
                top_p=args.top_p,
                generator=gen,
                capture_decode_hidden=cap_hid,
                fallback_pools=pools,
                fallback_cursors=fallback_cursors,
            )
            if rank == 0:
                info = acc.finalize_and_save(out_dir)
                info["wall_s"] = round(time.monotonic() - tw0, 2)
                workload_meta[wname] = info
                all_decode_topk.append(
                    np.concatenate(
                        [t for t, p in zip(acc.topk_ids, acc.phases, strict=True) if int(p[0]) == 1],
                        axis=0,
                    )
                )
                ds = info["decode_routing_stats"]
                log(
                    f"finished {wname}: prefill={info['prefill_tokens']} decode={info['decode_tokens']} "
                    f"in {info['wall_s']:.1f}s | unique/layer={ds['unique_experts_per_layer']['mean']:.1f} "
                    f"top32={ds['top32_coverage']['mean']:.3f} top64={ds['top64_coverage']['mean']:.3f} "
                    f"top128={ds['top128_coverage']['mean']:.3f}"
                )
                if cap_hid:
                    pre_hidden = np.concatenate(acc.hidden_slices, axis=0)
                    hid_topk = np.concatenate(acc.hidden_topk, axis=0)
                    hid_toks = np.concatenate(acc.hidden_token_ids, axis=0)
                    hid_reqs = np.concatenate(acc.hidden_req_ids, axis=0)
                    assert pre_hidden.shape == (768, NUM_MOE_LAYERS, HIDDEN_SIZE) and pre_hidden.dtype == np.float16
                    assert bool(np.isfinite(pre_hidden).all())
                    np.save(out_dir / "pre_router_hidden.npy", pre_hidden)
                    np.save(out_dir / "pre_router_hidden_topk_ids.npy", hid_topk)
                    np.save(out_dir / "pre_router_hidden_token_ids.npy", hid_toks)
                    np.save(out_dir / "pre_router_hidden_req_ids.npy", hid_reqs)
                    # Verify offline fp16 router projection reproduces true top-8 expert IDs.
                    layer_matches = []
                    for l in range(NUM_MOE_LAYERS):
                        h32 = pre_hidden[:, l, :].astype(np.float32)
                        w32 = router_w_np[l].astype(np.float32)
                        logits_off = h32 @ w32.T
                        scores_off = (1.0 / (1.0 + np.exp(-logits_off))) + router_bias_np[l]
                        pred_top8 = np.argpartition(-scores_off, TOP_K - 1, axis=1)[:, :TOP_K]
                        hits = 0
                        for row_i in range(pred_top8.shape[0]):
                            hits += len(set(pred_top8[row_i].tolist()) & set(hid_topk[row_i, l].tolist()))
                        layer_matches.append(hits / (pred_top8.shape[0] * TOP_K))
                    hidden_verification = {
                        "source_workload": "domain_switch",
                        "shape": list(pre_hidden.shape),
                        "dtype": str(pre_hidden.dtype),
                        "nbytes": int(pre_hidden.nbytes),
                        "semantics": (
                            "Post-mHC collapse and post-post_attention_layernorm normalized BF16 hidden state "
                            "entering each MoE layer router projection, stored as float16. GLM-5.3 uses 4-stream "
                            "mHC with fused pre-MoE RMSNorm, so router scores are sigmoid(pre_router_hidden @ "
                            "router_weights.T) + router_correction_bias."
                        ),
                        "offline_fp16_router_top8_match_mean": float(np.mean(layer_matches)),
                        "offline_fp16_router_top8_match_min": float(np.min(layer_matches)),
                        "files": {
                            "pre_router_hidden": str(out_dir / "pre_router_hidden.npy"),
                            "pre_router_hidden_topk_ids": str(out_dir / "pre_router_hidden_topk_ids.npy"),
                            "pre_router_hidden_token_ids": str(out_dir / "pre_router_hidden_token_ids.npy"),
                            "pre_router_hidden_req_ids": str(out_dir / "pre_router_hidden_req_ids.npy"),
                        },
                    }
                    log(
                        f"saved pre_router_hidden.npy {tuple(pre_hidden.shape)} ({pre_hidden.nbytes / (1024**2):.1f} MiB); "
                        f"offline fp16 router match mean={hidden_verification['offline_fp16_router_top8_match_mean']:.5f} "
                        f"min={hidden_verification['offline_fp16_router_top8_match_min']:.5f}"
                    )

        log("running workload 'interleaved_c4' (256 concurrent C=4 decode steps = 1024 decode tokens)")
        tw0 = time.monotonic()
        c4_acc = _run_interleaved_c4_workload(
            name="interleaved_c4",
            domain_order=("coding", "math", "chat", "coding"),
            slot_prompt_queues=c4_queues,
            total_decode_steps=256,
            decoders=decoders,
            metadata=metadata,
            pool=pool,
            page_rows=page_rows,
            prefill_cap=prefill_cap,
            hook_state=hook_state,
            tokenizer=tokenizer,
            rank=rank,
            group=group,
            temperature=args.temperature,
            top_p=args.top_p,
            generator=gen,
        )
        if rank == 0:
            info = c4_acc.finalize_and_save(out_dir)
            info["wall_s"] = round(time.monotonic() - tw0, 2)
            workload_meta["interleaved_c4"] = info
            all_decode_topk.append(
                np.concatenate(
                    [t for t, p in zip(c4_acc.topk_ids, c4_acc.phases, strict=True) if int(p[0]) == 1],
                    axis=0,
                )
            )
            ds = info["decode_routing_stats"]
            log(
                f"finished interleaved_c4: prefill={info['prefill_tokens']} decode={info['decode_tokens']} "
                f"in {info['wall_s']:.1f}s | unique/layer={ds['unique_experts_per_layer']['mean']:.1f} "
                f"top32={ds['top32_coverage']['mean']:.3f} top64={ds['top64_coverage']['mean']:.3f} "
                f"top128={ds['top128_coverage']['mean']:.3f}"
            )

        log("running warmed-up per-layer timing benchmark (capture hooks disabled)")
        timing_meta = _measure_layer_timing(
            decoders=decoders,
            metadata=metadata,
            pool=pool,
            page_rows=page_rows,
            device=device,
            group=group,
            rank=rank,
            hook_state=hook_state,
            prefill_cap=prefill_cap,
        )

        if rank == 0:
            combined_decode = np.concatenate(all_decode_topk, axis=0)
            combined_stats = _routing_summary(combined_decode)
            total_prefill = sum(w["prefill_tokens"] for w in workload_meta.values())
            total_decode = sum(w["decode_tokens"] for w in workload_meta.values())
            metadata_doc = {
                "model": {
                    "name": "GLM-5.3-Flash-NVFP4",
                    "checkpoint_path": str(Path(args.snapshot).resolve()),
                    "chat_template_path": str(template_path.resolve()),
                    "num_layers": NUM_LAYERS,
                    "dense_layers": [0, 1, 2],
                    "moe_layers": list(range(FIRST_MOE_LAYER, NUM_LAYERS)),
                    "num_moe_layers": NUM_MOE_LAYERS,
                    "num_experts": NUM_EXPERTS,
                    "top_k": TOP_K,
                    "hidden_size": HIDDEN_SIZE,
                    "moe_intermediate_size": INTERMEDIATE_SIZE,
                    "router_score_func": "sigmoid",
                    "router_renormalize": True,
                    "routed_scaling_factor": 2.5,
                    "expert_format": "nvfp4_a4",
                    "expert_weight_bytes_packed": 12 * 1024 * 1024,
                    "expert_total_bytes_with_e4m3_scales": 14_155_800,
                    "expert_mib_packed": 12.0,
                    "expert_mib_with_scales": 13.5,
                },
                "execution": {
                    "world_size": world,
                    "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
                    "gpu_name": torch.cuda.get_device_name(device),
                    "prefill_chunk_capacity": prefill_cap,
                    "sampling": {
                        "temperature": args.temperature,
                        "top_p": args.top_p,
                        "seed": args.seed,
                        "reasoning_effort": "high",
                    },
                },
                "phase_encoding": {"0": "prefill", "1": "decode"},
                "dataset_sources": {
                    "coding": str(LIVECODEBENCH_PATH),
                    "math": f"{NEMOTRON_PROMPTS_PATH} (category=='math', English ASCII filter)",
                    "chat": str(DOLLY_PATH),
                    "unavailable_local_cache_notes": (
                        "In ~/.cache/huggingface/hub/, datasets--nebius--SWE-agent-trajectories, "
                        "datasets--nvidia--Nemotron-CC-Math-v1, and datasets--allenai--WildChat-1M "
                        "contain only README.md blobs without local data shards; offline capture "
                        "therefore uses locally materialized JSONL corpora above."
                    ),
                },
                "parameters": {
                    "router_weights": {
                        "path": str(out_dir / "router_weights.npy"),
                        "shape": list(router_w_np.shape),
                        "dtype": str(router_w_np.dtype),
                    },
                    "router_correction_bias": {
                        "path": str(out_dir / "router_correction_bias.npy"),
                        "shape": list(router_bias_np.shape),
                        "dtype": str(router_bias_np.dtype),
                    },
                    "pre_moe_norm_weights": {
                        "path": str(out_dir / "pre_moe_norm_weights.npy"),
                        "shape": list(norm_w_np.shape),
                        "dtype": str(norm_w_np.dtype),
                    },
                },
                "pre_router_hidden": hidden_verification,
                "totals": {
                    "prefill_tokens": total_prefill,
                    "decode_tokens": total_decode,
                    "all_tokens": total_prefill + total_decode,
                },
                "combined_decode_routing_stats": combined_stats,
                "workloads": workload_meta,
                "timing": timing_meta,
            }
            meta_path = out_dir / "metadata.json"
            meta_path.write_text(json.dumps(metadata_doc, indent=2), encoding="utf-8")
            log(
                f"COMPLETE: total prefill={total_prefill}, total decode={total_decode} | "
                f"combined decode unique/layer={combined_stats['unique_experts_per_layer']['mean']:.1f} "
                f"(min={combined_stats['unique_experts_per_layer']['min']}, "
                f"max={combined_stats['unique_experts_per_layer']['max']}) | "
                f"top32={combined_stats['top32_coverage']['mean']:.4f} "
                f"top64={combined_stats['top64_coverage']['mean']:.4f} "
                f"top128={combined_stats['top128_coverage']['mean']:.4f}"
            )
            log(f"wrote {meta_path}")
    finally:
        vocab_runtime.close()
        runtime.close()
        dist.destroy_process_group()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", default=DEFAULT_SNAPSHOT, help="Local GLM-5.3-Flash-NVFP4 checkpoint path.")
    parser.add_argument("--chat-template", default=DEFAULT_TEMPLATE, help="Local GLM-5.3 chat_template.jinja path.")
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR, help="Directory for saved trace arrays and metadata.")
    parser.add_argument("--world-size", type=int, default=4, choices=(1, 2, 4), help="Tensor-parallel rank count.")
    parser.add_argument("--prefill-cap", type=int, default=1024, help="Fixed prefill chunk token capacity.")
    parser.add_argument("--temperature", type=float, default=0.6, help="Sampling temperature (0 for greedy).")
    parser.add_argument("--top-p", type=float, default=0.95, help="Nucleus sampling cumulative probability.")
    parser.add_argument("--seed", type=int, default=2026, help="PRNG seed for rank-0 token sampling.")
    parser.add_argument(
        "--timing-only",
        action="store_true",
        help="Skip workload capture; run per-layer timing benchmark and write metadata.json from existing saved arrays.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    dev_count = torch.cuda.device_count()
    if dev_count != args.world_size:
        raise RuntimeError(
            f"Expected {args.world_size} visible CUDA devices (CUDA_VISIBLE_DEVICES={visible!r}), "
            f"found {dev_count}"
        )
    with tempfile.TemporaryDirectory(prefix="glm53_capture_") as tmpdir:
        rendezvous = (Path(tmpdir) / "rendezvous").as_uri()
        mp.spawn(_worker, args=(args.world_size, rendezvous, args), nprocs=args.world_size, join=True)


if __name__ == "__main__":
    main()
