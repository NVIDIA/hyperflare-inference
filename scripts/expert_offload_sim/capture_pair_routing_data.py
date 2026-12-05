# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Capture large-scale pair-of-layers routing activations for Qwen3.8-Flash-Next.

Runs eager prepared-kernel Qwen3.8-Flash-Next passes across multi-domain local
corpora (causal prefill shards) and held-out autoregressive decode prompts,
recording per-token pre-MoE hidden states, Layer l top-k routes, Layer l routed
expert projections into Layer l+1's router subspace, post-MoE pre-attention
router projections, and target router logits/top-k routes at horizons k=1,2,4.

Typical 5-GPU launch:
  GPUs 0..3: --mode prefill --rank {0..3} --world-size 4 --train-tokens 131072 --ood-prefill-tokens 4096
  GPU 4:     --mode decode  --decode-prompts 32 --decode-tokens-per-prompt 256
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch
from transformers import AutoTokenizer

from scripts.expert_offload_sim.capture_qwen38_traces import (
    CONTEXT_CAPACITY,
    DEFAULT_SNAPSHOT,
    EOS_TOKEN_IDS,
    HIDDEN_SIZE,
    MAX_SLOTS,
    MmapPLEStager,
    NUM_EXPERTS,
    NUM_LAYERS,
    PAD_TOKEN_ID,
    PAGES_PER_SLOT,
    PREFILL_CHUNK,
    TOP_K,
    TOTAL_KV_PAGES,
)

# Representative Qwen3.8 transitions:
#   4 -> 5,6,8   (early GDN -> GDN)
#  20 -> 21,22,24 (mid GDN -> GDN)
#  21 -> 22,23,25 (mid GDN -> GDN; enables 2-step rollout 20 -> 21 -> 22)
#  22 -> 23,24,26 (mid GDN -> QSA sparse attention)
#  40 -> 41,42,44 (late GDN -> GDN)
SOURCE_LAYERS: tuple[int, ...] = (4, 20, 21, 22, 40)
HORIZONS: tuple[int, ...] = (1, 2, 4)
TARGET_LAYERS: tuple[int, ...] = tuple(
    sorted({l + k for l in SOURCE_LAYERS for k in HORIZONS if l + k < NUM_LAYERS})
)
POST_MOE_ATTN_LAYERS: tuple[int, ...] = tuple(sorted({l + 1 for l in SOURCE_LAYERS}))

DOMAIN_TO_ID: dict[str, int] = {
    "coding": 0,
    "math": 1,
    "science": 2,
    "writing": 3,
    "general_assistance": 4,
    "agentic": 5,
    "diverse": 6,
    "domain_switch": 7,
}


@dataclass(frozen=True)
class PromptItem:
    prompt_hash: str
    domain: str
    domain_id: int
    text: str


def _render_messages(tokenizer: Any, messages: list[dict[str, Any]]) -> str:
    try:
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
    except Exception:
        parts = []
        for m in messages:
            role = m.get("role", "user")
            content = m.get("content", "")
            if isinstance(content, list):
                content = "\n".join(str(x.get("text", x)) if isinstance(x, dict) else str(x) for x in content)
            parts.append(f"<|im_start|>{role}\n{content}<|im_end|>")
        return "\n".join(parts)


def _load_stratified_corpus(tokenizer: Any, max_per_source: int = 2400) -> list[PromptItem]:
    """Load diverse multi-domain conversations from local /data JSONL files."""
    items: list[PromptItem] = []
    seen_hashes: set[str] = set()

    def add_item(domain: str, text: str) -> None:
        if not text or len(text) < 120:
            return
        h = hashlib.blake2b(text.encode("utf-8", errors="ignore"), digest_size=12).hexdigest()
        if h in seen_hashes:
            return
        seen_hashes.add(h)
        items.append(PromptItem(h, domain, DOMAIN_TO_ID.get(domain, 6), text))

    # 1. Balanced multi-domain prompts (coding, math, science, writing, general_assistance, agentic).
    kimi_path = Path("/data/cache/corpora/nemotron-quality-balanced-kimi-prompts-v1/prompts.jsonl")
    if kimi_path.exists():
        per_cat: dict[str, int] = {}
        cat_cap = max_per_source // 3
        with kimi_path.open("r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                try:
                    rec = json.loads(line)
                except Exception:
                    continue
                cat = str(rec.get("category") or rec.get("component") or "general_assistance")
                if cat not in DOMAIN_TO_ID:
                    cat = "general_assistance"
                if per_cat.get(cat, 0) >= cat_cap:
                    if len(per_cat) >= 6 and all(v >= cat_cap for v in per_cat.values()):
                        break
                    continue
                msgs = rec.get("messages")
                if isinstance(msgs, list) and msgs:
                    text = _render_messages(tokenizer, msgs)
                    add_item(cat, text)
                    per_cat[cat] = per_cat.get(cat, 0) + 1

    # 2. Full assistant+user trajectories from diverse_calib, agentic_coding_calib_v3, deep_calib.
    for path_str, domain, cap in (
        ("/data/datasets/text/diverse_calib.jsonl", "diverse", max_per_source // 2),
        ("/data/datasets/text/agentic_coding_calib_v3.jsonl", "agentic", max_per_source // 2),
        ("/data/datasets/text/deep_calib.jsonl", "coding", max_per_source // 4),
    ):
        p = Path(path_str)
        if not p.exists():
            continue
        count = 0
        with p.open("r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                if count >= cap:
                    break
                try:
                    rec = json.loads(line)
                except Exception:
                    continue
                msgs = rec.get("messages")
                if isinstance(msgs, list) and msgs:
                    add_item(domain, _render_messages(tokenizer, msgs))
                    count += 1
                elif isinstance(rec.get("text"), str):
                    add_item(domain, rec["text"])
                    count += 1

    # Deterministic hash ordering separates train, OOD prefill, and OOD decode cleanly with zero overlap.
    items.sort(key=lambda x: x.prompt_hash)
    return items


def _split_items(items: list[PromptItem]) -> tuple[list[PromptItem], list[PromptItem], list[PromptItem]]:
    """Deterministic disjoint partition by hash bucket: 88% train, 6% OOD prefill, 6% OOD decode."""
    train, ood_prefill, ood_decode = [], [], []
    for item in items:
        bucket = int(item.prompt_hash[:4], 16) % 100
        if bucket < 88:
            train.append(item)
        elif bucket < 94:
            ood_prefill.append(item)
        else:
            ood_decode.append(item)
    return train, ood_prefill, ood_decode


class PairLayerCollector:
    """GPU-resident capture for selected source and target MoE layers."""

    def __init__(self, max_tokens: int, router_weights: torch.Tensor, device: torch.device) -> None:
        self.max_tokens = max_tokens
        self.device = device
        # router_weights: [48, 512, 2560] BF16 on GPU for instant routed_out @ W_{l+1}^T projections.
        self.W = router_weights
        self.active_tokens = 0

        self.h_pre: dict[int, torch.Tensor] = {
            l: torch.empty((max_tokens, HIDDEN_SIZE), dtype=torch.bfloat16, device=device)
            for l in SOURCE_LAYERS
        }
        self.ids: dict[int, torch.Tensor] = {
            l: torch.empty((max_tokens, TOP_K), dtype=torch.int32, device=device)
            for l in SOURCE_LAYERS
        }
        self.weights: dict[int, torch.Tensor] = {
            l: torch.empty((max_tokens, TOP_K), dtype=torch.float32, device=device)
            for l in SOURCE_LAYERS
        }
        self.routed_proj: dict[int, torch.Tensor] = {
            l: torch.empty((max_tokens, NUM_EXPERTS), dtype=torch.float16, device=device)
            for l in SOURCE_LAYERS
        }
        self.post_moe_logits: dict[int, torch.Tensor] = {
            l: torch.empty((max_tokens, NUM_EXPERTS), dtype=torch.float16, device=device)
            for l in SOURCE_LAYERS
        }
        self.target_logits: dict[int, torch.Tensor] = {
            tl: torch.empty((max_tokens, NUM_EXPERTS), dtype=torch.float16, device=device)
            for tl in TARGET_LAYERS
        }
        self.target_topk: dict[int, torch.Tensor] = {
            tl: torch.empty((max_tokens, TOP_K), dtype=torch.int32, device=device)
            for tl in TARGET_LAYERS
        }

    def begin(self, active_tokens: int) -> None:
        self.active_tokens = active_tokens

    def record_source_pre(self, l: int, source: torch.Tensor) -> None:
        n = self.active_tokens
        if n > 0:
            self.h_pre[l][:n].copy_(source[:n])

    def record_source_route(self, l: int, ids: torch.Tensor, weights: torch.Tensor) -> None:
        n = self.active_tokens
        if n > 0:
            self.ids[l][:n].copy_(ids[:n])
            self.weights[l][:n].copy_(weights[:n])

    def record_source_routed_out(self, l: int, routed: torch.Tensor) -> None:
        n = self.active_tokens
        if n > 0:
            proj = torch.matmul(routed[:n].float(), self.W[l + 1].float().T)
            self.routed_proj[l][:n].copy_(proj.to(torch.float16))

    def record_post_moe_attn_mixed(self, attn_layer: int, mixed: torch.Tensor) -> None:
        # attn_layer == l + 1 receives the exact post-MoE, pre-Attn/GDN hyperconnection collapse.
        l = attn_layer - 1
        n = self.active_tokens
        if n > 0 and l in self.post_moe_logits:
            proj = torch.matmul(mixed[:n].float(), self.W[l + 1].float().T)
            self.post_moe_logits[l][:n].copy_(proj.to(torch.float16))

    def record_target(self, tl: int, logits: torch.Tensor, ids: torch.Tensor) -> None:
        n = self.active_tokens
        if n > 0:
            self.target_logits[tl][:n].copy_(logits[:n].to(torch.float16))
            self.target_topk[tl][:n].copy_(ids[:n])

    def fetch_cpu(self) -> dict[str, Any]:
        n = self.active_tokens
        out: dict[str, Any] = {"source": {}, "target": {}}
        for l in SOURCE_LAYERS:
            out["source"][l] = (
                self.h_pre[l][:n].cpu().view(torch.uint16).numpy(),  # raw BF16 bits stored cleanly
                self.ids[l][:n].cpu().numpy().astype(np.uint16),
                self.weights[l][:n].to(torch.float16).cpu().numpy(),
                self.routed_proj[l][:n].cpu().numpy(),
                self.post_moe_logits[l][:n].cpu().numpy(),
            )
        for tl in TARGET_LAYERS:
            out["target"][tl] = (
                self.target_logits[tl][:n].cpu().numpy(),
                self.target_topk[tl][:n].cpu().numpy().astype(np.uint16),
            )
        return out


class PairShardWriter:
    """Pre-allocated memory-mapped .npy shard writer for one split."""

    def __init__(self, out_dir: Path, max_tokens: int) -> None:
        out_dir.mkdir(parents=True, exist_ok=True)
        self.out_dir = out_dir
        self.max_tokens = max_tokens
        self.cursor = 0

        self.token_ids = np.lib.format.open_memmap(out_dir / "token_ids.npy", mode="w+", dtype=np.int32, shape=(max_tokens,))
        self.domain_ids = np.lib.format.open_memmap(out_dir / "domain_ids.npy", mode="w+", dtype=np.uint8, shape=(max_tokens,))
        self.seq_ids = np.lib.format.open_memmap(out_dir / "seq_ids.npy", mode="w+", dtype=np.int32, shape=(max_tokens,))
        self.pos_in_seq = np.lib.format.open_memmap(out_dir / "pos_in_seq.npy", mode="w+", dtype=np.int32, shape=(max_tokens,))

        self.src_arrays: dict[int, tuple[Any, ...]] = {}
        for l in SOURCE_LAYERS:
            self.src_arrays[l] = (
                np.lib.format.open_memmap(out_dir / f"L{l}_h_pre_bf16_u16.npy", mode="w+", dtype=np.uint16, shape=(max_tokens, HIDDEN_SIZE)),
                np.lib.format.open_memmap(out_dir / f"L{l}_ids.npy", mode="w+", dtype=np.uint16, shape=(max_tokens, TOP_K)),
                np.lib.format.open_memmap(out_dir / f"L{l}_weights.npy", mode="w+", dtype=np.float16, shape=(max_tokens, TOP_K)),
                np.lib.format.open_memmap(out_dir / f"L{l}_routed_proj_next.npy", mode="w+", dtype=np.float16, shape=(max_tokens, NUM_EXPERTS)),
                np.lib.format.open_memmap(out_dir / f"L{l}_post_moe_logits_next.npy", mode="w+", dtype=np.float16, shape=(max_tokens, NUM_EXPERTS)),
            )

        self.tgt_arrays: dict[int, tuple[Any, Any]] = {}
        for tl in TARGET_LAYERS:
            self.tgt_arrays[tl] = (
                np.lib.format.open_memmap(out_dir / f"T{tl}_logits.npy", mode="w+", dtype=np.float16, shape=(max_tokens, NUM_EXPERTS)),
                np.lib.format.open_memmap(out_dir / f"T{tl}_topk.npy", mode="w+", dtype=np.uint16, shape=(max_tokens, TOP_K)),
            )

    def append(
        self,
        batch: dict[str, Any],
        token_ids: np.ndarray,
        domain_ids: np.ndarray,
        seq_ids: np.ndarray,
        pos_in_seq: np.ndarray,
    ) -> int:
        rem = self.max_tokens - self.cursor
        if rem <= 0:
            return 0
        n = min(rem, len(token_ids))
        s, e = self.cursor, self.cursor + n
        self.token_ids[s:e] = token_ids[:n]
        self.domain_ids[s:e] = domain_ids[:n]
        self.seq_ids[s:e] = seq_ids[:n]
        self.pos_in_seq[s:e] = pos_in_seq[:n]
        for l in SOURCE_LAYERS:
            vals = batch["source"][l]
            arrs = self.src_arrays[l]
            for arr, val in zip(arrs, vals, strict=True):
                arr[s:e] = val[:n]
        for tl in TARGET_LAYERS:
            lg, tk = batch["target"][tl]
            self.tgt_arrays[tl][0][s:e] = lg[:n]
            self.tgt_arrays[tl][1][s:e] = tk[:n]
        self.cursor = e
        return n

    def flush(self) -> None:
        self.token_ids.flush()
        self.domain_ids.flush()
        self.seq_ids.flush()
        self.pos_in_seq.flush()
        for arrs in self.src_arrays.values():
            for a in arrs:
                a.flush()
        for a0, a1 in self.tgt_arrays.values():
            a0.flush()
            a1.flush()


class PairCaptureRunner:
    """Lightweight Qwen3.8-Flash-Next runner with pair-layer MoE + post-MoE hooks."""

    def __init__(self, snapshot: Path, device: torch.device, *, need_decode: bool) -> None:
        from b12x.preparation import autotune_effort as b12x_autotune_effort
        from ignition.components.completion import CompletionOutputs, VECTOR_TOKENS_FIELD
        from ignition.components.readiness import ReadinessTimings
        from ignition.preparation.scratch import ScratchArena
        from hyperflare_recipes.recipes.qwen38.attention import QSAState, RotaryTables
        from hyperflare_recipes.recipes.qwen38.checkpoint import inspect_qwen38_checkpoint
        from hyperflare_recipes.recipes.qwen38.checkpoint_schema import REVISION
        from hyperflare_recipes.recipes.qwen38.decoder import DecoderScratch, ModelWeights, PreparedDecoder
        from hyperflare_recipes.recipes.qwen38.decoder_state import DecoderInputs, PreparedDecoderState
        from hyperflare_recipes.recipes.qwen38.ple import PLETable
        from hyperflare_recipes.recipes.qwen38.sampling import DeviceRequestState, RequestAdmission
        from hyperflare_recipes.recipes.qwen38.state import HybridStatePool
        from hyperflare_recipes.recipes.qwen38.tuning import preparation_session

        self.device = device
        self._RequestAdmission = RequestAdmission
        self.manifest = inspect_qwen38_checkpoint(snapshot)
        t0 = time.monotonic()
        self.weights = ModelWeights.load(self.manifest, device)
        print(f"[load] weights ready in {time.monotonic() - t0:.1f}s ({self.weights.allocated_bytes / (1<<30):.2f} GiB)", flush=True)

        self.router_w = torch.stack([self.weights.layers[l].moe.router for l in range(NUM_LAYERS)], dim=0).contiguous()
        self.table = PLETable.load(self.manifest, device, tokens=PREFILL_CHUNK)
        self.ple_stager = MmapPLEStager(self.table, max_tokens=PREFILL_CHUNK, device=device)

        self.pool = HybridStatePool.allocate(MAX_SLOTS + 2, device, speculative_tokens=0, world_size=1)
        self.requests = DeviceRequestState.allocate(device, capacity=MAX_SLOTS)
        self.inputs = DecoderInputs.allocate(device, context=CONTEXT_CAPACITY, tokens=PREFILL_CHUNK, capacity=MAX_SLOTS)
        for slot in range(MAX_SLOTS):
            self.inputs.request_state_rows[slot].fill_(slot + 1)
            pages = torch.arange(slot * PAGES_PER_SLOT, (slot + 1) * PAGES_PER_SLOT, dtype=torch.int32, device=device)
            self.inputs.page_tables[slot].copy_(pages)

        self.frame = torch.zeros(1, dtype=torch.int32, device=device)
        self.sequence = torch.zeros(1, dtype=torch.int64, device=device)
        self.table.sequence = self.sequence
        self.table.timings = ReadinessTimings.allocate(self.frame, 1)
        self.completion = CompletionOutputs.allocate((2, MAX_SLOTS, VECTOR_TOKENS_FIELD + 1), device=device)
        self.rotary = RotaryTables.allocate(self.weights.tree.config.text_config, CONTEXT_CAPACITY, device)
        self.cache = {
            idx: QSAState.allocate(pages=TOTAL_KV_PAGES, slots=MAX_SLOTS + 1, device=device, draft_tokens=0, kv_heads=2)
            for idx in range(3, NUM_LAYERS, 4)
        }

        scratch = DecoderScratch.allocate(PREFILL_CHUNK, device, sample_rows=MAX_SLOTS, world_size=1)
        workspaces = ScratchArena(device, overlap=False)

        modes = [("prefill1024", "prefill", PREFILL_CHUNK, 1)]
        if need_decode:
            modes.append(("decode4", "decode", MAX_SLOTS, MAX_SLOTS))

        t1 = time.monotonic()
        with b12x_autotune_effort("off"):
            self.session = preparation_session(
                compile_workers=16,
                autotune_effort="off",
                device=device,
                checkpoint=REVISION,
                namespace={
                    "config": self.manifest.metadata_sha256["config.json"],
                    "headers": self.manifest.headers_sha256,
                    "world_size": 1,
                    "pair_capture": True,
                },
            )
            self.session.__enter__()
            self.decoders: dict[str, Any] = {}
            for name, mode, tokens, rows in modes:
                dec_state = PreparedDecoderState(
                    self.inputs, self.requests, self.pool,
                    tokens=tokens, rows=rows, mode=mode, maintain_draft_state=False,
                )
                dec = PreparedDecoder(
                    self.weights, scratch.rows(tokens, rows), dec_state,
                    self.cache, self.rotary, self.table, workspaces,
                    self.completion, self.frame, self.sequence,
                    session=self.session, name=name, max_cache_pages=TOTAL_KV_PAGES,
                    verification=True, sample=True,
                )
                dec.functional(session=self.session)
                dec.release_outputs()
                if dec.state._runtime_hidden is not None:
                    dec.state._runtime_hidden[5][0] = "hidden"
                self.decoders[name] = dec
            self.session.register_scratch(workspaces)
            self.session.tune(show_progress=False)
            workspaces.release_preparation()
        del scratch, workspaces
        torch.cuda.empty_cache()
        print(f"[prep] ready in {time.monotonic() - t1:.1f}s", flush=True)

        self.collector = PairLayerCollector(PREFILL_CHUNK, self.router_w, device)
        for dec in self.decoders.values():
            self._install_hooks(dec)

        self._gen = 1
        self._seq = 1

    def _install_hooks(self, decoder: Any) -> None:
        orig_publish = decoder.ple.embedding_lookup.publish

        def hooked_publish(metadata=None):
            orig_publish(metadata)
            self.ple_stager.stage(decoder.ple.embedding_lookup, metadata)

        decoder.ple.embedding_lookup.publish = hooked_publish

        for layer_idx, (attn_hc, _, _, moe) in enumerate(decoder.layers):
            if layer_idx in POST_MOE_ATTN_LAYERS:
                orig_mix = attn_hc.mix_runtime

                def make_attn_mix(idx: int, fn: Any):
                    def hooked_mix(*args, **kwargs):
                        mixed, inj = fn(*args, **kwargs)
                        self.collector.record_post_moe_attn_mixed(idx, mixed)
                        return mixed, inj
                    return hooked_mix

                attn_hc.mix_runtime = make_attn_mix(layer_idx, orig_mix)

            is_src = layer_idx in SOURCE_LAYERS
            is_tgt = layer_idx in TARGET_LAYERS
            if not (is_src or is_tgt):
                continue

            orig_proj = moe.router_projection
            orig_route = moe.routing
            orig_experts = moe.experts
            stashed_logits: list[torch.Tensor | None] = [None]

            def make_moe_hooks(idx: int, pfn: Any, rfn: Any, efn: Any, lbox: list[torch.Tensor | None], src_flag: bool, tgt_flag: bool):
                def hooked_proj(source, *args, **kwargs):
                    if src_flag:
                        self.collector.record_source_pre(idx, source)
                    lg = pfn(source, *args, **kwargs)
                    if tgt_flag:
                        lbox[0] = lg
                    return lg

                def hooked_route(logits, *args, **kwargs):
                    routes = rfn(logits, *args, **kwargs)
                    if src_flag:
                        self.collector.record_source_route(idx, routes.ids, routes.weights)
                    if tgt_flag and lbox[0] is not None:
                        self.collector.record_target(idx, lbox[0], routes.ids)
                        lbox[0] = None
                    return routes

                def hooked_experts(source, ids, weights, *args, **kwargs):
                    out = efn(source, ids, weights, *args, **kwargs)
                    if src_flag:
                        self.collector.record_source_routed_out(idx, out)
                    return out

                return hooked_proj, hooked_route, hooked_experts

            hp, hr, he = make_moe_hooks(layer_idx, orig_proj, orig_route, orig_experts, stashed_logits, is_src, is_tgt)
            moe.router_projection = hp
            moe.routing = hr
            if is_src:
                moe.experts = he

    def _next_step(self) -> None:
        self._seq += 1
        self.frame.fill_(self._seq % 2)
        self.sequence.fill_(self._seq)

    def admit(self, slot: int, prompt_ids: list[int], *, seed: int = 1234) -> int:
        model_slot = slot + 1
        self.pool.backing[model_slot].zero_()
        p0 = slot * PAGES_PER_SLOT
        p1 = (slot + 1) * PAGES_PER_SLOT
        for qsa_state in self.cache.values():
            qsa_state.main_k_cache[p0:p1].zero_()
            qsa_state.main_v_cache[p0:p1].zero_()
            qsa_state.compressed_k_cache[p0:p1].zero_()
            qsa_state.raw_k_ring[model_slot].zero_()
            qsa_state.raw_logical_positions[model_slot].fill_(-1)
            qsa_state.raw_rope_positions[model_slot].fill_(-1)
            qsa_state.raw_interval_start_positions[model_slot].fill_(-1)

        self._gen += 1
        gen = self._gen
        admission = self._RequestAdmission(
            generation=gen,
            seed=seed,
            max_new_tokens=1024,
            temperature=0.7,
            top_p=0.95,
            top_k=20,
            eos_token_ids=EOS_TOKEN_IDS,
        )
        self.requests.admit(slot, admission, prompt_ids, consumed_tokens=0, ple_history=(PAD_TOKEN_ID, PAD_TOKEN_ID))
        return gen

    @torch.no_grad()
    def run_prefill_sequence(
        self,
        slot: int,
        tokens: list[int],
        domain_id: int,
        seq_id: int,
        writer: PairShardWriter | None,
        *,
        sample_last: bool = False,
    ) -> tuple[int, int | None, int]:
        """Run chunked causal prefill for one sequence (up to CONTEXT_CAPACITY - 512 tokens)."""
        tokens = tokens[: CONTEXT_CAPACITY - 512]
        gen = self.admit(slot, tokens)
        dec = self.decoders["prefill1024"]
        n_written = 0
        sampled = None
        offset = 0
        while offset < len(tokens):
            if writer is not None and writer.cursor >= writer.max_tokens and not sample_last:
                break
            chunk = tokens[offset : offset + PREFILL_CHUNK]
            clen = len(chunk)
            is_last = (offset + clen) == len(tokens)
            before = int(self.requests.consumed_tokens[slot].item())

            self._next_step()
            self.inputs.row_slot_ids.fill_(-1)
            self.inputs.row_slot_ids[0] = slot
            self.inputs.row_generations.zero_()
            self.inputs.row_generations[0] = gen
            self.inputs.live_rows.fill_(1)
            self.inputs.query_lengths.zero_()
            self.inputs.query_lengths[0] = clen
            self.inputs.sample_enabled.zero_()
            self.inputs.sample_enabled[0] = 1 if (is_last and sample_last) else 0
            self.inputs.token_ids.fill_(PAD_TOKEN_ID)
            self.inputs.token_ids[:clen].copy_(torch.tensor(chunk, dtype=torch.int64, device=self.device))
            pos = torch.arange(before, before + clen, dtype=torch.int64, device=self.device)
            self.inputs.prefill_positions.zero_()
            self.inputs.prefill_positions[:clen].copy_(pos[:, None].expand(-1, 3))

            self.collector.begin(clen if writer is not None else 0)
            runtime = dec.state.begin_runtime()
            _, logits, _, _ = dec(runtime)
            if writer is not None:
                batch = self.collector.fetch_cpu()
                n_written += writer.append(
                    batch,
                    np.asarray(chunk, dtype=np.int32),
                    np.full((clen,), domain_id, dtype=np.uint8),
                    np.full((clen,), seq_id, dtype=np.int32),
                    np.arange(before, before + clen, dtype=np.int32),
                )
            if is_last and sample_last:
                # Top-p=0.95, T=0.7 sampling
                probs = torch.softmax(logits[0].float() / 0.7, dim=-1)
                sampled = int(torch.multinomial(probs, 1).item())
                self.requests.pending_token[slot] = sampled
            offset += clen
        return n_written, sampled, gen

    @torch.no_grad()
    def run_batched_decode4(
        self,
        prompts: list[tuple[list[int], int, int]],
        tokens_per_prompt: int,
        writer: PairShardWriter,
    ) -> int:
        """Prefill 4 prompts into slots 0..3, then run batched decode4 for tokens_per_prompt steps."""
        assert len(prompts) == MAX_SLOTS
        gens = []
        cur_toks = []
        dom_ids = []
        seq_ids = []
        for slot, (toks, dom_id, seq_id) in enumerate(prompts):
            _, first_tok, gen = self.run_prefill_sequence(slot, toks, dom_id, seq_id, writer=None, sample_last=True)
            gens.append(gen)
            cur_toks.append(first_tok if first_tok is not None else PAD_TOKEN_ID)
            dom_ids.append(dom_id)
            seq_ids.append(seq_id)

        dec4 = self.decoders["decode4"]
        written = 0
        for step in range(tokens_per_prompt):
            if writer.cursor >= writer.max_tokens:
                break
            self._next_step()
            self.inputs.row_slot_ids.fill_(-1)
            self.inputs.row_generations.zero_()
            self.inputs.sample_enabled.zero_()

            positions = []
            for slot in range(MAX_SLOTS):
                pos = int(self.requests.consumed_tokens[slot].item())
                positions.append(pos)
                self.inputs.row_slot_ids[slot] = slot
                self.inputs.row_generations[slot] = gens[slot]
                self.inputs.sample_enabled[slot] = 1
                self.requests.pending_token[slot] = cur_toks[slot]
                self.requests.status[slot] = 1
            self.inputs.live_rows.fill_(MAX_SLOTS)

            self.collector.begin(MAX_SLOTS)
            runtime = dec4.state.begin_runtime()
            _, logits, _, _ = dec4(runtime)
            batch = self.collector.fetch_cpu()

            written += writer.append(
                batch,
                np.asarray(cur_toks, dtype=np.int32),
                np.asarray(dom_ids, dtype=np.uint8),
                np.asarray(seq_ids, dtype=np.int32),
                np.asarray(positions, dtype=np.int32),
            )
            # Sample next tokens for all 4 slots (restart if EOS so decode stays live)
            probs = torch.softmax(logits[:MAX_SLOTS].float() / 0.7, dim=-1)
            next_toks = torch.multinomial(probs, 1).squeeze(-1).tolist()
            for slot in range(MAX_SLOTS):
                t_next = int(next_toks[slot])
                if t_next in EOS_TOKEN_IDS:
                    t_next = 198  # newline continuation to avoid degenerate pad loops
                cur_toks[slot] = t_next
                self.requests.pending_token[slot] = t_next
        return written

    def close(self) -> None:
        self.ple_stager.close()
        self.session.__exit__(None, None, None)


def _verify_shard(out_dir: Path, router_w_cpu: np.ndarray) -> dict[str, Any]:
    """Check finite values and top-10 router consistency on a 512-token sample."""
    stats: dict[str, Any] = {}
    for l in SOURCE_LAYERS:
        h_u16 = np.load(out_dir / f"L{l}_h_pre_bf16_u16.npy", mmap_mode="r")[:512]
        h_f32 = torch.from_numpy(np.array(h_u16)).view(torch.bfloat16).float().numpy()
        ids = np.load(out_dir / f"L{l}_ids.npy", mmap_mode="r")[:512]
        w_l = router_w_cpu[l].astype(np.float32)
        lg = h_f32 @ w_l.T
        recomp = np.argsort(-lg, axis=-1)[:, :TOP_K]
        overlaps = [len(set(recomp[i].tolist()) & set(ids[i].tolist())) / TOP_K for i in range(len(ids))]
        rp = np.load(out_dir / f"L{l}_routed_proj_next.npy", mmap_mode="r")[:512]
        pm = np.load(out_dir / f"L{l}_post_moe_logits_next.npy", mmap_mode="r")[:512]
        assert np.isfinite(h_f32).all(), f"non-finite h_pre at L{l}"
        assert np.isfinite(rp).all(), f"non-finite routed_proj at L{l}"
        assert np.isfinite(pm).all(), f"non-finite post_moe_logits at L{l}"
        stats[f"L{l}_top10_overlap"] = float(np.mean(overlaps))
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Capture multi-domain pair-of-layers routing data for Qwen3.8.")
    parser.add_argument("--snapshot", type=Path, default=DEFAULT_SNAPSHOT)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--mode", choices=("prefill", "decode"), required=True)
    parser.add_argument("--rank", type=int, default=0)
    parser.add_argument("--world-size", type=int, default=1)
    parser.add_argument("--train-tokens", type=int, default=131072)
    parser.add_argument("--ood-prefill-tokens", type=int, default=4096)
    parser.add_argument("--decode-prompts", type=int, default=32)
    parser.add_argument("--decode-tokens-per-prompt", type=int, default=256)
    args = parser.parse_args()

    device = torch.device("cuda:0")
    tokenizer = AutoTokenizer.from_pretrained(args.snapshot, trust_remote_code=True)
    items = _load_stratified_corpus(tokenizer)
    train_items, ood_prefill_items, ood_decode_items = _split_items(items)
    print(
        f"[corpus] rank={args.rank}/{args.world_size} loaded {len(items)} unique prompts "
        f"(train={len(train_items)}, ood_prefill={len(ood_prefill_items)}, ood_decode={len(ood_decode_items)})",
        flush=True,
    )

    runner = PairCaptureRunner(args.snapshot, device, need_decode=(args.mode == "decode"))
    router_w_cpu = runner.router_w.float().cpu().numpy()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.rank == 0 and args.mode == "prefill":
        np.save(args.output_dir / "router_weights_fp32.npy", router_w_cpu)

    t_start = time.monotonic()
    meta: dict[str, Any] = {
        "mode": args.mode,
        "rank": args.rank,
        "world_size": args.world_size,
        "source_layers": list(SOURCE_LAYERS),
        "horizons": list(HORIZONS),
        "target_layers": list(TARGET_LAYERS),
    }

    if args.mode == "prefill":
        # Train shard for this rank
        my_train = train_items[args.rank :: args.world_size]
        train_dir = args.output_dir / f"train_rank{args.rank}"
        tw = PairShardWriter(train_dir, args.train_tokens)
        used_hashes_tr: list[str] = []
        for idx, item in enumerate(my_train):
            if tw.cursor >= args.train_tokens:
                break
            toks = tokenizer.encode(item.text, add_special_tokens=False)
            if len(toks) < 64:
                continue
            runner.run_prefill_sequence(0, toks, item.domain_id, args.rank * 100_000 + idx, tw)
            used_hashes_tr.append(item.prompt_hash)
            if tw.cursor % 32768 < len(toks):
                dt = time.monotonic() - t_start
                print(f"[rank {args.rank}] train {tw.cursor}/{args.train_tokens} ({tw.cursor / max(dt, 1e-3):.0f} tok/s)", flush=True)
        tw.flush()
        tr_stats = _verify_shard(train_dir, router_w_cpu)

        # OOD prefill shard for this rank
        my_ood = ood_prefill_items[args.rank :: args.world_size]
        ood_dir = args.output_dir / f"ood_prefill_rank{args.rank}"
        ow = PairShardWriter(ood_dir, args.ood_prefill_tokens)
        used_hashes_ood: list[str] = []
        for idx, item in enumerate(my_ood):
            if ow.cursor >= args.ood_prefill_tokens:
                break
            toks = tokenizer.encode(item.text, add_special_tokens=False)
            if len(toks) < 64:
                continue
            runner.run_prefill_sequence(0, toks, item.domain_id, 500_000 + args.rank * 100_000 + idx, ow)
            used_hashes_ood.append(item.prompt_hash)
        ow.flush()
        ood_stats = _verify_shard(ood_dir, router_w_cpu)

        meta.update(
            train_tokens_written=tw.cursor,
            ood_prefill_tokens_written=ow.cursor,
            train_prompt_hashes=used_hashes_tr,
            ood_prefill_prompt_hashes=used_hashes_ood,
            train_verify=tr_stats,
            ood_verify=ood_stats,
            elapsed_s=time.monotonic() - t_start,
        )
        (args.output_dir / f"meta_prefill_rank{args.rank}.json").write_text(json.dumps(meta, indent=2))
        print(f"[rank {args.rank}] DONE train={tw.cursor} ood={ow.cursor} verify={tr_stats} ({meta['elapsed_s']:.1f}s)", flush=True)
    else:
        # Held-out real autoregressive decode split (batched decode4 across 4 slots at a time)
        total_dec = args.decode_prompts * args.decode_tokens_per_prompt
        dec_dir = args.output_dir / "ood_decode"
        dw = PairShardWriter(dec_dir, total_dec)
        used_hashes_dec: list[str] = []

        # Pick diverse decode prompts (truncating to <= 1024 prompt tokens so decode stays fast & diverse)
        selected: list[tuple[list[int], int, int, str]] = []
        for idx, item in enumerate(ood_decode_items):
            if len(selected) >= args.decode_prompts:
                break
            toks = tokenizer.encode(item.text, add_special_tokens=False)
            if len(toks) < 64:
                continue
            # Take user prefix (~256-768 tokens) so the model actively generates new continuation tokens
            prefix = toks[: min(len(toks), 512)]
            selected.append((prefix, item.domain_id, 900_000 + idx, item.prompt_hash))

        for g in range(0, len(selected) - (len(selected) % MAX_SLOTS), MAX_SLOTS):
            grp = selected[g : g + MAX_SLOTS]
            runner.run_batched_decode4(
                [(p[0], p[1], p[2]) for p in grp],
                args.decode_tokens_per_prompt,
                dw,
            )
            used_hashes_dec.extend(p[3] for p in grp)
            dt = time.monotonic() - t_start
            print(f"[decode] {dw.cursor}/{total_dec} ({dw.cursor / max(dt, 1e-3):.1f} tok/s)", flush=True)
        dw.flush()
        dec_stats = _verify_shard(dec_dir, router_w_cpu)
        meta.update(
            decode_tokens_written=dw.cursor,
            decode_prompt_hashes=used_hashes_dec,
            decode_verify=dec_stats,
            elapsed_s=time.monotonic() - t_start,
        )
        (args.output_dir / "meta_decode.json").write_text(json.dumps(meta, indent=2))
        print(f"[decode] DONE decode={dw.cursor} verify={dec_stats} ({meta['elapsed_s']:.1f}s)", flush=True)

    runner.close()


if __name__ == "__main__":
    main()
