# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Capture multi-domain routing, hidden-state, and embedding traces for DeepSeek-V4.1-Flash.

Runs tensor-parallel eager PreparedDecoder forwards on the local DeepSeek-V4.1-Flash-1017
checkpoint (typically TP4 across 4x RTX PRO 6000 GPUs for 100% resident capture, or TP2
with --offload for parity and per-layer timing checks), servicing the file-backed Engram
n-gram tables directly via mmap without extra RAM copies.

Captures on rank 0 (replicated across all TP ranks):
  - routers.pt: gate_weight [40, 384, 5120] BF16, gate_bias [40, 384] FP32, gate_bias_vl [40, 384] FP32
  - train_prefill: multi-domain causal prefill (chunk=512) -> hidden, embed, ids, weights, domains
  - val_decode:    real autoregressive decode (T=1.0, top_p=1.0) on held-out prompts
  - ood_decode:    real autoregressive decode on strictly disjoint OOD prompts
  - route_sanity.json: exactness check comparing sqrtsoftplus(h @ W^T) + bias vs live PreparedRouter
  - parity_logits.pt: target logits on fixed verification prompts for cross-TP / offload parity checks
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import timedelta
import hashlib
import importlib.util
import json
import mmap
import os
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from transformers import PreTrainedTokenizerFast

DEFAULT_SNAPSHOT = Path(
    "/data/cache/huggingface/hub/"
    "models--DeepSeek-AI--DeepSeek-V4.1-Flash-1017/snapshots/"
    "1bae0e1088993b9b82de08f59de5be5a34e42170"
)
DEFAULT_OUTPUT_DIR = Path("/data/flare-offload-research/traces/deepseek41")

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

NUM_LAYERS = 40
NUM_EXPERTS = 384
TOP_K = 6
HIDDEN_SIZE = 5120
PAGE_TOKENS = 128
EOS_TOKEN_ID = 1
PAD_TOKEN_ID = 2

DOMAIN_TO_ID: dict[str, int] = {
    "coding": 0,
    "math": 1,
    "science": 2,
    "writing": 3,
    "general_assistance": 4,
    "agentic": 5,
    "chat": 6,
    "ood": 7,
}


@dataclass(frozen=True)
class PromptItem:
    domain: str
    domain_id: int
    record_id: str
    token_ids: list[int]


def _load_ds41_encoder(snapshot: Path):
    spec = importlib.util.spec_from_file_location("ds41_encoding", str(snapshot / "encoding" / "encoding.py"))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _encode_chat(tokenizer: PreTrainedTokenizerFast, encoder_mod: Any, user_text: str, *, thinking: bool = True) -> list[int]:
    rendered = encoder_mod.encode_messages(
        [{"role": "user", "content": user_text}],
        thinking_mode="thinking" if thinking else "chat",
        add_default_bos_token=True,
    )
    return list(tokenizer.encode(rendered, add_special_tokens=False))


def _encode_conversation(
    tokenizer: PreTrainedTokenizerFast, encoder_mod: Any, messages: list[dict[str, Any]],
) -> list[int]:
    clean: list[dict[str, Any]] = []
    for m in messages:
        role = str(m.get("role", "user"))
        content = m.get("content", "")
        if isinstance(content, list):
            content = "\n".join(str(x.get("text", x)) if isinstance(x, dict) else str(x) for x in content)
        content = str(content).strip()
        if not content:
            continue
        if role not in ("system", "user", "assistant"):
            role = "user"
        clean.append({"role": role, "content": content})
    if not clean:
        return []
    try:
        rendered = encoder_mod.encode_messages(clean, thinking_mode="chat", add_default_bos_token=True)
        return list(tokenizer.encode(rendered, add_special_tokens=False))
    except Exception:
        text = "\n\n".join(f"{m['role']}: {m['content']}" for m in clean)
        return _encode_chat(tokenizer, encoder_mod, text, thinking=False)


def _build_datasets(
    snapshot: Path,
    train_tokens_target: int,
    val_prompts_n: int,
    ood_prompts_n: int,
) -> tuple[list[PromptItem], list[PromptItem], list[PromptItem], PreTrainedTokenizerFast]:
    tokenizer = PreTrainedTokenizerFast(tokenizer_file=str(snapshot / "tokenizer.json"))
    encoder_mod = _load_ds41_encoder(snapshot)

    seen_hashes: set[str] = set()
    by_domain: dict[str, list[PromptItem]] = {k: [] for k in DOMAIN_TO_ID}
    val_candidates: dict[str, list[PromptItem]] = {k: [] for k in DOMAIN_TO_ID}

    def _add(domain: str, rec_id: str, text_key: str, toks: list[int], min_len: int = 80, max_len: int = 1536, *, user_only_toks: list[int] | None = None) -> bool:
        if not (min_len <= len(toks) <= max_len):
            return False
        h = hashlib.blake2b(text_key.encode("utf-8", errors="ignore"), digest_size=12).hexdigest()
        if h in seen_hashes:
            return False
        seen_hashes.add(h)
        by_domain[domain].append(PromptItem(domain, DOMAIN_TO_ID[domain], rec_id, toks))
        if user_only_toks is not None and 64 <= len(user_only_toks) <= 1024:
            val_candidates[domain].append(PromptItem(domain, DOMAIN_TO_ID[domain], rec_id, user_only_toks))
        return True

    # 1. Nemotron balanced multi-domain prompts
    if NEMOTRON_PROMPTS_PATH.exists():
        cat_caps = {c: 900 for c in ("coding", "math", "science", "writing", "general_assistance", "agentic")}
        with NEMOTRON_PROMPTS_PATH.open("r", encoding="utf-8", errors="ignore") as f:
            for idx, line in enumerate(f):
                if all(len(by_domain[c]) >= cat_caps[c] for c in cat_caps):
                    break
                try:
                    rec = json.loads(line)
                except Exception:
                    continue
                cat = str(rec.get("category") or rec.get("component") or "general_assistance")
                if cat not in cat_caps or len(by_domain[cat]) >= cat_caps[cat]:
                    continue
                msgs = rec.get("messages")
                if isinstance(msgs, list) and msgs:
                    first_user = next((m.get("content", "") for m in msgs if m.get("role") == "user"), "")
                    if isinstance(first_user, str) and len(first_user) >= 60:
                        toks = _encode_conversation(tokenizer, encoder_mod, msgs)
                        u_toks = _encode_chat(tokenizer, encoder_mod, first_user.strip(), thinking=(idx % 2 == 0))
                        _add(cat, f"nemotron:{idx}", first_user[:300], toks, min_len=96, max_len=1536, user_only_toks=u_toks)
                elif isinstance(rec.get("prompt"), str):
                    p = rec["prompt"].strip()
                    toks = _encode_chat(tokenizer, encoder_mod, p, thinking=(idx % 2 == 0))
                    _add(cat, f"nemotron:{idx}", p[:300], toks, min_len=96, max_len=1024, user_only_toks=toks)

    # 2. LiveCodeBench (coding + held-out OOD coding)
    lcb_items: list[PromptItem] = []
    if LIVECODEBENCH_PATH.exists():
        with LIVECODEBENCH_PATH.open("r", encoding="utf-8", errors="ignore") as f:
            for idx, line in enumerate(f):
                if len(lcb_items) >= 40:
                    break
                row = json.loads(line)
                title = str(row.get("question_title", "")).strip()
                body = str(row.get("question_content", "")).strip()
                text = (
                    "Solve the following programming problem in Python. "
                    "Briefly analyze time/space complexity and write a complete solution.\n\n"
                    f"{title}\n\n{body}"
                )
                if not (300 <= len(text) <= 2800):
                    continue
                toks = _encode_chat(tokenizer, encoder_mod, text, thinking=True)
                if 140 <= len(toks) <= 896:
                    h = hashlib.blake2b(text[:300].encode("utf-8", errors="ignore"), digest_size=12).hexdigest()
                    if h not in seen_hashes:
                        seen_hashes.add(h)
                        lcb_items.append(PromptItem("coding", DOMAIN_TO_ID["coding"], f"lcb:{idx}", toks))

    # 3. Dolly-15k (chat + writing + held-out OOD chat)
    dolly_items: list[PromptItem] = []
    if DOLLY_PATH.exists():
        with DOLLY_PATH.open("r", encoding="utf-8", errors="ignore") as f:
            for idx, line in enumerate(f):
                if len(dolly_items) >= 80:
                    break
                row = json.loads(line)
                inst = str(row.get("instruction", "")).strip()
                ctx = str(row.get("context", "")).strip()
                resp = str(row.get("response", "")).strip()
                user = f"{inst}\n\nContext:\n{ctx}" if ctx else inst
                if len(user) < 80:
                    continue
                if len(dolly_items) < 50 and len(resp) >= 120:
                    toks = _encode_conversation(
                        tokenizer, encoder_mod,
                        [{"role": "user", "content": user}, {"role": "assistant", "content": resp}],
                    )
                else:
                    toks = _encode_chat(tokenizer, encoder_mod, user, thinking=(idx % 2 == 0))
                if 96 <= len(toks) <= 896:
                    h = hashlib.blake2b(user[:300].encode("utf-8", errors="ignore"), digest_size=12).hexdigest()
                    if h not in seen_hashes:
                        seen_hashes.add(h)
                        dolly_items.append(PromptItem("chat", DOMAIN_TO_ID["chat"], f"dolly:{idx}", toks))

    # Hand-crafted diverse OOD prompts (domain switches, systems engineering, formal proofs, creative prose)
    ood_raw = [
        "Design a lock-free multi-producer single-consumer ring buffer in Rust for PCIe DMA descriptors. Explain acquire/release memory ordering on x86_64 and ARM64, ABA avoidance, and cache-line padding.",
        "Prove that for every prime p > 3, p^2 - 1 is divisible by 24, then generalize to find the largest integer dividing p^4 - 1 for all primes p > 5.",
        "Write a concise technical postmortem for a distributed Raft cluster experiencing split-brain leader flaps caused by asymmetric NIC packet drops during NVMe compaction.",
        "Implement an exact A* pathfinder with a tie-breaking octile heuristic in C++20 for a 2D weighted grid with dynamic obstacle updates.",
        "Explain the thermodynamic cycle of a closed-loop supercritical CO2 Brayton turbine and compare its recuperator pinch-point constraints against a Rankine steam cycle.",
        "Write a short story set inside an orbital foundry where an apprentice metallurgist discovers an anomalous crystalline phase in zero-gravity titanium alloy.",
        "Derive the closed-form Kalman gain and steady-state Riccati equation for a 1D constant-velocity target tracker with noisy position observations.",
        "Compare Linux io_uring SQPOLL with registered fixed buffers against POSIX AIO and synchronous O_DIRECT pread for 8 MiB random reads on RAID-0 Gen5 NVMe.",
    ]
    ood_items: list[PromptItem] = []
    for i, text in enumerate(ood_raw):
        toks = _encode_chat(tokenizer, encoder_mod, text, thinking=(i % 2 == 0))
        ood_items.append(PromptItem("ood", DOMAIN_TO_ID["ood"], f"hand_ood:{i}", toks))
    # Fill remaining OOD decode prompts from tail of LiveCodeBench and Dolly (disjoint from train/val)
    for item in lcb_items[-6:]:
        ood_items.append(PromptItem("ood", DOMAIN_TO_ID["ood"], f"ood_{item.record_id}", item.token_ids))
    for item in dolly_items[-6:]:
        ood_items.append(PromptItem("ood", DOMAIN_TO_ID["ood"], f"ood_{item.record_id}", item.token_ids))
    ood_decode_prompts = ood_items[:ood_prompts_n]

    # Val decode prompts: 2-3 per domain from front of pools (always rendered with generation prompt)
    val_decode_prompts: list[PromptItem] = []
    val_used: set[str] = set()
    for item in lcb_items[:4]:
        val_decode_prompts.append(item)
        val_used.add(item.record_id)
    for item in dolly_items[50:54]:
        val_decode_prompts.append(item)
        val_used.add(item.record_id)
    for dom in ("math", "science", "writing", "general_assistance", "agentic", "coding"):
        for item in val_candidates[dom][:2]:
            if len(val_decode_prompts) >= val_prompts_n:
                break
            if item.record_id not in val_used:
                val_decode_prompts.append(item)
                val_used.add(item.record_id)
    val_decode_prompts = val_decode_prompts[:val_prompts_n]

    # Train prefill pool: round-robin across all 6 Nemotron domains + middle of LCB + Dolly (strictly disjoint!)
    ood_ids = {p.record_id.removeprefix("ood_") for p in ood_decode_prompts}
    excl = val_used | ood_ids
    buckets = [
        [x for x in by_domain[d] if x.record_id not in excl]
        for d in ("coding", "math", "science", "writing", "general_assistance", "agentic")
    ]
    buckets.append([x for x in lcb_items if x.record_id not in excl])
    buckets.append([x for x in dolly_items[:50] if x.record_id not in excl])

    train_items: list[PromptItem] = []
    total_toks = 0
    cursor = [0] * len(buckets)
    while total_toks < train_tokens_target:
        progressed = False
        for bi, b in enumerate(buckets):
            if cursor[bi] < len(b):
                item = b[cursor[bi]]
                cursor[bi] += 1
                train_items.append(item)
                total_toks += len(item.token_ids)
                progressed = True
                if total_toks >= train_tokens_target:
                    break
        if not progressed:
            break
    return train_items, val_decode_prompts, ood_decode_prompts, tokenizer


class MmapEngramStager:
    """Service DeepSeek-V4.1 rank-local Engram table lookups directly from mmap'd checkpoint shards."""

    def __init__(self, tables: Any, device: torch.device) -> None:
        self.tables = tables
        self.device = device
        self._files: list[Any] = []
        self._mmaps: dict[Path, mmap.mmap] = {}
        self.layer_specs: dict[int, dict[str, Any]] = {}

        catalog = tables.resident_catalog()
        for ordinal, layer in enumerate(tables.geometry.layer_ids):
            entry = catalog["tables"][ordinal]
            planes_views: list[list[np.ndarray]] = []
            planes_cum: list[np.ndarray] = []
            for plane in entry["planes"]:
                row_bytes = int(plane["row_bytes"])
                views: list[np.ndarray] = []
                counts: list[int] = [0]
                for seg in plane["segments"]:
                    mm = self._open_mmap(Path(seg["path"]))
                    nbytes = int(seg["nbytes"])
                    rows = nbytes // row_bytes
                    arr = np.frombuffer(mm, dtype=np.uint8, count=nbytes, offset=int(seg["offset"])).reshape(rows, row_bytes)
                    views.append(arr)
                    counts.append(counts[-1] + rows)
                planes_views.append(views)
                planes_cum.append(np.asarray(counts, dtype=np.int64))
            inp = tables.inputs[layer]
            max_rows = int(inp.weights.shape[0])
            self.layer_specs[layer] = {
                "inputs": inp,
                "heads": int(entry["heads"]),
                "w_views": planes_views[0],
                "s_views": planes_views[1],
                "cum": planes_cum[0],
                "total_rows": int(planes_cum[0][-1]),
                "w_pin": torch.empty((max_rows, 256), dtype=torch.uint8, pin_memory=True),
                "s_pin": torch.empty((max_rows, 8), dtype=torch.uint8, pin_memory=True),
            }

    def _open_mmap(self, path: Path) -> mmap.mmap:
        mm = self._mmaps.get(path)
        if mm is None:
            f = path.open("rb")
            self._files.append(f)
            mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
            self._mmaps[path] = mm
        return mm

    def service(self, n_valid_tokens: int) -> None:
        torch.cuda.current_stream(self.device).synchronize()
        stream = torch.cuda.current_stream(self.device)
        for layer, spec in self.layer_specs.items():
            inp = spec["inputs"]
            heads = spec["heads"]
            n_rows = n_valid_tokens * heads
            if n_rows <= 0:
                inp.ready.record(stream)
                continue
            hashes = inp.hashes[:n_valid_tokens].reshape(-1).cpu().numpy()
            w_np = spec["w_pin"].numpy()[:n_rows]
            s_np = spec["s_pin"].numpy()[:n_rows]
            w_np.fill(0)
            s_np.fill(127)
            valid_mask = (hashes >= 0) & (hashes < spec["total_rows"])
            if np.any(valid_mask):
                v_idx = np.nonzero(valid_mask)[0]
                v_rows = hashes[v_idx]
                cum = spec["cum"]
                seg_ids = np.searchsorted(cum, v_rows, side="right") - 1
                for seg_i in np.unique(seg_ids):
                    sel = seg_ids == seg_i
                    dst = v_idx[sel]
                    local_r = v_rows[sel] - cum[seg_i]
                    w_np[dst] = spec["w_views"][seg_i][local_r]
                    s_np[dst] = spec["s_views"][seg_i][local_r]
            inp.weights[:n_rows].copy_(spec["w_pin"][:n_rows], non_blocking=True)
            inp.scales[:n_rows].copy_(spec["s_pin"][:n_rows], non_blocking=True)
            inp.ready.record(stream)

    def close(self) -> None:
        self.layer_specs.clear()
        for mm in self._mmaps.values():
            mm.close()
        self._mmaps.clear()
        for f in self._files:
            f.close()
        self._files.clear()


class CaptureState:
    def __init__(self, max_chunk: int, device: torch.device) -> None:
        self.enabled = False
        self.n_valid = 0
        self.embed = torch.empty((max_chunk, HIDDEN_SIZE), dtype=torch.bfloat16, device=device)
        self.hidden = torch.empty((max_chunk, NUM_LAYERS, HIDDEN_SIZE), dtype=torch.bfloat16, device=device)
        self.ids = torch.empty((max_chunk, NUM_LAYERS, TOP_K), dtype=torch.int32, device=device)
        self.weights = torch.empty((max_chunk, NUM_LAYERS, TOP_K), dtype=torch.float32, device=device)


def _install_hooks(decoder: Any, stager: MmapEngramStager, state: CaptureState | None) -> None:
    orig_table_req = decoder.table_requests

    class _TableReqWrapper:
        def __call__(self, metadata):
            raw_hist = orig_table_req(metadata)
            n_val = int(metadata.live_counts[0].item())
            stager.service(n_val)
            return raw_hist

        def commit(self, counts, raw_history, metadata):
            return orig_table_req.commit(counts, raw_history, metadata)

    decoder.table_requests = _TableReqWrapper()

    if state is None:
        return

    orig_embed = decoder.embedding

    def _wrapped_embed(*args, **kwargs):
        out = orig_embed(*args, **kwargs)
        if state.enabled and state.n_valid > 0:
            state.embed[:state.n_valid].copy_(out[:state.n_valid])
        return out

    decoder.embedding = _wrapped_embed

    for l_idx, layer in enumerate(decoder.layers):
        orig_exp = layer.experts

        def _make_wrapper(orig, li):
            def _wrapped(source=None, ids=None, weights=None, *args, **kwargs):
                if state.enabled and state.n_valid > 0 and source is not None and ids is not None and weights is not None:
                    nv = state.n_valid
                    state.hidden[:nv, li].copy_(source[:nv])
                    state.ids[:nv, li].copy_(ids[:nv])
                    state.weights[:nv, li].copy_(weights[:nv])
                return orig(source, ids, weights, *args, **kwargs)
            return _wrapped

        layer.experts = _make_wrapper(orig_exp, l_idx)


def _sample_next_token(logits_row: torch.Tensor, *, temperature: float, gen: torch.Generator) -> int:
    if temperature <= 0.0:
        return int(torch.argmax(logits_row).item())
    probs = torch.softmax(logits_row.float() / temperature, dim=-1)
    return int(torch.multinomial(probs, num_samples=1, generator=gen).item())


def _broadcast_int(val: int, *, rank: int, group: Any) -> int:
    box = [val if rank == 0 else 0]
    dist.broadcast_object_list(box, src=0, group=group)
    return int(box[0])


def _worker(rank: int, world_size: int, args: argparse.Namespace, port: int) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group(backend="gloo", rank=rank, world_size=world_size, timeout=timedelta(minutes=30))
    group = dist.group.WORLD
    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)

    snapshot = Path(args.snapshot).resolve()
    out_dir = Path(args.output_dir)
    if rank == 0:
        out_dir.mkdir(parents=True, exist_ok=True)
        print(f"[ds41-capture] world_size={world_size} snapshot={snapshot} out={out_dir}", flush=True)

    from hyperflare_recipes.components.collectives import (
        create_all_gather_runtime, create_all_reduce_runtime,
    )
    from ignition.preparation.collectives import CollectivePreparation
    from hyperflare_recipes.components.paged_batch import Metadata
    from hyperflare_recipes.components.parallel import TensorParallelShard
    from hyperflare_recipes.recipes.deepseek41.decoder import PreparedDecoder, Scratch
    from hyperflare_recipes.recipes.deepseek41.engram import Tables
    from hyperflare_recipes.recipes.deepseek41.pool import ContinuationPool, continuation_layout
    from hyperflare_recipes.recipes.deepseek41.weights import ModelWeights
    from ignition.preparation.checkpoint import inspect_indexed_checkpoint
    from ignition.preparation.core_storage import CoreStorage
    from ignition.preparation.scratch import ScratchArena
    from ignition.preparation.tuning import RecordedPreparationSession

    shard = TensorParallelShard(rank, world_size)
    coordinator = CollectivePreparation(group)
    manifest = inspect_indexed_checkpoint(snapshot)

    t0 = time.perf_counter()
    core_storage = CoreStorage(rank=rank, world=world_size, device=rank)
    with core_storage:
        with core_storage.transient():
            weights = ModelWeights.load(
                manifest, device, shard=shard, dspark=False, confidence=False,
                expert_scale_compression="csf", engram_full_projection=False,
            )
            torch.cuda.empty_cache()
        dist.barrier(group=group)
        if rank == 0:
            print(
                f"[ds41-capture] weights loaded in {time.perf_counter() - t0:.1f}s "
                f"({weights.allocated_bytes / (1<<30):.2f} GiB/rank)",
                flush=True,
            )
            # Save exact router weights and biases once.
            gate_w = torch.stack([l.experts.router.detach().cpu().to(torch.bfloat16) for l in weights.layers], dim=0)
            gate_b = torch.stack([l.experts.correction.detach().cpu().to(torch.float32) for l in weights.layers], dim=0)
            gate_bvl = (
                torch.stack([l.experts.vision_correction.detach().cpu().to(torch.float32) for l in weights.layers], dim=0)
                if weights.layers[0].experts.vision_correction is not None else None
            )
            torch.save(
                {"gate_weight": gate_w, "gate_bias": gate_b, "gate_bias_vl": gate_bvl},
                out_dir / "routers.pt",
            )
            print(f"[ds41-capture] saved routers.pt: gate_weight={tuple(gate_w.shape)} {gate_w.dtype}", flush=True)

        prefill_cap = int(args.prefill_chunk)
        max_ctx = int(args.max_context)
        blocks = max_ctx // PAGE_TOKENS
        sequence = torch.zeros(1, dtype=torch.int64, device=device)
        frame = torch.zeros(1, dtype=torch.int32, device=device)
        tables = Tables.prepare(
            manifest, weights.config, tokens=prefill_cap,
            device=device, sequence=sequence, frame=frame,
            host_allocator=core_storage.host_allocate, shard=shard,
        )
        stager = MmapEngramStager(tables, device)
        pool = ContinuationPool.allocate(weights.config, 4, blocks + 4, device, dspark=False)

        ipc = core_storage.peer_storage
        collective = create_all_reduce_runtime(group, device, max_tokens=prefill_cap, hidden_size=HIDDEN_SIZE, ipc=ipc)
        _, local_vocab = TensorParallelShard(0, world_size).padded_partition(129280, alignment=64)
        vocab_collective = create_all_gather_runtime(
            group, device, max_rows=8, columns=local_vocab * world_size * 2, ipc=ipc,
        )

        arena = ScratchArena(device, overlap=False)
        prefill_scratch = Scratch.allocate(prefill_cap, 1, world_size, device)
        decode_scratch = Scratch.allocate(1, 1, world_size, device)
        meta_prefill = Metadata.allocate(prefill_cap, 1, blocks, device)
        meta_decode = Metadata.allocate(1, 1, blocks, device)

        t_tune = time.perf_counter()
        with RecordedPreparationSession(
            device=device, checkpoint=f"ds41-capture-tp{world_size}",
            workload_schema="deepseek41-capture-full", numerical_policy="default",
            coordinator=coordinator, compile_workers=8, autotune_effort="off",
        ) as session:
            session.register_scratch(arena)
            dec_prefill = PreparedDecoder(
                weights, tables, prefill_scratch, meta_prefill, pool,
                mode="prefill", runtime=collective, vocabulary_runtime=vocab_collective,
                coordinator=coordinator, session=session, name="prefill", workspace=arena,
                mla_compute_mode="bf16",
            )
            dec_decode = PreparedDecoder(
                weights, tables, decode_scratch, meta_decode, pool,
                mode="decode", runtime=collective, vocabulary_runtime=vocab_collective,
                coordinator=coordinator, session=session, name="decode1", workspace=arena,
                mla_compute_mode="bf16",
            )
            session.tune(show_progress=(rank == 0))
            if rank == 0:
                print(f"[ds41-capture] kernels tuned in {time.perf_counter() - t_tune:.1f}s", flush=True)

            cap_state = CaptureState(prefill_cap, device) if rank == 0 else None
            _install_hooks(dec_prefill, stager, cap_state)
            _install_hooks(dec_decode, stager, cap_state)

            # Build and broadcast prompt lists from rank 0
            if rank == 0:
                train_items, val_items, ood_items, tokenizer = _build_datasets(
                    snapshot,
                    train_tokens_target=int(args.train_tokens),
                    val_prompts_n=int(args.val_prompts),
                    ood_prompts_n=int(args.ood_prompts),
                )
                payload = [
                    [(x.domain, x.domain_id, x.record_id, x.token_ids) for x in train_items],
                    [(x.domain, x.domain_id, x.record_id, x.token_ids) for x in val_items],
                    [(x.domain, x.domain_id, x.record_id, x.token_ids) for x in ood_items],
                ]
                print(
                    f"[ds41-capture] prompts ready: train_items={len(train_items)} "
                    f"({sum(len(x.token_ids) for x in train_items)} tok), "
                    f"val_prompts={len(val_items)}, ood_prompts={len(ood_items)}",
                    flush=True,
                )
            else:
                payload = [None, None, None]
                tokenizer = None
            dist.broadcast_object_list(payload, src=0, group=group)
            train_list, val_list, ood_list = payload

            pages_row = torch.arange(blocks, dtype=torch.int32, device=device).unsqueeze(0)
            state_row = torch.tensor([1], dtype=torch.int64, device=device)
            live_one = torch.tensor([1], dtype=torch.int32, device=device)

            def _run_prefill_chunk(toks_chunk: list[int], start_pos: int) -> torch.Tensor:
                n = len(toks_chunk)
                t_tensor = torch.zeros((1, prefill_cap), dtype=torch.int64, device=device)
                t_tensor[0, :n] = torch.tensor(toks_chunk, dtype=torch.int64, device=device)
                meta_prefill.set(
                    torch.tensor([start_pos], dtype=torch.int64, device=device),
                    torch.tensor([n], dtype=torch.int32, device=device),
                    state_row, pages_row, t_tensor, live_one,
                )
                if cap_state is not None:
                    cap_state.enabled = True
                    cap_state.n_valid = n
                _, logits, _, _ = dec_prefill(meta_prefill)
                return logits

            def _run_decode_step(tok_id: int, pos: int) -> torch.Tensor:
                t_tensor = torch.tensor([[tok_id]], dtype=torch.int64, device=device)
                meta_decode.set(
                    torch.tensor([pos], dtype=torch.int64, device=device),
                    torch.tensor([1], dtype=torch.int32, device=device),
                    state_row, pages_row, t_tensor, live_one,
                )
                if cap_state is not None:
                    cap_state.enabled = True
                    cap_state.n_valid = 1
                _, logits, _, _ = dec_decode(meta_decode)
                return logits

            # ---------- 1. Train causal prefill capture ----------
            n_train_target = int(args.train_tokens)
            if rank == 0:
                tr_hid = np.lib.format.open_memmap(
                    out_dir / "train_hidden.npy", mode="w+", dtype=np.uint16,
                    shape=(n_train_target, NUM_LAYERS, HIDDEN_SIZE),
                )
                tr_emb = np.lib.format.open_memmap(
                    out_dir / "train_embed.npy", mode="w+", dtype=np.uint16,
                    shape=(n_train_target, HIDDEN_SIZE),
                )
                tr_ids = np.zeros((n_train_target, NUM_LAYERS, TOP_K), dtype=np.int16)
                tr_wts = np.zeros((n_train_target, NUM_LAYERS, TOP_K), dtype=np.float16)
                tr_dom = np.zeros((n_train_target,), dtype=np.int8)
            written = 0
            t_tr = time.perf_counter()
            with torch.no_grad():
                for item_i, (_dom, dom_id, _rid, toks) in enumerate(train_list):
                    if written >= n_train_target:
                        break
                    pool.clear_for_preparation()
                    for pos in range(0, min(len(toks), max_ctx - prefill_cap), prefill_cap):
                        if written >= n_train_target:
                            break
                        chunk = toks[pos : pos + prefill_cap]
                        _run_prefill_chunk(chunk, pos)
                        take = min(len(chunk), n_train_target - written)
                        if rank == 0 and cap_state is not None:
                            tr_hid[written : written + take] = cap_state.hidden[:take].view(torch.uint16).cpu().numpy()
                            tr_emb[written : written + take] = cap_state.embed[:take].view(torch.uint16).cpu().numpy()
                            tr_ids[written : written + take] = cap_state.ids[:take].to(torch.int16).cpu().numpy()
                            tr_wts[written : written + take] = cap_state.weights[:take].to(torch.float16).cpu().numpy()
                            tr_dom[written : written + take] = dom_id
                        written += take
                    if rank == 0 and ((item_i + 1) % 10 == 0 or written >= n_train_target):
                        print(
                            f"[ds41-capture] train prefill: {written}/{n_train_target} tok "
                            f"({time.perf_counter() - t_tr:.1f}s)",
                            flush=True,
                        )
            if rank == 0:
                tr_hid.flush()
                tr_emb.flush()
                np.save(out_dir / "train_ids.npy", tr_ids[:written])
                np.save(out_dir / "train_weights.npy", tr_wts[:written])
                np.save(out_dir / "train_domains.npy", tr_dom[:written])

            # ---------- 2. Autoregressive decode helper (val_decode + ood_decode) ----------
            gen = torch.Generator(device=device).manual_seed(20261203)
            parity_records: list[dict[str, Any]] = []

            def _capture_decode_split(split_name: str, items: list[tuple], tokens_per_prompt: int, record_parity: bool):
                max_n = len(items) * tokens_per_prompt
                if rank == 0:
                    hid_buf = np.zeros((max_n, NUM_LAYERS, HIDDEN_SIZE), dtype=np.uint16)
                    emb_buf = np.zeros((max_n, HIDDEN_SIZE), dtype=np.uint16)
                    ids_buf = np.zeros((max_n, NUM_LAYERS, TOP_K), dtype=np.int16)
                    wts_buf = np.zeros((max_n, NUM_LAYERS, TOP_K), dtype=np.float16)
                    dom_buf = np.zeros((max_n,), dtype=np.int8)
                    req_buf = np.zeros((max_n,), dtype=np.int16)
                    meta_recs: list[dict[str, Any]] = []
                cnt = 0
                t_sp = time.perf_counter()
                with torch.no_grad():
                    for req_i, (dom, dom_id, rid, toks) in enumerate(items):
                        pool.clear_for_preparation()
                        prompt_toks = toks[: max_ctx - tokens_per_prompt - 16]
                        last_logits = None
                        for pos in range(0, len(prompt_toks), prefill_cap):
                            chunk = prompt_toks[pos : pos + prefill_cap]
                            last_logits = _run_prefill_chunk(chunk, pos)
                        assert last_logits is not None
                        if rank == 0 and record_parity and req_i < 2:
                            parity_records.append({
                                "record_id": rid,
                                "prompt_tokens": prompt_toks,
                                "prefill_last_logits_top16": torch.topk(last_logits[0].float(), 16).indices.cpu().tolist(),
                                "prefill_last_logits_vals16": torch.topk(last_logits[0].float(), 16).values.cpu().tolist(),
                            })
                        next_tok = _sample_next_token(last_logits[0], temperature=1.0, gen=gen) if rank == 0 else 0
                        next_tok = _broadcast_int(next_tok, rank=rank, group=group)
                        gen_toks = [next_tok]
                        cur_pos = len(prompt_toks)
                        for step in range(tokens_per_prompt):
                            if next_tok == EOS_TOKEN_ID:
                                break
                            step_logits = _run_decode_step(next_tok, cur_pos)
                            if rank == 0 and cap_state is not None:
                                hid_buf[cnt] = cap_state.hidden[0].view(torch.uint16).cpu().numpy()
                                emb_buf[cnt] = cap_state.embed[0].view(torch.uint16).cpu().numpy()
                                ids_buf[cnt] = cap_state.ids[0].to(torch.int16).cpu().numpy()
                                wts_buf[cnt] = cap_state.weights[0].to(torch.float16).cpu().numpy()
                                dom_buf[cnt] = dom_id
                                req_buf[cnt] = req_i
                                cnt += 1
                            cur_pos += 1
                            next_tok = _sample_next_token(step_logits[0], temperature=1.0, gen=gen) if rank == 0 else 0
                            next_tok = _broadcast_int(next_tok, rank=rank, group=group)
                            gen_toks.append(next_tok)
                        if rank == 0 and tokenizer is not None:
                            preview = tokenizer.decode(gen_toks[:64])
                            meta_recs.append({
                                "req_id": req_i, "domain": dom, "record_id": rid,
                                "prompt_len": len(prompt_toks), "decoded": len(gen_toks) - 1,
                                "preview": preview,
                            })
                            if (req_i + 1) % 4 == 0 or req_i + 1 == len(items):
                                print(
                                    f"[ds41-capture] {split_name}: req {req_i + 1}/{len(items)}, "
                                    f"tokens={cnt} ({time.perf_counter() - t_sp:.1f}s) | {preview[:80]!r}",
                                    flush=True,
                                )
                if rank == 0:
                    np.save(out_dir / f"{split_name}_hidden.npy", hid_buf[:cnt])
                    np.save(out_dir / f"{split_name}_embed.npy", emb_buf[:cnt])
                    np.save(out_dir / f"{split_name}_ids.npy", ids_buf[:cnt])
                    np.save(out_dir / f"{split_name}_weights.npy", wts_buf[:cnt])
                    np.save(out_dir / f"{split_name}_domains.npy", dom_buf[:cnt])
                    np.save(out_dir / f"{split_name}_req_ids.npy", req_buf[:cnt])
                    (out_dir / f"{split_name}_meta.json").write_text(json.dumps(meta_recs, indent=2))
                return cnt if rank == 0 else 0

            if not args.skip_decode:
                val_n = _capture_decode_split("val_decode", val_list, int(args.decode_tokens_per_prompt), record_parity=True)
                ood_n = _capture_decode_split("ood_decode", ood_list, int(args.decode_tokens_per_prompt), record_parity=False)
            else:
                val_n = int(np.load(out_dir / "val_decode_ids.npy").shape[0]) if rank == 0 else 0
                ood_n = int(np.load(out_dir / "ood_decode_ids.npy").shape[0]) if rank == 0 else 0

            # ---------- 3. Exactness sanity check: recompute sqrtsoftplus(h @ W^T) + bias ----------
            if rank == 0:
                if not args.skip_decode:
                    (out_dir / "parity_refs.json").write_text(json.dumps(parity_records, indent=2))
                routers = torch.load(out_dir / "routers.pt", map_location="cpu", weights_only=True)
                gw = routers["gate_weight"].to(device=device, dtype=torch.bfloat16)
                gb = routers["gate_bias"].to(device=device, dtype=torch.float32)
                sample_h = torch.from_numpy(
                    np.load(out_dir / "val_decode_hidden.npy")[:256]
                ).view(torch.bfloat16).to(device)
                sample_ids = torch.from_numpy(np.load(out_dir / "val_decode_ids.npy")[:256]).to(device, dtype=torch.int64)
                matches = 0
                total = 0
                for l in range(NUM_LAYERS):
                    lg = (sample_h[:, l].float() @ gw[l].float().t())
                    sp = torch.nn.functional.softplus(lg).sqrt() + gb[l].unsqueeze(0)
                    top6 = torch.topk(sp, TOP_K, dim=-1).indices
                    for t_i in range(top6.shape[0]):
                        matches += len(set(top6[t_i].tolist()) & set(sample_ids[t_i, l].tolist()))
                        total += TOP_K
                exact_rate = matches / max(total, 1)
                summary = {
                    "world_size": world_size,
                    "train_tokens": int(written),
                    "val_decode_tokens": int(val_n),
                    "ood_decode_tokens": int(ood_n),
                    "router_recompute_top6_agreement": exact_rate,
                    "elapsed_s": time.perf_counter() - t0,
                }
                (out_dir / "capture_summary.json").write_text(json.dumps(summary, indent=2))
                print(
                    f"[ds41-capture] DONE in {summary['elapsed_s']:.1f}s | "
                    f"router recompute top-6 agreement = {exact_rate * 100:.3f}%",
                    flush=True,
                )

            stager.close()
            for rt in (vocab_collective, collective):
                if rt is not None:
                    rt.close()
    dist.destroy_process_group()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--snapshot", type=str, default=str(DEFAULT_SNAPSHOT))
    parser.add_argument("--output-dir", type=str, default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--world-size", type=int, default=4)
    parser.add_argument("--prefill-chunk", type=int, default=512)
    parser.add_argument("--max-context", type=int, default=4096)
    parser.add_argument("--train-tokens", type=int, default=24576)
    parser.add_argument("--val-prompts", type=int, default=16)
    parser.add_argument("--ood-prompts", type=int, default=16)
    parser.add_argument("--decode-tokens-per-prompt", type=int, default=128)
    parser.add_argument("--skip-decode", action="store_true")
    parser.add_argument("--port", type=int, default=29641)
    args = parser.parse_args()
    mp.spawn(_worker, args=(args.world_size, args, args.port), nprocs=args.world_size, join=True)


if __name__ == "__main__":
    main()
