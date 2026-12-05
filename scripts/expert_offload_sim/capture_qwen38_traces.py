# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Capture raw, unaggregated MoE router, hidden-state, and MTP draft traces for Qwen3.8-Flash-Next.

This script loads the pinned Qwen3.8-Flash-Next NVFP4/MXFP8 checkpoint through the
``hyperflare_recipes.recipes.qwen38`` components, executes real multi-domain prefill
and decode workloads in eager prepared-kernel mode on a single GPU, services the
host-backed PLE n-gram table via mmap, hooks all 48 MoE layers (512 experts, top-10),
and records MTP single-layer draft proposals alongside target decoding.

Usage (GPU 8 only):
    CUDA_VISIBLE_DEVICES=8 /home/luke/projects/hyperflare-recipes/.venv/bin/python \\
        /home/luke/projects/flare/scripts/expert_offload_sim/capture_qwen38_traces.py \\
        --output-dir /path/to/output
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import mmap
import os
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch


DEFAULT_SNAPSHOT = Path(
    "/home/luke/.cache/huggingface/hub/"
    "models--nvidia--Qwen3.8-Flash-Next-FP4-Local/snapshots/"
    "b9ce18a6887e18c089fdea8509a33e63429a3300"
)
DEFAULT_OUTPUT_DIR = Path(
    "/home/luke/.gemini/antigravity-cli/brain/"
    "4b345485-8421-4d39-be97-751c250c0546/scratch/stage0_traces/qwen38"
)

NUM_LAYERS = 48
NUM_EXPERTS = 512
TOP_K = 10
HIDDEN_SIZE = 2560
PLE_HEADS = 16
PLE_ROWS_PER_PLANE = 2_500_012
PAGE_SIZE = 64
CONTEXT_CAPACITY = 8192
PAGES_PER_SLOT = CONTEXT_CAPACITY // PAGE_SIZE  # 128 pages = 8,192 tokens per slot
MAX_SLOTS = 4
TOTAL_KV_PAGES = MAX_SLOTS * PAGES_PER_SLOT  # 512 pages
PREFILL_CHUNK = 1024
MTP_DRAFT_DEPTH = 5
EOS_TOKEN_IDS = (248046, 248044)
PAD_TOKEN_ID = 248044


class MmapPLEStager:
    """Service PLE n-gram table requests from host-mapped checkpoint shards."""

    def __init__(self, table: Any, max_tokens: int, device: torch.device) -> None:
        self.table = table
        self.device = device
        self.max_rows = max_tokens * PLE_HEADS
        self._files: list[Any] = []
        self._mmaps: dict[Path, mmap.mmap] = {}
        self.weight_views: list[np.ndarray] = []
        self.scale_views: list[np.ndarray] = []

        for source_list, target_views, width in (
            (table.sources[0], self.weight_views, 80),
            (table.sources[1], self.scale_views, 10),
        ):
            for src in source_list:
                mm = self._open_mmap(src.path)
                view = np.frombuffer(
                    mm, dtype=np.uint8, count=src.nbytes, offset=src.offset
                ).reshape(PLE_ROWS_PER_PLANE, width)
                target_views.append(view)

        self.weights_pin = torch.empty((self.max_rows, 80), dtype=torch.uint8, pin_memory=True)
        self.scales_pin = torch.empty((self.max_rows, 10), dtype=torch.uint8, pin_memory=True)
        self.weights_pin_np = self.weights_pin.numpy()
        self.scales_pin_np = self.scales_pin.numpy()

    def _open_mmap(self, path: Path) -> mmap.mmap:
        mm = self._mmaps.get(path)
        if mm is None:
            fh = path.open("rb")
            self._files.append(fh)
            mm = mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ)
            self._mmaps[path] = mm
        return mm

    def stage(self, lookup: Any, metadata: Any) -> None:
        torch.cuda.current_stream(self.device).synchronize()
        n_tokens = int(metadata.num_tokens.item())
        if n_tokens <= 0:
            self.table.ready.record()
            return
        n_rows = n_tokens * PLE_HEADS
        ids = lookup.ids[:n_tokens].cpu().numpy().reshape(-1)
        w_dst = self.weights_pin_np[:n_rows]
        s_dst = self.scales_pin_np[:n_rows]
        valid = ids >= 0
        if not bool(valid.all()):
            w_dst[~valid] = 0
            s_dst[~valid] = 0
        if bool(valid.any()):
            v_idx = np.nonzero(valid)[0]
            v_ids = ids[v_idx]
            planes = v_ids // PLE_ROWS_PER_PLANE
            locals_ = v_ids % PLE_ROWS_PER_PLANE
            for plane in np.unique(planes):
                p = int(plane)
                mask = planes == p
                dst_rows = v_idx[mask]
                src_rows = locals_[mask]
                w_dst[dst_rows] = self.weight_views[p][src_rows]
                s_dst[dst_rows] = self.scale_views[p][src_rows]
        self.table.weights[:n_rows].copy_(self.weights_pin[:n_rows], non_blocking=True)
        self.table.scales[:n_rows].copy_(self.scales_pin[:n_rows], non_blocking=True)
        self.table.ready.record()

    def close(self) -> None:
        self.weight_views.clear()
        self.scale_views.clear()
        for mm in self._mmaps.values():
            mm.close()
        self._mmaps.clear()
        for fh in self._files:
            fh.close()
        self._files.clear()


class StepMoECapture:
    """Async GPU staging buffer for all 48 MoE layers during one forward pass."""

    def __init__(self, max_tokens: int, device: torch.device) -> None:
        self.max_tokens = max_tokens
        self.device = device
        self.active_tokens = 0
        self.capture_hidden = False
        self.ids = torch.empty((NUM_LAYERS, max_tokens, TOP_K), dtype=torch.int32, device=device)
        self.weights = torch.empty((NUM_LAYERS, max_tokens, TOP_K), dtype=torch.float32, device=device)
        self.hidden = torch.empty((NUM_LAYERS, max_tokens, HIDDEN_SIZE), dtype=torch.float16, device=device)
        self.layers_seen = 0

    def begin(self, active_tokens: int, *, capture_hidden: bool) -> None:
        self.active_tokens = active_tokens
        self.capture_hidden = capture_hidden
        self.layers_seen = 0

    def record_layer(
        self,
        layer_idx: int,
        source: torch.Tensor | None,
        route_ids: torch.Tensor,
        route_weights: torch.Tensor,
    ) -> None:
        n = self.active_tokens
        if n <= 0:
            return
        self.ids[layer_idx, :n].copy_(route_ids[:n])
        self.weights[layer_idx, :n].copy_(route_weights[:n])
        if self.capture_hidden and source is not None:
            self.hidden[layer_idx, :n].copy_(source[:n].to(torch.float16))
        self.layers_seen += 1

    def fetch_cpu(self) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
        if self.layers_seen != NUM_LAYERS:
            raise RuntimeError(f"expected {NUM_LAYERS} hooked MoE layers, observed {self.layers_seen}")
        n = self.active_tokens
        ids_np = self.ids[:, :n, :].permute(1, 0, 2).contiguous().cpu().numpy()
        if int(ids_np.min()) < 0 or int(ids_np.max()) >= NUM_EXPERTS:
            raise RuntimeError(f"invalid routed expert ID range [{ids_np.min()}, {ids_np.max()}]")
        weights_np = self.weights[:, :n, :].permute(1, 0, 2).contiguous().to(torch.float16).cpu().numpy()
        if not np.isfinite(weights_np).all():
            raise RuntimeError("non-finite MoE router weights detected")
        hidden_np = None
        if self.capture_hidden:
            hidden_np = self.hidden[:, :n, :].permute(1, 0, 2).contiguous().cpu().numpy()
            if not np.isfinite(hidden_np).all():
                raise RuntimeError("non-finite pre-router hidden state detected")
        return ids_np.astype(np.uint16), weights_np, hidden_np


class MTPRouterCapture:
    """Capture single-layer MTP MoE routing during draft proposals."""

    def __init__(self, max_batch: int, device: torch.device) -> None:
        self.ids = torch.empty((max_batch, TOP_K), dtype=torch.int32, device=device)
        self.weights = torch.empty((max_batch, TOP_K), dtype=torch.float32, device=device)
        self.active_tokens = 0
        self.seen = False

    def begin(self, active_tokens: int) -> None:
        self.active_tokens = active_tokens
        self.seen = False

    def record(self, route_ids: torch.Tensor, route_weights: torch.Tensor) -> None:
        n = self.active_tokens
        if n > 0:
            self.ids[:n].copy_(route_ids[:n])
            self.weights[:n].copy_(route_weights[:n])
            self.seen = True

    def fetch_cpu(self) -> tuple[np.ndarray, np.ndarray]:
        if not self.seen:
            raise RuntimeError("MTP router hook was not triggered")
        n = self.active_tokens
        ids_np = self.ids[:n].cpu().numpy().astype(np.uint16)
        w_np = self.weights[:n].to(torch.float16).cpu().numpy()
        return ids_np, w_np


def _install_decoder_hooks(decoder: Any, ple_stager: MmapPLEStager, collector: StepMoECapture) -> None:
    orig_publish = decoder.ple.embedding_lookup.publish

    def hooked_publish(metadata=None):
        orig_publish(metadata)
        ple_stager.stage(decoder.ple.embedding_lookup, metadata)

    decoder.ple.embedding_lookup.publish = hooked_publish

    for layer_idx, (_, _, _, moe) in enumerate(decoder.layers):
        orig_proj = moe.router_projection
        orig_route = moe.routing
        stashed: list[torch.Tensor | None] = [None]

        def make_hooks(idx: int, proj_fn: Any, route_fn: Any, box: list[torch.Tensor | None]):
            def hooked_proj(source, *args, **kwargs):
                if collector.capture_hidden:
                    box[0] = source
                return proj_fn(source, *args, **kwargs)

            def hooked_route(logits, *args, **kwargs):
                routes = route_fn(logits, *args, **kwargs)
                collector.record_layer(idx, box[0], routes.ids, routes.weights)
                box[0] = None
                return routes

            return hooked_proj, hooked_route

        hp, hr = make_hooks(layer_idx, orig_proj, orig_route, stashed)
        moe.router_projection = hp
        moe.routing = hr


def _install_mtp_hook(mtp_module: Any, capture: MTPRouterCapture) -> None:
    orig_route = mtp_module.moe.routing

    def hooked_route(logits, *args, **kwargs):
        routes = orig_route(logits, *args, **kwargs)
        capture.record(routes.ids, routes.weights)
        return routes

    mtp_module.moe.routing = hooked_route


@dataclass
class WorkloadTrace:
    """Accumulated unaggregated trace arrays for one workload."""

    name: str
    token_ids: list[np.ndarray]
    phases: list[np.ndarray]
    req_ids: list[np.ndarray]
    steps: list[np.ndarray]
    topk_ids: list[np.ndarray]
    topk_weights: list[np.ndarray]
    draft_token_ids: list[np.ndarray]
    draft_step_indices: list[np.ndarray]
    draft_req_ids: list[np.ndarray]
    mtp_topk_ids: list[np.ndarray]
    mtp_topk_weights: list[np.ndarray]
    generated_tokens_by_req: dict[int, list[int]]

    @classmethod
    def create(cls, name: str, req_ids: tuple[int, ...]) -> WorkloadTrace:
        return cls(
            name=name,
            token_ids=[],
            phases=[],
            req_ids=[],
            steps=[],
            topk_ids=[],
            topk_weights=[],
            draft_token_ids=[],
            draft_step_indices=[],
            draft_req_ids=[],
            mtp_topk_ids=[],
            mtp_topk_weights=[],
            generated_tokens_by_req={r: [] for r in req_ids},
        )

    def append_tokens(
        self,
        *,
        token_ids: np.ndarray,
        phases: np.ndarray,
        req_ids: np.ndarray,
        steps: np.ndarray,
        topk_ids: np.ndarray,
        topk_weights: np.ndarray,
    ) -> None:
        self.token_ids.append(token_ids.astype(np.int32, copy=False))
        self.phases.append(phases.astype(np.uint8, copy=False))
        self.req_ids.append(req_ids.astype(np.int32, copy=False))
        self.steps.append(steps.astype(np.int32, copy=False))
        self.topk_ids.append(topk_ids.astype(np.uint16, copy=False))
        self.topk_weights.append(topk_weights.astype(np.float16, copy=False))

    def append_drafts(
        self,
        *,
        draft_token_ids: np.ndarray,
        step_indices: np.ndarray,
        req_ids: np.ndarray,
        mtp_topk_ids: np.ndarray,
        mtp_topk_weights: np.ndarray,
    ) -> None:
        self.draft_token_ids.append(draft_token_ids.astype(np.int32, copy=False))
        self.draft_step_indices.append(step_indices.astype(np.int32, copy=False))
        self.draft_req_ids.append(req_ids.astype(np.int32, copy=False))
        self.mtp_topk_ids.append(mtp_topk_ids.astype(np.uint16, copy=False))
        self.mtp_topk_weights.append(mtp_topk_weights.astype(np.float16, copy=False))

    def finalize_arrays(self) -> dict[str, np.ndarray]:
        token_ids = np.concatenate(self.token_ids, axis=0)
        phases = np.concatenate(self.phases, axis=0)
        req_ids = np.concatenate(self.req_ids, axis=0)
        steps = np.concatenate(self.steps, axis=0)
        topk_ids = np.concatenate(self.topk_ids, axis=0)
        topk_weights = np.concatenate(self.topk_weights, axis=0)

        out: dict[str, np.ndarray] = {
            "token_ids": token_ids,
            "phases": phases,
            "req_ids": req_ids,
            "steps": steps,
            "topk_ids": topk_ids,
            "topk_weights": topk_weights,
        }
        if self.draft_token_ids:
            draft_tok = np.concatenate(self.draft_token_ids, axis=0)
            draft_step = np.concatenate(self.draft_step_indices, axis=0)
            draft_req = np.concatenate(self.draft_req_ids, axis=0)
            mtp_ids = np.concatenate(self.mtp_topk_ids, axis=0)
            mtp_w = np.concatenate(self.mtp_topk_weights, axis=0)

            # Align each draft proposal [row, d] with the subsequent target decode token for the same request.
            n_rows, depth = draft_tok.shape
            match_mask = np.zeros((n_rows, depth), dtype=np.bool_)
            valid_eval = np.zeros((n_rows, depth), dtype=np.bool_)
            accepted_len = np.zeros((n_rows,), dtype=np.uint8)

            # Build per-request chronological decode token list aligned with draft_step.
            req_step_to_next_tok: dict[tuple[int, int], int] = {}
            decode_idx = np.nonzero(phases == 1)[0]
            per_req_steps: dict[int, list[tuple[int, int]]] = {}
            for idx in decode_idx:
                r = int(req_ids[idx])
                s = int(steps[idx])
                per_req_steps.setdefault(r, []).append((s, int(token_ids[idx])))
            for r, seq in per_req_steps.items():
                for pos, (s, _) in enumerate(seq):
                    for d in range(depth):
                        if pos + 1 + d < len(seq) and seq[pos + 1 + d][0] == s + 1 + d:
                            req_step_to_next_tok[(r, s, d)] = seq[pos + 1 + d][1]

            for i in range(n_rows):
                r = int(draft_req[i])
                s = int(draft_step[i])
                acc = 0
                prefix_ok = True
                for d in range(depth):
                    target_tok = req_step_to_next_tok.get((r, s, d))
                    if target_tok is not None:
                        valid_eval[i, d] = True
                        matched = int(draft_tok[i, d]) == target_tok
                        match_mask[i, d] = matched
                        if prefix_ok and matched:
                            acc += 1
                        else:
                            prefix_ok = False
                    else:
                        prefix_ok = False
                accepted_len[i] = acc

            out.update(
                draft_token_ids=draft_tok,
                draft_steps=draft_step,
                draft_req_ids=draft_req,
                draft_match_mask=match_mask,
                draft_valid_eval=valid_eval,
                draft_accepted_len=accepted_len,
                mtp_topk_ids=mtp_ids,
                mtp_topk_weights=mtp_w,
            )
        return out


class Qwen38EagerRunner:
    """Eager prepared-kernel Qwen3.8-Flash-Next executor with MoE hooks and MTP drafting."""

    def __init__(self, snapshot: Path, device: torch.device) -> None:
        from b12x.preparation import autotune_effort as b12x_autotune_effort
        from ignition.components.completion import CompletionOutputs, VECTOR_TOKENS_FIELD
        from ignition.components.readiness import ReadinessTimings
        from ignition.preparation.scratch import ScratchArena
        from hyperflare_recipes.recipes.qwen38.attention import QSAState, RotaryTables
        from hyperflare_recipes.recipes.qwen38.checkpoint import inspect_qwen38_checkpoint
        from hyperflare_recipes.recipes.qwen38.checkpoint_schema import REVISION
        from hyperflare_recipes.recipes.qwen38.decoder import DecoderScratch, ModelWeights, PreparedDecoder
        from hyperflare_recipes.recipes.qwen38.decoder_state import DecoderInputs, PreparedDecoderState
        from hyperflare_recipes.recipes.qwen38.draft_state import DRAFT_RAW_FIELDS, DraftMetadata
        from hyperflare_recipes.recipes.qwen38.mtp import MTPScratch, PreparedMTP
        from hyperflare_recipes.recipes.qwen38.mtp_weights import MTPWeights
        from hyperflare_recipes.recipes.qwen38.ple import PLETable
        from hyperflare_recipes.recipes.qwen38.sampling import DeviceRequestState, RequestAdmission
        from hyperflare_recipes.recipes.qwen38.state import HybridStatePool
        from hyperflare_recipes.recipes.qwen38.tuning import preparation_session

        self.snapshot = snapshot
        self.device = device
        self._RequestAdmission = RequestAdmission
        self._DRAFT_RAW_FIELDS = DRAFT_RAW_FIELDS

        t0 = time.monotonic()
        print(f"[load] inspecting checkpoint: {snapshot}", flush=True)
        self.manifest = inspect_qwen38_checkpoint(snapshot)

        print("[load] loading 48-layer decoder weights to GPU...", flush=True)
        self.weights = ModelWeights.load(self.manifest, device)
        print(
            f"[load] decoder weights ready in {time.monotonic() - t0:.1f}s "
            f"({self.weights.allocated_bytes / (1 << 30):.2f} GiB)",
            flush=True,
        )

        t1 = time.monotonic()
        print("[load] loading single-layer MTP draft weights to GPU...", flush=True)
        self.mtp_weights = MTPWeights.load(
            self.manifest,
            device,
            embedding_weight=self.weights.tree.model.language_model.embed_tokens.weight,
            lm_head_weight=self.weights.tree.lm_head.weight,
        )
        print(
            f"[load] MTP weights ready in {time.monotonic() - t1:.1f}s "
            f"({self.mtp_weights.allocated_bytes / (1 << 30):.2f} GiB)",
            flush=True,
        )

        print("[load] initializing host-backed PLE table + mmap views...", flush=True)
        self.table = PLETable.load(self.manifest, device, tokens=PREFILL_CHUNK)
        self.ple_stager = MmapPLEStager(self.table, max_tokens=PREFILL_CHUNK, device=device)

        # Allocate persistent serving state for up to 4 concurrent slots, 8,192 context each.
        self.pool = HybridStatePool.allocate(MAX_SLOTS + 2, device, speculative_tokens=7, world_size=1)
        self.requests = DeviceRequestState.allocate(device, capacity=MAX_SLOTS)
        self.inputs = DecoderInputs.allocate(device, context=CONTEXT_CAPACITY, tokens=PREFILL_CHUNK, capacity=MAX_SLOTS)
        self.draft_tables = torch.full((MAX_SLOTS, PAGES_PER_SLOT), -1, dtype=torch.int32, device=device)
        for slot in range(MAX_SLOTS):
            self.inputs.request_state_rows[slot].fill_(slot + 1)
            pages = torch.arange(
                slot * PAGES_PER_SLOT, (slot + 1) * PAGES_PER_SLOT, dtype=torch.int32, device=device
            )
            self.inputs.page_tables[slot].copy_(pages)
            self.draft_tables[slot].copy_(pages)

        self.frame = torch.zeros(1, dtype=torch.int32, device=device)
        self.sequence = torch.zeros(1, dtype=torch.int64, device=device)
        self.table.sequence = self.sequence
        self.table.timings = ReadinessTimings.allocate(self.frame, 1)
        self.completion = CompletionOutputs.allocate(
            (2, MAX_SLOTS, VECTOR_TOKENS_FIELD + 1), device=device
        )

        self.rotary = RotaryTables.allocate(self.weights.tree.config.text_config, CONTEXT_CAPACITY, device)
        self.cache = {
            idx: QSAState.allocate(
                pages=TOTAL_KV_PAGES, slots=MAX_SLOTS + 1, device=device, draft_tokens=7, kv_heads=2
            )
            for idx in (*range(3, NUM_LAYERS, 4), 48)
        }

        scratch = DecoderScratch.allocate(PREFILL_CHUNK, device, sample_rows=MAX_SLOTS, world_size=1)
        mtp_scratch = MTPScratch.allocate(PREFILL_CHUNK, MAX_SLOTS, device, world_size=1)
        workspaces = ScratchArena(device, overlap=False)

        t2 = time.monotonic()
        print("[prep] declaring prepared kernels (autotune=off, eager functional mode)...", flush=True)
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
                    "trace_capture": True,
                },
            )
            self.session.__enter__()

            self.decoders: dict[str, Any] = {}
            for name, mode, tokens, rows in (
                ("prefill1024", "prefill", PREFILL_CHUNK, 1),
                ("decode1", "decode", 1, 1),
                ("decode4", "decode", MAX_SLOTS, MAX_SLOTS),
            ):
                dec_state = PreparedDecoderState(
                    self.inputs, self.requests, self.pool,
                    tokens=tokens, rows=rows, mode=mode, maintain_draft_state=True,
                )
                dec = PreparedDecoder(
                    self.weights,
                    scratch.rows(tokens, rows),
                    dec_state,
                    self.cache,
                    self.rotary,
                    self.table,
                    workspaces,
                    self.completion,
                    self.frame,
                    self.sequence,
                    session=self.session,
                    name=name,
                    max_cache_pages=TOTAL_KV_PAGES,
                    verification=True,
                    sample=True,
                )
                dec.functional(session=self.session)
                dec.release_outputs()
                # PreparedDecoder(verification=True) aliases sample_hidden to hidden when
                # their shapes match (decode1/decode4), which causes PreparedDecoderState
                # functional() slot binding to map arg 0 of _hidden_checkpoint to "sample"
                # instead of "hidden". Restore arg 0 explicitly to read the final hidden state.
                if dec.state._runtime_hidden is not None:
                    dec.state._runtime_hidden[5][0] = "hidden"
                self.decoders[name] = dec

            self.mtp_meta: dict[str, Any] = {}
            self.mtp_ops: dict[str, Any] = {}
            for name, tokens, rows, cache_only in (
                ("absorb1024", PREFILL_CHUNK, 1, True),
                ("absorb1", 1, 1, True),
                ("absorb4", MAX_SLOTS, MAX_SLOTS, True),
                ("draft1", 1, 1, False),
                ("draft4", MAX_SLOTS, MAX_SLOTS, False),
            ):
                meta = DraftMetadata(
                    tokens=tokens,
                    rows=rows,
                    context=CONTEXT_CAPACITY,
                    device=device,
                    hidden=mtp_scratch.hyperconnection.normalized[:tokens],
                )
                op = PreparedMTP(
                    self.mtp_weights,
                    mtp_scratch.rows(tokens, rows),
                    meta.token_ids,
                    meta.hidden,
                    self.cache[48],
                    meta.qsa,
                    self.rotary,
                    workspaces,
                    output_indices=meta.output_indices,
                    session=self.session,
                    name=f"mtp.{name}",
                    draft_tokens=7,
                    max_cache_pages=TOTAL_KV_PAGES,
                    cache_only=cache_only,
                )
                op.functional(session=self.session)
                op.release_outputs()
                meta.functional()
                self.mtp_meta[name] = meta
                self.mtp_ops[name] = op

            self.session.register_scratch(workspaces)
            tuning = self.session.tune(show_progress=False)
            workspaces.release_preparation()

        del scratch, mtp_scratch, workspaces
        torch.cuda.empty_cache()
        free_b, total_b = torch.cuda.mem_get_info(device)
        print(
            f"[prep] prepared kernels in {time.monotonic() - t2:.1f}s "
            f"(selections={tuning['selection_counts']}, "
            f"VRAM used={(total_b - free_b) / (1 << 30):.2f}/{(total_b) / (1 << 30):.2f} GiB)",
            flush=True,
        )

        self.step_capture = StepMoECapture(max_tokens=PREFILL_CHUNK, device=device)
        self.mtp_capture = MTPRouterCapture(max_batch=MAX_SLOTS, device=device)
        for dec in self.decoders.values():
            _install_decoder_hooks(dec, self.ple_stager, self.step_capture)
        for name in ("draft1", "draft4"):
            _install_mtp_hook(self.mtp_ops[name], self.mtp_capture)

        self._generation_counter = 1
        self._seq_counter = 1
        # Track each slot's last target residual, rope position, and sampling RNG.
        self._slot_prev_residual: dict[int, torch.Tensor] = {}
        self._slot_prev_rope: dict[int, torch.Tensor] = {}
        self._slot_rng: dict[int, torch.Generator] = {}
        self._slot_sampling: dict[int, tuple[float, float, int]] = {}

    @staticmethod
    def _sample_from_logits(
        logits_row: torch.Tensor,
        *,
        rng: torch.Generator,
        temperature: float,
        top_p: float,
        top_k: int,
    ) -> int:
        scores = logits_row.float()
        if not bool(torch.isfinite(scores).all()):
            raise RuntimeError("non-finite logits in sampler")
        if temperature <= 0.0:
            return int(scores.argmax().item())
        scores = scores / temperature
        if top_k > 0 and top_k < scores.numel():
            vals, idx = torch.topk(scores, top_k)
        else:
            vals, idx = torch.sort(scores, descending=True)
        probs = torch.softmax(vals, dim=-1)
        if 0.0 < top_p < 1.0:
            cdf = torch.cumsum(probs, dim=-1)
            keep = (cdf - probs) < top_p
            keep[0] = True
            probs = probs * keep.to(probs.dtype)
            probs = probs / probs.sum()
        choice = int(torch.multinomial(probs, num_samples=1, generator=rng).item())
        return int(idx[choice].item())

    def close(self) -> None:
        torch.cuda.synchronize(self.device)
        self.ple_stager.close()
        self.table.close()
        self.session.close()

    def extract_static_weights(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return router weights [48, 512, 2560], stream-mean norm gains [48, 2560],
        full 4-stream hyperconnection norm gains [48, 4, 2560], and MTP router weight [512, 2560].
        """
        lang = self.weights.tree.model.language_model
        router_w = np.empty((NUM_LAYERS, NUM_EXPERTS, HIDDEN_SIZE), dtype=np.float16)
        hc_gains = np.empty((NUM_LAYERS, 4, HIDDEN_SIZE), dtype=np.float32)
        for l in range(NUM_LAYERS):
            router_w[l] = self.weights.layers[l].moe.router.detach().to(torch.float16).cpu().numpy()
            raw_norm = lang.layers[l].mlp_hyper_connection.hc_norm.weight.detach().float().cpu().numpy()
            hc_gains[l] = 1.0 + raw_norm.reshape(4, HIDDEN_SIZE)
        # Qwen3.8 uses 4-stream gated hyperconnections (no standalone [2560] pre-MoE RMSNorm);
        # provide the stream-mean effective gain [48, 2560] alongside the full [48, 4, 2560] gains.
        pre_moe_norm = hc_gains.mean(axis=1).astype(np.float32)
        mtp_router = self.mtp_weights.moe.router.detach().to(torch.float16).cpu().numpy()
        return router_w, pre_moe_norm, hc_gains, mtp_router

    def reset_slot(
        self,
        slot: int,
        prompt_ids: list[int],
        *,
        max_new_tokens: int = 4096,
        temperature: float = 0.7,
        top_p: float = 0.95,
        top_k: int = 20,
        seed: int = 1000,
    ) -> int:
        """Reset all GPU hybrid/KV/MTP state for ``slot`` and admit a fresh request."""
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

        gen = self._generation_counter
        self._generation_counter += 1
        admission = self._RequestAdmission(
            generation=gen,
            seed=seed,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            eos_token_ids=EOS_TOKEN_IDS,
        )
        self.requests.admit(
            slot, admission, prompt_ids, consumed_tokens=0, ple_history=(PAD_TOKEN_ID, PAD_TOKEN_ID)
        )
        rng = torch.Generator(device=self.device)
        rng.manual_seed(seed)
        self._slot_rng[slot] = rng
        self._slot_sampling[slot] = (temperature, top_p, top_k)
        self._slot_prev_residual.pop(slot, None)
        self._slot_prev_rope.pop(slot, None)
        return gen

    def _next_frame_seq(self) -> None:
        self._seq_counter += 1
        self.frame.fill_(self._seq_counter % 2)
        self.sequence.fill_(self._seq_counter)

    @torch.no_grad()
    def prefill_tokens(
        self,
        slot: int,
        generation: int,
        tokens: list[int],
        *,
        sample_last: bool,
        trace: WorkloadTrace,
        req_id: int,
        step_index: int,
        capture_hidden: bool = False,
    ) -> tuple[int | None, list[np.ndarray]]:
        """Prefill ``tokens`` into ``slot`` in chunks of <= PREFILL_CHUNK and absorb into MTP."""
        decoder = self.decoders["prefill1024"]
        mtp_absorb = self.mtp_ops["absorb1024"]
        mtp_meta = self.mtp_meta["absorb1024"]

        hidden_chunks: list[np.ndarray] = []
        n_total = len(tokens)
        offset = 0
        sampled_token: int | None = None

        while offset < n_total:
            chunk = tokens[offset : offset + PREFILL_CHUNK]
            chunk_len = len(chunk)
            is_last = (offset + chunk_len) == n_total
            before = int(self.requests.consumed_tokens[slot].item())

            self._next_frame_seq()
            self.inputs.row_slot_ids.fill_(-1)
            self.inputs.row_slot_ids[0] = slot
            self.inputs.row_generations.zero_()
            self.inputs.row_generations[0] = generation
            self.inputs.live_rows.fill_(1)
            self.inputs.query_lengths.zero_()
            self.inputs.query_lengths[0] = chunk_len
            self.inputs.sample_enabled.zero_()
            self.inputs.sample_enabled[0] = 1 if (is_last and sample_last) else 0
            self.inputs.token_ids.fill_(PAD_TOKEN_ID)
            chunk_t = torch.tensor(chunk, dtype=torch.int64, device=self.device)
            self.inputs.token_ids[:chunk_len].copy_(chunk_t)
            pos = torch.arange(before, before + chunk_len, dtype=torch.int64, device=self.device)
            self.inputs.prefill_positions.zero_()
            self.inputs.prefill_positions[:chunk_len].copy_(pos[:, None].expand(-1, 3))

            self.step_capture.begin(chunk_len, capture_hidden=capture_hidden)
            runtime = decoder.state.begin_runtime()
            _, logits, auxiliary, _ = decoder(runtime)
            ids_np, weights_np, hidden_np = self.step_capture.fetch_cpu()

            err = int(self.requests.error_code[slot].item())
            if err != 0:
                raise RuntimeError(f"prefill device error code {err} on slot {slot}")
            if not bool(torch.isfinite(logits[:1]).all()):
                raise RuntimeError(f"non-finite prefill logits on slot {slot}")

            # Absorb P-1 (first chunk) or P (continuation chunk) pairs into MTP cache[48].
            residual = auxiliary.residual[:chunk_len]
            rope = pos[:, None].expand(-1, 3)
            if before == 0:
                if chunk_len > 1:
                    absorb_tok = chunk_t[1:]
                    absorb_hid = residual[:-1]
                    absorb_rope = rope[:-1]
                    absorb_len = chunk_len - 1
                    absorb_start = 0
                else:
                    absorb_len = 0
            else:
                prev_h = self._slot_prev_residual[slot]
                prev_r = self._slot_prev_rope[slot]
                absorb_tok = chunk_t
                if chunk_len == 1:
                    absorb_hid = prev_h
                    absorb_rope = prev_r
                else:
                    absorb_hid = torch.cat((prev_h, residual[:-1]), dim=0)
                    absorb_rope = torch.cat((prev_r, rope[:-1]), dim=0)
                absorb_len = chunk_len
                absorb_start = before - 1

            if absorb_len > 0:
                slots_t = torch.tensor([slot], dtype=torch.int32, device=self.device)
                lengths_t = torch.tensor([absorb_len], dtype=torch.int64, device=self.device)
                starts_t = torch.tensor([absorb_start], dtype=torch.int64, device=self.device)
                m = mtp_meta.set(
                    slots_t,
                    lengths_t,
                    starts_t,
                    absorb_tok,
                    absorb_hid,
                    absorb_rope,
                    self.draft_tables,
                    capacity=absorb_len,
                )
                mtp_absorb(m.token_ids, m.hidden, m.qsa, m.output_indices)

            self._slot_prev_residual[slot] = residual[-1:].clone()
            self._slot_prev_rope[slot] = rope[-1:].clone()

            trace.append_tokens(
                token_ids=np.asarray(chunk, dtype=np.int32),
                phases=np.zeros((chunk_len,), dtype=np.uint8),
                req_ids=np.full((chunk_len,), req_id, dtype=np.int32),
                steps=np.full((chunk_len,), step_index, dtype=np.int32),
                topk_ids=ids_np,
                topk_weights=weights_np,
            )
            if hidden_np is not None:
                hidden_chunks.append(hidden_np)

            if is_last and sample_last:
                temp, top_p, top_k = self._slot_sampling[slot]
                sampled_token = self._sample_from_logits(
                    logits[0], rng=self._slot_rng[slot], temperature=temp, top_p=top_p, top_k=top_k
                )
                self.requests.pending_token[slot] = sampled_token
                if sampled_token in EOS_TOKEN_IDS:
                    self.requests.status[slot] = 2
            offset += chunk_len
            step_index += 1

        return sampled_token, hidden_chunks

    @torch.no_grad()
    def _run_mtp_draft_and_absorb(
        self,
        slots: list[int],
        before_positions: list[int],
        pending_tokens: list[int],
        prev_residuals: torch.Tensor,
        prev_ropes: torch.Tensor,
        draft_depth: int,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Roll out ``draft_depth`` recursive MTP proposals, restore raw cache, then absorb true pair."""
        batch = len(slots)
        assert batch in (1, MAX_SLOTS)
        draft_op = self.mtp_ops["draft1" if batch == 1 else "draft4"]
        draft_meta = self.mtp_meta["draft1" if batch == 1 else "draft4"]
        absorb_op = self.mtp_ops["absorb1" if batch == 1 else "absorb4"]
        absorb_meta = self.mtp_meta["absorb1" if batch == 1 else "absorb4"]

        slots_t = torch.tensor(slots, dtype=torch.int32, device=self.device)
        ones_t = torch.ones((batch,), dtype=torch.int64, device=self.device)
        before_t = torch.tensor(before_positions, dtype=torch.int64, device=self.device)
        pending_t = torch.tensor(pending_tokens, dtype=torch.int64, device=self.device)

        # Save MTP layer-48 raw ring buffers before speculative rollout.
        raw_backup = {
            name: getattr(self.cache[48], name).clone() for name in self._DRAFT_RAW_FIELDS
        }

        draft_ids_out = np.empty((batch, draft_depth), dtype=np.int32)
        mtp_topk_ids_out = np.empty((batch, draft_depth, TOP_K), dtype=np.uint16)
        mtp_topk_w_out = np.empty((batch, draft_depth, TOP_K), dtype=np.float16)

        cur_hidden = prev_residuals
        cur_tokens = pending_t
        cur_rope = prev_ropes

        for d in range(draft_depth):
            starts_t = before_t - 1 + d
            m = draft_meta.set(
                slots_t,
                ones_t,
                starts_t,
                cur_tokens,
                cur_hidden,
                cur_rope,
                self.draft_tables,
                capacity=1,
            )
            self.mtp_capture.begin(batch)
            res = draft_op(m.token_ids, m.hidden, m.qsa, m.output_indices)
            mtp_ids_np, mtp_w_np = self.mtp_capture.fetch_cpu()
            mtp_topk_ids_out[:, d, :] = mtp_ids_np
            mtp_topk_w_out[:, d, :] = mtp_w_np

            # Greedy argmax of MTP draft logits (deterministic proposal trace).
            next_draft = res.logits.argmax(dim=-1)
            draft_ids_out[:, d] = next_draft.cpu().numpy().astype(np.int32)

            cur_hidden = res.residual[m.output_indices]
            cur_tokens = next_draft
            cur_rope = (before_t + d)[:, None].expand(-1, 3)

        # Restore raw ring buffers, then absorb the true (prev_residual, pending_token) pair.
        for name, backup in raw_backup.items():
            getattr(self.cache[48], name).copy_(backup)

        m_abs = absorb_meta.set(
            slots_t,
            ones_t,
            before_t - 1,
            pending_t,
            prev_residuals,
            prev_ropes,
            self.draft_tables,
            capacity=1,
        )
        absorb_op(m_abs.token_ids, m_abs.hidden, m_abs.qsa, m_abs.output_indices)
        return draft_ids_out, mtp_topk_ids_out, mtp_topk_w_out

    @torch.no_grad()
    def decode_step(
        self,
        slots: list[int],
        generations: list[int],
        req_ids: list[int],
        *,
        step_index: int,
        sample_enabled: list[int],
        trace: WorkloadTrace,
        capture_hidden: bool = False,
        record_mtp: bool = True,
        phase_code: int = 1,
    ) -> tuple[list[int], list[int], list[int], np.ndarray | None]:
        """Run one decode step for batch size 1 or 4, plus optional MTP drafting."""
        batch = len(slots)
        assert batch in (1, MAX_SLOTS)
        decoder = self.decoders["decode1" if batch == 1 else "decode4"]

        before_positions = [int(self.requests.consumed_tokens[s].item()) for s in slots]
        input_tokens = [int(self.requests.pending_token[s].item()) for s in slots]
        if any(t < 0 for t in input_tokens):
            raise RuntimeError(f"decode step invoked with missing pending_token: {input_tokens}")

        prev_residuals = torch.cat([self._slot_prev_residual[s] for s in slots], dim=0)
        prev_ropes = torch.cat([self._slot_prev_rope[s] for s in slots], dim=0)

        # 1. MTP speculative draft proposals & absorption of (prev_residual, input_token).
        if record_mtp:
            draft_toks, mtp_ids, mtp_w = self._run_mtp_draft_and_absorb(
                slots, before_positions, input_tokens, prev_residuals, prev_ropes, MTP_DRAFT_DEPTH
            )
            trace.append_drafts(
                draft_token_ids=draft_toks,
                step_indices=np.full((batch,), step_index, dtype=np.int32),
                req_ids=np.asarray(req_ids, dtype=np.int32),
                mtp_topk_ids=mtp_ids,
                mtp_topk_weights=mtp_w,
            )

        # 2. Target 48-layer decode forward pass.
        self._next_frame_seq()
        self.inputs.row_slot_ids.fill_(-1)
        self.inputs.row_generations.zero_()
        self.inputs.sample_enabled.zero_()
        for row, (s, g, en) in enumerate(zip(slots, generations, sample_enabled, strict=True)):
            self.inputs.row_slot_ids[row] = s
            self.inputs.row_generations[row] = g
            self.inputs.sample_enabled[row] = en
        self.inputs.live_rows.fill_(batch)

        self.step_capture.begin(batch, capture_hidden=capture_hidden)
        runtime = decoder.state.begin_runtime()
        _, logits, auxiliary, _ = decoder(runtime)
        ids_np, weights_np, hidden_np = self.step_capture.fetch_cpu()

        if not bool(torch.isfinite(logits[:batch]).all()):
            raise RuntimeError(f"non-finite decode logits at step {step_index}")

        statuses: list[int] = []
        next_tokens: list[int] = []
        for row, (s, en) in enumerate(zip(slots, sample_enabled, strict=True)):
            err = int(self.requests.error_code[s].item())
            if err != 0:
                raise RuntimeError(f"decode device error {err} on slot {s} step {step_index}")
            self._slot_prev_residual[s] = auxiliary.residual[row : row + 1].clone()
            self._slot_prev_rope[s] = torch.full(
                (1, 3), before_positions[row], dtype=torch.int64, device=self.device
            )
            if en:
                temp, top_p, top_k = self._slot_sampling[s]
                tok = self._sample_from_logits(
                    logits[row], rng=self._slot_rng[s], temperature=temp, top_p=top_p, top_k=top_k
                )
                self.requests.pending_token[s] = tok
                st = 2 if tok in EOS_TOKEN_IDS else 1
                self.requests.status[s] = st
                next_tokens.append(tok)
                statuses.append(st)
            else:
                self.requests.pending_token[s] = -1
                next_tokens.append(-1)
                statuses.append(int(self.requests.status[s].item()))

        trace.append_tokens(
            token_ids=np.asarray(input_tokens, dtype=np.int32),
            phases=np.full((batch,), phase_code, dtype=np.uint8),
            req_ids=np.asarray(req_ids, dtype=np.int32),
            steps=np.full((batch,), step_index, dtype=np.int32),
            topk_ids=ids_np,
            topk_weights=weights_np,
        )
        if phase_code == 1:
            for r, tok in zip(req_ids, input_tokens, strict=True):
                trace.generated_tokens_by_req[r].append(tok)

        return input_tokens, next_tokens, statuses, hidden_np


def _read_jsonl_line(path: Path, index: int) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as fh:
        for i, line in enumerate(fh):
            if i == index:
                return json.loads(line)
    raise IndexError(f"{path} has fewer than {index + 1} lines")


def _truncate_to_token_budget(tokenizer: Any, text: str, max_tokens: int) -> str:
    ids = tokenizer.encode(text, add_special_tokens=False)
    if len(ids) <= max_tokens:
        return text
    return tokenizer.decode(ids[:max_tokens], skip_special_tokens=False)


def build_workloads(tokenizer: Any, *, smoke_test: bool = False) -> dict[str, dict[str, Any]]:
    """Build deterministic multi-domain workloads from locally cached datasets."""
    hub = Path(os.path.expanduser("~/.cache/huggingface/hub"))
    deep_calib = Path("/data/datasets/text/deep_calib.jsonl")
    lcb_path = sorted(hub.glob("datasets--livecodebench--code_generation_lite/snapshots/*/test.jsonl"))[0]
    rqa_path = sorted(hub.glob("datasets--nvidia--Nemotron-Science-v1/snapshots/*/data/RQA.jsonl"))[0]
    chatrag_path = sorted(hub.glob("datasets--nvidia--ChatRAG-Bench/snapshots/*/data/hybridial/test.json"))[0]
    dolly_path = sorted(hub.glob("datasets--databricks--databricks-dolly-15k/snapshots/*/databricks-dolly-15k.jsonl"))[0]

    def encode_chat(messages: list[dict[str, str]]) -> list[int]:
        if smoke_test:
            trimmed = []
            for m in messages:
                content = _truncate_to_token_budget(tokenizer, m["content"], 180) if m["role"] == "user" else m["content"]
                trimmed.append({"role": m["role"], "content": content})
            messages = trimmed
        rendered = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        return tokenizer.encode(rendered, add_special_tokens=False)

    # Workload A (coding/agent): ~3,100 prefill tokens + 768 decode tokens.
    row_a = _read_jsonl_line(deep_calib, 2)
    user_a = row_a["messages"][1]["content"]
    msgs_a = [
        {"role": "system", "content": "You are a senior systems and compiler engineer. Provide complete, production-ready code and thorough analysis."},
        {"role": "user", "content": user_a},
    ]
    prompt_a = encode_chat(msgs_a)

    # Workload B (math/reasoning): ~1,024 prefill tokens + 768 decode tokens.
    row_b = _read_jsonl_line(rqa_path, 11)
    user_b = row_b["messages"][0]["content"] + (
        "\n\nShow every intermediate algebraic derivation, verify boundary conditions and dimensional consistency, "
        "and double-check each numerical step before presenting the final boxed answer."
    )
    prompt_b = encode_chat([{"role": "user", "content": user_b}])

    # Workload C (chat/prose): ~1,080 prefill tokens + 768 decode tokens.
    chatrag_data = json.loads(chatrag_path.read_text(encoding="utf-8"))
    item_c = chatrag_data[4]
    dolly_extra = _read_jsonl_line(dolly_path, 12)
    ctxs_c = "\n\n".join(
        f"[Document {i + 1}: {c['title']}]\n{c['text']}" for i, c in enumerate(item_c["ctxs"][:6])
    )
    user_c = (
        "Read the reference passages below and write a comprehensive, well-structured historical overview "
        "answering the question in detail, comparing individual athletes, events, and outcomes.\n\n"
        f"{ctxs_c}\n\n"
        f"Question: {item_c['messages'][-1]['content']}\n\n"
        f"Also include a brief comparative note on: {dolly_extra['instruction']}"
    )
    prompt_c = encode_chat([{"role": "user", "content": user_c}])

    # Workload D (domain switch / tool append): coding prefix (~960 prefill) -> 256 decode ->
    # tool output append (~512 prefill) -> 768 decode (total 1,024 decode tokens).
    row_d = _read_jsonl_line(lcb_path, 6)
    user_d = (
        "Solve the following algorithmic programming problem in Python 3. First outline the algorithm and complexity, "
        "then write clean implementation code and edge-case tests.\n\n"
        f"Title: {row_d['question_title']}\n\n{row_d['question_content']}\n\n"
        "Use a tool execution trace to validate boundary inputs (n=1, prime n, n=150000, all equal weights, "
        "large 10^9 values, alternating extremes)."
    )
    prompt_d_prefix = encode_chat([{"role": "user", "content": user_d}])

    tool_output_text = (
        "\n</think>\n"
        "<tool_call>\n{\"name\": \"run_pytest\", \"arguments\": {\"file\": \"test_solution.py\", \"benchmark\": true}}\n</tool_call>\n"
        "<|im_end|>\n"
        "<|im_start|>user\n"
        "<tool_response>\n"
        "{\"status\": \"failed\", \"passed\": 14, \"failed\": 3, \"runtime_ms\": 1842.7, \"peak_memory_mb\": 412.4,\n"
        " \"failures\": [\n"
        "   {\"case\": \"n=150000_all_divisors\", \"expected\": 99999999900000, \"actual\": 99999999899999,\n"
        "    \"traceback\": \"AssertionError in prefix_sum_stride: off-by-one when k=75000 with 32-bit accumulator\"},\n"
        "   {\"case\": \"n=1_single_box\", \"expected\": 0, \"actual\": -1,\n"
        "    \"traceback\": \"ValueError: empty candidate divisor list when n == 1\"},\n"
        "   {\"case\": \"n=149993_prime\", \"expected\": 0, \"actual\": 418273910,\n"
        "    \"traceback\": \"Wrong answer: forgot that k=n gives only 1 truck so max-min must be 0\"}\n"
        " ],\n"
        " \"profiler_top_lines\": [\n"
        "   {\"line\": 42, \"pct_time\": 68.4, \"code\": \"for k in range(1, n + 1): if n % k == 0: ...\"},\n"
        "   {\"line\": 49, \"pct_time\": 24.1, \"code\": \"chunk_sums = [sum(a[i:i+k]) for i in range(0, n, k)]\"}\n"
        " ],\n"
        " \"environment\": {\"python\": \"3.12.3\", \"time_limit_ms\": 1000.0, \"memory_limit_mb\": 256.0}}\n"
        "</tool_response>\n"
        "Inspect every failure and profiler hotspot from the tool response above. Explain the root causes, "
        "fix both correctness bugs and the O(n * d(n)) prefix-sum slicing bottleneck so runtime drops below 200 ms "
        "and peak memory stays under 64 MB, and write the complete corrected Python module with unit tests.<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n"
    )
    tool_append_tokens = tokenizer.encode(tool_output_text, add_special_tokens=False)

    # Workload E (multi-tenant interleaved C=4): 4 concurrent requests stepped together for 512 decode steps.
    row_e0 = _read_jsonl_line(lcb_path, 41)
    prompt_e0 = encode_chat([{
        "role": "user",
        "content": (
            "Solve this hard algorithmic problem in Python 3 with an optimal Fenwick tree / offline sweep-line solution, "
            "proof of correctness, and full unit tests.\n\n"
            f"Title: {row_e0['question_title']}\n\n{row_e0['question_content']}\n\nStarter:\n{row_e0.get('starter_code', '')}"
        ),
    }])

    row_e1 = _read_jsonl_line(rqa_path, 1)
    prompt_e1 = encode_chat([{
        "role": "user",
        "content": row_e1["messages"][0]["content"] + "\n\nProvide a detailed step-by-step derivation.",
    }])

    item_e2 = chatrag_data[0]
    ctxs_e2 = "\n\n".join(
        f"[Doc {i + 1}: {c['title']}]\n{c['text']}" for i, c in enumerate(item_e2["ctxs"][:5])
    )
    prompt_e2 = encode_chat([{
        "role": "user",
        "content": (
            "Using the reference documents below, write a detailed season summary covering key transfers, "
            "tactical performance, matches, and player milestones.\n\n"
            f"{ctxs_e2}\n\nQuestion: {item_e2['messages'][-1]['content']}"
        ),
    }])

    row_e3 = _read_jsonl_line(deep_calib, 0)
    user_e3 = _truncate_to_token_budget(tokenizer, row_e3["messages"][1]["content"], 920)
    prompt_e3 = encode_chat([
        {"role": "system", "content": row_e3["messages"][0]["content"]},
        {
            "role": "user",
            "content": user_e3 + "\n\nReturn a strictly valid JSON object with fields: entities, queries, evidence_spans, and confidence_scores.",
        },
    ])

    return {
        "workload_a_coding": {
            "domain": "coding_agent",
            "source": f"{deep_calib} (line 2)",
            "prompt_tokens": prompt_a,
            "decode_steps": 768,
            "seed": 1001,
        },
        "workload_b_math": {
            "domain": "math_reasoning",
            "source": f"{rqa_path} (line 11)",
            "prompt_tokens": prompt_b,
            "decode_steps": 768,
            "seed": 1002,
        },
        "workload_c_chat": {
            "domain": "chat_prose",
            "source": f"{chatrag_path} (idx 4) + {dolly_path} (line 12)",
            "prompt_tokens": prompt_c,
            "decode_steps": 768,
            "seed": 1003,
        },
        "workload_d_domain_switch": {
            "domain": "domain_switch_tool_append",
            "source": f"{lcb_path} (line 6) + structured pytest/profiler tool_response",
            "prompt_tokens": prompt_d_prefix,
            "first_decode_steps": 256,
            "tool_append_tokens": tool_append_tokens,
            "second_decode_steps": 768,
            "seed": 1004,
        },
        "workload_e_multitenant_c4": {
            "domain": "multitenant_c4",
            "requests": [
                {"req_id": 0, "domain": "coding", "source": f"{lcb_path} (line 41)", "prompt_tokens": prompt_e0, "seed": 2000},
                {"req_id": 1, "domain": "math", "source": f"{rqa_path} (line 1)", "prompt_tokens": prompt_e1, "seed": 2001},
                {"req_id": 2, "domain": "chat", "source": f"{chatrag_path} (idx 0)", "prompt_tokens": prompt_e2, "seed": 2002},
                {"req_id": 3, "domain": "json_tool", "source": f"{deep_calib} (line 0, truncated)", "prompt_tokens": prompt_e3, "seed": 2003},
            ],
            "decode_steps": 512,
        },
    }


def _compute_trace_sanity(arrays: dict[str, np.ndarray], tokenizer: Any, gen_tokens: dict[int, list[int]]) -> dict[str, Any]:
    topk_ids = arrays["topk_ids"]  # [T, 48, 10]
    phases = arrays["phases"]
    steps = arrays["steps"]

    decode_mask = phases == 1
    decode_ids = topk_ids[decode_mask]
    decode_steps = steps[decode_mask]

    # Mean unique experts per layer per decode step.
    uniq_steps = np.unique(decode_steps)
    per_step_unique = np.empty((len(uniq_steps), NUM_LAYERS), dtype=np.float64)
    for si, s in enumerate(uniq_steps):
        rows = decode_ids[decode_steps == s]  # [B_s, 48, 10]
        for l in range(NUM_LAYERS):
            per_step_unique[si, l] = len(np.unique(rows[:, l, :]))

    # Top-50 and Top-100 coverage per layer over decode tokens (and overall).
    top50_decode = []
    top100_decode = []
    for l in range(NUM_LAYERS):
        counts = np.bincount(decode_ids[:, l, :].reshape(-1), minlength=NUM_EXPERTS)
        order = np.sort(counts)[::-1]
        total = max(int(order.sum()), 1)
        top50_decode.append(float(order[:50].sum() / total))
        top100_decode.append(float(order[:100].sum() / total))

    previews = {
        str(r): tokenizer.decode(toks[:120], skip_special_tokens=False)
        for r, toks in gen_tokens.items()
    }
    stats: dict[str, Any] = {
        "total_tokens": int(topk_ids.shape[0]),
        "prefill_tokens": int((phases == 0).sum()),
        "decode_tokens": int(decode_mask.sum()),
        "decode_steps": int(len(uniq_steps)),
        "mean_unique_experts_per_layer_per_decode_step": float(per_step_unique.mean()),
        "min_layer_mean_unique_experts": float(per_step_unique.mean(axis=0).min()),
        "max_layer_mean_unique_experts": float(per_step_unique.mean(axis=0).max()),
        "top50_coverage_mean_decode": float(np.mean(top50_decode)),
        "top50_coverage_min_max_decode": [float(np.min(top50_decode)), float(np.max(top50_decode))],
        "top100_coverage_mean_decode": float(np.mean(top100_decode)),
        "top100_coverage_min_max_decode": [float(np.min(top100_decode)), float(np.max(top100_decode))],
        "top50_coverage_per_layer_decode": [round(x, 4) for x in top50_decode],
        "top100_coverage_per_layer_decode": [round(x, 4) for x in top100_decode],
        "generated_preview": previews,
    }
    if "draft_accepted_len" in arrays:
        valid_any = arrays["draft_valid_eval"][:, 0]
        if valid_any.any():
            stats["mtp_mean_accepted_draft_tokens"] = float(arrays["draft_accepted_len"][valid_any].mean())
            stats["mtp_depth_match_rates"] = [
                float(arrays["draft_match_mask"][arrays["draft_valid_eval"][:, d], d].mean())
                if arrays["draft_valid_eval"][:, d].any()
                else 0.0
                for d in range(arrays["draft_token_ids"].shape[1])
            ]
    return stats


def _verify_router_consistency(
    hidden_sub: np.ndarray, topk_sub: np.ndarray, router_weights: np.ndarray
) -> dict[str, float]:
    """Check that pre_router_hidden @ router_weights.T reproduces the hooked top-10 routes."""
    w32 = router_weights.astype(np.float32)
    n_check = min(64, hidden_sub.shape[0])
    overlaps = []
    for l in range(NUM_LAYERS):
        logits = hidden_sub[:n_check, l, :].astype(np.float32) @ w32[l].T
        pred_top10 = np.argpartition(-logits, TOP_K - 1, axis=1)[:, :TOP_K]
        for i in range(n_check):
            overlaps.append(len(set(pred_top10[i].tolist()) & set(topk_sub[i, l].tolist())) / TOP_K)
    return {
        "checked_tokens": int(n_check),
        "mean_top10_set_overlap_fp16_hidden_vs_hooked": float(np.mean(overlaps)),
        "min_top10_set_overlap": float(np.min(overlaps)),
    }


def _continue_if_eos(
    runner: Qwen38EagerRunner,
    tokenizer: Any,
    slot: int,
    gen: int,
    req_id: int,
    trace: WorkloadTrace,
    step_index: int,
    continuation_text: str,
) -> int:
    """If a slot hit EOS early, consume EOS and append a continuation user turn."""
    # Set status back to RUNNING so decode consumes the pending EOS without sampling, then prefill follow-up.
    runner.requests.status[slot] = 1
    runner.decode_step(
        [slot], [gen], [req_id],
        step_index=step_index,
        sample_enabled=[0],
        trace=trace,
        capture_hidden=False,
        record_mtp=False,
        phase_code=0,
    )
    step_index += 1
    follow_ids = tokenizer.encode(continuation_text, add_special_tokens=False)
    runner.prefill_tokens(
        slot, gen, follow_ids,
        sample_last=True,
        trace=trace,
        req_id=req_id,
        step_index=step_index,
        capture_hidden=False,
    )
    step_index += (len(follow_ids) + PREFILL_CHUNK - 1) // PREFILL_CHUNK
    return step_index


def run_single_request_workload(
    runner: Qwen38EagerRunner,
    tokenizer: Any,
    name: str,
    prompt_tokens: list[int],
    decode_steps: int,
    *,
    seed: int,
    hidden_slice_start: int = 0,
    hidden_slice_count: int = 256,
) -> tuple[WorkloadTrace, np.ndarray, np.ndarray]:
    """Run one single-request prefill + decode workload and capture a contiguous hidden slice."""
    t0 = time.monotonic()
    trace = WorkloadTrace.create(name, (0,))
    gen = runner.reset_slot(0, prompt_tokens, max_new_tokens=decode_steps + 256, seed=seed)
    step_idx = 0
    runner.prefill_tokens(
        0, gen, prompt_tokens, sample_last=True, trace=trace, req_id=0, step_index=step_idx
    )
    step_idx += (len(prompt_tokens) + PREFILL_CHUNK - 1) // PREFILL_CHUNK

    hidden_rows: list[np.ndarray] = []
    source_indices: list[int] = []
    decode_done = 0
    follow_up = (
        "\n<|im_start|>user\nContinue with deeper analysis, edge cases, and concrete verification steps."
        "<|im_end|>\n<|im_start|>assistant\n<think>\n"
    )
    while int(runner.requests.status[0].item()) == 2:
        step_idx = _continue_if_eos(runner, tokenizer, 0, gen, 0, trace, step_idx, follow_up)
    while decode_done < decode_steps:
        want_hidden = hidden_slice_start <= decode_done < hidden_slice_start + hidden_slice_count
        _, _, statuses, hidden_np = runner.decode_step(
            [0], [gen], [0],
            step_index=step_idx,
            sample_enabled=[1],
            trace=trace,
            capture_hidden=want_hidden,
            record_mtp=True,
        )
        if want_hidden and hidden_np is not None:
            total_so_far = sum(arr.shape[0] for arr in trace.token_ids)
            source_indices.append(total_so_far - 1)
            hidden_rows.append(hidden_np[0])
        decode_done += 1
        step_idx += 1
        if decode_done % 256 == 0 and decode_done < decode_steps:
            print(f"[{name}] progress {decode_done}/{decode_steps} decode tokens ({time.monotonic() - t0:.1f}s)", flush=True)
        while statuses[0] == 2 and decode_done < decode_steps:
            step_idx = _continue_if_eos(runner, tokenizer, 0, gen, 0, trace, step_idx, follow_up)
            statuses[0] = int(runner.requests.status[0].item())

    elapsed = time.monotonic() - t0
    print(
        f"[{name}] prefill={len(prompt_tokens)} decode={decode_done} "
        f"elapsed={elapsed:.1f}s ({decode_done / max(elapsed, 1e-6):.1f} dec tok/s)",
        flush=True,
    )
    hidden_arr = np.stack(hidden_rows, axis=0) if hidden_rows else np.empty((0, NUM_LAYERS, HIDDEN_SIZE), dtype=np.float16)
    return trace, hidden_arr, np.asarray(source_indices, dtype=np.int32)


def run_domain_switch_workload(
    runner: Qwen38EagerRunner,
    tokenizer: Any,
    spec: dict[str, Any],
    *,
    hidden_before: int = 128,
    hidden_after: int = 128,
) -> tuple[WorkloadTrace, np.ndarray, np.ndarray]:
    """Run Workload D: coding prefix -> decode -> tool output append -> continued decode."""
    name = "workload_d_domain_switch"
    t0 = time.monotonic()
    trace = WorkloadTrace.create(name, (0,))
    prompt_tokens = spec["prompt_tokens"]
    tool_tokens = spec["tool_append_tokens"]
    d1 = spec["first_decode_steps"]
    d2 = spec["second_decode_steps"]

    gen = runner.reset_slot(0, prompt_tokens, max_new_tokens=d1 + d2 + 256, seed=spec["seed"])
    step_idx = 0
    runner.prefill_tokens(
        0, gen, prompt_tokens, sample_last=True, trace=trace, req_id=0, step_index=step_idx
    )
    step_idx += (len(prompt_tokens) + PREFILL_CHUNK - 1) // PREFILL_CHUNK

    hidden_rows: list[np.ndarray] = []
    source_indices: list[int] = []
    follow_up = (
        "\n<|im_start|>user\nPlease continue implementing the remaining tests and complexity verification."
        "<|im_end|>\n<|im_start|>assistant\n<think>\n"
    )

    # Phase 1 decode (capture last `hidden_before` decode steps before the tool append).
    while int(runner.requests.status[0].item()) == 2:
        step_idx = _continue_if_eos(runner, tokenizer, 0, gen, 0, trace, step_idx, follow_up)
    for i in range(d1):
        want_hidden = i >= (d1 - hidden_before)
        is_final_p1 = i == (d1 - 1)
        _, _, statuses, hidden_np = runner.decode_step(
            [0], [gen], [0],
            step_index=step_idx,
            sample_enabled=[0 if is_final_p1 else 1],
            trace=trace,
            capture_hidden=want_hidden,
            record_mtp=not is_final_p1,
        )
        if want_hidden and hidden_np is not None:
            total_so_far = sum(arr.shape[0] for arr in trace.token_ids)
            source_indices.append(total_so_far - 1)
            hidden_rows.append(hidden_np[0])
        step_idx += 1
        while not is_final_p1 and statuses[0] == 2:
            step_idx = _continue_if_eos(runner, tokenizer, 0, gen, 0, trace, step_idx, follow_up)
            statuses[0] = int(runner.requests.status[0].item())

    # Tool output append (pending_token is now -1 because final Phase-1 step had sample_enabled=0).
    runner.requests.status[0] = 1
    runner.prefill_tokens(
        0, gen, tool_tokens, sample_last=True, trace=trace, req_id=0, step_index=step_idx
    )
    step_idx += (len(tool_tokens) + PREFILL_CHUNK - 1) // PREFILL_CHUNK

    # Phase 2 decode (capture first `hidden_after` decode steps after the tool append).
    while int(runner.requests.status[0].item()) == 2:
        step_idx = _continue_if_eos(runner, tokenizer, 0, gen, 0, trace, step_idx, follow_up)
    for i in range(d2):
        want_hidden = i < hidden_after
        _, _, statuses, hidden_np = runner.decode_step(
            [0], [gen], [0],
            step_index=step_idx,
            sample_enabled=[1],
            trace=trace,
            capture_hidden=want_hidden,
            record_mtp=True,
        )
        if want_hidden and hidden_np is not None:
            total_so_far = sum(arr.shape[0] for arr in trace.token_ids)
            source_indices.append(total_so_far - 1)
            hidden_rows.append(hidden_np[0])
        step_idx += 1
        while statuses[0] == 2 and i + 1 < d2:
            step_idx = _continue_if_eos(runner, tokenizer, 0, gen, 0, trace, step_idx, follow_up)
            statuses[0] = int(runner.requests.status[0].item())

    elapsed = time.monotonic() - t0
    print(
        f"[{name}] prefill={len(prompt_tokens)}+{len(tool_tokens)} decode={d1}+{d2} "
        f"elapsed={elapsed:.1f}s ({(d1 + d2) / max(elapsed, 1e-6):.1f} dec tok/s)",
        flush=True,
    )
    hidden_arr = np.stack(hidden_rows, axis=0)
    return trace, hidden_arr, np.asarray(source_indices, dtype=np.int32)


def run_multitenant_c4_workload(
    runner: Qwen38EagerRunner,
    tokenizer: Any,
    spec: dict[str, Any],
) -> WorkloadTrace:
    """Run Workload E: 4 concurrent requests prefilled into slots 0..3 and decoded in lockstep."""
    name = "workload_e_multitenant_c4"
    t0 = time.monotonic()
    reqs = spec["requests"]
    decode_steps = spec["decode_steps"]
    slots = [0, 1, 2, 3]
    req_ids = [r["req_id"] for r in reqs]
    trace = WorkloadTrace.create(name, tuple(req_ids))

    gens: list[int] = []
    step_idx = 0
    for slot, r in zip(slots, reqs, strict=True):
        gen = runner.reset_slot(slot, r["prompt_tokens"], max_new_tokens=decode_steps + 256, seed=r["seed"])
        gens.append(gen)
        runner.prefill_tokens(
            slot, gen, r["prompt_tokens"], sample_last=True, trace=trace, req_id=r["req_id"], step_index=step_idx
        )
        step_idx += (len(r["prompt_tokens"]) + PREFILL_CHUNK - 1) // PREFILL_CHUNK

    follow_up = (
        "\n<|im_start|>user\nPlease elaborate further and verify all details."
        "<|im_end|>\n<|im_start|>assistant\n<think>\n"
    )
    for slot, gen, rid in zip(slots, gens, req_ids, strict=True):
        while int(runner.requests.status[slot].item()) == 2:
            step_idx = _continue_if_eos(runner, tokenizer, slot, gen, rid, trace, step_idx, follow_up)

    for s in range(decode_steps):
        _, _, statuses, _ = runner.decode_step(
            slots, gens, req_ids,
            step_index=step_idx,
            sample_enabled=[1, 1, 1, 1],
            trace=trace,
            capture_hidden=False,
            record_mtp=True,
        )
        step_idx += 1
        if (s + 1) % 128 == 0 and (s + 1) < decode_steps:
            print(f"[{name}] progress {s + 1}/{decode_steps} C=4 steps ({time.monotonic() - t0:.1f}s)", flush=True)
        if s + 1 < decode_steps:
            for slot, gen, rid, st in zip(slots, gens, req_ids, statuses, strict=True):
                while st == 2:
                    step_idx = _continue_if_eos(runner, tokenizer, slot, gen, rid, trace, step_idx, follow_up)
                    st = int(runner.requests.status[slot].item())

    elapsed = time.monotonic() - t0
    print(
        f"[{name}] prefill={[len(r['prompt_tokens']) for r in reqs]} decode_steps={decode_steps} "
        f"(token_steps={decode_steps * 4}) elapsed={elapsed:.1f}s "
        f"({(decode_steps * 4) / max(elapsed, 1e-6):.1f} tok/s)",
        flush=True,
    )
    return trace


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Capture raw Qwen3.8-Flash-Next MoE traces.")
    parser.add_argument("--snapshot", type=Path, default=DEFAULT_SNAPSHOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--smoke-test", action="store_true", help="Run a short sanity capture without full workloads.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not os.environ.get("CUDA_VISIBLE_DEVICES"):
        raise RuntimeError("CUDA_VISIBLE_DEVICES must be explicitly set (e.g. CUDA_VISIBLE_DEVICES=8)")
    if not torch.cuda.is_available() or torch.cuda.device_count() < 1:
        raise RuntimeError("No visible CUDA device available")

    device = torch.device("cuda", 0)
    torch.cuda.set_device(device)
    gpu_name = torch.cuda.get_device_name(device)
    print(
        f"[init] CUDA_VISIBLE_DEVICES={os.environ['CUDA_VISIBLE_DEVICES']} -> {gpu_name}",
        flush=True,
    )

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(args.snapshot), local_files_only=True)
    workloads = build_workloads(tokenizer, smoke_test=args.smoke_test)
    if args.smoke_test:
        print("[smoke] scaling decode steps down for quick end-to-end validation", flush=True)
        workloads["workload_a_coding"]["decode_steps"] = 24
        workloads["workload_b_math"]["decode_steps"] = 24
        workloads["workload_c_chat"]["decode_steps"] = 24
        workloads["workload_d_domain_switch"]["first_decode_steps"] = 12
        workloads["workload_d_domain_switch"]["second_decode_steps"] = 12
        workloads["workload_e_multitenant_c4"]["decode_steps"] = 16

    out_dir: Path = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    runner = Qwen38EagerRunner(args.snapshot, device)
    try:
        # 1. Save exact router and hyperconnection norm weights.
        router_w, pre_moe_norm, hc_gains, mtp_router = runner.extract_static_weights()
        np.save(out_dir / "router_weights.npy", router_w)
        np.save(out_dir / "pre_moe_norm_weights.npy", pre_moe_norm)
        np.save(out_dir / "mlp_hc_norm_gains.npy", hc_gains)
        np.save(out_dir / "mtp_router_weight.npy", mtp_router)
        print(
            f"[save] static weights: router_weights={router_w.shape} {router_w.dtype}, "
            f"pre_moe_norm_weights={pre_moe_norm.shape} {pre_moe_norm.dtype}, "
            f"mlp_hc_norm_gains={hc_gains.shape} {hc_gains.dtype}, "
            f"mtp_router_weight={mtp_router.shape} {mtp_router.dtype}",
            flush=True,
        )

        slice_len = 16 if args.smoke_test else 256
        d_half = 8 if args.smoke_test else 128

        # 2. Run Workloads A, B, C, D, E.
        trace_a, hid_a, idx_a = run_single_request_workload(
            runner, tokenizer, "workload_a_coding",
            workloads["workload_a_coding"]["prompt_tokens"],
            workloads["workload_a_coding"]["decode_steps"],
            seed=workloads["workload_a_coding"]["seed"],
            hidden_slice_start=0, hidden_slice_count=slice_len,
        )
        trace_b, hid_b, idx_b = run_single_request_workload(
            runner, tokenizer, "workload_b_math",
            workloads["workload_b_math"]["prompt_tokens"],
            workloads["workload_b_math"]["decode_steps"],
            seed=workloads["workload_b_math"]["seed"],
            hidden_slice_start=0, hidden_slice_count=slice_len,
        )
        trace_c, hid_c, idx_c = run_single_request_workload(
            runner, tokenizer, "workload_c_chat",
            workloads["workload_c_chat"]["prompt_tokens"],
            workloads["workload_c_chat"]["decode_steps"],
            seed=workloads["workload_c_chat"]["seed"],
            hidden_slice_start=0, hidden_slice_count=slice_len,
        )
        trace_d, hid_d, idx_d = run_domain_switch_workload(
            runner, tokenizer, workloads["workload_d_domain_switch"],
            hidden_before=d_half, hidden_after=d_half,
        )
        trace_e = run_multitenant_c4_workload(
            runner, tokenizer, workloads["workload_e_multitenant_c4"],
        )

        # 3. Save per-workload .npz traces and assemble pre_router_hidden.npy.
        all_traces = [trace_a, trace_b, trace_c, trace_d, trace_e]
        arrays_by_name: dict[str, dict[str, np.ndarray]] = {}
        sanity_by_name: dict[str, dict[str, Any]] = {}
        for tr in all_traces:
            arrs = tr.finalize_arrays()
            arrays_by_name[tr.name] = arrs
            npz_path = out_dir / f"{tr.name}.npz"
            np.savez(npz_path, **arrs)
            sanity = _compute_trace_sanity(arrs, tokenizer, tr.generated_tokens_by_req)
            sanity_by_name[tr.name] = sanity
            print(
                f"[save] {npz_path.name}: T={arrs['token_ids'].shape[0]} "
                f"(prefill={sanity['prefill_tokens']}, decode={sanity['decode_tokens']}), "
                f"mean_uniq/layer/step={sanity['mean_unique_experts_per_layer_per_decode_step']:.2f}, "
                f"top50={sanity['top50_coverage_mean_decode']:.3f}, "
                f"top100={sanity['top100_coverage_mean_decode']:.3f}, "
                f"mtp_acc={sanity.get('mtp_mean_accepted_draft_tokens', 0.0):.2f}",
                flush=True,
            )

        pre_router_hidden = np.concatenate([hid_a, hid_b, hid_c, hid_d], axis=0)
        np.save(out_dir / "pre_router_hidden.npy", pre_router_hidden)

        # Save aligned index/ground-truth arrays for pre_router_hidden.npy.
        aligned_topk = np.concatenate(
            [
                arrays_by_name["workload_a_coding"]["topk_ids"][idx_a],
                arrays_by_name["workload_b_math"]["topk_ids"][idx_b],
                arrays_by_name["workload_c_chat"]["topk_ids"][idx_c],
                arrays_by_name["workload_d_domain_switch"]["topk_ids"][idx_d],
            ],
            axis=0,
        )
        aligned_weights = np.concatenate(
            [
                arrays_by_name["workload_a_coding"]["topk_weights"][idx_a],
                arrays_by_name["workload_b_math"]["topk_weights"][idx_b],
                arrays_by_name["workload_c_chat"]["topk_weights"][idx_c],
                arrays_by_name["workload_d_domain_switch"]["topk_weights"][idx_d],
            ],
            axis=0,
        )
        aligned_tokens = np.concatenate(
            [
                arrays_by_name["workload_a_coding"]["token_ids"][idx_a],
                arrays_by_name["workload_b_math"]["token_ids"][idx_b],
                arrays_by_name["workload_c_chat"]["token_ids"][idx_c],
                arrays_by_name["workload_d_domain_switch"]["token_ids"][idx_d],
            ],
            axis=0,
        )
        aligned_wids = np.concatenate(
            [
                np.full(len(idx_a), 0, dtype=np.int32),
                np.full(len(idx_b), 1, dtype=np.int32),
                np.full(len(idx_c), 2, dtype=np.int32),
                np.full(len(idx_d), 3, dtype=np.int32),
            ],
            axis=0,
        )
        aligned_src_idx = np.concatenate([idx_a, idx_b, idx_c, idx_d], axis=0)
        np.savez(
            out_dir / "pre_router_hidden_index.npz",
            topk_ids=aligned_topk,
            topk_weights=aligned_weights,
            token_ids=aligned_tokens,
            workload_ids=aligned_wids,
            source_indices=aligned_src_idx,
        )

        router_check = _verify_router_consistency(pre_router_hidden, aligned_topk, router_w)
        print(f"[verify] router consistency: {router_check}", flush=True)

        metadata = {
            "model": "Qwen3.8-Flash-Next",
            "checkpoint_snapshot": str(args.snapshot),
            "checkpoint_model_id": "nvidia/Qwen3.8-Flash-Next-FP4-Local",
            "checkpoint_revision": "b9ce18a6887e18c089fdea8509a33e63429a3300",
            "gpu_visible": os.environ["CUDA_VISIBLE_DEVICES"],
            "gpu_name": gpu_name,
            "smoke_test": bool(args.smoke_test),
            "architecture": {
                "num_layers": NUM_LAYERS,
                "num_experts": NUM_EXPERTS,
                "top_k": TOP_K,
                "hidden_size": HIDDEN_SIZE,
                "moe_intermediate_size": 640,
                "has_router_bias": False,
                "score_func": "softmax",
                "renormalize": True,
                "pre_moe_norm_note": (
                    "Qwen3.8-Flash-Next uses 4-stream gated hyperconnections (mlp_hyper_connection) "
                    "rather than a standalone [2560] pre-MoE RMSNorm. pre_router_hidden.npy stores the "
                    "exact post-hyperconnection mixed_input [T_sub, 48, 2560] consumed directly by mlp.gate "
                    "(without an additional RMSNorm). pre_moe_norm_weights.npy [48, 2560] stores the "
                    "4-stream mean effective gain (1 + hc_norm.weight).mean(dim=stream), and "
                    "mlp_hc_norm_gains.npy [48, 4, 2560] stores all four per-stream gains."
                ),
                "mtp_present": True,
                "mtp_layers": 1,
                "mtp_draft_depth": MTP_DRAFT_DEPTH,
            },
            "sampling": {"temperature": 0.7, "top_p": 0.95, "top_k": 20},
            "pre_router_hidden_slices": {
                "shape": list(pre_router_hidden.shape),
                "dtype": str(pre_router_hidden.dtype),
                "slices": [
                    {"workload_id": 0, "workload": "workload_a_coding", "rows": [0, int(len(idx_a))]},
                    {"workload_id": 1, "workload": "workload_b_math", "rows": [int(len(idx_a)), int(len(idx_a) + len(idx_b))]},
                    {"workload_id": 2, "workload": "workload_c_chat", "rows": [int(len(idx_a) + len(idx_b)), int(len(idx_a) + len(idx_b) + len(idx_c))]},
                    {
                        "workload_id": 3,
                        "workload": "workload_d_domain_switch",
                        "rows": [int(len(idx_a) + len(idx_b) + len(idx_c)), int(pre_router_hidden.shape[0])],
                        "split": f"{d_half} decode tokens immediately before tool append + {d_half} immediately after",
                    },
                ],
            },
            "router_consistency": router_check,
            "workload_sources": {
                "workload_a_coding": workloads["workload_a_coding"]["source"],
                "workload_b_math": workloads["workload_b_math"]["source"],
                "workload_c_chat": workloads["workload_c_chat"]["source"],
                "workload_d_domain_switch": workloads["workload_d_domain_switch"]["source"],
                "workload_e_multitenant_c4": [
                    {"req_id": r["req_id"], "domain": r["domain"], "source": r["source"]}
                    for r in workloads["workload_e_multitenant_c4"]["requests"]
                ],
                "offline_dataset_note": (
                    "In ~/.cache/huggingface/hub/, SWE-agent-trajectories, WildChat-1M, "
                    "Nemotron-CC-Math-v1, and Nemotron-CC-Code-v1 contained only README.md blobs. "
                    "Prompts were loaded offline from locally cached JSON/JSONL corpora: "
                    "livecodebench/code_generation_lite, nvidia/Nemotron-Science-v1, "
                    "nvidia/ChatRAG-Bench, databricks/databricks-dolly-15k, and "
                    "/data/datasets/text/deep_calib.jsonl."
                ),
            },
            "workloads": sanity_by_name,
        }
        (out_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        print(f"[done] saved traces and metadata to {out_dir}", flush=True)
    finally:
        runner.close()


if __name__ == "__main__":
    main()
