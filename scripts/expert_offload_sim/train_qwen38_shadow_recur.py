# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Train and export ShadowRecurDepthAttn (d=512, 4L FiLM-SwiGLU + GRU + DepthAttn) for Qwen3.8-Flash-Next.

Ports the winning GLM-5.3 predictor architecture to Qwen3.8 (48 layers, 512 experts,
H=2560, top_k=10, softmax routing, k_dma=2, k_nvme=4):
  - Shared canonical input projection P_in (2560->512) + per-layer LoRA-128
  - Compact per-layer expert embeddings (512 x 128) + shared up-projection
  - Continuous cross-layer 512-D GRU state s_l across all 47 source layers
  - 4-head causal depth-axis self-attention (d_attn=256) over [s_0..s_l]
  - Shared 4-block FiLM-modulated Pre-RMSNorm SwiGLU trunk + 1-block NVMe FiLM-SwiGLU
  - Dense 2560-D hidden-state distillation algebraically folded into per-layer Q_eff_dma / Q_eff_nvme
  - Row-relative top-10 logit margin BCE + hard-negative ranking loss and margin Platt calibration
  - Four R=256 margin-calibrated Embed-Reshapers for layers 0..3
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import time
from typing import Any

import numpy as np
from safetensors.torch import load_file, save_file
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoTokenizer

from scripts.expert_offload_sim.arch_round_b_glm53 import DepthCausalAttention
from scripts.expert_offload_sim.capture_pair_routing_data import _load_stratified_corpus, _split_items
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
from scripts.expert_offload_sim.shadow_recur_common import (
    RMSNorm,
    SwiGLUBlock,
    _average_precision_binary,
    _fit_calibration_platt,
    row_relative_margin,
)

DEFAULT_OUT_DIR = Path("/data/flare-offload-research/predictors/qwen38_v4")
DEFAULT_KNAP_SAFETENSORS = Path("/data/flare-offload-research/predictors/qwen38_v4/qwen38_knapsack.safetensors")
DEFAULT_KNAP_PROFILE = Path("/data/flare-offload-research/predictors/qwen38_v4/qwen38_knapsack_profile.json")
K_DMA = 2
K_NVME = 4


def _dma_tgt(l: int) -> int:
    return (l + K_DMA) if (l + K_DMA < NUM_LAYERS) else (l + 1)


def compute_softmax_margin_loss(
    pred_lg: torch.Tensor,
    tgt_lg: torch.Tensor,
    tgt_tk: torch.Tensor,
    lg_std: torch.Tensor,
    cal_alpha: torch.Tensor,
    cal_beta: torch.Tensor,
    miss_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    log_p = F.log_softmax(pred_lg / lg_std, dim=-1)
    tgt_p = F.softmax(tgt_lg / lg_std, dim=-1)
    loss_kl = F.kl_div(log_p, tgt_p, reduction="batchmean")
    loss_ce = -torch.gather(log_p, 1, tgt_tk).mean()
    loss_mse = F.mse_loss(pred_lg / lg_std, tgt_lg / lg_std)

    y = torch.zeros_like(pred_lg)
    y.scatter_(1, tgt_tk, 1.0)
    margin = row_relative_margin(pred_lg, TOP_K)
    cal_in = cal_alpha.clamp(min=1.0, max=25.0) * (margin / lg_std) + cal_beta
    bce_el = F.binary_cross_entropy_with_logits(cal_in, y, reduction="none")
    if miss_mask is not None:
        w_e = torch.where(miss_mask, torch.tensor(2.0, device=pred_lg.device), torch.tensor(1.0, device=pred_lg.device))
        loss_wbce = (bce_el * w_e.unsqueeze(0)).mean() / w_e.mean()
    else:
        loss_wbce = bce_el.mean()

    neg_sc = pred_lg.masked_fill(y > 0.5, -1e4)
    hard_neg = torch.topk(neg_sc, 16, dim=-1).values
    pos_sc = torch.gather(pred_lg, 1, tgt_tk)
    min_pos = pos_sc.min(dim=-1, keepdim=True).values
    loss_rank = F.softplus((hard_neg - min_pos) / lg_std + 0.25).mean()
    return 0.5 * loss_mse + 0.9 * loss_kl + 0.30 * loss_ce + 2.5 * loss_wbce + 0.25 * loss_rank


@torch.no_grad()
def evaluate_qwen38_horizon(
    scores_val: torch.Tensor,
    topk_val: torch.Tensor,
    scores_test: torch.Tensor,
    topk_test: torch.Tensor,
    vram_resident_mask: np.ndarray,
    *,
    alpha_beta: tuple[float, float] | None = None,
) -> dict[str, Any]:
    p16 = torch.topk(scores_test, 16, dim=-1).indices
    m16_rec = float((p16.unsqueeze(-1) == topk_test.unsqueeze(1)).any(dim=1).float().sum(-1).mean().item() / TOP_K)
    if alpha_beta is None:
        alpha, beta = _fit_calibration_platt(scores_val, topk_val)
    else:
        alpha, beta = alpha_beta

    probs_t = torch.sigmoid(alpha * scores_test + beta).cpu().numpy().astype(np.float32)
    N = probs_t.shape[0]
    y_t = np.zeros((N, NUM_EXPERTS), dtype=np.int8)
    tk_np = topk_test.cpu().numpy()
    y_t[np.arange(N)[:, None], tk_np] = 1

    miss_cols = ~vram_resident_mask
    miss_pr_auc = _average_precision_binary(probs_t[:, miss_cols].reshape(-1), y_t[:, miss_cols].reshape(-1))

    # Contiguous W=4 window union coverage at 5% and 10% FP overhead
    n_win = N // 4
    w_probs = probs_t[: n_win * 4].reshape(n_win, 4, NUM_EXPERTS)
    w_y = y_t[: n_win * 4].reshape(n_win, 4, NUM_EXPERTS)
    surv = np.array([1.0, 0.72, 0.52, 0.37], dtype=np.float32)[None, :, None]
    u_prob = (1.0 - np.prod(1.0 - surv * w_probs, axis=1))[:, miss_cols]
    u_miss = (w_y.max(axis=1) > 0)[:, miss_cols]
    tot_miss = max(float(u_miss.sum()), 1.0)

    def _cov_at(fp_lim: float) -> float:
        best = 0.0
        for tau in np.linspace(0.05, 0.95, 91):
            pred = u_prob >= tau
            fp = float((pred & (~u_miss)).sum()) / tot_miss
            if fp <= fp_lim:
                tp = float((pred & u_miss).sum()) / tot_miss
                if tp > best:
                    best = tp
        return best

    return {
        "m16_rec": round(m16_rec, 5),
        "miss_pr_auc": round(miss_pr_auc, 5),
        "w4_cov_at_5pct_fp": round(_cov_at(0.05), 5),
        "w4_cov_at_10pct_fp": round(_cov_at(0.10), 5),
        "calib_alpha": round(alpha, 4),
        "calib_beta": round(beta, 4),
    }


class Qwen38ShadowRecur(nn.Module):
    def __init__(self, d: int = 512, n_blocks: int = 4, r_in: int = 128, e_dim: int = 128, dropout: float = 0.05) -> None:
        super().__init__()
        self.d = d
        self.n_src = NUM_LAYERS - 1   # 47 (L00..L46)
        self.n_nvme = NUM_LAYERS - 4  # 44 (L00..L43)

        self.shared_p_in = nn.Linear(HIDDEN_SIZE, d, bias=False)
        self.lora_in_A = nn.Parameter(torch.randn(self.n_src, r_in, HIDDEN_SIZE) * (0.5 / math.sqrt(HIDDEN_SIZE)))
        self.lora_in_B = nn.Parameter(torch.zeros(self.n_src, d, r_in))
        self.p_in_b = nn.Parameter(torch.zeros(self.n_src, d))

        self.e_emb = nn.Parameter(torch.randn(self.n_src, NUM_EXPERTS, e_dim) * 0.02)
        self.e_up = nn.Linear(e_dim, d, bias=False)

        self.gru_norm_s = RMSNorm(d)
        self.gru_norm_u = RMSNorm(d)
        self.gru_gate = nn.Linear(2 * d, d, bias=True)
        nn.init.constant_(self.gru_gate.bias, 1.0)
        self.gru_reset = nn.Linear(2 * d, d, bias=True)
        self.gru_cand = nn.Linear(2 * d, d, bias=True)

        self.depth_attn = DepthCausalAttention(d, d_attn=256, n_heads=4, dropout=dropout)

        self.shared_blocks = nn.ModuleList([SwiGLUBlock(d, dropout=dropout, use_film=True) for _ in range(n_blocks)])
        self.layer_film_g = nn.Parameter(torch.zeros(self.n_src, n_blocks, d))
        self.layer_film_b = nn.Parameter(torch.zeros(self.n_src, n_blocks, d))

        self.p_out_dma = nn.Linear(d, HIDDEN_SIZE, bias=False)
        nn.init.zeros_(self.p_out_dma.weight)
        self.p_out_dma_bias = nn.Parameter(torch.zeros(self.n_src, HIDDEN_SIZE))
        self.q_res_dma = nn.Parameter(torch.zeros(self.n_src, NUM_EXPERTS, d))
        self.q_res_dma_b = nn.Parameter(torch.zeros(self.n_src, NUM_EXPERTS))
        self.gamma_dma = nn.Parameter(torch.ones(self.n_src))
        self.cal_a_dma = nn.Parameter(torch.full((self.n_src,), 3.0))
        self.cal_b_dma = nn.Parameter(torch.full((self.n_src,), -2.0))

        self.nvme_block = SwiGLUBlock(d, dropout=dropout, use_film=True)
        self.nvme_film_g = nn.Parameter(torch.zeros(self.n_nvme, d))
        self.nvme_film_b = nn.Parameter(torch.zeros(self.n_nvme, d))
        self.p_out_nvme = nn.Linear(d, HIDDEN_SIZE, bias=False)
        nn.init.zeros_(self.p_out_nvme.weight)
        self.q_res_nvme = nn.Parameter(torch.zeros(self.n_nvme, NUM_EXPERTS, d))
        self.q_res_nvme_b = nn.Parameter(torch.zeros(self.n_nvme, NUM_EXPERTS))
        self.gamma_nvme = nn.Parameter(torch.ones(self.n_nvme))
        self.cal_a_nvme = nn.Parameter(torch.full((self.n_nvme,), 3.0))
        self.cal_b_nvme = nn.Parameter(torch.full((self.n_nvme,), -2.0))

    def step_layer(
        self,
        l: int,
        h_raw: torch.Tensor,
        h_norm: torch.Tensor,
        ids: torch.Tensor,
        w: torch.Tensor,
        w_rd: torch.Tensor,
        h_scale_l: torch.Tensor,
        h_scale_td: torch.Tensor,
        s_prev: torch.Tensor | None,
        k_hist: list[torch.Tensor],
        v_hist: list[torch.Tensor],
        w_rn: torch.Tensor | None = None,
    ) -> dict[str, Any]:
        u = self.shared_p_in(h_norm) + F.linear(F.linear(h_norm, self.lora_in_A[l]), self.lora_in_B[l]) + self.p_in_b[l]
        e_sum = (self.e_emb[l][ids] * w.unsqueeze(-1)).sum(dim=1)
        u = u + self.e_up(e_sum)

        if s_prev is None:
            s_new = u
        else:
            sn = self.gru_norm_s(s_prev)
            un = self.gru_norm_u(u)
            cat = torch.cat([sn, un], dim=-1)
            z = torch.sigmoid(self.gru_gate(cat))
            r = torch.sigmoid(self.gru_reset(cat))
            cand = F.silu(self.gru_cand(torch.cat([r * sn, un], dim=-1)))
            s_new = (1.0 - z) * s_prev + z * cand

        s_in, k_new, v_new = self.depth_attn(s_new, k_hist, v_hist)
        feat = s_in
        for bi, blk in enumerate(self.shared_blocks):
            feat = blk(feat, self.layer_film_g[l, bi], self.layer_film_b[l, bi])

        dh_d = self.p_out_dma(feat) + self.p_out_dma_bias[l]
        hd_hat_n = self.gamma_dma[l] * (h_raw / h_scale_td) + dh_d
        lg_d = ((hd_hat_n * h_scale_td) @ w_rd.T) + F.linear(feat, self.q_res_dma[l], self.q_res_dma_b[l])

        out: dict[str, Any] = {"lg_d": lg_d, "hd_hat_n": hd_hat_n, "s_new": s_new, "k_new": k_new, "v_new": v_new}
        if w_rn is not None and l < self.n_nvme:
            feat4 = self.nvme_block(feat, self.nvme_film_g[l], self.nvme_film_b[l])
            dh_n = self.p_out_nvme(feat4)
            hn_hat_n = self.gamma_nvme[l] * h_norm + dh_n
            lg_n = (self.gamma_nvme[l] * (h_raw @ w_rn.T)) + ((dh_n * h_scale_l) @ w_rn.T) + F.linear(feat4, self.q_res_nvme[l], self.q_res_nvme_b[l])
            out["lg_n"] = lg_n
            out["hn_hat_n"] = hn_hat_n
        return out


class Qwen38EmbedReshaper(nn.Module):
    def __init__(self, r: int = 256, dropout: float = 0.05) -> None:
        super().__init__()
        self.fc1 = nn.Linear(HIDDEN_SIZE, r, bias=True)
        self.fc2 = nn.Linear(r, NUM_EXPERTS, bias=True)
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)
        self.drop = nn.Dropout(dropout)
        self.gamma = nn.Parameter(torch.tensor(1.0))
        self.cal_alpha = nn.Parameter(torch.tensor(3.0))
        self.cal_beta = nn.Parameter(torch.tensor(-2.0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.drop(F.silu(self.fc1(x))))


def capture_qwen38_all_layers(
    snapshot: Path,
    device: torch.device,
    n_train: int,
    n_ood: int,
) -> tuple[
    torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
    torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
    torch.Tensor, torch.Tensor,
]:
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

    tokenizer = AutoTokenizer.from_pretrained(snapshot, trust_remote_code=True)
    items = _load_stratified_corpus(tokenizer)
    train_items, ood_items, _ = _split_items(items)

    manifest = inspect_qwen38_checkpoint(snapshot)
    t0 = time.monotonic()
    weights = ModelWeights.load(manifest, device)
    router_w = torch.stack([weights.layers[l].moe.router for l in range(NUM_LAYERS)], dim=0).float().cpu().contiguous()
    embed_w_cpu = weights.tree.model.language_model.embed_tokens.weight.detach().to(dtype=torch.bfloat16, device="cpu").clone()
    print(f"[qwen38] loaded weights in {time.monotonic() - t0:.1f}s", flush=True)

    table = PLETable.load(manifest, device, tokens=PREFILL_CHUNK)
    ple_stager = MmapPLEStager(table, max_tokens=PREFILL_CHUNK, device=device)
    pool = HybridStatePool.allocate(MAX_SLOTS + 2, device, speculative_tokens=0, world_size=1)
    requests = DeviceRequestState.allocate(device, capacity=MAX_SLOTS)
    inputs = DecoderInputs.allocate(device, context=CONTEXT_CAPACITY, tokens=PREFILL_CHUNK, capacity=MAX_SLOTS)
    inputs.request_state_rows[0].fill_(1)
    inputs.page_tables[0].copy_(torch.arange(0, PAGES_PER_SLOT, dtype=torch.int32, device=device))

    frame = torch.zeros(1, dtype=torch.int32, device=device)
    sequence = torch.zeros(1, dtype=torch.int64, device=device)
    table.sequence = sequence
    table.timings = ReadinessTimings.allocate(frame, 1)
    completion = CompletionOutputs.allocate((2, MAX_SLOTS, VECTOR_TOKENS_FIELD + 1), device=device)
    rotary = RotaryTables.allocate(weights.tree.config.text_config, CONTEXT_CAPACITY, device)
    cache = {idx: QSAState.allocate(pages=TOTAL_KV_PAGES, slots=MAX_SLOTS + 1, device=device, draft_tokens=0, kv_heads=2)
             for idx in range(3, NUM_LAYERS, 4)}
    scratch = DecoderScratch.allocate(PREFILL_CHUNK, device, sample_rows=MAX_SLOTS, world_size=1)
    workspaces = ScratchArena(device, overlap=False)

    with b12x_autotune_effort("off"):
        session = preparation_session(
            compile_workers=16, autotune_effort="off", device=device, checkpoint=REVISION,
            namespace={"config": manifest.metadata_sha256["config.json"], "headers": manifest.headers_sha256, "world_size": 1, "qwen38_shadow": True},
        )
        session.__enter__()
        dec_state = PreparedDecoderState(inputs, requests, pool, tokens=PREFILL_CHUNK, rows=1, mode="prefill", maintain_draft_state=False)
        decoder = PreparedDecoder(
            weights, scratch.rows(PREFILL_CHUNK, 1), dec_state, cache, rotary, table, workspaces,
            completion, frame, sequence, session=session, name="prefill1024", max_cache_pages=TOTAL_KV_PAGES,
            verification=True, sample=True,
        )
        decoder.functional(session=session)
        decoder.release_outputs()
        session.register_scratch(workspaces)
        session.tune(show_progress=False)
        workspaces.release_preparation()
    del scratch, workspaces

    cur_n = [0]
    chunk_h: dict[int, torch.Tensor] = {}
    chunk_ids: dict[int, torch.Tensor] = {}
    chunk_w: dict[int, torch.Tensor] = {}
    chunk_lg: dict[int, torch.Tensor] = {}

    orig_pub = decoder.ple.embedding_lookup.publish
    def hooked_pub(metadata=None):
        orig_pub(metadata)
        ple_stager.stage(decoder.ple.embedding_lookup, metadata)
    decoder.ple.embedding_lookup.publish = hooked_pub

    for l_idx, (_, _, _, moe) in enumerate(decoder.layers):
        orig_p, orig_r = moe.router_projection, moe.routing
        def mk(idx, pf, rf):
            def hp(src, *a, **kw):
                n = cur_n[0]
                if n > 0:
                    chunk_h[idx] = src[:n].clone()
                lg = pf(src, *a, **kw)
                if n > 0:
                    chunk_lg[idx] = lg[:n].clone()
                return lg
            def hr(lg, *a, **kw):
                rt = rf(lg, *a, **kw)
                n = cur_n[0]
                if n > 0:
                    chunk_ids[idx] = rt.ids[:n].clone()
                    chunk_w[idx] = rt.weights[:n].clone()
                return rt
            return hp, hr
        moe.router_projection, moe.routing = mk(l_idx, orig_p, orig_r)

    def _run_capture(src_items, n_cap: int, label: str):
        h_cpu = torch.empty((NUM_LAYERS, n_cap, HIDDEN_SIZE), dtype=torch.bfloat16)
        lg_cpu = torch.empty((NUM_LAYERS, n_cap, NUM_EXPERTS), dtype=torch.float16)
        ids_cpu = torch.empty((NUM_LAYERS, n_cap, TOP_K), dtype=torch.int16)
        w_cpu = torch.empty((NUM_LAYERS, n_cap, TOP_K), dtype=torch.float16)
        tok_cpu = torch.empty((n_cap,), dtype=torch.int32)
        cursor = 0
        gen_id = 1 if label == "train" else 50000
        seq_no = 1 if label == "train" else 50000
        t_c = time.monotonic()
        with torch.no_grad():
            for item in src_items:
                if cursor >= n_cap:
                    break
                toks = tokenizer.encode(item.text, add_special_tokens=False)[: CONTEXT_CAPACITY - 512]
                if len(toks) < 64:
                    continue
                pool.backing[1].zero_()
                for q in cache.values():
                    q.main_k_cache[:PAGES_PER_SLOT].zero_()
                    q.main_v_cache[:PAGES_PER_SLOT].zero_()
                    q.compressed_k_cache[:PAGES_PER_SLOT].zero_()
                    q.raw_k_ring[1].zero_()
                    q.raw_logical_positions[1].fill_(-1)
                    q.raw_rope_positions[1].fill_(-1)
                    q.raw_interval_start_positions[1].fill_(-1)
                gen_id += 1
                adm = RequestAdmission(generation=gen_id, seed=1, max_new_tokens=16, temperature=0.7, top_p=0.95, top_k=20, eos_token_ids=EOS_TOKEN_IDS)
                requests.admit(0, adm, toks, consumed_tokens=0, ple_history=(PAD_TOKEN_ID, PAD_TOKEN_ID))
                off = 0
                while off < len(toks) and cursor < n_cap:
                    ch = toks[off : off + PREFILL_CHUNK]
                    clen = len(ch)
                    take = min(clen, n_cap - cursor)
                    before = int(requests.consumed_tokens[0].item())
                    seq_no += 1
                    frame.fill_(seq_no % 2)
                    sequence.fill_(seq_no)
                    inputs.row_slot_ids.fill_(-1); inputs.row_slot_ids[0] = 0
                    inputs.row_generations.zero_(); inputs.row_generations[0] = gen_id
                    inputs.live_rows.fill_(1)
                    inputs.query_lengths.zero_(); inputs.query_lengths[0] = clen
                    inputs.sample_enabled.zero_()
                    inputs.token_ids.fill_(PAD_TOKEN_ID)
                    inputs.token_ids[:clen].copy_(torch.tensor(ch, dtype=torch.int64, device=device))
                    pos = torch.arange(before, before + clen, dtype=torch.int64, device=device)
                    inputs.prefill_positions.zero_()
                    inputs.prefill_positions[:clen].copy_(pos[:, None].expand(-1, 3))

                    cur_n[0] = take
                    runtime = decoder.state.begin_runtime()
                    decoder(runtime)

                    s, e = cursor, cursor + take
                    for l in range(NUM_LAYERS):
                        h_cpu[l, s:e].copy_(chunk_h[l], non_blocking=False)
                        lg_cpu[l, s:e].copy_(chunk_lg[l].to(torch.float16), non_blocking=False)
                        ids_cpu[l, s:e].copy_(chunk_ids[l].to(torch.int16), non_blocking=False)
                        w_cpu[l, s:e].copy_(chunk_w[l].to(torch.float16), non_blocking=False)
                    tok_cpu[s:e] = torch.tensor(ch[:take], dtype=torch.int32)
                    cursor = e
                    off += clen
                if cursor % 65536 < len(toks):
                    dt = time.monotonic() - t_c
                    print(f"[qwen38 {label}] captured {cursor}/{n_cap} ({cursor/max(dt,1e-3):.0f} tok/s)", flush=True)
        print(f"[qwen38 {label}] done: {cursor} tokens in {time.monotonic() - t_c:.1f}s", flush=True)
        return h_cpu[:, :cursor], lg_cpu[:, :cursor], ids_cpu[:, :cursor], w_cpu[:, :cursor], tok_cpu[:cursor]

    tr = _run_capture(train_items, n_train, "train")
    ood = _run_capture(ood_items, n_ood, "ood")

    ple_stager.close()
    session.__exit__(None, None, None)
    del decoder, weights, pool, cache, rotary, table, chunk_h, chunk_ids, chunk_w, chunk_lg
    torch.cuda.empty_cache()
    return (*tr, *ood, router_w, embed_w_cpu)


def _rms_norm_f32(x: torch.Tensor, nw_bf16: torch.Tensor) -> torch.Tensor:
    return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + 1e-5) * nw_bf16.float()


@torch.no_grad()
def _infer_folded_bf16(
    exported: dict[str, torch.Tensor],
    inv_hs: list[float],
    gd_list: list[float],
    gn_list: list[float],
    h_ood: torch.Tensor,
    ids_ood: torch.Tensor,
    w_ood: torch.Tensor,
    rw_bf16: torch.Tensor,
) -> tuple[dict[int, torch.Tensor], dict[int, torch.Tensor]]:
    device = rw_bf16.device
    sh_pin = exported["shared.p_in"].to(device)
    sh_eup = exported["shared.e_up"].to(device)
    gru_ns = exported["shared.gru_ns"].to(device)
    gru_nu = exported["shared.gru_nu"].to(device)
    gru_gz_w, gru_gz_b = exported["shared.gru_gz_w"].to(device), exported["shared.gru_gz_b"].to(device)
    gru_gr_w, gru_gr_b = exported["shared.gru_gr_w"].to(device), exported["shared.gru_gr_b"].to(device)
    gru_gc_w, gru_gc_b = exported["shared.gru_gc_w"].to(device), exported["shared.gru_gc_b"].to(device)
    da_nw, da_qw = exported["shared.da_nw"].to(device), exported["shared.da_qw"].to(device)
    da_kvw, da_ow = exported["shared.da_kvw"].to(device), exported["shared.da_ow"].to(device)
    blocks = [tuple(exported[f"shared.b{bi}.{s}"].to(device) for s in ("nw", "gw", "gb", "uw", "ub", "dw")) for bi in range(4)]
    nv_blk = tuple(exported[f"shared.nv.{s}"].to(device) for s in ("nw", "gw", "gb", "uw", "ub", "dw"))

    s_state: torch.Tensor | None = None
    k_hist: list[torch.Tensor] = []
    v_hist: list[torch.Tensor] = []
    sc_dma: dict[int, torch.Tensor] = {}
    sc_nvme: dict[int, torch.Tensor] = {}

    for l in range(NUM_LAYERS - 1):
        td = _dma_tgt(l)
        hf = h_ood[l].to(device).float()
        ids = ids_ood[l].to(device).long()
        w = w_ood[l].to(device).float()

        lora_a = exported[f"L{l}.lora_a"].to(device)
        lora_b = exported[f"L{l}.lora_b"].to(device)
        p_in_b = exported[f"L{l}.p_in_b"].to(device)
        e_emb = exported[f"L{l}.e_emb"].to(device)
        film_g = exported[f"L{l}.film_g"].to(device)
        film_b = exported[f"L{l}.film_b"].to(device)
        q_dma_w = exported[f"L{l}.q_dma_w"].to(device)
        q_dma_b = exported[f"L{l}.q_dma_b"].to(device)

        u = inv_hs[l] * (hf @ sh_pin.float().T) + ((hf @ lora_a.float().T) @ lora_b.float().T) + (((e_emb.float()[ids] * w.unsqueeze(-1)).sum(dim=1)) @ sh_eup.float().T) + p_in_b.float()
        if l == 0 or s_state is None:
            s_state = u
        else:
            sn = _rms_norm_f32(s_state, gru_ns)
            un = _rms_norm_f32(u, gru_nu)
            cat = torch.cat([sn, un], dim=-1)
            z = torch.sigmoid(cat @ gru_gz_w.float().T + gru_gz_b.float())
            r = torch.sigmoid(cat @ gru_gr_w.float().T + gru_gr_b.float())
            cand = F.silu(torch.cat([r * sn, un], dim=-1) @ gru_gc_w.float().T + gru_gc_b.float())
            s_state = (1.0 - z) * s_state + z * cand

        B = s_state.shape[0]
        xn = _rms_norm_f32(s_state, da_nw)
        q = (xn @ da_qw.float().T).reshape(B, 1, 4, 64).transpose(1, 2)
        kv = (xn @ da_kvw.float().T).reshape(B, 1, 2, 4, 64)
        k_hist.append(kv[:, :, 0].transpose(1, 2))
        v_hist.append(kv[:, :, 1].transpose(1, 2))
        attn = F.scaled_dot_product_attention(q, torch.cat(k_hist, dim=2), torch.cat(v_hist, dim=2)).transpose(1, 2).reshape(B, 256)
        cur = s_state + (attn @ da_ow.float().T)

        for bi, (nw, gw, gb, uw, ub, dw) in enumerate(blocks):
            cn = _rms_norm_f32(cur, nw) * (1.0 + film_g[bi].float()) + film_b[bi].float()
            cur = cur + (F.silu(cn @ gw.float().T + gb.float()) * (cn @ uw.float().T + ub.float())) @ dw.float().T

        fd = cur.to(torch.bfloat16)
        sc_dma[l] = gd_list[l] * (hf @ rw_bf16[td].float().T) + (fd.float() @ q_dma_w.float().T) + q_dma_b.float()

        if l < NUM_LAYERS - 4:
            nw, gw, gb, uw, ub, dw = nv_blk
            nv_fg, nv_fb = exported[f"L{l}.nv_film_g"].to(device), exported[f"L{l}.nv_film_b"].to(device)
            cn = _rms_norm_f32(cur, nw) * (1.0 + nv_fg.float()) + nv_fb.float()
            fn = (cur + (F.silu(cn @ gw.float().T + gb.float()) * (cn @ uw.float().T + ub.float())) @ dw.float().T).to(torch.bfloat16)
            sc_nvme[l] = gn_list[l] * (hf @ rw_bf16[l + 4].float().T) + (fn.float() @ exported[f"L{l}.q_nvme_w"].to(device).float().T) + exported[f"L{l}.q_nvme_b"].to(device).float()

    return sc_dma, sc_nvme


def main() -> None:
    p = argparse.ArgumentParser(description="Train and export Qwen3.8 ShadowRecurDepthAttn predictor.")
    p.add_argument("--snapshot", type=Path, default=DEFAULT_SNAPSHOT)
    p.add_argument("--output-dir", type=Path, default=DEFAULT_OUT_DIR)
    p.add_argument("--n-train", type=int, default=262144)
    p.add_argument("--n-ood", type=int, default=16384)
    p.add_argument("--d", type=int, default=512)
    p.add_argument("--epochs", type=int, default=20)
    args = p.parse_args()

    device = torch.device("cuda:0")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    (
        h_tr_cpu, lg_tr_cpu, ids_tr_cpu, w_tr_cpu, tok_tr_cpu,
        h_ood_cpu, lg_ood_cpu, ids_ood_cpu, w_ood_cpu, tok_ood_cpu,
        rw_cpu, embed_w_cpu,
    ) = capture_qwen38_all_layers(args.snapshot, device, args.n_train, args.n_ood)

    rw = rw_cpu.to(device)
    rw_bf16 = rw.to(torch.bfloat16)

    # Load existing Qwen3.8 knapsack allocation & priority order
    old_st = load_file(str(DEFAULT_KNAP_SAFETENSORS))
    layer_w = old_st["knapsack.layer_weights"].float().contiguous()
    prio = old_st["knapsack.priority_order"].to(torch.int32).contiguous()
    prio_np = prio.numpy()
    knap_prof = json.loads(DEFAULT_KNAP_PROFILE.read_text()) if DEFAULT_KNAP_PROFILE.exists() else {}
    # Approximate 30% VRAM resident mask per layer for miss-weighted loss & PR-AUC evaluation
    vmasks = []
    miss_masks_gpu = []
    alloc_list = knap_prof.get("alloc_25pct") or knap_prof.get("alloc_30pct") or [int(round(NUM_EXPERTS * 0.30))] * NUM_LAYERS
    for l in range(NUM_LAYERS):
        m = np.zeros(NUM_EXPERTS, dtype=bool)
        m[prio_np[l, : int(alloc_list[l])]] = True
        vmasks.append(m)
        miss_masks_gpu.append(torch.from_numpy(~m).to(device))

    N_TR = h_tr_cpu.shape[1]
    N_OOD = h_ood_cpu.shape[1]
    n_val = N_OOD // 2
    h_val = h_ood_cpu[:, :n_val].to(device)
    ids_val = ids_ood_cpu[:, :n_val].long().to(device)
    w_val = w_ood_cpu[:, :n_val].to(torch.bfloat16).to(device)
    h_test = h_ood_cpu[:, n_val:].to(device)
    ids_test = ids_ood_cpu[:, n_val:].long().to(device)
    w_test = w_ood_cpu[:, n_val:].to(torch.bfloat16).to(device)

    h_scales = [h_tr_cpu[l, :16384].float().pow(2).mean().sqrt().clamp(min=1e-4).to(device) for l in range(NUM_LAYERS)]
    lg_stds = [lg_tr_cpu[l, :16384].float().std().clamp(min=0.1).to(device) for l in range(NUM_LAYERS)]

    model = Qwen38ShadowRecur(d=args.d, n_blocks=4, r_in=128, e_dim=128, dropout=0.05).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[qwen38] Qwen38ShadowRecur d={args.d}: {n_params/1e6:.1f}M params (unfolded)", flush=True)

    # Stream 2 chunks of 131072 tokens to GPU (fits cleanly in ~42 GiB VRAM on RTX PRO 6000!)
    chunk_sz = min(131072, N_TR)
    n_chunks = (N_TR + chunk_sz - 1) // chunk_sz
    sh_h = torch.empty((NUM_LAYERS, chunk_sz, HIDDEN_SIZE), dtype=torch.bfloat16, device=device)
    sh_lg = torch.empty((NUM_LAYERS, chunk_sz, NUM_EXPERTS), dtype=torch.float16, device=device)
    sh_ids = torch.empty((NUM_LAYERS, chunk_sz, TOP_K), dtype=torch.int16, device=device)
    sh_w = torch.empty((NUM_LAYERS, chunk_sz, TOP_K), dtype=torch.float16, device=device)

    opt = torch.optim.AdamW(model.parameters(), lr=1.4e-3, weight_decay=1.5e-2)
    bs = 1024
    steps_per_ep = sum((min(chunk_sz, N_TR - c * chunk_sz) + bs - 1) // bs for c in range(n_chunks))
    tot_steps = args.epochs * steps_per_ep
    warm = max(1, int(0.05 * tot_steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda st: (st + 1) / warm if st < warm else 0.04 + 0.96 * 0.5 * (1.0 + math.cos(math.pi * (st - warm) / max(1, tot_steps - warm))),
    )
    gen = torch.Generator(device=device).manual_seed(2026)

    def _eval_split(h_sp, ids_sp, w_sp):
        pd: dict[int, torch.Tensor] = {}
        pn: dict[int, torch.Tensor] = {}
        s_prev = None
        k_hist: list[torch.Tensor] = []
        v_hist: list[torch.Tensor] = []
        for l in range(NUM_LAYERS - 1):
            td = _dma_tgt(l)
            hr = h_sp[l].float()
            hn = hr / h_scales[l]
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                out = model.step_layer(
                    l, hr, hn, ids_sp[l], w_sp[l].float(),
                    rw[td], h_scales[l], h_scales[td],
                    s_prev, k_hist, v_hist,
                    w_rn=rw[l + 4] if l < NUM_LAYERS - 4 else None,
                )
            s_prev = out["s_new"]
            k_hist.append(out["k_new"])
            v_hist.append(out["v_new"])
            pd[l] = out["lg_d"].float()
            if "lg_n" in out:
                pn[l] = out["lg_n"].float()
        return pd, pn

    t_tr = time.monotonic()
    best_val = -1.0
    best_ep = 0
    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    bptt_len = 8

    for ep in range(1, args.epochs + 1):
        model.train()
        for ci in range(n_chunks):
            c0 = ci * chunk_sz
            cn = min(chunk_sz, N_TR - c0)
            sh_h[:, :cn].copy_(h_tr_cpu[:, c0 : c0 + cn], non_blocking=True)
            sh_lg[:, :cn].copy_(lg_tr_cpu[:, c0 : c0 + cn], non_blocking=True)
            sh_ids[:, :cn].copy_(ids_tr_cpu[:, c0 : c0 + cn], non_blocking=True)
            sh_w[:, :cn].copy_(w_tr_cpu[:, c0 : c0 + cn], non_blocking=True)
            torch.cuda.synchronize(device)

            perm = torch.randperm(cn, generator=gen, device=device)
            for s in range(0, cn, bs):
                idx = perm[s : s + bs]
                opt.zero_grad(set_to_none=True)
                s_prev = None
                k_hist: list[torch.Tensor] = []
                v_hist: list[torch.Tensor] = []
                tot_loss = torch.zeros((), device=device)
                n_src = NUM_LAYERS - 1
                for l in range(n_src):
                    if s_prev is not None and (l % bptt_len == 0):
                        s_prev = s_prev.detach()
                        k_hist = [t.detach() for t in k_hist]
                        v_hist = [t.detach() for t in v_hist]
                    td = _dma_tgt(l)
                    hr = sh_h[l, idx].float()
                    hn = hr / h_scales[l]
                    with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                        out = model.step_layer(
                            l, hr, hn, sh_ids[l, idx].long(), sh_w[l, idx].float(),
                            rw[td], h_scales[l], h_scales[td],
                            s_prev, k_hist, v_hist,
                            w_rn=rw[l + 4] if l < NUM_LAYERS - 4 else None,
                        )
                    s_prev = out["s_new"]
                    k_hist.append(out["k_new"])
                    v_hist.append(out["v_new"])

                    hd_true_n = sh_h[td, idx].float() / h_scales[td]
                    loss_l = compute_softmax_margin_loss(
                        out["lg_d"].float(), sh_lg[td, idx].float(), sh_ids[td, idx].long(),
                        lg_stds[td], model.cal_a_dma[l], model.cal_b_dma[l], miss_masks_gpu[td],
                    )
                    loss_l = loss_l + 0.5 * (
                        F.mse_loss(out["hd_hat_n"].float(), hd_true_n)
                        + (1.0 - F.cosine_similarity(out["hd_hat_n"].float(), hd_true_n, dim=-1).mean())
                    )
                    if "lg_n" in out and l < NUM_LAYERS - 4:
                        hn_true_n = sh_h[l + 4, idx].float() / h_scales[l]
                        l4 = compute_softmax_margin_loss(
                            out["lg_n"].float(), sh_lg[l + 4, idx].float(), sh_ids[l + 4, idx].long(),
                            lg_stds[l + 4], model.cal_a_nvme[l], model.cal_b_nvme[l], miss_masks_gpu[l + 4],
                        )
                        lh4 = F.mse_loss(out["hn_hat_n"].float(), hn_true_n) + (
                            1.0 - F.cosine_similarity(out["hn_hat_n"].float(), hn_true_n, dim=-1).mean()
                        )
                        loss_l = loss_l + 0.6 * l4 + 0.25 * lh4

                    tot_loss = tot_loss + loss_l
                    if (l + 1) % bptt_len == 0 or l == n_src - 1:
                        (tot_loss / float(n_src)).backward()
                        tot_loss = torch.zeros((), device=device)

                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
                sched.step()

        if ep % 2 == 0 or ep == args.epochs:
            model.eval()
            with torch.no_grad():
                vd, vn = _eval_split(h_val, ids_val, w_val)
                r16_d = [
                    float((torch.topk(vd[l], 16, dim=-1).indices.unsqueeze(-1) == ids_val[_dma_tgt(l)].unsqueeze(1)).any(dim=1).float().sum(-1).mean().item() / TOP_K)
                    for l in range(NUM_LAYERS - 1)
                ]
                r16_n = [
                    float((torch.topk(vn[l], 16, dim=-1).indices.unsqueeze(-1) == ids_val[l + 4].unsqueeze(1)).any(dim=1).float().sum(-1).mean().item() / TOP_K)
                    for l in range(NUM_LAYERS - 4)
                ]
                sc = 0.75 * float(np.mean(r16_d)) + 0.25 * float(np.mean(r16_n))
                if sc > best_val:
                    best_val = sc
                    best_ep = ep
                    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
                print(
                    f"[qwen38] ep={ep:2d}/{args.epochs} ({time.monotonic()-t_tr:5.1f}s) "
                    f"val_47L_k2_m16={100*np.mean(r16_d):.2f}% val_44L_k4_m16={100*np.mean(r16_n):.2f}% (best@ep{best_ep})",
                    flush=True,
                )

    del sh_h, sh_lg, sh_ids, sh_w
    torch.cuda.empty_cache()

    # Algebraically fold into BF16 safetensors
    sd = {k: v.cpu() for k, v in best_state.items()}
    hs_f = [float(x.item()) for x in h_scales]
    inv_hs = [1.0 / s for s in hs_f]
    gd_list = [float(sd["gamma_dma"][l].item()) for l in range(NUM_LAYERS - 1)]
    gn_list = [float(sd["gamma_nvme"][l].item()) if l < NUM_LAYERS - 4 else 1.0 for l in range(NUM_LAYERS - 1)]

    exported: dict[str, torch.Tensor] = {
        "shared.p_in": sd["shared_p_in.weight"].to(torch.bfloat16).contiguous(),
        "shared.e_up": sd["e_up.weight"].to(torch.bfloat16).contiguous(),
        "shared.gru_ns": sd["gru_norm_s.weight"].to(torch.bfloat16).contiguous(),
        "shared.gru_nu": sd["gru_norm_u.weight"].to(torch.bfloat16).contiguous(),
        "shared.gru_gz_w": sd["gru_gate.weight"].to(torch.bfloat16).contiguous(),
        "shared.gru_gz_b": sd["gru_gate.bias"].to(torch.bfloat16).contiguous(),
        "shared.gru_gr_w": sd["gru_reset.weight"].to(torch.bfloat16).contiguous(),
        "shared.gru_gr_b": sd["gru_reset.bias"].to(torch.bfloat16).contiguous(),
        "shared.gru_gc_w": sd["gru_cand.weight"].to(torch.bfloat16).contiguous(),
        "shared.gru_gc_b": sd["gru_cand.bias"].to(torch.bfloat16).contiguous(),
        "shared.da_nw": sd["depth_attn.norm.weight"].to(torch.bfloat16).contiguous(),
        "shared.da_qw": sd["depth_attn.q_proj.weight"].to(torch.bfloat16).contiguous(),
        "shared.da_kvw": sd["depth_attn.kv_proj.weight"].to(torch.bfloat16).contiguous(),
        "shared.da_ow": sd["depth_attn.out_proj.weight"].to(torch.bfloat16).contiguous(),
    }
    for bi in range(4):
        exported[f"shared.b{bi}.nw"] = sd[f"shared_blocks.{bi}.norm.weight"].to(torch.bfloat16).contiguous()
        exported[f"shared.b{bi}.gw"] = sd[f"shared_blocks.{bi}.g.weight"].to(torch.bfloat16).contiguous()
        exported[f"shared.b{bi}.gb"] = sd[f"shared_blocks.{bi}.g.bias"].to(torch.bfloat16).contiguous()
        exported[f"shared.b{bi}.uw"] = sd[f"shared_blocks.{bi}.u.weight"].to(torch.bfloat16).contiguous()
        exported[f"shared.b{bi}.ub"] = sd[f"shared_blocks.{bi}.u.bias"].to(torch.bfloat16).contiguous()
        exported[f"shared.b{bi}.dw"] = sd[f"shared_blocks.{bi}.down.weight"].to(torch.bfloat16).contiguous()
    exported["shared.nv.nw"] = sd["nvme_block.norm.weight"].to(torch.bfloat16).contiguous()
    exported["shared.nv.gw"] = sd["nvme_block.g.weight"].to(torch.bfloat16).contiguous()
    exported["shared.nv.gb"] = sd["nvme_block.g.bias"].to(torch.bfloat16).contiguous()
    exported["shared.nv.uw"] = sd["nvme_block.u.weight"].to(torch.bfloat16).contiguous()
    exported["shared.nv.ub"] = sd["nvme_block.u.bias"].to(torch.bfloat16).contiguous()
    exported["shared.nv.dw"] = sd["nvme_block.down.weight"].to(torch.bfloat16).contiguous()

    p_out_d_w = sd["p_out_dma.weight"].to(device=device, dtype=torch.float32)
    p_out_d_b = sd["p_out_dma_bias"].to(device=device, dtype=torch.float32)
    p_out_n_w = sd["p_out_nvme.weight"].to(device=device, dtype=torch.float32)

    for l in range(NUM_LAYERS - 1):
        td = _dma_tgt(l)
        exported[f"L{l}.lora_a"] = (sd["lora_in_A"][l].float() * inv_hs[l]).to(torch.bfloat16).contiguous()
        exported[f"L{l}.lora_b"] = sd["lora_in_B"][l].to(torch.bfloat16).contiguous()
        exported[f"L{l}.p_in_b"] = sd["p_in_b"][l].to(torch.bfloat16).contiguous()
        exported[f"L{l}.e_emb"] = sd["e_emb"][l].to(torch.bfloat16).contiguous()
        exported[f"L{l}.film_g"] = sd["layer_film_g"][l].to(torch.bfloat16).contiguous()
        exported[f"L{l}.film_b"] = sd["layer_film_b"][l].to(torch.bfloat16).contiguous()

        qd_w = hs_f[td] * (rw[td] @ p_out_d_w) + sd["q_res_dma"][l].to(device=device, dtype=torch.float32)
        qd_b = hs_f[td] * (p_out_d_b[l] @ rw[td].T) + sd["q_res_dma_b"][l].to(device=device, dtype=torch.float32)
        exported[f"L{l}.q_dma_w"] = qd_w.to(torch.bfloat16).cpu().contiguous()
        exported[f"L{l}.q_dma_b"] = qd_b.to(torch.bfloat16).cpu().contiguous()
        if l < NUM_LAYERS - 4:
            exported[f"L{l}.nv_film_g"] = sd["nvme_film_g"][l].to(torch.bfloat16).contiguous()
            exported[f"L{l}.nv_film_b"] = sd["nvme_film_b"][l].to(torch.bfloat16).contiguous()
            qn_w = hs_f[l] * (rw[l + 4] @ p_out_n_w) + sd["q_res_nvme"][l].to(device=device, dtype=torch.float32)
            exported[f"L{l}.q_nvme_w"] = qn_w.to(torch.bfloat16).cpu().contiguous()
            exported[f"L{l}.q_nvme_b"] = sd["q_res_nvme_b"][l].to(torch.bfloat16).contiguous()

    val_dma, val_nvme = _infer_folded_bf16(exported, inv_hs, gd_list, gn_list, h_val, ids_val, w_val, rw_bf16)
    tst_dma, tst_nvme = _infer_folded_bf16(exported, inv_hs, gd_list, gn_list, h_test, ids_test, w_test, rw_bf16)

    metrics: dict[str, Any] = {}
    reg_d: list[str] = []
    reg_n: list[str] = []
    for l in range(NUM_LAYERS - 1):
        td = _dma_tgt(l)
        with torch.no_grad():
            dir_v = h_val[l].float() @ rw_bf16[td].float().T
            dir_t = h_test[l].float() @ rw_bf16[td].float().T
            dir_dm = evaluate_qwen38_horizon(row_relative_margin(dir_v, TOP_K), ids_val[td], row_relative_margin(dir_t, TOP_K), ids_test[td], vmasks[td])

            vd_m = row_relative_margin(val_dma[l], TOP_K)
            td_m = row_relative_margin(tst_dma[l], TOP_K)
            cal_ad, cal_bd = _fit_calibration_platt(vd_m, ids_val[td])
            dm = evaluate_qwen38_horizon(vd_m, ids_val[td], td_m, ids_test[td], vmasks[td], alpha_beta=(cal_ad, cal_bd))
            if dm["miss_pr_auc"] + 1e-6 < dir_dm["miss_pr_auc"]:
                reg_d.append(f"L{l:02d}")

            if l < NUM_LAYERS - 4:
                dir_vn = h_val[l].float() @ rw_bf16[l + 4].float().T
                dir_tn = h_test[l].float() @ rw_bf16[l + 4].float().T
                dir_nm = evaluate_qwen38_horizon(row_relative_margin(dir_vn, TOP_K), ids_val[l + 4], row_relative_margin(dir_tn, TOP_K), ids_test[l + 4], vmasks[l + 4])
                vn_m = row_relative_margin(val_nvme[l], TOP_K)
                tn_m = row_relative_margin(tst_nvme[l], TOP_K)
                cal_an, cal_bn = _fit_calibration_platt(vn_m, ids_val[l + 4])
                nm = evaluate_qwen38_horizon(vn_m, ids_val[l + 4], tn_m, ids_test[l + 4], vmasks[l + 4], alpha_beta=(cal_an, cal_bn))
                if nm["miss_pr_auc"] + 1e-6 < dir_nm["miss_pr_auc"]:
                    reg_n.append(f"L{l:02d}")
            else:
                cal_an, cal_bn = 0.0, 0.0
                dir_nm = nm = None

        exported[f"L{l}.meta"] = torch.tensor([gd_list[l], gn_list[l], cal_ad, cal_bd, cal_an, cal_bn, inv_hs[l]], dtype=torch.float32)
        metrics[f"L{l:02d}"] = {"direct_dma": dir_dm, "dma": dm, "direct_nvme": dir_nm, "nvme": nm}

    lk = [f"L{l:02d}" for l in range(NUM_LAYERS - 1)]
    nk = [f"L{l:02d}" for l in range(NUM_LAYERS - 4)]
    print(
        f"\n[Folded BF16 Qwen3.8 ShadowRecur OOD test]\n"
        f"  DMA  k=2 (47L): m16 {100*np.mean([metrics[k]['direct_dma']['m16_rec'] for k in lk]):.2f}%->{100*np.mean([metrics[k]['dma']['m16_rec'] for k in lk]):.2f}% | "
        f"marPR {100*np.mean([metrics[k]['direct_dma']['miss_pr_auc'] for k in lk]):.2f}%->{100*np.mean([metrics[k]['dma']['miss_pr_auc'] for k in lk]):.2f}% | "
        f"W4@10%FP {100*np.mean([metrics[k]['direct_dma']['w4_cov_at_10pct_fp'] for k in lk]):.2f}%->{100*np.mean([metrics[k]['dma']['w4_cov_at_10pct_fp'] for k in lk]):.2f}% | reg={reg_d}\n"
        f"  NVMe k=4 (44L): m16 {100*np.mean([metrics[k]['direct_nvme']['m16_rec'] for k in nk]):.2f}%->{100*np.mean([metrics[k]['nvme']['m16_rec'] for k in nk]):.2f}% | "
        f"marPR {100*np.mean([metrics[k]['direct_nvme']['miss_pr_auc'] for k in nk]):.2f}%->{100*np.mean([metrics[k]['nvme']['miss_pr_auc'] for k in nk]):.2f}% | "
        f"W4@10%FP {100*np.mean([metrics[k]['direct_nvme']['w4_cov_at_10pct_fp'] for k in nk]):.2f}%->{100*np.mean([metrics[k]['nvme']['w4_cov_at_10pct_fp'] for k in nk]):.2f}% | reg={reg_n}",
        flush=True,
    )

    # Train 4 R=256 margin-calibrated Embed-Reshapers (L00..L03)
    emb_tr = embed_w_cpu[tok_tr_cpu.long()].to(device)
    emb_val = embed_w_cpu[tok_ood_cpu[:n_val].long()].to(device)
    emb_test = embed_w_cpu[tok_ood_cpu[n_val:].long()].to(device)
    e_scale = emb_tr[:32768].float().pow(2).mean().sqrt().clamp(min=1e-4)

    for el in (0, 1, 2, 3):
        t0 = time.monotonic()
        tlg = lg_tr_cpu[el].to(device)
        ttk = ids_tr_cpu[el].long().to(device)
        w_tgt = rw[el]
        enet = Qwen38EmbedReshaper(r=256, dropout=0.05).to(device)
        opt_e = torch.optim.AdamW(enet.parameters(), lr=2.0e-3, weight_decay=1.5e-2)
        ep_e = 24
        bs_e = 2048
        ts_e = ep_e * ((N_TR + bs_e - 1) // bs_e)
        wm_e = max(1, int(0.05 * ts_e))
        sch_e = torch.optim.lr_scheduler.LambdaLR(
            opt_e, lambda st: (st + 1) / wm_e if st < wm_e else 0.04 + 0.96 * 0.5 * (1.0 + math.cos(math.pi * (st - wm_e) / max(1, ts_e - wm_e))),
        )
        gen_e = torch.Generator(device=device).manual_seed(900 + el)
        best_ev = -1.0
        best_est = {k: v.detach().clone() for k, v in enet.state_dict().items()}
        for ep in range(1, ep_e + 1):
            enet.train()
            perm = torch.randperm(N_TR, generator=gen_e, device=device)
            for s in range(0, N_TR, bs_e):
                idx = perm[s : s + bs_e]
                eb = emb_tr[idx].float()
                opt_e.zero_grad(set_to_none=True)
                with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                    de = enet(eb / e_scale)
                loss = compute_softmax_margin_loss(
                    enet.gamma.float() * (eb @ w_tgt.T) + de.float(),
                    tlg[idx].float(), ttk[idx], lg_stds[el], enet.cal_alpha, enet.cal_beta, miss_masks_gpu[el],
                )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(enet.parameters(), 2.0)
                opt_e.step()
                sch_e.step()
            if ep % 4 == 0 or ep == ep_e:
                enet.eval()
                with torch.no_grad():
                    ev = enet.gamma.float() * (emb_val.float() @ w_tgt.T) + enet(emb_val.float() / e_scale).float()
                    r16 = float((torch.topk(ev, 16, dim=-1).indices.unsqueeze(-1) == ids_val[el].unsqueeze(1)).any(dim=1).float().sum(-1).mean().item() / TOP_K)
                    if r16 > best_ev:
                        best_ev = r16
                        best_est = {k: v.detach().clone() for k, v in enet.state_dict().items()}
        enet.load_state_dict(best_est)
        fc1_w = (enet.fc1.weight.detach().float() / e_scale).to(torch.bfloat16)
        fc1_b = enet.fc1.bias.detach().to(torch.bfloat16)
        fc2_w = enet.fc2.weight.detach().to(torch.bfloat16)
        fc2_b = enet.fc2.bias.detach().to(torch.bfloat16)
        ge = float(enet.gamma.detach().item())
        with torch.no_grad():
            def _re(et: torch.Tensor) -> torch.Tensor:
                fe = F.silu(et.float() @ fc1_w.float().T + fc1_b.float()).to(torch.bfloat16)
                return ge * (et.float() @ rw_bf16[el].float().T) + fe.float() @ fc2_w.float().T + fc2_b.float()
            ev_b = row_relative_margin(_re(emb_val), TOP_K)
            et_b = row_relative_margin(_re(emb_test), TOP_K)
            cal_a, cal_b = _fit_calibration_platt(ev_b, ids_val[el])
            em = evaluate_qwen38_horizon(ev_b, ids_val[el], et_b, ids_test[el], vmasks[el], alpha_beta=(cal_a, cal_b))
        exported[f"embed_L{el}.fc1_w"] = fc1_w.cpu().contiguous()
        exported[f"embed_L{el}.fc1_b"] = fc1_b.cpu().contiguous()
        exported[f"embed_L{el}.fc2_w"] = fc2_w.cpu().contiguous()
        exported[f"embed_L{el}.fc2_b"] = fc2_b.cpu().contiguous()
        exported[f"embed_L{el}.meta"] = torch.tensor([ge, cal_a, cal_b, float(TOP_K)], dtype=torch.float32)
        metrics[f"embed_L{el}"] = {"gamma": round(ge, 4), "pred": em}
        print(f"[qwen38 Embed-L{el}] ({time.monotonic()-t0:.1f}s) m16={100*em['m16_rec']:.2f}% marPR={100*em['miss_pr_auc']:.2f}% W4@10%FP={100*em['w4_cov_at_10pct_fp']:.2f}%", flush=True)

    exported["knapsack.layer_weights"] = layer_w
    exported["knapsack.priority_order"] = prio
    exported["predictor.k_dma"] = torch.tensor([K_DMA], dtype=torch.int32)
    exported["predictor.k_nvme"] = torch.tensor([K_NVME], dtype=torch.int32)

    out_path = args.output_dir / "qwen38_shadow_recur.safetensors"
    save_file(exported, str(out_path))
    (args.output_dir / "qwen38_v4_metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"Wrote {out_path} ({out_path.stat().st_size / (1 << 20):.1f} MiB, {len(exported)} tensors)", flush=True)


if __name__ == "__main__":
    main()
