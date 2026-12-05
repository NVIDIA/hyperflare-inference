# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Round B synthesis architectures for GLM-5.3-Flash-NVFP4 (all 41 layers, 43M transitions).

Combines the four winning mechanisms from Round A into unified whole-model architectures:
  1. Universal shared deep Pre-RMSNorm SwiGLU trunk (4L d=1024 or 6L d=1536) with
     per-layer FiLM modulation (trained across all 41 layers x 1M tokens).
  2. Continuous cross-layer recurrent state s_l (GRU across depth l=0..40) and optional
     depth-axis causal self-attention over all prior layer states [s_0, ..., s_l].
  3. Dense 4096-D hidden-state distillation (h_hat_{l+k} supervised by MSE + cosine,
     projected through frozen W_{router, l+k} + q_res, folding algebraically into Q_eff
     at zero extra inference cost!).
  4. True shared-weight unrolled multi-hop rollout (Hop-1 predicts h_hat_{l+1} and soft
     top-8 experts, then calls Layer l+1's OWN weights to predict l+2 with end-to-end
     gradients back into Hop-1!) alongside k=4 NVMe warm prediction.
  5. Row-relative top-8 margin BCE + hard-negative ranking objective and margin Platt
     calibration on held-out real autoregressive decode trajectories (val_dec -> test_dec).
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from scripts.expert_offload_sim.capture_glm53_traces import (
    HIDDEN_SIZE,
    NUM_EXPERTS,
    NUM_MOE_LAYERS,
    TOP_K,
)
from scripts.expert_offload_sim.shadow_recur_common import (
    RMSNorm,
    SwiGLUBlock,
    _fit_calibration_platt,
    compute_margin_loss,
    evaluate_horizon,
    row_relative_margin,
)

DEFAULT_DATA_DIR = Path("/data/flare-offload-research/traces/glm53_1m")
PROBE_LAYERS = (3, 16, 20, 31)


class DepthCausalAttention(nn.Module):
    """Lightweight 4-head causal self-attention across depth [s_0, ..., s_l] (in d_attn=256)."""

    def __init__(self, d: int, d_attn: int = 256, n_heads: int = 4, dropout: float = 0.05):
        super().__init__()
        self.d_attn = d_attn
        self.n_heads = n_heads
        self.head_dim = d_attn // n_heads
        self.norm = RMSNorm(d)
        self.q_proj = nn.Linear(d, d_attn, bias=False)
        self.kv_proj = nn.Linear(d, 2 * d_attn, bias=False)
        self.out_proj = nn.Linear(d_attn, d, bias=False)
        nn.init.zeros_(self.out_proj.weight)
        self.drop = nn.Dropout(dropout)

    def forward(
        self,
        s_cur: torch.Tensor,                      # [B, d]
        k_hist: list[torch.Tensor],               # list of [B, H, 1, hd]
        v_hist: list[torch.Tensor],               # list of [B, H, 1, hd]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B = s_cur.shape[0]
        xn = self.norm(s_cur)
        q = self.q_proj(xn).reshape(B, 1, self.n_heads, self.head_dim).transpose(1, 2)
        kv = self.kv_proj(xn).reshape(B, 1, 2, self.n_heads, self.head_dim)
        k_new = kv[:, :, 0].transpose(1, 2)  # [B, H, 1, hd]
        v_new = kv[:, :, 1].transpose(1, 2)
        k_all = torch.cat([*k_hist, k_new], dim=2)
        v_all = torch.cat([*v_hist, v_new], dim=2)
        out = F.scaled_dot_product_attention(q, k_all, v_all)  # [B, H, 1, hd]
        out = out.transpose(1, 2).reshape(B, self.d_attn)
        return s_cur + self.drop(self.out_proj(out)), k_new, v_new


class ShadowRecurrentSynthesizer(nn.Module):
    """Unified whole-model shadow predictor supporting all 6 Round B synthesis variants."""

    def __init__(
        self,
        *,
        d: int = 1024,
        n_blocks: int = 4,
        full_pin: bool = False,
        r_in: int = 256,
        use_depth_attn: bool = False,
        use_unroll_k2: bool = False,
        use_trihead: bool = False,
        use_exp_film: bool = False,
        dma_k: int = 1,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        self.d = d
        self.n_blocks = n_blocks
        self.full_pin = full_pin
        self.r_in = r_in
        self.use_depth_attn = use_depth_attn
        self.use_unroll_k2 = use_unroll_k2
        self.use_trihead = use_trihead
        self.use_exp_film = use_exp_film
        self.dma_k = dma_k
        self.n_src = NUM_MOE_LAYERS - 1  # 41 source layers (L00..L40)
        self.n_k2 = NUM_MOE_LAYERS - 2   # 40 k=2 source layers (L00..L39)
        self.n_nvme = NUM_MOE_LAYERS - 4  # 38 NVMe-capable source layers (L00..L37)

        # Input projection: either full-rank per-layer P_in[l] OR shared P_in + per-layer rank-r LoRA
        if full_pin:
            self.p_in_w = nn.Parameter(torch.randn(self.n_src, d, HIDDEN_SIZE) * (1.0 / math.sqrt(HIDDEN_SIZE)))
            self.shared_p_in = None
            self.lora_in_A = self.lora_in_B = None
        else:
            self.p_in_w = None
            self.shared_p_in = nn.Linear(HIDDEN_SIZE, d, bias=False)
            self.lora_in_A = nn.Parameter(torch.randn(self.n_src, r_in, HIDDEN_SIZE) * (0.5 / math.sqrt(HIDDEN_SIZE)))
            self.lora_in_B = nn.Parameter(torch.zeros(self.n_src, d, r_in))
        self.p_in_b = nn.Parameter(torch.zeros(self.n_src, d))

        # Compact per-layer expert embeddings (288 x 256 -> shared up-projection to d)
        self.e_emb = nn.Parameter(torch.randn(self.n_src, NUM_EXPERTS, 256) * 0.02)
        self.e_up = nn.Linear(256, d, bias=False)
        if use_exp_film:
            self.e_film_g = nn.Linear(256, d, bias=False)
            nn.init.zeros_(self.e_film_g.weight)
        else:
            self.e_film_g = None

        # Continuous cross-layer GRU cell
        self.gru_norm_s = RMSNorm(d)
        self.gru_norm_u = RMSNorm(d)
        self.gru_gate = nn.Linear(2 * d, d, bias=True)
        nn.init.constant_(self.gru_gate.bias, 1.0)
        self.gru_reset = nn.Linear(2 * d, d, bias=True)
        self.gru_cand = nn.Linear(2 * d, d, bias=True)

        # Optional depth-axis causal self-attention over all prior layer states
        self.depth_attn = DepthCausalAttention(d, d_attn=256, n_heads=4, dropout=dropout) if use_depth_attn else None

        # Universal shared deep Pre-RMSNorm SwiGLU trunk modulated by per-layer FiLM
        self.shared_blocks = nn.ModuleList([
            SwiGLUBlock(d, dropout=dropout, use_film=True) for _ in range(n_blocks)
        ])
        self.layer_film_g = nn.Parameter(torch.zeros(self.n_src, n_blocks, d))
        self.layer_film_b = nn.Parameter(torch.zeros(self.n_src, n_blocks, d))

        # Dense 4096-D hidden-state distillation projection (SHARED + per-layer low-rank, OR folded cleanly!)
        # Note: During inference, (W_router[l+1] @ P_out_shared) + q_res[l] folds into ONE [288, d] matrix Q_eff[l]!
        # Using a shared P_out_h1 [4096, d] + per-layer q_res_1 [41, 288, d] gives 4096-D supervision across all 41 layers
        # with ONLY 8 MiB training overhead AND 0 MiB extra runtime overhead!
        self.p_out_h1 = nn.Linear(d, HIDDEN_SIZE, bias=False)
        nn.init.zeros_(self.p_out_h1.weight)
        self.p_out_h1_bias = nn.Parameter(torch.zeros(self.n_src, HIDDEN_SIZE))
        self.q_res_1 = nn.Parameter(torch.zeros(self.n_src, NUM_EXPERTS, d))
        self.q_res_1_b = nn.Parameter(torch.zeros(self.n_src, NUM_EXPERTS))
        self.gamma_1 = nn.Parameter(torch.ones(self.n_src))
        self.cal_a1 = nn.Parameter(torch.full((self.n_src,), 3.0))
        self.cal_b1 = nn.Parameter(torch.full((self.n_src,), -2.0))

        # NVMe k=4 horizon: dedicated lightweight 1-block shared specialization + dense 4096-D distillation + per-layer Q_nvme!
        self.nvme_block = SwiGLUBlock(d, dropout=dropout, use_film=True)
        self.nvme_film_g = nn.Parameter(torch.zeros(self.n_nvme, d))
        self.nvme_film_b = nn.Parameter(torch.zeros(self.n_nvme, d))
        self.p_out_h4 = nn.Linear(d, HIDDEN_SIZE, bias=False)
        nn.init.zeros_(self.p_out_h4.weight)
        self.q_res_4 = nn.Parameter(torch.zeros(self.n_nvme, NUM_EXPERTS, d))
        self.q_res_4_b = nn.Parameter(torch.zeros(self.n_nvme, NUM_EXPERTS))
        self.gamma_4 = nn.Parameter(torch.ones(self.n_nvme))
        self.cal_a4 = nn.Parameter(torch.full((self.n_nvme,), 3.0))
        self.cal_b4 = nn.Parameter(torch.full((self.n_nvme,), -2.0))

        # Optional dedicated k=2 branch (tri-horizon unified model: k=1 + k=2 + k=4 from one shared trunk!)
        if use_trihead:
            self.k2_block = SwiGLUBlock(d, dropout=dropout, use_film=True)
            self.k2_film_g = nn.Parameter(torch.zeros(self.n_k2, d))
            self.k2_film_b = nn.Parameter(torch.zeros(self.n_k2, d))
            self.p_out_h2 = nn.Linear(d, HIDDEN_SIZE, bias=False)
            nn.init.zeros_(self.p_out_h2.weight)
            self.q_res_2 = nn.Parameter(torch.zeros(self.n_k2, NUM_EXPERTS, d))
            self.q_res_2_b = nn.Parameter(torch.zeros(self.n_k2, NUM_EXPERTS))
            self.gamma_2 = nn.Parameter(torch.ones(self.n_k2))
            self.cal_a2 = nn.Parameter(torch.full((self.n_k2,), 3.0))
            self.cal_b2 = nn.Parameter(torch.full((self.n_k2,), -2.0))
        elif use_unroll_k2:
            self.k2_block = self.k2_film_g = self.k2_film_b = self.p_out_h2 = self.q_res_2 = self.q_res_2_b = self.gamma_2 = None
            self.cal_a2 = nn.Parameter(torch.full((self.n_src - 1,), 3.0))
            self.cal_b2 = nn.Parameter(torch.full((self.n_src - 1,), -2.0))
        else:
            self.k2_block = self.k2_film_g = self.k2_film_b = self.p_out_h2 = self.q_res_2 = self.q_res_2_b = self.gamma_2 = None
            self.cal_a2 = self.cal_b2 = None

    def encode_input(
        self,
        l: int,
        h_norm: torch.Tensor,
        ids_or_softw: torch.Tensor,
        w: torch.Tensor | None,
    ) -> torch.Tensor:
        if self.full_pin and self.p_in_w is not None:
            u = F.linear(h_norm, self.p_in_w[l], self.p_in_b[l])
        else:
            assert self.shared_p_in is not None and self.lora_in_A is not None and self.lora_in_B is not None
            u = self.shared_p_in(h_norm) + F.linear(F.linear(h_norm, self.lora_in_A[l]), self.lora_in_B[l]) + self.p_in_b[l]
        if w is not None:
            # Sparse top-8 indices [B, 8] + weights [B, 8]
            e_emb_sum = (self.e_emb[l][ids_or_softw] * w.unsqueeze(-1)).sum(dim=1)
        else:
            # Soft/sparse [B, E] weights (for unrolled Hop-2!)
            e_emb_sum = ids_or_softw @ self.e_emb[l]
        if self.e_film_g is not None:
            return u * (1.0 + self.e_film_g(e_emb_sum)) + self.e_up(e_emb_sum)
        return u + self.e_up(e_emb_sum)

    def gru_step(self, u: torch.Tensor, s_prev: torch.Tensor | None) -> torch.Tensor:
        if s_prev is None:
            return u
        sn = self.gru_norm_s(s_prev)
        un = self.gru_norm_u(u)
        cat = torch.cat([sn, un], dim=-1)
        z = torch.sigmoid(self.gru_gate(cat))
        r = torch.sigmoid(self.gru_reset(cat))
        cand = F.silu(self.gru_cand(torch.cat([r * sn, un], dim=-1)))
        return (1.0 - z) * s_prev + z * cand

    def trunk_forward(self, l: int, s_in: torch.Tensor) -> torch.Tensor:
        feat = s_in
        for bi, blk in enumerate(self.shared_blocks):
            feat = blk(feat, self.layer_film_g[l, bi], self.layer_film_b[l, bi])
        return feat

    def step_layer(
        self,
        l: int,
        h_raw: torch.Tensor,
        h_norm: torch.Tensor,
        ids: torch.Tensor,
        w: torch.Tensor,
        w_r1: torch.Tensor,
        b_r1: torch.Tensor,
        h_scale_l: torch.Tensor,
        h_scale_lp1: torch.Tensor,
        s_prev: torch.Tensor | None,
        k_hist: list[torch.Tensor] | None,
        v_hist: list[torch.Tensor] | None,
        *,
        w_r4: torch.Tensor | None = None,
        w_r2: torch.Tensor | None = None,
        h_scale_lp2: torch.Tensor | None = None,
        do_unroll_k2: bool = False,
    ) -> dict[str, Any]:
        u = self.encode_input(l, h_norm, ids, w)
        s_new = self.gru_step(u, s_prev)
        k_new = v_new = None
        if self.depth_attn is not None and k_hist is not None and v_hist is not None:
            s_in, k_new, v_new = self.depth_attn(s_new, k_hist, v_hist)
        else:
            s_in = s_new
        feat = self.trunk_forward(l, s_in)

        # Hop-1 (k=1) with dense 4096-D hidden-state distillation!
        delta_h1_norm = self.p_out_h1(feat) + self.p_out_h1_bias[l]  # in h_scale_lp1 units
        h1_hat_norm = self.gamma_1[l] * (h_raw / h_scale_lp1) + delta_h1_norm
        h1_hat_raw = h1_hat_norm * h_scale_lp1
        lg1 = (h1_hat_raw @ w_r1.T) + F.linear(feat, self.q_res_1[l], self.q_res_1_b[l])

        out: dict[str, Any] = {
            "lg1": lg1,
            "h1_hat_norm": h1_hat_norm,
            "s_new": s_new,
            "k_new": k_new,
            "v_new": v_new,
        }

        # NVMe k=4 head (when l < 38)
        if w_r4 is not None and l < self.n_nvme:
            feat4 = self.nvme_block(feat, self.nvme_film_g[l], self.nvme_film_b[l])
            delta_h4_norm = self.p_out_h4(feat4)
            h4_hat_norm = self.gamma_4[l] * h_norm + delta_h4_norm
            lg4 = (self.gamma_4[l] * (h_raw @ w_r4.T)) + ((delta_h4_norm * h_scale_l) @ w_r4.T) + F.linear(feat4, self.q_res_4[l], self.q_res_4_b[l])
            out["lg4"] = lg4
            out["h4_hat_norm"] = h4_hat_norm

        # Optional dedicated k=2 head (tri-horizon unified model)
        if self.use_trihead and self.k2_block is not None and self.k2_film_g is not None and self.k2_film_b is not None and self.p_out_h2 is not None and self.q_res_2 is not None and self.q_res_2_b is not None and self.gamma_2 is not None and w_r2 is not None and h_scale_lp2 is not None and l < self.n_k2:
            feat2 = self.k2_block(feat, self.k2_film_g[l], self.k2_film_b[l])
            delta_h2_norm = self.p_out_h2(feat2)
            h2_hat_norm = self.gamma_2[l] * (h_raw / h_scale_lp2) + delta_h2_norm
            lg2 = (self.gamma_2[l] * (h_raw @ w_r2.T)) + ((delta_h2_norm * h_scale_lp2) @ w_r2.T) + F.linear(feat2, self.q_res_2[l], self.q_res_2_b[l])
            out["lg2"] = lg2
            out["h2_hat_norm"] = h2_hat_norm

        # True shared-weight unrolled Hop-2 (k=2) calling Layer l+1's OWN weights!
        if do_unroll_k2 and self.use_unroll_k2 and w_r2 is not None and h_scale_lp2 is not None and (l + 1) < self.n_src:
            sc1 = torch.sigmoid(lg1.float()) + b_r1
            _, top_i = torch.topk(sc1, TOP_K, dim=-1)
            raw_w = torch.gather(torch.sigmoid(lg1.float()), 1, top_i)
            norm_w = raw_w / raw_w.sum(dim=-1, keepdim=True).clamp(min=1e-6)
            soft_w1 = torch.zeros_like(lg1.float())
            soft_w1.scatter_(1, top_i, norm_w)

            u2 = self.encode_input(l + 1, h1_hat_norm.to(h_norm.dtype), soft_w1.to(h_norm.dtype), None)
            s2 = self.gru_step(u2, s_new)
            feat2 = self.trunk_forward(l + 1, s2)
            delta_h2_norm = self.p_out_h1(feat2) + self.p_out_h1_bias[l + 1]
            h2_hat_norm = self.gamma_1[l + 1] * (h1_hat_raw / h_scale_lp2) + delta_h2_norm
            h2_hat_raw = h2_hat_norm * h_scale_lp2
            lg2 = (h2_hat_raw @ w_r2.T) + F.linear(feat2, self.q_res_1[l + 1], self.q_res_1_b[l + 1])
            out["lg2"] = lg2
            out["h2_hat_norm"] = h2_hat_norm

        return out

    def runtime_folded_bf16_mib(self) -> float:
        """Exact BF16 VRAM footprint after folding p_out_h1 / p_out_h4 into Q_eff[l] (except when unroll_k2 needs h_hat)."""
        tot = 0
        for name, p in self.named_parameters():
            if name.startswith("cal_"):
                continue
            if (not self.use_unroll_k2) and (name.startswith("p_out_h1") or name.startswith("p_out_h2") or name.startswith("p_out_h4")):
                continue
            if name.startswith("p_out_h4") or name.startswith("p_out_h2"):
                continue
            tot += p.numel()
        return tot * 2.0 / (1 << 20)


def run_round_b(args: argparse.Namespace) -> None:
    device = torch.device("cuda:0")
    tr_dir = args.data_dir / "train_shards"
    ood_dir = args.data_dir / "ood_decode"

    rw = torch.from_numpy(np.load(tr_dir / "router_weights.npy")).to(device=device, dtype=torch.float32)
    rb = torch.from_numpy(np.load(tr_dir / "router_biases.npy")).to(device=device, dtype=torch.float32)
    knap = json.loads((tr_dir / "glm53_knapsack_profile.json").read_text())
    prio = np.load(tr_dir / "knapsack_priority_order.npy")
    vmasks = []
    miss_masks_gpu = []
    for l in range(NUM_MOE_LAYERS):
        m = np.zeros(NUM_EXPERTS, dtype=bool)
        m[prio[l, : int(knap["alloc_32pct"][l])]] = True
        vmasks.append(m)
        miss_masks_gpu.append(torch.from_numpy(~m).to(device))

    seq_ids = np.load(ood_dir / "seq_ids.npy")
    uniq = np.unique(seq_ids)
    val_seqs = set(uniq[: len(uniq) // 2].tolist())
    is_val = np.array([int(s) in val_seqs for s in seq_ids], dtype=bool)
    is_test = ~is_val
    seq_test = seq_ids[is_test]

    h_ood = [torch.from_numpy(np.array(np.load(ood_dir / f"h_L{l:02d}.npy"), copy=True)).view(torch.bfloat16).to(device) for l in range(NUM_MOE_LAYERS)]
    ids_ood = [torch.from_numpy(np.load(ood_dir / f"ids_L{l:02d}.npy")).long().to(device) for l in range(NUM_MOE_LAYERS)]
    w_ood = [torch.from_numpy(np.load(ood_dir / f"w_L{l:02d}.npy")).to(torch.bfloat16).to(device) for l in range(NUM_MOE_LAYERS)]
    idx_val_gpu = torch.from_numpy(np.where(is_val)[0]).long().to(device)
    idx_test_gpu = torch.from_numpy(np.where(is_test)[0]).long().to(device)
    ids_ood_val = [x.index_select(0, idx_val_gpu) for x in ids_ood]
    ids_ood_test = [x.index_select(0, idx_test_gpu) for x in ids_ood]

    h_scales = []
    sc_stds = []
    for l in range(NUM_MOE_LAYERS):
        hs = torch.from_numpy(np.array(np.load(tr_dir / f"h_L{l:02d}_s0.npy", mmap_mode="r")[:16384], copy=True)).view(torch.bfloat16).to(device).float()
        h_scales.append(hs.pow(2).mean().sqrt().clamp(min=1e-4))
        lg = torch.from_numpy(np.array(np.load(tr_dir / f"lg_L{l:02d}_s0.npy", mmap_mode="r")[:16384], copy=True)).to(device).float()
        sc_stds.append((torch.sigmoid(lg) + rb[l]).std().clamp(min=0.05))

    model = ShadowRecurrentSynthesizer(
        d=args.d,
        n_blocks=args.n_blocks,
        full_pin=args.full_pin,
        r_in=args.r_in,
        use_depth_attn=args.depth_attn,
        use_unroll_k2=args.unroll_k2,
        use_trihead=args.trihead,
        use_exp_film=args.exp_film,
        dma_k=args.dma_k,
        dropout=args.dropout,
    ).to(device)
    print(f"[{args.tag}] folded_runtime={model.runtime_folded_bf16_mib():.1f} MiB (d={args.d}, L={args.n_blocks}, full_pin={args.full_pin}, r_in={args.r_in}, depth_attn={args.depth_attn}, trihead={args.trihead}, exp_film={args.exp_film}, dma_k={args.dma_k})", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    n_shard_epochs = args.shard_epochs
    bs = 1024
    steps_per_shard = (131072 + bs - 1) // bs
    total_steps = n_shard_epochs * steps_per_shard
    warmup = max(1, int(0.05 * total_steps))

    def _lr_fn(step: int) -> float:
        if step < warmup:
            return float(step + 1) / float(warmup)
        prog = float(step - warmup) / float(max(1, total_steps - warmup))
        return 0.04 + 0.96 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, _lr_fn)
    gen = torch.Generator(device=device).manual_seed(2026)

    def _dma_tgt(l: int) -> int:
        return min(l + args.dma_k, NUM_MOE_LAYERS - 1)

    def _eval_ood(idx_o: torch.Tensor) -> tuple[dict[int, torch.Tensor], dict[int, torch.Tensor], dict[int, torch.Tensor]]:
        p1: dict[int, torch.Tensor] = {}
        p2: dict[int, torch.Tensor] = {}
        p4: dict[int, torch.Tensor] = {}
        s_prev = None
        k_hist: list[torch.Tensor] = []
        v_hist: list[torch.Tensor] = []
        want_k2 = args.unroll_k2 or args.trihead
        for l in range(NUM_MOE_LAYERS - 1):
            tl = _dma_tgt(l)
            hr = h_ood[l].index_select(0, idx_o).float()
            hn = hr / h_scales[l]
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                out = model.step_layer(
                    l, hr, hn, ids_ood[l].index_select(0, idx_o), w_ood[l].index_select(0, idx_o).float(),
                    rw[tl], rb[tl], h_scales[l], h_scales[tl],
                    s_prev, k_hist if args.depth_attn else None, v_hist if args.depth_attn else None,
                    w_r4=rw[l + 4] if l < NUM_MOE_LAYERS - 4 else None,
                    w_r2=rw[l + 2] if (want_k2 and l < NUM_MOE_LAYERS - 2) else None,
                    h_scale_lp2=h_scales[l + 2] if (want_k2 and l < NUM_MOE_LAYERS - 2) else None,
                    do_unroll_k2=args.unroll_k2,
                )
            s_prev = out["s_new"]
            if args.depth_attn and out["k_new"] is not None:
                k_hist.append(out["k_new"])
                v_hist.append(out["v_new"])
            p1[l] = torch.sigmoid(out["lg1"].float()) + rb[tl]
            if "lg2" in out:
                p2[l] = torch.sigmoid(out["lg2"].float()) + rb[l + 2]
            if "lg4" in out:
                p4[l] = torch.sigmoid(out["lg4"].float()) + rb[l + 4]
        return p1, p2, p4

    N_SH = 131072
    sh_h = torch.empty((NUM_MOE_LAYERS, N_SH, HIDDEN_SIZE), dtype=torch.bfloat16, device=device)
    sh_lg = torch.empty((NUM_MOE_LAYERS, N_SH, NUM_EXPERTS), dtype=torch.float16, device=device)
    sh_ids = torch.empty((NUM_MOE_LAYERS, N_SH, TOP_K), dtype=torch.int16, device=device)
    sh_w = torch.empty((NUM_MOE_LAYERS, N_SH, TOP_K), dtype=torch.float16, device=device)

    def _load_shard(sr: int) -> None:
        for l in range(NUM_MOE_LAYERS):
            sh_h[l].copy_(torch.from_numpy(np.array(np.load(tr_dir / f"h_L{l:02d}_s{sr}.npy", mmap_mode="r"), copy=True)).view(torch.bfloat16), non_blocking=True)
            sh_lg[l].copy_(torch.from_numpy(np.array(np.load(tr_dir / f"lg_L{l:02d}_s{sr}.npy", mmap_mode="r"), copy=True)), non_blocking=True)
            sh_ids[l].copy_(torch.from_numpy(np.array(np.load(tr_dir / f"ids_L{l:02d}_s{sr}.npy", mmap_mode="r"), copy=True)), non_blocking=True)
            sh_w[l].copy_(torch.from_numpy(np.array(np.load(tr_dir / f"w_L{l:02d}_s{sr}.npy", mmap_mode="r"), copy=True)), non_blocking=True)
        torch.cuda.synchronize(device)

    t0 = time.monotonic()
    best_val = -1.0
    best_ep = 0
    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    chunk_len = 6 if args.unroll_k2 else 8

    for sep in range(1, n_shard_epochs + 1):
        sr = (sep - 1) % 8
        _load_shard(sr)
        model.train()
        perm = torch.randperm(N_SH, generator=gen, device=device)
        # Enable unrolled Hop-2 loss after 4 warmup shard-epochs so Hop-1 predictions are sharp first!
        unroll_active = args.unroll_k2 and (sep >= 4)
        for s in range(0, N_SH, bs):
            idx = perm[s : s + bs]
            opt.zero_grad(set_to_none=True)
            s_prev = None
            k_hist: list[torch.Tensor] = []
            v_hist: list[torch.Tensor] = []
            tot_loss = torch.zeros((), device=device)
            n_src = NUM_MOE_LAYERS - 1
            for l in range(n_src):
                if s_prev is not None and (l % chunk_len == 0):
                    s_prev = s_prev.detach()
                    if args.depth_attn:
                        k_hist = [t.detach() for t in k_hist]
                        v_hist = [t.detach() for t in v_hist]
                tl = _dma_tgt(l)
                hr = sh_h[l, idx].float()
                hn = hr / h_scales[l]
                want_k2_step = (unroll_active or args.trihead) and (l < NUM_MOE_LAYERS - 2)
                with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                    out = model.step_layer(
                        l, hr, hn, sh_ids[l, idx].long(), sh_w[l, idx].float(),
                        rw[tl], rb[tl], h_scales[l], h_scales[tl],
                        s_prev, k_hist if args.depth_attn else None, v_hist if args.depth_attn else None,
                        w_r4=rw[l + 4] if l < NUM_MOE_LAYERS - 4 else None,
                        w_r2=rw[l + 2] if want_k2_step else None,
                        h_scale_lp2=h_scales[l + 2] if want_k2_step else None,
                        do_unroll_k2=unroll_active,
                    )
                s_prev = out["s_new"]
                if args.depth_attn and out["k_new"] is not None:
                    k_hist.append(out["k_new"])
                    v_hist.append(out["v_new"])

                # Primary DMA horizon loss: margin BCE + rank + dense 4096-D hidden-state distillation!
                h1_true_n = sh_h[tl, idx].float() / h_scales[tl]
                loss_l = compute_margin_loss(
                    out["lg1"].float(), sh_lg[tl, idx].float(), sh_ids[tl, idx].long(), rb[tl],
                    sc_stds[tl], model.cal_a1[l], model.cal_b1[l],
                    mode="margin_bce_rank", miss_mask=miss_masks_gpu[tl],
                )
                l_h1 = F.mse_loss(out["h1_hat_norm"].float(), h1_true_n) + (
                    1.0 - F.cosine_similarity(out["h1_hat_norm"].float(), h1_true_n, dim=-1).mean()
                )
                loss_l = loss_l + 0.5 * l_h1

                # NVMe k=4 loss
                if "lg4" in out and l < NUM_MOE_LAYERS - 4:
                    h4_true_n = sh_h[l + 4, idx].float() / h_scales[l]
                    l4 = compute_margin_loss(
                        out["lg4"].float(), sh_lg[l + 4, idx].float(), sh_ids[l + 4, idx].long(), rb[l + 4],
                        sc_stds[l + 4], model.cal_a4[l], model.cal_b4[l],
                        mode="margin_bce_rank", miss_mask=miss_masks_gpu[l + 4],
                    )
                    l_h4 = F.mse_loss(out["h4_hat_norm"].float(), h4_true_n) + (
                        1.0 - F.cosine_similarity(out["h4_hat_norm"].float(), h4_true_n, dim=-1).mean()
                    )
                    loss_l = loss_l + 0.6 * l4 + 0.25 * l_h4

                # Unrolled Hop-2 loss (flows gradients back into Hop-1!)
                if "lg2" in out and model.cal_a2 is not None and model.cal_b2 is not None and l < NUM_MOE_LAYERS - 2:
                    h2_true_n = sh_h[l + 2, idx].float() / h_scales[l + 2]
                    l2 = compute_margin_loss(
                        out["lg2"].float(), sh_lg[l + 2, idx].float(), sh_ids[l + 2, idx].long(), rb[l + 2],
                        sc_stds[l + 2], model.cal_a2[l], model.cal_b2[l],
                        mode="margin_bce_rank", miss_mask=miss_masks_gpu[l + 2],
                    )
                    l_h2 = F.mse_loss(out["h2_hat_norm"].float(), h2_true_n) + (
                        1.0 - F.cosine_similarity(out["h2_hat_norm"].float(), h2_true_n, dim=-1).mean()
                    )
                    loss_l = loss_l + 0.5 * l2 + 0.25 * l_h2

                tot_loss = tot_loss + loss_l
                if (l + 1) % chunk_len == 0 or l == n_src - 1:
                    (tot_loss / float(n_src)).backward()
                    tot_loss = torch.zeros((), device=device)

            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            sched.step()

        if sep % 2 == 0 or sep == n_shard_epochs:
            model.eval()
            with torch.no_grad():
                v1, v2, v4 = _eval_ood(idx_val_gpu)
                r16_1 = [
                    float((torch.topk(v1[l], 16, dim=-1).indices.unsqueeze(-1) == ids_ood_val[_dma_tgt(l)].unsqueeze(1)).any(dim=1).float().sum(-1).mean().item() / TOP_K)
                    for l in range(NUM_MOE_LAYERS - 1)
                ]
                r16_4 = [
                    float((torch.topk(v4[l], 16, dim=-1).indices.unsqueeze(-1) == ids_ood_val[l + 4].unsqueeze(1)).any(dim=1).float().sum(-1).mean().item() / TOP_K)
                    for l in range(NUM_MOE_LAYERS - 4)
                ]
                sc = 0.75 * float(np.mean(r16_1)) + 0.25 * float(np.mean(r16_4))
                if sc > best_val:
                    best_val = sc
                    best_ep = sep
                    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
                print(
                    f"[{args.tag}] sep={sep:2d}/{n_shard_epochs} ({time.monotonic()-t0:5.1f}s) "
                    f"val_all41_k1_m16={100*np.mean(r16_1):.2f}% val_all38_k4_m16={100*np.mean(r16_4):.2f}% (best@ep{best_ep})",
                    flush=True,
                )

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        v1, v2, v4 = _eval_ood(idx_val_gpu)
        t1, t2, t4 = _eval_ood(idx_test_gpu)

    def _eval_dict(v_map, t_map, k_off):
        out_m = {}
        for l, vt in v_map.items():
            tl = min(l + k_off, NUM_MOE_LAYERS - 1)
            out_m[f"L{l:02d}"] = evaluate_horizon(
                row_relative_margin(vt), ids_ood_val[tl],
                row_relative_margin(t_map[l]), ids_ood_test[tl],
                seq_test, vmasks[tl],
            )
        return out_m

    m1 = _eval_dict(v1, t1, args.dma_k)
    m4 = _eval_dict(v4, t4, 4)
    m2 = _eval_dict(v2, t2, 2) if v2 else {}

    def _agg(dmap, keys):
        return {
            "m16_rec": round(float(np.mean([dmap[k]["m16_rec"] for k in keys])), 5),
            "miss_pr_auc": round(float(np.mean([dmap[k]["miss_pr_auc"] for k in keys])), 5),
            "w4_cov_at_5pct_fp": round(float(np.mean([dmap[k]["w4_cov_at_5pct_fp"] for k in keys])), 5),
            "w4_cov_at_10pct_fp": round(float(np.mean([dmap[k]["w4_cov_at_10pct_fp"] for k in keys])), 5),
        }

    p_keys = [f"L{l:02d}" for l in PROBE_LAYERS]
    a1_p, a1_all = _agg(m1, p_keys), _agg(m1, list(m1.keys()))
    a4_p, a4_all = _agg(m4, p_keys), _agg(m4, list(m4.keys()))
    a2_p = _agg(m2, p_keys) if m2 else None
    a2_all = _agg(m2, list(m2.keys())) if m2 else None

    print(
        f"\n=== FINAL ROUND B [{args.tag}] (folded={model.runtime_folded_bf16_mib():.1f} MiB, best_ep={best_ep}/{n_shard_epochs}, {time.monotonic()-t0:.1f}s) ===\n"
        f"  k=1 (4-Probe): m16={100*a1_p['m16_rec']:.2f}% marPR={100*a1_p['miss_pr_auc']:.2f}% W4@5={100*a1_p['w4_cov_at_5pct_fp']:.2f}% W4@10={100*a1_p['w4_cov_at_10pct_fp']:.2f}%\n"
        f"  k=1 (All-41L): m16={100*a1_all['m16_rec']:.2f}% marPR={100*a1_all['miss_pr_auc']:.2f}% W4@5={100*a1_all['w4_cov_at_5pct_fp']:.2f}% W4@10={100*a1_all['w4_cov_at_10pct_fp']:.2f}%\n"
        f"  k=4 (4-Probe): m16={100*a4_p['m16_rec']:.2f}% marPR={100*a4_p['miss_pr_auc']:.2f}% W4@5={100*a4_p['w4_cov_at_5pct_fp']:.2f}% W4@10={100*a4_p['w4_cov_at_10pct_fp']:.2f}%\n"
        f"  k=4 (All-38L): m16={100*a4_all['m16_rec']:.2f}% marPR={100*a4_all['miss_pr_auc']:.2f}% W4@5={100*a4_all['w4_cov_at_5pct_fp']:.2f}% W4@10={100*a4_all['w4_cov_at_10pct_fp']:.2f}%",
        flush=True,
    )
    if a2_p and a2_all:
        print(
            f"  k=2 (4-Probe): m16={100*a2_p['m16_rec']:.2f}% marPR={100*a2_p['miss_pr_auc']:.2f}% W4@5={100*a2_p['w4_cov_at_5pct_fp']:.2f}% W4@10={100*a2_p['w4_cov_at_10pct_fp']:.2f}%\n"
            f"  k=2 (All-40L): m16={100*a2_all['m16_rec']:.2f}% marPR={100*a2_all['miss_pr_auc']:.2f}% W4@5={100*a2_all['w4_cov_at_5pct_fp']:.2f}% W4@10={100*a2_all['w4_cov_at_10pct_fp']:.2f}%",
            flush=True,
        )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({
        "tag": args.tag,
        "folded_mib": round(model.runtime_folded_bf16_mib(), 1),
        "best_ep": best_ep,
        "k1_probe": a1_p, "k1_all": a1_all,
        "k4_probe": a4_p, "k4_all": a4_all,
        "k2_probe": a2_p, "k2_all": a2_all,
        "k1_per_layer": m1, "k4_per_layer": m4, "k2_per_layer": m2,
    }, indent=2))
    if args.save_ckpt is not None:
        args.save_ckpt.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "state_dict": {k: v.cpu() for k, v in best_state.items()},
            "h_scales": [float(x.item()) for x in h_scales],
            "cfg": {
                "d": args.d, "n_blocks": args.n_blocks, "full_pin": args.full_pin,
                "r_in": args.r_in, "depth_attn": args.depth_attn, "unroll_k2": args.unroll_k2,
                "trihead": args.trihead, "exp_film": args.exp_film, "dma_k": args.dma_k,
            },
        }, args.save_ckpt)
        # Also save OOD test_dec scores for exact PCIe/NVMe overlap simulation!
        torch.save({
            "v1": {l: row_relative_margin(t).half().cpu() for l, t in v1.items()},
            "t1": {l: row_relative_margin(t).half().cpu() for l, t in t1.items()},
            "v2": {l: row_relative_margin(t).half().cpu() for l, t in v2.items()},
            "t2": {l: row_relative_margin(t).half().cpu() for l, t in t2.items()},
            "v4": {l: row_relative_margin(t).half().cpu() for l, t in v4.items()},
            "t4": {l: row_relative_margin(t).half().cpu() for l, t in t4.items()},
        }, args.save_ckpt.with_suffix(".ood_scores.pt"))
        print(f"[{args.tag}] saved checkpoint + OOD scores to {args.save_ckpt}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    p.add_argument("--tag", required=True)
    p.add_argument("--d", type=int, default=1024)
    p.add_argument("--n-blocks", type=int, default=4)
    p.add_argument("--full-pin", action="store_true")
    p.add_argument("--r-in", type=int, default=256)
    p.add_argument("--depth-attn", action="store_true")
    p.add_argument("--unroll-k2", action="store_true")
    p.add_argument("--trihead", action="store_true")
    p.add_argument("--exp-film", action="store_true")
    p.add_argument("--dma-k", type=int, default=1)
    p.add_argument("--lr", type=float, default=1.2e-3)
    p.add_argument("--wd", type=float, default=1.5e-2)
    p.add_argument("--dropout", type=float, default=0.05)
    p.add_argument("--shard-epochs", type=int, default=24)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--save-ckpt", type=Path, default=None)
    args = p.parse_args()
    run_round_b(args)


if __name__ == "__main__":
    main()
