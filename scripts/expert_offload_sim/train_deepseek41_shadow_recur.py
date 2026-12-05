# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Train, validate, fold to BF16, and export ShadowRecurDepthAttn for DeepSeek-V4.1-Flash (TP2 offload).

Target architecture:
  - 40 routed MoE layers (L00..L39), 384 experts/layer, hidden_size=5120, top_k=6
  - Router scoring: sqrt(softplus(h @ W_router^T)) + gate_bias (score_mode=2)
  - Shared canonical input projection P_in (5120->D) + per-layer LoRA-128
  - Compact per-layer expert embeddings (384 x 128) + shared up-projection
  - Continuous cross-layer D-dim GRU state + 4-head causal depth attention (d_attn=256)
  - Shared 4-block FiLM Pre-RMSNorm SwiGLU trunk + 1-block NVMe FiLM-SwiGLU
  - Dense 5120-D hidden-state distillation algebraically folded into per-layer Q_dma / Q_nvme
  - Row-relative top-6 margin BCE + hard-negative ranking loss + Platt margin calibration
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
from safetensors.torch import save_file
import torch
import torch.nn as nn
import torch.nn.functional as F

from scripts.expert_offload_sim.analyze_deepseek41_stage1 import (
    SLAB_BYTES_TP2,
    compute_knapsack,
    simulate_tp2_timeline,
)
from scripts.expert_offload_sim.arch_round_b_glm53 import DepthCausalAttention
from scripts.expert_offload_sim.shadow_recur_common import (
    RMSNorm,
    SwiGLUBlock,
    _average_precision_binary,
    _fit_calibration_platt,
    row_relative_margin,
)

NUM_LAYERS = 40
NUM_EXPERTS = 384
HIDDEN_SIZE = 5120
TOP_K = 6
SURV_W = (1.0, 0.80, 0.64, 0.51, 0.41, 0.33, 0.26, 0.21)


def sqrtsoftplus_scores(logits: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
    return F.softplus(logits.float()).clamp_min(1e-6).sqrt() + bias.float().unsqueeze(0)


def compute_sqrtsoftplus_margin_loss(
    pred_lg: torch.Tensor,
    tgt_lg: torch.Tensor,
    tgt_tk: torch.Tensor,
    tgt_bias: torch.Tensor,
    sc_std: torch.Tensor,
    cal_alpha: torch.Tensor,
    cal_beta: torch.Tensor,
    miss_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    pred_sc = sqrtsoftplus_scores(pred_lg, tgt_bias)
    tgt_sc = sqrtsoftplus_scores(tgt_lg, tgt_bias)

    log_p = F.log_softmax(pred_sc / sc_std, dim=-1)
    tgt_p = F.softmax(tgt_sc / sc_std, dim=-1)
    loss_kl = F.kl_div(log_p, tgt_p, reduction="batchmean")
    loss_ce = -torch.gather(log_p, 1, tgt_tk).mean()
    loss_smse = F.mse_loss(pred_sc / sc_std, tgt_sc / sc_std)

    y = torch.zeros_like(pred_sc)
    y.scatter_(1, tgt_tk, 1.0)
    margin = row_relative_margin(pred_sc, TOP_K)
    cal_in = cal_alpha.clamp(min=1.0, max=25.0) * (margin / sc_std) + cal_beta
    bce_el = F.binary_cross_entropy_with_logits(cal_in, y, reduction="none")
    if miss_mask is not None:
        w_e = torch.where(miss_mask, torch.tensor(2.0, device=pred_sc.device), torch.tensor(1.0, device=pred_sc.device))
        loss_wbce = (bce_el * w_e.unsqueeze(0)).mean() / w_e.mean()
    else:
        loss_wbce = bce_el.mean()

    neg_sc = pred_sc.masked_fill(y > 0.5, -1e4)
    hard_neg = torch.topk(neg_sc, 16, dim=-1).values
    pos_sc = torch.gather(pred_sc, 1, tgt_tk)
    min_pos = pos_sc.min(dim=-1, keepdim=True).values
    loss_rank = F.softplus((hard_neg - min_pos) / sc_std + 0.25).mean()
    return 0.5 * loss_smse + 0.9 * loss_kl + 0.30 * loss_ce + 2.5 * loss_wbce + 0.25 * loss_rank


@torch.no_grad()
def evaluate_ds41_horizon(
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
    miss_pr_auc = _average_precision_binary(probs_t[:, miss_cols].reshape(-1), y_t[:, miss_cols].reshape(-1)) if miss_cols.any() else 0.0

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


class DeepSeek41ShadowRecur(nn.Module):
    def __init__(self, d: int = 1024, n_blocks: int = 4, r_in: int = 128, e_dim: int = 128, dropout: float = 0.05) -> None:
        super().__init__()
        self.d = d
        self.n_src = NUM_LAYERS - 1   # 39 (L00..L38)
        self.n_nvme = NUM_LAYERS - 4  # 36 (L00..L35)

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


class DeepSeek41EmbedReshaper(nn.Module):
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

    def forward(self, emb_n: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.drop(F.silu(self.fc1(emb_n))))


@torch.no_grad()
def _infer_folded_bf16(
    exp: dict[str, torch.Tensor],
    inv_hs: list[float],
    gd_list: list[float],
    gn_list: list[float],
    k_dma: int,
    h_seq: list[torch.Tensor],
    ids_seq: list[torch.Tensor],
    w_seq: list[torch.Tensor],
    rw_bf16: list[torch.Tensor],
    rb_f32: list[torch.Tensor],
) -> tuple[dict[int, torch.Tensor], dict[int, torch.Tensor]]:
    """Exact mirror of tiered_moe_offload.cu ShadowRecurDepthAttn BF16 inference with sqrtsoftplus+bias."""
    dev = h_seq[0].device

    def g(name: str) -> torch.Tensor:
        return exp[name].to(device=dev, dtype=torch.bfloat16)

    p_in = g("shared.p_in")
    e_up = g("shared.e_up")
    gru_ns, gru_nu = g("shared.gru_ns").float(), g("shared.gru_nu").float()
    gz_w, gz_b = g("shared.gru_gz_w"), g("shared.gru_gz_b").float()
    gr_w, gr_b = g("shared.gru_gr_w"), g("shared.gru_gr_b").float()
    gc_w, gc_b = g("shared.gru_gc_w"), g("shared.gru_gc_b").float()
    da_nw = g("shared.da_nw").float()
    da_qw, da_kvw, da_ow = g("shared.da_qw"), g("shared.da_kvw"), g("shared.da_ow")
    b_w = [
        (g(f"shared.b{i}.nw").float(), g(f"shared.b{i}.gw"), g(f"shared.b{i}.gb").float(),
         g(f"shared.b{i}.uw"), g(f"shared.b{i}.ub").float(), g(f"shared.b{i}.dw"))
        for i in range(4)
    ]
    nv_w = (g("shared.nv.nw").float(), g("shared.nv.gw"), g("shared.nv.gb").float(),
            g("shared.nv.uw"), g("shared.nv.ub").float(), g("shared.nv.dw"))

    def rms(x: torch.Tensor, nw: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + 1e-5) * nw

    def swiglu(x: torch.Tensor, bw: tuple, fg: torch.Tensor, fb: torch.Tensor) -> torch.Tensor:
        nw, gw, gb, uw, ub, dw = bw
        xn = (rms(x, nw) * (1.0 + fg) + fb).to(torch.bfloat16)
        gv = xn.float() @ gw.float().T + gb
        uv = xn.float() @ uw.float().T + ub
        mid = (F.silu(gv) * uv).to(torch.bfloat16)
        return x + mid.float() @ dw.float().T

    def _dma_tgt(l: int) -> int:
        return (l + k_dma) if (l + k_dma < NUM_LAYERS) else (l + 1)

    N = h_seq[0].shape[0]
    s_prev: torch.Tensor | None = None
    k_hist: list[torch.Tensor] = []
    v_hist: list[torch.Tensor] = []
    dma_scores: dict[int, torch.Tensor] = {}
    nvme_scores: dict[int, torch.Tensor] = {}

    for l in range(NUM_LAYERS - 1):
        td = _dma_tgt(l)
        hl = h_seq[l]  # BF16
        la = g(f"L{l}.lora_a")
        lb = g(f"L{l}.lora_b")
        pb = g(f"L{l}.p_in_b").float()
        ee = g(f"L{l}.e_emb")
        fg = g(f"L{l}.film_g").float()
        fb = g(f"L{l}.film_b").float()
        qd_w = g(f"L{l}.q_dma_w")
        qd_b = g(f"L{l}.q_dma_b").float()

        u_lin = (hl.float() @ p_in.float().T) * inv_hs[l]
        l_mid = (hl.float() @ la.float().T).to(torch.bfloat16)
        u_lora = l_mid.float() @ lb.float().T
        e_sum = (ee[ids_seq[l]].float() * w_seq[l].float().unsqueeze(-1)).sum(dim=1).to(torch.bfloat16)
        u = u_lin + u_lora + pb + (e_sum.float() @ e_up.float().T)

        if s_prev is None:
            s_new = u
        else:
            sn = rms(s_prev, gru_ns)
            un = rms(u, gru_nu)
            cat_zu = torch.cat([sn, un], dim=-1).to(torch.bfloat16)
            z = torch.sigmoid(cat_zu.float() @ gz_w.float().T + gz_b)
            r = torch.sigmoid(cat_zu.float() @ gr_w.float().T + gr_b)
            cat_c = torch.cat([r * sn, un], dim=-1).to(torch.bfloat16)
            cand = F.silu(cat_c.float() @ gc_w.float().T + gc_b)
            s_new = (1.0 - z) * s_prev + z * cand
        s_prev = s_new

        sn_da = rms(s_new, da_nw).to(torch.bfloat16)
        q = (sn_da.float() @ da_qw.float().T).view(N, 4, 64)
        kv = (sn_da.float() @ da_kvw.float().T).view(N, 2, 4, 64)
        k_hist.append(kv[:, 0])
        v_hist.append(kv[:, 1])
        K_all = torch.stack(k_hist, dim=2)  # [N, 4, T, 64]
        V_all = torch.stack(v_hist, dim=2)
        att = torch.softmax((q.unsqueeze(2) * K_all).sum(dim=-1) * (1.0 / 8.0), dim=-1)
        ctx = (att.unsqueeze(-1) * V_all).sum(dim=2).reshape(N, 256).to(torch.bfloat16)
        feat = s_new + (ctx.float() @ da_ow.float().T)

        for bi in range(4):
            feat = swiglu(feat, b_w[bi], fg[bi], fb[bi])
        feat_bf = feat.to(torch.bfloat16)
        lg_d = gd_list[l] * (hl.float() @ rw_bf16[td].float().T) + (feat_bf.float() @ qd_w.float().T) + qd_b
        dma_scores[l] = sqrtsoftplus_scores(lg_d, rb_f32[td])

        if l < NUM_LAYERS - 4:
            nfg = g(f"L{l}.nv_film_g").float()
            nfb = g(f"L{l}.nv_film_b").float()
            qn_w = g(f"L{l}.q_nvme_w")
            qn_b = g(f"L{l}.q_nvme_b").float()
            feat4 = swiglu(feat, nv_w, nfg, nfb).to(torch.bfloat16)
            lg_n = gn_list[l] * (hl.float() @ rw_bf16[l + 4].float().T) + (feat4.float() @ qn_w.float().T) + qn_b
            nvme_scores[l] = sqrtsoftplus_scores(lg_n, rb_f32[l + 4])

    return dma_scores, nvme_scores


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", type=Path, default=Path("/data/flare-offload-research/traces/deepseek41"))
    p.add_argument("--output-dir", type=Path, default=Path("/data/flare-offload-research/predictors/deepseek41_k1"))
    p.add_argument("--k-dma", type=int, default=1)
    p.add_argument("--k-nvme", type=int, default=4)
    p.add_argument("--d-model", type=int, default=512)
    p.add_argument("--r-in", type=int, default=64)
    p.add_argument("--e-dim", type=int, default=64)
    p.add_argument("--dropout", type=float, default=0.15)
    p.add_argument("--weight-decay", type=float, default=3e-2)
    p.add_argument("--per-layer-wd", type=float, default=1.2e-1)
    p.add_argument("--patience", type=int, default=4)
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--batch-size", type=int, default=1024)
    p.add_argument("--lr", type=float, default=4e-4)
    p.add_argument("--vram-gib", type=float, default=68.0)
    args = p.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0")
    k_dma = int(args.k_dma)
    k_nvme = int(args.k_nvme)

    def _dma_tgt(l: int) -> int:
        return (l + k_dma) if (l + k_dma < NUM_LAYERS) else (l + 1)

    t_start = time.monotonic()
    d = args.data_dir
    print(f"[ds41-train] loading traces from {d} (k_dma={k_dma}, k_nvme={k_nvme}, D={args.d_model})", flush=True)

    routers = torch.load(d / "routers.pt", map_location="cpu", weights_only=True)
    rw_bf16 = [routers["gate_weight"][l].to(device=device, dtype=torch.bfloat16).contiguous() for l in range(NUM_LAYERS)]
    rw_f32 = [w.float() for w in rw_bf16]
    rb_f32 = [routers["gate_bias"][l].to(device=device, dtype=torch.float32).contiguous() for l in range(NUM_LAYERS)]

    # Load train, val_decode, and ood_decode tensors via mmap so host RAM stays minimal.
    tr_hid_np = np.load(d / "train_hidden.npy", mmap_mode="r")
    tr_emb_np = np.load(d / "train_embed.npy", mmap_mode="r")
    tr_ids_np = np.load(d / "train_ids.npy")
    tr_wts_np = np.load(d / "train_weights.npy")

    val_hid_np = np.load(d / "val_decode_hidden.npy")
    val_emb_np = np.load(d / "val_decode_embed.npy")
    val_ids_np = np.load(d / "val_decode_ids.npy")
    val_wts_np = np.load(d / "val_decode_weights.npy")

    ood_hid_np = np.load(d / "ood_decode_hidden.npy")
    ood_emb_np = np.load(d / "ood_decode_embed.npy")
    ood_ids_np = np.load(d / "ood_decode_ids.npy")
    ood_wts_np = np.load(d / "ood_decode_weights.npy")
    ood_req_np = np.load(d / "ood_decode_req_ids.npy")

    N_TR = int(tr_ids_np.shape[0])
    N_VAL = int(val_hid_np.shape[0])
    N_OOD = int(ood_hid_np.shape[0])
    print(f"[ds41-train] N_TR={N_TR}, N_VAL={N_VAL}, N_OOD={N_OOD}", flush=True)

    # Knapsack partition computed strictly from train_ids (0 leakage from val/ood!)
    persist_slots = max(0, int((args.vram_gib * (1 << 30)) // SLAB_BYTES_TP2) - 128)
    prio_np, kw_np, alloc_np = compute_knapsack(tr_ids_np, persist_slots)
    vmasks: list[np.ndarray] = []
    miss_masks_gpu: list[torch.Tensor] = []
    for l in range(NUM_LAYERS):
        vm = np.zeros(NUM_EXPERTS, dtype=bool)
        vm[prio_np[l, : int(alloc_np[l])]] = True
        vmasks.append(vm)
        miss_masks_gpu.append(torch.from_numpy(~vm).to(device))

    # Keep training hidden states on GPU when <= 68 GiB, else pinned CPU for streaming batches.
    tr_bytes = N_TR * NUM_LAYERS * HIDDEN_SIZE * 2
    tr_on_gpu = tr_bytes <= 68 * (1 << 30)
    tr_dev = device if tr_on_gpu else torch.device("cpu")
    print(f"[ds41-train] train_hidden={tr_bytes / (1<<30):.2f} GiB -> resident on {tr_dev}", flush=True)
    h_tr = [
        torch.from_numpy(np.array(tr_hid_np[:N_TR, l, :], copy=True)).view(torch.bfloat16).to(tr_dev)
        for l in range(NUM_LAYERS)
    ]
    ids_tr = [torch.from_numpy(tr_ids_np[:N_TR, l, :].astype(np.int64)).to(tr_dev) for l in range(NUM_LAYERS)]
    w_tr = [torch.from_numpy(tr_wts_np[:N_TR, l, :].astype(np.float32)).to(tr_dev) for l in range(NUM_LAYERS)]

    h_val = [torch.from_numpy(val_hid_np[:, l, :].copy()).view(torch.bfloat16).to(device) for l in range(NUM_LAYERS)]
    ids_val = [torch.from_numpy(val_ids_np[:, l, :].astype(np.int64)).to(device) for l in range(NUM_LAYERS)]
    w_val = [torch.from_numpy(val_wts_np[:, l, :].astype(np.float32)).to(device) for l in range(NUM_LAYERS)]

    h_test = [torch.from_numpy(ood_hid_np[:, l, :].copy()).view(torch.bfloat16).to(device) for l in range(NUM_LAYERS)]
    ids_test = [torch.from_numpy(ood_ids_np[:, l, :].astype(np.int64)).to(device) for l in range(NUM_LAYERS)]
    w_test = [torch.from_numpy(ood_wts_np[:, l, :].astype(np.float32)).to(device) for l in range(NUM_LAYERS)]

    # Precompute target logits and per-layer hidden RMS scale + score std on train set (chunked to save VRAM)
    h_scales: list[torch.Tensor] = []
    sc_stds: list[torch.Tensor] = []
    lg_tr: list[torch.Tensor] = []
    with torch.no_grad():
        for l in range(NUM_LAYERS):
            hs = h_tr[l][:32768].to(device).float().pow(2).mean().sqrt().clamp(min=1e-4)
            h_scales.append(hs)
            lg_chunks = [
                (h_tr[l][s : s + 16384].to(device).float() @ rw_f32[l].T).to(torch.float16).to(tr_dev)
                for s in range(0, N_TR, 16384)
            ]
            lg = torch.cat(lg_chunks, dim=0)
            lg_tr.append(lg)
            sc = sqrtsoftplus_scores(lg[:16384].to(device).float(), rb_f32[l])
            sc_stds.append(sc.std().clamp(min=1e-3))

    inv_hs = [1.0 / float(hs.item()) for hs in h_scales]
    hs_f = [float(hs.item()) for hs in h_scales]

    model = DeepSeek41ShadowRecur(
        d=args.d_model, n_blocks=4, r_in=args.r_in, e_dim=args.e_dim, dropout=args.dropout,
    ).to(device)
    n_params = sum(p_.numel() for p_ in model.parameters())
    print(
        f"[ds41-train] model params: {n_params / 1e6:.2f}M (D={args.d_model}, r_in={args.r_in}, "
        f"e_dim={args.e_dim}, drop={args.dropout}, wd={args.weight_decay}, pl_wd={args.per_layer_wd})",
        flush=True,
    )

    per_layer_names = ("lora_in_A", "lora_in_B", "e_emb", "q_res_dma", "q_res_nvme", "layer_film_g", "layer_film_b", "nvme_film_g", "nvme_film_b")
    pg_shared, pg_layer = [], []
    for pname, param in model.named_parameters():
        if any(pname.startswith(k) for k in per_layer_names):
            pg_layer.append(param)
        else:
            pg_shared.append(param)
    opt = torch.optim.AdamW(
        [{"params": pg_shared, "weight_decay": args.weight_decay}, {"params": pg_layer, "weight_decay": args.per_layer_wd}],
        lr=args.lr,
    )
    bs = int(args.batch_size)
    steps_per_ep = (N_TR + bs - 1) // bs
    total_steps = args.epochs * steps_per_ep
    warmup_steps = max(1, int(0.06 * total_steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda st: (st + 1) / warmup_steps if st < warmup_steps
        else 0.04 + 0.96 * 0.5 * (1.0 + math.cos(math.pi * (st - warmup_steps) / max(1, total_steps - warmup_steps))),
    )
    gen = torch.Generator(device=tr_dev).manual_seed(20261203)

    best_val_score = -1.0
    best_sd: dict[str, torch.Tensor] | None = None
    no_improve = 0

    for ep in range(1, args.epochs + 1):
        t_ep = time.monotonic()
        model.train()
        perm = torch.randperm(N_TR, generator=gen, device=tr_dev)
        ep_loss = 0.0
        n_batches = 0
        for s in range(0, N_TR, bs):
            idx = perm[s : s + bs]
            opt.zero_grad(set_to_none=True)
            s_prev = None
            k_hist: list[torch.Tensor] = []
            v_hist: list[torch.Tensor] = []
            loss_sum = torch.tensor(0.0, device=device)
            # Pre-stage batch slice to GPU once per step when training from CPU RAM
            bh = [h_tr[l][idx].to(device, non_blocking=True) for l in range(NUM_LAYERS)]
            bids = [ids_tr[l][idx].to(device, non_blocking=True) for l in range(NUM_LAYERS)]
            bw = [w_tr[l][idx].to(device, non_blocking=True) for l in range(NUM_LAYERS)]
            blg = [lg_tr[l][idx].to(device, non_blocking=True) for l in range(NUM_LAYERS)]
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                for l in range(NUM_LAYERS - 1):
                    td = _dma_tgt(l)
                    h_raw = bh[l].float()
                    h_norm = h_raw * inv_hs[l]
                    w_rn = rw_f32[l + k_nvme] if l < model.n_nvme else None
                    out = model.step_layer(
                        l, h_raw, h_norm, bids[l], bw[l],
                        rw_f32[td], h_scales[l], h_scales[td],
                        s_prev, k_hist, v_hist, w_rn=w_rn,
                    )
                    s_prev = out["s_new"]
                    k_hist.append(out["k_new"])
                    v_hist.append(out["v_new"])

                    hd_tgt_n = bh[td].float() * inv_hs[td]
                    hd_hat = out["hd_hat_n"].float()
                    l_hd = F.mse_loss(hd_hat, hd_tgt_n) + (1.0 - F.cosine_similarity(hd_hat, hd_tgt_n, dim=-1).mean())
                    l_dma = compute_sqrtsoftplus_margin_loss(
                        out["lg_d"].float(), blg[td].float(), bids[td],
                        rb_f32[td], sc_stds[td], model.cal_a_dma[l], model.cal_b_dma[l],
                        miss_masks_gpu[td],
                    )
                    layer_loss = l_dma + 0.5 * l_hd
                    if "lg_n" in out:
                        tn = l + k_nvme
                        hn_tgt_n = bh[tn].float() * inv_hs[l]
                        hn_hat = out["hn_hat_n"].float()
                        l_hn = F.mse_loss(hn_hat, hn_tgt_n) + (1.0 - F.cosine_similarity(hn_hat, hn_tgt_n, dim=-1).mean())
                        l_nvme = compute_sqrtsoftplus_margin_loss(
                            out["lg_n"].float(), blg[tn].float(), bids[tn],
                            rb_f32[tn], sc_stds[tn], model.cal_a_nvme[l], model.cal_b_nvme[l],
                            miss_masks_gpu[tn],
                        )
                        layer_loss = layer_loss + 0.6 * l_nvme + 0.25 * l_hn
                    loss_sum = loss_sum + layer_loss

            loss_avg = loss_sum / float(NUM_LAYERS - 1)
            loss_avg.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            sched.step()
            ep_loss += float(loss_avg.item())
            n_batches += 1

        if True:
            model.eval()
            with torch.no_grad():
                s_prev = None
                k_hist, v_hist = [], []
                m16_d_vals, m16_n_vals, pr_d_vals, pr_n_vals = [], [], [], []
                for l in range(NUM_LAYERS - 1):
                    td = _dma_tgt(l)
                    h_raw = h_val[l].float()
                    w_rn = rw_f32[l + k_nvme] if l < model.n_nvme else None
                    out = model.step_layer(
                        l, h_raw, h_raw * inv_hs[l], ids_val[l], w_val[l],
                        rw_f32[td], h_scales[l], h_scales[td],
                        s_prev, k_hist, v_hist, w_rn=w_rn,
                    )
                    s_prev = out["s_new"]
                    k_hist.append(out["k_new"])
                    v_hist.append(out["v_new"])
                    sc_d = sqrtsoftplus_scores(out["lg_d"], rb_f32[td])
                    p16 = torch.topk(sc_d, 16, dim=-1).indices
                    m16_d_vals.append(float((p16.unsqueeze(-1) == ids_val[td].unsqueeze(1)).any(dim=1).float().sum(-1).mean().item() / TOP_K))
                    mar_d = row_relative_margin(sc_d, TOP_K).cpu().numpy()
                    miss_d = ~vmasks[td]
                    if miss_d.any():
                        yd = np.zeros((N_VAL, NUM_EXPERTS), dtype=np.int8)
                        yd[np.arange(N_VAL)[:, None], val_ids_np[:, td, :]] = 1
                        pr_d_vals.append(_average_precision_binary(mar_d[:, miss_d].reshape(-1), yd[:, miss_d].reshape(-1)))
                    if "lg_n" in out:
                        tn = l + k_nvme
                        sc_n = sqrtsoftplus_scores(out["lg_n"], rb_f32[tn])
                        p16n = torch.topk(sc_n, 16, dim=-1).indices
                        m16_n_vals.append(float((p16n.unsqueeze(-1) == ids_val[tn].unsqueeze(1)).any(dim=1).float().sum(-1).mean().item() / TOP_K))
                        mar_n = row_relative_margin(sc_n, TOP_K).cpu().numpy()
                        miss_n = ~vmasks[tn]
                        if miss_n.any():
                            yn = np.zeros((N_VAL, NUM_EXPERTS), dtype=np.int8)
                            yn[np.arange(N_VAL)[:, None], val_ids_np[:, tn, :]] = 1
                            pr_n_vals.append(_average_precision_binary(mar_n[:, miss_n].reshape(-1), yn[:, miss_n].reshape(-1)))
                val_m16 = float(np.mean(m16_d_vals))
                val_n16 = float(np.mean(m16_n_vals))
                val_prd = float(np.mean(pr_d_vals))
                val_prn = float(np.mean(pr_n_vals))
                val_score = 0.65 * val_prd + 0.35 * val_prn
                if val_score > best_val_score:
                    best_val_score = val_score
                    best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                    no_improve = 0
                else:
                    no_improve += 1
                print(
                    f"[ds41-train] ep {ep:02d}/{args.epochs} ({time.monotonic()-t_ep:.1f}s) "
                    f"loss={ep_loss/n_batches:.4f} val_dma_m16={100*val_m16:.2f}% val_dma_PR={100*val_prd:.2f}% "
                    f"val_nvme_m16={100*val_n16:.2f}% val_nvme_PR={100*val_prn:.2f}% best_PR={100*best_val_score:.2f}%",
                    flush=True,
                )
                if no_improve >= args.patience:
                    print(f"[ds41-train] early stopping after {no_improve} epochs without PR improvement", flush=True)
                    break

    assert best_sd is not None
    torch.save(best_sd, args.output_dir / "best_raw_state_dict.pt")
    sd = best_sd
    gd_list = [float(sd["gamma_dma"][l].item()) for l in range(NUM_LAYERS - 1)]
    gn_list = [float(sd["gamma_nvme"][l].item()) if l < NUM_LAYERS - k_nvme else 1.0 for l in range(NUM_LAYERS - 1)]

    # Algebraic folding into BF16 checkpoint matching tiered_moe_offload.cu schema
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

        qd_w = hs_f[td] * (rw_f32[td] @ p_out_d_w) + sd["q_res_dma"][l].to(device=device, dtype=torch.float32)
        qd_b = hs_f[td] * (p_out_d_b[l] @ rw_f32[td].T) + sd["q_res_dma_b"][l].to(device=device, dtype=torch.float32)
        exported[f"L{l}.q_dma_w"] = qd_w.to(torch.bfloat16).cpu().contiguous()
        exported[f"L{l}.q_dma_b"] = qd_b.to(torch.bfloat16).cpu().contiguous()
        if l < NUM_LAYERS - k_nvme:
            tn = l + k_nvme
            exported[f"L{l}.nv_film_g"] = sd["nvme_film_g"][l].to(torch.bfloat16).contiguous()
            exported[f"L{l}.nv_film_b"] = sd["nvme_film_b"][l].to(torch.bfloat16).contiguous()
            qn_w = hs_f[l] * (rw_f32[tn] @ p_out_n_w) + sd["q_res_nvme"][l].to(device=device, dtype=torch.float32)
            exported[f"L{l}.q_nvme_w"] = qn_w.to(torch.bfloat16).cpu().contiguous()
            exported[f"L{l}.q_nvme_b"] = sd["q_res_nvme_b"][l].to(torch.bfloat16).contiguous()

    # Per-layer validation-only residual shrinkage toward direct projection (zero runtime cost,
    # folds algebraically into gamma/q_w/q_b; strictly fit on val_decode, never ood_decode).
    with torch.no_grad():
        def _extract_val_feats() -> tuple[dict[int, torch.Tensor], dict[int, torch.Tensor]]:
            dev = h_val[0].device
            def g(name: str) -> torch.Tensor:
                return exported[name].to(device=dev, dtype=torch.bfloat16)
            p_in, e_up = g("shared.p_in"), g("shared.e_up")
            gru_ns, gru_nu = g("shared.gru_ns").float(), g("shared.gru_nu").float()
            gz_w, gz_b = g("shared.gru_gz_w"), g("shared.gru_gz_b").float()
            gr_w, gr_b = g("shared.gru_gr_w"), g("shared.gru_gr_b").float()
            gc_w, gc_b = g("shared.gru_gc_w"), g("shared.gru_gc_b").float()
            da_nw = g("shared.da_nw").float()
            da_qw, da_kvw, da_ow = g("shared.da_qw"), g("shared.da_kvw"), g("shared.da_ow")
            b_w = [
                (g(f"shared.b{i}.nw").float(), g(f"shared.b{i}.gw"), g(f"shared.b{i}.gb").float(),
                 g(f"shared.b{i}.uw"), g(f"shared.b{i}.ub").float(), g(f"shared.b{i}.dw"))
                for i in range(4)
            ]
            nv_w = (g("shared.nv.nw").float(), g("shared.nv.gw"), g("shared.nv.gb").float(),
                    g("shared.nv.uw"), g("shared.nv.ub").float(), g("shared.nv.dw"))
            def rms(x: torch.Tensor, nw: torch.Tensor) -> torch.Tensor:
                return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + 1e-5) * nw
            def swiglu(x: torch.Tensor, bw: tuple, fg: torch.Tensor, fb: torch.Tensor) -> torch.Tensor:
                nw, gw, gb, uw, ub, dw = bw
                xn = (rms(x, nw) * (1.0 + fg) + fb).to(torch.bfloat16)
                mid = (F.silu(xn.float() @ gw.float().T + gb) * (xn.float() @ uw.float().T + ub)).to(torch.bfloat16)
                return x + mid.float() @ dw.float().T
            s_p: torch.Tensor | None = None
            kh: list[torch.Tensor] = []
            vh: list[torch.Tensor] = []
            fd: dict[int, torch.Tensor] = {}
            fn: dict[int, torch.Tensor] = {}
            for l in range(NUM_LAYERS - 1):
                hl = h_val[l]
                u = (hl.float() @ p_in.float().T) * inv_hs[l]
                u = u + (hl.float() @ g(f"L{l}.lora_a").float().T).to(torch.bfloat16).float() @ g(f"L{l}.lora_b").float().T
                u = u + g(f"L{l}.p_in_b").float()
                es = (g(f"L{l}.e_emb")[ids_val[l]].float() * w_val[l].float().unsqueeze(-1)).sum(dim=1).to(torch.bfloat16)
                u = u + es.float() @ e_up.float().T
                if s_p is None:
                    sn = u
                else:
                    s_n, u_n = rms(s_p, gru_ns), rms(u, gru_nu)
                    cz = torch.cat([s_n, u_n], dim=-1).to(torch.bfloat16)
                    z = torch.sigmoid(cz.float() @ gz_w.float().T + gz_b)
                    r = torch.sigmoid(cz.float() @ gr_w.float().T + gr_b)
                    cc = torch.cat([r * s_n, u_n], dim=-1).to(torch.bfloat16)
                    sn = (1.0 - z) * s_p + z * F.silu(cc.float() @ gc_w.float().T + gc_b)
                s_p = sn
                sda = rms(sn, da_nw).to(torch.bfloat16)
                q = (sda.float() @ da_qw.float().T).view(N_VAL, 4, 64)
                kv = (sda.float() @ da_kvw.float().T).view(N_VAL, 2, 4, 64)
                kh.append(kv[:, 0]); vh.append(kv[:, 1])
                att = torch.softmax((q.unsqueeze(2) * torch.stack(kh, dim=2)).sum(dim=-1) * 0.125, dim=-1)
                ctx = (att.unsqueeze(-1) * torch.stack(vh, dim=2)).sum(dim=2).reshape(N_VAL, 256).to(torch.bfloat16)
                ft = sn + ctx.float() @ da_ow.float().T
                fg, fb = g(f"L{l}.film_g").float(), g(f"L{l}.film_b").float()
                for bi in range(4):
                    ft = swiglu(ft, b_w[bi], fg[bi], fb[bi])
                fd[l] = ft.to(torch.bfloat16)
                if l < NUM_LAYERS - k_nvme:
                    fn[l] = swiglu(ft, nv_w, g(f"L{l}.nv_film_g").float(), g(f"L{l}.nv_film_b").float()).to(torch.bfloat16)
            return fd, fn

        v_fd, v_fn = _extract_val_feats()
        shrink_d, shrink_n = [], []
        for l in range(NUM_LAYERS - 1):
            td = _dma_tgt(l)
            miss_d = ~vmasks[td]
            if miss_d.any():
                yd = np.zeros((N_VAL, NUM_EXPERTS), dtype=np.int8)
                yd[np.arange(N_VAL)[:, None], val_ids_np[:, td, :]] = 1
                yd_m = yd[:, miss_d].reshape(-1)
                dir_lg = h_val[l].float() @ rw_bf16[td].float().T
                qd_w_f = exported[f"L{l}.q_dma_w"].to(device=device, dtype=torch.float32)
                qd_b_f = exported[f"L{l}.q_dma_b"].to(device=device, dtype=torch.float32)
                res_lg = v_fd[l].float() @ qd_w_f.T + qd_b_f
                best_s, best_pr = 1.0, -1.0
                for s in (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0):
                    g_eff = (1.0 - s) + s * gd_list[l]
                    sc = sqrtsoftplus_scores(g_eff * dir_lg + s * res_lg, rb_f32[td])
                    mar = row_relative_margin(sc, TOP_K).cpu().numpy()[:, miss_d].reshape(-1)
                    pr = _average_precision_binary(mar, yd_m)
                    if pr > best_pr + 1e-6:
                        best_pr, best_s = pr, s
                if best_s < 1.0:
                    gd_list[l] = (1.0 - best_s) + best_s * gd_list[l]
                    exported[f"L{l}.q_dma_w"] = (exported[f"L{l}.q_dma_w"].float() * best_s).to(torch.bfloat16).contiguous()
                    exported[f"L{l}.q_dma_b"] = (exported[f"L{l}.q_dma_b"].float() * best_s).to(torch.bfloat16).contiguous()
                shrink_d.append(round(best_s, 1))
            else:
                shrink_d.append(1.0)
            if l < NUM_LAYERS - k_nvme:
                tn = l + k_nvme
                miss_n = ~vmasks[tn]
                if miss_n.any():
                    yn = np.zeros((N_VAL, NUM_EXPERTS), dtype=np.int8)
                    yn[np.arange(N_VAL)[:, None], val_ids_np[:, tn, :]] = 1
                    yn_m = yn[:, miss_n].reshape(-1)
                    dir_lg = h_val[l].float() @ rw_bf16[tn].float().T
                    qn_w_f = exported[f"L{l}.q_nvme_w"].to(device=device, dtype=torch.float32)
                    qn_b_f = exported[f"L{l}.q_nvme_b"].to(device=device, dtype=torch.float32)
                    res_lg = v_fn[l].float() @ qn_w_f.T + qn_b_f
                    best_s, best_pr = 1.0, -1.0
                    for s in (0.0, 0.2, 0.4, 0.6, 0.8, 1.0):
                        g_eff = (1.0 - s) + s * gn_list[l]
                        sc = sqrtsoftplus_scores(g_eff * dir_lg + s * res_lg, rb_f32[tn])
                        mar = row_relative_margin(sc, TOP_K).cpu().numpy()[:, miss_n].reshape(-1)
                        pr = _average_precision_binary(mar, yn_m)
                        if pr > best_pr + 1e-6:
                            best_pr, best_s = pr, s
                    if best_s < 1.0:
                        gn_list[l] = (1.0 - best_s) + best_s * gn_list[l]
                        exported[f"L{l}.q_nvme_w"] = (exported[f"L{l}.q_nvme_w"].float() * best_s).to(torch.bfloat16).contiguous()
                        exported[f"L{l}.q_nvme_b"] = (exported[f"L{l}.q_nvme_b"].float() * best_s).to(torch.bfloat16).contiguous()
                    shrink_n.append(round(best_s, 1))
                else:
                    shrink_n.append(1.0)
        print(f"[ds41-train] val-only shrinkage applied: dma_mean_s={np.mean(shrink_d):.2f} (shrunk={sum(x<1.0 for x in shrink_d)}/39), nvme_mean_s={np.mean(shrink_n):.2f}", flush=True)

    val_dma, val_nvme = _infer_folded_bf16(exported, inv_hs, gd_list, gn_list, k_dma, h_val, ids_val, w_val, rw_bf16, rb_f32)
    tst_dma, tst_nvme = _infer_folded_bf16(exported, inv_hs, gd_list, gn_list, k_dma, h_test, ids_test, w_test, rw_bf16, rb_f32)

    metrics: dict[str, Any] = {}
    reg_d, reg_n = [], []
    probs_ood_dma: dict[int, np.ndarray] = {}
    probs_ood_nvme: dict[int, np.ndarray] = {}
    for l in range(NUM_LAYERS - 1):
        td = _dma_tgt(l)
        with torch.no_grad():
            dir_v = sqrtsoftplus_scores(h_val[l].float() @ rw_bf16[td].float().T, rb_f32[td])
            dir_t = sqrtsoftplus_scores(h_test[l].float() @ rw_bf16[td].float().T, rb_f32[td])
            dir_dm = evaluate_ds41_horizon(row_relative_margin(dir_v, TOP_K), ids_val[td], row_relative_margin(dir_t, TOP_K), ids_test[td], vmasks[td])

            vd_m = row_relative_margin(val_dma[l], TOP_K)
            td_m = row_relative_margin(tst_dma[l], TOP_K)
            cal_ad, cal_bd = _fit_calibration_platt(vd_m, ids_val[td])
            dm = evaluate_ds41_horizon(vd_m, ids_val[td], td_m, ids_test[td], vmasks[td], alpha_beta=(cal_ad, cal_bd))
            probs_ood_dma[l] = torch.sigmoid(cal_ad * td_m + cal_bd).cpu().numpy().astype(np.float32)
            if dm["miss_pr_auc"] + 1e-6 < dir_dm["miss_pr_auc"]:
                reg_d.append(f"L{l:02d}")

            if l < NUM_LAYERS - k_nvme:
                tn = l + k_nvme
                dir_vn = sqrtsoftplus_scores(h_val[l].float() @ rw_bf16[tn].float().T, rb_f32[tn])
                dir_tn = sqrtsoftplus_scores(h_test[l].float() @ rw_bf16[tn].float().T, rb_f32[tn])
                dir_nm = evaluate_ds41_horizon(row_relative_margin(dir_vn, TOP_K), ids_val[tn], row_relative_margin(dir_tn, TOP_K), ids_test[tn], vmasks[tn])

                vn_m = row_relative_margin(val_nvme[l], TOP_K)
                tn_m = row_relative_margin(tst_nvme[l], TOP_K)
                cal_an, cal_bn = _fit_calibration_platt(vn_m, ids_val[tn])
                nm = evaluate_ds41_horizon(vn_m, ids_val[tn], tn_m, ids_test[tn], vmasks[tn], alpha_beta=(cal_an, cal_bn))
                probs_ood_nvme[l] = torch.sigmoid(cal_an * tn_m + cal_bn).cpu().numpy().astype(np.float32)
                if nm["miss_pr_auc"] + 1e-6 < dir_nm["miss_pr_auc"]:
                    reg_n.append(f"L{l:02d}")
            else:
                cal_an, cal_bn = 0.0, 0.0
                dir_nm = nm = None

        exported[f"L{l}.meta"] = torch.tensor([gd_list[l], gn_list[l], cal_ad, cal_bd, cal_an, cal_bn, inv_hs[l]], dtype=torch.float32)
        metrics[f"L{l:02d}"] = {"direct_dma": dir_dm, "dma": dm, "direct_nvme": dir_nm, "nvme": nm}

    lk = [f"L{l:02d}" for l in range(NUM_LAYERS - 1)]
    nk = [f"L{l:02d}" for l in range(NUM_LAYERS - k_nvme)]
    print(
        f"\n[Folded BF16 DeepSeek-V4.1 ShadowRecur OOD test (k_dma={k_dma}, k_nvme={k_nvme})]\n"
        f"  DMA  k={k_dma} (39L): m16 {100*np.mean([metrics[k]['direct_dma']['m16_rec'] for k in lk]):.2f}%->{100*np.mean([metrics[k]['dma']['m16_rec'] for k in lk]):.2f}% | "
        f"marPR {100*np.mean([metrics[k]['direct_dma']['miss_pr_auc'] for k in lk]):.2f}%->{100*np.mean([metrics[k]['dma']['miss_pr_auc'] for k in lk]):.2f}% | "
        f"W4@10%FP {100*np.mean([metrics[k]['direct_dma']['w4_cov_at_10pct_fp'] for k in lk]):.2f}%->{100*np.mean([metrics[k]['dma']['w4_cov_at_10pct_fp'] for k in lk]):.2f}% | reg={reg_d}\n"
        f"  NVMe k={k_nvme} (36L): m16 {100*np.mean([metrics[k]['direct_nvme']['m16_rec'] for k in nk]):.2f}%->{100*np.mean([metrics[k]['nvme']['m16_rec'] for k in nk]):.2f}% | "
        f"marPR {100*np.mean([metrics[k]['direct_nvme']['miss_pr_auc'] for k in nk]):.2f}%->{100*np.mean([metrics[k]['nvme']['miss_pr_auc'] for k in nk]):.2f}% | "
        f"W4@10%FP {100*np.mean([metrics[k]['direct_nvme']['w4_cov_at_10pct_fp'] for k in nk]):.2f}%->{100*np.mean([metrics[k]['nvme']['w4_cov_at_10pct_fp'] for k in nk]):.2f}% | reg={reg_n}",
        flush=True,
    )

    # Train 4 R=256 margin-calibrated Embed-Reshapers (L00..L03)
    emb_tr = torch.from_numpy(np.array(tr_emb_np[:N_TR], copy=True)).view(torch.bfloat16).to(device)
    emb_val = torch.from_numpy(val_emb_np.copy()).view(torch.bfloat16).to(device)
    emb_test = torch.from_numpy(ood_emb_np.copy()).view(torch.bfloat16).to(device)
    e_scale = emb_tr.float().pow(2).mean().sqrt().clamp(min=1e-4)

    for el in (0, 1, 2, 3):
        t0 = time.monotonic()
        tlg = lg_tr[el].to(device)
        ttk = ids_tr[el].to(device)
        w_tgt = rw_f32[el]
        b_tgt = rb_f32[el]
        enet = DeepSeek41EmbedReshaper(r=256, dropout=0.05).to(device)
        opt_e = torch.optim.AdamW(enet.parameters(), lr=2.0e-3, weight_decay=1.5e-2)
        ep_e = 28
        bs_e = 1024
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
                loss = compute_sqrtsoftplus_margin_loss(
                    enet.gamma.float() * (eb @ w_tgt.T) + de.float(),
                    tlg[idx].float(), ttk[idx], b_tgt, sc_stds[el],
                    enet.cal_alpha, enet.cal_beta, miss_masks_gpu[el],
                )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(enet.parameters(), 2.0)
                opt_e.step()
                sch_e.step()
            if ep % 4 == 0 or ep == ep_e:
                enet.eval()
                with torch.no_grad():
                    ev_lg = enet.gamma.float() * (emb_val.float() @ w_tgt.T) + enet(emb_val.float() / e_scale).float()
                    ev_sc = sqrtsoftplus_scores(ev_lg, b_tgt)
                    r16 = float((torch.topk(ev_sc, 16, dim=-1).indices.unsqueeze(-1) == ids_val[el].unsqueeze(1)).any(dim=1).float().sum(-1).mean().item() / TOP_K)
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
                lg = ge * (et.float() @ rw_bf16[el].float().T) + fe.float() @ fc2_w.float().T + fc2_b.float()
                return sqrtsoftplus_scores(lg, b_tgt)
            ev_b = row_relative_margin(_re(emb_val), TOP_K)
            et_b = row_relative_margin(_re(emb_test), TOP_K)
            cal_a, cal_b = _fit_calibration_platt(ev_b, ids_val[el])
            em = evaluate_ds41_horizon(ev_b, ids_val[el], et_b, ids_test[el], vmasks[el], alpha_beta=(cal_a, cal_b))
        exported[f"embed_L{el}.fc1_w"] = fc1_w.cpu().contiguous()
        exported[f"embed_L{el}.fc1_b"] = fc1_b.cpu().contiguous()
        exported[f"embed_L{el}.fc2_w"] = fc2_w.cpu().contiguous()
        exported[f"embed_L{el}.fc2_b"] = fc2_b.cpu().contiguous()
        exported[f"embed_L{el}.meta"] = torch.tensor([ge, cal_a, cal_b, float(TOP_K)], dtype=torch.float32)
        metrics[f"embed_L{el}"] = {"gamma": round(ge, 4), "pred": em}
        print(
            f"[ds41 Embed-L{el}] ({time.monotonic()-t0:.1f}s) "
            f"m16={100*em['m16_rec']:.2f}% marPR={100*em['miss_pr_auc']:.2f}% W4@10%FP={100*em['w4_cov_at_10pct_fp']:.2f}%",
            flush=True,
        )

    layer_w_t = torch.from_numpy(kw_np).to(torch.float32).contiguous()
    prio_t = torch.from_numpy(prio_np).to(torch.int32).contiguous()
    exported["knapsack.layer_weights"] = layer_w_t
    exported["knapsack.priority_order"] = prio_t
    exported["predictor.k_dma"] = torch.tensor([k_dma], dtype=torch.int32)
    exported["predictor.k_nvme"] = torch.tensor([k_nvme], dtype=torch.int32)

    # Validate against runtime checkpoint contract!
    from hyperflare_recipes.components.tiered_moe_offload import validate_offload_checkpoint

    info = validate_offload_checkpoint(
        exported, num_layers=NUM_LAYERS, num_experts=NUM_EXPERTS, hidden_size=HIDDEN_SIZE, require_shadow_recur=True,
    )
    print(f"[ds41-train] validate_offload_checkpoint PASSED: {info}", flush=True)

    # Run TP2 timeline simulation across 128 GiB (RAM=40), 256 GiB (RAM=100), and full-RAM (RAM=136) hosts
    sim_results: dict[str, Any] = {}
    for host_name, ram_gib in (("host_128g_ram40", 40.0), ("host_256g_ram100", 100.0), ("host_fullram136", 136.0)):
        sim_results[host_name] = {
            "decode_W1_learned": simulate_tp2_timeline(
                ids_test=ood_ids_np, req_test=ood_req_np, knap_weights=kw_np, prio_order=prio_np,
                probs_dma=probs_ood_dma, probs_nvme=probs_ood_nvme, k_dma=k_dma, k_nvme=k_nvme,
                vram_gib=args.vram_gib, ram_gib=ram_gib, w_spec=1, acc_toks_per_step=1.0,
                base_layer_ms=0.38, tau_dma=0.35, tau_nvme=0.30,
            ),
            "dspark_W6_learned": simulate_tp2_timeline(
                ids_test=ood_ids_np, req_test=ood_req_np, knap_weights=kw_np, prio_order=prio_np,
                probs_dma=probs_ood_dma, probs_nvme=probs_ood_nvme, k_dma=k_dma, k_nvme=k_nvme,
                vram_gib=args.vram_gib, ram_gib=ram_gib, w_spec=6, acc_toks_per_step=3.8,
                base_layer_ms=0.58, tau_dma=0.35, tau_nvme=0.30,
            ),
        }
    metrics["tp2_timeline_sim"] = sim_results
    print(f"[ds41-train] TP2 timeline sim (k_dma={k_dma}): {json.dumps(sim_results, indent=2)}", flush=True)

    knap_profile = {
        "model": "DeepSeek-V4.1-Flash",
        "num_layers": NUM_LAYERS,
        "num_experts": NUM_EXPERTS,
        "slab_bytes_tp2": SLAB_BYTES_TP2,
        "target_vram_gib": args.vram_gib,
        "persist_slots": persist_slots,
        "layer_weights": [round(float(x), 6) for x in kw_np.tolist()],
        "layer_alloc_slots": [int(x) for x in alloc_np.tolist()],
    }

    out_model = args.output_dir / "deepseek41_shadow_recur.safetensors"
    out_knap = args.output_dir / "deepseek41_knapsack.safetensors"
    save_file(exported, str(out_model))
    save_file({
        "knapsack.layer_weights": layer_w_t,
        "knapsack.priority_order": prio_t,
        "predictor.k_dma": torch.tensor([k_dma], dtype=torch.int32),
        "predictor.k_nvme": torch.tensor([k_nvme], dtype=torch.int32),
    }, str(out_knap))
    (args.output_dir / "deepseek41_knapsack_profile.json").write_text(json.dumps(knap_profile, indent=2))
    (args.output_dir / "deepseek41_v4_metrics.json").write_text(json.dumps(metrics, indent=2))
    print(
        f"[ds41-train] DONE in {time.monotonic()-t_start:.1f}s | wrote {out_model} "
        f"({out_model.stat().st_size / (1 << 20):.1f} MiB, {len(exported)} tensors)",
        flush=True,
    )


if __name__ == "__main__":
    main()
