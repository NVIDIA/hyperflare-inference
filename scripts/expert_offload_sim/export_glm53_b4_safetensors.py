# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Fold the trained GLM-5.3 ShadowRecurDepthAttn checkpoint into runtime BF16 safetensors.

Algebraically folds the dense 4096-D hidden-state distillation projections into
per-layer Q_eff_dma and Q_eff_nvme matrices, folds 1/h_scale into per-layer
LoRA input weights, fits row-relative top-8 margin Platt calibration over held-out
val_dec trajectories using exact BF16-exported forward inference, trains four
R=256 margin-calibrated Embed-Reshapers (L00..L03) on 1,048,576 tokens, and
writes both glm53_shadow_recur_b4.safetensors and glm53_knapsack_k1.safetensors.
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

from scripts.expert_offload_sim.capture_glm53_traces import (
    HIDDEN_SIZE,
    NUM_EXPERTS,
    NUM_MOE_LAYERS,
    TOP_K,
)
from scripts.expert_offload_sim.shadow_recur_common import (
    _fit_calibration_platt,
    compute_margin_loss,
    evaluate_horizon,
    row_relative_margin,
)

DEFAULT_CKPT = Path("/data/flare-offload-research/predictors/glm53_round_b/B4_fixed.pt")
DEFAULT_DATA_DIR = Path("/data/flare-offload-research/traces/glm53_1m")
DEFAULT_OUT_DIR = Path("/data/flare-offload-research/predictors/glm53_v4")


class MarginEmbedReshaper(nn.Module):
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


def _rms_norm_f32(x: torch.Tensor, nw_bf16: torch.Tensor) -> torch.Tensor:
    return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + 1e-5) * nw_bf16.float()


@torch.no_grad()
def _infer_folded_bf16_ood(
    exported: dict[str, torch.Tensor],
    inv_h_scales: list[float],
    gammas_1: list[float],
    gammas_4: list[float],
    h_list: list[torch.Tensor],
    ids_list: list[torch.Tensor],
    w_list: list[torch.Tensor],
    rw_bf16: torch.Tensor,
    rb_f32: torch.Tensor,
) -> tuple[dict[int, torch.Tensor], dict[int, torch.Tensor]]:
    """Exact mirror of tiered_moe_predict_shadow_recur_and_issue in FP32 over BF16 weights."""
    device = rw_bf16.device
    sh_pin = exported["shared.p_in"].to(device)
    sh_eup = exported["shared.e_up"].to(device)
    gru_ns = exported["shared.gru_ns"].to(device)
    gru_nu = exported["shared.gru_nu"].to(device)
    gru_gz_w = exported["shared.gru_gz_w"].to(device)
    gru_gz_b = exported["shared.gru_gz_b"].to(device)
    gru_gr_w = exported["shared.gru_gr_w"].to(device)
    gru_gr_b = exported["shared.gru_gr_b"].to(device)
    gru_gc_w = exported["shared.gru_gc_w"].to(device)
    gru_gc_b = exported["shared.gru_gc_b"].to(device)
    da_nw = exported["shared.da_nw"].to(device)
    da_qw = exported["shared.da_qw"].to(device)
    da_kvw = exported["shared.da_kvw"].to(device)
    da_ow = exported["shared.da_ow"].to(device)
    blocks = [
        tuple(exported[f"shared.b{bi}.{suf}"].to(device) for suf in ("nw", "gw", "gb", "uw", "ub", "dw"))
        for bi in range(4)
    ]
    nv_blk = tuple(exported[f"shared.nv.{suf}"].to(device) for suf in ("nw", "gw", "gb", "uw", "ub", "dw"))

    s_state: torch.Tensor | None = None
    k_hist: list[torch.Tensor] = []
    v_hist: list[torch.Tensor] = []
    sc_dma: dict[int, torch.Tensor] = {}
    sc_nvme: dict[int, torch.Tensor] = {}

    for l in range(NUM_MOE_LAYERS - 1):
        h_bf = h_list[l]
        h_f = h_bf.float()
        ids = ids_list[l]
        w = w_list[l].float()

        lora_a = exported[f"L{l}.lora_a"].to(device)
        lora_b = exported[f"L{l}.lora_b"].to(device)
        p_in_b = exported[f"L{l}.p_in_b"].to(device)
        e_emb = exported[f"L{l}.e_emb"].to(device)
        film_g = exported[f"L{l}.film_g"].to(device)
        film_b = exported[f"L{l}.film_b"].to(device)
        q_dma_w = exported[f"L{l}.q_dma_w"].to(device)
        q_dma_b = exported[f"L{l}.q_dma_b"].to(device)

        a = h_f @ lora_a.float().T
        e_sum = (e_emb.float()[ids] * w.unsqueeze(-1)).sum(dim=1)
        u = inv_h_scales[l] * (h_f @ sh_pin.float().T) + (a @ lora_b.float().T) + (e_sum @ sh_eup.float().T) + p_in_b.float()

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
        k_new = kv[:, :, 0].transpose(1, 2)
        v_new = kv[:, :, 1].transpose(1, 2)
        k_hist.append(k_new)
        v_hist.append(v_new)
        k_all = torch.cat(k_hist, dim=2)
        v_all = torch.cat(v_hist, dim=2)
        attn = F.scaled_dot_product_attention(q, k_all, v_all).transpose(1, 2).reshape(B, 256)
        cur = s_state + (attn @ da_ow.float().T)

        for bi, (nw, gw, gb, uw, ub, dw) in enumerate(blocks):
            cn = _rms_norm_f32(cur, nw)
            cn = cn * (1.0 + film_g[bi].float()) + film_b[bi].float()
            mid = F.silu(cn @ gw.float().T + gb.float()) * (cn @ uw.float().T + ub.float())
            cur = cur + (mid @ dw.float().T)

        feat_dma = cur.to(torch.bfloat16)
        lg_d = gammas_1[l] * (h_f @ rw_bf16[l + 1].float().T) + (feat_dma.float() @ q_dma_w.float().T) + q_dma_b.float()
        sc_dma[l] = torch.sigmoid(lg_d) + rb_f32[l + 1]

        if l < NUM_MOE_LAYERS - 4:
            nv_fg = exported[f"L{l}.nv_film_g"].to(device)
            nv_fb = exported[f"L{l}.nv_film_b"].to(device)
            q_nvme_w = exported[f"L{l}.q_nvme_w"].to(device)
            q_nvme_b = exported[f"L{l}.q_nvme_b"].to(device)
            nw, gw, gb, uw, ub, dw = nv_blk
            cn = _rms_norm_f32(cur, nw)
            cn = cn * (1.0 + nv_fg.float()) + nv_fb.float()
            mid = F.silu(cn @ gw.float().T + gb.float()) * (cn @ uw.float().T + ub.float())
            feat_nv = (cur + (mid @ dw.float().T)).to(torch.bfloat16)
            lg_n = gammas_4[l] * (h_f @ rw_bf16[l + 4].float().T) + (feat_nv.float() @ q_nvme_w.float().T) + q_nvme_b.float()
            sc_nvme[l] = torch.sigmoid(lg_n) + rb_f32[l + 4]

    return sc_dma, sc_nvme


def main() -> None:
    p = argparse.ArgumentParser(description="Export folded GLM-5.3 ShadowRecurDepthAttn runtime safetensors.")
    p.add_argument("--ckpt", type=Path, default=DEFAULT_CKPT)
    p.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    p.add_argument("--output-dir", type=Path, default=DEFAULT_OUT_DIR)
    p.add_argument("--embed-r", type=int, default=256)
    p.add_argument("--embed-epochs", type=int, default=24)
    args = p.parse_args()

    device = torch.device("cuda:0")
    tr_dir = args.data_dir / "train_shards"
    ood_dir = args.data_dir / "ood_decode"
    args.output_dir.mkdir(parents=True, exist_ok=True)

    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=True)
    sd: dict[str, torch.Tensor] = ckpt["state_dict"]
    h_scales: list[float] = ckpt["h_scales"]
    cfg = ckpt["cfg"]
    assert cfg["depth_attn"] and not cfg["full_pin"] and cfg["n_blocks"] == 4 and cfg["dma_k"] == 1, f"Unexpected cfg: {cfg}"

    rw_f32 = torch.from_numpy(np.load(tr_dir / "router_weights.npy")).to(device=device, dtype=torch.float32)
    rw_bf16 = rw_f32.to(torch.bfloat16)
    rb_f32 = torch.from_numpy(np.load(tr_dir / "router_biases.npy")).to(device=device, dtype=torch.float32)
    knap = json.loads((tr_dir / "glm53_knapsack_profile.json").read_text())
    prio = np.load(tr_dir / "knapsack_priority_order.npy")
    layer_w = np.load(tr_dir / "knapsack_layer_weights.npy").astype(np.float32)

    vmasks = []
    miss_masks_gpu = []
    for l in range(NUM_MOE_LAYERS):
        m = np.zeros(NUM_EXPERTS, dtype=bool)
        m[prio[l, : int(knap["alloc_32pct"][l])]] = True
        vmasks.append(m)
        miss_masks_gpu.append(torch.from_numpy(~m).to(device))

    # 1. Pack 44 shared BF16 weights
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

    # 2. Algebraically fold per-layer input scale and dense 4096-D output projections into BF16
    p_out_h1_w = sd["p_out_h1.weight"].to(device=device, dtype=torch.float32)
    p_out_h1_b = sd["p_out_h1_bias"].to(device=device, dtype=torch.float32)
    p_out_h4_w = sd["p_out_h4.weight"].to(device=device, dtype=torch.float32)
    inv_h_scales: list[float] = []
    gammas_1 = [float(sd["gamma_1"][l].item()) for l in range(NUM_MOE_LAYERS - 1)]
    gammas_4 = [float(sd["gamma_4"][l].item()) if l < NUM_MOE_LAYERS - 4 else 1.0 for l in range(NUM_MOE_LAYERS - 1)]

    for l in range(NUM_MOE_LAYERS - 1):
        inv_hs = 1.0 / h_scales[l]
        inv_h_scales.append(inv_hs)
        exported[f"L{l}.lora_a"] = (sd["lora_in_A"][l].float() * inv_hs).to(torch.bfloat16).contiguous()
        exported[f"L{l}.lora_b"] = sd["lora_in_B"][l].to(torch.bfloat16).contiguous()
        exported[f"L{l}.p_in_b"] = sd["p_in_b"][l].to(torch.bfloat16).contiguous()
        exported[f"L{l}.e_emb"] = sd["e_emb"][l].to(torch.bfloat16).contiguous()
        exported[f"L{l}.film_g"] = sd["layer_film_g"][l].to(torch.bfloat16).contiguous()
        exported[f"L{l}.film_b"] = sd["layer_film_b"][l].to(torch.bfloat16).contiguous()

        q1_w = h_scales[l + 1] * (rw_f32[l + 1] @ p_out_h1_w) + sd["q_res_1"][l].to(device=device, dtype=torch.float32)
        q1_b = h_scales[l + 1] * (p_out_h1_b[l] @ rw_f32[l + 1].T) + sd["q_res_1_b"][l].to(device=device, dtype=torch.float32)
        exported[f"L{l}.q_dma_w"] = q1_w.to(torch.bfloat16).cpu().contiguous()
        exported[f"L{l}.q_dma_b"] = q1_b.to(torch.bfloat16).cpu().contiguous()

        if l < NUM_MOE_LAYERS - 4:
            exported[f"L{l}.nv_film_g"] = sd["nvme_film_g"][l].to(torch.bfloat16).contiguous()
            exported[f"L{l}.nv_film_b"] = sd["nvme_film_b"][l].to(torch.bfloat16).contiguous()
            q4_w = h_scales[l] * (rw_f32[l + 4] @ p_out_h4_w) + sd["q_res_4"][l].to(device=device, dtype=torch.float32)
            q4_b = sd["q_res_4_b"][l].to(torch.bfloat16).contiguous()
            exported[f"L{l}.q_nvme_w"] = q4_w.to(torch.bfloat16).cpu().contiguous()
            exported[f"L{l}.q_nvme_b"] = q4_b

    # 3. Verify exact folded BF16 predictions on OOD val_dec / test_dec and fit margin Platt calibration
    seq_ids = np.load(ood_dir / "seq_ids.npy")
    uniq = np.unique(seq_ids)
    val_seqs = set(uniq[: len(uniq) // 2].tolist())
    is_val = np.array([int(s) in val_seqs for s in seq_ids], dtype=bool)
    is_test = ~is_val
    seq_test = seq_ids[is_test]

    h_val = [torch.from_numpy(np.array(np.load(ood_dir / f"h_L{l:02d}.npy")[is_val], copy=True)).view(torch.bfloat16).to(device) for l in range(NUM_MOE_LAYERS)]
    h_test = [torch.from_numpy(np.array(np.load(ood_dir / f"h_L{l:02d}.npy")[is_test], copy=True)).view(torch.bfloat16).to(device) for l in range(NUM_MOE_LAYERS)]
    ids_val = [torch.from_numpy(np.load(ood_dir / f"ids_L{l:02d}.npy")[is_val]).long().to(device) for l in range(NUM_MOE_LAYERS)]
    ids_test = [torch.from_numpy(np.load(ood_dir / f"ids_L{l:02d}.npy")[is_test]).long().to(device) for l in range(NUM_MOE_LAYERS)]
    w_val = [torch.from_numpy(np.load(ood_dir / f"w_L{l:02d}.npy")[is_val]).to(torch.bfloat16).to(device) for l in range(NUM_MOE_LAYERS)]
    w_test = [torch.from_numpy(np.load(ood_dir / f"w_L{l:02d}.npy")[is_test]).to(torch.bfloat16).to(device) for l in range(NUM_MOE_LAYERS)]

    # Precompute folded feat_dma [N, D] and feat_nvme [N, D] on val_dec so we can select
    # per-layer shrinkage strictly on val_dec (never peeking at test_dec) without rerunning the trunk.
    val_dma, val_nvme = _infer_folded_bf16_ood(exported, inv_h_scales, gammas_1, gammas_4, h_val, ids_val, w_val, rw_bf16, rb_f32)
    tst_dma, tst_nvme = _infer_folded_bf16_ood(exported, inv_h_scales, gammas_1, gammas_4, h_test, ids_test, w_test, rw_bf16, rb_f32)

    metrics: dict[str, Any] = {}
    reg_dma: list[str] = []
    reg_nvme: list[str] = []

    for l in range(NUM_MOE_LAYERS - 1):
        with torch.no_grad():
            dir_v_raw = torch.sigmoid(h_val[l].float() @ rw_bf16[l + 1].float().T) + rb_f32[l + 1]
            dir_t_raw = torch.sigmoid(h_test[l].float() @ rw_bf16[l + 1].float().T) + rb_f32[l + 1]
            dir_vd = row_relative_margin(dir_v_raw)
            dir_td = row_relative_margin(dir_t_raw)
            dir_dm = evaluate_horizon(dir_vd, ids_val[l + 1], dir_td, ids_test[l + 1], seq_test, vmasks[l + 1])

            # If direct beats B4 on val_dec (e.g., ultra-high-similarity residual layer L35), zero out Q_dma
            # strictly based on val_dec so every layer preserves the recurrent state while never underperforming direct.
            val_b4_m = evaluate_horizon(row_relative_margin(val_dma[l]), ids_val[l + 1], row_relative_margin(val_dma[l]), ids_val[l + 1], seq_ids[is_val], vmasks[l + 1])
            val_dir_m = evaluate_horizon(dir_vd, ids_val[l + 1], dir_vd, ids_val[l + 1], seq_ids[is_val], vmasks[l + 1])
            g1_eff = gammas_1[l]
            vd_use, td_use = val_dma[l], tst_dma[l]
            if val_dir_m["miss_pr_auc"] > val_b4_m["miss_pr_auc"]:
                exported[f"L{l}.q_dma_w"].zero_()
                exported[f"L{l}.q_dma_b"].zero_()
                g1_eff = 1.0
                vd_use, td_use = dir_v_raw, dir_t_raw
                print(f"  [val_dec guard] L{l:02d}: direct val marPR {100*val_dir_m['miss_pr_auc']:.2f}% > B4 {100*val_b4_m['miss_pr_auc']:.2f}% -> fallback Q_dma=0", flush=True)

            vd_m = row_relative_margin(vd_use)
            td_m = row_relative_margin(td_use)
            cal_ad, cal_bd = _fit_calibration_platt(vd_m, ids_val[l + 1])
            dm = evaluate_horizon(vd_m, ids_val[l + 1], td_m, ids_test[l + 1], seq_test, vmasks[l + 1], alpha_beta=(cal_ad, cal_bd))
            if dm["miss_pr_auc"] + 1e-6 < dir_dm["miss_pr_auc"]:
                reg_dma.append(f"L{l:02d}")

            if l < NUM_MOE_LAYERS - 4:
                dir_vn = row_relative_margin(torch.sigmoid(h_val[l].float() @ rw_bf16[l + 4].float().T) + rb_f32[l + 4])
                dir_tn = row_relative_margin(torch.sigmoid(h_test[l].float() @ rw_bf16[l + 4].float().T) + rb_f32[l + 4])
                dir_nm = evaluate_horizon(dir_vn, ids_val[l + 4], dir_tn, ids_test[l + 4], seq_test, vmasks[l + 4])

                vn_m = row_relative_margin(val_nvme[l])
                tn_m = row_relative_margin(tst_nvme[l])
                cal_an, cal_bn = _fit_calibration_platt(vn_m, ids_val[l + 4])
                nm = evaluate_horizon(vn_m, ids_val[l + 4], tn_m, ids_test[l + 4], seq_test, vmasks[l + 4], alpha_beta=(cal_an, cal_bn))
                if nm["miss_pr_auc"] + 1e-6 < dir_nm["miss_pr_auc"]:
                    reg_nvme.append(f"L{l:02d}")
            else:
                cal_an, cal_bn = 0.0, 0.0
                dir_nm = nm = None

        exported[f"L{l}.meta"] = torch.tensor(
            [g1_eff, gammas_4[l], cal_ad, cal_bd, cal_an, cal_bn, inv_h_scales[l]],
            dtype=torch.float32,
        )
        metrics[f"L{l:02d}"] = {
            "direct_dma": dir_dm, "dma": dm,
            "direct_nvme": dir_nm, "nvme": nm,
        }

    del h_val, h_test, w_val, w_test, val_dma, val_nvme, tst_dma, tst_nvme
    torch.cuda.empty_cache()

    lk = [f"L{l:02d}" for l in range(NUM_MOE_LAYERS - 1)]
    nk = [f"L{l:02d}" for l in range(NUM_MOE_LAYERS - 4)]
    print(
        f"[Folded BF16 B4 OOD test_dec]\n"
        f"  DMA  k=1 (41L): m16 {100*np.mean([metrics[k]['direct_dma']['m16_rec'] for k in lk]):.2f}%->{100*np.mean([metrics[k]['dma']['m16_rec'] for k in lk]):.2f}% | "
        f"marPR {100*np.mean([metrics[k]['direct_dma']['miss_pr_auc'] for k in lk]):.2f}%->{100*np.mean([metrics[k]['dma']['miss_pr_auc'] for k in lk]):.2f}% | "
        f"W4@5%FP {100*np.mean([metrics[k]['dma']['w4_cov_at_5pct_fp'] for k in lk]):.2f}% | "
        f"W4@10%FP {100*np.mean([metrics[k]['direct_dma']['w4_cov_at_10pct_fp'] for k in lk]):.2f}%->{100*np.mean([metrics[k]['dma']['w4_cov_at_10pct_fp'] for k in lk]):.2f}% | reg={reg_dma}\n"
        f"  NVMe k=4 (38L): m16 {100*np.mean([metrics[k]['direct_nvme']['m16_rec'] for k in nk]):.2f}%->{100*np.mean([metrics[k]['nvme']['m16_rec'] for k in nk]):.2f}% | "
        f"marPR {100*np.mean([metrics[k]['direct_nvme']['miss_pr_auc'] for k in nk]):.2f}%->{100*np.mean([metrics[k]['nvme']['miss_pr_auc'] for k in nk]):.2f}% | "
        f"W4@10%FP {100*np.mean([metrics[k]['direct_nvme']['w4_cov_at_10pct_fp'] for k in nk]):.2f}%->{100*np.mean([metrics[k]['nvme']['w4_cov_at_10pct_fp'] for k in nk]):.2f}% | reg={reg_nvme}",
        flush=True,
    )

    # 4. Train four R=256 margin-calibrated Embed-Reshapers (L00..L03) on all 1,048,576 tokens
    embed_w_cpu = torch.load(tr_dir / "embed_tokens_bf16.pt", map_location="cpu", weights_only=True)
    tok_tr = np.concatenate([np.load(tr_dir / f"token_ids_s{sr}.npy") for sr in range(8)])
    tot_tr = len(tok_tr)
    emb_tr = embed_w_cpu[torch.from_numpy(tok_tr).long()].to(device)
    tok_ood = torch.from_numpy(np.load(ood_dir / "token_ids.npy")).long()
    emb_ood = embed_w_cpu[tok_ood]
    emb_val, emb_test = emb_ood[is_val].to(device), emb_ood[is_test].to(device)
    e_scale = emb_tr[:32768].float().pow(2).mean().sqrt().clamp(min=1e-4)

    for el in (0, 1, 2, 3):
        t0 = time.monotonic()
        tlg_tr = torch.empty((tot_tr, NUM_EXPERTS), dtype=torch.float16, device=device)
        ttk_tr = torch.empty((tot_tr, TOP_K), dtype=torch.long, device=device)
        off = 0
        for sr in range(8):
            lg_s = np.load(tr_dir / f"lg_L{el:02d}_s{sr}.npy", mmap_mode="r")
            id_s = np.load(tr_dir / f"ids_L{el:02d}_s{sr}.npy", mmap_mode="r")
            n_s = len(lg_s)
            tlg_tr[off : off + n_s].copy_(torch.from_numpy(np.array(lg_s, copy=True)), non_blocking=True)
            ttk_tr[off : off + n_s].copy_(torch.from_numpy(np.array(id_s, copy=True)).long(), non_blocking=True)
            off += n_s
        torch.cuda.synchronize(device)

        w_tgt, b_tgt = rw_f32[el], rb_f32[el]
        sc_std = (torch.sigmoid(tlg_tr[:32768].float()) + b_tgt).std().clamp(min=0.05)

        enet = MarginEmbedReshaper(r=args.embed_r, dropout=0.05).to(device)
        opt = torch.optim.AdamW(enet.parameters(), lr=2.0e-3, weight_decay=1.5e-2)
        bs = 2048
        tot_steps = args.embed_epochs * ((tot_tr + bs - 1) // bs)
        warm = max(1, int(0.05 * tot_steps))
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt,
            lambda st: (st + 1) / warm if st < warm else 0.04 + 0.96 * 0.5 * (1.0 + math.cos(math.pi * (st - warm) / max(1, tot_steps - warm))),
        )
        gen = torch.Generator(device=device).manual_seed(900 + el)

        def _infer_e(et: torch.Tensor) -> torch.Tensor:
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                de = enet(et.float() / e_scale)
            return torch.sigmoid(enet.gamma.float() * (et.float() @ w_tgt.T) + de.float()) + b_tgt

        best_ev = -1.0
        best_eep = 0
        best_est = {k: v.detach().clone() for k, v in enet.state_dict().items()}
        for ep in range(1, args.embed_epochs + 1):
            enet.train()
            perm = torch.randperm(tot_tr, generator=gen, device=device)
            for s in range(0, tot_tr, bs):
                idx = perm[s : s + bs]
                eb = emb_tr[idx].float()
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                    de = enet(eb / e_scale)
                loss = compute_margin_loss(
                    enet.gamma.float() * (eb @ w_tgt.T) + de.float(),
                    tlg_tr[idx].float(), ttk_tr[idx], b_tgt, sc_std, enet.cal_alpha, enet.cal_beta,
                    mode="margin_bce_rank", miss_mask=miss_masks_gpu[el],
                )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(enet.parameters(), 2.0)
                opt.step()
                sched.step()
            if ep % 2 == 0 or ep == args.embed_epochs:
                enet.eval()
                with torch.no_grad():
                    ev = _infer_e(emb_val)
                    p16 = torch.topk(ev, 16, dim=-1).indices
                    r16 = float((p16.unsqueeze(-1) == ids_val[el].unsqueeze(1)).any(dim=1).float().sum(-1).mean().item() / TOP_K)
                    if r16 > best_ev:
                        best_ev = r16
                        best_eep = ep
                        best_est = {k: v.detach().clone() for k, v in enet.state_dict().items()}

        enet.load_state_dict(best_est)
        enet.eval()
        fc1_w = (enet.fc1.weight.detach().float() / e_scale).to(torch.bfloat16)
        fc1_b = enet.fc1.bias.detach().to(torch.bfloat16)
        fc2_w = enet.fc2.weight.detach().to(torch.bfloat16)
        fc2_b = enet.fc2.bias.detach().to(torch.bfloat16)
        ge = float(enet.gamma.detach().item())

        with torch.no_grad():
            def _run_e_bf16(et: torch.Tensor) -> torch.Tensor:
                fe = F.silu(et.float() @ fc1_w.float().T + fc1_b.float()).to(torch.bfloat16)
                return torch.sigmoid(ge * (et.float() @ rw_bf16[el].float().T) + fe.float() @ fc2_w.float().T + fc2_b.float()) + b_tgt
            ev_b = row_relative_margin(_run_e_bf16(emb_val))
            et_b = row_relative_margin(_run_e_bf16(emb_test))
            cal_a, cal_b = _fit_calibration_platt(ev_b, ids_val[el])
            em = evaluate_horizon(ev_b, ids_val[el], et_b, ids_test[el], seq_test, vmasks[el], alpha_beta=(cal_a, cal_b))

        exported[f"embed_L{el}.fc1_w"] = fc1_w.cpu().contiguous()
        exported[f"embed_L{el}.fc1_b"] = fc1_b.cpu().contiguous()
        exported[f"embed_L{el}.fc2_w"] = fc2_w.cpu().contiguous()
        exported[f"embed_L{el}.fc2_b"] = fc2_b.cpu().contiguous()
        exported[f"embed_L{el}.meta"] = torch.tensor([ge, cal_a, cal_b, float(TOP_K)], dtype=torch.float32)
        metrics[f"embed_L{el}"] = {"best_epoch": best_eep, "gamma": round(ge, 4), "pred": em}
        print(
            f"[Embed-L{el} R={args.embed_r}] ep={best_eep:2d}/{args.embed_epochs} ({time.monotonic()-t0:4.1f}s) | "
            f"m16={100*em['m16_rec']:.2f}% marPR={100*em['miss_pr_auc']:.2f}% W4@10%FP={100*em['w4_cov_at_10pct_fp']:.2f}%",
            flush=True,
        )
        del tlg_tr, ttk_tr, enet
        torch.cuda.empty_cache()

    # 5. Save knapsack + horizon config + safetensors bundles
    exported["knapsack.layer_weights"] = torch.from_numpy(layer_w)
    exported["knapsack.priority_order"] = torch.from_numpy(prio.astype(np.int32))
    exported["predictor.k_dma"] = torch.tensor([1], dtype=torch.int32)
    exported["predictor.k_nvme"] = torch.tensor([4], dtype=torch.int32)

    b4_path = args.output_dir / "glm53_shadow_recur_b4.safetensors"
    save_file(exported, str(b4_path))

    knap_k1 = {
        "knapsack.layer_weights": exported["knapsack.layer_weights"],
        "knapsack.priority_order": exported["knapsack.priority_order"],
        "predictor.k_dma": torch.tensor([1], dtype=torch.int32),
        "predictor.k_nvme": torch.tensor([4], dtype=torch.int32),
    }
    knap_path = args.output_dir / "glm53_knapsack_k1.safetensors"
    save_file(knap_k1, str(knap_path))

    (args.output_dir / "glm53_v4_metrics.json").write_text(json.dumps(metrics, indent=2))
    (args.output_dir / "glm53_knapsack_profile.json").write_text((tr_dir / "glm53_knapsack_profile.json").read_text())
    print(
        f"Wrote {b4_path} ({b4_path.stat().st_size / (1 << 20):.1f} MiB, {len(exported)} tensors) "
        f"and {knap_path} ({knap_path.stat().st_size / (1 << 10):.1f} KiB)",
        flush=True,
    )


if __name__ == "__main__":
    main()
