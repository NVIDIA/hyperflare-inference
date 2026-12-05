# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Repair GLM-5.3 1M trace shards, capture exact MLP outputs, and extract weight-grounded SVD surrogates.

Three subcommands:
  1. ``--repair``: Recompute corrupted ``ids_L19_s7.npy`` from ``lg_L19_s7.npy`` + ``router_biases[19]``,
     and validate all 42 x 8 training shards and 42 OOD decode layers.
  2. ``--capture-mlp --layer L``: Compute exact ``shared_L{L}`` (VRAM-resident dense shared expert)
     and ``mlp_out_L{L}`` (``shared + routed`` via b12x over ``extents/glm53``) on all 8 training
     shards (1,048,576 tokens) and OOD decode (8,148 tokens).
  3. ``--extract-svd --layer L``: Dequantize all 288 real NVFP4 experts of MoE layer L from the
     checkpoint safetensors, verify parity against b12x, compute empirical PCA bases of ``h_L`` and
     ``h_{L+1}``, and save top-32 importance-selected weight-grounded SwiGLU expert surrogates
     projected into both ``D=512`` PCA space and exact next-router space ``W_{router, L+1}``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
from typing import Any

import numpy as np
from safetensors import safe_open
import torch
import torch.nn.functional as F

from scripts.expert_offload_sim.capture_glm53_traces import (
    FIRST_MOE_LAYER,
    HIDDEN_SIZE,
    NUM_EXPERTS,
    NUM_MOE_LAYERS,
    TOP_K,
)
from scripts.expert_offload_sim.shadow_recur_common import (
    DEFAULT_DATA_DIR,
    DEFAULT_EXTENTS,
    DEFAULT_SNAPSHOT,
    _build_tp1_decoder,
)

FP4_E2M1_LUT = torch.tensor(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=torch.float32,
)


def _dequant_nvfp4(
    w_u8: torch.Tensor,         # [M, K // 2] uint8
    w_scale: torch.Tensor,      # [M, K // 16] float8_e4m3fn
    w_scale_2: torch.Tensor,    # [] float32
    lut: torch.Tensor,
) -> torch.Tensor:
    """Dequantize standard HuggingFace NVFP4 weights into float32 [M, K]."""
    M, K2 = w_u8.shape
    K = K2 * 2
    lo = (w_u8 & 0x0F).long()
    hi = ((w_u8 >> 4) & 0x0F).long()
    unpacked = torch.stack((lut[lo], lut[hi]), dim=-1).reshape(M, K // 16, 16)
    out = unpacked * w_scale.float().unsqueeze(-1) * w_scale_2.float()
    return out.reshape(M, K)


def run_repair(data_dir: Path) -> None:
    tr_dir = data_dir / "train_shards"
    ood_dir = data_dir / "ood_decode"
    rb = torch.from_numpy(np.load(tr_dir / "router_biases.npy")).float()

    # Cross-check exact top-8 recomputation formula on clean shard L19_s0 first
    lg0 = torch.from_numpy(np.load(tr_dir / "lg_L19_s0.npy")).float()
    ids0 = np.load(tr_dir / "ids_L19_s0.npy")
    re0 = torch.topk(torch.sigmoid(lg0) + rb[19], TOP_K, dim=-1).indices.numpy().astype(np.int16)
    exact_overlap = sum(len(set(re0[i]) & set(ids0[i])) for i in range(4096)) / (4096 * TOP_K)
    print(f"[repair] formula cross-check on clean L19_s0: {100 * exact_overlap:.4f}% top-8 match", flush=True)
    assert exact_overlap > 0.999, f"Unexpected formula mismatch: {exact_overlap}"

    repaired = 0
    for l in range(NUM_MOE_LAYERS):
        for s in range(8):
            p = tr_dir / f"ids_L{l:02d}_s{s}.npy"
            arr = np.load(p)
            if int(arr.min()) < 0 or int(arr.max()) >= NUM_EXPERTS:
                lg = torch.from_numpy(np.load(tr_dir / f"lg_L{l:02d}_s{s}.npy")).float()
                assert torch.isfinite(lg).all(), f"Non-finite logits in lg_L{l:02d}_s{s}.npy"
                sc = torch.sigmoid(lg) + rb[l]
                top_vals, top_idx = torch.topk(sc, TOP_K, dim=-1)
                np.save(p, top_idx.numpy().astype(np.int16))
                # Also recompute w_L{l:02d}_s{s}.npy cleanly (GLM-5.3 uses sigmoid weights normalized by sum)
                raw_w = torch.gather(torch.sigmoid(lg), 1, top_idx)
                raw_w = raw_w / raw_w.sum(dim=-1, keepdim=True).clamp(min=1e-6)
                wp = tr_dir / f"w_L{l:02d}_s{s}.npy"
                w_old = np.load(wp)
                if not np.isfinite(w_old).all() or float(w_old.min()) < 0 or float(w_old.max()) > 10.0:
                    np.save(wp, raw_w.numpy().astype(np.float16))
                    print(f"[repair] also repaired w_L{l:02d}_s{s}.npy", flush=True)
                print(f"[repair] repaired {p.name} (was min={int(arr.min())}, max={int(arr.max())})", flush=True)
                repaired += 1

    # Final full-dataset integrity check across train_shards and ood_decode
    for l in range(NUM_MOE_LAYERS):
        for s in range(8):
            a = np.load(tr_dir / f"ids_L{l:02d}_s{s}.npy", mmap_mode="r")
            assert int(a.min()) >= 0 and int(a.max()) < NUM_EXPERTS, f"Bad ids_L{l:02d}_s{s}"
        ao = np.load(ood_dir / f"ids_L{l:02d}.npy", mmap_mode="r")
        assert int(ao.min()) >= 0 and int(ao.max()) < NUM_EXPERTS, f"Bad ood ids_L{l:02d}"
    print(f"[repair] verified ALL 42 x 8 train shards and 42 OOD layers clean (repaired={repaired})", flush=True)


def _load_shared_weights(snapshot: Path, moe_l: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    idx = json.loads((snapshot / "model.safetensors.index.json").read_text())["weight_map"]
    dec_l = FIRST_MOE_LAYER + moe_l
    base = f"model.language_model.layers.{dec_l}.mlp.shared_experts"
    out = []
    for name in ("gate_proj.weight", "up_proj.weight", "down_proj.weight"):
        k = f"{base}.{name}"
        with safe_open(str(snapshot / idx[k]), framework="pt") as f:
            out.append(f.get_tensor(k).to(device=device, dtype=torch.bfloat16).contiguous())
    return out[0], out[1], out[2]


def run_capture_mlp(args: argparse.Namespace) -> None:
    device = torch.device("cuda:0")
    moe_l = args.layer
    tr_dir = args.data_dir / "train_shards"
    ood_dir = args.data_dir / "ood_decode"
    t0 = time.monotonic()

    def log(msg: str) -> None:
        print(f"[mlp L{moe_l:02d} +{time.monotonic()-t0:5.1f}s] {msg}", flush=True)

    # Load b12x routed MoE via TP=1 decoder helper (reuses extents/glm53 cleanly)
    cap = 2048
    weights, packer, shared_impl, decoder, _meta, _blocks, ext_meta = _build_tp1_decoder(
        args.snapshot, args.extents_dir, cap, device, log,
    )
    b_w1 = int(ext_meta["b_w1"])
    b_w2 = int(ext_meta["b_w2"])
    b_w1s = int(ext_meta["b_w1s"])
    b_w2s = int(ext_meta["b_w2s"])
    slab_bytes = int(ext_meta["slab_bytes"])
    raw_total = b_w1 + b_w2 + b_w1s + b_w2s
    seg_path = args.extents_dir / ext_meta["segments"][moe_l]

    slab_cpu = torch.empty((NUM_EXPERTS, slab_bytes), dtype=torch.uint8, pin_memory=True)
    with seg_path.open("rb") as fh:
        nread = fh.readinto(memoryview(slab_cpu.numpy()))
    assert nread == NUM_EXPERTS * slab_bytes
    shared_impl.w1_fp4.view(torch.uint8).reshape(NUM_EXPERTS, b_w1).copy_(slab_cpu[:, 0:b_w1], non_blocking=True)
    shared_impl.w2_fp4.view(torch.uint8).reshape(NUM_EXPERTS, b_w2).copy_(slab_cpu[:, b_w1 : b_w1 + b_w2], non_blocking=True)
    shared_impl.w1_blockscale.view(torch.uint8).reshape(NUM_EXPERTS, b_w1s).copy_(slab_cpu[:, b_w1 + b_w2 : b_w1 + b_w2 + b_w1s], non_blocking=True)
    shared_impl.w2_blockscale.view(torch.uint8).reshape(NUM_EXPERTS, b_w2s).copy_(slab_cpu[:, b_w1 + b_w2 + b_w1s : raw_total], non_blocking=True)
    sc = packer.layer_scales[moe_l]
    shared_impl.a1_gscale.copy_(sc.a1_gscale, non_blocking=True)
    shared_impl.w1_alphas.copy_(sc.w1_alphas, non_blocking=True)
    shared_impl.a2_gscale.copy_(sc.a2_gscale, non_blocking=True)
    shared_impl.w2_alphas.copy_(sc.w2_alphas, non_blocking=True)
    torch.cuda.synchronize(device)

    moe_op = decoder.layers[FIRST_MOE_LAYER + moe_l].mlp
    wg_sh, wu_sh, wd_sh = _load_shared_weights(args.snapshot, moe_l, device)

    def _process_array(h_np: np.ndarray, ids_np: np.ndarray, w_np: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        N = h_np.shape[0]
        sh_out = np.empty((N, HIDDEN_SIZE), dtype=np.uint16)
        mlp_out = np.empty((N, HIDDEN_SIZE), dtype=np.uint16)
        h_pad = torch.zeros((cap, HIDDEN_SIZE), dtype=torch.bfloat16, device=device)
        id_pad = torch.zeros((cap, TOP_K), dtype=torch.int32, device=device)
        w_pad = torch.zeros((cap, TOP_K), dtype=torch.float32, device=device)
        with torch.no_grad():
            for off in range(0, N, cap):
                n = min(cap, N - off)
                hb = torch.from_numpy(np.array(h_np[off : off + n], copy=True)).view(torch.bfloat16).to(device)
                idb = torch.from_numpy(np.array(ids_np[off : off + n], copy=True)).to(device=device, dtype=torch.int32)
                wb = torch.from_numpy(np.array(w_np[off : off + n], copy=True)).to(device=device, dtype=torch.float32)
                h_pad.zero_()
                id_pad.zero_()
                w_pad.zero_()
                h_pad[:n].copy_(hb)
                id_pad[:n].copy_(idb)
                w_pad[:n].copy_(wb)
                # 1. Exact VRAM-resident shared expert output
                sh = (F.silu(hb @ wg_sh.T) * (hb @ wu_sh.T)) @ wd_sh.T
                # 2. Exact b12x NVFP4 routed experts output
                rt = moe_op.experts(h_pad, id_pad, w_pad)[:n]
                tot = (sh.float() + rt.float()).to(torch.bfloat16)
                sh_out[off : off + n] = sh.view(torch.uint16).cpu().numpy()
                mlp_out[off : off + n] = tot.view(torch.uint16).cpu().numpy()
        return sh_out, mlp_out

    # OOD decode
    h_o = np.load(ood_dir / f"h_L{moe_l:02d}.npy", mmap_mode="r")
    id_o = np.load(ood_dir / f"ids_L{moe_l:02d}.npy", mmap_mode="r")
    w_o = np.load(ood_dir / f"w_L{moe_l:02d}.npy", mmap_mode="r")
    sh_o, mlp_o = _process_array(h_o, id_o, w_o)
    np.save(ood_dir / f"shared_L{moe_l:02d}.npy", sh_o)
    np.save(ood_dir / f"mlp_out_L{moe_l:02d}.npy", mlp_o)
    # Sanity check norms
    sh_n = torch.from_numpy(sh_o.copy()).view(torch.bfloat16).float().norm(dim=-1).mean().item()
    mlp_n = torch.from_numpy(mlp_o.copy()).view(torch.bfloat16).float().norm(dim=-1).mean().item()
    h_n = torch.from_numpy(np.array(h_o, copy=True)).view(torch.bfloat16).float().norm(dim=-1).mean().item()
    log(f"OOD done (norms: h={h_n:.2f}, shared={sh_n:.2f}, mlp_out={mlp_n:.2f})")

    # All 8 train shards
    for s in range(8):
        hs = np.load(tr_dir / f"h_L{moe_l:02d}_s{s}.npy", mmap_mode="r")
        ids = np.load(tr_dir / f"ids_L{moe_l:02d}_s{s}.npy", mmap_mode="r")
        ws = np.load(tr_dir / f"w_L{moe_l:02d}_s{s}.npy", mmap_mode="r")
        sh_s, mlp_s = _process_array(hs, ids, ws)
        np.save(tr_dir / f"shared_L{moe_l:02d}_s{s}.npy", sh_s)
        np.save(tr_dir / f"mlp_out_L{moe_l:02d}_s{s}.npy", mlp_s)
    log("all 8 train shards done!")


def run_extract_svd(args: argparse.Namespace) -> None:
    device = torch.device("cuda:0")
    moe_l = args.layer
    dec_l = FIRST_MOE_LAYER + moe_l
    tr_dir = args.data_dir / "train_shards"
    ood_dir = args.data_dir / "ood_decode"
    out_dir = args.data_dir / "svd_bases"
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()

    def log(msg: str) -> None:
        print(f"[svd L{moe_l:02d} +{time.monotonic()-t0:5.1f}s] {msg}", flush=True)

    lut = FP4_E2M1_LUT.to(device)
    rw = torch.from_numpy(np.load(tr_dir / "router_weights.npy")).to(device=device, dtype=torch.float32)
    w_r1 = rw[moe_l + 1]  # [288, 4096]
    w_r2 = rw[moe_l + 2]  # [288, 4096]

    # 1. Empirical D=512 PCA basis of h_L (65,536 tokens from shard 0)
    h_cal = torch.from_numpy(np.array(np.load(tr_dir / f"h_L{moe_l:02d}_s0.npy", mmap_mode="r")[:65536], copy=True)).view(torch.bfloat16).to(device).float()
    ids_cal = torch.from_numpy(np.array(np.load(tr_dir / f"ids_L{moe_l:02d}_s0.npy", mmap_mode="r")[:65536], copy=True)).long().to(device)
    w_cal = torch.from_numpy(np.array(np.load(tr_dir / f"w_L{moe_l:02d}_s0.npy", mmap_mode="r")[:65536], copy=True)).to(device).float()
    h_scale = h_cal.pow(2).mean().sqrt().clamp(min=1e-4)
    h_n = h_cal / h_scale
    # Exact top-512 eigenvectors via covariance eigh (4096 x 4096 takes 0.08s on GPU!)
    cov = (h_n.T @ h_n) / h_n.shape[0]
    evals, evecs = torch.linalg.eigh(cov)
    pca_h = evecs[:, -512:].flip(dims=[1]).T.contiguous()  # [512, 4096], orthonormal rows
    var_captured = float(evals[-512:].sum().item() / evals.sum().item())
    log(f"PCA-512 of h_L{moe_l:02d} explains {100*var_captured:.2f}% variance")

    # 2. Dequantize all 288 experts of layer moe_l and extract top-R=32 importance-scored SwiGLU neurons
    R = 32
    idx_map = json.loads((args.snapshot / "model.safetensors.index.json").read_text())["weight_map"]
    base_prefix = f"model.language_model.layers.{dec_l}.mlp.experts"
    # Group open handles by safetensors file for fast loading
    handles: dict[str, Any] = {}

    def _get(k: str) -> torch.Tensor:
        fn = idx_map[k]
        if fn not in handles:
            handles[fn] = safe_open(str(args.snapshot / fn), framework="pt")
        return handles[fn].get_tensor(k).to(device)

    gate_pca = torch.empty((NUM_EXPERTS, R, 512), dtype=torch.bfloat16, device=device)
    up_pca = torch.empty((NUM_EXPERTS, R, 512), dtype=torch.bfloat16, device=device)
    down_pca = torch.empty((NUM_EXPERTS, 512, R), dtype=torch.bfloat16, device=device)
    down_r1 = torch.empty((NUM_EXPERTS, NUM_EXPERTS, R), dtype=torch.bfloat16, device=device)
    down_r2 = torch.empty((NUM_EXPERTS, NUM_EXPERTS, R), dtype=torch.bfloat16, device=device)
    # Also exact data-weighted mean output of expert e in PCA-512 and router-1/2 space!
    mean_r1 = torch.zeros((NUM_EXPERTS, NUM_EXPERTS), dtype=torch.bfloat16, device=device)
    mean_r2 = torch.zeros((NUM_EXPERTS, NUM_EXPERTS), dtype=torch.bfloat16, device=device)

    # Verification buffer on first 1024 OOD tokens
    h_o = torch.from_numpy(np.array(np.load(ood_dir / f"h_L{moe_l:02d}.npy")[:1024], copy=True)).view(torch.bfloat16).to(device).float()
    id_o = torch.from_numpy(np.load(ood_dir / f"ids_L{moe_l:02d}.npy")[:1024]).long().to(device)
    w_o = torch.from_numpy(np.load(ood_dir / f"w_L{moe_l:02d}.npy")[:1024]).to(device).float()
    rt_full_o = torch.zeros((1024, HIDDEN_SIZE), dtype=torch.float32, device=device)
    rt_r1_true_o = torch.zeros((1024, NUM_EXPERTS), dtype=torch.float32, device=device)
    rt_r1_sub16_o = torch.zeros((1024, NUM_EXPERTS), dtype=torch.float32, device=device)
    rt_r1_sub32_o = torch.zeros((1024, NUM_EXPERTS), dtype=torch.float32, device=device)
    rt_r1_const_o = torch.zeros((1024, NUM_EXPERTS), dtype=torch.float32, device=device)
    u_o = (h_o / h_scale) @ pca_h.T  # [1024, 512]

    with torch.no_grad():
        for e in range(NUM_EXPERTS):
            ep = f"{base_prefix}.{e}"
            wg = _dequant_nvfp4(_get(f"{ep}.gate_proj.weight"), _get(f"{ep}.gate_proj.weight_scale"), _get(f"{ep}.gate_proj.weight_scale_2"), lut)
            wu = _dequant_nvfp4(_get(f"{ep}.up_proj.weight"), _get(f"{ep}.up_proj.weight_scale"), _get(f"{ep}.up_proj.weight_scale_2"), lut)
            wd = _dequant_nvfp4(_get(f"{ep}.down_proj.weight"), _get(f"{ep}.down_proj.weight_scale"), _get(f"{ep}.down_proj.weight_scale_2"), lut)

            # Find calibration tokens routed to expert e (fallback to global calibration subset if rare)
            mask = (ids_cal == e).any(dim=-1)
            he = h_cal[mask]
            if he.shape[0] < 64:
                he = h_cal[:1024]
            elif he.shape[0] > 4096:
                he = he[:4096]

            # Exact SwiGLU hidden activations z [N_e, 2048]
            z = F.silu(he @ wg.T) * (he @ wu.T)  # [N_e, 2048]
            # Project down_proj columns directly into router L+1 space AND hidden space
            wd_r1 = w_r1 @ wd  # [288, 2048]
            wd_r2 = w_r2 @ wd  # [288, 2048]
            # Score every neuron j by empirical impact on BOTH hidden state and L+1/L+2 router logits!
            z_rms = z.pow(2).mean(dim=0).sqrt()  # [2048]
            imp = z_rms * (wd_r1.norm(dim=0) + 0.5 * wd_r2.norm(dim=0) + 0.25 * wd.norm(dim=0))
            top_j = torch.topk(imp, R).indices

            # Mean output of expert e in router L+1/L+2 space
            z_mean = z.mean(dim=0)
            m_r1 = wd_r1 @ z_mean
            m_r2 = wd_r2 @ z_mean
            mean_r1[e] = m_r1.to(torch.bfloat16)
            mean_r2[e] = m_r2.to(torch.bfloat16)

            # Project top-R SwiGLU weights onto orthonormal PCA-512 basis of h_L (folding h_scale!)
            # Note: u = (h / h_scale) @ pca_h.T => h_approx = h_scale * (u @ pca_h)
            # So wg_sub @ h_approx = (h_scale * wg_sub @ pca_h.T) @ u!
            g_p = (h_scale * (wg[top_j] @ pca_h.T))  # [R, 512]
            u_p = (h_scale * (wu[top_j] @ pca_h.T))  # [R, 512]
            d_p = (pca_h @ wd[:, top_j]) / h_scale   # [512, R]
            d_r1 = wd_r1[:, top_j]                   # [288, R]
            d_r2 = wd_r2[:, top_j]                   # [288, R]

            gate_pca[e] = g_p.to(torch.bfloat16)
            up_pca[e] = u_p.to(torch.bfloat16)
            down_pca[e] = d_p.to(torch.bfloat16)
            down_r1[e] = d_r1.to(torch.bfloat16)
            down_r2[e] = d_r2.to(torch.bfloat16)

            # Evaluate on OOD tokens routed to expert e
            om = (id_o == e)
            if om.any():
                rows, cols = torch.where(om)
                wo_r = w_o[rows, cols].unsqueeze(-1)
                zo_full = F.silu(h_o[rows] @ wg.T) * (h_o[rows] @ wu.T)
                yo_full = zo_full @ wd.T
                rt_full_o.index_add_(0, rows, wo_r * yo_full)
                rt_r1_true_o.index_add_(0, rows, wo_r * (zo_full @ wd_r1.T))

                uo_r = u_o[rows]
                zo_32 = F.silu(uo_r @ g_p.T) * (uo_r @ u_p.T)
                rt_r1_sub32_o.index_add_(0, rows, wo_r * (zo_32 @ d_r1.T))
                rt_r1_sub16_o.index_add_(0, rows, wo_r * (zo_32[:, :16] @ d_r1[:, :16].T))
                rt_r1_const_o.index_add_(0, rows, wo_r * m_r1.unsqueeze(0))

    # Cross-check dequantized routed output against b12x captured mlp_out - shared!
    mlp_o = torch.from_numpy(np.array(np.load(ood_dir / f"mlp_out_L{moe_l:02d}.npy")[:1024], copy=True)).view(torch.bfloat16).to(device).float()
    sh_o = torch.from_numpy(np.array(np.load(ood_dir / f"shared_L{moe_l:02d}.npy")[:1024], copy=True)).view(torch.bfloat16).to(device).float()
    rt_b12x_o = mlp_o - sh_o
    cos_deq = F.cosine_similarity(rt_full_o, rt_b12x_o, dim=-1).mean().item()
    cos_const = F.cosine_similarity(rt_r1_const_o, rt_r1_true_o, dim=-1).mean().item()
    cos_sub16 = F.cosine_similarity(rt_r1_sub16_o, rt_r1_true_o, dim=-1).mean().item()
    cos_sub32 = F.cosine_similarity(rt_r1_sub32_o, rt_r1_true_o, dim=-1).mean().item()
    log(
        f"NVFP4 dequant vs b12x cos={cos_deq:.5f} | "
        f"Router-L+1 delta cos on OOD: const_emb={cos_const:.4f}, top16_SwiGLU={cos_sub16:.4f}, top32_SwiGLU={cos_sub32:.4f}"
    )

    torch.save(
        {
            "h_scale": h_scale.cpu(),
            "pca_h": pca_h.to(torch.bfloat16).cpu(),
            "gate_pca": gate_pca.cpu(),
            "up_pca": up_pca.cpu(),
            "down_pca": down_pca.cpu(),
            "down_r1": down_r1.cpu(),
            "down_r2": down_r2.cpu(),
            "mean_r1": mean_r1.cpu(),
            "mean_r2": mean_r2.cpu(),
        },
        out_dir / f"svd_L{moe_l:02d}.pt",
    )
    log(f"saved {out_dir / f'svd_L{moe_l:02d}.pt'}")


def main() -> None:
    p = argparse.ArgumentParser(description="Repair GLM-5.3 traces, capture MLP outputs, and extract SVD expert surrogates.")
    p.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    p.add_argument("--snapshot", type=Path, default=DEFAULT_SNAPSHOT)
    p.add_argument("--extents-dir", type=Path, default=DEFAULT_EXTENTS)
    p.add_argument("--repair", action="store_true")
    p.add_argument("--capture-mlp", action="store_true")
    p.add_argument("--extract-svd", action="store_true")
    p.add_argument("--layer", type=int, default=16)
    args = p.parse_args()
    if args.repair:
        run_repair(args.data_dir)
    if args.capture_mlp:
        run_capture_mlp(args)
    if args.extract_svd:
        run_extract_svd(args)


if __name__ == "__main__":
    main()
