# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Package validated ShadowRecurDepthAttn offload predictors for Hugging Face distribution.

Reads exported BF16/FP32 predictor safetensors, validates every tensor against
``hyperflare_recipes.components.tiered_moe_offload.validate_offload_checkpoint``,
re-serializes ``model.safetensors`` and standalone ``knapsack.safetensors`` with
structured safetensors ``__metadata__`` headers, writes ``config.json``, copies
knapsack profile and OOD metric artifacts, and generates the repository README.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import shutil
from statistics import mean
from typing import Any

from safetensors import safe_open
from safetensors.torch import load_file, save_file
import torch

from hyperflare_recipes.components.tiered_moe_offload import (
    SHADOW_ATTN_DIM,
    validate_offload_checkpoint,
)

SCHEMA_PREDICTOR = "hyperflare.shadow_recur_depth_attn.v1"
SCHEMA_KNAPSACK = "hyperflare.knapsack_partition.v1"
KNAPSACK_KEYS = (
    "knapsack.layer_weights",
    "knapsack.priority_order",
    "predictor.k_dma",
    "predictor.k_nvme",
)


@dataclass(frozen=True)
class ModelExportSpec:
    subdir: str
    display_name: str
    target_architecture: str
    base_model_repository: str
    base_model_reference: str
    training_snapshot_revision: str
    num_moe_layers: int
    num_experts: int
    hidden_size: int
    top_k: int
    router_kind: str
    source_safetensors: Path
    source_knapsack_profile: Path
    source_metrics: Path
    local_knapsack_copy: Path | None = None


DEFAULT_SPECS: tuple[ModelExportSpec, ...] = (
    ModelExportSpec(
        subdir="glm53",
        display_name="GLM-5.3-Flash",
        target_architecture="Glm5NextForConditionalGeneration",
        base_model_repository="lukealonso/GLM-5.3-Flash-NVFP4",
        base_model_reference="zai-org/GLM-5.3-Flash",
        training_snapshot_revision="175ae8ce3b5af842b0d0140dbeb43e9cfc557c49",
        num_moe_layers=42,
        num_experts=288,
        hidden_size=4096,
        top_k=8,
        router_kind="sigmoid_bias",
        source_safetensors=Path("/data/flare-offload-research/predictors/glm53_v4/glm53_shadow_recur_b4.safetensors"),
        source_knapsack_profile=Path("/data/flare-offload-research/predictors/glm53_v4/glm53_knapsack_profile.json"),
        source_metrics=Path("/data/flare-offload-research/predictors/glm53_v4/glm53_v4_metrics.json"),
    ),
    ModelExportSpec(
        subdir="qwen38",
        display_name="Qwen3.8-Flash-Next",
        target_architecture="Qwen4ExpForConditionalGeneration",
        base_model_repository="local-inference-lab/Qwen3.8-Flash-Next-NVFP4",
        base_model_reference="local-inference-lab/Qwen3.8-Flash-Next-NVFP4",
        training_snapshot_revision="b9ce18a6887e18c089fdea8509a33e63429a3300",
        num_moe_layers=48,
        num_experts=512,
        hidden_size=2560,
        top_k=10,
        router_kind="softmax",
        source_safetensors=Path("/data/flare-offload-research/predictors/qwen38_v4/qwen38_shadow_recur.safetensors"),
        source_knapsack_profile=Path("/data/flare-offload-research/predictors/qwen38_v4/qwen38_knapsack_profile.json"),
        source_metrics=Path("/data/flare-offload-research/predictors/qwen38_v4/qwen38_v4_metrics.json"),
        local_knapsack_copy=Path("/data/flare-offload-research/predictors/qwen38_v4/qwen38_knapsack.safetensors"),
    ),
    ModelExportSpec(
        subdir="deepseek41",
        display_name="DeepSeek-V4.1-Flash",
        target_architecture="DeepseekV41ForCausalLM",
        base_model_repository="deepseek-ai/DeepSeek-V4.1-Flash-1017",
        base_model_reference="deepseek-ai/DeepSeek-V4.1-Flash-1017",
        training_snapshot_revision="1bae0e1088993b9b82de08f59de5be5a34e42170",
        num_moe_layers=40,
        num_experts=384,
        hidden_size=5120,
        top_k=6,
        router_kind="sqrtsoftplus_bias",
        source_safetensors=Path("/data/flare-offload-research/predictors/deepseek41_196k_v4/deepseek41_shadow_recur.safetensors"),
        source_knapsack_profile=Path("/data/flare-offload-research/predictors/deepseek41_196k_v4/deepseek41_knapsack_profile.json"),
        source_metrics=Path("/data/flare-offload-research/predictors/deepseek41_196k_v4/deepseek41_v4_metrics.json"),
        local_knapsack_copy=Path("/data/flare-offload-research/predictors/deepseek41_196k_v4/deepseek41_knapsack.safetensors"),
    ),
)


def _summarize_metrics(metrics: dict[str, Any]) -> dict[str, Any]:
    lkeys = sorted(k for k in metrics if k.startswith("L") and k[1:].isdigit())
    summary: dict[str, Any] = {}
    for branch in ("direct_dma", "dma", "direct_nvme", "nvme"):
        vals = [metrics[k][branch] for k in lkeys if isinstance(metrics[k].get(branch), dict)]
        if not vals:
            continue
        entry: dict[str, Any] = {"source_layers": len(vals)}
        for key in ("m16_rec", "miss_pr_auc", "w4_cov_at_5pct_fp", "w4_cov_at_10pct_fp"):
            if all(key in v for v in vals):
                entry[key] = round(mean(float(v[key]) for v in vals), 4)
        summary[branch] = entry

    embed_summary: dict[str, Any] = {}
    for ek in ("embed_L0", "embed_L1", "embed_L2", "embed_L3"):
        if ek in metrics and isinstance(metrics[ek], dict):
            ev = metrics[ek].get("pred", metrics[ek])
            embed_summary[ek] = {
                k: round(float(ev[k]), 4)
                for k in ("m16_rec", "miss_pr_auc", "w4_cov_at_5pct_fp", "w4_cov_at_10pct_fp")
                if k in ev
            }
    if embed_summary:
        summary["embed_reshaper"] = embed_summary
    return summary


def _package_one(spec: ModelExportSpec, out_root: Path) -> dict[str, Any]:
    raw = load_file(str(spec.source_safetensors))
    schema_info = validate_offload_checkpoint(
        raw,
        num_layers=spec.num_moe_layers,
        num_experts=spec.num_experts,
        hidden_size=spec.hidden_size,
        require_shadow_recur=True,
    )

    d_model = int(schema_info["d_model"])
    e_dim = int(schema_info["e_dim"])
    lora_rank = int(raw["L0.lora_a"].shape[0])
    embed_layers = [el for el in (0, 1, 2, 3) if f"embed_L{el}.fc1_w" in raw]
    embed_rank = int(schema_info["max_embed_r"])
    k_dma = int(raw["predictor.k_dma"].reshape(-1)[0].item())
    k_nvme = int(raw["predictor.k_nvme"].reshape(-1)[0].item())
    nvme_source_layers = sum(1 for l in range(spec.num_moe_layers - 1) if f"L{l}.q_nvme_w" in raw)
    learned_params = sum(
        t.numel()
        for k, t in raw.items()
        if not k.startswith("knapsack.") and not k.startswith("predictor.") and not k.endswith(".meta")
    )

    metrics = json.loads(spec.source_metrics.read_text(encoding="utf-8"))
    ood_summary = _summarize_metrics(metrics)

    model_metadata: dict[str, str] = {
        "format": "pt",
        "schema": SCHEMA_PREDICTOR,
        "architecture": "ShadowRecurDepthAttn",
        "target_model": spec.display_name,
        "target_architecture": spec.target_architecture,
        "base_model_repository": spec.base_model_repository,
        "base_model_reference": spec.base_model_reference,
        "training_snapshot_revision": spec.training_snapshot_revision,
        "num_moe_layers": str(spec.num_moe_layers),
        "num_experts": str(spec.num_experts),
        "hidden_size": str(spec.hidden_size),
        "top_k": str(spec.top_k),
        "router_kind": spec.router_kind,
        "d_model": str(d_model),
        "lora_rank": str(lora_rank),
        "expert_embed_dim": str(e_dim),
        "depth_attn_dim": str(SHADOW_ATTN_DIM),
        "depth_attn_heads": "4",
        "trunk_blocks": "4",
        "nvme_blocks": "1",
        "embed_reshaper_layers": ",".join(str(el) for el in embed_layers),
        "embed_reshaper_rank": str(embed_rank),
        "k_dma": str(k_dma),
        "k_nvme": str(k_nvme),
        "calibration": "row_relative_top_k_margin_platt",
        "license": "apache-2.0",
    }

    knapsack_tensors = {k: raw[k].contiguous() for k in KNAPSACK_KEYS if k in raw}
    validate_offload_checkpoint(
        knapsack_tensors,
        num_layers=spec.num_moe_layers,
        num_experts=spec.num_experts,
        hidden_size=spec.hidden_size,
        require_shadow_recur=False,
    )
    knapsack_metadata: dict[str, str] = {
        "format": "pt",
        "schema": SCHEMA_KNAPSACK,
        "target_model": spec.display_name,
        "target_architecture": spec.target_architecture,
        "base_model_repository": spec.base_model_repository,
        "training_snapshot_revision": spec.training_snapshot_revision,
        "num_moe_layers": str(spec.num_moe_layers),
        "num_experts": str(spec.num_experts),
        "k_dma": str(k_dma),
        "k_nvme": str(k_nvme),
        "license": "apache-2.0",
    }

    sub_dir = out_root / spec.subdir
    sub_dir.mkdir(parents=True, exist_ok=True)
    model_path = sub_dir / "model.safetensors"
    knapsack_path = sub_dir / "knapsack.safetensors"
    profile_path = sub_dir / "knapsack_profile.json"
    metrics_path = sub_dir / "metrics.json"
    config_path = sub_dir / "config.json"

    contiguous_raw = {k: v.contiguous() for k, v in raw.items()}
    save_file(contiguous_raw, str(model_path), metadata=model_metadata)
    save_file(knapsack_tensors, str(knapsack_path), metadata=knapsack_metadata)
    if spec.local_knapsack_copy is not None:
        save_file(knapsack_tensors, str(spec.local_knapsack_copy), metadata=knapsack_metadata)
    shutil.copy2(spec.source_knapsack_profile, profile_path)
    shutil.copy2(spec.source_metrics, metrics_path)

    # Verify round-trip tensor equality, metadata presence, and runtime schema contract.
    reloaded = load_file(str(model_path))
    validate_offload_checkpoint(
        reloaded,
        num_layers=spec.num_moe_layers,
        num_experts=spec.num_experts,
        hidden_size=spec.hidden_size,
        require_shadow_recur=True,
    )
    assert set(reloaded.keys()) == set(raw.keys())
    for k in raw:
        assert torch.equal(reloaded[k], raw[k]), f"round-trip tensor mismatch for {spec.subdir}:{k}"
    with safe_open(str(model_path), framework="pt", device="cpu") as f:
        assert f.metadata() == model_metadata

    reloaded_knap = load_file(str(knapsack_path))
    validate_offload_checkpoint(
        reloaded_knap,
        num_layers=spec.num_moe_layers,
        num_experts=spec.num_experts,
        hidden_size=spec.hidden_size,
        require_shadow_recur=False,
    )
    with safe_open(str(knapsack_path), framework="pt", device="cpu") as f:
        assert f.metadata() == knapsack_metadata

    config_doc: dict[str, Any] = {
        "schema_version": SCHEMA_PREDICTOR,
        "architecture": "ShadowRecurDepthAttn",
        "license": "apache-2.0",
        "target_model": {
            "name": spec.display_name,
            "architecture": spec.target_architecture,
            "base_model_repository": spec.base_model_repository,
            "base_model_reference": spec.base_model_reference,
            "training_snapshot_revision": spec.training_snapshot_revision,
            "num_moe_layers": spec.num_moe_layers,
            "num_experts": spec.num_experts,
            "hidden_size": spec.hidden_size,
            "top_k": spec.top_k,
            "router_kind": spec.router_kind,
        },
        "predictor": {
            "d_model": d_model,
            "lora_rank": lora_rank,
            "expert_embed_dim": e_dim,
            "depth_attn_dim": SHADOW_ATTN_DIM,
            "depth_attn_heads": 4,
            "trunk_blocks": 4,
            "nvme_blocks": 1,
            "nvme_source_layers": nvme_source_layers,
            "embed_reshaper_layers": embed_layers,
            "embed_reshaper_rank": embed_rank,
            "k_dma": k_dma,
            "k_nvme": k_nvme,
            "calibration": "row_relative_top_k_margin_platt",
            "weight_dtype": "bfloat16",
            "meta_dtype": "float32",
            "learned_parameters": learned_params,
            "tensor_count": len(raw),
            "file_size_bytes": model_path.stat().st_size,
        },
        "files": {
            "weights": "model.safetensors",
            "knapsack": "knapsack.safetensors",
            "knapsack_profile": "knapsack_profile.json",
            "metrics": "metrics.json",
        },
        "ood_summary": ood_summary,
    }
    config_path.write_text(json.dumps(config_doc, indent=2) + "\n", encoding="utf-8")
    return config_doc


def _render_readme(configs: dict[str, dict[str, Any]]) -> str:
    g = configs["glm53"]
    q = configs["qwen38"]
    d = configs["deepseek41"]
    g_ood = g["ood_summary"]
    q_ood = q["ood_summary"]
    d_ood = d["ood_summary"]

    def _mib(nbytes: int) -> str:
        return f"{nbytes / (1024 * 1024):.1f} MiB"

    return f"""---
license: apache-2.0
library_name: hyperflare
tags:
  - moe
  - expert-offloading
  - prefetching
  - hyperflare
  - safetensors
---

# Hyperflare MoE Offload Predictors

Learned lookahead predictors (`ShadowRecurDepthAttn` with early-layer Embed-Reshapers) and
non-uniform per-layer knapsack partitions for 3-tier (VRAM / host RAM / NVMe) Mixture-of-Experts
weight offloading in Hyperflare (`hyperflare-recipes` + Helios `AsyncTransfer` ABI v1).

## Repository Layout

Each model subdirectory holds a self-contained checkpoint package adhering to schema
`{SCHEMA_PREDICTOR}`:

| Directory | Target Model | MoE Geometry (`L x E`, `H`, `top-k`) | Router | Horizons (`k_dma`, `k_nvme`) | Predictor Width (`d_model`, `r_in`, `e_dim`) | Learned Params | `model.safetensors` |
|---|---|---|---|---|---|---|---|
| `glm53/` | {g['target_model']['name']} ([`{g['target_model']['base_model_repository']}`](https://huggingface.co/{g['target_model']['base_model_repository']})) | 42 x 288, H=4096, top-8 | Sigmoid + bias | `k_dma={g['predictor']['k_dma']}`, `k_nvme={g['predictor']['k_nvme']}` | `d=1024`, `r=256`, `e=256` | {g['predictor']['learned_parameters']:,} | {_mib(g['predictor']['file_size_bytes'])} |
| `qwen38/` | {q['target_model']['name']} ([`{q['target_model']['base_model_repository']}`](https://huggingface.co/{q['target_model']['base_model_repository']})) | 48 x 512, H=2560, top-10 | Softmax | `k_dma={q['predictor']['k_dma']}`, `k_nvme={q['predictor']['k_nvme']}` | `d=512`, `r=128`, `e=128` | {q['predictor']['learned_parameters']:,} | {_mib(q['predictor']['file_size_bytes'])} |
| `deepseek41/` | {d['target_model']['name']} ([`{d['target_model']['base_model_repository']}`](https://huggingface.co/{d['target_model']['base_model_repository']})) | 40 x 384, H=5120, top-6 | Sqrt(softplus) + bias | `k_dma={d['predictor']['k_dma']}`, `k_nvme={d['predictor']['k_nvme']}` | `d=1024`, `r=128`, `e=128` | {d['predictor']['learned_parameters']:,} | {_mib(d['predictor']['file_size_bytes'])} |

Files inside each model directory:

- `model.safetensors`: Full predictor weights (BF16), per-layer calibration metadata (FP32),
  Embed-Reshaper weights for layers `0..3`, and non-uniform knapsack allocation tables with
  safetensors `__metadata__` headers.
- `knapsack.safetensors`: Standalone 4-tensor knapsack and horizon file (`knapsack.layer_weights`,
  `knapsack.priority_order`, `predictor.k_dma`, `predictor.k_nvme`) for demand-only (`--offload-predictor none`)
  or zero-weight direct projection (`--offload-predictor direct`) deployments.
- `config.json`: Structured geometry, architecture dimensions, base model references, and
  aggregate held-out decode metrics.
- `knapsack_profile.json`: Empirical per-layer expert reuse profile and non-uniform slot weights.
- `metrics.json`: Per-layer held-out autoregressive decode evaluation metrics.

## Predictor Architecture (`ShadowRecurDepthAttn`)

At each MoE layer `l in [0, L - 2]`, the predictor runs concurrently on an auxiliary CUDA stream
during layer `l`'s routed-expert execution to score future experts at two lookahead horizons:
RAM-to-VRAM DMA prefetch (`l + k_dma`, clamping to `l + 1` at the last source layer) and
NVMe-to-RAM warm staging (`l + k_nvme` when `l + k_nvme < L`).

1. **Shared input encoder with per-layer adaptation**: A shared canonical hidden-state projection
   `shared.p_in` (`[D, H]`), per-layer low-rank adapter `L{{l}}.lora_a` (`[R_in, H]`, with inverse
   hidden-state scale pre-folded) and `L{{l}}.lora_b` (`[D, R_in]`), and routing-weighted per-layer
   expert embeddings `L{{l}}.e_emb` (`[E, E_dim]`) projected through `shared.e_up` (`[D, E_dim]`).
2. **Cross-layer recurrent state**: A shared Pre-RMSNorm GRU (`shared.gru_*`) maintains a
   continuous state vector `s_l in R^D` across MoE depth (`s_0 = u_0`).
3. **Causal depth-axis self-attention**: Four-head causal scaled dot-product attention
   (`d_attn = 256`, head dimension 64) over `[s_0, ..., s_l]` (`shared.da_*`).
4. **FiLM-modulated shared trunk**: Four shared Pre-RMSNorm SwiGLU blocks (`shared.b0..b3.*`)
   modulated by per-layer scale and shift tensors (`L{{l}}.film_g`, `L{{l}}.film_b` of shape `[4, D]`),
   plus one shared NVMe-horizon FiLM-SwiGLU block (`shared.nv.*` with `L{{l}}.nv_film_g/b`).
5. **Folded dual-horizon router scoring and calibration**: Dense hidden-state distillation heads
   are algebraically folded into per-layer `L{{l}}.q_dma_w/b` and `L{{l}}.q_nvme_w/b` matrices and
   scored as residuals against the target layer's frozen router weights (`gamma * h_l @ W_tgt^T + feat @ Q^T + b`).
   Scores are converted to row-relative top-`k` margins (`score - 0.5 * (s_(k) + s_(k+1))`) and
   Platt-calibrated (`L{{l}}.meta`) for union probability gating across speculative draft tokens.
6. **Early-layer Embed-Reshapers (`embed_L0..L3`)**: Two-layer BF16 SiLU residual MLPs (`R = 256`)
   predicting MoE layers `0..3` immediately after the token embedding lookup.

## Held-Out Autoregressive Decode Metrics

Evaluated on held-out autoregressive decode trajectories in exact runtime BF16 inference,
comparing `ShadowRecurDepthAttn` against zero-parameter direct router projection (`h_l @ W_tgt^T`).
`W=4 Cov @ 5% / 10% FP` measures 4-token speculative draft-window union VRAM-miss coverage at
5% and 10% false-positive transfer overhead relative to true VRAM misses:

| Model & Horizon | Direct Top-16 Recall | Learned Top-16 Recall | Direct VRAM-Miss PR-AUC | Learned VRAM-Miss PR-AUC | Direct W=4 Cov @ 5% / 10% FP | Learned W=4 Cov @ 5% / 10% FP |
|---|---|---|---|---|---|---|
| GLM-5.3 DMA (`k=1`, 41 layers) | {g_ood['direct_dma']['m16_rec']:.4f} | **{g_ood['dma']['m16_rec']:.4f}** | {g_ood['direct_dma']['miss_pr_auc']:.4f} | **{g_ood['dma']['miss_pr_auc']:.4f}** | {g_ood['direct_dma']['w4_cov_at_5pct_fp']:.4f} / {g_ood['direct_dma']['w4_cov_at_10pct_fp']:.4f} | **{g_ood['dma']['w4_cov_at_5pct_fp']:.4f} / {g_ood['dma']['w4_cov_at_10pct_fp']:.4f}** |
| GLM-5.3 NVMe (`k=4`, 38 layers) | {g_ood['direct_nvme']['m16_rec']:.4f} | **{g_ood['nvme']['m16_rec']:.4f}** | {g_ood['direct_nvme']['miss_pr_auc']:.4f} | **{g_ood['nvme']['miss_pr_auc']:.4f}** | {g_ood['direct_nvme']['w4_cov_at_5pct_fp']:.4f} / {g_ood['direct_nvme']['w4_cov_at_10pct_fp']:.4f} | **{g_ood['nvme']['w4_cov_at_5pct_fp']:.4f} / {g_ood['nvme']['w4_cov_at_10pct_fp']:.4f}** |
| Qwen3.8 DMA (`k=2`, 47 layers) | {q_ood['direct_dma']['m16_rec']:.4f} | **{q_ood['dma']['m16_rec']:.4f}** | {q_ood['direct_dma']['miss_pr_auc']:.4f} | **{q_ood['dma']['miss_pr_auc']:.4f}** | {q_ood['direct_dma']['w4_cov_at_5pct_fp']:.4f} / {q_ood['direct_dma']['w4_cov_at_10pct_fp']:.4f} | **{q_ood['dma']['w4_cov_at_5pct_fp']:.4f} / {q_ood['dma']['w4_cov_at_10pct_fp']:.4f}** |
| Qwen3.8 NVMe (`k=4`, 44 layers) | {q_ood['direct_nvme']['m16_rec']:.4f} | **{q_ood['nvme']['m16_rec']:.4f}** | {q_ood['direct_nvme']['miss_pr_auc']:.4f} | **{q_ood['nvme']['miss_pr_auc']:.4f}** | {q_ood['direct_nvme']['w4_cov_at_5pct_fp']:.4f} / {q_ood['direct_nvme']['w4_cov_at_10pct_fp']:.4f} | **{q_ood['nvme']['w4_cov_at_5pct_fp']:.4f} / {q_ood['nvme']['w4_cov_at_10pct_fp']:.4f}** |
| DeepSeek-V4.1 DMA (`k=1`, 39 layers) | {d_ood['direct_dma']['m16_rec']:.4f} | **{d_ood['dma']['m16_rec']:.4f}** | {d_ood['direct_dma']['miss_pr_auc']:.4f} | **{d_ood['dma']['miss_pr_auc']:.4f}** | {d_ood['direct_dma']['w4_cov_at_5pct_fp']:.4f} / {d_ood['direct_dma']['w4_cov_at_10pct_fp']:.4f} | **{d_ood['dma']['w4_cov_at_5pct_fp']:.4f} / {d_ood['dma']['w4_cov_at_10pct_fp']:.4f}** |
| DeepSeek-V4.1 NVMe (`k=4`, 36 layers) | {d_ood['direct_nvme']['m16_rec']:.4f} | **{d_ood['nvme']['m16_rec']:.4f}** | {d_ood['direct_nvme']['miss_pr_auc']:.4f} | **{d_ood['nvme']['miss_pr_auc']:.4f}** | {d_ood['direct_nvme']['w4_cov_at_5pct_fp']:.4f} / {d_ood['direct_nvme']['w4_cov_at_10pct_fp']:.4f} | **{d_ood['nvme']['w4_cov_at_5pct_fp']:.4f} / {d_ood['nvme']['w4_cov_at_10pct_fp']:.4f}** |

Early-layer Embed-Reshaper held-out decode performance (top-16 recall / VRAM-miss PR-AUC):

- **GLM-5.3**: `L00` {g_ood['embed_reshaper']['embed_L0']['m16_rec']:.4f} / {g_ood['embed_reshaper']['embed_L0']['miss_pr_auc']:.4f}, `L01` {g_ood['embed_reshaper']['embed_L1']['m16_rec']:.4f} / {g_ood['embed_reshaper']['embed_L1']['miss_pr_auc']:.4f}, `L02` {g_ood['embed_reshaper']['embed_L2']['m16_rec']:.4f} / {g_ood['embed_reshaper']['embed_L2']['miss_pr_auc']:.4f}, `L03` {g_ood['embed_reshaper']['embed_L3']['m16_rec']:.4f} / {g_ood['embed_reshaper']['embed_L3']['miss_pr_auc']:.4f}
- **Qwen3.8**: `L00` {q_ood['embed_reshaper']['embed_L0']['m16_rec']:.4f} / {q_ood['embed_reshaper']['embed_L0']['miss_pr_auc']:.4f}, `L01` {q_ood['embed_reshaper']['embed_L1']['m16_rec']:.4f} / {q_ood['embed_reshaper']['embed_L1']['miss_pr_auc']:.4f}, `L02` {q_ood['embed_reshaper']['embed_L2']['m16_rec']:.4f} / {q_ood['embed_reshaper']['embed_L2']['miss_pr_auc']:.4f}, `L03` {q_ood['embed_reshaper']['embed_L3']['m16_rec']:.4f} / {q_ood['embed_reshaper']['embed_L3']['miss_pr_auc']:.4f}
- **DeepSeek-V4.1**: `L00` {d_ood['embed_reshaper']['embed_L0']['m16_rec']:.4f} / {d_ood['embed_reshaper']['embed_L0']['miss_pr_auc']:.4f}, `L01` {d_ood['embed_reshaper']['embed_L1']['m16_rec']:.4f} / {d_ood['embed_reshaper']['embed_L1']['miss_pr_auc']:.4f}, `L02` {d_ood['embed_reshaper']['embed_L2']['m16_rec']:.4f} / {d_ood['embed_reshaper']['embed_L2']['miss_pr_auc']:.4f}, `L03` {d_ood['embed_reshaper']['embed_L3']['m16_rec']:.4f} / {d_ood['embed_reshaper']['embed_L3']['miss_pr_auc']:.4f}

## Usage

`ignition export --tiered-moe-offload` defaults to `--offload-predictor auto`, which automatically
downloads the pinned predictor for supported recipes (`glm53`, `qwen38`, `deepseek41`) from this
repository. To supply local weights explicitly:

```sh
hf download local-inference-lab/hyperflare-offload-predictors --include "deepseek41/*" --local-dir ./predictors

# Learned lookahead predictor + non-uniform knapsack partitioning (DeepSeek-V4.1-Flash TP2)
ignition export deepseek-v4.1-flash \\
  --gpus 0,1 \\
  --tiered-moe-offload \\
  --offload-predictor learned \\
  --offload-predictor-weights ./predictors/deepseek41/model.safetensors

# Demand-only offloading with non-uniform knapsack partitioning only
ignition export deepseek-v4.1-flash \\
  --gpus 0,1 \\
  --tiered-moe-offload \\
  --offload-predictor none \\
  --offload-predictor-weights ./predictors/deepseek41/knapsack.safetensors
```

## Scope and Compatibility Constraints

- Each predictor checkpoint is coupled to the exact router weights and hidden-state geometry of its
  target model (`num_moe_layers`, `num_experts`, `hidden_size`, `router_kind`). `TieredMoeRuntime`
  validates all required tensor names and shapes at load time via `validate_offload_checkpoint`.
- `glm53` and `qwen38` target single-GPU (`TP=1`) SM120/SM121 NVFP4 exports with
  `--no-mixed-prefill`. `deepseek41` targets tensor-parallel (`TP=2`) SM120/SM121 MXFP4
  (`w4a8_mx` repacked) exports where each rank runs its own independent `AsyncTransfer` channel
  and predictor over pre-sharded expert slabs.
- Prefetching is advisory and never changes router outputs or expert arithmetic; numerical parity
  with fully resident execution is preserved independently of prediction accuracy.
"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("/data/flare-offload-research/hf_export/hyperflare-offload-predictors"),
    )
    parser.add_argument(
        "--license-src",
        type=Path,
        default=Path("/home/luke/projects/hyperflare-recipes/LICENSE"),
    )
    args = parser.parse_args()

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    configs: dict[str, dict[str, Any]] = {}
    for spec in DEFAULT_SPECS:
        configs[spec.subdir] = _package_one(spec, out_dir)
        print(
            f"[ok] packaged {spec.subdir}: "
            f"{configs[spec.subdir]['predictor']['tensor_count']} tensors, "
            f"{configs[spec.subdir]['predictor']['file_size_bytes'] / (1024 * 1024):.2f} MiB"
        )

    # Write standard Apache-2.0 license text (strip repo-specific copyright banner if present).
    license_lines = args.license_src.read_text(encoding="utf-8").splitlines()
    start_idx = next((i for i, line in enumerate(license_lines) if "Apache License" in line), 0)
    (out_dir / "LICENSE").write_text("\n".join(license_lines[start_idx:]).strip() + "\n", encoding="utf-8")
    (out_dir / "README.md").write_text(_render_readme(configs), encoding="utf-8")
    print(f"[ok] wrote README.md and LICENSE under {out_dir}")


if __name__ == "__main__":
    main()
