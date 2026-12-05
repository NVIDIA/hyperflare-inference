# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Verify token and top-k logprob numerical parity across 3-tier VRAM/RAM budgets."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from scripts.expert_offload_sim.bench_live_flare import FlareServer, PROMPTS, _http_post_json, _extract_async_metrics, _scrape_metrics


def _query_logprobs(base_url: str, model_id: str, prompt: str, *, max_tokens: int = 32) -> dict[str, Any]:
    payload = {
        "model": model_id,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "seed": 42,
        "logprobs": True,
        "top_logprobs": 5,
        "stream": False,
    }
    resp = _http_post_json(f"{base_url}/v1/chat/completions", payload)
    choice = resp["choices"][0]
    msg = choice["message"]
    text = (msg.get("reasoning_content") or "") + (msg.get("content") or "")
    lp_content = (choice.get("logprobs") or {}).get("content") or []
    return {
        "text": text,
        "tokens": [c.get("token") for c in lp_content],
        "logprobs": [c.get("logprob") for c in lp_content],
        "top_logprobs": [
            {e["token"]: e["logprob"] for e in (c.get("top_logprobs") or [])}
            for c in lp_content
        ],
    }


def _collect(
    core: str,
    config: Path,
    vram: str,
    ram: str,
    gpu: str | int,
    port: int,
    kv_limit: str | None,
    log_path: Path,
    max_tokens: int,
    extra_args: list[str] | None = None,
    flare_bin: Path | None = None,
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    with FlareServer(
        core=core,
        core_cache=None,
        config_path=config,
        gpu=gpu,
        port=port,
        flare_bin=flare_bin,
        pool_vram=vram,
        pool_ram=ram,
        kv_cache_limit=kv_limit,
        extra_args=extra_args,
        log_path=log_path,
    ) as srv:
        for key in ("code", "math", "json"):
            out[key] = _query_logprobs(srv.base_url, srv.model_id, PROMPTS[key], max_tokens=max_tokens)
        metrics = _extract_async_metrics(_scrape_metrics(srv.base_url))
    return {"outputs": out, "async_metrics": metrics}


def _compare(ref: dict[str, Any], test: dict[str, Any]) -> dict[str, Any]:
    per_prompt = {}
    for key in ("code", "math", "json"):
        r = ref["outputs"][key]
        t = test["outputs"][key]
        rt, tt = r["text"], t["text"]
        prefix = 0
        for a, b in zip(rt, tt):
            if a == b:
                prefix += 1
            else:
                break
        # Compare step-0 (prefill first-token) exact top-5 logprobs & shared prefix logprobs!
        step0_diffs = []
        if r["top_logprobs"] and t["top_logprobs"]:
            r0, t0 = r["top_logprobs"][0], t["top_logprobs"][0]
            for tok, rv in r0.items():
                if tok in t0:
                    step0_diffs.append(abs(float(rv) - float(t0[tok])))
        shared_toks = 0
        shared_lp_diffs = []
        for rt_i, tt_i, rlp, tlp in zip(r["tokens"], t["tokens"], r["logprobs"], t["logprobs"]):
            if rt_i == tt_i:
                shared_toks += 1
                if rlp is not None and tlp is not None:
                    shared_lp_diffs.append(abs(float(rlp) - float(tlp)))
            else:
                break
        per_prompt[key] = {
            "exact_text_match": rt == tt,
            "ref_len": len(rt),
            "test_len": len(tt),
            "matching_prefix_chars": prefix,
            "matching_prefix_tokens": shared_toks,
            "total_ref_tokens": len(r["tokens"]),
            "step0_top5_overlap": len(step0_diffs),
            "step0_top5_max_abs_lp_diff": max(step0_diffs) if step0_diffs else None,
            "shared_prefix_max_abs_lp_diff": max(shared_lp_diffs) if shared_lp_diffs else None,
            "shared_prefix_mean_abs_lp_diff": (sum(shared_lp_diffs) / len(shared_lp_diffs)) if shared_lp_diffs else None,
            "ref_preview": rt[:160],
            "test_preview": tt[:160],
        }
    return per_prompt


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--core", required=True)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--ref-vram", required=True)
    p.add_argument("--ref-ram", required=True)
    p.add_argument("--test-configs", nargs="+", required=True, help="Pairs like 12.7G:32G 6.4G:0")
    p.add_argument("--kv-cache-limit", default=None)
    p.add_argument("--max-tokens", type=int, default=48)
    p.add_argument("--gpu", type=str, default="0")
    p.add_argument("--flare-bin", type=Path, default=None)
    p.add_argument("--port", type=int, default=18310)
    p.add_argument("--extra-arg", action="append", default=[])
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    extra = args.extra_arg or None
    ref = _collect(
        args.core, args.config, args.ref_vram, args.ref_ram, args.gpu, args.port,
        args.kv_cache_limit, args.out.with_suffix(".ref.log"), args.max_tokens, extra_args=extra,
        flare_bin=args.flare_bin,
    )
    comparisons = {}
    for spec in args.test_configs:
        v, r = spec.split(":")
        tag = spec.replace(":", "_").replace(".", "p")
        res = _collect(
            args.core, args.config, v, r, args.gpu, args.port,
            args.kv_cache_limit, args.out.with_suffix(f".{tag}.log"), args.max_tokens, extra_args=extra,
            flare_bin=args.flare_bin,
        )
        comparisons[spec] = {
            "prompts": _compare(ref, res),
            "async_metrics": {
                k: v_val for k, v_val in res["async_metrics"].items() if "async_transfer" in k
            },
        }
    report = {
        "core": args.core,
        "ref": f"{args.ref_vram}:{args.ref_ram}",
        "comparisons": comparisons,
    }
    args.out.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
