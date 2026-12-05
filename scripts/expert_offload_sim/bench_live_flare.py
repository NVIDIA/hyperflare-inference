# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Live `flare run CORE` numerical parity, 3-tier pool sweep, and ablation benchmark runner.

Launches the compiled native `flare` binary over exported cores (never `ignition debug-serve`),
polls `/v1/models` until ready, runs deterministic parity or low-concurrency speculative decoding
workloads (`B=1, 2`, 4K prefill, domain switches), scrapes Prometheus `/metrics` (including
`async_transfer` byte and command counters), and drains cleanly via SIGTERM.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re
import signal
import subprocess
import sys
import time
from typing import Any
import urllib.error
import urllib.request

FLARE_BIN = (
    Path("/data/flare-worktrees/async-transfer-primitive/flare-cli/target/release/flare")
    if Path("/data/flare-worktrees/async-transfer-primitive/flare-cli/target/release/flare").exists()
    else Path("/home/luke/projects/flare/flare-cli/target/release/flare")
)

PROMPTS = {
    "code": (
        "Write a concise, production-quality Rust implementation of an intrusive lock-free "
        "single-producer single-consumer ring buffer with acquire/release memory ordering, "
        "power-of-two masking, and a brief explanation of every memory barrier."
    ),
    "math": (
        "Prove that for every integer n >= 1, the sum of 1 / (k * (k + 1) * (k + 2)) from "
        "k = 1 to n equals n * (n + 3) / (4 * (n + 1) * (n + 2)), then compute the exact "
        "limit as n approaches infinity and verify for n = 1, 2, 3."
    ),
    "prose": (
        "Explain clearly how PCIe Gen5 DMA copy engines, Linux io_uring direct NVMe reads, "
        "and GPU L2 cache residency interact when streaming Mixture-of-Experts weights "
        "during single-user speculative decoding on a workstation GPU."
    ),
    "json": (
        "Produce a structured JSON specification (valid JSON only, no markdown fences) "
        "describing a 3-tier memory hierarchy with keys: tiers, latencies_us, bandwidth_gbps, "
        "eviction_policy, and prefetch_horizons."
    ),
}


def _make_long_prompt(target_words: int = 2800) -> str:
    base = (
        "Section {i}: In modern Mixture-of-Experts language models, sparse routing selects "
        "a small subset of experts per token across forty-eight decoder layers. When total "
        "expert parameters exceed device memory capacity, placing hot experts in GDDR7, "
        "warm experts in pinned host DRAM, and cold experts in 4 KiB-aligned NVMe extent "
        "segments allows asynchronous overlap between layer compute, PCIe Gen5 DMA, and "
        "io_uring storage transfers. Tracking per-layer reuse distance reveals sharp "
        "concentration in shallow and deep layers alongside flatter distributions in middle "
        "layers, motivating non-uniform knapsack partitioning.\n"
    )
    parts = []
    words = 0
    idx = 1
    while words < target_words:
        chunk = base.format(i=idx)
        parts.append(chunk)
        words += len(chunk.split())
        idx += 1
    parts.append("\nSummarize the three key architectural principles described above in five bullet points.")
    return "".join(parts)


def _http_get(url: str, timeout: float = 5.0) -> str:
    req = urllib.request.Request(url, method="GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read().decode("utf-8", errors="replace")


def _http_post_json(url: str, payload: dict[str, Any], timeout: float = 180.0) -> dict[str, Any]:
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _scrape_metrics(base_url: str) -> dict[str, float]:
    raw = _http_get(f"{base_url}/metrics", timeout=10.0)
    out: dict[str, float] = {}
    for line in raw.splitlines():
        if not line or line.startswith("#"):
            continue
        m = re.match(r"^([a-zA-Z_:][a-zA-Z0-9_:]*(?:\{[^}]*\})?)\s+([-+0-9.eE]+|NaN|Inf)$", line.strip())
        if m:
            try:
                out[m.group(1)] = float(m.group(2))
            except ValueError:
                pass
    return out


def _extract_async_metrics(metrics: dict[str, float]) -> dict[str, float]:
    interesting = {}
    for k, v in metrics.items():
        if any(
            tok in k
            for tok in (
                "async_transfer",
                "speculative",
                "draft",
                "decode",
                "prefill",
                "step_duration",
                "tokens_total",
            )
        ):
            interesting[k] = v
    return interesting


class FlareServer:
    """Manages one `flare run CORE` subprocess with guaranteed SIGTERM drain."""

    def __init__(
        self,
        *,
        core: str,
        core_cache: Path | None,
        config_path: Path | None = None,
        gpu: str | int,
        port: int,
        flare_bin: Path | None = None,
        pool_vram: str | None = None,
        pool_ram: str | None = None,
        kv_cache_limit: str | None = None,
        draft_tokens: int | None = None,
        adaptive_verification: bool | None = None,
        embedding_storage: str | None = None,
        max_concurrency: int | None = None,
        extra_args: list[str] | None = None,
        log_path: Path | None = None,
    ) -> None:
        self.core = core
        self.port = port
        self.base_url = f"http://127.0.0.1:{port}"
        self.log_path = log_path
        cmd = [
            str(flare_bin or FLARE_BIN),
            "run",
            core,
            "--offline",
            "--no-advertise",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--gpus",
            str(gpu),
        ]
        if config_path is not None:
            cmd.extend(["--config", str(config_path)])
        if core_cache is not None:
            cmd.extend(["--core-cache", str(core_cache)])
        if pool_vram is not None:
            cmd.extend(["--pool-vram-memory", str(pool_vram)])
        if pool_ram is not None:
            cmd.extend(["--pool-ram-memory", str(pool_ram)])
        if kv_cache_limit is not None:
            cmd.extend(["--kv-cache-limit", str(kv_cache_limit)])
        if draft_tokens is not None:
            cmd.extend(["--mtp-draft-tokens", str(draft_tokens)])
        if adaptive_verification is True:
            cmd.append("--mtp-adaptive-verification")
        elif adaptive_verification is False:
            cmd.append("--no-mtp-adaptive-verification")
        if embedding_storage is not None:
            cmd.extend(["--embedding-table-storage", embedding_storage])
        if max_concurrency is not None:
            cmd.extend(["--max-concurrency", str(max_concurrency)])
        if extra_args:
            cmd.extend(extra_args)
        self.cmd = cmd
        self.proc: subprocess.Popen[str] | None = None
        self._log_file: Any = None
        self.model_id: str = ""
        self.startup_s: float = 0.0
        self.shutdown_s: float = 0.0

    def __enter__(self) -> FlareServer:
        t0 = time.monotonic()
        if self.log_path is not None:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            self._log_file = self.log_path.open("w")
            stdout = self._log_file
            stderr = subprocess.STDOUT
        else:
            stdout = subprocess.PIPE
            stderr = subprocess.STDOUT
        self.proc = subprocess.Popen(self.cmd, stdout=stdout, stderr=stderr, text=True)

        deadline = t0 + 360.0
        while time.monotonic() < deadline:
            if self.proc.poll() is not None:
                tail = ""
                if self.log_path is not None and self.log_path.exists():
                    tail = self.log_path.read_text()[-4000:]
                elif self.proc.stdout is not None:
                    tail = self.proc.stdout.read()[-4000:]
                raise RuntimeError(f"flare run exited early (rc={self.proc.returncode}):\n{tail}")
            try:
                body = _http_get(f"{self.base_url}/v1/models", timeout=2.0)
                parsed = json.loads(body)
                data = parsed.get("data", [])
                if data:
                    self.model_id = data[0]["id"]
                    self.startup_s = time.monotonic() - t0
                    return self
            except Exception:
                time.sleep(0.3)
        self.stop()
        raise TimeoutError(f"flare run did not become ready within 360s: {' '.join(self.cmd)}")

    def stop(self) -> None:
        if self.proc is None:
            return
        t0 = time.monotonic()
        if self.proc.poll() is None:
            self.proc.send_signal(signal.SIGTERM)
            try:
                self.proc.wait(timeout=45.0)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=10.0)
        self.shutdown_s = time.monotonic() - t0
        if self._log_file is not None:
            self._log_file.close()
            self._log_file = None
        self.proc = None

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.stop()


def _run_completion(
    base_url: str,
    model_id: str,
    prompt: str,
    *,
    max_tokens: int,
    temperature: float = 0.0,
    seed: int = 42,
    chat: bool = True,
) -> dict[str, Any]:
    t0 = time.monotonic()
    if chat:
        payload = {
            "model": model_id,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "temperature": temperature,
            "seed": seed,
            "stream": False,
        }
        resp = _http_post_json(f"{base_url}/v1/chat/completions", payload)
        msg = resp["choices"][0]["message"]
        text = (msg.get("reasoning_content") or "") + (msg.get("content") or "")
    else:
        payload = {
            "model": model_id,
            "prompt": prompt,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "seed": seed,
            "stream": False,
        }
        resp = _http_post_json(f"{base_url}/v1/completions", payload)
        text = resp["choices"][0].get("text") or ""
    dt = time.monotonic() - t0
    usage = resp.get("usage", {})
    comp_toks = int(usage.get("completion_tokens", 0))
    prompt_toks = int(usage.get("prompt_tokens", 0))
    return {
        "text": text,
        "prompt_tokens": prompt_toks,
        "completion_tokens": comp_toks,
        "elapsed_s": dt,
        "tok_per_s": comp_toks / max(dt, 1e-6),
        "finish_reason": resp["choices"][0].get("finish_reason"),
    }


def _run_streaming_ttft_tpot(
    base_url: str,
    model_id: str,
    prompt: str,
    *,
    max_tokens: int,
    temperature: float = 0.0,
    seed: int = 42,
) -> dict[str, Any]:
    """Measure exact streaming TTFT and steady-state decode tok/s cleanly."""
    payload = {
        "model": model_id,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "seed": seed,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url}/v1/chat/completions",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t_start = time.monotonic()
    t_first: float | None = None
    chunks = 0
    prompt_tokens = 0
    completion_tokens = 0
    text_parts: list[str] = []
    with urllib.request.urlopen(req, timeout=300.0) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if data_str == "[DONE]":
                break
            obj = json.loads(data_str)
            if obj.get("usage"):
                prompt_tokens = int(obj["usage"].get("prompt_tokens", prompt_tokens))
                completion_tokens = int(obj["usage"].get("completion_tokens", completion_tokens))
            choices = obj.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                piece = (delta.get("reasoning_content") or "") + (delta.get("content") or "")
                if piece:
                    if t_first is None:
                        t_first = time.monotonic()
                    chunks += 1
                    text_parts.append(piece)
    t_end = time.monotonic()
    ttft_s = (t_first - t_start) if t_first is not None else (t_end - t_start)
    decode_s = max(t_end - (t_first if t_first is not None else t_start), 1e-6)
    gen_toks = max(completion_tokens, chunks)
    decode_tok_s = max(gen_toks - 1, 1) / decode_s if gen_toks > 1 else gen_toks / max(t_end - t_start, 1e-6)
    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": gen_toks,
        "ttft_ms": ttft_s * 1000.0,
        "decode_s": decode_s,
        "decode_tok_per_s": decode_tok_s,
        "total_tok_per_s": gen_toks / max(t_end - t_start, 1e-6),
        "text_preview": "".join(text_parts)[:160],
    }


def run_benchmark_suite(server: FlareServer, *, decode_tokens: int = 256, run_prefill4k: bool = True, run_b2: bool = True) -> dict[str, Any]:
    """Run warmup + B=1 steady decode + domain switches + B=2 concurrent + 4K cold prefill."""
    # Warmup 32 tokens so caches / JIT / GPU clocks settle
    _run_completion(server.base_url, server.model_id, "Count from 1 to 10.", max_tokens=32, temperature=0.0, seed=1)

    m_before = _scrape_metrics(server.base_url)

    # 1. B=1 steady-state decode across 3 diverse domains (measures domain-switch resilience too!)
    b1_runs: dict[str, Any] = {}
    for key in ("code", "math", "prose"):
        b1_runs[key] = _run_streaming_ttft_tpot(
            server.base_url, server.model_id, PROMPTS[key],
            max_tokens=decode_tokens, temperature=0.0, seed=42,
        )
    b1_mean_tok_s = sum(r["decode_tok_per_s"] for r in b1_runs.values()) / len(b1_runs)

    # 2. B=2 concurrent decode
    b2_res: dict[str, Any] | None = None
    if run_b2:
        t0 = time.monotonic()
        with ThreadPoolExecutor(max_workers=2) as pool:
            f1 = pool.submit(
                _run_streaming_ttft_tpot, server.base_url, server.model_id, PROMPTS["code"],
                max_tokens=decode_tokens, temperature=0.0, seed=101,
            )
            f2 = pool.submit(
                _run_streaming_ttft_tpot, server.base_url, server.model_id, PROMPTS["math"],
                max_tokens=decode_tokens, temperature=0.0, seed=102,
            )
            r1, r2 = f1.result(), f2.result()
        wall = time.monotonic() - t0
        tot_toks = r1["completion_tokens"] + r2["completion_tokens"]
        b2_res = {
            "wall_s": wall,
            "total_completion_tokens": tot_toks,
            "aggregate_tok_per_s": tot_toks / max(wall, 1e-6),
            "per_req_mean_decode_tok_per_s": 0.5 * (r1["decode_tok_per_s"] + r2["decode_tok_per_s"]),
            "runs": [r1, r2],
        }

    # 3. 4K-token cold prefill TTFT + short decode
    prefill4k_res: dict[str, Any] | None = None
    if run_prefill4k:
        long_p = _make_long_prompt(2800)
        prefill4k_res = _run_streaming_ttft_tpot(
            server.base_url, server.model_id, long_p,
            max_tokens=64, temperature=0.0, seed=77,
        )

    m_after = _scrape_metrics(server.base_url)
    delta_metrics = {
        k: m_after[k] - m_before.get(k, 0.0)
        for k in m_after
        if any(
            tok in k
            for tok in (
                "async_transfer",
                "speculative",
                "accepted",
                "draft",
                "verification",
                "replay_gpu",
                "tokens_total",
                "launches_total",
            )
        )
    }
    return {
        "core": server.core,
        "model_id": server.model_id,
        "startup_s": server.startup_s,
        "b1_mean_decode_tok_per_s": b1_mean_tok_s,
        "b1_runs": b1_runs,
        "b2": b2_res,
        "prefill4k": prefill4k_res,
        "metrics_delta": delta_metrics,
        "metrics_after_async": _extract_async_metrics(m_after),
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=("parity", "bench"), required=True)
    p.add_argument("--core", required=True)
    p.add_argument("--core-cache", type=Path, default=None)
    p.add_argument("--config", type=Path, default=None)
    p.add_argument("--ref-core", default=None)
    p.add_argument("--ref-core-cache", type=Path, default=None)
    p.add_argument("--ref-config", type=Path, default=None)
    p.add_argument("--ref-pool-vram", default=None)
    p.add_argument("--ref-pool-ram", default=None)
    p.add_argument("--kv-cache-limit", default=None)
    p.add_argument("--gpu", type=str, default="0")
    p.add_argument("--flare-bin", type=Path, default=None)
    p.add_argument("--port", type=int, default=18091)
    p.add_argument("--pool-vram", default=None)
    p.add_argument("--pool-ram", default=None)
    p.add_argument("--draft-tokens", type=int, default=None)
    p.add_argument("--adaptive", choices=("on", "off", "default"), default="default")
    p.add_argument("--embedding-storage", default=None)
    p.add_argument("--max-concurrency", type=int, default=4)
    p.add_argument("--decode-tokens", type=int, default=256)
    p.add_argument("--no-prefill4k", action="store_true")
    p.add_argument("--no-b2", action="store_true")
    p.add_argument("--log", type=Path, default=None)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--extra-arg", action="append", default=[], help="Extra flag passed verbatim to flare run")
    args = p.parse_args()

    adaptive_flag = None if args.adaptive == "default" else (args.adaptive == "on")

    if args.mode == "parity":
        assert args.ref_core is not None, "--ref-core is required for parity mode"
        ref_outputs: dict[str, dict[str, Any]] = {}
        with FlareServer(
            core=args.ref_core, core_cache=args.ref_core_cache, config_path=args.ref_config,
            gpu=args.gpu, port=args.port, flare_bin=args.flare_bin,
            pool_vram=args.ref_pool_vram, pool_ram=args.ref_pool_ram,
            kv_cache_limit=args.kv_cache_limit,
            draft_tokens=args.draft_tokens, adaptive_verification=adaptive_flag,
            embedding_storage=args.embedding_storage, max_concurrency=args.max_concurrency,
            log_path=args.log.with_suffix(".ref.log") if args.log else None,
        ) as srv:
            for key in ("code", "math", "json"):
                ref_outputs[key] = _run_completion(srv.base_url, srv.model_id, PROMPTS[key], max_tokens=96, temperature=0.0, seed=42)

        test_outputs: dict[str, dict[str, Any]] = {}
        with FlareServer(
            core=args.core, core_cache=args.core_cache, config_path=args.config, gpu=args.gpu, port=args.port,
            flare_bin=args.flare_bin,
            pool_vram=args.pool_vram, pool_ram=args.pool_ram,
            kv_cache_limit=args.kv_cache_limit,
            draft_tokens=args.draft_tokens, adaptive_verification=adaptive_flag,
            embedding_storage=args.embedding_storage, max_concurrency=args.max_concurrency,
            extra_args=args.extra_arg or None,
            log_path=args.log,
        ) as srv:
            for key in ("code", "math", "json"):
                test_outputs[key] = _run_completion(srv.base_url, srv.model_id, PROMPTS[key], max_tokens=96, temperature=0.0, seed=42)
            metrics = _extract_async_metrics(_scrape_metrics(srv.base_url))

        matches = {}
        for key in ("code", "math", "json"):
            rt = ref_outputs[key]["text"]
            tt = test_outputs[key]["text"]
            prefix_match = 0
            for a, b in zip(rt, tt):
                if a == b:
                    prefix_match += 1
                else:
                    break
            matches[key] = {
                "exact_match": rt == tt,
                "ref_len": len(rt),
                "test_len": len(tt),
                "matching_prefix_chars": prefix_match,
                "ref_preview": rt[:200],
                "test_preview": tt[:200],
            }
        result = {
            "ref_core": args.ref_core,
            "test_core": args.core,
            "pool_vram": args.pool_vram,
            "pool_ram": args.pool_ram,
            "matches": matches,
            "all_exact": all(v["exact_match"] for v in matches.values()),
            "async_metrics": metrics,
        }
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2))
        print(json.dumps(result, indent=2))
        return

    with FlareServer(
        core=args.core, core_cache=args.core_cache, config_path=args.config, gpu=args.gpu, port=args.port,
        flare_bin=args.flare_bin,
        pool_vram=args.pool_vram, pool_ram=args.pool_ram,
        kv_cache_limit=args.kv_cache_limit,
        draft_tokens=args.draft_tokens, adaptive_verification=adaptive_flag,
        embedding_storage=args.embedding_storage, max_concurrency=args.max_concurrency,
        extra_args=args.extra_arg or None,
        log_path=args.log,
    ) as srv:
        res = run_benchmark_suite(
            srv,
            decode_tokens=args.decode_tokens,
            run_prefill4k=not args.no_prefill4k,
            run_b2=not args.no_b2,
        )
    res["shutdown_s"] = srv.shutdown_s
    res["pool_vram"] = args.pool_vram
    res["pool_ram"] = args.pool_ram
    res["draft_tokens"] = args.draft_tokens
    res["adaptive"] = args.adaptive
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=2))
    print(
        f"[DONE] core={args.core} vram={args.pool_vram} ram={args.pool_ram} "
        f"draft={args.draft_tokens} adapt={args.adaptive} | "
        f"B1={res['b1_mean_decode_tok_per_s']:.1f} tok/s | "
        f"B2={res['b2']['aggregate_tok_per_s']:.1f} tok/s (agg) | "
        f"prefill4k_ttft={res['prefill4k']['ttft_ms']:.0f} ms | "
        f"startup={res['startup_s']:.1f}s shutdown={res['shutdown_s']:.1f}s"
        if res["b2"] and res["prefill4k"]
        else f"[DONE] B1={res['b1_mean_decode_tok_per_s']:.1f} tok/s"
    )


if __name__ == "__main__":
    main()
