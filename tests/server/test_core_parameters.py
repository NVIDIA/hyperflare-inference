# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Native `flare run` qualification for core-declared FP32 core_parameters.

Live GPU tests require FLARE_RUN_CUDA_TESTS=1, an assigned CUDA_VISIBLE_DEVICES,
FLARE_CORE_PARAMETERS_TEST_CORE pointing to a core that declares at least one
non-degenerate FP32 core_parameter (with speculative decoding enabled), and
optional FLARE_TEST_PUBLISHER_KEYS / FLARE_LEGACY_TEST_CORE (a declaration-free
core) / FLARE_LEGACY_TEST_PUBLISHER_KEYS.
Build `flare-cli/target/release/flare` before running GPU tests.
"""

from concurrent.futures import ThreadPoolExecutor
import contextlib
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import socket
import subprocess
import time
import urllib.error
import urllib.request

import pytest


ROOT = Path(__file__).resolve().parents[2]
_SPEC_ROUND_RE = re.compile(
    r'^flare_speculative_rounds_total\{batch="(\d+)",width="(\d+)"\}\s+([0-9eE.+-]+)$',
    re.MULTILINE,
)

_gpu_core_params = pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1"
    or not os.environ.get("FLARE_CORE_PARAMETERS_TEST_CORE")
    or not os.environ.get("CUDA_VISIBLE_DEVICES"),
    reason="requires FLARE_RUN_CUDA_TESTS=1, CUDA_VISIBLE_DEVICES, and FLARE_CORE_PARAMETERS_TEST_CORE",
)

_gpu_legacy = pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1"
    or not os.environ.get("FLARE_LEGACY_TEST_CORE")
    or not os.environ.get("CUDA_VISIBLE_DEVICES"),
    reason="requires FLARE_RUN_CUDA_TESTS=1, CUDA_VISIBLE_DEVICES, and FLARE_LEGACY_TEST_CORE",
)


def parse_core_parameters_card(models_payload):
    """Extract the model ID and `flare.core_parameters` list from `/v1/models`."""
    data = models_payload["data"]
    assert isinstance(data, list) and data, "empty /v1/models response"
    card = data[0]
    params = card["flare"]["core_parameters"]
    assert isinstance(params, list)
    for entry in params:
        assert isinstance(entry["name"], str) and entry["name"]
        assert isinstance(entry["default"], (int, float)) and not isinstance(entry["default"], bool)
        if entry.get("range") is not None:
            bounds = entry["range"]
            assert bounds["min"] <= entry["default"] <= bounds["max"]
    return card["id"], params


def total_speculative_rounds(metrics_text, *, min_batch=1):
    """Sum `flare_speculative_rounds_total` series with `batch >= min_batch`."""
    return sum(
        float(match.group(3))
        for match in _SPEC_ROUND_RE.finditer(metrics_text)
        if int(match.group(1)) >= min_batch
    )


def _probe_values(param):
    """Choose deterministic (default, low, high, clamped_high) test values for one parameter."""
    default = float(param["default"])
    bounds = param.get("range")
    if bounds is not None:
        low = float(bounds["min"])
        high = float(bounds["max"])
        clamped_high = high + 10.0
    else:
        low = default - 1.0
        high = default + 1.0
        clamped_high = high
    return default, low, high, clamped_high


def _invalid_core_parameter_bodies(declared_name):
    return [
        {"__undeclared_param__": 1.0},
        {declared_name: True},
        {declared_name: "1.0"},
        {declared_name: 2**-150},
        [1.0],
    ]


class _FlareService:
    def __init__(self, url, process, log_path):
        self.url = url
        self.process = process
        self.log_path = log_path

    def get(self, path):
        with urllib.request.urlopen(self.url + path, timeout=15) as response:
            return response.read().decode()

    def post_json(self, path, body):
        headers = {"Content-Type": "application/json"}
        if path == "/v1/messages":
            headers["anthropic-version"] = "2023-06-01"
        req = urllib.request.Request(
            self.url + path,
            json.dumps(body).encode(),
            headers,
        )
        try:
            with urllib.request.urlopen(req, timeout=180) as resp:
                return resp.status, json.load(resp)
        except urllib.error.HTTPError as err:
            return err.code, json.loads(err.read().decode())


@contextlib.contextmanager
def _serve_core(tmp_path, name, core_path, *, drafts=None, flags=(), publisher_keys=None):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    log_path = tmp_path / f"{name}.log"
    # `--gpus` indices are relative to CUDA_VISIBLE_DEVICES, so visible GPUs map to 0..N-1.
    devices = ",".join(str(rank) for rank in range(len(os.environ["CUDA_VISIBLE_DEVICES"].split(","))))
    args = [
        str(ROOT / "flare-cli/target/release/flare"),
        "run",
        str(core_path),
        "--gpus",
        devices,
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        *flags,
    ]
    if drafts is not None:
        args.extend(("--mtp-draft-tokens", str(drafts)))
    # Allow tests against locally signed developer cores by auto-approving a single-entry
    # publisher profile into an isolated temporary trust store (matching test_minimax_m3_cache.py).
    if publisher := (publisher_keys if publisher_keys is not None else os.environ.get("FLARE_TEST_PUBLISHER_KEYS")):
        pub_path = Path(publisher)
        args.extend(("--publisher-keys", str(pub_path), "--trust-store", str(tmp_path / f"{name}-trust.toml")))
        raw_profile = json.loads(pub_path.read_text(encoding="utf-8"))
        entries = raw_profile if isinstance(raw_profile, list) else [raw_profile]
        if len(entries) == 1 and "public_key" in entries[0] and "namespace" in entries[0]:
            key = entries[0]["public_key"]
            key_bytes = bytes.fromhex(key) if isinstance(key, str) else bytes(key)
            fingerprint = hashlib.sha256(key_bytes).hexdigest()
            args.extend((
                "--dangerously-approve-key",
                fingerprint,
                "--dangerously-accept-publisher",
                str(entries[0]["namespace"]),
            ))
    with log_path.open("w") as log:
        process = subprocess.Popen(
            args,
            cwd=ROOT,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        service = _FlareService(f"http://127.0.0.1:{port}", process, log_path)
        try:
            deadline = time.monotonic() + 240
            while time.monotonic() < deadline:
                assert process.poll() is None, log_path.read_text()
                try:
                    service.get("/health")
                    break
                except OSError:
                    time.sleep(0.2)
            else:
                pytest.fail(f"flare run did not become healthy in 240s:\n{log_path.read_text()}")
            yield service
        except BaseException:
            # Surface server logs on post-health failures for diagnosis.
            if log_path.exists():
                tail = log_path.read_text(errors="replace")[-2000:]
                if tail:
                    print(f"\n--- {name} server log tail ---\n{tail}")
            raise
        finally:
            if process.poll() is None:
                try:
                    os.killpg(os.getpgid(process.pid), signal.SIGTERM)
                except ProcessLookupError:
                    pass
                try:
                    process.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    try:
                        os.killpg(os.getpgid(process.pid), signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    process.wait(timeout=10)


def test_parse_core_parameters_card_and_metrics_helpers():
    model_id, params = parse_core_parameters_card({
        "data": [{
            "id": "demo",
            "flare": {"core_parameters": [{"name": "gain", "default": 0.0, "range": {"min": -2.0, "max": 2.0}}]},
        }]
    })
    assert model_id == "demo"
    assert _probe_values(params[0]) == (0.0, -2.0, 2.0, 12.0)
    assert any(isinstance(item, dict) and item.get("gain") is True for item in _invalid_core_parameter_bodies("gain"))
    metrics = (
        "# HELP flare_speculative_rounds_total Speculative verification rounds.\n"
        'flare_speculative_rounds_total{batch="1",width="6"} 12\n'
        'flare_speculative_rounds_total{batch="4",width="6"} 5\n'
    )
    assert total_speculative_rounds(metrics) == 17.0
    assert total_speculative_rounds(metrics, min_batch=2) == 5.0


@_gpu_core_params
def test_core_parameters_mixed_batch_speculation_and_prefix_isolation(tmp_path):
    core_path = os.environ["FLARE_CORE_PARAMETERS_TEST_CORE"]
    with _serve_core(tmp_path, "core-params", core_path, flags=("--max-concurrency", "8")) as service:
        model_id, params = parse_core_parameters_card(json.loads(service.get("/v1/models")))
        assert params, "FLARE_CORE_PARAMETERS_TEST_CORE must declare at least one core_parameter"
        selectable = [
            entry for entry in params
            if entry.get("range") is None or float(entry["range"]["min"]) < float(entry["range"]["max"])
        ]
        assert selectable, f"expected a non-degenerate declared core_parameter: {params}"
        param = selectable[0]
        name = param["name"]
        default, low, high, clamped_high = _probe_values(param)
        alt = high if high != default else low
        assert alt != default

        # 1. HTTP 400 validation across all four generation protocols.
        for bad in _invalid_core_parameter_bodies(name):
            for path, payload in (
                ("/v1/chat/completions", {"model": model_id, "messages": [{"role": "user", "content": "Hi"}], "max_tokens": 4, "core_parameters": bad}),
                ("/v1/completions", {"model": model_id, "prompt": "Hi", "max_tokens": 4, "core_parameters": bad}),
                ("/v1/messages", {"model": model_id, "max_tokens": 4, "messages": [{"role": "user", "content": "Hi"}], "core_parameters": bad}),
                ("/v1/responses", {"model": model_id, "input": "Hi", "max_output_tokens": 4, "core_parameters": bad}),
            ):
                code, _ = service.post_json(path, payload)
                assert code == 400, f"{path} accepted invalid core_parameters={bad!r}: HTTP {code}"

        # 2. HTTP 200 acceptance across all four generation protocols.
        for path, payload in (
            ("/v1/chat/completions", {"model": model_id, "messages": [{"role": "user", "content": "Reply OK."}], "max_tokens": 4, "core_parameters": {name: alt}}),
            ("/v1/completions", {"model": model_id, "prompt": "Checksums verify", "max_tokens": 4, "core_parameters": {name: alt}}),
            ("/v1/messages", {"model": model_id, "max_tokens": 4, "messages": [{"role": "user", "content": "Reply OK."}], "core_parameters": {name: alt}}),
            ("/v1/responses", {"model": model_id, "input": "Reply OK.", "max_output_tokens": 4, "core_parameters": {name: alt}}),
        ):
            code, resp = service.post_json(path, payload)
            assert code == 200, (path, code, resp)

        # 3. Warm solo baselines vs concurrent mixed-parameter batch logprob parity + effect oracle.
        def chat(prompt, core_params, max_tokens=24, *, logprobs=False):
            body = {
                "model": model_id,
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": max_tokens,
                "seed": 42,
                "enable_thinking": False,
            }
            if logprobs:
                body["logprobs"] = True
                body["top_logprobs"] = 5
            if core_params is not None:
                body["core_parameters"] = core_params
            code, resp = service.post_json("/v1/chat/completions", body)
            assert code == 200, (core_params, code, resp)
            return resp

        def top_logprobs_map(resp):
            entries = resp["choices"][0]["logprobs"]["content"][0]["top_logprobs"]
            assert entries, f"missing top_logprobs: {resp}"
            return entries[0]["token"], float(entries[0]["logprob"]), {e["token"]: float(e["logprob"]) for e in entries}

        prompt_text = "Write one concise sentence explaining why checksums detect corrupted files."
        # Warm both parameter values before collecting solo and concurrent parity samples so
        # both paths compare identical prefix-cache state.
        chat(prompt_text, {name: default}, max_tokens=1)
        chat(prompt_text, {name: alt}, max_tokens=1)

        solo_def_tok, solo_def_lp, solo_def_map = top_logprobs_map(
            chat(prompt_text, {name: default}, max_tokens=1, logprobs=True)
        )
        solo_alt_tok, solo_alt_lp, solo_alt_map = top_logprobs_map(
            chat(prompt_text, {name: alt}, max_tokens=1, logprobs=True)
        )

        # Non-vacuous forward effect oracle: distinct parameter values must produce observable
        # logit/logprob differences on the GPU forward pass.
        shared_toks = set(solo_def_map) & set(solo_alt_map)
        max_cross_delta = max((abs(solo_def_map[t] - solo_alt_map[t]) for t in shared_toks), default=1.0)
        assert solo_alt_tok != solo_def_tok or max_cross_delta > 1e-3, (
            f"core_parameter {name} showed no forward logprob effect between {default} and {alt}: "
            f"{solo_def_map} vs {solo_alt_map}"
        )

        mixed_specs = [
            None,
            {name: -0.0} if default == 0.0 else {name: default},
            {name: alt},
            {name: clamped_high},
        ]
        with ThreadPoolExecutor(max_workers=len(mixed_specs)) as pool:
            futs = [pool.submit(chat, prompt_text, spec, 1, logprobs=True) for spec in mixed_specs]
            mixed_lp = [top_logprobs_map(f.result()) for f in futs]

        # Allow small BF16 batch-reduction tolerance while requiring exact top-1 token agreement.
        assert mixed_lp[0][0] == solo_def_tok and abs(mixed_lp[0][1] - solo_def_lp) < 0.15
        assert mixed_lp[1][0] == solo_def_tok and abs(mixed_lp[1][1] - solo_def_lp) < 0.15
        assert mixed_lp[2][0] == solo_alt_tok and abs(mixed_lp[2][1] - solo_alt_lp) < 0.15
        if param.get("range") is not None and alt == high:
            assert mixed_lp[3][0] == solo_alt_tok and abs(mixed_lp[3][1] - solo_alt_lp) < 0.15

        # 4. Concurrent mixed-parameter generation proving multi-row co-batching + speculation.
        gen_specs = [
            None,
            {name: -0.0} if default == 0.0 else {name: default},
            {name: alt},
            {name: clamped_high},
            {name: default},
            {name: alt},
        ]
        metrics_before = service.get("/metrics")
        rounds_before = total_speculative_rounds(metrics_before)
        batched_before = total_speculative_rounds(metrics_before, min_batch=2)
        with ThreadPoolExecutor(max_workers=len(gen_specs)) as pool:
            futs = [pool.submit(chat, prompt_text, spec, 48) for spec in gen_specs]
            mixed_gen = [f.result() for f in futs]
        for resp in mixed_gen:
            msg = resp["choices"][0]["message"]
            assert msg.get("content") or msg.get("reasoning_content") or msg.get("reasoning")
        metrics_after = service.get("/metrics")
        assert total_speculative_rounds(metrics_after) > rounds_before, "expected speculative rounds to execute"
        assert total_speculative_rounds(metrics_after, min_batch=2) > batched_before, (
            "expected at least one co-batched (batch>=2) speculative round during concurrent mixed-parameter wave"
        )

        # 5. Prefix-cache isolation across distinct values + canonical -0.0 and clamping hits.
        long_prompt = (
            "Prefix isolation test block. "
            + "Deterministic cache key separation must distinguish every declared FP32 parameter value. " * 25
            + "Reply with OK."
        )
        warm_a1 = chat(long_prompt, {name: default}, max_tokens=8)
        cached_a1 = warm_a1["usage"].get("prompt_tokens_details", {}).get("cached_tokens", 0)
        warm_a2 = chat(long_prompt, {name: default}, max_tokens=8)
        cached_a2 = warm_a2["usage"].get("prompt_tokens_details", {}).get("cached_tokens", 0)
        assert cached_a1 <= 3 and cached_a2 > max(cached_a1, 64), (
            f"expected cold->warm prefix hit for {name}={default}: cold={cached_a1}, warm={cached_a2}"
        )
        if default == 0.0:
            warm_neg_zero = chat(long_prompt, {name: -0.0}, max_tokens=8)
            cached_nz = warm_neg_zero["usage"].get("prompt_tokens_details", {}).get("cached_tokens", 0)
            assert cached_nz >= cached_a2, f"expected canonical -0.0 prefix hit: {warm_neg_zero['usage']}"

        # Distinct parameter value must not reuse the default checkpoint (allowing <= 3 template-root tokens).
        cold_b1 = chat(long_prompt, {name: alt}, max_tokens=8)
        cached_b1 = cold_b1["usage"].get("prompt_tokens_details", {}).get("cached_tokens", 0)
        assert cached_b1 <= 3 and cached_b1 < cached_a2, (
            f"cross-parameter prefix leak for {name}={alt}: {cold_b1['usage']}"
        )

        warm_b2 = chat(long_prompt, {name: alt}, max_tokens=8)
        cached_b2 = warm_b2["usage"].get("prompt_tokens_details", {}).get("cached_tokens", 0)
        assert cached_b2 > max(cached_b1, 64), f"expected warm prefix hit on repeated {name}={alt}: {warm_b2['usage']}"
        if param.get("range") is not None and alt == high:
            warm_clamped = chat(long_prompt, {name: clamped_high}, max_tokens=8)
            cached_clamped = warm_clamped["usage"].get("prompt_tokens_details", {}).get("cached_tokens", 0)
            assert cached_clamped >= cached_b2, (
                f"expected clamped {clamped_high}->{high} prefix hit: {warm_clamped['usage']}"
            )


@_gpu_legacy
def test_declaration_free_core_serves_on_same_runtime(tmp_path):
    legacy_core = os.environ["FLARE_LEGACY_TEST_CORE"]
    legacy_pub = os.environ.get("FLARE_LEGACY_TEST_PUBLISHER_KEYS", "")
    with _serve_core(tmp_path, "legacy-core", legacy_core, flags=("--max-concurrency", "4"), publisher_keys=legacy_pub) as service:
        model_id, params = parse_core_parameters_card(json.loads(service.get("/v1/models")))
        assert params == [], f"expected declaration-free core, got {params}"

        for extra in ({}, {"core_parameters": None}, {"core_parameters": {}}):
            code, resp = service.post_json(
                "/v1/chat/completions",
                {
                    "model": model_id,
                    "messages": [{"role": "user", "content": "Reply with OK."}],
                    "max_tokens": 8,
                    **extra,
                },
            )
            assert code == 200, (extra, code, resp)
            msg = resp["choices"][0]["message"]
            assert msg.get("content") or msg.get("reasoning_content") or msg.get("reasoning")

        code, _ = service.post_json(
            "/v1/chat/completions",
            {
                "model": model_id,
                "messages": [{"role": "user", "content": "Reply with OK."}],
                "max_tokens": 8,
                "core_parameters": {"__undeclared_param__": 1.0},
            },
        )
        assert code == 400
