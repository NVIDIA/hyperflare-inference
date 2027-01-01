# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Scheduler simulator verification for step-paced full-duplex requests."""

from random import Random

import pytest

from scripts.scheduling_sim.model import Graph, Request, Value, View
from scripts.scheduling_sim.scheduler import candidates
from scripts.scheduling_sim.simulator import run
from scripts.scheduling_sim.utility import UtilityConfig, UtilityScheduler
from scripts.scheduling_sim.workloads import catalog


def _default_utility() -> UtilityScheduler:
    return UtilityScheduler(
        Value(64.0),
        UtilityConfig(
            token_fairness=16.0,
            delivery_fairness=4.0,
            adaptation_ms=100.0,
            age_price=0.1,
        ),
    )


def test_step_paced_validation_rejects_interval_without_flag():
    with pytest.raises(ValueError, match="step_interval_ms requires step_paced=True"):
        Request("invalid", prompt_tokens=64, output_tokens=8, step_interval_ms=80.0)


def test_step_paced_decode_excludes_speculative_and_mixed_graphs():
    graphs = (
        Graph("prefill-512", 10.0, prefill_capacity=512),
        Graph("decode-b1-w1", 8.0, decode_capacity=1, width=1),
        Graph("decode-b4-w1", 10.0, decode_capacity=4, width=1),
        Graph("decode-b1-w8", 12.0, decode_capacity=1, width=8),
        Graph("mixed-512-b4-w1", 15.0, prefill_capacity=512, decode_capacity=4, width=1),
    )
    duplex_ready = View(
        "duplex",
        remaining_prefill=0,
        output_budget=256,
        acceptance=(1.0,) * 7,
        step_paced=True,
        step_input_ready=True,
    )
    solo_actions = candidates([duplex_ready], graphs, Value(64.0))
    assert {a.graph.name for a in solo_actions} == {"decode-b1-w1", "decode-b4-w1"}
    assert all(a.lanes[0].width == 1 for a in solo_actions)

    # Co-resident prompt and chat decode stream may still form a Mixed or speculative action,
    # while the step-paced stream only joins pure width-1 decode batches.
    prompt = View("prompt", remaining_prefill=512, output_budget=256, acceptance=(1.0,) * 7)
    chat = View("chat", remaining_prefill=0, output_budget=256, acceptance=(1.0,) * 7)
    joint_actions = candidates([duplex_ready, prompt, chat], graphs, Value(64.0))
    for action in joint_actions:
        lane_names = {lane.name for lane in action.lanes}
        if "duplex" in lane_names:
            assert action.graph.width == 1
            assert action.graph.prefill_capacity == 0


def test_unready_step_paced_stream_suspends_age_pricing_and_preserves_fairness_state():
    graphs = catalog()
    duplex_ready = View(
        "duplex",
        remaining_prefill=0,
        output_budget=256,
        acceptance=(0.0,) * 7,
        last_service_ms=0.0,
        step_paced=True,
        step_input_ready=True,
    )
    chat = View(
        "chat",
        remaining_prefill=0,
        output_budget=256,
        acceptance=(0.8,) * 7,
        last_service_ms=0.0,
    )
    sched = _default_utility()
    first = sched.choose([duplex_ready, chat], graphs, now_ms=0.0)
    sched.observe(
        first.graph.duration_ms,
        [
            {"request": lane.name, "prefill": lane.prefill, "emitted": 1}
            for lane in first.lanes
        ],
    )
    saved_token_fraction = sched.prices["duplex"].tokens.log_fraction

    # While waiting on client PCM input, duplex is excluded from age debt and speculative
    # chat freely selects width-8 verification without decaying duplex's ServicePrice.
    duplex_waiting = View(
        "duplex",
        remaining_prefill=0,
        output_budget=255,
        acceptance=(0.0,) * 7,
        last_service_ms=first.graph.duration_ms,
        step_paced=True,
        step_input_ready=False,
    )
    chat_next = View(
        "chat",
        remaining_prefill=0,
        output_budget=255,
        acceptance=(0.8,) * 7,
        last_service_ms=first.graph.duration_ms,
    )
    second = sched.choose([duplex_waiting, chat_next], graphs, now_ms=40.0)
    assert "duplex" not in sched.ages
    assert all(lane.name != "duplex" for lane in second.lanes)
    assert second.graph.width > 1
    sched.observe(
        second.graph.duration_ms,
        [{"request": "chat", "prefill": 0, "emitted": 4}],
    )
    assert sched.prices["duplex"].tokens.log_fraction == pytest.approx(saved_token_fraction)

    # Catalog lacking a width-1 pure decode graph still rejects a step-paced request.
    spec_only = (Graph("decode-b1-w8", 12.0, decode_capacity=1, width=8),)
    with pytest.raises(ValueError, match="cannot advance a live request"):
        sched.choose([duplex_waiting], spec_only, now_ms=50.0)


def test_step_paced_clock_advances_across_idle_microphone_intervals():
    req = Request(
        "duplex",
        prompt_tokens=64,
        output_tokens=6,
        arrival_ms=0.0,
        acceptance=(1.0,) * 7,
        step_paced=True,
        step_interval_ms=80.0,
    )
    result = run([req], catalog(), Value(64.0), horizon_ms=1_000.0, scheduler=_default_utility())
    row = result.requests[0]
    assert not row["unfinished"]
    assert row["prefill_tokens"] == 64
    assert row["output_tokens"] == 6
    # Prefill emits token 1 immediately, followed by 5 step-paced decode steps at 80, 160, 240, 320, 400 ms.
    decode_events = [e for e in result.trace if e["decode_capacity"] > 0]
    assert len(decode_events) == 5
    for idx, event in enumerate(decode_events, start=1):
        assert event["verification_width"] == 1
        assert event["prefill_capacity"] == 0
        assert event["start_ms"] >= idx * 80.0 - 1e-9
    assert result.summary["busy_ms"] < 0.35 * result.summary["elapsed_ms"]


def test_64_seed_multitenant_duplex_and_chat_co_residency():
    graphs = (
        *catalog(),
        Graph("mixed-512-b4-w1", 16.0, prefill_capacity=512, decode_capacity=4, width=1),
    )
    value_seed_max_ms: list[float] = []
    utility_seed_max_ms: list[float] = []

    for seed in range(64):
        rng = Random(10_000 + seed)
        duplex_count = 1 + (seed % 2)
        requests: list[Request] = []
        for d in range(duplex_count):
            requests.append(
                Request(
                    f"duplex-{d}",
                    prompt_tokens=64 * rng.randint(1, 4),
                    output_tokens=rng.randint(8, 14),
                    arrival_ms=float(rng.uniform(0.0, 60.0)),
                    acceptance=(1.0,) * 7,
                    step_paced=True,
                    step_interval_ms=80.0,
                    weight=1.0,
                )
            )
        chat_count = rng.randint(3, 6)
        for c in range(chat_count):
            acc = rng.uniform(0.25, 0.85)
            requests.append(
                Request(
                    f"chat-{c}",
                    prompt_tokens=64 * rng.randint(2, 24),
                    output_tokens=rng.randint(16, 48),
                    arrival_ms=float(rng.uniform(0.0, 320.0)),
                    acceptance=tuple(acc ** (i + 1) for i in range(7)),
                    weight=1.0,
                )
            )

        res_val = run(requests, graphs, Value(64.0), seed=seed, horizon_ms=5_000.0)
        res_util = run(
            requests,
            graphs,
            Value(64.0),
            seed=seed,
            horizon_ms=5_000.0,
            scheduler=_default_utility(),
        )
        assert res_val.summary["unfinished"] == 0
        assert res_util.summary["unfinished"] == 0

        spec_map = {r.name: r for r in requests}
        for out_list, res in ((value_seed_max_ms, res_val), (utility_seed_max_ms, res_util)):
            decode_idx = {r.name: 0 for r in requests if r.step_paced}
            seed_max = 0.0
            for event in res.trace:
                for lane in event["lanes"]:
                    spec = spec_map[lane["request"]]
                    if spec.step_paced and lane["prefill"] == 0:
                        assert event["verification_width"] == 1
                        assert event["prefill_capacity"] == 0
                        k = decode_idx[spec.name]
                        decode_idx[spec.name] = k + 1
                        ready_ms = spec.arrival_ms + (k + 1) * spec.step_interval_ms
                        assert event["start_ms"] + 1e-9 >= ready_ms
                        seed_max = max(seed_max, event["end_ms"] - ready_ms)
            out_list.append(seed_max)

    value_seed_max_ms.sort()
    utility_seed_max_ms.sort()
    # Greedy work-rate scoring starves width-1 step-paced decode behind width-8 speculative chat,
    # whereas UtilityScheduler keeps median worst-step latency below one 80 ms frame interval and
    # cuts worst-case tail latency across all 64 seeds by more than 4x.
    assert utility_seed_max_ms[32] < 80.0
    assert utility_seed_max_ms[-1] < 175.0
    assert utility_seed_max_ms[32] < 0.25 * value_seed_max_ms[32]
    assert utility_seed_max_ms[-1] < 0.25 * value_seed_max_ms[-1]
