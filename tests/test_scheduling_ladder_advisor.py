# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
import subprocess
import sys
from dataclasses import asdict

import pytest

from ignition.components import capacity as cap
from scripts.scheduling_sim.ladder_advisor import (
    GIB,
    KIB,
    MIB,
    LadderSpec,
    MemoryModel,
    build_synthetic_catalog,
    classify_profile,
    filter_catalog_for_ladder,
    format_report,
    recommend_ladder,
    replay_trace,
)
from scripts.scheduling_sim.model import Value
from scripts.scheduling_sim.simulator import run as sim_run
from scripts.scheduling_sim.trace import (
    TraceRecord,
    load_requests,
    load_trace,
    trace_statistics,
)
from scripts.scheduling_sim.utility import UtilityConfig
from scripts.scheduling_sim.workloads import catalog as synthetic_catalog


def _write_jsonl(path, rows):
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")


def _make_session_trace(
    *,
    num_sessions: int,
    turns_per_session: int,
    prompt_tokens: int = 32_768,
    cached_prefix_tokens: int = 30_720,
    output_tokens: int = 96,
    stagger_ms: float = 20.0,
    think_ms: float = 150.0,
) -> list[TraceRecord]:
    records: list[TraceRecord] = []
    for session in range(num_sessions):
        for turn in range(turns_per_session):
            arrival_ms = session * stagger_ms + turn * 2000.0
            records.append(
                TraceRecord(
                    name=f"s{session}-t{turn}",
                    arrival_ms=arrival_ms,
                    prompt_tokens=prompt_tokens,
                    cached_prefix_tokens=cached_prefix_tokens,
                    computed_prompt_tokens=prompt_tokens - cached_prefix_tokens,
                    output_tokens=output_tokens,
                    max_new_tokens=4096,
                    session_id=f"sess-{session}",
                    think_ms=think_ms,
                    acceptance=(0.75, 0.65, 0.55, 0.45, 0.35, 0.25, 0.15),
                )
            )
    return records


def test_load_trace_jsonl_supports_standard_fields_and_aliases(tmp_path):
    trace_file = tmp_path / "trace.jsonl"
    _write_jsonl(
        trace_file,
        [
            {
                "arrival_s": 0.25,
                "prompt_tokens": 8192,
                "cached_prefix_tokens": 6144,
                "output_tokens": 128,
                "session_id": "s-1",
            },
            {
                "name": "custom-req",
                "arrival_s": 0.5,
                "prompt_tokens": 4096,
                "prefix_tokens": 1024,
                "output_tokens": 64,
                "max_tokens": 512,
                "concurrency_group": "grp-a",
                "think_time_s": 0.2,
            },
            {
                "arrival_ms": 750.0,
                "computed_prompt_tokens": 512,
                "reused_prompt_tokens": 1536,
                "output_tokens": 32,
            },
        ],
    )
    records = load_trace(trace_file)
    assert len(records) == 3
    assert records[0].name == "req-00000"
    assert records[0].arrival_ms == pytest.approx(250.0)
    assert records[0].computed_prompt_tokens == 2048
    assert records[0].group_id == "s-1"

    assert records[1].name == "custom-req"
    assert records[1].computed_prompt_tokens == 3072
    assert records[1].max_new_tokens == 512
    assert records[1].group_id == "grp-a"
    assert records[1].think_ms == pytest.approx(200.0)

    assert records[2].prompt_tokens == 2048
    assert records[2].cached_prefix_tokens == 1536
    assert records[2].computed_prompt_tokens == 512

    requests = load_requests(trace_file)
    assert [r.prompt_tokens for r in requests] == [2048, 3072, 512]
    assert [r.arrival_ms for r in requests] == pytest.approx([250.0, 500.0, 750.0])

    stats = trace_statistics(records)
    assert stats["request_count"] == 3
    assert stats["distinct_groups"] == 2
    assert stats["span_ms"] == pytest.approx(500.0)
    assert stats["prefix_reuse_ratio"] == pytest.approx((6144 + 1024 + 1536) / (8192 + 4096 + 2048), abs=1e-4)


def test_load_trace_supports_json_object_and_nanosecond_origin(tmp_path):
    trace_file = tmp_path / "shape_trace.json"
    payload = {
        "schema": "flare-shape-trace/v1",
        "trace_start_ns": 1_000_000_000_000,
        "requests": [
            {
                "arrival_ns": 1_000_050_000_000,
                "prompt_tokens": 2048,
                "reused_prompt_tokens": 512,
                "output_tokens": 40,
            },
            {
                "arrival_ns": 1_000_250_000_000,
                "prompt_tokens": 1024,
                "reused_prompt_tokens": 0,
                "output_tokens": 20,
            },
        ],
    }
    trace_file.write_text(json.dumps(payload), encoding="utf-8")
    records = load_trace(trace_file)
    assert [r.arrival_ms for r in records] == pytest.approx([50.0, 250.0])
    assert [r.computed_prompt_tokens for r in records] == [1536, 1024]


@pytest.mark.parametrize(
    "rows,match",
    [
        ([], "empty"),
        ([{"arrival_s": -1.0, "prompt_tokens": 100, "output_tokens": 10}], "nonnegative"),
        ([{"arrival_s": 0.0, "arrival_ms": 0.0, "prompt_tokens": 100, "output_tokens": 10}], "at most one"),
        ([{"prompt_tokens": 100, "cached_prefix_tokens": 200, "output_tokens": 10}], "exceed"),
        (
            [{"prompt_tokens": 100, "cached_prefix_tokens": 10, "prefix_tokens": 20, "output_tokens": 10}],
            "conflicting",
        ),
        ([{"prompt_tokens": 100, "output_tokens": 0}], "integer >= 1"),
        (
            [
                {"name": "dup", "prompt_tokens": 100, "output_tokens": 10},
                {"name": "dup", "prompt_tokens": 100, "output_tokens": 10},
            ],
            "duplicate",
        ),
    ],
)
def test_load_trace_rejects_invalid_inputs(tmp_path, rows, match):
    trace_file = tmp_path / "bad.jsonl"
    if rows:
        _write_jsonl(trace_file, rows)
    else:
        trace_file.write_text("\n", encoding="utf-8")
    with pytest.raises(ValueError, match=match):
        load_trace(trace_file)


def test_ladder_spec_matches_ignition_capacity_invariants():
    spec = LadderSpec(
        max_concurrency=8,
        prefill_chunk=4096,
        draft_tokens=7,
        token_capacity=64,
        packed_verification=True,
    )
    assert spec.decode_batches == cap.batch_capacities(8) == (1, 2, 4, 6, 8)
    assert spec.prefill_ladder == cap.prefill_capacities(4096) == (256, 512, 1024, 2048, 3072, 4096)
    assert spec.speculative_widths == cap.sparse_speculative_widths(7) == (1, 2, 4, 8)
    assert spec.effective_graph_budget == cap.default_packed_graph_budget(8, 8, 64)
    flags = spec.export_flags()
    assert "--max-concurrency" in flags and "8" in flags
    assert "--prefill-chunk-size" in flags and "4096" in flags
    assert "--speculative-token-capacity" in flags and "64" in flags
    assert "--speculative-graph-budget" in flags and str(spec.effective_graph_budget) in flags

    with pytest.raises(ValueError, match="64-aligned"):
        LadderSpec(prefill_chunk=100)
    with pytest.raises(ValueError, match="draft_tokens > 0"):
        LadderSpec(draft_tokens=0, graph_budget=8)


def test_open_loop_replay_matches_simulator_run_bit_exact():
    records = [
        TraceRecord(
            name=f"r{i}",
            arrival_ms=float(i * 45),
            prompt_tokens=4096,
            cached_prefix_tokens=2048,
            computed_prompt_tokens=2048,
            output_tokens=64 + i * 8,
            max_new_tokens=512,
            acceptance=(0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2),
        )
        for i in range(12)
    ]
    graphs = synthetic_catalog()
    val = Value(16.0)
    requests = [r.to_request() for r in records]

    ref = sim_run(requests, graphs, val, seed=7, horizon_ms=1e9, max_steps=100_000)
    rep = replay_trace(records, graphs, val, max_active=64, replay_mode="open", seed=7)

    assert rep.unfinished == ref.summary["unfinished"] == 0
    assert rep.launches == ref.summary["launches"]
    assert rep.busy_ms == pytest.approx(round(ref.summary["busy_ms"], 2))
    assert rep.elapsed_ms == pytest.approx(round(ref.summary["elapsed_ms"], 2))
    assert rep.max_queue_depth == 0
    assert rep.clipped_requests == 0


def test_replay_supports_utility_scheduler():
    records = _make_session_trace(num_sessions=3, turns_per_session=2, output_tokens=32)
    graphs = build_synthetic_catalog(LadderSpec(max_concurrency=8), timing_model="blackwell")
    cfg = UtilityConfig(
        token_fairness=16.0,
        delivery_fairness=4.0,
        adaptation_ms=100.0,
        age_price=0.1,
        rate_history="service",
    )
    rep = replay_trace(records, graphs, Value(16.0), max_active=8, replay_mode="closed", seed=1, utility_config=cfg)
    assert rep.completed == 6
    assert rep.unfinished == 0
    assert rep.launches > 0


def test_recommend_ladder_trims_single_user_and_workstation_without_penalty():
    single_user = _make_session_trace(num_sessions=3, turns_per_session=6)
    stock = LadderSpec(max_concurrency=32, prefill_chunk=4096, draft_tokens=7, token_capacity=128)
    report = recommend_ladder(single_user, stock=stock, timing_model="blackwell", decode_value=4.0, seed=42)

    assert report["replay_mode"] == "closed"
    assert report["profile"] == "single-user"
    assert report["guardrail_passed"] is True
    assert report["recommended"]["ladder"]["max_concurrency"] == 4
    assert report["recommended"]["ladder"]["decode_batches"] == [1, 2, 4]
    assert report["recommended"]["ladder"]["prefill_chunk"] == 4096
    assert report["recommended"]["ladder"]["token_capacity"] == 32
    assert report["deltas"]["graphs_eliminated_pct"] > 45.0
    assert report["deltas"]["ttft_p95_delta_pct"] == pytest.approx(0.0)
    assert report["deltas"]["ttft_p99_delta_pct"] == pytest.approx(0.0)
    assert report["deltas"]["tpot_p95_delta_pct"] == pytest.approx(0.0)
    assert report["deltas"]["max_queue_depth_delta"] == 0

    workstation = _make_session_trace(num_sessions=5, turns_per_session=5)
    ws_report = recommend_ladder(workstation, stock=stock, timing_model="blackwell", decode_value=4.0, seed=42)
    assert ws_report["profile"] == "workstation"
    assert ws_report["recommended"]["ladder"]["max_concurrency"] == 8
    assert ws_report["recommended"]["ladder"]["decode_batches"] == [1, 2, 4, 6, 8]
    assert ws_report["deltas"]["ttft_p99_delta_pct"] == pytest.approx(0.0)
    assert ws_report["deltas"]["max_queue_depth_delta"] == 0

    # Deterministic repeat produces identical JSON payload.
    repeat = recommend_ladder(single_user, stock=stock, timing_model="blackwell", decode_value=4.0, seed=42)
    assert repeat == report


def test_recommend_ladder_packed_verification_reduces_graphs_and_preserves_latency():
    records = _make_session_trace(num_sessions=3, turns_per_session=5)
    stock = LadderSpec(
        max_concurrency=32,
        prefill_chunk=4096,
        draft_tokens=7,
        token_capacity=128,
        packed_verification=True,
        graph_budget=64,
    )
    report = recommend_ladder(records, stock=stock, timing_model="blackwell", decode_value=4.0, seed=42)
    assert report["recommended"]["ladder"]["max_concurrency"] == 4
    assert report["recommended"]["ladder"]["graph_budget"] == cap.default_packed_graph_budget(4, 8, 32)
    assert report["deltas"]["graphs_eliminated_pct"] > 60.0
    assert report["deltas"]["ttft_p95_delta_pct"] == pytest.approx(0.0, abs=0.5)
    assert report["deltas"]["max_queue_depth_delta"] == 0


def test_guardrail_promotes_concurrency_when_rare_tail_burst_clips_p99():
    # Build 220 staggered solo requests plus one brief 7-way simultaneous burst.
    # Step concurrency p99 stays <= 4 (< 1% of steps are in the burst), so the initial
    # C=4 candidate clips the 7-way burst (max_queue_depth = 3 > 0) and the guardrail
    # must promote automatically to C=8.
    records: list[TraceRecord] = []
    t = 0.0
    for i in range(220):
        records.append(
            TraceRecord(
                name=f"solo-{i:03d}",
                arrival_ms=t,
                prompt_tokens=2048,
                cached_prefix_tokens=1024,
                computed_prompt_tokens=1024,
                output_tokens=48,
                max_new_tokens=512,
                acceptance=(0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1),
            )
        )
        t += 3000.0
    burst_t = t + 2000.0
    for j in range(7):
        records.append(
            TraceRecord(
                name=f"burst-{j}",
                arrival_ms=burst_t,
                prompt_tokens=1024,
                cached_prefix_tokens=0,
                computed_prompt_tokens=1024,
                output_tokens=8,
                max_new_tokens=512,
                acceptance=(0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1),
            )
        )

    stock = LadderSpec(max_concurrency=32, prefill_chunk=4096, draft_tokens=7, token_capacity=128)
    report = recommend_ladder(records, stock=stock, replay_mode="open", timing_model="blackwell", decode_value=4.0)
    assert report["stock"]["simulation"]["sim_concurrency"]["p99"] <= 4
    assert report["stock"]["simulation"]["sim_concurrency"]["max"] == 7
    assert report["guardrail_promotions"] >= 1
    assert report["guardrail_passed"] is True
    assert report["recommended"]["ladder"]["max_concurrency"] == 8
    assert report["recommended"]["simulation"]["max_queue_depth"] == 0
    assert report["evaluations"][0]["max_concurrency"] == 4
    assert report["evaluations"][0]["passed_guardrail"] is False


def test_recommend_ladder_widens_underprovisioned_stock_and_respects_no_widen():
    bursty = _make_session_trace(num_sessions=7, turns_per_session=3)
    tight_stock = LadderSpec(max_concurrency=4, prefill_chunk=2048, draft_tokens=7, token_capacity=32)

    widened = recommend_ladder(bursty, stock=tight_stock, allow_widen=True)
    assert widened["recommended"]["ladder"]["max_concurrency"] == 8
    assert widened["recommended"]["simulation"]["max_queue_depth"] == 0
    assert widened["recommended"]["ladder"]["prefill_chunk"] == 2048

    capped = recommend_ladder(bursty, stock=tight_stock, allow_widen=False)
    assert capped["recommended"]["ladder"]["max_concurrency"] == 4


def test_recommend_ladder_preserves_prefill_chunk_floor_and_trims_oversized_chunk():
    short_prompts = _make_session_trace(
        num_sessions=2,
        turns_per_session=4,
        prompt_tokens=4096,
        cached_prefix_tokens=2048,
        output_tokens=48,
    )
    stock_16k = LadderSpec(max_concurrency=16, prefill_chunk=16384, draft_tokens=7, token_capacity=128)
    report = recommend_ladder(short_prompts, stock=stock_16k, min_prefill_chunk=4096)
    assert report["recommended"]["ladder"]["prefill_chunk"] == 4096
    assert report["recommended"]["ladder"]["prefill_ladder"] == [256, 512, 1024, 2048, 3072, 4096]


def test_measured_catalog_filtering_and_timing_source():
    records = _make_session_trace(num_sessions=2, turns_per_session=3, output_tokens=32)
    stock = LadderSpec(max_concurrency=16, prefill_chunk=4096, draft_tokens=7, token_capacity=128)
    measured = build_synthetic_catalog(stock, timing_model="gb10")
    trimmed_spec = LadderSpec(max_concurrency=4, prefill_chunk=4096, draft_tokens=7, token_capacity=32)
    filtered = filter_catalog_for_ladder(measured, trimmed_spec)
    assert all(g.decode_capacity <= 4 for g in filtered)
    assert all(g.width == 1 or g.decode_capacity * g.width <= 32 for g in filtered)

    report = recommend_ladder(records, stock=stock, measured_catalog=measured)
    assert report["timing_source"] == "measured"
    assert report["recommended"]["ladder"]["max_concurrency"] == 4


def test_memory_model_reclaims_kv_pages_and_flips_tight_fit():
    stock = LadderSpec(max_concurrency=32, prefill_chunk=4096, draft_tokens=5, token_capacity=128)
    rec = LadderSpec(max_concurrency=4, prefill_chunk=4096, draft_tokens=5, token_capacity=24)

    # Tight 96 GiB per-rank budget modeled after a hybrid recurrent recipe (like glm53 TP2):
    # stock live_rows = 1 + 32 * 2 = 65 rows; rec live_rows = 1 + 4 * 2 = 9 rows (56 rows freed).
    mem = MemoryModel(
        state_row_bytes=40 * MIB,
        page_bytes=262 * KIB,
        page_tokens=128,
        verification_rows=1,
        free_vram_bytes=94 * GIB,
        fixed_base_bytes=int(91.1 * GIB),
    )
    est = mem.estimate_reclamation(stock, rec, graphs_eliminated=31)
    assert est["stock_live_rows"] == 65
    assert est["recommended_live_rows"] == 9
    assert est["reclaimed_live_bytes"] == 56 * 40 * MIB
    assert est["stock_fits"] is False
    assert est["recommended_fits"] is True
    assert est["reclaimed_kv_pages"] > 8000
    assert est["reclaimed_kv_pages_pct"] > 200.0
    assert est["recommended_guaranteed_tokens_per_req"] > est["stock_guaranteed_tokens_per_req"]

    # Zero stock pages reports percentage as None instead of misleading 0.0%.
    zero_mem = MemoryModel(
        state_row_bytes=40 * MIB,
        page_bytes=262 * KIB,
        page_tokens=128,
        verification_rows=1,
        free_vram_bytes=94 * GIB,
        fixed_base_bytes=92 * GIB,
    )
    zero_est = zero_mem.estimate_reclamation(stock, rec, graphs_eliminated=31)
    assert zero_est["stock_kv_pages"] == 0
    assert zero_est["recommended_kv_pages"] > 0
    assert zero_est["reclaimed_kv_pages_pct"] is None


def test_classify_profile_boundaries():
    assert classify_profile(1) == "single-user"
    assert classify_profile(4) == "single-user"
    assert classify_profile(8) == "workstation"
    assert classify_profile(16) == "multi-agent"
    assert classify_profile(64) == "multi-agent"


def test_cli_scheduling_sim_requests_and_ladder_advisor_end_to_end(tmp_path):
    trace_file = tmp_path / "trace.jsonl"
    _write_jsonl(
        trace_file,
        [
            {
                "arrival_s": 0.0,
                "prompt_tokens": 4096,
                "cached_prefix_tokens": 2048,
                "output_tokens": 48,
                "session_id": "u1",
            },
            {
                "arrival_s": 0.02,
                "prompt_tokens": 6144,
                "cached_prefix_tokens": 4096,
                "output_tokens": 64,
                "session_id": "u2",
            },
            {
                "arrival_s": 1.0,
                "prompt_tokens": 8192,
                "cached_prefix_tokens": 6144,
                "output_tokens": 48,
                "session_id": "u1",
                "think_time_s": 0.2,
            },
            {
                "arrival_s": 1.1,
                "prompt_tokens": 8192,
                "cached_prefix_tokens": 6144,
                "output_tokens": 48,
                "session_id": "u2",
                "think_time_s": 0.2,
            },
        ],
    )

    sim_out = tmp_path / "sim_out"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "scripts.scheduling_sim",
            "--requests",
            str(trace_file),
            "--decode-values",
            "4,16",
            "--output",
            str(sim_out),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert (sim_out / "summary.csv").exists()
    assert (sim_out / "requests.csv").exists()
    assert (sim_out / "trace.jsonl").exists()

    conflict = subprocess.run(
        [
            sys.executable,
            "-m",
            "scripts.scheduling_sim",
            "--requests",
            str(trace_file),
            "--workload",
            "tail_64",
            "--decode-values",
            "4",
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert conflict.returncode != 0
    assert "cannot combine --requests with --workload" in conflict.stderr

    catalog_file = tmp_path / "catalog.json"
    catalog_file.write_text(
        json.dumps([asdict(g) for g in build_synthetic_catalog(LadderSpec(max_concurrency=32), timing_model="blackwell")]),
        encoding="utf-8",
    )
    json_out = tmp_path / "advisor.json"
    proc_json = subprocess.run(
        [
            sys.executable,
            "-m",
            "scripts.scheduling_sim.ladder_advisor",
            "--requests",
            str(trace_file),
            "--catalog",
            str(catalog_file),
            "--state-row-mib",
            "116",
            "--kv-page-kib",
            "1360",
            "--verification-rows",
            "0",
            "--json",
            "--output",
            str(json_out),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    payload = json.loads(proc_json.stdout)
    assert payload["schema"] == "flare-ladder-advisor/v1"
    assert payload["timing_source"] == "measured"
    assert payload["profile"] == "single-user"
    assert payload["recommended"]["ladder"]["max_concurrency"] == 4
    assert json.loads(json_out.read_text(encoding="utf-8")) == payload

    proc_human = subprocess.run(
        [
            sys.executable,
            "-m",
            "scripts.scheduling_sim.ladder_advisor",
            "--requests",
            str(trace_file),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert "Workload Ladder Recommendation" in proc_human.stdout
    assert "Export flags:" in proc_human.stdout
    assert "Workload Ladder Recommendation" in format_report(payload)
