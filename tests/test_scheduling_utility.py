# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace
from itertools import combinations
from math import exp, log
from random import Random

import pytest

from scripts.scheduling_sim.analysis import fair_allocation
from scripts.scheduling_sim.model import Action, Graph, Lane, Request, Value, View, expected_output
from scripts.scheduling_sim.simulator import run
from scripts.scheduling_sim.utility import ServicePrice, UtilityConfig, UtilityScheduler
from scripts.scheduling_sim.workloads import (catalog, deepseek_flash_tp4_return_catalog, return_beside_streams,
                                              workloads)


def scheduler(*, beta=64, token=4, delivery=4, age=0, adaptation=100, first_output=0):
    return UtilityScheduler(Value(beta), UtilityConfig(token, delivery, adaptation, age,
                                                       first_output_age_price=first_output))


def test_rate_update_uses_elapsed_time_and_actual_service():
    price = ServicePrice.initial(3, 10, 2)
    price.observe(20, 60, 100)
    assert exp(price.log_fraction) == pytest.approx(exp(-0.2) * 0.5 + (1 - exp(-0.2)) * 0.3)
    before = price.log_price
    price.observe(200, 0, 100)
    assert price.log_price == pytest.approx(before + 2)


def test_equal_rate_intervals_compose_without_launch_count_bias():
    whole = ServicePrice.initial(1, 10, 3)
    pieces = replace(whole)
    whole.observe(60, 120, 100)
    for duration in (3, 7, 19, 31):
        pieces.observe(duration, duration * 2, 100)
    assert whole.log_fraction == pytest.approx(pieces.log_fraction)


def test_cumulative_history_is_the_actual_time_weighted_service_mean():
    price = ServicePrice.initial(3, 10, 2)
    price.observe(20, 60, 100, history="cumulative")
    price.observe(180, 0, 100, history="cumulative")
    assert exp(price.log_fraction) == pytest.approx((100 / 2 + 60 / 10) / (100 + 200))
    assert price.elapsed_ms == 200


def test_cumulative_history_does_not_exponentiate_an_unavoidable_round_of_long_prefills():
    cumulative = ServicePrice.initial(4, 4096 / 66, 16)
    exponential = replace(cumulative)
    cumulative.observe(15 * 66, 0, 100, history="cumulative")
    exponential.observe(15 * 66, 0, 100)
    initial = log(4 * 16)
    assert cumulative.log_price - initial == pytest.approx(log(10.9))
    assert exponential.log_price - initial == pytest.approx(9.9)


def test_service_history_integrates_entropy_dual_descent():
    price = ServicePrice.initial(3, 10, 2)
    price.observe(20, 60, 100, history="service")
    expected_inverse = exp(-0.06) * 2 + (1 - exp(-0.06)) / 0.3
    assert exp(-price.log_fraction) == pytest.approx(expected_inverse)
    before = exp(price.log_price)
    price.observe(200, 0, 100, history="service")
    assert exp(price.log_price) == pytest.approx(before + 6)


def test_service_history_composes_equal_rate_intervals():
    whole = ServicePrice.initial(1, 10, 3)
    pieces = replace(whole)
    whole.observe(60, 120, 100, history="service")
    for duration in (3, 7, 19, 31):
        pieces.observe(duration, duration * 2, 100, history="service")
    assert whole.log_fraction == pytest.approx(pieces.log_fraction)


def test_service_history_prices_a_round_of_long_prefills_linearly():
    price = ServicePrice.initial(4, 4096 / 66, 16)
    price.observe(15 * 66, 0, 100, history="service")
    assert exp(price.log_price) == pytest.approx(4 * (16 + 9.9))


def test_long_unserviced_interval_has_finite_scores_and_recovers_after_service():
    policy = scheduler()
    views = [View("a", 0, 4096, (1.0,) * 7), View("b", 0, 4096, (1.0,) * 7)]
    graphs = (Graph("decode", 30, decode_capacity=1, width=8),)
    policy.prepare(views, graphs)
    policy.observe(100_000, [{"request": "a", "prefill": 0, "emitted": 8}])
    action = policy.choose(views, graphs, 100_000)
    assert action.lanes[0].name == "b"
    assert 0 < policy.score(action) < 1
    policy.observe(30, [{"request": "b", "prefill": 0, "emitted": 8}])
    assert policy.choose(views, graphs, 100_030).lanes[0].name == "a"


@pytest.mark.parametrize("count", [1, 2, 16])
@pytest.mark.parametrize("age_price", [0, 0.01, 1000])
def test_prefill_only_keeps_efficient_full_chunks_without_a_chunk_clock(count, age_price):
    policy = scheduler(age=age_price)
    views = [View(f"p{i}", 32768, 4096, (1.0,) * 7) for i in range(count)]
    for step in range(8):
        action = policy.choose(views, catalog(), step * 66)
        assert action.graph.prefill_capacity == 4096
        lane = action.lanes[0]
        policy.observe(66, [{"request": lane.name, "prefill": 4096, "emitted": 0}])


@pytest.mark.parametrize("remaining", [1, 32, 64])
def test_small_tail_earns_only_useful_work(remaining):
    policy = scheduler(age=1)
    action = policy.choose([View("p", remaining, 4096, (1.0,) * 7)], catalog())
    assert action.graph.prefill_capacity == 64
    assert action.expected_work(Value(64)) == remaining + 64


def test_smaller_full_prefill_can_win_when_its_extra_efficiency_is_too_small_for_decode_wait():
    graphs = (Graph("small", 8, prefill_capacity=512),
              Graph("large", 62, prefill_capacity=4096),
              Graph("decode", 15, decode_capacity=4))
    prefill = View("p", 32768, 4096, ())
    decode = [View(f"d{i}", 0, 4096, ()) for i in range(4)]
    policy = scheduler(beta=1, token=0, delivery=0, age=0.04)
    assert policy.choose([prefill], graphs).graph.name == "large"
    assert policy.choose([prefill, *decode], graphs).graph.name == "small"


def test_age_is_rewarded_once_for_a_burst_not_once_per_token():
    policy = scheduler(token=0, delivery=0, age=0.1)
    views = [View("d", 0, 4096, (1.0,) * 7)]
    graphs = (Graph("one", 30, decode_capacity=1), Graph("eight", 30, decode_capacity=1, width=8))
    policy.prepare(views, graphs, 500)
    actions = [Action(g, (Lane("d", 0, g.width, g.width, 1),)) for g in graphs]
    difference = (policy.score(actions[1]) - policy.score(actions[0])) / exp(-policy.log_scale)
    assert difference == pytest.approx(7 * 64 / 30)


def test_intrinsic_decode_value_changes_phase_choice():
    views = [View("p", 32768, 4096, (1.0,) * 7), View("d", 0, 4096, (1.0,) * 7)]
    assert scheduler(beta=1).choose(views, catalog()).graph.prefill_capacity == 4096
    assert scheduler(beta=1000).choose(views, catalog()).graph.decode_capacity


def test_delivery_history_counts_a_burst_once_and_token_history_counts_accepted_tokens():
    policy = scheduler()
    views = [View("a", 0, 4096, (1.0,) * 7), View("b", 0, 4096, (1.0,) * 7)]
    policy.prepare(views, catalog())
    policy.observe(30, [{"request": "a", "prefill": 0, "emitted": 1},
                        {"request": "b", "prefill": 0, "emitted": 8}])
    a, b = policy.prices.values()
    assert a.deliveries.log_fraction == b.deliveries.log_fraction
    assert a.tokens.log_fraction < b.tokens.log_fraction


def test_prefill_to_decode_preserves_service_history_and_starts_a_delivery_history():
    policy = scheduler()
    policy.prepare([View("p", 64, 100, (1.0,) * 7)], catalog())
    policy.observe(3, [{"request": "p", "prefill": 64, "emitted": 1}])
    price = policy.prices["p"].tokens.value(1, 0)
    policy.prepare([View("p", 0, 99, (1.0,) * 7, last_service_ms=3)], catalog(), 3)
    assert policy.prices["p"].tokens.value(1, 0) == pytest.approx(price)
    assert policy.prices["p"].deliveries is not None
    assert policy.ages["p"][0] == 0


@pytest.mark.parametrize("history", ["exponential", "cumulative", "service"])
def test_normalizer_changes_preserve_the_marginal_service_price(history):
    price = ServicePrice.initial(4, 100, 16)
    price.observe(17, 200, 100, history=history)
    before = price.value(1, 0)
    for rate in (0.01, 1000, 100):
        price.rebase(rate)
        assert price.value(1, 0) == pytest.approx(before)


@pytest.mark.parametrize("count", [1, 2, 5, 16])
def test_delivery_reference_and_initial_price_use_feasible_batch_service(count):
    graphs = catalog()
    streams = [View(f"d{i}", 0, 4096, (1.0,) * 7) for i in range(count)]
    per_delivery_ms, neg_served = min(
        (g.duration_ms / min(count, g.decode_capacity), -min(count, g.decode_capacity))
        for g in graphs if g.decode_capacity)
    served = -neg_served
    expected_wait = (count - served) * per_delivery_ms
    expected_share = served / count
    for extra_prefills in (0, 7):
        policy = scheduler(age=0.1)
        policy.prepare(streams + [View(f"p{i}", 32768, 4096, ())
                                  for i in range(extra_prefills)], graphs)
        assert len(policy.ages) == count
        for stream in streams:
            assert policy.ages[stream.name][1] == pytest.approx(expected_wait)
            assert policy.prices[stream.name].deliveries.value(1, 0) == pytest.approx(4 / expected_share)


def test_unexcluded_decoders_pick_peak_throughput_speculation_depth():
    graphs = (
        Graph("d1_w3", 31, decode_capacity=1, width=3),
        Graph("d1_w6", 38, decode_capacity=1, width=6),
        Graph("d4_w3", 34, decode_capacity=4, width=3),
        Graph("d4_w6", 41, decode_capacity=4, width=6),
    )
    # Conditional per-step acceptance giving cumulative survival [0.70, 0.45, 0.25, 0.20, 0.15]:
    # E(3)=2.15 (69.4 tok/s at 31ms), E(6)=2.75 (72.4 tok/s at 38ms).
    acceptance = (0.70, 0.45 / 0.70, 0.25 / 0.45, 0.20 / 0.25, 0.15 / 0.20)
    policy = UtilityScheduler(Value(64), UtilityConfig(16, 4, 100, 0.1, "service"))
    solo = [View("d0", 0, 512, acceptance)]
    assert policy.choose(solo, graphs, 0).graph.name == "d1_w6"
    batch = [View(f"d{i}", 0, 512, acceptance) for i in range(4)]
    assert policy.choose(batch, graphs, 0).graph.name == "d4_w6"


@pytest.mark.parametrize("count", [5, 16])
@pytest.mark.parametrize("accepted", [0, 3, 7])
def test_short_prompt_startup_and_subsequent_decode_gaps(count, accepted):
    requests = [Request(f"r{i:02}", 64, 10000, max_new_tokens=10000,
                        acceptance=tuple(float(j < accepted) for j in range(7)))
                for i in range(count)]
    policy = UtilityScheduler(Value(64), UtilityConfig(16, 4, 100, 0.1, "service"))
    result = run(requests, catalog(), Value(64), scheduler=policy, horizon_ms=5000)
    assert all(row["ttft_ms"] is not None and row["ttft_ms"] < 100 for row in result.requests)
    assert result.summary["max_output_gap_ms"] < 150
    outputs = [row["output_tokens"] for row in result.requests]
    assert min(outputs) > 100
    assert max(outputs) - min(outputs) <= 8


def test_prerequisite_is_valued_with_the_shared_following_batch():
    policy = scheduler(token=0, delivery=0, age=0.1)
    views = [View(f"d{i}", 0, 4096, (1.,) * 7) for i in range(16)]
    graph = Graph("batch", 60, decode_capacity=16, width=8)
    solo = Graph("solo", 30, decode_capacity=1, width=8)
    policy.prepare(views, (solo, graph), 100)
    lanes = tuple(Lane(v.name, 0, 8, 8, 1) for v in views)
    ready = policy.score(Action(graph, lanes[:-1]))
    assert policy.score(Action(solo, lanes[-1:]), preceding_ms=0.1) < ready
    assert policy.score(Action(graph, lanes), preceding_ms=0.1) > ready
    assert policy.score(Action(graph, lanes), preceding_ms=1000) < ready


@pytest.mark.parametrize("seed", range(5))
def test_graph_cohort_ranking_matches_every_subset_with_age_and_fairness(seed):
    rng = Random(seed)
    views = [View(f"d{i}", 0, 100, tuple(rng.random() for _ in range(7)),
                  1 + rng.random(), rng.random() * 100) for i in range(6)]
    policy = scheduler(age=0.04)
    policy.prepare(views, catalog(), 100)
    for price in policy.prices.values():
        price.tokens.log_fraction -= rng.random() * 3
        price.deliveries.log_fraction -= rng.random() * 3
    for graph in (g for g in catalog() if g.decode_capacity):
        action = policy.choose(views, (graph,), 100)
        exhaustive = max(policy.score(Action(graph, tuple(
            Lane(v.name, 0, graph.width, expected_output(v.acceptance, graph.width), v.weight)
            for v in subset)))
            for count in range(1, min(graph.decode_capacity, len(views)) + 1)
            for subset in combinations(views, count))
        assert policy.score(action) == pytest.approx(exhaustive)


@pytest.mark.parametrize("name", list(workloads()))
@pytest.mark.parametrize("mixed", [False, True])
@pytest.mark.parametrize("history", ["exponential", "cumulative", "service"])
def test_common_workloads_complete_or_make_progress_to_the_horizon(name, mixed, history):
    requests = workloads()[name]
    policy = scheduler(age=0.01)
    policy.config = replace(policy.config, rate_history=history)
    result = run(requests, catalog(mixed=mixed), Value(64), scheduler=policy, horizon_ms=15000)
    assert result.summary["busy_ms"] == result.summary["elapsed_ms"]
    assert all(row["prefill_tokens"] or row["output_tokens"] for row in result.requests)
    if name != "continuous_decode":
        assert result.summary["unfinished"] == 0
    assert all(e["duration_ms"] > 0 and e["expected_work"] > 0 for e in result.trace)


@pytest.mark.parametrize("history", ["exponential", "cumulative", "service"])
@pytest.mark.parametrize("scale", [0.001, 1.0, 1000.0])
def test_time_units_rescale_preferences_without_changing_graph_choice(history, scale):
    views = [View("p", 32768, 4096, (1.0,) * 7),
             View("d", 0, 4096, (1.0,) * 7, last_service_ms=10)]
    policy = UtilityScheduler(Value(64), UtilityConfig(4, 4, 100, 0.04, history))
    base = policy.choose(views, catalog(mixed=True), 100)
    policy = UtilityScheduler(Value(64), UtilityConfig(
        4 / scale, 4 / scale, 100 * scale, 0.04 / scale**2, history))
    rescaled = policy.choose([replace(v, last_service_ms=v.last_service_ms * scale) for v in views],
                            tuple(replace(g, duration_ms=g.duration_ms * scale)
                                  for g in catalog(mixed=True)), 100 * scale)
    assert rescaled.graph.name == base.graph.name


def test_five_identical_streams_do_not_accumulate_the_tie_break_service_imbalance():
    requests = [Request(f"d{i}", 0, 10000, max_new_tokens=10000, acceptance=(0.0,) * 7) for i in range(5)]
    result = run(requests, catalog(), Value(64), scheduler=scheduler(), horizon_ms=2100)
    outputs = [row["output_tokens"] for row in result.requests]
    assert max(outputs) - min(outputs) <= 1


@pytest.mark.parametrize("rates,values,fairness,durations", [
    (((1., 0.), (0., 7.)), (0., 0.), (1., 3.), (1., 13.)),
    (((1., 0.), (0., 7.)), (2., 4.), (1., 3.), (1., 13.)),
    (((1., 0., 1.), (0., 1., 1.), (.4, .4, .4)), (1., 1., 1.), (1., 1., 1.), (2., 7., 1.)),
])
@pytest.mark.parametrize("history", ["exponential", "service"])
def test_stationary_prices_match_offline_rate_allocation(rates, values, fairness, durations, history):
    optimum = fair_allocation(rates, values, fairness)
    prices = [ServicePrice.initial(f, max(row[i] for row in rates), len(values))
              for i, f in enumerate(fairness)]
    served = [0.] * len(values)
    elapsed = 0
    for step in range(50000):
        choice = max(range(len(rates)), key=lambda k: sum(
            (v + exp(p.log_price) / p.maximum_rate) * r
            for v, p, r in zip(values, prices, rates[k])))
        dt = durations[choice]
        for i, price in enumerate(prices):
            delivered = dt * rates[choice][i]
            price.observe(dt, delivered, 1000, history=history)
            if step >= 25000:
                served[i] += delivered
        if step >= 25000:
            elapsed += dt
    measured = [n / elapsed for n in served]
    utility = sum(v * r + f * log(r) for v, f, r in zip(values, fairness, measured))
    assert 0 <= optimum.utility - utility < 0.0001


def test_age_continuation_satisfies_the_reference_poisson_equation():
    durations = (2., 5., 7.)
    probabilities = (.2, .3, .5)
    served = ((True, False), (False, True), (True, True))
    values = (3., 7., 11.)
    cost = (0.2, 0.7)
    mean = sum(p * t for p, t in zip(probabilities, durations))
    references = [
        sum(p * t for p, t, s in zip(probabilities, durations, served) if not s[i])
        / sum(p for p, s in zip(probabilities, served) if s[i])
        for i in range(2)
    ]
    expected_rate = sum(p * v for p, v in zip(probabilities, values)) / mean
    expected_rate -= sum(
        c * sum(p * (t * t / 2 + ref * t) for p, t, s in zip(probabilities, durations, served) if not s[i]) / mean
        for i, (c, ref) in enumerate(zip(cost, references))
    )
    for ages in ((0., 0.), (0., 1000.), (53., 7.)):
        before = -sum(c * ref * age for c, ref, age in zip(cost, references, ages))
        reward = 0
        for p, t, s, v in zip(probabilities, durations, served, values):
            immediate = v - sum(
                c * (age * t + t * t / 2)
                for c, age, selected in zip(cost, ages, s) if not selected
            )
            after = -sum(c * ref * (0 if selected else age + t)
                         for c, ref, age, selected in zip(cost, references, ages, s))
            reward += p * (immediate + after - before)
        assert reward / mean == pytest.approx(expected_rate)


@pytest.mark.parametrize("config", [(-1, 0, 1, 0), (0, -1, 1, 0), (0, 0, 0, 0), (0, 0, 1, -1)])
def test_invalid_preferences_are_rejected(config):
    with pytest.raises(ValueError):
        UtilityConfig(*config)
    with pytest.raises(ValueError):
        UtilityConfig(0, 0, 1, 0, first_output_age_price=-1)


def test_simultaneous_burst_coalesces_prefills_into_full_decode_batches():
    # Simultaneous B=8 burst on the synthetic catalog must coalesce prefills into
    # higher-utilization decode batches and reduce max TTFT and sub-batch rounds.
    base_policy = UtilityScheduler(Value(64), UtilityConfig(16, 4, 100, 0.1, "service", 0.0))
    coal_policy = UtilityScheduler(Value(64), UtilityConfig(16, 4, 100, 0.1, "service"))
    base = run(workloads()["burst_eight"], catalog(), Value(64), scheduler=base_policy, horizon_ms=15000)
    coal = run(workloads()["burst_eight"], catalog(), Value(64), scheduler=coal_policy, horizon_ms=15000)
    assert coal.summary["unfinished"] == 0
    base_ttft = max(row["ttft_ms"] for row in base.requests)
    coal_ttft = max(row["ttft_ms"] for row in coal.requests)
    assert coal_ttft < base_ttft * 0.85, f"expected >=15% max TTFT reduction: {coal_ttft} vs {base_ttft}"
    assert coal.trace[-1]["end_ms"] < base.trace[-1]["end_ms"] * 0.95
    base_sub = sum(len(event["lanes"]) < 8 for event in base.trace if event["decode_capacity"])
    coal_sub = sum(len(event["lanes"]) < 8 for event in coal.trace if event["decode_capacity"])
    assert coal_sub <= base_sub // 2, f"coal_sub={coal_sub}, base_sub={base_sub}"
    # Under low speculative acceptance, coalescing also reduces max TTFT and sub-batch rounds.
    low_base_policy = UtilityScheduler(Value(64), UtilityConfig(16, 4, 100, 0.1, "service", 0.0))
    low_coal_policy = UtilityScheduler(Value(64), UtilityConfig(16, 4, 100, 0.1, "service"))
    low_base = run(workloads()["burst_eight_low"], catalog(), Value(64), scheduler=low_base_policy, horizon_ms=15000)
    low_coal = run(workloads()["burst_eight_low"], catalog(), Value(64), scheduler=low_coal_policy, horizon_ms=15000)
    assert low_coal.summary["unfinished"] == 0
    assert max(row["ttft_ms"] for row in low_coal.requests) < max(row["ttft_ms"] for row in low_base.requests)
    low_base_sub = sum(len(event["lanes"]) < 8 for event in low_base.trace if event["decode_capacity"])
    low_coal_sub = sum(len(event["lanes"]) < 8 for event in low_coal.trace if event["decode_capacity"])
    assert low_coal_sub < low_base_sub, f"low_coal_sub={low_coal_sub}, low_base_sub={low_base_sub}"


def test_coalescing_surplus_vanishes_at_saturated_batch_and_single_token_budget():
    graphs = (
        Graph("prefill-512", 10.0, prefill_capacity=512),
        Graph("decode-b4", 20.0, decode_capacity=4),
        Graph("decode-b8", 45.0, decode_capacity=8),
    )
    decoders = [View(f"d{i}", 0, 256, ()) for i in range(4)]
    # Saturated batch (4/20 > 5/45) with a single queued prefill yields zero coalescing bonus.
    policy = UtilityScheduler(Value(64), UtilityConfig(16, 4, 100, 0.1, "service"))
    policy.prepare([*decoders, View("p0", 512, 256, ())], graphs)
    assert not policy._coalesce_token

    # Single-token output budget finishes on prefill and never enters decode, so bonus is zero.
    graphs_growing = (
        Graph("prefill-512", 10.0, prefill_capacity=512),
        Graph("decode-b1", 20.0, decode_capacity=1),
        Graph("decode-b2", 22.0, decode_capacity=2),
    )
    policy.prepare([View("d0", 0, 256, ()), View("p0", 512, 1, ())], graphs_growing)
    assert not policy._coalesce_token

    # With 4 queued prefills and a faster B=8 bucket (8/32 > 4/20), multi-step K->K+m activates.
    graphs_jump = (
        Graph("prefill-512", 10.0, prefill_capacity=512),
        Graph("decode-b4", 20.0, decode_capacity=4),
        Graph("decode-b8", 32.0, decode_capacity=8),
    )
    prefills = [View(f"p{i}", 512, 256, ()) for i in range(4)]
    policy.prepare([*decoders, *prefills], graphs_jump)
    assert all(policy._coalesce_token.get(p.name, 0.0) > 0.0 for p in prefills)


RETURN_GRAPHS = (Graph("small", 20, prefill_capacity=64), Graph("large", 40, prefill_capacity=256),
                 Graph("decode", 30, decode_capacity=4, width=8))


@pytest.mark.parametrize("price", [0, 1])
def test_no_request_prepares_with_a_measured_generation_graph(price):
    policy = scheduler(first_output=price)
    policy.prepare([], RETURN_GRAPHS)
    assert (policy.ages, policy.first_output) == ({}, {})


def return_views():
    decoders = [View(f"d{i}", 0, 4096, (1.0,) * 7) for i in range(2)]
    return [View("p", 300, 4096, (1.0,) * 7, last_service_ms=100), *decoders]


def test_first_output_age_value_is_wait_plus_service_over_remaining_service():
    priced = scheduler(token=0, delivery=0, age=0.1, first_output=0.5)
    unpriced = scheduler(token=0, delivery=0, age=0.1)
    for policy in (priced, unpriced):
        policy.prepare(return_views(), RETURN_GRAPHS, 350)
    assert priced.log_scale == unpriced.log_scale
    small, large, decode = RETURN_GRAPHS
    # Three clocked streams would share the four-row decode graph: sigma = 3 * 30 / 3.
    # The prompt has waited 250 ms. Each chunk uses the graph with the least time per
    # consumed token, so 44 remaining tokens cost one small graph and 236 one large.
    for graph, tokens, remaining in ((large, 256, 20), (small, 64, 40)):
        action = Action(graph, (Lane("p", tokens, 0, 0.0, 1),))
        credit = (priced.score(action) - unpriced.score(action)) / exp(-priced.log_scale)
        duration = graph.duration_ms
        assert credit == pytest.approx(0.5 * 30 * (250 + duration) / (duration + remaining))
    # A graph that yields the first output leaves no further work.
    priced.prepare([View("p", 200, 4096, (1.0,) * 7, last_service_ms=100), *return_views()[1:]],
                   RETURN_GRAPHS, 350)
    unpriced.prepare([View("p", 200, 4096, (1.0,) * 7, last_service_ms=100), *return_views()[1:]],
                     RETURN_GRAPHS, 350)
    finishing = Action(large, (Lane("p", 200, 0, 1.0, 1),))
    credit = (priced.score(finishing) - unpriced.score(finishing)) / exp(-priced.log_scale)
    assert credit == pytest.approx(0.5 * 30 * (250 + 40) / 40)
    # With a prerequisite, the service time is the whole sequence.
    credit = (priced.score(finishing, preceding_ms=10)
              - unpriced.score(finishing, preceding_ms=10)) / exp(-priced.log_scale)
    assert credit == pytest.approx(0.5 * 30 * (250 + 50) / 50)
    # Decode actions earn none of it, and it adds nothing to the common waiting cost.
    burst = Action(decode, tuple(Lane(f"d{i}", 0, 8, 8.0, 1) for i in range(2)))
    assert priced.score(burst) == unpriced.score(burst)


@pytest.mark.parametrize("price", [0.5, 1, 1e6])
def test_first_output_price_is_absent_without_a_decoding_request(price):
    views = [View("old", 3000, 4096, (1.0,) * 7, last_service_ms=0),
             View("new", 300, 4096, (1.0,) * 7, last_service_ms=900)]
    priced = scheduler(age=0.1, first_output=price)
    unpriced = scheduler(age=0.1)
    for policy in (priced, unpriced):
        policy.prepare(views, RETURN_GRAPHS, 1000)
    assert not priced.first_output
    assert priced.log_scale == unpriced.log_scale
    actions = [Action(graph, (Lane(view.name, min(view.remaining_prefill, graph.prefill_capacity), 0, 0.0, 1),))
               for graph in RETURN_GRAPHS[:2] for view in views]
    assert [priced.score(a) for a in actions] == [unpriced.score(a) for a in actions]
    assert priced.choose(views, RETURN_GRAPHS, 1000) == unpriced.choose(views, RETURN_GRAPHS, 1000)


def test_first_output_price_needs_measured_prefill_and_generation_graphs():
    priced = scheduler(token=0, delivery=0, age=0.1, first_output=0.5)
    unpriced = scheduler(token=0, delivery=0, age=0.1)
    chunk = Action(RETURN_GRAPHS[1], (Lane("p", 256, 0, 0.0, 1),))
    for known in ({"decode"}, {"small", "large"}):
        for policy in (priced, unpriced):
            policy.prepare(return_views(), RETURN_GRAPHS, 350, known_graphs=known)
        assert priced.remaining_prefill_ms(44) == (None if known == {"decode"} else 20)
        assert priced.score(chunk) == unpriced.score(chunk)


def test_first_output_price_skips_an_unmeasured_graph_and_a_chunk_that_needs_one():
    priced = scheduler(token=0, delivery=0, age=0.1, first_output=0.5)
    unpriced = scheduler(token=0, delivery=0, age=0.1)
    views = [View("p", 200, 4096, (1.0,) * 7, last_service_ms=100),
             *(View(f"d{i}", 0, 4096, (1.0,) * 7) for i in range(2))]
    # The 256-token graph would finish the prompt, and its duration is unknown.
    finishing = Action(RETURN_GRAPHS[1], (Lane("p", 200, 0, 0.0, 1),))
    for policy in (priced, unpriced):
        policy.prepare(views, RETURN_GRAPHS, 350, known_graphs={"decode", "small"})
    assert priced.score(finishing) == unpriced.score(finishing)
    # The measured 64-token graph covers a 44-token tail. A 100-token tail could
    # use the unmeasured 256-token graph, so its duration is unknown.
    assert priced.remaining_prefill_ms(44) == 20
    assert priced.remaining_prefill_ms(100) is None
    # Without the 64-token duration, a 44-token tail (whose target capacity is 64)
    # is unknown, while a 200-token tail (whose target capacity is the measured
    # 256-token graph) skips the unmeasured non-target 64-token bucket.
    priced.prepare(views, RETURN_GRAPHS, 350, known_graphs={"decode", "large"})
    assert priced.remaining_prefill_ms(44) is None
    assert priced.remaining_prefill_ms(200) == 40
    priced.prepare(views, RETURN_GRAPHS, 350)
    assert priced.remaining_prefill_ms(44) == 20 and priced.score(finishing) > unpriced.score(finishing)
    # Custom catalogs with multiple graphs at the same prefill capacity must evaluate
    # measurements per capacity independently of catalog ordering.
    dup_a = Graph("prefill-128-a", 25, prefill_capacity=128)
    dup_b = Graph("prefill-128-b", 30, prefill_capacity=128)
    decode = RETURN_GRAPHS[2]
    for catalog in ((dup_a, dup_b, decode), (dup_b, dup_a, decode)):
        priced.prepare(views, catalog, 350, known_graphs={"decode", "prefill-128-b"})
        assert priced.remaining_prefill_ms(100) == 30
        priced.prepare(views, catalog, 350, known_graphs={"decode"})
        assert priced.remaining_prefill_ms(100) is None


def return_catalog():
    """Durations shaped like a tensor-parallel core, in milliseconds."""
    graphs = [Graph(f"prefill-{p}", 15 + p / 10, prefill_capacity=p) for p in (64, 256, 1024, 4096)]
    for batch in (1, 2, 4, 8, 16, 32):
        for width, solo in ((1, 15.0), (3, 17.3), (8, 30.0)):
            graphs.append(Graph(f"decode-b{batch}-w{width}", solo + 2 * (batch - 1),
                                decode_capacity=batch, width=width))
    return tuple(graphs)


def returns_beside_decoders(decoders, price):
    requests = [Request(f"d{i:02}", 0, 100000, max_new_tokens=100000) for i in range(decoders)]
    requests += [Request(f"p{i}", 197, 100000, arrival_ms=500 + 250 * i, max_new_tokens=100000)
                 for i in range(4)]
    policy = UtilityScheduler(Value(64), UtilityConfig(16, 4, 100, 0.1, "service",
                                                       first_output_age_price=price))
    result = run(requests, return_catalog(), Value(64), scheduler=policy, horizon_ms=5000)
    rows = {row["name"]: row for row in result.requests}
    waits = [rows[f"p{i}"]["ttft_ms"] for i in range(4)]
    gap = max(rows[f"d{i:02}"]["max_output_gap_ms"] for i in range(decoders))
    return waits, gap, result.summary["output_tokens"]


@pytest.mark.parametrize("decoders", [8, 16, 28])
def test_short_prompts_beside_decoders_start_within_a_few_rounds(decoders):
    waits, gap, tokens = returns_beside_decoders(decoders, 1)
    unpriced_waits, unpriced_gap, unpriced_tokens = returns_beside_decoders(decoders, 0)
    assert all(wait is not None and wait <= 400 for wait in waits)
    assert all(wait >= 2 * max(waits) for wait in unpriced_waits)
    assert gap <= 1.25 * unpriced_gap
    assert tokens >= 0.95 * unpriced_tokens


def return_beside(streams, price):
    policy = UtilityScheduler(Value(64), UtilityConfig(16, 4, 100, 0.1, "service", first_output_age_price=price))
    result = run(return_beside_streams(streams), deepseek_flash_tp4_return_catalog(), Value(64),
                 scheduler=policy, horizon_ms=10_000, max_steps=10**6)
    rows = {row["name"]: row for row in result.requests}
    gap = max(row["max_output_gap_ms"] for name, row in rows.items() if name != "return")
    return rows["return"]["ttft_ms"], gap, [event["graph"] for event in result.trace]


@pytest.mark.parametrize("streams, priced_ms, unpriced_ms", [(8, 724, 2248), (16, 1148, 4188), (31, 1744, 6434)])
def test_a_return_on_the_measured_catalog_waits_for_its_chunk_and_again_for_its_tail(streams, priced_ms,
                                                                                    unpriced_ms):
    graphs = {graph.name: graph for graph in deepseek_flash_tp4_return_catalog()}
    assert (graphs["return-chunk-202"].duration_ms, graphs["return-tail-2"].duration_ms) == (39.19, 16.52)
    assert all(graph.decode_capacity * graph.width <= 128 for graph in graphs.values())
    priced, gap, launches = return_beside(streams, 1)
    unpriced, unpriced_gap, _ = return_beside(streams, 0)
    # Time to first output runs from the return's arrival, 500 ms after the generations start.
    assert (round(priced), round(unpriced)) == (priced_ms, unpriced_ms)
    # The 204-token return runs as its 202-token chunk and its two-token tail. The age
    # restarts at the chunk, so generation rounds run between the two at price 1 as well.
    chunk, tail = launches.index("return-chunk-202"), launches.index("return-tail-2")
    assert launches.count("return-chunk-202") == launches.count("return-tail-2") == 1 and tail - chunk > 5
    # The streams' longest gap is at most the unpriced gap plus the two prefill graphs.
    assert gap <= unpriced_gap + 39.19 + 16.52
